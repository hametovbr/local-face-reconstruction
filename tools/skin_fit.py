"""Fit per-view illumination and shared reflectance on a fixed portrait surface."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def linear(rgb):
    x = rgb.astype("f") / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb(a):
    x = np.clip(a, 0, 1)
    return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def log_rgb(rgb):
    return np.log(np.maximum(linear(rgb), 0.003))


def ramp(x, start, end):
    t = np.clip((x - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def image(mask, row):
    plane = np.zeros(mask.shape + row.shape[1:], "f")
    plane[mask] = row
    return plane


def blur(mask, x, w, sigma):
    def filt(x):
        a = image(mask, x)
        if sigma <= 6:
            return cv2.GaussianBlur(a, (0, 0), sigma)[mask]
        radius = round(sigma)
        for _ in range(3):
            a = cv2.boxFilter(a, -1, (2 * radius + 1, 2 * radius + 1))
        return a[mask]

    weight = w if x.ndim == 1 else w[:, None]
    denom = filt(w).clip(0.0001)
    return filt(x * weight) / (denom if x.ndim == 1 else denom[:, None])


def basis(n, p):
    # Real spherical harmonics through order two plus two slow gradients.
    # Fit log-irradiance, which remains positive even on the shadow side.
    x, y, z = n.T
    return np.stack(
        [
            np.ones_like(x),
            x,
            y,
            z - 0.8,
            x * y,
            x * z,
            y * z,
            x * x - y * y,
            3 * z * z - 2,
            p[:, 0],
            p[:, 1],
        ],
        1,
    )


def solve_light(B, log_color, w):
    # The intercept carries exposure and white balance. Dampen high orders
    # and tie chromatic lighting changes more tightly to the neutral channel.
    if (w > 0.05).sum() < 90:
        raise ValueError("Insufficient reliable skin")
    lam = np.array([0, 0.003, 0.003, 0.004, 0.014, 0.014, 0.014, 0.01, 0.006, 0.007, 0.007])
    q = w.copy()
    for _ in range(5):
        wb = B.T * q
        gram = wb @ B
        rhs = wb @ log_color
        reg = np.diag(lam * w.sum())
        mean = np.linalg.solve(gram + reg, rhs.mean(1))
        chrom = np.linalg.solve(gram + reg * 6, rhs - rhs.mean(1, keepdims=True))
        coef = (mean[:, None] + chrom).astype("f")
        diff = log_color - B @ coef
        q = w / (1 + (np.linalg.norm(diff, axis=1) / 0.32) ** 2)
    return coef


def fuse_normals(cache, geo, report):
    n = geo["n"]
    residual = np.zeros_like(n)
    support = np.zeros(len(n), "f")
    squares = np.zeros_like(support)
    for i in report["train"]:
        with np.load(cache / f"{i}.npz") as row:
            w = row["trust"] / report["views"][str(i)]["repeat"]
            delta = row["normal"] - n
        residual += w[:, None] * delta
        squares += w * (delta**2).sum(1)
        support += w
    residual /= support[:, None].clip(0.01)
    spread = (squares / support.clip(0.01) - (residual**2).sum(1)).clip(0)
    conf = ramp(support, 0.33, 1.85) / (1 + spread / 0.065)
    # Remove low-frequency shape already captured by the editable mesh.
    mask = geo["mask"]
    band = blur(mask, residual, support, 1.1) - blur(mask, residual, support, 13)
    band /= np.maximum(1, np.linalg.norm(band, axis=1, keepdims=True) / 0.19)
    skin = unit(n + band * conf[:, None] * 0.82)
    return skin, conf


def solve_shared(views, B, anchor):
    # Alternating robust updates on uniformly sampled UV texels. A weak
    # prior on diffuse color keeps the shading/reflectance ambiguity bounded.
    albedo = np.broadcast_to(anchor, (len(B), 3)).copy()
    for _ in range(6):
        accum = np.zeros_like(albedo)
        denom = np.zeros((len(B), 1), "f")
        lights = []
        for rgb, w in views:
            light = solve_light(B, rgb - albedo, w)
            lights.append(light)
            guess = rgb - B @ light
            delta = guess - albedo
            robust = w[:, None] / (1 + (np.linalg.norm(delta, axis=1, keepdims=True) / 0.37) ** 2)
            accum += robust * (guess - anchor)
            denom += robust
        albedo = anchor + accum / (denom + 0.72)
    return lights


def prior_color(geo, rim):
    # Anchor exposure to the existing portrait's unprojected skin, outside
    # the central highlights. Absolute reflectance cannot be recovered here.
    p = geo["p"]
    keep = (abs(p[:, 0]) > 0.53) & (abs(p[:, 1]) < 0.36) & (rim < 0.4)
    if keep.sum() < 100:
        raise ValueError("Missing color anchor")
    return np.median(log_rgb(geo["prior"][keep]), axis=0)


def face_mask(p):
    x, y, z = p.T
    return (
        ramp(abs(x), 0.693, 0.474)
        * ramp(y, 0.74, 0.36)
        * ramp(y, -1.03, -0.74)
        * ramp(z, 0.258, 0.55)
    )


def solve(cache, out):
    info = json.loads((cache / "capture.json").read_bytes())
    with np.load(cache / "surface.npz") as data:
        geo = {k: data[k] for k in ("n", "t", "b", "mask", "p", "prior")}
    n, conf = fuse_normals(cache, geo, info)
    mask = geo["mask"]
    rim = face_mask(geo["p"])
    anchor = prior_color(geo, rim).astype("f")
    print("Skin anchor", srgb(np.exp(anchor)), flush=True)
    ids = np.arange(0, len(n), 29)
    samples = []
    for i in info["train"]:
        with np.load(cache / f"{i}.npz") as row:
            w = 0.55 * row["weight"] + 0.45 * row["trust"]
            samples.append((log_rgb(row["rgb"][ids]), w[ids] / info["views"][str(i)]["repeat"]))
    lights = solve_shared(samples, basis(n[ids], geo["p"][ids]), anchor)
    out.mkdir(parents=True)
    estimates = np.zeros_like(n)
    total = np.zeros(len(n), "f")
    highlights = np.zeros_like(total)
    full = basis(n, geo["p"])
    for i, light in zip(info["train"], lights, strict=True):
        with np.load(cache / f"{i}.npz") as row:
            rgb = log_rgb(row["rgb"])
            w = 0.55 * row["weight"] + 0.45 * row["trust"]
        lightmap = full @ light
        delta = rgb - lightmap - anchor
        brightness = delta.mean(1)
        chrom = delta - brightness[:, None]
        # At a specular highlight, brightness rises as the blue/red ratio
        # approaches that of the light. Never use clipped points for fitting.
        glint = ramp(brightness, 0.10, 0.55) * ramp(chrom[:, 2] - chrom[:, 0], 0.02, 0.29)
        local = w / (1 + (np.linalg.norm(delta, axis=1) / 0.48) ** 2)
        local *= (1 - 0.92 * glint) / info["views"][str(i)]["repeat"]
        total += local
        estimates += local[:, None] * delta
        highlights += w * glint
        grad = []
        for tangent in [geo["t"], -geo["b"]]:
            deriv = (basis(unit(n + 0.01 * tangent), geo["p"]) - full) @ light.mean(1) * 100
            grad.append(blur(mask, deriv, np.ones_like(w), 3).clip(-1.25, 1.25))
        planes = np.column_stack([(rgb - lightmap).mean(1), rgb[:, 2] - rgb[:, 0], *grad])
        np.savez(out / f"light-{i}.npz", coef=light, inputs=planes, weight=local)
        print(
            "Light",
            i,
            "exposure",
            light[0].round(2),
            "support",
            round(float(local.sum())),
            flush=True,
        )
    delta = estimates / (total[:, None] + 0.59)
    albedo = anchor + delta
    trust = ramp(total, 0.24, 1.85) * rim
    np.savez(
        out / "solve.npz",
        anchor=anchor,
        n=n,
        conf=conf,
        rim=rim,
        trust=trust,
        albedo=albedo,
        spec=highlights / total.clip(0.5),
    )
    np.savez(out / "lights.npz", indices=info["train"], coef=lights)
    print("Support", int((trust > 0.55).sum()), int((conf > 0.55).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    solve(**vars(p.parse_args()))
