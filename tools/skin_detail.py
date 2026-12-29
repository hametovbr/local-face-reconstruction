"""Add multi-light facial detail and an independent optional pore prior."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_portrait import sample
from skin_fit import basis, blur, image, log_rgb, ramp, solve_light, srgb


def pores(shape, seed=148):
    rng = np.random.default_rng(seed)

    def noise():
        return rng.standard_normal(shape, dtype=np.float32)

    def smooth(a, x, y):
        return cv2.GaussianBlur(a, (0, 0), x, sigmaY=y)

    pits = np.maximum(noise() - 1.45, 0)
    grain = smooth(pits, 1.35, 1.15) - smooth(pits, 0.66, 0.55)
    ridges = smooth(noise(), 1.15, 0.62)
    return (grain * 2.7 + 0.058 * (ridges - smooth(ridges, 3, 2))).clip(-0.48, 0.3)


def bake(cache, network, previous, out):
    info = json.loads((cache / "capture.json").read_bytes())
    with np.load(cache / "surface.npz") as data:
        mask, p, n, origin, size = [data[k] for k in ("mask", "p", "n", "origin", "size")]
    x, y, z = p.T
    row, col = np.nonzero(mask)
    old = cv2.imread(str(previous / "albedo.png"))[:, :, ::-1].copy()
    scale = len(old) / float(size)
    uv = (np.stack([col, row], 1) + origin + 0.5) * scale - 0.5
    start = np.floor(origin * scale).astype(int)
    w, h = np.ceil(np.array(mask.shape[::-1]) * scale).astype(int)
    mx, my = np.meshgrid(
        *[
            ((np.arange(k) + j + 0.5) / scale - 0.5 - o).astype("f")
            for k, j, o in zip([w, h], start, origin, strict=True)
        ]
    )

    def chart(a):
        return cv2.remap(image(mask, a), mx, my, cv2.INTER_LINEAR)

    def read(name):
        return cv2.imread(str(previous / (name + ".png")), cv2.IMREAD_UNCHANGED)

    out.mkdir(parents=True)

    def save(name, data):
        if not cv2.imwrite(str(out / (name + ".png")), data):
            raise OSError(name)

    u, v = start
    tile = np.s_[v : v + h, u : u + w]
    confidence = read("confidence")
    save("confidence", confidence)
    weight = sample(confidence.astype("f"), uv) / 255
    weight = blur(mask, weight, np.ones_like(weight), 3)
    with np.load(network / "detail.npz") as a:
        ht, diffuse = a["height"], a["diffuse"]
    if not np.isfinite(ht + diffuse).all():
        raise ValueError("Invalid inference")
    # Suppress false grooves where the observed pigment changes abruptly.
    base = log_rgb(sample(old.astype("f"), uv))
    guard = ramp(abs(base.mean(1) - blur(mask, base.mean(1), np.ones_like(x), 4)), 0.18, 0.045)
    trust = weight * guard
    forehead = 1 - 0.61 * ramp(y, 0.11, 0.29)
    measured = np.tanh(ht / 0.042) * trust * forehead
    activity = blur(mask, abs(measured), np.ones_like(weight), 9)
    nose = np.exp(-((x / 0.17) ** 2 + ((y + 0.22) / 0.23) ** 2))
    cheek = np.exp(-(((abs(x) - 0.335) / 0.22) ** 2 + ((y + 0.205) / 0.24) ** 2))
    amount = (
        forehead * weight * (0.57 + 0.26 * cheek + 0.16 * nose + 0.33 * ramp(activity, 0.06, 0.33))
    )

    def scalar(name, values, base):
        a = np.full(old.shape[:2], base, np.float32)
        a[tile] += values
        save(name, np.rint(a.clip(0, 1) * 65535).astype("uint16"))

    scalar("relief", 0.42 * chart(measured), 0.5)
    grain = pores((h, w)) * chart(amount)
    scalar("pores", grain, 0.5)
    rough = read("roughness")
    adj = (
        chart(weight * (0.022 - 0.065 * nose - 0.019 * cheek) + 0.045 * abs(measured))
        - 0.28 * grain
    )
    rough[tile] = np.rint((rough[tile] / 65535 + adj).clip(0.32, 0.68) * 65535).astype("uint16")
    save("finish", rough)
    # Restore local color variation from the frontal camera without
    # reinserting its broad luminance field.
    with np.load(cache / (str(info["train"][0]) + ".npz")) as ref:
        rgb = log_rgb(ref["rgb"])
        reliable = ref["weight"]
    chrom = rgb - rgb.mean(1, keepdims=True)
    pigment = chrom - blur(mask, chrom, reliable, 16)
    tint = pigment.clip(-0.13, 0.13) * (0.53 * trust * reliable)[:, None]
    tint += np.clip(diffuse, -0.09, 0.09)[:, None] * trust[:, None] * 0.83
    # Relax residual cast shadow in the philtrum, away from nostril interiors.
    shadow = np.exp(-((x / 0.105) ** 2 + ((y + 0.396) / 0.065) ** 2)) * ramp(z, 0.76, 0.9)
    tint += 0.20 * shadow[:, None] * ramp(base.mean(1), -3.1, -2.0)[:, None]
    updated = old.copy()
    updated[tile] = np.rint(srgb(np.exp(log_rgb(old[tile]) + chart(tint)))).astype("uint8")
    save("diffuse", updated[:, :, ::-1])
    clean = log_rgb(sample(updated.astype("f"), uv))
    B = basis(n, p)
    blocks = ((row // 36 + col // 36) % 2) == 0
    report = {}
    from skin_fit import face_mask

    for i in info["check"]:
        with np.load(cache / f"{i}.npz") as r:
            rgb = log_rgb(r["rgb"])
            wgt = r["weight"] * face_mask(p)
        fit = blocks & (wgt > 0.15)
        test = ~blocks & (wgt > 0.3)
        scores = []
        for alb in (base, clean):
            coef = solve_light(B[fit], (rgb - alb)[fit], wgt[fit])
            pred = np.exp(alb[test] + B[test] @ coef).clip(0, 1)
            scores.append(float(np.mean(abs(pred - np.exp(rgb[test])))))
        report[i] = scores
    print(report)
    (out / "development.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    bake(*map(Path, sys.argv[1:]))
