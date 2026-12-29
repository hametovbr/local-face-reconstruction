"""Compose the UV maps and compare relighting on development frames."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skin_fit import basis, blur, image, log_rgb, ramp, solve_light, srgb


def bake(cache, lighting, atlas, out):
    info = json.loads((cache / "capture.json").read_bytes())
    with np.load(cache / "surface.npz") as data:
        g = {
            k: data[k]
            for k in ("n", "t", "b", "mask", "p", "prior", "origin", "size", "parent_size")
        }
    a = dict(np.load(lighting / "solve.npz"))
    micro = dict(np.load(lighting / "micro.npz"))
    mask = g["mask"]
    p = g["p"]
    x, y, _z = p.T
    size = int(g["parent_size"])
    scale = size / int(g["size"])
    row, col = np.nonzero(mask)
    xx, yy = g["origin"]
    old = cv2.imread(str(atlas / "portrait-color.png"))[:, :, ::-1].copy()
    if old.shape != (size, size, 3):
        raise ValueError("Atlas size mismatch")
    uv = (np.stack([col + xx, row + yy], 1) + 0.5) * scale - 0.5
    from bake_portrait import sample

    if not np.allclose(sample(old.astype("f"), uv), g["prior"]):
        raise ValueError("Parent mismatch")
    out.mkdir(parents=True)

    def write(name, values, base, depth=16):
        if not np.isfinite(values).all():
            raise ValueError(name)
        maxval = 2**depth - 1
        dtype = np.uint16 if depth == 16 else np.uint8
        tex = np.empty((size, size) + values.shape[1:], dtype)
        tex[:] = old if name == "albedo" else np.round(np.array(base) * maxval)
        # Reconstruct the chart with neutral padding outside its support.
        start = np.floor(g["origin"] * scale).astype(int)
        w, h = np.ceil(np.array(mask.shape[::-1]) * scale).astype(int)
        mx, my = np.meshgrid(
            *[
                (np.arange(k, dtype="f") + j + 0.5) / scale - 0.5 - float(o)
                for k, j, o in zip([w, h], start, g["origin"], strict=True)
            ]
        )
        patch = cv2.remap(image(mask, values), mx.astype("f"), my.astype("f"), cv2.INTER_LINEAR)
        u, v = start
        if name == "albedo":
            patch = old[v : v + h, u : u + w].astype("f") / 255 + patch
        else:
            patch += np.asarray(base, dtype="f")
        tex[v : v + h, u : u + w] = np.rint(patch.clip(0, 1) * maxval).astype(dtype)
        if not cv2.imwrite(str(out / (name + ".png")), tex[:, :, ::-1] if tex.ndim == 3 else tex):
            raise OSError(name)
        return tex

    prior = log_rgb(g["prior"])
    delta = prior - a["anchor"]
    # Preserve brows, lid margins, lip pigment and the nostril openings.
    eye = np.hypot((abs(x) - 0.27) / 0.19, (y - 0.065) / 0.101)
    mouth = np.hypot(x / 0.245, (y + 0.57) / 0.112)
    features = np.maximum(ramp(eye, 1.36, 0.88), ramp(mouth, 1.37, 0.94))
    dark = ramp(delta.mean(1), -0.23, -0.81)
    keep = np.maximum(features, dark)
    trust = blur(mask, a["trust"], np.ones_like(x), 5) * a["rim"]
    coverage = trust * (1 - keep)
    detail = delta - blur(mask, delta, np.ones_like(x), 3)
    shared = a["albedo"] - a["anchor"]
    common = blur(mask, shared, a["trust"], 2)
    target = common * 0.88 + 0.65 * detail.clip(-0.14, 0.14) + micro["diffuse"][:, None] * 0.7
    # Roll off large highlights even when the primary camera is saturated.
    weak = delta - np.maximum(delta.mean(1, keepdims=True), 0) * 0.62
    weak -= 0.35 * np.maximum(weak, 0)
    blend = (1 - keep) * a["rim"]
    change = (weak - delta) * blend[:, None] + (target - weak) * (0.88 * coverage[:, None])
    color = srgb(np.exp(prior + change))
    actual = write("albedo", (color - g["prior"]) / 255, 0, 8)
    clean = log_rgb(sample(actual.astype("f"), uv))
    tangent = np.column_stack([(g[k] * a["n"]).sum(1) for k in ["t", "b", "n"]])
    tangent[:, :2] *= blend[:, None]
    tangent[:, 2] = np.sqrt((1 - (tangent[:, :2] ** 2).sum(1)).clip(0))
    write("normal", (tangent - [0, 0, 1]) * 0.5, [0.5, 0.5, 1.0])
    height = micro["height"].clip(-0.105, 0.105) * coverage
    write("height", height * 4, 0.5)
    shine = blur(mask, a["spec"].clip(0, 1), a["trust"], 9)
    rough = -coverage * (
        0.044 + 0.09 * shine + 0.051 * np.exp(-((x / 0.18) ** 2 + ((y + 0.1) / 0.5) ** 2))
    )
    rough -= 0.105 * ramp(mouth, 1, 0.65)
    write("roughness", rough, 0.57)
    write("confidence", coverage, 0, 8)
    report = {
        "fit": info["train"],
        "height_rms_texels": float(np.std(height[coverage > 0.5])),
        "normal_p95_deg": float(
            np.degrees(np.percentile(np.arccos(tangent[coverage > 0.5, 2].clip(-1, 1)), 95))
        ),
        "development": {},
    }
    # Fit exposure and light on alternating spatial blocks. Score only the
    # complementary blocks, using the same mesh normals and camera masks.
    B = basis(g["n"], p)
    blocks = ((row // 36 + col // 36) % 2) == 0
    for i in info["check"]:
        with np.load(cache / f"{i}.npz") as r:
            rgb = log_rgb(r["rgb"])
            w = r["weight"] * a["rim"]
        fit = blocks & (w > 0.15)
        test = ~blocks & (w > 0.3)
        if test.sum() < 500:
            raise ValueError("Sparse check")
        stats = {}
        for name, albedo in [("before", prior), ("after", clean)]:
            coef = solve_light(B[fit], (rgb - albedo)[fit], w[fit])
            pred = np.exp(albedo[test] + B[test] @ coef).clip(0, 1)
            stats[name] = float(np.mean(abs(pred - np.exp(rgb[test]))))
        report["development"][i] = stats
    print(report)
    (out / "material.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    bake(*map(Path, sys.argv[1:]))
