"""Project calibrated skin observations and cached neural normals onto the portrait UVs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_portrait import (
    bind,
    interpolate,
    landmark_fit,
    load_view,
    normals,
    pack,
    pixels,
    ramp,
    sample,
    tri,
    unit,
)
from skull_fit import groups

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from local_face_reconstruction.geometry.fusion import read


def frame(points, uv):
    """UV derivatives. Image rows run opposite to positive texture V."""
    d1, d2 = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    sign = np.sign(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None]
    return (d1 * b[:, 1:] - d2 * a[:, 1:]) * sign, (d2 * a[:, :1] - d1 * b[:, :1]) * sign


def surface(v, q, uv, size):
    # Work in the outer skin island of the packed atlas, away from the mouth
    # interior, scalp seam and the two separate eye socket islands.
    tex = tri(uv)
    faces = tri(q)
    x, y, z = v.T
    valid = (z > 0.235) & (abs(x) < 0.714) & (y < 0.85) & (y > -1.079)
    take = valid[faces].any(1) & (tex[:, :, 1].min(1) > 0.124)
    tt = tex[take]
    ff = faces[take]
    u, w = frame(v[ff], tt)
    tangents = []
    for field in (u, w):
        t = np.zeros_like(v)
        for k in ff.T:
            np.add.at(t, k, unit(field))
        tangents.append(unit(t))
    grid = tt * [size, -size] + [-0.5, size - 0.5]
    x0, y0 = np.floor(grid.min((0, 1))).astype(int) - 4
    width, height = np.ceil(grid.max((0, 1))).astype(int) + 5 - [x0, y0]
    idx = np.full((height, width), -1, "i")
    bary = np.zeros((height, width, 3), "f")
    for j, k, i, b in pixels(grid - [x0, y0], width, height):
        idx[j, k] = i
        bary[j, k] = b
    mask = idx >= 0
    ix = ff[idx[mask]]
    weights = bary[mask]

    def lift(x):
        return interpolate(x, ix, weights).astype("f")

    p = lift(v)
    n = unit(lift(normals(v, q)))
    t = lift(tangents[0])
    t = unit(t - n * (t * n).sum(1, keepdims=True))
    b = np.cross(n, t)
    b *= np.sign((b * lift(tangents[1])).sum(1, keepdims=True))
    return {
        "p": p,
        "n": n,
        "t": t,
        "b": b,
        "ix": ix,
        "weights": weights,
        "mask": mask,
        "origin": [x0, y0],
        "size": size,
    }


def observe(i, fit, base, measured, s, anchors, target, geo, front):
    v, q = s["v"], s["q"]
    data, A, depth, _, _, rgb, _, _, _ = load_view(
        fit, base, i, v, q, anchors, target, s["eyes"] if front else None
    )
    mapping = base / "detail" / f"{i}.npz"
    digest = hashlib.sha256(mapping.read_bytes()).hexdigest()
    with np.load(mapping) as m:
        labels = m["labels"]
        source = str(m["source"])

    def dist(binary):
        return cv2.distanceTransform(binary.astype("uint8"), cv2.DIST_L2, 5)

    valid = np.isin(labels, [1, 2])
    safe = dist(valid)
    glasses = dist(labels != 3)
    pix = interpolate(data, geo["ix"], geo["weights"])
    uv = pix[:, :2]
    crop = uv @ A[:, :2].T + A[:, 2]
    colors = sample(rgb.astype("f"), uv)
    light = ramp(colors.max(1), 255, 237) * ramp(colors.mean(1), 25, 65)
    visibility = ramp(sample(depth, pix[:, 2:4]) - pix[:, 4], -0.065, -0.010)
    w = visibility * ramp(pix[:, 5], 0.15, 0.88) * ramp(sample(safe, crop), 1, 10)
    w *= light * ramp(sample(glasses, crop), 7, 18)
    R = fit["R"][i].astype("f")
    n = geo["n"]
    pred = []
    agreement = []
    for name in ["pixel3dmm-normals", "sapiens"]:
        a = read(measured, name, i, source, digest)[0].astype("f")
        if a.shape[:2] != (512, 512):
            a = cv2.resize(a, (512, 512))
        # Normals in CV camera axes, then back to the common head frame.
        vec = unit(sample(a, crop) * np.array([1, -1, -1], "f")) @ R
        score = (vec * n).sum(1)
        if (w > 0.3).sum() < 800 or np.median(score[w > 0.3]) < 0.74:
            raise ValueError(f"Poor normal alignment in {name}, view {i}")
        pred.append(vec)
        agreement.append(float(np.median(score[w > 0.3])))
    pixel, sapiens = pred
    match = (pixel * sapiens).sum(1)
    est = unit(pixel * 0.65 + sapiens * 0.35)
    weight = w * ramp(match, 0.78, 0.978) * ramp((n * est).sum(1), 0.76, 0.97)
    stats = {
        "coverage": int((w > 0.3).sum()),
        "median_cosines": agreement,
        "pair_cosine": float(np.median(match[w > 0.3])),
    }
    print(i, stats, flush=True)
    return {"rgb": colors, "weight": w, "normal": est, "trust": weight}, stats


def capture(base, portrait, template, measurements, atlas, out, train):
    if out.exists():
        raise FileExistsError(out)
    info = json.loads((portrait / "selection.json").read_bytes())
    check = info["development"]
    if (
        len(train) < 3
        or len(set(train + check)) != len(train + check)
        or not set(train).issubset(info["fit"])
        or not check
    ):
        raise ValueError("Need distinct fitting and development images")
    with np.load(base / "shared" / "fit.npz") as data:
        fit = dict(data)
    if min(train) < 0 or max(train) >= len(fit["weight"]) or min(check) < len(fit["weight"]):
        raise ValueError("Invalid split")
    g = groups(fit, train)
    if set(g.values()) & set(groups(fit, check).values()):
        raise ValueError("Shared capture across splits")
    with np.load(portrait / "shape.npz") as data:
        s = dict(data)
    with np.load(template / "bindings.npz") as binding:
        anchors = bind(binding, s["v"])
    target, _ = landmark_fit(fit, train)
    uv = pack(s["uv"])
    if not np.array_equal(uv, np.load(atlas / "portrait-uv.npy")):
        raise ValueError("UV mismatch")
    img = cv2.imread(str(atlas / "portrait-color.png"))
    if img is None or img.shape[0] != img.shape[1]:
        raise ValueError("Missing parent texture")
    size = img.shape[0]
    geo = surface(s["v"], s["q"], uv, min(2048, size))
    print("Chart", geo["mask"].shape, geo["mask"].sum(), geo["origin"], flush=True)
    y, x = np.nonzero(geo["mask"])
    coords = (np.stack([x, y], 1) + geo["origin"] + 0.5) * (size / geo["size"]) - 0.5
    parent = sample(img[:, :, ::-1].astype("f"), coords)
    out.mkdir(parents=True)
    np.savez(out / "surface.npz", **geo, prior=parent, parent_size=size)
    report = {"train": train, "check": check, "views": {}}
    for i in train + check:
        row, stats = observe(i, fit, base, measurements, s, anchors, target, geo, i == train[0])
        np.savez(out / f"{i}.npz", **row)
        stats["repeat"] = sum(g[i] == k for k in g.values()) if i in g else 1
        report["views"][i] = stats
    (out / "capture.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["base", "portrait", "template", "measurements", "atlas", "out"]:
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--train", type=int, nargs="+", required=True)
    capture(**vars(p.parse_args()))
