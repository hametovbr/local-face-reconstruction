"""Compare projected color and diffuse estimates on a frozen fit."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def raster(v, tri, h):
    # Orthographic face patch, nearest surface only.
    depth = np.full((h, h), -np.inf)
    ids = np.full((h, h), -1)
    weights = np.zeros((h, h, 3))
    xy = (v[:, :2] * [1, -1.0] + 1.3) * (h - 1) / 2.6
    for i, t in enumerate(tri):
        p = xy[t]
        if v[t, 2].max() < 0.22:
            continue
        x, y = np.maximum(0, np.floor(p.min(0)).astype(int))
        r, s = np.minimum(h, np.ceil(p.max(0)).astype(int) + 1)
        if x >= r or y >= s:
            continue
        mat = np.vstack([p.T, np.ones(3)])
        if abs(np.linalg.det(mat)) < 1e-8:
            continue
        b, a = np.mgrid[y:s, x:r].reshape(2, -1)
        w = (np.linalg.inv(mat) @ np.array([a, b, np.ones(len(a))])).T
        z = w @ v[t, 2]
        ok = (w.min(1) >= -1e-7) & (depth[b, a] < z)
        ix = b[ok], a[ok]
        depth[ix] = z[ok]
        ids[ix] = i
        weights[ix] = w[ok]
    mask = (depth > 0.25) & (ids >= 0)
    return mask, tri[ids[mask]], weights[mask]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def sample(v, tri, t, w, R, trans, f, size, path):
    p = v @ R.T + trans
    i, j, k = tri.T
    normal = np.zeros_like(p)
    face = np.cross(p[j] - p[i], p[k] - p[i])
    for idx in tri.T:
        np.add.at(normal, idx, face)

    def interp(a):
        return np.einsum("ij,ijk->ik", w, a[t])

    point = interp(p)
    norm = unit(interp(unit(normal)))
    cos = (norm * unit(-point)).sum(1)
    uv = point[:, :2] / point[:, 2:] * f + size / 2
    img = cv2.imread(str(path))
    if img is None or tuple(img.shape[1::-1]) != tuple(size):
        raise ValueError("Invalid source")
    color = (
        np.concatenate(
            [
                cv2.remap(img, chunk[:, None], None, cv2.INTER_LINEAR)[:, 0]
                for chunk in np.array_split(uv.astype("f"), 1 + len(uv) // 30000)
            ]
        )
        / 255.0
    )
    linear = np.where(color < 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    grid = np.rint((uv - size / 2) * np.median(point[:, 2]) / f * 200).astype(int)
    _, ids = np.unique(grid, axis=0, return_inverse=True)
    ids = ids.ravel()
    depth = np.full(len(ids), np.inf)
    np.minimum.at(depth, ids, point[:, 2])
    ok = (point[:, 2] < depth[ids] + 0.025) & (uv > 1).all(1) & (uv < size - 2).all(1)
    return linear, np.clip((cos - 0.25) / 0.75, 0, 1) ** 2 * ok, norm


def light(c, a, n, w):
    # Regularized first order spherical harmonics per channel in linear RGB.
    X = np.column_stack([np.ones(len(n)), n])
    coeff = []
    for channel in range(3):
        design = X * a[:, channel, None]
        lhs = design.T * w
        coeff.append(
            np.linalg.solve(
                lhs @ design + np.diag([0.01, 1, 1, 1]), lhs @ c[:, channel] + [0.01, 0, 0, 0]
            )
        )
    return np.clip(X @ np.array(coeff).T, 0.25, 3), coeff


def fuse(colors, weights, lights):
    return (colors * weights[:, :, None] * lights).sum(0) / np.maximum(
        (weights[:, :, None] * lights**2).sum(0), 1e-9
    )


def compare(d, out):
    v = d["vertices"]
    q = d["faces"]
    tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    mask, t, w = raster(v, tri, 512)
    n = len(d["weight"])
    samples = []
    for e, R, tr, f, s, path in zip(
        d["expression"], d["R"], d["t"], d["focal"], d["size"], d["paths"], strict=True
    ):
        samples.append(
            sample(v + np.einsum("ijk,j->ik", d["basis"], e), tri, t, w, R, tr, f, s, path)
        )
    c, u, N = map(np.stack, zip(*samples, strict=True))
    weights = u[:n] * d["weight"][:, None]
    valid = (weights > 0.02).sum(0) >= 3
    if not valid.any():
        raise ValueError("Insufficient coverage")
    L = np.ones_like(c[:n])
    direct = fuse(c[:n], weights, L)
    albedo = direct.copy()
    for _ in range(4):
        coeff = []
        for i in range(n):
            L[i], coef = light(c[i], albedo, N[i], weights[i] * valid)
            coeff.append(coef)
        albedo = fuse(c[:n], weights, L)
    np.savez(
        out / "lighting.npz",
        coefficients=coeff,
        mask=mask,
        valid=valid,
        direct=direct,
        diffuse=albedo,
    )
    report = {}
    for name, a in [("direct", direct), ("diffuse", albedo)]:
        img = np.zeros((*mask.shape, 4), np.uint8)
        rgb = np.clip(a, 0, 1)
        rgb = np.where(rgb < 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        img[mask] = np.column_stack([rgb * 255, valid * 255]).astype("uint8")
        img[img[:, :, 3] == 0] = 0
        cv2.imwrite(str(out / (name + ".png")), img)
        scores = []
        y, x = np.where(mask)
        train = (x // 24 + y // 24) % 2 == 0
        for i in range(n, len(c)):
            use = valid & (u[i] > 0.15)
            test = use & ~train
            if min(test.sum(), (train & use).sum()) < 100:
                raise ValueError("Insufficient overlap")
            illum, _ = light(c[i], a, N[i], u[i] * train * use)
            scores.append(float(np.abs(c[i] - a * illum)[test].mean()))
        report[name] = scores
        (out / (name + ".mtl")).write_text(f"newmtl skin\nKd 1 1 1\nmap_Kd {name}.png\n")
        with (out / (name + ".obj")).open("w") as stream:
            stream.write(f"mtllib {name}.mtl\nusemtl skin\n")
            np.savetxt(stream, v, fmt="v %.8f %.8f %.8f")
            np.savetxt(stream, v[:, :2] / 2.6 + 0.5, fmt="vt %.8f %.8f")
            stream.write("vt 0 0\n")
            for face in q:
                if v[face, 2].min() < 0.25:
                    stream.write("f " + " ".join(f"{j + 1}/{len(v) + 1}" for j in face) + "\n")
                    continue
                stream.write("f " + " ".join(f"{j + 1}/{j + 1}" for j in face) + "\n")
    print(report)
    (out / "color.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    out = p.parse_args().folder
    with np.load(out / "fit.npz") as data:
        compare(data, out)
