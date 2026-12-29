"""Neutral multi-view proportions on a smooth cage. No reference scene is read."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anatomy import centers
from detail_fit import smooth, split


def landmark_fit(fit, ids):
    xy = np.stack(
        [
            np.asarray(json.loads(Path(fit["paths"][i]).with_suffix(".json").read_bytes()))
            for i in ids
        ]
    )
    R = fit["R"][ids]
    t = fit["t"][ids]
    uv = (xy - fit["size"][ids, None] / 2) / fit["focal"][ids, None, None]
    A = R[:, None, :2] - uv[:, :, :, None] * R[:, None, 2:3]
    rhs = uv * t[:, None, 2:] - t[:, None, :2]
    w = np.ones(uv.shape[:2])
    for _ in range(6):
        gram = np.einsum("nkij,nkil,nk->kjl", A, A, w)
        val = np.einsum("nkij,nki,nk->kj", A, rhs, w)
        x = np.linalg.solve(gram, val[:, :, None]).squeeze(2)
        r = np.linalg.norm(np.einsum("nkij,kj->nki", A, x) - rhs, axis=2)
        w = np.minimum(1, 0.018 / np.maximum(r, 0.0001))
    return x, np.median(r, axis=0)


def cc(v, q, uv):
    """Catmull-Clark with the edge and face order of the stored linear split."""
    sub, tex, linear = split(q, uv, v)
    n = len(v)
    order = sub.reshape(-1, 4, 4)[:, :, 1].ravel()
    face = v[q].mean(1)
    count = np.bincount(order, minlength=len(linear))
    sums = np.zeros_like(linear)
    np.add.at(sums, order, np.repeat(face, 4, axis=0))
    inner = count == 2
    new = linear.copy()
    new[inner] = 0.5 * linear[inner] + 0.25 * sums[inner]
    idx = q.ravel()
    degree = np.bincount(idx)
    fa = np.zeros_like(v)
    mid = np.zeros_like(v)
    np.add.at(fa, idx, np.repeat(face, 4, axis=0))
    np.add.at(mid, idx, linear[order])
    k = degree[:, None]
    new[:n] = (fa + 2 * mid) / (k * k) + (1 - 3 / k) * v
    boundary = count[order] == 1
    i, j = idx[boundary], np.roll(q, -1, 1).ravel()[boundary]
    sides = np.zeros_like(v)
    np.add.at(sides, i, v[j])
    np.add.at(sides, j, v[i])
    new[i] = v[i] * 0.75 + sides[i] * 0.125
    return new, sub, tex


def bind(b, v):
    return (v[b["anchors"]] * b["barycentric"][:, :, None]).sum(1)


def cage(b, amount, targets, noise, volume=1.0):
    v = b["vertices"].copy()
    offset = b["morph"] - np.median(b["morph"], axis=0)
    v += amount * offset
    # Fit broad, smooth shape only. Never pull the inner mouth through the lips.
    fixed = bind(b, b["vertices"])
    ref = bind(b, v)
    mask = (fixed[:, 2] > 0.18) & (noise < 0.05)
    mask &= ~((abs(fixed[:, 0]) < 0.37) & (fixed[:, 2] < 0.57))
    # Eye socket hits and the inner oral cavity give unreliable depth.
    mask &= ~((abs(fixed[:, 0]) < 0.5) & (abs(fixed[:, 1] - 0.06) < 0.11) & (fixed[:, 2] < 0.69))
    if mask.sum() < 200:
        raise ValueError("Too few consistent landmarks")
    p = ref[mask]
    goal = targets[mask]
    delta = np.clip(goal - p, -0.128, 0.128)
    reg = 0.25 + (noise[mask] / 0.025) ** 2
    length = 0.225

    def kernel(a):
        return np.exp(-0.5 * (cdist(a, p) / length) ** 2)

    K = kernel(p)
    coeff = np.column_stack(
        [
            np.linalg.solve(K + np.diag(reg * (1 if axis < 2 else 1.8)), delta[:, axis])
            for axis in range(3)
        ]
    )
    # Keep depths near the contour less sensitive to switching silhouettes.
    motion = kernel(v) @ coeff
    motion[:, 2] *= 0.48 + 0.52 * np.clip((v[:, 2] - 0.26) / 0.46, 0, 1)
    # Landmarks on moving jaw contours give poor estimates of resting depth.
    # Retain more of the prior below the lip line, especially away from the face.
    x, y, z = v.T
    lower = np.clip((-0.55 - y) / 0.35, 0, 1)
    lower = lower**2 * (3 - 2 * lower)
    # A closed seam has very little parallax. Dampen vertical expression
    # leakage while preserving the separately measured span of the mouth.
    seam = np.exp(-((x / 0.28) ** 2) - ((y + 0.62) / 0.12) ** 2)
    bottom = np.exp(-((x / 0.235) ** 2) - ((y + 0.71) / 0.095) ** 2)
    motion[:, 1] *= (1 - 0.60 * lower) * (1 - 0.32 * seam)
    # Jawline landmarks move with the silhouette. Midline chin observations
    # are less ambiguous. Keep the prior along the seam and the nose ridge.
    chin = np.exp(-((x / 0.175) ** 2) - ((y + 0.915) / 0.18) ** 2)
    ridge = np.exp(-((x / 0.11) ** 2) - ((y + 0.34) / 0.16) ** 2)
    motion[:, 2] *= (
        (1 - 0.69 * lower * (1 - chin)) * (1 - 0.90 * np.maximum(seam, bottom)) * (1 - 0.62 * ridge)
    )
    # Estimate a small compensating roll for the lost volume when
    # neutral corners are closer together. Never infer it from open mouths.
    span = np.linalg.norm(ref[61] - ref[291])
    narrowing = span - np.linalg.norm(targets[61] - targets[291])
    roll = np.clip(narrowing * 0.30, -0.012, 0.018)
    aperture = np.linalg.norm(targets[13] - targets[14]) / span
    influence = np.exp(-((x / 0.33) ** 2) - ((y + 0.615) / 0.123) ** 2)
    motion[:, 2] += volume * roll * influence * np.clip(1 - aperture / 0.05, 0, 1)
    motion *= np.clip((z + 0.08) / 0.32, 0, 1)[:, None]
    result = v + motion
    result[b["neck"], 1] = -1.30
    return result


def broad_score(base, rdf):
    x, y, z = base.T
    valid = (z > 0.32) & (y < 0.36) & (y > -0.98) & (abs(x) < 0.68)
    surface = base[valid]
    d = cKDTree(rdf).query(surface)[0]
    return float(np.mean(np.minimum(d, 0.08)))


def relax(W, field, steps):
    for _ in range(steps):
        field = (field + W @ field) * 0.5
    return field


def fit_sockets(v, target):
    """Fit globes to the openings and smoothly expand the inner socket where needed."""
    eyes = centers(v)
    result = v.copy()
    for i, ids in enumerate(([33, 133, 159, 145], [362, 263, 386, 374])):
        p = target[ids]
        c = eyes[i, :3]
        # Center the gaze using both corners, retaining independently fitted opening heights.
        c[:2] = 0.55 * c[:2] + 0.45 * p.mean(0)[:2]
        c[2] += 0.006
        radius = np.clip(np.linalg.norm(p[0] - p[1]) * 0.51, 0.119, 0.139)
        radius = np.clip(radius, eyes[i, 3], eyes[i, 3] + 0.021)
        ray = result - c
        length = np.linalg.norm(ray, axis=1)
        gap = radius + 0.0015 - length
        # A smooth positive part avoids creases in the orbit wall.
        delta = np.logaddexp(0, gap / 0.006) * 0.006
        result += ray * (delta / np.maximum(length, 1e-8))[:, None]
        eyes[i, 3] = radius
    return result, eyes


def check_faces(before, after, q):
    score = 1.0
    for j in range(4):
        a, b, c = q[:, [j, (j + 1) % 4, (j + 2) % 4]].T
        prior = np.cross(before[b] - before[a], before[c] - before[a])
        post = np.cross(after[b] - after[a], after[c] - after[a])
        ratio = (prior * post).sum(1) / np.maximum((prior**2).sum(1), 1e-20)
        score = min(score, float(ratio.min()))
    return score


def build(b, fit, ids, candidate, dense, rdf):
    target, noise = landmark_fit(fit, ids)
    choices = []
    for amount in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = cage(b, amount, target, noise)
        choices.append((broad_score(v, rdf), amount, v))
    _, amount, v = min(choices, key=lambda a: a[0])
    raw = b["vertices"] + amount * (b["morph"] - np.median(b["morph"], axis=0))
    raw[b["neck"], 1] = -1.30
    no_roll = cage(b, amount, target, noise, volume=0.0)
    q, uv = b["faces"], b["uv"]
    for _ in range(2):
        no_roll, _, _ = cc(no_roll, q, uv)
        raw, _, _ = cc(raw, q, uv)
        v, q, uv = cc(v, q, uv)
    if not np.array_equal(q, dense["q"]):
        raise ValueError("Dense topology mismatch")
    W = smooth(q, len(v))
    x, y, z = v.T
    # Preserve the measured detail layers away from occlusion and cavity boundaries.
    field = candidate["v"] - dense["v"]
    shade = relax(W, field, 18)
    depth = shade * 0.48 + (field - shade) * 0.13
    mouth = np.exp(-(((y + 0.57) / 0.155) ** 2) - (x / 0.325) ** 2)
    lids = np.exp(-(((y - 0.075) / 0.105) ** 2) - ((abs(x) - 0.29) / 0.19) ** 2)
    nose = np.exp(-(((y + 0.295) / 0.18) ** 2) - (x / 0.19) ** 2)
    protect = np.maximum.reduce([mouth, lids, nose])
    depth *= ((1 - protect) ** 2 * np.clip((z - 0.4) / 0.28, 0, 1))[:, None]
    # Use the established eyelid adjustment with limited support.
    refined = v + depth + candidate["local"] * (0.45 * lids[:, None])
    final, eyes = fit_sockets(refined, target)
    ratios = [check_faces(lhs, rhs, q) for lhs, rhs in [(raw, v), (v, refined), (refined, final)]]
    return (
        final,
        eyes,
        raw,
        no_roll,
        v,
        refined,
        {
            "area_checks": ratios,
            "basis_scores": [c[0] for c in choices],
            "basis": amount,
            "median_ray_residual": float(np.median(noise)),
            "fit_views": len(ids),
            "neutral_width": float(np.linalg.norm(target[61] - target[291])),
        },
    )


def run(template, base, folder):
    with (
        np.load(template / "bindings.npz") as b,
        np.load(base / "shared/fit.npz") as f,
        np.load(folder / "candidate.npz") as a,
        np.load(base / "detail/detail.npz") as d,
    ):
        ids = json.loads((folder / "selection.json").read_bytes())["fit"]
        if not ids or min(ids) < 0 or max(ids) >= len(f["weight"]):
            raise ValueError("Invalid fit selection")
        rdf = np.loadtxt(folder / "independent.obj", comments="f", usecols=(1, 2, 3))[
            :, [0, 2, 1]
        ] * [1, 1, -1]
        result, eyes, raw, no_roll, neutral, detail, report = build(b, f, ids, a, d, rdf)

        if not np.isfinite(result).all():
            raise ValueError("Nonfinite result")
        np.savez(
            folder / "shape.npz",
            v=result,
            basis=raw,
            proportions=no_roll,
            neutral=neutral,
            detail=detail,
            q=d["q"],
            eyes=eyes,
            uv=d["uv"],
            color=d["color"],
        )
        (folder / "shape.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(report, eyes)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
