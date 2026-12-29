"""Compare full head silhouettes in calibrated cameras."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_portrait import ramp, sample
from refine_contours import camera, check_faces, project
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ANGLES = np.arange(-98, 99, 2)


def rays(params, angles=ANGLES):
    # A head-centred origin allows both sides to use the same angular grid.
    center = project(np.array([[0, 0.224, -0.095]]), *params)[0][0]
    axis = project(np.array([[0, 0.58, -0.095]]), *params)[0][0] - center
    if np.linalg.norm(axis) < 1e-8:
        raise ValueError("Degenerate head axis")
    axis /= np.linalg.norm(axis)
    rotate = np.array([-axis[1], axis[0]])
    a = np.deg2rad(angles)[:, None]
    return center, np.cos(a) * axis + np.sin(a) * rotate


def contour(v, q, params):
    # Intersect radial lines with apparent mesh edges analytically. Both
    # sides of a concave region may be hit. Keep the outside boundary.
    uv = project(v, *params)[0]
    center, directions = rays(params)
    poly = uv[q]
    a, b, c, d = poly.transpose(1, 0, 2)
    cross = (c - a)[:, 0] * (d - b)[:, 1] - (c - a)[:, 1] * (d - b)[:, 0]
    edge = q[cross < 0]
    # Only use edges bounding a front-facing patch.
    e = np.stack([edge, np.roll(edge, 1, axis=1)], axis=-1).reshape(-1, 2).astype(np.int64)
    keys = e.min(axis=1) * np.int64(len(v)) + e.max(axis=1)
    _, rows, count = np.unique(keys, return_index=True, return_counts=True)
    e = e[rows[count == 1]]
    if len(e) == 0:
        raise ValueError("No visible mesh edges")
    lines = uv[e] - center
    normal = directions[:, ::-1] * [1, -1]
    across = lines @ normal.T
    along = lines @ directions.T
    da, db = across[:, 0], across[:, 1]
    rel = da / np.where(np.abs(da - db) > 1e-10, da - db, 1)
    dist = along[:, 0] * (1 - rel) + along[:, 1] * rel
    dist[(rel < 0) | (rel > 1) | (np.abs(da - db) < 1e-10)] = -np.inf
    amax = dist.argmax(axis=0)
    k = np.arange(len(directions))
    loc = e[amax]
    f = rel[amax, k, None]
    return dist[amax, k], v[loc[:, 0]] * (1 - f) + v[loc[:, 1]] * f


def observe(A, labels, params):
    c, d = rays(params)
    B = A[0, 0]
    offsets = np.arange(0, 320, 0.5)
    pts = (c * B + A[:, 2]) + d[:, None, :] * offsets[None, :, None]
    # Keep the head component and drop ears, earrings, neck and clothes.
    mask = np.isin(labels, [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13]).astype("uint8")
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        raise ValueError("No visible head")
    mask = ids == (stats[1:, cv2.CC_STAT_AREA].argmax() + 1)
    flat = pts.reshape(-1, 2)
    hit = sample(mask.astype("f"), flat).reshape(pts.shape[:2]) > 0.5
    k = len(offsets) - 1 - np.argmax(hit[:, ::-1], axis=1)
    distance = offsets[k] / B
    point = c + d * distance[:, None]
    endpoint = point * B + A[:, 2]
    keep = (point > 3).all(1) & (point < 2 * params[3] - 3).all(1) & (k > 80)
    keep &= hit.any(axis=1) & (k < len(offsets) - 1)
    keep &= (endpoint > 2).all(1) & (endpoint < np.array(labels.shape[::-1]) - 3).all(1)
    hair = sample((labels == 13).astype("f"), point * B + A[:, 2] - d * 4)
    return distance, keep, hair


NAMES = ("temple", "parietal", "vault", "crown_slope", "forehead", "upper_occiput", "occiput")
LIMIT = np.array([0.066, 0.061, 0.054, 0.042, 0.044, 0.052, 0.037])
PRIOR = np.array([0.047, 0.042, 0.030, 0.024, 0.027, 0.023, 0.018])


def pinnae(v):
    x, y, z = v.T
    return (abs(x) > 0.739) & (y < 0.192) & (y > -0.424) & (z < 0.074) & (z > -0.355)


def modes(v, anchors, eyes):
    # The fields are bilateral. They retain the existing asymmetry and reach
    # zero at the ear roots, eyes, brows, jaw and neck.
    x, y, z = v.T
    dist = cKDTree(anchors).query(v)[0]
    # Use a broad, smooth transition above the ears. A pointwise falloff
    # immediately around the helix can imprint its outline on the temple.
    top = ramp(y, 0.154, 0.443)
    sides = ramp(z, 0.08, 0.51) + ramp(z, -0.359, -0.78)
    safe = (top + (1 - top) * sides) * ramp(dist, 0.014, 0.132)
    for eye in eyes:
        safe *= ramp(np.linalg.norm(v - eye[:3], axis=1), 0.266, 0.405)
    safe *= ramp(y, -0.54, -0.055)
    side = ramp(abs(x), 0.187, 0.829) * np.sign(x)
    temple = side * ramp(y, -0.213, 0.246) * ramp(z, 0.753, 0.398)
    high = ramp(y, 0.376, 0.826)
    roof = ramp(y, 0.478, 1.115)
    back = ramp(-z, 0.265, 1.035)
    rear = ramp(y, 0.095, 0.771)
    basis = np.zeros((len(v), 3, len(NAMES)))
    basis[:, 0, 0] = temple * (1 - high)
    basis[:, 0, 1] = side * high
    basis[:, 1, 2] = roof
    basis[:, 1, 3] = roof * np.clip((z + 0.07) / 0.648, -1.0, 1.0)
    basis[:, 2, 4] = ramp(y, 0.22, 0.883) * ramp(z, 0.191, 0.898)
    basis[:, 2, 5] = -back * rear
    basis[:, 2, 6] = -back * (1 - rear)
    return basis * safe[:, None, None]


def sample_view(v, q, f, i, folder, anchors, eyes):
    with np.load(folder / f"{i}.npz") as det:
        if str(det["source"]) != Path(f["paths"][i]).stem:
            raise ValueError("Wrong head segmentation")
        params = camera(f, i)
        screen = project(v[v[:, 1] > -1.04], *params)[0]
        if det["screen"].shape != screen.shape or not np.allclose(det["screen"], screen):
            raise ValueError("Stale head mask for this camera or mesh")
        obs = [
            observe(matrix, labels, params)
            for matrix, labels in zip(det["A"], det["labels"], strict=True)
        ]
    scale = params[1][2] / params[2]
    first, second = obs
    observed = (first[0] + second[0]) * 0.5
    spread = abs(first[0] - second[0]) * scale
    hair = (first[2] + second[2]) * 0.5
    valid = first[1] & second[1] & (spread < 0.048) & (abs(ANGLES) <= 88)
    keep = q[~pinnae(v)[q].any(1)]
    radius, xyz = contour(v, keep, params)
    if not np.all(np.isfinite(radius)):
        raise ValueError("Incomplete mesh silhouette")
    # Only the upper contour is usable. Exclude lower rear sectors likely
    # to contain tied hair, and avoid using ears or the brow as scalp.
    _x, y, z = xyz.T
    valid &= (y > 0.206) & ~((z < -0.6) & (y < 0.486) & (hair > 0.4))
    valid &= ~((z > 0.72) & (y < 0.356))
    # A tight crop still has a thin visible layer above the skin. Do not
    # penalize the mesh for failing to reach the outermost hair pixels.
    allowance = hair * (0.016 + 0.014 * ramp(y, 0.45, 0.95))
    target = (observed - radius) * scale - allowance
    valid &= abs(target) < 0.149
    weight = 1 / (1 + (spread / 0.024) ** 2)
    weight *= 1 - 0.4 * hair
    weight *= 1 - 0.62 * ramp(-z, 0.54, 0.88)
    # Derivative of the ray intersection along the local contour normal.
    _, directions = rays(params)
    tangent = np.gradient(directions * radius[:, None], axis=0)
    normal = tangent[:, ::-1] * [1, -1]
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-8)
    cos = np.sum(normal * directions, axis=1)
    valid &= abs(cos) > 0.52
    normal /= np.where(abs(cos) > 0.52, cos, 1)[:, None]
    uv, p = project(xyz, *params)
    R, t, fl, center = params
    grad = np.column_stack([normal, -(normal * (uv - center)).sum(axis=1) / fl]) @ R
    mat = np.einsum("ni,nij->nj", grad, modes(xyz, anchors, eyes)) * t[2] / p[:, 2, None]
    # Nuisance terms model uncertainty in perspective at fixed facial
    # magnification, plus small translations. Never change the scene cameras.
    pivot = np.array([0.0, 0.04, 0.775]) @ R.T + t
    persp = ((uv - center) * normal).sum(axis=1) * (1 - pivot[2] / p[:, 2]) * scale
    nuisance = np.column_stack([persp * 0.28, normal * 0.019])
    return {
        "view": i,
        "params": params,
        "observed": observed,
        "valid": valid,
        "weight": weight,
        "scale": scale,
        "target": target,
        "allowance": allowance,
        "mat": mat,
        "nuisance": nuisance,
        "xyz": xyz,
    }


def solve(rows):
    n = len(NAMES)

    def cost(u):
        coef = u[:n]
        errors = [coef / PRIOR, (coef[[0, 5]] - coef[[1, 6]]) / 0.024]
        for j, r in enumerate(rows):
            free = u[n + 3 * j : n + 3 * j + 3]
            errors.append(free)
            ok = r["valid"]
            delta = (r["mat"] @ coef + r["nuisance"] @ free - r["target"])[ok]
            # Each exposure contributes a limited number of independent
            # measurements regardless of the resolution of its crop.
            robust = delta / 0.033
            soft = robust * np.sqrt(2 / (1 + np.sqrt(1 + robust**2)))
            errors.append(soft * np.sqrt(r["weight"][ok] * r["strength"] * 0.155))
        return np.concatenate(errors)

    bound = np.r_[LIMIT, np.full(3 * len(rows), 1.75)]
    return least_squares(cost, np.zeros_like(bound), bounds=(-bound, bound), ftol=1.0e-9).x


def groups(fit, ids):
    view_dir = Path(fit["paths"][ids[0]]).parent
    views = json.loads((view_dir / "views.json").read_bytes())["views"]
    mapping = {row["id"]: row["group"] for row in views}
    return {i: mapping[Path(fit["paths"][i]).stem] for i in ids}


def width_report(v):
    x, y, z = v.T
    sides = (y > 0.205) & (y < 0.625)
    high = (y > 0.69) & (y < 0.79)
    rear = (y > -0.32) & (y < 0.78)
    above = (y > 0.238) & (y < 0.82)
    chin = (z > 0.68) & (abs(x) < 0.17)
    return {
        "temple_span": float(np.ptp(x[sides])),
        "parietal_span": float(np.ptp(x[high])),
        "chin_to_crown": float(y.max() - y[chin].min()),
        "forehead_to_occiput": float(z[above].max() - z[rear].min()),
        "crown_elevation": float(y.max()),
        "crown_depth": float(np.median(z[y > y.max() - 0.012])),
    }


def score(row, after, q):
    radius, _ = contour(after, q, row["params"])
    ok = row["valid"]
    if not np.all(np.isfinite(radius[ok])):
        raise ValueError("Incomplete fitted silhouette")
    change = (row["observed"] - radius) * row["scale"] - row["allowance"]

    def stats(error):
        px = error[ok] / row["scale"]
        return {
            "error_px": float(np.mean(abs(px))),
            "p90_px": float(np.quantile(abs(px), 0.9)),
            "outer_error_px": float(np.mean(abs(px + row["allowance"][ok] / row["scale"]))),
        }

    return {"rays": int(ok.sum()), "before": stats(row["target"]), "after": stats(change)}


def analyze(base, portrait, masks, out, train, check):
    ids = train + check
    if out.exists():
        raise FileExistsError(out)
    with np.load(base / "shared" / "fit.npz") as data:
        fit = dict(data)
    if (
        len(train) < 4
        or not check
        or len(set(ids)) != len(ids)
        or min(ids) < 0
        or max(ids) >= len(fit["weight"])
    ):
        raise ValueError("Choose distinct fitting views for training and review")
    group = groups(fit, ids)
    if {group[i] for i in train} & {group[i] for i in check}:
        raise ValueError("Keep each capture group on one side of the split")
    with np.load(portrait / "shape.npz") as data:
        s = dict(data)
    if "pre_skull" in s:
        raise ValueError("Choose the parent portrait before the cranial adjustment")
    v, q = s["v"], s["q"]
    pin = pinnae(v) | (s["ear_layer"] != s["lower"]).any(axis=1)
    anchors = v[pin]
    basis = modes(v, anchors, s["eyes"])
    rows = []
    for i in ids:
        r = sample_view(v, q, fit, i, masks, anchors, s["eyes"])
        if r["valid"].sum() < 35:
            raise ValueError(f"Too little scalp visible in camera {i}")
        r["strength"] = 1 / sum(group[j] == group[i] for j in ids)
        rows.append(r)
    train_rows = rows[: len(train)]
    train_groups = {group[i] for i in train}
    if len(train_groups) < 3 or not any(abs(r["params"][0][2, 0]) < 0.23 for r in train_rows):
        raise ValueError("Need a frontal view and three capture groups")
    n = len(NAMES)
    coef = solve(train_rows)[:n]
    # Probe stability by leaving each capture group out in turn. Never
    # optimize the shape using the check silhouettes.
    sensitivity = []
    for key in sorted(train_groups):
        keep = [r for r in train_rows if group[r["view"]] != key]
        sensitivity.append(solve(keep)[:n])
    after = v + basis @ coef
    if not np.array_equal(after[pin], v[pin]):
        raise ValueError("Changed protected ear vertices")
    orientation = [check_faces(origin, after, q) for origin in [v, s["initial"]]]
    if min(orientation) < 0.1 or not np.isfinite(after).all():
        raise ValueError("Unsafe skull deformation")
    quads = q[~pinnae(v)[q].any(axis=1)]
    report = {
        "train": train,
        "check": check,
        "train_groups": len(train_groups),
        "parameters": dict(zip(NAMES, coef.tolist(), strict=True)),
        "leave_group_out": np.array(sensitivity).tolist(),
        "before": width_report(v),
        "after": width_report(after),
        "orientation": orientation,
        "views": {r["view"]: score(r, after, quads) for r in rows},
    }
    print(report["parameters"], report["before"], report["after"], orientation, flush=True)
    for label, idx in [("train", train), ("check", check)]:
        summary = {
            step: float(np.mean([report["views"][i][step]["error_px"] for i in idx]))
            for step in ["before", "after"]
        }
        report[label + "_mean_px"] = summary
        print(label, summary, flush=True)
    out.mkdir(parents=True)
    np.savez(out / "shape.npz", **dict(s, pre_skull=v, v=after))
    (out / "selection.json").write_bytes((portrait / "selection.json").read_bytes())
    (out / "skull.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["base", "portrait", "masks", "out"]:
        p.add_argument("--" + arg, required=True, type=Path)
    for arg in ["train", "check"]:
        p.add_argument("--" + arg, nargs="+", required=True, type=int)
    analyze(**vars(p.parse_args()))
