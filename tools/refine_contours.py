"""Fit visible eye apertures, ear contours and the lower face on a separate neutral portrait."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_portrait import align_lids, bind, landmark_fit, project, ramp
from proportions import check_faces

RINGS = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382),
)
JAW = [136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365]
SAMPLES = np.linspace(0, 1, 25)


def camera(fit, i):
    return fit["R"][i], fit["t"][i], fit["focal"][i], fit["size"][i] / 2


def points(fit, i):
    return np.array(json.loads(Path(fit["paths"][i]).with_suffix(".json").read_bytes()))


def boundaries(v, q, eyes, fit, i):
    params = camera(fit, i)
    obs = points(fit, i)
    xy, p = project(v, *params)
    # Restrict the depth pass to the face in front of the orbit walls.
    patch = (abs(v[:, 1] - 0.07) < 0.32) & (v[:, 2] > 0.37)
    visible = align_lids(xy.copy(), xy, p, q[patch[q].any(1)], eyes, obs, params)
    predicted = []
    observed = []
    for (axis, lo, hi, _, _), ring in zip(visible, RINGS, strict=True):
        trace = obs[list(ring)]
        curves = (trace[:9], trace[[0, 15, 14, 13, 12, 11, 10, 9, 8]])
        x = axis[0] + SAMPLES * (axis[-1] - axis[0])
        u = trace[0, 0] + SAMPLES * (trace[8, 0] - trace[0, 0])
        predicted.append([np.column_stack([x, np.interp(x, axis, y)]) for y in [lo, hi]])
        observed.append([np.column_stack([u, np.interp(u, *curve.T)]) for curve in curves])
    return visible, np.array(predicted), np.array(observed)


def offsets(eyes, fit, i, curves):
    # Convert residuals in the individual cameras to the neutral XY plane.
    _, src, dst = curves
    R, t, f, center = camera(fit, i)
    camera_space = eyes[:, :3] @ R.T + t
    offsets = []
    for j in range(len(eyes)):
        uv = (src[j] - center) / f
        jac = R[:2, :2] - uv[:, :, :, None] * R[2, :2]
        flow = (dst[j] - src[j]) * (camera_space[j, 2] - 0.7 * eyes[j, 3]) / f
        offsets.append(np.linalg.solve(jac, flow[..., None])[..., 0])
    return np.array(offsets)


def fit_eyes(v, eyes, fit, train, curves):
    corrections = np.stack([offsets(eyes, fit, i, curves[i]) for i in train])
    change = gaussian_filter1d(np.median(corrections, axis=0), 2, axis=2)
    # The lacrimal caruncle is part of the landmark polygon. The visible
    # sphere stops short of it. Limit the inward pull at the medial ends.
    for j in range(2):
        medial = SAMPLES if j == 0 else 1 - SAMPLES
        change[j, :, :, 0] *= 1 - 0.40 * ramp(medial, 0.25, 1)
        change[j, 0, :, 1] *= 1.09
    reference = min(train, key=lambda i: np.linalg.norm(fit["R"][i] - np.diag([1, -1, -1])))
    xy = project(v, *camera(fit, reference))[0]
    moved = v.copy()
    new = eyes.copy()
    for j, (center, shift) in enumerate(zip(eyes, change, strict=True)):
        c, r = center[:3], center[3]
        delta = v - c
        length = np.linalg.norm(delta, axis=1)
        support = ramp(length, 0.309, 0.155) * ramp(abs(v[:, 0]), 0.038, 0.141)
        keep = support > 0
        delta = delta[keep]
        radius = length[keep]
        axis, top, bottom = curves[reference][0][j][:3]
        x, y = xy[keep].T
        u = (x - axis[0]) / (axis[-1] - axis[0])
        up = np.interp(x, axis, top)
        down = np.interp(x, axis, bottom)
        span = np.max(bottom - top)
        mid = (up + down) * 0.5
        height = np.maximum((down - up) * 0.57, span * 0.33)
        lower = ramp(y, mid - height, mid + height)
        # Translate the globe less than the corners. The opening and the center
        # of the iris are independent in a neutral gaze.
        change_c = np.clip(shift[:, :, 0].mean() * 0.71, -0.021, 0.021)
        change_y = np.clip(shift[:, :, 1].mean() * 0.77, -0.018, 0.018)
        translation = np.array([change_c, change_y, 0])
        new[j, :3] += translation
        relative = np.zeros_like(delta)
        for k in (0, 1):
            high = np.interp(u, SAMPLES, shift[0, :, k])
            low = np.interp(u, SAMPLES, shift[1, :, k])
            relative[:, k] = (high + (low - high) * lower) - translation[k]
        weight = ramp(delta[:, 2], -0.018, 0.067) * ramp(abs(delta[:, 1]), 0.16, 0.071)
        weight *= ramp(abs(delta[:, 0]), 0.21, 0.124)
        # Slide near-sphere points on concentric shells. This keeps clearance
        # through both upper and lower folds, including the hidden socket.
        local = delta + relative * weight[:, None]
        factor = radius / np.linalg.norm(local, axis=1)
        local *= 1 + ((factor - 1) * ramp(radius, r + 0.046, r + 0.015))[:, None]
        moved[keep] += support[keep, None] * (local - delta + translation)
    return moved, new


def depth_gap(v, rdf, roi):
    patch = v[roi]
    d, idx = cKDTree(rdf[:, :2]).query(patch[:, :2], k=5)
    valid = d[:, -1] < 0.075
    if valid.sum() < 20:
        raise ValueError("Insufficient independent depth support")
    return float(np.median(np.median(rdf[idx[valid], 2], axis=1) - patch[valid, 2]))


def ear_taper(xy, side):
    """Measure outer-rim inset towards the lobe as a fraction of visible height."""
    if len(xy) < 24:
        return None
    top, bottom = np.quantile(xy[:, 1], [0.015, 0.99])
    if bottom <= top:
        return None
    h = (xy[:, 1] - top) / (bottom - top)
    # Stay away from the top and bottom extremes where small changes in
    # segmentation can move the outermost sample by several pixels.
    edges = []
    for y in (0.16, 0.78):
        band = xy[abs(h - y) < 0.09, 0] * side
        if len(band) < 12:
            return None
        edges.append(np.quantile(band, 0.98))
    return (edges[0] - edges[1]) / (bottom - top)


def ear_displacement(v, side, shift):
    """Apply a small, smooth correction in template space, preserving the helix."""
    x, y, z = v.T
    lateral = side * x
    width, upper, lower, taper = shift
    # Ear masks give extent, not the shape of the folds. Broad support lets
    # the whole upper rim rise together while leaving the scalp at rest.
    patch = (
        ramp(y, 0.245, 0.14)
        * ramp(y, -0.425, -0.36)
        * ramp(z, 0.022, -0.056)
        * ramp(z, -0.332, -0.273)
    )
    rim = patch * ramp(lateral, 0.735, 0.789)
    height = ramp(y, -0.363, 0.11)
    change = np.zeros_like(v)
    change[:, 1] = rim * (lower + (upper - lower) * height)
    # Frontal ear width is particularly sensitive to focal length. Distribute
    # its residual across the rim instead of pulling the apex out by itself.
    change[:, 0] = side * width * patch * ramp(lateral, 0.735, 0.87) * (0.48 + 0.52 * height)
    # The outer edge narrows below the helix. Let the lobe turn in gently
    # towards the cheek while keeping its medial attachment fixed.
    inward = taper * patch * ramp(lateral, 0.698, 0.832) * ramp(y, -0.038, -0.243)
    change[:, 0] -= side * inward
    change[:, 1] += 0.52 * inward * ramp(y, -0.173, -0.344)
    return change


def ear_observations(v, base, fit, ids):
    # The upper helix and the lobe are measured separately. Ignore truncated
    # regions and the far ear in three-quarter views.
    for i in ids:
        with np.load(base / "detail" / f"{i}.npz") as det:
            labels, A = det["labels"], det["A"]
            if str(det["source"]) != Path(fit["paths"][i]).stem:
                raise ValueError("Ear segmentation and camera do not match")
        y, x = np.nonzero(np.isin(labels, [8, 9]))
        xy = (np.column_stack([x, y]) - A[:, 2]) @ np.linalg.inv(A[:, :2]).T
        p = points(fit, i)
        R, t, f, center = camera(fit, i)
        projected, depth = project(v, R, t, f, center)
        for side in (-1, 1):
            patch = (v[:, 0] * side > 0.740) & (abs(v[:, 1] + 0.1) < 0.39)
            dst = xy[(xy[:, 0] - p[1, 0]) * side > 0]
            if len(dst) < 1200 or dst[:, 0].min() < 6 or dst[:, 0].max() > 2 * center[0] - 6:
                continue
            src = projected[patch]
            if R[0, 0] < 0.65 or dst[:, 1].min() < 6 or dst[:, 1].max() > 2 * center[1] - 6:
                continue
            observed, predicted = ear_taper(dst, side), ear_taper(src, side)
            if observed is None or predicted is None:
                continue
            inset = (observed - predicted) * np.ptp(src[:, 1]) / R[0, 0]
            scale = np.median(depth[patch, 2]) / f
            residual = (
                np.array(
                    [
                        (np.quantile(dst[:, 0] * side, 0.988) - (src[:, 0] * side).max()) / R[0, 0],
                        src[:, 1].min() - np.quantile(dst[:, 1], 0.01),
                        src[:, 1].max() - np.quantile(dst[:, 1], 0.99),
                        inset,
                    ]
                )
                * scale
            )
            if abs(residual[2]) < 0.08:
                yield i, side, patch, observed, predicted, residual


def ear_report(v, current, base, fit, ids):
    """Reuse the input vertex subset to compare taper at the same camera pose."""
    report = []
    for i, side, patch, observed, before, _ in ear_observations(v, base, fit, ids):
        projected, _ = project(current[patch], *camera(fit, i))
        after = ear_taper(projected, side)
        report.append(
            {"view": i, "side": side, "observed": observed, "before": before, "after": after}
        )
    return report


def fit_ears(v, base, fit, train):
    samples = [[], []]
    for _, side, _, _, _, residual in ear_observations(v, base, fit, train):
        samples[0 if side == -1 else 1].append(residual)
    result = v.copy()
    if min(map(len, samples)) == 0 or sum(map(len, samples)) < 4:
        return result, []
    typical = np.median(np.vstack(samples), axis=0)
    shifts = []
    for part, side in zip(samples, (-1, 1), strict=True):
        # A cropped far ear may contribute only one usable measurement.
        # Shrink that side towards the pooled median.
        w = 0.45 if len(part) > 1 else 0.16
        shift = (1 - w) * typical + w * np.median(part, axis=0)
        # Bound the motion in the fixed neutral template coordinate system.
        limited = np.clip(
            shift * [0.26, 0.61, 0.40, 0.92],
            [-0.021, -0.039, -0.011, -0.038],
            [0.021, 0.039, 0.011, 0.038],
        )
        shifts.append(limited.tolist())
        result += ear_displacement(v, side, limited)
    return result, shifts


def lower_face(v, anchors, target, rdf):
    # A matched landmark is reliable in image height at the chin. In depth,
    # use a robust local difference from the separate triangulation.
    x, y, z = v.T
    gap = depth_gap(v, rdf, (abs(x) < 0.185) & (abs(y + 0.84) < 0.067) & (z > 0.77))
    lip_gap = depth_gap(v, rdf, (abs(x) < 0.133) & (abs(y + 0.514) < 0.03) & (z > 0.965))
    lift = float(np.clip(np.median((target - anchors)[JAW[2:-2], 1]), -0.056, 0.056))
    side = [132, 58, 172, 397, 288, 361]
    width = float(np.clip(np.median(abs(target[side, 0]) - abs(anchors[side, 0])), -0.025, 0.025))
    mouth = [0, 14, 17, 61, 291]
    rise = float(np.clip(np.median((target - anchors)[mouth, 1]), -0.021, 0.021))
    chin = ramp(-y, 0.50, 0.96) * ramp(y, -1.30, -1.09) * ramp(z, 0.08, 0.56)
    under = ramp(-y, 0.45, 0.87) * ramp(z, 0.01, 0.77) * np.exp(-((x / 0.41) ** 2))
    jaw = np.exp(-(((abs(x) - 0.54) / 0.25) ** 2 + ((y + 0.56) / 0.31) ** 2)) * ramp(z, -0.15, 0.22)
    mouth = np.exp(-((x / 0.305) ** 4 + ((y + 0.581) / 0.131) ** 4)) * ramp(z, 0.49, 0.79)
    pout = np.exp(-((x / 0.22) ** 2 + ((y + 0.515) / 0.097) ** 2)) * ramp(z, 0.53, 0.89)
    moved = v.copy()
    moved[:, 1] += lift * chin + 0.61 * rise * mouth
    moved[:, 0] += 0.78 * width * jaw * np.tanh(x / 0.20)
    moved[:, 2] += (
        np.clip(0.48 * gap, -0.041, 0.041) * under + np.clip(0.32 * lip_gap, -0.02, 0.02) * pout
    )
    return moved, {
        "chin_lift": lift,
        "side": width,
        "lip_rise": rise,
        "chin_depth_gap": gap,
        "upper_lip_depth_gap": lip_gap,
    }


def errors(anchors, fit, curves, ids):
    report = {}
    for i in ids:
        obs = points(fit, i)
        _, src, dst = curves[i]
        scale = 200 / np.linalg.norm(obs[33] - obs[263])
        xy = project(anchors, *camera(fit, i))[0]
        vertical = abs(xy[JAW, 1] - obs[JAW, 1])
        lips = [61, 291, 0, 14, 17]
        delta = np.linalg.norm(src - dst, axis=-1) * scale
        report[i] = {
            "eyes": float(delta.mean()),
            "upper": float(delta[:, 0].mean()),
            "lower": float(delta[:, 1].mean()),
            "jaw": float(vertical.mean() * scale),
            "chin": float(vertical[5] * scale),
            "lips": float(np.linalg.norm(xy[lips] - obs[lips], axis=1).mean() * scale),
        }
    return report


def refine(base, portrait, template, independent, out, check, strength):
    selection = json.loads((portrait / "selection.json").read_bytes())
    ids = selection["fit"]
    train = [i for i in ids if i not in check]
    if (
        len(train) < 3
        or len(ids) != len(set(ids))
        or len(check) != len(set(check))
        or not set(check).issubset(ids)
    ):
        raise ValueError("Use distinct selected fit views")
    if json.loads((independent / "report.json").read_bytes())["ids"] != sorted(train):
        raise ValueError("Independent data must use the same fitting views")
    if not 0 < strength <= 1.2:
        raise ValueError("Invalid correction scale")
    fit = dict(np.load(base / "shared" / "fit.npz"))
    if min(ids) < 0 or max(ids) >= len(fit["weight"]):
        raise ValueError("Unknown camera")
    s = dict(np.load(portrait / "shape.npz"))
    v, q, eyes = s["v"], s["q"], s["eyes"]
    binding = dict(np.load(template / "bindings.npz"))
    anchors = bind(binding, v)
    target, _ = landmark_fit(fit, train)
    rdf = np.loadtxt(independent / "independent.obj", comments="f", usecols=(1, 2, 3))[
        :, [0, 2, 1]
    ] * [1, 1, -1]
    lower, adjustment = lower_face(v, anchors, target, rdf)
    ears, ear_shift = fit_ears(v, base, fit, train)
    adjustment["ears"] = ear_shift
    print(adjustment, flush=True)
    before = {i: boundaries(v, q, eyes, fit, i) for i in ids}
    orbit, centers = fit_eyes(v, eyes, fit, train, before)
    combined = lower + (ears - v)
    current = combined + strength * (orbit - v)
    centers = eyes + strength * (centers - eyes)
    ratios = [check_faces(v, t, q) for t in (lower, combined, current)]
    print("Shifts", centers - eyes, "minimum orientation ratios", ratios, flush=True)
    if min(ratios) < 0.1 or not np.isfinite(current).all():
        raise ValueError("Invalid surface orientation or collapse")
    after = {i: boundaries(current, q, centers, fit, i) for i in ids}
    report = {
        "fit": train,
        "check": check,
        "strength": strength,
        "adjustment": adjustment,
        "orientation": ratios,
        "ear_taper": ear_report(v, current, base, fit, ids),
        "before": errors(anchors, fit, before, ids),
        "after": errors(bind(binding, current), fit, after, ids),
    }
    for group in [train, check]:
        for side in ["before", "after"]:
            print(
                group,
                side,
                {
                    k: round(float(np.mean([report[side][i][k] for i in group])), 3)
                    for k in report[side][ids[0]]
                },
            )
    out.mkdir(parents=True)
    (out / "selection.json").write_text(json.dumps(selection))
    (out / "contours.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    s.update(initial=v, initial_eyes=eyes, lower=lower, ear_layer=combined, v=current, eyes=centers)
    np.savez(out / "shape.npz", **s)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["base", "portrait", "template", "independent", "out"]:
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--check", type=int, nargs="+", required=True)
    p.add_argument("--strength", type=float, default=1.0)
    refine(**vars(p.parse_args()))
