"""Second pass over the visible lids and globe fit of a neutral portrait."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eye_appearance import eye_photo, upper_fold
from refine_contours import (
    RINGS,
    SAMPLES,
    boundaries,
    check_faces,
    offsets,
    points,
    project,
    ramp,
)


def lid_adjustment(eyes, fit, train, curves, front):
    """Estimate residual motion from fitting images only, with bounded influence."""
    motion = np.stack([offsets(eyes, fit, i, curves[i]) for i in train])
    center = np.median(motion, axis=0)
    # Oblique views constrain depth elsewhere, but the far canthus is often
    # occluded. The neutral frontal view carries the target expression.
    weights = np.array([1 / (1 + (np.linalg.norm(fit["R"][i, 2, :2]) / 0.29) ** 3) for i in train])
    weights[train.index(front)] *= 2.4
    estimate = np.average(np.clip(motion, center - 0.011, center + 0.011), weights=weights, axis=0)
    residual = gaussian_filter1d(estimate, 1.8, axis=2)
    # Landmark outlines extend up to the tear duct. Some of the visible
    # width is soft tissue. Only transfer part of the central width error.
    ends = residual[:, :, [1, -2], 0].mean(axis=1)
    shift = np.clip(ends.mean(axis=1) * 0.52, -0.008, 0.008)
    radius = np.clip((ends[:, 1] - ends[:, 0]) * 0.32, -0.002, 0.009)
    heights = residual[:, :, 4:-4, 1].mean(axis=(1, 2))
    changes = np.column_stack(
        [shift, np.clip(heights * 0.76, -0.004, 0.004), -0.52 * radius, radius]
    )
    return changes, residual


def shape_lids(v, eyes, changes, residual, visible, strength=1.0):
    """Move the orbital lining with its sphere, retaining the resting clearance."""
    updated = v.copy()
    new = eyes + strength * changes
    for j, (center, radius) in enumerate(zip(eyes[:, :3], eyes[:, 3], strict=True)):
        axis, top, bottom, _, params = visible[j]
        length = np.linalg.norm(v - center, axis=1)
        support = ramp(length, radius + 0.115, radius + 0.024) * ramp(abs(v[:, 0]), 0.054, 0.116)
        jj = support > 0
        delta = v[jj] - center
        direction = delta / length[jj, None]
        # At the rim of the opening use a common horizontal parameter and
        # smoothly interpolate between upper and lower contour observations.
        x, y = project(v[jj], *params)[0].T
        u = (x - axis[0]) / (axis[-1] - axis[0])
        lo, hi = np.interp(x, axis, top), np.interp(x, axis, bottom)
        span = np.max(bottom - top)
        mid = (lo + hi) * 0.5
        band = np.maximum((hi - lo) * 0.62, span * 0.33)
        lower = ramp(y, mid - band, mid + band)
        correction = residual[j]
        upper_line, lower_line = [np.interp(u, SAMPLES, c[:, 1]) for c in correction]
        vertical = upper_line + lower * (lower_line - upper_line)
        # Keep the new globe apex close to its original depth. The temples,
        # brows and nasal bridge are outside the support of the local field.
        d = changes[j]
        surface = d[:3] + direction * d[3]
        mask = ramp(delta[:, 2], 0.013, 0.079) * ramp(abs(delta[:, 1]), 0.126, 0.053)
        mask *= ramp(abs(delta[:, 0]), 0.168, 0.112)
        desired = np.clip(vertical, -0.01, 0.01)
        vertical = (desired - surface[:, 1]) * mask
        tangent = np.column_stack([0 * x, vertical, 0 * x])
        tangent -= direction * (direction * tangent).sum(axis=1)[:, None]
        # Fade the globe displacement more rapidly through the soft tissue
        # above the socket than across the shell itself.
        w = ramp(length[jj] - radius, 0.087, 0.013)
        updated[jj] += strength * support[jj, None] * (w[:, None] * surface + tangent)
    return updated, new


def evaluate(curves, fit):
    report = {}
    for i, (_, src, dst) in curves.items():
        obs = points(fit, i)
        scale = 200 / np.linalg.norm(obs[33] - obs[263])
        err = np.linalg.norm(src - dst, axis=-1) * scale
        height_error = (
            (src[:, 1, :, 1] - src[:, 0, :, 1]) - (dst[:, 1, :, 1] - dst[:, 0, :, 1])
        ) * scale
        report[i] = {
            "upper": float(err[:, 0].mean()),
            "lower": float(err[:, 1].mean()),
            "contour": float(err.mean()),
            "height": float(abs(height_error[:, 4:-4]).mean()),
        }
    return report


def print_scores(group, report):
    return {k: round(float(np.mean([report[i][k] for i in group])), 3) for k in report[group[0]]}


def measurements(v, q, eyes, fit, ids):
    return {i: boundaries(v, q, eyes, fit, i) for i in ids}


def lid_relief(v, eyes, visible, folds):
    """Shape the upper fold and lower lid roll without touching the eyeball."""
    result = v.copy()
    for j, (center, radius) in enumerate(zip(eyes[:, :3], eyes[:, 3], strict=True)):
        axis, top, bot, _, params = visible[j]
        d = v - center
        gap = np.linalg.norm(d, axis=1) - radius
        take = (gap < 0.103) & (gap > 0.011) & (d[:, 2] > 0.036) & (abs(d[:, 0]) < 0.17)
        x, y = project(v[take], *params)[0].T
        span = axis[-1] - axis[0]
        u = (x - axis[0]) / span
        a = (np.interp(x, axis, top) - y) / span
        b = (y - np.interp(x, axis, bot)) / span
        gate = (
            ramp(u, 0.015, 0.29)
            * ramp(u, 0.98, 0.71)
            * ramp(gap[take], 0.011, 0.036)
            * ramp(gap[take], 0.103, 0.071)
        )
        height, confidence = folds[j]
        crease = np.exp(-(((a - height) / 0.041) ** 2))
        ridge = np.exp(-(((a - height * 0.55) / 0.055) ** 2))
        roll = np.exp(-(((b - 0.055) / 0.06) ** 2))
        result[take, 2] += gate * (
            confidence * (0.0011 * ridge - 0.00245 * crease) + 0.00155 * roll
        )
        # A three-quarter camera can see past the globe at the nasal
        # canthus. Bring the recessed socket lining closer to the sphere
        # without pulling the visible eyelid surface behind the cornea.
        side = 1 if j == 0 else -1
        inside = (
            ramp(d[:, 0] * side, 0.058, 0.103)
            * ramp(abs(d[:, 1]), 0.101, 0.039)
            * ramp(d[:, 2], 0.111, 0.069)
            * ramp(d[:, 2], -0.104, -0.015)
            * ramp(gap, 0.082, 0.043)
        )
        amount = 0.64 * inside * np.maximum(gap - 0.003, 0)
        result -= d * (amount / np.maximum(radius + gap, 1e-8))[:, None]
    return result


def refine(base, portrait, out, front):
    if out.exists():
        raise FileExistsError(out)
    selection = json.loads((portrait / "selection.json").read_bytes())
    report = json.loads((portrait / "contours.json").read_bytes())
    train, check = report["fit"], report["check"]
    ids = train + check
    if (
        len(train) < 3
        or front not in train
        or len(set(ids)) != len(ids)
        or sorted(ids) != sorted(selection["fit"])
    ):
        raise ValueError("Use a frontal fitting view and disjoint contour selections")
    with np.load(base / "shared" / "fit.npz") as data:
        fit = dict(data)
    if min(ids) < 0 or max(ids) >= len(fit["weight"]) or fit["R"][front, 2, 2] > -0.93:
        raise ValueError("Select a calibrated near-frontal fitting camera")
    with np.load(portrait / "shape.npz") as data:
        s = dict(data)
    v, q, eyes = s["v"], s["q"], s["eyes"]
    before = measurements(v, q, eyes, fit, ids)
    changes, residual = lid_adjustment(eyes, fit, train, before, front)
    moved, new = shape_lids(v, eyes, changes, residual, before[front][0])
    vis = boundaries(moved, q, new, fit, front)[0]
    ref = eye_photo(fit, front)
    folds = [upper_fold(ref, points(fit, front)[list(ring)]) for ring in RINGS]
    candidate = lid_relief(moved, new, vis, folds)
    orientation = [check_faces(origin, candidate, q) for origin in [s["initial"], v]]
    if min(orientation) < 0.1 or not np.isfinite(candidate).all() or not np.isfinite(new).all():
        raise ValueError("Unsafe local deformation")
    after = measurements(candidate, q, new, fit, ids)
    result = {
        "front": front,
        "fit": train,
        "check": check,
        "changes": changes.tolist(),
        "folds": folds,
        "orientation": orientation,
        "before": evaluate(before, fit),
        "after": evaluate(after, fit),
    }
    print("Adjustments", changes.tolist(), "folds", folds, "orientation", orientation, flush=True)
    for group in [train, check]:
        if group:
            print(
                group,
                print_scores(group, result["before"]),
                print_scores(group, result["after"]),
                flush=True,
            )
    out.mkdir(parents=True)
    s.update(v=candidate, eyes=new)
    np.savez(out / "shape.npz", **s)
    (out / "selection.json").write_text(json.dumps(selection))
    (out / "eyes.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["base", "portrait", "out"]:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--front", type=int, required=True)
    refine(**vars(parser.parse_args()))
