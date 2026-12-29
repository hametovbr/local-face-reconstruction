"""Calibrated iris placement and local appearance for a static gaze."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_portrait import interpolate, mix, pack, pixels, project, ramp, sample, tri
from refine_contours import RINGS, boundaries, points


def tracks(trace, x):
    top = trace[:9]
    low = trace[[0, 15, 14, 13, 12, 11, 10, 9, 8]]
    return np.interp(x, *top.T), np.interp(x, *low.T)


def iris_fit(rgb, trace):
    """Match the two arcs at the sides of the iris where the lids do not occlude it."""
    span = np.linalg.norm(trace[8] - trace[0])
    guess = (trace[4] + trace[12]) * 0.5
    guess[1] -= 0.033 * span
    if span < 18 or np.any(np.diff(trace[:9, 0]) < 0):
        raise ValueError("Choose a larger near-frontal reference")
    # Search in units of eye width. Ignore eyelash shadows and blank sclera.
    angle = np.linspace(-0.75, 0.95, 21)
    arc = np.column_stack([np.cos(angle), np.sin(angle)])
    arc = np.stack([arc * [-1, 1], arc])
    dx, dy, r = np.meshgrid(
        np.linspace(-0.137, 0.137, 31),
        np.linspace(-0.064, 0.064, 15),
        np.linspace(0.176, 0.251, 13),
    )
    offsets = np.column_stack([dx.ravel(), dy.ravel()])
    centers = guess + span * offsets
    radii = r.ravel() * span
    along = centers[:, None, None, :] + arc * radii[:, None, None, None]
    top, bot = tracks(trace, along[..., 0])
    edge = along[..., 1]
    weight = ramp(edge - top, span * 0.012, span * 0.046) * ramp(
        bot - edge, span * 0.007, span * 0.028
    )

    def grey(dr):
        xy = along + span * dr * arc
        return sample(rgb, xy.reshape(-1, 2)).mean(1).reshape(edge.shape)

    contrast = 0.48 * (grey(0.023) - grey(-0.023)) + 0.52 * (grey(0.055) - grey(-0.055))
    score = (np.clip(contrast, -60, 125) * weight).sum(2) / (weight.sum(2) + 3)
    # Both sides must support the result. Regularize near the middle of
    # the visible aperture when one margin is in deep shadow.
    quality = 0.65 * score.mean(1) + 0.35 * score.min(1)
    prior = np.sum((offsets / [0.12, 0.052]) ** 2, axis=1) + ((r.ravel() - 0.218) / 0.044) ** 2
    best = np.argmax(quality - prior * 4)
    if quality[best] < 9:
        return guess, 0.218 * span, 0.0
    return centers[best], radii[best], float(quality[best])


def eye_photo(fit, i):
    bgr = cv2.imread(str(fit["paths"][i]))
    if bgr is None or tuple(bgr.shape[:2][::-1]) != tuple(fit["size"][i]):
        raise ValueError("Missing or resized eye reference")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def upper_fold(rgb, trace):
    """Estimate a coherent trough above the upper margin, in eye widths."""
    span = trace[8, 0] - trace[0, 0]
    h = np.linspace(0.045, 0.296, 65)
    x = trace[0, 0] + span * np.linspace(0.22, 0.78, 27)
    top = tracks(trace, x)[0]
    y = top - h[:, None] * span
    xy = np.stack([np.broadcast_to(x, y.shape), y], axis=-1).reshape(-1, 2)
    if (xy < 1).any() or (xy > np.array(rgb.shape[1::-1]) - 2).any():
        return 0.16, 0.0
    light = sample(rgb, xy).astype(float).mean(1).reshape(y.shape)
    light = gaussian_filter1d(light, 2, axis=0)
    # Detect a darker trough bounded by two lighter regions. Reject a
    # monotone shadow, a second eyelash line or an eyebrow response.
    score = np.median(-np.maximum(light[10:-10] - light[20:], light[10:-10] - light[:-20]), axis=1)
    offsets = h[10:-10]
    score[(offsets < 0.106) | (offsets > 0.222)] = -np.inf
    n = int(np.argmax(score))
    return float(offsets[n]), float(ramp(score[n], 2.0, 15.0))


def eye_samples(fit, front, detail):
    frames = []
    for i in [front, detail]:
        rgb = eye_photo(fit, i)
        obs = points(fit, i)
        samples = []
        for ring in RINGS:
            outline = obs[list(ring)]
            center, r, conf = iris_fit(rgb, outline)
            samples.append((outline, center, r, conf))
        frames.append((rgb, samples))
    return frames


def iris_tone(rgb, trace, center, radius):
    # Use the visible annulus in the frontal exposure. Exclude the pupil,
    # reflections and the arcs covered by the upper lid.
    y, x = np.mgrid[-0.74:0.76:0.06, -0.8:0.81:0.06]
    inside = (np.hypot(x, y) > 0.43) & (np.hypot(x, y) < 0.78) & (y > -0.28)
    p = center + radius * np.column_stack([x[inside], y[inside]])
    top, bot = tracks(trace, p[:, 0])
    pixels = sample(rgb, p[(p[:, 1] > top + 0.08 * radius) & (p[:, 1] < bot - 0.08 * radius)])
    if len(pixels) < 24:
        raise ValueError("Too little visible iris")
    return np.median(pixels, axis=0)


def globe_map(j, frames, visible):
    """Project a measured iris disk onto the front hemisphere in local UVs."""
    axis, top, bot, eye, params = visible
    _, front = frames[0]
    primary, target, r, confidence = front[j]
    tone = iris_tone(frames[0][0], primary, target, r)
    rgb, detail = frames[1]
    trace, src, sr, score = detail[j]
    if score < 12:
        rgb = frames[0][0]
        trace, src, sr, score = front[j]
    detail_tone = iris_tone(rgb, trace, src, sr)
    origin, cam = project((eye[:3] + [0, 0, eye[3]])[None], *params)
    projected_radius = params[2] * eye[3] / cam[0, 2]
    # The frontal view supplies gaze. The second view only supplies color.
    mid = (np.interp(target[0], axis, top) + np.interp(target[0], axis, bot)) * 0.5
    target = target.copy()
    target[1] = 0.68 * target[1] + 0.32 * (mid - 0.09 * r)
    aim = origin[0] + np.clip(
        target - origin[0],
        [-0.143 * projected_radius, -0.18 * projected_radius],
        [0.143 * projected_radius, 0.12 * projected_radius],
    )
    radius = np.clip(r, 0.354 * projected_radius, 0.424 * projected_radius)
    ax = (np.arange(512) + 0.5 - 256) / 256 * 1.01
    x, y = np.meshgrid(ax, ax)
    x, y = x.ravel(), y.ravel()
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    pos = eye[:3] + eye[3] * np.column_stack([x, -y, z])
    uv = project(pos, *params)[0]
    u, v = uv.T
    d = (uv - aim) / radius
    radial = np.linalg.norm(d, axis=1)
    # Reject the eyelid itself even when it overlaps the upper iris.
    coords = src + d * sr
    above, below = tracks(trace, coords[:, 0])
    inside = ramp((coords[:, 1] - above) / sr, -0.06, 0.12) * ramp(
        (below - coords[:, 1]) / sr, -0.025, 0.1
    )
    iris = sample(rgb, coords).astype("f")
    dark = tone * 0.74 + np.array([9.0, 6.0, 5.0])
    # Transfer texture contrast without inheriting the exposure of the other shot.
    glint = ramp(iris.mean(1), 97, 181)
    iris = tone * 0.8 + detail_tone * 0.2 + (iris - detail_tone) * 0.56
    iris = mix(np.broadcast_to(dark, iris.shape), iris, 0.9 * inside)
    # Preserve the source highlight while keeping a dark pupillary center.
    highlight = ramp(iris.mean(1), 53, 101)
    pupil = ramp(radial, 0.5, 0.28) * (1 - highlight)
    iris = mix(iris, np.array([15.0, 10.0, 10.0]), pupil * 0.71)
    iris += glint[:, None] * inside[:, None] * np.array([30, 33, 36])
    iris = mix(iris, np.array([29.0, 16.0, 15.0]), 0.82 * ramp(radial, 0.74, 0.98))
    # Place the tear film and contact shadows against the actual lid edges.
    lo, hi = np.interp(u, axis, top), np.interp(u, axis, bot)
    upper = (v - lo) / radius
    lower = (hi - v) / radius
    medial = (u - axis[0]) / (axis[-1] - axis[0])
    if j:
        medial = 1 - medial
    corners = ramp(abs(medial - 0.5), 0.26, 0.52)
    shadow = (1 - 0.49 * ramp(upper, 1.27, -0.11)) * (1 - 0.12 * ramp(lower, 0.28, -0.06))
    sclera = np.array([186.0, 162.0, 154.0]) * (1 - 0.33 * corners[:, None])
    sclera = mix(sclera, np.array([161.0, 97.0, 91.0]), 0.85 * ramp(medial, 0.737, 1.015))
    sclera = mix(sclera, np.array([138.0, 80.0, 75.0]), 0.41 * ramp(medial, 0.175, -0.01))
    sclera *= shadow[:, None]
    color = mix(iris, sclera, ramp(radial, 0.906, 1.064))
    color *= 1 - 0.265 * ramp(upper, 0.29, -0.02)[:, None]
    color += np.exp(-(((lower - 0.055) / 0.040) ** 2))[:, None] * np.array([10.0, 8.0, 8.0])
    return color.reshape(512, 512, 3), {
        "aim": aim.tolist(),
        "radius": float(radius),
        "reference_tone": tone.tolist(),
        "source_tone": detail_tone.tolist(),
        "confidence": confidence,
        "detail_confidence": score,
    }


def write_rgb(path, rgb):
    if not np.isfinite(rgb).all() or not cv2.imwrite(
        str(path), np.clip(rgb + 0.5, 0, 255).astype("uint8")[:, :, ::-1]
    ):
        raise ValueError("Invalid appearance map")


def paint_margin(rgb, pos, j, frames, visible):
    axis, top, bot, eye, params = visible
    xyz = pos - eye[:3]
    x, y = project(pos, *params)[0].T
    width = axis[-1] - axis[0]
    u = (x - axis[0]) / width
    a = (np.interp(x, axis, top) - y) / width
    b = (y - np.interp(x, axis, bot)) / width
    medial = u if j == 0 else 1 - u
    coverage = ramp(u, -0.055, 0.16) * ramp(u, 1.055, 0.84)
    front = ramp(xyz[:, 2], 0.03, 0.095)
    mask = coverage * front * ramp(abs(xyz[:, 1]), 0.14, 0.097)
    # Bring in fine skin detail from the sharper view in the local
    # coordinates of each lid. Avoid projecting the iris onto the skin.
    detail, measure = frames[1]
    trace = measure[j][0]
    span = trace[8, 0] - trace[0, 0]
    local = trace[0, 0] + span * u
    hi, lo = tracks(trace, local)
    is_top = a > b
    height = np.where(is_top, a, b)
    sample_y = np.where(is_top, hi - span * np.maximum(0.024, a), lo + span * np.maximum(0.018, b))
    p = np.column_stack([local, sample_y])
    observed = sample(detail, p).astype("f")
    blur = cv2.GaussianBlur(detail.astype("f"), (0, 0), max(1.0, span * 0.033))
    highpass = np.clip(observed - sample(blur, p), -30, 30)
    color = rgb.copy()
    color += (
        highpass * (0.54 * mask * ramp(height, 0.009, 0.041) * ramp(height, 0.235, 0.115))[:, None]
    )
    # Keep a softly shaded lash line and a thin pink lower rim.
    line = np.exp(-(((a - 0.000) / 0.022) ** 2)) * mask
    color = mix(color, np.array([65, 31, 26]), 0.28 * line)
    lower = mask * np.exp(-(((b - 0.009) / 0.026) ** 2))
    color = mix(color, np.array([182, 119, 107]), 0.40 * lower)
    color += np.exp(-(((b - 0.018) / 0.011) ** 2))[:, None] * mask[:, None] * [18, 16, 15]
    # The orbital lining is seen at a grazing angle past the tear duct.
    # Reduce the seam between the corneal edge and the inner corner.
    inner = ramp(medial, 0.79, 0.99) * ramp(medial, 1.185, 1.03)
    corner_y = (np.interp(x, axis, top) + np.interp(x, axis, bot)) * 0.5
    inner *= ramp(abs(y - corner_y) / width, 0.098, 0.032) * ramp(xyz[:, 2], -0.012, 0.067)
    color = mix(color, np.array([156, 88, 79]), 0.61 * inner)
    # Retain soft warm variation inside the medial socket when it becomes
    # visible at grazing angles. The weight vanishes before the nasal skin.
    f = xyz / eye[3]
    side = 1 if j == 0 else -1
    recess = (
        ramp(f[:, 0] * side, 0.38, 0.77)
        * ramp(abs(f[:, 1]), 0.61, 0.26)
        * ramp(f[:, 2], 1.06, 0.64)
        * ramp(f[:, 2], -1.0, -0.24)
    )
    recess *= ramp(np.linalg.norm(f, axis=1), 1.48, 1.20)
    shade = ramp(f[:, 2], 0.12, 0.91) * (0.7 + 0.30 * ramp(abs(f[:, 1]), 0.28, 0.02))
    tissue = np.array([85, 42, 38]) + shade[:, None] * [66, 41, 38]
    color = mix(color, tissue, 0.93 * recess)
    return color


def update_atlas(rgb, v, q, uv, frames, visible):
    size = rgb.shape[0]
    if rgb.shape != (size, size, 3):
        raise ValueError("Invalid input atlas")
    touched = np.zeros((size, size), bool)
    for j, opening in enumerate(visible):
        eye = opening[3]
        delta = v - eye[:3]
        region = (abs(delta[:, 0]) < 0.207) & (abs(delta[:, 1]) < 0.17) & (delta[:, 2] > -0.209)
        select = region[q].any(axis=1)
        faces = tri(q[select])
        atlas = tri(uv[select]) * [size, -size] + [-0.5, size - 0.5]
        for y, x, i, w in pixels(atlas, size, size):
            pos = interpolate(v, faces[i], w)
            current = rgb[y, x].astype("f")
            color = paint_margin(current, pos, j, frames, opening)
            revised = np.clip(color + 0.5, 0, 255).astype("uint8")
            untouched = ~touched[y, x]
            rgb[y[untouched], x[untouched]] = revised[untouched]
            touched[y, x] = True
    return rgb


def apply(base, portrait, source, out, detail):
    if out.exists():
        raise FileExistsError(out)
    info = json.loads((portrait / "eyes.json").read_bytes())
    front = info["front"]
    if detail not in info["fit"] or front not in info["fit"]:
        raise ValueError("Use only contour fitting views for iris color")
    prior = json.loads((source / "color" / "projection.json").read_bytes())
    if prior["source_views"][0] != front or not set(prior["source_views"]).issubset(info["fit"]):
        raise ValueError("Input texture must use the same fitting cameras")
    with np.load(base / "shared" / "fit.npz") as f:
        fit = dict(f)
    with np.load(portrait / "shape.npz") as s:
        v, q, eyes, uv = s["v"], s["q"], s["eyes"], pack(s["uv"])
        ear_layer = s["ear_layer"]
    with np.load(source / "shape.npz") as parent:
        if not np.array_equal(parent["q"], q) or not np.array_equal(parent["ear_layer"], ear_layer):
            raise ValueError("Unexpected input mesh")
    if not np.array_equal(np.load(source / "color" / "portrait-uv.npy"), uv):
        raise ValueError("Atlas and input head do not match")
    frames = eye_samples(fit, front, detail)
    visible = boundaries(v, q, eyes, fit, front)[0]
    atlas = eye_photo_atlas(source, prior["resolution"])
    previous = atlas.copy()
    atlas = update_atlas(atlas, v, q, uv, frames, visible)
    result = {
        "front": front,
        "detail": detail,
        "iris": [],
        "modified_texels": int((previous != atlas).any(axis=2).sum()),
    }
    out.mkdir(parents=True)
    np.save(out / "portrait-uv.npy", uv)
    write_rgb(out / "portrait-color.png", atlas)
    for j in range(2):
        rgb, stats = globe_map(j, frames, visible[j])
        write_rgb(out / f"eye-{j}.png", rgb)
        result["iris"].append(stats)
    print(result, flush=True)
    (out / "eye-color.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def eye_photo_atlas(source, size):
    bgr = cv2.imread(str(source / "color" / "portrait-color.png"))
    if bgr is None or bgr.shape != (size, size, 3):
        raise ValueError("Missing or resized portrait atlas")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["base", "portrait", "source", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--detail", type=int, required=True)
    apply(**vars(p.parse_args()))
