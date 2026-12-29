"""Bake an experimental multi-view appearance atlas on a finished portrait.

Run in the inference environment. All paths refer to private, local fit data.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src/local_face_reconstruction/geometry")
)
from detail_fit import normals, unit
from proportions import bind, landmark_fit


# Colors in this file are RGB in display space, in the range [0, 255].
def ramp(x, start, end):
    t = np.clip((x - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, weight):
    return a + (b - a) * weight[:, None]


def tri(a):
    return a[:, [0, 1, 2, 0, 2, 3]].reshape((-1, 3) + a.shape[2:])


def pixels(points, w, h):
    """Integer sample centers and barycentric coordinates, in bounded batches."""
    low = np.ceil(points.min(1)).astype(int).clip((0, 0), (w, h))
    high = np.floor(points.max(1)).astype(int).clip((-1, -1), (w - 1, h - 1))
    extent = (high - low + 1).clip(0)
    count = extent.prod(1)
    for begin in range(0, len(count), 2048):
        ids = np.arange(begin, min(begin + 2048, len(count)))
        i = np.repeat(ids, count[ids])
        if not len(i):
            continue
        j = np.arange(len(i)) - np.repeat(np.cumsum(count[ids]) - count[ids], count[ids])
        x = low[i, 0] + j % extent[i, 0]
        y = low[i, 1] + j // extent[i, 0]
        a, b, c = points[i].transpose(1, 2, 0)
        dx, dy = b - a
        ux, uy = c - a
        u = x - a[0]
        v = y - a[1]
        det = dx * uy - dy * ux
        valid = np.abs(det) > 1e-10
        det[~valid] = 1
        wb = (u * uy - v * ux) / det
        wc = (dx * v - dy * u) / det
        wa = 1 - wb - wc
        ok = valid & (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6)
        yield y[ok], x[ok], i[ok], np.stack([wa[ok], wb[ok], wc[ok]], axis=1).astype("f")


def pack(uv):
    # The template stores the head, neck, oral cavity and two orbits in a body atlas.
    # Preserve seams and use the largest part of the new UV set for the outer skin.
    u, v = uv.mean(1).T
    masks = [(u > 0.6) & (v > 0.14), v > 0.89, (u > 0.6) & (v < 0.14), u < 0.2]
    boxes = [
        (0.012, 0.124, 0.988, 0.988),
        (0.012, 0.012, 0.39, 0.101),
        (0.415, 0.012, 0.69, 0.101),
        (0.71, 0.012, 0.988, 0.101),
    ]
    if not np.all(np.sum(masks, 0) == 1):
        raise ValueError("Unrecognized UV layout")
    result = uv.copy()
    for keep, (x0, y0, x1, y1) in zip(masks, boxes, strict=True):
        points = uv[keep]
        result[keep] = (points - points.min((0, 1))) / np.ptp(points, axis=(0, 1)) * (
            x1 - x0,
            y1 - y0,
        ) + (x0, y0)
    return result.astype("f")


def atlas(uv, q, size):
    tex = tri(uv) * [size, -size] + [-0.5, size - 0.5]
    faces = tri(q)
    index = np.full((size, size), -1, "i")
    bary = np.empty((size, size, 3), "f")
    for y, x, i, b in pixels(tex, size, size):
        index[y, x] = i
        bary[y, x] = b
    mask = index >= 0
    return mask, faces[index[mask]], bary[mask]


def interpolate(values, idx, weights):
    return np.einsum("ijk,ij->ik", values[idx], weights)


def sample(img, p):
    # OpenCV limits either remap dimension to 32766.
    n = len(p)
    pos = np.empty(((n + 511) // 512 * 512, 2), "f")
    pos[:n] = p
    pos[n:] = 0
    out = cv2.remap(img, pos.reshape(-1, 512, 2), None, cv2.INTER_LINEAR)
    return out.reshape((-1,) + img.shape[2:])[:n]


def project(points, R, t, f, center):
    p = points @ R.T + t
    return p[:, :2] * (f / p[:, 2:]) + center, p


def depth_map(screen, depth, q, edge=768):
    z = np.full((edge, edge), 100, "f")
    faces = tri(q)
    for y, x, i, w in pixels(screen[faces], edge, edge):
        d = (depth[faces[i]] * w).sum(1)
        np.minimum.at(z, (y, x), d)
    return z


def correction(v, anchors, observed, target, params):
    # Keep reliable mesh-to-landmark correspondences. Replace invisible hits
    # inside the orbital and oral cavities with their triangulated positions.
    z = anchors[:, 2]
    valid = (z > 0.2) & (np.linalg.norm(anchors - target, axis=1) < 0.115)
    eyes = (np.abs(np.abs(target[:, 0]) - 0.285) < 0.17) & (abs(target[:, 1] - 0.065) < 0.085)
    mouth = (abs(target[:, 0]) < 0.245) & (abs(target[:, 1] + 0.57) < 0.104)
    ctrl = anchors.copy()
    ctrl[eyes] = target[eyes]
    ctrl[mouth] = target[mouth]
    ctrl[mouth, 1] -= 0.02
    ctrl[mouth, 2] += 0.022
    valid |= eyes | mouth
    a = ctrl[valid]
    xy = project(a, *params)[0]
    residual = observed[valid] - xy
    length = 0.112

    def kernel(pts):
        return np.exp(-0.5 * (cdist(pts, a) / length) ** 2)

    k = kernel(a)
    coef = np.linalg.solve(k + np.eye(len(a)) * 0.085, residual)
    return np.concatenate([kernel(block) @ coef for block in np.array_split(v, 32)])


def align_lids(screen, raw, p, q, eyes, obs, params):
    from scipy.ndimage import gaussian_filter1d

    # Compute the visible aperture from the geometry, independently of the
    # expression of the source. Lock each lid to its own contour in the photograph.
    apertures = []
    rings = (
        [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
    )
    for eye, ring in zip(eyes, rings, strict=True):
        trace = obs[ring]
        span = trace[8, 0] - trace[0, 0]
        if span < 18:
            raise ValueError("Select a larger frontal source for the eyelids")
        center, camera = project(eye[None, :3], *params)
        c = camera[0]
        edge = 448
        scale = 260 / span
        box = center[0] - edge * 0.5 / scale
        surface = depth_map((raw - box) * scale, p[:, 2], q, edge)
        y, x = np.indices(surface.shape)
        px, py = (
            (x / scale + box[0] - params[3][0]) / params[2],
            (y / scale + box[1] - params[3][1]) / params[2],
        )
        a = 1 + px * px + py * py
        b = px * c[0] + py * c[1] + c[2]
        d = b * b - a * (c @ c - eye[3] ** 2)
        open_eye = (d > 0) & ((b - np.sqrt(np.maximum(d, 0))) / a < surface)
        keep = open_eye.sum(0) > 5
        col = np.flatnonzero(keep)
        if len(col) < 60:
            raise ValueError("Insufficient eye visibility")
        # Use the same horizontal parameter on the two lids.
        lo = (
            gaussian_filter1d(np.argmax(open_eye[:, keep], axis=0).astype(float), 3) / scale
            + box[1]
        )
        hi = (
            gaussian_filter1d((edge - 1 - np.argmax(open_eye[::-1, keep], axis=0)).astype(float), 3)
            / scale
            + box[1]
        )
        axis = col / scale + box[0]
        take = (
            (abs(raw[:, 0] - center[0, 0]) < span * 0.95)
            & (abs(raw[:, 1] - center[0, 1]) < span * 0.72)
            & (abs(p[:, 2] - c[2]) < 0.31)
        )
        u, v = raw[take].T
        left, right = axis[0], axis[-1]
        top = np.interp(u, axis, lo)
        bottom = np.interp(u, axis, hi)
        x_dst = (u - left) / (right - left) * span + trace[0, 0]
        upper = trace[:9]
        lower = trace[[0, 15, 14, 13, 12, 11, 10, 9, 8]]
        top_dst = np.interp(x_dst, *upper.T) + 0.005 * span
        bottom_dst = np.interp(x_dst, *lower.T) + 0.007 * span
        delta = (top_dst - top) * (1 - ramp(v, top, bottom)) + (bottom_dst - bottom) * ramp(
            v, top, bottom
        )
        fade = ramp(np.maximum(left - u, u - right) / span, 0.29, -0.025) * ramp(
            np.maximum(top - v, v - bottom) / span, 0.42, 0.015
        )
        screen[take] = mix(screen[take], np.column_stack([x_dst, v + delta]), fade)
        apertures.append((axis, lo, hi, eye, params))
    return apertures


def load_view(fit, base, i, v, q, anchors, target, eyes, original=None):
    path = Path(fit["paths"][i])
    with np.load(base / "detail" / f"{i}.npz") as det:
        if path.stem != str(det["source"]):
            raise ValueError("Inconsistent view")
        A = det["A"]
        labels = det["labels"]
        det_crop = det["crop"]
        skin = det_crop[labels == 1, ::-1]
    observed = np.array(json.loads(path.with_suffix(".json").read_bytes()))
    params = fit["R"][i], fit["t"][i], fit["focal"][i], fit["size"][i] / 2
    raw, p = project(v, *params)
    crop = raw @ A[:, :2].T + A[:, 2]
    z = depth_map(crop * 1.5, p[:, 2], q)
    sight = unit(-p)
    angle = (sight * normals(p, q)).sum(1)
    screen = raw + correction(v, anchors, observed, target, params)
    if original is not None:
        # The relative lip layer carries the original texture with it. Keep the
        # inner mouth seam attached to the same corners as the lips move.
        initial, initial_anchors = original
        x, y, front = initial.T
        lip = (
            ramp(abs(x), 0.365, 0.245) * ramp(abs(y + 0.58), 0.188, 0.116) * ramp(front, 0.44, 0.77)
        )
        keep_lip = lip > 0
        neutral = initial[keep_lip]
        old = project(neutral, *params)[0] + correction(
            neutral, initial_anchors, observed, target, params
        )
        screen[keep_lip] = mix(screen[keep_lip], old, lip[keep_lip])
    image = cv2.imread(str(path))
    if image is None or tuple(image.shape[:2][::-1]) != tuple(fit["size"][i]):
        raise ValueError("Cannot load source at its calibrated size")
    rgb = image[:, :, ::-1].copy()
    keep = np.isin(labels, [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    mask = cv2.distanceTransform(keep.astype("uint8"), cv2.DIST_L2, 5)
    # Estimate only the broad illumination field from interior skin. Exclude
    # eyebrows, eyes, hair, lip pigment and the nostrils from the estimate.
    valid = ((labels == 1) & (mask > 5)).astype("f")

    def weighted_blur(im):
        return cv2.GaussianBlur(im, (0, 0), 27)

    shade = weighted_blur(det_crop[:, :, ::-1].astype("f") * valid[:, :, None]) / np.maximum(
        weighted_blur(valid)[:, :, None], 0.0001
    )
    openings = align_lids(screen, raw, p, q, eyes, observed, params) if eyes is not None else None
    if len(skin) < 300:
        raise ValueError("Insufficient skin segmentation")
    median = np.median(skin, axis=0)
    print("View", i, "skin", median, flush=True)
    data = np.column_stack([screen, crop * 1.5, p[:, 2], angle]).astype("f")
    return data, A, z, mask, shade, rgb, median, observed, openings


def appearance(position, idx, weights, views, skin):
    x, y, z = position.T
    # Keep one coherent observation for features where even a small
    # registration error would introduce a second edge.
    outer = ramp(abs(x), 0.46, 0.69)
    lower = ramp(-y, 0.73, 1.08)
    upper = ramp(y, 0.45, 0.93)
    side = np.maximum.reduce([outer, lower, upper])
    continuous = ramp(z, 0.08, 0.56)
    light = ramp(y, 0.10, 0.65) * np.exp(-((x / 0.56) ** 2)) * continuous
    tint = skin + light[:, None] * np.array([23, 29, 33], "f")
    total = np.zeros_like(x)
    color = np.zeros_like(position)
    for k, (data, A, depth, mask, shade, image, median, _obs, _) in enumerate(views):
        pix = interpolate(data, idx, weights)
        uv = pix[:, :2]
        crop = uv @ A[:, :2].T + A[:, 2]
        border = sample(mask, crop)
        visibility = ramp(sample(depth, pix[:, 2:4]) - pix[:, 4], -0.09, -0.018)
        cos = pix[:, 5]
        if k == 0:
            view = (0.30 + 0.7 * ramp(cos, 0.03, 0.87)) * (1 - side * 0.55)
            view *= np.maximum(ramp(cos, -0.38, 0.29), 1 - side)
        else:
            view = (0.006 + side * 0.65) * ramp(cos, 0.12, 0.87) ** 2
        w = view * visibility * ramp(border, 2, 23)
        rgb = sample(image, uv).astype("f")
        if k == 0:
            # Reduce broad lighting contrasts without flattening facial detail.
            local = sample(shade, crop)
            halo = np.maximum.reduce(
                [
                    ramp(abs(x), 0.31, 0.605),
                    ramp(y, 0.27, 0.68),
                    ramp(-y, 0.64, 0.98),
                    ramp(border, 60, 8),
                ]
            )
            amount = 0.80 - 0.72 * halo
            rgb = tint + (rgb - local) * 0.94 + (local - median) * amount[:, None]
        else:
            raw = rgb - sample(shade, crop)
            rgb = tint + 0.34 * raw.mean(1, keepdims=True) + 0.15 * raw
        total += w
        color += w[:, None] * rgb
    color /= np.maximum(total[:, None], 1.0e-6)
    # Use the measured skin tone as the backing for areas outside the cameras.
    back = tint.copy()
    back -= ((0.25 + upper * 0.25 + lower * 0.45) * 12)[:, None]
    ear = (
        ramp(abs(x), 0.68, 0.78) * ramp(0.42 - z, 0, 0.4) * ramp(y, -0.5, -0.3) * ramp(y, 0.24, 0.1)
    )
    back += ear[:, None] * np.array([6, -12, -12])
    # A continuous falloff avoids rectangular color boundaries on the outer
    # eyelids, where self-occlusion can make the base tone partially visible.
    inner = (
        ramp(abs(x), 0.31, 0.23)
        * ramp(abs(y + 0.56), 0.155, 0.10)
        * ramp(z, 0.83, 0.76)
        * ramp(z, -0.15, 0.12)
    )
    seam = ramp(abs(x), 0.255, 0.204) * ramp(abs(y + 0.575), 0.042, 0.018) * ramp(z, 0.52, 0.65)
    back = mix(back, np.array([71, 23, 22], "f"), np.maximum(inner, seam))
    orbit = np.hypot((abs(x) - 0.278) / 0.179, (y - 0.058) / 0.119)
    depth_weight = ramp(z, 0.793, 0.731) * ramp(z, 0.46, 0.54)
    back = mix(back, np.array([143, 78, 66], "f"), ramp(orbit, 1.15, 0.58) * depth_weight)
    fill = ramp(total, 0, 0.37) * ramp(z, -0.11, 0.29)
    fill *= 1 - ramp(y, 0.48, 0.83)
    fill *= 1 - ramp(-y, 0.79, 1.12)
    # Surface noise should disappear continuously before the hairline and jaw.
    rim = np.maximum.reduce([ramp(abs(x), 0.34, 0.66), ramp(y, 0.33, 0.74), ramp(-y, 0.76, 1.03)])
    fill *= 1 - 0.60 * rim
    # Soften the shadow already present in the reference under the nose.
    nose = np.exp(-((x / 0.135) ** 2 + ((y + 0.356) / 0.105) ** 2 + ((z - 0.985) / 0.21) ** 2))
    color = mix(color, tint, nose * 0.202)
    # A frontal view compresses the pinnae into a narrow strip. Keep the
    # warm base tone there so the geometry supplies the folds and shadows.
    return mix(back, color, fill), fill


def eyes(out, reference):
    img, _, obs, openings = reference[-4:]
    for i, ids in enumerate(([33, 133, 159, 145], [362, 263, 386, 374])):
        left, right, top, bottom = obs[ids]
        radius = 0.221 * np.linalg.norm(right - left)
        center = (top + bottom) / 2
        center[1] -= 0.18 * radius
        # Locate the dark iris between the two corners, excluding the upper lid.
        dx, dy = np.meshgrid(np.linspace(-1.6, 1.6, 80), np.linspace(-0.12, 0.6, 20))
        strip = sample(img, center + np.column_stack([dx.ravel(), dy.ravel()]) * radius)
        dark = np.quantile(strip.reshape(20, 80, 3).mean(2), 0.55, axis=0)
        mass = ramp(dark, np.percentile(dark, 85), np.percentile(dark, 25))
        center[0] = (
            0.33 * (center[0] + np.average(dx[0], weights=mass + 0.001) * radius)
            + 0.67 * (left[0] + right[0]) / 2
        )
        print("Iris", i, center, radius, flush=True)
        a = (np.arange(512) + 0.5 - 256) / 256 * 1.01
        x, y = np.meshgrid(a, a)
        x = x.ravel()
        y = y.ravel()
        axis, lo, hi, eye, params = openings[i]
        # Use the projected eyelid distance for the soft shadow on the sclera.
        # This map is for a static gaze, not a rig that can rotate the eyes.
        z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
        pos = eye[:3] + eye[3] * np.column_stack([x, -y, z])
        u0, v0 = project(pos, *params)[0].T
        top = np.interp(u0, axis, lo)
        bottom = np.interp(u0, axis, hi)
        upper = ramp((v0 - top) / radius, 1.3, -0.25)
        lower = ramp((bottom - v0) / radius, 0.36, -0.16)
        medial = (u0 - axis[0]) / (axis[-1] - axis[0])
        if i:
            medial = 1 - medial
        corners = ramp(abs(medial - 0.5), 0.24, 0.51)
        # Estimate gaze in the same camera as the texture. Clamp the inferred
        # disk offset to protect against a shadow or a blink in the reference.
        origin = eye[:3] + [0, 0, eye[3]]
        intended, depth = project(origin[None], *params)
        focal = params[2]
        R = params[0]
        tangent = R[:2, :2] - ((intended[0] - params[3]) / focal)[:, None] * R[2, :2]
        axis_offset = (
            np.linalg.solve(tangent, center - intended[0]) * depth[0, 2] / (eye[3] * focal)
        )
        x = x - np.clip(axis_offset[0], -0.124, 0.124)
        y = y + np.clip(axis_offset[1], -0.1, 0.17)
        r = np.sqrt(x * x + y * y)
        u = x / 0.436
        v = y / 0.436
        src = sample(img, center + np.column_stack([u, v]) * radius).astype("f")
        shadow = (1 - 0.58 * upper) * (1 - 0.18 * lower) * (1 - 0.40 * corners)
        sclera = np.array([174, 143, 133]) * shadow[:, None]
        sclera = mix(sclera, np.array([147, 78, 66]), 0.77 * ramp(medial, 0.79, 1.01))
        # Fade into a soft limbal ring to avoid carrying eyelids onto the globe.
        ring = np.array([35, 21, 18])
        iris = mix(src, ring, np.maximum(ramp(r, 0.30, 0.405), ramp(-y, 0.20, 0.38)))
        iris += np.exp(-(((u - 0.03) / 0.29) ** 2 + ((v + 0.3) / 0.115) ** 2))[:, None] * np.array(
            [43, 43, 43]
        )
        rgb = mix(iris, sclera, ramp(r, 0.371, 0.453))
        rgb *= 1 - 0.16 * ramp((v0 - top) / radius, 0.32, -0.06)[:, None]
        if not cv2.imwrite(
            str(out / f"eye-{i}.png"),
            np.clip(rgb + 0.5, 0, 255).astype("uint8").reshape(512, 512, 3)[:, :, ::-1],
        ):
            raise OSError("Cannot write eye map")


def main(base, portrait, template, out, views, size):
    allowed = json.loads((portrait / "selection.json").read_bytes())["fit"]
    if not views or len(views) != len(set(views)) or any(i not in allowed for i in views):
        raise ValueError("Only selected fit views may be used for appearance")
    if not (1024 <= size <= 4096):
        raise ValueError("Choose an atlas resolution from 1024 through 4096")
    if out.exists():
        raise FileExistsError(out)
    with np.load(portrait / "shape.npz") as data:
        initial = data.get("initial")
        globes = data["eyes"]
        v, q, uv = data["v"], data["q"], pack(data["uv"])
    with np.load(template / "bindings.npz") as binding:
        anchors = bind(binding, v)
        original = (initial, bind(binding, initial)) if initial is not None else None
    with np.load(base / "shared" / "fit.npz") as fit:
        if min(allowed) < 0 or max(allowed) >= len(fit["weight"]):
            raise ValueError("Invalid fit selection")
        target, _ = landmark_fit(fit, allowed)
        measured = [
            load_view(
                fit, base, i, v, q, anchors, target, globes if i == views[0] else None, original
            )
            for i in views
        ]
    skin = measured[0][6].astype("f") - np.array([3, -1, -5], "f")
    mask, indices, bary = atlas(uv, q, size)
    print("Atlas samples", len(indices), flush=True)
    pixels = np.empty((len(indices), 3), "f")
    coverage = np.empty(len(indices), "f")
    v = v.astype("f")
    for start in range(0, len(indices), 100000):
        sl = slice(start, start + 100000)
        p = interpolate(v, indices[sl], bary[sl])
        pixels[sl], coverage[sl] = appearance(p, indices[sl], bary[sl], measured, skin)
    if not np.isfinite(pixels).all() or not np.isfinite(coverage).all():
        raise ValueError("Invalid samples")
    rgb = np.empty((size, size, 3), "uint8")
    rgb[:] = skin
    rgb[mask] = np.clip(pixels + 0.5, 0, 255).astype("uint8")
    # The inner mouth is a distinct UV island. It is visible through a small
    # gap even at rest. No exterior camera can determine its diffuse color.
    mouth = mask.copy()
    mouth[: int(0.89 * size)] = False
    mouth[:, : int(0.40 * size)] = False
    mouth[:, int(0.70 * size) :] = False
    rgb[mouth] = [57, 17, 17]
    coverage[mouth[mask]] = 0
    dist, nearest = distance_transform_edt(~mask, return_indices=True)
    pad = (dist > 0) & (dist < 0.01 * size)
    rgb[pad] = rgb[nearest[0][pad], nearest[1][pad]]
    out.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(out / "portrait-color.png"), rgb[:, :, ::-1]):
        raise OSError("Cannot write atlas")
    alpha = np.zeros(mask.shape, "uint8")
    alpha[mask] = (255 * coverage).round().astype("uint8")
    if not cv2.imwrite(str(out / "projection-weight.png"), alpha):
        raise OSError("Cannot write projection mask")
    eyes(out, measured[0])
    np.save(out / "portrait-uv.npy", uv)
    report = {
        "source_views": views,
        "resolution": size,
        "atlas_texels": int(mask.sum()),
        "mean_weight_on_atlas": float(coverage.mean()),
    }
    (out / "projection.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["base", "portrait", "template", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--views", type=int, nargs="+", required=True)
    parser.add_argument("--size", type=int, default=2048)
    main(**vars(parser.parse_args()))
