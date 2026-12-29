"""Sample a frontal hairline for a separate short-hair visualization."""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_portrait import project, ramp, sample
from refine_contours import camera


def trace(base, portrait, out, index):
    import json

    selection = json.loads((portrait / "selection.json").read_bytes())["fit"]
    with (
        np.load(base / "shared" / "fit.npz") as f,
        np.load(base / "detail" / f"{index}.npz") as det,
    ):
        if index not in selection or index < 0 or index >= len(f["weight"]):
            raise ValueError("Use a selected fit image")
        params = camera(f, index)
        if abs(params[0][0, 2]) > 0.16 or str(det["source"]) != Path(f["paths"][index]).stem:
            raise ValueError("Select a frontal view with matching labels")
        labels, A, crop = det["labels"], det["A"], det["crop"]
    v = np.load(portrait / "shape.npz")["v"]
    theta = np.arctan2(v[:, 0], v[:, 2])
    inside = (abs(theta) < 1.42) & (v[:, 1] > 0) & (v[:, 1] < 1.07) & (v[:, 2] > 0.1)
    tree = cKDTree(np.column_stack([theta[inside], v[inside, 1]]))
    height = np.linspace(0.13, 0.96, 170)
    angles = np.linspace(-1.16, 1.16, 99)
    t, y = np.meshgrid(angles, height)
    d, idx = tree.query(np.column_stack([t.ravel(), y.ravel()]), k=6)
    w = 1 / np.maximum(d, 0.0003) ** 2
    pts = (v[inside][idx] * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)
    pixels = project(pts, *params)[0] @ A[:, :2].T + A[:, 2]
    skin = sample((labels == 1).astype("f"), pixels).reshape(t.shape)
    image = sample(crop, pixels).reshape(t.shape + (3,))[:, :, ::-1]
    central = skin[:, abs(angles) < 0.45] > 0.8
    ref = np.median(image[:, abs(angles) < 0.45][central, 0])
    light = ramp(image[:, :, 0], ref * 0.41, ref * 0.77)
    field = gaussian_filter1d(0.54 * skin + 0.46 * light, 2, axis=0)
    line = np.max(np.where(field > 0.49, y, 0), axis=0)
    if np.median(line) < 0.38:
        raise ValueError("Hairline not reliably visible")
    line = gaussian_filter1d(line, 2)
    hair = crop[(labels == 13) & (np.indices(labels.shape)[0] < 153), ::-1]
    if len(hair) < 256:
        raise ValueError("No short-hair color reference")
    color = np.clip(np.quantile(hair, 0.42, axis=0), [25, 18, 16], [100, 83, 70])
    print("Hairline", np.round(line[::5], 3), color)
    out.mkdir(parents=True)
    skin = np.median(crop[labels == 1, ::-1], axis=0) - [8, 4, 0]
    np.savez(out / "trace.npz", angles=angles, line=line, color=color, skin=skin, index=index)


if __name__ == "__main__":
    trace(*map(Path, sys.argv[1:4]), int(sys.argv[4]))
