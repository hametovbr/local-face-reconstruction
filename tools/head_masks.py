"""Collect uncropped head masks for a skull proportion study."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as rt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detail_maps import infer, model
from refine_contours import camera, project


def segment(net, image, screen):
    # The close face crop used for the lips often clips both crown and occiput.
    center = (screen.min(0) + screen.max(0)) / 2
    extent = np.ptp(screen, axis=0).max()
    size = 512
    transforms = []
    labels = []
    for factor in [1.18, 1.34]:
        scale = size / (extent * factor)
        A = np.eye(2, 3) * scale
        A[:, 2] = size / 2 - center * scale
        crop = cv2.warpAffine(image, A, (size, size), borderMode=cv2.BORDER_REPLICATE)
        pred = infer(net, crop, size)
        mask = cv2.resize(
            pred.argmax(0).astype("uint8"), (size, size), interpolation=cv2.INTER_NEAREST
        )
        transforms.append(A)
        labels.append(mask)
    return np.array(transforms), np.array(labels)


def collect(store, base, portrait, out, views):
    rt.disable_telemetry_events()
    with np.load(base / "shared" / "fit.npz") as data:
        f = dict(data)
    if (
        not views
        or min(views) < 0
        or max(views) >= len(f["weight"])
        or len(set(views)) != len(views)
    ):
        raise ValueError("Choose distinct fitting views only")
    with np.load(portrait / "shape.npz") as s:
        v = s["v"]
    net = model(store, "face-parsing")
    out.mkdir(parents=True)
    for i in views:
        path = Path(f["paths"][i])
        image = cv2.imread(str(path))
        if image is None or tuple(image.shape[:2][::-1]) != tuple(f["size"][i]):
            raise ValueError("Missing or resized camera input")
        screen = project(v[v[:, 1] > -1.04], *camera(f, i))[0]
        A, labels = segment(net, image, screen)
        np.savez_compressed(out / f"{i}.npz", source=path.stem, A=A, labels=labels, screen=screen)
        print("View", i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["store", "base", "portrait", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--views", type=int, nargs="+", required=True)
    collect(**vars(p.parse_args()))
