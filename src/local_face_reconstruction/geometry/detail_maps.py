"""Private, image-only measurements on fit and development views."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as rt


def model(store, name):
    lock = Path(__file__).resolve().parents[1] / "models.lock.json"
    row = next(r for r in json.loads(lock.read_bytes())["models"] if r["id"] == name)
    p = store / "assets" / row["local_file"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(name)
    options = rt.SessionOptions()
    options.intra_op_num_threads = 6
    return rt.InferenceSession(str(p), options, providers=["CPUExecutionProvider"])


def infer(net, crop, h):
    rgb = cv2.resize(crop, (h, h))[:, :, ::-1] / 255.0
    x = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype("f")
    result = net.run(None, {net.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite output")
    return result


def run(store, fit, out):
    rt.disable_telemetry_events()
    parse = model(store, "face-parsing")
    depth = model(store, "depth-anything-v2-small")
    out.mkdir(parents=True)
    with np.load(fit / "fit.npz") as data:
        for i, path in enumerate(data["paths"]):
            xy = np.array(json.loads(Path(path).with_suffix(".json").read_bytes()))
            center = (xy.min(0) + xy.max(0)) / 2
            scale = 512 / (1.4 * np.ptp(xy, axis=0).max())
            A = np.eye(2, 3) * scale
            A[:, 2] = 256 - center * scale
            crop = cv2.warpAffine(cv2.imread(str(path)), A, (512, 512))
            logits = infer(parse, crop, 512)
            labels = cv2.resize(
                logits.argmax(0).astype("uint8"), (512, 512), interpolation=cv2.INTER_NEAREST
            )
            z = cv2.resize(infer(depth, crop, 518).squeeze(), (512, 512))
            np.savez(out / f"{i}.npz", A=A, crop=crop, labels=labels, z=z, source=Path(path).stem)
            if i % 10 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["store", "fit", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
