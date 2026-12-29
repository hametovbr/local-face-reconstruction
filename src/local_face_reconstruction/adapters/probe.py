"""Invoked in an isolated inference interpreter, one model per process."""

import json
import os
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4")
import numpy as np


def torch_run(name, path):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from specialists import load_model

    torch.manual_seed(42)
    torch.backends.mkldnn.enabled = name != "face-depth"
    side = 518 if name == "face-depth" else 512
    model = load_model(name, path)
    x = torch.linspace(-1, 1, 3 * side * side).reshape(1, 3, side, side)
    if name == "real-dense-face-s":
        model.build_inference_cache()
        with np.load(path.parent / "flame9.npz", allow_pickle=False) as uv:
            grid = torch.from_numpy(uv["vertex_uvs"]).float()[None, :, None] * 2 - 1
            faces = uv["key_region_faces"]
            if faces.min() < 0 or faces.max() >= grid.shape[1]:
                raise ValueError("Invalid UV indices")
        out = [torch.nn.functional.grid_sample(a, grid, align_corners=False) for a in model(x)]
        if len(out) != 4 or out[0].shape[1:3] != (2, 5023):
            raise ValueError("UV output mismatch")
    elif name == "face-depth":
        out = [model(x)]
        if out[0].shape[-2:] != (side, side):
            raise ValueError("Depth size mismatch")
    else:
        out = [
            model(
                {
                    "tar_rgb": x.permute(0, 2, 3, 1)[:, None],
                    "tar_msk": torch.ones((1, 1, side, side), dtype=torch.long),
                }
            )[0]["normals"]
        ]
        if out[0].shape[-3:] != (3, side, side):
            raise ValueError("Normal size mismatch")
    return torch.__version__, [y.numpy() for y in out]


def run(name, path):
    if path.suffix == ".pt":
        version, out = torch_run(name, path)
    elif path.suffix == ".task":
        import mediapipe as mp

        version = mp.__version__
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((256, 256, 3), np.uint8))
        task = mp.tasks.vision.FaceLandmarker
        with task.create_from_model_path(str(path)) as detector:
            if detector.detect(image).face_landmarks:
                raise ValueError("Unexpected face on blank frame")
        return {"runtime": version, "negative_control": "no_face"}
    else:
        import onnxruntime as rt

        rt.disable_telemetry_events()
        version = rt.__version__
        opt = rt.SessionOptions()
        opt.intra_op_num_threads = 4
        sess = rt.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        arg = sess.get_inputs()[0]
        h, w, c = {
            "face-parsing": (512, 512, 19),
            "sapiens": (1024, 768, 3),
            "depth-anything-v2-small": (518, 518, 1),
        }.get(name, (120, 120, 62))
        x = np.linspace(-1, 1, 3 * h * w, dtype=np.float32).reshape(1, 3, h, w)
        out = sess.run(None, {arg.name: x})
        y = out[0]
        if (
            (c == 62 and y.size != 62)
            or (c == 1 and y.shape[-2:] != (h, w))
            or (c in (3, 19) and y.shape[1] != c)
        ):
            raise ValueError(f"{name} shape {y.shape}")
    if not all(a.size and np.isfinite(a).all() for a in out):
        raise ValueError("Invalid output")
    return {"runtime": version, "shapes": [list(a.shape) for a in out]}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], Path(sys.argv[2]))))
