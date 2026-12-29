"""Offline specialist pilot. Use only a verified store and trusted detail maps."""

import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import onnxruntime as rt

os.environ.update(HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4")
import numpy as np


def load_model(name, path):
    import torch

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    if name == "real-dense-face-s":
        from models.realdenseface import RealDenseFace

        model = RealDenseFace(dino_pretrained=False, dpt_mode="b")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    elif name == "face-depth":
        from depth_anything_v2.dpt import DepthAnythingV2

        model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["ema_model"]
    else:
        import typing
        from collections import defaultdict
        from types import SimpleNamespace as NS

        from localpixel import Network

        class Record:
            pass

        safe = [
            (Record, "omegaconf." + k)
            for k in [
                "dictconfig.DictConfig",
                "base.ContainerMetadata",
                "listconfig.ListConfig",
                "nodes.AnyNode",
                "base.Metadata",
            ]
        ]
        with torch.serialization.safe_globals([*safe, typing.Any, dict, list, int, defaultdict]):
            data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        state = {k[4:]: v for k, v in data.items() if k.startswith("net.")}
        cfg = NS(
            n_views=1,
            model=NS(
                feature_map_type="DINO",
                encoder_backbone="vit_base_patch16_224.dino",
                finetune_backbone=False,
                use_pos_enc=False,
                embedding_dim=768,
                num_heads=8,
                num_layers=6,
                vol_embedding_out_dim=40,
                prediction_type="normals",
                conv_dec=True,
                pred_conf=False,
                use_plucker=False,
                pred_disentangled=False,
                use_uv_enc=False,
            ),
        )
        model = Network(cfg)
        del model.dir_norm_uv, model.uv_enc_mlp
    model.load_state_dict(state, strict=True)
    del state
    model.eval()
    return model


def asset(folder, name):
    lock = Path(__file__).resolve().parents[1] / "models.lock.json"
    row = next(x for x in json.loads(lock.read_bytes())["models"] if x["id"] == name)
    p = folder / row["local_file"]
    with p.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(name)
    return p


def run(name, assets, maps, out, ids):
    import torch

    torch.manual_seed(42)
    torch.backends.mkldnn.enabled = name != "face-depth"
    path = asset(assets, name)
    if name == "sapiens":
        rt.disable_telemetry_events()
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 6
        net = rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    else:
        net = load_model(name, path)
    if name == "real-dense-face-s":
        net.build_inference_cache()
        grid = (
            torch.from_numpy(np.load(asset(assets, "real-dense-face-uv"))["vertex_uvs"]).float()[
                None, :, None
            ]
            * 2
            - 1
        )
    for i in ids:
        dest = out / f"{name}-{i}.npz"

        with np.load(maps / f"{i}.npz") as data:
            rgb = data["crop"][:, :, ::-1].copy() / 255.0
            labels = data["labels"]
            source = data["source"]
        with (maps / f"{i}.npz").open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
        if dest.exists():
            with np.load(dest) as cache:
                if (
                    str(cache["crop_digest"]) != fingerprint
                    or str(cache["source"]) != str(source)
                    or not all(
                        np.isfinite(cache[k]).all() for k in cache.files if k.startswith("arr_")
                    )
                ):
                    raise ValueError("Invalid cached measurement")
            continue
        x = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype("f")
        if name == "sapiens":
            x = cv2.copyMakeBorder(cv2.resize(x, (768, 768)), 128, 128, 0, 0, cv2.BORDER_REPLICATE)
            y = net.run(None, {net.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][
                0
            ].transpose(1, 2, 0)
            result = [cv2.resize(y, (768, 1024))[128:896]]
        elif name == "pixel3dmm-normals":
            mask = torch.from_numpy(((labels > 0) & (labels <= 12)).astype("int64"))[None, None]
            y = (
                net(
                    {"tar_rgb": torch.tensor(rgb, dtype=torch.float32)[None, None], "tar_msk": mask}
                )[0]["normals"][0, 0]
                .permute(1, 2, 0)
                .numpy()
            )
            result = [y[:, :, [0, 2, 1]] * [1, -1, -1]]
        elif name == "face-depth":
            x = torch.from_numpy(cv2.resize(x, (518, 518))).permute(2, 0, 1)[None].contiguous()
            y = net(x).squeeze().numpy()
            result = [cv2.resize(y, (512, 512))]
        else:
            x = torch.from_numpy(x).permute(2, 0, 1)[None].contiguous()
            result = [
                torch.nn.functional.grid_sample(a, grid, align_corners=False)[0, :, :, 0].T.numpy()
                for a in net(x)
            ]
        if any(not np.isfinite(y).all() or np.ptp(y) < 1e-7 for y in result):
            raise ValueError(f"Bad output {name} {i}")
        tmp = dest.with_suffix(".partial.npz")
        np.savez(tmp, *result, source=source, crop_digest=fingerprint)
        tmp.replace(dest)
        print(name, i, flush=True)


if __name__ == "__main__":
    assets, maps, out = map(Path, sys.argv[1:4])
    out.mkdir(exist_ok=True)
    names = ["face-depth", "real-dense-face-s", "pixel3dmm-normals", "sapiens"]
    if sys.argv[4] in names:
        names = [sys.argv[4]]
    for name in names:
        run(name, assets, maps, out, [i for i in sys.argv[4:] if i.isdecimal()])
