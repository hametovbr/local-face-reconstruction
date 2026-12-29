"""Fit a small local patch estimator for band-limited relief and diffuse detail.

Only synthetic fields enter training. The output is a shading hypothesis in
texel units. It is not a measurement of the subject's pore depths.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network():
    # Keep zero signal at zero for inputs without high-frequency evidence.
    return nn.Sequential(
        nn.Conv2d(6, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 2, 1),
    )


def band(x):
    return x - F.avg_pool2d(x, 7, stride=1, padding=3, count_include_pad=False)


def gradient(x):
    u = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return (u[:, :, 1:-1, 2:] - u[:, :, 1:-1, :-2]) * 0.5, (
        u[:, :, 2:, 1:-1] - u[:, :, :-2, 1:-1]
    ) * 0.5


def inputs(log_y, log_br, lx, ly):
    """Luminance and blue/red in natural log units, light in UV image axes."""
    y = band(log_y) / 0.04
    br = band(log_br) / 0.034
    dx, dy = gradient(y)
    return torch.cat([y, br, dx * lx, dy * ly, y * lx, y * ly], dim=1).clamp(-5, 5)


def samples(count, edge=28):
    dims = (count, 1, 1, 1)

    def noise():
        return torch.randn(count, 1, edge, edge)

    def field():
        a = noise()
        for _ in range(2):
            a = F.avg_pool2d(a, 3, stride=1, padding=1)
        return a * 4 + noise() * 0.18

    amp = torch.rand(dims)
    # Independent pigmentation, achromatic grain, shallow pits, ridges and
    # low frequency exposure. Randomize slope, blur and noise for every crop.
    h = field() * (0.008 + 0.094 * amp)
    h += 0.032 * (F.avg_pool2d(noise(), 3, stride=1, padding=1) * 3).clamp(max=0)
    pigment = field() * (0.012 + torch.rand(dims) * 0.053)
    diffuse = pigment + field() * 0.017 + noise() * 0.005
    br = pigment * (0.28 + torch.rand(dims) * 0.8) + noise() * 0.009
    lx = torch.randn(dims).clamp(-2, 2) * 0.49
    ly = torch.randn(dims).clamp(-2, 2) * 0.49
    dx, dy = gradient(h)
    y = diffuse - dx * lx - dy * ly + noise() * (0.003 + torch.rand(dims) * 0.011)
    blur = torch.rand(dims) * 0.85
    y = y.lerp(F.avg_pool2d(y, 3, stride=1, padding=1), blur)
    br = br.lerp(F.avg_pool2d(br, 3, stride=1, padding=1), blur)
    x = inputs(y, br, lx + torch.randn(dims) * 0.11, ly + torch.randn(dims) * 0.11)
    target = torch.cat([band(h) / 0.05, band(diffuse) / 0.04], 1)
    return x, target


def fit(out, steps=600, seed=391):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    net = network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.0005)
    valid, truth = samples(96)
    for step in range(steps):
        if step == int(0.8 * steps):
            optimizer.param_groups[0]["lr"] = 0.0006
        x, y = samples(16)
        optimizer.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(net(x)[:, :, 5:-5, 5:-5], y[:, :, 5:-5, 5:-5], beta=0.45)
        loss.backward()
        optimizer.step()
        if step % 150 == 0:
            print(step, loss.item(), flush=True)
    net.eval()
    with torch.inference_mode():
        pred = net(valid) - net(torch.zeros_like(valid))

        def error(a):
            return (a - truth)[:, :, 5:-5, 5:-5].abs().mean((0, 2, 3))

        base = error(torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :1]], 1))
        actual = error(pred)
        report = {
            "synthetic_patches": steps * 16,
            "seed": seed,
            "test_patches": len(valid),
            "parameter_count": sum(p.numel() for p in net.parameters()),
            "height_texel_mae": float(0.05 * actual[0]),
            "flat_height_mae": float(0.05 * base[0]),
            "log_diffuse_mae": float(0.04 * actual[1]),
            "brightness_copy_mae": float(0.04 * base[1]),
        }
    print(report, flush=True)
    if not torch.all(actual < base):
        raise ValueError("Synthetic validation failed")
    out.mkdir(parents=True)
    torch.save(net.state_dict(), out / "relief.pt")
    (out / "training.json").write_text(json.dumps(report, indent=2))


def predict(net, planes):
    # A halo covers the filter, both central differences and the CNN.
    x = torch.from_numpy(planes).permute(2, 0, 1)[None]
    pieces = []
    with torch.inference_mode():
        for i in range(0, x.shape[2], 96):
            start = max(0, i - 12)
            a = inputs(*x[:, :, start : i + 108].split(1, 1))
            pred = net(a) - net(torch.zeros_like(a))
            pieces.append(pred[:, :, i - start : i - start + 96])
    return torch.cat(pieces, 2)[0].permute(1, 2, 0).numpy()


def infer(cache, lighting, model):
    torch.set_num_threads(4)
    net = network()
    net.load_state_dict(torch.load(model / "relief.pt", weights_only=True, map_location="cpu"))
    net.eval()
    with np.load(cache / "surface.npz") as data:
        mask = data["mask"]
    meta = json.loads((cache / "capture.json").read_bytes())
    total = np.zeros(int(mask.sum()), "f")
    sums = np.zeros((len(total), 2), "f")
    for i in meta["train"]:
        with np.load(lighting / f"light-{i}.npz") as row:
            field = np.zeros((*mask.shape, 4), "f")
            field[mask] = row["inputs"]
            pred = predict(net, field)[mask] * [0.05, 0.04]
            w = row["weight"]
        # Dark features and occlusions have little calibrated height evidence.
        # Softly prefer the well registered primary capture.
        w *= 1.6 if i == meta["train"][0] else 1.0
        total += w
        sums += w[:, None] * pred
        print(i, np.std(pred[w > 0.25], axis=0), flush=True)
    maps = sums / (total[:, None] + 0.4)
    if not np.isfinite(maps).all():
        raise ValueError("Invalid patch prediction")
    np.savez(lighting / "micro.npz", height=maps[:, 0], diffuse=maps[:, 1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out", type=Path, required=True, help="Local directory for the trained weights"
    )
    p.add_argument("--cache", type=Path)
    p.add_argument("--lighting", type=Path)
    args = p.parse_args()
    if args.cache is None and args.lighting is None:
        fit(args.out)
    elif args.cache is None or args.lighting is None:
        p.error("Both --cache and --lighting are required for inference")
    else:
        infer(args.cache, args.lighting, args.out)
