"""Local multi-light facial patch inversion. No external weights or image transfers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def band(a):
    return a - F.avg_pool2d(a, 7, 1, 3, count_include_pad=False)


def grad(x):
    v = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return 0.5 * (v[:, :, 1:-1, 2:] - v[:, :, 1:-1, :-2]), 0.5 * (
        v[:, :, 2:, 1:-1] - v[:, :, :-2, 1:-1]
    )


def net():
    return nn.Sequential(
        nn.Conv2d(10, 20, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(20, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 2, 1),
    )


def features(y, c, lx, ly, w):
    y = band(y) / 0.035
    c = band(c) / 0.034
    w = w / w.sum(1, keepdim=True).clamp(min=0.05)

    def mean(v):
        return (v * w).sum(1, keepdim=True)

    a = mean(y)
    dx, dy = grad(y)
    residual = y - a
    return torch.cat(
        [
            a,
            mean(c),
            mean(residual * lx),
            mean(residual * ly),
            mean(dx * lx + dy * ly),
            mean(residual.abs()),
            mean(lx),
            mean(ly),
            mean(lx**2),
            mean(ly**2),
        ],
        1,
    ).clamp(-5, 5)


def inputs(cache, solve):
    with np.load(cache / "surface.npz") as data:
        mask = data["mask"]
    meta = json.loads((cache / "capture.json").read_bytes())
    views = meta["train"]
    if len(views) < 3 or set(views) & set(meta["check"]):
        raise ValueError("Invalid camera selection")
    planes = np.zeros((5, len(views), *mask.shape), "f")
    for j, i in enumerate(views):
        with np.load(solve / f"light-{i}.npz") as row:
            planes[:4, j][:, mask] = row["inputs"].T
            planes[4, j][mask] = row["weight"]
    return torch.from_numpy(planes), mask


def synth(texture):
    y, c, lx, ly, w = texture
    count, _, h, b = y.shape
    shape = (count, 1, h, b)

    def noise():
        return torch.randn(shape)

    def blur(x):
        return F.avg_pool2d(x, 3, 1, 1)

    def amount():
        return torch.rand(count, 1, 1, 1)

    # Start with pigmentation and lighting gradients sampled from real
    # facial skin. Add pits, creases, distinct pigment and camera residuals.
    pits = (noise() - 1.6).clamp(min=0)
    folds = F.avg_pool2d(noise(), (3, 9), 1, (1, 4)) * 5
    height = -(pits + blur(pits) * 4) * (0.045 + 0.12 * amount()) - 0.052 * folds.clamp(min=0.7)
    height += blur(noise()) * 0.05
    skin = 0.6 * band(y[:, :1]).clamp(-0.09, 0.09)
    tint = blur(noise()) * 0.068
    pigment = skin + tint + noise() * 0.007
    chroma = 0.5 * band(c[:, :1]).clamp(-0.08, 0.08) + tint * 0.75
    dx, dy = grad(height)
    lx = lx + torch.randn(count, y.shape[1], 1, 1) * 0.27
    ly = ly + torch.randn(count, y.shape[1], 1, 1) * 0.27
    obs = pigment - lx * dx - ly * dy
    obs = obs.lerp(blur(obs), torch.rand(count, y.shape[1], 1, 1) * 0.67)
    obs += torch.randn_like(y) * 0.009 + band(y).clip(-0.09, 0.09) * 0.26
    chroma = chroma + torch.randn_like(c) * 0.012
    return features(obs, chroma, lx, ly, w), torch.cat(
        [band(height) / 0.04, band(pigment) / 0.035], 1
    )


def run(cache, solve, out):
    torch.manual_seed(301)
    torch.set_num_threads(5)
    planes, mask = inputs(cache, solve)
    centers = torch.nonzero((planes[4].sum(0) > 1.65)[16:-16, 16:-16]) + 16
    if len(centers) < 100:
        raise ValueError("Insufficient supported skin")

    def batch(n, test=False):
        pts = centers[(centers[:, 1] < planes.shape[-1] * 0.47) == test]
        return synth(
            torch.stack(
                [
                    planes[:, :, y - 12 : y + 12, x - 12 : x + 12]
                    for y, x in pts[torch.randint(len(pts), (n,))].tolist()
                ],
                1,
            )
        )

    model = net()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    valid, truth = batch(96, True)
    for k in range(720):
        x, y = batch(12)
        opt.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model(x)[:, :, 6:-6, 6:-6], y[:, :, 6:-6, 6:-6], beta=0.32)
        loss.backward()
        opt.step()
        if k == 540:
            opt.param_groups[0]["lr"] = 0.0006
        if k % 180 == 0:
            print(k, loss.item(), flush=True)
    model.eval()
    with torch.inference_mode():

        def predict(x):
            blank = x.clone()
            blank[:, :6] = 0
            return model(x) - model(blank)

        def error(x):
            return (
                (x - truth)[:, :, 6:-6, 6:-6].abs().mean((0, 2, 3)) * torch.tensor([0.04, 0.035])
            ).tolist()

        base = error(torch.cat([torch.zeros_like(valid[:, :1]), valid[:, :1]], 1))
        actual = error(predict(valid))
        print("Height and diffuse MAE", base, actual, flush=True)
        if actual[0] >= base[0]:
            raise ValueError("No relief improvement")
        out.mkdir(parents=True)
        torch.save(model.state_dict(), out / "skin.pt")
        blocks = []
        for i in range(0, mask.shape[0], 64):
            start = max(0, i - 12)
            x = features(*(a[None] for a in planes[:, :, start : i + 76]))
            blocks.append(predict(x)[:, :, i - start : i - start + 64])
        result = torch.cat(blocks, 2)[0].numpy()[:, mask]
        np.savez(out / "detail.npz", height=result[0] * 0.04, diffuse=result[1] * 0.035)
        stats = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "samples": 720 * 12,
            "validation": 96,
            "baseline_mae": base,
            "model_mae": actual,
            "real_std": result.std(1).tolist(),
        }
        (out / "training.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ["cache", "solve", "out"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
