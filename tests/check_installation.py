"""Post-installation acceptance checks. Use the inference interpreter with NumPy."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def require(value, label):
    if not value:
        raise AssertionError(label)


def validate(folder):
    with np.load(folder / "basis.npz", allow_pickle=False) as arrays:
        require(arrays["std"].size == arrays["mean"].size == 62, "3DDFA parameter count")
        require(all(np.isfinite(arrays[k]).all() for k in arrays.files), "Basis values")
    with np.load(folder / "bindings.npz", allow_pickle=False) as arrays:
        v = arrays["vertices"]
        f = arrays["faces"]
        mirror = arrays["mirror"]
        surface = json.loads((folder / "mesh.json").read_bytes())
        require(
            np.array_equal(v, surface["vertices"]) and np.array_equal(f, surface["faces"]),
            "Neutral base",
        )
        require(arrays["uv"].shape == (*f.shape, 2), "Per-corner UVs")
        require(np.array_equal(mirror[mirror], np.arange(len(v))), "Mirror involution")
        require(arrays["morph"].shape == v.shape and np.any(arrays["morph"]), "Separate morph")
        require(np.ptp(v[arrays["neck"], 1]) < 1e-8, "Planar neck ring")
        require(arrays["eyes"].shape == (2, 3), "Eye joint positions")
        for region in ("eyelids", "nose", "lips"):
            mask = arrays[region]
            require(mask.any() and np.array_equal(mask, mask[mirror]), region)
        anchors = arrays["anchors"]
        bary = arrays["barycentric"]
        require(anchors.shape == bary.shape == (468, 3), "Landmark coverage")
        require(np.allclose(bary.sum(1), 1) and bary.min() >= -1e-7, "Barycentric weights")
        triangles = {tuple(row) for row in np.vstack([f[:, [0, 1, 2]], f[:, [2, 3, 0]]])}
        require(all(tuple(face) in triangles for face in anchors), "Anchors on template")
        points = (v[anchors] * bary[:, :, None]).sum(1)
        require(
            points[33, 0] < points[263, 0] and points[10, 1] > points[152, 1],
            "Landmark orientation",
        )
        audit = json.loads((folder / "audit.json").read_bytes())
        require(
            audit["boundary_edges"] == len(arrays["neck"]) and audit["intersection_pairs"] == 0,
            "Mesh audit",
        )
        return hashlib.sha256(f.astype("<i4").tobytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portrait", required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(subprocess.check_output([args.portrait, "verify", "--store", args.store]))
    require(
        result["status"] == "ready" and result["assets"] == 15 and result["probes"] == 9,
        "CLI status",
    )
    state = json.loads((args.store / "ready.json").read_bytes())
    require(
        validate(Path(result["template"])) == state["template"]["topology"], "Topology fingerprint"
    )
    print("PASS - full installation and neutral template contracts")
