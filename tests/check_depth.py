"""Reproduce the intermittent FaceDepth CPU failure outside a portrait run."""

import argparse
import subprocess
from pathlib import Path

from local_face_reconstruction.adapters.assets import LOCK, manifest, valid


def check(python, store, attempts):
    if attempts < 2:
        raise ValueError("Use at least two fresh processes")
    row = next(m for m in manifest() if m["id"] == "face-depth")
    path = store / "assets" / row["local_file"]
    if not valid(path, row):
        raise ValueError("Invalid asset")
    probe = LOCK.parent / "adapters/probe.py"
    failures = []
    for i in range(1, attempts + 1):
        p = subprocess.run([python, "-I", probe, row["id"], path], timeout=600, check=False)
        if p.returncode:
            failures.append(i)
    print(f"{attempts - len(failures)}/{attempts} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    check(args.python, args.store, args.attempts)
