"""Candidate publication and read-only verification shared with QA."""

import shutil
import tempfile
from pathlib import Path

from local_face_reconstruction.adapters.artifacts import describe, publish
from local_face_reconstruction.contracts.records import file_hash, load, require, write
from local_face_reconstruction.geometry.mesh import check_audit

CONTENTS = {
    "mesh.json": "surface.v1",
    "head.blend": "scene.v1",
    "audit.json": "mesh_audit.v1",
    "preview.png": "preview.v1",
}


def freeze(root: Path, run_id: str, stages: dict[str, Path]):
    target = root / "candidate"
    receipts = {name: file_hash(folder / "receipt.json") for name, folder in stages.items()}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        pending = Path(tmp) / "candidate"
        pending.mkdir()
        for folder in stages.values():
            for name in CONTENTS:
                if (folder / name).is_file():
                    shutil.copyfile(folder / name, pending / name)
        manifest = {
            "schema": "candidate.v1",
            "run_id": run_id,
            "files": describe(pending, CONTENTS),
            "receipts": receipts,
        }
        write(pending / "manifest.json", manifest)
        if target.exists():
            # A crash can occur between publishing the directory and its freeze receipt.
            require(
                describe(target, CONTENTS, ("manifest.json",)) == manifest["files"]
                and load(target / "manifest.json") == manifest,
                "Incomplete or conflicting candidate",
            )
        else:
            pending.rename(target)
    publish(
        root / "freeze.json",
        {
            "schema": "freeze.v1",
            "run_id": run_id,
            "manifest_sha256": file_hash(target / "manifest.json"),
        },
    )


def verify(candidate: Path, receipt: Path):
    stamp = load(receipt)
    actual = describe(candidate, CONTENTS, ("manifest.json",))
    path = candidate / "manifest.json"
    require(
        stamp["schema"] == "freeze.v1" and file_hash(path) == stamp["manifest_sha256"],
        "Freeze receipt mismatch",
    )
    manifest = load(path)
    require(
        manifest["schema"] == "candidate.v1"
        and manifest["run_id"] == stamp["run_id"]
        and manifest["files"] == actual,
        "Candidate content mismatch",
    )
    report = load(candidate / "audit.json")
    check_audit(load(candidate / "mesh.json"), report)
    return stamp, report
