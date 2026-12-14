"""A narrow geometry comparison. A technical pass never implies visual acceptance."""

from pathlib import Path

from local_face_reconstruction.adapters.artifacts import publish
from local_face_reconstruction.adapters.bundle import verify
from local_face_reconstruction.contracts.records import file_hash, load, require
from local_face_reconstruction.geometry.mesh import vector


def review(candidate: Path, receipt: Path, reference: Path, out: Path) -> dict:
    require(not out.exists(), "Choose a new review directory", "isolation")
    stamp, audit = verify(candidate, receipt)
    expected = load(reference)
    require(
        expected.get("schema") == "dimensions.v1"
        and vector(expected["dimensions_head"], positive=True)
        and vector(expected["tolerance"], positive=True),
        "Invalid comparison protocol",
    )
    errors = [
        abs(a - b)
        for a, b in zip(audit["dimensions_head"], expected["dimensions_head"], strict=True)
    ]
    passed = all(d <= t for d, t in zip(errors, expected["tolerance"], strict=True))
    result = {
        "schema": "review.v1",
        "status": "pass" if passed else "needs_revision",
        "scope": "geometry_dimensions",
        "run_id": stamp["run_id"],
        "visual_acceptance": "pending",
        "manifest_sha256": stamp["manifest_sha256"],
        "reference_sha256": file_hash(reference),
        "absolute_error": errors,
        "audit": audit,
    }
    out.mkdir(parents=True)
    publish(out / "review.json", result)
    return result
