"""Geometry checks shared by the solver boundary and the independent reviewer."""

import math

from local_face_reconstruction.contracts.records import require


def vector(value, *, positive=False):
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(
            type(x) in (float, int) and math.isfinite(x) and (not positive or x > 0) for x in value
        )
    )


def dimensions(mesh: dict) -> list[float]:
    require(
        mesh.get("schema") == "surface.v1" and mesh.get("frame") == "head", "Unknown surface frame"
    )
    vertices = mesh.get("vertices")
    faces = mesh.get("faces")
    require(
        isinstance(vertices, list) and vertices and all(map(vector, vertices)), "Invalid vertices"
    )
    require(isinstance(faces, list) and faces, "Missing faces")
    for face in faces:
        require(
            isinstance(face, list)
            and len(face) in (3, 4)
            and all(type(i) is int and 0 <= i < len(vertices) for i in face)
            and len(set(face)) == len(face),
            "Invalid face indices",
        )
    spans = [max(axis) - min(axis) for axis in zip(*vertices, strict=True)]
    require(vector(spans, positive=True), "Degenerate surface", "quality")
    return spans


def check_audit(mesh: dict, report: dict) -> None:
    spans = dimensions(mesh)
    require(report.get("schema") == "mesh_audit.v1", "Unexpected audit version")
    require(
        report["vertices"] == len(mesh["vertices"]) and report["faces"] == len(mesh["faces"]),
        "Reopened topology differs",
        "quality",
    )
    require(
        report["topology_matches"] is True and 0 <= report["max_vertex_error"] < 1e-5,
        "Reopened surface differs from the solver output",
        "quality",
    )
    actual = report["dimensions_head"]
    require(
        vector(actual, positive=True) and math.dist(actual, spans) < 1e-5,
        "Reopened dimensions differ",
        "quality",
    )
    for key in ("zero_area_faces", "loose_edges", "nonmanifold_edges", "intersection_pairs"):
        require(report[key] == 0, f"Mesh failed inspection ({key})", "quality")
