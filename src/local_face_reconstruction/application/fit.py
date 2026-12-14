"""Explicit stage order. Fitting has no reference or evaluation parameter."""

from pathlib import Path
from uuid import uuid4

from local_face_reconstruction.adapters import media
from local_face_reconstruction.adapters.artifacts import StageStore, lock, publish
from local_face_reconstruction.adapters.blender import scene_job
from local_face_reconstruction.adapters.bundle import freeze
from local_face_reconstruction.adapters.runtime import package_digest
from local_face_reconstruction.contracts.records import (
    SurfaceSolver,
    Tools,
    digest,
    file_hash,
    load,
    require,
)
from local_face_reconstruction.geometry.mesh import check_audit, dimensions


def check_scene(folder):
    with (folder / "head.blend").open("rb") as stream:
        # A valid Blender file can start with a Zstandard frame. Reopening it
        # in a fresh Blender instance is the authoritative check.
        prefix = stream.read(7)
        require(
            prefix == b"BLENDER" or prefix.startswith(b"\x28\xb5\x2f\xfd"),
            "Unsupported scene header",
        )


def check_preview(folder, mesh):
    check_audit(load(mesh), load(folder / "audit.json"))
    with (folder / "preview.png").open("rb") as stream:
        require(stream.read(8) == b"\x89PNG\r\n\x1a\n", "Invalid preview")


def fit(tools: Tools, source: Path, root: Path, solver: SurfaceSolver, *, resume: bool):
    with lock(root):
        require(not (root / "freeze.json").exists(), "The run is frozen", "isolation")
        spec = root / "run.json"
        if resume:
            require(spec.is_file(), "No unfinished run to resume", "isolation")
        else:
            require(
                {p.name for p in root.iterdir()} == {".writer.lock"},
                "Use a new empty workspace",
                "isolation",
            )
        sources = media.inventory(source)
        inputs = digest([s.record() for s in sources])
        release = digest([package_digest(), solver.implementation_sha256])
        binding = {
            "schema": "run.v1",
            "inventory": inputs,
            "release": release,
            "runtime": tools.runtime_sha256,
        }
        if resume:
            current = load(spec)
            run_id = current["run_id"]
            require(
                current == {**binding, "run_id": run_id},
                "Inputs or environment changed. Start a new run.",
            )
        else:
            run_id = uuid4().hex
            publish(spec, {**binding, "run_id": run_id})
        work = root / "work"
        work.mkdir(exist_ok=True)
        require(not work.is_symlink() and not work.is_junction(), "Linked workspace", "isolation")
        store = StageStore(work, run_id, release, tools.runtime_sha256, resume)
        views = store.run(
            "intake",
            {"inventory": inputs},
            {"size": media.SIZE, "frame_limit": media.LIMIT},
            {"frames.raw": "grayscale.v1", "views.json": "views.v1"},
            lambda p: media.decode(tools.ffmpeg, sources, p),
            media.check_views,
        )
        surface = store.run(
            "surface",
            {"views": file_hash(views / "views.json"), "pixels": file_hash(views / "frames.raw")},
            {"frame": "head"},
            {"mesh.json": "surface.v1"},
            lambda p: solver.solve(views, p),
            lambda p: dimensions(load(p / "mesh.json")),
        )
        mesh = surface / "mesh.json"
        scene = store.run(
            "build",
            {"surface": file_hash(mesh)},
            {"material": "clay"},
            {"head.blend": "scene.v1"},
            lambda p: scene_job(tools.blender, "build", mesh, p),
            check_scene,
        )
        blend = scene / "head.blend"
        audit = store.run(
            "inspect",
            {"scene": file_hash(blend), "surface": file_hash(mesh)},
            {"engine": "cycles_cpu"},
            {"audit.json": "mesh_audit.v1", "preview.png": "preview.v1"},
            lambda p: scene_job(tools.blender, "inspect", blend, p, expected_mesh=mesh),
            lambda p: check_preview(p, mesh),
        )
        stages = {"intake": views, "surface": surface, "build": scene, "inspect": audit}
        freeze(root, run_id, stages)
        return {"status": "frozen", "run_id": run_id, "stages": list(stages)}
