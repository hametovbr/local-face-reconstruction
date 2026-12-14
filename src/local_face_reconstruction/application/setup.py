"""Full model installation and CPU compatibility checks in isolated processes."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from local_face_reconstruction.adapters.artifacts import describe
from local_face_reconstruction.adapters.assets import LOCK, install, manifest, valid
from local_face_reconstruction.adapters.blender import scene_job
from local_face_reconstruction.adapters.runtime import execute, package_digest, read_tools
from local_face_reconstruction.contracts.records import (
    WorkflowError,
    file_hash,
    load,
    require,
    write,
)
from local_face_reconstruction.geometry.mesh import check_audit

PACKAGE = LOCK.parent
OUTPUTS = {
    "mesh.json": "surface.v1",
    "front.png": "image.v1",
    "bindings.npz": "bindings.v1",
    "basis.npz": "basis.v1",
    "head.blend": "scene.v1",
    "preview.png": "preview.v1",
    "audit.json": "mesh_audit.v1",
}


def worker(python, script, *args):
    try:
        proc = execute([python, "-I", PACKAGE / script, *args], timeout=600)
        return json.loads(proc.stdout.splitlines()[-1])
    except WorkflowError as e:
        cause = e.__cause__
        if isinstance(cause, subprocess.CalledProcessError) and cause.stderr:
            raise WorkflowError(
                "setup",
                script
                + " "
                + str(args[0])
                + " "
                + cause.stderr.decode(errors="replace").splitlines()[-1][:240],
            ) from e
        raise


def dependencies(python):
    # The inference environment is a separately provisioned virtual environment.
    site = python.parent.parent / "Lib/site-packages"
    if not site.is_dir():
        (site,) = python.parent.parent.glob("lib/python*/site-packages")
    packages = sorted(p.name for p in site.glob("*.dist-info"))
    sources = [
        site / "localpixel.py",
        *(site / "models").rglob("*.py"),
        *(site / "depth_anything_v2").rglob("*.py"),
    ]
    return {
        "distributions": packages,
        "implementations": {p.relative_to(site).as_posix(): file_hash(p) for p in sources},
    }


def verify(store):
    tools = read_tools(store)
    missing = [
        m["local_file"] for m in manifest() if not valid(store / "assets" / m["local_file"], m)
    ]
    require(not missing, "Missing or corrupt: " + ", ".join(missing), "setup")
    require((store / "ready.json").is_file(), "Qualification incomplete. Run init.", "setup")
    state = load(store / "ready.json")
    require(
        Path(state["generation"]).name == state["generation"]
        and state["generation"].startswith("release-"),
        "Invalid generation",
    )
    folder = store / "generated" / state["generation"]
    require(
        state["lock"] == file_hash(LOCK)
        and state["runtime"] == tools.runtime_sha256
        and state["package"] == package_digest()
        and state["files"] == describe(folder, OUTPUTS)
        and state["python_hash"] == file_hash(Path(state["python"]))
        and state["dependencies"] == dependencies(Path(state["python"]))
        and set(state["probes"]) == {m["id"] for m in networks()},
        "Re-run init to qualify the current installation",
        "setup",
    )
    return {
        "status": "ready",
        "models_ready": True,
        "assets": 15,
        "probes": len(state["probes"]),
        "template": str(folder),
    }


def networks():
    return [m for m in manifest() if m["local_file"].endswith((".pt", ".task", ".onnx"))]


def setup(store, source, download, python):
    tools = read_tools(store)
    root = store / "assets"
    python = python.absolute()
    copied = install(root, source, download)
    generated = store / "generated"
    generated.mkdir(exist_ok=True)
    require(
        not generated.is_symlink() and not generated.is_junction(),
        "Linked template output",
        "isolation",
    )
    with tempfile.TemporaryDirectory(dir=generated) as tmp:
        base = Path(tmp)
        folder = base / "template"
        folder.mkdir()
        template = worker(python, "geometry/template.py", root, folder)
        for action, source_file in (("build", "mesh.json"), ("inspect", "head.blend")):
            scratch = base / action / "outputs"
            scratch.mkdir(parents=True)
            scene_job(
                tools.blender,
                action,
                folder / source_file,
                scratch,
                expected_mesh=folder / "mesh.json" if action == "inspect" else None,
            )
            for path in scratch.iterdir():
                path.rename(folder / path.name)
        check_audit(load(folder / "mesh.json"), load(folder / "audit.json"))
        probes = {}
        for m in networks():
            print("Checking " + m["id"], file=sys.stderr, flush=True)
            probes[m["id"]] = worker(python, "adapters/probe.py", m["id"], root / m["local_file"])
        state = {
            "schema": "installation.v1",
            "lock": file_hash(LOCK),
            "package": package_digest(),
            "python": str(python),
            "python_hash": file_hash(python),
            "dependencies": dependencies(python),
            "runtime": tools.runtime_sha256,
            "files": describe(folder, OUTPUTS),
            "generation": "release-" + base.name,
            "template": template,
            "probes": probes,
        }
        write(base / "ready.json", state)
        folder.rename(generated / state["generation"])
        (base / "ready.json").replace(store / "ready.json")
    return {
        "status": "ready",
        "models_ready": True,
        "installed": copied,
        "template": template,
        "probes": probes,
    }
