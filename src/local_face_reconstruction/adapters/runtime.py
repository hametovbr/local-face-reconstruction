"""Versioned tool inventory and bounded local process execution."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from local_face_reconstruction.adapters.artifacts import publish
from local_face_reconstruction.contracts.records import (
    Tools,
    WorkflowError,
    digest,
    file_hash,
    load,
    require,
)


def execute(args, *, cwd=None, timeout=120, data=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "BLENDER_"))}
    try:
        result = subprocess.run(
            args, cwd=cwd, env=env, input=data, capture_output=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WorkflowError("worker", f"{Path(args[0]).name} could not start or timed out") from exc
    if result.returncode:
        # Keep native diagnostics in the exception chain, never print private media paths.
        raise WorkflowError(
            "worker", f"{Path(args[0]).name} exited with code {result.returncode}"
        ) from subprocess.CalledProcessError(result.returncode, args, result.stdout, result.stderr)
    return result


def package_digest():
    root = Path(__file__).resolve().parents[1]
    return digest(
        {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*.py"))}
    )


def _fingerprint(paths):
    return {name: {"path": str(path), "sha256": file_hash(path)} for name, path in paths.items()}


def initialize(store: Path, ffmpeg: str, blender: str) -> dict:
    paths = {}
    versions = {}
    for name, exe, flag in (("ffmpeg", ffmpeg, "-version"), ("blender", blender, "--version")):
        found = shutil.which(exe)
        require(found, f"Supply a working --{name} executable", "setup")
        path = Path(found).resolve(strict=True)
        version = execute([path, flag], timeout=30).stdout.decode(errors="replace").splitlines()
        require(version and name in version[0].lower(), f"Unexpected {name} executable", "setup")
        paths[name] = path
        versions[name] = version[0]
    state = {"schema": "tools.v1", "tools": _fingerprint(paths), "versions": versions}
    store.mkdir(parents=True, exist_ok=True)
    target = store / "tools.json"
    if target.exists():
        require(load(target) == state, "Tool selection changed. Use a fresh store.", "setup")
    else:
        publish(target, state)
    return {"status": "tools_checked", "versions": versions, "models_ready": False}


def read_tools(store: Path) -> Tools:
    path = store / "tools.json"
    require(path.is_file(), "Run portrait init first", "setup")
    state = load(path)
    require(state.get("schema") == "tools.v1", "Invalid tool record", "setup")
    paths = {name: Path(state["tools"][name]["path"]) for name in ("ffmpeg", "blender")}
    require(
        all(p.is_absolute() and p.is_file() for p in paths.values())
        and state["tools"] == _fingerprint(paths),
        "Changed or missing executable",
        "setup",
    )
    runtime = digest([state, sys.version, platform.platform()])
    return Tools(paths["ffmpeg"], paths["blender"], runtime)
