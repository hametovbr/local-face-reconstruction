"""Launch a fresh factory-default process for each Blender operation."""

from pathlib import Path

from local_face_reconstruction.adapters.runtime import execute
from local_face_reconstruction.contracts.records import write

WORKER = Path(__file__).resolve().parents[1] / "blender_worker" / "worker.py"


def scene_job(
    exe: Path, operation: str, source: Path, output: Path, *, expected_mesh: Path | None = None
):
    job = output.parent / "job.json"
    write(
        job,
        {
            "schema": "scene-job.v1",
            "operation": operation,
            "input": str(source.resolve()),
            "expected_mesh": str(expected_mesh.resolve()) if expected_mesh else None,
            "output": str(output.resolve()),
        },
    )
    execute(
        [
            exe,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            WORKER,
            "--",
            job.resolve(),
        ],
        cwd=output.parent,
        timeout=240,
    )
