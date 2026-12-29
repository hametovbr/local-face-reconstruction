"""Run verified offline workers on a reviewed portrait scan."""

from pathlib import Path

from local_face_reconstruction.adapters.artifacts import separate
from local_face_reconstruction.adapters.runtime import execute, read_tools
from local_face_reconstruction.application.setup import verify
from local_face_reconstruction.contracts.records import load, require, write


def reconstruct(store, scan, out):
    store, scan, out = map(Path.resolve, (store, scan, out))
    separate(store, scan, out)
    require(
        not out.exists() and not any((p / ".git").exists() for p in out.parents),
        "Use a fresh private destination",
        "isolation",
    )
    verify(store)
    state = load(store / "ready.json")
    template = store / "generated" / state["generation"]
    tools = read_tools(store)
    worker = Path(__file__).resolve().parents[1] / "geometry"
    fit = out / "shared"
    detail = out / "detail"
    require(
        len(load(scan / "fit/views.json")["views"]) >= 3,
        "Review at least three fit views",
        "coverage",
    )
    out.mkdir(parents=True)

    def run(name, *args):
        execute([state["python"], "-I", worker / name, *args], timeout=7200, cwd=out)

    run("fit_views.py", "--template", template, "--scan", scan, "--out", fit)
    run("detail_maps.py", "--store", store, "--fit", fit, "--out", detail)
    run("detail_fit.py", "--fit", fit, "--out", detail)
    execute(
        [
            tools.blender,
            "--factory-startup",
            "-b",
            "--python-exit-code",
            "1",
            "--python",
            worker / "detail_scene.py",
            "--",
            detail,
        ],
        cwd=out,
        timeout=600,
    )
    require((detail / "detail.blend").is_file(), "Missing scene", "worker")
    result = {
        "status": "review_required",
        "geometry": load(fit / "geometry.json"),
        "detail": load(detail / "detail.json"),
    }
    write(out / "result.json", result)
    return result
