"""Run the specialist stage and optional independent visual regression checks."""

import json
from pathlib import Path

from local_face_reconstruction.adapters.artifacts import separate
from local_face_reconstruction.adapters.runtime import execute, read_tools
from local_face_reconstruction.application.setup import verify
from local_face_reconstruction.contracts.records import load, require, write

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("real-dense-face-s", "face-depth", "pixel3dmm-normals", "sapiens")


def private_destination(out, *inputs):
    separate(out, *inputs)
    require(
        not out.exists() and not any((p / ".git").exists() for p in out.parents),
        "Use a fresh destination outside Git",
        "isolation",
    )


def blender(binary, script, *args):
    execute(
        [
            binary,
            "--factory-startup",
            "--disable-autoexec",
            "-b",
            "--python-exit-code",
            "1",
            "--python",
            script,
            "--",
            *args,
        ],
        timeout=1200,
    )


def refine(store, base, out, measurements=None):
    store, base, out = map(Path.resolve, (store, base, out))
    private_destination(out, store, base)
    if measurements is not None:
        measurements = measurements.resolve()
        separate(out, measurements)
    template = Path(verify(store)["template"])
    state = load(store / "ready.json")
    tools = read_tools(store)
    require(
        load(base / "result.json")["status"] == "review_required",
        "Expected a completed reconstruction",
    )

    def run(script, *args):
        return execute([state["python"], "-I", ROOT / script, *args], timeout=7200)

    selection = json.loads(run("geometry/neutral_views.py", base).stdout)
    require(
        selection.get("fit"),
        "Need five distinct near-neutral groups spanning 30 degrees of yaw",
        "coverage",
    )
    ids = list(map(str, selection["fit"] + selection["development"]))
    out.mkdir(parents=True)
    write(out / "selection.json", selection)
    assets = store / "assets"
    detail = base / "detail"
    if measurements is None:
        measurements = out / "measurements"
        for name in MODELS:
            run("adapters/specialists.py", assets, detail, measurements, name, *ids)
    else:
        require(
            all((measurements / f"{name}-{i}.npz").is_file() for name in MODELS for i in ids),
            "Incomplete measurements for selected views",
        )
    run(
        "geometry/fusion.py",
        assets,
        base / "shared",
        detail,
        out,
        *ids,
        "--measurements",
        measurements,
    )
    run("geometry/anatomy.py", template, base / "shared", detail, out, out)
    run("geometry/proportions.py", template, base, out)
    report = load(out / "shape.json")
    require(min(report["area_checks"]) > 0, "Local triangle inversion", "quality")
    blender(tools.blender, ROOT / "geometry/portrait_scene.py", out)
    audit = load(out / "audit.json")
    require(
        (out / "portrait.blend").is_file() and not audit["nonadjacent_intersections"],
        "Review failed mesh audit",
        "quality",
    )
    summary = {
        "status": "review_required",
        "shape": report,
        "audit": audit,
        "development": len(selection["development"]),
    }
    write(out / "result.json", summary)
    return summary


def compare(store, reference, baseline, candidate, out):
    store, reference, baseline, candidate, out = map(
        Path.resolve, (store, reference, baseline, candidate, out)
    )
    private_destination(out, store, reference, baseline, candidate)
    require(
        all(p.suffix.lower() == ".blend" and p.is_file() for p in (candidate, baseline, reference)),
        "Expected three trusted Blender files",
    )
    tools = read_tools(store)
    out.mkdir(parents=True)
    blender(
        tools.blender, ROOT / "evaluation/compare_heads.py", reference, baseline, candidate, out
    )
    return load(out / "comparison.json")
