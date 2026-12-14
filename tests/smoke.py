"""Run two clean synthetic jobs against an installed wheel. Uses only generated media."""

import argparse
import json
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from fractions import Fraction
from pathlib import Path

from local_face_reconstruction.contracts.records import digest, file_hash, load, write

DRIVER = Path(__file__).resolve().with_name("fit_fixture.py")
SIDE = 128
WIDTH = 76
HEIGHT = 100
DEPTH = 58
FRAMES = 8


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def silhouette(width, level=230, occluded=False):
    # The first and last side views lose the outer edges. A single-frame
    # estimate cannot pass the reference comparison.
    def sample(x, y):
        u = 2 * x + 1 - SIDE
        v = 2 * y + 1 - SIDE
        inside = (u / width) ** 2 + (v / HEIGHT) ** 2 <= 1
        if occluded and abs(u) > width * 0.70:
            return 0
        return level if inside else 0

    return bytes(sample(x, y) for y in range(SIDE) for x in range(SIDE))


def fixtures(ffmpeg, folder):
    folder.mkdir()

    def encode(output, frames, codec):
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-s",
                f"{SIDE}x{SIDE}",
                "-r",
                "5",
                "-i",
                "pipe:0",
                "-c:v",
                codec,
                "-threads",
                "1",
                folder / output,
            ],
            input=frames,
            check=True,
        )

    encode("front.png", silhouette(WIDTH), "png")
    shutil.copyfile(folder / "front.png", folder / "duplicate.png")
    video = b"".join(silhouette(DEPTH, 150 + 10 * i, i in (0, FRAMES - 1)) for i in range(FRAMES))
    encode("profile.mkv", video, "ffv1")


def invoke(args, expected=0):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=420, check=False)
    if proc.returncode != expected:
        raise RuntimeError(f"Command {args[1]} exited {proc.returncode}: {proc.stderr[-1600:]}")
    return json.loads(proc.stderr if expected and not proc.stdout else proc.stdout)


def verify_stages(run):
    records = load(run / "work/intake/views.json")
    check(records["files"] == 3 and records["duplicates"] == 1, "Duplicate accounting")
    video = [v for v in records["views"] if v["kind"] == "video"]
    times = [Fraction(v["pts"] * v["time_base"][0], v["time_base"][1]) for v in video]
    check(times == [Fraction(i, 5) for i in range(FRAMES)], "Frame timestamps")
    manifest = load(run / "candidate/manifest.json")
    for stage in ("intake", "surface", "build", "inspect"):
        folder = run / "work" / stage
        receipt = load(folder / "receipt.json")
        check(digest(receipt["request"]) == receipt["request_sha256"], "Bad request digest")
        check(
            file_hash(folder / "receipt.json") == manifest["receipts"][stage], "Bad receipt digest"
        )
        for name, desc in receipt["outputs"].items():
            check(file_hash(folder / name) == desc["sha256"], "Bad content digest")
    check(load(run / "candidate/audit.json")["boundary_edges"] == 0, "Open fixture mesh")


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    portrait = shutil.which("portrait", path=sysconfig.get_path("scripts"))
    check(portrait, "Install the wheel before running the smoke test")
    media = out / "synthetic media"
    store = out / "tools"
    reference = out / "reference.json"
    tools = invoke(
        [portrait, "tools", "--store", store, "--ffmpeg", args.ffmpeg, "--blender", args.blender]
    )
    fixtures(args.ffmpeg, media)
    originals = {p.name: file_hash(p) for p in media.iterdir()}
    # In head coordinates the vertical span is two. Select tolerance before fitting.
    write(
        reference,
        {
            "schema": "dimensions.v1",
            "dimensions_head": [2 * WIDTH / HEIGHT, 2, 2 * DEPTH / HEIGHT],
            "tolerance": [0.00001] * 3,
        },
    )
    runs = []
    for name in ("first", "second"):
        root = out / name
        cmd = ["fit", "--store", store, "--input", media, "--work", root]
        if not runs:
            check(
                invoke([portrait, *cmd], 3)["error"] == "setup" and not root.exists(),
                "Unconfigured production fit should stop before intake",
            )
        fit = invoke([sys.executable, "-I", DRIVER, *cmd])
        check(fit["status"] == "frozen", "No frozen candidate")
        verify_stages(root)
        qa = [
            portrait,
            "qa",
            "--store",
            store,
            "--candidate",
            root / "candidate",
            "--receipt",
            root / "freeze.json",
            "--reference",
            reference,
            "--out",
            out / (name + "-review"),
        ]
        result = invoke(qa)
        check(result["status"] == "pass" and result["run_id"] == fit["run_id"], "Comparison failed")
        check(
            invoke([sys.executable, "-I", DRIVER, *cmd, "--resume"], 8)["error"] == "isolation",
            "A frozen run must reject resume",
        )
        runs.append(
            {
                "run_id": fit["run_id"],
                "mesh_sha256": file_hash(root / "candidate/mesh.json"),
                "absolute_error": result["absolute_error"],
                "audit": result["audit"],
            }
        )
        print(
            f"{name}: verified {FRAMES} video frames, 1 still, 1 duplicate, 4 stages and Blender round trip",
            flush=True,
        )
    # Corrupt copies only. Never edit the committed results.
    with tempfile.TemporaryDirectory(dir=out) as sandbox:
        temp = Path(sandbox)
        command = qa.copy()
        command[-1] = temp / "review"
        wrong = temp / "wrong.json"
        write(wrong, {**load(reference), "dimensions_head": [1.0, 2.0, 1.0]})
        command[command.index("--reference") + 1] = wrong
        check(invoke(command, 7)["status"] == "needs_revision", "Bad reference accepted")
        command[command.index("--reference") + 1] = reference
        command[-1] = temp / "bad_stamp"
        command[command.index("--receipt") + 1] = out / "first/freeze.json"
        check(invoke(command, 6)["error"] == "contract", "Foreign freeze receipt accepted")
        candidate = shutil.copytree(root / "candidate", temp / "copy")
        command[command.index("--candidate") + 1] = candidate
        command[command.index("--receipt") + 1] = root / "freeze.json"
        with (candidate / "head.blend").open("r+b") as stream:
            first_byte = stream.read(1)
            stream.seek(0)
            stream.write(bytes([first_byte[0] ^ 1]))
        check(invoke(command, 6)["error"] == "contract", "Modified scene accepted")
    check(runs[0]["run_id"] != runs[1]["run_id"], "Reused run")
    check(runs[0]["mesh_sha256"] == runs[1]["mesh_sha256"], "Geometry changed between runs")
    check(originals == {p.name: file_hash(p) for p in media.iterdir()}, "Source files changed")
    summary = {
        "schema": "smoke.v1",
        "status": "pass",
        "tools": tools,
        "runs": runs,
        "fixture": "orthographic silhouettes",
        "production_reconstruction": False,
    }
    write(out / "summary.json", summary)
    print("PASS - two fresh runs with identical mesh data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
