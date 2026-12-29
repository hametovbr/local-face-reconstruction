"""The CLI prints a single result object or an actionable error."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from local_face_reconstruction.bootstrap import dispatch
from local_face_reconstruction.contracts.records import SurfaceSolver, WorkflowError

EXIT = {"setup": 3, "coverage": 4, "worker": 5, "contract": 6, "quality": 7, "isolation": 8}


def parser():
    root = argparse.ArgumentParser(prog="portrait", description="Local reconstruction scaffold")
    root.add_argument("--version", action="version", version=version("local-face-reconstruction"))
    commands = root.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Install and qualify the complete model set")
    init.add_argument("--source", type=Path)
    init.add_argument(
        "--download",
        action="store_true",
        help="Retrieve missing pinned files only when authorized by their providers",
    )
    init.add_argument("--python", type=Path, required=True, help="Trusted inference interpreter")
    tools = commands.add_parser("tools", help="Check executables only for the synthetic test")
    verify = commands.add_parser("verify", help="Verify the installed release offline")
    for cmd in (init, tools):
        cmd.add_argument("--ffmpeg", default="ffmpeg")
        cmd.add_argument("--blender", default="blender")
    fit = commands.add_parser("fit", help="Reconstruction workflow (production estimator pending)")
    fit.add_argument("--input", type=Path, required=True)
    fit.add_argument("--work", type=Path, required=True)
    fit.add_argument("--resume", action="store_true")
    qa = commands.add_parser("qa", help="Verify a frozen fixture and compare geometric dimensions")
    for option in ("candidate", "receipt", "reference", "out"):
        qa.add_argument("--" + option, type=Path, required=True)
    scan = commands.add_parser("scan", help="Inventory media and select grouped portrait views")
    scan.add_argument("--input", type=Path, required=True)
    scan.add_argument("--out", type=Path, required=True)
    reconstruct = commands.add_parser("reconstruct", help="Reconstruct a reviewed scan locally")
    for option in ("store", "scan", "out"):
        reconstruct.add_argument("--" + option, type=Path, required=True)
    refine = commands.add_parser(
        "refine", help="Refine a reconstructed head with the full specialist set"
    )
    refine.add_argument("--input", type=Path, required=True)
    refine.add_argument(
        "--measurements", type=Path, help="Existing trusted measurements from matching crops"
    )
    refine.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("compare", help="Render and compare three compatible head scenes")
    for option in ("reference", "baseline", "candidate", "out"):
        compare.add_argument("--" + option, type=Path, required=True)
    for cmd in (init, tools, verify, fit, qa, scan, refine, compare):
        cmd.add_argument("--store", type=Path, required=True)
    return root


def main(argv=None, *, solver: SurfaceSolver | None = None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args, solver)
    except WorkflowError as error:
        print(json.dumps({"error": error.category, "message": str(error)}), file=sys.stderr)
        return EXIT[error.category]
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        # Keep host paths, media names and raw worker output out of console logs.
        print(json.dumps({"error": "contract", "message": type(error).__name__}), file=sys.stderr)
        return EXIT["contract"]
    print(json.dumps(result, sort_keys=True))
    return EXIT["quality"] if result["status"] == "needs_revision" else 0
