"""Exercise the installed fit command with a test-only solver in a separate process."""

import sys
from pathlib import Path

from local_face_reconstruction.adapters.runtime import execute
from local_face_reconstruction.cli import main
from local_face_reconstruction.contracts.records import file_hash


class FixtureSolver:
    script = Path(__file__).resolve().with_name("silhouette.py")
    implementation_sha256 = file_hash(script)

    def solve(self, views: Path, output: Path):
        execute([sys.executable, "-I", self.script, views.resolve(), output.resolve()], cwd=output)


if __name__ == "__main__":
    raise SystemExit(main(solver=FixtureSolver()))
