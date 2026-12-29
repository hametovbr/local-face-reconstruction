import runpy
from pathlib import Path

runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "src/local_face_reconstruction/geometry/anatomy_scene.py"
    ),
    run_name="__main__",
)
