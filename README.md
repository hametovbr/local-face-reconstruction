# Local Face Reconstruction

A local workflow for turning photos and video frames of one consenting person into an editable 3D head in Blender.

**Project status — working scaffold.** An installed Python wheel can now process generated silhouettes through a test solver, build and reopen an editable Blender scene, and compare its geometry with a separate reference. The [model installer](docs/model-licenses.md) verifies the full asset set and prepares a neutral head template. [Private media intake](docs/intake.md) now supports photos and videos. The [reconstruction workflow](docs/reconstruct.md) fits a base mesh, refines a neutral portrait and compares three Blender scenes.

- [NextFace assessment](docs/nextface.md) compares fitting strategies.
- [System architecture](ARCHITECTURE.md) covers the local application, worker boundaries and design decisions.
- [Roadmap](ROADMAP.md) defines the first reproducible build and acceptance criteria.
- [Verification](docs/architecture/verification.md) describes the two clean runs and the owner's likeness review.

## Run the synthetic test

Use Python 3.12, uv, FFmpeg and Blender 5.2. The following PowerShell commands build a wheel and install it in a fresh environment. Run them from the checkout with FFmpeg and Blender on PATH.

```powershell
uv venv --python 3.12 .venv
uv build --wheel
$wheel = Get-ChildItem dist -Filter '*.whl' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
uv pip install --reinstall --python .venv/Scripts/python.exe $wheel.FullName
.venv/Scripts/python.exe -I -m unittest discover -s tests -p 'test_*.py'
.venv/Scripts/python.exe -I tests/smoke.py --output ../portrait-smoke
```

If the executables are outside PATH, add `--ffmpeg <executable> --blender <executable>` to the last command. Choose a new output directory for each invocation. Open `summary.json` and `first/candidate/head.blend` there. The [test guide](docs/scaffold.md) explains how the test uses real media decoding and Blender while keeping its synthetic solver out of the wheel.

## Portrait workflow

1. **Prepare the environment.** A single initialization step verifies the complete set of model weights and geometry assets against pinned revisions and SHA-256 checksums. Missing or damaged files block reconstruction.
2. **Select views.** Run `portrait scan` to rank views and propose a session split. Review uncertain groups before fitting.
3. **Measure the face.** Run `portrait reconstruct` on a reviewed scan to estimate poses, expression, segmentation and relative depth.
4. **Fit a shared shape.** Run `portrait refine` to select neutral views, combine dense correspondences, depth and normals and build the editable head.
5. **Review in Blender.** Use `portrait compare` for matched views against an accepted scene. Inspect the result against original photos and held-out views. The goal is a recognizable likeness. Absolute dimensions require a scale reference.

## Model dependencies

The required model set includes MediaPipe Face Landmarker, face parsing, 3DDFA_V2, RealDenseFace, Sapiens, Pixel3DMM, Depth Anything V2 Small, FaceDepth, and MakeHuman assets.

Weights and third-party assets are obtained separately from their providers. The [manifest](src/local_face_reconstruction/models.lock.json) records exact files, sources, checksums and licensing notes. Some resources may require direct access approval.

## Privacy

The workflow is designed to process portraits locally after setup. Use only material you have permission to process. Keep source media, face measurements, textures, and reconstructed meshes outside the repository. Use synthetic examples when reporting issues.

## License

The project's original code and documentation are licensed under the [GNU General Public License](LICENSE), version 3 or, at your option, any later version (`GPL-3.0-or-later`).

Third-party code, weights, and geometry assets retain their own licenses. The planned workflow targets noncommercial research. Check each provider's terms before use, particularly the restrictions on [face parsing](https://huggingface.co/jonathandinu/face-parsing#license-and-citation) and the [Basel Face Model](https://faces.dmi.unibas.ch/bfm/main.php?id=downloads&nav=1-2).
