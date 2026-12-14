# Local Face Reconstruction

A local workflow for turning photos and video frames of one consenting person into an editable 3D head in Blender.

**Project status — working scaffold.** An installed Python wheel can now process generated silhouettes through a test solver, build and reopen an editable Blender scene, and compare its geometry with a separate reference. The [model installer](docs/model-licenses.md) verifies the full asset set and prepares a neutral head template. Production portrait fitting is pending. Use synthetic data only.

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

## Planned workflow

1. **Prepare the environment.** A single initialization step will verify the complete set of model weights and geometry assets against pinned revisions and SHA-256 checksums. Missing or damaged files will block reconstruction and be reported together.
2. **Select views.** Group images by capture session, remove near-duplicates, and set aside independent views for evaluation.
3. **Measure the face.** Estimate landmarks, segmentation masks, dense correspondences, surface normals, and relative depth. Run models sequentially to limit peak memory use.
4. **Fit a shared shape.** Estimate camera pose and expression per view. Give less weight to occluded regions and measurements that disagree across views. Stop if a required model fails to produce a valid result.
5. **Review in Blender.** Compare renders against held-out views, inspect mesh integrity, and keep refinements editable. The goal is a recognizable likeness. Absolute dimensions require a scale reference.

## Model dependencies

Each release will use one required model set. The planned components include MediaPipe Face Landmarker, face parsing, 3DDFA_V2, RealDenseFace, Sapiens, Pixel3DMM, Depth Anything V2 Small, FaceDepth, and MakeHuman assets.

Weights and third-party assets will be obtained separately from their providers. The [manifest](src/local_face_reconstruction/models.lock.json) records exact files, sources, checksums and licensing notes. Some resources may require direct access approval.

## Privacy

The workflow is designed to process portraits locally after setup. Use only material you have permission to process. Keep source media, face measurements, textures, and reconstructed meshes outside the repository. Use synthetic examples when reporting issues.

## License

The project's original code and documentation are licensed under the [GNU General Public License](LICENSE), version 3 or, at your option, any later version (`GPL-3.0-or-later`).

Third-party code, weights, and geometry assets retain their own licenses. The planned workflow targets noncommercial research. Check each provider's terms before use, particularly the restrictions on [face parsing](https://huggingface.co/jonathandinu/face-parsing#license-and-citation) and the [Basel Face Model](https://faces.dmi.unibas.ch/bfm/main.php?id=downloads&nav=1-2).
