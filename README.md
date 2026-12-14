# Local Face Reconstruction

A local workflow for turning photos and video frames of one consenting person into an editable 3D head in Blender.

**Project status — planning.** This repository currently contains the project overview and license. The reconstruction code, installer, and model manifest have not been released yet.

## Planned workflow

1. **Prepare the environment.** A single initialization step will verify the complete set of model weights and geometry assets against pinned revisions and SHA-256 checksums. Missing or damaged files will block reconstruction and be reported together.
2. **Select views.** Group images by capture session, remove near-duplicates, and set aside independent views for evaluation.
3. **Measure the face.** Estimate landmarks, segmentation masks, dense correspondences, surface normals, and relative depth. Run models sequentially to limit peak memory use.
4. **Fit a shared shape.** Estimate camera pose and expression per view. Give less weight to occluded regions and measurements that disagree across views. Stop if a required model fails to produce a valid result.
5. **Review in Blender.** Compare renders against held-out views, inspect mesh integrity, and keep refinements editable. The goal is a recognizable likeness. Absolute dimensions require a scale reference.

## Model dependencies

Each release will use one required model set. The planned components include MediaPipe Face Landmarker, face parsing, 3DDFA_V2, RealDenseFace, Sapiens, Pixel3DMM, Depth Anything V2 Small, FaceDepth, and MakeHuman assets.

Weights and third-party assets will be obtained separately from their providers. The release manifest will document the exact files, sources, checksums, and applicable terms. Some resources may require direct access approval.

## Privacy

The workflow is designed to process portraits locally after setup. Use only material you have permission to process. Keep source media, face measurements, textures, and reconstructed meshes outside the repository. Use synthetic examples when reporting issues.

## License

The project's original code and documentation are licensed under the [GNU General Public License](LICENSE), version 3 or, at your option, any later version (`GPL-3.0-or-later`).

Third-party code, weights, and geometry assets retain their own licenses. The planned workflow targets noncommercial research. Check each provider's terms before use, particularly the restrictions on [face parsing](https://huggingface.co/jonathandinu/face-parsing#license-and-citation) and the [Basel Face Model](https://faces.dmi.unibas.ch/bfm/main.php?id=downloads&nav=1-2).
