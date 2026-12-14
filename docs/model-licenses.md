# Model installation and source terms

This project ships a [release inventory](../src/local_face_reconstruction/models.lock.json) and installation code. Keep all weights, third-party implementations and derived geometry outside Git, including private repositories. Every listed asset is mandatory. The inventory records filenames, pinned revisions, sizes, digests and upstream links. Check each provider's terms before use. A repository tag alone cannot clear rights to all underlying assets.

## Provision a separate inference interpreter

Use a dedicated external CPython 3.12 virtual environment. The tested Windows CPU setup used NumPy 2.5.5, SciPy 1.18.1, OpenCV 5.1, MediaPipe 1.4.0, ONNX Runtime 1.32.0, PyTorch 2.8.0+cpu, torchvision 0.23.0, timm 1.0.24 and einops 0.8.2. Install compatible dependencies from trusted providers in that environment. The main CLI wheel stays lightweight. A fully locked cross-platform environment installer is pending.

Obtain authorized checkouts of [RealDenseFace](https://github.com/LinzhouLi/RealDenseFace/tree/7d855a29931c95cc9016f75d49cead60adbcf0a3), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf) and [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm/tree/fcd1fa973c7715b02a8948dfc679dff53cf85924). The [setup helper](../tools/prepare_backends.py) copies only Python modules from the specified trees. It checks the Pixel3DMM network file hash and creates an inference-only local module with Lightning and training imports removed and pretrained fetching disabled. Keep upstream attribution and terms with those checkouts. Do not redistribute local adaptations without checking permission.

After [installing the CLI](../README.md#run-the-synthetic-test), run from the checkout. The paths below are examples. Use a separate external directory for each installation.

```powershell
$base = 'D:/portrait-runtime'
$store = "$base/store"
$python = "$base/inference/Scripts/python.exe"
$cli = '.venv/Scripts/portrait.exe'
& $python tools/prepare_backends.py --dest "$base/inference/Lib/site-packages" --rdf "$base/RealDenseFace" --depth "$base/Depth-Anything-V2" --pixel "$base/Pixel3DMM"
& $cli init --store $store --python $python --source "$base/approved-assets" --blender blender --ffmpeg ffmpeg
& $cli verify --store $store
```

Place approved files under their `local_file` names. To fetch missing files from pinned public URLs, use `--download` when you have permission to obtain every missing file. You may omit `--source` for that case. No agreement is accepted on your behalf. A local file with invalid bytes must be replaced or removed from the source directory. Verified cache hits avoid network traffic. New files are staged and verified before replacement. The 15 external inputs require 5,949,588,772 bytes plus working space.

## Qualification

`init` checks all 15 files. It converts the verified legacy 3DDFA arrays with a restricted loader, builds neutral MakeHuman geometry and generates 468 provisional barycentric anchors from a frontal rendering. It verifies the saved Blender mesh in a second process. It also runs nine CPU probes in separate processes using synthetic input. Checks include tensor dimensions, finite outputs, checkpoint compatibility, UV connectivity and a blank-frame control. This is a runtime compatibility check. Accuracy on a new subject and multi-view axis calibration remain untested.

`ready.json` identifies a completed generation. `verify` checks cached bytes, generated files, runtime identity, distribution names and versions, and selected implementation hashes offline. Rerun `init` after changing dependencies. It performs fresh inference and creates a new generation. Keep the environment and store trusted. Integrity checks do not authenticate code.

The generated folder contains `head.blend`, `preview.png`, `front.png`, `audit.json`, `mesh.json`, `basis.npz` and `bindings.npz`. Load the archives with pickle disabled. The binding arrays include original vertex IDs, quads, per-corner UVs, an unapplied morph, mirror partners, eye joint centers, neck boundary, anchor triangles, barycentric weights, projection errors and approximate eyelid, nose and lip masks. Eye joints are attachment points. The cage contains no separate eyeballs. Review these generic bindings before portrait fitting.

## Provider references

| Components | Terms to review |
| --- | --- |
| [MediaPipe](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker), [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) | Apache-2.0 metadata for these variants |
| [Face parsing](https://huggingface.co/jonathandinu/face-parsing#license-and-citation) | Upstream restricts use to noncommercial research and education. Check the conversion separately. |
| [Sapiens](https://huggingface.co/facebook/sapiens-normal-0.3b), [FaceDepth](https://huggingface.co/a-ml/FaceDepth), [Pixel3DMM](https://huggingface.co/SimonGiebenhain/Pixel3dmm) | CC BY-NC 4.0 upstream metadata. Check implementation, conversion and training data terms separately. |
| [RealDenseFace](https://huggingface.co/LinzhouLi/RealDenseFace) and UV tables | Verify the precise [FLAME](https://flame.is.tue.mpg.de/) assets and [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) conditions. |
| [3DDFA_V2](https://huggingface.co/Stable-Human/3ddfa_v2) regressors, basis, statistics and topology | Review [Basel Face Model](https://faces.dmi.unibas.ch/bfm/main.php?id=downloads&nav=1-2) restrictions and derived asset provenance. |
| [MakeHuman](https://static.makehumancommunity.org/about/license.html) | The two selected core assets declare CC0 in their headers. |
