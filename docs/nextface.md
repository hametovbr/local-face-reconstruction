# NextFace fitting study

This is a design reference. No upstream code, assets or runtime are included.

## What to test

- [Parameter sharing](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/pipeline.py#L50-L69) gives one person a common shape and reflectance. Keep pose, expression and spherical harmonic lighting per view. Balance observations by capture group so a long clip cannot dominate.
- [Landmark initialization](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/optimizer.py#L186-L216) keeps identity fixed while solving pose and expression with optional focal adjustment. Start with fixed intrinsics. Revisit focal length with calibration evidence or consistent camera groups. A neutral template can confound focal length with differences in shape.
- [Photometric fitting](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/optimizer.py#L222-L257) starts with 100 lighting and albedo updates before introducing geometry. Test this separation with frozen geometry first. Compare linear RGB within visible skin, exclude occlusions and normalize by valid weight per view to reduce sensitivity to crop size.
- [Texture refinement](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/optimizer.py#L276-L325) isolates diffuse, specular and roughness updates. Test diffuse first. Use weak correspondence priors on mirrored vertices where evidence is missing. The [UV symmetry loss](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/textureloss.py#L23-L42) assumes a compatible atlas. Preserve supported asymmetry.

## Camera experiment

Run `python tools/compare_cameras.py --template <generated-generation-directory> --scan <scan-directory>` in the inference environment. Only fit views are used. This isolates a focal length decision. It does not reproduce the [upstream iterative PnP solver](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/projection.py#L87-L118) or measure reconstruction quality.

Freeze the neutral template and split 468 anchors by index modulo four. Fit 351 and score 117 in each rotation. Initialize EPnP at centered principal point and f0 = 1.2 times the longer image side. Compare robust pose refinement at fixed f0 against two additional fits with a log focal penalty and reciprocal bounds of 2 and 1.2. The narrower interval is exploratory. Report median and 90th percentile errors divided by the training landmark box diagonal, taking medians across folds then views. Inspect boundary counts alongside error. Nearby landmarks are correlated. Reserve independent captures for final evaluation.

## Next comparison

Use identical poses, geometry, masks and splits for direct color projection and shared diffuse UV estimation with per-view lighting. Evaluate unseen views under matched lighting and inspect relighting for baked shadows around the nose and eyes. Record runtime and memory. Retain the simpler method unless the improvement is visible and repeatable. Keep geometric detail separate given the [reported limitations](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/README.md).

## Integration constraints

The [installation recipe](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/INSTALL) targets a legacy PyTorch and CUDA stack. The [redner-gpu wheels](https://pypi.org/project/redner-gpu/#files) do not cover our Windows Python 3.12 environment. The [asset requirements](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/README.md#L36-L41) include [BFM 2017](https://faces.dmi.unibas.ch/bfm/bfm2017.html) and AlbedoMM. Review their terms separately. Clarify the [GPLv3 file](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/LICENSE) and [research and education wording](https://github.com/abdallahdib/NextFace/blob/07b2b1c7da2021e939e469f82fd9823e3d0ec67c/README.md#L104-L105) before considering any source reuse.
