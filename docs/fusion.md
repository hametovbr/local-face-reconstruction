# Multi-model pilot

For the packaged pipeline use [portrait refine](reconstruct.md). The following commands inspect intermediate experiments. Use a verified local store and trusted [detail inputs](detail.md). Choose at least three distinct fit views with yaw coverage and development views. Indices refer to fit.npz. Use a fresh private destination whenever crops, models or settings change. Run one worker at a time for memory and output integrity.

```powershell
& $inferencePython -I tools/specialists.py $assets $maps $out @indices
& $inferencePython -I tools/fusion.py $assets $fit $maps $out @indices
& $blender -b "$maps/detail.blend" --python-exit-code 1 --python tools/fusion_scene.py -- $out
```

The worker checks model hashes and disables MKL-DNN for FaceDepth as an experimental CPU workaround. It rejects nonfinite values. Cached measurements must match the source ID and SHA-256 digest of the crop archive. Use the same model revisions.

The separate OBJ triangulates RealDenseFace correspondences using the existing cameras. It assumes a rigid subject. The main head instead uses locally sampled RealDenseFace relative depth and FaceDepth inverse depth calibrated per view. Normal offsets integrate Pixel3DMM and Sapiens estimates on the mesh graph. At least three views must agree per source. Reliability depends on support and dispersion. Views can share capture conditions. Substantial expression differences can bias results.

The scene shows prior, combined geometry and combined geometry with prior colors. Toggle Relative depths and Normal integration independently. Metrics precede display smoothing. Each development entry contains rows for RealDenseFace, FaceDepth, Pixel3DMM and Sapiens. Columns give vertex count, prior error, depth-only error, normal-only error and combined error. Depth uses template units and normals use degrees. Development frames inform tuning. Only a separate evaluation can test generalization.
