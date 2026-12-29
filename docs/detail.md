# Segmented depth experiment

Start with a trusted [shared fit](shared-fit.md) and a qualified store. Use a fresh private destination. Crops, labels, depth, geometry and colors are sensitive.

```powershell
& $inferencePython -I tools/detail_maps.py --store $store --fit $fit --out $detail
& $inferencePython -I tools/detail_fit.py --fit $fit --out $detail
& $inferencePython -I tests/check_detail.py $fit $detail
& $blender --factory-startup -b --python-exit-code 1 --python tools/detail_scene.py -- $detail
```

The parser and Depth Anything V2 Small see the same landmark-centered RGB crop. Predicted depth is relative. Estimate its affine relation to inverse camera depth on visible skin separately per view. This calibration depends on the shared fit. Reject inconsistent depth gradients, back-facing surfaces, eyewear with a safety margin and saturated pixels. Approximate visibility with a local point depth buffer. Median colors can still include missed frames of glasses and shadows.

Two linear quad splits preserve the original surface and per-corner UV seams. Aggregate normal offsets within each provisional capture group first. Require five groups and a median absolute deviation below 0.04 template units. Limit offsets to 0.025, attenuate by confidence, smooth locally and check orientation. No mirror constraints are applied. The Blender shape key toggles this correction. Gray regions have insufficient color support. The mesh contains no eyes or hair assets.

Development rows contain overlap count and mean absolute normal residual before and after the correction in template units. They compare against calibrated predictions on other frames. They cannot validate metric depth or real asymmetry. The evaluation split stays sealed. The experiment is outside the packaged CLI.
