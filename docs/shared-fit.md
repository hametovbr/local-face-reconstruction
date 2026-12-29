# Experimental shared fit

Use a reviewed, trusted, single-person scan with a nonempty fit split. The scripts use the inference interpreter and the generated template directory containing bindings.npz. Keep all outputs private. The fit archive includes absolute image paths. Use a fresh destination outside the repository.

```powershell
& $inferencePython -I tools/fit_views.py --template $template --scan $scan --out $result
& $inferencePython -I tools/compare_color.py $result
& $blender --factory-startup -b "$template/head.blend" --python-exit-code 1 --python tools/review_fit.py -- $result
```

The pose baseline uses a fixed focal length. Five procedural expression controls vary per observation. Smooth displacements at two scales share a neutral shape across fit views with inverse group count weights. Deep central anchors are omitted to avoid oral cavity hits. The transfer step fixes identity and refines pose and expression. Use the transfer row for development scores. Errors are medians across views of landmark median and P90 distances divided by landmark box diagonal. Pose and expression use the scored landmarks. These scores measure alignment only.

The frontal patch uses approximate depth visibility and angle weighting. Compare linear RGB averaging with four alternating diffuse and first-order lighting updates. For each development view, both methods calibrate lighting on alternating tiles and report mean absolute linear RGB error on the other tiles. The evaluation split stays closed. There is no eyewear or hair segmentation. The patch excludes unsupported areas and cannot represent the entire head. OBJ exports use planar coordinates. The Blender scene preserves the original UV layer and adds review coordinates on the colored copies. Inspect direct projection on the left, geometry in the center and diffuse estimation on the right. Adjust the Shared identity shape key to compare with the template.

This experiment is separate from the installed CLI. It does not update geometry from photometric loss.
