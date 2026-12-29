# Reconstruction and anatomical review

Install the wheel and [qualify the complete store](model-licenses.md) for this build. Run the [scan](intake.md) first. Check that the selected views show the intended person, compatible periods and varied poses. The selector checks pose and mouth opening. It cannot certify identity. Use trusted local inputs and separate fresh output directories outside Git.

## From a reviewed scan to a head

```powershell
portrait reconstruct --store STORE --scan SCAN --out BASE
portrait refine --store STORE --input BASE --out FINAL
```

The first command estimates [shared geometry](shared-fit.md), computes [segmentation and relative depth](detail.md), subdivides the mesh and exports BASE/detail/detail.blend. Keep the original scan, paths and manifests intact. Failures may leave partial files.

The second command verifies the same full store. It ranks fit observations by image quality, face size, expression and occlusion. Up to seven views from distinct capture groups contribute to the neutral estimate. This stage requires five near-neutral groups with at least 30 degrees of total yaw coverage. It prioritizes views with no detected glasses. A coverage failure calls for checking pose, mouth opening, distance to camera and session grouping. Up to two development views are scored separately. The evaluation split stays closed.

The four [specialists](fusion.md) run sequentially in isolated processes. The stage triangulates the RealDenseFace observations and estimates neutral landmarks with robust multi-view ray intersection. It scores five blend weights between the available generic cage shapes against the independent surface. This selects a geometry prior without a demographic classification. Both triangulations still depend on the shared cameras.

The fitter uses a smooth displacement field, limits depth corrections near changing contours and estimates mouth width from near-closed views. Lip volume is a bounded heuristic. Two Catmull-Clark steps preserve the vertex ordering of the dense mesh. A separate relief layer attenuates noisy depth and normal offsets near the eye apertures, nose and lips. The eye globes use procedural irises. Their color is illustrative.

## Outputs and limits

- FINAL/portrait.blend contains a neutral Head and two globes. The shape keys are successive relative adjustments. Inspect Neutral proportions, Lip volume, Measured relief and Eye sockets. The active Clay color attribute gives a clear view of the shape. Projected color is a diagnostic transfer from the original mesh.
- FINAL/selection.json identifies the selected indices. FINAL/independent.obj contains the separate triangulation. FINAL/report.json and FINAL/regions.json describe the **intermediate** specialist and landmark experiments. The earlier Lip trial is diagnostic only.
- FINAL/shape.json reports the cage scores, ray residual and triangle checks. FINAL/audit.json records nonadjacent intersections and the minimum static clearance between each sphere and the evaluated head. Recheck after editing. The open neck, eye contact during motion, rigging and physical materials have not been qualified.
- A review_required status always needs owner review. Keep all outputs, including measurements, private.

To rerun the geometry stage with a complete trusted measurement directory, append `--measurements PREVIOUS/measurements` to refine. This checks crop archive hashes, source IDs, output counts and finite values. Use the same software and model revisions. These checks do not authenticate a cache. Do not mix subjects. Leave the option out to recompute all four sources.

## Visual regression

```powershell
portrait compare --store STORE --reference ACCEPTED.blend --baseline EARLIER.blend --candidate FINAL/portrait.blend --out REVIEW
```

Comparison is a separate read-only evaluation of three trusted scenes from the same head family. Each needs a mesh named Head or Geometry in compatible template units facing negative Y with Z up. The comparison process disables automatic script execution. It evaluates active shape keys and modifiers, registers each candidate rigidly against the reference and renders fifteen matched images including front, obliques, profiles, rear, high and low angles and a second lighting setup. Left to right, each panel shows reference, baseline and candidate.

REVIEW/comparison.json contains the following measurements.

- Each regions entry holds two rows, baseline then candidate. Each row gives median and 90th percentile distance from a grid of front-visible reference points to the nearest evaluated head surface in template units. The zones are approximate and can overlap. Eyes measure the socket area without the separate globes.
- review_regions flags a region when either statistic exceeds 1.05 times the baseline plus 0.0005. Review the raw values even when no region is flagged.
- contours reports separate median and 90th percentile absolute errors at fixed heights across the lower face. Front uses lateral bounds. Profile uses forward extent. These are separate diagnostics outside the regional flag rule.

These are one-way surface and outline comparisons. They cannot establish likeness or absolute accuracy. The reference does not enter the reconstruction commands. If it informs parameter choices, treat the results as development comparisons.

## Developer checks

Run `python -I -m unittest discover -s tests` with the installed wheel and `python -I tests/check_proportions.py` with the inference interpreter from the checkout. The latter covers the surface split, face orientation, capture groups and cache rejection. The optional Blender script tools/turntable.py writes stills and 144 orbit frames to a fresh folder supplied after `--` with the final scene open.

## Project a review texture

The optional source tools use the finished portrait and the same calibrated views. Keep BASE, FINAL, the scan images and their sidecars together. TEMPLATE is the active generated directory containing bindings.npz. Set COLOR to a fresh private directory. Use the inference interpreter for the first command and the qualified Blender executable for the second. Replace FRONT and SIDE with distinct zero-based indices from the fit array in FINAL/selection.json. Pick a well-lit neutral frontal image with clear eyes first. Additional views help around the edges of the face.

```powershell
python -I tools/bake_portrait.py --base BASE --portrait FINAL --template TEMPLATE --out COLOR --views FRONT SIDE --size 3072
blender --factory-startup --disable-autoexec -b FINAL/portrait.blend --python-exit-code 1 --python tools/portrait_material.py -- FINAL COLOR create BASE/shared/fit.npz FRONT SIDE
```

Open COLOR/portrait-textured.blend directly. The new Portrait UV layer and three packed images leave the Template UV layer and the shape keys intact. The create action reopens the scene, checks evaluated coordinates and topology, and renders review images. Passing the fit file and selected indices also produces paired color and clay renders in the calibrated cameras. The orbit action generates 144 frames in a fresh frames directory.

```powershell
blender --factory-startup --disable-autoexec -b COLOR/portrait-textured.blend --python-exit-code 1 --python tools/portrait_material.py -- FINAL COLOR orbit
```

The atlas retains some lighting from the main view. Segmentation, depth visibility and camera angle control blending. The projection-weight image records the blending factor over the UV atlas. Unobserved skin uses a fallback tone. The eyes combine sampled iris color with approximate sclera and eyelid shading for a fixed gaze. Check alignment around the lids, lips and jaw in multiple views. The color renders are visual aids for evaluating likeness. Keep all generated images, scenes and geometry private.


## Check visible contours

The experimental tools below run from a source checkout. Keep the previous results. Choose at least three near-neutral fit indices for TRAIN and reserve other selected fit indices as CHECK. Replace both placeholders by space-separated numbers. Use only indices from the fit array of FINAL/selection.json. The two sets must be disjoint and cover the selection. Earlier stages used the whole selection, so these checks measure the incremental change. They cannot establish generalization to new sessions.

Use the same inference interpreter, verified assets, generated TEMPLATE and measurement directory used for FINAL. Create an empty SUBSET directory. Choose a fresh CORRECTED destination.

```powershell
python -I src/local_face_reconstruction/geometry/fusion.py STORE/assets BASE/shared BASE/detail SUBSET TRAIN --measurements MEASUREMENTS
python -I tools/refine_contours.py --base BASE --portrait FINAL --template TEMPLATE --independent SUBSET --out CORRECTED --check CHECK
blender --factory-startup --disable-autoexec -b FINAL/portrait.blend --python-exit-code 1 --python tools/contour_scene.py -- CORRECTED
```

The refinement estimates the visible aperture between each globe and the upper and lower lids. It fits those contours in calibrated cameras and moves nearby vertices along the globe surface. Lower face depth uses the separate triangulation, with limited shifts at the lips.

Ear adjustments require usable segmentation on both sides. The fit estimates width, upper and lower height offsets and taper towards the lobe. Each entry in `ear_taper` compares the lateral inset between the upper and lower rim as a fraction of visible ear height. Compare the observed value with the estimates before and after fitting, especially in the reserved cameras. This score measures one contour feature. It cannot verify the inner folds or ear depth. A warm base tone avoids projecting stretched frontal shadows onto the folds. Set **Ear contours** to zero to restore the template ears while keeping the fitted face.

The controls **Lower face**, **Ear contours** and **Eyelid contours** are independent relative shape keys. The last control also drives the globe offsets. Set all three to zero to inspect the input geometry. Keep the previous scene for its original materials.

Read CORRECTED/contours.json for per-camera differences before and after the adjustment. Eye, jaw and lip distances are in pixels with the outer eye corners normalized to a separation of 200 pixels. The jaw score measures vertical landmark error. The eye score uses distances between corresponding samples of the projected aperture and landmark contours. Review individual views, especially if mouth expression changed. The Blender step checks six key settings for nonadjacent intersections and eye clearance at rest. It does not certify animation.

Repeat the texture commands above with CORRECTED in place of FINAL and a fresh COLOR directory. For a separate, optional hairstyle study, use a frontal fit photograph that actually shows a short haircut. Use new TRACE and STYLE paths.

```powershell
python -I tools/measure_hairline.py BASE CORRECTED TRACE FRONT
blender --factory-startup --disable-autoexec -b COLOR/portrait-textured.blend --python-exit-code 1 --python tools/short_hair.py -- CORRECTED TRACE STYLE BASE/shared/fit.npz
```

STYLE/short-hair.blend includes a removable strand mesh. The frontal boundary and color come from the selected photo. The temples, nape, length and sweep are procedural approximations. The scalp overlay is intended for a static review pose. Both the overlay and strand roots exclude polygons moved by the ear control. Run `python -I tests/check_contours.py` in the inference environment for synthetic checks.

## Refine eyelids and gaze

Start with the contour result in CORRECTED. Keep FINAL/portrait.blend as the neutral four-layer input for scene assembly. Bake the contour result's original atlas into CORRECTED/color using only TRAIN views. FRONT must match the first camera used for that atlas. Use a sharp near-frontal reference with open eyes and the desired gaze. Choose a TRAIN camera with both irises visible for DETAIL. A sharper second exposure can supply texture detail. FRONT also works as DETAIL.

Use a fresh EYES directory. Run the Python commands with the inference interpreter. The geometry pass reuses the train and check sets from CORRECTED/contours.json. The Blender step rebuilds the contour keys from FINAL. The eye appearance step uses the existing UVs and limits skin texture updates to the orbital region.

```powershell
python -I tools/refine_eyes.py --base BASE --portrait CORRECTED --front FRONT --out EYES
blender --factory-startup --disable-autoexec -b FINAL/portrait.blend --python-exit-code 1 --python tools/contour_scene.py -- EYES
python -I tools/eye_appearance.py --base BASE --portrait EYES --source CORRECTED --detail DETAIL --out EYES/color
blender --factory-startup --disable-autoexec -b EYES/portrait.blend --python-exit-code 1 --python tools/portrait_material.py -- EYES EYES/color create BASE/shared/fit.npz FRONT DETAIL CHECK
```

Supply each camera index only once in the last command. The first pass bounds changes in globe center and radius, fits the visible lid margins, estimates the upper fold from each eye separately, and adjusts the inner socket. **Eyelid contours** drives both the opening and the fitted globes. A value of zero returns to the neutral eye geometry. Keep CORRECTED for comparison with the previous contour pass.

Inspect EYES/eyes.json for normalized per-view errors before and after the second pass. Upper and lower contour distances use 25 points per lid and a scale of 200 pixels between the outer eye corners. Height measures the vertical gap over the central 17 samples. Check the obliques separately for occlusion, corner shape and differences in expression. Earlier fitting stages used the check views. These measurements assess the local change and cannot establish identity or accuracy on new captures.

The iris center and color use FRONT. Bright reflections, gaze and contact shadows are baked for the review pose. The material does not track a moving eye. Review EYES/color/portrait-textured.blend and EYES/audit.json. For optional procedural upper lashes and short hair, use the existing TRACE and a new STYLE destination.

```powershell
blender --factory-startup --disable-autoexec -b EYES/color/portrait-textured.blend --python-exit-code 1 --python tools/upper_lashes.py -- EYES EYES/lashes
blender --factory-startup --disable-autoexec -b EYES/lashes/portrait-textured.blend --python-exit-code 1 --python tools/short_hair.py -- EYES TRACE STYLE BASE/shared/fit.npz
```

The **Upper lashes** mesh follows the lid control and can be hidden separately. Strand length, density and curl are approximate. Run `python -I tests/check_eyes.py` for synthetic iris, fold, clearance and camera selection checks.

## Adjust cranial proportions

Use the fitted head in EYES, with all contour controls at one. Keep the original fit images, camera data and adjacent `views.json` in place. Choose fresh paths for MASKS and SKULL. Replace TRAIN and CHECK with space-separated indices from the **fitting** portion of BASE/shared/fit.npz. The scalp selection may differ from the eyelid selection. Keep the independent evaluation data out of both lists.

Use at least four TRAIN images from three or more capture groups. Include a near-frontal view and both sides where possible. Reserve at least one separate capture group for CHECK. Prefer visible temples, a clear crown and short or tightly held hair. Avoid hats, occlusions and large hair volumes. Inspect the reference photos before choosing views. The tool rejects duplicated indices, shared capture groups, mismatched masks and views with fewer than 35 usable rays.

```powershell
python -I tools/head_masks.py --base BASE --portrait EYES --store STORE --out MASKS --views TRAIN CHECK
python -I tools/skull_fit.py --base BASE --portrait EYES --masks MASKS --out SKULL --train TRAIN --check CHECK
blender --factory-startup --disable-autoexec -b EYES/portrait.blend --python-exit-code 1 --python tools/skull_scene.py -- SKULL
blender --factory-startup --disable-autoexec -b EYES/lashes/portrait-textured.blend --python-exit-code 1 --python tools/skull_scene.py -- SKULL
blender --factory-startup --disable-autoexec -b STYLE/short-hair.blend --python-exit-code 1 --python tools/skull_scene.py -- SKULL
```

Run the Blender commands for the scenes you prepared. Use EYES/color/portrait-textured.blend for a textured portrait without lashes. The hairstyle must have been generated for the same input head. The default **Cranial proportions** value of one applies the new shape. Zero restores the input geometry. The short hair follows the fitted surface through a linked control. The scene builder reopens each file and checks the head at five settings for nonadjacent intersections and eye clearance. It also checks the scalp and a sample of strand roots where present.

The local parser uses two wider crops. The solver compares their outer boundaries to mesh silhouettes in the fit cameras. Seven bounded coefficients adjust width at two heights, vault elevation and slope, the upper forehead and two posterior regions. The fields protect the eyes, ear contours and lower jaw. A robust fit limits the contribution of any one capture group and allows for small camera errors. The review scores use the original cameras without these compensation terms.

Inspect SKULL/skull.json and compare renders at fixed scale from the front, sides, back and above. Width, length and height are proxies in template units. The chin and forehead measurements use fixed regions of this template. The results describe external proportions. They cannot establish bone dimensions or physical scale. `error_px` is the mean absolute radial error in input pixels after allowing for an estimated thin layer of hair. `outer_error_px` measures the raw segmentation boundary. Each view retains the same valid rays before and after the change. Inspect individual views since pixel scale differs between cameras. `leave_group_out` lists refits with each training group omitted, in sorted group order and the same coefficient order as `parameters`. Check views measure the incremental change and may have contributed to earlier stages.

Run `python -I tests/check_skull.py` in the inference environment for synthetic geometry, mask, solver and selection checks.

## Reconstruct skin materials

Use the finished SKULL head and its unchanged eye-stage atlas. The experimental tools run locally. Keep all outputs, including the small trained network, outside the checkout. Use separate new directories for CACHE, LIGHT, MODEL and SKIN. MEASUREMENTS contains the verified Pixel3DMM and Sapiens predictions for the fit and development views. BASE/detail supplies their exact parser crops. Start TRAIN with the primary frontal camera used for the eye atlas and follow with other selected fit indices under different light. The development indices are read separately from selection.json. Evaluation captures stay sealed.

```powershell
python -I tools/skin_capture.py --base BASE --portrait SKULL --template TEMPLATE --measurements MEASUREMENTS --atlas EYES/color --out CACHE --train TRAIN
python -I tools/skin_fit.py --cache CACHE --out LIGHT
python -I tools/skin_relief.py --out MODEL
python -I tools/skin_relief.py --out MODEL --cache CACHE --lighting LIGHT
python -I tools/skin_maps.py CACHE LIGHT EYES/color SKIN
blender --factory-startup --disable-autoexec -b SKULL/portrait-textured.blend --python-exit-code 1 --python tools/skin_scene.py -- SKIN SKULL build
blender --factory-startup --disable-autoexec -b SKULL/portrait-short-hair.blend --python-exit-code 1 --python tools/skin_scene.py -- SKIN SKULL build
blender --factory-startup --disable-autoexec -b SKIN/hair.blend --python-exit-code 1 --python tools/skin_scene.py -- SKIN SKULL angles
blender --factory-startup --disable-autoexec -b SKIN/hair.blend --python-exit-code 1 --python tools/skin_scene.py -- SKIN SKULL orbit
python -I tests/check_skin.py
```

The solver alternates a common diffuse estimate with per-frame log irradiance, exposure and color balance in linear RGB. Low-order spherical harmonics and two spatial gradients describe smooth light. The inherited skin tone fixes the exposure ambiguity. Visibility, segmentation boundaries, clipped channels, agreement between normal predictors and robust residuals control confidence. Pigmented features retain more of the original atlas. Shadows and catchlights can persist there. Treat the result as an approximate diffuse color under unknown lighting.

The normalized tangent map contains only a band of residual slopes supported by the two predictors. The small patch CNN trains on synthetic fields with varying slopes, blur, pigment and noise. It predicts plausible signed relief and diffuse detail from local contrast and estimated light gradients. Synthetic error in MODEL/training.json does not establish accuracy on real skin. Roughness is a heuristic based on region and highlight evidence. Subsurface scattering is an artistic choice in template units.

Use Cycles or Material Preview. The Head material keeps separate Neural normals and Microrelief strength controls. Zero disables each contribution. Albedo uses sRGB. Normal, height and roughness use non-color data. Confidence is a separate diagnostic map. Attribute changes by comparing the paired renders under one light at a time. SKIN/material.json reports linear RGB absolute error on development images. Each candidate fits lighting on alternating UV blocks and is scored on the other blocks with identical geometry and masks. These are incremental color diagnostics. They do not measure identity, surface detail or generalization to new people.

## Multi-light detail and grooming

These experiments run from the source checkout after the skin pass. Use the same CACHE, LIGHT, SKIN, SKULL and BASE paths as above. Use fresh private directories for NETWORK, DETAIL_SKIN, PRIMARY, SECONDARY, ROOTS and GROOM. Choose two near-frontal fit indices with a visible hairline, replacing FRONT and SECOND with their numbers. Inspect both traces before using them.

```powershell
python -I tools/skin_multilight.py --cache CACHE --solve LIGHT --out NETWORK
python -I tools/skin_detail.py CACHE NETWORK SKIN DETAIL_SKIN
blender --factory-startup --disable-autoexec -b SKIN/bare.blend --python-exit-code 1 --python tools/skin_detail_scene.py -- DETAIL_SKIN SKULL
blender --factory-startup --disable-autoexec -b SKIN/hair.blend --python-exit-code 1 --python tools/skin_detail_scene.py -- DETAIL_SKIN SKULL
python -I tools/measure_hairline.py BASE SKULL PRIMARY FRONT
python -I tools/measure_hairline.py BASE SKULL SECONDARY SECOND
python -I tools/trace_brows.py CACHE SKULL PRIMARY SECONDARY ROOTS
blender --factory-startup --disable-autoexec -b DETAIL_SKIN/bare.blend --python-exit-code 1 --python tools/groom_scene.py -- SKULL ROOTS GROOM
```

The local patch network uses registered skin observations and synthetic shifts in pigment, lighting and surface height. Its validation measures synthetic recovery. Keep the learned parameters private. The **Multi-light relief** and **Pore prior** nodes control separate bump contributions. The latter adds illustrative pores. A small procedural variation also remains in roughness.

Open GROOM/portrait.blend in Cycles. The eyebrows follow independent traces of the existing atlas. The hairline blends two estimates at the forehead. The short swept shape, temples, nape and fiber density are approximations. The scene builder verifies the packed portrait, checks scalp attachment at five cranial settings and records brow root distances at three settings. Review **Eyebrows** and **Short hair • illustrative** separately. These checks cover static poses. Facial animation requires additional deformation tests.
