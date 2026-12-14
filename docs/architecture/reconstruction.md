# Reconstruction and measurement contracts

[System architecture](../../ARCHITECTURE.md) · [Execution](execution.md) · [Verification](verification.md)

The system solves for a neutral, editable head shared across views. Each view has its own camera and expression. Image space predictions, reconstructed observations and applied deformations remain distinguishable throughout the run.

## 1. Prepare observations

Inventory every input by its byte digest. Retain all original aliases in private intake records. Use a local decoder and [ffprobe stream and frame metadata](https://ffmpeg.org/ffprobe.html) for video. Retain the stream index, integer presentation timestamp, rational time base and display ordinal. A frame index divided by nominal FPS can misidentify a frame in variable-rate video. Record missing timestamps and orientation metadata explicitly.

Group an entire clip, capture bursts, exact copies and confirmed near-duplicates across media into connected groups before splitting. Record which links established the groups. When membership is ambiguous, keep the linked views together or request a logged decision. A complete inventory can include decodable views excluded for blur, absent faces, ambiguity, occlusion, strong expression or a different capture period. Exclude views with unresolved subject identity.

Reserve whole groups for evaluation first. Within the remaining material, separate fitting views from development views where possible. Rank for angular coverage, neutral expression, clarity and visibility. Select texture sources separately from the eligible fitting views. Cap the influence of correlated frames from a single session. Report coverage gaps, including the back of the head. Many frames of one pose cannot constrain depth.

## 2. Run the required measurements

Use one job per model over frozen view IDs, in bounded batches. Process landmarks before deriving crops. Compute semantic masks before the face-normal network. Keep the two shape regressions and the two depth estimates distinct. Every selected fit or development view must have the complete expected records. The QA process computes its own observations from the sealed set after freeze.

| Required resource | Normalized product | Role and constraint |
| --- | --- | --- |
| MediaPipe Face Landmarker | Indexed image points and expression scores | Define crops, pose anchors and expression attenuation. Record the landmark schema. |
| Face parsing | Semantic class IDs and validity mask | Separate skin, eyes, lips and occluders. Use nearest-neighbor sampling for labels. |
| 3DDFA_V2 MB0.5 and MB1 with basis, statistics and triangles | Two decoded shape and pose estimates | Compare after alignment. Use agreement as a bounded prior and report conflicts. |
| Sapiens Normal FP32 | Normal field and valid pixels | Broad orientation constraint. Qualify precision on curved surfaces before changing weights. |
| Depth Anything V2 Small | Relative inverse depth and valid pixels | Global depth ordering. Calibrate per view. |
| FaceDepth | Face-specific relative inverse depth and valid pixels | Fit its own scale and offset. Compare with the global estimate. |
| RealDenseFace-S and UV topology | Indexed image correspondences, relative depth and face connectivity | Reconstruct an independent partial face surface in a separate solve. |
| Pixel3DMM normals | Local face normals with explicit output frame | Estimate fine relief. Verify the axis mapping on both oblique views. |
| MakeHuman base mesh and morph target | Generic editable template and displacement basis | Start neutral. Determine the coefficient from this run only. |

These are nine model packages or weight files and six supporting assets in the current inventory. A release must also supply a reviewed **generic binding map** for its template. It defines landmark anchors as triangle IDs and barycentric weights, region masks, symmetry pairs, protected eye and mouth loops, expected open boundaries, eye attachment points and UV seams. Author the map once against a clean template. Check that the anchors remain on their intended triangles, their weights sum to one, and their projections agree with neutral frontal and profile fixtures. Key it by the ordered topology digest. It must contain no fitted coordinates from a prior subject. Missing bindings block setup even if all external weights are present.

## 3. Use one geometry convention

| Frame | Contract |
| --- | --- |
| Oriented image | Origin at the center of the top-left pixel, `u` right, `v` down. Store width and height after orientation. Persist the full image-to-crop transform and its inverse, including padding, scale and reflection. |
| Head H | Right-handed. In a frontal image +X is viewer-right, +Y is up and +Z points out of the face. Distances use template units. Report metric scale only with a measured reference. |
| Camera C | +X right, +Y down, +Z forward. Column vectors satisfy `P_c = R_ch P_h + t_ch`. Require a proper rotation and positive depth for visible points. |
| Blender B | +Z up and the face toward −Y. Apply `(x, y, z) → (x, −z, y)` once when writing head geometry. Convert camera axes explicitly to Blender's local view along −Z with +Y up. |

Use the pinhole projection `u = fx Xc/Zc + cx`, `v = fy Yc/Zc + cy` on the oriented, rectified image. Declare the distortion assumption. Apply the crop transform only after projection. Validate inverse projection with points on both sides of the axis. EXIF focal information provides a prior only when the sensor and crop assumptions are known.

Model adapters declare their native frame, axis permutation, sign and mirror handling. Reflect both sampling coordinates and the vector component on a flipped prediction. Normalize valid normals. Apply `R_chᵀ` only to camera-frame normals when moving them to H. A second rotation of a head-frame prediction previously produced large oblique-view errors. Qualify each pinned adapter on frontal and oblique fixtures before reuse.

Fit scalar relative depth against `Zc` and inverse depth against `1/Zc` on visible overlap, using a robust scale and offset per model and view. Reject an ill-conditioned calibration for that region and report the loss of support. Never combine uncalibrated depth values or interpret them as physical units.

## 4. Solve the shape and test changes

1. **Initialize the shared head.** Use template bindings, sparse landmarks and aligned shape priors. Fix the template scale and a reference pose to remove gauge freedom. Alternate per-view pose, focal and expression updates with shared neutral geometry updates. Robust losses limit outliers. Smoothness, symmetry and depth bounds control unconstrained regions. Fit only on the fitting split.
2. **Update visibility.** Rebuild the depth buffer and projected masks after mesh or camera changes. Combine front-facing tests, occlusion, semantic masks, expression, mirror consistency and angular diversity. Begin with equal weight for comparable valid observations. Treat confidence as a heuristic. Report contributing views and distinct sessions separately.
3. **Recover a second surface.** Triangulate dense correspondences and fit relative depths with bounded pose and expression corrections. Fix one camera. The solve can use the estimated cameras and scale, but receives no fitted head vertices as depth targets. Save coverage and residuals. This tests the template against another surface estimate from the same images.
4. **Create one dense base.** Evaluate a specified subdivision of the coarse head once, preserve the editable coarse copy, and record the topology change. Bind every displacement to that exact base. Fit a low-frequency shape proposal from the second surface and a separate fine proposal from normal agreement along edges, with curvature regularization and tapered boundaries. Constrain asymmetric changes to evidence consistent across views.
5. **Compare on equal terms.** Render the dense base, shape-only and detail-only candidates with identical cameras. Evaluate a combined candidate explicitly before applying both. Use development views for selection. With no separate development group, apply the frozen conservative policy and label the comparison in-sample. Preserve the base when improvement is unclear. Record applied amplitudes and rejection reasons.
6. **Check the evaluated surface.** Require valid indices, stable orientation, expected boundaries and zero unintended self-intersections. Inspect oblique silhouettes, nose cross-sections, eyelids, lip edges and eye contact. Reject a harmful proposal even when its average projection error falls. A failed base or insufficient pose coverage stops reconstruction with a coverage or geometry report.
7. **Build the two scenes.** Use the same geometry and active layer values in both. Project color only onto visible supported UV regions, retain a coverage mask and use a neutral material elsewhere. Pack textures and reopen both scenes in a fresh Blender process. Color cannot compensate for a failed clay comparison.

The first implementation uses frozen weights. A bounded image residual with per-view lighting may be tested within refinement if geometric evidence leaves repeatable defects. Compare it on the same dense base and rebuild visibility between updates. Keep the fixed workflow unchanged until a controlled experiment justifies a new release. Prior reductions in photometric loss have coincided with mesh intersections.

### Decision rule for a detail layer

Freeze the comparison views, geometry checks, tolerances and metric priority before fitting. Compare every proposal against the same dense base, including cases with low coverage. The primary evidence for relief is agreement with held-back development normals where available. Landmark and silhouette changes by region guard against destructive corrections. Do not select on the final evaluation set.

- Require two geometrically distinct supporting views for a new local displacement. Track their capture groups separately. Limit unsupported regions to the regularized base.
- Disqualify a candidate if it violates mesh checks, loses required coverage or exceeds the regional regression budget. Record the affected region, views and measured change.
- Among qualified proposals, require an improvement larger than measured variability. Prefer the smaller displacement on a tie. If no qualifying gain can be demonstrated, retain the dense base. Every model still has an output and a recorded use in the decision.

## 5. Persist enough information to check each handoff

| Record | Required data and validation |
| --- | --- |
| View | Source digest, view and session IDs, role, timestamp or still marker, orientation, dimensions, crop transform and inverse, decoder version and reason for selection or exclusion |
| Observation | View and model revision, preprocessing version, coordinate frame, units, numeric array, validity mask and support. Points use `N × 2`, normals `H × W × 3`, depth and labels `H × W`. Valid samples must be finite. |
| Camera | View ID, intrinsics, distortion policy, `R_ch`, `t_ch`, expression and residuals. Check orthogonality, determinant and projection error. |
| Surface | Head-frame vertices `V × 3`, ordered faces and corner UVs, topology ID, parent base digest, subdivision specification and per-vertex support. Resolve indices only within that topology. |
| Layer | Base geometry digest, topology ID, `V × 3` delta, amplitude, eligible support and decision. A change to the base invalidates the delta even when vertex counts match. |
| Candidate | Scene and texture digests, active layer IDs and values, geometry checks, coverage, provenance and render settings. Reject a scene that changes on reopen beyond the declared numerical tolerance. |

Missing outputs, mismatched frames or invalid arrays are execution failures. An observed occlusion with a valid mask is data. Represent missing support with a validity bit and a finite placeholder excluded from computations. Never invent an observation to keep a stage running.
