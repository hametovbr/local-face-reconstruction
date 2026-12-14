# Verification and release evidence

[System architecture](../../ARCHITECTURE.md) · [Acceptance target](../../ROADMAP.md#acceptance-target)

The first release must answer two questions. Can the installed application reconstruct a head without receiving any personal result from an earlier experiment? Does the owner find its likeness comparable to the accepted head?

## Test boundaries

| Boundary | Test and expected behavior |
| --- | --- |
| Package | Install the wheel into a clean environment and change the working directory. Imports perform no inference, file discovery, downloads or Blender calls. The numerical core runs without Blender and model frameworks. |
| Setup | Check the complete release on an empty store and again without a network. Remove one file, truncate another and alter a third at constant size in a test store. Expect one report with all failures before personal data is read. |
| Intake | Use synthetic stills, a rotated image, a variable-rate clip, repeated frames, a cross-media duplicate, ambiguous faces and a corrupt file. Account for all sources. No connected group may cross the split. |
| Model adapters | Use approved generic fixtures for every real adapter. Verify crop inversion, mirror sign, label preservation, units, coverage and output completeness. Wrong axes, missing maps and invalid numeric values must fail. A valid occlusion mask must pass. |
| Geometry | Project a known asymmetric mesh at multiple angles. Check pose recovery up to global similarity, projection and inverse projection, normals, depth versus inverse depth and a head-to-Blender round trip. A second rotation of head-space normals must fail the oblique test. |
| Layer selection | Inject a local dent with good landmark agreement, inverted triangles, a crossed lip edge and a wrong base digest. Preserve the valid dense base. Verify that a legitimate open neck boundary passes. |
| Recovery | Kill a worker after it writes partial output. Simulate a zero exit with a missing file, a changed digest, a second writer and cancellation. Downstream work must never read a partial result. A clean run must ignore all earlier personal artifacts. |
| Blender | Build both scenes from a procedural mesh, pack the projected image, move the bundle, reopen in a fresh process and inspect the evaluated geometry. Test separate eye objects as well as mesh self-intersections. |
| Isolation | Place sentinel files in protected input areas. Verify access denial from a fit worker and record the exposed roots. Verify offline processing and ensure the evaluator cannot change the candidate. |
| Comparison | Missing view pairs, inconsistent landmarks, changed resolution or a mismatched protocol must be reported. Never improve the score by silently dropping a failed view. |

Public CI uses synthetic fixtures. A private integration run exercises the full licensed model set, the actual Blender build and the target device. A passing synthetic build alone cannot qualify a release.

## Private acceptance procedure

1. **Freeze the protocol first.** Record original file hashes, the reference scene and active layers, reference outputs, landmark and region definitions, pose anchors, normalization, view list, lighting and color management. Estimate renderer and detector repeatability on fixed inputs. Set and record tolerances before viewing a candidate. Record prior use of evaluation images.
2. **Perform two clean runs.** Use the same code, complete release, raw media, settings and deterministic split policy. Start the first with an empty store and the second offline with the verified generic store. Start both with empty private outputs. Recompute grouping, roles and crops in each. Check the two inventories and role assignments before comparing geometry. Log peak resources, execution time, seeds, environment and interventions.
3. **Verify technical quality.** Confirm all required receipts and the frozen bundle digests. Both runs must pass geometry and reopen checks. No hand-edited geometry, previous image selections, subject-specific constants or reused intermediate results are allowed. Classify any assisted selection separately.
4. **Compare like with like.** Compare each candidate to the reference and the two candidates to one another. Use one global similarity alignment per head with the same stable anchors. Use matched cameras and lights for the [review views](../../ROADMAP.md#release-decision). For photo projections, fit pose on a fixed anchor subset and score disjoint points. Compare identical valid pairs in each region and report failures and coverage.
5. **Keep the evidence interpretable.** Report median and P90 point distance divided by the same source face-box diagonal, silhouette error as `1 − intersection / union`, and per-region changes by view and capture group. Report the two runs separately. A detector reused for fitting and evaluation measures consistency with itself. Scores from different point sets or protocols cannot be combined into a likeness percentage.
6. **Obtain the owner's decision.** Randomize A/B positions and show clay before projection color, with the original views nearby. Inspect both profiles, oblique views, eyelids, eye contact, nose, lips, jaw and asymmetry. Record comparable, better or worse for each region and overall. Review meaningful regressions even when the average improves.

If there are no untouched sessions, report same-dataset reproduction and the historical overlap. Never claim independent validation from a session already used to choose a model. A review that informs another revision becomes development evidence.

## Meaning of a result

| State | Evidence |
| --- | --- |
| Blocked | Missing dependencies, inadequate views, incomplete work, isolation failure or failed geometry. Retain the diagnostic reason. |
| Technical pass | Both fresh runs meet the technical requirements and have complete paired reports. Visual acceptance is pending. |
| Needs revision | The owner rates overall likeness worse, a material regional defect remains, or a difference between the two runs exceeds the frozen tolerance without resolution. |
| Accepted | Both runs pass technically, reproduce the result within the agreed protocol and receive comparable or better overall likeness with no unresolved material regression. |

The review owns these states. An accepted run ends this milestone. Testing a new person is a separate generalization experiment.
