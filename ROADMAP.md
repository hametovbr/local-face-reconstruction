# From raw media to an editable head

## Acceptance target

Rebuild an editable head from the same original photographs and videos in an isolated workspace. The owner should recognize the same person about as well as in the previously accepted head. Exact vertex positions, topology counts and pixel identity are unnecessary. Evaluate the untextured shape first, then the projection texture. Rigging, animation, body reconstruction and training a new foundation model are outside this milestone.

The [system architecture](ARCHITECTURE.md) defines stage boundaries, data contracts and recovery. The [verification plan](docs/architecture/verification.md) specifies how to test the release.

The [synthetic integration test](docs/scaffold.md) exercises the first slice of milestone 1. Its procedural mesh does not qualify as a portrait acceptance run.

## Work sequence

| Milestone | Work and deliverable | Exit check |
| --- | --- | --- |
| 0. Freeze the comparison | In private storage, hash the originals and approved scenes, record active shape keys and modifiers, and render the accepted geometry and textured version. Freeze the review setup and scoring rules before fitting. | A separate evaluator reproduces the reference views. The reconstruction process cannot read the reference. |
| 1. Extract the application | Package a Python CLI, versioned stage records, configuration, and an isolated background Blender worker. Port inventory, session checks, mesh checks and comparisons first. | A fresh checkout passes tests with synthetic media and a procedural mesh without access to the research directory. |
| 2. Prepare one model set | Review dependencies and rights, pin runtime versions, model code and all required assets. Implement init with integrity checks, provider instructions and a small inference test for each network. Load networks sequentially. | Cold setup succeeds. Repeat offline with the verified cache. Missing, damaged or incompatible inputs fail before fitting. |
| 3. Rebuild observations | Inventory all originals. Decode video locally, preserve timestamps, detect duplicates across stills and video, group capture sessions, and rank frames by focus, pose, illumination, expression and occlusion. Record every exclusion. | Reconcile every file with the private inventory. Produce a contact sheet, coverage report and frozen fit and evaluation split. No duplicate or session crosses the split. |
| 4. Recover coarse geometry | Start from the clean template. Derive landmarks, masks and both shape estimates from the new observations. Jointly fit shared identity, cameras and per-view expressions. Keep template morph coefficients person-specific. | A synthetic fixture recovers known views. The real run produces a neutral editable mesh, camera overlays and profiles without hand-entered frame IDs or camera constants. |
| 5. Recover surface detail | Compute normals, relative depth, dense correspondences and confidence. Fuse views into an independent facial surface. Transfer bounded displacements and evidence-supported asymmetry onto a subdivided editable mesh. Retain the coarse shape and reversible detail layers. | Validate coordinates, coverage and finite values for every required output. Compare the coarse and refined shapes on development views. Reject folds, nose dents and unstable changes around eyelids and lips. |
| 6. Assemble the deliverables | Derive the projection texture from the new inputs. Export geometry and textured Blender scenes, review renders, model versions and a machine-readable run report. | Both scenes reopen in a clean Blender process with all required resources. No prior scene, texture or personal adapter is linked. |
| 7. Run the acceptance test | Build from a clean checkout and empty output directory. Freeze the candidate before the evaluator opens the reference. Repeat with an empty workspace and only the verified dependency cache. | Both runs pass the checks below. Record the commit, environment, timings, peak memory, exclusions and human interventions. |

## Isolation and evaluation

The allowed inputs are original media, generic assets, pinned software, and documented settings. The evaluator may withhold entire sessions before fitting. Never supply old crops, selected frame lists, inferred cameras, labels, masks, personal weights, geometry, textures or cached predictions. Run with only the allowed inputs mounted. Keep private manifests, outputs and evaluation data outside Git.

Reserve whole sessions where coverage permits. Frames previously used to choose the reference are regression examples. Report any overlap with historical development data. If a separate session is unavailable, label the result as same-dataset reproduction. Do not claim independent validation. Use development views for all tuning. If a final evaluation drives a revision, record that reuse.

## Release decision

- **Reproducibility.** No source edits, manual sculpting or transfer of personal parameters between runs. Log any operator choices. A human-assisted run is reported separately from an automated pass.
- **Geometry.** Check the evaluated surface for invalid coordinates, degenerate faces and unintended self-intersections. Inspect eye and lip boundaries, nose, jaw, silhouette and natural asymmetry. Flag regions with insufficient evidence.
- **Matched comparison.** Align once by a global similarity transform, without local warping. Render both heads with identical cameras, focal length, lighting and exposure. Include front, both sides at 30, 45, 60, 75 and 90 degrees, above, below, rear and a full turntable. Repeat under a second light. Review clay, outlines and overlays before color.
- **Measurements.** On the same usable views, report median and 90th-percentile landmark error normalized by face-box diagonal, silhouette discrepancy and regional changes for eyes, nose, lips and jaw. Use the same pose protocol for both heads and separate pose anchors from scored points. Report coverage and failures. Set review thresholds from repeatability tests before the candidate run. Investigate outliers individually. These measurements do not establish identity or a percentage of likeness.
- **Visual acceptance.** Present randomized A/B pairs alongside source views. The owner rates each region and overall likeness as comparable, better or worse. Pass when overall likeness is comparable or better, no material local regression remains unresolved, and both clean runs pass technical checks. Until review, report visual acceptance as pending.

Stop once these criteria are met. Test reuse on a second consenting subject in a later milestone.
