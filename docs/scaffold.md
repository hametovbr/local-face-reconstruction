# Synthetic integration test

The first working slice checks the path from decoded pixels to a verified Blender file. [Build and test the wheel](../README.md#run-the-synthetic-test) before trying the commands below. The wheel needs Python 3.12 or newer and uses the standard library. Blender runs its own Python interpreter. The test scripts are outside the installed package.

## What runs

1. The installed `portrait tools` executable resolves FFmpeg and Blender, checks their versions and stores executable paths and SHA-256 digests in a private tool directory. It reports `models_ready: false`. No model is downloaded.
2. The harness creates a 128 × 128 PNG, a byte-identical duplicate, and an eight-frame grayscale FFV1 video in Matroska at 5 fps. The front and side views describe the same ellipsoid. The first and last side views are partially occluded.
3. [The fixture driver](../tests/fit_fixture.py) invokes the installed `fit` command handler with an injected solver. The ordinary `portrait fit` command stops with setup status 3 before opening the input directory. There is no model selection flag or automatic substitute for the full model set.
4. The coordinator inventories sources, collapses duplicate bytes and runs FFmpeg. Each decoded view carries the originating digest, presentation timestamp, rational time base and display ordinal. This bounded fixture reader uses `showinfo` and a 64-frame limit. It scales frames to a square. Production intake still needs native image transforms, streaming, session grouping and a sealed evaluation split.
5. The [test solver](../tests/silhouette.py) runs in another interpreter. It receives the decoded views and a scratch directory. It measures the front silhouette and the median side width. The vertical extent defines two head units. The resulting dimensions determine the three radii of an indexed ellipsoid. The solver receives no reference measurements.
6. Blender starts with factory settings and disabled automatic script execution. It writes one clay scene. A second background process opens that file, checks the evaluated surface against the solver mesh, and renders a PNG with Cycles on CPU.
7. The coordinator freezes the candidate and writes a separate digest receipt. The installed `portrait qa` verifies the receipt and files before comparing dimensions to an analytical reference. The allowed absolute error is 0.00001 per axis in normalized head units.
8. The harness repeats the workflow with an empty run directory. The run IDs must differ, the mesh bytes must match and every original must have its initial hash. Tests reject a changed scene of identical size, a foreign freeze receipt, and an out-of-tolerance reference. Both committed results must reject resume.

## Private outputs

| Path under the chosen output root | Purpose |
| --- | --- |
| `summary.json` | Tool versions, run IDs, mesh hashes, numerical errors and audit results |
| `synthetic media/` and `reference.json` | Raw generated inputs and the separate expected dimensions |
| `first/work/` and `second/work/` | Intake, surface, build and inspect directories. Each contains a [stage receipt](architecture/stage-receipt.schema.json). |
| `first/candidate/` and `second/candidate/` | Indexed surface JSON, editable `head.blend`, `preview.png`, `audit.json` and a content manifest |
| `first/freeze.json` and `second/freeze.json` | Digests of the candidate manifests |
| `first-review/review.json` and `second-review/review.json` | Technical comparisons with visual acceptance left pending |

Each stage writes into scratch space, checks declared outputs and commits a directory by rename. Only an explicit `--resume` on an unfinished run can reuse verified stages. Changed settings, inputs, runtime or stage content prevent reuse. Open a copy for editing. Any change to a frozen file invalidates its digest.

## Repeat the comparison independently

With the environment in the [README](../README.md) use a new review destination.

```powershell
$root = '../portrait-smoke'
.venv/Scripts/portrait.exe qa --store "$root/tools" --candidate "$root/first/candidate" --receipt "$root/first/freeze.json" --reference "$root/reference.json" --out "$root/another-review"
```

Exit codes are 0 for success, 2 for invalid arguments, 3 for missing setup, 4 for inadequate inputs, 5 for a worker error, 6 for invalid contracts or files, 7 for a failed quality check and 8 for workspace conflicts. A dimensional mismatch writes a `needs_revision` report and returns 7.

## Limits of this milestone

The test measures workflow integrity and numeric round trips. It does not evaluate face reconstruction, model performance, session independence or visual likeness. The generated inputs, reference, tools and output folders share the same OS account. A separate process and digest checks do not enforce permissions or authenticate a producer. Keep personal files out until the [isolation and acceptance checks](architecture/verification.md) are implemented. The [roadmap](../ROADMAP.md) covers the full camera solve, surface refinement and projection texture.
