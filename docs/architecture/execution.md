# Execution, isolation and recovery

[System architecture](../../ARCHITECTURE.md) · [Reconstruction](reconstruction.md) · [Verification](verification.md)

## Setup owns the shared store

The release lock binds the application build to its environment locks, worker code, generic template bindings and one complete model manifest. Each external file has a logical role, exact upstream revision, source path, byte length, SHA-256, format, attribution, terms and acquisition method. Pin model implementations and preprocessing as carefully as the weights. The initial external file inventory is about 5.95 GB. Installation, scratch space and reconstruction outputs require separate capacity estimates.

1. Resolve the configured executables and exact Python environments. Start qualification on Windows with external CPython 3.12 and Blender 5.2 as separate runtimes. Use a 16 GB RAM and 12 GB VRAM workstation as a test target. Measure peaks before publishing minimum requirements. Verify FFmpeg, ffprobe, the selected inference providers and Blender by running small fixtures. A supported device must pass the same contract tests and use the same models.
2. Check local files before any network request. For permitted Hub downloads, pass the [full commit hash and filename](https://huggingface.co/docs/huggingface_hub/en/guides/download). Show the terms and instructions for assets the operator must obtain directly. Do not accept agreements automatically. List every missing, corrupt or inaccessible dependency together.
3. Download into staging, verify before opening, then promote verified files under an exclusive setup lock. Never execute source from the cache or media directories. Use reviewed loaders with strict tensor keys and shapes. For PyTorch use [restricted weight loading](https://docs.pytorch.org/docs/stable/notes/serialization). A matching hash proves byte identity only. Legacy pickled geometry requires a reviewed offline conversion to numeric arrays with recorded input and output digests before release. Never fall back to unrestricted unpickling.
4. Exercise each adapter on an approved nonpersonal fixture and check outputs, units and conventions. Mark the store ready only when all checks pass. Both fit and review verify the lock and local files before reading personal data. Failure directs the operator to rerun setup.

Run inference and rendering offline. Start with one heavy job at a time and process multiple views per model. End the inference process before starting Cycles. On memory exhaustion keep the validated stages, report the failed job and peak usage, then stop. Changing batch settings requires a new request. Avoid silent changes in precision, model or device.

## Private storage and permissions

```text
shared/                         verified generic releases, read-only during runs
originals/                      source media, read-only for intake
private/<run>/
  intake/                       private inventory, aliases, split and exclusions
  views/                        admitted fit and development views
  evaluation/                   sealed evaluation views and split metadata
  work/                         run specification, attempts, receipts and artifacts
  candidate/                    frozen geometry, color, coverage and report
  freeze.json                   read-only receipt for the evaluator
reference/                      approved scenes, protocol, baseline and historical overlap flags
reviews/<review>/               paired renders, measurements and decision
```

All directories live outside the checkout. The layout describes ownership. Directory names alone provide no access control.

| Principal | Reads | Writes |
| --- | --- | --- |
| Setup | Approved providers, local dependencies and synthetic fixtures | Shared store and readiness record |
| Intake | Generic store and originals | Inventory, restricted views and sealed evaluation set |
| Fit coordinator | Generic store, restricted views, fit-only split summary and its own committed work | Work records, one candidate and its freeze receipt |
| Worker | Assigned job inputs and required generic files | Assigned scratch directory only |
| Evaluator | Generic store, sealed set, frozen candidate, freeze receipt, reference and protocol | New review directory only |

Launch intake and fitting as distinct steps of `portrait fit`. For acceptance use separate OS permissions or an isolated workspace exposing only the allowed inputs to each process. The fit process receives no original paths, held-out images, previous workspace or reference handle. Restrict its private temporary directory and environment as well. If isolation cannot be verified, label the run unverified. A process boundary by itself provides runtime separation only. A supervisor can pass the private originals path to intake. Start the solver with an explicit input directory, a sanitized argument list and no inherited handles to the original collection.

Use opaque IDs in logs. Keep even hashes, thumbnails, EXIF, exception traces, model outputs and comparison sheets private. Never include a person's data in the shared store, telemetry, repository, CI fixtures or automatic issue reports.

## One stage transaction

Each command has one coordinator. Acquire an OS-held exclusive lock on its output area. Concurrent attempts fail before writing. Run the fixed dependency order in code. Numerical iterations stay inside their stage.

1. Freeze the request with its run ID, stage, job, release digest, relevant runtime and settings digests, and named input digests. The inputs include upstream **content**, possibly an index of multiple files. Hash exact stored bytes. Keep the resolved settings and versions with the run.
2. On explicit resume, allow reuse only inside this unfinished run. Recompute the request digest and check every expected output name, version, byte count, SHA-256 and semantic constraint. There is no global portrait cache.
3. Otherwise create a new scratch directory on the destination volume. Supply arguments as an [argument vector](https://docs.python.org/3/library/subprocess.html) without shell interpolation. Use a fixed worker path. Enforce an exit status, timeout, cancellation and closed files. No worker edits the run state.
4. Check the stage-specific output set, types, dimensions, coordinate frames, finite values, view IDs and topology. Reject duplicate JSON keys, links outside the job root, unexpected files and unbounded array sizes. Decode numeric NPY or NPZ with [pickle disabled](https://numpy.org/doc/stable/reference/generated/numpy.load.html). Stream large frame sets in bounded chunks.
5. The coordinator writes the successful receipt last, closes the files and renames the complete temporary directory into a fresh final location on the same filesystem. Failed jobs leave an attempt record and no committed output. On restart ignore incomplete temporary directories. Verify published bytes again before reuse.
6. Freeze a candidate by writing a manifest covering both reopened scenes, geometry, material resources, applied layers, coverage and report digests. Publish `freeze.json` last outside the bundle. Include the run ID, release digest, candidate manifest digest and the split ID provided by intake. Hand this receipt and read-only bundle to the evaluator without access to the work directory. Check both the digest and the sealed split ID before review. This detects accidental mix-ups. It does not authenticate the producer. Refuse resume or overwrite after freeze.

The [receipt schema](stage-receipt.schema.json) describes a committed computation. A proposal that was computed correctly and rejected for poor geometry still has a receipt. A missing required array does not. Validate the output contract in addition to the [closed JSON object structure](https://json-schema.org/understanding-json-schema/reference/object).

### Failure handling

A successful command exits with zero. Return a nonzero exit with a stable error category and an actionable private report for other outcomes. Keep these cases distinct.

| Category | Recovery |
| --- | --- |
| `setup` | Repair the shared store with `init` before intake. |
| `coverage` | Explain missing poses or ambiguous subjects. Rebuild the split in a new run after changing inputs. |
| `worker` | Stop the child process, keep completed stages, and allow explicit resume after the resource or runtime problem is resolved. |
| `contract` | Identify the failed invariant and affected output. Recompute from the last verified inputs. A code fix requires a new release identity. |
| `quality` | Reject an unsafe proposal. Block freeze only when no valid base or final scene passes. |
| `isolation` | Refuse acceptance. Repeat from an empty private workspace with verified access boundaries. |

### Worked example

The [synthetic receipt](stage-receipt.example.json) describes a point projected from camera space. For this fixture the input bytes are the ASCII strings `[50,50,32,24]` for `[fx,fy,cx,cy]` and `[0,0,2]` for the point. The release, runtime and settings bytes are respectively `release`, `runtime` and `{}`. The output bytes are `{"u":32,"v":24,"z":2}`. None include a trailing newline.

Compute `request_sha256` over the request object alone. Keys and values in that object are restricted to ASCII identifiers and lowercase hex digests. Serialize with `json.dumps(request, sort_keys=True, separators=(",", ":")).encode("ascii")`. Timestamps, progress and host paths live outside this key. Job identity is stable within the frozen run specification.

## Worker protocol

A JSON job specifies the operation, contract version, input names and digests, allowed output names and render settings. For Blender use the equivalent of the following [command line](https://docs.blender.org/manual/en/5.0/advanced/command_line/arguments.html) with absolute paths supplied by the coordinator.

```text
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python <installed-worker.py> -- <job.json>
```

The worker opens only the assigned scene or starts empty. It emits a structured result and closes without changing user preferences. The coordinator treats a zero exit with missing outputs as failure. For all stages record the stage ID, job ID, duration, available RAM and VRAM measurements, failure code and suggested recovery. Mark unavailable measurements explicitly.

## Dependency changes within an unfinished run

| Change | Recompute | Preserve when digests still match |
| --- | --- | --- |
| View or grouping changes | Start a new run with a new split | Verified generic store |
| Crop or orientation correction | Affected observations and dependent fit, layers and scenes | Unaffected view measurements |
| Camera or geometry update | Visibility, depth calibration, affected projections, layers, texture and scene checks | Image-space predictions with unchanged crops |
| Lighting for review only | Fresh matched review for both heads under a new protocol ID | Frozen candidates and all fit stages |
| Model, adapter, template or lock revision | Setup validation and a fresh run | Unchanged verified generic blobs |

Roll back by selecting the previous complete release and its matching store in a new workspace. Keep the last accepted candidate immutable. Never merge partial results from different releases.
