# System architecture

**Target architecture.** The [working scaffold](docs/scaffold.md) exercises the installed CLI, four committed stages, Blender worker and geometry review on synthetic data. The following sections describe the complete target, including the fitting and isolation measures still to be implemented. [Model setup](docs/model-licenses.md) qualifies the external stack before fitting.

Build one local Python application with a fixed sequence of stages. Give each stage explicit inputs and a verifiable output. Run model inference and Blender in short-lived processes. Keep the reference in private evaluation storage. Compare it with the new head only after freezing the candidate.

The test is to start twice from the same raw photographs and videos and produce an editable head of comparable likeness. The [roadmap](ROADMAP.md) defines acceptance. [Reconstruction](docs/architecture/reconstruction.md) describes the mathematics and model responsibilities. [Execution](docs/architecture/execution.md) defines installation, storage and recovery. [Verification](docs/architecture/verification.md) explains how to prove a clean run.

## A run on one workstation

```mermaid
flowchart TD
    Sources["Approved providers or local files"] --> Init["portrait init"]
    Init --> Store[("Verified generic assets")]
    Originals["Read-only photos and videos"] --> Intake["Intake and session split"]
    Store --> Intake
    Intake -->|Fit and development views| Measure["Measure all required signals"]
    Store --> Measure
    Measure --> Solve["Fit cameras, expression and shared shape"]
    Store -->|Template and bindings| Solve
    Solve --> Refine["Evaluate detail on a common dense base"]
    Measure --> Refine
    Refine --> Scene["Build, reopen and inspect both Blender scenes"]
    Scene --> Candidate["Frozen candidate and run report"]
    Candidate --> Review["portrait qa"]
    Intake -->|Sealed evaluation set| Review
    Reference["Approved head and review protocol"] --> Review
    Review --> Owner["Matched renders, measurements and owner decision"]
```

`portrait fit` owns the path from intake to the frozen candidate. A dedicated intake process partitions the original media. The subsequent solver process can see only the permitted views and generic inputs. The three commands are entry points into one installed package. The examples below show the intended interface.

```text
portrait init --store <assets>
portrait fit --store <assets> --input <originals> --work <new-private-run>
portrait fit --store <assets> --input <originals> --work <same-private-run> --resume
portrait qa --store <assets> --candidate <frozen-bundle> --receipt <freeze-receipt> --evaluation <sealed-set> --reference <private-reference> --out <new-review>
```

Only setup can contact a provider. Preparation and inference use the same release manifest. A workspace belongs to one run for one consenting person. A fresh run can reuse verified generic dependencies only. Resume is a recovery operation within an unfinished run and cannot count as a second clean start.

## Modules and dependency direction

Package from `src/local_face_reconstruction/` using `pyproject.toml` and a single `portrait` console entry point. Test the installed wheel outside the checkout to catch missing workers, data files and accidental imports. See the [Python Packaging User Guide on src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/).

| Package or module | Owns | Dependency rule |
| --- | --- | --- |
| `cli.py` and `bootstrap.py` | Arguments, exit codes, process entry and wiring of concrete dependencies | Only the composition root selects implementations. No work on import. |
| `contracts/` | Immutable records, array specifications, frame conventions, version checks, failure codes | Standard library and NumPy only. No path discovery, model imports or scene access. |
| `application/` | Setup, intake, the fixed fit workflow, stage validation, cancellation, resume and freeze | Calls numerical functions directly. Declares small interfaces for external effects. |
| `geometry/` | Projection, robust fitting, visibility, fusion, subdivision bindings, layer selection and texture projection | Imports contracts and numerical libraries. Deterministic functions take data and explicit settings. |
| `adapters/` | Files, asset providers, FFmpeg, model preprocessing and inference, process launch | Implements application interfaces. Converts provider outputs to contracts at the boundary. |
| `blender_worker/` | Template evaluation, scene construction, rendering, evaluated mesh inspection and reopen checks | Only package importing `bpy`. Runs under Blender with a small file protocol. |
| `evaluation/` | Read-only candidate verification, matched comparisons and owner review records | Uses shared contracts, projection and render interfaces. No fit code may import it or consume review outputs. |

The public integration surface is the CLI and the versioned files it produces. Internally, keep the interfaces at the points where work crosses a process, device or storage boundary.

| Boundary | Caller supplies | Caller receives |
| --- | --- | --- |
| Media reader | A permitted source and sampling rules | Oriented frames, stream timestamps, transforms and decode failures |
| Model runner | Fixed model ID, verified inputs and a scratch destination | A complete set of typed measurements for the requested views |
| Scene runner | Operation, input digests, numeric mesh data, camera and render settings | Declared scene, mesh, render or inspection files and a result record |
| Artifact store | A stage request and validated scratch outputs | A committed [receipt](docs/architecture/stage-receipt.schema.json) or a structured error |

A command owns its output directory. Workers only write to temporary job directories. A model predicts observations. The solver decides which evidence changes geometry. Blender builds and inspects the scene. The owner judges likeness.

## Decision record

The following decisions apply to the proposed first release. Reconsider them against a concrete failed test or a measured bottleneck.

### ADR 01 — One application with process boundaries

The target is one operator and one machine. Blender has its own Python environment. Inference libraries and renderers can compete for memory. Keep the workflow in one package, isolate those runtimes, and schedule one heavy job at a time. This costs startup time but gives predictable resource lifetimes. Batch views per model before considering persistent workers. Consider a service only if a second machine or independent clients actually require it.

### ADR 02 — One complete model set

All required models and support files are versioned together. A missing dependency stops preflight. A valid low-confidence prediction can receive zero influence. Distinguishing those cases keeps downstream contracts stable without forcing every model to deform the head. A model replacement requires a new lock and a repeat of the comparison protocol.

### ADR 03 — Private files and one writer

A small, fixed graph can run in ordinary Python with inspectable files. A completed stage is a validated receipt plus its content, never the mere existence of a filename. This allows bounded retries after a crash. Revisit database-backed scheduling only if simultaneous writers or measured lookup costs justify it. Keep case data out of source control and the shared model cache.

### ADR 04 — Freeze before comparison

The accepted reference is useful for judging the result and would invalidate the experiment if used to initialize it. Access boundaries and a separate review command keep that distinction testable. Any change after freeze creates a new run or a new review, preserving the prior evidence.

## Order of extraction

Start with a synthetic photograph and short video, a procedural mesh and two separate output directories. Exercise intake, one stage receipt, a Blender round trip and an isolated comparison. Test doubles belong only to the test suite. Then integrate the complete model set, the shared fit and the detail pass in [milestone order](ROADMAP.md#work-sequence).

Port the tested inventory, session, mesh and comparison logic first. Reimplement the parts that executed case-specific scripts, read old results at import time, patched model sources at runtime or depended on fixed frame IDs. Keep the research workspace read-only and outside the package. Stop at accepted static geometry and projection color. Rigging, animation and training new foundation models have separate success criteria.
