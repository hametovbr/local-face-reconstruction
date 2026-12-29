"""Composition root. No estimator is registered until the complete model set is ready."""

from local_face_reconstruction.adapters.artifacts import lock, separate
from local_face_reconstruction.adapters.runtime import initialize, read_tools
from local_face_reconstruction.contracts.records import SurfaceSolver, require


def dispatch(args, solver: SurfaceSolver | None):
    if args.command in ("init", "tools", "verify"):
        from local_face_reconstruction.application.setup import setup, verify

        args.store = args.store.resolve()
        require(
            not any((p / ".git").exists() for p in (args.store, *args.store.parents)),
            "Choose a store outside any Git checkout",
            "isolation",
        )
        if args.command == "verify":
            return verify(args.store)
        if args.command == "init" and args.source:
            separate(args.store, args.source)
        with lock(args.store):
            result = initialize(args.store, args.ffmpeg, args.blender)
            if args.command == "tools":
                return result
            return setup(args.store, args.source, args.download, args.python)
    if args.command == "refine":
        from local_face_reconstruction.application.refine import refine

        return refine(args.store, args.input, args.out, args.measurements)
    if args.command == "compare":
        from local_face_reconstruction.application.refine import compare

        return compare(args.store, args.reference, args.baseline, args.candidate, args.out)
    if args.command == "reconstruct":
        from local_face_reconstruction.application.reconstruct import reconstruct

        return reconstruct(args.store, args.scan, args.out)
    if args.command == "scan":
        from local_face_reconstruction.application.intake import scan

        return scan(args.store, args.input, args.out)
    tools = read_tools(args.store)
    if args.command == "fit":
        from local_face_reconstruction.application.fit import fit

        require(
            solver is not None,
            "This build has no production face estimator. No personal data was read.",
            "setup",
        )
        separate(args.store, args.input, args.work)
        return fit(tools, args.input, args.work, solver, resume=args.resume)

    from local_face_reconstruction.evaluation.review import review

    separate(args.store, args.candidate, args.receipt, args.reference, args.out)
    return review(args.candidate, args.receipt, args.reference, args.out)
