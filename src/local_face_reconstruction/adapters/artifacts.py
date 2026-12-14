"""One writer per workspace. Commit complete directories on the same filesystem."""

import os
import re
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from local_face_reconstruction.contracts.records import (
    WorkflowError,
    digest,
    file_hash,
    load,
    require,
    write,
)


@contextmanager
def lock(root: Path):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".writer.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise WorkflowError("isolation", "Output already has a writer") from exc
        yield


def separate(*paths: Path):
    roots = [p.resolve() for p in paths]
    for i, root in enumerate(roots):
        for other in roots[:i]:
            require(
                not (root.is_relative_to(other) or other.is_relative_to(root)),
                "Inputs and output locations must be disjoint",
                "isolation",
            )


def publish(path: Path, value: dict):
    require(not path.exists(), "Output already exists", "isolation")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        write(pending, value)
        pending.rename(path)


def describe(root: Path, contracts: dict[str, str], extra=()) -> dict:
    require(not root.is_symlink() and not root.is_junction(), "Linked output directory")
    require(
        {p.name for p in root.iterdir()} == set(contracts).union(extra), "Unexpected output set"
    )
    output = {}
    for name in (*contracts, *extra):
        path = root / name
        require(
            not path.is_symlink() and path.is_file() and path.stat().st_size > 0, "Invalid output"
        )
        if name in contracts:
            output[name] = {
                "contract": contracts[name],
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
    return output


@dataclass(frozen=True)
class StageStore:
    root: Path
    run_id: str
    release: str
    runtime: str
    resume: bool = False

    def run(
        self,
        stage: str,
        inputs: dict,
        settings: dict,
        outputs: dict,
        produce: Callable[[Path], None],
        validate: Callable[[Path], None],
    ) -> Path:
        # Reject malformed stage declarations before constructing output paths.
        require(
            re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.run_id)
            and inputs
            and outputs
            and "receipt.json" not in outputs
            and all(re.fullmatch(r"[a-z][a-z0-9_]{0,62}", key) for key in (stage, *inputs))
            and all(
                re.fullmatch(r"[0-9a-f]{64}", value)
                for value in (self.runtime, self.release, *inputs.values())
            )
            and all(
                re.fullmatch(r"[a-z][a-z0-9_-]{0,63}\.[a-z0-9]{1,12}", name)
                and re.fullmatch(r"[a-z][a-z0-9_]*\.v[1-9][0-9]*", contract)
                for name, contract in outputs.items()
            ),
            "Invalid stage declaration",
        )
        request = {
            "stage": stage,
            "job": "batch",
            "run_id": self.run_id,
            "inputs": inputs,
            "release_sha256": self.release,
            "runtime_sha256": self.runtime,
            "settings_sha256": digest(settings),
        }
        base = {"schema": "stage-receipt.v1", "request": request, "request_sha256": digest(request)}
        dest = self.root / stage
        if dest.exists():
            require(self.resume, "Stage already exists", "isolation")
            files = describe(dest, outputs, ("receipt.json",))
            require(
                load(dest / "receipt.json") == {**base, "outputs": files},
                f"Invalid {stage} receipt or changed inputs. Start a fresh run.",
            )
            validate(dest)
            return dest
        with tempfile.TemporaryDirectory(prefix=f".{stage}-", dir=self.root) as tmp:
            pending = Path(tmp) / "artifacts"
            pending.mkdir()
            produce(pending)
            files = describe(pending, outputs)
            validate(pending)
            write(pending / "receipt.json", {**base, "outputs": files})
            pending.rename(dest)
        return dest
