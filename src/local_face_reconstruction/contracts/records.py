"""Stable data representations shared by command handlers and file adapters."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class WorkflowError(Exception):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


def encode(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def digest(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise WorkflowError("contract", "Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(token):
    raise WorkflowError("contract", f"Nonfinite JSON number {token}")


def load(path: Path) -> dict:
    try:
        value = json.loads(
            path.read_bytes(), object_pairs_hook=_unique, parse_constant=_invalid_constant
        )
    except (ValueError, UnicodeError) as exc:
        raise WorkflowError("contract", "Invalid JSON record") from exc
    if not isinstance(value, dict):
        raise WorkflowError("contract", "Expected a JSON object")
    return value


def write(path: Path, value: object) -> None:
    with path.open("xb") as stream:
        stream.write(encode(value))


def require(condition: object, message: str, category: str = "contract") -> None:
    if not condition:
        raise WorkflowError(category, message)


@dataclass(frozen=True)
class Tools:
    ffmpeg: Path
    blender: Path
    runtime_sha256: str


class SurfaceSolver(Protocol):
    """The solver receives decoded views only. It writes mesh.json in head coordinates."""

    implementation_sha256: str

    def solve(self, views: Path, output: Path) -> None: ...
