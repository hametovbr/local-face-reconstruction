"""Single mandatory release manifest and content-verified acquisition."""

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from local_face_reconstruction.contracts.records import file_hash, load, require

LOCK = Path(__file__).resolve().parents[1] / "models.lock.json"


def manifest():
    data = load(LOCK)
    rows = data["models"]
    names = {m["local_file"] for m in rows}
    require(
        len(names) == len(rows) == len({m["id"] for m in rows}) == 15
        and all(Path(n).name == n for n in names)
        and sum(m["bytes"] for m in rows) == data["total_bytes"],
        "Invalid model lock",
    )
    return rows


def valid(path, m):
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == m["bytes"]
        and file_hash(path) == m["sha256"]
    )


def url(m):
    base = (
        "https://huggingface.co/" + m["repo_id"] + "/resolve/"
        if m["host"] == "huggingface"
        else "https://raw.githubusercontent.com/" + m["repo_id"] + "/"
    )
    return base + m["revision"] + "/" + m["filename"]


def install(target, source=None, download=False):
    target.mkdir(exist_ok=True, parents=True)
    require(not target.is_symlink() and not target.is_junction(), "Linked model store", "isolation")
    errors = []
    copied = []
    for m in manifest():
        name = m["local_file"]
        dest = target / name
        try:
            if valid(dest, m):
                continue
            local = source / name if source else None
            if local and local.is_file():
                stream = local.open("rb")
            elif download:
                stream = urllib.request.urlopen(url(m), timeout=60)
            else:
                errors.append(name + " missing or invalid, supply locally from " + url(m))
                continue
            with stream, tempfile.TemporaryDirectory(dir=target) as scratch:
                staged = Path(scratch) / name
                with staged.open("xb") as writer:
                    shutil.copyfileobj(stream, writer, 1024 * 1024)
                if not valid(staged, m):
                    errors.append(name + " size or SHA-256 mismatch")
                    continue
                os.replace(staged, dest)
                copied.append(name)
        except OSError as exc:
            errors.append(name + " " + type(exc).__name__)
    require(not errors, " | ".join(errors), "setup")
    return copied
