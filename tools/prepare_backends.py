"""Stage reviewed Python sources only. Run at setup with approved source checkouts."""

import argparse
import hashlib
from pathlib import Path


def pixel_module(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    expected = "c78261f7a79e4c170d429557a968390e07e619ad8f816fdaf48f37a7c42980e3"
    if expected not in {
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest(),
    }:
        raise ValueError("Unexpected Pixel3DMM source revision")
    # Extract the inference class, drop training-only imports and disable online initialization.
    source = raw.decode().split("class Network_cnn(")[0]
    source = "\n".join(
        line
        for line in source.splitlines()
        if not line.startswith(("from pixel3dmm.", "import pytorch_lightning"))
    )
    source = source.replace("import requests", "pass").replace(
        "requests.exceptions.ProxyError", "ConnectionError"
    )
    source = source.replace("L.LightningModule", "nn.Module").replace(
        "pretrained=True", "pretrained=False"
    )
    compile(source, "localpixel.py", "exec")
    return source.encode()


def prepare(dest, rdf, depth, pixel):
    dest = dest.resolve()
    if any((p / ".git").exists() for p in (dest, *dest.parents)):
        raise ValueError("Keep the inference environment outside Git")
    files = {
        dest / "localpixel.py": pixel_module(pixel / "src/pixel3dmm/lightning/p3dmm_network.py")
    }
    for root, folder in [(rdf, "models/realdenseface"), (depth, "depth_anything_v2")]:
        sources = list((root / folder).rglob("*.py"))
        if not sources:
            raise ValueError(f"No sources for {folder}")
        for path in sources:
            files[dest / path.relative_to(root)] = path.read_bytes()
    for path, data in files.items():
        if path.exists() and path.read_bytes().replace(b"\r\n", b"\n") != data.replace(
            b"\r\n", b"\n"
        ):
            raise ValueError(f"Existing code differs at {path.name}")
    for path, data in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    print(f"Checked {len(files)} external Python files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "rdf", "depth", "pixel"):
        parser.add_argument("--" + name, required=True, type=Path)
    prepare(**vars(parser.parse_args()))
