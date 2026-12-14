"""Small, bounded grayscale intake for the first integration milestone."""

import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from local_face_reconstruction.adapters.runtime import execute
from local_face_reconstruction.contracts.records import file_hash, load, require, write

SIZE = 128
LIMIT = 64
FORMATS = {".png": "still", ".jpg": "still", ".jpeg": "still", ".mkv": "video", ".mp4": "video"}
TIMEBASE = re.compile(rb"showinfo[^\n]*config in time_base:\s*(\d+)/(\d+)")
FRAME = re.compile(rb"showinfo[^\n]*\]\s*n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")


@dataclass(frozen=True)
class Source:
    path: Path
    kind: str
    sha256: str

    def record(self):
        return {"source": self.sha256, "kind": self.kind}


def inventory(root: Path) -> list[Source]:
    require(root.is_dir(), "Missing media directory", "coverage")
    sources = []
    for p in sorted(root.rglob("*")):
        require(
            not p.is_symlink() and not p.is_junction(), "Linked media is not allowed", "isolation"
        )
        if p.is_file():
            kind = FORMATS.get(p.suffix.lower())
            require(kind, "Unsupported file in input directory", "coverage")
            sources.append(Source(p, kind, file_hash(p)))
    require(sources, "No inputs", "coverage")
    return sorted(sources, key=lambda s: (s.sha256, s.kind))


def decode(ffmpeg: Path, sources: list[Source], out: Path):
    seen = set()
    views = []
    with (out / "frames.raw").open("xb") as raw:
        for source in sources:
            if source.sha256 in seen:
                continue
            seen.add(source.sha256)
            remaining = LIMIT - len(views)
            result = execute(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-xerror",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    source.path,
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"scale={SIZE}:{SIZE},format=gray,showinfo",
                    "-vsync",
                    "0",
                    "-frames:v",
                    str(remaining + 1),
                    "-threads",
                    "1",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ]
            )
            require(file_hash(source.path) == source.sha256, "Source changed while decoding")
            frames = FRAME.findall(result.stderr)
            bases = TIMEBASE.findall(result.stderr)
            require(
                frames and len(frames) <= remaining,
                f"Expected 1 to {LIMIT} frames in total",
                "coverage",
            )
            require(
                len(set(bases)) == 1 and len(result.stdout) == len(frames) * SIZE * SIZE,
                "Invalid timestamp or frame count",
            )
            time_base = [int(n) for n in bases[0]]
            for index, (ordinal, pts) in enumerate(frames):
                require(int(ordinal) == index, "Nonconsecutive frame ordinals")
                views.append(
                    {**source.record(), "ordinal": index, "pts": int(pts), "time_base": time_base}
                )
            raw.write(result.stdout)
    write(
        out / "views.json",
        {
            "schema": "views.v1",
            "size": [SIZE, SIZE],
            "files": len(sources),
            "duplicates": len(sources) - len(seen),
            "views": views,
        },
    )


def check_views(folder: Path):
    record = load(folder / "views.json")
    require(
        record["schema"] == "views.v1" and record["size"] == [SIZE, SIZE], "Wrong view contract"
    )
    views = record["views"]
    require(
        0 < len(views) <= LIMIT
        and (folder / "frames.raw").stat().st_size == len(views) * SIZE * SIZE,
        "Incomplete frame buffer",
    )
    previous = {}
    for view in views:
        key = view["source"]
        num, den = view["time_base"]
        require(num > 0 and den > 0 and type(view["pts"]) is int, "Invalid time base")
        stamp = Fraction(view["pts"] * num, den)
        ordinal, last = previous.get(key, (-1, stamp))
        require(view["ordinal"] == ordinal + 1 and stamp >= last, "Unordered timestamps")
        previous[key] = (view["ordinal"], stamp)
    require(len(previous) + record["duplicates"] == record["files"], "Unaccounted source")
