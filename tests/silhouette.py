"""Test double for two centered orthographic silhouettes. Receives no reference."""

import math
import statistics
import sys
from pathlib import Path

from local_face_reconstruction.contracts.records import load, require, write


def measure(views):
    data = load(views / "views.json")
    w, h = data["size"]
    fronts = []
    profiles = []
    with (views / "frames.raw").open("rb") as stream:
        for record in data["views"]:
            frame = stream.read(w * h)
            require(len(frame) == w * h, "Truncated input")
            widths = [
                sum(pixel > 100 for pixel in frame[i : i + w]) for i in range(0, len(frame), w)
            ]
            if record["kind"] == "still":
                fronts.append((max(widths), sum(width > 0 for width in widths)))
            else:
                profiles.append(max(widths))
    require(len(fronts) == 1 and len(profiles) >= 3, "Need a still and a side clip")
    width, height = fronts[0]
    depth = statistics.median(profiles)
    require(min(width, height, depth) > 0, "Empty foreground")
    return width / height, depth / height


def ellipsoid(rx, rz, segments=32, stacks=16):
    vertices = [[0, -1, 0]]
    faces = []
    for row in range(1, stacks):
        latitude = math.pi * (row / stacks - 0.5)
        r = math.cos(latitude)
        for col in range(segments):
            theta = math.tau * col / segments
            vertices.append(
                [rx * r * math.cos(theta), math.sin(latitude), rz * r * math.sin(theta)]
            )
    top = len(vertices)
    vertices.append([0, 1, 0])
    for row in range(stacks - 1):
        for col in range(segments):
            i = 1 + row * segments + col
            j = 1 + row * segments + (col + 1) % segments
            if row == 0:
                faces.append([0, i, j])
            if row == stacks - 2:
                faces.append([i, top, j])
            else:
                faces.append([i, i + segments, j + segments, j])
    return {"schema": "surface.v1", "frame": "head", "vertices": vertices, "faces": faces}


if __name__ == "__main__":
    write(Path(sys.argv[2]) / "mesh.json", ellipsoid(*measure(Path(sys.argv[1]))))
