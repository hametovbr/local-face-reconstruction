"""Audit a private scan without printing paths, IDs or face measurements."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(value):
    if not value:
        raise AssertionError("Inconsistent private scan")


def read(path):
    return json.loads(path.read_bytes())


def check(originals, out):
    summary = read(out / "summary.json")
    records = read(out / "inventory.json")["sources"]
    paths = {p.relative_to(originals).as_posix() for p in originals.rglob("*") if p.is_file()}
    require(len(records) == len(paths) == summary["files"])
    require(paths == {r["relative"] for r in records})
    expected = {}
    owners = {}
    by_role = {}
    for source in records:
        require(sha(originals / source["relative"]) == source["source"])
        role = source["role"]
        for key in ("source", "group"):
            require(owners.setdefault((key, source[key]), role) == role)
        last = None
        for v in source["views"]:
            require(v["reason"])
            if "pts" in v:
                require(last is None or v["pts"] >= last)
                last = v["pts"]
            if v["reason"] == "selected":
                require(v["id"] not in expected)
                expected[v["id"]] = (role, source["group"], source["source"])
    signatures = {}
    for role in ("fit", "development", "evaluation"):
        folder = out / role
        rows = read(folder / "views.json")["views"]
        require(len(rows) == summary["selected"][role])
        by_role[role] = set()
        if rows:
            require((folder / "contact.jpg").is_file())
        for row in rows:
            key = row["id"]
            require(expected.pop(key) == (role, row["group"], row["source"]))
            for ext in ("json", "png"):
                require(sha(folder / f"{key}.{ext}") == row[ext + "_sha256"])
            points = read(folder / f"{key}.json")
            require(len(points) == 468 and all(len(p) == 2 for p in points))
            by_role[role].add(row["png_sha256"])
            signatures[key] = (role, row["png_sha256"], row["json_sha256"])
    require(not expected)
    for a, b in combinations(by_role.values(), 2):
        require(a.isdisjoint(b))
    return summary["split_sha256"], signatures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("scans", nargs="+", type=Path)
    args = parser.parse_args()
    checks = [check(args.input, out) for out in args.scans]
    require(all(item == checks[0] for item in checks))
    print("Verified", len(checks), "scan(s),", len(checks[0][1]), "selected views per scan")
