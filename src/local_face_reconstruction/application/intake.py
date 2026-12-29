"""Group capture sessions before selecting views. Keep evaluation pixels separate."""

import json
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from local_face_reconstruction.adapters.artifacts import separate
from local_face_reconstruction.adapters.runtime import execute, read_tools
from local_face_reconstruction.application.setup import verify
from local_face_reconstruction.contracts.records import digest, file_hash, load, require, write

WORKER = Path(__file__).resolve().parents[1] / "adapters" / "observe.py"


def partition(records):
    parents = {r["source"]: r["source"] for r in records}

    def group(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    links = []

    def link(a, b, method):
        left, right = sorted([group(a), group(b)])
        if left != right:
            parents[right] = left
            links.append([a, b, method])

    dates = sorted(
        (datetime.fromisoformat(r["captured"]), r["source"]) for r in records if r.get("captured")
    )
    for (a, i), (b, j) in pairwise(dates):
        if (b - a).total_seconds() <= 1800:
            link(i, j, "time")
    hashes = []
    for r in records:
        for v in r["views"]:
            h = int(v["fingerprint"], 16)
            if 12 < h.bit_count() < 244:
                for old, key in hashes:
                    if key != r["source"] and (h ^ old).bit_count() <= 12:
                        link(key, r["source"], "similar")
                hashes.append((h, r["source"]))
    pool = defaultdict(list)
    for r in records:
        r["group"] = group(r["source"])
        for v in r["views"]:
            if "reason" not in v:
                v["angle"] = round(v["yaw"] / 15)
                pool[r["group"]].append(v)
    # Rank inside each session before testing coverage of each proposed split.
    for views in pool.values():
        angles = set()
        taken = []
        for v in sorted(views, key=lambda x: (-x["score"], x["id"])):
            fingerprint = int(v["fingerprint"], 16)
            if any((fingerprint ^ h).bit_count() <= 12 for h in taken):
                v["reason"] = "similar_view"
            elif v["angle"] in angles or len(taken) >= 5:
                v["reason"] = "session_cap"
            else:
                angles.add(v["angle"])
                taken.append(fingerprint)
                v["reason"] = "selected"

    # Reserve groups only if the fitting set keeps every observed coarse pose.
    roles = dict.fromkeys((group(k) for k in parents), "excluded")
    remaining = set(pool)

    def bins(g):
        return {max(-1, min(1, v["angle"])) for v in pool[g] if v["reason"] == "selected"}

    coverage = set().union(*(bins(g) for g in remaining))
    for role in ("evaluation", "development"):
        options = [
            g
            for g in remaining
            if len(remaining) >= 3 and set().union(*(bins(i) for i in remaining - {g})) == coverage
        ]
        if options:
            best = max(options, key=lambda g: (len(bins(g)), max(v["score"] for v in pool[g]), g))
            remaining.remove(best)
            roles[best] = role
    for g in remaining:
        roles[g] = "fit"
    for r in records:
        r["role"] = roles[r["group"]]
    return links


def export(records, scratch, out):
    links = partition(records)
    write(out / "inventory.json", {"schema": "inventory.v1", "sources": records, "links": links})
    counts = {}
    for role in ("fit", "development", "evaluation"):
        folder = out / role
        folder.mkdir()
        selected = []
        for r in records:
            if r["role"] != role:
                continue
            for view in r["views"]:
                if view["reason"] != "selected":
                    continue
                entry = {**view, "group": r["group"], "source": r["source"]}
                for ext in (".png", ".json"):
                    target = folder / (view["id"] + ext)
                    (scratch / target.name).rename(target)
                    entry[ext[1:] + "_sha256"] = file_hash(target)
                selected.append(entry)
        write(folder / "views.json", {"schema": "selection.v1", "role": role, "views": selected})
        counts[role] = len(selected)
    views = [v for r in records for v in r["views"]]
    summary = {
        "schema": "scan.v1",
        "files": len(records),
        "views": len(views),
        "dated_sources": sum("captured" in r for r in records),
        "grouping": "provisional",
        "video_frames": sum("pts" in v for v in views),
        "sources": dict(Counter(r.get("reason", r.get("kind")) for r in records)),
        "reasons": dict(Counter(v["reason"] for v in views)),
        "groups": len({r["group"] for r in records}),
        "selected": counts,
        "fit_yaw_bins": sorted(
            {
                v["angle"] * 15
                for r in records
                if r["role"] == "fit"
                for v in r["views"]
                if v["reason"] == "selected"
            }
        ),
        "split_sha256": digest(sorted((r["source"], r["role"]) for r in records)),
        "status": "review_required" if counts["fit"] else "insufficient_coverage",
    }
    write(out / "summary.json", summary)
    return summary


def scan(store, source, out):
    store, source, out = (p.resolve() for p in (store, source, out))
    separate(store, source, out)
    require(
        source.is_dir() and not out.exists(),
        "Expected originals and a new output directory",
        "isolation",
    )
    require(
        not any((p / ".git").exists() for p in out.parents), "Keep output outside Git", "isolation"
    )
    verify(store)
    tools = read_tools(store)
    interpreter = load(store / "ready.json")["python"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "result"
        stage.mkdir()
        execute(
            [
                interpreter,
                "-I",
                WORKER,
                source,
                scratch,
                store / "assets/face_landmarker.task",
                tools.ffmpeg,
            ],
            cwd=scratch,
            timeout=3600,
        )
        records = json.loads((scratch / "observations.json").read_bytes())
        require(records, "Empty input", "coverage")
        summary = export(records, scratch, stage)
        execute([interpreter, "-I", WORKER, "sheet", stage], cwd=scratch, timeout=180)
        stage.rename(out)
    return summary
