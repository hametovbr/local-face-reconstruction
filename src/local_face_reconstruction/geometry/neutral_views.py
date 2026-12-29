"""Pick distinct, near-neutral fit views without using development measurements."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def choose(records, limit=7):
    # Prefer broad pose coverage, then reliable unoccluded close-ups.
    pool = [r for r in records if r["usable"]]
    selected = []
    for target in (-30, 30, 0):
        if not pool:
            break
        best = max(pool, key=lambda r, t=target: r["quality"] - abs(r["yaw"] - t) / 20)
        selected.append(best)
        pool = [r for r in pool if r["group"] != best["group"]]
    while pool and len(selected) < limit:
        best = max(pool, key=lambda r: r["quality"])
        selected.append(best)
        pool = [r for r in pool if r["group"] != best["group"]]
    return sorted(r["index"] for r in selected)


def metadata(fit, maps):
    path = Path(fit["paths"][0])
    rows = json.loads(path.with_name("views.json").read_bytes())["views"]
    if len(rows) != len(fit["weight"]):
        raise ValueError("Invalid fit manifest")
    records = []
    for i, r in enumerate(rows):
        p = Path(fit["paths"][i])
        raw = p.with_suffix(".json").read_bytes()
        if (
            p.stem != r["id"]
            or p.parent.name != "fit"
            or hashlib.sha256(raw).hexdigest() != r["json_sha256"]
        ):
            raise ValueError("Input landmarks changed")
        xy = np.array(json.loads(raw))

        def length(a, b, xy=xy):
            return np.linalg.norm(xy[a] - xy[b])

        gap = length(13, 14) / max(length(61, 291), 1)
        eyes = length(33, 263)
        roll = abs(np.degrees(np.arctan2(*(xy[263] - xy[33])[::-1])))
        with np.load(maps / f"{i}.npz") as m:
            if str(m["source"]) != p.stem:
                raise ValueError("Mismatched crop")
            eyewear = np.mean(m["labels"] == 3) > 0.005
        good = (
            gap < 0.045
            and roll < 15
            and abs(r["pitch"]) < 14
            and abs(r["yaw"]) < 46
            and eyes >= 100
            and r["expression"] < 0.31
            and r["score"] > 0.52
        )
        quality = r["score"] + min(eyes / 400, 0.7) - r["expression"] - 0.8 * eyewear - 0.5 * gap
        records.append(
            {
                "index": i,
                "group": r["group"],
                "usable": bool(good),
                "yaw": r["yaw"],
                "quality": float(quality),
                "occluded": bool(eyewear),
                "gap": float(gap),
            }
        )
    return records


def select(base):
    with np.load(base / "shared/fit.npz") as fit:
        rows = metadata(fit, base / "detail")
        clear = [r for r in rows if not r["occluded"]]
        ids = choose(clear)
        if len(ids) < 5 or np.ptp([rows[i]["yaw"] for i in ids]) < 30:
            ids = choose(rows)
        if len(ids) < 5 or np.ptp([rows[i]["yaw"] for i in ids]) < 30:
            return {"fit": [], "development": []}
        n = len(rows)
        dev = list(range(n, min(n + 2, len(fit["paths"]))))
        return {"fit": ids, "development": dev, "usable": sum(r["usable"] for r in rows)}


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1]))))
