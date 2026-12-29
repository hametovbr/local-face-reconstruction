"""Session and selection tests using only synthetic observation records."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from local_face_reconstruction.application.intake import partition, scan
from local_face_reconstruction.contracts.records import WorkflowError


def observation(key, yaw=0, score=0.7):
    return {
        "id": key,
        "fingerprint": hashlib.sha256(key.encode()).hexdigest(),
        "score": score,
        "yaw": yaw,
    }


def source(key, yaw=0, when=None):
    return {"source": key, "views": [observation(key, yaw)], "captured": when}


class IntakeTests(unittest.TestCase):
    def test_links_are_transitive_across_media(self):
        a = source("a", 0, "2023-02-01T10:00:00")
        b = source("b", 20, "2023-02-01T10:20:00")
        c = source("c")
        c["views"][0]["fingerprint"] = b["views"][0]["fingerprint"]
        c["views"].append(observation("c-second", -15))
        records = [a, b, c, source("d"), source("e"), source("f")]
        links = partition(records)
        self.assertEqual(len({r["group"] for r in records[:3]}), 1)
        self.assertEqual(len({r["role"] for r in records[:3]}), 1)
        self.assertEqual({link[2] for link in links}, {"time", "similar"})
        self.assertEqual(a["role"], "fit")

    def test_pose_coverage_survives_split(self):
        records = [
            source("left", -50),
            source("right", 45),
            source("front"),
            source("extra"),
            source("other"),
        ]
        partition(records)
        self.assertEqual([r["role"] for r in records[:2]], ["fit", "fit"])
        self.assertEqual({r["role"] for r in records}, {"fit", "development", "evaluation"})

    def test_quality_ranking_and_exclusions(self):
        item = source("clip")
        item["views"].extend(
            [
                observation("sharper", 0, 0.95),
                observation("other", 28),
                {**observation("ambiguous"), "reason": "ambiguous_faces"},
            ]
        )
        partition([item])
        self.assertEqual(
            [v["reason"] for v in item["views"]],
            ["session_cap", "selected", "selected", "ambiguous_faces"],
        )
        self.assertEqual(item["role"], "fit")

    def test_empty_and_repeated_media(self):
        one = source("a")
        one["views"][0]["reason"] = "no_face"
        records = [one, {"source": "a", "views": [], "reason": "duplicate_file"}]
        partition(records)
        self.assertEqual([r["role"] for r in records], ["excluded", "excluded"])

    def test_output_must_be_private_and_fresh(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            originals = base / "originals"
            originals.mkdir()
            (base / ".git").mkdir()
            for dest in (base / "out", originals / "out", originals):
                with self.assertRaises(WorkflowError):
                    scan(base / "store", originals, dest)
