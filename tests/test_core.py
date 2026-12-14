"""Offline contract and recovery tests. No media or external applications required."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from local_face_reconstruction.adapters.artifacts import StageStore, lock, separate
from local_face_reconstruction.adapters.media import inventory
from local_face_reconstruction.application.fit import check_scene
from local_face_reconstruction.contracts.records import WorkflowError, digest, load
from local_face_reconstruction.geometry.mesh import dimensions


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = StageStore(self.root, "test-run", digest("build"), digest("runtime"))

    def stage(self, produce, resume=False, settings=None, validate=None):
        store = replace(self.store, resume=resume)
        return store.run(
            "measure",
            {"source": digest("input")},
            settings or {},
            {"raw.bin": "signal.v1"},
            produce,
            validate or (lambda directory: None),
        )

    @staticmethod
    def producer(directory):
        (directory / "raw.bin").write_bytes(b"sample")

    def test_invalid_declarations_never_start_a_worker(self):
        worker = Mock()
        for bad in (
            {"output.json": "invalid-label.v1"},
            {"../x.bin": "data.v1"},
            {"receipt.json": "data.v1"},
        ):
            with self.assertRaisesRegex(WorkflowError, "declaration"):
                self.store.run("audit", {"input": digest(42)}, {}, bad, worker, Mock())
        worker.assert_not_called()

    def test_interruption_never_commits_partial_result(self):
        def fail(directory):
            self.producer(directory)
            raise InterruptedError()

        with self.assertRaises(InterruptedError):
            self.stage(fail)
        self.assertFalse((self.root / "measure").exists())
        folder = self.stage(self.producer, resume=True)
        self.assertTrue((folder / "receipt.json").is_file())

    def test_output_contract_requires_exact_set(self):
        def extra(directory):
            self.producer(directory)
            (directory / "extra").touch()

        for produce in (lambda p: None, extra):
            with self.assertRaises(WorkflowError):
                self.stage(produce)
            self.assertFalse((self.root / "measure").exists())

    def test_resume_rechecks_bytes_and_semantics(self):
        folder = self.stage(self.producer)
        receipt = load(folder / "receipt.json")
        self.assertEqual(digest(receipt["request"]), receipt["request_sha256"])
        skip = Mock()
        validate = Mock()
        self.assertEqual(folder, self.stage(skip, resume=True, validate=validate))
        validate.assert_called_once_with(folder)
        (folder / "raw.bin").write_bytes(b"tamper")
        with self.assertRaisesRegex(WorkflowError, "receipt"):
            self.stage(skip, resume=True)
        skip.assert_not_called()

    def test_resume_rejects_changes_to_run_or_settings(self):
        self.stage(self.producer)
        with self.assertRaisesRegex(WorkflowError, "receipt"):
            self.stage(self.producer, resume=True, settings={"seed": 2})
        self.store = replace(self.store, run_id="different")
        with self.assertRaisesRegex(WorkflowError, "receipt"):
            self.stage(self.producer, resume=True)

    def test_two_writers_and_overlapping_storage_are_rejected(self):
        with lock(self.root), self.assertRaisesRegex(WorkflowError, "writer"), lock(self.root):
            self.fail("Concurrent writer admitted")
        with lock(self.root), self.assertRaisesRegex(WorkflowError, "disjoint"):
            separate(self.root, self.root / "child")

    def test_inventory_hashes_nested_duplicates(self):
        (self.root / "nested").mkdir()
        (self.root / "a.png").write_bytes(b"image")
        (self.root / "nested/b.png").write_bytes(b"image")
        records = inventory(self.root)
        self.assertEqual(2, len(records))
        self.assertEqual(records[0].sha256, records[1].sha256)

    def test_json_duplicate_keys_and_invalid_numbers_rejected(self):
        path = self.root / "invalid.json"
        for raw in ('{"x":0,"x":1}', '{"x":NaN}', '{"x":Infinity}'):
            path.write_text(raw, encoding="ascii")
            with self.assertRaises(WorkflowError):
                load(path)

    def test_blender_signatures(self):
        path = self.root / "head.blend"
        for prefix in (b"BLENDER", b"\x28\xb5\x2f\xfd"):
            path.write_bytes(prefix)
            check_scene(self.root)
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(WorkflowError, "header"):
            check_scene(self.root)


class GeometryTests(unittest.TestCase):
    def test_bad_indices_frames_and_numbers_fail_before_blender(self):
        mesh = {
            "schema": "surface.v1",
            "frame": "head",
            "faces": [[0, 1, 2]],
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 2, 3]],
        }
        self.assertEqual(dimensions(mesh), [1, 2, 3])
        for bad in (
            {"frame": "camera"},
            {"faces": [[0, 1, 3]]},
            {"faces": [[1, 1, 2]]},
            {"vertices": [[1, 2, float("nan")]]},
        ):
            with self.assertRaises(WorkflowError):
                dimensions(mesh | bad)
