"""Lightweight tests for the installed refinement and visual review entry points."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from local_face_reconstruction.application.refine import MODELS, compare, refine
from local_face_reconstruction.contracts.records import WorkflowError


class RefineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.store = root / "store"
        self.base = root / "base"
        self.out = root / "output"
        self.base.mkdir()
        self.store.mkdir()
        (self.store / "ready.json").write_text('{"python":"python"}')
        (self.base / "result.json").write_text('{"status":"review_required"}')
        self.selection = {"fit": [0, 1, 2, 3, 4], "development": [5]}

        def worker(args, **kwargs):
            self.assertIn("-I", args)
            if "proportions.py" in str(args[2]):
                (self.out / "shape.json").write_text('{"area_checks":[0.85,0.72]}')
            return SimpleNamespace(stdout=json.dumps(self.selection))

        def scene(*args):
            (self.out / "audit.json").write_text('{"nonadjacent_intersections":0}')
            (self.out / "portrait.blend").touch()

        mod = "local_face_reconstruction.application.refine."
        self.enterContext(patch(mod + "verify", return_value={"template": root / "template"}))
        self.enterContext(
            patch(mod + "read_tools", return_value=SimpleNamespace(blender="blender"))
        )
        self.worker = self.enterContext(patch(mod + "execute", side_effect=worker))
        self.scene = self.enterContext(patch(mod + "blender", side_effect=scene))

    def test_runs_all_models_in_order(self):
        result = refine(self.store, self.base, self.out)
        self.assertEqual("review_required", result["status"])
        calls = [c.args[0] for c in self.worker.call_args_list]
        self.assertEqual(tuple(a[6] for a in calls if a[2].name == "specialists.py"), MODELS)
        self.assertEqual(
            [a[2].name for a in calls[-3:]], ["fusion.py", "anatomy.py", "proportions.py"]
        )
        self.assertTrue((self.out / "result.json").exists())
        self.scene.assert_called_once()

    def test_guard_output(self):
        for out in (self.base, self.base / "out", self.store / "out"):
            with self.assertRaises(WorkflowError):
                refine(self.store, self.base, out)
        self.worker.assert_not_called()

    def test_coverage(self):
        self.selection["fit"] = []
        with self.assertRaises(WorkflowError) as error:
            refine(self.store, self.base, self.out)
        self.assertEqual("coverage", error.exception.category)
        self.assertFalse(self.out.exists())

    def test_partial_measurements_block(self):
        with self.assertRaises(WorkflowError):
            refine(self.store, self.base, self.out, self.base / "missing")
        self.scene.assert_not_called()
        self.assertFalse((self.out / "result.json").exists())

    def test_bad_geometry_blocks_export(self):
        self.scene.side_effect = lambda *args: (self.out / "audit.json").write_text(
            '{"nonadjacent_intersections":2}'
        )
        with self.assertRaises(WorkflowError) as error:
            refine(self.store, self.base, self.out)
        self.assertEqual("quality", error.exception.category)
        self.assertFalse((self.out / "result.json").exists())

    def test_compare_input_type(self):
        with self.assertRaises(WorkflowError):
            compare(
                self.store,
                self.base / "result.json",
                self.base / "a.blend",
                self.base / "b.blend",
                self.out,
            )
        self.scene.assert_not_called()
