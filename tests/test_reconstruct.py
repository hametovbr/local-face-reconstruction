"""Contract checks for the installed reconstruction entry point."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from local_face_reconstruction.application.reconstruct import reconstruct
from local_face_reconstruction.contracts.records import WorkflowError


class ReconstructionTests(unittest.TestCase):
    def test_output_must_be_new(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            with self.assertRaises(WorkflowError):
                reconstruct(root / "store", root / "scan", out)

    def test_no_nested_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(WorkflowError):
                reconstruct(root / "store", root / "scan", root / "scan" / "out")

    def test_coverage_before_worker(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mod = "local_face_reconstruction.application.reconstruct"
            with (
                patch(mod + ".verify"),
                patch(mod + ".read_tools"),
                patch(mod + ".load", side_effect=[{"generation": "test"}, {"views": []}]),
                patch(mod + ".execute") as worker,
            ):
                with self.assertRaises(WorkflowError) as error:
                    reconstruct(root / "store", root / "scan", root / "out")
                self.assertEqual(error.exception.category, "coverage")
                worker.assert_not_called()
