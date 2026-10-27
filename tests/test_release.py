"""Detect missing or changed scientific inputs without modifying them."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_inputs import verify_inputs


class ReleaseTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        expected = b"recorded input\n"
        output = root / "simulation/tasks/example/start.pdb"
        output.parent.mkdir(parents=True)
        output.write_bytes(expected)
        manifest = {"schema": "oct4-med1-direct-inputs-v2", "files": [
            {"path": str(output.relative_to(root)), "bytes": len(expected),
             "sha256": hashlib.sha256(expected).hexdigest()}]}
        (root / "simulation/input_manifest.json").write_text(json.dumps(manifest))
        return root, root / manifest["files"][0]["path"]

    def test_verification_is_idempotent_and_preserves_different_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = self.fixture(directory)
            self.assertEqual(verify_inputs(root), {"verified": 1})
            self.assertEqual(output.read_bytes(), b"recorded input\n")
            self.assertEqual(verify_inputs(root), {"verified": 1})
            output.write_bytes(b"another simulation input")
            with self.assertRaises(RuntimeError):
                verify_inputs(root)
            self.assertEqual(output.read_bytes(), b"another simulation input")

    def test_missing_input_is_reported_without_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = self.fixture(directory)
            output.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing input file"):
                verify_inputs(root)
            self.assertFalse(output.exists())
            self.assertEqual(list(output.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
