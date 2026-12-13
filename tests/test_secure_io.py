import importlib.util
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from src.ltm.secure_io import (
    validate_distinct_output_paths, write_private_json, write_private_text,
    write_private_torch_checkpoint,
)


class PrivateOutputTests(unittest.TestCase):
    def test_output_path_validator_rejects_input_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text("source", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "aliases input"):
                validate_distinct_output_paths(
                    {"dataset": source}, {"report": source}
                )

    def test_output_path_validator_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing.json"
            output.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "overwrite=True"):
                validate_distinct_output_paths({}, {"report": output})
            validate_distinct_output_paths(
                {}, {"report": output}, overwrite=True
            )
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_output_path_validator_rejects_output_output_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "report.json"
            second = Path(directory) / "." / "report.json"
            with self.assertRaisesRegex(ValueError, "refer to the same file"):
                validate_distinct_output_paths(
                    {}, {"first report": first, "second report": second}
                )

    def test_writes_utf8_atomically_and_restricts_posix_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "private.txt"
            self.assertEqual(write_private_text(path, "private π data\n"), str(path))
            self.assertEqual(path.read_text(encoding="utf-8"), "private π data\n")
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    def test_private_json_writer_is_atomic_and_restricts_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "private-report.json"
            payload = {"question": "private question", "answer": "private answer"}
            self.assertEqual(write_private_json(path, payload), str(path))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), payload)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
    def test_private_torch_checkpoint_writer_is_atomic_and_restricts_permissions(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "checkpoint.pt"
            payload = {"step": 3, "state_dict": {"weight": torch.ones(2)}}
            self.assertEqual(write_private_torch_checkpoint(payload, path), str(path))
            restored = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(restored["step"], 3)
            self.assertTrue(torch.equal(restored["state_dict"]["weight"], torch.ones(2)))
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    def test_replacement_does_not_follow_existing_symlink(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.txt"
            target.write_text("keep this target", encoding="utf-8")
            destination = root / "output.txt"
            try:
                destination.symlink_to(target)
            except OSError:
                self.skipTest("symlink creation not permitted")
            write_private_text(destination, "new private output")
            self.assertFalse(destination.is_symlink())
            self.assertEqual(destination.read_text(encoding="utf-8"), "new private output")
            self.assertEqual(target.read_text(encoding="utf-8"), "keep this target")


if __name__ == "__main__":
    unittest.main()
