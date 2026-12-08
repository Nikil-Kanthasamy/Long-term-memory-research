import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from src.ltm.secure_io import write_private_json, write_private_text


class PrivateOutputTests(unittest.TestCase):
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
