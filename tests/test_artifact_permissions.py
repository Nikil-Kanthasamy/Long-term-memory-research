import os
import stat
import tempfile
import unittest
from pathlib import Path

from scripts.compare_memoryagentbench_reports import write_json_atomic as write_comparison
from scripts.run_memoryagentbench_reader import (
    atomic_append_jsonl,
    atomic_write_text,
    write_experiment_manifest,
)
from scripts.score_memoryagentbench import write_json_atomic as write_score


@unittest.skipUnless(os.name == "posix", "POSIX mode bits are not portable")
class ArtifactPermissionTests(unittest.TestCase):
    def assert_private_file(self, path):
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_reader_control_files_are_private_and_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = root / "progress.json"
            atomic_write_text(control, '{"complete": true}\n')
            self.assert_private_file(control)

            predictions = root / "predictions.jsonl"
            atomic_append_jsonl(predictions, {"prediction": "private answer"})
            atomic_append_jsonl(predictions, {"prediction": "second answer"})
            self.assert_private_file(predictions)
            self.assertEqual(len(predictions.read_text(encoding="utf-8").splitlines()), 2)

            manifest = root / "manifest.json"
            write_experiment_manifest(manifest, {"schema_version": 1, "configuration": {}})
            self.assert_private_file(manifest)
            self.assertEqual(list(root.glob(".*.tmp")), [])

    def test_score_and_comparison_outputs_are_private(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score = root / "score.json"
            comparison = root / "comparison.json"
            write_score(score, {"aggregate": 1})
            write_comparison(comparison, {"comparison": {"ok": True}})
            self.assert_private_file(score)
            self.assert_private_file(comparison)
            self.assertEqual(list(root.glob(".*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
