import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.inventory_local_artifacts import inventory_roots


class LocalArtifactInventoryTests(unittest.TestCase):
    def test_inventory_classifies_files_without_reading_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            root.mkdir()
            (root / "prepared.jsonl").write_text(
                '{"private":"do not expose"}', encoding="utf-8"
            )
            (root / "predictions.jsonl").write_text(
                '{"prediction":"secret answer"}', encoding="utf-8"
            )
            checkpoint = root / "run.extraction"
            checkpoint.mkdir()
            (checkpoint / "progress.json").write_text(
                '{"private":"checkpoint"}', encoding="utf-8"
            )
            report = inventory_roots([root])
            self.assertEqual(report["file_count"], 3)
            categories = {item["category"] for item in report["artifacts"]}
            self.assertEqual(
                categories,
                {"benchmark-input-or-export", "benchmark-predictions",
                 "benchmark-checkpoint"},
            )
            rendered = json.dumps(report)
            self.assertNotIn("do not expose", rendered)
            self.assertNotIn("secret answer", rendered)
            self.assertNotIn("private", rendered)

    def test_inventory_classifies_backups_reports_and_generated_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = [
                "memory-backup.sqlite3",
                "evaluation-report.json",
                "content-draft.md",
                "run.manifest.json",
                "live-memory.sqlite3",
            ]
            for name in names:
                (root / name).write_text("private", encoding="utf-8")
            report = inventory_roots([root])
            by_name = {Path(item["path"]).name: item["category"]
                       for item in report["artifacts"]}
            self.assertEqual(by_name["memory-backup.sqlite3"], "database-backup")
            self.assertEqual(by_name["evaluation-report.json"], "evaluation-report")
            self.assertEqual(by_name["content-draft.md"], "generated-content")
            self.assertEqual(by_name["run.manifest.json"], "manifest-or-score-sidecar")
            self.assertEqual(by_name["live-memory.sqlite3"], "live-or-checkpoint-database")

    def test_inventory_does_not_traverse_symlinked_directories(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "scan"
            outside = Path(directory) / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "predictions.jsonl").write_text("private", encoding="utf-8")
            link = root / "linked-directory"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest("symlink creation not permitted")
            report = inventory_roots([root])
            self.assertEqual(report["file_count"], 0)

    def test_inventory_does_not_follow_symlinked_files(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.txt"
            target.write_text("private target", encoding="utf-8")
            link = root / "linked-predictions.jsonl"
            try:
                link.symlink_to(target)
            except OSError:
                self.skipTest("symlink creation not permitted")
            report = inventory_roots([root])
            linked = next(item for item in report["artifacts"]
                          if item["path"] == str(link))
            self.assertTrue(linked["is_symlink"])
            self.assertEqual(linked["size_bytes"], len(os.readlink(link).encode()))


if __name__ == "__main__":
    unittest.main()
