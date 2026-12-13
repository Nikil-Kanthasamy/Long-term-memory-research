import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.inventory_local_artifacts import inventory_roots, main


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

    def test_private_output_does_not_echo_local_paths_to_stdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "private-root"
            root.mkdir()
            secret_file = root / "predictions.jsonl"
            secret_file.write_text('{"answer":"private"}', encoding="utf-8")
            output = Path(directory) / "inventory.json"
            stdout = io.StringIO()
            with patch("sys.argv", [
                "inventory_local_artifacts", "--root", str(root),
                "--output", str(output),
            ]), patch("scripts.inventory_local_artifacts.write_private_text") as writer:
                with redirect_stdout(stdout):
                    main()
            rendered = stdout.getvalue()
            self.assertIn("Saved private artifact inventory", rendered)
            self.assertNotIn(str(secret_file), rendered)
            self.assertNotIn(str(root), rendered)
            self.assertIn(str(secret_file), writer.call_args.args[1])

    def test_inventory_refuses_to_overwrite_existing_report_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "scan"
            root.mkdir()
            output = Path(directory) / "inventory.json"
            output.write_text("preserve-me", encoding="utf-8")
            with patch("sys.argv", [
                "inventory_local_artifacts", "--root", str(root),
                "--output", str(output),
            ]), patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve-me")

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
