import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.ltm.cli import main


class CliPathSafetyTests(unittest.TestCase):
    def test_evaluate_with_private_output_does_not_print_case_details(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"
            dataset.write_text("[]", encoding="utf-8")
            output = Path(directory) / "private-report.json"
            report = {
                "mode": "hybrid", "k": 5, "cases": 1,
                "metrics": {"recall_at_k": 1.0},
                "results": [{"query": "PRIVATE_QUERY_TEXT", "retrieved_ids": [987654]}],
            }
            stdout = io.StringIO()
            with patch("sys.argv", [
                "ltm", "evaluate", "--user", "alice",
                "--dataset", str(dataset), "--output", str(output),
            ]), patch("src.ltm.cli.load_env_file"), \
                 patch("src.ltm.cli.MemoryStore"), \
                 patch("src.ltm.cli.load_cases", return_value=[]), \
                 patch("src.ltm.cli.evaluate_cases", return_value=report), \
                 patch("src.ltm.cli.write_private_text") as writer, \
                 patch("src.ltm.cli.embed", create=True):
                with redirect_stdout(stdout):
                    main()
            rendered = stdout.getvalue()
            self.assertIn("Saved evaluation report", rendered)
            self.assertNotIn("PRIVATE_QUERY_TEXT", rendered)
            self.assertNotIn("987654", rendered)
            self.assertEqual(json.loads(writer.call_args.args[1]), report)

    def test_content_revise_does_not_initialize_memory_database(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "draft.md"
            source.write_text("Original draft", encoding="utf-8")
            database = Path(directory) / "not-created.sqlite3"
            with patch("sys.argv", [
                "ltm", "content", "revise", "--input", str(source),
                "--instructions", "polish", "--output", str(Path(directory) / "out.md"),
            ]), patch("src.ltm.cli.load_env_file"), \
                 patch("src.ltm.cli.db_path", return_value=str(database)), \
                 patch("src.ltm.cli.MemoryStore") as store_class, \
                 patch("src.ltm.content.revise_content", return_value="Revised"), \
                 patch("src.ltm.content.write_content", return_value=str(Path(directory) / "out.md")):
                main()
            store_class.assert_not_called()
            self.assertFalse(database.exists())

    def test_content_revise_rejects_symlink_input_before_provider_call(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "private-draft.md"
            target.write_text("Private draft", encoding="utf-8")
            source = Path(directory) / "draft-link.md"
            try:
                source.symlink_to(target)
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"symlinks are unavailable: {exc}")
            with patch("sys.argv", [
                "ltm", "content", "revise", "--input", str(source),
                "--instructions", "polish",
            ]), patch("src.ltm.cli.load_env_file"), \
                 patch("src.ltm.content.revise_content") as revise:
                with self.assertRaises(OSError):
                    main()
            revise.assert_not_called()

    def test_content_rate_does_not_initialize_memory_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "not-created.sqlite3"
            output = Path(directory) / "ratings-summary.json"
            report = {
                "ratings_rows": 2, "reviewer_count": 2, "missing_rating_cells": 0,
                "adjudications": {"records": 0},
            }
            with patch("sys.argv", [
                "ltm", "content", "rate", "--ratings", str(Path(directory) / "ratings.csv"),
                "--manifest", str(Path(directory) / "manifest.json"),
                "--output", str(output),
            ]), patch("src.ltm.cli.load_env_file"), \
                 patch("src.ltm.cli.db_path", return_value=str(database)), \
                 patch("src.ltm.cli.MemoryStore") as store_class, \
                 patch("src.ltm.content_eval.validate_content_ratings", return_value=report):
                main()
            store_class.assert_not_called()
            self.assertFalse(database.exists())

    def test_evaluate_rejects_output_aliasing_dataset_before_store_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"
            dataset.write_text("[]", encoding="utf-8")
            database = Path(directory) / "not-created.sqlite3"
            with patch("sys.argv", [
                "ltm", "evaluate", "--user", "alice",
                "--dataset", str(dataset), "--output", str(dataset),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(dataset.read_text(encoding="utf-8"), "[]")
            self.assertFalse(database.exists())

    def test_evaluate_refuses_existing_report_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"
            output = Path(directory) / "report.json"
            database = Path(directory) / "not-created.sqlite3"
            dataset.write_text("[]", encoding="utf-8")
            output.write_text("preserve-me", encoding="utf-8")
            with patch("sys.argv", [
                "ltm", "evaluate", "--user", "alice",
                "--dataset", str(dataset), "--output", str(output),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve-me")
            self.assertFalse(database.exists())

    def test_longmemeval_rejects_prediction_output_aliasing_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.json"
            dataset.write_text("{}", encoding="utf-8")
            database = Path(directory) / "not-created.sqlite3"
            with patch("sys.argv", [
                "ltm", "longmemeval", "--dataset", str(dataset),
                "--predictions", str(dataset),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(dataset.read_text(encoding="utf-8"), "{}")
            self.assertFalse(database.exists())

    def test_evaluate_rejects_hard_link_alias_to_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"
            alias = Path(directory) / "cases-alias.json"
            dataset.write_text("[]", encoding="utf-8")
            try:
                alias.hardlink_to(dataset)
            except OSError as exc:
                self.skipTest(f"hard links are unavailable: {exc}")
            database = Path(directory) / "not-created.sqlite3"
            with patch("sys.argv", [
                "ltm", "evaluate", "--user", "alice",
                "--dataset", str(dataset), "--output", str(alias),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(dataset.read_text(encoding="utf-8"), "[]")
            self.assertFalse(database.exists())

    def test_content_evaluation_rejects_dataset_inside_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "results"
            output_dir.mkdir()
            dataset = output_dir / "manifest.jsonl"
            dataset.write_text("[]\n", encoding="utf-8")
            database = Path(directory) / "not-created.sqlite3"
            with patch("sys.argv", [
                "ltm", "content", "evaluate", "--user", "alice",
                "--dataset", str(dataset), "--output-dir", str(output_dir),
                "--overwrite",
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(dataset.read_text(encoding="utf-8"), "[]\n")
            self.assertFalse(database.exists())

    def test_content_rating_rejects_output_aliasing_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            ratings = Path(directory) / "ratings.csv"
            ratings.write_text("case_id,rating\n", encoding="utf-8")
            manifest = Path(directory) / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            database = Path(directory) / "not-created.sqlite3"
            with patch("sys.argv", [
                "ltm", "content", "rate",
                "--ratings", str(ratings), "--manifest", str(manifest),
                "--output", str(ratings),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(ratings.read_text(encoding="utf-8"), "case_id,rating\n")
            self.assertFalse(database.exists())

    def test_backup_refuses_missing_database_without_creating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "missing.sqlite3"
            backup = Path(directory) / "backup.sqlite3"
            with patch("sys.argv", [
                "ltm", "backup", "--output", str(backup),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(FileNotFoundError):
                    main()
            self.assertFalse(database.exists())
            self.assertFalse(backup.exists())


if __name__ == "__main__":
    unittest.main()
