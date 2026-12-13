import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ltm.cli import main


class CliPathSafetyTests(unittest.TestCase):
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
