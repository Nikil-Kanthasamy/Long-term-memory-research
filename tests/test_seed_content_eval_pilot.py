import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import seed_content_eval_pilot


class ContentEvalPilotSeedTests(unittest.TestCase):
    def test_late_invalid_record_does_not_leave_partial_seeded_memories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "memories.json"
            database = root / "memory.sqlite3"
            source.write_text(json.dumps([
                {"content": "A valid synthetic pilot fact.", "importance": 0.5},
                {"content": "A later invalid synthetic fact.", "importance": 2.0},
            ]), encoding="utf-8")
            with patch.object(sys, "argv", [
                "seed_content_eval_pilot", "--memories", str(source)
            ]), patch.object(seed_content_eval_pilot, "db_path", return_value=str(database)):
                with self.assertRaisesRegex(ValueError, "importance"):
                    seed_content_eval_pilot.main()
            with sqlite3.connect(database) as db:
                count = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            self.assertEqual(count, 0)

    def test_database_path_cannot_alias_seed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "memories.json"
            source.write_text(json.dumps([
                {"content": "A synthetic pilot fact."}
            ]), encoding="utf-8")
            original = source.read_text(encoding="utf-8")
            with patch.object(sys, "argv", [
                "seed_content_eval_pilot", "--memories", str(source)
            ]), patch.object(seed_content_eval_pilot, "db_path", return_value=str(source)):
                with self.assertRaises(SystemExit):
                    seed_content_eval_pilot.main()
            self.assertEqual(source.read_text(encoding="utf-8"), original)

    def test_non_string_content_is_rejected_before_database_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "memories.json"
            database = root / "memory.sqlite3"
            source.write_text(json.dumps([{"content": None}]), encoding="utf-8")
            with patch.object(sys, "argv", [
                "seed_content_eval_pilot", "--memories", str(source)
            ]), patch.object(seed_content_eval_pilot, "db_path", return_value=str(database)):
                with self.assertRaisesRegex(ValueError, "non-empty string content"):
                    seed_content_eval_pilot.main()
            self.assertFalse(database.exists())


    def test_empty_user_is_rejected_before_database_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "memories.json"
            database = root / "memory.sqlite3"
            source.write_text(json.dumps([
                {"content": "A synthetic pilot fact."}
            ]), encoding="utf-8")
            with patch.object(sys, "argv", [
                "seed_content_eval_pilot", "--user", "   ",
                "--memories", str(source)
            ]), patch.object(seed_content_eval_pilot, "db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    seed_content_eval_pilot.main()
            self.assertFalse(database.exists())


if __name__ == "__main__":
    unittest.main()
