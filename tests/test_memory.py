import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ltm.memory import remember
from src.ltm.store import MemoryStore


class RememberFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(str(Path(self.tmp.name) / "memory.sqlite3"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_extraction_failure_is_logged_and_propagated_after_turn_is_saved(self):
        with patch("src.ltm.memory.extract_memories", side_effect=RuntimeError("model unavailable")):
            with self.assertLogs("src.ltm.memory", level=logging.ERROR) as captured:
                with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                    remember(self.store, "alice", "I am working on a project.")
        turns = self.store.search_turns("alice", "project", limit=5)
        self.assertEqual(len(turns), 1)
        self.assertIn("raw turn retained", captured.output[0])

    def test_successful_extraction_keeps_return_contract(self):
        with patch("src.ltm.memory.extract_memories", return_value=[
            {"content": "Prefers concise answers", "category": "preference"}
        ]), patch("src.ltm.memory.embed", return_value=None):
            turn_id, saved = remember(self.store, "alice", "Please remember my preference.")
        self.assertGreater(turn_id, 0)
        self.assertEqual(saved, 1)
        self.assertEqual(len(self.store.active_memories("alice")), 1)


if __name__ == "__main__":
    unittest.main()
