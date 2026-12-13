import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.ltm.cli import main
from src.ltm.store import MemoryStore


class ForgetUserCliTests(unittest.TestCase):
    def test_forget_user_requires_exact_confirmation_before_deleting(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(str(database))
            turn_id = store.add_turn("alice", "private conversation")
            store.add_memory("alice", "private fact", source_turn_id=turn_id)
            with patch("sys.argv", ["ltm", "forget-user", "--user", "alice",
                                    "--confirm-user", "bob"]), \
                 patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(len(store.active_memories("alice")), 1)
            self.assertEqual(len(store.search_turns("alice", "private")), 1)

    def test_rejected_confirmation_does_not_create_or_migrate_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "not-created.sqlite3"
            with patch("sys.argv", ["ltm", "forget-user", "--user", "alice",
                                    "--confirm-user", "bob"]), \
                 patch("src.ltm.cli.db_path", return_value=str(database)):
                with self.assertRaises(SystemExit):
                    main()
            self.assertFalse(database.exists())

    def test_forget_memory_command_removes_memory_but_retains_source_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(str(database))
            turn_id = store.add_turn("alice", "source conversation")
            memory_id = store.add_memory(
                "alice", "derived fact", source_turn_id=turn_id
            )
            with patch("sys.argv", [
                "ltm", "forget", "--user", "alice", "--memory-id", str(memory_id),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                main()
            self.assertEqual(store.active_memories("alice"), [])
            self.assertEqual(
                len(store.search_turns("alice", "source conversation")), 1
            )

    def test_forget_turn_command_removes_turn_and_derived_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(str(database))
            turn_id = store.add_turn("alice", "source conversation")
            store.add_memory(
                "alice", "derived fact", source_turn_id=turn_id
            )
            with patch("sys.argv", [
                "ltm", "forget-turn", "--user", "alice", "--turn-id", str(turn_id),
            ]), patch("src.ltm.cli.db_path", return_value=str(database)):
                main()
            self.assertEqual(store.active_memories("alice"), [])
            self.assertEqual(store.search_turns("alice", "source conversation"), [])

    def test_forget_user_reports_deleted_counts_after_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            store = MemoryStore(str(database))
            turn_id = store.add_turn("alice", "private conversation")
            store.add_memory("alice", "private fact", source_turn_id=turn_id)
            output = io.StringIO()
            with patch("sys.argv", ["ltm", "forget-user", "--user", "alice",
                                    "--confirm-user", "alice"]), \
                 patch("src.ltm.cli.db_path", return_value=str(database)), \
                 redirect_stdout(output):
                main()
            self.assertEqual(
                json.loads(output.getvalue().split(": ", 1)[1]),
                {"memories_deleted": 1, "turns_deleted": 1},
            )
            self.assertEqual(store.all_memories("alice"), [])
            self.assertEqual(store.search_turns("alice", "private"), [])


if __name__ == "__main__":
    unittest.main()
