import contextlib
import io
import sys
import unittest
from unittest.mock import patch

from src.ltm.cli import main


class CliPreflightValidationTests(unittest.TestCase):
    def test_invalid_user_is_rejected_before_store_initialization(self):
        with patch("src.ltm.cli.load_env_file") as load_env, patch("src.ltm.cli.MemoryStore") as store:
            with patch.object(sys, "argv", ["ltm", "add", "--user", "   ", "--text", "hello"]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
        store.assert_not_called()
        load_env.assert_not_called()


    def test_blank_required_text_is_rejected_before_store_initialization(self):
        with patch("src.ltm.cli.load_env_file") as load_env, patch("src.ltm.cli.MemoryStore") as store:
            with patch.object(sys, "argv", ["ltm", "add", "--user", "alice", "--text", "   "]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
        store.assert_not_called()
        load_env.assert_not_called()


    def test_blank_dataset_path_is_rejected_before_store_initialization(self):
        with patch("src.ltm.cli.load_env_file") as load_env, patch("src.ltm.cli.MemoryStore") as store:
            with patch.object(sys, "argv", [
                "ltm", "evaluate", "--user", "alice", "--dataset", "   "
            ]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
        store.assert_not_called()
        load_env.assert_not_called()


    def test_local_content_rating_does_not_load_environment_file(self):
        with patch("src.ltm.cli.load_env_file") as load_env:
            with patch.object(sys, "argv", [
                "ltm", "content", "rate",
                "--ratings", "missing-ratings.csv",
                "--manifest", "missing-manifest.jsonl",
            ]):
                with self.assertRaises(FileNotFoundError):
                    main()
        load_env.assert_not_called()

    def test_non_positive_bootstrap_count_is_rejected_before_environment_loading(self):
        with patch("src.ltm.cli.load_env_file") as load_env:
            with patch.object(sys, "argv", [
                "ltm", "content", "rate",
                "--ratings", "ratings.csv", "--manifest", "manifest.jsonl",
                "--bootstrap-resamples", "0",
            ]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
        load_env.assert_not_called()

    def test_invalid_memory_id_is_rejected_before_store_initialization(self):
        with patch("src.ltm.cli.load_env_file"), patch("src.ltm.cli.MemoryStore") as store:
            with patch.object(sys, "argv", ["ltm", "forget", "--user", "alice", "--memory-id", "0"]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
        store.assert_not_called()

    def test_invalid_retrieval_limit_is_rejected_before_store_initialization(self):
        with patch("src.ltm.cli.load_env_file"), patch("src.ltm.cli.MemoryStore") as store:
            with patch.object(sys, "argv", [
                "ltm", "evaluate", "--user", "alice", "--dataset", "cases.json", "--k", "0"
            ]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
        store.assert_not_called()


if __name__ == "__main__":
    unittest.main()
