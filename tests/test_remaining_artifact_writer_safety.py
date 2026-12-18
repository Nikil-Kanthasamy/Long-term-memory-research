import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import evaluate_grouped_retriever_selection, generate_memory_sft


class RemainingArtifactWriterSafetyTests(unittest.TestCase):
    def test_sft_generator_refuses_existing_output_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.jsonl"
            output = root / "output.jsonl"
            base.write_text(json.dumps({"prompt": "p", "response": "r"}) + "\n")
            output.write_text("preserve-me\n")
            with patch.object(sys, "argv", [
                "generate_memory_sft", "--base", str(base), "--output", str(output)
            ]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    generate_memory_sft.main()
            self.assertEqual(output.read_text(), "preserve-me\n")

    def test_sft_generator_requires_explicit_overwrite_and_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.jsonl"
            output = root / "output.jsonl"
            base.write_text(json.dumps({"prompt": "p", "response": "r"}) + "\n")
            output.write_text("old\n")
            with patch.object(sys, "argv", [
                "generate_memory_sft", "--base", str(base), "--output", str(output),
                "--overwrite",
            ]), contextlib.redirect_stdout(io.StringIO()):
                generate_memory_sft.main()
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(rows), 1 + 16 * 3 * 6)
            self.assertEqual(rows[0]["prompt"], "p")

    def test_sft_generator_rejects_output_alias_to_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.jsonl"
            base.write_text("{}\n")
            with patch.object(sys, "argv", [
                "generate_memory_sft", "--base", str(base), "--output", str(base),
                "--overwrite",
            ]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    generate_memory_sft.main()

    def test_grouped_retriever_refuses_existing_report_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            locomo = root / "locomo.json"
            pragma = root / "pragma.json"
            output = root / "report.json"
            locomo.write_text("{}")
            pragma.write_text("{}")
            output.write_text("preserve-me")
            with patch.object(sys, "argv", [
                "evaluate_grouped_retriever_selection",
                "--locomo-artifact", str(locomo),
                "--pragma-artifact", str(pragma),
                "--output", str(output),
            ]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    evaluate_grouped_retriever_selection.main()
            self.assertEqual(output.read_text(), "preserve-me")

    def test_grouped_retriever_rejects_output_alias_to_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            locomo = root / "locomo.json"
            pragma = root / "pragma.json"
            locomo.write_text("{}")
            pragma.write_text("{}")
            with patch.object(sys, "argv", [
                "evaluate_grouped_retriever_selection",
                "--locomo-artifact", str(locomo),
                "--pragma-artifact", str(pragma),
                "--output", str(locomo),
                "--overwrite",
            ]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    evaluate_grouped_retriever_selection.main()


if __name__ == "__main__":
    unittest.main()
