import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_memoryagentbench import export_split


class MemoryAgentBenchExportTests(unittest.TestCase):
    def test_exports_jsonl_without_changing_rows(self):
        row = {
            "context": "synthetic local-only text",
            "questions": ["synthetic question"],
            "answers": [["synthetic answer"]],
            "metadata": {"source": "event_qa"},
        }
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "split.jsonl"
            count = export_split({"Accurate_Retrieval": [row]}, "Accurate_Retrieval", destination)
            self.assertEqual(count, 1)
            self.assertEqual(destination.read_text(encoding="utf-8").strip(), __import__("json").dumps(row))
            self.assertEqual(len(destination.read_text(encoding="utf-8").splitlines()), 1)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
