import hashlib
import json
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
            manifest = json.loads(
                Path(str(destination) + ".manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["dataset_id"], "ai-hyz/MemoryAgentBench")
            self.assertEqual(manifest["dataset_revision"], "00d1946269e29b41eed74511997afa8171b91e08")
            self.assertEqual(manifest["split"], "Accurate_Retrieval")
            self.assertEqual(manifest["exported_rows"], 1)
            self.assertEqual(
                manifest["export_jsonl_sha256"],
                hashlib.sha256(destination.read_bytes()).hexdigest(),
            )
            self.assertEqual(destination.read_text(encoding="utf-8").strip(), __import__("json").dumps(row))
            self.assertEqual(len(destination.read_text(encoding="utf-8").splitlines()), 1)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
