import json
import tempfile
import unittest
from pathlib import Path

from scripts.export_memoryagentbench import export_split, sha256_file


class MemoryAgentBenchExportSafetyTests(unittest.TestCase):
    def test_export_hash_streams_large_files(self):
        import hashlib

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.jsonl"
            content = b"benchmark-row\\n" * 100_000
            path.write_bytes(content)
            self.assertEqual(
                sha256_file(path), hashlib.sha256(content).hexdigest()
            )

    def test_export_refuses_existing_artifacts_without_overwrite(self):
        dataset = {"Accurate_Retrieval": [{"context": "replacement"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            output.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                export_split(dataset, "Accurate_Retrieval", output)
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve")

    def test_export_replaces_both_files_only_with_explicit_overwrite(self):
        dataset = {"Accurate_Retrieval": [{"context": "replacement"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            manifest = Path(str(output) + ".manifest.json")
            output.write_text("old", encoding="utf-8")
            manifest.write_text("old manifest", encoding="utf-8")
            count = export_split(
                dataset, "Accurate_Retrieval", output, overwrite=True
            )
            self.assertEqual(count, 1)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["context"],
                "replacement",
            )
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(payload["exported_rows"], 1)
            runtime = payload["runtime_versions"]
            self.assertTrue(runtime["python"])
            self.assertTrue(runtime["python_implementation"])
            self.assertIn("datasets", runtime)
            self.assertIn("huggingface_hub", runtime)
            self.assertIn("pyarrow", runtime)


if __name__ == "__main__":
    unittest.main()
