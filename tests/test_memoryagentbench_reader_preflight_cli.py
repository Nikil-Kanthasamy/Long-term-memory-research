import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
READER = ROOT / "scripts" / "run_memoryagentbench_reader.py"


class MemoryAgentBenchReaderPreflightCliTests(unittest.TestCase):
    def test_malformed_question_fails_before_token_estimation_or_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.jsonl"
            prepared.write_text(json.dumps({
                "split": "Accurate_Retrieval",
                "source": "eventqa_demo",
                "context_index": 0,
                "chunk_size": 4096,
                "chunks": ["A valid source chunk."],
                "qa_pairs": [{"question": "  ", "answers": ["answer"]}],
            }) + "\n", encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-prepared",
                "dataset_id": "ai-hyz/MemoryAgentBench",
                "dataset_revision": "pinned",
                "split": "Accurate_Retrieval",
                "source_export_manifest_sha256": "a" * 64,
                "source_export_jsonl_sha256": "b" * 64,
                "preparation_script_sha256": "c" * 64,
                "prepared_jsonl_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
                "chunk_size": 4096,
                "chunking": {
                    "algorithm": "memoryagentbench-sentence-boundary-v1",
                    "chunk_size_tokens": 4096,
                    "sentence_splitter": "nltk.sent_tokenize",
                    "nltk_version": "3.10.3",
                    "sentence_tokenizer_resource": "punkt_tab/english",
                    "punkt_tab_english_sha256": "d" * 64,
                    "token_counter": "tiktoken.encoding_for_model",
                    "tokenizer_model_alias": "gpt-4o-mini",
                    "tokenizer_encoding_name": "o200k_base",
                    "tiktoken_version": "0.9.0",
                    "joiner": "single ASCII space",
                    "inter_sentence_spaces_counted": False,
                    "oversize_sentence_policy": "keep sentence intact",
                },
                "exported_rows": 1,
                "prepared_contexts": 1,
                "prepared_questions": 1,
            }
            Path(str(prepared) + ".manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            output = root / "predictions.jsonl"
            result = subprocess.run(
                [
                    sys.executable, str(READER),
                    "--prepared", str(prepared),
                    "--output", str(output),
                    "--conditions", "ltm_extracted_memory",
                    "--max-contexts", "1",
                    "--limit-per-context", "1",
                    "--max-total-requests", "100",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("question must be non-empty text", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
