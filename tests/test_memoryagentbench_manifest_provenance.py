import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_memoryagentbench_reader import load_prepared_manifest


class PreparedManifestProvenanceValidationTests(unittest.TestCase):
    def _write_artifacts(self, root, chunking_overrides=None):
        prepared = root / "prepared.jsonl"
        prepared.write_text('{"source":"fixture"}\n', encoding="utf-8")
        import hashlib
        digest = hashlib.sha256(prepared.read_bytes()).hexdigest()
        chunking = {
            "algorithm": "memoryagentbench-sentence-boundary-v1",
            "chunk_size_tokens": 4096,
            "sentence_splitter": "nltk.sent_tokenize",
            "nltk_version": "3.10.3",
            "sentence_tokenizer_resource": "punkt_tab/english",
            "punkt_tab_english_sha256": "a" * 64,
            "token_counter": "tiktoken.encoding_for_model",
            "tokenizer_model_alias": "gpt-4o-mini",
            "tokenizer_encoding_name": "o200k_base",
            "tiktoken_version": "0.9.0",
            "joiner": "single ASCII space",
            "inter_sentence_spaces_counted": False,
            "oversize_sentence_policy": "keep sentence intact",
        }
        chunking.update(chunking_overrides or {})
        manifest = {
            "schema_version": 1,
            "artifact_type": "memoryagentbench-prepared",
            "prepared_jsonl_sha256": digest,
            "dataset_id": "ai-hyz/MemoryAgentBench",
            "dataset_revision": "pinned",
            "split": "Accurate_Retrieval",
            "source_export_manifest_sha256": "b" * 64,
            "source_export_jsonl_sha256": "c" * 64,
            "preparation_script_sha256": "d" * 64,
            "chunk_size": 4096,
            "chunking": chunking,
        }
        Path(str(prepared) + ".manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        return prepared

    def test_valid_provenance_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = self._write_artifacts(Path(directory))
            manifest, _ = load_prepared_manifest(prepared)
            self.assertEqual(manifest["chunking"]["nltk_version"], "3.10.3")

    def test_chunking_provenance_rejects_wrong_values_and_types(self):
        invalid = [
            {"algorithm": "other"},
            {"sentence_tokenizer_resource": "punkt"},
            {"tokenizer_encoding_name": "cl100k_base"},
            {"inter_sentence_spaces_counted": 0},
            {"oversize_sentence_policy": None},
            {"punkt_tab_english_sha256": "z" * 64},
            {"punkt_tab_english_sha256": None},
            {"punkt_tab_english_sha256": True},
            {"punkt_tab_english_sha256": ["a" * 64]},
            {"nltk_version": "3.10.2"},
            {"nltk_version": True},
            {"tiktoken_version": ""},
        ]
        for override in invalid:
            with self.subTest(override=override), tempfile.TemporaryDirectory() as directory:
                prepared = self._write_artifacts(Path(directory), override)
                with self.assertRaisesRegex(ValueError, "chunking provenance"):
                    load_prepared_manifest(prepared)


if __name__ == "__main__":
    unittest.main()
