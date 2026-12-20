import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_memoryagentbench_reader import validate_prepared_reader_rows


class MemoryAgentBenchReaderPreflightContractTests(unittest.TestCase):
    def test_manifest_split_mismatch_is_rejected(self):
        manifest = {"split": "Accurate_Retrieval", "chunk_size": 4096}
        row = {
            "split": "Conflict_Resolution", "source": "eventqa_demo",
            "context_index": 0, "chunk_size": 4096,
            "chunks": ["Evidence."], "qa_pairs": [{"question": "What?"}],
        }
        with self.assertRaisesRegex(ValueError, "split does not match"):
            validate_prepared_reader_rows([row], manifest, 1)

    def test_non_positive_or_boolean_context_limit_is_rejected(self):
        manifest = {"split": "Accurate_Retrieval", "chunk_size": 4096}
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "max_contexts"):
                    validate_prepared_reader_rows([], manifest, limit)


if __name__ == "__main__":
    unittest.main()
