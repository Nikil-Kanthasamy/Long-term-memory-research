import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_memoryagentbench_reader import validate_prepared_reader_rows


class MemoryAgentBenchReaderPreflightTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"split": "Accurate_Retrieval", "chunk_size": 4096}
        self.context = {
            "split": "Accurate_Retrieval",
            "source": "eventqa_demo",
            "context_index": 0,
            "chunk_size": 4096,
            "chunks": ["A grounded source sentence."],
            "qa_pairs": [{"question": "What is stated?", "answers": ["A grounded fact."]}],
        }

    def test_valid_selected_rows_are_accepted(self):
        validate_prepared_reader_rows([self.context], self.manifest, 1)

    def test_malformed_question_is_rejected_before_reader_execution(self):
        context = {**self.context, "qa_pairs": [{"question": "  "}]}
        with self.assertRaisesRegex(ValueError, "question must be non-empty"):
            validate_prepared_reader_rows([context], self.manifest, 1)

    def test_non_string_chunk_is_rejected(self):
        context = {**self.context, "chunks": ["valid", 17]}
        with self.assertRaisesRegex(ValueError, "chunks must be"):
            validate_prepared_reader_rows([context], self.manifest, 1)

    def test_boolean_identity_and_chunk_size_values_are_rejected(self):
        for field, value, message in (
            ("context_index", True, "context_index"),
            ("chunk_size", True, "chunk_size"),
            ("source", " eventqa_demo ", "source"),
        ):
            with self.subTest(field=field):
                context = {**self.context, field: value}
                with self.assertRaisesRegex(ValueError, message):
                    validate_prepared_reader_rows([context], self.manifest, 1)

    def test_duplicate_context_identity_is_rejected(self):
        duplicate = {**self.context}
        with self.assertRaisesRegex(ValueError, "duplicate context identity"):
            validate_prepared_reader_rows([self.context, duplicate], self.manifest, 2)

    def test_invalid_qa_pair_identity_and_answers_are_rejected(self):
        for pair, message in (
            ({"question": "Q?", "qa_pair_id": True, "answers": ["A"]}, "qa_pair_id"),
            ({"question": "Q?", "qa_pair_ids": ["legacy-id"], "answers": ["A"]}, "qa_pair_id"),
            ({"question": "Q?", "answers": [""]}, "answers"),
            ({"question": "Q?"}, "answers"),
            (None, "QA pair must be an object"),
        ):
            with self.subTest(pair=pair):
                context = {**self.context, "qa_pairs": [pair]}
                with self.assertRaisesRegex(ValueError, message):
                    validate_prepared_reader_rows([context], self.manifest, 1)

    def test_duplicate_normalized_qa_pair_ids_are_rejected(self):
        pairs = [
            {"qa_pair_id": 7, "question": "First question?", "answers": ["First answer"]},
            {"qa_pair_id": "7", "question": "Second question?", "answers": ["Second answer"]},
        ]
        context = {**self.context, "qa_pairs": pairs}
        with self.assertRaisesRegex(ValueError, "duplicate qa_pair_id"):
            validate_prepared_reader_rows([context], self.manifest, 1)

    def test_explicit_null_qa_pair_id_is_rejected(self):
        context = {
            **self.context,
            "qa_pairs": [{
                "qa_pair_id": None, "question": "Question?",
                "answers": ["Answer"],
            }],
        }
        with self.assertRaisesRegex(ValueError, "qa_pair_id is invalid"):
            validate_prepared_reader_rows([context], self.manifest, 1)

    def test_only_selected_contexts_are_preflighted(self):
        invalid_later = {**self.context, "context_index": -1}
        validate_prepared_reader_rows([self.context, invalid_later], self.manifest, 1)


if __name__ == "__main__":
    unittest.main()
