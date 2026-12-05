import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_memoryagentbench_reader as reader
from score_memoryagentbench import score


class MemoryAgentBenchPipelineTests(unittest.TestCase):
    def test_mocked_reader_output_scores_after_prediction_reordering(self):
        prepared = [{
            "split": "Accurate_Retrieval",
            "source": "eventqa_full",
            "context_index": 3,
            "chunks": ["Paris is the capital of France.", "London is the capital of England."],
            "qa_pairs": [
                {"question": "What is the capital of France?", "answers": ["Paris"]},
                {"question": "What is the capital of England?", "answers": ["London"]},
            ],
        }]

        class FakeEncoding:
            def encode(self, text):
                return text.split()

        fake_tiktoken = SimpleNamespace(
            encoding_for_model=lambda _model: FakeEncoding()
        )
        def fake_generate(prompt, system, max_output_tokens, temperature):
            self.assertIn("precise benchmark qa reader", system.lower())
            if "QUESTION:\nWhat is the capital of France?" in prompt:
                return "Answer: Paris"
            if "QUESTION:\nWhat is the capital of England?" in prompt:
                return "Answer: London"
            return "Answer: unknown"

        with patch.dict(sys.modules, {"tiktoken": fake_tiktoken}):
            with patch.object(reader, "generate", side_effect=fake_generate) as mocked:
                predictions = reader.run(
                    prepared, conditions=("oracle", "bm25"), top_k=1,
                    max_contexts=1, limit_per_context=2, max_input_tokens=10000,
                )

        self.assertEqual(len(predictions), 4)
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual(
            {(row["question_index"], row["condition"]) for row in predictions},
            {(0, "oracle"), (0, "bm25"), (1, "oracle"), (1, "bm25")},
        )

        # The scorer joins by stable QA key, not by prediction row order.
        report = score(
            prepared,
            list(reversed(predictions)),
            seed=9,
            resamples=100,
        )
        self.assertEqual(report["questions_scored"], 2)
        self.assertEqual(report["conditions"]["oracle"]["substring_exact_match"]["mean"], 1.0)
        self.assertEqual(report["conditions"]["bm25"]["substring_exact_match"]["mean"], 1.0)
        self.assertEqual(
            report["paired_differences"]["bm25_minus_oracle"]["substring_exact_match"]["mean_difference"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
