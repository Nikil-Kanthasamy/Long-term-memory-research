import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_memoryagentbench_lexical_coverage import evaluate, normalize_answer


class MemoryAgentBenchLexicalCoverageTests(unittest.TestCase):
    def test_normalization_matches_article_and_punctuation_rules(self):
        self.assertEqual(normalize_answer("The Eiffel Tower!"), "eiffel tower")

    def test_top_k_and_full_context_coverage_are_separate(self):
        rows = [{
            "source": "eventqa_test",
            "chunks": ["A meeting happened in Paris.", "The answer is Eiffel Tower."],
            "qa_pairs": [
                {"question": "Where did the event happen?", "answers": [["Eiffel Tower"]]},
            ],
        }]
        report = evaluate(rows)
        self.assertEqual(report["overall"]["bm25_top_1"]["questions"], 1)
        self.assertEqual(report["overall"]["full_context"]["covered"], 1)
        self.assertEqual(report["overall"]["full_context"]["coverage"], 1.0)
        self.assertIn("lexical evidence-coverage proxy", report["interpretation"])

    def test_rejects_missing_aliases(self):
        rows = [{
            "source": "eventqa_test", "chunks": ["Some text."],
            "qa_pairs": [{"question": "Question?", "answers": [["!!!"]]}],
        }]
        with self.assertRaisesRegex(ValueError, "aliases"):
            evaluate(rows)


if __name__ == "__main__":
    unittest.main()
