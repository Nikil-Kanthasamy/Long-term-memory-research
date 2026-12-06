import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_memoryagentbench_lexical_coverage import evaluate, normalize_answer, retrieval_query


class MemoryAgentBenchLexicalCoverageTests(unittest.TestCase):
    def test_normalization_matches_article_and_punctuation_rules(self):
        self.assertEqual(normalize_answer("The Eiffel Tower!"), "eiffel tower")

    def test_top_k_and_full_context_coverage_are_separate(self):
        rows = [{
            "source": "factconsolidation_test",
            "chunks": ["A meeting happened in Paris.", "The answer is Eiffel Tower."],
            "qa_pairs": [
                {"question": "Where did the event happen?", "answers": [["Eiffel Tower"]]},
            ],
        }]
        report = evaluate(rows)
        self.assertEqual(report["overall"]["bm25_top_1"]["questions"], 1)
        self.assertEqual(report["overall"]["full_context"]["covered"], 1)
        self.assertEqual(report["overall"]["full_context"]["coverage"], 1.0)
        self.assertIn("lexical answer-alias containment only", report["interpretation"])
        self.assertIn("not be interpreted as a cross-task retrieval score", report["interpretation"])
        self.assertEqual(report["query_protocols"]["factconsolidation_test"], "full_question")

    def test_eventqa_query_excludes_candidate_choices(self):
        query, protocol = retrieval_query({
            "question": "Earlier: Debbie sat on the porch. Choose one: Debbie waited by the driveway; Stuart left town.",
            "previous_event": "Debbie sat on the porch.",
        }, "eventqa_full")
        self.assertEqual(query, "Debbie sat on the porch.")
        self.assertEqual(protocol, "previous_event_only_candidate_blind")

    def test_eventqa_requires_previous_event_context(self):
        with self.assertRaisesRegex(ValueError, "previous_event"):
            retrieval_query({
                "question": "Choose one: candidate A; candidate B.",
            }, "eventqa_full")

    def test_non_eventqa_uses_full_question(self):
        query, protocol = retrieval_query({
            "question": "Who changed the policy?",
        }, "factconsolidation_sh_6k")
        self.assertEqual(query, "Who changed the policy?")
        self.assertEqual(protocol, "full_question")

    def test_rejects_missing_aliases(self):
        rows = [{
            "source": "eventqa_test", "chunks": ["Some text."],
            "qa_pairs": [{"question": "Question?", "answers": [["!!!"]]}],
        }]
        with self.assertRaisesRegex(ValueError, "aliases"):
            evaluate(rows)


if __name__ == "__main__":
    unittest.main()
