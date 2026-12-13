import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sanitize_retrieval_report import aggregate_only, sanitize_document


class RetrievalReportSanitizerTests(unittest.TestCase):
    def test_removes_nested_example_text_and_identity_fields(self):
        report = {
            "benchmark": "Example",
            "metrics": {"recall_at_5": 0.75},
            "results": [{"question": "private question", "question_id": "q1"}],
            "bm25_failure_analysis": {
                "worst_examples": [{"text": "private dialogue", "turn_id": "t1"}]
            },
            "per_question": [{"question_id": "q2", "hit": 1}],
            "per_case": [{"case_id": "case-1", "expected_answer": "private answer"}],
            "protocol": {"retrieval_unit": "turn"},
            "bm25_parameter_sweep": {
                "default": {
                    "first_relevant_rank_by_question": {"hashed-q1": 1, "hashed-q2": 7},
                    "metrics": {"recall_at_5": 0.75},
                }
            },
        }
        safe = aggregate_only(report)
        self.assertEqual(safe["metrics"]["recall_at_5"], 0.75)
        self.assertEqual(safe["protocol"]["retrieval_unit"], "turn")
        self.assertNotIn("results", safe)
        self.assertNotIn("per_question", safe)
        self.assertNotIn("per_case", safe)
        self.assertNotIn("bm25_failure_analysis", safe)
        self.assertNotIn(
            "first_relevant_rank_by_question",
            safe["bm25_parameter_sweep"]["default"],
        )
        self.assertEqual(
            safe["bm25_parameter_sweep"]["default"]["metrics"]["recall_at_5"], 0.75
        )

    def test_preserves_relevant_memory_metrics_but_removes_raw_memory_fields(self):
        report = {
            "summary": {
                "no_memory": {"correct": 0, "total": 16, "mean_token_f1": 0.0},
                "memory": {
                    "correct": 0,
                    "total": 16,
                    "exact_contains_accuracy": 0.0,
                    "mean_token_f1": 0.125,
                    "user_text": "must not leak",
                    "age": 42,
                    "nested": {"body": "private"},
                },
                "irrelevant_memory": {"correct": 0, "total": 16, "mean_token_f1": 0.0},
            },
            "retrieved_memory": "private user memory text",
            "relevant_memory": {"user_text": "must not leak", "age": 42},
            "relevant_memories": [{"text": "private record"}],
            "irrelevant_memory": {"body": "private distractor"},
            "irrelevant_memories": [{"content": "private distractor"}],
            "raw": {"memory": ["private memory text"]},
        }
        safe = aggregate_only(report)
        self.assertEqual(
            safe["summary"]["relevant_memory"],
            {"correct": 0, "total": 16, "exact_contains_accuracy": 0.0, "mean_token_f1": 0.125},
        )
        self.assertNotIn("memory", safe["summary"])
        self.assertNotIn("retrieved_memory", safe)
        self.assertNotIn("relevant_memory", safe)
        self.assertNotIn("relevant_memories", safe)
        self.assertNotIn("irrelevant_memory", safe)
        self.assertNotIn("irrelevant_memories", safe)
        self.assertNotIn("memory", safe["raw"])

    def test_drops_unknown_scalar_and_container_fields_by_default(self):
        report = {
            "metrics": {"recall_at_5": 0.75, "private_numeric_id": 1234},
            "protocol": {"retrieval_unit": "turn", "operator_note": "private free text"},
            "unknown_container": {
                "display_name": "private name",
                "age": 41,
                "nested": {"body": "private"},
            },
        }
        safe = aggregate_only(report)
        self.assertEqual(safe["metrics"], {"recall_at_5": 0.75})
        self.assertEqual(safe["protocol"], {"retrieval_unit": "turn"})
        self.assertNotIn("unknown_container", safe)

    def test_top_level_record_array_is_redacted_wholesale(self):
        safe = sanitize_document([
            {"case_id": "private-case", "question": "private question"},
            {"case_id": "private-case-2", "answer": "private answer"},
        ])
        self.assertEqual(safe, {
            "artifact_type": "aggregate-only-redacted",
            "redacted_top_level_record_count": 2,
        })

    def test_recursively_removes_free_text_fields_from_retained_structures(self):
        report = {
            "metrics_by_type": {
                "single_hop": {"recall": 0.5, "example_cases": [{"question": "secret"}]},
                "multi_hop": {"recall": 0.8, "notes": [{"content": "secret"}]},
            }
        }
        safe = aggregate_only(report)
        self.assertEqual(safe["metrics_by_type"]["single_hop"]["recall"], 0.5)
        self.assertNotIn("example_cases", safe["metrics_by_type"]["single_hop"])
        self.assertNotIn("notes", safe["metrics_by_type"]["multi_hop"])


if __name__ == "__main__":
    unittest.main()
