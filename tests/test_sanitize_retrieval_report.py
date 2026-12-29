import io
import os
import stat
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sanitize_retrieval_report import aggregate_only, sanitize_document, main


class RetrievalReportSanitizerTests(unittest.TestCase):
    def test_preserves_allowlisted_retrieval_metrics_and_dataset_quality_counts(self):
        report = {
            "questions": ["private question text"],
            "build": {
                "total_questions": 500,
                "answerable_questions": 470,
                "questions_with_duplicate_session_ids": 12,
                "future_dated_labeled_evidence_turns": 64,
                "session_level_annotation_mismatch_questions": 32,
                "turn_level_has_answer_is_primary": True,
                "session_level_annotations_are_diagnostic_only": True,
                "future_dated_sessions_retained": True,
                "duplicate_session_ids_preserved_by_occurrence_index": True,
                "session_identity_note": "free text must not be retained",
                "question_ids": ["private-question-id"],
            },
            "retrieval_bm25": {
                "hit_at_10": 0.849,
                "recall_at_10": 0.762,
                "mrr": 0.663,
                "questions": 470,
                "by_question_type": {
                    "temporal-reasoning": {"mrr": 0.66, "questions": 127}
                },
                "per_question": [{"question_id": "private", "rank": 1}],
            },
            "bm25_failure_analysis": {
                "worst_examples": [{"question": "private question"}]
            },
        }
        safe = aggregate_only(report)
        self.assertNotIn("questions", safe)
        self.assertEqual(safe["build"]["total_questions"], 500)
        self.assertEqual(safe["build"]["questions_with_duplicate_session_ids"], 12)
        self.assertEqual(safe["build"]["future_dated_labeled_evidence_turns"], 64)
        self.assertEqual(safe["build"]["session_level_annotation_mismatch_questions"], 32)
        self.assertTrue(safe["build"]["turn_level_has_answer_is_primary"])
        self.assertTrue(safe["build"]["session_level_annotations_are_diagnostic_only"])
        self.assertTrue(safe["build"]["future_dated_sessions_retained"])
        self.assertTrue(safe["build"]["duplicate_session_ids_preserved_by_occurrence_index"])
        self.assertNotIn("session_identity_note", safe["build"])
        self.assertNotIn("question_ids", safe["build"])
        self.assertEqual(safe["retrieval_bm25"]["hit_at_10"], 0.849)
        self.assertEqual(safe["retrieval_bm25"]["recall_at_10"], 0.762)
        self.assertEqual(safe["retrieval_bm25"]["by_question_type"]["temporal-reasoning"]["questions"], 127)
        self.assertNotIn("questions", safe["retrieval_bm25"].get("per_question", {}))
        self.assertNotIn("per_question", safe["retrieval_bm25"])
        self.assertNotIn("bm25_failure_analysis", safe)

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
        self.assertNotIn("raw", safe)

    def test_drops_non_finite_aggregate_numbers(self):
        report = {
            "metrics": {
                "recall_at_5": 0.75,
                "precision_at_5": float("nan"),
                "mean_nll": float("inf"),
            },
            "summary": {
                "memory": {
                    "correct": 2,
                    "total": 4,
                    "mean_token_f1": float("-inf"),
                }
            },
        }
        safe = aggregate_only(report)
        self.assertEqual(safe["metrics"], {"recall_at_5": 0.75})
        self.assertEqual(safe["summary"]["relevant_memory"], {
            "correct": 2, "total": 4,
        })

    def test_drops_integer_metrics_too_large_for_finite_float_conversion(self):
        enormous = 10 ** 10000
        safe = aggregate_only({
            "metrics": {
                "recall_at_5": enormous,
                "precision_at_5": 0.75,
            },
            "summary": {
                "memory": {
                    "correct": enormous,
                    "total": 4,
                    "mean_token_f1": 0.5,
                }
            },
        })
        self.assertEqual(safe["metrics"], {"precision_at_5": 0.75})
        self.assertEqual(
            safe["summary"]["relevant_memory"],
            {"total": 4, "mean_token_f1": 0.5},
        )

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

    def test_metadata_strings_are_restricted_to_non_free_text_values(self):
        report = {
            "benchmark": "MemoryAgentBench",
            "dataset_revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
            "protocol_version": "v1.2",
            "source": "private user name and notes",
            "method": "private path /home/user/secret",
            "condition": "customer@example.com",
            "metric_note": "contains private benchmark dialogue",
            "dataset": "arbitrary private dataset label",
            "retrieval_unit": "turn",
        }
        safe = aggregate_only(report)
        self.assertEqual(safe["benchmark"], "memoryagentbench")
        self.assertEqual(safe["dataset_revision"], report["dataset_revision"])
        self.assertEqual(safe["protocol_version"], "v1.2")
        self.assertEqual(safe["retrieval_unit"], "turn")
        for key in ("source", "method", "condition", "metric_note", "dataset"):
            self.assertNotIn(key, safe)

    def test_cli_runs_from_outside_repository_root(self):
        repository_root = Path(__file__).resolve().parents[1]
        script = repository_root / "scripts" / "sanitize_retrieval_report.py"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "report.json"
            destination = Path(directory) / "aggregate.json"
            source.write_text('{"metrics":{"recall_at_5":0.5}}', encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(script), "--input", str(source),
                 "--output", str(destination)],
                cwd=directory, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = __import__("json").loads(destination.read_text(encoding="utf-8"))
            self.assertEqual(payload["metrics"], {"recall_at_5": 0.5})

    def test_cli_rejects_input_output_alias_before_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "report.json"
            original = '{"metrics":{"recall_at_5":0.5}}'
            source.write_text(original, encoding="utf-8")
            with patch("sys.argv", [
                "sanitize_retrieval_report", "--input", str(source),
                "--output", str(source),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(source.read_text(encoding="utf-8"), original)

    def test_cli_writes_owner_only_sanitized_output_without_echoing_path(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "report.json"
            destination = Path(directory) / "private-aggregate.json"
            source.write_text(
                '{"metrics":{"recall_at_5":0.5},"results":[{"question":"private"}]}',
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with patch("sys.argv", [
                "sanitize_retrieval_report", "--input", str(source),
                "--output", str(destination),
            ]):
                with redirect_stdout(stdout):
                    main()
            self.assertIn("Sanitized aggregate-only report written", stdout.getvalue())
            self.assertNotIn(str(destination), stdout.getvalue())
            payload = __import__("json").loads(destination.read_text(encoding="utf-8"))
            self.assertEqual(payload["metrics"], {"recall_at_5": 0.5})
            self.assertNotIn("results", payload)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)

    def test_cli_rejects_invalid_utf8_without_traceback_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "invalid.json"
            destination = Path(directory) / "sanitized.json"
            source.write_bytes(b'{"metrics": {"recall": 0.5}}' + bytes([0xff]))
            with patch("sys.argv", [
                "sanitize_retrieval_report", "--input", str(source),
                "--output", str(destination),
            ]):
                with self.assertRaises(SystemExit) as raised:
                    main()
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse(destination.exists())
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
