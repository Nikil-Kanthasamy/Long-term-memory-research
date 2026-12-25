from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest

from scripts.build_pragma_session_retrieval_eval import (
    build_pragma_cases,
    paired_user_bootstrap,
    main,
)
from scripts.build_longmemeval_turn_retrieval_eval import (
    BM25_ABLATION_STOPWORDS,
    BM25_SELECTIVE_STOPWORDS,
    evaluate_turn_retrieval,
    rank_bm25,
    rank_rrf,
)


class PragmaSessionRetrievalTests(unittest.TestCase):
    def histories(self):
        return [
            {
                "user_id": "user-a",
                "timestamps": [
                    "2025-05-01T00:00:00",
                    "2025-05-03T00:00:00",
                    "2025-05-06T00:00:00",
                ],
                "session_types": ["event", "filler", "trajectory"],
                "sessions": [
                    [
                        {"role": "user", "content": "I completed a beginner pottery course."},
                        {"role": "assistant", "content": "You enjoyed learning ceramics."},
                    ],
                    [{"role": "user", "content": "The weather is pleasant today."}],
                    [{"role": "user", "content": "I am considering an advanced pottery course."}],
                ],
            }
        ]

    def metadata(self):
        return [
            {
                "user_id": "user-a",
                "query_type": "type1",
                "query": "What activity should I build on from my recent experience?",
                "query_timestamp": "2025-05-04T00:00:00",
                "evidence_session_index": [0],
            },
            {
                "user_id": "user-a",
                "query_type": "type4",
                "query": "Should I abandon pottery despite my developing interest?",
                "query_timestamp": "2025-05-04T00:00:00",
                "evidence_session_index": [0],
            },
        ]

    def test_joins_sessions_and_excludes_future_history(self):
        cases, summary = build_pragma_cases(self.histories(), self.metadata())
        self.assertEqual(len(cases), 2)
        self.assertEqual(summary["users_in_history_file"], 1)
        self.assertEqual(summary["eligible_questions"], 2)
        self.assertEqual(len(cases[0]["turns"]), 2)
        self.assertEqual(cases[0]["gold_turn_count"], 1)
        self.assertEqual(
            [turn["turn_id"] for turn in cases[0]["turns"] if turn["relevant"]],
            ["user-a:0000"],
        )
        self.assertEqual(cases[0]["question_type"], "event-align")

    def test_evidence_indices_reject_boolean_fractional_string_and_duplicates(self):
        for evidence in ([True], [0.5], ["0"], [-1], [0, 0]):
            metadata = [{
                "user_id": "user-a", "query_type": "type1",
                "query": "What did I do?", "query_timestamp": "2025-05-04T00:00:00",
                "evidence_session_index": evidence,
            }]
            with self.subTest(evidence=evidence):
                cases, summary = build_pragma_cases(self.histories(), metadata)
                self.assertEqual(cases, [])
                self.assertEqual(
                    summary["excluded_by_reason"]["invalid_session_index"], 1
                )

    def test_rejects_duplicate_user_question_type_identity(self):
        metadata = self.metadata()
        duplicate = [metadata[0], dict(metadata[0])]
        with self.assertRaisesRegex(ValueError, "Duplicate PRAGMA question identity"):
            build_pragma_cases(self.histories(), duplicate)

    def test_builder_rejects_output_aliasing_history_input(self):
        with tempfile.TemporaryDirectory() as directory:
            histories = Path(directory) / "histories.json"
            metadata = Path(directory) / "metadata.json"
            histories.write_text("[]", encoding="utf-8")
            metadata.write_text("[]", encoding="utf-8")
            with patch("sys.argv", [
                "build_pragma_session_retrieval_eval",
                "--histories", str(histories), "--metadata", str(metadata),
                "--output", str(histories),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(histories.read_text(encoding="utf-8"), "[]")


    def test_out_of_range_evidence_index_is_not_misreported_as_future(self):
        metadata = [{
            "user_id": "user-a", "query_type": "type1",
            "query": "What did I do?", "query_timestamp": "2025-05-04T00:00:00",
            "evidence_session_index": [99],
        }]
        cases, summary = build_pragma_cases(self.histories(), metadata)
        self.assertEqual(cases, [])
        self.assertEqual(summary["excluded_by_reason"]["invalid_session_index"], 1)
        self.assertEqual(summary["excluded_by_reason"]["future_evidence"], 0)

    def test_rejects_gold_evidence_after_query_time(self):
        metadata = [{
            "user_id": "user-a",
            "query_type": "type3",
            "query": "What is my direction?",
            "query_timestamp": "2025-05-04T00:00:00",
            "evidence_session_index": [2],
        }]
        cases, summary = build_pragma_cases(self.histories(), metadata)
        self.assertEqual(cases, [])
        self.assertEqual(summary["excluded_by_reason"]["future_evidence"], 1)


    def test_rejects_malformed_user_and_session_records(self):
        malformed_users = [
            {**self.histories()[0], "user_id": {"not": "a string"}},
            {**self.histories()[0], "user_id": " user-a"},
            {**self.histories()[0], "session_types": ["event", None, "trajectory"]},
            {**self.histories()[0], "sessions": [
                [{"role": "user", "content": "valid"}],
                [None],
                [{"role": "user", "content": "later"}],
            ]},
            {**self.histories()[0], "sessions": [
                [{"role": "user", "content": "valid"}],
                [{"role": "user", "content": 7}],
                [{"role": "user", "content": "later"}],
            ]},
            {**self.histories()[0], "sessions": [
                [{"role": "user", "content": "valid"}],
                [{"role": [], "content": "malformed"}],
                [{"role": "user", "content": "later"}],
            ]},
        ]
        for user in malformed_users:
            with self.subTest(user=user):
                with self.assertRaises(ValueError):
                    build_pragma_cases([user], self.metadata())

    def test_non_string_metadata_user_ids_are_not_coerced(self):
        metadata = [{
            "user_id": ["user-a"], "query_type": "type1",
            "query": "What did I do?", "query_timestamp": "2025-05-04T00:00:00",
            "evidence_session_index": [0],
        }]
        cases, summary = build_pragma_cases(self.histories(), metadata)
        self.assertEqual(cases, [])
        self.assertEqual(summary["excluded_by_reason"]["unknown_user"], 1)

    def test_rejects_malformed_query_type(self):
        metadata = [dict(self.metadata()[0], query_type=[])]
        with self.assertRaisesRegex(ValueError, "query_type"):
            build_pragma_cases(self.histories(), metadata)

    def test_paired_bootstrap_rejects_mismatched_or_malformed_arms(self):
        valid = {"per_question": [{
            "question_id": "user-a:type1",
            "recall_at_5": 0.5, "hit_at_5": 0.5, "mrr": 0.5,
            "recall_at_10": 0.75, "hit_at_10": 1.0,
        }]}
        mismatch = {"per_question": [{
            **valid["per_question"][0], "question_id": "user-b:type1",
        }]}
        with self.assertRaisesRegex(ValueError, "question IDs do not match"):
            paired_user_bootstrap(valid, mismatch, resamples=100)
        malformed = {"per_question": [None]}
        with self.assertRaisesRegex(ValueError, "row 0 must be a JSON object"):
            paired_user_bootstrap(malformed, malformed, resamples=100)
        duplicate = {"per_question": [valid["per_question"][0], valid["per_question"][0]]}
        with self.assertRaisesRegex(ValueError, "duplicate question_id"):
            paired_user_bootstrap(duplicate, duplicate, resamples=100)

    def test_paired_bootstrap_rejects_invalid_statistics(self):
        valid_row = {
            "question_id": "user-a:type1",
            "recall_at_5": 0.5, "hit_at_5": 0.5, "mrr": 0.5,
            "recall_at_10": 0.75, "hit_at_10": 1.0,
        }
        for kwargs, message in (
            ({"seed": True}, "seed must be an integer"),
            ({"resamples": 99}, "at least 100"),
            ({"resamples": True}, "at least 100"),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    paired_user_bootstrap(
                        {"per_question": [valid_row]},
                        {"per_question": [valid_row]}, **kwargs
                    )
        invalid = {**valid_row, "recall_at_5": 0.9}
        with self.assertRaisesRegex(ValueError, "cannot exceed recall_at_10"):
            paired_user_bootstrap(
                {"per_question": [invalid]}, {"per_question": [invalid]}
            )

    def test_frozen_ablation_and_user_cluster_bootstrap(self):
        cases, _ = build_pragma_cases(self.histories(), self.metadata())
        baseline = evaluate_turn_retrieval(cases, rank_bm25)
        ablation = evaluate_turn_retrieval(
            cases,
            lambda query, sessions: rank_bm25(
                query, sessions, stopwords=BM25_ABLATION_STOPWORDS
            ),
        )
        paired = paired_user_bootstrap(baseline, ablation, resamples=100)
        self.assertEqual(paired["matched_questions"], 2)
        self.assertEqual(paired["user_clusters"], 1)
        self.assertIn(
            "user_cluster_bootstrap_95_ci",
            paired["metrics"]["recall_at_5"],
        )
        selective = evaluate_turn_retrieval(
            cases,
            lambda query, sessions: rank_bm25(
                query, sessions, stopwords=BM25_SELECTIVE_STOPWORDS
            ),
        )
        selective_paired = paired_user_bootstrap(
            baseline, selective, resamples=100
        )
        self.assertEqual(selective_paired["matched_questions"], 2)
        fused = evaluate_turn_retrieval(cases, rank_rrf)
        self.assertEqual(fused["metrics"]["questions"], 2)


if __name__ == "__main__":
    unittest.main()
