from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest

from scripts.build_longmemeval_retrieval_eval import build_retrieval_cases, evaluate, rank_sessions, rank_sessions_bm25, main


class LongMemEvalRetrievalTests(unittest.TestCase):
    def test_builds_session_documents_and_marks_all_evidence(self):
        data = [{
            "question_id": "q1", "question_type": "multi-session",
            "question": "Where did I move?",
            "question_date": "2024/03/01 12:00",
            "haystack_dates": ["2024/01/01", "2024/02/01", "2024/02/15"],
            "answer_session_ids": ["s2", "s3"],
            "haystack_session_ids": ["s1", "s2", "s3"],
            "haystack_sessions": [
                [{"role": "user", "content": "I like tea.", "has_answer": False}],
                [{"role": "user", "content": "I moved to Oslo.", "has_answer": True}],
                [{"role": "assistant", "content": "Your new home is Oslo.", "has_answer": True}],
            ],
        }]
        cases, summary = build_retrieval_cases(data)
        self.assertEqual(summary["eligible_questions"], 1)
        self.assertEqual([x["session_id"] for x in cases[0]["sessions"] if x["relevant"]], ["s2", "s3"])

    def test_rejects_invalid_nested_session_and_turn_shapes(self):
        base = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [["not-a-turn"]],
        }
        with self.assertRaisesRegex(ValueError, "session 1 turn 1 must be an object"):
            build_retrieval_cases([base])
        base["haystack_sessions"] = ["not-a-session"]
        with self.assertRaisesRegex(ValueError, "haystack session 1 must be a list"):
            build_retrieval_cases([base])

    def test_skips_missing_or_unmatched_evidence(self):
        data = [{
            "question_id": "q", "question": "Where?", "question_date": "2024/03/01",
            "haystack_dates": ["2024/01/01"], "answer_session_ids": ["missing"],
            "haystack_session_ids": ["s1"], "haystack_sessions": [[{"content": "Here."}]],
        }]
        cases, summary = build_retrieval_cases(data)
        self.assertEqual(cases, [])
        self.assertEqual(summary["skipped_by_reason"]["evidence_not_in_haystack"], 1)


    def test_rejects_malformed_non_evidence_turn_content_and_roles(self):
        base = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{"role": "user", "content": "ordinary history", "has_answer": False}]],
        }
        malformed_content = {
            **base, "haystack_sessions": [[{
                "role": "user", "content": None, "has_answer": False,
            }]],
        }
        with self.assertRaisesRegex(ValueError, "content must be non-empty text"):
            build_retrieval_cases([malformed_content])
        malformed_role = {
            **base, "haystack_sessions": [[{
                "role": [], "content": "ordinary history", "has_answer": False,
            }]],
        }
        with self.assertRaisesRegex(ValueError, "role must be trimmed, non-empty text"):
            build_retrieval_cases([malformed_role])

    def test_rejects_blank_and_duplicate_question_ids(self):
        valid = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{"role": "user", "content": "I moved to Oslo.", "has_answer": True}]],
        }
        blank = {**valid, "question_id": " "}
        with self.assertRaisesRegex(ValueError, "question_id must be a non-empty"):
            build_retrieval_cases([blank])
        with self.assertRaisesRegex(ValueError, "duplicate question_id"):
            build_retrieval_cases([valid, dict(valid)])

    def test_retrieval_builder_rejects_invalid_question_type(self):
        valid = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{"role": "user", "content": "I moved to Oslo."}]],
        }
        for question_type in (None, [], " "):
            with self.subTest(question_type=question_type):
                with self.assertRaisesRegex(ValueError, "question_type must be trimmed"):
                    build_retrieval_cases([{**valid, "question_type": question_type}])

    def test_session_retrieval_rejects_future_or_misaligned_dates(self):
        item = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01 (Fri) 12:00",
            "haystack_dates": ["2024/03/01 (Fri) 12:01"],
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{"role": "user", "content": "I moved to Oslo."}]],
        }
        with self.assertRaisesRegex(ValueError, "cannot be after question_date"):
            build_retrieval_cases([item])
        item["haystack_dates"] = []
        with self.assertRaisesRegex(ValueError, "align one-to-one"):
            build_retrieval_cases([item])

    def test_session_builder_requires_official_answer_session_ids_field(self):
        item = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "evidence": ["s1"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{"role": "user", "content": "I moved to Oslo."}]],
        }
        cases, summary = build_retrieval_cases([item])
        self.assertEqual(cases, [])
        self.assertEqual(summary["skipped_by_reason"]["missing_evidence_ids"], 1)

    def test_session_builder_requires_session_and_turn_evidence_labels_to_match(self):
        item = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{
                "role": "user", "content": "I moved to Oslo.", "has_answer": False,
            }]],
        }
        with self.assertRaisesRegex(ValueError, "has_answer turn labels must match"):
            build_retrieval_cases([item])
        item["haystack_sessions"][0][0]["has_answer"] = "true"
        with self.assertRaisesRegex(ValueError, "has_answer must be a boolean"):
            build_retrieval_cases([item])

        item["haystack_sessions"][0][0]["has_answer"] = True
        item["haystack_sessions"][0][0]["content"] = None
        with self.assertRaisesRegex(ValueError, "labeled evidence turns must have non-empty string content"):
            build_retrieval_cases([item])

    def test_rejects_duplicate_session_ids_and_partial_evidence_mappings(self):
        duplicate_sessions = {
            "question_id": "q1", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01", "2024/02/01"],
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1", "s1"],
            "haystack_sessions": [
                [{"role": "user", "content": "I moved to Oslo."}],
                [{"role": "user", "content": "I moved to Oslo."}],
            ],
        }
        with self.assertRaisesRegex(ValueError, "session IDs must be non-empty and unique"):
            build_retrieval_cases([duplicate_sessions])

        partial_evidence = {
            "question_id": "q2", "question": "Where did I move?",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "answer_session_ids": ["s1", "s2"], "haystack_session_ids": ["s1"],
            "haystack_sessions": [[{"role": "user", "content": "I moved to Oslo."}]],
        }
        cases, summary = build_retrieval_cases([partial_evidence])
        self.assertEqual(cases, [])
        self.assertEqual(
            summary["skipped_by_reason"]["evidence_not_in_haystack"], 1
        )

    def test_dataset_rows_must_be_objects(self):
        with self.assertRaisesRegex(ValueError, "row 1: expected an object"):
            build_retrieval_cases(["not-an-object"])

    def test_builder_rejects_output_aliasing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dataset.json"
            summary = Path(directory) / "summary.json"
            source.write_text("[]", encoding="utf-8")
            with patch("sys.argv", [
                "build_longmemeval_retrieval_eval",
                "--input", str(source), "--output-cases", str(source),
                "--output-summary", str(summary),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(source.read_text(encoding="utf-8"), "[]")
            self.assertFalse(summary.exists())

    def test_retrieval_metrics_and_rank(self):
        sessions = [
            {"session_id": "a", "text": "I enjoy tea and coffee", "relevant": False},
            {"session_id": "b", "text": "I moved to Oslo last summer", "relevant": True},
        ]
        ranked = rank_sessions("Where did I move to Oslo?", sessions)
        self.assertEqual(ranked[0][1], "b")
        metrics = evaluate([{"question": "Where did I move to Oslo?", "sessions": sessions, "question_type": "multi-session"}])
        self.assertEqual(metrics["hit_rate_at_1"], 1.0)
        self.assertEqual(metrics["mrr"], 1.0)
        bm25 = rank_sessions_bm25("Where did I move to Oslo?", sessions)
        self.assertEqual(bm25[0][1], "b")


if __name__ == "__main__":
    unittest.main()
