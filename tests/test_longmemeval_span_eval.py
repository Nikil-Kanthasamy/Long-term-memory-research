import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.build_longmemeval_span_eval import build_cases, main


class LongMemEvalSpanBuilderTests(unittest.TestCase):
    def test_builder_rejects_invalid_session_and_turn_shapes(self):
        base = {
            "question_id": "q1", "question_type": "single-session-user",
            "question": "Which city?", "answer": "Oslo",
            "question_date": "2024/03/01", "haystack_dates": [],
            "haystack_session_ids": [], "answer_session_ids": [], "haystack_sessions": [],
        }
        with self.assertRaisesRegex(ValueError, "haystack_sessions must be a list"):
            build_cases([{**base, "haystack_sessions": "not-a-list"}])
        with self.assertRaisesRegex(ValueError, "haystack session 1 must be a list"):
            build_cases([{**base, "haystack_sessions": ["not-a-session"], "haystack_dates": ["2024/01/01"], "haystack_session_ids": ["s1"], "answer_session_ids": []}])
        with self.assertRaisesRegex(ValueError, "turn 1 must be an object"):
            build_cases([{**base, "haystack_sessions": [["not-a-turn"]], "haystack_dates": ["2024/01/01"], "haystack_session_ids": ["s1"], "answer_session_ids": []}])

    def test_builder_rejects_non_object_rows_and_duplicate_question_ids(self):
        with self.assertRaisesRegex(ValueError, "row 1: expected an object"):
            build_cases(["bad row"])
        valid = {
            "question_id": "q1", "question_type": "single-session-user",
            "question": "Which city?", "answer": "Oslo",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "haystack_session_ids": ["s1"], "answer_session_ids": ["s1"], "haystack_sessions": [[{
                "role": "user", "content": "I visited Oslo.", "has_answer": True,
            }]],
        }
        with self.assertRaisesRegex(ValueError, "duplicate question_id"):
            build_cases([valid, dict(valid)])

    def test_builder_rejects_output_and_summary_path_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dataset.json"
            summary = root / "summary.json"
            source.write_text("[]", encoding="utf-8")
            with patch("sys.argv", [
                "build_longmemeval_span_eval", "--input", str(source),
                "--output", str(source), "--summary", str(summary),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(source.read_text(encoding="utf-8"), "[]")

    def test_span_builder_rejects_future_and_misaligned_temporal_metadata(self):
        item = {
            "question_id": "q1", "question": "Which city?", "answer": "Oslo",
            "question_date": "2024/03/01 (Fri) 12:00",
            "haystack_dates": ["2024/03/01 (Fri) 12:01"],
            "haystack_session_ids": ["s1"], "answer_session_ids": ["s1"],
            "haystack_sessions": [[{
                "role": "user", "content": "I moved to Oslo.", "has_answer": True,
            }]],
        }
        with self.assertRaisesRegex(ValueError, "cannot be after question_date"):
            build_cases([item])
        item["haystack_dates"] = []
        with self.assertRaisesRegex(ValueError, "align one-to-one"):
            build_cases([item])

    def test_span_builder_requires_session_and_turn_evidence_labels_to_match(self):
        item = {
            "question_id": "q1", "question": "Which city?", "answer": "Oslo",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "haystack_session_ids": ["s1"], "answer_session_ids": ["s2"],
            "haystack_sessions": [[{
                "role": "user", "content": "I moved to Oslo.", "has_answer": True,
            }]],
        }
        with self.assertRaisesRegex(ValueError, "answer_session_ids must refer"):
            build_cases([item])
        item["answer_session_ids"] = ["s1"]
        item["haystack_sessions"][0][0]["has_answer"] = "true"
        with self.assertRaisesRegex(ValueError, "has_answer must be a boolean"):
            build_cases([item])

        item["haystack_sessions"][0][0]["has_answer"] = True
        item["haystack_sessions"][0][0]["content"] = None
        with self.assertRaisesRegex(ValueError, "labeled evidence turns must have non-empty string content"):
            build_cases([item])


    def test_span_builder_rejects_invalid_block_size_and_question_type(self):
        valid = {
            "question_id": "q1", "question_type": "single-session-user",
            "question": "Which city?", "answer": "Oslo",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "haystack_session_ids": ["s1"], "answer_session_ids": ["s1"],
            "haystack_sessions": [[{
                "role": "user", "content": "I visited Oslo.", "has_answer": True,
            }]],
        }
        for block_size in (True, False, 0, -1, 1.5, "128", None):
            with self.subTest(block_size=block_size):
                with self.assertRaisesRegex(ValueError, "block_size must be a positive integer"):
                    build_cases([valid], block_size=block_size)
        for question_type in (None, [], " "):
            with self.subTest(question_type=question_type):
                with self.assertRaisesRegex(ValueError, "question_type must be trimmed"):
                    build_cases([{**valid, "question_type": question_type}])

    def test_uses_only_labeled_turns_and_keeps_exact_answer(self):
        data = [{
            "question_id": "q1",
            "question_type": "single-session-user",
            "question": "Which city was mentioned?",
            "answer": "Oslo",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "haystack_session_ids": ["s1"], "answer_session_ids": ["s1"], "haystack_sessions": [[
                {"role": "user", "content": "I visited Paris.", "has_answer": False},
                {"role": "assistant", "content": "Your trip to Oslo sounded lovely.", "has_answer": True},
            ]],
        }]
        rows, summary = build_cases(data, block_size=128)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["memories"], ["Your trip to Oslo sounded lovely."])
        self.assertEqual(rows[0]["expected_answer"], "Oslo")
        self.assertEqual(summary["eligible_questions"], 1)

    def test_skips_abstention_and_nonliteral_answers(self):
        data = [
            {
                "question_id": "q_abs",
                "question_type": "abstention",
                "question": "What is the secret?",
                "answer": "unknown",
                "haystack_sessions": [],
            },
            {
                "question_id": "q2",
                "question_type": "multi-session",
                "question": "What is the answer?",
                "answer": "New York",
                "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
                "haystack_session_ids": ["s1"], "answer_session_ids": ["s1"], "haystack_sessions": [[
                    {"role": "user", "content": "I moved to NYC.", "has_answer": True},
                ]],
            },
        ]
        rows, summary = build_cases(data, block_size=128)
        self.assertEqual(rows, [])
        self.assertEqual(summary["skipped_by_reason"]["abstention"], 1)
        self.assertEqual(summary["skipped_by_reason"]["answer_not_literal_in_retained_evidence"], 1)

    def test_skips_questions_that_do_not_fit_context(self):
        data = [{
            "question_id": "q3",
            "question_type": "single-session-user",
            "question": "x" * 200,
            "answer": "Oslo",
            "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"],
            "haystack_session_ids": ["s1"], "answer_session_ids": ["s1"], "haystack_sessions": [[
                {"role": "user", "content": "Oslo", "has_answer": True},
            ]],
        }]
        rows, summary = build_cases(data, block_size=128)
        self.assertEqual(rows, [])
        self.assertEqual(summary["skipped_by_reason"]["question_exceeds_context"], 1)


if __name__ == "__main__":
    unittest.main()
