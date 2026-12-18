import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.build_locomo_turn_retrieval_eval import (
    build_locomo_cases,
    paired_summary,
    main,
)
from scripts.build_longmemeval_turn_retrieval_eval import (
    BM25_ABLATION_STOPWORDS,
    BM25_SELECTIVE_STOPWORDS,
    evaluate_turn_retrieval,
    rank_bm25,
    rank_rrf,
)


class LoCoMoRetrievalTests(unittest.TestCase):
    def fixture(self):
        return [{
            "sample_id": "conv-test",
            "conversation": {
                "speaker_a": "Alex",
                "speaker_b": "Sam",
                "session_1": [
                    {"speaker": "Alex", "dia_id": "D1:1", "text": "I enjoy hiking."},
                    {"speaker": "Sam", "dia_id": "D1:2", "text": "I moved to Oslo last spring."},
                ],
                "session_1_date_time": "2023-01-01",
                "session_2": [
                    {"speaker": "Alex", "dia_id": "D2:1", "text": "The weather is sunny."},
                ],
                "session_2_date_time": "2023-02-01",
            },
            "qa": [
                {"question": "Which city did Sam move to?", "answer": "Oslo",
                 "evidence": ["D1:2"], "category": 1},
                {"question": "What happened in an unknown session?", "answer": "unknown",
                 "evidence": ["D9:9"], "category": 3},
                {"question": "Was Sam ever a pilot?", "adversarial_answer": "No",
                 "evidence": [], "category": 5},
                {"question": "When was the weather sunny?", "answer": "February",
                 "evidence": ["D2:1"], "category": 2},
            ],
        }]

    def test_builder_rejects_output_aliasing_input_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "locomo.json"
            source.write_text("[]", encoding="utf-8")
            with patch("sys.argv", [
                "build_locomo_turn_retrieval_eval",
                "--input", str(source), "--output", str(source),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(source.read_text(encoding="utf-8"), "[]")

    def test_builder_rejects_non_object_and_duplicate_sample_rows(self):
        with self.assertRaisesRegex(ValueError, "row 1: expected an object"):
            build_locomo_cases(["not-an-object"])
        rows = self.fixture()
        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            build_locomo_cases([rows[0], dict(rows[0])])

    def test_builder_rejects_non_list_qa_collection(self):
        for qa in (None, {}, "question", 7):
            with self.subTest(qa=qa):
                sample = self.fixture()[0]
                sample["qa"] = qa
                with self.assertRaisesRegex(ValueError, "row 1: qa must be a list"):
                    build_locomo_cases([sample])

    def test_builder_rejects_malformed_or_duplicate_session_entries(self):
        sample = self.fixture()[0]
        sample["conversation"]["session_2"] = "not-a-session"
        with self.assertRaisesRegex(ValueError, "session_2 must be a list of turns"):
            build_locomo_cases([sample])

        sample = self.fixture()[0]
        sample["conversation"]["session_01"] = []
        with self.assertRaisesRegex(ValueError, "invalid or duplicate session number 1"):
            build_locomo_cases([sample])

        sample = self.fixture()[0]
        del sample["conversation"]["session_1_date_time"]
        with self.assertRaisesRegex(ValueError, "session_1_date_time must be a non-empty string"):
            build_locomo_cases([sample])

    def test_builder_rejects_malformed_dialog_turn_records(self):
        sample = self.fixture()[0]
        sample["conversation"]["session_1"][0] = "not-a-turn"
        with self.assertRaisesRegex(ValueError, "turn 1 must be an object"):
            build_locomo_cases([sample])

        sample = self.fixture()[0]
        sample["conversation"]["session_1"][0]["text"] = " "
        with self.assertRaisesRegex(ValueError, "text must be a non-empty string"):
            build_locomo_cases([sample])

        sample = self.fixture()[0]
        sample["conversation"]["session_1"][0]["dia_id"] = True
        with self.assertRaisesRegex(ValueError, "dia_id must be a non-empty"):
            build_locomo_cases([sample])

        sample = self.fixture()[0]
        sample["conversation"]["session_1"][0]["speaker"] = ""
        with self.assertRaisesRegex(ValueError, "speaker must be a non-empty string"):
            build_locomo_cases([sample])

    def test_builder_rejects_duplicate_dialog_ids(self):
        sample = self.fixture()[0]
        sample["conversation"]["session_2"][0]["dia_id"] = "D1:2"
        with self.assertRaisesRegex(ValueError, "duplicate dialog ID 'D1:2'"):
            build_locomo_cases([sample])

    def test_builder_requires_complete_evidence_and_integer_categories(self):
        sample = self.fixture()[0]
        sample["qa"] = [
            {"question": "Which city?", "answer": "Oslo",
             "evidence": ["D1:2", "D9:9"], "category": 1},
            {"question": "Which city?", "answer": "Oslo",
             "evidence": ["D1:2"], "category": "1"},
            {"question": "Which city?", "answer": "Oslo",
             "evidence": ["D1:2"], "category": True},
            {"question": "Which city?", "answer": "Oslo",
             "evidence": ["D1:2"], "category": 0},
            {"question": "Which city?", "answer": "Oslo",
             "evidence": ["D1:2"], "category": 6},
            {"question": "Which city?", "answer": ["Oslo"],
             "evidence": ["D1:2"], "category": 1},
        ]
        cases, summary = build_locomo_cases([sample])
        self.assertEqual(cases, [])
        self.assertEqual(summary["excluded_by_reason"]["evidence_id_not_found"], 1)
        self.assertEqual(summary["excluded_by_reason"]["invalid_category"], 4)
        self.assertEqual(summary["excluded_by_reason"]["invalid_answer"], 1)

    def test_builds_session_turns_and_maps_evidence_ids(self):
        cases, summary = build_locomo_cases(self.fixture())
        self.assertEqual(len(cases), 2)
        self.assertEqual(summary["eligible_questions"], 2)
        self.assertEqual(summary["excluded_by_reason"]["evidence_id_not_found"], 1)
        self.assertEqual(summary["excluded_by_reason"]["abstention_or_adversarial"], 1)
        case = cases[0]
        self.assertEqual(case["question_type"], "single-hop")
        gold = [turn for turn in case["turns"] if turn["relevant"]]
        self.assertEqual([turn["turn_id"] for turn in gold], ["D1:2"])
        self.assertEqual(gold[0]["session_id"], "session_1")
        self.assertEqual(gold[0]["date"], "2023-01-01")
        self.assertEqual(gold[0]["turn_index"], 1)
        later = next(turn for turn in case["turns"] if turn["session_id"] == "session_2")
        self.assertEqual(later["turn_index"], 0)

    def test_frozen_stopword_ablation_is_callable_on_locomo_cases(self):
        cases, _ = build_locomo_cases(self.fixture())
        result = evaluate_turn_retrieval(
            cases,
            lambda question, turns: rank_bm25(
                question, turns, stopwords=BM25_ABLATION_STOPWORDS
            ),
            ks=(1, 3, 5, 10),
        )
        self.assertEqual(result["metrics"]["questions"], 2)
        self.assertGreaterEqual(result["metrics"]["recall_at_5"], 0.0)
        self.assertLessEqual(result["metrics"]["recall_at_5"], 1.0)
        selective = evaluate_turn_retrieval(
            cases,
            lambda question, turns: rank_bm25(
                question, turns, stopwords=BM25_SELECTIVE_STOPWORDS
            ),
            ks=(1, 3, 5, 10),
        )
        self.assertEqual(selective["metrics"]["questions"], 2)
        fused = evaluate_turn_retrieval(cases, rank_rrf, ks=(1, 3, 5, 10))
        self.assertEqual(fused["metrics"]["questions"], 2)

    def test_paired_summary_rejects_mismatched_and_duplicate_question_ids(self):
        row = {
            "question_id": "conversation-1:0",
            "recall_at_5": 0.5, "hit_at_5": 0.5, "mrr": 0.5,
            "recall_at_10": 0.75, "hit_at_10": 1.0,
        }
        with self.assertRaisesRegex(ValueError, "question IDs do not match"):
            paired_summary({"per_question": [row]}, {"per_question": [{**row, "question_id": "conversation-2:0"}]}, resamples=100)
        with self.assertRaisesRegex(ValueError, "duplicate question_id"):
            paired_summary({"per_question": [row, row]}, {"per_question": [row]}, resamples=100)

    def test_paired_summary_rejects_invalid_statistics_and_metrics(self):
        row = {
            "question_id": "conversation-1:0",
            "recall_at_5": 0.5, "hit_at_5": 0.5, "mrr": 0.5,
            "recall_at_10": 0.75, "hit_at_10": 1.0,
        }
        for kwargs, message in (({"seed": True}, "seed must be an integer"), ({"resamples": 99}, "at least 100")):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    paired_summary({"per_question": [row]}, {"per_question": [row]}, **kwargs)
        invalid = {**row, "mrr": float("nan")}
        with self.assertRaisesRegex(ValueError, "finite and in"):
            paired_summary({"per_question": [invalid]}, {"per_question": [invalid]})

    def test_paired_summary_reports_question_level_changes(self):
        cases, _ = build_locomo_cases(self.fixture())
        baseline = evaluate_turn_retrieval(cases, rank_bm25, ks=(1, 3, 5, 10))
        ablation = evaluate_turn_retrieval(
            cases,
            lambda question, turns: rank_bm25(
                question, turns, stopwords=BM25_ABLATION_STOPWORDS
            ),
            ks=(1, 3, 5, 10),
        )
        paired = paired_summary(baseline, ablation, resamples=100)
        self.assertEqual(paired["matched_questions"], 2)
        self.assertIn("improved", paired["metrics"]["recall_at_5"])
        self.assertEqual(len(paired["metrics"]["recall_at_5"]["conversation_cluster_bootstrap_95_ci"]), 2)
        self.assertEqual(paired["conversation_clusters"], 1)


if __name__ == "__main__":
    unittest.main()
