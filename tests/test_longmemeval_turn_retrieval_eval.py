import unittest

from scripts.build_longmemeval_turn_retrieval_eval import (
    BM25_ABLATION_STOPWORDS, BM25_SELECTIVE_STOPWORDS, build_failure_analysis, build_turn_cases, evaluate_turn_retrieval, rank_bm25, rank_jaccard, rank_rrf,
)


class LongMemEvalTurnRetrievalTests(unittest.TestCase):
    def fixture(self):
        return [{
            "question_id": "q1",
            "question_type": "multi-session",
            "question": "Which city did I move to?",
            "question_date": "2024/03/01 12:00",
            "haystack_session_ids": ["s1", "s2"],
            "answer_session_ids": ["s1"],
            "haystack_dates": ["2024/01/01", "2024/02/01"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "I enjoy drinking tea.", "has_answer": False},
                    {"role": "user", "content": "I moved to Oslo last spring.", "has_answer": True},
                ],
                [
                    {"role": "assistant", "content": "Your new apartment sounds nice.", "has_answer": False},
                ],
            ],
        }]

    def test_builds_turn_documents_and_uses_only_explicit_gold_labels(self):
        cases, summary = build_turn_cases(self.fixture())
        self.assertEqual(summary["eligible_questions"], 1)
        self.assertEqual(summary["gold_evidence_turns"], 1)
        self.assertEqual(cases[0]["turns"][1]["turn_id"], "0:1")
        self.assertTrue(cases[0]["turns"][1]["relevant"])
        self.assertFalse(cases[0]["turns"][0]["relevant"])
        self.assertEqual(cases[0]["turns"][1]["session_id"], "s1")

    def test_turn_builder_rejects_invalid_nested_session_and_turn_shapes(self):
        item = self.fixture()[0]
        item["haystack_sessions"] = ["not-a-session"]
        item["haystack_session_ids"] = ["s1"]
        item["haystack_dates"] = ["2024/01/01"]
        with self.assertRaisesRegex(ValueError, "haystack session 1 must be a list"):
            build_turn_cases([item])
        item = self.fixture()[0]
        item["haystack_sessions"] = [["not-a-turn"]]
        item["haystack_session_ids"] = ["s1"]
        item["haystack_dates"] = ["2024/01/01"]
        with self.assertRaisesRegex(ValueError, "turn 1 must be an object"):
            build_turn_cases([item])
        item = self.fixture()[0]
        item["haystack_dates"] = "not-a-list"
        with self.assertRaisesRegex(ValueError, "haystack_dates must be a list"):
            build_turn_cases([item])

    def test_turn_builder_rejects_invalid_question_type(self):
        for question_type in (None, [], " "):
            with self.subTest(question_type=question_type):
                item = {**self.fixture()[0], "question_type": question_type}
                with self.assertRaisesRegex(ValueError, "question_type must be trimmed"):
                    build_turn_cases([item])

    def test_turn_builder_rejects_invalid_and_duplicate_question_ids(self):
        valid = self.fixture()[0]
        with self.assertRaisesRegex(ValueError, "expected an object"):
            build_turn_cases(["bad-row"])
        with self.assertRaisesRegex(ValueError, "question_id must be a non-empty"):
            build_turn_cases([{**valid, "question_id": " "}])
        with self.assertRaisesRegex(ValueError, "duplicate question_id"):
            build_turn_cases([valid, dict(valid)])

    def test_turn_builder_rejects_missing_or_misaligned_temporal_metadata(self):
        item = self.fixture()[0]
        del item["question_date"]
        with self.assertRaisesRegex(ValueError, "question_date must be a non-empty string"):
            build_turn_cases([item])

        item = self.fixture()[0]
        item["haystack_dates"] = ["2024/01/01"]
        with self.assertRaisesRegex(ValueError, "haystack_dates must align one-to-one"):
            build_turn_cases([item])

        item = self.fixture()[0]
        item["haystack_dates"] = ["2024/01/01", " "]
        with self.assertRaisesRegex(ValueError, "every haystack_dates entry"):
            build_turn_cases([item])

    def test_turn_builder_rejects_unparseable_dates_and_reports_future_session_dates(self):
        item = self.fixture()[0]
        item["haystack_dates"] = ["not-a-date", "2024/02/01"]
        with self.assertRaisesRegex(ValueError, "haystack_dates\\[0\\] has an unsupported date format"):
            build_turn_cases([item])

        item = self.fixture()[0]
        item["haystack_dates"] = ["2024/01/01", "2024/04/01"]
        item["answer_session_ids"] = ["s1", "s2"]
        item["haystack_sessions"][1][0]["has_answer"] = True
        cases, summary = build_turn_cases([item])
        self.assertEqual(summary["questions_with_future_session_dates"], 1)
        self.assertEqual(summary["future_dated_session_occurrences"], 1)
        self.assertEqual(summary["future_dated_labeled_evidence_turns"], 1)
        self.assertEqual(cases[0]["gold_turn_count"], 2)
        self.assertEqual(cases[0]["turns"][-1]["date"], "2024/04/01")

    def test_turn_builder_accepts_documented_weekday_and_iso_date_formats(self):
        item = self.fixture()[0]
        item["question_date"] = "2024/03/01 (Fri) 12:00"
        item["haystack_dates"] = [
            "2024/01/01 (Mon) 09:30",
            "2024-02-01T10:00:00Z",
        ]
        cases, _ = build_turn_cases([item])
        self.assertEqual(len(cases), 1)

        item["haystack_dates"] = [
            "2024/01/01 (Mon) 09:30",
            "2024/03/01 (Fri) 12:01",
        ]
        cases, summary = build_turn_cases([item])
        self.assertEqual(len(cases), 1)
        self.assertEqual(summary["questions_with_future_session_dates"], 1)
        self.assertEqual(summary["future_dated_session_occurrences"], 1)

    def test_turn_builder_reports_session_level_annotation_mismatches_but_uses_turn_labels(self):
        item = self.fixture()[0]
        item["answer_session_ids"] = ["s2"]
        cases, summary = build_turn_cases([item])
        self.assertEqual(summary["session_level_annotation_mismatch_questions"], 1)
        self.assertEqual(summary["answer_session_ids_without_turn_labels"], 1)
        self.assertEqual(summary["turn_label_sessions_missing_from_answer_session_ids"], 1)
        self.assertEqual(cases[0]["gold_turn_count"], 1)
        self.assertTrue(cases[0]["turns"][1]["relevant"])

        item = self.fixture()[0]
        item["haystack_sessions"][0][1]["has_answer"] = "true"
        with self.assertRaisesRegex(ValueError, "has_answer must be a boolean"):
            build_turn_cases([item])

        item = self.fixture()[0]
        item["haystack_sessions"][0][1]["content"] = " "
        with self.assertRaisesRegex(ValueError, "labeled evidence turns must have non-empty string content"):
            build_turn_cases([item])


    def test_turn_builder_rejects_malformed_non_evidence_turn_text(self):
        item = self.fixture()[0]
        item["haystack_sessions"][0][0]["content"] = 17
        with self.assertRaisesRegex(ValueError, "content must be text"):
            build_turn_cases([item])

        item = self.fixture()[0]
        item["haystack_sessions"][0][0]["role"] = []
        with self.assertRaisesRegex(ValueError, "role must be trimmed, non-empty text"):
            build_turn_cases([item])

    def test_turn_cases_preserve_question_date(self):
        cases, _ = build_turn_cases(self.fixture())
        self.assertEqual(cases[0]["question_date"], "2024/03/01 12:00")
        self.assertEqual(
            [turn["date"] for turn in cases[0]["turns"]],
            ["2024/01/01", "2024/01/01", "2024/02/01"],
        )

    def test_turn_builder_preserves_duplicate_source_session_ids_as_distinct_occurrences(self):
        item = self.fixture()[0]
        item["haystack_session_ids"] = ["s1", "s1"]
        cases, summary = build_turn_cases([item])
        self.assertEqual(summary["questions_with_duplicate_session_ids"], 1)
        self.assertEqual(summary["duplicate_session_id_occurrences"], 1)
        self.assertEqual(
            [(turn["turn_id"], turn["session_index"], turn["session_id"], turn["relevant"])
             for turn in cases[0]["turns"]],
            [("0:0", 0, "s1", False), ("0:1", 0, "s1", True), ("1:0", 1, "s1", False)],
        )
        self.assertEqual(cases[0]["gold_turn_count"], 1)

    def test_abstentions_and_unlabeled_questions_are_accounted_for(self):
        data = self.fixture() + [{
            "question_id": "q2_abs", "question": "Unknown?", "haystack_sessions": [],
            "haystack_session_ids": [], "answer_session_ids": [],
        }, {
            "question_id": "q3", "question": "What color?", "question_date": "2024/03/01", "haystack_dates": ["2024/01/01"], "haystack_session_ids": ["s3"], "answer_session_ids": [],
            "haystack_sessions": [[{"role": "user", "content": "The sky is blue.", "has_answer": False}]],
        }]
        cases, summary = build_turn_cases(data)
        self.assertEqual(len(cases), 1)
        self.assertEqual(summary["abstention_questions"], 1)
        self.assertEqual(summary["skipped_by_reason"]["no_labeled_evidence_turn"], 1)
        self.assertEqual(summary["answerable_questions"], 2)

    def test_failure_analysis_includes_rank_buckets_and_readable_gold_context(self):
        cases, _ = build_turn_cases(self.fixture())
        result = evaluate_turn_retrieval(cases, rank_bm25, ks=(1, 3, 5))
        analysis = build_failure_analysis(cases, result)
        self.assertEqual(analysis["rank_of_first_gold_turn"]["rank_1"], 1)
        self.assertEqual(analysis["rank_of_first_gold_turn"]["not_retrieved"], 0)
        example = analysis["worst_examples"][0]
        self.assertEqual(example["question_id"], "q1")
        self.assertIn("Oslo", example["gold_turns"][0]["text"])
        self.assertIn("text", example["top_ranked_turns"][0])

    def test_bm25_length_normalization_parameter_changes_ranking(self):
        turns = [
            {"turn_id": "0:0", "text": "apple " + "filler " * 100, "relevant": False},
            {"turn_id": "0:1", "text": "apple", "relevant": True},
        ]
        without_length_normalization = rank_bm25("apple", turns, b=0.0)
        with_length_normalization = rank_bm25("apple", turns, b=1.0)
        self.assertEqual(without_length_normalization[0][1], "0:0")
        self.assertEqual(with_length_normalization[0][1], "0:1")


    def test_stopword_ablation_is_explicit_and_does_not_change_default_bm25(self):
        turns = [
            {"turn_id": "0:0", "text": "what was the location of the museum", "relevant": False},
            {"turn_id": "0:1", "text": "museum", "relevant": True},
        ]
        baseline = rank_bm25("what was the museum", turns)
        explicit_default = rank_bm25("what was the museum", turns, stopwords=frozenset())
        ablated = rank_bm25(
            "what was the museum", turns, stopwords=BM25_ABLATION_STOPWORDS
        )
        self.assertEqual(baseline, explicit_default)
        self.assertIn("what", BM25_ABLATION_STOPWORDS)
        self.assertNotIn("museum", BM25_ABLATION_STOPWORDS)
        self.assertEqual(len(ablated), 2)

        selective = rank_bm25(
            "what did I move to Oslo?",
            [{"turn_id": "0:0", "text": "I moved to Oslo in spring.", "relevant": True}],
            stopwords=BM25_SELECTIVE_STOPWORDS,
        )
        self.assertEqual(
            BM25_SELECTIVE_STOPWORDS, frozenset({"a", "an", "the", "and", "or"})
        )
        self.assertNotIn("what", BM25_SELECTIVE_STOPWORDS)
        self.assertNotIn("did", BM25_SELECTIVE_STOPWORDS)
        self.assertNotIn("to", BM25_SELECTIVE_STOPWORDS)
        self.assertEqual(len(selective), 1)

    def test_rrf_fuses_bm25_and_jaccard_and_keeps_all_turns(self):
        turns = [
            {"turn_id": "0:0", "text": "alpha beta", "relevant": False},
            {"turn_id": "0:1", "text": "alpha", "relevant": True},
            {"turn_id": "0:2", "text": "beta", "relevant": False},
        ]
        ranked = rank_rrf("alpha beta", turns)
        self.assertEqual({row[1] for row in ranked}, {"0:0", "0:1", "0:2"})
        self.assertEqual(
            {row[1]: row[2] for row in ranked},
            {"0:0": False, "0:1": True, "0:2": False},
        )
        with self.assertRaises(ValueError):
            rank_rrf("alpha", turns, k=0)

    def test_retrieval_ranks_gold_turn_and_reports_recall(self):
        cases, _ = build_turn_cases(self.fixture())
        for ranker in (rank_jaccard, rank_bm25):
            result = evaluate_turn_retrieval(cases, ranker, ks=(1, 3))
            self.assertEqual(result["metrics"]["recall_at_1"], 1.0)
            self.assertEqual(result["metrics"]["mrr"], 1.0)
            self.assertEqual(result["per_question"][0]["top_results"][0]["relevant"], True)


if __name__ == "__main__":
    unittest.main()
