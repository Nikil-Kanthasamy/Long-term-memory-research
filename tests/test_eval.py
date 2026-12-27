import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

from src.ltm.eval import evaluate_cases, load_cases, score_ranking
from src.ltm.store import MemoryStore


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(str(Path(self.tmp.name) / "eval.sqlite3"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_ranking_metrics(self):
        scores = score_ranking([8, 4, 2], [4, 2], k=3)
        self.assertAlmostEqual(scores["precision_at_k"], 2 / 3)
        self.assertEqual(scores["recall_at_k"], 1.0)
        self.assertEqual(scores["reciprocal_rank"], 0.5)

    def test_ranking_cutoff_must_be_positive_integer(self):
        for value in (0, -1, 1.5, True, "5"):
            with self.subTest(k=value):
                with self.assertRaisesRegex(ValueError, "k must be a positive integer"):
                    score_ranking([1], [1], k=value)
                with self.assertRaisesRegex(ValueError, "k must be a positive integer"):
                    evaluate_cases(self.store, [], user_id="alice", mode="lexical", k=value)

    def test_evaluation_rejects_non_string_modes_before_callbacks(self):
        embed = Mock()
        for mode in (None, [], {}, 1):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "mode must be lexical"):
                    evaluate_cases(
                        self.store, [{"query": "query"}], user_id="alice",
                        mode=mode, embed_fn=embed,
                    )
        embed.assert_not_called()

    def test_evaluation_rejects_malformed_cases_before_embedding_or_store_access(self):
        embed = Mock()
        invalid_cases = (
            None,
            [],
            {"query": None},
            {"query": "   "},
            {"query": "valid", "user_id": 7},
            {"query": "valid", "user_id": None},
            {"query": "valid", "relevant_memory_ids": [True]},
            {"query": "valid", "relevant_memory_ids": ["1"]},
        )
        for case in invalid_cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    evaluate_cases(
                        self.store, [case], user_id="alice", mode="semantic",
                        embed_fn=embed,
                    )
        embed.assert_not_called()

    def test_evaluation_rejects_invalid_user_scope_before_callbacks(self):
        embed = Mock()
        for user_id in (None, "", "   ", 7, False):
            with self.subTest(user_id=user_id):
                with self.assertRaisesRegex(ValueError, "user_id must be a non-empty string"):
                    evaluate_cases(
                        self.store, [], user_id=user_id, mode="semantic",
                        embed_fn=embed,
                    )
        embed.assert_not_called()

    def test_ranking_ids_must_be_positive_integers(self):
        for ranked, relevant in (([True], [1]), ([1.5], [1]), ([1], ["1"]), ([1], [False])):
            with self.subTest(ranked=ranked, relevant=relevant):
                with self.assertRaises(ValueError):
                    score_ranking(ranked, relevant)

    def test_load_cases_preserves_optional_user_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(
                '[{"query": "PyTorch", "relevant_memory_ids": []}]',
                encoding="utf-8",
            )
            cases = load_cases(path)
            self.assertNotIn("user_id", cases[0])
            report = evaluate_cases(
                self.store, cases, user_id="alice", mode="lexical"
            )
            self.assertEqual(report["cases"], 1)

    def test_lexical_evaluation(self):
        relevant = self.store.add_memory("alice", "Uses PyTorch for vision training")
        self.store.add_memory("alice", "Prefers concise written explanations")
        report = evaluate_cases(
            self.store,
            [{"query": "PyTorch vision", "relevant_memory_ids": [relevant]}],
            user_id="alice",
            mode="lexical",
            k=1,
        )
        self.assertEqual(report["cases"], 1)
        self.assertEqual(report["metrics"]["recall_at_k"], 1.0)
        self.assertEqual(report["results"][0]["retrieved_ids"], [relevant])

    def test_evaluation_uses_explicit_embedding_model_identity(self):
        first = self.store.add_memory(
            "alice", "Vector fact A", embedding=[1.0, 0.0],
            embedding_model="model-a",
        )
        self.store.add_memory(
            "alice", "Vector fact B", embedding=[0.0, 1.0],
            embedding_model="model-b",
        )
        report = evaluate_cases(
            self.store,
            [{"query": "unrelated", "relevant_memory_ids": [first]}],
            user_id="alice", mode="semantic", k=1,
            embed_fn=lambda _: [1.0, 0.0], embedding_model="model-a",
        )
        self.assertEqual(report["results"][0]["retrieved_ids"], [first])

    def test_importance_does_not_rescue_zero_overlap(self):
        self.store.add_memory("alice", "A completely unrelated gardening fact", importance=1.0)
        self.assertEqual(self.store.search("alice", "quantum computing", mode="lexical"), [])

    def test_evaluation_aggregates_exclude_cases_without_gold_evidence(self):
        memory_id = self.store.add_memory("alice", "Uses PyTorch for vision training")
        report = evaluate_cases(
            self.store,
            [
                {"query": "PyTorch vision training", "relevant_memory_ids": [memory_id]},
                {"query": "Unannotated question", "relevant_memory_ids": []},
            ],
            user_id="alice", mode="lexical", k=1,
        )
        self.assertEqual(report["cases"], 2)
        self.assertEqual(report["cases_with_gold_evidence"], 1)
        self.assertEqual(report["no_gold_evidence_cases"], 1)
        self.assertEqual(report["metrics"]["recall_at_k"], 1.0)
        self.assertIsNone(report["results"][1]["recall_at_k"])

    def test_semantic_mode_requires_embedding(self):
        self.store.add_memory("alice", "Uses PyTorch")
        with self.assertRaises(ValueError):
            self.store.search("alice", "framework", mode="semantic")

    def test_empty_relevant_set_is_abstention_safe(self):
        scores = score_ranking([1, 2], [], k=2)
        self.assertIsNone(scores["precision_at_k"])
        self.assertIsNone(scores["recall_at_k"])
        self.assertIsNone(scores["reciprocal_rank"])
        self.assertTrue(scores["no_gold_evidence"])


if __name__ == "__main__":
    unittest.main()
