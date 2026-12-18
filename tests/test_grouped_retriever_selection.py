import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_grouped_retriever_selection import evaluate, fold_for, group_id, main, load_rows


class GroupedRetrieverSelectionTests(unittest.TestCase):
    def test_report_output_cannot_overwrite_input_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            locomo = Path(directory) / "locomo.json"
            pragma = Path(directory) / "pragma.json"
            locomo.write_text("keep\\n", encoding="utf-8")
            pragma.write_text("{}\\n", encoding="utf-8")
            with patch("sys.argv", [
                "evaluate_grouped_retriever_selection",
                "--locomo-artifact", str(locomo),
                "--pragma-artifact", str(pragma), "--output", str(locomo),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(locomo.read_text(encoding="utf-8"), "keep\\n")


    def test_group_id_keeps_all_queries_for_one_cluster_together(self):
        self.assertEqual(group_id("conv-26:0", "locomo"), "conv-26")
        self.assertEqual(
            group_id("user-hash:type4", "pragma"),
            "user-hash",
        )

    def test_fold_assignment_is_deterministic(self):
        self.assertEqual(fold_for("conversation-1", 5), fold_for("conversation-1", 5))
        self.assertGreaterEqual(fold_for("conversation-1", 5), 0)
        self.assertLess(fold_for("conversation-1", 5), 5)

    def test_rejects_malformed_grouped_selection_artifacts(self):
        cases = [
            ([], "artifact must be a JSON object"),
            ({}, "per_question must be a JSON object"),
            ({"per_question": {"bm25": {}, "rrf_bm25_jaccard": []}}, "BM25 rows must be a list"),
            ({"per_question": {"bm25": [None], "rrf_bm25_jaccard": []}}, "BM25 row 0 must be a JSON object"),
            ({"per_question": {"bm25": [{"question_id": "x:1"}], "rrf_bm25_jaccard": []}}, "metric recall_at_5"),
            ({"per_question": {"bm25": [
                {"question_id": "x:1", **{m: 0.5 for m in ("recall_at_5", "hit_at_5", "mrr", "recall_at_10", "hit_at_10")}},
                {"question_id": "x:1", **{m: 0.5 for m in ("recall_at_5", "hit_at_5", "mrr", "recall_at_10", "hit_at_10")}},
            ], "rrf_bm25_jaccard": []}}, "duplicate question_id"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "malformed.json"
            for payload, message in cases:
                with self.subTest(message=message):
                    artifact.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_rows(artifact)

    def test_rejects_invalid_metric_values(self):
        from evaluate_grouped_retriever_selection import load_rows
        metrics = ("recall_at_5", "hit_at_5", "mrr", "recall_at_10", "hit_at_10")
        for value in (True, float("nan"), float("inf"), -0.1, 1.1, "0.5"):
            row = {"question_id": "g:1", **{metric: 0.5 for metric in metrics}}
            row["mrr"] = value
            payload = {"per_question": {"bm25": [row], "rrf_bm25_jaccard": [
                {"question_id": "g:1", **{metric: 0.5 for metric in metrics}}
            ]}}
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                artifact = Path(directory) / "bad.json"
                artifact.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "finite and in \\[0, 1\\]"):
                    load_rows(artifact)

    def test_rejects_non_monotonic_recall_and_hit_metrics(self):
        metrics = ("recall_at_5", "hit_at_5", "mrr", "recall_at_10", "hit_at_10")
        for changed, message in (("recall_at_5", "recall_at_5 cannot exceed"), ("hit_at_5", "hit_at_5 cannot exceed")):
            row = {"question_id": "g:1", **{metric: 0.5 for metric in metrics}}
            row[changed] = 0.75
            payload = {"per_question": {"bm25": [row], "rrf_bm25_jaccard": [
                {"question_id": "g:1", **{metric: 0.5 for metric in metrics}}
            ]}}
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                artifact = Path(directory) / "bad.json"
                artifact.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_rows(artifact)

    def test_rejects_invalid_fold_count_and_question_identity(self):
        for folds in (True, 1, 2.5, "5"):
            with self.subTest(folds=folds):
                with self.assertRaisesRegex(ValueError, "folds must be an integer"):
                    fold_for("group", folds)
        for qid in ("", " group:1", ":1", "group:"):
            with self.subTest(qid=qid):
                with self.assertRaisesRegex(ValueError, "Cannot extract cluster"):
                    group_id(qid, "locomo")

    def test_policy_selects_using_training_groups_and_scores_held_out_groups(self):
        folds = 3
        groups = []
        fold_ids = set()
        candidate = 0
        while len(fold_ids) < folds:
            group = f"user-{candidate}"
            assigned = fold_for(group, folds)
            if assigned not in fold_ids:
                groups.append(group)
                fold_ids.add(assigned)
            candidate += 1

        baseline_rows = []
        rrf_rows = []
        for group in groups:
            for query_type in ("type1", "type2"):
                qid = f"{group}:{query_type}"
                baseline_rows.append({
                    "question_id": qid,
                    "recall_at_5": 0.25,
                    "hit_at_5": 0.5,
                    "mrr": 0.2,
                    "recall_at_10": 0.5,
                    "hit_at_10": 0.75,
                })
                rrf_rows.append({
                    "question_id": qid,
                    "recall_at_5": 0.75,
                    "hit_at_5": 1.0,
                    "mrr": 0.6,
                    "recall_at_10": 1.0,
                    "hit_at_10": 1.0,
                })

        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "fixture.json"
            artifact.write_text(json.dumps({
                "per_question": {
                    "bm25": baseline_rows,
                    "rrf_bm25_jaccard": rrf_rows,
                }
            }), encoding="utf-8")
            result = evaluate(artifact, "synthetic", folds)

        self.assertEqual(result["independent_groups"], len(groups))
        self.assertEqual(len(result["fold_decisions"]), folds)
        self.assertTrue(all(x["selected_arm"] == "rrf" for x in result["fold_decisions"]))
        self.assertAlmostEqual(result["metrics"]["recall_at_5"]["grouped_oof_policy"], 0.75)
        self.assertAlmostEqual(result["metrics"]["recall_at_5"]["change"], 0.5)

    def test_three_groups_are_balanced_even_when_hash_modulo_collides(self):
        metrics = {
            "recall_at_5": 0.5, "hit_at_5": 0.5, "mrr": 0.5,
            "recall_at_10": 0.75, "hit_at_10": 0.75,
        }
        baseline = []
        rrf = []
        for group in ("alpha", "beta", "gamma"):
            for arm, rows in (("bm25", baseline), ("rrf", rrf)):
                rows.append({"question_id": f"{group}:q1", **metrics})
        # Under the previous hash-modulo scheme these groups mapped to folds
        # 1, 2, and 2, leaving fold 0 empty despite 3 groups for 3 folds.
        self.assertEqual({fold_for(g, 3) for g in ("alpha", "beta", "gamma")}, {1, 2})
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "grouped.json"
            artifact.write_text(json.dumps({"per_question": {
                "bm25": baseline, "rrf_bm25_jaccard": rrf,
            }}), encoding="utf-8")
            result = evaluate(artifact, "synthetic", folds=3)
        self.assertEqual(
            [decision["held_out_groups"] for decision in result["fold_decisions"]],
            [1, 1, 1],
        )


if __name__ == "__main__":
    unittest.main()
