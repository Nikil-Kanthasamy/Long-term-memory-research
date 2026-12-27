import json
import os
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_memoryagentbench as score_module
from score_memoryagentbench import (
    normalize_answer, parse_output, score_prediction, score,
    build_scoring_provenance, validate_reader_manifest, apply_reader_scope, write_json_atomic,
    main,
)


class MemoryAgentBenchScoringTests(unittest.TestCase):
    def test_atomic_report_writer_refuses_existing_output_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text('{"keep": true}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_json_atomic(path, {"replace": True}, overwrite=False)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"keep": True})

    def test_report_output_cannot_overwrite_reader_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.jsonl"
            predictions = root / "predictions.jsonl"
            manifest = root / "reader-manifest.json"
            prepared.write_text("{}\\n", encoding="utf-8")
            predictions.write_text("{}\\n", encoding="utf-8")
            manifest.write_text("{}\\n", encoding="utf-8")
            with patch("sys.argv", [
                "score_memoryagentbench", "--prepared", str(prepared),
                "--predictions", str(predictions), "--manifest", str(manifest),
                "--output", str(manifest),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(manifest.read_text(encoding="utf-8"), "{}\\n")

    def test_paired_scores_cannot_overwrite_reader_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.jsonl"
            predictions = root / "predictions.jsonl"
            manifest = root / "reader-manifest.json"
            report = root / "report.json"
            prepared.write_text("{}\\n", encoding="utf-8")
            predictions.write_text("{}\\n", encoding="utf-8")
            manifest.write_text("{}\\n", encoding="utf-8")
            with patch("sys.argv", [
                "score_memoryagentbench", "--prepared", str(prepared),
                "--predictions", str(predictions), "--manifest", str(manifest),
                "--output", str(report), "--paired-scores-output", str(manifest),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(manifest.read_text(encoding="utf-8"), "{}\\n")

    def test_outputs_cannot_overwrite_prepared_provenance_manifest(self):
        for output_kind in ("report", "paired-scores"):
            with self.subTest(output_kind=output_kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                prepared = root / "prepared.jsonl"
                predictions = root / "predictions.jsonl"
                prepared_manifest = Path(str(prepared) + ".manifest.json")
                reader_manifest = Path(str(predictions) + ".manifest.json")
                report = root / "report.json"
                prepared.write_text("{}\\n", encoding="utf-8")
                predictions.write_text("{}\\n", encoding="utf-8")
                prepared_manifest.write_text('{"artifact_type":"prepared"}\\n', encoding="utf-8")
                reader_manifest.write_text("{}\\n", encoding="utf-8")
                target = prepared_manifest if output_kind == "report" else prepared_manifest
                arguments = [
                    "score_memoryagentbench", "--prepared", str(prepared),
                    "--predictions", str(predictions), "--manifest", str(reader_manifest),
                    "--output", str(target if output_kind == "report" else report),
                ]
                if output_kind == "paired-scores":
                    arguments.extend(["--paired-scores-output", str(target)])
                with patch("sys.argv", arguments):
                    with self.assertRaises(SystemExit):
                        main()
                self.assertEqual(
                    prepared_manifest.read_text(encoding="utf-8"),
                    '{"artifact_type":"prepared"}\\n',
                )

    def test_normalization_matches_official_article_punctuation_rule(self):
        self.assertEqual(normalize_answer("The cat, is here!"), "cat is here")

    def test_answer_parser_uses_first_line(self):
        self.assertEqual(parse_output("Answer: Paris\nExplanation: France"), "Paris")
        self.assertEqual(parse_output("Paris\nMore text"), "Paris")

    def test_scorer_requires_collection_inputs_before_iteration(self):
        for prepared, predictions, message in (
            (None, [], "prepared_rows must be a list or tuple"),
            ({}, [], "prepared_rows must be a list or tuple"),
            ([], None, "prediction_rows must be a list or tuple"),
            ([], {}, "prediction_rows must be a list or tuple"),
        ):
            with self.subTest(prepared=prepared, predictions=predictions):
                with self.assertRaisesRegex(ValueError, message):
                    score(prepared, predictions)

    def test_prepared_scoring_contexts_reject_malformed_rows(self):
        malformed = (
            ([None], "expected an object"),
            ([{"split": "A", "source": "s", "context_index": 0}], "qa_pairs must be a list"),
            ([{"split": "A", "source": "s", "context_index": True, "qa_pairs": []}], "context_index must be a non-negative integer"),
            ([{"split": "A", "source": "s", "context_index": 0, "qa_pairs": [None]}], "expected an object with answers"),
        )
        for rows, message in malformed:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    score(rows, [], resamples=10)

    def test_bootstrap_arguments_require_integer_values(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        for invalid in (True, 0, -1, 1.5, "10", None):
            with self.subTest(resamples=invalid):
                with self.assertRaisesRegex(ValueError, "resamples must be positive"):
                    score(prepared, [], resamples=invalid)
        for invalid in (True, 1.5, "10", None):
            with self.subTest(seed=invalid):
                with self.assertRaisesRegex(ValueError, "seed must be an integer"):
                    score(prepared, [], seed=invalid, resamples=10)

    def test_scorer_boolean_options_require_boolean_values(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        for field in ("allow_partial", "overwrite"):
            for invalid in (0, 1, "false", None):
                with self.subTest(field=field, value=invalid):
                    with self.assertRaisesRegex(ValueError, field + " must be a boolean"):
                        score(prepared, [], resamples=10, **{field: invalid})

    def test_empty_prepared_benchmark_is_not_reported_as_complete(self):
        with self.assertRaisesRegex(ValueError, "contains no questions"):
            score([], [], resamples=10)

    def test_prediction_indices_must_be_non_negative_integers(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        for field, value in (
            ("context_index", True), ("context_index", 0.5),
            ("context_index", "0"), ("question_index", True),
            ("question_index", 0.5), ("question_index", "0"),
            ("context_index", -1), ("question_index", -1),
        ):
            prediction = {
                "split": "Accurate_Retrieval", "source": "eventqa_full",
                "context_index": 0, "question_index": 0,
                "condition": "oracle", "prediction": "Answer: Paris",
            }
            prediction[field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, "non-negative integers"):
                    score(prepared, [prediction], allow_partial=True, resamples=10)

    def test_official_substring_and_exact_metrics(self):
        result = score_prediction("Answer: The red fox is here.", ["red fox", "wolf"])
        self.assertEqual(result, {"exact_match": 0, "substring_exact_match": 1})

    def test_scalar_answer_alias_matches_official_single_string_format(self):
        self.assertEqual(
            score_prediction("Answer: Paris", "Paris"),
            {"exact_match": 1, "substring_exact_match": 1},
        )

    def test_nested_answer_aliases_are_flattened_and_maximized(self):
        self.assertEqual(
            score_prediction("Answer: New York", [["London"], ["New York", "NYC"]]),
            {"exact_match": 1, "substring_exact_match": 1},
        )

    def test_ascii_punctuation_and_article_normalization_match_upstream(self):
        self.assertEqual(normalize_answer("The cat's (small) dog!"), "cats small dog")
        self.assertEqual(normalize_answer("A café — in the city."), "café — in city")

    def test_substring_metric_is_directional_and_uses_normalized_gold(self):
        self.assertEqual(
            score_prediction("Answer: The red fox is here.", ["red fox"]),
            {"exact_match": 0, "substring_exact_match": 1},
        )
        self.assertEqual(
            score_prediction("Answer: fox", ["red fox"]),
            {"exact_match": 0, "substring_exact_match": 0},
        )

    def test_rejects_non_string_nested_answer_aliases(self):
        with self.assertRaisesRegex(ValueError, "contain only strings"):
            score_prediction("Answer: Paris", [["Paris", None]])

    def test_nested_answer_aliases_preserve_order(self):
        self.assertEqual(
            score_module._aliases([["London"], ["New York", "NYC"], "Paris"]),
            ["London", "New York", "NYC", "Paris"],
        )

    def test_deeply_nested_answer_aliases_do_not_use_python_recursion(self):
        aliases = "Paris"
        for _ in range(1500):
            aliases = [aliases]
        self.assertEqual(
            score_prediction("Answer: Paris", aliases),
            {"exact_match": 1, "substring_exact_match": 1},
        )

    def test_rejects_empty_answer_aliases(self):
        with self.assertRaisesRegex(ValueError, "non-empty normalized"):
            score_prediction("Answer: anything", ["", "!!!"])

    def test_scores_conditions_and_context_group_bootstrap(self):
        prepared = [{
            "split": "Accurate_Retrieval",
            "source": "eventqa_full",
            "context_index": 0,
            "qa_pairs": [
                {"answers": ["Paris"]},
                {"answers": ["London"]},
            ],
        }, {
            "split": "Accurate_Retrieval",
            "source": "eventqa_full",
            "context_index": 1,
            "qa_pairs": [{"answers": ["Rome"]}],
        }]
        predictions = [
            {"split": "Accurate_Retrieval", "context_index": 0, "question_index": 0, "condition": "oracle", "prediction": "Answer: Paris"},
            {"split": "Accurate_Retrieval", "context_index": 0, "question_index": 1, "condition": "oracle", "prediction": "Answer: London"},
            {"split": "Accurate_Retrieval", "context_index": 1, "question_index": 0, "condition": "oracle", "prediction": "Answer: Rome"},
            {"split": "Accurate_Retrieval", "context_index": 0, "question_index": 0, "condition": "bm25", "prediction": "Answer: Paris"},
            {"split": "Accurate_Retrieval", "context_index": 0, "question_index": 1, "condition": "bm25", "prediction": "Answer: no idea"},
            {"split": "Accurate_Retrieval", "context_index": 1, "question_index": 0, "condition": "bm25", "prediction": "Answer: Rome"},
        ]
        report = score(prepared, predictions, seed=7, resamples=100)
        self.assertEqual(report["questions_scored"], 3)
        self.assertEqual(report["contexts_scored"], 2)
        self.assertEqual(report["conditions"]["oracle"]["substring_exact_match"]["mean"], 1.0)
        self.assertAlmostEqual(report["conditions"]["bm25"]["substring_exact_match"]["mean"], 2 / 3)
        self.assertIn("bm25_minus_oracle", report["paired_differences"])

    def test_context_bootstrap_keeps_split_boundaries(self):
        prepared = [
            {"split": "A", "source": "eventqa", "context_index": 0,
             "qa_pairs": [{"answers": ["same"]}]},
            {"split": "B", "source": "eventqa", "context_index": 0,
             "qa_pairs": [{"answers": ["same"]}]},
        ]
        predictions = []
        for split in ("A", "B"):
            for condition in ("oracle", "bm25"):
                predictions.append({
                    "split": split, "context_index": 0, "question_index": 0,
                    "condition": condition, "prediction": "Answer: same",
                })
        report = score(prepared, predictions, seed=4, resamples=100)
        self.assertEqual(report["contexts_scored"], 2)
        self.assertEqual(report["conditions"]["oracle"]["contexts"], 2)

    def test_scoring_provenance_binds_inputs_scorer_and_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            predictions = Path(directory) / "predictions.jsonl"
            scorer = Path(directory) / "scorer.py"
            prepared.write_text('{"gold":"private"}\\n', encoding="utf-8")
            predictions.write_text('{"prediction":"private"}\\n', encoding="utf-8")
            scorer.write_text("score = True\\n", encoding="utf-8")
            provenance = build_scoring_provenance(
                prepared, predictions, scorer, 19, 500, True
            )
            self.assertEqual(provenance["schema_version"], 1)
            self.assertEqual(len(provenance["inputs"]["prepared_jsonl_sha256"]), 64)
            self.assertEqual(len(provenance["inputs"]["predictions_jsonl_sha256"]), 64)
            self.assertEqual(len(provenance["scorer"]["sha256"]), 64)
            self.assertEqual(provenance["statistics"]["bootstrap_seed"], 19)
            self.assertEqual(provenance["statistics"]["bootstrap_resamples"], 500)
            self.assertTrue(provenance["statistics"]["allow_partial"])
            self.assertEqual(provenance["scorer"]["primary_metric"], "substring_exact_match")
            self.assertNotIn("private", json.dumps(provenance))
            prepared.write_text('{"gold":"changed"}\\n', encoding="utf-8")
            changed = build_scoring_provenance(
                prepared, predictions, scorer, 19, 500, True
            )
            self.assertNotEqual(
                provenance["inputs"]["prepared_jsonl_sha256"],
                changed["inputs"]["prepared_jsonl_sha256"],
            )

    @unittest.skipUnless(os.name == "posix", "directory fsync is POSIX-specific")
    def test_score_report_writer_fsyncs_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "report.json"
            with patch("score_memoryagentbench.fsync_directory") as sync_directory:
                write_json_atomic(destination, {"score": 1})
                sync_directory.assert_called_once_with(destination.parent)
            self.assertEqual(json.loads(destination.read_text()), {"score": 1})

    def test_score_report_writer_atomically_replaces_json(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "report.json"
            write_json_atomic(destination, {"version": 1})
            self.assertEqual(json.loads(destination.read_text()), {"version": 1})
            write_json_atomic(destination, {"version": 2})
            self.assertEqual(json.loads(destination.read_text()), {"version": 2})
            self.assertEqual(list(destination.parent.iterdir()), [destination])

    def test_rejects_nonpositive_bootstrap_resamples(self):
        with self.assertRaisesRegex(ValueError, "resamples must be positive"):
            score([], [], resamples=0)

    def test_reports_answer_token_estimates_by_condition(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        predictions = [
            {
                "split": "Accurate_Retrieval", "source": "eventqa_full",
                "context_index": 0, "question_index": 0,
                "condition": "oracle", "prediction": "Answer: Paris",
                "estimated_input_tokens_gpt4o": 120,
            },
            {
                "split": "Accurate_Retrieval", "source": "eventqa_full",
                "context_index": 0, "question_index": 0,
                "condition": "bm25", "prediction": "Answer: Paris",
                "estimated_input_tokens_gpt4o": 75,
            },
        ]
        report = score(prepared, predictions, resamples=100)
        oracle = report["conditions"]["oracle"]["answer_input_token_estimates_gpt4o"]
        bm25 = report["conditions"]["bm25"]["answer_input_token_estimates_gpt4o"]
        self.assertEqual(oracle["total_estimated_input_tokens"], 120)
        self.assertEqual(bm25["mean_estimated_input_tokens"], 75)
        self.assertEqual(oracle["requests_missing_estimate"], 0)

    def test_reports_missing_token_estimates_without_fabricating_usage(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        predictions = [{
            "split": "Accurate_Retrieval", "context_index": 0,
            "question_index": 0, "condition": "bm25", "prediction": "Answer: Paris",
        }]
        report = score(prepared, predictions, allow_partial=True, resamples=100)
        usage = report["conditions"]["bm25"]["answer_input_token_estimates_gpt4o"]
        self.assertEqual(usage["requests_with_estimate"], 0)
        self.assertEqual(usage["requests_missing_estimate"], 1)
        self.assertIsNone(usage["mean_estimated_input_tokens"])

    def test_rejects_invalid_token_estimate(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        prediction = {
            "split": "Accurate_Retrieval", "context_index": 0,
            "question_index": 0, "condition": "bm25",
            "prediction": "Answer: Paris", "estimated_input_tokens_gpt4o": -1,
        }
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            score(prepared, [prediction], allow_partial=True, resamples=100)


    def test_same_split_and_context_index_can_score_distinct_sources(self):
        prepared = [
            {"split": "Conflict_Resolution", "source": "factconsolidation_sh_6k",
             "context_index": 0, "qa_pairs": [{"answers": ["Atlas"]}]},
            {"split": "Conflict_Resolution", "source": "factconsolidation_mh_6k",
             "context_index": 0, "qa_pairs": [{"answers": ["Borealis"]}]},
        ]
        predictions = [
            {"split": "Conflict_Resolution", "source": "factconsolidation_sh_6k",
             "context_index": 0, "question_index": 0, "condition": "oracle",
             "prediction": "Answer: Atlas"},
            {"split": "Conflict_Resolution", "source": "factconsolidation_mh_6k",
             "context_index": 0, "question_index": 0, "condition": "oracle",
             "prediction": "Answer: Borealis"},
        ]
        report = score(prepared, predictions, resamples=100)
        self.assertEqual(report["questions_scored"], 2)
        self.assertEqual(report["contexts_scored"], 2)
        self.assertEqual(report["conditions"]["oracle"]["substring_exact_match"]["mean"], 1.0)

    def test_legacy_prediction_without_source_is_supported_when_unambiguous(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        predictions = [{
            "split": "Accurate_Retrieval", "context_index": 0,
            "question_index": 0, "condition": "oracle", "prediction": "Answer: Paris",
        }]
        report = score(prepared, predictions, resamples=100)
        self.assertEqual(report["questions_scored"], 1)

    def test_prediction_without_source_rejected_for_ambiguous_context_identity(self):
        prepared = [
            {"split": "Conflict_Resolution", "source": "factconsolidation_sh_6k",
             "context_index": 0, "qa_pairs": [{"answers": ["Atlas"]}]},
            {"split": "Conflict_Resolution", "source": "factconsolidation_mh_6k",
             "context_index": 0, "qa_pairs": [{"answers": ["Borealis"]}]},
        ]
        predictions = [{
            "split": "Conflict_Resolution", "context_index": 0,
            "question_index": 0, "condition": "oracle", "prediction": "Answer: Atlas",
        }]
        with self.assertRaisesRegex(ValueError, "source is required when the QA identity is ambiguous"):
            score(prepared, predictions, allow_partial=True, resamples=100)

    def test_rejects_prediction_source_mismatch(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        prediction = {
            "split": "Accurate_Retrieval", "source": "factconsolidation_full",
            "context_index": 0, "question_index": 0,
            "condition": "bm25", "prediction": "Answer: Paris",
        }
        with self.assertRaisesRegex(ValueError, "source does not match"):
            score(prepared, [prediction], allow_partial=True, resamples=100)

    def test_rejects_non_string_prediction_condition(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        prediction = {
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "question_index": 0,
            "condition": None, "prediction": "Answer: Paris",
        }
        with self.assertRaisesRegex(ValueError, "condition/prediction invalid"):
            score(prepared, [prediction], allow_partial=True, resamples=100)

    def test_partial_pilot_scoring_reports_coverage(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0,
            "qa_pairs": [{"answers": ["Paris"]}, {"answers": ["London"]}],
        }]
        predictions = [{
            "split": "Accurate_Retrieval", "context_index": 0,
            "question_index": 0, "condition": "bm25", "prediction": "Answer: Paris",
        }]
        report = score(prepared, predictions, allow_partial=True, resamples=100)
        self.assertEqual(report["questions_prepared"], 2)
        self.assertEqual(report["questions_scored"], 1)
        self.assertEqual(report["coverage_fraction"], 0.5)
        self.assertEqual(
            report["conditions"]["bm25"]["question_coverage_fraction"], 0.5
        )
        self.assertEqual(
            report["conditions"]["bm25"]["context_coverage_fraction"], 1.0
        )

    def test_rejects_blank_prediction_text(self):
        prepared = [{
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
        }]
        prediction = {
            "split": "Accurate_Retrieval", "source": "eventqa_full",
            "context_index": 0, "question_index": 0,
            "condition": "bm25", "prediction": "   ",
        }
        with self.assertRaisesRegex(ValueError, "condition/prediction invalid"):
            score(prepared, [prediction], allow_partial=True, resamples=100)

    def test_rejects_incomplete_or_unpaired_predictions(self):
        prepared = [{
            "split": "Conflict_Resolution", "source": "factconsolidation_sh_6k",
            "context_index": 0, "qa_pairs": [{"answers": ["new value"]}, {"answers": ["old value"]}],
        }]
        prediction = {
            "split": "Conflict_Resolution", "context_index": 0,
            "question_index": 0, "condition": "bm25", "prediction": "new value",
        }
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            score(prepared, [], resamples=100)
        second = {
            "split": "Conflict_Resolution", "context_index": 0,
            "question_index": 0, "condition": "oracle", "prediction": "new value",
        }
        third = {**prediction, "question_index": 1, "prediction": "old value"}
        with self.assertRaisesRegex(ValueError, "unpaired conditions"):
            score(prepared, [prediction, second, third], resamples=100)


    def test_partial_score_is_labeled_partial(self):
        prepared = [{"split": "A", "source": "s", "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}, {"answers": ["Rome"]}]}]
        predictions = [{"split": "A", "source": "s", "context_index": 0, "question_index": 0, "condition": "oracle", "prediction": "Answer: Paris"}]
        report = score(prepared, predictions, allow_partial=True, resamples=100)
        self.assertEqual(report["evaluation_status"], "partial")
        self.assertFalse(report["is_complete_evaluation"])

    def test_prediction_rows_reject_non_object_values(self):
        for row in (None, [], "prediction", 3):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "expected an object"):
                    score([{"split": "A", "source": "s", "context_index": 0,
                            "qa_pairs": [{"answers": ["yes"]}]}], [row], resamples=10)

    def test_prediction_rows_reject_non_string_or_empty_split(self):
        prepared = [{"split": "A", "source": "s", "context_index": 0,
                     "qa_pairs": [{"answers": ["yes"]}]}]
        for split in ([], {}, 1, True, ""):
            with self.subTest(split=split):
                prediction = {"split": split, "source": "s", "context_index": 0,
                              "question_index": 0, "condition": "oracle",
                              "prediction": "Answer: yes"}
                with self.assertRaisesRegex(ValueError, "split must be a non-empty string"):
                    score(prepared, [prediction], resamples=10)

    def test_prediction_condition_counts_reject_non_object_rows(self):
        for row in (None, [], "prediction", 3):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "expected an object"):
                    score_module._prediction_condition_counts([row])

    def test_prediction_condition_counts_reject_non_string_or_empty_conditions(self):
        for condition in ([], {}, 1, True, ""):
            with self.subTest(condition=condition):
                with self.assertRaisesRegex(ValueError, "condition must be a non-empty string"):
                    score_module._prediction_condition_counts([{"condition": condition}])

    def test_reader_manifest_rejects_boolean_schema_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"schema_version": True}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported schema"):
                validate_reader_manifest(manifest, root / "prepared.jsonl", root / "predictions.jsonl")

    def test_jsonl_snapshot_returns_rows_and_hash_from_same_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            original = json.dumps({"condition": "oracle", "value": "original"}).encode() + b"\n"
            path.write_bytes(original)
            rows, digest = score_module._read_jsonl_with_sha256(path)
            path.write_bytes(json.dumps({"condition": "replacement"}).encode() + b"\n")
            self.assertEqual(rows, [{"condition": "oracle", "value": "original"}])
            self.assertEqual(digest, hashlib.sha256(original).hexdigest())

    def test_reader_manifest_validation_uses_exact_parsed_input_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.jsonl"
            predictions = root / "predictions.jsonl"
            reader_path = root / "reader-manifest.json"
            prepared_payload = json.dumps({
                "split": "A", "source": "source-a", "context_index": 0,
                "chunks": ["support"],
                "qa_pairs": [{"qa_pair_id": "q1", "question": "Q", "answers": ["A"]}],
            }).encode() + b"\n"
            prediction_payload = json.dumps({"condition": "oracle"}).encode() + b"\n"
            prepared_hash = hashlib.sha256(prepared_payload).hexdigest()
            prediction_hash = hashlib.sha256(prediction_payload).hexdigest()
            chunking = {"algorithm": "test"}
            prepared_manifest = {
                "schema_version": 1, "artifact_type": "memoryagentbench-prepared",
                "prepared_jsonl_sha256": prepared_hash,
                "dataset_id": "ai-hyz/MemoryAgentBench",
                "dataset_revision": "pinned", "split": "A",
                "chunking": chunking,
            }
            prepared_manifest_payload = json.dumps(prepared_manifest).encode()
            reader_manifest = {
                "schema_version": 1,
                "configuration": {
                    "prepared_manifest_sha256": hashlib.sha256(prepared_manifest_payload).hexdigest(),
                    "dataset_id": "ai-hyz/MemoryAgentBench",
                    "dataset_revision": "pinned", "prepared_split": "A",
                    "prepared_chunking": chunking,
                    "prepared_input_sha256": prepared_hash,
                    "conditions": ["oracle"],
                    "max_contexts": 1,
                    "limit_per_context": 1,
                },
                "execution": {
                    "prediction_rows": 1,
                    "prediction_output_sha256": prediction_hash,
                    "prediction_rows_by_condition": {"oracle": 1},
                    "expected_prediction_rows": 1,
                    "expected_prediction_rows_by_condition": {"oracle": 1},
                    "prediction_coverage_fraction": 1.0,
                    "is_complete": True,
                },
            }
            reader_manifest_payload = json.dumps(reader_manifest).encode()
            prepared.write_bytes(prepared_payload)
            predictions.write_bytes(prediction_payload)
            Path(str(prepared) + ".manifest.json").write_bytes(prepared_manifest_payload)
            reader_path.write_bytes(reader_manifest_payload)

            prepared_rows, actual_prepared_hash = score_module._read_jsonl_with_sha256(prepared)
            prediction_rows, actual_prediction_hash = score_module._read_jsonl_with_sha256(predictions)
            prepared.write_text('{"changed":true}', encoding="utf-8")
            predictions.write_text('{"condition":"changed"}', encoding="utf-8")
            Path(str(prepared) + ".manifest.json").write_text("{}", encoding="utf-8")
            reader_path.write_text("{}", encoding="utf-8")

            validated = validate_reader_manifest(
                reader_path, prepared, predictions,
                prepared_hash=actual_prepared_hash,
                prediction_hash=actual_prediction_hash,
                reader_manifest_payload=reader_manifest_payload,
                prepared_manifest_payload=prepared_manifest_payload,
                prediction_rows=prediction_rows,
                prepared_rows=prepared_rows,
            )
            self.assertEqual(validated["conditions"], ["oracle"])
            self.assertEqual(
                validated["sha256"], hashlib.sha256(reader_manifest_payload).hexdigest()
            )
            scorer = root / "scorer.py"
            scorer.write_text("pass", encoding="utf-8")
            provenance = build_scoring_provenance(
                prepared, predictions, scorer, 7, 100, False,
                reader_manifest=validated,
                prepared_hash=actual_prepared_hash,
                prediction_hash=actual_prediction_hash,
            )
            self.assertEqual(provenance["inputs"]["prepared_jsonl_sha256"], prepared_hash)
            self.assertEqual(provenance["inputs"]["predictions_jsonl_sha256"], prediction_hash)

    def test_reader_manifest_rejects_boolean_prediction_row_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.jsonl"
            predictions = root / "predictions.jsonl"
            manifest = root / "manifest.json"
            prepared.write_text("", encoding="utf-8")
            predictions.write_text("", encoding="utf-8")
            manifest.write_text(json.dumps({
                "schema_version": 1, "configuration": {}, "execution": {
                    "prediction_rows": True
                }
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prediction row count"):
                validate_reader_manifest(manifest, prepared, predictions)

    def test_reader_manifest_rejects_changed_prediction_file(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            predictions = Path(directory) / "predictions.jsonl"
            manifest_path = Path(directory) / "manifest.json"
            prepared.write_text(json.dumps({
                "split": "A", "source": "s", "context_index": 0,
                "chunks": ["Paris is in France."],
                "qa_pairs": [{"question": "Where is Paris?", "answers": ["Paris"]}],
            }) + chr(10), encoding="utf-8")
            predictions.write_text(json.dumps({
                "split": "A", "source": "s", "context_index": 0,
                "question_index": 0, "condition": "oracle",
                "prediction": "Answer: Paris",
            }) + chr(10), encoding="utf-8")
            prepared_manifest_path = Path(str(prepared) + ".manifest.json")
            prepared_manifest = {
                "schema_version": 1, "artifact_type": "memoryagentbench-prepared",
                "dataset_id": "ai-hyz/MemoryAgentBench", "dataset_revision": "pinned",
                "split": "A",
                "chunking": {
                    "algorithm": "memoryagentbench-sentence-boundary-v1",
                    "chunk_size_tokens": 4096,
                    "sentence_splitter": "nltk.sent_tokenize",
                    "nltk_version": "3.9.1",
                    "sentence_tokenizer_resource": "punkt + punkt_tab/english",
                    "punkt_pickle_sha256": "1" * 64,
                    "punkt_tab_english_sha256": "2" * 64,
                    "token_counter": "tiktoken.encoding_for_model",
                    "tokenizer_model_alias": "gpt-4o-mini",
                    "tokenizer_encoding_name": "o200k_base",
                    "tiktoken_version": "0.9.0",
                    "joiner": "single ASCII space",
                    "inter_sentence_spaces_counted": False,
                    "oversize_sentence_policy": "keep sentence intact",
                },
                "prepared_jsonl_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
            }
            prepared_manifest_path.write_text(json.dumps(prepared_manifest), encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "configuration": {
                    "prepared_input_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
                    "prepared_manifest_sha256": hashlib.sha256(prepared_manifest_path.read_bytes()).hexdigest(),
                    "prepared_chunking": prepared_manifest["chunking"],
                    "dataset_id": "ai-hyz/MemoryAgentBench",
                    "dataset_revision": "pinned", "prepared_split": "A",
                    "conditions": ["oracle"], "max_contexts": 1,
                    "limit_per_context": 1,
                },
                "execution": {
                    "prediction_output_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
                    "prediction_rows": 1, "prediction_rows_by_condition": {"oracle": 1},
                    "expected_prediction_rows": 1,
                    "expected_prediction_rows_by_condition": {"oracle": 1},
                    "is_complete": True, "prediction_coverage_fraction": 1.0,
                },
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(validate_reader_manifest(manifest_path, prepared, predictions)["conditions"], ["oracle"])
            for field, invalid in (
                ("expected_prediction_rows", True),
                ("prediction_rows_by_condition", {"oracle": True}),
                ("expected_prediction_rows_by_condition", {"oracle": True}),
                ("prediction_coverage_fraction", True),
            ):
                with self.subTest(field=field):
                    malformed = json.loads(json.dumps(manifest))
                    malformed["execution"][field] = invalid
                    manifest_path.write_text(json.dumps(malformed), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "coverage"):
                        validate_reader_manifest(manifest_path, prepared, predictions)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            predictions.write_text(predictions.read_text() + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prediction-output hash"):
                validate_reader_manifest(manifest_path, prepared, predictions)

    def test_reader_manifest_rejects_missing_configured_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            predictions = Path(directory) / "predictions.jsonl"
            manifest_path = Path(directory) / "manifest.json"
            prepared.write_text(json.dumps({
                "split": "A", "source": "s", "context_index": 0,
                "chunks": ["Paris is in France."],
                "qa_pairs": [{"question": "Where is Paris?", "answers": ["Paris"]}],
            }) + chr(10), encoding="utf-8")
            predictions.write_text(json.dumps({"condition": "oracle"}) + chr(10), encoding="utf-8")
            prepared_manifest_path = Path(str(prepared) + ".manifest.json")
            prepared_manifest = {
                "schema_version": 1, "artifact_type": "memoryagentbench-prepared",
                "dataset_id": "ai-hyz/MemoryAgentBench", "dataset_revision": "pinned",
                "split": "A",
                "chunking": {
                    "algorithm": "memoryagentbench-sentence-boundary-v1",
                    "chunk_size_tokens": 4096,
                    "sentence_splitter": "nltk.sent_tokenize",
                    "nltk_version": "3.9.1",
                    "sentence_tokenizer_resource": "punkt + punkt_tab/english",
                    "punkt_pickle_sha256": "1" * 64,
                    "punkt_tab_english_sha256": "2" * 64,
                    "token_counter": "tiktoken.encoding_for_model",
                    "tokenizer_model_alias": "gpt-4o-mini",
                    "tokenizer_encoding_name": "o200k_base",
                    "tiktoken_version": "0.9.0",
                    "joiner": "single ASCII space",
                    "inter_sentence_spaces_counted": False,
                    "oversize_sentence_policy": "keep sentence intact",
                },
                "prepared_jsonl_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
            }
            prepared_manifest_path.write_text(json.dumps(prepared_manifest), encoding="utf-8")
            manifest = {"schema_version": 1, "configuration": {
                "prepared_input_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
                "prepared_manifest_sha256": hashlib.sha256(prepared_manifest_path.read_bytes()).hexdigest(),
                    "prepared_chunking": prepared_manifest["chunking"],
                "dataset_id": "ai-hyz/MemoryAgentBench",
                "dataset_revision": "pinned", "prepared_split": "A",
                "conditions": ["oracle", "bm25"], "max_contexts": 1,
                "limit_per_context": 1,
            }, "execution": {
                "prediction_output_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
                "prediction_rows": 1, "prediction_rows_by_condition": {"oracle": 1},
            }}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prediction conditions"):
                validate_reader_manifest(manifest_path, prepared, predictions)

    def test_optional_paired_score_sidecar_contains_only_hashed_ids_and_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            sidecar = Path(directory) / "paired-scores.json"
            prepared = [{
                "split": "Accurate_Retrieval", "source": "eventqa_full",
                "context_index": 0, "qa_pairs": [{"answers": ["Paris"]}],
            }]
            predictions = [{
                "split": "Accurate_Retrieval", "source": "eventqa_full",
                "context_index": 0, "question_index": 0, "condition": "oracle",
                "prediction": "Answer: Paris",
            }]
            report = score(
                prepared, predictions, resamples=100, paired_scores_path=sidecar
            )
            artifact = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(artifact["artifact_type"], "memoryagentbench-paired-question-scores")
            self.assertEqual(artifact["questions_scored"], 1)
            row = artifact["scores"]["oracle"][0]
            self.assertEqual(row["substring_exact_match"], 1)
            self.assertEqual(row["exact_match"], 1)
            self.assertEqual(len(row["question_id_sha256"]), 64)
            self.assertEqual(len(row["cluster_id_sha256"]), 64)
            self.assertEqual(report["paired_scores_artifact"]["sha256"], hashlib.sha256(sidecar.read_bytes()).hexdigest())
            self.assertNotIn("Paris", json.dumps(artifact))
            self.assertNotIn("Answer:", json.dumps(artifact))

    def test_reader_scope_defines_complete_evaluation_denominator(self):
        prepared = [
            {"split": "A", "source": "s", "context_index": 0, "qa_pairs": [{"answers": ["one"]}, {"answers": ["two"]}]},
            {"split": "A", "source": "s", "context_index": 1, "qa_pairs": [{"answers": ["three"]}]},
        ]
        manifest = {"configuration": {"max_contexts": 1, "limit_per_context": 1}}
        scoped = apply_reader_scope(prepared, manifest)
        self.assertEqual(len(scoped), 1)
        self.assertEqual(len(scoped[0]["qa_pairs"]), 1)
        predictions = [{"split": "A", "source": "s", "context_index": 0, "question_index": 0, "condition": "oracle", "prediction": "Answer: one"}]
        report = score(scoped, predictions, resamples=100)
        self.assertEqual(report["evaluation_status"], "complete")
        self.assertEqual(report["questions_prepared"], 1)

    def test_reader_scope_rejects_non_object_prepared_contexts(self):
        with self.assertRaisesRegex(ValueError, "expected an object"):
            apply_reader_scope([None], {"configuration": {
                "max_contexts": 1, "limit_per_context": 1,
            }})

    def test_reader_scope_rejects_non_list_question_pairs(self):
        with self.assertRaisesRegex(ValueError, "qa_pairs must be a list"):
            apply_reader_scope([{"qa_pairs": {}}], {"configuration": {
                "max_contexts": 1, "limit_per_context": 1,
            }})

    def test_reader_scope_rejects_invalid_limits(self):
        with self.assertRaisesRegex(ValueError, "max_contexts"):
            apply_reader_scope([], {"configuration": {"max_contexts": 0, "limit_per_context": 1}})

if __name__ == "__main__":
    unittest.main()
