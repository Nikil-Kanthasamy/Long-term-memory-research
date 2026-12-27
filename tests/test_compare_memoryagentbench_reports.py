import copy
import os
import json
import sys
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_memoryagentbench_reports import (
    IncompatibleReportsError, compatibility_signature, compare_reports,
    compare_paired_score_artifacts, load_report, main, write_json_atomic,
)
import compare_memoryagentbench_reports as comparison


def make_report():
    return {
        "benchmark": "MemoryAgentBench",
        "evaluation_status": "complete",
        "is_complete_evaluation": True,
        "questions_prepared": 2,
        "contexts_prepared": 1,
        "questions_scored": 2,
        "contexts_scored": 1,
        "reader_evaluation_scope": {
            "max_contexts": 1, "limit_per_context": 2,
            "prepared_contexts_in_scope": 1, "prepared_questions_in_scope": 2,
        },
        "reproducibility": {
            "inputs": {"prepared_jsonl_sha256": "a" * 64},
            "reader_manifest": {
                "dataset_id": "HUST-AI-HYZ/MemoryAgentBench",
                "dataset_revision": "revision-a",
                "conditions": ["oracle", "bm25"],
                "max_contexts": 1, "limit_per_context": 2,
            },
            "scorer": {
                "sha256": "c" * 64,
                "protocol": "official-v1", "normalization": "norm-v1",
                "answer_parser": "parser-v1", "primary_metric": "substring_exact_match",
                "diagnostic_metric": "exact_match",
            },
            "reader_configuration": {
                "model": "gemini-2.5-flash",
                "code_revision": "a" * 40,
                "reader_script_sha256": "b" * 64,
                "prepared_manifest_sha256": "9" * 64,
                "prepared_split": "Accurate_Retrieval",
                "top_k": 5,
                "reader_system_prompt_sha256": "d" * 64,
                "extraction_system_prompt_sha256": "e" * 64,
                "retrieval": {"bm25": "bm25-v1", "memory_store": "sqlite-lexical"},
                "generation": {"temperature": 0.3, "max_output_tokens": 128, "provider": "Gemini generateContent REST API", "model": "gemini-2.5-flash", "endpoint": "v1beta/models/{model}:generateContent", "request_timeout_seconds": 60},
                "token_estimator": {"implementation": "tiktoken.encoding_for_model", "model_alias": "gpt-4o-mini", "encoding_name": "o200k_base", "tiktoken_version": "0.9.0", "note": "GPT-4o-mini proxy; not Gemini billing tokens"},
                "runtime_versions": {"python": "3.12.0", "python_implementation": "CPython", "tiktoken": "0.9.0"},
                "prepared_chunking": {"algorithm": "memoryagentbench-sentence-boundary-v1", "chunk_size_tokens": 4096},
            },
            "statistics": {
                "bootstrap_seed": 7, "bootstrap_resamples": 1000,
                "bootstrap_unit": "source/context group", "confidence_level": 0.95,
            },
        },
        "conditions": {
            "oracle": {
                "questions": 2, "contexts": 1,
                "by_source": {"eventqa_full": {"questions": 2, "contexts": 1}},
                "by_split": {"Accurate_Retrieval": {"questions": 2, "contexts": 1}},
                "substring_exact_match": {"mean": 0.8, "ci95_context_bootstrap": [0.5, 1.0]},
                "exact_match": {"mean": 0.7, "ci95_context_bootstrap": [0.4, 0.9]},
            },
            "bm25": {
                "questions": 2, "contexts": 1,
                "by_source": {"eventqa_full": {"questions": 2, "contexts": 1}},
                "by_split": {"Accurate_Retrieval": {"questions": 2, "contexts": 1}},
                "substring_exact_match": {"mean": 0.6, "ci95_context_bootstrap": [0.3, 0.8]},
                "exact_match": {"mean": 0.5, "ci95_context_bootstrap": [0.2, 0.7]},
            },
        },
    }


class MemoryAgentBenchReportComparisonTests(unittest.TestCase):
    def test_report_loader_normalizes_utf8_and_json_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            invalid_utf8 = Path(directory) / "invalid-utf8.json"
            invalid_utf8.write_bytes(b"\\xff")
            with self.assertRaisesRegex(IncompatibleReportsError, "left report is unreadable"):
                load_report(invalid_utf8, "left")

            invalid_json = Path(directory) / "invalid-json.json"
            invalid_json.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(IncompatibleReportsError, "right report is unreadable"):
                load_report(invalid_json, "right")

            missing = Path(directory) / "missing.json"
            with self.assertRaisesRegex(IncompatibleReportsError, "test report is unreadable"):
                load_report(missing, "test")

    def test_atomic_comparison_writer_refuses_existing_output_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.json"
            path.write_text('{"keep": true}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_json_atomic(path, {"replace": True}, overwrite=False)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"keep": True})

    def test_comparison_writer_fsyncs_parent_directory_after_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.json"
            events = []
            real_replace = os.replace

            def record_replace(source, destination):
                events.append("replace")
                return real_replace(source, destination)

            with patch(
                "compare_memoryagentbench_reports.os.replace",
                side_effect=record_replace,
            ):
                with patch(
                    "compare_memoryagentbench_reports.fsync_directory",
                    side_effect=lambda parent: events.append(("fsync_directory", Path(parent))),
                ):
                    write_json_atomic(path, {"complete": True}, overwrite=True)

            self.assertEqual(events, ["replace", ("fsync_directory", path.parent)])
            self.assertTrue(path.is_file())

    def test_comparison_output_cannot_overwrite_report_or_paired_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left = root / "left.json"
            right = root / "right.json"
            left_sidecar = root / "left-paired.json"
            right_sidecar = root / "right-paired.json"
            for path in (left, right, left_sidecar, right_sidecar):
                path.write_text("{}", encoding="utf-8")
            for output, args in (
                (left, []),
                (left_sidecar, [
                    "--left-paired-scores", str(left_sidecar),
                    "--right-paired-scores", str(right_sidecar),
                ]),
            ):
                with self.subTest(output=output):
                    before = output.read_text(encoding="utf-8")
                    with patch("sys.argv", [
                        "compare_memoryagentbench_reports",
                        "--left", str(left), "--right", str(right),
                        "--output", str(output), *args,
                    ]):
                        with self.assertRaises(SystemExit):
                            main()
                    self.assertEqual(output.read_text(encoding="utf-8"), before)

    def test_malformed_condition_coverage_metadata_raises_domain_error(self):
        malformed_reports = []

        report = make_report()
        report["conditions"]["oracle"] = []
        malformed_reports.append(report)

        report = make_report()
        report["conditions"]["oracle"]["by_source"]["eventqa_full"] = []
        malformed_reports.append(report)

        report = make_report()
        report["conditions"]["oracle"]["by_split"] = []
        malformed_reports.append(report)

        for report in malformed_reports:
            with self.subTest(report=report):
                with self.assertRaises(IncompatibleReportsError):
                    compatibility_signature(report)

    def test_malformed_top_level_condition_metadata_raises_domain_error(self):
        for value in ([], None, "conditions", {}):
            report = make_report()
            report["conditions"] = value
            with self.subTest(conditions=value):
                with self.assertRaisesRegex(IncompatibleReportsError, "conditions must be"):
                    compatibility_signature(report)


    def test_malformed_provenance_sections_raise_domain_errors(self):
        mutations = (
            (("reproducibility",), []),
            (("reproducibility", "inputs"), []),
            (("reproducibility", "scorer"), "scorer"),
            (("reproducibility", "statistics"), None),
            (("reproducibility", "reader_configuration"), []),
            (("reader_evaluation_scope",), []),
        )
        for path, value in mutations:
            report = make_report()
            target = report
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path, value=value):
                with self.assertRaises(IncompatibleReportsError):
                    compatibility_signature(report)

    def test_manifest_conditions_must_be_distinct_nonempty_strings(self):
        for value in ([], ["oracle", "oracle"], ["oracle", ""], ["oracle", 2], "oracle"):
            report = make_report()
            report["reproducibility"]["reader_manifest"]["conditions"] = value
            with self.subTest(conditions=value):
                with self.assertRaisesRegex(IncompatibleReportsError, "manifest conditions"):
                    compatibility_signature(report)

    def test_coverage_source_and_split_keys_must_be_strings(self):
        report = make_report()
        report["conditions"]["oracle"]["by_source"] = {
            1: {"questions": 2, "contexts": 1}
        }
        with self.assertRaisesRegex(IncompatibleReportsError, "per-source coverage keys"):
            compatibility_signature(report)
        report = make_report()
        report["conditions"]["oracle"]["by_split"] = {
            1: {"questions": 2, "contexts": 1}
        }
        with self.assertRaisesRegex(IncompatibleReportsError, "per-split coverage keys"):
            compatibility_signature(report)

    def test_unsupported_scorer_metrics_are_rejected(self):
        report = make_report()
        report["reproducibility"]["scorer"]["primary_metric"] = "arbitrary_metric"
        with self.assertRaisesRegex(IncompatibleReportsError, "metric metadata is unsupported"):
            compatibility_signature(report)

    def test_non_string_scorer_metric_names_are_rejected(self):
        report = make_report()
        report["reproducibility"]["scorer"]["primary_metric"] = ["substring_exact_match"]
        with self.assertRaisesRegex(IncompatibleReportsError, "metric metadata is unsupported"):
            compatibility_signature(report)

    def test_invalid_aggregate_means_are_rejected(self):
        for value in (True, float("nan"), float("inf"), -0.1, 1.1, "0.5"):
            report = make_report()
            report["conditions"]["oracle"]["substring_exact_match"]["mean"] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(IncompatibleReportsError, "mean must be finite"):
                    compatibility_signature(report)

    def test_matching_complete_reports_compare_with_descriptive_deltas(self):
        left = make_report()
        right = copy.deepcopy(left)
        right["conditions"]["oracle"]["substring_exact_match"]["mean"] = 0.9
        result = compare_reports(left, right)
        self.assertAlmostEqual(
            result["comparison"]["condition_deltas"]["oracle"]["substring_exact_match"]["right_minus_left"],
            0.1,
        )
        self.assertNotIn("p_value", str(result))
        self.assertIn("No cross-run paired test", result["comparison"]["interpretation"])

    def test_paired_sidecars_compute_context_cluster_bootstrap_difference(self):
        import hashlib
        import json
        import tempfile

        left, right = make_report(), make_report()
        question_ids = [hashlib.sha256(value.encode()).hexdigest() for value in ("q1", "q2")]
        cluster_id = hashlib.sha256(b"context-1").hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / "left.json", Path(directory) / "right.json"]
            artifacts = []
            for side, values in enumerate(([0, 1], [1, 1])):
                rows = [
                    {
                        "question_id_sha256": question_ids[index],
                        "cluster_id_sha256": cluster_id,
                        "substring_exact_match": value,
                        "exact_match": value,
                    }
                    for index, value in enumerate(values)
                ]
                artifact = {
                    "schema_version": 1,
                    "artifact_type": "memoryagentbench-paired-question-scores",
                    "questions_scored": 2, "contexts_scored": 1,
                    "conditions": ["bm25", "oracle"],
                    "metrics": ["substring_exact_match", "exact_match"],
                    "scores": {"oracle": rows, "bm25": rows},
                }
                paths[side].write_text(json.dumps(artifact), encoding="utf-8")
                artifacts.append(artifact)
            for report, path in zip((left, right), paths):
                raw = path.read_bytes()
                report["paired_scores_artifact"] = {
                    "path": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
                    "schema_version": 1, "questions_scored": 2, "contexts_scored": 1,
                }
            for report, mean in ((left, 0.5), (right, 1.0)):
                for condition in ("oracle", "bm25"):
                    report["conditions"][condition]["substring_exact_match"]["mean"] = mean
                    report["conditions"][condition]["exact_match"]["mean"] = mean
            result = compare_paired_score_artifacts(
                left, right, paths[0], paths[1], seed=17, resamples=200
            )
            self.assertEqual(
                result["conditions"]["oracle"]["substring_exact_match"]["mean_difference_right_minus_left"],
                0.5,
            )
            self.assertEqual(result["conditions"]["oracle"]["contexts"], 1)
            self.assertIn("No p-value", result["interpretation"])

            right["conditions"]["oracle"]["exact_match"]["mean"] = 0.25
            with self.assertRaisesRegex(IncompatibleReportsError, "does not match"):
                compare_paired_score_artifacts(
                    left, right, paths[0], paths[1], seed=17, resamples=200
                )

    def test_paired_sidecar_rejects_float_metrics(self):
        import hashlib
        import json
        import tempfile

        report = make_report()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            rows = [
                {"question_id_sha256": "a" * 64, "cluster_id_sha256": "b" * 64,
                 "substring_exact_match": 1.0, "exact_match": 1},
                {"question_id_sha256": "c" * 64, "cluster_id_sha256": "b" * 64,
                 "substring_exact_match": 0, "exact_match": 0},
            ]
            artifact = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-paired-question-scores",
                "questions_scored": 2, "contexts_scored": 1,
                "conditions": ["bm25", "oracle"],
                "metrics": ["substring_exact_match", "exact_match"],
                "scores": {"oracle": rows, "bm25": rows},
            }
            raw = json.dumps(artifact).encode("utf-8")
            path.write_bytes(raw)
            report["paired_scores_artifact"] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "questions_scored": 2, "contexts_scored": 1,
            }
            with self.assertRaisesRegex(IncompatibleReportsError, "binary integers"):
                compare_paired_score_artifacts(
                    report, report, path, path, seed=1, resamples=100
                )

    def test_paired_sidecar_rejects_non_object_rows(self):
        import hashlib
        import json
        import tempfile

        report = make_report()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            rows = ["not-an-object", {"question_id_sha256": "a" * 64, "cluster_id_sha256": "b" * 64,
                                      "substring_exact_match": 1, "exact_match": 1}]
            artifact = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-paired-question-scores",
                "questions_scored": 2, "contexts_scored": 1,
                "conditions": ["bm25", "oracle"],
                "metrics": ["substring_exact_match", "exact_match"],
                "scores": {"oracle": rows, "bm25": rows},
            }
            raw = json.dumps(artifact).encode("utf-8")
            path.write_bytes(raw)
            report["paired_scores_artifact"] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "questions_scored": 2, "contexts_scored": 1,
            }
            with self.assertRaisesRegex(IncompatibleReportsError, "rows must be JSON objects"):
                compare_paired_score_artifacts(
                    report, report, path, path, seed=1, resamples=100
                )

    def test_empty_paired_sidecar_is_rejected_before_mean_calculation(self):
        import hashlib
        import json
        import tempfile

        report = make_report()
        report["questions_scored"] = 0
        report["contexts_scored"] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            artifact = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-paired-question-scores",
                "questions_scored": 0, "contexts_scored": 0,
                "conditions": ["bm25", "oracle"],
                "metrics": ["substring_exact_match", "exact_match"],
                "scores": {"oracle": [], "bm25": []},
            }
            raw = json.dumps(artifact).encode("utf-8")
            path.write_bytes(raw)
            report["paired_scores_artifact"] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "questions_scored": 0, "contexts_scored": 0,
            }
            with self.assertRaisesRegex(IncompatibleReportsError, "positive integer"):
                compare_paired_score_artifacts(
                    report, report, path, path, seed=1, resamples=100
                )

    def test_paired_sidecar_hash_mismatch_is_rejected(self):
        import hashlib
        import json
        import tempfile

        report = make_report()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            artifact = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-paired-question-scores",
                "questions_scored": 2, "contexts_scored": 1,
                "conditions": ["bm25", "oracle"],
                "metrics": ["substring_exact_match", "exact_match"],
                "scores": {"oracle": [], "bm25": []},
            }
            path.write_text(json.dumps(artifact), encoding="utf-8")
            report["paired_scores_artifact"] = {
                "sha256": hashlib.sha256(b"not-the-file").hexdigest(),
                "questions_scored": 2, "contexts_scored": 1,
            }
            with self.assertRaisesRegex(IncompatibleReportsError, "hash"):
                compare_paired_score_artifacts(
                    report, report, path, path, seed=1, resamples=100
                )

    def test_partial_evaluation_is_rejected(self):
        report = make_report()
        report["evaluation_status"] = "partial"
        with self.assertRaisesRegex(IncompatibleReportsError, "partial"):
            compatibility_signature(report)

    def test_rejects_scorer_implementation_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["scorer"]["sha256"] = "d" * 64
        with self.assertRaisesRegex(IncompatibleReportsError, "scorer"):
            compare_reports(left, right)

    def test_rejects_reader_implementation_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["reader_configuration"]["reader_script_sha256"] = "f" * 64
        with self.assertRaisesRegex(IncompatibleReportsError, "reader_protocol"):
            compare_reports(left, right)

    def test_rejects_reader_model_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["reader_configuration"]["model"] = "different-model"
        with self.assertRaisesRegex(IncompatibleReportsError, "reader_protocol"):
            compare_reports(left, right)

    def test_rejects_reader_retrieval_setting_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["reader_configuration"]["top_k"] = 10
        with self.assertRaisesRegex(IncompatibleReportsError, "reader_protocol"):
            compare_reports(left, right)

    def test_rejects_tokenizer_runtime_version_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["reader_configuration"]["runtime_versions"]["tiktoken"] = "0.10.0"
        with self.assertRaisesRegex(IncompatibleReportsError, "reader_protocol"):
            compare_reports(left, right)

    def test_rejects_chunking_protocol_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["reader_configuration"]["prepared_chunking"]["algorithm"] = "other"
        with self.assertRaisesRegex(IncompatibleReportsError, "reader_protocol"):
            compare_reports(left, right)

    def test_rejects_dataset_revision_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["reader_manifest"]["dataset_revision"] = "revision-b"
        with self.assertRaisesRegex(IncompatibleReportsError, "dataset_revision"):
            compare_reports(left, right)

    def test_rejects_dataset_id_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["reader_manifest"]["dataset_id"] = "different-dataset"
        with self.assertRaisesRegex(IncompatibleReportsError, "dataset_id"):
            compare_reports(left, right)

    def test_rejects_prepared_input_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["inputs"]["prepared_jsonl_sha256"] = "b" * 64
        with self.assertRaisesRegex(IncompatibleReportsError, "prepared_jsonl_sha256"):
            compare_reports(left, right)

    def test_rejects_scope_mismatch(self):
        left, right = make_report(), make_report()
        right["reader_evaluation_scope"]["limit_per_context"] = 1
        with self.assertRaisesRegex(IncompatibleReportsError, "scope"):
            compare_reports(left, right)

    def test_rejects_scoped_question_count_mismatch(self):
        left, right = make_report(), make_report()
        right["reader_evaluation_scope"]["prepared_questions_in_scope"] = 3
        right["questions_prepared"] = 3
        with self.assertRaisesRegex(IncompatibleReportsError, "scope"):
            compare_reports(left, right)

    def test_rejects_task_source_coverage_mismatch(self):
        left, right = make_report(), make_report()
        right["conditions"]["oracle"]["by_source"] = {
            "factconsolidation": {"questions": 2, "contexts": 1}
        }
        right["conditions"]["bm25"]["by_source"] = copy.deepcopy(
            right["conditions"]["oracle"]["by_source"]
        )
        right["conditions"]["oracle"]["by_split"] = {
            "Conflict_Resolution": {"questions": 2, "contexts": 1}
        }
        right["conditions"]["bm25"]["by_split"] = copy.deepcopy(
            right["conditions"]["oracle"]["by_split"]
        )
        with self.assertRaisesRegex(IncompatibleReportsError, "coverage"):
            compare_reports(left, right)

    def test_rejects_condition_set_mismatch(self):
        left, right = make_report(), make_report()
        right["conditions"].pop("bm25")
        right["reproducibility"]["reader_manifest"]["conditions"] = ["oracle"]
        with self.assertRaisesRegex(IncompatibleReportsError, "conditions"):
            compare_reports(left, right)

    def test_rejects_scorer_protocol_mismatch(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["scorer"]["normalization"] = "different"
        with self.assertRaisesRegex(IncompatibleReportsError, "scorer"):
            compare_reports(left, right)

    def test_bootstrap_seed_and_resamples_must_match_by_default(self):
        left, right = make_report(), make_report()
        right["reproducibility"]["statistics"]["bootstrap_seed"] = 8
        with self.assertRaisesRegex(IncompatibleReportsError, "bootstrap"):
            compare_reports(left, right)
        result = compare_reports(left, right, compare_bootstrap=False)
        self.assertIn("point estimates only", result["comparison"]["confidence_intervals"])

    def test_requires_reader_manifest_and_scope(self):
        report = make_report()
        report["reproducibility"]["reader_manifest"] = None
        with self.assertRaisesRegex(IncompatibleReportsError, "reader manifest"):
            compatibility_signature(report)

    def test_report_coverage_within_each_condition_must_be_paired(self):
        report = make_report()
        report["conditions"]["bm25"]["questions"] = 1
        with self.assertRaisesRegex(IncompatibleReportsError, "coverage"):
            compatibility_signature(report)


if __name__ == "__main__":
    unittest.main()
