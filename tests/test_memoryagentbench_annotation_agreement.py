import hashlib
import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_memoryagentbench_annotation_agreement import analyze_agreement, main
from evaluate_memoryagentbench_evidence import PINNED_DATASET_REVISION


def fixture():
    prepared = [{
        "split": "Accurate_Retrieval",
        "source": "eventqa_demo",
        "context_index": 0,
        "chunks": ["alpha support.", "other support."],
        "qa_pairs": [
            {"qa_pair_ids": "q-1", "question": "why?"},
            {"qa_pair_ids": "q-2", "question": "when?"},
            {"qa_pair_ids": "q-3", "question": "who?"},
        ],
    }]

    def row(qa_id, annotator, status, spans=None):
        return {
            "split": "Accurate_Retrieval",
            "source": "eventqa_demo",
            "context_index": 0,
            "qa_pair_id": qa_id,
            "dataset_revision": PINNED_DATASET_REVISION,
            "annotation_status": status,
            "evidence_sets": (
                [{"set_id": "primary", "spans": spans or [
                    {"chunk_index": 0, "start_char": 0, "end_char": 5}
                ]}]
                if status == "answerable" else []
            ),
            "reason_code": "missing_fact" if status != "answerable" else None,
            "annotator_id": annotator,
            "guideline_version": "1",
        }

    a = [
        row("q-1", "reviewer-a", "answerable"),
        row("q-2", "reviewer-a", "insufficient_context"),
        row("q-3", "reviewer-a", "needs_adjudication"),
    ]
    b = [
        row("q-1", "reviewer-b", "answerable"),
        row("q-2", "reviewer-b", "ambiguous"),
        row("q-3", "reviewer-b", "answerable"),
    ]
    return prepared, a, b


class AnnotationAgreementTests(unittest.TestCase):
    def test_reports_aggregate_agreement_and_excludes_unresolved_pairs(self):
        prepared, a, b = fixture()
        report = analyze_agreement(prepared, a, b)
        self.assertEqual(report["questions_labeled_by_both"], 3)
        self.assertEqual(report["resolved_questions"], 2)
        self.assertEqual(report["pairs_requiring_adjudication"], 1)
        self.assertEqual(report["answerability"]["exact_agreement"], 1.0)
        self.assertEqual(report["answerability"]["cohen_kappa"], 1.0)
        self.assertEqual(report["annotation_status"]["exact_agreement"], 0.5)
        self.assertEqual(report["evidence_spans"]["exact_span_set_agreement"], 1.0)
        self.assertEqual(
            report["evidence_spans"]["exact_evidence_set_structure_agreement"], 1.0
        )
        self.assertEqual(report["evidence_spans"]["mean_character_interval_iou"], 1.0)
        serialized = str(report)
        self.assertNotIn("reviewer-a", serialized)
        self.assertNotIn("q-1", serialized)


    def test_requires_full_prepared_question_coverage_by_default(self):
        prepared, a, b = fixture()
        with self.assertRaisesRegex(ValueError, "cover every prepared QA identity"):
            analyze_agreement(prepared, a[:2], b[:2])
        report = analyze_agreement(
            prepared, a[:2], b[:2], allow_partial_coverage=True
        )
        self.assertEqual(report["prepared_questions"], 3)
        self.assertEqual(report["questions_labeled_by_both"], 2)
        self.assertEqual(report["unannotated_questions"], 1)
        self.assertAlmostEqual(report["annotation_coverage_fraction"], 2 / 3)
        self.assertTrue(report["partial_coverage_allowed"])

    def test_partial_coverage_flag_is_forwarded_by_cli_and_manifest_verified(self):
        prepared, a, b = fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("prepared.jsonl", "a.jsonl", "b.jsonl")]
            for path in paths:
                path.write_text("{}\\n", encoding="utf-8")
            manifest_payload = b'{"keep":true}'
            Path(str(paths[0]) + ".manifest.json").write_bytes(manifest_payload)
            output = Path(directory) / "report.json"
            with patch("sys.argv", [
                "analyze_memoryagentbench_annotation_agreement",
                "--prepared", str(paths[0]),
                "--annotator-a", str(paths[1]),
                "--annotator-b", str(paths[2]),
                "--output", str(output),
                "--allow-partial-coverage",
            ]), patch(
                "analyze_memoryagentbench_annotation_agreement.read_jsonl_with_sha256",
                side_effect=[
                    (prepared, "a" * 64),
                    (a[:2], "b" * 64),
                    (b[:2], "c" * 64),
                ],
            ), patch(
                "analyze_memoryagentbench_annotation_agreement.verify_prepared_manifest",
                return_value={
                    "dataset_id": "ai-hyz/MemoryAgentBench",
                    "dataset_revision": PINNED_DATASET_REVISION,
                    "split": "Accurate_Retrieval",
                },
            ) as verify, patch(
                "analyze_memoryagentbench_annotation_agreement.validate_dataset_revision",
                return_value=PINNED_DATASET_REVISION,
            ) as validate, patch(
                "analyze_memoryagentbench_annotation_agreement.analyze_agreement",
                return_value={"partial_coverage_allowed": True},
            ) as analyze, patch(
                "analyze_memoryagentbench_annotation_agreement.write_private_json"
            ) as writer:
                main()
            verify.assert_called_once_with(
                str(paths[0]), prepared_digest="a" * 64,
                manifest_payload=manifest_payload,
            )
            validate.assert_called_once()
            self.assertTrue(analyze.call_args.kwargs["allow_partial_coverage"])
            reproducibility = writer.call_args.args[1]["reproducibility"]
            self.assertEqual(reproducibility["prepared_jsonl_sha256"], "a" * 64)
            self.assertEqual(
                reproducibility["prepared_manifest_sha256"],
                hashlib.sha256(manifest_payload).hexdigest(),
            )
            self.assertEqual(reproducibility["annotator_a_jsonl_sha256"], "b" * 64)
            self.assertEqual(reproducibility["annotator_b_jsonl_sha256"], "c" * 64)

    def test_cli_reports_invalid_utf8_inputs_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.jsonl"
            prepared.write_bytes(b"\\xff")
            annotator_a = root / "a.jsonl"
            annotator_b = root / "b.jsonl"
            annotator_a.write_text("{}\\n", encoding="utf-8")
            annotator_b.write_text("{}\\n", encoding="utf-8")
            output = root / "report.json"
            with patch("sys.argv", [
                "analyze_memoryagentbench_annotation_agreement",
                "--prepared", str(prepared),
                "--annotator-a", str(annotator_a),
                "--annotator-b", str(annotator_b),
                "--output", str(output),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertFalse(output.exists())

    def test_cli_rejects_prepared_data_without_valid_manifest(self):
        prepared, a, b = fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("prepared.jsonl", "a.jsonl", "b.jsonl")]
            for path in paths:
                path.write_text("{}\n", encoding="utf-8")
            Path(str(paths[0]) + ".manifest.json").write_text('{"keep":true}', encoding="utf-8")
            with patch("sys.argv", [
                "analyze_memoryagentbench_annotation_agreement",
                "--prepared", str(paths[0]),
                "--annotator-a", str(paths[1]),
                "--annotator-b", str(paths[2]),
                "--output", str(Path(directory) / "report.json"),
            ]), patch(
                "analyze_memoryagentbench_annotation_agreement.read_jsonl_with_sha256",
                return_value=(prepared, "a" * 64),
            ), patch(
                "analyze_memoryagentbench_annotation_agreement.verify_prepared_manifest",
                side_effect=ValueError("prepared manifest is missing"),
            ), patch(
                "analyze_memoryagentbench_annotation_agreement.read_jsonl",
                side_effect=[a, b],
            ), patch(
                "analyze_memoryagentbench_annotation_agreement.analyze_agreement"
            ) as analyze:
                with self.assertRaisesRegex(ValueError, "manifest is missing"):
                    main()
                analyze.assert_not_called()

    def test_cli_prevents_report_overwriting_prepared_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            manifest = Path(str(prepared) + ".manifest.json")
            annotator_a = Path(directory) / "a.jsonl"
            annotator_b = Path(directory) / "b.jsonl"
            prepared.write_text("{}\\n", encoding="utf-8")
            manifest.write_text('{"keep":true}', encoding="utf-8")
            annotator_a.write_text("{}\\n", encoding="utf-8")
            annotator_b.write_text("{}\\n", encoding="utf-8")
            with patch("sys.argv", [
                "analyze_memoryagentbench_annotation_agreement",
                "--prepared", str(prepared),
                "--annotator-a", str(annotator_a),
                "--annotator-b", str(annotator_b),
                "--output", str(manifest),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(manifest.read_text(encoding="utf-8"), '{"keep":true}')

    def test_partial_coverage_api_requires_boolean(self):
        prepared, a, b = fixture()
        for value in (1, "yes", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be a boolean"):
                    analyze_agreement(prepared, a, b, allow_partial_coverage=value)

    def test_cohen_kappa_is_null_when_only_one_answerability_class_is_used(self):
        prepared, a, b = fixture()
        for rows in (a, b):
            rows[1]["annotation_status"] = "answerable"
            rows[1]["evidence_sets"] = [{
                "set_id": "primary",
                "spans": [{"chunk_index": 0, "start_char": 0, "end_char": 5}],
            }]
            rows[1].pop("reason_code", None)
        report = analyze_agreement(prepared, a, b)
        self.assertEqual(report["answerability"]["exact_agreement"], 1.0)
        self.assertIsNone(report["answerability"]["cohen_kappa"])

    def test_reports_span_overlap_for_different_boundaries(self):
        prepared, a, b = fixture()
        b[0]["evidence_sets"][0]["spans"][0]["end_char"] = 10
        report = analyze_agreement(prepared, a, b)
        self.assertEqual(report["evidence_spans"]["exact_span_set_agreement"], 0.0)
        self.assertEqual(report["evidence_spans"]["mean_character_interval_iou"], 0.5)

    def test_requires_matching_qa_coverage(self):
        prepared, a, b = fixture()
        b.pop()
        with self.assertRaisesRegex(ValueError, "exactly the same QA identities"):
            analyze_agreement(prepared, a, b)

    def test_requires_distinct_annotator_ids(self):
        prepared, a, b = fixture()
        for row in b:
            row["annotator_id"] = "reviewer-a"
        with self.assertRaisesRegex(ValueError, "different annotator IDs"):
            analyze_agreement(prepared, a, b)

    def test_requires_same_guideline_version(self):
        prepared, a, b = fixture()
        for row in b:
            row["guideline_version"] = "2"
        with self.assertRaisesRegex(ValueError, "same guideline_version"):
            analyze_agreement(prepared, a, b)

    def test_requires_one_annotator_per_file(self):
        prepared, a, b = fixture()
        a[0]["annotator_id"] = "reviewer-other"
        with self.assertRaisesRegex(ValueError, "exactly one annotator_id"):
            analyze_agreement(prepared, a, b)

    def test_rejects_whitespace_padded_reviewer_identity(self):
        prepared, a, b = fixture()
        a[0]["annotator_id"] = " reviewer-a "
        with self.assertRaisesRegex(ValueError, "trimmed"):
            analyze_agreement(prepared, a, b)

    def test_rejects_whitespace_padded_guideline_version(self):
        prepared, a, b = fixture()
        b[0]["guideline_version"] = " 1"
        with self.assertRaisesRegex(ValueError, "trimmed"):
            analyze_agreement(prepared, a, b)

    def test_requires_reviewer_metadata(self):
        prepared, a, b = fixture()
        del a[0]["annotator_id"]
        with self.assertRaisesRegex(ValueError, "annotator_id"):
            analyze_agreement(prepared, a, b)



    def test_rejects_invalid_top_level_collection_shapes(self):
        prepared, a, b = fixture()
        invalid = [
            ("prepared_rows", None, a, b, "prepared_rows must be a list or tuple"),
            ("annotator_a_rows", prepared, None, b, "annotator_a_rows must be a list or tuple"),
            ("annotator_b_rows", prepared, a, {}, "annotator_b_rows must be a list or tuple"),
        ]
        for label, rows, left, right, message in invalid:
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, message):
                    analyze_agreement(rows, left, right)

if __name__ == "__main__":
    unittest.main()
