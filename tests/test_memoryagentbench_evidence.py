import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_memoryagentbench_evidence import (
    PINNED_DATASET_REVISION, validate_annotations, score_evidence, main,
    validate_dataset_revision,
)


def fixture():
    prepared = [{
        "split": "Accurate_Retrieval", "source": "eventqa_demo", "context_index": 0,
        "chunks": ["alpha support.", "middle.", "beta support."],
        "qa_pairs": [{"qa_pair_ids": "q-1", "question": "why?", "answers": ["x"]}],
    }]
    annotation = {
        "split": "Accurate_Retrieval", "source": "eventqa_demo", "context_index": 0,
        "qa_pair_id": "q-1", "dataset_revision": PINNED_DATASET_REVISION,
        "annotation_status": "answerable",
        "evidence_sets": [{"set_id": "both", "spans": [
            {"chunk_index": 0, "start_char": 0, "end_char": 5, "role": "supporting"},
            {"chunk_index": 2, "start_char": 0, "end_char": 4, "role": "supporting"},
        ]}],
    }
    return prepared, annotation


class EvidenceAnnotationTests(unittest.TestCase):
    def test_report_output_cannot_overwrite_prepared_input(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            annotations = Path(directory) / "annotations.jsonl"
            prepared.write_text("keep\n", encoding="utf-8")
            annotations.write_text("{}\n", encoding="utf-8")
            with patch("sys.argv", [
                "evaluate_memoryagentbench_evidence",
                "--prepared", str(prepared), "--annotations", str(annotations),
                "--output", str(prepared),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(prepared.read_text(encoding="utf-8"), "keep\n")


    def test_report_output_cannot_overwrite_prepared_provenance_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            annotations = Path(directory) / "annotations.jsonl"
            manifest = Path(str(prepared) + ".manifest.json")
            prepared.write_text("{}\\n", encoding="utf-8")
            annotations.write_text("{}\\n", encoding="utf-8")
            manifest.write_text('{"keep":true}\\n', encoding="utf-8")
            with patch("sys.argv", [
                "evaluate_memoryagentbench_evidence",
                "--prepared", str(prepared), "--annotations", str(annotations),
                "--output", str(manifest),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(manifest.read_text(encoding="utf-8"), '{"keep":true}\\n')

    def test_validates_offsets_and_identity(self):
        prepared, annotation = fixture()
        result = validate_annotations(prepared, [annotation])
        self.assertEqual(result["annotations"], 1)
        self.assertEqual(result["unannotated_questions"], 0)

    def test_rejects_out_of_bounds_span(self):
        prepared, annotation = fixture()
        annotation["evidence_sets"][0]["spans"][0]["end_char"] = 500
        with self.assertRaisesRegex(ValueError, "offsets"):
            validate_annotations(prepared, [annotation])

    def test_rejects_duplicate_annotation_identity(self):
        prepared, annotation = fixture()
        with self.assertRaisesRegex(ValueError, "duplicate annotation"):
            validate_annotations(prepared, [annotation, annotation])

    def test_rejects_cross_context_identity(self):
        prepared, annotation = fixture()
        annotation["context_index"] = 9
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_annotations(prepared, [annotation])

    def test_dataset_revision_must_match_prepared_manifest(self):
        manifest = {"dataset_revision": PINNED_DATASET_REVISION}
        self.assertEqual(
            validate_dataset_revision(manifest, PINNED_DATASET_REVISION),
            PINNED_DATASET_REVISION,
        )
        with self.assertRaisesRegex(ValueError, "does not match prepared dataset manifest"):
            validate_dataset_revision(manifest, "another-revision")
        for invalid in ("", " padded ", None, True):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "trimmed, non-empty string"):
                    validate_dataset_revision(manifest, invalid)

    def test_rejects_wrong_dataset_revision(self):
        prepared, annotation = fixture()
        annotation["dataset_revision"] = "wrong-revision"
        with self.assertRaisesRegex(ValueError, "dataset_revision mismatch"):
            validate_annotations(prepared, [annotation])

    def test_rejects_ranking_with_wrong_dataset_revision(self):
        prepared, annotation = fixture()
        ranking = {
            "split": "Accurate_Retrieval", "source": "eventqa_demo",
            "context_index": 0, "qa_pair_id": "q-1",
            "dataset_revision": "wrong-revision", "condition": "bm25",
            "ranked_chunk_indices": [2, 1, 0],
        }
        with self.assertRaisesRegex(ValueError, "ranking dataset_revision mismatch"):
            score_evidence(prepared, [annotation], [ranking])


    def test_rejects_non_object_annotation(self):
        prepared, _ = fixture()
        with self.assertRaisesRegex(ValueError, "annotation must be a JSON object"):
            validate_annotations(prepared, ["not-an-object"])

    def test_rejects_non_object_evidence_set(self):
        prepared, annotation = fixture()
        annotation["evidence_sets"] = ["not-an-object"]
        with self.assertRaisesRegex(ValueError, "evidence set must be a JSON object"):
            validate_annotations(prepared, [annotation])

    def test_rejects_non_object_evidence_span(self):
        prepared, annotation = fixture()
        annotation["evidence_sets"][0]["spans"] = ["not-an-object"]
        with self.assertRaisesRegex(ValueError, "evidence span must be a JSON object"):
            validate_annotations(prepared, [annotation])

    def test_rejects_non_object_ranking(self):
        prepared, annotation = fixture()
        with self.assertRaisesRegex(ValueError, "ranking must be a JSON object"):
            score_evidence(prepared, [annotation], ["not-an-object"])


    def test_rejects_malformed_identity_field_types(self):
        prepared, annotation = fixture()
        annotation["context_index"] = True
        with self.assertRaisesRegex(ValueError, "context_index"):
            validate_annotations(prepared, [annotation])

    def test_rejects_unhashable_annotation_status(self):
        prepared, annotation = fixture()
        annotation["annotation_status"] = ["answerable"]
        with self.assertRaisesRegex(ValueError, "invalid annotation_status"):
            validate_annotations(prepared, [annotation])


    def test_rejects_blank_prepared_chunks(self):
        for chunks in ([], [""], ["   "], ["valid", None]):
            prepared, _ = fixture()
            prepared[0]["chunks"] = chunks
            with self.subTest(chunks=chunks):
                with self.assertRaisesRegex(ValueError, "non-empty list of non-empty string chunks"):
                    validate_annotations(prepared, [])

    def test_rejects_duplicate_prepared_context_identity(self):
        prepared, _ = fixture()
        duplicate = dict(prepared[0])
        duplicate["qa_pairs"] = [
            {"qa_pair_ids": "q-2", "question": "another question"}
        ]
        with self.assertRaisesRegex(ValueError, "duplicate prepared context identity"):
            validate_annotations(prepared + [duplicate], [])

    def test_rejects_blank_ranking_condition(self):
        prepared, annotation = fixture()
        ranking = {
            "split": "Accurate_Retrieval", "source": "eventqa_demo",
            "context_index": 0, "qa_pair_id": "q-1",
            "dataset_revision": PINNED_DATASET_REVISION,
            "condition": "  ", "ranked_chunk_indices": [0, 1, 2],
        }
        with self.assertRaisesRegex(ValueError, "ranking condition"):
            score_evidence(prepared, [annotation], [ranking])

    def test_rejects_whitespace_padded_ranking_condition(self):
        prepared, annotation = fixture()
        ranking = {
            "split": "Accurate_Retrieval", "source": "eventqa_demo",
            "context_index": 0, "qa_pair_id": "q-1",
            "dataset_revision": PINNED_DATASET_REVISION,
            "condition": " bm25 ", "ranked_chunk_indices": [0, 1, 2],
        }
        with self.assertRaisesRegex(ValueError, "trimmed"):
            score_evidence(prepared, [annotation], [ranking])

    def test_rejects_non_string_prepared_qa_id(self):
        prepared, _ = fixture()
        prepared[0]["qa_pairs"][0]["qa_pair_ids"] = {"id": "q-1"}
        with self.assertRaisesRegex(ValueError, "qa_pair_id must be a trimmed, non-empty string"):
            validate_annotations(prepared, [])

    def test_accepts_integer_prepared_qa_id_and_normalizes_identity(self):
        prepared, annotation = fixture()
        prepared[0]["qa_pairs"][0]["qa_pair_ids"] = 7
        annotation["qa_pair_id"] = "7"
        result = validate_annotations(prepared, [annotation])
        self.assertEqual(result["annotations"], 1)

    def test_rejects_integer_and_string_prepared_qa_id_collision(self):
        prepared, _ = fixture()
        prepared[0]["qa_pairs"].append({
            "qa_pair_id": "7", "question": "another question",
        })
        prepared[0]["qa_pairs"][0]["qa_pair_ids"] = 7
        with self.assertRaisesRegex(ValueError, "duplicate prepared QA identity"):
            validate_annotations(prepared, [])

    def test_rejects_malformed_prepared_context_identity(self):
        prepared, _ = fixture()
        prepared[0]["context_index"] = True
        with self.assertRaisesRegex(ValueError, "context_index"):
            validate_annotations(prepared, [])

    def test_rejects_unhashable_temporal_role(self):
        prepared, annotation = fixture()
        annotation["split"] = "Conflict_Resolution"
        prepared[0]["split"] = "Conflict_Resolution"
        annotation["evidence_sets"][0]["spans"][0]["temporal_role"] = ["current"]
        annotation["evidence_sets"][0]["spans"][1]["temporal_role"] = "current"
        with self.assertRaisesRegex(ValueError, "temporal_role"):
            validate_annotations(prepared, [annotation])

    def test_rejects_temporal_role_outside_conflict_resolution(self):
        prepared, annotation = fixture()
        annotation["evidence_sets"][0]["spans"][0]["temporal_role"] = "current"
        with self.assertRaisesRegex(ValueError, "only valid for Conflict_Resolution"):
            validate_annotations(prepared, [annotation])

    def test_rejects_blank_evidence_set_id(self):
        prepared, annotation = fixture()
        annotation["evidence_sets"][0]["set_id"] = "  "
        with self.assertRaisesRegex(ValueError, "evidence set id"):
            validate_annotations(prepared, [annotation])

    def test_rejects_whitespace_padded_annotation_identity(self):
        prepared, annotation = fixture()
        annotation["qa_pair_id"] = " q-1 "
        with self.assertRaisesRegex(ValueError, "trimmed"):
            validate_annotations(prepared, [annotation])

    def test_rejects_whitespace_padded_prepared_qa_id(self):
        prepared, _ = fixture()
        prepared[0]["qa_pairs"][0]["qa_pair_ids"] = " q-1 "
        with self.assertRaisesRegex(ValueError, "trimmed"):
            validate_annotations(prepared, [])

    def test_rejects_whitespace_padded_prepared_source(self):
        prepared, _ = fixture()
        prepared[0]["source"] = " eventqa_demo "
        with self.assertRaisesRegex(ValueError, "trimmed"):
            validate_annotations(prepared, [])

    def test_rejects_whitespace_padded_evidence_set_id(self):
        prepared, annotation = fixture()
        annotation["evidence_sets"][0]["set_id"] = " both "
        with self.assertRaisesRegex(ValueError, "evidence set id"):
            validate_annotations(prepared, [annotation])

    def test_rejects_whitespace_padded_nonanswerable_reason_code(self):
        prepared, annotation = fixture()
        annotation["annotation_status"] = "insufficient_context"
        annotation["evidence_sets"] = []
        annotation["reason_code"] = " missing_fact "
        with self.assertRaisesRegex(ValueError, "reason_code"):
            validate_annotations(prepared, [annotation])


    def test_prepared_manifest_verifies_jsonl_hash_and_counts(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from evaluate_memoryagentbench_evidence import verify_prepared_manifest

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared.jsonl"
            rows = [{
                "split": "Accurate_Retrieval", "source": "eventqa_demo",
                "context_index": 0, "chunks": ["fact"],
                "qa_pairs": [{"qa_pair_id": "q1", "question": "what?"}],
            }]
            payload = (json.dumps(rows[0]) + "\n").encode()
            path.write_bytes(payload)
            manifest = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-prepared",
                "dataset_id": "ai-hyz/MemoryAgentBench",
                "dataset_revision": PINNED_DATASET_REVISION,
                "split": "Accurate_Retrieval",
                "source_export_manifest_sha256": "a" * 64,
                "source_export_jsonl_sha256": "b" * 64,
                "preparation_script_sha256": "c" * 64,
                "prepared_jsonl_sha256": hashlib.sha256(payload).hexdigest(),
                "prepared_contexts": 1,
                "prepared_questions": 1,
            }
            Path(str(path) + ".manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertEqual(verify_prepared_manifest(path)["prepared_questions"], 1)
            path.write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                verify_prepared_manifest(path)

    def test_prepared_rows_and_manifest_hash_share_one_read(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from evaluate_memoryagentbench_evidence import (
            read_jsonl_with_sha256, verify_prepared_manifest,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared.jsonl"
            payload = (json.dumps({
                "split": "Accurate_Retrieval", "source": "eventqa_demo",
                "context_index": 0, "chunks": ["original"],
                "qa_pairs": [{"qa_pair_id": "q1"}],
            }) + "\n").encode()
            path.write_bytes(payload)
            rows, digest = read_jsonl_with_sha256(path)
            path.write_bytes(b'{"source":"replacement"}\n')
            manifest = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-prepared",
                "dataset_id": "ai-hyz/MemoryAgentBench",
                "dataset_revision": PINNED_DATASET_REVISION,
                "split": "Accurate_Retrieval",
                "source_export_manifest_sha256": "a" * 64,
                "source_export_jsonl_sha256": "b" * 64,
                "preparation_script_sha256": "c" * 64,
                "prepared_jsonl_sha256": hashlib.sha256(payload).hexdigest(),
            }
            Path(str(path) + ".manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertEqual(digest, manifest["prepared_jsonl_sha256"])
            self.assertEqual(rows[0]["chunks"], ["original"])
            self.assertEqual(
                verify_prepared_manifest(path, prepared_digest=digest),
                manifest,
            )

    def test_prepared_manifest_counts_reject_malformed_rows(self):
        from evaluate_memoryagentbench_evidence import _prepared_manifest_counts

        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            _prepared_manifest_counts([None])
        with self.assertRaisesRegex(ValueError, "qa_pairs must be a list"):
            _prepared_manifest_counts([{"qa_pairs": {}}])
        self.assertEqual(
            _prepared_manifest_counts([{"qa_pairs": [{"id": "q1"}]}]),
            (1, 1),
        )

    def test_read_jsonl_rejects_invalid_utf8(self):
        import tempfile
        from pathlib import Path
        from evaluate_memoryagentbench_evidence import read_jsonl
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "invalid.jsonl"
            source.write_bytes(b'{"qa_pair_id":"q1"}\n\xff\n')
            with self.assertRaisesRegex(ValueError, "invalid UTF-8"):
                read_jsonl(source)

    def test_prepared_manifest_rejects_boolean_schema_version(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from evaluate_memoryagentbench_evidence import verify_prepared_manifest

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared.jsonl"
            payload = b"{}\n"
            path.write_bytes(payload)
            manifest = {
                "schema_version": True,
                "artifact_type": "memoryagentbench-prepared",
                "prepared_jsonl_sha256": hashlib.sha256(payload).hexdigest(),
            }
            Path(str(path) + ".manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "unsupported schema"):
                verify_prepared_manifest(path)

    def test_prepared_manifest_rejects_whitespace_padded_identity(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from evaluate_memoryagentbench_evidence import verify_prepared_manifest

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared.jsonl"
            payload = b"{}\n"
            path.write_bytes(payload)
            manifest = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-prepared",
                "prepared_jsonl_sha256": hashlib.sha256(payload).hexdigest(),
                "dataset_id": " ai-hyz/MemoryAgentBench",
                "dataset_revision": "revision",
                "split": "Accurate_Retrieval",
                "source_export_manifest_sha256": "a" * 64,
                "source_export_jsonl_sha256": "b" * 64,
                "preparation_script_sha256": "c" * 64,
            }
            Path(str(path) + ".manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "dataset_id is invalid"):
                verify_prepared_manifest(path)

    def test_prepared_manifest_rejects_missing_manifest(self):
        import tempfile
        from pathlib import Path
        from evaluate_memoryagentbench_evidence import verify_prepared_manifest

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared.jsonl"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest is unreadable"):
                verify_prepared_manifest(path)

    def test_scores_complete_multihop_evidence_set(self):
        prepared, annotation = fixture()
        ranking = {
            "split": "Accurate_Retrieval", "source": "eventqa_demo", "context_index": 0,
            "qa_pair_id": "q-1", "dataset_revision": PINNED_DATASET_REVISION,
            "condition": "bm25", "ranked_chunk_indices": [2, 1, 0],
        }
        report = score_evidence(prepared, [annotation], [ranking], ks=(1, 2, 3))
        top = report["conditions"]["bm25"]
        self.assertEqual(top["top_1"]["evidence_set_hit_rate"], 0.0)
        self.assertEqual(top["top_2"]["evidence_set_hit_rate"], 0.0)
        self.assertEqual(top["top_3"]["evidence_set_hit_rate"], 1.0)
        self.assertAlmostEqual(top["top_3"]["gold_chunk_recall"], 1.0)
        self.assertAlmostEqual(top["top_3"]["evidence_set_mrr"], 1 / 3)



    def test_report_includes_annotation_coverage_denominator(self):
        prepared, annotation = fixture()
        prepared.append({
            "split": "Accurate_Retrieval", "source": "eventqa_demo",
            "context_index": 1, "chunks": ["unannotated context"],
            "qa_pairs": [{"qa_pair_ids": "q-2", "question": "what?", "answers": ["y"]}],
        })
        ranking = {
            "split": "Accurate_Retrieval", "source": "eventqa_demo", "context_index": 0,
            "qa_pair_id": "q-1", "dataset_revision": PINNED_DATASET_REVISION,
            "condition": "bm25", "ranked_chunk_indices": [0, 2],
        }
        report = score_evidence(prepared, [annotation], [ranking], ks=(1,))
        self.assertEqual(
            report["annotation_coverage"],
            {"prepared_questions": 2, "annotations": 1, "unannotated_questions": 1},
        )

    def test_rejects_duplicate_scoring_cutoffs(self):
        prepared, annotation = fixture()
        with self.assertRaisesRegex(ValueError, "duplicate cutoffs"):
            score_evidence(prepared, [annotation], [], ks=(1, 1))

    def test_rejects_non_sequence_scoring_cutoffs(self):
        prepared, annotation = fixture()
        with self.assertRaisesRegex(ValueError, "list or tuple"):
            score_evidence(prepared, [annotation], [], ks={1, 5})

    def test_rejects_missing_all_rankings_for_answerable_annotations(self):
        prepared, annotation = fixture()
        with self.assertRaisesRegex(ValueError, "at least one ranking condition"):
            score_evidence(prepared, [annotation], [])

    def test_rejects_rankings_for_nonanswerable_questions(self):
        prepared, annotation = fixture()
        annotation["annotation_status"] = "insufficient_context"
        annotation["evidence_sets"] = []
        annotation["reason_code"] = "missing_fact"
        ranking = {
            "split": "Accurate_Retrieval", "source": "eventqa_demo",
            "context_index": 0, "qa_pair_id": "q-1",
            "dataset_revision": PINNED_DATASET_REVISION, "condition": "bm25",
            "ranked_chunk_indices": [0, 1, 2],
        }
        with self.assertRaisesRegex(ValueError, "without answerable annotations"):
            score_evidence(prepared, [annotation], [ranking])

    def test_nonanswerable_question_is_not_scored_as_retrieval_failure(self):
        prepared, annotation = fixture()
        annotation["annotation_status"] = "insufficient_context"
        annotation["evidence_sets"] = []
        annotation["reason_code"] = "missing_fact"
        result = validate_annotations(prepared, [annotation])
        self.assertEqual(result["annotations"], 1)
        report = score_evidence(prepared, [annotation], [])
        self.assertEqual(report["answerable_questions"], 0)
        self.assertEqual(report["non_answerable_status_counts"]["insufficient_context"], 1)


    def test_conflict_resolution_report_discloses_temporal_roles_are_not_scored(self):
        prepared, annotation = fixture()
        prepared[0]["split"] = "Conflict_Resolution"
        annotation["split"] = "Conflict_Resolution"
        annotation["evidence_sets"][0]["spans"][0]["temporal_role"] = "current"
        annotation["evidence_sets"][0]["spans"][1]["temporal_role"] = "superseded"
        ranking = {
            "split": "Conflict_Resolution", "source": "eventqa_demo",
            "context_index": 0, "qa_pair_id": "q-1",
            "dataset_revision": PINNED_DATASET_REVISION, "condition": "bm25",
            "ranked_chunk_indices": [0, 2, 1],
        }
        report = score_evidence(prepared, [annotation], [ranking])
        self.assertEqual(
            report["temporal_role_analysis"]["status"], "not_implemented"
        )
        self.assertIn(
            "not used to stratify",
            report["temporal_role_analysis"]["note"],
        )

    def test_evidence_scorer_rejects_non_collection_inputs(self):
        prepared, annotation = fixture()
        valid_ranking = {
            "split": "Accurate_Retrieval", "source": "eventqa_demo",
            "context_index": 0, "qa_pair_id": "q-1",
            "dataset_revision": PINNED_DATASET_REVISION, "condition": "bm25",
            "ranked_chunk_indices": [0, 1, 2],
        }
        for prepared_rows, annotations, rankings, message in (
            (None, [annotation], [valid_ranking], "prepared_rows"),
            (prepared, None, [valid_ranking], "annotations"),
            (prepared, [annotation], None, "rankings"),
            (prepared, [annotation], {"not": "a list"}, "rankings"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    score_evidence(prepared_rows, annotations, rankings)


if __name__ == "__main__":
    unittest.main()
