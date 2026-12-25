import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.audit_memoryagentbench_question_types import (
    main,
    PINNED_DATASET_REVISION,
    audit_question_types,
    load_and_audit,
)


class QuestionTypeAuditTests(unittest.TestCase):
    def test_question_type_audit_rejects_output_aliasing_reader_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared.jsonl"
            manifest = root / "reader-manifest.json"
            prepared.write_text("{}\\n", encoding="utf-8")
            manifest.write_text("{}\\n", encoding="utf-8")
            with patch("sys.argv", [
                "audit_memoryagentbench_question_types",
                "--prepared", str(prepared), "--manifest", str(manifest),
                "--output", str(manifest),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(manifest.read_text(encoding="utf-8"), "{}\\n")

    def test_counts_values_and_missing_metadata_without_classifying_semantics(self):
        rows = [
            {
                "split": "Conflict_Resolution",
                "source": "factconsolidation_demo",
                "qa_pairs": [
                    {"question_type": "single-hop"},
                    {"question_type": "multi-hop"},
                    {"question_type": None},
                ],
            }
        ]
        report = audit_question_types(rows)
        self.assertEqual(report["total_questions"], 3)
        self.assertEqual(
            report["groups"][0]["question_type_counts"],
            {"<missing>": 1, "multi-hop": 1, "single-hop": 1},
        )
        self.assertIn("not mapped", report["interpretation"])

    def test_marks_invalid_question_type_metadata(self):
        report = audit_question_types([{
            "split": "Conflict_Resolution",
            "source": "factconsolidation_demo",
            "qa_pairs": [{"question_type": " padded "}, {"question_type": 4}],
        }])
        self.assertEqual(
            report["groups"][0]["question_type_counts"], {"<invalid>": 2}
        )

    def test_rejects_malformed_context_and_qa_shapes(self):
        with self.assertRaisesRegex(ValueError, "must be an object"):
            audit_question_types(["not an object"])
        with self.assertRaisesRegex(ValueError, "qa_pairs must be a list"):
            audit_question_types([{
                "split": "Conflict_Resolution",
                "source": "factconsolidation_demo",
                "qa_pairs": {},
            }])

    def test_manifest_hash_and_revision_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            manifest_path = Path(str(prepared) + ".manifest.json")
            prepared.write_text(json.dumps({
                "split": "Conflict_Resolution",
                "source": "factconsolidation_demo",
                "qa_pairs": [{"question_type": "multi-hop"}],
            }) + "\n", encoding="utf-8")
            manifest = {
                "artifact_type": "memoryagentbench-prepared",
                "dataset_revision": PINNED_DATASET_REVISION,
                "prepared_jsonl_sha256": hashlib.sha256(
                    prepared.read_bytes()
                ).hexdigest(),
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = load_and_audit(prepared, manifest_path)
            self.assertEqual(report["total_questions"], 1)
            self.assertEqual(report["dataset_revision"], PINNED_DATASET_REVISION)
            prepared.write_text(prepared.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                load_and_audit(prepared, manifest_path)

    def test_question_type_audit_uses_rows_from_hashed_read(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            manifest_path = Path(str(prepared) + ".manifest.json")
            original = json.dumps({
                "split": "Conflict_Resolution",
                "source": "factconsolidation_demo",
                "qa_pairs": [{"question_type": "multi-hop"}],
            }).encode("utf-8") + b"\n"
            prepared.write_bytes(original)
            manifest_path.write_text(json.dumps({
                "artifact_type": "memoryagentbench-prepared",
                "dataset_revision": PINNED_DATASET_REVISION,
                "prepared_jsonl_sha256": hashlib.sha256(original).hexdigest(),
            }), encoding="utf-8")
            rows, digest = __import__(
                "scripts.audit_memoryagentbench_question_types",
                fromlist=["read_jsonl_with_sha256"],
            ).read_jsonl_with_sha256(prepared)
            prepared.write_text(
                json.dumps({
                    "split": "Conflict_Resolution", "source": "replacement",
                    "qa_pairs": [{"question_type": "replacement"}],
                }) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(digest, hashlib.sha256(original).hexdigest())
            self.assertEqual(rows[0]["source"], "factconsolidation_demo")
            # The audited rows are a snapshot; later path replacement cannot alter them.
            self.assertEqual(audit_question_types(rows)["groups"][0]["question_type_counts"], {"multi-hop": 1})

    def test_report_fingerprints_the_exact_manifest_bytes_it_validated(self):
        from unittest.mock import patch
        import scripts.audit_memoryagentbench_question_types as audit

        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            manifest_path = Path(str(prepared) + ".manifest.json")
            prepared_payload = json.dumps({
                "split": "Conflict_Resolution",
                "source": "factconsolidation_demo",
                "qa_pairs": [{"question_type": "multi-hop"}],
            }).encode("utf-8") + b"\n"
            prepared.write_bytes(prepared_payload)
            manifest_payload = json.dumps({
                "artifact_type": "memoryagentbench-prepared",
                "dataset_revision": PINNED_DATASET_REVISION,
                "prepared_jsonl_sha256": hashlib.sha256(prepared_payload).hexdigest(),
            }).encode("utf-8")
            manifest_path.write_bytes(manifest_payload)
            original_reader = audit.read_jsonl_with_sha256

            def replace_manifest_after_prepared_read(path):
                rows, digest = original_reader(path)
                manifest_path.write_text('{"artifact_type":"replacement"}', encoding="utf-8")
                return rows, digest

            with patch.object(
                audit, "read_jsonl_with_sha256",
                side_effect=replace_manifest_after_prepared_read,
            ):
                report = audit.load_and_audit(prepared, manifest_path)

            self.assertEqual(
                report["prepared_manifest_sha256"],
                hashlib.sha256(manifest_payload).hexdigest(),
            )
            self.assertNotEqual(
                report["prepared_manifest_sha256"],
                hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            )

    def test_rejects_unpinned_dataset_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            manifest_path = Path(str(prepared) + ".manifest.json")
            prepared.write_text("", encoding="utf-8")
            manifest_path.write_text(json.dumps({
                "artifact_type": "memoryagentbench-prepared",
                "dataset_revision": "other",
                "prepared_jsonl_sha256": hashlib.sha256(b"").hexdigest(),
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not the pinned revision"):
                load_and_audit(prepared, manifest_path)


if __name__ == "__main__":
    unittest.main()
