import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_memoryagentbench_question_types import (
    PINNED_DATASET_REVISION,
    audit_question_types,
    load_and_audit,
)


class QuestionTypeAuditTests(unittest.TestCase):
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
            }) + "\\n", encoding="utf-8")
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
