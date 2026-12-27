import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_memoryagentbench_question_types import (
    DATASET_ID,
    PINNED_DATASET_REVISION,
    audit_question_types,
    load_and_audit,
)


def make_rows():
    return [{
        "split": "Accurate_Retrieval",
        "source": "eventqa_full",
        "context_index": 0,
        "qa_pairs": [
            {"question_type": "temporal"},
            {"question_type": None},
        ],
    }]


def write_artifacts(root, **overrides):
    prepared = root / "prepared.jsonl"
    raw = (json.dumps(make_rows()[0]) + "\\n").encode("utf-8")
    prepared.write_bytes(raw)
    manifest = {
        "schema_version": 1,
        "artifact_type": "memoryagentbench-prepared",
        "dataset_id": DATASET_ID,
        "dataset_revision": PINNED_DATASET_REVISION,
        "split": "Accurate_Retrieval",
        "prepared_jsonl_sha256": hashlib.sha256(raw).hexdigest(),
        "prepared_contexts": 1,
        "prepared_questions": 2,
    }
    manifest.update(overrides)
    Path(str(prepared) + ".manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return prepared


class MemoryAgentBenchQuestionTypeAuditTests(unittest.TestCase):
    def test_audit_counts_types_without_inferencing_semantics(self):
        report = audit_question_types(make_rows())
        self.assertEqual(report["total_questions"], 2)
        counts = report["groups"][0]["question_type_counts"]
        self.assertEqual(counts, {"<missing>": 1, "temporal": 1})
        self.assertIn("not mapped to current-state/history semantics", report["interpretation"])

    def test_audit_requires_a_collection(self):
        with self.assertRaisesRegex(ValueError, "prepared_rows must be a list or tuple"):
            audit_question_types({"not": "rows"})

    def test_manifest_schema_and_counts_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = write_artifacts(Path(directory))
            report = load_and_audit(prepared, str(prepared) + ".manifest.json")
            self.assertEqual(report["total_questions"], 2)
            self.assertEqual(report["dataset_revision"], PINNED_DATASET_REVISION)

    def test_manifest_rejects_invalid_schema_dataset_split_and_counts(self):
        mutations = (
            {"schema_version": True},
            {"dataset_id": "other/dataset"},
            {"split": " "},
            {"prepared_contexts": True},
            {"prepared_questions": -1},
            {"prepared_jsonl_sha256": "z" * 64},
        )
        for mutation in mutations:
            with tempfile.TemporaryDirectory() as directory:
                prepared = write_artifacts(Path(directory), **mutation)
                with self.subTest(mutation=mutation):
                    with self.assertRaises(ValueError):
                        load_and_audit(prepared, str(prepared) + ".manifest.json")

    def test_manifest_counts_and_split_must_match_prepared_rows(self):
        for mutation, message in (
            ({"prepared_contexts": 2}, "context count"),
            ({"prepared_questions": 3}, "question count"),
            ({"split": "Conflict_Resolution"}, "split does not match"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                prepared = write_artifacts(Path(directory), **mutation)
                with self.subTest(mutation=mutation):
                    with self.assertRaisesRegex(ValueError, message):
                        load_and_audit(prepared, str(prepared) + ".manifest.json")


if __name__ == "__main__":
    unittest.main()
