import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_memoryagentbench import audit_rows, main


def make_row(source="eventqa_full", pair_id="qa-1"):
    return {
        "context": "private synthetic context",
        "questions": ["synthetic question"],
        "answers": [["synthetic answer", "alias"]],
        "metadata": {
            "source": source,
            "qa_pair_ids": [pair_id],
            "question_dates": ["2024-01-01"],
            "question_types": ["temporal"],
            "haystack_sessions": [
                [[
                    {"content": "synthetic turn", "has_answer": True, "role": "user"}
                ]]
            ],
        },
    }


class MemoryAgentBenchAuditTests(unittest.TestCase):

    def test_cli_report_cannot_overwrite_adjacent_export_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "export.jsonl"
            manifest = Path(str(source) + ".manifest.json")
            source.write_text("not-read-because-preflight-fails\\n", encoding="utf-8")
            manifest.write_text('{"preserve": true}', encoding="utf-8")
            before = manifest.read_text(encoding="utf-8")
            with patch("sys.argv", [
                "audit_memoryagentbench", str(source),
                "--output", str(manifest), "--overwrite",
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(manifest.read_text(encoding="utf-8"), before)

    def test_counts_primary_sources_without_emitting_text(self):
        rows = [make_row(), make_row("factconsolidation_mh_32k", "qa-2"), make_row("longmemeval_s*", "qa-3")]
        result = audit_rows(rows)
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["questions"], 3)
        self.assertEqual(result["sources"]["eventqa_full"], 1)
        self.assertEqual(result["sources"]["factconsolidation_mh_32k"], 1)
        self.assertEqual(result["primary_source_rows"], 2)
        self.assertEqual(result["primary_source_questions"], 2)
        self.assertEqual(result["excluded_source_rows"], 1)
        self.assertEqual(result["turns"], 3)
        self.assertEqual(result["answer_marked_turns"], 3)
        self.assertEqual(result["source_turns"]["eventqa_full"], 1)
        self.assertEqual(result["source_answer_marked_turns"]["eventqa_full"], 1)
        self.assertEqual(result["source_chunk_sessions"]["eventqa_full"], 1)
        self.assertNotIn("synthetic context", str(result))
        self.assertNotIn("synthetic answer", str(result))

    def test_rejects_blank_question_and_answer_alias(self):
        row = make_row()
        row["questions"] = ["   "]
        with self.assertRaisesRegex(ValueError, "questions must be"):
            audit_rows([row])

        row = make_row()
        row["answers"] = [["   "]]
        with self.assertRaisesRegex(ValueError, "answer aliases"):
            audit_rows([row])

    def test_accepts_integer_qa_ids_and_rejects_normalized_collisions(self):
        result = audit_rows([make_row(pair_id=7)])
        self.assertEqual(result["qa_pair_ids"], 1)

        row = make_row()
        row["questions"] = ["first", "second"]
        row["answers"] = [["one"], ["two"]]
        row["metadata"]["qa_pair_ids"] = [7, "7"]
        row["metadata"]["question_dates"] = ["2024-01-01", "2024-01-02"]
        row["metadata"]["question_types"] = ["temporal", "temporal"]
        with self.assertRaisesRegex(ValueError, "duplicate qa_pair_id within row"):
            audit_rows([row])

    def test_rejects_question_answer_misalignment(self):
        row = make_row()
        row["answers"] = []
        with self.assertRaisesRegex(ValueError, "align one-to-one"):
            audit_rows([row])

    def test_allows_reused_pair_ids_across_context_rows(self):
        result = audit_rows([make_row(pair_id="same"), make_row(pair_id="same")])
        self.assertEqual(result["qa_pair_ids"], 2)
        self.assertEqual(result["qa_pair_ids_unique_within_rows"], 2)

    def test_rejects_duplicate_pair_ids_within_one_context_row(self):
        row = make_row()
        row["questions"] = ["q1", "q2"]
        row["answers"] = [["a1"], ["a2"]]
        row["metadata"]["qa_pair_ids"] = ["same", "same"]
        row["metadata"]["question_dates"] = ["2024-01-01", "2024-01-02"]
        row["metadata"]["question_types"] = ["temporal", "temporal"]
        with self.assertRaisesRegex(ValueError, "duplicate qa_pair_id within row") as raised:
            audit_rows([row])
        self.assertNotIn("same", str(raised.exception))

    def test_accepts_nested_haystack_session_annotation(self):
        result = audit_rows([make_row()])
        self.assertEqual(result["chunk_sessions"], 1)
        self.assertEqual(result["turns"], 1)

    def test_rejects_missing_source(self):
        row = make_row()
        del row["metadata"]["source"]
        with self.assertRaisesRegex(ValueError, "metadata.source"):
            audit_rows([row])


if __name__ == "__main__":
    unittest.main()
