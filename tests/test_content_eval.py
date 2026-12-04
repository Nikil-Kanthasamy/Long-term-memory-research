import csv
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.ltm.content_eval import load_content_cases, run_content_evaluation


class ContentEvaluationTests(unittest.TestCase):
    def test_load_cases_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_content_cases(path)
            path.write_text(json.dumps([{"id": "missing-topic"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_content_cases(path)

    def test_three_conditions_use_blind_filenames_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            generator = Mock(side_effect=[
                "No-memory draft", "Memory draft", "Review-condition draft",
                '{"clarity":"ok","structure":"ok","audience_fit":"ok","tone_consistency":"ok","factual_risk":"check","improvements":[]}',
                "Reviewed and improved draft",
            ])
            retriever = Mock(return_value=[{"id": 8, "content": "Context"}])
            summary = run_content_evaluation(
                object(), "user-a", [{"id": "brief-a", "topic": "AI memory"}],
                tmp, generator=generator, retriever=retriever, random_seed=19,
            )
            self.assertEqual(summary["drafts"], 3)
            self.assertTrue(summary["manifest_is_private"])
            packet = Path(tmp) / "reviewer_packet"
            self.assertTrue(summary["reviewer_packet_excludes_manifest"])
            self.assertTrue((packet / "ratings_template.csv").exists())
            self.assertTrue((packet / "README.txt").exists())
            packet_drafts = sorted((packet / "drafts").glob("*.md"))
            self.assertEqual(len(packet_drafts), 3)
            self.assertEqual(
                {path.name for path in packet_drafts},
                {path.name for path in (Path(tmp) / "drafts").glob("*.md")},
            )
            self.assertFalse((packet / "manifest.jsonl").exists())
            self.assertFalse((packet / "summary.json").exists())
            packet_text = "\\n".join(
                path.read_text(encoding="utf-8") for path in packet.rglob("*")
                if path.is_file()
            )
            self.assertNotIn("memory_plus_review", packet_text)
            self.assertNotIn("no_memory", packet_text)
            with (packet / "ratings_template.csv").open(encoding="utf-8") as handle:
                packet_rows = list(csv.DictReader(handle))
            self.assertEqual(
                {row["blind_draft_id"] for row in packet_rows},
                {"D0001", "D0002", "D0003"},
            )
            self.assertEqual(retriever.call_count, 2)
            self.assertFalse((Path(tmp) / "drafts/case-001-no_memory.md").exists())
            draft_files = sorted((Path(tmp) / "drafts").glob("*.md"))
            self.assertEqual(len(draft_files), 3)
            self.assertTrue(all(path.stem.startswith("D") for path in draft_files))
            with (Path(tmp) / "ratings_template.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertIn("reviewer_id", rows[0])
            self.assertEqual({row["blind_draft_id"] for row in rows}, {"D0001", "D0002", "D0003"})
            records = [
                json.loads(line)
                for line in (Path(tmp) / "manifest.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [r["condition"] for r in records],
                ["no_memory", "memory", "memory_plus_review"],
            )
            self.assertIn("editorial_review", records[-1])
            self.assertTrue(records[-1]["review_applied"])
            self.assertTrue((Path(tmp) / records[-1]["pre_review_draft_file"]).exists())
            reviewed_path = Path(tmp) / records[-1]["draft_file"]
            self.assertEqual(reviewed_path.read_text(encoding="utf-8").strip(),
                             "Reviewed and improved draft")
            self.assertEqual(generator.call_count, 5)
            if os.name == "posix":
                private_artifacts = [
                    *draft_files,
                    reviewed_path,
                    Path(tmp) / records[-1]["pre_review_draft_file"],
                    Path(tmp) / "manifest.jsonl",
                    Path(tmp) / "ratings_template.csv",
                    Path(tmp) / "summary.json",
                    *[path for path in packet.rglob("*") if path.is_file()],
                ]
                for artifact in private_artifacts:
                    with self.subTest(artifact=artifact.name):
                        self.assertEqual(stat.S_IMODE(artifact.stat().st_mode), 0o600)

    def test_review_condition_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            generator = Mock(side_effect=["No-memory draft", "Memory draft"])
            summary = run_content_evaluation(
                object(), "user-a", [{"topic": "A"}], tmp,
                include_review=False, generator=generator,
                retriever=Mock(return_value=[]),
            )
            self.assertEqual(summary["conditions"], ["no_memory", "memory"])
            self.assertEqual(generator.call_count, 2)


if __name__ == "__main__":
    unittest.main()
