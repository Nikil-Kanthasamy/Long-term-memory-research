import csv
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import src.ltm.content_eval as content_eval_module

from src.ltm.content_eval import (
    load_content_cases, run_content_evaluation, validate_content_ratings, RATING_FIELDS,
)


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

            for invalid in (
                [{"topic": None}], [{"topic": 42}], [{"topic": []}],
                [{"topic": "   "}], [None],
            ):
                with self.subTest(invalid=invalid):
                    path.write_text(json.dumps(invalid), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "non-empty string topic"):
                        load_content_cases(path)

    def test_content_eval_rejects_malformed_cases_before_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            generator = Mock()
            retriever = Mock()
            invalid_cases = (
                None, {}, "topic", [], [None], [{"topic": None}],
                [{"topic": 42}], [{"topic": []}], [{"topic": "  "}],
            )
            for cases in invalid_cases:
                with self.subTest(cases=cases):
                    with self.assertRaises(ValueError):
                        run_content_evaluation(
                            object(), "alice", cases, output,
                            generator=generator, retriever=retriever,
                        )
            generator.assert_not_called()
            retriever.assert_not_called()
            self.assertFalse(output.exists())

    def test_content_eval_preflights_all_case_fields_before_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            generator = Mock()
            retriever = Mock()
            cases_and_messages = (
                ([{"topic": "valid first case"},
                  {"topic": "invalid later case", "keywords": ["valid", None]}],
                 "keywords must be"),
                ([{"topic": "valid first case"},
                  {"topic": "invalid later case", "audience": None}],
                 "audience must be"),
                ([{"topic": "valid first case"},
                  {"topic": "invalid later case", "tone": []}],
                 "tone must be"),
                ([{"topic": "valid first case"},
                  {"topic": "invalid later case", "instructions": []}],
                 "instructions must be"),
            )
            for cases, message in cases_and_messages:
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        run_content_evaluation(
                            object(), "alice", cases, output,
                            generator=generator, retriever=retriever,
                        )
            generator.assert_not_called()
            retriever.assert_not_called()
            self.assertFalse(output.exists())

    def test_content_eval_rejects_invalid_or_duplicate_case_ids_before_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            generator = Mock()
            retriever = Mock()
            for cases in (
                [{"topic": "topic", "id": 7}],
                [{"topic": "topic", "id": ""}],
                [{"topic": "topic", "id": " padded "}],
                [{"topic": "first", "id": "same"}, {"topic": "second", "id": "same"}],
            ):
                with self.subTest(cases=cases):
                    with self.assertRaisesRegex(ValueError, "id must|Duplicate"):
                        run_content_evaluation(
                            object(), "alice", cases, output,
                            generator=generator, retriever=retriever,
                        )
            generator.assert_not_called()
            retriever.assert_not_called()
            self.assertFalse(output.exists())

    def test_content_eval_load_cases_validates_all_generation_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            for invalid in (
                [{"topic": "topic", "content_type": "unknown"}],
                [{"topic": "topic", "length": "unbounded"}],
                [{"topic": "topic", "keywords": "scalar"}],
                [{"topic": "topic", "keywords": ["ok", 7]}],
            ):
                with self.subTest(invalid=invalid):
                    path.write_text(json.dumps(invalid), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_content_cases(path)

    def test_content_eval_rejects_invalid_user_id_before_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            for user_id in (None, 7, "", "  "):
                with self.subTest(user_id=user_id):
                    with self.assertRaisesRegex(ValueError, "user_id must be"):
                        run_content_evaluation(
                            object(), user_id, [{"topic": "valid"}], output,
                            generator=Mock(), retriever=Mock(return_value=[]),
                        )
                    self.assertFalse(output.exists())

    def test_content_eval_rejects_invalid_control_parameters_before_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            for kwargs, message in (
                ({"random_seed": []}, "random_seed must be an integer"),
                ({"random_seed": True}, "random_seed must be an integer"),
                ({"include_review": "no"}, "include_review must be a boolean"),
                ({"overwrite": 1}, "overwrite must be a boolean"),
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaisesRegex(ValueError, message):
                        run_content_evaluation(
                            object(), "alice", [{"topic": "valid"}], output,
                            generator=Mock(), retriever=Mock(return_value=[]), **kwargs,
                        )
                    self.assertFalse(output.exists())

    def test_content_eval_rejects_invalid_top_k_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            generator = Mock()
            retriever = Mock()
            for value in (0, -1, True, 1.5, "2", None):
                with self.subTest(top_k=value):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        run_content_evaluation(
                            object(), "alice", [{"topic": "A topic"}], output,
                            top_k=value, generator=generator, retriever=retriever,
                        )
            generator.assert_not_called()
            retriever.assert_not_called()
            self.assertFalse(output.exists())

    def test_content_eval_refuses_existing_artifacts_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "drafts").mkdir()
            (output / "drafts" / "D0001.md").write_text("stale draft", encoding="utf-8")
            (output / "manifest.jsonl").write_text('{"blind_draft_id":"OLD"}\n', encoding="utf-8")
            generator = Mock()
            with self.assertRaisesRegex(FileExistsError, "output already contains artifacts"):
                run_content_evaluation(
                    object(), "alice", [{"topic": "A topic"}], tmp,
                    generator=generator, retriever=Mock(return_value=[]),
                    include_review=False,
                )
            generator.assert_not_called()
            self.assertIn("OLD", (output / "manifest.jsonl").read_text(encoding="utf-8"))

    def test_content_eval_treats_dangling_symlink_as_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            link = output / "manifest.jsonl"
            try:
                link.symlink_to(output / "missing-target")
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            generator = Mock()
            with self.assertRaises(FileExistsError):
                run_content_evaluation(
                    object(), "alice", [{"topic": "A topic"}], tmp,
                    generator=generator, retriever=Mock(return_value=[]),
                    include_review=False,
                )
            generator.assert_not_called()
            self.assertTrue(link.is_symlink())

    def test_content_eval_overwrite_rejects_symlinked_output_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            external = root / "external"
            external.mkdir()
            sentinel = external / "drafts"
            sentinel.mkdir()
            protected = sentinel / "keep.md"
            protected.write_text("preserve external data", encoding="utf-8")
            output = root / "output"
            try:
                output.symlink_to(external, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "must not be a symlink"):
                run_content_evaluation(
                    object(), "alice", [{"topic": "A topic"}], output,
                    generator=Mock(), retriever=Mock(return_value=[]),
                    include_review=False, overwrite=True,
                )
            self.assertEqual(protected.read_text(encoding="utf-8"), "preserve external data")

    def test_content_eval_overwrite_unlinks_output_symlink_without_touching_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            external = root / "external"
            output.mkdir()
            external.mkdir()
            sentinel = external / "keep.txt"
            sentinel.write_text("preserve external data", encoding="utf-8")
            try:
                (output / "drafts").symlink_to(external, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")
            run_content_evaluation(
                object(), "alice", [{"topic": "A topic"}], output,
                generator=Mock(side_effect=["No-memory", "Memory"]),
                retriever=Mock(return_value=[]), include_review=False, overwrite=True,
            )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve external data")
            self.assertFalse((output / "drafts").is_symlink())
            self.assertTrue((output / "drafts").is_dir())

    def test_content_eval_no_clobber_closes_preflight_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_writer = content_eval_module.write_private_text
            created = []

            def racing_writer(path, text, overwrite=True):
                if not created:
                    Path(path).write_text("created by competing process", encoding="utf-8")
                    created.append(str(path))
                return original_writer(path, text, overwrite=overwrite)

            with patch("src.ltm.content_eval.write_private_text", side_effect=racing_writer):
                with self.assertRaises(FileExistsError):
                    run_content_evaluation(
                        object(), "alice", [{"topic": "A topic"}], tmp,
                        generator=Mock(return_value="draft"),
                        retriever=Mock(return_value=[]), include_review=False,
                    )
            self.assertEqual(
                Path(created[0]).read_text(encoding="utf-8"),
                "created by competing process",
            )

    def test_content_eval_overwrite_clears_old_manifest_before_new_drafts(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "drafts").mkdir()
            (output / "drafts" / "STALE.md").write_text("stale", encoding="utf-8")
            (output / "manifest.jsonl").write_text('{"blind_draft_id":"OLD"}\n', encoding="utf-8")
            generator = Mock(side_effect=["New no-memory draft", "New memory draft"])
            summary = run_content_evaluation(
                object(), "alice", [{"topic": "A topic"}], tmp,
                generator=generator, retriever=Mock(return_value=[]),
                include_review=False, overwrite=True,
            )
            manifest = [
                json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()
            ]
            self.assertEqual(summary["drafts"], 2)
            self.assertEqual(len(manifest), 2)
            self.assertTrue(all(row["blind_draft_id"] != "OLD" for row in manifest))
            self.assertFalse((output / "drafts" / "STALE.md").exists())

    def test_content_rating_validation_rejects_non_object_manifest_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.jsonl"
            ratings_path = Path(tmp) / "ratings.csv"
            for record in ("[]", "null", '"text"', "42"):
                with self.subTest(record=record):
                    manifest_path.write_text(record + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "records must be JSON objects"):
                        validate_content_ratings(ratings_path, manifest_path)

    def test_content_rating_validation_detects_modified_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_content_evaluation(
                object(), "alice", [{"topic": "A topic"}], tmp,
                generator=Mock(side_effect=["No-memory", "Memory"]),
                retriever=Mock(return_value=[]), include_review=False,
            )
            manifest_path = Path(tmp) / "manifest.jsonl"
            record = json.loads(manifest_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(record["draft_sha256"])
            draft_path = Path(tmp) / record["draft_file"]
            draft_path.write_text("modified after generation", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "draft integrity check failed"):
                validate_content_ratings(
                    Path(tmp) / "ratings_template.csv", manifest_path
                )
            reviewer_draft = Path(tmp) / record["reviewer_draft_file"]
            draft_path.write_text(reviewer_draft.read_text(encoding="utf-8"), encoding="utf-8")
            reviewer_draft.write_text("reviewer copy modified", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "draft integrity check failed"):
                validate_content_ratings(
                    Path(tmp) / "ratings_template.csv", manifest_path
                )

    def test_content_rating_validation_rejects_manifest_draft_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.jsonl"
            manifest_path.write_text(json.dumps({
                "blind_draft_id": "D1", "case_id": "case-1",
                "condition": "memory", "draft_file": "../outside.md",
                "reviewer_draft_file": "../outside.md", "draft_sha256": "0" * 64,
            }) + "\n", encoding="utf-8")
            ratings_path = Path(tmp) / "ratings.csv"
            ratings_path.write_text(
                "reviewer_id,blind_draft_id," + ",".join(RATING_FIELDS) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "escapes the evaluation output"):
                validate_content_ratings(ratings_path, manifest_path)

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
            self.assertTrue((packet / "RUBRIC.md").exists())
            brief_files = sorted((packet / "briefs").glob("*.json"))
            self.assertEqual(len(brief_files), 3)
            brief = json.loads(brief_files[0].read_text(encoding="utf-8"))
            self.assertEqual(brief["topic"], "AI memory")
            self.assertIn("audience", brief)
            self.assertNotIn("condition", brief)
            self.assertNotIn("memory_ids", brief)
            self.assertTrue((Path(tmp) / "adjudications_template.csv").exists())
            self.assertFalse((packet / "adjudications_template.csv").exists())
            packet_drafts = sorted((packet / "drafts").glob("*.md"))
            self.assertEqual(len(packet_drafts), 3)
            self.assertEqual(
                {path.name for path in packet_drafts},
                {path.name for path in (Path(tmp) / "drafts").glob("*.md")},
            )
            self.assertFalse((packet / "manifest.jsonl").exists())
            self.assertFalse((packet / "summary.json").exists())
            packet_text = "\n".join(
                path.read_text(encoding="utf-8") for path in packet.rglob("*")
                if path.is_file()
            )
            self.assertIn("unsupported_claims uses the opposite direction", packet_text)
            self.assertIn("1 = no identifiable", packet_text)
            self.assertIn("5 = pervasive unsupported" + chr(10) + "claims", packet_text)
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


    def test_validate_ratings_preserves_missing_and_redacts_reviewer_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"blind_draft_id": "D0001", "case_id": "case-a",
                            "condition": "no_memory"}) + "\n" +
                json.dumps({"blind_draft_id": "D0002", "case_id": "case-a",
                            "condition": "memory"}) + "\n",
                encoding="utf-8",
            )
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS, "reviewer_notes"]
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "reviewer_id": "reviewer-secret", "blind_draft_id": "D0001",
                    **{field: "4" for field in RATING_FIELDS},
                    "reviewer_notes": "private reviewer note",
                })
                writer.writerow({
                    "reviewer_id": "reviewer-secret", "blind_draft_id": "D0002",
                    **{field: "" for field in RATING_FIELDS},
                    "reviewer_notes": "another private note",
                })
            output = Path(tmp) / "aggregate.json"
            report = validate_content_ratings(ratings, manifest, output)
            self.assertEqual(report["ratings_rows"], 2)
            self.assertEqual(report["reviewer_count"], 1)
            self.assertEqual(report["missing_rating_cells"], len(RATING_FIELDS))
            self.assertEqual(report["conditions"]["no_memory"]["relevance"]["mean"], 4)
            self.assertIsNone(report["conditions"]["memory"]["relevance"]["mean"])
            saved = output.read_text(encoding="utf-8")
            self.assertNotIn("reviewer-secret", saved)
            self.assertNotIn("private reviewer note", saved)
            self.assertEqual(json.loads(saved)["schema_version"], 2)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)

    def test_validate_ratings_rejects_duplicates_unknown_ids_and_bad_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "blind_draft_id": "D0001", "case_id": "case-a",
                "condition": "no_memory",
            }) + "\n", encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            def write_rows(rows):
                with ratings.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            valid = {"reviewer_id": "r1", "blind_draft_id": "D0001",
                     **{field: "3" for field in RATING_FIELDS}}
            write_rows([valid, valid])
            with self.assertRaisesRegex(ValueError, "Duplicate reviewer/draft"):
                validate_content_ratings(ratings, manifest)
            write_rows([{**valid, "blind_draft_id": "D9999"}])
            with self.assertRaisesRegex(ValueError, "Unknown blind_draft_id"):
                validate_content_ratings(ratings, manifest)
            write_rows([{**valid, "relevance": "6"}])
            with self.assertRaisesRegex(ValueError, "integer from 1 to 5"):
                validate_content_ratings(ratings, manifest)

    def test_matched_analysis_averages_reviewers_before_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            records = []
            for case_id, ids in {
                "private-case-a": {"no_memory": "D1", "memory": "D2", "memory_plus_review": "D3"},
                "private-case-b": {"no_memory": "D4", "memory": "D5"},
            }.items():
                for condition, blind_id in ids.items():
                    records.append({"blind_draft_id": blind_id, "case_id": case_id, "condition": condition})
            manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS, "reviewer_notes"]
            values = {"D1": [2, 2], "D2": [4, 4, 4], "D3": [5],
                      "D4": [3], "D5": [5]}
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for blind_id, scores in values.items():
                    for index, score in enumerate(scores):
                        writer.writerow({
                            "reviewer_id": f"reviewer-{index}",
                            "blind_draft_id": blind_id,
                            **{field: str(score) for field in RATING_FIELDS},
                            "reviewer_notes": "do not export",
                        })
            report = validate_content_ratings(ratings, manifest, bootstrap_resamples=200, bootstrap_seed=7)
            comparison = report["matched_condition_comparisons"]["memory_minus_no_memory"]["relevance"]
            self.assertEqual(comparison["n_matched_cases"], 2)
            self.assertEqual(comparison["mean_paired_difference"], 2.0)
            self.assertEqual(comparison["cases_missing_or_unrated"], 0)
            self.assertTrue(any("higher means more unsupported claims" in note for note in report["notes"]))
            self.assertEqual(report["conditions"]["memory"]["relevance"]["mean_of_draft_means"], 4.5)
            self.assertEqual(report["conditions"]["no_memory"]["relevance"]["mean_of_draft_means"], 2.5)
            self.assertNotIn("private-case-a", json.dumps(report))
            self.assertNotIn("D1", json.dumps(report))
            self.assertNotIn("reviewer-0", json.dumps(report))
            self.assertNotIn("do not export", json.dumps(report))
            repeated = validate_content_ratings(ratings, manifest, bootstrap_resamples=200, bootstrap_seed=7)
            self.assertEqual(
                comparison["bootstrap_95_percentile_interval"],
                repeated["matched_condition_comparisons"]["memory_minus_no_memory"]["relevance"]["bootstrap_95_percentile_interval"],
            )
            review_pair = report["matched_condition_comparisons"]["memory_plus_review_minus_no_memory"]["relevance"]
            self.assertEqual(review_pair["n_matched_cases"], 1)
            self.assertEqual(review_pair["cases_missing_or_unrated"], 1)

    def test_matched_analysis_rejects_duplicate_case_condition_and_bad_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            duplicate = [
                {"blind_draft_id": "D1", "case_id": "case", "condition": "memory"},
                {"blind_draft_id": "D2", "case_id": "case", "condition": "memory"},
            ]
            manifest.write_text("".join(json.dumps(row) + "\n" for row in duplicate), encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            ratings.write_text("reviewer_id,blind_draft_id," + ",".join(RATING_FIELDS) + "\nr,D1," + ",".join(["3"] * len(RATING_FIELDS)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "more than one draft"):
                validate_content_ratings(ratings, manifest)
            manifest.write_text(json.dumps({"blind_draft_id": "D1", "case_id": "case", "condition": "memory"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer from 1 to 1000000"):
                validate_content_ratings(ratings, manifest, bootstrap_resamples=0)
            with self.assertRaisesRegex(ValueError, "1 to 1000000"):
                validate_content_ratings(ratings, manifest, bootstrap_resamples=1_000_001)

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

    def test_inter_rater_agreement_reports_exact_and_weighted_kappa_without_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text("".join(json.dumps({
                "blind_draft_id": f"D{i}", "case_id": f"case-{i}", "condition": "memory"
            }) + "\n" for i in range(1, 5)), encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            values = {"D1": (1, 1), "D2": (2, 2), "D3": (3, 4), "D4": (5, 5)}
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for draft_id, (left, right) in values.items():
                    for reviewer, score in (("private-A", left), ("private-B", right)):
                        writer.writerow({
                            "reviewer_id": reviewer, "blind_draft_id": draft_id,
                            **{field: str(score) for field in RATING_FIELDS},
                        })
            report = validate_content_ratings(ratings, manifest)
            agreement = report["inter_rater_agreement"]["relevance"]
            self.assertEqual(agreement["paired_ratings"], 4)
            self.assertEqual(agreement["reviewer_pairs_with_overlap"], 1)
            self.assertEqual(agreement["exact_agreement"], 0.75)
            self.assertIsNotNone(agreement["cohens_kappa_unweighted_macro"])
            self.assertIsNotNone(agreement["cohens_kappa_quadratic_weighted_macro"])
            self.assertNotIn("private-A", json.dumps(report))
            self.assertNotIn("private-B", json.dumps(report))

    def test_inter_rater_agreement_handles_missing_and_undefined_kappa(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text("".join(json.dumps({
                "blind_draft_id": f"D{i}", "case_id": f"case-{i}", "condition": "memory"
            }) + "\n" for i in range(1, 3)), encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for draft_id in ("D1", "D2"):
                    for reviewer in ("reviewer-one", "reviewer-two"):
                        writer.writerow({
                            "reviewer_id": reviewer, "blind_draft_id": draft_id,
                            **{field: "3" for field in RATING_FIELDS},
                        })
            report = validate_content_ratings(ratings, manifest)
            agreement = report["inter_rater_agreement"]["relevance"]
            self.assertEqual(agreement["paired_ratings"], 2)
            self.assertEqual(agreement["exact_agreement"], 1.0)
            self.assertIsNone(agreement["cohens_kappa_unweighted_macro"])
            self.assertIsNone(agreement["cohens_kappa_quadratic_weighted_macro"])


    def test_adjudications_are_validated_and_reported_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "blind_draft_id": "D1", "case_id": "case-a", "condition": "memory"
            }) + "\n", encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for reviewer, score in (("r1-private", "2"), ("r2-private", "4")):
                    writer.writerow({
                        "reviewer_id": reviewer, "blind_draft_id": "D1",
                        **{field: score for field in RATING_FIELDS},
                    })
            adjudications = Path(tmp) / "adjudications.csv"
            adjudication_fields = [
                "blind_draft_id", "dimension", "final_score",
                "adjudicator_id", "decision_date", "rationale",
            ]
            with adjudications.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=adjudication_fields)
                writer.writeheader()
                writer.writerow({
                    "blind_draft_id": "D1", "dimension": "relevance",
                    "final_score": "3", "adjudicator_id": "adjudicator-private",
                    "decision_date": "2026-12-04", "rationale": "Resolved using brief requirements",
                })
            report = validate_content_ratings(ratings, manifest, adjudications_path=adjudications)
            self.assertEqual(report["adjudications"]["records"], 1)
            self.assertEqual(report["adjudications"]["by_dimension"]["relevance"], 1)
            self.assertEqual(report["conditions"]["memory"]["relevance"]["mean"], 3)
            serialized = json.dumps(report)
            self.assertNotIn("adjudicator-private", serialized)
            self.assertNotIn("Resolved using brief", serialized)
            self.assertNotIn("r1-private", serialized)

    def test_adjudications_reject_duplicates_and_invalid_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "blind_draft_id": "D1", "case_id": "case-a", "condition": "memory"
            }) + "\n", encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
            adjudications = Path(tmp) / "adjudications.csv"
            fields = ["blind_draft_id", "dimension", "final_score", "adjudicator_id", "decision_date", "rationale"]
            row = {
                "blind_draft_id": "D1", "dimension": "relevance", "final_score": "3",
                "adjudicator_id": "a1", "decision_date": "2026-12-04", "rationale": "Reason",
            }
            def validate(rows):
                with adjudications.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                return validate_content_ratings(ratings, manifest, adjudications_path=adjudications)
            with self.assertRaisesRegex(ValueError, "Duplicate adjudication"):
                validate([row, row])
            with self.assertRaisesRegex(ValueError, "integer from 1 to 5"):
                validate([{**row, "final_score": "9"}])
            for invalid_date in ("yesterday", "20261204", "2026-12-4", "2026-W49-5"):
                with self.subTest(decision_date=invalid_date):
                    with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
                        validate([{**row, "decision_date": invalid_date}])


    def test_rating_report_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "blind_draft_id": "D1", "case_id": "case-a", "condition": "memory"
            }) + "\n", encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=fields).writeheader()
            output = Path(tmp) / "report.json"
            output.write_text("preserve-me", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                validate_content_ratings(ratings, manifest, output)
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve-me")
            report = validate_content_ratings(ratings, manifest, output, overwrite=True)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), report)

    def test_rating_report_cannot_overwrite_any_input_even_with_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "blind_draft_id": "D1", "case_id": "case-a", "condition": "memory"
            }) + "\\n", encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            ratings.write_text("reviewer_id,blind_draft_id\\n", encoding="utf-8")
            adjudications = Path(tmp) / "adjudications.csv"
            adjudications.write_text("blind_draft_id,dimension,final_score\\n", encoding="utf-8")
            for source in (ratings, manifest, adjudications):
                original = source.read_bytes()
                with self.subTest(source=source.name):
                    with self.assertRaisesRegex(ValueError, "aliases input"):
                        validate_content_ratings(
                            ratings, manifest, output_path=source,
                            adjudications_path=adjudications, overwrite=True,
                        )
                    self.assertEqual(source.read_bytes(), original)

    def test_rating_and_adjudication_csv_accept_utf8_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "blind_draft_id": "D1", "case_id": "case-a", "condition": "memory"
            }) + "\n", encoding="utf-8")
            ratings = Path(tmp) / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            row = ["reviewer-1", "D1", *["4"] * len(RATING_FIELDS)]
            ratings.write_text(
                "\ufeff" + ",".join(fields) + "\n" + ",".join(row) + "\n",
                encoding="utf-8",
            )
            adjudications = Path(tmp) / "adjudications.csv"
            adjudication_fields = [
                "blind_draft_id", "dimension", "final_score",
                "adjudicator_id", "decision_date", "rationale",
            ]
            adjudication_row = ["D1", "relevance", "4", "adjudicator-1", "2026-12-06", "Reviewed"]
            adjudications.write_text(
                "\ufeff" + ",".join(adjudication_fields) + "\n"
                + ",".join(adjudication_row) + "\n",
                encoding="utf-8",
            )
            report = validate_content_ratings(
                ratings, manifest, adjudications_path=adjudications,
            )
            self.assertEqual(report["ratings_rows"], 1)
            self.assertEqual(report["conditions"]["memory"]["relevance"]["mean"], 4)
            self.assertEqual(report["adjudications"]["records"], 1)



    def test_rating_manifest_rejects_noncanonical_ids_and_unknown_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ratings = root / "ratings.csv"
            fields = ["reviewer_id", "blind_draft_id", *RATING_FIELDS]
            with ratings.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "reviewer_id": "r1", "blind_draft_id": "D1",
                    **{field: "3" for field in RATING_FIELDS},
                })
            manifest = root / "manifest.jsonl"
            invalid_records = (
                {"blind_draft_id": " D1", "case_id": "case-a", "condition": "memory"},
                {"blind_draft_id": "D1", "case_id": " case-a ", "condition": "memory"},
                {"blind_draft_id": "D1", "case_id": "case-a", "condition": "unknown"},
                {"blind_draft_id": "D1", "case_id": "case-a", "condition": ["memory"]},
            )
            for record in invalid_records:
                with self.subTest(record=record):
                    manifest.write_text(json.dumps(record) + "\\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        validate_content_ratings(ratings, manifest)


if __name__ == "__main__":
    unittest.main()
