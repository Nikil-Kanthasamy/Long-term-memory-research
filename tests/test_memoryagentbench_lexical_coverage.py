import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_memoryagentbench_lexical_coverage import evaluate, flatten_aliases, normalize_answer, retrieval_query, main


class MemoryAgentBenchLexicalCoverageTests(unittest.TestCase):
    def test_report_output_cannot_overwrite_prepared_input(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            prepared.write_text("keep\\n", encoding="utf-8")
            with patch("sys.argv", [
                "evaluate_memoryagentbench_lexical_coverage",
                "--prepared", str(prepared), "--output", str(prepared),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(prepared.read_text(encoding="utf-8"), "keep\\n")


    def test_report_output_cannot_overwrite_prepared_provenance_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            manifest = Path(str(prepared) + ".manifest.json")
            prepared.write_text("{}\\n", encoding="utf-8")
            manifest.write_text('{"keep":true}\\n', encoding="utf-8")
            with patch("sys.argv", [
                "evaluate_memoryagentbench_lexical_coverage",
                "--prepared", str(prepared), "--output", str(manifest),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(manifest.read_text(encoding="utf-8"), '{"keep":true}\\n')

    def test_cli_verifies_prepared_manifest_and_records_exact_input_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            output = Path(directory) / "report.json"
            payload = (json.dumps({
                "split": "Accurate_Retrieval",
                "source": "factconsolidation_test",
                "context_index": 0,
                "chunks": ["A meeting happened in Paris."],
                "qa_pairs": [{
                    "qa_pair_id": "q1",
                    "question": "Where did the meeting happen?",
                    "answers": ["Paris"],
                }],
            }) + "\n").encode("utf-8")
            prepared.write_bytes(payload)
            manifest = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-prepared",
                "dataset_id": "ai-hyz/MemoryAgentBench",
                "dataset_revision": "pinned",
                "split": "Accurate_Retrieval",
                "prepared_jsonl_sha256": hashlib.sha256(payload).hexdigest(),
                "prepared_contexts": 1,
                "prepared_questions": 1,
                "source_export_manifest_sha256": "a" * 64,
                "source_export_jsonl_sha256": "b" * 64,
                "preparation_script_sha256": "c" * 64,
            }
            manifest_payload = json.dumps(manifest).encode("utf-8")
            Path(str(prepared) + ".manifest.json").write_bytes(manifest_payload)
            with patch("sys.argv", [
                "evaluate_memoryagentbench_lexical_coverage",
                "--prepared", str(prepared), "--output", str(output),
            ]):
                main()
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                report["reproducibility"]["prepared_jsonl_sha256"],
                hashlib.sha256(payload).hexdigest(),
            )
            self.assertEqual(
                report["reproducibility"]["prepared_manifest_sha256"],
                hashlib.sha256(manifest_payload).hexdigest(),
            )
            self.assertEqual(report["reproducibility"]["dataset_revision"], "pinned")

    def test_cli_rejects_prepared_manifest_count_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared.jsonl"
            output = Path(directory) / "report.json"
            payload = (json.dumps({
                "split": "Accurate_Retrieval",
                "source": "factconsolidation_test",
                "context_index": 0,
                "chunks": ["A meeting happened in Paris."],
                "qa_pairs": [{
                    "qa_pair_id": "q1",
                    "question": "Where did the meeting happen?",
                    "answers": ["Paris"],
                }],
            }) + "\\n").encode("utf-8")
            prepared.write_bytes(payload)
            manifest = {
                "schema_version": 1,
                "artifact_type": "memoryagentbench-prepared",
                "dataset_id": "ai-hyz/MemoryAgentBench",
                "dataset_revision": "pinned",
                "split": "Accurate_Retrieval",
                "prepared_jsonl_sha256": hashlib.sha256(payload).hexdigest(),
                "prepared_contexts": 1,
                "prepared_questions": 2,
            }
            Path(str(prepared) + ".manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with patch("sys.argv", [
                "evaluate_memoryagentbench_lexical_coverage",
                "--prepared", str(prepared), "--output", str(output),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertFalse(output.exists())

    def test_normalization_matches_article_and_punctuation_rules(self):
        self.assertEqual(normalize_answer("The Eiffel Tower!"), "eiffel tower")

    def test_top_k_and_full_context_coverage_are_separate(self):
        rows = [{
            "source": "factconsolidation_test",
            "chunks": ["A meeting happened in Paris.", "The answer is Eiffel Tower."],
            "qa_pairs": [
                {"question": "Where did the event happen?", "answers": [["Eiffel Tower"]]},
            ],
        }]
        report = evaluate(rows)
        self.assertEqual(report["overall"]["bm25_top_1"]["questions"], 1)
        self.assertEqual(report["overall"]["full_context"]["covered"], 1)
        self.assertEqual(report["overall"]["full_context"]["coverage"], 1.0)
        self.assertIn("lexical answer-alias containment only", report["interpretation"])
        self.assertIn("not be interpreted as a cross-task retrieval score", report["interpretation"])
        self.assertEqual(report["query_protocols"]["factconsolidation_test"], "full_question")

    def test_eventqa_query_excludes_candidate_choices(self):
        query, protocol = retrieval_query({
            "question": "Earlier: Debbie sat on the porch. Choose one: Debbie waited by the driveway; Stuart left town.",
            "previous_event": "Debbie sat on the porch.",
        }, "eventqa_full")
        self.assertEqual(query, "Debbie sat on the porch.")
        self.assertEqual(protocol, "previous_event_only_candidate_blind")


    def test_eventqa_full_question_mode_uses_question_verbatim(self):
        pair = {
            "question": "Earlier: Debbie sat on the porch. Choose one: Debbie waited; Stuart left.",
            "previous_event": "Debbie sat on the porch.",
        }
        query, protocol = retrieval_query(pair, "eventqa_full", "full_question")
        self.assertEqual(query, pair["question"])
        self.assertEqual(protocol, "full_question")

    def test_eventqa_full_question_mode_requires_question(self):
        with self.assertRaisesRegex(ValueError, "question must be non-empty"):
            retrieval_query({"previous_event": "Earlier event."}, "eventqa_full", "full_question")

    def test_eventqa_query_mode_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "unsupported EventQA query mode"):
            retrieval_query(
                {"question": "Q?", "previous_event": "Earlier event."},
                "eventqa_full",
                "unsafe_candidate_stripping",
            )

    def test_evaluate_reports_selected_eventqa_query_mode(self):
        rows = [{
            "source": "eventqa_full",
            "chunks": ["Debbie sat on the porch.", "Debbie waited by the driveway."],
            "qa_pairs": [{
                "question": "Earlier: Debbie sat on the porch. Choose one: Debbie waited by the driveway; Stuart left town.",
                "previous_event": "Debbie sat on the porch.",
                "answers": [["Debbie waited by the driveway"]],
            }],
        }]
        candidate_blind = evaluate(rows)
        full_question = evaluate(rows, eventqa_query_mode="full_question")
        self.assertEqual(
            candidate_blind["query_protocols"]["eventqa_full"],
            "previous_event_only_candidate_blind",
        )
        self.assertEqual(full_question["query_protocols"]["eventqa_full"], "full_question")
        self.assertEqual(
            candidate_blind["sources"]["eventqa_full"]["full_context"]["questions"], 1
        )
        self.assertIn("lexical answer-alias containment only", full_question["interpretation"])

    def test_eventqa_requires_previous_event_context(self):
        with self.assertRaisesRegex(ValueError, "previous_event"):
            retrieval_query({
                "question": "Choose one: candidate A; candidate B.",
            }, "eventqa_full")

    def test_non_eventqa_uses_full_question(self):
        query, protocol = retrieval_query({
            "question": "Who changed the policy?",
        }, "factconsolidation_sh_6k")
        self.assertEqual(query, "Who changed the policy?")
        self.assertEqual(protocol, "full_question")

    def test_rejects_malformed_prepared_context_and_qa_shapes(self):
        malformed = [
            ([None], "row 0 must be a JSON object"),
            ([{"source": [], "chunks": ["x"], "qa_pairs": []}], "source must be"),
            ([{"source": "s", "chunks": ["x"], "qa_pairs": {}}], "qa_pairs must be a list"),
            ([{"source": "s", "chunks": ["x"], "qa_pairs": [None]}], "QA pair 0:0 must be"),
            ([{"source": "s", "chunks": ["x"], "qa_pairs": [{"question": "Q", "answers": "bad"}]}], "answers must be a list"),
            ([{"source": "s", "chunks": ["x"], "qa_pairs": [{"question": "Q", "answers": [["ok", 3]]}]}], "answer aliases must contain"),
            ([{"source": "s", "chunks": [1], "qa_pairs": []}], "non-empty list of non-empty string chunks"),
        ]
        for rows, message in malformed:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    evaluate(rows)

    def test_rejects_blank_prepared_chunks(self):
        for chunks in ([], [""], ["   "], ["valid", None]):
            with self.subTest(chunks=chunks):
                with self.assertRaisesRegex(ValueError, "non-empty list of non-empty string chunks"):
                    evaluate([{
                        "source": "factconsolidation_test",
                        "chunks": chunks,
                        "qa_pairs": [],
                    }])

    def test_eventqa_previous_event_list_rejects_non_string_entries(self):
        pair = {"previous_event": ["known event", None]}
        with self.assertRaisesRegex(ValueError, "previous_event list must contain only strings"):
            retrieval_query(pair, "eventqa_demo")

    def test_evaluate_rejects_unsupported_query_mode_even_for_non_eventqa(self):
        rows = [{
            "source": "locomo", "chunks": ["some evidence"],
            "qa_pairs": [{"question": "what?", "answers": ["evidence"]}],
        }]
        with self.assertRaisesRegex(ValueError, "unsupported EventQA query mode"):
            evaluate(rows, eventqa_query_mode="unsupported")

    def test_rejects_invalid_cutoffs(self):
        rows = [{"source": "s", "chunks": ["x"], "qa_pairs": []}]
        for ks in ((1, 1), (0,), (True,), "5"):
            with self.subTest(ks=ks):
                with self.assertRaisesRegex(ValueError, "distinct positive integers"):
                    evaluate(rows, ks=ks)

    def test_nested_alias_flattening_preserves_order(self):
        self.assertEqual(
            flatten_aliases([["London"], ["New York", "NYC"], "Paris"]),
            ["london", "new york", "nyc", "paris"],
        )

    def test_deeply_nested_answer_aliases_do_not_use_python_recursion(self):
        aliases = "Eiffel Tower"
        for _ in range(1500):
            aliases = [aliases]
        report = evaluate([{
            "source": "factconsolidation_test",
            "chunks": ["The Eiffel Tower is in Paris."],
            "qa_pairs": [{"question": "Where?", "answers": aliases}],
        }])
        self.assertEqual(report["overall"]["full_context"]["covered"], 1)

    def test_rejects_missing_aliases(self):
        rows = [{
            "source": "eventqa_test", "chunks": ["Some text."],
            "qa_pairs": [{"question": "Question?", "answers": [["!!!"]]}],
        }]
        with self.assertRaisesRegex(ValueError, "aliases"):
            evaluate(rows)



    def test_alias_coverage_requires_complete_token_boundaries(self):
        from evaluate_memoryagentbench_lexical_coverage import alias_covered

        self.assertFalse(alias_covered(["the annual report"], ["ann"]))
        self.assertFalse(alias_covered(["joanne attended"], ["ann"]))
        self.assertTrue(alias_covered(["the ann report"], ["ann"]))
        self.assertTrue(alias_covered(["the eiffel tower"], ["eiffel tower"]))

if __name__ == "__main__":
    unittest.main()
