import hashlib
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_memoryagentbench import chunk_text_into_sentences, prepare_rows


def row(source, context, questions, answers):
    return {
        "context": context,
        "questions": questions,
        "answers": answers,
        "metadata": {
            "source": source,
            "qa_pair_ids": [f"id-{i}" for i in range(len(questions))],
            "question_ids": [f"question-{i}" for i in range(len(questions))],
            "question_dates": [f"2026-01-{i + 1:02d}" for i in range(len(questions))],
            "question_types": ["temporal"] * len(questions),
            "previous_events": [[f"event-{i}"] for i in range(len(questions))],
        },
    }


def make_export_manifest(source, **overrides):
    raw = source.read_bytes()
    manifest = {
        "schema_version": 1,
        "artifact_type": "memoryagentbench-export",
        "dataset_id": "ai-hyz/MemoryAgentBench",
        "dataset_revision": "pinned-revision",
        "split": "Accurate_Retrieval",
        "exported_rows": 1,
        "export_jsonl_sha256": hashlib.sha256(raw).hexdigest(),
        "exporter_script_sha256": "e" * 64,
        "runtime_versions": {
            "python": "3.11.0",
            "python_implementation": "CPython",
            "datasets": "3.3.2",
            "huggingface_hub": "0.26.0",
            "pyarrow": "18.0.0",
        },
    }
    manifest.update(overrides)
    return manifest


class MemoryAgentBenchPreparationTests(unittest.TestCase):
    def test_prepare_cli_rejects_output_aliasing_source_export(self):
        from unittest.mock import patch
        from prepare_memoryagentbench import main

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text("keep source\n", encoding="utf-8")
            with patch("sys.argv", [
                "prepare_memoryagentbench", str(source),
                "--split", "Accurate_Retrieval", "--output", str(source),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(source.read_text(encoding="utf-8"), "keep source\n")


    def test_prepare_cli_refuses_existing_output_without_overwrite(self):
        from unittest.mock import patch
        from prepare_memoryagentbench import main

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            destination = Path(directory) / "prepared.jsonl"
            source.write_text("{}", encoding="utf-8")
            destination.write_text("preserve", encoding="utf-8")
            with patch("sys.argv", [
                "prepare_memoryagentbench.py", str(source),
                "--split", "Accurate_Retrieval", "--output", str(destination),
            ]):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(destination.read_text(encoding="utf-8"), "preserve")

    def test_prepare_rows_rejects_non_object_rows_and_metadata(self):
        with self.assertRaisesRegex(ValueError, "row 1: expected an object"):
            prepare_rows(["not-an-object"], "Accurate_Retrieval")
        malformed = row("eventqa_demo", "A fact.", ["Q"], [["A"]])
        malformed["metadata"] = ["not", "an", "object"]
        with self.assertRaisesRegex(ValueError, "metadata must be an object"):
            prepare_rows([malformed], "Accurate_Retrieval")
        with self.assertRaisesRegex(ValueError, "must be a JSON array"):
            prepare_rows({"not": "a list"}, "Accurate_Retrieval")

    def test_prepare_rejects_malformed_qa_pair_identifiers(self):
        invalid_values = (None, True, [], {}, "  ")
        for invalid in invalid_values:
            malformed = row("eventqa_demo", "A. B.", ["Q1"], [["A1"]])
            malformed["metadata"]["qa_pair_ids"] = [invalid]
            with self.subTest(identifier=invalid):
                with self.assertRaisesRegex(ValueError, "qa_pair_ids must be non-empty"):
                    prepare_rows(
                        [malformed], "Accurate_Retrieval",
                        sentence_splitter=lambda text: text.split(),
                        token_counter=lambda sentence: 1,
                    )

    def test_prepare_rejects_qa_pair_identifier_collisions_after_normalization(self):
        malformed = row("eventqa_demo", "A. B.", ["Q1", "Q2"], [["A1"], ["A2"]])
        malformed["metadata"]["qa_pair_ids"] = [1, "1"]
        with self.assertRaisesRegex(ValueError, "qa_pair_ids must be unique"):
            prepare_rows(
                [malformed], "Accurate_Retrieval",
                sentence_splitter=lambda text: text.split(),
                token_counter=lambda sentence: 1,
            )

    def test_prepare_rejects_missing_or_non_string_source_metadata(self):
        for invalid in (None, 7, True, ["eventqa_demo"], {"source": "eventqa_demo"}, "  "):
            malformed = row("eventqa_demo", "A. B.", ["Q1"], [["A1"]])
            malformed["metadata"]["source"] = invalid
            with self.subTest(source=invalid):
                with self.assertRaisesRegex(ValueError, "metadata.source must be non-empty text"):
                    prepare_rows(
                        [malformed], "Accurate_Retrieval",
                        sentence_splitter=lambda text: text.split(),
                        token_counter=lambda sentence: 1,
                    )

    def test_prepared_benchmark_output_uses_private_permissions(self):
        from unittest.mock import patch
        from prepare_memoryagentbench import main
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            destination = Path(directory) / "prepared.jsonl"
            source.write_text(
                __import__("json").dumps(row(
                    "eventqa_demo", "A. B.", ["Q1"], [["A1"]]
                )) + "\n",
                encoding="utf-8",
            )
            source_manifest = make_export_manifest(
                source, dataset_revision="00d1946269e29b41eed74511997afa8171b91e08"
            )
            Path(str(source) + ".manifest.json").write_text(
                json.dumps(source_manifest), encoding="utf-8"
            )
            with patch("prepare_memoryagentbench.chunking_provenance", return_value={"algorithm": "memoryagentbench-sentence-boundary-v1"}), patch("prepare_memoryagentbench.prepare_rows", return_value=[{
                "source": "eventqa_demo", "chunks": ["A. B."], "qa_pairs": [{"question": "Q1"}],
            }]), patch("sys.argv", [
                "prepare_memoryagentbench.py", str(source),
                "--split", "Accurate_Retrieval", "--output", str(destination),
            ]):
                main()
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)
            manifest = json.loads(Path(str(destination) + ".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["chunking"]["algorithm"], "memoryagentbench-sentence-boundary-v1")

    def test_manifest_hash_matches_exact_source_bytes_used_for_preparation(self):
        from unittest.mock import patch
        from prepare_memoryagentbench import main

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            destination = Path(directory) / "prepared.jsonl"
            manifest_path = Path(str(source) + ".manifest.json")
            original = b'{}\n'
            source.write_bytes(original)
            source_manifest = make_export_manifest(source)
            manifest_payload = json.dumps(source_manifest).encode("utf-8")
            manifest_path.write_bytes(manifest_payload)

            def mutate_source_after_read(rows, split, chunk_size):
                source.write_bytes(b'{"changed":true}\n')
                manifest_path.write_text('{"artifact_type":"replaced"}', encoding="utf-8")
                return [{
                    "source": "eventqa_demo", "chunks": ["prepared"],
                    "qa_pairs": [{"question": "Q"}],
                }]

            with patch("prepare_memoryagentbench.prepare_rows", side_effect=mutate_source_after_read), patch(
                "prepare_memoryagentbench.chunking_provenance",
                return_value={"algorithm": "test"},
            ), patch("sys.argv", [
                "prepare_memoryagentbench.py", str(source),
                "--split", "Accurate_Retrieval", "--output", str(destination),
            ]):
                main()

            prepared_manifest = json.loads(
                Path(str(destination) + ".manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                prepared_manifest["source_export_jsonl_sha256"],
                hashlib.sha256(original).hexdigest(),
            )
            self.assertNotEqual(
                prepared_manifest["source_export_jsonl_sha256"],
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                prepared_manifest["source_export_manifest_sha256"],
                hashlib.sha256(manifest_payload).hexdigest(),
            )
            self.assertNotEqual(
                prepared_manifest["source_export_manifest_sha256"],
                hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            )

    def test_chunking_provenance_failure_does_not_publish_partial_output(self):
        from unittest.mock import patch
        from prepare_memoryagentbench import main

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            destination = Path(directory) / "prepared.jsonl"
            source.write_text("{}\n", encoding="utf-8")
            source_manifest = make_export_manifest(source)
            Path(str(source) + ".manifest.json").write_text(
                json.dumps(source_manifest), encoding="utf-8"
            )
            with patch("prepare_memoryagentbench.prepare_rows", return_value=[]):
                with patch(
                    "prepare_memoryagentbench.chunking_provenance",
                    side_effect=SystemExit("tokenizer unavailable"),
                ):
                    with patch("sys.argv", [
                        "prepare_memoryagentbench.py", str(source),
                        "--split", "Accurate_Retrieval", "--output", str(destination),
                    ]):
                        with self.assertRaisesRegex(SystemExit, "tokenizer unavailable"):
                            main()
            self.assertFalse(destination.exists())
            self.assertFalse(Path(str(destination) + ".manifest.json").exists())

    def test_read_jsonl_rejects_invalid_utf8(self):
        from prepare_memoryagentbench import read_jsonl
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "invalid.jsonl"
            source.write_bytes(b'{"context":"valid"}\n\xff\n')
            with self.assertRaisesRegex(ValueError, "invalid UTF-8"):
                read_jsonl(source)

    def test_jsonl_reader_rejects_symlink_and_fifo_inputs(self):
        from prepare_memoryagentbench import read_jsonl
        if os.name != "posix":
            self.skipTest("POSIX no-follow checks")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.jsonl"
            target.write_text('{"ok":true}\\n', encoding="utf-8")
            link = root / "link.jsonl"
            link.symlink_to(target)
            with self.assertRaises(OSError):
                read_jsonl(link)
            fifo = root / "input.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular"):
                read_jsonl(fifo)

    def test_export_manifest_requires_exporter_and_runtime_provenance(self):
        from prepare_memoryagentbench import load_export_manifest
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            manifest_path = Path(directory) / "source.manifest.json"
            source.write_text('{"context":"source"}\n', encoding="utf-8")
            base = make_export_manifest(source)
            mutations = (
                ({"exporter_script_sha256": True}, "exporter script digest"),
                ({"exporter_script_sha256": "z" * 64}, "exporter script digest"),
                ({"runtime_versions": []}, "runtime provenance"),
                ({"runtime_versions": {"python": "", "python_implementation": "CPython"}}, "runtime provenance"),
                ({
                    "runtime_versions": {
                        "python": "3.11.0", "python_implementation": "CPython",
                        "datasets": "3.3.2", "huggingface_hub": "0.26.0",
                        "pyarrow": [],
                    }
                }, "runtime provenance"),
            )
            for override, message in mutations:
                payload = dict(base)
                payload.update(override)
                manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(override=override):
                    with self.assertRaisesRegex(ValueError, message):
                        load_export_manifest(manifest_path, source, "Accurate_Retrieval")

    def test_export_manifest_rejects_float_schema_version(self):
        import json
        from prepare_memoryagentbench import load_export_manifest
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            manifest = Path(directory) / "source.manifest.json"
            source.write_text('{"context":"original"}\n', encoding="utf-8")
            payload = make_export_manifest(source, schema_version=1.0)
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported schema"):
                load_export_manifest(manifest, source, "Accurate_Retrieval")

    def test_export_manifest_rejects_boolean_schema_and_row_count(self):
        import json
        from prepare_memoryagentbench import load_export_manifest
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            manifest = Path(directory) / "source.manifest.json"
            source.write_text('{"context":"original"}\n', encoding="utf-8")
            base = make_export_manifest(source)
            for field, invalid in (("schema_version", True), ("exported_rows", True)):
                payload = dict(base)
                payload[field] = invalid
                manifest.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(field=field):
                    with self.assertRaisesRegex(ValueError, "unsupported schema|row count"):
                        load_export_manifest(manifest, source, "Accurate_Retrieval")

    def test_export_manifest_rejects_changed_source_file(self):
        import json
        from prepare_memoryagentbench import load_export_manifest
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            manifest = Path(directory) / "source.manifest.json"
            source.write_text('{"context":"original"}\n', encoding="utf-8")
            manifest.write_text(
                json.dumps(make_export_manifest(source)), encoding="utf-8"
            )
            source.write_text('{"context":"tampered"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                load_export_manifest(manifest, source, "Accurate_Retrieval")

    def test_preparation_hash_streams_large_files(self):
        from prepare_memoryagentbench import sha256_file

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.jsonl"
            payload = b"prepared-row\n" * 100_000
            path.write_bytes(payload)
            self.assertEqual(
                sha256_file(path), hashlib.sha256(payload).hexdigest()
            )

    def test_official_tokenizer_uses_only_punkt_tab_resource(self):
        import types
        from unittest.mock import patch
        import prepare_memoryagentbench as preparation

        downloads = []
        class Data:
            @staticmethod
            def find(resource):
                if resource != "tokenizers/punkt_tab":
                    raise AssertionError(f"unexpected tokenizer resource: {resource}")
                raise LookupError(resource)

        class Encoding:
            name = "test-encoding"

            @staticmethod
            def encode(sentence, allowed_special=None):
                return [1]

        fake_nltk = types.SimpleNamespace(
            download=lambda resource, quiet=True: downloads.append(resource) or True,
            data=Data(),
            sent_tokenize=lambda text: [text],
        )
        fake_tiktoken = types.SimpleNamespace(
            encoding_for_model=lambda model: Encoding()
        )
        with patch.dict("sys.modules", {"nltk": fake_nltk, "tiktoken": fake_tiktoken}):
            with patch("prepare_memoryagentbench.importlib.metadata.version", return_value="3.9.0"):
                with patch("prepare_memoryagentbench._nltk_resource_sha256", return_value="a" * 64) as fingerprint:
                    preparation._official_tokenizer()
                    provenance = preparation.chunking_provenance(4096)

        self.assertEqual(downloads, ["punkt_tab"])
        self.assertEqual(provenance["sentence_tokenizer_resource"], "punkt_tab/english")
        self.assertNotIn("punkt_pickle_sha256", provenance)
        fingerprint.assert_called_once_with(fake_nltk, "tokenizers/punkt_tab/english/")

    def test_chunker_requires_positive_integer_chunk_size(self):
        for invalid in (0, -1, True, 1.5, "4"):
            with self.subTest(chunk_size=invalid):
                with self.assertRaisesRegex(ValueError, "chunk_size must be a positive integer"):
                    chunk_text_into_sentences(
                        "ignored", chunk_size=invalid,
                        sentence_splitter=lambda _: ["sentence"],
                        token_counter=lambda sentence: 1,
                    )

    def test_chunker_requires_non_empty_text(self):
        for invalid in ("", "  ", None, 7):
            with self.subTest(text=invalid):
                with self.assertRaisesRegex(ValueError, "text must be non-empty text"):
                    chunk_text_into_sentences(
                        invalid, sentence_splitter=lambda _: ["sentence"],
                        token_counter=lambda sentence: 1,
                    )

    def test_chunker_rejects_empty_sentence_sequence(self):
        with self.assertRaisesRegex(ValueError, "returned no sentences"):
            chunk_text_into_sentences(
                "non-empty context", sentence_splitter=lambda _: [],
                token_counter=lambda sentence: 1,
            )

    def test_chunker_rejects_invalid_sentence_splitter_outputs(self):
        for invalid in ("", "  ", None, 7):
            with self.subTest(sentence=invalid):
                with self.assertRaisesRegex(ValueError, "empty or non-text sentence"):
                    chunk_text_into_sentences(
                        "ignored", sentence_splitter=lambda _: [invalid],
                        token_counter=lambda sentence: 1,
                    )

    def test_chunker_rejects_invalid_token_counts(self):
        for invalid in (True, -1, 0, 1.5, "1"):
            with self.subTest(token_count=invalid):
                with self.assertRaisesRegex(ValueError, "invalid count"):
                    chunk_text_into_sentences(
                        "ignored", sentence_splitter=lambda _: ["sentence"],
                        token_counter=lambda sentence: invalid,
                    )

    def test_chunker_preserves_order_and_starts_new_chunk_at_limit(self):
        sentences = ["one", "two", "three", "four"]
        chunks = chunk_text_into_sentences(
            "ignored", chunk_size=5,
            sentence_splitter=lambda _: sentences,
            token_counter=lambda sentence: 3,
        )
        self.assertEqual(chunks, ["one", "two", "three", "four"])

    def test_chunker_groups_sentences_without_exceeding_limit(self):
        sentences = ["aa", "bb", "cc", "dd"]
        chunks = chunk_text_into_sentences(
            "ignored", chunk_size=4,
            sentence_splitter=lambda _: sentences,
            token_counter=lambda sentence: 2,
        )
        self.assertEqual(chunks, ["aa bb", "cc dd"])

    def test_chunker_keeps_oversize_sentence_and_does_not_emit_empty_chunk(self):
        chunks = chunk_text_into_sentences(
            "ignored", chunk_size=2,
            sentence_splitter=lambda _: ["long sentence", "ok"],
            token_counter=lambda sentence: 3 if sentence.startswith("long") else 1,
        )
        self.assertEqual(chunks, ["long sentence", "ok"])

    def test_prepare_keeps_contexts_grouped_filters_reused_sources(self):
        rows = [
            row("eventqa_65536", "A. B. C.", ["Q1", "Q2"], [["A1"], ["A2"]]),
            row("longmemeval_s*", "old reused", ["Q3"], [["A3"]]),
            row("factconsolidation_sh_6k", "D. E.", ["Q4"], [["A4"]]),
        ]
        prepared = prepare_rows(
            rows, "Accurate_Retrieval", chunk_size=10,
            sentence_splitter=lambda text: text.split(),
            token_counter=lambda sentence: 1,
        )
        self.assertEqual([item["source"] for item in prepared],
                         ["eventqa_65536", "factconsolidation_sh_6k"])
        self.assertEqual(len(prepared), 2)
        self.assertEqual(len(prepared[0]["qa_pairs"]), 2)
        self.assertEqual(prepared[0]["qa_pairs"][1]["qa_pair_id"], "id-1")
        self.assertEqual(prepared[0]["qa_pairs"][1]["question_id"], "question-1")
        self.assertEqual(prepared[0]["qa_pairs"][1]["question_date"], "2026-01-02")
        self.assertEqual(prepared[0]["qa_pairs"][1]["question_type"], "temporal")
        self.assertEqual(prepared[0]["qa_pairs"][1]["previous_event"], ["event-1"])
        self.assertNotIn("question_types", prepared[0]["qa_pairs"][1])
        self.assertEqual(prepared[0]["context_index"], 0)
        self.assertEqual(prepared[1]["context_index"], 2)

    def test_rejects_misaligned_question_identity_metadata(self):
        malformed = row("eventqa_full", "A. B.", ["Q1", "Q2"], [["A1"], ["A2"]])
        malformed["metadata"]["qa_pair_ids"] = ["only-one-id"]
        with self.assertRaisesRegex(ValueError, "metadata.qa_pair_ids must align"):
            prepare_rows(
                [malformed], "Accurate_Retrieval",
                sentence_splitter=lambda text: text.split(),
                token_counter=lambda sentence: 1,
            )

    def test_rejects_duplicate_question_pair_ids(self):
        malformed = row("eventqa_full", "A. B.", ["Q1", "Q2"], [["A1"], ["A2"]])
        malformed["metadata"]["qa_pair_ids"] = ["duplicate", "duplicate"]
        with self.assertRaisesRegex(ValueError, "qa_pair_ids must be unique"):
            prepare_rows(
                [malformed], "Accurate_Retrieval",
                sentence_splitter=lambda text: text.split(),
                token_counter=lambda sentence: 1,
            )

    def test_rejects_empty_question_pair_ids(self):
        malformed = row("eventqa_full", "A. B.", ["Q1", "Q2"], [["A1"], ["A2"]])
        malformed["metadata"]["qa_pair_ids"] = ["id-1", " "]
        with self.assertRaisesRegex(ValueError, "qa_pair_ids must be non-empty"):
            prepare_rows(
                [malformed], "Accurate_Retrieval",
                sentence_splitter=lambda text: text.split(),
                token_counter=lambda sentence: 1,
            )

    def test_rejects_blank_question_text(self):
        malformed = row("eventqa_full", "A. B.", ["  "], [["A1"]])
        with self.assertRaisesRegex(ValueError, "question at index 0 must be non-empty"):
            prepare_rows(
                [malformed], "Accurate_Retrieval",
                sentence_splitter=lambda text: text.split(),
                token_counter=lambda sentence: 1,
            )

    def test_rejects_empty_or_non_string_answer_aliases(self):
        cases = [
            ([""], "non-empty list of non-empty strings"),
            (["A1", "  "], "non-empty list of non-empty strings"),
            ([None], "non-empty list of non-empty strings"),
            ([], "non-empty list of non-empty strings"),
        ]
        for aliases, message in cases:
            with self.subTest(aliases=aliases):
                malformed = row("eventqa_full", "A. B.", ["Q1"], [aliases])
                with self.assertRaisesRegex(ValueError, message):
                    prepare_rows(
                        [malformed], "Accurate_Retrieval",
                        sentence_splitter=lambda text: text.split(),
                        token_counter=lambda sentence: 1,
                    )

    def test_rejects_misaligned_question_metadata_fields(self):
        for field in (
            "question_ids", "question_dates", "question_types", "previous_events",
        ):
            with self.subTest(field=field):
                malformed = row("eventqa_full", "A. B.", ["Q1", "Q2"], [["A1"], ["A2"]])
                malformed["metadata"][field] = ["only-one-value"]
                with self.assertRaisesRegex(ValueError, f"metadata.{field} must align"):
                    prepare_rows(
                        [malformed], "Accurate_Retrieval",
                        sentence_splitter=lambda text: text.split(),
                        token_counter=lambda sentence: 1,
                    )

    def test_rejects_malformed_question_metadata_values(self):
        cases = (
            ("question_dates", [123], "question_dates at index 0 must be non-empty text"),
            ("question_types", [{}], "question_types at index 0 must be non-empty text"),
            ("previous_events", ["not-a-list"], "previous_events at index 0 must be a list"),
            ("previous_events", [["valid", "  "]], "previous_events at index 0 must be a list"),
        )
        for field, values, message in cases:
            with self.subTest(field=field, values=values):
                malformed = row("eventqa_full", "A. B.", ["Q1"], [["A1"]])
                malformed["metadata"][field] = values
                with self.assertRaisesRegex(ValueError, message):
                    prepare_rows(
                        [malformed], "Accurate_Retrieval",
                        sentence_splitter=lambda text: text.split(),
                        token_counter=lambda sentence: 1,
                    )

    def test_optional_question_metadata_allows_null_values(self):
        malformed = row("eventqa_full", "A. B.", ["Q1"], [["A1"]])
        for field in ("question_ids", "question_dates", "question_types", "previous_events"):
            malformed["metadata"][field] = [None]
        prepared = prepare_rows(
            [malformed], "Accurate_Retrieval",
            sentence_splitter=lambda text: text.split(),
            token_counter=lambda sentence: 1,
        )
        self.assertEqual(prepared[0]["qa_pairs"][0], {
            "question": "Q1", "answers": ["A1"], "qa_pair_id": "id-0",
        })

    def test_rejects_misaligned_answers(self):
        rows = [row("eventqa_full", "A. B.", ["Q1", "Q2"], [["A1"]])]
        with self.assertRaisesRegex(ValueError, "misaligned"):
            prepare_rows(rows, "Accurate_Retrieval",
                         sentence_splitter=lambda text: text.split(),
                         token_counter=lambda sentence: 1)


if __name__ == "__main__":
    unittest.main()
