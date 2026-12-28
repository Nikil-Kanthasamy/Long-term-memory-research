import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import scripts.export_memoryagentbench as exporter

from scripts.export_memoryagentbench import (
    export_split, sha256_file, verify_export_manifest,
)
from src.ltm.secure_io import write_private_text_chunks


class MemoryAgentBenchExportSafetyTests(unittest.TestCase):
    def test_export_hash_streams_large_files(self):
        import hashlib

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.jsonl"
            content = b"benchmark-row\n" * 100_000
            path.write_bytes(content)
            self.assertEqual(
                sha256_file(path), hashlib.sha256(content).hexdigest()
            )

    def test_streaming_writer_consumes_chunks_incrementally(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "stream.txt"
            consumed = []

            def chunks():
                for chunk in ("first", "second", "third"):
                    consumed.append(chunk)
                    yield chunk

            write_private_text_chunks(output, chunks(), overwrite=False)
            self.assertEqual(consumed, ["first", "second", "third"])
            self.assertEqual(output.read_text(encoding="utf-8"), "firstsecondthird")

    def test_streaming_writer_no_clobber_and_failed_write_preserve_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "stream.txt"
            output.write_text("original", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_private_text_chunks(output, iter(("replacement",)), overwrite=False)
            self.assertEqual(output.read_text(encoding="utf-8"), "original")

            def invalid_chunks():
                yield "partial"
                yield None

            with self.assertRaises(TypeError):
                write_private_text_chunks(output, invalid_chunks(), overwrite=True)
            self.assertEqual(output.read_text(encoding="utf-8"), "original")
            self.assertEqual(list(Path(directory).glob(".stream.txt.*.tmp")), [])

    def test_export_manifest_verification_detects_incomplete_or_stale_pair(self):
        dataset = {"Accurate_Retrieval": [{"context": "verified"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            export_split(dataset, "Accurate_Retrieval", output)
            manifest = verify_export_manifest(output)
            self.assertEqual(manifest["exported_rows"], 1)

            output.write_text('{"context":"changed"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_export_manifest(output)

            output.unlink()
            with self.assertRaisesRegex(ValueError, "cannot read export"):
                verify_export_manifest(output)


    def test_export_manifest_verifies_hash_and_row_count_from_one_snapshot(self):
        dataset = {"Accurate_Retrieval": [{"context": "original"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            export_split(dataset, "Accurate_Retrieval", output)
            original = output.read_bytes()
            real_read_bytes = exporter.read_private_bytes
            calls = []

            def read_then_mutate(path, label="input"):
                result = real_read_bytes(path, label)
                if Path(path) == output:
                    calls.append(path)
                    Path(path).write_text('{"context":"replacement"}\\n', encoding="utf-8")
                return result

            with patch.object(exporter, "read_private_bytes", read_then_mutate):
                manifest = verify_export_manifest(output)

            self.assertEqual(len(calls), 1)
            self.assertEqual(manifest["exported_rows"], 1)
            self.assertNotEqual(output.read_bytes(), original)

    def test_export_manifest_rejects_boolean_schema_and_row_count(self):
        dataset = {"Accurate_Retrieval": [{"context": "verified"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            export_split(dataset, "Accurate_Retrieval", output)
            manifest_path = Path(str(output) + ".manifest.json")
            original = json.loads(manifest_path.read_text(encoding="utf-8"))
            for field in ("schema_version", "exported_rows"):
                payload = dict(original)
                payload[field] = True
                manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(field=field):
                    with self.assertRaisesRegex(ValueError, "unsupported or malformed"):
                        verify_export_manifest(output)

    def test_export_manifest_rejects_malformed_runtime_and_exporter_provenance(self):
        dataset = {"Accurate_Retrieval": [{"context": "verified"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            export_split(dataset, "Accurate_Retrieval", output)
            manifest_path = Path(str(output) + ".manifest.json")
            original = json.loads(manifest_path.read_text(encoding="utf-8"))
            mutations = (
                ("exporter_script_sha256", True),
                ("exporter_script_sha256", "z" * 64),
                ("runtime_versions", []),
            )
            for field, value in mutations:
                payload = dict(original)
                payload[field] = value
                manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "unsupported or malformed"):
                        verify_export_manifest(output)

            for key, value in (
                ("python", ""),
                ("python_implementation", None),
                ("datasets", 7),
                ("huggingface_hub", []),
            ):
                payload = dict(original)
                payload["runtime_versions"] = dict(original["runtime_versions"])
                payload["runtime_versions"][key] = value
                manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(runtime_key=key, value=value):
                    with self.assertRaisesRegex(ValueError, "unsupported or malformed"):
                        verify_export_manifest(output)

    def test_export_refuses_existing_artifacts_without_overwrite(self):
        dataset = {"Accurate_Retrieval": [{"context": "replacement"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            output.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                export_split(dataset, "Accurate_Retrieval", output)
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve")

    def test_export_replaces_both_files_only_with_explicit_overwrite(self):
        dataset = {"Accurate_Retrieval": [{"context": "replacement"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "Accurate_Retrieval.jsonl"
            manifest = Path(str(output) + ".manifest.json")
            output.write_text("old", encoding="utf-8")
            manifest.write_text("old manifest", encoding="utf-8")
            count = export_split(
                dataset, "Accurate_Retrieval", output, overwrite=True
            )
            self.assertEqual(count, 1)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["context"],
                "replacement",
            )
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(payload["exported_rows"], 1)
            runtime = payload["runtime_versions"]
            self.assertTrue(runtime["python"])
            self.assertTrue(runtime["python_implementation"])
            self.assertIn("datasets", runtime)
            self.assertIn("huggingface_hub", runtime)
            self.assertIn("pyarrow", runtime)


    def test_export_rejects_invalid_provenance_before_publishing(self):
        dataset = {"Accurate_Retrieval": [{"context": "must not publish"}]}
        invalid = (
            ("split", ""),
            ("split", None),
            ("dataset_id", ""),
            ("dataset_id", 7),
            ("dataset_revision", " "),
            ("dataset_revision", None),
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, (field, value) in enumerate(invalid):
                output = Path(directory) / f"invalid-{index}.jsonl"
                kwargs = {field: value} if field != "split" else {}
                split = value if field == "split" else "Accurate_Retrieval"
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, f"{field} must be non-empty text"):
                        export_split(dataset, split, output, **kwargs)
                    self.assertFalse(output.exists())
                    self.assertFalse(Path(str(output) + ".manifest.json").exists())

    def test_export_requires_boolean_overwrite_option(self):
        dataset = {"Accurate_Retrieval": [{"context": "must not publish"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "export.jsonl"
            with self.assertRaisesRegex(ValueError, "overwrite must be a boolean"):
                export_split(dataset, "Accurate_Retrieval", output, overwrite=1)
            self.assertFalse(output.exists())
            self.assertFalse(Path(str(output) + ".manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
