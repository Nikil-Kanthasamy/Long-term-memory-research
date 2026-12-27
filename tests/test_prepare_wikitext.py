import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_wikitext import (
    DATASET_REVISION,
    write_dataset_outputs,
)


class WikiTextPreparationTests(unittest.TestCase):
    def test_invalid_later_split_rows_fail_before_any_output_is_published(self):
        dataset = {
            "train": [{"text": "valid train"}],
            "validation": [{"text": "valid validation"}],
            "test": [{"text": None}],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "outputs"
            with self.assertRaisesRegex(ValueError, "test row 1 text must be a string"):
                write_dataset_outputs(dataset, output, "3.3.2")
            self.assertFalse(output.exists())

    def test_output_writer_validates_overwrite_and_runtime_version_before_writing(self):
        dataset = {
            "train": [{"text": "train"}],
            "validation": [{"text": "validation"}],
            "test": [{"text": "test"}],
        }
        for version, overwrite, message in (
            ("3.3.2", 1, "overwrite must be a boolean"),
            (" ", False, "datasets_version must be non-empty text"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "outputs"
                with self.subTest(version=version, overwrite=overwrite):
                    with self.assertRaisesRegex(ValueError, message):
                        write_dataset_outputs(dataset, output, version, overwrite)
                    self.assertFalse(output.exists())

    def test_existing_outputs_require_explicit_overwrite(self):
        dataset = {
            "train": [{"text": "replacement"}],
            "validation": [{"text": "validation"}],
            "test": [{"text": "test"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "train.txt"
            existing.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "overwrite=True"):
                write_dataset_outputs(dataset, directory, "3.3.2")
            self.assertEqual(existing.read_text(encoding="utf-8"), "preserve")
            write_dataset_outputs(dataset, directory, "3.3.2", overwrite=True)
            self.assertEqual(existing.read_text(encoding="utf-8"), "replacement\n")

    def test_pins_dataset_revision_and_fingerprints_each_output_split(self):
        dataset = {
            "train": [{"text": "train one"}, {"text": " "}, {"text": "train two"}],
            "validation": [{"text": "validation"}],
            "test": [{"text": "test"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            provenance = write_dataset_outputs(dataset, directory, "3.3.2")
            self.assertEqual(provenance["revision"], DATASET_REVISION)
            self.assertEqual(
                provenance["revision"],
                "b08601e04326c79dfdd32d625aee71d232d685c3",
            )
            self.assertEqual(provenance["datasets_library_version"], "3.3.2")
            for split in ("train", "validation", "test"):
                path = Path(directory) / f"{split}.txt"
                raw = path.read_bytes()
                record = provenance["split_files"][split]
                self.assertEqual(record["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(record["bytes"], len(raw))
                self.assertEqual(
                    record["non_empty_lines"],
                    len([line for line in raw.decode("utf-8").splitlines() if line.strip()]),
                )
            manifest = json.loads(
                (Path(directory) / "PROVENANCE.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest, provenance)
            self.assertIn(DATASET_REVISION, (Path(directory) / "PROVENANCE.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
