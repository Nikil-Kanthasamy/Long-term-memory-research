import hashlib
import io
import os
import stat
import json
import tempfile
import unittest
from unittest.mock import patch
import scripts.download_longmemeval as downloader_module
from pathlib import Path

from scripts.download_longmemeval import (
    DATASET_REVISION,
    DOWNLOAD_TIMEOUT_SECONDS,
    _download_to_handle,
    download_dataset_file,
)


class LongMemEvalDownloadTests(unittest.TestCase):
    def test_network_download_uses_a_bounded_timeout(self):
        url = "https://example.invalid/dataset.json"
        destination = io.BytesIO()
        response = io.BytesIO(b"dataset bytes")
        with patch("scripts.download_longmemeval.urlopen", return_value=response) as open_url:
            _download_to_handle(url, destination)
        open_url.assert_called_once_with(url, timeout=DOWNLOAD_TIMEOUT_SECONDS)
        self.assertEqual(destination.getvalue(), b"dataset bytes")
        self.assertEqual(DOWNLOAD_TIMEOUT_SECONDS, 60)

    def test_download_uses_pinned_revision_and_writes_file_fingerprint(self):
        payload = b'{"question_id":"q1"}\\n'
        seen = {}

        def downloader(url, handle):
            seen["url"] = url
            handle.write(payload)

        with tempfile.TemporaryDirectory() as directory:
            destination, manifest_path, manifest = download_dataset_file(
                "s", directory, downloader=downloader
            )
            self.assertIn(DATASET_REVISION, seen["url"])
            self.assertEqual(destination.read_bytes(), payload)
            self.assertEqual(manifest["revision"], DATASET_REVISION)
            self.assertEqual(manifest["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(manifest["bytes"], len(payload))
            self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8")), manifest)
            self.assertEqual(list(Path(directory).glob(".*.download")), [])

    @unittest.skipUnless(os.name == "posix", "POSIX file fsync is required")
    def test_download_fsyncs_streamed_temporary_before_publication(self):
        payload = b"x" * (2 * 1024 * 1024 + 17)
        events = []
        real_fsync = os.fsync
        real_link = os.link

        def downloader(_url, handle):
            handle.write(payload)

        def record_fsync(descriptor):
            events.append("fsync")
            return real_fsync(descriptor)

        def record_link(source, destination, **kwargs):
            events.append("link")
            return real_link(source, destination, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with patch("scripts.download_longmemeval.os.fsync", side_effect=record_fsync), patch(
                "scripts.download_longmemeval.os.link", side_effect=record_link
            ):
                destination, _manifest_path, manifest = download_dataset_file(
                    "s", directory, downloader=downloader
                )
            self.assertLess(events.index("fsync"), events.index("link"))
            self.assertEqual(manifest["bytes"], len(payload))
            self.assertEqual(manifest["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(destination.stat().st_size, len(payload))
            self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)

    def test_interrupted_download_leaves_no_partial_destination(self):
        def interrupted(_url, handle):
            handle.write(b"partial")
            raise OSError("network interrupted")

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "longmemeval_s_cleaned.json"
            manifest = Path(str(destination) + ".manifest.json")
            with self.assertRaisesRegex(OSError, "network interrupted"):
                download_dataset_file("s", directory, downloader=interrupted)
            self.assertFalse(destination.exists())
            self.assertFalse(manifest.exists())
            self.assertEqual(list(Path(directory).glob(".*.download")), [])

    def test_manifest_race_does_not_delete_competing_manifest(self):
        payload = b'{"question_id":"q1"}\\n'

        def downloader(_url, handle):
            handle.write(payload)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "longmemeval_s_cleaned.json"
            manifest = Path(str(destination) + ".manifest.json")

            def competing_writer(path, _value, overwrite):
                self.assertFalse(overwrite)
                Path(path).write_text('{"owner":"other-process"}', encoding="utf-8")
                raise FileExistsError("manifest created concurrently")

            with patch.object(downloader_module, "write_private_json", competing_writer):
                with self.assertRaisesRegex(FileExistsError, "concurrently"):
                    download_dataset_file("s", directory, downloader=downloader)
            self.assertFalse(destination.exists())
            self.assertEqual(
                json.loads(manifest.read_text(encoding="utf-8")),
                {"owner": "other-process"},
            )

    def test_rollback_does_not_delete_replaced_dataset_entry(self):
        payload = b'{"question_id":"q1"}\\n'

        def downloader(_url, handle):
            handle.write(payload)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "longmemeval_s_cleaned.json"

            def competing_writer(_path, _value, overwrite):
                self.assertFalse(overwrite)
                destination.unlink()
                destination.write_bytes(b"replacement from another process")
                raise FileExistsError("manifest created concurrently")

            with patch.object(downloader_module, "write_private_json", competing_writer):
                with self.assertRaisesRegex(FileExistsError, "concurrently"):
                    download_dataset_file("s", directory, downloader=downloader)
            self.assertEqual(destination.read_bytes(), b"replacement from another process")

    def test_dangling_dataset_symlink_is_treated_as_existing(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "longmemeval_s_cleaned.json"
            destination.symlink_to(Path(directory) / "missing-target.json")
            with self.assertRaises(FileExistsError):
                download_dataset_file("s", directory, downloader=lambda *_: self.fail())
            self.assertTrue(destination.is_symlink())

    def test_existing_dataset_or_manifest_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "longmemeval_s_cleaned.json"
            destination.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                download_dataset_file("s", directory, downloader=lambda *_: self.fail())
            self.assertEqual(destination.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
