import importlib.util
import json
import os
import stat
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from src.ltm.secure_io import (
    fsync_directory, open_private_log, open_private_read, read_private_bytes,
    sha256_private_file,
    validate_distinct_output_paths,
    write_private_json, write_private_text, write_private_text_chunks,
    write_private_torch_checkpoint,
)


class PrivateOutputTests(unittest.TestCase):
    def test_overwrite_flags_must_be_booleans_before_filesystem_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output.txt"
            for operation in (
                lambda: validate_distinct_output_paths({}, {"output": output}, overwrite=1),
                lambda: write_private_text(output, "data", overwrite=1),
                lambda: write_private_text_chunks(output, ["data"], overwrite="yes"),
                lambda: write_private_json(output, {"data": 1}, overwrite=1),
                lambda: open_private_log(output, overwrite=1),
                lambda: write_private_torch_checkpoint({}, output, overwrite=1),
            ):
                with self.subTest(operation=operation):
                    with self.assertRaisesRegex(ValueError, "overwrite must be a boolean"):
                        operation()
                    self.assertFalse(output.exists())
                    self.assertEqual(list(root.iterdir()), [])

    def test_text_writer_rejects_non_string_payload_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.txt"
            with self.assertRaisesRegex(ValueError, "text must be a string"):
                write_private_text(output, {"not": "text"})
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_private_input_reader_rejects_symlink_hardlink_and_fifo(self):
        if os.name != "posix":
            self.skipTest("POSIX no-follow and ownership checks")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "input.json"
            target.write_bytes(b'{"ok": true}')
            symlink = root / "input-link.json"
            symlink.symlink_to(target)
            with self.assertRaises(OSError):
                read_private_bytes(symlink, "test input")
            with self.assertRaises(OSError):
                sha256_private_file(symlink, "test input")
            hardlink = root / "input-hardlink.json"
            os.link(target, hardlink)
            with self.assertRaisesRegex(ValueError, "singly-linked"):
                read_private_bytes(hardlink, "test input")
            with self.assertRaisesRegex(ValueError, "singly-linked"):
                sha256_private_file(hardlink, "test input")
            hardlink.unlink()
            fifo = root / "input.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular"):
                read_private_bytes(fifo, "test input")
            with self.assertRaisesRegex(ValueError, "regular"):
                sha256_private_file(fifo, "test input")
            self.assertEqual(read_private_bytes(target, "test input"), b'{"ok": true}')
            self.assertEqual(sha256_private_file(target, "test input")[1], len(b'{"ok": true}'))

    def test_private_stream_reader_rejects_special_files_and_supports_streaming(self):
        if os.name != "posix":
            self.skipTest("POSIX no-follow and ownership checks")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_bytes(b"first\nsecond\n")
            with open_private_read(source, "stream input") as handle:
                self.assertEqual(handle.readline(), b"first\n")
                self.assertEqual(handle.readline(), b"second\n")
            fifo = root / "stream.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular"):
                with open_private_read(fifo, "stream input"):
                    self.fail("FIFO must not be opened as a stream")

    @unittest.skipUnless(os.name == "posix", "ownership checks are POSIX-specific")
    def test_private_stream_reader_rejects_foreign_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "private-input.txt"
            source.write_text("private", encoding="utf-8")
            with patch("src.ltm.secure_io.os.geteuid", return_value=os.geteuid() + 1):
                with self.assertRaisesRegex(PermissionError, "not owned by the current user"):
                    with open_private_read(source, "stream input"):
                        self.fail("foreign-owned input must be rejected")

    def test_private_stream_reader_closes_descriptor_after_context_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "private-input.txt"
            source.write_text("private", encoding="utf-8")
            with open_private_read(source, "stream input") as handle:
                self.assertFalse(handle.closed)
                self.assertEqual(handle.read(), b"private")
            self.assertTrue(handle.closed)

    def test_output_path_validator_rejects_input_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text("source", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "aliases input"):
                validate_distinct_output_paths(
                    {"dataset": source}, {"report": source}
                )

    def test_output_path_validator_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing.json"
            output.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "overwrite=True"):
                validate_distinct_output_paths({}, {"report": output})
            validate_distinct_output_paths(
                {}, {"report": output}, overwrite=True
            )
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_output_path_validator_rejects_dangling_symlink_without_overwrite(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            output.symlink_to(Path(directory) / "missing.json")
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                validate_distinct_output_paths({}, {"report": output})
            validate_distinct_output_paths(
                {}, {"report": output}, overwrite=True
            )

    def test_output_path_validator_rejects_output_output_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "report.json"
            second = Path(directory) / "." / "report.json"
            with self.assertRaisesRegex(ValueError, "refer to the same file"):
                validate_distinct_output_paths(
                    {}, {"first report": first, "second report": second}
                )

    def test_writes_utf8_atomically_and_restricts_posix_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "private.txt"
            self.assertEqual(write_private_text(path, "private π data\n"), str(path))
            self.assertEqual(path.read_text(encoding="utf-8"), "private π data\n")
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    @unittest.skipUnless(os.name == "posix", "directory fsync is POSIX-specific")
    def test_atomic_text_publish_fsyncs_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.ltm.secure_io.fsync_directory") as sync_directory:
                write_private_text(root / "text.txt", "durable")
                sync_directory.assert_called_once_with(root)
            with patch("src.ltm.secure_io.fsync_directory") as sync_directory:
                write_private_text_chunks(
                    root / "chunks.txt", ["durable", " ", "chunks"]
                )
                sync_directory.assert_called_once_with(root)
            self.assertEqual((root / "text.txt").read_text(), "durable")
            self.assertEqual((root / "chunks.txt").read_text(), "durable chunks")

    def test_atomic_writer_no_clobber_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.txt"
            path.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_private_text(path, "replacement", overwrite=False)
            self.assertEqual(path.read_text(encoding="utf-8"), "preserve")

    def test_atomic_writer_no_clobber_rejects_dangling_symlink(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "output.txt"
            missing = root / "missing.txt"
            try:
                path.symlink_to(missing)
            except OSError:
                self.skipTest("symlink creation not permitted")
            with self.assertRaises(FileExistsError):
                write_private_text(path, "replacement", overwrite=False)
            self.assertTrue(path.is_symlink())
            self.assertFalse(missing.exists())

    def test_json_writer_no_clobber_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.json"
            path.write_text('{"keep": true}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_private_json(path, {"replace": True}, overwrite=False)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"keep": True})

    def test_private_json_writer_is_atomic_and_restricts_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "private-report.json"
            payload = {"question": "private question", "answer": "private answer"}
            self.assertEqual(write_private_json(path, payload), str(path))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), payload)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
    def test_private_torch_checkpoint_writer_is_atomic_and_restricts_permissions(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "checkpoint.pt"
            payload = {"step": 3, "state_dict": {"weight": torch.ones(2)}}
            self.assertEqual(write_private_torch_checkpoint(payload, path), str(path))
            restored = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(restored["step"], 3)
            self.assertTrue(torch.equal(restored["state_dict"]["weight"], torch.ones(2)))
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
    def test_private_torch_checkpoint_writer_no_clobber(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            write_private_torch_checkpoint({"step": 1}, path)
            with self.assertRaises(FileExistsError):
                write_private_torch_checkpoint(
                    {"step": 2}, path, overwrite=False
                )
            restored = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(restored["step"], 1)

    def test_private_torch_checkpoint_serializes_to_exclusive_file_handle(self):
        calls = []

        def save(value, handle):
            calls.append(handle)
            handle.write(b"checkpoint-bytes")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            with patch.dict("sys.modules", {"torch": SimpleNamespace(save=save)}):
                write_private_torch_checkpoint({"step": 1}, path)
            self.assertEqual(path.read_bytes(), b"checkpoint-bytes")
            self.assertEqual(len(calls), 1)
            self.assertFalse(isinstance(calls[0], (str, Path)))
            self.assertTrue(calls[0].closed)

    def test_replacement_does_not_follow_existing_symlink(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.txt"
            target.write_text("keep this target", encoding="utf-8")
            destination = root / "output.txt"
            try:
                destination.symlink_to(target)
            except OSError:
                self.skipTest("symlink creation not permitted")
            write_private_text(destination, "new private output")
            self.assertFalse(destination.is_symlink())
            self.assertEqual(destination.read_text(encoding="utf-8"), "new private output")
            self.assertEqual(target.read_text(encoding="utf-8"), "keep this target")


    def test_private_log_writer_rejects_symlink_and_hardlink_targets(self):
        if os.name != "posix":
            self.skipTest("POSIX no-follow and link-count guarantees required")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "important.txt"
            target.write_text("preserve", encoding="utf-8")
            symlink_log = root / "symlink.log"
            symlink_log.symlink_to(target)
            with self.assertRaises(OSError):
                open_private_log(symlink_log, overwrite=True)
            self.assertEqual(target.read_text(encoding="utf-8"), "preserve")

            hardlink_log = root / "hardlink.log"
            os.link(target, hardlink_log)
            with self.assertRaisesRegex(ValueError, "multiply-linked"):
                open_private_log(hardlink_log, overwrite=True)
            self.assertEqual(target.read_text(encoding="utf-8"), "preserve")

            fifo_log = root / "fifo.log"
            os.mkfifo(fifo_log)
            with self.assertRaises(OSError):
                open_private_log(fifo_log, overwrite=True)
            self.assertTrue(fifo_log.is_fifo())

    @unittest.skipUnless(os.name == "posix", "ownership checks are POSIX-specific")
    def test_private_log_overwrite_requires_current_user_ownership(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text("preserve", encoding="utf-8")
            current_uid = os.getuid()
            with patch("src.ltm.secure_io.os.getuid", return_value=current_uid + 1):
                with self.assertRaisesRegex(PermissionError, "owned by the current user"):
                    open_private_log(path, overwrite=True)
            self.assertEqual(path.read_text(encoding="utf-8"), "preserve")

    def test_private_log_writer_creates_owner_only_and_supports_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            with open_private_log(path) as handle:
                handle.write("first")
            with self.assertRaises(FileExistsError):
                open_private_log(path)
            if getattr(os, "O_NOFOLLOW", 0):
                with open_private_log(path, overwrite=True) as handle:
                    handle.write("second")
                self.assertEqual(path.read_text(encoding="utf-8"), "second")
            else:
                with self.assertRaisesRegex(OSError, "safe log overwrite"):
                    open_private_log(path, overwrite=True)
                self.assertEqual(path.read_text(encoding="utf-8"), "first")
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
