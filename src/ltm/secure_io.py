"""Private, atomic filesystem output helpers for user-derived artifacts."""
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path


def _validate_overwrite(overwrite):
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")


def fsync_directory(path):
    """Persist directory-entry changes after atomic artifact publication on POSIX."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(str(Path(path)), flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def validate_distinct_output_paths(inputs, outputs, overwrite=False):
    """Reject output aliases to inputs/each other and implicit replacement."""
    _validate_overwrite(overwrite)
    normalized_inputs = {
        label: Path(path).expanduser() for label, path in inputs.items()
    }
    normalized_outputs = {
        label: Path(path).expanduser() for label, path in outputs.items()
    }
    resolved_outputs = {}
    for label, output in normalized_outputs.items():
        resolved = output.resolve()
        for previous_label, previous in resolved_outputs.items():
            previous_path = normalized_outputs[previous_label]
            if resolved == previous or (
                output.exists() and previous_path.exists()
                and output.samefile(previous_path)
            ):
                raise ValueError(
                    f"output paths {label!r} and {previous_label!r} refer to the same file"
                )
        resolved_outputs[label] = resolved
        for input_label, source in normalized_inputs.items():
            if resolved == source.resolve() or (
                output.exists() and source.exists() and output.samefile(source)
            ):
                raise ValueError(
                    f"output {label!r} aliases input {input_label!r}"
                )
        if os.path.lexists(output) and not overwrite:
            raise FileExistsError(
                f"output {label!r} already exists; pass overwrite=True to replace it"
            )


def read_private_bytes(path, label="input"):
    """Read an owner-owned regular file through a no-follow descriptor."""
    source = Path(path)
    if os.name == "posix" and not getattr(os, "O_NOFOLLOW", 0):
        raise OSError("safe input reads require POSIX O_NOFOLLOW support")
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0))
    descriptor = os.open(source, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError(f"{label} must be a regular, singly-linked file: {source}")
        if os.name == "posix" and metadata.st_uid != os.geteuid():
            raise PermissionError(f"{label} is not owned by the current user: {source}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            return handle.read()
    finally:
        if descriptor is not None:
            os.close(descriptor)


def sha256_private_file(path, label="input"):
    """Fingerprint an owner-owned regular file without following links."""
    source = Path(path)
    if os.name == "posix" and not getattr(os, "O_NOFOLLOW", 0):
        raise OSError("safe input fingerprints require POSIX O_NOFOLLOW support")
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0))
    descriptor = os.open(source, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError(f"{label} must be a regular, singly-linked file: {source}")
        if os.name == "posix" and metadata.st_uid != os.geteuid():
            raise PermissionError(f"{label} is not owned by the current user: {source}")
        digest = hashlib.sha256()
        size_bytes = 0
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
                size_bytes += len(chunk)
        return digest.hexdigest(), size_bytes
    finally:
        if descriptor is not None:
            os.close(descriptor)


def write_private_text(path, text, overwrite=True):
    """Atomically write UTF-8 text; use overwrite=False for race-safe no-clobber."""
    _validate_overwrite(overwrite)
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        if os.name == "posix":
            os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Atomic no-clobber publication also rejects dangling symlinks.
            os.link(temporary, destination)
            temporary.unlink()
        fsync_directory(destination.parent)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary.unlink(missing_ok=True)
        raise
    return str(destination)



def write_private_text_chunks(path, chunks, overwrite=True):
    """Atomically write an iterable of UTF-8 text chunks without buffering it all."""
    _validate_overwrite(overwrite)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        if os.name == "posix":
            os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            for chunk in chunks:
                if not isinstance(chunk, str):
                    raise TypeError("text chunks must be strings")
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Atomic no-clobber publication also rejects dangling symlinks.
            os.link(temporary, destination)
            temporary.unlink()
        fsync_directory(destination.parent)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary.unlink(missing_ok=True)
        raise
    return str(destination)


def write_private_torch_checkpoint(value, path, overwrite=True):
    """Atomically save a checkpoint; use overwrite=False for race-safe no-clobber."""
    _validate_overwrite(overwrite)
    import torch

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        if os.name == "posix":
            os.fchmod(descriptor, 0o600)
        # Keep the original exclusive file descriptor throughout serialization.
        # Reopening the temporary pathname would introduce a symlink/replacement
        # race in a directory writable by another local principal.
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
            os.unlink(temporary)
        fsync_directory(destination.parent)
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        temporary.unlink(missing_ok=True)
        raise
    return str(destination)


def write_private_json(path, value, overwrite=True):
    """Atomically write JSON; use overwrite=False for race-safe no-clobber."""
    return write_private_text(
        path, json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        overwrite=overwrite,
    )


def open_private_log(path, overwrite=False):
    """Open a private log without following symlinks or truncating hard links."""
    _validate_overwrite(overwrite)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existed = os.path.lexists(destination)
    if existed and not overwrite:
        raise FileExistsError(f"log already exists: {destination}")
    if existed and not getattr(os, "O_NOFOLLOW", 0):
        raise OSError("safe log overwrite is unavailable on this platform")
    flags = (os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0))
    if not existed:
        flags |= os.O_EXCL
    descriptor = os.open(destination, flags, 0o600 if os.name == "posix" else 0o666)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"log path is not a regular file: {destination}")
        if os.name == "posix" and metadata.st_uid != os.getuid():
            raise PermissionError("log file must be owned by the current user")
        if metadata.st_nlink != 1:
            raise ValueError(f"refusing to write a multiply-linked log: {destination}")
        if os.name == "posix":
            os.fchmod(descriptor, 0o600)
        if existed:
            os.ftruncate(descriptor, 0)
        return os.fdopen(descriptor, "w", encoding="utf-8")
    except BaseException:
        os.close(descriptor)
        raise
