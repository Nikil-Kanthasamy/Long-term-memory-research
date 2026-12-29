"""Download a revision-pinned LongMemEval JSON without adding it to Git."""
import argparse
import hashlib
import json
import os
import stat
import tempfile
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import write_private_json

FILES = {
    "s": "longmemeval_s_cleaned.json",
    "oracle": "longmemeval_oracle.json",
    "m": "longmemeval_m_cleaned.json",
}
DATASET_ID = "xiaowu0162/longmemeval-cleaned"
DATASET_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
BASE = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/"
DOWNLOAD_TIMEOUT_SECONDS = 60


def _download_to_handle(url, handle):
    """Stream the response into an already-open private file descriptor."""
    with urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)


def download_dataset_file(variant, output_dir, downloader=None):
    if variant not in FILES:
        raise ValueError(f"unsupported LongMemEval variant: {variant}")
    destination = Path(output_dir) / FILES[variant]
    manifest_path = Path(str(destination) + ".manifest.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination) or os.path.lexists(manifest_path):
        raise FileExistsError(
            f"{destination} or its provenance manifest already exists; "
            "move or remove both before downloading again"
        )
    url = BASE + FILES[variant]

    # Keep the temporary file inside a private 0700 directory and stream through
    # its already-open descriptor. Reopening a temporary pathname with
    # urlretrieve would create a symlink-replacement race.
    temporary_directory = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.", suffix=".download",
        dir=destination.parent,
    ))
    if os.name == "posix":
        os.chmod(temporary_directory, 0o700)
    temporary = temporary_directory / "payload"
    temporary_name = "payload"
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    directory_descriptor = None
    descriptor = None
    published_destination_identity = None
    try:
        if os.name == "posix":
            directory_descriptor = os.open(
                temporary_directory,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
            )
            directory_metadata = os.fstat(directory_descriptor)
            if (
                not stat.S_ISDIR(directory_metadata.st_mode)
                or directory_metadata.st_uid != os.getuid()
                or stat.S_IMODE(directory_metadata.st_mode) & 0o077
            ):
                raise PermissionError("temporary download directory must be private and owner-controlled")
            descriptor = os.open(
                temporary_name, flags, 0o600, dir_fd=directory_descriptor
            )
        else:
            descriptor = os.open(temporary, flags, 0o666)
        with os.fdopen(os.dup(descriptor), "wb") as handle:
            (downloader or _download_to_handle)(url, handle)
            handle.flush()
            os.fsync(handle.fileno())

        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError("downloaded dataset must be a regular, singly-linked file")
        if os.name == "posix":
            if metadata.st_uid != os.getuid():
                raise PermissionError("downloaded dataset must be owned by the current user")
            os.fchmod(descriptor, 0o600)

        # Fingerprint the exact open inode; do not reopen a path that could have
        # been substituted between validation and reading.
        os.lseek(descriptor, 0, os.SEEK_SET)
        digest_builder = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest_builder.update(chunk)
            size += len(chunk)
        os.fsync(descriptor)
        digest = digest_builder.hexdigest()

        if directory_descriptor is not None:
            path_metadata = os.stat(
                temporary_name, dir_fd=directory_descriptor, follow_symlinks=False
            )
        else:
            path_metadata = os.stat(temporary, follow_symlinks=False)
        if (
            not stat.S_ISREG(path_metadata.st_mode)
            or path_metadata.st_dev != metadata.st_dev
            or path_metadata.st_ino != metadata.st_ino
            or path_metadata.st_nlink != 1
        ):
            raise ValueError("temporary dataset path no longer identifies the downloaded file")

        # The source resides in a private directory; hard-link publication is
        # atomic and refuses a destination created after the initial check.
        if directory_descriptor is not None:
            os.link(
                temporary_name, destination, src_dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        else:
            os.link(temporary, destination, follow_symlinks=False)
        published_destination_identity = (metadata.st_dev, metadata.st_ino)
        manifest = {
            "schema_version": 1,
            "dataset_id": DATASET_ID,
            "revision": DATASET_REVISION,
            "variant": variant,
            "file": destination.name,
            "source_url": url,
            "sha256": digest,
            "bytes": size,
        }
        write_private_json(manifest_path, manifest, overwrite=False)
    except BaseException:
        # Roll back only the exact inode published by this process. Never
        # remove a competing writer's replacement or manifest.
        if published_destination_identity is not None:
            try:
                current = os.stat(destination, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == published_destination_identity:
                    destination.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if directory_descriptor is not None:
            try:
                os.unlink(temporary_name, dir_fd=directory_descriptor)
            except OSError:
                pass
            os.close(directory_descriptor)
        else:
            temporary.unlink(missing_ok=True)
        try:
            temporary_directory.rmdir()
        except OSError:
            pass
    return destination, manifest_path, manifest


def main():
    parser = argparse.ArgumentParser(description="Download official LongMemEval data")
    parser.add_argument("--variant", choices=FILES, default="s")
    parser.add_argument("--output-dir", default="data")
    args = parser.parse_args()
    destination, manifest_path, manifest = download_dataset_file(
        args.variant, args.output_dir
    )
    print(json.dumps({
        "output": str(destination),
        "manifest": str(manifest_path),
        "dataset_id": manifest["dataset_id"],
        "revision": manifest["revision"],
        "sha256": manifest["sha256"],
        "bytes": manifest["bytes"],
    }, indent=2))
    print("Dataset files are ignored by Git via the data/ entry in .gitignore.")


if __name__ == "__main__":
    main()
