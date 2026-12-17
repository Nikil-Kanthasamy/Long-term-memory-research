"""Download a revision-pinned LongMemEval JSON without adding it to Git."""
import argparse
import hashlib
import json
import os
import stat
import tempfile
import sys
from pathlib import Path
from urllib.request import urlretrieve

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


def download_dataset_file(variant, output_dir, downloader=urlretrieve):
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
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".download", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    published_destination_identity = None
    try:
        downloader(url, temporary)
        # Validate and fingerprint through one open descriptor, then flush the
        # downloaded bytes before the hard-link makes the dataset visible.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(temporary, flags)
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise ValueError("downloaded dataset must be a regular, singly-linked file")
            if os.name == "posix" and metadata.st_uid != os.getuid():
                raise PermissionError("downloaded dataset must be owned by the current user")
            if os.name == "posix":
                os.fchmod(descriptor, 0o600)
            digest_builder = hashlib.sha256()
            size = 0
            with os.fdopen(descriptor, "rb") as handle:
                descriptor = None
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest_builder.update(chunk)
                    size += len(chunk)
                if os.name == "posix":
                    os.fsync(handle.fileno())
            digest = digest_builder.hexdigest()
        finally:
            if descriptor is not None:
                os.close(descriptor)
        # Hard-link publication is atomic and refuses a path created after preflight.
        os.link(temporary, destination)
        published_stat = os.stat(temporary, follow_symlinks=False)
        published_destination_identity = (published_stat.st_dev, published_stat.st_ino)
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
        # The dataset and manifest are now a valid published pair. Failure to
        # remove the private temporary hard link must not roll back that pair.
        try:
            temporary.unlink()
        except OSError:
            pass
    except BaseException:
        # Keep the temporary hard link alive until after the identity check so
        # the published inode cannot be recycled and mistaken for a replacement.
        if published_destination_identity is not None:
            try:
                current = os.stat(destination, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == published_destination_identity:
                    destination.unlink()
            except FileNotFoundError:
                pass
        temporary.unlink(missing_ok=True)
        # Never unlink the manifest on failure: no-clobber publication may
        # have failed because another process created it after preflight.
        raise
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
