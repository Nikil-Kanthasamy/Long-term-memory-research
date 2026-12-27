"""Export pinned MemoryAgentBench splits to local JSONL for auditing.

Install the optional upstream reader with:
    python -m pip install "datasets>=3,<5"

No benchmark rows are written to this repository. Keep exported files local and
treat the conversation/question/answer text as benchmark data.
"""
import argparse
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import (
    validate_distinct_output_paths, write_private_text, write_private_text_chunks,
)

DATASET_ID = "ai-hyz/MemoryAgentBench"
DATASET_REVISION = "00d1946269e29b41eed74511997afa8171b91e08"
DEFAULT_SPLITS = ("Accurate_Retrieval", "Conflict_Resolution")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def export_split(dataset, split, destination, dataset_id=DATASET_ID,
                 dataset_revision=DATASET_REVISION, overwrite=False):
    for field, value in (
        ("split", split),
        ("dataset_id", dataset_id),
        ("dataset_revision", dataset_revision),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be non-empty text")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")
    rows = dataset[split]
    path = Path(destination)
    manifest_path = Path(str(path) + ".manifest.json")
    validate_distinct_output_paths(
        {}, {"export": path, "manifest": manifest_path}, overwrite=overwrite
    )
    write_private_text_chunks(
        path,
        (json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        overwrite=overwrite,
    )
    manifest = {
        "schema_version": 1,
        "artifact_type": "memoryagentbench-export",
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "split": split,
        "exported_rows": len(rows),
        "export_jsonl_sha256": sha256_file(path),
        "exporter_script_sha256": sha256_file(__file__),
        "runtime_versions": {
            "python": sys.version,
            "python_implementation": sys.implementation.name,
            "datasets": _package_version("datasets"),
            "huggingface_hub": _package_version("huggingface_hub"),
            "pyarrow": _package_version("pyarrow"),
        },
    }
    write_private_text(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        overwrite=overwrite,
    )
    return len(rows)


def verify_export_manifest(destination, manifest_path=None):
    """Fail closed unless an export matches its published provenance manifest.

    The JSONL and manifest are separate atomic files, not one filesystem
    transaction. Consumers should call this before trusting an export; a
    missing manifest or a stale manifest after an interrupted overwrite is
    rejected.
    """
    path = Path(destination)
    manifest = Path(manifest_path) if manifest_path is not None else Path(
        str(path) + ".manifest.json"
    )
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read export manifest: {manifest}") from exc
    if (
        not isinstance(payload, dict)
        or isinstance(payload.get("schema_version"), bool)
        or not isinstance(payload.get("schema_version"), int)
        or payload.get("schema_version") != 1
        or payload.get("artifact_type") != "memoryagentbench-export"
        or not isinstance(payload.get("export_jsonl_sha256"), str)
        or len(payload["export_jsonl_sha256"]) != 64
        or any(char not in "0123456789abcdef" for char in payload["export_jsonl_sha256"])
        or isinstance(payload.get("exported_rows"), bool)
        or not isinstance(payload.get("exported_rows"), int)
        or payload["exported_rows"] < 0
        or not isinstance(payload.get("dataset_id"), str)
        or not payload["dataset_id"].strip()
        or not isinstance(payload.get("dataset_revision"), str)
        or not payload["dataset_revision"].strip()
        or not isinstance(payload.get("split"), str)
        or not payload["split"].strip()
        or payload["dataset_id"] != payload["dataset_id"].strip()
        or payload["dataset_revision"] != payload["dataset_revision"].strip()
        or payload["split"] != payload["split"].strip()
        or not isinstance(payload.get("exporter_script_sha256"), str)
        or len(payload["exporter_script_sha256"]) != 64
        or any(char not in "0123456789abcdef" for char in payload["exporter_script_sha256"])
        or not isinstance(payload.get("runtime_versions"), dict)
        or not isinstance(payload["runtime_versions"].get("python"), str)
        or not payload["runtime_versions"]["python"].strip()
        or not isinstance(payload["runtime_versions"].get("python_implementation"), str)
        or not payload["runtime_versions"]["python_implementation"].strip()
        or any(
            value is not None and (
                not isinstance(value, str) or not value.strip()
            )
            for key, value in payload["runtime_versions"].items()
            if key in ("datasets", "huggingface_hub", "pyarrow")
        )
        or any(
            key not in payload["runtime_versions"]
            for key in ("datasets", "huggingface_hub", "pyarrow")
        )
    ):
        raise ValueError("export manifest has an unsupported or malformed schema")
    try:
        # Hash and count the exact same byte snapshot. Separate reads would
        # allow a concurrent replacement to mix two different file versions.
        export_bytes = path.read_bytes()
        export_digest = hashlib.sha256(export_bytes).hexdigest()
        export_text = export_bytes.decode("utf-8")
        row_count = sum(1 for _ in io.StringIO(export_text, newline=None))
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read exported JSONL: {path}") from exc
    if export_digest != payload["export_jsonl_sha256"]:
        raise ValueError("export JSONL does not match its provenance manifest")
    if payload.get("exported_rows") != row_count:
        raise ValueError("export row count does not match its provenance manifest")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/memoryagentbench-local")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument(
        "--overwrite", action="store_true",
        help="explicitly replace existing export and manifest files",
    )
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("split names must be unique")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            'Missing optional dependency. Install with: pip install "datasets>=3,<5"'
        ) from exc

    dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    for split in args.splits:
        if split not in dataset:
            raise SystemExit(f"Unknown split {split!r}; available: {list(dataset.keys())}")
    output_paths = {}
    for split in args.splits:
        destination = Path(args.output_dir) / f"{split}.jsonl"
        output_paths[f"{split} export"] = destination
        output_paths[f"{split} manifest"] = Path(str(destination) + ".manifest.json")
    validate_distinct_output_paths({}, output_paths, overwrite=args.overwrite)
    for split in args.splits:
        destination = Path(args.output_dir) / f"{split}.jsonl"
        count = export_split(dataset, split, destination, overwrite=args.overwrite)
        print(f"{split}: exported {count} context rows to {destination}")


if __name__ == "__main__":
    main()
