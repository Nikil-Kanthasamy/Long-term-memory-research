"""Prepare a pinned public WikiText-2 raw split as plain-text files.

Install the optional dataset dependency with:
    python -m pip install -r requirements-tiny-lm-data.txt
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import write_private_text

DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def write_dataset_outputs(dataset, output_dir, datasets_version, overwrite=False):
    """Write text splits and immutable source/output fingerprints."""
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")
    if not isinstance(datasets_version, str) or not datasets_version.strip():
        raise ValueError("datasets_version must be non-empty text")

    # Validate every source row before creating or replacing any output.
    split_contents = {}
    for split in ("train", "validation", "test"):
        try:
            rows = dataset[split]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"dataset is missing required {split!r} split") from exc
        lines = []
        for row_number, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                raise ValueError(f"{split} row {row_number} must be a JSON object")
            text = row.get("text")
            if not isinstance(text, str):
                raise ValueError(f"{split} row {row_number} text must be a string")
            if text.strip():
                lines.append(text)
        split_contents[split] = "\n".join(lines) + "\n"

    output = Path(output_dir)
    output_paths = [output / name for name in (
        "train.txt", "validation.txt", "test.txt", "PROVENANCE.json", "PROVENANCE.txt"
    )]
    existing = [path for path in output_paths if os.path.lexists(path)]
    if existing and not overwrite:
        raise FileExistsError(
            "WikiText output artifacts already exist; choose a fresh output directory "
            "or pass overwrite=True"
        )
    output.mkdir(parents=True, exist_ok=True)

    split_files = {}
    for split, content in split_contents.items():
        path = output / f"{split}.txt"
        write_private_text(path, content, overwrite=overwrite)
        raw = content.encode("utf-8")
        split_files[split] = {
            "file": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "non_empty_lines": sum(1 for line in content.splitlines() if line.strip()),
        }
        print(f"{split}: {split_files[split]['non_empty_lines']} non-empty lines -> {path}")

    provenance = {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "configuration": DATASET_CONFIG,
        "revision": DATASET_REVISION,
        "datasets_library_version": datasets_version,
        "source_url": "https://huggingface.co/datasets/Salesforce/wikitext",
        "paper": "Merity et al. (2016), Pointer Sentinel Mixture Models",
        "paper_url": "https://arxiv.org/abs/1609.07843",
        "split_files": split_files,
        "protocol": {
            "training": "train.txt",
            "validation": "validation.txt (model selection only)",
            "test": "test.txt (not used by the trainer)",
        },
    }
    write_private_text(
        output / "PROVENANCE.json",
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        overwrite=overwrite,
    )
    text = (
        f"Dataset: {DATASET_ID}, configuration {DATASET_CONFIG}\n"
        f"Revision: {DATASET_REVISION}\n"
        f"Datasets library version: {datasets_version}\n"
        "Source: https://huggingface.co/datasets/Salesforce/wikitext\n"
        "License stated by dataset card: Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)\n"
        "Paper: Merity et al. (2016), Pointer Sentinel Mixture Models, https://arxiv.org/abs/1609.07843\n"
        "Training uses train.txt; validation.txt is held out for model selection; test.txt is not used by the trainer.\n"
    )
    for split, record in split_files.items():
        text += (
            f"{split}.txt SHA-256: {record['sha256']} "
            f"({record['bytes']} bytes; {record['non_empty_lines']} non-empty lines)\n"
        )
    write_private_text(output / "PROVENANCE.txt", text, overwrite=overwrite)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/wikitext-2")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="explicitly replace existing split and provenance files",
    )
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install the optional dataset dependency: pip install -r requirements-tiny-lm-data.txt"
        ) from exc

    dataset = load_dataset(
        DATASET_ID, DATASET_CONFIG, revision=DATASET_REVISION
    )
    write_dataset_outputs(
        dataset, args.output_dir, importlib.metadata.version("datasets"),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
