"""Prepare a pinned public WikiText-2 raw split as plain-text files.

Install the optional dataset dependency with:
    python -m pip install -r requirements-tiny-lm-data.txt
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def write_dataset_outputs(dataset, output_dir, datasets_version):
    """Write text splits and immutable source/output fingerprints."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    split_files = {}
    for split in ("train", "validation", "test"):
        lines = [row["text"] for row in dataset[split] if row["text"].strip()]
        content = "\n".join(lines) + "\n"
        path = output / f"{split}.txt"
        path.write_text(content, encoding="utf-8")
        raw = content.encode("utf-8")
        split_files[split] = {
            "file": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "non_empty_lines": len(lines),
        }
        print(f"{split}: {len(lines)} non-empty lines -> {path}")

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
    (output / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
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
    (output / "PROVENANCE.txt").write_text(text, encoding="utf-8")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/wikitext-2")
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
        dataset, args.output_dir, importlib.metadata.version("datasets")
    )


if __name__ == "__main__":
    main()
