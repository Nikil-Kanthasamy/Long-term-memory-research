"""Export pinned MemoryAgentBench splits to local JSONL for auditing.

Install the optional upstream reader with:
    python -m pip install "datasets>=3,<5"

No benchmark rows are written to this repository. Keep exported files local and
treat the conversation/question/answer text as benchmark data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import write_private_text

DATASET_ID = "ai-hyz/MemoryAgentBench"
DATASET_REVISION = "00d1946269e29b41eed74511997afa8171b91e08"
DEFAULT_SPLITS = ("Accurate_Retrieval", "Conflict_Resolution")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_split(dataset, split, destination, dataset_id=DATASET_ID,
                 dataset_revision=DATASET_REVISION):
    rows = dataset[split]
    path = Path(destination)
    rendered = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )
    write_private_text(path, rendered)
    manifest = {
        "schema_version": 1,
        "artifact_type": "memoryagentbench-export",
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "split": split,
        "exported_rows": len(rows),
        "export_jsonl_sha256": sha256_file(path),
        "exporter_script_sha256": sha256_file(__file__),
    }
    write_private_text(
        Path(str(path) + ".manifest.json"),
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/memoryagentbench-local")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    args = parser.parse_args()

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
        destination = Path(args.output_dir) / f"{split}.jsonl"
        count = export_split(dataset, split, destination)
        print(f"{split}: exported {count} context rows to {destination}")


if __name__ == "__main__":
    main()
