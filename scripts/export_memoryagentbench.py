"""Export pinned MemoryAgentBench splits to local JSONL for auditing.

Install the optional upstream reader with:
    python -m pip install "datasets>=3,<5"

No benchmark rows are written to this repository. Keep exported files local and
treat the conversation/question/answer text as benchmark data.
"""
import argparse
import json
from pathlib import Path

DATASET_ID = "ai-hyz/MemoryAgentBench"
DATASET_REVISION = "00d1946269e29b41eed74511997afa8171b91e08"
DEFAULT_SPLITS = ("Accurate_Retrieval", "Conflict_Resolution")


def export_split(dataset, split, destination):
    rows = dataset[split]
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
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
