"""Seed synthetic, non-sensitive memories for the content-evaluation pilot."""
import argparse
import json
from pathlib import Path

from src.ltm.config import db_path
from src.ltm.store import MemoryStore
from src.ltm.secure_io import read_private_bytes, validate_distinct_output_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default="content-eval-pilot")
    parser.add_argument(
        "--memories",
        default="examples/content_eval_pilot_memories.json",
        help="JSON array of synthetic memory records",
    )
    args = parser.parse_args()
    if not isinstance(args.user, str) or not args.user.strip():
        parser.error("--user must be a non-empty string")
    records = json.loads(
        read_private_bytes(args.memories, "synthetic memory seed").decode("utf-8")
    )
    if not isinstance(records, list) or not records:
        raise ValueError("Memory seed file must contain a non-empty JSON list")

    normalized_records = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Seed record {index} must be an object")
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Seed record {index} must contain non-empty string content")
        category = record.get("category", "fact")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Seed record {index} category must be a non-empty string")
        normalized_records.append({
            "content": content,
            "category": category,
            "importance": record.get("importance", 0.5),
            "confidence": record.get("confidence", 1.0),
        })

    # The store batch method validates all records and commits them in one
    # transaction, so a late invalid importance/confidence cannot leave a
    # partially seeded pilot database.
    database_path = Path(db_path()).expanduser()
    try:
        validate_distinct_output_paths(
            {"seed_file": args.memories},
            {"database": database_path},
            overwrite=True,
        )
    except ValueError as exc:
        parser.error(str(exc))
    store = MemoryStore(database_path)
    ids = store.add_memories_batch(args.user, normalized_records)
    print(json.dumps({
        "user_id": args.user,
        "seed_records": len(normalized_records),
        "memory_ids": ids,
        "unique_memory_ids": len(set(ids)),
        "database": db_path(),
        "note": "Synthetic data only. Re-running is idempotent for exact duplicate memory text.",
    }, indent=2))


if __name__ == "__main__":
    main()
