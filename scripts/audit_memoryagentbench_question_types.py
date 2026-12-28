"""Audit question_type metadata without exposing benchmark questions or answers.

Input JSONL and its prepared manifest remain local. The report contains only
aggregate metadata counts and provenance hashes; it does not infer temporal
meaning from dataset labels.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import open_private_read, read_private_bytes, sha256_private_file, validate_distinct_output_paths, write_private_json

PINNED_DATASET_REVISION = "00d1946269e29b41eed74511997afa8171b91e08"
DATASET_ID = "ai-hyz/MemoryAgentBench"


def sha256_file(path):
    return sha256_private_file(path, "prepared dataset")[0]


def read_jsonl_with_sha256(path):
    """Parse JSONL and hash the exact bytes consumed from one open file."""
    rows = []
    digest = hashlib.sha256()
    with open_private_read(path, "prepared dataset") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid UTF-8") from exc
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows, digest.hexdigest()


def read_jsonl(path):
    return read_jsonl_with_sha256(path)[0]


def audit_question_types(prepared_rows, expected_split=None):
    """Return aggregate question_type counts, including missing/invalid values."""
    if not isinstance(prepared_rows, (list, tuple)):
        raise ValueError("prepared_rows must be a list or tuple")
    counts = defaultdict(Counter)
    totals = Counter()
    for row_number, context in enumerate(prepared_rows, start=1):
        if not isinstance(context, dict):
            raise ValueError(f"prepared row {row_number} must be an object")
        split, source = context.get("split"), context.get("source")
        if not isinstance(split, str) or not split.strip() or split != split.strip():
            raise ValueError(f"prepared row {row_number} has invalid split")
        if not isinstance(source, str) or not source.strip() or source != source.strip():
            raise ValueError(f"prepared row {row_number} has invalid source")
        if expected_split is not None and split != expected_split:
            raise ValueError(f"prepared row {row_number} split does not match its manifest")
        qa_pairs = context.get("qa_pairs")
        if not isinstance(qa_pairs, list):
            raise ValueError(f"prepared row {row_number} qa_pairs must be a list")
        group = (split, source)
        for pair_number, pair in enumerate(qa_pairs, start=1):
            if not isinstance(pair, dict):
                raise ValueError(
                    f"prepared row {row_number} QA pair {pair_number} must be an object"
                )
            totals[group] += 1
            value = pair.get("question_type")
            if value is None:
                label = "<missing>"
            elif not isinstance(value, str) or not value.strip() or value != value.strip():
                label = "<invalid>"
            else:
                label = value
            counts[group][label] += 1

    return {
        "schema_version": 1,
        "artifact_type": "memoryagentbench-question-type-audit",
        "interpretation": (
            "Counts only. Dataset question_type labels are not mapped to "
            "current-state/history semantics by this audit."
        ),
        "groups": [
            {
                "split": split,
                "source": source,
                "questions": totals[(split, source)],
                "question_type_counts": dict(sorted(counts[(split, source)].items())),
            }
            for split, source in sorted(totals)
        ],
        "total_questions": sum(totals.values()),
    }


def load_and_audit(prepared_path, manifest_path):
    prepared_path, manifest_path = Path(prepared_path), Path(manifest_path)
    try:
        manifest_payload = read_private_bytes(manifest_path, "prepared manifest")
        manifest = json.loads(manifest_payload.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("prepared manifest is unreadable") from exc
    if (
        not isinstance(manifest, dict)
        or isinstance(manifest.get("schema_version"), bool)
        or not isinstance(manifest.get("schema_version"), int)
        or manifest.get("schema_version") != 1
        or manifest.get("artifact_type") != "memoryagentbench-prepared"
    ):
        raise ValueError("prepared manifest has an unsupported schema or artifact type")
    if manifest.get("dataset_id") != DATASET_ID:
        raise ValueError("prepared manifest dataset ID is unsupported")
    if manifest.get("dataset_revision") != PINNED_DATASET_REVISION:
        raise ValueError("prepared manifest dataset revision is not the pinned revision")
    split = manifest.get("split")
    if not isinstance(split, str) or not split.strip() or split != split.strip():
        raise ValueError("prepared manifest split is invalid")
    for field in ("prepared_contexts", "prepared_questions"):
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"prepared manifest {field} is invalid")
    expected_hash = manifest.get("prepared_jsonl_sha256")
    if (not isinstance(expected_hash, str) or len(expected_hash) != 64
            or any(char not in "0123456789abcdef" for char in expected_hash)):
        raise ValueError("prepared manifest JSONL hash is invalid")
    prepared_rows, actual_hash = read_jsonl_with_sha256(prepared_path)
    if expected_hash != actual_hash:
        raise ValueError("prepared JSONL hash does not match prepared manifest")
    report = audit_question_types(prepared_rows, expected_split=split)
    if manifest["prepared_contexts"] != len(prepared_rows):
        raise ValueError("prepared context count does not match its provenance manifest")
    if manifest["prepared_questions"] != report["total_questions"]:
        raise ValueError("prepared question count does not match its provenance manifest")
    report["dataset_revision"] = manifest["dataset_revision"]
    report["prepared_jsonl_sha256"] = actual_hash
    report["prepared_manifest_sha256"] = hashlib.sha256(
        manifest_payload
    ).hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--manifest", help="defaults to <prepared>.manifest.json")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="allow replacing an existing audit report",
    )
    args = parser.parse_args()
    prepared = Path(args.prepared)
    manifest = Path(args.manifest) if args.manifest else Path(str(prepared) + ".manifest.json")
    try:
        validate_distinct_output_paths(
            {"prepared": prepared, "manifest": manifest},
            {"report": args.output},
            overwrite=args.overwrite,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    report = load_and_audit(prepared, manifest)
    write_private_json(args.output, report, overwrite=args.overwrite)
    print(json.dumps({
        "output": str(args.output),
        "total_questions": report["total_questions"],
        "groups": len(report["groups"]),
        "contains_benchmark_text": False,
    }, indent=2))


if __name__ == "__main__":
    main()
