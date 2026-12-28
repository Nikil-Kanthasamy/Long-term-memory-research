"""Audit exported MemoryAgentBench JSONL without storing benchmark text.

Input is one JSON object per line, matching a row returned by Hugging Face
Datasets. The script emits aggregate metadata only; it never copies contexts,
questions, or answers into its report.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import open_private_read, validate_distinct_output_paths, write_private_text

PRIMARY_SOURCE_PREFIXES = ("eventqa_", "factconsolidation_")


def _is_string_list(value):
    return isinstance(value, list) and all(
        isinstance(item, str) and bool(item.strip()) for item in value
    )


def _is_qa_id_list(value):
    return isinstance(value, list) and all(
        not isinstance(item, bool)
        and (
            (isinstance(item, str) and bool(item.strip()))
            or isinstance(item, int)
        )
        for item in value
    )


def audit_rows(rows):
    """Validate row structure and return privacy-preserving aggregate counts."""
    report = {
        "rows": 0,
        "questions": 0,
        "sources": {},
        "source_questions": {},
        "primary_source_rows": 0,
        "primary_source_questions": 0,
        "excluded_source_rows": 0,
        "excluded_source_questions": 0,
        "chunk_sessions": 0,
        "turns": 0,
        "answer_marked_turns": 0,
        "warnings": [],
    }
    sources = Counter()
    source_questions = Counter()
    source_sessions = Counter()
    source_turns = Counter()
    source_answer_marked_turns = Counter()
    source_rows_with_haystack_sessions = Counter()
    report["qa_pair_ids"] = 0
    report["qa_pair_ids_unique_within_rows"] = 0
    errors = []

    for row_number, row in enumerate(rows, start=1):
        prefix = f"row {row_number}"
        if not isinstance(row, dict):
            errors.append(f"{prefix}: expected a JSON object")
            continue
        context = row.get("context")
        questions = row.get("questions")
        answers = row.get("answers")
        metadata = row.get("metadata")
        if not isinstance(context, str) or not context.strip():
            errors.append(f"{prefix}: missing/non-string context")
        if not _is_string_list(questions) or not questions:
            errors.append(f"{prefix}: questions must be a non-empty string list")
            questions = []
        if not isinstance(answers, list) or len(answers) != len(questions):
            errors.append(f"{prefix}: answers must align one-to-one with questions")
            answers = []
        elif any(not _is_string_list(aliases) or not aliases for aliases in answers):
            errors.append(f"{prefix}: each question needs a non-empty list of answer aliases")
        if not isinstance(metadata, dict):
            errors.append(f"{prefix}: metadata must be an object")
            metadata = {}
        source = metadata.get("source")
        if not isinstance(source, str) or not source.strip():
            errors.append(f"{prefix}: metadata.source must be a non-empty string")
            source = "INVALID"
        source = source.strip().lower()

        report["rows"] += 1
        report["questions"] += len(questions)
        sources[source] += 1
        source_questions[source] += len(questions)
        if source.startswith(PRIMARY_SOURCE_PREFIXES):
            report["primary_source_rows"] += 1
            report["primary_source_questions"] += len(questions)
        else:
            report["excluded_source_rows"] += 1
            report["excluded_source_questions"] += len(questions)

        pair_ids = metadata.get("qa_pair_ids")
        if pair_ids is not None:
            if not _is_qa_id_list(pair_ids) or len(pair_ids) != len(questions):
                errors.append(f"{prefix}: qa_pair_ids must align with questions")
            else:
                row_pair_ids = set()
                report["qa_pair_ids"] += len(pair_ids)
                for pair_id in pair_ids:
                    normalized_id = str(pair_id)
                    if isinstance(pair_id, str) and pair_id != pair_id.strip():
                        errors.append(f"{prefix}: padded qa_pair_id")
                    elif normalized_id in row_pair_ids:
                        errors.append(f"{prefix}: duplicate qa_pair_id within row")
                    row_pair_ids.add(normalized_id)
                report["qa_pair_ids_unique_within_rows"] += len(row_pair_ids)

        for field in ("question_dates", "question_types"):
            values = metadata.get(field)
            if values is not None and (
                not _is_string_list(values) or len(values) != len(questions)
            ):
                report["warnings"].append(
                    f"{prefix}: optional {field} length/type does not align with questions"
                )

        sessions = metadata.get("haystack_sessions")
        if sessions is not None:
            if not isinstance(sessions, list):
                errors.append(f"{prefix}: haystack_sessions must be a list")
            else:
                report["chunk_sessions"] += len(sessions)
                source_sessions[source] += len(sessions)
                source_rows_with_haystack_sessions[source] += 1
                for session_index, session in enumerate(sessions, start=1):
                    stack = [session]
                    turn_index = 0
                    while stack:
                        node = stack.pop()
                        if isinstance(node, list):
                            stack.extend(reversed(node))
                            continue
                        turn_index += 1
                        if not isinstance(node, dict):
                            errors.append(
                                f"{prefix}: session {session_index} item {turn_index} must be a turn object"
                            )
                            continue
                        if not isinstance(node.get("content"), str):
                            errors.append(
                                f"{prefix}: session {session_index} turn {turn_index} missing string content"
                            )
                        if not isinstance(node.get("has_answer"), bool):
                            errors.append(
                                f"{prefix}: session {session_index} turn {turn_index} has invalid has_answer"
                            )
                        elif node["has_answer"]:
                            report["answer_marked_turns"] += 1
                            source_answer_marked_turns[source] += 1
                        if not isinstance(node.get("role"), str):
                            errors.append(
                                f"{prefix}: session {session_index} turn {turn_index} missing string role"
                            )
                        report["turns"] += 1
                        source_turns[source] += 1

    report["sources"] = dict(sorted(sources.items()))
    report["source_questions"] = dict(sorted(source_questions.items()))
    report["source_chunk_sessions"] = dict(sorted(source_sessions.items()))
    report["source_turns"] = dict(sorted(source_turns.items()))
    report["source_answer_marked_turns"] = dict(sorted(source_answer_marked_turns.items()))
    report["source_rows_with_haystack_sessions"] = dict(sorted(source_rows_with_haystack_sessions.items()))
    if errors:
        raise ValueError("MemoryAgentBench audit failed:\n- " + "\n- ".join(errors))
    return report


def read_jsonl(path):
    rows = []
    with open_private_read(path, "benchmark JSONL") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid UTF-8") from exc
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", help="JSONL exported from one MemoryAgentBench split")
    parser.add_argument("--split", default="unspecified", help="split name for report metadata")
    parser.add_argument("--output", help="optional path for aggregate JSON report")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="allow replacing an existing output report",
    )
    args = parser.parse_args()
    if args.output:
        try:
            validate_distinct_output_paths(
                {"input": args.jsonl, "input manifest": str(args.jsonl) + ".manifest.json"},
                {"report": args.output},
                overwrite=args.overwrite,
            )
        except (FileExistsError, ValueError) as exc:
            parser.error(str(exc))
    result = {"dataset": "ai-hyz/MemoryAgentBench", "split": args.split}
    result.update(audit_rows(read_jsonl(args.jsonl)))
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        write_private_text(args.output, rendered, overwrite=args.overwrite)
    print(rendered, end="")


if __name__ == "__main__":
    main()
