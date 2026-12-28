"""Build an oracle-evidence extractive subset from official LongMemEval S.

Only benchmark turns marked has_answer=true are considered. A question is
eligible when its exact reference answer occurs in one such turn and survives
the same deterministic byte-context truncation used by the span evaluator.
This isolates span localization given gold evidence; it is not retrieval QA.
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import read_private_bytes, validate_distinct_output_paths, write_private_json, write_private_text


def _parse_dataset_datetime(value, field_name, row_number):
    """Parse documented LongMemEval timestamp forms to comparable UTC instants."""
    cleaned = re.sub(r"\s*\([A-Za-z]{3}\)\s*", " ", value).strip()
    for fmt in ("%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(cleaned, fmt)
            return parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"dataset row {row_number}: {field_name} has an unsupported date format"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _eligible_turn(question, answer, turns, block_size):
    """Choose the shortest gold evidence turn containing a visible answer span."""
    if not isinstance(question, str) or not isinstance(answer, str) or not answer:
        return None, "invalid_question_or_answer"
    question_suffix_bytes = len(f"\nQ:{question}\nA:".encode("utf-8"))
    memory_budget = block_size - 2 - question_suffix_bytes
    if memory_budget < 1:
        return None, "question_exceeds_context"
    candidates = []
    saw_evidence = False
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("has_answer") is not True:
            continue
        saw_evidence = True
        content = turn.get("content")
        if not isinstance(content, str) or not content:
            continue
        # ByteTokenizer uses one token per UTF-8 byte. Match the evaluator's
        # head truncation so eligibility is independent of hidden gold offsets.
        fitted = content.encode("utf-8")[:memory_budget].decode("utf-8", errors="ignore")
        if answer in fitted:
            candidates.append(fitted)
    if candidates:
        # Shortest eligible evidence turn reduces unrelated text in the prompt.
        return min(candidates, key=len), None
    if not saw_evidence:
        return None, "no_labeled_evidence_turn"
    return None, "answer_not_literal_in_retained_evidence"


def build_cases(dataset, block_size=128):
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not isinstance(dataset, list):
        raise ValueError("LongMemEval dataset must be a JSON array")
    rows = []
    skipped = Counter()
    by_type = Counter()
    seen_question_ids = set()
    for row_number, item in enumerate(dataset, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"dataset row {row_number}: expected an object")
        raw_qid = item.get("question_id")
        if (
            isinstance(raw_qid, bool)
            or not isinstance(raw_qid, (str, int))
            or not str(raw_qid).strip()
        ):
            raise ValueError(f"dataset row {row_number}: question_id must be a non-empty string or integer")
        qid = str(raw_qid).strip()
        if qid in seen_question_ids:
            raise ValueError(f"dataset row {row_number}: duplicate question_id {qid!r}")
        seen_question_ids.add(qid)
        qtype = item.get("question_type", "unknown")
        if not isinstance(qtype, str) or not qtype.strip() or qtype != qtype.strip():
            raise ValueError(f"dataset row {row_number}: question_type must be trimmed, non-empty text")
        if qid.endswith("_abs"):
            skipped["abstention"] += 1
            continue
        answer = item.get("answer")
        question = item.get("question")
        sessions = item.get("haystack_sessions")
        session_ids = item.get("haystack_session_ids")
        dates = item.get("haystack_dates")
        question_date = item.get("question_date")
        answer_session_ids = item.get("answer_session_ids")
        if not isinstance(sessions, list):
            raise ValueError(f"dataset row {row_number}: haystack_sessions must be a list")
        if not isinstance(session_ids, list) or len(session_ids) != len(sessions):
            raise ValueError(
                f"dataset row {row_number}: haystack_session_ids must align one-to-one with haystack_sessions"
            )
        normalized_session_ids = [
            str(session_id).strip()
            for session_id in session_ids
            if not isinstance(session_id, bool) and isinstance(session_id, (str, int))
        ]
        if (
            len(normalized_session_ids) != len(session_ids)
            or any(not session_id for session_id in normalized_session_ids)
            or len(set(normalized_session_ids)) != len(normalized_session_ids)
        ):
            raise ValueError(f"dataset row {row_number}: session IDs must be non-empty and unique")
        if not isinstance(question_date, str) or not question_date.strip():
            raise ValueError(f"dataset row {row_number}: question_date must be a non-empty string")
        question_datetime = _parse_dataset_datetime(question_date, "question_date", row_number)
        if not isinstance(dates, list) or len(dates) != len(sessions):
            raise ValueError(
                f"dataset row {row_number}: haystack_dates must align one-to-one with haystack_sessions"
            )
        if any(not isinstance(date, str) or not date.strip() for date in dates):
            raise ValueError(
                f"dataset row {row_number}: every haystack_dates entry must be a non-empty string"
            )
        parsed_dates = [
            _parse_dataset_datetime(date, f"haystack_dates[{index}]", row_number)
            for index, date in enumerate(dates)
        ]
        if any(date > question_datetime for date in parsed_dates):
            raise ValueError(
                f"dataset row {row_number}: haystack session dates cannot be after question_date"
            )
        if not isinstance(answer_session_ids, list):
            raise ValueError(f"dataset row {row_number}: answer_session_ids must be a list")
        normalized_answer_ids = [
            str(session_id).strip()
            for session_id in answer_session_ids
            if not isinstance(session_id, bool) and isinstance(session_id, (str, int))
        ]
        if (
            len(normalized_answer_ids) != len(answer_session_ids)
            or any(not session_id for session_id in normalized_answer_ids)
            or len(set(normalized_answer_ids)) != len(normalized_answer_ids)
        ):
            raise ValueError(
                f"dataset row {row_number}: answer_session_ids must be non-empty and unique"
            )
        if not set(normalized_answer_ids).issubset(set(normalized_session_ids)):
            raise ValueError(
                f"dataset row {row_number}: answer_session_ids must refer to haystack sessions"
            )
        all_turns = []
        labeled_evidence_session_ids = set()
        for session_index, session in enumerate(sessions, start=1):
            if not isinstance(session, list):
                raise ValueError(
                    f"dataset row {row_number}: haystack session {session_index} must be a list"
                )
            for turn_index, turn in enumerate(session, start=1):
                if not isinstance(turn, dict):
                    raise ValueError(
                        f"dataset row {row_number}: session {session_index} turn {turn_index} must be an object"
                    )
                if "has_answer" in turn and not isinstance(turn["has_answer"], bool):
                    raise ValueError(
                        f"dataset row {row_number}: has_answer must be a boolean when present"
                    )
                if turn.get("has_answer") is True:
                    content = turn.get("content")
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError(
                            f"dataset row {row_number}: labeled evidence turns must have non-empty string content"
                        )
                    labeled_evidence_session_ids.add(normalized_session_ids[session_index - 1])
                all_turns.append(turn)
        if labeled_evidence_session_ids != set(normalized_answer_ids):
            raise ValueError(
                f"dataset row {row_number}: has_answer turn labels must match answer_session_ids"
            )
        evidence, reason = _eligible_turn(question, answer, all_turns, block_size)
        if reason:
            skipped[reason] += 1
            continue
        rows.append({
            "id": qid,
            "fact_cluster_id": qid,
            "question": question,
            "question_date": question_date.strip(),
            "memories": [evidence],
            "expected_answer": answer,
            "question_type": qtype,
        })
        by_type[qtype] += 1
    summary = {
        "protocol": "oracle-evidence span localization; use only turns labeled has_answer=true; exact reference answer must occur in the context-truncated turn; no retrieval is evaluated",
        "block_size_bytes": block_size,
        "total_questions": len(dataset),
        "eligible_questions": len(rows),
        "skipped_questions": sum(skipped.values()),
        "skipped_by_reason": dict(sorted(skipped.items())),
        "eligible_by_question_type": dict(sorted(by_type.items())),
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace existing output artifacts")
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {"input": args.input}, {"output": args.output, "summary": args.summary},
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    if args.block_size < 8:
        parser.error("block-size must be at least 8")
    dataset = json.loads(read_private_bytes(args.input, "LongMemEval input").decode("utf-8"))
    if not isinstance(dataset, list):
        parser.error("input dataset must be a JSON array")
    rows, summary = build_cases(dataset, args.block_size)
    if not rows:
        raise SystemExit("No extractive LongMemEval cases fit the configured context")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    write_private_text(args.output, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), overwrite=args.overwrite)
    write_private_json(args.summary, summary, overwrite=args.overwrite)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
