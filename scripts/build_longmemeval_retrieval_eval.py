"""Build and score a transparent lexical session-retrieval benchmark on LongMemEval-S.

This evaluates retrieval only: it ranks complete conversation sessions for each
question and checks whether any benchmark-labeled evidence session is retrieved.
It does not evaluate answer generation or semantic equivalence.
"""
import argparse
import json
import sys
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import read_private_bytes, validate_distinct_output_paths, write_private_json, write_private_text


def terms(text):
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if len(t) > 1]


def _session_text(session):
    if not isinstance(session, list):
        return ""
    parts = []
    for turn in session:
        if isinstance(turn, dict):
            role = turn.get("role", "")
            content = turn.get("content", "")
            if isinstance(content, str) and content.strip():
                parts.append(f"{role}: {content}")
    return "\n".join(parts)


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


def build_retrieval_cases(dataset):
    if not isinstance(dataset, list):
        raise ValueError("LongMemEval dataset must be a JSON array")
    cases, skipped = [], Counter()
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
        question_type = item.get("question_type", "unknown")
        if not isinstance(question_type, str) or not question_type.strip() or question_type != question_type.strip():
            raise ValueError(f"dataset row {row_number}: question_type must be trimmed, non-empty text")
        if qid in seen_question_ids:
            raise ValueError(f"dataset row {row_number}: duplicate question_id {qid!r}")
        seen_question_ids.add(qid)
        question = item.get("question")
        sessions = item.get("haystack_sessions")
        session_ids = item.get("haystack_session_ids")
        question_date = item.get("question_date")
        dates = item.get("haystack_dates")
        evidence = item.get("answer_session_ids")
        if not isinstance(question, str) or not question.strip():
            skipped["invalid_question"] += 1
            continue
        if not isinstance(sessions, list) or not isinstance(session_ids, list) or len(sessions) != len(session_ids):
            skipped["invalid_session_alignment"] += 1
            continue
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
        normalized_session_ids = [
            str(sid).strip()
            for sid in session_ids
            if not isinstance(sid, bool) and isinstance(sid, (str, int))
        ]
        if (
            len(normalized_session_ids) != len(session_ids)
            or any(not sid for sid in normalized_session_ids)
            or len(set(normalized_session_ids)) != len(normalized_session_ids)
        ):
            raise ValueError(f"dataset row {row_number}: session IDs must be non-empty and unique")
        if not isinstance(evidence, list) or not evidence:
            skipped["missing_evidence_ids"] += 1
            continue
        normalized_evidence_ids = [
            str(sid).strip()
            for sid in evidence
            if not isinstance(sid, bool) and isinstance(sid, (str, int))
        ]
        if (
            len(normalized_evidence_ids) != len(evidence)
            or any(not sid for sid in normalized_evidence_ids)
            or len(set(normalized_evidence_ids)) != len(normalized_evidence_ids)
        ):
            skipped["invalid_evidence_ids"] += 1
            continue
        evidence_ids = set(normalized_evidence_ids)
        docs = []
        labeled_evidence_session_ids = set()
        for session_index, (normalized_sid, session, session_date) in enumerate(
            zip(normalized_session_ids, sessions, dates), start=1
        ):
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
                content = turn.get("content")
                if turn.get("has_answer") is True:
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError(
                            f"dataset row {row_number}: labeled evidence turns must have non-empty string content"
                        )
                    labeled_evidence_session_ids.add(normalized_sid)
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"dataset row {row_number}: session {session_index} turn {turn_index} content must be non-empty text"
                    )
                if "role" in turn and (
                    not isinstance(turn["role"], str) or not turn["role"].strip()
                    or turn["role"] != turn["role"].strip()
                ):
                    raise ValueError(
                        f"dataset row {row_number}: session {session_index} turn {turn_index} role must be trimmed, non-empty text"
                    )
            text = _session_text(session)
            if text:
                docs.append({"session_id": normalized_sid, "date": session_date, "text": text, "relevant": normalized_sid in evidence_ids})
        if not docs:
            skipped["no_nonempty_sessions"] += 1
            continue
        available_ids = {doc["session_id"] for doc in docs}
        if not evidence_ids.issubset(available_ids):
            skipped["evidence_not_in_haystack"] += 1
            continue
        if labeled_evidence_session_ids != evidence_ids:
            raise ValueError(
                f"dataset row {row_number}: has_answer turn labels must match answer_session_ids"
            )
        cases.append({"id": qid, "question": question, "question_date": question_date.strip(),
                      "evidence_session_ids": sorted(evidence_ids), "sessions": docs,
                      "question_type": question_type})
    return cases, {"total_questions": len(dataset), "eligible_questions": len(cases),
                   "skipped_questions": sum(skipped.values()), "skipped_by_reason": dict(sorted(skipped.items())),
                   "protocol": "rank full conversation sessions with transparent lexical Jaccard; relevant if session ID is in benchmark evidence list"}


def rank_sessions(question, sessions):
    q = set(terms(question))
    ranked = []
    for doc in sessions:
        d = set(terms(doc["text"]))
        score = len(q & d) / max(1, len(q | d))
        ranked.append((score, doc["session_id"], bool(doc["relevant"])))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return ranked



def rank_sessions_bm25(question, sessions, k1=1.5, b=0.75):
    """Rank sessions with BM25 (Okapi); IDF is computed over this question's haystack."""
    query_terms = terms(question)
    tokenized = [terms(doc["text"]) for doc in sessions]
    doc_freq = Counter(term for doc_terms in tokenized for term in set(doc_terms))
    count = len(tokenized)
    avg_len = sum(map(len, tokenized)) / count if count else 0.0
    ranked = []
    for doc, doc_terms in zip(sessions, tokenized):
        frequencies = Counter(doc_terms)
        score = 0.0
        for term in set(query_terms):
            tf = frequencies[term]
            if not tf:
                continue
            idf = math.log(1 + (count - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            norm = tf + k1 * (1 - b + b * len(doc_terms) / max(avg_len, 1e-12))
            score += idf * tf * (k1 + 1) / norm
        ranked.append((score, doc["session_id"], bool(doc["relevant"])))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return ranked

def evaluate(cases, ks=(1, 3, 5, 10), ranker=rank_sessions):
    ranks, per_type = [], {}
    for case in cases:
        ranked = ranker(case["question"], case["sessions"])
        first = next((i + 1 for i, row in enumerate(ranked) if row[2]), None)
        ranks.append(first)
        bucket = per_type.setdefault(case["question_type"], [])
        bucket.append(first)
    count = len(ranks)
    metrics = {"questions": count, "evidence_availability_in_haystack": sum(x is not None for x in ranks) / count if count else 0.0,
               "mrr": sum(1 / x for x in ranks if x is not None) / count if count else 0.0,
               "median_first_relevant_rank": sorted(x for x in ranks if x is not None)[(sum(x is not None for x in ranks)-1)//2] if any(x is not None for x in ranks) else None}
    for k in ks:
        metrics[f"hit_rate_at_{k}"] = sum(x is not None and x <= k for x in ranks) / count if count else 0.0
    metrics["by_question_type"] = {
        key: {"questions": len(values), "hit_rate_at_5": sum(x is not None and x <= 5 for x in values) / len(values),
              "mrr": sum(1 / x for x in values if x is not None) / len(values)}
        for key, values in sorted(per_type.items())
    }
    return metrics


def _reject_path_aliases(parser, named_paths):
    """Reject input/output paths that resolve to the same file."""
    resolved = []
    for label, value in named_paths:
        original = Path(value).expanduser()
        path = original.resolve()
        for previous_label, previous_original, previous_path in resolved:
            same_path = path == previous_path
            same_file = (
                original.exists()
                and previous_original.exists()
                and original.samefile(previous_original)
            )
            if same_path or same_file:
                parser.error(
                    f"--{label} must refer to a different file than --{previous_label}"
                )
        resolved.append((label, original, path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-cases", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace existing output artifacts")
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {"input": args.input},
            {"output-cases": args.output_cases, "output-summary": args.output_summary},
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    data = json.loads(read_private_bytes(args.input, "LongMemEval input").decode("utf-8"))
    if not isinstance(data, list):
        parser.error("input dataset must be a JSON array")
    cases, build_summary = build_retrieval_cases(data)
    if not cases:
        raise SystemExit("No LongMemEval retrieval cases could be built")
    results = evaluate(cases)
    Path(args.output_cases).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_summary).parent.mkdir(parents=True, exist_ok=True)
    write_private_text(args.output_cases, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cases), overwrite=args.overwrite)
    summary = {"build": build_summary, "retrieval_jaccard": results, "retrieval_bm25": evaluate(cases, ranker=rank_sessions_bm25),
               "warning": "Jaccard and BM25 are lexical baselines, not semantic retrievers. Ties are deterministically ordered by session ID; BM25 IDF is computed per question haystack."}
    write_private_json(args.output_summary, summary, overwrite=args.overwrite)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
