"""Build and score turn-level evidence retrieval on official LongMemEval-S.

Only turns explicitly labeled has_answer=true are relevant. This evaluates
retrieval of annotated evidence turns, not answer generation or semantic
answer correctness. Abstention questions and coverage failures are reported.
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
    return [term for term in re.findall(r"[a-z0-9]+", str(text).lower()) if len(term) > 1]


def _parse_dataset_datetime(value, field_name, row_number):
    """Parse documented LongMemEval timestamp forms to comparable UTC instants."""
    cleaned = re.sub(r"\s*\([A-Za-z]{3}\)\s*", " ", value).strip()
    for fmt in (
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d",
        "%Y-%m-%d",
    ):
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


def build_turn_cases(dataset):
    if not isinstance(dataset, list):
        raise ValueError("LongMemEval dataset must be a JSON array")
    cases, skipped = [], Counter()
    abstentions = 0
    seen_question_ids = set()
    duplicate_session_id_occurrences = 0
    questions_with_duplicate_session_ids = 0
    session_level_annotation_mismatch_questions = 0
    answer_session_ids_without_turn_labels = 0
    turn_label_sessions_missing_from_answer_session_ids = 0
    questions_with_future_session_dates = 0
    future_dated_session_occurrences = 0
    future_dated_labeled_evidence_turns = 0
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
        if qid.endswith("_abs"):
            abstentions += 1
            continue
        if not isinstance(question, str) or not question.strip():
            skipped["invalid_question"] += 1
            continue
        question_date = item.get("question_date")
        if not isinstance(question_date, str) or not question_date.strip():
            raise ValueError(f"dataset row {row_number}: question_date must be a non-empty string")
        question_datetime = _parse_dataset_datetime(
            question_date, "question_date", row_number
        )
        sessions = item.get("haystack_sessions")
        session_ids = item.get("haystack_session_ids")
        answer_session_ids = item.get("answer_session_ids")
        if not isinstance(sessions, list) or not isinstance(session_ids, list) or len(sessions) != len(session_ids):
            skipped["invalid_session_alignment"] += 1
            continue
        normalized_session_ids = [
            str(session_id).strip()
            for session_id in session_ids
            if not isinstance(session_id, bool) and isinstance(session_id, (str, int))
        ]
        if (
            len(normalized_session_ids) != len(session_ids)
            or any(not session_id for session_id in normalized_session_ids)
        ):
            raise ValueError(f"dataset row {row_number}: session IDs must be non-empty strings or integers")
        duplicate_count = len(normalized_session_ids) - len(set(normalized_session_ids))
        if duplicate_count:
            duplicate_session_id_occurrences += duplicate_count
            questions_with_duplicate_session_ids += 1
        dates = item.get("haystack_dates")
        if dates is None:
            dates = []
        if not isinstance(dates, list):
            raise ValueError(f"dataset row {row_number}: haystack_dates must be a list")
        if len(dates) != len(sessions):
            raise ValueError(
                f"dataset row {row_number}: haystack_dates must align one-to-one with haystack_sessions"
            )
        if any(not isinstance(date, str) or not date.strip() for date in dates):
            raise ValueError(
                f"dataset row {row_number}: every haystack_dates entry must be a non-empty string"
            )
        parsed_session_dates = [
            _parse_dataset_datetime(date, f"haystack_dates[{index}]", row_number)
            for index, date in enumerate(dates)
        ]
        future_session_indices = {
            index for index, date in enumerate(parsed_session_dates)
            if date > question_datetime
        }
        if future_session_indices:
            questions_with_future_session_dates += 1
            future_dated_session_occurrences += len(future_session_indices)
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
        turns = []
        labeled_evidence_session_ids = set()
        for session_index, (session_id, session) in enumerate(zip(normalized_session_ids, sessions)):
            if not isinstance(session, list):
                raise ValueError(
                    f"dataset row {row_number}: haystack session {session_index + 1} must be a list"
                )
            for turn_index, turn in enumerate(session):
                if not isinstance(turn, dict):
                    raise ValueError(
                        f"dataset row {row_number}: session {session_index + 1} "
                        f"turn {turn_index + 1} must be an object"
                    )
                if "has_answer" in turn and not isinstance(turn["has_answer"], bool):
                    raise ValueError(
                        f"dataset row {row_number}: has_answer must be a boolean when present"
                    )
                if turn.get("has_answer") is True:
                    labeled_evidence_session_ids.add(session_id)
                    if session_index in future_session_indices:
                        future_dated_labeled_evidence_turns += 1
                content = turn.get("content")
                if turn.get("has_answer") is True and (
                    not isinstance(content, str) or not content.strip()
                ):
                    raise ValueError(
                        f"dataset row {row_number}: labeled evidence turns must have non-empty string content"
                    )
                if not isinstance(content, str):
                    raise ValueError(
                        f"dataset row {row_number}: session {session_index + 1} "
                        f"turn {turn_index + 1} content must be text"
                    )
                if not content.strip():
                    continue
                if "role" in turn and (
                    not isinstance(turn["role"], str) or not turn["role"].strip()
                    or turn["role"] != turn["role"].strip()
                ):
                    raise ValueError(
                        f"dataset row {row_number}: session {session_index + 1} "
                        f"turn {turn_index + 1} role must be trimmed, non-empty text"
                    )
                turns.append({
                    "turn_id": f"{session_index}:{turn_index}",
                    "session_id": session_id,
                    "session_index": session_index,
                    "turn_index": turn_index,
                    "role": str(turn.get("role", "unknown")),
                    "date": dates[session_index],
                    "text": content.strip(),
                    "relevant": turn.get("has_answer") is True,
                })
        answer_session_id_set = set(normalized_answer_ids)
        if labeled_evidence_session_ids != answer_session_id_set:
            # The official turn-level protocol defines relevance using
            # has_answer. Keep those labels authoritative, but disclose
            # inconsistencies in the redundant session-level annotation.
            session_level_annotation_mismatch_questions += 1
            answer_session_ids_without_turn_labels += len(
                answer_session_id_set - labeled_evidence_session_ids
            )
            turn_label_sessions_missing_from_answer_session_ids += len(
                labeled_evidence_session_ids - answer_session_id_set
            )
        gold_count = sum(turn["relevant"] for turn in turns)
        if not turns:
            skipped["no_nonempty_turns"] += 1
            continue
        if not gold_count:
            skipped["no_labeled_evidence_turn"] += 1
            continue
        cases.append({
            "id": qid,
            "question": question,
            "question_date": question_date.strip(),
            "question_type": question_type,
            "gold_turn_count": gold_count,
            "turns": turns,
        })
    summary = {
        "protocol": "rank individual nonempty conversation turns; relevant iff official turn label has_answer=true; no generation or semantic judging",
        "turn_level_has_answer_is_primary": True,
        "session_level_annotations_are_diagnostic_only": True,
        "future_dated_sessions_retained": True,
        "duplicate_session_ids_preserved_by_occurrence_index": True,
        "total_questions": len(dataset),
        "answerable_questions": len(dataset) - abstentions,
        "abstention_questions": abstentions,
        "eligible_questions": len(cases),
        "skipped_questions": sum(skipped.values()),
        "skipped_by_reason": dict(sorted(skipped.items())),
        "turns_total": sum(len(case["turns"]) for case in cases),
        "gold_evidence_turns": sum(case["gold_turn_count"] for case in cases),
        "questions_with_duplicate_session_ids": questions_with_duplicate_session_ids,
        "duplicate_session_id_occurrences": duplicate_session_id_occurrences,
        "session_level_annotation_mismatch_questions": session_level_annotation_mismatch_questions,
        "answer_session_ids_without_turn_labels": answer_session_ids_without_turn_labels,
        "turn_label_sessions_missing_from_answer_session_ids": turn_label_sessions_missing_from_answer_session_ids,
        "questions_with_future_session_dates": questions_with_future_session_dates,
        "future_dated_session_occurrences": future_dated_session_occurrences,
        "future_dated_labeled_evidence_turns": future_dated_labeled_evidence_turns,
        "temporal_anomaly_note": "All supplied haystack sessions remain retrieval candidates; sessions dated after question_date are counted, not silently filtered. Future-dated gold turns are included in the reported count.",
        "session_level_annotation_note": "Session-level answer_session_ids are cross-checked but do not override or invalidate the primary turn-level has_answer labels; inconsistencies are reported here.",
        "session_identity_note": "Turn identity uses session_index and turn_index; repeated source session IDs are preserved as distinct occurrences because the cleaned LongMemEval-S corpus contains distractor duplicates.",
        "coverage_of_answerable_questions": len(cases) / (len(dataset) - abstentions) if len(dataset) > abstentions else 0.0,
    }
    return cases, summary


def rank_jaccard(question, turns):
    query = set(terms(question))
    ranked = []
    for turn in turns:
        doc = set(terms(turn["text"]))
        score = len(query & doc) / max(1, len(query | doc))
        ranked.append((score, turn["turn_id"], bool(turn["relevant"])))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return ranked


# Fixed exploratory list; keep separate from the primary BM25 tokenizer.
BM25_ABLATION_STOPWORDS = frozenset("""
what was the i my a an is did do of in on to for me you and or it that
one how many which who when where from with about ago have has had
mentioned tell can
""".split())

# Conservative, predeclared generic-word ablation. Temporal, relational,
# interrogative, possessive, and action terms from the broader list are kept.
BM25_SELECTIVE_STOPWORDS = frozenset({"a", "an", "the", "and", "or"})


def rank_bm25(question, turns, k1=1.5, b=0.75, stopwords=frozenset()):
    query_terms = set(terms(question)) - stopwords
    tokenized = [ [term for term in terms(turn["text"]) if term not in stopwords]
                  for turn in turns]
    count = len(tokenized)
    average_length = sum(map(len, tokenized)) / count if count else 0.0
    document_frequency = Counter(term for tokens in tokenized for term in set(tokens))
    ranked = []
    for turn, tokens in zip(turns, tokenized):
        frequencies = Counter(tokens)
        score = 0.0
        for term in query_terms:
            tf = frequencies[term]
            if not tf:
                continue
            df = document_frequency[term]
            inverse_document_frequency = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
            denominator = tf + k1 * (1.0 - b + b * len(tokens) / max(average_length, 1e-12))
            score += inverse_document_frequency * tf * (k1 + 1.0) / denominator
        ranked.append((score, turn["turn_id"], bool(turn["relevant"])))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return ranked


def rank_rrf(question, turns, k=60):
    """Fuse BM25 and Jaccard rankings with reciprocal rank fusion."""
    if k < 1:
        raise ValueError("RRF k must be at least 1")
    bm25 = rank_bm25(question, turns)
    jaccard = rank_jaccard(question, turns)
    scores = {}
    relevance = {}
    for ranking in (bm25, jaccard):
        for rank, (_, turn_id, relevant) in enumerate(ranking, start=1):
            scores[turn_id] = scores.get(turn_id, 0.0) + 1.0 / (k + rank)
            if turn_id in relevance and relevance[turn_id] != bool(relevant):
                raise ValueError(f"Inconsistent relevance label for turn {turn_id}")
            relevance[turn_id] = bool(relevant)
    ranked = [(score, turn_id, relevance[turn_id])
              for turn_id, score in scores.items()]
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return ranked


def evaluate_turn_retrieval(cases, ranker, ks=(1, 3, 5, 10)):
    per_question = []
    by_type = {}
    for case in cases:
        ranked = ranker(case["question"], case["turns"])
        gold_count = case["gold_turn_count"]
        first = next((index + 1 for index, row in enumerate(ranked) if row[2]), None)
        row = {
            "question_id": case["id"],
            "question_type": case["question_type"],
            "gold_turn_count": gold_count,
            "first_relevant_rank": first,
            "mrr": 1.0 / first if first else 0.0,
            "top_results": [
                {"turn_id": turn_id, "relevant": relevant, "score": score}
                for score, turn_id, relevant in ranked[:max(ks)]
            ],
        }
        for k in ks:
            hits = sum(bool(entry[2]) for entry in ranked[:k])
            row[f"precision_at_{k}"] = hits / k
            row[f"recall_at_{k}"] = hits / gold_count
            row[f"hit_at_{k}"] = float(hits > 0)
        per_question.append(row)
        by_type.setdefault(case["question_type"], []).append(row)
    count = len(per_question)
    metrics = {
        "questions": count,
        "mrr": sum(row["mrr"] for row in per_question) / count if count else 0.0,
        "by_question_type": {},
    }
    for k in ks:
        for metric in ("precision", "recall", "hit"):
            key = f"{metric}_at_{k}"
            metrics[key] = sum(row[key] for row in per_question) / count if count else 0.0
    for qtype, rows in sorted(by_type.items()):
        bucket = {"questions": len(rows), "mrr": sum(row["mrr"] for row in rows) / len(rows)}
        for k in ks:
            for metric in ("precision", "recall", "hit"):
                key = f"{metric}_at_{k}"
                bucket[key] = sum(row[key] for row in rows) / len(rows)
        metrics["by_question_type"][qtype] = bucket
    return {"metrics": metrics, "per_question": per_question}



def build_failure_analysis(cases, bm25_result, example_limit=25):
    """Summarize where BM25 misses annotated evidence and show compact examples."""
    case_by_id = {case["id"]: case for case in cases}
    rows = bm25_result["per_question"]
    buckets = {"rank_1": 0, "rank_2_to_5": 0, "rank_6_to_10": 0,
               "rank_11_plus": 0, "not_retrieved": 0}
    for row in rows:
        rank = row["first_relevant_rank"]
        if rank is None:
            buckets["not_retrieved"] += 1
        elif rank == 1:
            buckets["rank_1"] += 1
        elif rank <= 5:
            buckets["rank_2_to_5"] += 1
        elif rank <= 10:
            buckets["rank_6_to_10"] += 1
        else:
            buckets["rank_11_plus"] += 1

    def compact(turn):
        return {
            "turn_id": turn["turn_id"],
            "session_id": turn["session_id"],
            "date": turn["date"],
            "role": turn["role"],
            "text": turn["text"][:240],
        }

    worst = sorted(
        rows,
        key=lambda row: (
            row["first_relevant_rank"] is not None,
            -(row["first_relevant_rank"] or 10**9),
            row["question_id"],
        ),
    )[:example_limit]
    examples = []
    for row in worst:
        case = case_by_id[row["question_id"]]
        turns = {turn["turn_id"]: turn for turn in case["turns"]}
        examples.append({
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "question": case["question"],
            "gold_turn_count": row["gold_turn_count"],
            "first_relevant_rank": row["first_relevant_rank"],
            "top_ranked_turns": [
                {**candidate, "text": turns[candidate["turn_id"]]["text"][:240],
                 "session_id": turns[candidate["turn_id"]]["session_id"],
                 "date": turns[candidate["turn_id"]]["date"],
                 "role": turns[candidate["turn_id"]]["role"]}
                for candidate in row["top_results"][:5]
            ],
            "gold_turns": [
                compact(turn) for turn in case["turns"] if turn["relevant"]
            ][:5],
        })
    return {
        "rank_of_first_gold_turn": buckets,
        "worst_examples": examples,
        "note": "Examples are ranked by the position of the first annotated relevant turn; snippets are truncated to 240 characters.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-cases", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--k", type=int, default=10)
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
    if args.k < 1:
        parser.error("k must be at least 1")
    dataset = json.loads(read_private_bytes(args.input, "LongMemEval input").decode("utf-8"))
    if not isinstance(dataset, list):
        parser.error("input dataset must be a JSON array")
    cases, build_summary = build_turn_cases(dataset)
    if not cases:
        raise SystemExit("No LongMemEval turn-level evidence cases could be built")
    ks = tuple(sorted(set((1, 3, 5, args.k))))
    jaccard = evaluate_turn_retrieval(cases, rank_jaccard, ks)
    bm25 = evaluate_turn_retrieval(cases, rank_bm25, ks)
    rrf = evaluate_turn_retrieval(cases, rank_rrf, ks)
    # Exploratory, fixed-list stopword ablation. This is not the primary model
    # and the list was selected after inspecting this benchmark's failure cases.
    bm25_stopword_ablation = evaluate_turn_retrieval(
        cases,
        lambda question, turns: rank_bm25(
            question, turns, stopwords=BM25_ABLATION_STOPWORDS
        ),
        ks,
    )
    # Narrow selective ablation: remove only articles/conjunctions and "of".
    bm25_selective_stopword_ablation = evaluate_turn_retrieval(
        cases,
        lambda question, turns: rank_bm25(
            question, turns, stopwords=BM25_SELECTIVE_STOPWORDS
        ),
        ks,
    )
    # Controlled BM25 sensitivity sweep. Keep the default run as the primary
    # baseline; these variants change one parameter at a time.
    bm25_parameter_sweep = {}
    sweep_configs = {
        "default": (1.5, 0.75),
        "lower_length_norm": (1.5, 0.25),
        "no_length_norm": (1.5, 0.0),
        "higher_length_norm": (1.5, 1.0),
        "lower_tf_saturation": (0.8, 0.75),
        "higher_tf_saturation": (2.5, 0.75),
    }
    for name, (k1, b) in sweep_configs.items():
        result = bm25 if name == "default" else evaluate_turn_retrieval(
            cases,
            lambda question, turns, k1=k1, b=b: rank_bm25(question, turns, k1=k1, b=b),
            ks,
        )
        bm25_parameter_sweep[name] = {
            "k1": k1,
            "b": b,
            "metrics": result["metrics"],
            "first_relevant_rank_by_question": {
                row["question_id"]: row["first_relevant_rank"]
                for row in result["per_question"]
            },
        }
    Path(args.output_cases).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_summary).parent.mkdir(parents=True, exist_ok=True)
    write_private_text(args.output_cases, "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases), overwrite=args.overwrite)
    summary = {
        "build": build_summary,
        "retrieval_jaccard": jaccard,
        "retrieval_bm25": bm25,
        "retrieval_rrf_bm25_jaccard": rrf,
        "rrf_protocol": {"fusion": "reciprocal rank fusion of BM25 and token-set Jaccard", "k": 60},
        "retrieval_bm25_stopword_ablation": bm25_stopword_ablation,
        "retrieval_bm25_selective_stopword_ablation": bm25_selective_stopword_ablation,
        "selective_stopword_policy": {
            "removed_terms": sorted(BM25_SELECTIVE_STOPWORDS),
            "preserved_cue_families": "temporal, relational, interrogative, possessive, and action terms",
            "status": "exploratory; defined before rerunning previously inspected benchmarks; not held-out validation",
        },
        "bm25_parameter_sweep": bm25_parameter_sweep,
        "bm25_failure_analysis": build_failure_analysis(cases, bm25),
        "warning": "Turn-level evidence retrieval only. Labels are benchmark has_answer flags; this is not answer generation or semantic correctness. Metrics are averaged over eligible answerable questions.",
    }
    write_private_json(args.output_summary, summary, overwrite=args.overwrite)
    print(json.dumps({"build": build_summary, "retrieval_jaccard": jaccard["metrics"],
                      "retrieval_bm25": bm25["metrics"],
                      "retrieval_rrf_bm25_jaccard": rrf["metrics"],
                      "retrieval_bm25_stopword_ablation": bm25_stopword_ablation["metrics"],
                      "retrieval_bm25_selective_stopword_ablation": bm25_selective_stopword_ablation["metrics"]}, sort_keys=True))


if __name__ == "__main__":
    main()
