"""Evaluate frozen BM25 stopword ablation on the independent LoCoMo benchmark.

This retrieval-only evaluation uses the official QA evidence dialog IDs as
relevance labels. It does not evaluate answer generation or QA accuracy.
Dataset files are downloaded by CI and are never committed or uploaded.
"""
import argparse
import json
import math
import sys
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import read_private_bytes, validate_distinct_output_paths, write_private_json

try:
    from scripts.build_longmemeval_turn_retrieval_eval import (
        BM25_ABLATION_STOPWORDS,
        BM25_SELECTIVE_STOPWORDS,
        evaluate_turn_retrieval,
        rank_bm25,
        rank_jaccard,
        rank_rrf,
    )
except ModuleNotFoundError:
    # Direct script execution places scripts/ (not the repository root) on sys.path.
    from build_longmemeval_turn_retrieval_eval import (
        BM25_ABLATION_STOPWORDS,
        BM25_SELECTIVE_STOPWORDS,
        evaluate_turn_retrieval,
        rank_bm25,
        rank_jaccard,
        rank_rrf,
    )


CATEGORY_NAMES = {
    1: "single-hop",
    2: "temporal",
    3: "multi-hop",
    4: "open-domain",
    5: "adversarial",
}


def _session_number(key):
    match = re.fullmatch(r"session_(\d+)", str(key))
    return int(match.group(1)) if match else None


def build_locomo_cases(dataset):
    """Normalize LoCoMo conversation/session and QA evidence annotations."""
    cases = []
    counts = Counter()
    if not isinstance(dataset, list):
        raise ValueError("LoCoMo input must be a JSON array")
    seen_sample_ids = set()

    for row_number, sample in enumerate(dataset, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"LoCoMo row {row_number}: expected an object")
        raw_sample_id = sample.get("sample_id")
        if (
            isinstance(raw_sample_id, bool)
            or not isinstance(raw_sample_id, (str, int))
            or not str(raw_sample_id).strip()
        ):
            raise ValueError(f"LoCoMo row {row_number}: sample_id must be a non-empty string or integer")
        sample_id = str(raw_sample_id).strip()
        if sample_id in seen_sample_ids:
            raise ValueError(f"LoCoMo row {row_number}: duplicate sample_id {sample_id!r}")
        seen_sample_ids.add(sample_id)
        qa_rows = sample.get("qa", [])
        if not isinstance(qa_rows, list):
            raise ValueError(f"LoCoMo row {row_number}: qa must be a list")
        conversation = sample.get("conversation")
        if not isinstance(conversation, dict):
            counts["invalid_conversation"] += len(qa_rows)
            continue

        session_entries = []
        seen_session_numbers = set()
        for key, value in conversation.items():
            number = _session_number(key)
            if number is None:
                continue
            if number < 1 or number in seen_session_numbers:
                raise ValueError(
                    f"LoCoMo sample {sample_id!r}: invalid or duplicate session number {number}"
                )
            seen_session_numbers.add(number)
            if not isinstance(value, list):
                raise ValueError(
                    f"LoCoMo sample {sample_id!r}: {key} must be a list of turns"
                )
            session_entries.append((number, key, value))
        sessions = sorted(session_entries, key=lambda item: item[0])
        turns = []
        seen_turn_ids = set()
        for number, key, session_turns in sessions:
            raw_date = conversation.get(f"{key}_date_time")
            if not isinstance(raw_date, str) or not raw_date.strip():
                raise ValueError(
                    f"LoCoMo sample {sample_id!r}: {key}_date_time must be a non-empty string"
                )
            date = raw_date.strip()
            for turn_index, turn in enumerate(session_turns):
                if not isinstance(turn, dict):
                    raise ValueError(
                        f"LoCoMo sample {sample_id!r}: {key} turn {turn_index + 1} must be an object"
                    )
                text = turn.get("text")
                dia_id = turn.get("dia_id")
                speaker = turn.get("speaker")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"LoCoMo sample {sample_id!r}: {key} turn {turn_index + 1} text must be a non-empty string"
                    )
                if (
                    isinstance(dia_id, bool)
                    or not isinstance(dia_id, (str, int))
                    or not str(dia_id).strip()
                ):
                    raise ValueError(
                        f"LoCoMo sample {sample_id!r}: {key} turn {turn_index + 1} dia_id must be a non-empty string or integer"
                    )
                if not isinstance(speaker, str) or not speaker.strip():
                    raise ValueError(
                        f"LoCoMo sample {sample_id!r}: {key} turn {turn_index + 1} speaker must be a non-empty string"
                    )
                turn_id = str(dia_id).strip()
                if turn_id in seen_turn_ids:
                    raise ValueError(
                        f"LoCoMo sample {sample_id!r}: duplicate dialog ID {turn_id!r}"
                    )
                seen_turn_ids.add(turn_id)
                turns.append({
                    "turn_id": turn_id,
                    "session_id": key,
                    "session_index": number - 1,
                    "turn_index": turn_index,
                    "role": str(turn.get("speaker", "unknown")),
                    "date": date,
                    "text": text.strip(),
                    "relevant": False,
                })
        turn_ids = {turn["turn_id"] for turn in turns}
        if not turns:
            counts["conversation_without_turns"] += len(qa_rows)
            continue

        for qa_index, qa in enumerate(qa_rows):
            if not isinstance(qa, dict):
                counts["invalid_qa"] += 1
                continue
            category = qa.get("category")
            if isinstance(category, bool) or not isinstance(category, int):
                counts["invalid_category"] += 1
                continue
            category_num = category
            if category_num not in CATEGORY_NAMES:
                counts["invalid_category"] += 1
                continue
            if category_num == 5:
                counts["abstention_or_adversarial"] += 1
                continue
            answer = qa.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                counts["invalid_answer"] += 1
                continue
            question = qa.get("question")
            if not isinstance(question, str) or not question.strip():
                counts["invalid_question"] += 1
                continue
            evidence = qa.get("evidence")
            if not isinstance(evidence, list) or not evidence:
                counts["missing_evidence"] += 1
                continue
            normalized_evidence = [
                str(value).strip()
                for value in evidence
                if not isinstance(value, bool) and isinstance(value, (str, int))
            ]
            if (
                len(normalized_evidence) != len(evidence)
                or any(not value for value in normalized_evidence)
                or len(set(normalized_evidence)) != len(normalized_evidence)
            ):
                counts["invalid_evidence_ids"] += 1
                continue
            evidence_ids = set(normalized_evidence)
            found_evidence = evidence_ids & turn_ids
            if not evidence_ids.issubset(turn_ids):
                counts["evidence_id_not_found"] += 1
                continue

            case_turns = [
                {**turn, "relevant": turn["turn_id"] in evidence_ids}
                for turn in turns
            ]
            cases.append({
                "id": f"{sample_id}:{qa_index}",
                "question": question.strip(),
                "question_type": CATEGORY_NAMES.get(category_num, f"category-{category_num}"),
                "gold_turn_count": len(found_evidence),
                "turns": case_turns,
            })
            counts["eligible_questions"] += 1

    summary = {
        "dataset": "LoCoMo",
        "conversations": len(dataset),
        "eligible_questions": len(cases),
        "excluded_by_reason": dict(sorted(
            (key, value) for key, value in counts.items() if key != "eligible_questions"
        )),
        "turns_per_question_min": min((len(case["turns"]) for case in cases), default=0),
        "turns_per_question_max": max((len(case["turns"]) for case in cases), default=0),
        "relevance": "LoCoMo QA evidence dialog IDs; retrieval-only, no answer judging",
    }
    return cases, summary


def paired_summary(baseline, ablation, seed=20261127, resamples=20000):
    """Paired outcomes with conversation-cluster bootstrap confidence intervals."""
    import random

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("bootstrap seed must be an integer")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 100:
        raise ValueError("bootstrap resamples must be an integer of at least 100")

    metrics = ("recall_at_5", "hit_at_5", "mrr", "recall_at_10", "hit_at_10")

    def validate_arm(result, label):
        if not isinstance(result, dict) or not isinstance(result.get("per_question"), list):
            raise ValueError(f"{label} result must contain a per_question list")
        rows = {}
        for index, row in enumerate(result["per_question"]):
            if not isinstance(row, dict):
                raise ValueError(f"{label} row {index} must be a JSON object")
            qid = row.get("question_id")
            if not isinstance(qid, str) or not qid.strip() or qid != qid.strip() or ":" not in qid:
                raise ValueError(f"{label} row {index} has an invalid question_id")
            if qid in rows:
                raise ValueError(f"{label} contains duplicate question_id: {qid!r}")
            for metric in metrics:
                value = row.get(metric)
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or value < 0 or value > 1
                        or (isinstance(value, float) and not math.isfinite(value))):
                    raise ValueError(f"{label} row {index} metric {metric} must be finite and in [0, 1]")
            if row["recall_at_5"] > row["recall_at_10"]:
                raise ValueError(f"{label} row {index} recall_at_5 cannot exceed recall_at_10")
            if row["hit_at_5"] > row["hit_at_10"]:
                raise ValueError(f"{label} row {index} hit_at_5 cannot exceed hit_at_10")
            rows[qid] = row
        if not rows:
            raise ValueError(f"{label} result must contain at least one question")
        return rows

    baseline_rows = validate_arm(baseline, "baseline")
    ablation_rows = validate_arm(ablation, "ablation")
    if set(baseline_rows) != set(ablation_rows):
        raise ValueError("baseline and ablation question IDs do not match")
    ids = sorted(baseline_rows)

    by_conversation = {}
    for qid in ids:
        conversation_id = qid.rsplit(":", 1)[0]
        bucket = by_conversation.setdefault(
            conversation_id, {metric: [] for metric in metrics}
        )
        for metric in metrics:
            bucket[metric].append(
                ablation_rows[qid][metric] - baseline_rows[qid][metric]
            )

    cluster_ids = sorted(by_conversation)
    rng = random.Random(seed)
    samples = {metric: [] for metric in metrics}
    for _ in range(resamples):
        selected = [rng.choice(cluster_ids) for _ in cluster_ids]
        denominators = sum(len(by_conversation[c][metrics[0]]) for c in selected)
        for metric in metrics:
            total = sum(sum(by_conversation[c][metric]) for c in selected)
            samples[metric].append(total / denominators)

    output = {
        "matched_questions": len(ids),
        "conversation_clusters": len(cluster_ids),
        "bootstrap_unit": "conversation; sample conversations with replacement and retain all their questions",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "metrics": {},
    }
    for metric in metrics:
        deltas = [
            ablation_rows[qid][metric] - baseline_rows[qid][metric]
            for qid in ids
        ]
        wins = sum(delta > 1e-12 for delta in deltas)
        losses = sum(delta < -1e-12 for delta in deltas)
        ties = len(deltas) - wins - losses
        values = sorted(samples[metric])
        output["metrics"][metric] = {
            "mean_change": sum(deltas) / len(deltas),
            "improved": wins,
            "regressed": losses,
            "unchanged": ties,
            "conversation_cluster_bootstrap_95_ci": [
                values[int(0.025 * resamples)],
                values[min(resamples - 1, int(0.975 * resamples))],
            ],
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace the output report")
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {"input": args.input}, {"output": args.output}, overwrite=args.overwrite
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    if args.bootstrap_resamples < 100:
        parser.error("--bootstrap-resamples must be at least 100")
    dataset = json.loads(read_private_bytes(args.input, "LoCoMo input").decode("utf-8"))
    cases, build = build_locomo_cases(dataset)
    if not cases:
        raise SystemExit("No eligible LoCoMo evidence-retrieval questions found")

    ks = (1, 3, 5, 10)
    baseline = evaluate_turn_retrieval(cases, rank_bm25, ks)
    rrf = evaluate_turn_retrieval(cases, rank_rrf, ks)
    ablation = evaluate_turn_retrieval(
        cases,
        lambda question, turns: rank_bm25(
            question, turns, stopwords=BM25_ABLATION_STOPWORDS
        ),
        ks,
    )
    selective = evaluate_turn_retrieval(
        cases,
        lambda question, turns: rank_bm25(
            question, turns, stopwords=BM25_SELECTIVE_STOPWORDS
        ),
        ks,
    )
    jaccard = evaluate_turn_retrieval(cases, rank_jaccard, ks)
    summary = {
        "build": build,
        "protocol": {
            "baseline": "Okapi BM25 k1=1.5, b=0.75, unchanged tokenizer",
            "ablation": "same BM25 parameters with the frozen LongMemEval stopword list",
            "selective_ablation": {
                "removed_terms": sorted(BM25_SELECTIVE_STOPWORDS),
                "preserved_cue_families": "temporal, relational, interrogative, possessive, and action terms",
                "status": "exploratory; not held-out validation",
            },
            "top_k": list(ks),
            "unit": "individual dialogue turn",
            "relevance": "turn dia_id listed in the QA evidence field",
            "scope_warning": "Retrieval of annotated evidence only; not QA accuracy or answer generation.",
        },
        "retrieval_jaccard": jaccard["metrics"],
        "retrieval_bm25": baseline["metrics"],
        "retrieval_rrf_bm25_jaccard": rrf["metrics"],
        "rrf_protocol": {"fusion": "reciprocal rank fusion of BM25 and token-set Jaccard", "k": 60},
        "retrieval_bm25_stopword_ablation": ablation["metrics"],
        "retrieval_bm25_selective_stopword_ablation": selective["metrics"],
        "paired_question_analysis": paired_summary(
            baseline, ablation, resamples=args.bootstrap_resamples
        ),
        "paired_rrf_question_analysis": paired_summary(
            baseline, rrf, resamples=args.bootstrap_resamples
        ),
        "paired_selective_question_analysis": paired_summary(
            baseline, selective, resamples=args.bootstrap_resamples
        ),
        "per_question": {
            "bm25": baseline["per_question"],
            "rrf_bm25_jaccard": rrf["per_question"],
            "stopword_ablation": ablation["per_question"],
            "selective_stopword_ablation": selective["per_question"],
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_private_json(args.output, summary, overwrite=args.overwrite)
    print(json.dumps({
        "build": build,
        "bm25": baseline["metrics"],
        "rrf_bm25_jaccard": rrf["metrics"],
        "stopword_ablation": ablation["metrics"],
        "selective_stopword_ablation": selective["metrics"],
        "paired": summary["paired_question_analysis"],
        "paired_selective": summary["paired_selective_question_analysis"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
