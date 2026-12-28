"""Session-level BM25 evaluation on PRAGMA's personalized-guidance benchmark.

The released PRAGMA data is under the NVIDIA License for non-commercial
research/evaluation. Download it at run time; never commit source conversations.
Only aggregate and per-question retrieval metrics are written to the artifact.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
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
    from build_longmemeval_turn_retrieval_eval import (
        BM25_ABLATION_STOPWORDS,
        BM25_SELECTIVE_STOPWORDS,
        evaluate_turn_retrieval,
        rank_bm25,
        rank_jaccard,
        rank_rrf,
    )


QUERY_TYPES = {
    "type1": "event-align",
    "type2": "event-correct",
    "type3": "trajectory-align",
    "type4": "trajectory-correct",
}


def _parse_time(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing timestamp: {value!r}")
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _session_text(session):
    if isinstance(session, str):
        return session.strip()
    if not isinstance(session, list):
        raise ValueError("PRAGMA session must be a message list or text string")
    parts = []
    for index, message in enumerate(session):
        if not isinstance(message, dict):
            raise ValueError(f"PRAGMA session message {index} must be a JSON object")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"PRAGMA session message {index} content must be text")
        if not content.strip():
            continue
        role = message.get("role", "unknown")
        if not isinstance(role, str) or not role.strip() or role != role.strip():
            raise ValueError(f"PRAGMA session message {index} role must be trimmed, non-empty text")
        parts.append(f"{role}: {content.strip()}")
    return "\n".join(parts)


def build_pragma_cases(full_sessions, metadata):
    """Join users, flatten each session to a retrieval unit, enforce time cutoff."""
    if not isinstance(full_sessions, list) or not isinstance(metadata, list):
        raise ValueError("PRAGMA full_sessions and metadata must both be JSON arrays")
    users = {}
    for user_index, user in enumerate(full_sessions):
        if not isinstance(user, dict):
            raise ValueError(f"PRAGMA user record {user_index} must be a JSON object")
        uid = user.get("user_id")
        if not isinstance(uid, str) or not uid.strip() or uid != uid.strip():
            raise ValueError(f"PRAGMA user record {user_index} user_id must be trimmed, non-empty text")
        if uid in users:
            raise ValueError(f"Duplicate PRAGMA user_id: {uid}")
        users[uid] = user

    cases = []
    seen_case_ids = set()
    excluded = {
        "unknown_user": 0,
        "missing_or_invalid_query": 0,
        "missing_evidence": 0,
        "future_evidence": 0,
        "invalid_session_index": 0,
        "empty_history": 0,
    }
    for item in metadata:
        if not isinstance(item, dict):
            excluded["missing_or_invalid_query"] += 1
            continue
        uid = item.get("user_id")
        if not isinstance(uid, str) or not uid.strip() or uid != uid.strip():
            excluded["unknown_user"] += 1
            continue
        user = users.get(uid)
        if user is None:
            excluded["unknown_user"] += 1
            continue
        query = item.get("query")
        if not isinstance(query, str) or not query.strip():
            excluded["missing_or_invalid_query"] += 1
            continue
        evidence = item.get("evidence_session_index")
        if not isinstance(evidence, list) or not evidence:
            excluded["missing_evidence"] += 1
            continue
        if (
            any(
                isinstance(index, bool) or not isinstance(index, int) or index < 0
                for index in evidence
            )
            or len(set(evidence)) != len(evidence)
        ):
            excluded["invalid_session_index"] += 1
            continue
        gold = set(evidence)

        sessions = user.get("sessions")
        timestamps = user.get("timestamps")
        session_types = user.get("session_types")
        if not (isinstance(sessions, list) and isinstance(timestamps, list)
                and isinstance(session_types, list)
                and len(sessions) == len(timestamps) == len(session_types)):
            raise ValueError(f"Inconsistent session arrays for user {uid}")
        if any(index >= len(sessions) for index in gold):
            excluded["invalid_session_index"] += 1
            continue

        query_time = _parse_time(item.get("query_timestamp"))
        turns = []
        visible_ids = set()
        for index, (session, timestamp, session_type) in enumerate(
            zip(sessions, timestamps, session_types)
        ):
            if not isinstance(session_type, str) or not session_type.strip() or session_type != session_type.strip():
                raise ValueError(f"PRAGMA user {uid} session_types[{index}] must be trimmed, non-empty text")
            session_time = _parse_time(timestamp)
            if session_time > query_time:
                continue
            text = _session_text(session)
            if not text:
                continue
            visible_ids.add(index)
            turns.append({
                "turn_id": f"{uid}:{index:04d}",
                "text": f"SESSION_TYPE: {session_type}\nDATE: {timestamp}\n{text}",
                "relevant": index in gold,
            })

        if not turns:
            excluded["empty_history"] += 1
            continue
        if not gold.issubset(visible_ids):
            excluded["future_evidence"] += 1
            continue
        qtype = item.get("query_type", "unknown")
        if not isinstance(qtype, str) or not qtype.strip() or qtype != qtype.strip():
            raise ValueError("PRAGMA query_type must be trimmed, non-empty text")
        case_id = f"{uid}:{qtype}"
        if case_id in seen_case_ids:
            raise ValueError(f"Duplicate PRAGMA question identity: {case_id}")
        seen_case_ids.add(case_id)
        cases.append({
            "id": case_id,
            "question": query.strip(),
            "question_type": QUERY_TYPES.get(qtype, qtype),
            "gold_turn_count": len(gold),
            "turns": turns,
        })

    summary = {
        "dataset": "PRAGMA",
        "users_in_history_file": len(users),
        "metadata_records": len(metadata),
        "eligible_questions": len(cases),
        "excluded_by_reason": excluded,
        "retrieval_unit": "whole timestamped session",
        "temporal_policy": "sessions strictly after query_timestamp are excluded; all gold evidence sessions must remain visible",
        "question_types": QUERY_TYPES,
    }
    return cases, summary


def paired_user_bootstrap(baseline, ablation, seed=20261127, resamples=20000):
    """Paired bootstrap by user, retaining all that user's questions per draw."""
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

    base = validate_arm(baseline, "baseline")
    abla = validate_arm(ablation, "ablation")
    if set(base) != set(abla):
        raise ValueError("baseline and ablation question IDs do not match")
    ids = sorted(base)
    by_user = {}
    for qid in ids:
        uid = qid.rsplit(":", 1)[0]
        by_user.setdefault(uid, []).append(qid)
    if not ids:
        return {"matched_questions": 0, "user_clusters": 0, "metrics": {}}

    users = sorted(by_user)
    user_counts = {uid: len(by_user[uid]) for uid in users}
    user_sums = {
        uid: {
            metric: sum(abla[qid][metric] - base[qid][metric] for qid in by_user[uid])
            for metric in metrics
        }
        for uid in users
    }
    rng = random.Random(seed)
    draws = {metric: [] for metric in metrics}
    for _ in range(resamples):
        chosen = [rng.choice(users) for _ in users]
        denominator = sum(user_counts[uid] for uid in chosen)
        for metric in metrics:
            total = sum(user_sums[uid][metric] for uid in chosen)
            draws[metric].append(total / denominator)

    output = {
        "matched_questions": len(ids),
        "user_clusters": len(users),
        "bootstrap_unit": "user; sample users with replacement and retain all their questions",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "metrics": {},
    }
    for metric in metrics:
        deltas = [abla[qid][metric] - base[qid][metric] for qid in ids]
        values = sorted(draws[metric])
        output["metrics"][metric] = {
            "mean_change": sum(deltas) / len(deltas),
            "improved": sum(delta > 1e-12 for delta in deltas),
            "regressed": sum(delta < -1e-12 for delta in deltas),
            "unchanged": sum(abs(delta) <= 1e-12 for delta in deltas),
            "user_cluster_bootstrap_95_ci": [
                values[int(0.025 * resamples)],
                values[min(resamples - 1, int(0.975 * resamples))],
            ],
        }
    return output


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
    parser.add_argument("--histories", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--dataset-revision", default=None)
    parser.add_argument("--license-sha256", default=None)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace the output report")
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {"histories": args.histories, "metadata": args.metadata},
            {"output": args.output}, overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    if args.bootstrap_resamples < 100:
        parser.error("--bootstrap-resamples must be at least 100")

    histories = json.loads(read_private_bytes(args.histories, "PRAGMA histories").decode("utf-8"))
    metadata = json.loads(read_private_bytes(args.metadata, "PRAGMA metadata").decode("utf-8"))
    cases, build = build_pragma_cases(histories, metadata)
    if not cases:
        raise SystemExit(f"No eligible PRAGMA cases: {build}")

    ks = (1, 3, 5, 10)
    baseline = evaluate_turn_retrieval(cases, rank_bm25, ks)
    rrf = evaluate_turn_retrieval(cases, rank_rrf, ks)
    ablation = evaluate_turn_retrieval(
        cases,
        lambda query, sessions: rank_bm25(
            query, sessions, stopwords=BM25_ABLATION_STOPWORDS
        ),
        ks,
    )
    selective = evaluate_turn_retrieval(
        cases,
        lambda query, sessions: rank_bm25(
            query, sessions, stopwords=BM25_SELECTIVE_STOPWORDS
        ),
        ks,
    )
    jaccard = evaluate_turn_retrieval(cases, rank_jaccard, ks)
    paired = paired_user_bootstrap(
        baseline, ablation, resamples=args.bootstrap_resamples
    )
    paired_rrf = paired_user_bootstrap(
        baseline, rrf, resamples=args.bootstrap_resamples
    )
    paired_selective = paired_user_bootstrap(
        baseline, selective, resamples=args.bootstrap_resamples
    )
    summary = {
        "build": build,
        "source": {
            "dataset_repo": "stellahj/PRAGMA",
            "dataset_revision": args.dataset_revision,
            "license_sha256": args.license_sha256,
            "license": "NVIDIA License; non-commercial research/evaluation only",
        },
        "protocol": {
            "control": "Okapi BM25 k1=1.5, b=0.75, unchanged tokenizer",
            "ablation": "same BM25 parameters with the frozen LongMemEval stopword list",
            "selective_ablation": {
                "removed_terms": sorted(BM25_SELECTIVE_STOPWORDS),
                "preserved_cue_families": "temporal, relational, interrogative, possessive, and action terms",
                "status": "exploratory; not held-out validation",
            },
            "comparator": "token-set Jaccard",
            "cutoffs": list(ks),
            "retrieval_unit": "session",
            "time_filter": "only sessions at or before query_timestamp are searchable",
            "scope_warning": "Evidence-session retrieval only; no personalized-guidance response is generated or judged.",
        },
        "retrieval_jaccard": jaccard["metrics"],
        "retrieval_bm25": baseline["metrics"],
        "retrieval_rrf_bm25_jaccard": rrf["metrics"],
        "rrf_protocol": {"fusion": "reciprocal rank fusion of BM25 and token-set Jaccard", "k": 60},
        "retrieval_bm25_stopword_ablation": ablation["metrics"],
        "retrieval_bm25_selective_stopword_ablation": selective["metrics"],
        "paired_user_analysis": paired,
        "paired_rrf_user_analysis": paired_rrf,
        "paired_selective_user_analysis": paired_selective,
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
        "paired": paired,
        "paired_selective": paired_selective,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
