"""Grouped cross-validation for BM25 vs BM25+Jaccard RRF.

Consumes metrics-only JSON artifacts from the LoCoMo and PRAGMA retrieval
workflows. The fold assignment is deterministic by conversation/user ID;
within each fold, select the arm with greater training Recall@5 and evaluate
that choice only on held-out groups. This is a diagnostic model-selection
experiment, not a new benchmark run or proof of deployment generalization.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import read_private_bytes, validate_distinct_output_paths, write_private_json

METRICS = ("recall_at_5", "hit_at_5", "mrr", "recall_at_10", "hit_at_10")


def group_id(question_id, dataset):
    # Both source artifact formats use <cluster-id>:<question-index/type>.
    if (not isinstance(question_id, str) or not question_id.strip()
            or question_id != question_id.strip() or ":" not in question_id):
        raise ValueError(f"Cannot extract cluster from question ID: {question_id!r}")
    cluster, suffix = question_id.rsplit(":", 1)
    if not cluster or not suffix:
        raise ValueError(f"Cannot extract cluster from question ID: {question_id!r}")
    return cluster


def fold_for(group, folds):
    if not isinstance(group, str) or not group.strip():
        raise ValueError("group must be a non-empty string")
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("folds must be an integer of at least 2")
    digest = hashlib.sha256(group.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def _validated_arm(rows, label):
    if not isinstance(rows, list):
        raise ValueError(f"{label} rows must be a list")
    result = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{label} row {index} must be a JSON object")
        qid = row.get("question_id")
        if (not isinstance(qid, str) or not qid.strip()
                or qid != qid.strip()):
            raise ValueError(f"{label} row {index} question_id must be a trimmed, non-empty string")
        if qid in result:
            raise ValueError(f"{label} contains duplicate question_id: {qid!r}")
        group_id(qid, label)
        for metric in METRICS:
            value = row.get(metric)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or value < 0 or value > 1
                    or (isinstance(value, float) and not math.isfinite(value))):
                raise ValueError(f"{label} row {index} metric {metric} must be finite and in [0, 1]")
        if row["recall_at_5"] > row["recall_at_10"]:
            raise ValueError(f"{label} row {index} recall_at_5 cannot exceed recall_at_10")
        if row["hit_at_5"] > row["hit_at_10"]:
            raise ValueError(f"{label} row {index} hit_at_5 cannot exceed hit_at_10")
        result[qid] = row
    return result


def load_rows(path):
    try:
        data = json.loads(read_private_bytes(path, "grouped-selection artifact").decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read grouped-selection artifact: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError("grouped-selection artifact must be a JSON object")
    per_question = data.get("per_question")
    if not isinstance(per_question, dict):
        raise ValueError("artifact per_question must be a JSON object")
    baseline = _validated_arm(per_question.get("bm25"), "BM25")
    rrf = _validated_arm(per_question.get("rrf_bm25_jaccard"), "RRF")
    if not baseline or not rrf:
        raise ValueError("BM25 and RRF artifacts must contain at least one question")
    if set(baseline) != set(rrf):
        raise ValueError("BM25 and RRF question IDs do not match")
    return data, baseline, rrf


def evaluate(path, dataset, folds=5):
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset must be a non-empty string")
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("folds must be an integer of at least 2")
    data, baseline, rrf = load_rows(path)
    groups = {}
    for qid in baseline:
        groups.setdefault(group_id(qid, dataset), []).append(qid)
    if len(groups) < folds:
        raise ValueError(f"{dataset}: need at least {folds} independent groups")

    # Hash-sort the complete group set, then distribute round-robin. A
    # per-group hash modulo can leave a fold empty even when there are enough
    # independent groups, making otherwise valid CV artifacts unusable.
    ordered_groups = sorted(
        groups,
        key=lambda group: hashlib.sha256(group.encode("utf-8")).hexdigest(),
    )
    assignment = {
        group: index % folds for index, group in enumerate(ordered_groups)
    }
    out_of_fold = {}
    decisions = []
    for fold in range(folds):
        train_ids = [q for g, ids in groups.items() if assignment[g] != fold for q in ids]
        test_ids = [q for g, ids in groups.items() if assignment[g] == fold for q in ids]
        if not train_ids or not test_ids:
            raise ValueError(f"Empty train/test partition in fold {fold}")
        bm25_train = sum(baseline[q]["recall_at_5"] for q in train_ids) / len(train_ids)
        rrf_train = sum(rrf[q]["recall_at_5"] for q in train_ids) / len(train_ids)
        selected = "rrf" if rrf_train > bm25_train else "bm25"
        chosen = rrf if selected == "rrf" else baseline
        out_of_fold.update({q: chosen[q] for q in test_ids})
        decisions.append({
            "fold": fold,
            "held_out_groups": sum(assignment[g] == fold for g in groups),
            "held_out_questions": len(test_ids),
            "training_questions": len(train_ids),
            "training_bm25_recall_at_5": bm25_train,
            "training_rrf_recall_at_5": rrf_train,
            "selected_arm": selected,
        })

    results = {}
    for metric in METRICS:
        bm = sum(baseline[q][metric] for q in baseline) / len(baseline)
        adaptive = sum(out_of_fold[q][metric] for q in baseline) / len(baseline)
        results[metric] = {
            "bm25": bm,
            "grouped_oof_policy": adaptive,
            "change": adaptive - bm,
        }
    return {
        "dataset": dataset,
        "eligible_questions": len(baseline),
        "independent_groups": len(groups),
        "folds": folds,
        "grouped_oof_policy": "choose BM25 or RRF by training Recall@5 within each fold; score only held-out groups",
        "fold_decisions": decisions,
        "metrics": results,
        "caveat": "Descriptive internal cross-validation on benchmark artifacts previously inspected; not untouched external validation.",
    }


def _reject_path_aliases(parser, named_paths):
    resolved = []
    for label, original in named_paths:
        path = original.expanduser().resolve()
        for previous_label, previous_original, previous_path in resolved:
            if path == previous_path or (
                original.exists() and previous_original.exists()
                and original.samefile(previous_original)
            ):
                parser.error(f"{label} must refer to a different file than {previous_label}")
        resolved.append((label, original, path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locomo-artifact", required=True)
    parser.add_argument("--pragma-artifact", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="allow replacing an existing report",
    )
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {
                "LoCoMo artifact": args.locomo_artifact,
                "PRAGMA artifact": args.pragma_artifact,
            },
            {"report": args.output},
            overwrite=args.overwrite,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    result = {
        "protocol": "deterministic SHA-256 group folds; train-only selection by Recall@5; held-out group scoring",
        "locomo": evaluate(args.locomo_artifact, "locomo", args.folds),
        "pragma": evaluate(args.pragma_artifact, "pragma", args.folds),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_private_json(args.output, result, overwrite=args.overwrite)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
