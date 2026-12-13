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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import validate_distinct_output_paths, write_private_json

METRICS = ("recall_at_5", "hit_at_5", "mrr", "recall_at_10", "hit_at_10")


def group_id(question_id, dataset):
    # Both source artifact formats use <cluster-id>:<question-index/type>.
    if ":" not in question_id:
        raise ValueError(f"Cannot extract cluster from question ID: {question_id}")
    return question_id.rsplit(":", 1)[0]


def fold_for(group, folds):
    digest = hashlib.sha256(group.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def load_rows(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    per_question = data["per_question"]
    baseline = {r["question_id"]: r for r in per_question["bm25"]}
    rrf = {r["question_id"]: r for r in per_question["rrf_bm25_jaccard"]}
    if set(baseline) != set(rrf):
        raise ValueError("BM25 and RRF question IDs do not match")
    return data, baseline, rrf


def evaluate(path, dataset, folds=5):
    data, baseline, rrf = load_rows(path)
    groups = {}
    for qid in baseline:
        groups.setdefault(group_id(qid, dataset), []).append(qid)
    if len(groups) < folds:
        raise ValueError(f"{dataset}: need at least {folds} independent groups")

    assignment = {g: fold_for(g, folds) for g in groups}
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
