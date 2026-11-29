"""Validate human evidence annotations and score ranked chunk lists.

All inputs may contain benchmark text and must remain local. Reports contain
aggregate counts only. Ranking JSONL records contain stable QA identifiers and
ordered chunk indices, never retrieved text.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

IDENTITY_FIELDS = ("split", "source", "context_index", "qa_pair_id")
VALID_STATUSES = {"answerable", "insufficient_context", "ambiguous", "needs_adjudication"}
PINNED_DATASET_REVISION = "00d1946269e29b41eed74511997afa8171b91e08"
VALID_TEMPORAL_ROLES = {"current", "superseded", "context_only"}


def _qa_id(pair):
    value = pair.get("qa_pair_id", pair.get("qa_pair_ids"))
    if value is None:
        raise ValueError("prepared QA pair is missing qa_pair_id metadata")
    return str(value)


def _identity(record):
    return tuple(record.get(field) for field in IDENTITY_FIELDS)


def build_prepared_index(prepared_rows):
    index = {}
    for context in prepared_rows:
        chunks = context.get("chunks")
        if not isinstance(chunks, list) or not chunks or not all(isinstance(x, str) for x in chunks):
            raise ValueError("prepared context must contain a non-empty string chunks list")
        for pair in context.get("qa_pairs", []):
            key = (context.get("split"), context.get("source"),
                   context.get("context_index"), _qa_id(pair))
            if key in index:
                raise ValueError(f"duplicate prepared QA identity: {key}")
            index[key] = (context, pair)
    return index


def validate_annotations(prepared_rows, annotations, dataset_revision=PINNED_DATASET_REVISION):
    """Validate annotation identities, statuses, evidence sets, and exact offsets."""
    prepared = build_prepared_index(prepared_rows)
    seen = set()
    for annotation in annotations:
        key = _identity(annotation)
        if annotation.get("dataset_revision") != dataset_revision:
            raise ValueError(f"dataset_revision mismatch for {key}")
        if key in seen:
            raise ValueError(f"duplicate annotation identity: {key}")
        seen.add(key)
        if key not in prepared:
            raise ValueError(f"annotation does not match a prepared QA pair: {key}")
        if annotation.get("annotation_status") not in VALID_STATUSES:
            raise ValueError(f"invalid annotation_status for {key}")
        context, _ = prepared[key]
        chunks = context["chunks"]
        evidence_sets = annotation.get("evidence_sets")
        if not isinstance(evidence_sets, list):
            raise ValueError(f"evidence_sets must be a list for {key}")
        if annotation["annotation_status"] == "answerable" and not evidence_sets:
            raise ValueError(f"answerable annotation has no evidence sets: {key}")
        if annotation["annotation_status"] != "answerable" and evidence_sets:
            raise ValueError(f"non-answerable annotation must have empty evidence_sets: {key}")
        if annotation["annotation_status"] != "answerable" and not annotation.get("reason_code"):
            raise ValueError(f"non-answerable annotation needs reason_code: {key}")
        set_ids = set()
        for evidence_set in evidence_sets:
            set_id = evidence_set.get("set_id")
            if not isinstance(set_id, str) or not set_id or set_id in set_ids:
                raise ValueError(f"missing or duplicate evidence set id for {key}")
            set_ids.add(set_id)
            spans = evidence_set.get("spans")
            if not isinstance(spans, list) or not spans:
                raise ValueError(f"evidence set has no spans for {key}")
            span_keys = set()
            for span in spans:
                chunk_index = span.get("chunk_index")
                start = span.get("start_char")
                end = span.get("end_char")
                if (isinstance(chunk_index, bool) or not isinstance(chunk_index, int)
                        or not 0 <= chunk_index < len(chunks)):
                    raise ValueError(f"invalid chunk_index for {key}")
                if (isinstance(start, bool) or not isinstance(start, int)
                        or isinstance(end, bool) or not isinstance(end, int)
                        or not 0 <= start < end <= len(chunks[chunk_index])):
                    raise ValueError(f"invalid character offsets for {key}")
                if span.get("role") not in (None, "supporting"):
                    raise ValueError(f"unsupported span role for {key}")
                span_key = (chunk_index, start, end)
                if span_key in span_keys:
                    raise ValueError(f"duplicate span in evidence set for {key}")
                if key[0] == "Conflict_Resolution" and span.get("temporal_role") not in VALID_TEMPORAL_ROLES:
                    raise ValueError(f"FactConsolidation span requires valid temporal_role for {key}")
                span_keys.add(span_key)
    return {"prepared_questions": len(prepared), "annotations": len(annotations),
            "unannotated_questions": len(prepared) - len(annotations)}


def score_evidence(prepared_rows, annotations, rankings, ks=(1, 5, 10), dataset_revision=PINNED_DATASET_REVISION):
    """Score top-K rankings against annotated sufficient evidence sets."""
    validate_annotations(prepared_rows, annotations, dataset_revision=dataset_revision)
    if not ks or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("ks must contain positive integers")
    prepared = build_prepared_index(prepared_rows)
    ranking_map = {}
    for ranking in rankings:
        key = _identity(ranking)
        if ranking.get("dataset_revision") != dataset_revision:
            raise ValueError(f"ranking dataset_revision mismatch for {key}")
        condition = ranking.get("condition")
        indices = ranking.get("ranked_chunk_indices")
        if key not in prepared:
            raise ValueError(f"ranking does not match a prepared QA pair: {key}")
        if not isinstance(condition, str) or not condition:
            raise ValueError("ranking condition must be a non-empty string")
        if not isinstance(indices, list):
            raise ValueError(f"ranked_chunk_indices must be a list for {key}")
        chunk_count = len(prepared[key][0]["chunks"])
        if (any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < chunk_count for i in indices)
                or len(indices) != len(set(indices))):
            raise ValueError(f"invalid or duplicate ranked chunk index for {key}")
        rank_key = (key, condition)
        if rank_key in ranking_map:
            raise ValueError(f"duplicate ranking condition for {key}: {condition}")
        ranking_map[rank_key] = indices

    totals = defaultdict(lambda: defaultdict(lambda: {
        "questions": 0, "evidence_set_hits": 0, "gold_chunks_retrieved": 0,
        "gold_chunks_total": 0, "mrr_sum": 0.0,
    }))
    answerable = [a for a in annotations if a["annotation_status"] == "answerable"]
    subgroup_totals = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: {\n        "questions": 0, "evidence_set_hits": 0, "gold_chunks_retrieved": 0,\n        "gold_chunks_total": 0, "mrr_sum": 0.0,\n    })))\n    full_context_checked = 0\n    full_context_violations = 0\n    conditions = sorted({condition for _, condition in ranking_map})
    for annotation in answerable:
        key = _identity(annotation)
        context = prepared[key][0]\n        full_context_checked += 1\n        all_context_chunks = set(range(len(context["chunks"])))\n        if not any({span["chunk_index"] for span in evidence_set["spans"]}.issubset(all_context_chunks) for evidence_set in annotation["evidence_sets"]):\n            full_context_violations += 1\n        source = str(context.get("source", "unknown"))\n        context_size = str(context.get("chunk_size", "unspecified"))\n        subgroup = subgroup_totals[source][context_size]\n        for condition in conditions:
            ranked = ranking_map.get((key, condition))
            if ranked is None:
                raise ValueError(f"missing ranking for annotated QA and condition: {key}, {condition}")
            ranks = {chunk_index: rank + 1 for rank, chunk_index in enumerate(ranked)}
            distinct_gold = {span["chunk_index"] for es in annotation["evidence_sets"] for span in es["spans"]}
            for k in ks:
                bucket = totals[condition][k]
                bucket["questions"] += 1
                top = set(ranked[:k])
                bucket["gold_chunks_retrieved"] += len(distinct_gold & top)
                bucket["gold_chunks_total"] += len(distinct_gold)\n                sub_bucket = subgroup[condition][k]\n                sub_bucket["questions"] += 1\n                sub_bucket["gold_chunks_retrieved"] += len(distinct_gold & top)\n                sub_bucket["gold_chunks_total"] += len(distinct_gold)\n                complete_ranks = []
                for evidence_set in annotation["evidence_sets"]:
                    required = {span["chunk_index"] for span in evidence_set["spans"]}
                    if required and required.issubset(ranks) and all(ranks[i] <= k for i in required):
                        complete_ranks.append(max(ranks[i] for i in required))
                if complete_ranks:\n                    bucket["evidence_set_hits"] += 1\n                    bucket["mrr_sum"] += 1.0 / min(complete_ranks)\n                    sub_bucket["evidence_set_hits"] += 1\n                    sub_bucket["mrr_sum"] += 1.0 / min(complete_ranks)
    report = {"dataset_revision": dataset_revision,
              "metric_note": "aggregate evidence retrieval metrics; not answer accuracy",
              "answerable_questions": len(answerable),
              "non_answerable_status_counts": {},\n              "full_context_ceiling": {"questions_checked": full_context_checked, "inconsistent_questions": full_context_violations, "coverage": (full_context_checked - full_context_violations) / full_context_checked if full_context_checked else None},\n              "source_context_size_subgroups": {},\n              "conditions": {}}
    for status in sorted(VALID_STATUSES - {"answerable"}):
        report["non_answerable_status_counts"][status] = sum(
            a["annotation_status"] == status for a in annotations)
    for source, by_size in sorted(subgroup_totals.items()):\n        report["source_context_size_subgroups"][source] = {}\n        for context_size, by_condition in sorted(by_size.items()):\n            report["source_context_size_subgroups"][source][context_size] = {}\n            for condition, by_k in sorted(by_condition.items()):\n                report["source_context_size_subgroups"][source][context_size][condition] = {}\n                for k, counts in sorted(by_k.items()):\n                    n = counts["questions"]\n                    report["source_context_size_subgroups"][source][context_size][condition][f"top_{k}"] = {\n                        "questions": n,\n                        "evidence_set_hit_rate": counts["evidence_set_hits"] / n if n else 0.0,\n                        "gold_chunk_recall": counts["gold_chunks_retrieved"] / counts["gold_chunks_total"] if counts["gold_chunks_total"] else 0.0,\n                        "evidence_set_mrr": counts["mrr_sum"] / n if n else 0.0,\n                    }\n    for condition, by_k in sorted(totals.items()):
        report["conditions"][condition] = {}
        for k, counts in sorted(by_k.items()):
            n = counts["questions"]
            report["conditions"][condition][f"top_{k}"] = {
                "questions": n,
                "evidence_set_hit_rate": counts["evidence_set_hits"] / n if n else 0.0,
                "gold_chunk_recall": (counts["gold_chunks_retrieved"] / counts["gold_chunks_total"]
                                      if counts["gold_chunks_total"] else 0.0),
                "evidence_set_mrr": counts["mrr_sum"] / n if n else 0.0,
            }
    return report


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, help="local prepared JSONL")
    parser.add_argument("--annotations", required=True, help="local annotation JSONL")
    parser.add_argument("--rankings", help="local ranking JSONL; omit for validation only")
    parser.add_argument("--dataset-revision", default=PINNED_DATASET_REVISION)
    parser.add_argument("--output", required=True, help="aggregate JSON report")
    args = parser.parse_args()
    prepared = read_jsonl(args.prepared)
    annotations = read_jsonl(args.annotations)
    if args.rankings:
        report = score_evidence(prepared, annotations, read_jsonl(args.rankings), dataset_revision=args.dataset_revision)
    else:
        report = {"validation": validate_annotations(prepared, annotations, dataset_revision=args.dataset_revision)}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
