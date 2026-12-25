"""Validate human evidence annotations and score ranked chunk lists.

All inputs may contain benchmark text and must remain local. Reports contain
aggregate counts only. Ranking JSONL records contain stable QA identifiers and
ordered chunk indices, never retrieved text.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import validate_distinct_output_paths, write_private_json
from src.ltm.memoryagentbench_artifacts import count_prepared_contexts_and_questions

IDENTITY_FIELDS = ("split", "source", "context_index", "qa_pair_id")
VALID_STATUSES = {"answerable", "insufficient_context", "ambiguous", "needs_adjudication"}
PINNED_DATASET_REVISION = "00d1946269e29b41eed74511997afa8171b91e08"
VALID_TEMPORAL_ROLES = {"current", "superseded", "context_only"}



def verify_prepared_manifest(prepared_path, prepared_digest=None, manifest_payload=None):
    """Fail closed unless prepared benchmark JSONL matches its provenance manifest."""
    path = Path(prepared_path)
    manifest_path = Path(str(path) + ".manifest.json")
    try:
        raw_manifest = (
            manifest_path.read_bytes()
            if manifest_payload is None else manifest_payload
        )
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"prepared dataset manifest is unreadable: {manifest_path}") from exc
    if (
        not isinstance(manifest, dict)
        or isinstance(manifest.get("schema_version"), bool)
        or not isinstance(manifest.get("schema_version"), int)
        or manifest.get("schema_version") != 1
        or manifest.get("artifact_type") != "memoryagentbench-prepared"
    ):
        raise ValueError("prepared dataset manifest has an unsupported schema or artifact type")
    if prepared_digest is None:
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as exc:
            raise ValueError(f"cannot read prepared dataset: {path}") from exc
        prepared_digest = digest.hexdigest()
    if manifest.get("prepared_jsonl_sha256") != prepared_digest:
        raise ValueError("prepared dataset manifest hash does not match prepared JSONL")
    for field in ("dataset_id", "dataset_revision", "split"):
        value = manifest.get(field)
        if (not isinstance(value, str) or not value.strip()
                or value != value.strip()):
            raise ValueError(f"prepared dataset manifest {field} is invalid")
    for field in (
        "source_export_manifest_sha256", "source_export_jsonl_sha256",
        "preparation_script_sha256",
    ):
        value = manifest.get(field)
        if (
            not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError(f"prepared dataset manifest {field} is invalid")
    return manifest


def validate_dataset_revision(manifest, dataset_revision):
    """Require the selected annotation revision to match prepared-data provenance."""
    if (not isinstance(dataset_revision, str) or not dataset_revision.strip()
            or dataset_revision != dataset_revision.strip()):
        raise ValueError("dataset_revision must be a trimmed, non-empty string")
    if not isinstance(manifest, dict) or manifest.get("dataset_revision") != dataset_revision:
        raise ValueError("dataset_revision does not match prepared dataset manifest")
    return dataset_revision


def _prepared_manifest_counts(prepared_rows):
    """Compatibility wrapper for the shared prepared-artifact validator."""
    return count_prepared_contexts_and_questions(prepared_rows)


def _qa_id(pair):
    if not isinstance(pair, dict):
        raise ValueError("prepared QA pair must be a JSON object")
    value = pair.get("qa_pair_id", pair.get("qa_pair_ids"))
    if (
        isinstance(value, bool)
        or not isinstance(value, (str, int))
        or (isinstance(value, str) and (
            not value.strip() or value != value.strip()
        ))
    ):
        raise ValueError(
            "prepared QA pair qa_pair_id must be a trimmed, non-empty string or integer"
        )
    return str(value)


def _identity(record):
    if not isinstance(record, dict):
        raise ValueError("annotation/ranking record must be a JSON object")
    key = tuple(record.get(field) for field in IDENTITY_FIELDS)
    if any(not isinstance(key[index], str) or not key[index].strip()
           or key[index] != key[index].strip() for index in (0, 1, 3)):
        raise ValueError("split, source, and qa_pair_id must be trimmed, non-empty strings")
    if (isinstance(key[2], bool) or not isinstance(key[2], int)
            or key[2] < 0):
        raise ValueError("context_index must be a non-negative integer")
    return key


def build_prepared_index(prepared_rows):
    index = {}
    seen_contexts = set()
    for context in prepared_rows:
        if not isinstance(context, dict):
            raise ValueError("prepared context must be a JSON object")
        split = context.get("split")
        source = context.get("source")
        context_index = context.get("context_index")
        if (not isinstance(split, str) or not split.strip()
                or split != split.strip()):
            raise ValueError("prepared context split must be a trimmed, non-empty string")
        if (not isinstance(source, str) or not source.strip()
                or source != source.strip()):
            raise ValueError("prepared context source must be a trimmed, non-empty string")
        if (isinstance(context_index, bool) or not isinstance(context_index, int)
                or context_index < 0):
            raise ValueError("prepared context context_index must be a non-negative integer")
        context_key = (split, source, context_index)
        if context_key in seen_contexts:
            raise ValueError(f"duplicate prepared context identity: {context_key}")
        seen_contexts.add(context_key)
        chunks = context.get("chunks")
        if (not isinstance(chunks, list) or not chunks
                or any(not isinstance(chunk, str) or not chunk.strip() for chunk in chunks)):
            raise ValueError("prepared context must contain a non-empty list of non-empty string chunks")
        qa_pairs = context.get("qa_pairs", [])
        if not isinstance(qa_pairs, list):
            raise ValueError("prepared context qa_pairs must be a list")
        for pair in qa_pairs:
            key = (
                split, source, context_index, _qa_id(pair),
            )
            if key in index:
                raise ValueError(f"duplicate prepared QA identity: {key}")
            index[key] = (context, pair)
    return index


def validate_annotations(prepared_rows, annotations, dataset_revision=PINNED_DATASET_REVISION):
    """Validate annotation identities, statuses, evidence sets, and exact offsets."""
    validate_dataset_revision({"dataset_revision": dataset_revision}, dataset_revision)
    prepared = build_prepared_index(prepared_rows)
    seen = set()
    for annotation in annotations:
        if not isinstance(annotation, dict):
            raise ValueError("annotation must be a JSON object")
        key = _identity(annotation)
        if annotation.get("dataset_revision") != dataset_revision:
            raise ValueError(f"dataset_revision mismatch for {key}")
        if key in seen:
            raise ValueError(f"duplicate annotation identity: {key}")
        seen.add(key)
        if key not in prepared:
            raise ValueError(f"annotation does not match a prepared QA pair: {key}")
        status = annotation.get("annotation_status")
        if not isinstance(status, str) or status not in VALID_STATUSES:
            raise ValueError(f"invalid annotation_status for {key}")
        context, _ = prepared[key]
        chunks = context["chunks"]
        evidence_sets = annotation.get("evidence_sets")
        if not isinstance(evidence_sets, list):
            raise ValueError(f"evidence_sets must be a list for {key}")
        if status == "answerable" and not evidence_sets:
            raise ValueError(f"answerable annotation has no evidence sets: {key}")
        if status != "answerable" and evidence_sets:
            raise ValueError(f"non-answerable annotation must have empty evidence_sets: {key}")
        if status != "answerable" and (
            not isinstance(annotation.get("reason_code"), str)
            or not annotation["reason_code"].strip()
            or annotation["reason_code"] != annotation["reason_code"].strip()
        ):
            raise ValueError(f"non-answerable annotation needs reason_code: {key}")

        set_ids = set()
        for evidence_set in evidence_sets:
            if not isinstance(evidence_set, dict):
                raise ValueError(f"evidence set must be a JSON object for {key}")
            set_id = evidence_set.get("set_id")
            if (not isinstance(set_id, str) or not set_id.strip()
                    or set_id != set_id.strip() or set_id in set_ids):
                raise ValueError(f"missing or duplicate evidence set id for {key}")
            set_ids.add(set_id)
            spans = evidence_set.get("spans")
            if not isinstance(spans, list) or not spans:
                raise ValueError(f"evidence set has no spans for {key}")
            span_keys = set()
            for span in spans:
                if not isinstance(span, dict):
                    raise ValueError(f"evidence span must be a JSON object for {key}")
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
                role = span.get("role")
                if role is not None and role != "supporting":
                    raise ValueError(f"unsupported span role for {key}")
                span_key = (chunk_index, start, end)
                if span_key in span_keys:
                    raise ValueError(f"duplicate span in evidence set for {key}")
                temporal_role = span.get("temporal_role")
                if key[0] == "Conflict_Resolution":
                    if (not isinstance(temporal_role, str)
                            or temporal_role not in VALID_TEMPORAL_ROLES):
                        raise ValueError(
                            f"FactConsolidation span requires valid temporal_role for {key}"
                        )
                elif temporal_role is not None:
                    raise ValueError(
                        f"temporal_role is only valid for Conflict_Resolution spans: {key}"
                    )
                span_keys.add(span_key)

    return {
        "prepared_questions": len(prepared),
        "annotations": len(annotations),
        "unannotated_questions": len(prepared) - len(annotations),
    }


def _empty_counts():
    return {
        "questions": 0,
        "evidence_set_hits": 0,
        "gold_chunks_retrieved": 0,
        "gold_chunks_total": 0,
        "mrr_sum": 0.0,
    }


def _metric_summary(counts):
    n = counts["questions"]
    return {
        "questions": n,
        "evidence_set_hit_rate": counts["evidence_set_hits"] / n if n else 0.0,
        "gold_chunk_recall": (
            counts["gold_chunks_retrieved"] / counts["gold_chunks_total"]
            if counts["gold_chunks_total"] else 0.0
        ),
        "evidence_set_mrr": counts["mrr_sum"] / n if n else 0.0,
    }


def score_evidence(
    prepared_rows, annotations, rankings, ks=(1, 5, 10),
    dataset_revision=PINNED_DATASET_REVISION,
):
    """Score top-K rankings against annotated sufficient evidence sets."""
    if not isinstance(prepared_rows, (list, tuple)):
        raise ValueError("prepared_rows must be a list or tuple")
    if not isinstance(annotations, (list, tuple)):
        raise ValueError("annotations must be a list or tuple")
    if not isinstance(rankings, (list, tuple)):
        raise ValueError("rankings must be a list or tuple")
    annotation_coverage = validate_annotations(
        prepared_rows, annotations, dataset_revision=dataset_revision
    )
    if (not isinstance(ks, (list, tuple)) or not ks
            or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks)):
        raise ValueError("ks must be a non-empty list or tuple of positive integers")
    if len(set(ks)) != len(ks):
        raise ValueError("ks must not contain duplicate cutoffs")
    prepared = build_prepared_index(prepared_rows)
    ranking_map = {}
    for ranking in rankings:
        if not isinstance(ranking, dict):
            raise ValueError("ranking must be a JSON object")
        key = _identity(ranking)
        if ranking.get("dataset_revision") != dataset_revision:
            raise ValueError(f"ranking dataset_revision mismatch for {key}")
        condition = ranking.get("condition")
        indices = ranking.get("ranked_chunk_indices")
        if key not in prepared:
            raise ValueError(f"ranking does not match a prepared QA pair: {key}")
        if (not isinstance(condition, str) or not condition.strip()
                or condition != condition.strip()):
            raise ValueError("ranking condition must be a trimmed, non-empty string")
        if not isinstance(indices, list):
            raise ValueError(f"ranked_chunk_indices must be a list for {key}")
        chunk_count = len(prepared[key][0]["chunks"])
        if (
            any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < chunk_count
                for i in indices)
            or len(indices) != len(set(indices))
        ):
            raise ValueError(f"invalid or duplicate ranked chunk index for {key}")
        rank_key = (key, condition)
        if rank_key in ranking_map:
            raise ValueError(f"duplicate ranking condition for {key}: {condition}")
        ranking_map[rank_key] = indices

    totals = defaultdict(lambda: defaultdict(_empty_counts))
    subgroup_totals = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(lambda: defaultdict(_empty_counts))
        )
    )
    answerable = [row for row in annotations if row["annotation_status"] == "answerable"]
    answerable_keys = {_identity(row) for row in answerable}
    conditions = sorted({condition for _, condition in ranking_map})
    if answerable and not conditions:
        raise ValueError("at least one ranking condition is required for answerable annotations")
    unexpected_ranking_keys = {key for key, _ in ranking_map} - answerable_keys
    if unexpected_ranking_keys:
        raise ValueError("rankings include questions without answerable annotations")

    for annotation in answerable:
        key = _identity(annotation)
        context = prepared[key][0]
        source = str(context.get("source", "unknown"))
        context_size = str(context.get("chunk_size", "unspecified"))
        for condition in conditions:
            ranked = ranking_map.get((key, condition))
            if ranked is None:
                raise ValueError(
                    f"missing ranking for annotated QA and condition: {key}, {condition}"
                )
            ranks = {chunk_index: rank + 1 for rank, chunk_index in enumerate(ranked)}
            distinct_gold = {
                span["chunk_index"]
                for evidence_set in annotation["evidence_sets"]
                for span in evidence_set["spans"]
            }
            for k in ks:
                bucket = totals[condition][k]
                subgroup = subgroup_totals[source][context_size][condition][k]
                bucket["questions"] += 1
                subgroup["questions"] += 1
                retrieved = len(distinct_gold & set(ranked[:k]))
                gold_total = len(distinct_gold)
                bucket["gold_chunks_retrieved"] += retrieved
                subgroup["gold_chunks_retrieved"] += retrieved
                bucket["gold_chunks_total"] += gold_total
                subgroup["gold_chunks_total"] += gold_total

                complete_ranks = []
                for evidence_set in annotation["evidence_sets"]:
                    required = {span["chunk_index"] for span in evidence_set["spans"]}
                    if required and required.issubset(ranks) and all(ranks[i] <= k for i in required):
                        complete_ranks.append(max(ranks[i] for i in required))
                if complete_ranks:
                    reciprocal_rank = 1.0 / min(complete_ranks)
                    bucket["evidence_set_hits"] += 1
                    subgroup["evidence_set_hits"] += 1
                    bucket["mrr_sum"] += reciprocal_rank
                    subgroup["mrr_sum"] += reciprocal_rank

    report = {
        "dataset_revision": dataset_revision,
        "annotation_coverage": annotation_coverage,
        "metric_note": "aggregate evidence retrieval metrics; not answer accuracy",
        "temporal_role_analysis": (
            {
                "status": "not_implemented",
                "note": (
                    "Temporal roles are schema-validated but are not used to stratify "
                    "current-state versus history-question retrieval metrics."
                ),
            }
            if any(row["split"] == "Conflict_Resolution" for row in annotations)
            else {"status": "not_applicable"}
        ),
        "answerable_questions": len(answerable),
        "non_answerable_status_counts": {
            status: sum(row["annotation_status"] == status for row in annotations)
            for status in sorted(VALID_STATUSES - {"answerable"})
        },
        "conditions": {},
        "source_context_size_subgroups": {},
    }
    for condition, by_k in sorted(totals.items()):
        report["conditions"][condition] = {
            f"top_{k}": _metric_summary(counts)
            for k, counts in sorted(by_k.items())
        }
    for source, by_size in sorted(subgroup_totals.items()):
        report["source_context_size_subgroups"][source] = {}
        for context_size, by_condition in sorted(by_size.items()):
            report["source_context_size_subgroups"][source][context_size] = {}
            for condition, by_k in sorted(by_condition.items()):
                report["source_context_size_subgroups"][source][context_size][condition] = {
                    f"top_{k}": _metric_summary(counts)
                    for k, counts in sorted(by_k.items())
                }
    return report


def read_jsonl_with_sha256(path):
    """Parse JSONL and hash the exact bytes consumed from one open file."""
    rows = []
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            digest.update(raw_line)
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid UTF-8") from exc
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
    return rows, digest.hexdigest()


def read_jsonl(path):
    return read_jsonl_with_sha256(path)[0]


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
    parser.add_argument("--prepared", required=True, help="local prepared JSONL")
    parser.add_argument("--annotations", required=True, help="local annotation JSONL")
    parser.add_argument("--rankings", help="local ranking JSONL; omit for validation only")
    parser.add_argument("--dataset-revision", default=PINNED_DATASET_REVISION)
    parser.add_argument("--output", required=True, help="aggregate JSON report")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace the aggregate report")
    args = parser.parse_args()
    input_paths = {
        "prepared input": args.prepared,
        # The adjacent provenance manifest is consumed below and must not be
        # replaceable by the aggregate report.
        "prepared provenance manifest": str(args.prepared) + ".manifest.json",
        "annotation input": args.annotations,
    }
    if args.rankings:
        input_paths["ranking input"] = args.rankings
    try:
        validate_distinct_output_paths(
            input_paths, {"report output": args.output}, overwrite=args.overwrite
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    prepared, prepared_digest = read_jsonl_with_sha256(args.prepared)
    manifest_path = Path(str(args.prepared) + ".manifest.json")
    try:
        manifest_payload = manifest_path.read_bytes()
    except OSError as exc:
        parser.error(f"prepared dataset manifest is unreadable: {exc}")
    prepared_manifest = verify_prepared_manifest(
        args.prepared, prepared_digest=prepared_digest,
        manifest_payload=manifest_payload,
    )
    validate_dataset_revision(prepared_manifest, args.dataset_revision)
    context_count, question_count = _prepared_manifest_counts(prepared)
    for field, value in (
        ("prepared_contexts", context_count),
        ("prepared_questions", question_count),
    ):
        expected = prepared_manifest.get(field)
        if (isinstance(expected, bool) or not isinstance(expected, int)
                or expected < 0 or expected != value):
            raise ValueError(
                f"prepared dataset {field} does not match its provenance manifest"
            )
    annotations, annotations_digest = read_jsonl_with_sha256(args.annotations)
    rankings_digest = None
    if args.rankings:
        rankings, rankings_digest = read_jsonl_with_sha256(args.rankings)
        report = score_evidence(
            prepared, annotations, rankings,
            dataset_revision=args.dataset_revision,
        )
    else:
        report = {
            "validation": validate_annotations(
                prepared, annotations, dataset_revision=args.dataset_revision
            )
        }
    report["reproducibility"] = {
        "dataset_id": prepared_manifest["dataset_id"],
        "dataset_revision": prepared_manifest["dataset_revision"],
        "prepared_split": prepared_manifest["split"],
        "prepared_jsonl_sha256": prepared_digest,
        "prepared_manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
        "annotations_jsonl_sha256": annotations_digest,
        "rankings_jsonl_sha256": rankings_digest,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_private_json(destination, report, overwrite=args.overwrite)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
