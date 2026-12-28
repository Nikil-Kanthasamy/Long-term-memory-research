"""Compute aggregate inter-annotator agreement for local MemoryAgentBench labels.

Benchmark text and per-question identities remain local. The output contains
aggregate counts and agreement statistics only.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evaluate_memoryagentbench_evidence import (  # noqa: E402
    PINNED_DATASET_REVISION,
    _identity,
    read_jsonl,
    read_jsonl_with_sha256,
    verify_prepared_manifest,
    validate_dataset_revision,
    validate_annotations,
    build_prepared_index,
)
from src.ltm.secure_io import (  # noqa: E402
    read_private_bytes, validate_distinct_output_paths,
    write_private_json,
)


def _reviewer_metadata(rows, label):
    if not rows:
        raise ValueError(f"{label} annotation file is empty")
    annotators = set()
    guidelines = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} annotation must be a JSON object")
        annotator = row.get("annotator_id")
        guideline = row.get("guideline_version")
        if (not isinstance(annotator, str) or not annotator.strip()
                or annotator != annotator.strip()):
            raise ValueError(
                f"{label} annotator_id must be a trimmed, non-empty string"
            )
        if (not isinstance(guideline, str) or not guideline.strip()
                or guideline != guideline.strip()):
            raise ValueError(
                f"{label} guideline_version must be a trimmed, non-empty string"
            )
        annotators.add(annotator)
        guidelines.add(guideline)
    if len(annotators) != 1:
        raise ValueError(f"{label} file must contain exactly one annotator_id")
    if len(guidelines) != 1:
        raise ValueError(f"{label} file must use exactly one guideline_version")
    return next(iter(annotators)), next(iter(guidelines))


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def _interval_length(intervals):
    return sum(end - start for start, end in intervals)


def _interval_intersection_length(left, right):
    i = j = total = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start < end:
            total += end - start
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def _span_keys(annotation):
    return {
        (span["chunk_index"], span["start_char"], span["end_char"])
        for evidence_set in annotation["evidence_sets"]
        for span in evidence_set["spans"]
    }


def _evidence_set_signature(annotation):
    return frozenset(
        frozenset(
            (
                span["chunk_index"],
                span["start_char"],
                span["end_char"],
                span.get("temporal_role"),
            )
            for span in evidence_set["spans"]
        )
        for evidence_set in annotation["evidence_sets"]
    )


def _intervals_by_chunk(annotation):
    by_chunk = {}
    for chunk_index, start, end in _span_keys(annotation):
        by_chunk.setdefault(chunk_index, []).append((start, end))
    return {key: _merge_intervals(value) for key, value in by_chunk.items()}


def _character_interval_iou(left_annotation, right_annotation):
    left = _intervals_by_chunk(left_annotation)
    right = _intervals_by_chunk(right_annotation)
    chunks = set(left) | set(right)
    intersection = 0
    union = 0
    for chunk in chunks:
        a = left.get(chunk, [])
        b = right.get(chunk, [])
        intersection += _interval_intersection_length(a, b)
        union += _interval_length(a) + _interval_length(b)
        union -= _interval_intersection_length(a, b)
    return intersection / union if union else 1.0


def _cohen_kappa_binary(left_labels, right_labels):
    n = len(left_labels)
    if not n:
        return None
    left_yes = sum(left_labels)
    right_yes = sum(right_labels)
    both_yes = sum(a and b for a, b in zip(left_labels, right_labels))
    both_no = sum(not a and not b for a, b in zip(left_labels, right_labels))
    observed = (both_yes + both_no) / n
    expected = (
        left_yes * right_yes
        + (n - left_yes) * (n - right_yes)
    ) / (n * n)
    if expected == 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def analyze_agreement(
    prepared_rows,
    annotator_a_rows,
    annotator_b_rows,
    dataset_revision=PINNED_DATASET_REVISION,
    allow_partial_coverage=False,
):
    """Validate independent annotations and report coverage against all prepared questions."""
    if not isinstance(prepared_rows, (list, tuple)):
        raise ValueError("prepared_rows must be a list or tuple")
    if not isinstance(annotator_a_rows, (list, tuple)):
        raise ValueError("annotator_a_rows must be a list or tuple")
    if not isinstance(annotator_b_rows, (list, tuple)):
        raise ValueError("annotator_b_rows must be a list or tuple")
    if not isinstance(allow_partial_coverage, bool):
        raise ValueError("allow_partial_coverage must be a boolean")
    annotator_a, guideline_a = _reviewer_metadata(annotator_a_rows, "annotator A")
    annotator_b, guideline_b = _reviewer_metadata(annotator_b_rows, "annotator B")
    if annotator_a == annotator_b:
        raise ValueError("independent annotation files must have different annotator IDs")
    if guideline_a != guideline_b:
        raise ValueError("annotators must use the same guideline_version")

    validate_annotations(prepared_rows, annotator_a_rows, dataset_revision)
    validate_annotations(prepared_rows, annotator_b_rows, dataset_revision)
    a_by_key = {_identity(row): row for row in annotator_a_rows}
    b_by_key = {_identity(row): row for row in annotator_b_rows}
    if a_by_key.keys() != b_by_key.keys():
        raise ValueError("annotators must label exactly the same QA identities")

    prepared_keys = set(build_prepared_index(prepared_rows))
    annotated_keys = set(a_by_key)
    unannotated_keys = prepared_keys - annotated_keys
    if unannotated_keys and not allow_partial_coverage:
        raise ValueError(
            "annotators must cover every prepared QA identity; "
            "use allow_partial_coverage only for explicitly partial pilot analysis"
        )
    keys = sorted(a_by_key)
    unresolved = [
        key for key in keys
        if "needs_adjudication" in (
            a_by_key[key]["annotation_status"],
            b_by_key[key]["annotation_status"],
        )
    ]
    resolved = [key for key in keys if key not in set(unresolved)]

    answerability_a = [
        a_by_key[key]["annotation_status"] == "answerable" for key in resolved
    ]
    answerability_b = [
        b_by_key[key]["annotation_status"] == "answerable" for key in resolved
    ]
    answerability_agreement = (
        sum(a == b for a, b in zip(answerability_a, answerability_b)) / len(resolved)
        if resolved else None
    )
    status_agreement = (
        sum(
            a_by_key[key]["annotation_status"] == b_by_key[key]["annotation_status"]
            for key in resolved
        ) / len(resolved)
        if resolved else None
    )

    both_answerable = [
        key for key in keys
        if a_by_key[key]["annotation_status"] == "answerable"
        and b_by_key[key]["annotation_status"] == "answerable"
    ]
    span_exact = [
        _span_keys(a_by_key[key]) == _span_keys(b_by_key[key])
        for key in both_answerable
    ]
    evidence_set_exact = [
        _evidence_set_signature(a_by_key[key])
        == _evidence_set_signature(b_by_key[key])
        for key in both_answerable
    ]
    interval_ious = [
        _character_interval_iou(a_by_key[key], b_by_key[key]) for key in both_answerable
    ]

    status_counts = Counter()
    for key in resolved:
        pair = (
            a_by_key[key]["annotation_status"],
            b_by_key[key]["annotation_status"],
        )
        status_counts["|".join(pair)] += 1

    return {
        "dataset_revision": dataset_revision,
        "guideline_version": guideline_a,
        "prepared_questions": len(prepared_keys),
        "questions_labeled_by_both": len(keys),
        "unannotated_questions": len(unannotated_keys),
        "annotation_coverage_fraction": (
            len(keys) / len(prepared_keys) if prepared_keys else 0.0
        ),
        "partial_coverage_allowed": bool(allow_partial_coverage),
        "resolved_questions": len(resolved),
        "pairs_requiring_adjudication": len(unresolved),
        "answerability": {
            "exact_agreement": answerability_agreement,
            "cohen_kappa": _cohen_kappa_binary(answerability_a, answerability_b),
            "resolved_questions": len(resolved),
        },
        "annotation_status": {
            "exact_agreement": status_agreement,
            "resolved_questions": len(resolved),
            "pair_counts": dict(sorted(status_counts.items())),
        },
        "evidence_spans": {
            "questions_answerable_by_both": len(both_answerable),
            "exact_span_set_agreement": (
                sum(span_exact) / len(span_exact) if span_exact else None
            ),
            "exact_evidence_set_structure_agreement": (
                sum(evidence_set_exact) / len(evidence_set_exact)
                if evidence_set_exact else None
            ),
            "mean_character_interval_iou": (
                sum(interval_ious) / len(interval_ious) if interval_ious else None
            ),
        },
        "interpretation_note": (
            "Aggregate agreement only. Answerability metrics exclude pairs where "
            "either annotator selected needs_adjudication. Span metrics compare "
            "the union of annotated character intervals for questions both marked "
            "answerable; they do not measure answer correctness or retrieval quality."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared", required=True,
        help="local prepared JSONL with its adjacent .manifest.json provenance file",
    )
    parser.add_argument("--annotator-a", required=True, help="local JSONL for reviewer A")
    parser.add_argument("--annotator-b", required=True, help="local JSONL for reviewer B")
    parser.add_argument("--dataset-revision", default=PINNED_DATASET_REVISION)
    parser.add_argument("--output", required=True, help="aggregate JSON report")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="allow replacing an existing output report",
    )
    parser.add_argument(
        "--allow-partial-coverage", action="store_true",
        help="explicitly allow pilot agreement on a subset of prepared QA identities",
    )
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {
                "prepared": args.prepared,
                "prepared provenance manifest": str(args.prepared) + ".manifest.json",
                "annotator_a": args.annotator_a,
                "annotator_b": args.annotator_b,
            },
            {"report": args.output},
            overwrite=args.overwrite,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))

    try:
        prepared, prepared_digest = read_jsonl_with_sha256(args.prepared)
    except (OSError, ValueError) as exc:
        parser.error(f"prepared JSONL is unreadable: {exc}")
    try:
        manifest_payload = read_private_bytes(Path(str(args.prepared) + ".manifest.json"), "prepared manifest")
    except OSError as exc:
        parser.error(f"prepared dataset manifest is unreadable: {exc}")
    prepared_manifest = verify_prepared_manifest(
        args.prepared, prepared_digest=prepared_digest,
        manifest_payload=manifest_payload,
    )
    dataset_revision = validate_dataset_revision(
        prepared_manifest, args.dataset_revision
    )
    try:
        annotations_a, annotations_a_digest = read_jsonl_with_sha256(args.annotator_a)
        annotations_b, annotations_b_digest = read_jsonl_with_sha256(args.annotator_b)
    except (OSError, ValueError) as exc:
        parser.error(f"annotator JSONL is unreadable: {exc}")
    report = analyze_agreement(
        prepared, annotations_a, annotations_b,
        dataset_revision=dataset_revision,
        allow_partial_coverage=args.allow_partial_coverage,
    )
    report["reproducibility"] = {
        "dataset_id": prepared_manifest["dataset_id"],
        "dataset_revision": prepared_manifest["dataset_revision"],
        "prepared_split": prepared_manifest["split"],
        "prepared_jsonl_sha256": prepared_digest,
        "prepared_manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
        "annotator_a_jsonl_sha256": annotations_a_digest,
        "annotator_b_jsonl_sha256": annotations_b_digest,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_private_json(destination, report, overwrite=args.overwrite)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
