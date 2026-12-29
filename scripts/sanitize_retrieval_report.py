"""Create aggregate-only copies of retrieval reports for CI artifact upload.

Top-level row arrays are replaced with a count-only redaction record.

Detailed benchmark outputs can contain questions, dialogue snippets, IDs, or
per-example rankings. This script recursively removes example-level payloads
while retaining aggregate metrics and protocol metadata.
"""
import argparse
import json
import io
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AGGREGATE_MEMORY_METRIC_KEYS = {
    "correct",
    "total",
    "exact_contains_accuracy",
    "mean_token_f1",
    "mean_nll",
    "mean_perplexity",
    "total_scored_tokens",
}

SAFE_CONTAINER_KEYS = {
    "metrics", "summary", "protocol", "bm25_parameter_sweep", "default",
    "metrics_by_type", "aggregate", "counts_by_type", "condition_metrics",
    "build", "by_question_type", "retrieval_bm25", "retrieval_jaccard",
    "retrieval_rrf_bm25_jaccard", "retrieval_bm25_stopword_ablation",
    "retrieval_bm25_selective_stopword_ablation",
    "results_by_condition", "by_split", "by_source", "by_category",
    "configuration", "config", "parameters", "retrieval", "evaluation",
}
SAFE_LABEL_KEYS = {
    "no_memory", "memory_plus_review", "relevant_memory", "irrelevant_memory",
    "single_hop", "multi_hop", "bm25", "lexical", "semantic", "hybrid",
    "oracle", "ltm_lexical_store", "ltm_extracted_memory", "default",
    "accurate_retrieval", "conflict_resolution", "eventqa",
    "knowledge-update", "multi-session", "single-session-assistant",
    "single-session-preference", "single-session-user", "temporal-reasoning",
}
SAFE_ENUM_METADATA = {
    "benchmark": {"memoryagentbench", "locomo", "pragma", "longmemeval"},
    "dataset": {"memoryagentbench", "locomo", "pragma", "longmemeval", "wikitext-2"},
    "retrieval_unit": {"turn", "session", "memory", "chunk"},
    "retrieval_mode": {"lexical", "semantic", "hybrid", "bm25", "dense"},
    "condition": SAFE_LABEL_KEYS,
    "method": SAFE_LABEL_KEYS,
    "split": {"train", "validation", "valid", "test", "dev"},
    "source": {"memoryagentbench", "locomo", "pragma", "longmemeval", "wikitext-2"},
    "artifact_type": {"aggregate-only-redacted", "retrieval-report", "evaluation-report"},
}
SAFE_REVISION_PATTERN = re.compile(r"^[0-9a-f]{7,64}$")
SAFE_PROTOCOL_PATTERN = re.compile(r"^v?[0-9]+(?:[.][0-9]+){0,2}$")
SAFE_BOOLEAN_KEYS = {
    "complete", "verified", "partial", "is_aggregate",
    "turn_level_has_answer_is_primary",
    "session_level_annotations_are_diagnostic_only",
    "future_dated_sessions_retained",
    "duplicate_session_ids_preserved_by_occurrence_index",
}
SAFE_NUMERIC_KEYS = {
    "correct", "total", "exact_contains_accuracy", "mean_token_f1",
    "mean_nll", "mean_perplexity", "total_scored_tokens", "k", "top_k",
    "seed", "steps", "epochs", "batch_size", "questions_scored",
    "contexts_scored", "unannotated_questions", "prepared_questions",
    "annotated_questions", "questions", "total_questions", "answerable_questions",
    "abstention_questions", "eligible_questions", "skipped_questions", "turns_total",
    "gold_evidence_turns", "duplicate_session_id_occurrences",
    "questions_with_duplicate_session_ids", "session_level_annotation_mismatch_questions",
    "answer_session_ids_without_turn_labels", "turn_label_sessions_missing_from_answer_session_ids",
    "questions_with_future_session_dates", "future_dated_session_occurrences",
    "future_dated_labeled_evidence_turns",
}
METRIC_KEY_PATTERN = re.compile(
    r"^(?:mean_|median_|std_|min_|max_|total_|count_|coverage_|"
    r"hit_at_\d+|precision(?:_at_\d+|_at_k)?|recall(?:_at_\d+|_at_k)?|"
    r"f1(?:_at_\d+|_at_k)?|mrr|map|ndcg(?:_at_\d+|_at_k)?|"
    r"hit_rate|exact_match(?:_accuracy)?|accuracy|perplexity|nll|score)$"
)


PRIVATE_KEYS = {
    "question", "questions", "question_id", "question_ids", "case_id", "case_ids",
    "example_id", "example_ids", "fact_cluster_id", "fact_cluster_ids",
    "sample_id", "record_id",
    "text", "content", "turn_id", "turn_ids", "session_id", "session_ids",
    "answer_session_ids", "per_question", "per_case", "per_example", "per_record", "per_item", "per_sample",
    "results", "hypotheses",
    "worst_examples", "bm25_failure_analysis", "top_ranked_turns",
    "first_relevant_rank_by_question",
    "gold_turns", "cases", "predictions", "snippet", "prompt", "draft",
    "context", "contexts", "conversation", "conversations", "memory_text",
    "retrieved_memory", "retrieved_memories",
    "relevant_memory", "relevant_memories",
    "irrelevant_memory", "irrelevant_memories",
    "memory", "memories", "answer", "expected_answer", "prediction",
    "hypothesis", "generated_text", "input_text", "raw_text",
}


def _is_finite_number(value):
    """Return False for non-finite floats and integers too large for float conversion."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def aggregate_only(value, key=None):
    """Keep only allowlisted aggregate structures and scalar metadata."""
    if isinstance(value, dict):
        safe = {}
        for raw_key, item in value.items():
            if not isinstance(raw_key, str):
                continue
            normalized_key = raw_key.lower()
            # The memory condition is safe only as a narrowly allowlisted set
            # of numeric aggregate metrics; never recurse into arbitrary fields.
            if normalized_key == "memory" and isinstance(item, dict):
                metrics = {
                    metric_key: metric_value
                    for metric_key, metric_value in item.items()
                    if metric_key in AGGREGATE_MEMORY_METRIC_KEYS
                    and _is_finite_number(metric_value)
                }
                if metrics:
                    safe["relevant_memory"] = metrics
                continue
            if (
                (normalized_key in PRIVATE_KEYS and not (
                    normalized_key == "questions" and _is_finite_number(item)
                ))
                or normalized_key.endswith("_examples")
                or normalized_key.endswith("_cases")
                or normalized_key.endswith("_by_question")
            ):
                continue
            if isinstance(item, dict):
                if normalized_key in SAFE_CONTAINER_KEYS or normalized_key in SAFE_LABEL_KEYS:
                    child = aggregate_only(item, normalized_key)
                    if child:
                        safe[raw_key] = child
                continue
            if isinstance(item, list):
                if normalized_key in SAFE_CONTAINER_KEYS:
                    child = [
                        aggregate_only(entry, normalized_key)
                        for entry in item if isinstance(entry, (dict, list))
                    ]
                    if child:
                        safe[raw_key] = child
                continue
            if isinstance(item, bool):
                if normalized_key in SAFE_BOOLEAN_KEYS:
                    safe[raw_key] = item
                continue
            if isinstance(item, (int, float)):
                if (
                    (normalized_key in SAFE_NUMERIC_KEYS
                     or METRIC_KEY_PATTERN.fullmatch(normalized_key))
                    and _is_finite_number(item)
                ):
                    safe[raw_key] = item
                continue
            if isinstance(item, str):
                normalized_value = item.strip().lower()
                allowed_values = SAFE_ENUM_METADATA.get(normalized_key)
                if allowed_values is not None and normalized_value in allowed_values:
                    safe[raw_key] = normalized_value
                elif (
                    normalized_key == "dataset_revision"
                    and SAFE_REVISION_PATTERN.fullmatch(normalized_value)
                ):
                    safe[raw_key] = normalized_value
                elif (
                    normalized_key == "protocol_version"
                    and SAFE_PROTOCOL_PATTERN.fullmatch(normalized_value)
                ):
                    safe[raw_key] = normalized_value
        return safe
    if isinstance(value, list):
        return [
            aggregate_only(item, key)
            for item in value if isinstance(item, (dict, list))
        ]
    return {}



def sanitize_document(value):
    """Return a safe aggregate object; top-level record arrays are redacted wholesale."""
    if isinstance(value, dict):
        return aggregate_only(value)
    if isinstance(value, list):
        return {
            "artifact_type": "aggregate-only-redacted",
            "redacted_top_level_record_count": len(value),
        }
    return {
        "artifact_type": "aggregate-only-redacted",
        "redacted_top_level_value_type": type(value).__name__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="allow replacing an existing sanitized report",
    )
    args = parser.parse_args()
    source = Path(args.input).expanduser()
    destination = Path(args.output).expanduser()
    from src.ltm.secure_io import (
        open_private_read, validate_distinct_output_paths, write_private_text,
    )
    try:
        validate_distinct_output_paths(
            {"input": source}, {"output": destination},
            overwrite=args.overwrite,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    try:
        with open_private_read(source, "retrieval report") as binary_handle:
            with io.TextIOWrapper(binary_handle, encoding="utf-8") as handle:
                report = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        parser.error(f"cannot read valid UTF-8 JSON input: {exc}")
    safe = sanitize_document(report)
    write_private_text(destination, json.dumps(safe, indent=2, sort_keys=True) + "\n", overwrite=args.overwrite)
    print("Sanitized aggregate-only report written.")


if __name__ == "__main__":
    main()
