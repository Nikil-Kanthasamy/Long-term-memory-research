"""Create aggregate-only copies of retrieval reports for CI artifact upload.

Top-level row arrays are replaced with a count-only redaction record.

Detailed benchmark outputs can contain questions, dialogue snippets, IDs, or
per-example rankings. This script recursively removes example-level payloads
while retaining aggregate metrics and protocol metadata.
"""
import argparse
import json
from pathlib import Path

AGGREGATE_MEMORY_METRIC_KEYS = {
    "correct",
    "total",
    "exact_contains_accuracy",
    "mean_token_f1",
    "mean_nll",
    "mean_perplexity",
    "total_scored_tokens",
}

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


def aggregate_only(value):
    if isinstance(value, dict):
        safe = {}
        for key, item in value.items():
            normalized_key = key.lower()
            # "memory" is both a sensitive data-field name and the name of the
            # relevant-memory evaluation condition. Preserve only its structured
            # aggregate metric object, under an unambiguous condition label.
            if normalized_key == "memory" and isinstance(item, dict):
                # Only retain known numeric evaluation fields. Never recurse into
                # arbitrary dictionaries here: a memory record can contain free
                # text or identifying data under otherwise innocuous key names.
                metrics = {
                    metric_key: metric_value
                    for metric_key, metric_value in item.items()
                    if metric_key in AGGREGATE_MEMORY_METRIC_KEYS
                    and isinstance(metric_value, (int, float))
                    and not isinstance(metric_value, bool)
                }
                if metrics:
                    safe["relevant_memory"] = metrics
                continue
            if (
                normalized_key in PRIVATE_KEYS
                or normalized_key.endswith("_examples")
                or normalized_key.endswith("_cases")
                or normalized_key.endswith("_by_question")
            ):
                continue
            safe[key] = aggregate_only(item)
        return safe
    if isinstance(value, list):
        return [aggregate_only(item) for item in value]
    return value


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
    args = parser.parse_args()
    report = json.loads(Path(args.input).read_text(encoding="utf-8"))
    safe = sanitize_document(report)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(safe, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "top_level_fields": sorted(safe)}, indent=2))


if __name__ == "__main__":
    main()
