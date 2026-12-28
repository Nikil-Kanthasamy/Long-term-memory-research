"""Offline error analysis for answer-length-free joint-span evaluation JSONs."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import open_private_read, read_private_bytes, validate_distinct_output_paths, write_private_json
from statistics import mean


def load_jsonl(path):
    rows = []
    with open_private_read(path, "TinyLM error JSONL") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.decode("utf-8")
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number}: expected an object")
            rows.append(row)
    return rows


def gold_span(case, block_size):
    """Return gold byte offsets in the same answer-independent retained memory."""
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not isinstance(case, dict):
        raise ValueError("evaluation case must be a JSON object")
    memories = case.get("memories")
    if (not isinstance(memories, list) or not memories
            or not isinstance(memories[0], str) or not memories[0]):
        raise ValueError(f"{case.get('id')}: missing or invalid first memory")
    question = case.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{case.get('id')}: question must be a non-empty string")
    expected_answer = case.get("expected_answer")
    if not isinstance(expected_answer, str):
        raise ValueError(f"{case.get('id')}: expected_answer must be a string")
    memory_bytes = memories[0].encode("utf-8")
    question_suffix = f"\nQ:{question}\nA:".encode("utf-8")
    memory_budget = block_size - 2 - len(question_suffix)
    if memory_budget < 0:
        raise ValueError(f"{case.get('id')}: question exceeds context")
    retained = memory_bytes[:memory_budget]
    answer = expected_answer.encode("utf-8")
    if not answer:
        raise ValueError(f"{case.get('id')}: expected answer cannot be empty")
    start = retained.find(answer)
    if start < 0:
        return None
    return start, start + len(answer) - 1, len(answer)


def summarize(rows):
    if not rows:
        return {"examples": 0}
    return {
        "examples": len(rows),
        "exact_span_accuracy": mean(row["exact"] for row in rows),
        "joint_start_boundary_accuracy": mean(row["start_error"] == 0 for row in rows),
        "joint_end_boundary_accuracy": mean(row["end_error"] == 0 for row in rows),
        "mean_absolute_start_error_bytes": mean(row["abs_start_error"] for row in rows),
        "mean_absolute_end_error_bytes": mean(row["abs_end_error"] for row in rows),
        "mean_signed_start_error_bytes": mean(row["start_error"] for row in rows),
        "fraction_start_too_early": mean(row["start_error"] < 0 for row in rows),
        "fraction_start_too_late": mean(row["start_error"] > 0 for row in rows),
        "mean_predicted_span_length_error_bytes": mean(row["length_error"] for row in rows),
        "fraction_predicted_span_too_long": mean(row["length_error"] > 0 for row in rows),
        "fraction_predicted_span_too_short": mean(row["length_error"] < 0 for row in rows),
    }


def analyze(cases, result_paths, block_size):
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not isinstance(cases, list):
        raise ValueError("evaluation cases must be a list")
    case_by_id = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"evaluation case {index} must be a JSON object")
        case_id = case.get("id")
        if (not isinstance(case_id, str) or not case_id.strip()
                or case_id != case_id.strip()):
            raise ValueError(f"evaluation case {index} id must be a trimmed, non-empty string")
        if case_id in case_by_id:
            raise ValueError("evaluation case IDs must be unique")
        case_by_id[case_id] = case
    output = {"block_size": block_size, "seeds": {}, "pooled_across_seeds": {}}
    pooled = []
    for path in result_paths:
        payload = json.loads(read_private_bytes(path, "TinyLM error report").decode("utf-8"))
        metrics = payload["after_joint_span_supervision"]
        seed_rows = []
        seen_case_ids = set()
        for prediction in metrics["per_case"]:
            case_id = prediction["case_id"]
            if case_id not in case_by_id:
                raise ValueError(f"{path}: unknown case ID {case_id}")
            if case_id in seen_case_ids:
                raise ValueError(f"{path}: duplicate prediction for case ID {case_id}")
            seen_case_ids.add(case_id)
            span = gold_span(case_by_id[case_id], block_size)
            if span is None:
                raise ValueError(f"{path}: {case_id} has no answer in retained memory")
            gold_start, gold_end, gold_width = span
            predicted_start = prediction["predicted_start"]
            predicted_end = prediction["predicted_end_inclusive"]
            if type(predicted_start) is not int or type(predicted_end) is not int:
                raise ValueError(f"{path}: {case_id} has non-integer predicted offsets")
            retained_memory_bytes = len(
                (case_by_id[case_id].get("memories") or [None])[0].encode("utf-8")
            )
            question_suffix_bytes = len(
                f"\nQ:{case_by_id[case_id]['question']}\nA:".encode("utf-8")
            )
            retained_limit = min(retained_memory_bytes, max(0, block_size - 2 - question_suffix_bytes))
            if predicted_start < 0 or predicted_end < predicted_start or predicted_end >= retained_limit:
                raise ValueError(
                    f"{path}: {case_id} predicted span [{predicted_start}, {predicted_end}] "
                    f"is outside retained memory length {retained_limit}"
                )
            start_error = predicted_start - gold_start
            end_error = predicted_end - gold_end
            row = {
                "case_id": case_id,
                "gold_width_bytes": gold_width,
                "predicted_width_bytes": predicted_end - predicted_start + 1,
                "start_error": start_error,
                "end_error": end_error,
                "abs_start_error": abs(start_error),
                "abs_end_error": abs(end_error),
                "length_error": (predicted_end - predicted_start + 1) - gold_width,
                "exact": predicted_start == gold_start and predicted_end == gold_end,
            }
            seed_rows.append(row)
        expected_case_ids = {
            case_id for case_id, case in case_by_id.items()
            if gold_span(case, block_size) is not None
        }
        missing_case_ids = expected_case_ids - seen_case_ids
        if missing_case_ids:
            preview = ", ".join(sorted(missing_case_ids)[:5])
            raise ValueError(
                f"{path}: missing {len(missing_case_ids)} eligible predictions"
                + (f" (for example: {preview})" if preview else "")
            )
        seed = Path(path).stem
        output["seeds"][seed] = summarize(seed_rows)
        pooled.extend(seed_rows)

    buckets = {"1-4": [], "5-10": [], "11+": []}
    for row in pooled:
        width = row["gold_width_bytes"]
        key = "1-4" if width <= 4 else "5-10" if width <= 10 else "11+"
        buckets[key].append(row)
    output["pooled_across_seeds"] = summarize(pooled)
    output["per_case_pooled"] = pooled
    output["pooled_by_gold_answer_bytes"] = {
        key: summarize(rows) for key, rows in buckets.items()
    }
    output["warning"] = (
        "Pooled rows reuse the same evaluation cases across seeds and may include "
        "paraphrase variants from the same fact cluster; they are not independent samples."
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, help="Unseen-facts evaluation JSONL")
    parser.add_argument("--seed-results", nargs="+", required=True, help="Per-seed evaluation JSON files")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--output", default="joint-span-error-analysis.json")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace the analysis report")
    args = parser.parse_args()
    if args.block_size < 1:
        parser.error("--block-size must be a positive integer")
    input_paths = {"evaluation cases": args.cases}
    input_paths.update({f"seed result {i}": path for i, path in enumerate(args.seed_results)})
    try:
        validate_distinct_output_paths(
            input_paths, {"analysis report": args.output}, overwrite=args.overwrite
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    report = analyze(load_jsonl(args.cases), args.seed_results, args.block_size)
    write_private_json(args.output, report, overwrite=args.overwrite)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
