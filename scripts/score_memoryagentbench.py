"""Score local MemoryAgentBench predictions with official deterministic metrics.

Prediction JSONL fields: split, context_index, question_index, condition, prediction.
Prepared benchmark JSONL and predictions contain benchmark text; keep both local.
The report contains aggregate metrics only and uses context-group bootstrap units.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import string
import tempfile
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import fsync_directory, open_private_read, read_private_bytes, sha256_private_file, validate_distinct_output_paths

ARTICLE_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text):
    """Match MemoryAgentBench's official normalize_answer implementation."""
    text = str(text).lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = ARTICLE_RE.sub(" ", text)
    return " ".join(text.split())


def parse_output(text, answer_prefix="Answer:"):
    """Match the official first-line answer parser."""
    text = str(text)
    match = re.search(
        rf"(?:{re.escape(answer_prefix)})(.*)(?:\n|$)",
        text, flags=re.IGNORECASE,
    )
    if match:
        extracted = match.group(1).strip()
        return re.sub(
            rf"^{re.escape(answer_prefix)}", "", extracted,
            flags=re.IGNORECASE,
        ).strip()
    match = re.search(r"(?:^)(.*)(?:\n|$)", text)
    return match.group(1).strip() if match else None


def _aliases(values):
    """Flatten official string/list/nested-list answer formats without data loss."""
    if isinstance(values, str):
        return [values]
    if not isinstance(values, list):
        raise ValueError("Answer aliases must be a string or a list of strings")
    flattened = []
    pending = list(reversed(values))
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(reversed(value))
        elif isinstance(value, str):
            flattened.append(value)
        else:
            raise ValueError("Answer aliases must contain only strings or nested lists")
    return flattened


def score_prediction(prediction, aliases):
    parsed = parse_output(prediction)
    normalized_prediction = normalize_answer(parsed or "")
    normalized_aliases = [normalize_answer(value) for value in _aliases(aliases)]
    if not normalized_aliases or not any(normalized_aliases):
        raise ValueError(
            "Each question must have at least one non-empty normalized string answer alias"
        )
    normalized_aliases = [alias for alias in normalized_aliases if alias]
    exact = max(normalized_prediction == alias for alias in normalized_aliases)
    substring = max(alias in normalized_prediction for alias in normalized_aliases)
    return {"exact_match": int(exact), "substring_exact_match": int(substring)}


def _read_jsonl_with_sha256(path):
    """Parse JSONL and hash the exact bytes consumed from one open file."""
    rows = []
    digest = hashlib.sha256()
    with open_private_read(path, "benchmark JSONL") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid UTF-8") from exc
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows, digest.hexdigest()


def _read_jsonl(path):
    return _read_jsonl_with_sha256(path)[0]


def _prediction_condition_counts(rows):
    """Validate JSONL prediction row shapes and count their condition labels."""
    counts = {}
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"prediction row {row_number}: expected an object")
        condition = row.get("condition", "unknown")
        if not isinstance(condition, str) or not condition.strip():
            raise ValueError(
                f"prediction row {row_number}: condition must be a non-empty string"
            )
        counts[condition] = counts.get(condition, 0) + 1
    return counts


def _percentile(sorted_values, probability):
    index = min(len(sorted_values) - 1, int(probability * len(sorted_values)))
    return sorted_values[index]


def _cluster_bootstrap(rows, metric, seed, resamples):
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("split"), row["source"], row["context_index"])].append(row[metric])
    cluster_ids = sorted(groups)
    if not cluster_ids:
        return [None, None]
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        selected = [rng.choice(cluster_ids) for _ in cluster_ids]
        values = [value for cluster in selected for value in groups[cluster]]
        samples.append(sum(values) / len(values))
    samples.sort()
    return [_percentile(samples, 0.025), _percentile(samples, 0.975)]


def score(prepared_rows, prediction_rows, seed=20261129, resamples=20000, allow_partial=False, paired_scores_path=None, overwrite=True):
    if not isinstance(prepared_rows, (list, tuple)):
        raise ValueError("prepared_rows must be a list or tuple")
    if not isinstance(prediction_rows, (list, tuple)):
        raise ValueError("prediction_rows must be a list or tuple")
    if not isinstance(allow_partial, bool):
        raise ValueError("allow_partial must be a boolean")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be positive (a positive integer)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    gold = {}
    for context_number, context in enumerate(prepared_rows, start=1):
        if not isinstance(context, dict):
            raise ValueError(f"prepared context {context_number}: expected an object")
        split = context.get("split")
        source = context.get("source")
        context_index = context.get("context_index")
        if not isinstance(split, str) or not split.strip():
            raise ValueError(f"prepared context {context_number}: split must be non-empty text")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"prepared context {context_number}: source must be non-empty text")
        if (isinstance(context_index, bool) or not isinstance(context_index, int)
                or context_index < 0):
            raise ValueError(
                f"prepared context {context_number}: context_index must be a non-negative integer"
            )
        pairs = context.get("qa_pairs")
        if not isinstance(pairs, list):
            raise ValueError(f"prepared context {context_number}: qa_pairs must be a list")
        for question_index, pair in enumerate(pairs):
            if not isinstance(pair, dict) or "answers" not in pair:
                raise ValueError(
                    f"prepared context {context_number} question {question_index + 1}: "
                    "expected an object with answers"
                )
            key = (split, source, context_index, question_index)
            if key in gold:
                raise ValueError(f"Duplicate prepared QA key: {key}")
            gold[key] = {
                "source": source,
                "context_index": context_index,
                "answers": pair["answers"],
            }

    if not gold:
        raise ValueError(
            "prepared benchmark contains no questions; cannot score an empty evaluation"
        )

    predictions = defaultdict(dict)
    token_estimates = defaultdict(list)
    token_estimates_missing = defaultdict(int)
    for row_number, row in enumerate(prediction_rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"prediction row {row_number}: expected an object")
        try:
            split = row["split"]
            context_index = row["context_index"]
            question_index = row["question_index"]
            raw_condition = row["condition"]
            prediction = row["prediction"]
            source = row.get("source")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"prediction row {row_number}: invalid fields") from exc
        if not isinstance(split, str) or not split.strip():
            raise ValueError(
                f"prediction row {row_number}: split must be a non-empty string"
            )
        if (
            isinstance(context_index, bool) or not isinstance(context_index, int)
            or context_index < 0
            or isinstance(question_index, bool) or not isinstance(question_index, int)
            or question_index < 0
        ):
            raise ValueError(
                f"prediction row {row_number}: context_index and question_index "
                "must be non-negative integers"
            )
        candidates = [
            candidate for candidate in gold
            if candidate[0] == split
            and candidate[2] == context_index
            and candidate[3] == question_index
        ]
        if source is None:
            if len(candidates) != 1:
                raise ValueError(
                    f"prediction row {row_number}: source is required when the QA identity "
                    f"is ambiguous across prepared context groups {(split, context_index, question_index)}"
                )
            key = candidates[0]
        else:
            if not isinstance(source, str) or not source.strip():
                raise ValueError(
                    f"prediction row {row_number}: source does not match prepared QA key"
                )
            key = (split, source.strip().lower(), context_index, question_index)
            if key not in gold:
                if candidates:
                    raise ValueError(
                        f"prediction row {row_number}: source does not match prepared QA key {key}"
                    )
                raise ValueError(f"prediction row {row_number}: unknown QA key {key}")
        if (not isinstance(raw_condition, str) or not raw_condition.strip()
                or not isinstance(prediction, str) or not prediction.strip()):
            raise ValueError(f"prediction row {row_number}: condition/prediction invalid")
        condition = raw_condition.strip()
        if condition in predictions[key]:
            raise ValueError(f"prediction row {row_number}: duplicate condition for {key}")
        predictions[key][condition] = prediction
        estimate = row.get("estimated_input_tokens_gpt4o")
        if estimate is None:
            token_estimates_missing[condition] += 1
        elif isinstance(estimate, bool) or not isinstance(estimate, int) or estimate < 0:
            raise ValueError(
                f"prediction row {row_number}: estimated_input_tokens_gpt4o must be a non-negative integer"
            )
        else:
            token_estimates[condition].append(estimate)

    unknown = set(predictions) - set(gold)
    if unknown:
        raise ValueError(f"prediction coverage mismatch: unknown QA keys={len(unknown)}")
    prepared_question_count = len(gold)
    prepared_context_count = len({
        (key[0], value["source"], value["context_index"])
        for key, value in gold.items()
    })
    if allow_partial:
        if not predictions:
            raise ValueError("prediction coverage mismatch: no predictions supplied")
        gold = {key: value for key, value in gold.items() if key in predictions}
    elif set(predictions) != set(gold):
        missing = len(set(gold) - set(predictions))
        raise ValueError(f"prediction coverage mismatch: missing={missing}, extra=0")
    conditions = sorted({condition for row in predictions.values() for condition in row})
    for key, condition_predictions in predictions.items():
        if set(condition_predictions) != set(conditions):
            raise ValueError(f"unpaired conditions for QA key {key}")

    scored = {condition: [] for condition in conditions}
    for key, condition_predictions in predictions.items():
        reference = gold[key]
        for condition, prediction in condition_predictions.items():
            metrics = score_prediction(prediction, reference["answers"])
            scored[condition].append({
                "qa_key": key,
                "split": key[0],
                "source": reference["source"],
                "context_index": reference["context_index"],
                "exact_match": metrics["exact_match"],
                "substring_exact_match": metrics["substring_exact_match"],
            })

    report = {
        "benchmark": "MemoryAgentBench",
        "scoring": "official normalize_answer + first-line parse_output; max over answer aliases",
        "bootstrap_unit": "source/context row; resample context groups with replacement",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "questions_prepared": prepared_question_count,
        "contexts_prepared": prepared_context_count,
        "questions_scored": len(gold),
        "contexts_scored": len({
            (key[0], value["source"], value["context_index"])
            for key, value in gold.items()
        }),
        "coverage_fraction": len(gold) / prepared_question_count if prepared_question_count else 0.0,
        "evaluation_status": "partial" if len(gold) < prepared_question_count else "complete",
        "is_complete_evaluation": len(gold) == prepared_question_count,
        "conditions": {},
        "paired_differences": {},
    }
    for condition, rows in scored.items():
        metrics = {}
        for metric in ("substring_exact_match", "exact_match"):
            metrics[metric] = {
                "mean": sum(row[metric] for row in rows) / len(rows),
                "ci95_context_bootstrap": _cluster_bootstrap(
                    rows, metric, seed, resamples
                ),
            }
        by_source = {}
        for source in sorted({row["source"] for row in rows}):
            subset = [row for row in rows if row["source"] == source]
            by_source[source] = {
                "questions": len(subset),
                "contexts": len({
                    (row["split"], row["source"], row["context_index"])
                    for row in subset
                }),
                **{
                    metric: sum(row[metric] for row in subset) / len(subset)
                    for metric in ("substring_exact_match", "exact_match")
                },
            }
        by_split = {}
        for split in sorted({row["split"] for row in rows}):
            subset = [row for row in rows if row["split"] == split]
            by_split[split] = {
                "questions": len(subset),
                "contexts": len({
                    (row["split"], row["source"], row["context_index"])
                    for row in subset
                }),
            }
        metrics["by_source"] = by_source
        metrics["by_split"] = by_split
        estimates = token_estimates[condition]
        metrics["answer_input_token_estimates_gpt4o"] = {
            "requests_with_estimate": len(estimates),
            "requests_missing_estimate": token_estimates_missing[condition],
            "total_estimated_input_tokens": sum(estimates),
            "mean_estimated_input_tokens": (
                sum(estimates) / len(estimates) if estimates else None
            ),
            "note": "GPT-4o-mini tiktoken proxy estimates for QA prompts only; not Gemini billing tokens and excludes extraction replay.",
        }
        condition_contexts = {
            (row["split"], row["source"], row["context_index"]) for row in rows
        }
        metrics["questions"] = len(rows)
        metrics["contexts"] = len(condition_contexts)
        metrics["question_coverage_fraction"] = (
            len(rows) / prepared_question_count if prepared_question_count else 0.0
        )
        metrics["context_coverage_fraction"] = (
            len(condition_contexts) / prepared_context_count if prepared_context_count else 0.0
        )
        report["conditions"][condition] = metrics

    if len(conditions) >= 2:
        baseline = "oracle" if "oracle" in conditions else conditions[0]
        baseline_map = {row["qa_key"]: row for row in scored[baseline]}
        for condition in conditions:
            if condition == baseline:
                continue
            other_map = {row["qa_key"]: row for row in scored[condition]}
            differences = []
            for key in sorted(baseline_map):
                left = baseline_map[key]
                right = other_map[key]
                differences.append({
                    "split": left["split"],
                    "source": left["source"],
                    "context_index": left["context_index"],
                    "substring_exact_match": right["substring_exact_match"] - left["substring_exact_match"],
                    "exact_match": right["exact_match"] - left["exact_match"],
                })
            paired = {}
            for metric in ("substring_exact_match", "exact_match"):
                paired[metric] = {
                    "mean_difference": sum(row[metric] for row in differences) / len(differences),
                    "ci95_context_bootstrap": _cluster_bootstrap(
                        differences, metric, seed, resamples
                    ),
                }
            report["paired_differences"][f"{condition}_minus_{baseline}"] = paired

    if paired_scores_path is not None:
        def fingerprint(parts):
            encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
            return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

        paired_artifact = {
            "schema_version": 1,
            "artifact_type": "memoryagentbench-paired-question-scores",
            "questions_scored": len(gold),
            "contexts_scored": len({
                (key[0], value["source"], key[2])
                for key, value in gold.items()
            }),
            "conditions": conditions,
            "metrics": ["substring_exact_match", "exact_match"],
            "scores": {},
            "privacy": "Hashed QA and context identifiers plus binary scores only; no benchmark text, answers, or predictions.",
        }
        for condition, rows in scored.items():
            paired_artifact["scores"][condition] = sorted(
                [{
                    "question_id_sha256": fingerprint(list(row["qa_key"])),
                    "cluster_id_sha256": fingerprint([
                        row["split"], row["source"], row["context_index"]
                    ]),
                    "substring_exact_match": row["substring_exact_match"],
                    "exact_match": row["exact_match"],
                } for row in rows],
                key=lambda item: item["question_id_sha256"],
            )
        write_json_atomic(paired_scores_path, paired_artifact, overwrite=overwrite)
        report["paired_scores_artifact"] = {
            "path": Path(paired_scores_path).name,
            "sha256": _sha256_file(paired_scores_path),
            "schema_version": 1,
            "questions_scored": len(gold),
            "contexts_scored": paired_artifact["contexts_scored"],
        }
    return report



def _sha256_file(path):
    digest = hashlib.sha256()
    with open_private_read(path, "benchmark JSONL") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def apply_reader_scope(prepared_rows, reader_manifest):
    """Restrict scoring denominator to the exact context/question scope declared by reader."""
    configuration = reader_manifest.get("configuration") if reader_manifest else None
    if not isinstance(configuration, dict):
        return prepared_rows
    max_contexts = configuration.get("max_contexts")
    limit_per_context = configuration.get("limit_per_context")
    for name, value in (("max_contexts", max_contexts), ("limit_per_context", limit_per_context)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"reader manifest has invalid {name}")
    scoped = []
    for context_index, context in enumerate(prepared_rows[:max_contexts]):
        if not isinstance(context, dict):
            raise ValueError(
                f"prepared context {context_index}: expected an object"
            )
        pairs = context.get("qa_pairs")
        if not isinstance(pairs, list):
            raise ValueError(
                f"prepared context {context_index}: qa_pairs must be a list"
            )
        copy = dict(context)
        copy["qa_pairs"] = pairs[:limit_per_context]
        scoped.append(copy)
    return scoped


def validate_reader_manifest(
    manifest_path, prepared_path, predictions_path, prepared_hash=None,
    prediction_hash=None, reader_manifest_payload=None,
    prepared_manifest_payload=None, prediction_rows=None, prepared_rows=None,
):
    """Fail closed unless a reader manifest binds these exact scoring inputs."""
    manifest_path = Path(manifest_path)
    try:
        raw_reader_manifest = (
            read_private_bytes(manifest_path, "reader manifest")
            if reader_manifest_payload is None else reader_manifest_payload
        )
        manifest = json.loads(raw_reader_manifest.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"reader experiment manifest is unreadable: {exc}") from exc
    if (
        not isinstance(manifest, dict)
        or isinstance(manifest.get("schema_version"), bool)
        or not isinstance(manifest.get("schema_version"), int)
        or manifest.get("schema_version") != 1
    ):
        raise ValueError("reader experiment manifest has an unsupported schema")
    configuration = manifest.get("configuration")
    execution = manifest.get("execution")
    if not isinstance(configuration, dict) or not isinstance(execution, dict):
        raise ValueError("reader experiment manifest is missing configuration/execution metadata")
    expected_prediction_rows = execution.get("prediction_rows")
    if (isinstance(expected_prediction_rows, bool)
            or not isinstance(expected_prediction_rows, int)
            or expected_prediction_rows < 0):
        raise ValueError("reader manifest prediction row count does not match scoring input")
    if prepared_hash is None:
        prepared_hash = _sha256_file(prepared_path)
    if prediction_hash is None:
        prediction_hash = _sha256_file(predictions_path)
    prepared_manifest_path = Path(str(prepared_path) + ".manifest.json")
    try:
        raw_prepared_manifest = (
            prepared_read_private_bytes(manifest_path, "reader manifest")
            if prepared_manifest_payload is None else prepared_manifest_payload
        )
        prepared_manifest = json.loads(raw_prepared_manifest.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("prepared dataset provenance manifest is missing or unreadable") from exc
    if (
        not isinstance(prepared_manifest, dict)
        or isinstance(prepared_manifest.get("schema_version"), bool)
        or not isinstance(prepared_manifest.get("schema_version"), int)
        or prepared_manifest.get("schema_version") != 1
        or prepared_manifest.get("artifact_type") != "memoryagentbench-prepared"
    ):
        raise ValueError("prepared dataset provenance manifest has an unsupported schema")
    if prepared_manifest.get("prepared_jsonl_sha256") != prepared_hash:
        raise ValueError("prepared dataset provenance hash does not match scoring input")
    prepared_manifest_hash = hashlib.sha256(raw_prepared_manifest).hexdigest()
    if configuration.get("prepared_manifest_sha256") != prepared_manifest_hash:
        raise ValueError("reader manifest prepared-provenance hash does not match")
    if (
        configuration.get("dataset_id") != prepared_manifest.get("dataset_id")
        or configuration.get("dataset_revision") != prepared_manifest.get("dataset_revision")
        or configuration.get("prepared_split") != prepared_manifest.get("split")
    ):
        raise ValueError("reader manifest dataset identity does not match prepared provenance")
    if configuration.get("prepared_chunking") != prepared_manifest.get("chunking"):
        raise ValueError("reader manifest chunking configuration does not match prepared provenance")
    if configuration.get("prepared_input_sha256") != prepared_hash:
        raise ValueError("reader manifest prepared-input hash does not match scoring input")
    if execution.get("prediction_output_sha256") != prediction_hash:
        raise ValueError("reader manifest prediction-output hash does not match scoring input")
    # Validate row counts and condition coverage against the same parsed snapshots.
    rows = _read_jsonl(predictions_path) if prediction_rows is None else prediction_rows
    counts = _prediction_condition_counts(rows)
    if expected_prediction_rows != len(rows):
        raise ValueError("reader manifest prediction row count does not match scoring input")
    if execution.get("prediction_rows_by_condition") != counts:
        raise ValueError("reader manifest condition counts do not match scoring input")
    configured_conditions = configuration.get("conditions")
    if (
        not isinstance(configured_conditions, list)
        or not configured_conditions
        or any(not isinstance(item, str) or not item for item in configured_conditions)
        or len(set(configured_conditions)) != len(configured_conditions)
        or set(counts) != set(configured_conditions)
    ):
        raise ValueError("prediction conditions do not match reader manifest configuration")

    prepared_snapshot = _read_jsonl(prepared_path) if prepared_rows is None else prepared_rows
    scoped_prepared = apply_reader_scope(
        prepared_snapshot, {"configuration": configuration}
    )
    expected_by_condition = {
        condition: sum(len(context["qa_pairs"]) for context in scoped_prepared)
        for condition in configured_conditions
    }
    expected_rows = sum(expected_by_condition.values())
    declared_expected_rows = execution.get("expected_prediction_rows")
    declared_counts = execution.get("prediction_rows_by_condition")
    declared_expected_counts = execution.get("expected_prediction_rows_by_condition")
    declared_coverage = execution.get("prediction_coverage_fraction")
    if (
        isinstance(declared_expected_rows, bool)
        or not isinstance(declared_expected_rows, int)
        or declared_expected_rows < 0
        or not isinstance(declared_counts, dict)
        or any(
            not isinstance(name, str) or not name
            or isinstance(value, bool) or not isinstance(value, int) or value < 0
            for name, value in declared_counts.items()
        )
        or not isinstance(declared_expected_counts, dict)
        or any(
            not isinstance(name, str) or not name
            or isinstance(value, bool) or not isinstance(value, int) or value < 0
            for name, value in declared_expected_counts.items()
        )
        or isinstance(declared_coverage, bool)
        or not isinstance(declared_coverage, (int, float))
        or not math.isfinite(declared_coverage)
    ):
        raise ValueError("reader manifest has invalid prediction coverage counts")
    if (
        execution.get("is_complete") is not True
        or declared_expected_rows != expected_rows
        or declared_expected_counts != expected_by_condition
        or declared_coverage != 1.0
        or declared_counts != counts
        or len(rows) != expected_rows
        or counts != expected_by_condition
    ):
        raise ValueError(
            "reader manifest does not certify complete prediction coverage for its declared scope"
        )
    return {
        "path": manifest_path.name,
        "sha256": hashlib.sha256(raw_reader_manifest).hexdigest(),
        "schema_version": manifest["schema_version"],
        "dataset_id": configuration.get("dataset_id"),
        "dataset_revision": configuration.get("dataset_revision"),
        "model": configuration.get("model"),
        "code_revision": configuration.get("code_revision"),
        "reader_configuration": configuration,
        "conditions": configured_conditions,
        "max_contexts": configuration.get("max_contexts"),
        "limit_per_context": configuration.get("limit_per_context"),
    }


def build_scoring_provenance(
    prepared_path, predictions_path, scorer_path, seed, resamples, allow_partial,
    reader_manifest=None, prepared_hash=None, prediction_hash=None,
):
    """Bind a score report to exact local inputs, scorer source, and statistics."""
    return {
        "schema_version": 1,
        "inputs": {
            "prepared_jsonl_sha256": (
                prepared_hash if prepared_hash is not None else _sha256_file(prepared_path)
            ),
            "predictions_jsonl_sha256": (
                prediction_hash if prediction_hash is not None else _sha256_file(predictions_path)
            ),
        },
        "scorer": {
            "path": Path(scorer_path).name,
            "sha256": _sha256_file(scorer_path),
            "protocol": "memoryagentbench-official-answer-scoring-v1",
            "normalization": "lowercase; remove ASCII punctuation; remove a/an/the; collapse whitespace",
            "answer_parser": "first line containing Answer: (case-insensitive), otherwise first line",
            "primary_metric": "substring_exact_match",
            "diagnostic_metric": "exact_match",
        },
        "reader_manifest": reader_manifest,
        "statistics": {
            "bootstrap_seed": seed,
            "bootstrap_resamples": resamples,
            "bootstrap_unit": "source/context group",
            "confidence_level": 0.95,
            "allow_partial": bool(allow_partial),
        },
    }


def write_json_atomic(destination, payload, overwrite=True):
    """Write a JSON artifact atomically so interrupted scoring cannot leave truncation."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
            os.unlink(temporary)
        fsync_directory(destination.parent)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace report and optional paired-score sidecar")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--allow-partial", action="store_true", help="score only QA keys present in predictions; report coverage")
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--manifest", help="reader manifest path; defaults to adjacent manifest when present")
    parser.add_argument(
        "--paired-scores-output",
        help="optional private sidecar with hashed QA/context IDs and correctness scores only",
    )
    args = parser.parse_args()
    if args.bootstrap_resamples < 100:
        parser.error("--bootstrap-resamples must be at least 100")
    manifest_path = Path(args.manifest) if args.manifest else Path(str(args.predictions) + ".manifest.json")
    input_paths = {
        "prepared input": Path(args.prepared),
        # The prepared provenance manifest is a required scoring input too:
        # an output alias here would destroy the hash binding for future runs.
        "prepared provenance manifest": Path(str(args.prepared) + ".manifest.json"),
        "prediction input": Path(args.predictions),
        "reader manifest": manifest_path,
    }
    output_paths = {"report output": Path(args.output)}
    if args.paired_scores_output:
        output_paths["paired-score output"] = Path(args.paired_scores_output)
    try:
        validate_distinct_output_paths(input_paths, output_paths, overwrite=args.overwrite)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    prepared_rows, prepared_hash = _read_jsonl_with_sha256(args.prepared)
    prediction_rows, prediction_hash = _read_jsonl_with_sha256(args.predictions)
    reader_manifest = None
    if args.manifest or manifest_path.exists():
        try:
            reader_manifest_payload = read_private_bytes(manifest_path, "reader manifest")
            prepared_manifest_payload = Path(
                str(args.prepared) + ".manifest.json"
            ).read_bytes()
        except OSError as exc:
            parser.error(f"cannot read reader/prepared provenance manifest: {exc}")
        reader_manifest = validate_reader_manifest(
            manifest_path, args.prepared, args.predictions,
            prepared_hash=prepared_hash, prediction_hash=prediction_hash,
            reader_manifest_payload=reader_manifest_payload,
            prepared_manifest_payload=prepared_manifest_payload,
            prediction_rows=prediction_rows,
            prepared_rows=prepared_rows,
        )
    scoped_rows = apply_reader_scope(prepared_rows, reader_manifest) if reader_manifest else prepared_rows
    report = score(
        scoped_rows, prediction_rows,
        seed=args.seed, resamples=args.bootstrap_resamples,
        allow_partial=args.allow_partial,
        paired_scores_path=args.paired_scores_output,
        overwrite=args.overwrite,
    )
    if reader_manifest is not None:
        report["reader_evaluation_scope"] = {
            "max_contexts": reader_manifest["max_contexts"],
            "limit_per_context": reader_manifest["limit_per_context"],
            "prepared_contexts_in_scope": len(scoped_rows),
            "prepared_questions_in_scope": sum(len(row["qa_pairs"]) for row in scoped_rows),
            "note": "Coverage and complete/partial status are relative to this declared reader scope; full prepared-file SHA-256 remains recorded in reproducibility.inputs.",
        }
    report["reproducibility"] = build_scoring_provenance(
        args.prepared, args.predictions, Path(__file__),
        args.seed, args.bootstrap_resamples, args.allow_partial,
        reader_manifest=reader_manifest,
        prepared_hash=prepared_hash,
        prediction_hash=prediction_hash,
    )
    destination = Path(args.output)
    write_json_atomic(destination, report, overwrite=args.overwrite)
    print(json.dumps({
        "questions_scored": report["questions_scored"],
        "contexts_scored": report["contexts_scored"],
        "coverage_fraction": report["coverage_fraction"],
        "conditions": report["conditions"],
        "output": str(destination),
    }, indent=2))


if __name__ == "__main__":
    main()
