"""Compare complete, compatible MemoryAgentBench score reports.

This utility compares aggregate point estimates only. It does not claim a
cross-run significance test because score reports do not retain per-question
predictions in the public aggregate artifact.
"""
import argparse
import json
import hashlib
import math
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import fsync_directory, read_private_bytes, validate_distinct_output_paths


class IncompatibleReportsError(ValueError):
    """Raised when reports do not describe comparable experiments."""


def _required(mapping, key, label):
    value = mapping.get(key) if isinstance(mapping, dict) else None
    if value is None:
        raise IncompatibleReportsError(f"{label} is missing {key}")
    return value


def _coverage_signature(report):
    conditions = report.get("conditions")
    if not isinstance(conditions, dict) or not conditions:
        raise IncompatibleReportsError("report has no condition metrics")
    signatures = {}
    for name, metrics in conditions.items():
        if not isinstance(metrics, dict):
            raise IncompatibleReportsError(
                f"condition {name!r} metrics must be a JSON object"
            )
        by_source = metrics.get("by_source")
        by_split = metrics.get("by_split")
        if not isinstance(by_source, dict) or not by_source:
            raise IncompatibleReportsError(
                f"condition {name!r} has no per-source coverage metadata"
            )
        if not isinstance(by_split, dict) or not by_split:
            raise IncompatibleReportsError(
                f"condition {name!r} has no per-split coverage metadata"
            )
        if any(not isinstance(values, dict) for values in by_source.values()):
            raise IncompatibleReportsError(
                f"condition {name!r} per-source coverage entries must be JSON objects"
            )
        if any(not isinstance(values, dict) for values in by_split.values()):
            raise IncompatibleReportsError(
                f"condition {name!r} per-split coverage entries must be JSON objects"
            )
        if any(not isinstance(key, str) or not key.strip() for key in by_source):
            raise IncompatibleReportsError(
                f"condition {name!r} per-source coverage keys must be non-empty strings"
            )
        if any(not isinstance(key, str) or not key.strip() for key in by_split):
            raise IncompatibleReportsError(
                f"condition {name!r} per-split coverage keys must be non-empty strings"
            )

        def validated_counts(values, label):
            counts = {}
            for field in ("questions", "contexts"):
                count = values.get(field)
                if (isinstance(count, bool) or not isinstance(count, int)
                        or count < 0):
                    raise IncompatibleReportsError(
                        f"condition {name!r} {label} {field} must be a non-negative integer"
                    )
                counts[field] = count
            return counts

        top_counts = validated_counts(metrics, "aggregate coverage")
        if top_counts["questions"] < 1 or top_counts["contexts"] < 1:
            raise IncompatibleReportsError(
                f"condition {name!r} aggregate coverage counts must be positive"
            )
        source_counts = {
            source: validated_counts(values, f"source {source!r}")
            for source, values in sorted(by_source.items())
        }
        split_counts = {
            split: validated_counts(values, f"split {split!r}")
            for split, values in sorted(by_split.items())
        }
        for label, entries in (("source", source_counts), ("split", split_counts)):
            for field in ("questions", "contexts"):
                if sum(value[field] for value in entries.values()) != top_counts[field]:
                    raise IncompatibleReportsError(
                        f"condition {name!r} {label} coverage {field} do not sum to aggregate totals"
                    )
        signatures[name] = {
            **top_counts,
            "by_source": source_counts,
            "by_split": split_counts,
        }
    first = next(iter(signatures.values()))
    if not first["by_split"]:
        raise IncompatibleReportsError("condition metrics are missing split coverage metadata")
    if any(value != first for value in signatures.values()):
        raise IncompatibleReportsError(
            "conditions within a report do not have identical question/source coverage"
        )
    return first


def compatibility_signature(report, compare_bootstrap=True):
    """Return the strict, privacy-preserving experiment compatibility contract."""
    if not isinstance(report, dict):
        raise IncompatibleReportsError("report root must be a JSON object")
    if report.get("evaluation_status") != "complete" or report.get("is_complete_evaluation") is not True:
        raise IncompatibleReportsError("partial or unverified evaluations cannot be compared")
    conditions = report.get("conditions")
    if not isinstance(conditions, dict) or not conditions:
        raise IncompatibleReportsError("report conditions must be a non-empty JSON object")
    if any(not isinstance(name, str) or not name.strip() for name in conditions):
        raise IncompatibleReportsError("report condition names must be non-empty strings")
    reproducibility = _required(report, "reproducibility", "report")
    if not isinstance(reproducibility, dict):
        raise IncompatibleReportsError("reproducibility provenance must be a JSON object")
    manifest = reproducibility.get("reader_manifest")
    if not isinstance(manifest, dict):
        raise IncompatibleReportsError("reader manifest provenance is required")
    inputs = _required(reproducibility, "inputs", "reproducibility")
    scorer = _required(reproducibility, "scorer", "reproducibility")
    statistics = _required(reproducibility, "statistics", "reproducibility")
    for label, value in (("inputs", inputs), ("scorer", scorer), ("statistics", statistics)):
        if not isinstance(value, dict):
            raise IncompatibleReportsError(f"reproducibility {label} must be a JSON object")
    scope = _required(report, "reader_evaluation_scope", "report")
    if not isinstance(scope, dict):
        raise IncompatibleReportsError("reader evaluation scope must be a JSON object")
    for field in ("dataset_id", "dataset_revision", "conditions", "max_contexts", "limit_per_context"):
        _required(manifest, field, "reader manifest provenance")
    manifest_conditions = manifest["conditions"]
    if (
        not isinstance(manifest_conditions, list) or not manifest_conditions
        or any(not isinstance(name, str) or not name.strip() for name in manifest_conditions)
        or len(set(manifest_conditions)) != len(manifest_conditions)
    ):
        raise IncompatibleReportsError(
            "reader manifest conditions must be a non-empty list of distinct strings"
        )
    for field in ("prepared_jsonl_sha256",):
        _required(inputs, field, "input provenance")
    for field in ("sha256", "protocol", "normalization", "answer_parser", "primary_metric", "diagnostic_metric"):
        _required(scorer, field, "scorer provenance")
    primary_metric = scorer["primary_metric"]
    diagnostic_metric = scorer["diagnostic_metric"]
    supported_metrics = {"substring_exact_match", "exact_match"}
    if (
        not isinstance(primary_metric, str) or primary_metric not in supported_metrics
        or not isinstance(diagnostic_metric, str) or diagnostic_metric not in supported_metrics
        or primary_metric == diagnostic_metric
    ):
        raise IncompatibleReportsError("scorer primary/diagnostic metric metadata is unsupported")
    for condition, metrics in report.get("conditions", {}).items():
        for metric in (primary_metric, diagnostic_metric):
            aggregate = metrics.get(metric) if isinstance(metrics, dict) else None
            mean = aggregate.get("mean") if isinstance(aggregate, dict) else None
            if (
                isinstance(mean, bool) or not isinstance(mean, (int, float))
                or not math.isfinite(mean) or not 0 <= mean <= 1
            ):
                raise IncompatibleReportsError(
                    f"condition {condition!r} aggregate {metric!r} mean must be finite and between 0 and 1"
                )
    scorer_sha256 = scorer["sha256"]
    if (
        not isinstance(scorer_sha256, str) or len(scorer_sha256) != 64
        or any(char not in "0123456789abcdef" for char in scorer_sha256)
    ):
        raise IncompatibleReportsError("scorer provenance SHA-256 is invalid")
    reader_configuration = _required(
        reproducibility, "reader_configuration", "reproducibility"
    )
    if not isinstance(reader_configuration, dict):
        raise IncompatibleReportsError("reader configuration provenance must be a JSON object")
    reader_fields = (
        "model", "code_revision", "reader_script_sha256", "top_k",
        "prepared_manifest_sha256", "prepared_split",
        "reader_system_prompt_sha256", "extraction_system_prompt_sha256",
        "retrieval", "generation", "token_estimator", "runtime_versions", "prepared_chunking",
    )
    for field in reader_fields:
        _required(reader_configuration, field, "reader configuration provenance")
    for field in (
        "reader_script_sha256", "prepared_manifest_sha256", "reader_system_prompt_sha256",
        "extraction_system_prompt_sha256",
    ):
        value = reader_configuration[field]
        if (
            not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise IncompatibleReportsError(
                f"reader configuration {field} must be a lowercase SHA-256 fingerprint"
            )
    if (
        not isinstance(reader_configuration["code_revision"], str)
        or not reader_configuration["code_revision"].strip()
    ):
        raise IncompatibleReportsError("reader code revision provenance is invalid")
    for field in ("max_contexts", "limit_per_context", "prepared_contexts_in_scope", "prepared_questions_in_scope"):
        _required(scope, field, "reader evaluation scope")
    if scope["max_contexts"] != manifest["max_contexts"] or scope["limit_per_context"] != manifest["limit_per_context"]:
        raise IncompatibleReportsError("reader scope disagrees with manifest configuration")
    if sorted(report["conditions"]) != sorted(manifest["conditions"]):
        raise IncompatibleReportsError("report conditions disagree with reader manifest")
    if report.get("questions_prepared") != scope["prepared_questions_in_scope"]:
        raise IncompatibleReportsError("scoped question count disagrees with scored denominator")
    if report.get("contexts_prepared") != scope["prepared_contexts_in_scope"]:
        raise IncompatibleReportsError("scoped context count disagrees with scored denominator")
    signature = {
        "benchmark": report.get("benchmark"),
        "dataset_id": manifest["dataset_id"],
        "dataset_revision": manifest["dataset_revision"],
        "prepared_jsonl_sha256": inputs["prepared_jsonl_sha256"],
        "scope": {
            "max_contexts": scope["max_contexts"],
            "limit_per_context": scope["limit_per_context"],
            "contexts": scope["prepared_contexts_in_scope"],
            "questions": scope["prepared_questions_in_scope"],
        },
        "coverage": _coverage_signature(report),
        "conditions": sorted(report["conditions"]),
        "reader_protocol": {
            key: reader_configuration[key] for key in (
                "model", "code_revision", "reader_script_sha256", "top_k",
                "reader_system_prompt_sha256", "extraction_system_prompt_sha256",
                "retrieval", "generation", "token_estimator", "runtime_versions", "prepared_chunking",
            )
        },
        "scorer": {
            "sha256": scorer_sha256,
            **{
                key: scorer[key] for key in (
                    "protocol", "normalization", "answer_parser",
                    "primary_metric", "diagnostic_metric",
                )
            },
        },
    }
    if compare_bootstrap:
        signature["bootstrap"] = {
            "seed": _required(statistics, "bootstrap_seed", "statistics"),
            "resamples": _required(statistics, "bootstrap_resamples", "statistics"),
            "unit": _required(statistics, "bootstrap_unit", "statistics"),
            "confidence_level": _required(statistics, "confidence_level", "statistics"),
        }
    return signature


def compare_reports(left, right, compare_bootstrap=True):
    """Compare compatible reports and return descriptive cross-run deltas."""
    left_signature = compatibility_signature(left, compare_bootstrap)
    right_signature = compatibility_signature(right, compare_bootstrap)
    differences = [
        key for key in left_signature
        if left_signature[key] != right_signature.get(key)
    ]
    if differences:
        raise IncompatibleReportsError(
            "reports are not comparable; mismatched compatibility fields: "
            + ", ".join(differences)
        )
    primary = left_signature["scorer"]["primary_metric"]
    diagnostic = left_signature["scorer"]["diagnostic_metric"]
    condition_deltas = {}
    for condition in left_signature["conditions"]:
        condition_deltas[condition] = {}
        for metric in (primary, diagnostic):
            left_mean = left["conditions"][condition][metric]["mean"]
            right_mean = right["conditions"][condition][metric]["mean"]
            condition_deltas[condition][metric] = {
                "left_mean": left_mean,
                "right_mean": right_mean,
                "right_minus_left": right_mean - left_mean,
            }
    return {
        "report_schema": "memoryagentbench-cross-run-comparison-v1",
        "compatibility": left_signature,
        "comparison": {
            "left_label": "left",
            "right_label": "right",
            "condition_deltas": condition_deltas,
            "interpretation": (
                "Descriptive differences between aggregate means only. "
                "No cross-run paired test or statistical-significance claim is made."
            ),
            "confidence_intervals": (
                "Bootstrap settings match; within-report intervals are reported in the source reports, "
                "but are not a cross-run significance test."
                if compare_bootstrap else
                "Bootstrap settings differ or were ignored; compare point estimates only, not interval widths."
            ),
        },
    }


def _load_paired_scores(report, path):
    metadata = report.get("paired_scores_artifact")
    if not isinstance(metadata, dict):
        raise IncompatibleReportsError("score report does not bind a paired-score artifact")
    path = Path(path)
    try:
        raw = read_private_bytes(path, "report input")
        artifact = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IncompatibleReportsError(f"paired-score artifact is unreadable: {exc}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if metadata.get("sha256") != digest:
        raise IncompatibleReportsError("paired-score artifact hash does not match score report")
    if (
        not isinstance(artifact, dict)
        or isinstance(artifact.get("schema_version"), bool)
        or not isinstance(artifact.get("schema_version"), int)
        or artifact.get("schema_version") != 1
        or artifact.get("artifact_type") != "memoryagentbench-paired-question-scores"
    ):
        raise IncompatibleReportsError("unsupported paired-score artifact schema")
    questions_scored = artifact.get("questions_scored")
    contexts_scored = artifact.get("contexts_scored")
    if (
        isinstance(questions_scored, bool) or not isinstance(questions_scored, int)
        or questions_scored < 1
        or isinstance(contexts_scored, bool) or not isinstance(contexts_scored, int)
        or contexts_scored < 1
    ):
        raise IncompatibleReportsError(
            "paired-score artifact must contain positive integer question and context counts"
        )
    scores = artifact.get("scores")
    conditions = artifact.get("conditions")
    if not isinstance(scores, dict) or not isinstance(conditions, list):
        raise IncompatibleReportsError("paired-score artifact is missing conditions/scores")
    if conditions != sorted(scores):
        raise IncompatibleReportsError("paired-score artifact condition metadata is inconsistent")
    if artifact.get("metrics") != ["substring_exact_match", "exact_match"]:
        raise IncompatibleReportsError("paired-score artifact metric metadata is unsupported")
    if sorted(artifact["scores"]) != sorted(report.get("conditions", {})):
        raise IncompatibleReportsError("paired-score artifact conditions differ from score report")
    if artifact.get("questions_scored") != report.get("questions_scored"):
        raise IncompatibleReportsError("paired-score artifact question count differs from score report")
    if artifact.get("contexts_scored") != report.get("contexts_scored"):
        raise IncompatibleReportsError("paired-score artifact context count differs from score report")
    by_condition = {}
    expected_ids = None
    expected_clusters = None
    for condition, rows in artifact["scores"].items():
        if not isinstance(rows, list):
            raise IncompatibleReportsError(f"paired scores for {condition!r} must be a list")
        mapped = {}
        clusters = {}
        for row in rows:
            if not isinstance(row, dict):
                raise IncompatibleReportsError("paired-score rows must be JSON objects")
            question_id = row.get("question_id_sha256")
            cluster_id = row.get("cluster_id_sha256")
            if (
                not isinstance(question_id, str) or len(question_id) != 64
                or any(char not in "0123456789abcdef" for char in question_id)
                or not isinstance(cluster_id, str) or len(cluster_id) != 64
                or any(char not in "0123456789abcdef" for char in cluster_id)
            ):
                raise IncompatibleReportsError("paired-score identifiers must be SHA-256 fingerprints")
            if question_id in mapped:
                raise IncompatibleReportsError("paired-score artifact contains duplicate question IDs")
            for metric in ("substring_exact_match", "exact_match"):
                value = row.get(metric)
                if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
                    raise IncompatibleReportsError("paired-score metrics must be binary integers")
            mapped[question_id] = row
            clusters[question_id] = cluster_id
        ids = set(mapped)
        if expected_ids is None:
            expected_ids, expected_clusters = ids, clusters
        elif ids != expected_ids or clusters != expected_clusters:
            raise IncompatibleReportsError("conditions in paired-score artifact are not aligned")
        by_condition[condition] = mapped
    if expected_ids is None or len(expected_ids) != artifact["questions_scored"]:
        raise IncompatibleReportsError("paired-score row count does not match artifact metadata")
    if len(set(expected_clusters.values())) != artifact["contexts_scored"]:
        raise IncompatibleReportsError("paired-score cluster count does not match artifact metadata")

    # The sidecar is the per-question source of truth for paired inference.
    # Bind it back to the aggregate means so a separately altered report
    # cannot silently be combined with an otherwise valid sidecar.
    for condition, rows in by_condition.items():
        metrics = report.get("conditions", {}).get(condition)
        if not isinstance(metrics, dict):
            raise IncompatibleReportsError(
                f"score report is missing aggregate metrics for {condition!r}"
            )
        for metric in ("substring_exact_match", "exact_match"):
            aggregate = metrics.get(metric)
            mean = aggregate.get("mean") if isinstance(aggregate, dict) else None
            sidecar_mean = sum(row[metric] for row in rows.values()) / len(rows)
            if (
                isinstance(mean, bool) or not isinstance(mean, (int, float))
                or not math.isfinite(mean)
                or not math.isclose(mean, sidecar_mean, rel_tol=0.0, abs_tol=1e-12)
            ):
                raise IncompatibleReportsError(
                    f"paired-score {metric} mean for {condition!r} "
                    "does not match the score report aggregate"
                )
    return artifact, by_condition


def _paired_cluster_bootstrap(rows, metric, seed, resamples):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cluster_id_sha256"]].append(row[metric])
    cluster_ids = sorted(groups)
    if not cluster_ids:
        raise IncompatibleReportsError("paired comparison has no context clusters")
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        selected = [rng.choice(cluster_ids) for _ in cluster_ids]
        values = [value for cluster in selected for value in groups[cluster]]
        samples.append(sum(values) / len(values))
    samples.sort()
    low = samples[min(len(samples) - 1, int(0.025 * len(samples)))]
    high = samples[min(len(samples) - 1, int(0.975 * len(samples)))]
    return [low, high]


def compare_paired_score_artifacts(left_report, right_report, left_path, right_path,
                                   seed=20261203, resamples=20000):
    """Compute paired, context-cluster bootstrap intervals from private score sidecars."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise IncompatibleReportsError("paired bootstrap seed must be an integer")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 100:
        raise IncompatibleReportsError("paired bootstrap resamples must be at least 100")
    left_signature = compatibility_signature(left_report, compare_bootstrap=False)
    right_signature = compatibility_signature(right_report, compare_bootstrap=False)
    mismatches = [
        key for key in left_signature
        if left_signature[key] != right_signature.get(key)
    ]
    if mismatches:
        raise IncompatibleReportsError(
            "paired score reports are not comparable; mismatched fields: " + ", ".join(mismatches)
        )
    left_artifact, left_scores = _load_paired_scores(left_report, left_path)
    right_artifact, right_scores = _load_paired_scores(right_report, right_path)
    if left_artifact.get("metrics") != right_artifact.get("metrics"):
        raise IncompatibleReportsError("paired-score metric sets differ")
    output = {}
    for condition in left_signature["conditions"]:
        left_map, right_map = left_scores[condition], right_scores[condition]
        if set(left_map) != set(right_map):
            raise IncompatibleReportsError("paired score artifacts do not cover identical QA identities")
        rows = []
        for question_id in sorted(left_map):
            left_row, right_row = left_map[question_id], right_map[question_id]
            if left_row["cluster_id_sha256"] != right_row["cluster_id_sha256"]:
                raise IncompatibleReportsError("paired QA identities map to different context clusters")
            rows.append({
                "cluster_id_sha256": left_row["cluster_id_sha256"],
                "substring_exact_match": right_row["substring_exact_match"] - left_row["substring_exact_match"],
                "exact_match": right_row["exact_match"] - left_row["exact_match"],
            })
        output[condition] = {
            metric: {
                "mean_difference_right_minus_left": sum(row[metric] for row in rows) / len(rows),
                "ci95_context_cluster_bootstrap": _paired_cluster_bootstrap(
                    rows, metric, seed, resamples
                ),
            }
            for metric in ("substring_exact_match", "exact_match")
        }
        output[condition]["questions"] = len(rows)
        output[condition]["contexts"] = len({
            row["cluster_id_sha256"] for row in rows
        })
    return {
        "method": "paired per-question score difference; resample context clusters with replacement",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "conditions": output,
        "interpretation": (
            "These are paired cluster-bootstrap confidence intervals for mean score differences. "
            "No p-value or formal significance test is computed."
        ),
    }


def write_json_atomic(destination, payload, overwrite=True):
    """Write a private JSON artifact atomically."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary_name, destination)
        else:
            os.link(temporary_name, destination)
            os.unlink(temporary_name)
        fsync_directory(destination.parent)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def load_report(path, label):
    """Load one UTF-8 JSON report and normalize read/decode failures."""
    try:
        return json.loads(read_private_bytes(path, "report input").decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IncompatibleReportsError(f"{label} report is unreadable: {path}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, help="first aggregate score report JSON")
    parser.add_argument("--right", required=True, help="second aggregate score report JSON")
    parser.add_argument("--output", required=True, help="comparison JSON output")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace the comparison report")
    parser.add_argument("--left-paired-scores", help="optional private paired-score sidecar for the left report")
    parser.add_argument("--right-paired-scores", help="optional private paired-score sidecar for the right report")
    parser.add_argument("--paired-bootstrap-seed", type=int, default=20261203)
    parser.add_argument("--paired-bootstrap-resamples", type=int, default=20000)
    parser.add_argument(
        "--allow-different-bootstrap-settings", action="store_true",
        help="allow different bootstrap seeds/resample counts; point estimates only",
    )
    args = parser.parse_args()
    input_paths = {"left report input": args.left, "right report input": args.right}
    if args.left_paired_scores:
        input_paths["left paired-score input"] = args.left_paired_scores
    if args.right_paired_scores:
        input_paths["right paired-score input"] = args.right_paired_scores
    try:
        validate_distinct_output_paths(
            input_paths, {"comparison output": args.output}, overwrite=args.overwrite
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    try:
        left = load_report(args.left, "left")
        right = load_report(args.right, "right")
        if bool(args.left_paired_scores) != bool(args.right_paired_scores):
            raise IncompatibleReportsError("both paired-score artifact paths must be supplied together")
        result = compare_reports(
            left, right,
            compare_bootstrap=not args.allow_different_bootstrap_settings,
        )
        if args.left_paired_scores and args.right_paired_scores:
            result["paired_cross_run_inference"] = compare_paired_score_artifacts(
                left, right, args.left_paired_scores, args.right_paired_scores,
                seed=args.paired_bootstrap_seed,
                resamples=args.paired_bootstrap_resamples,
            )
    except (OSError, json.JSONDecodeError, IncompatibleReportsError) as exc:
        parser.error(str(exc))
    destination = Path(args.output)
    write_json_atomic(destination, result, overwrite=args.overwrite)
    print(json.dumps({
        "output": str(destination),
        "conditions": sorted(result["comparison"]["condition_deltas"]),
        "primary_metric": result["compatibility"]["scorer"]["primary_metric"],
        "significance_claim": False,
    }, indent=2))


if __name__ == "__main__":
    main()
