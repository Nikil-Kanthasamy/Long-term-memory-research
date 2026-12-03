"""Compare complete, compatible MemoryAgentBench score reports.

This utility compares aggregate point estimates only. It does not claim a
cross-run significance test because score reports do not retain per-question
predictions in the public aggregate artifact.
"""
import argparse
import json
from pathlib import Path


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
        by_source = metrics.get("by_source")
        if not isinstance(by_source, dict) or not by_source:
            raise IncompatibleReportsError(
                f"condition {name!r} has no per-source coverage metadata"
            )
        signatures[name] = {
            "questions": metrics.get("questions"),
            "contexts": metrics.get("contexts"),
            "by_source": {
                source: {
                    "questions": values.get("questions"),
                    "contexts": values.get("contexts"),
                }
                for source, values in sorted(by_source.items())
            },
            "by_split": {
                split: {
                    "questions": values.get("questions"),
                    "contexts": values.get("contexts"),
                }
                for split, values in sorted(metrics.get("by_split", {}).items())
            },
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
    reproducibility = _required(report, "reproducibility", "report")
    manifest = reproducibility.get("reader_manifest") if isinstance(reproducibility, dict) else None
    if not isinstance(manifest, dict):
        raise IncompatibleReportsError("reader manifest provenance is required")
    inputs = _required(reproducibility, "inputs", "reproducibility")
    scorer = _required(reproducibility, "scorer", "reproducibility")
    statistics = _required(reproducibility, "statistics", "reproducibility")
    scope = _required(report, "reader_evaluation_scope", "report")
    for field in ("dataset_id", "dataset_revision", "conditions", "max_contexts", "limit_per_context"):
        _required(manifest, field, "reader manifest provenance")
    for field in ("prepared_jsonl_sha256",):
        _required(inputs, field, "input provenance")
    for field in ("protocol", "normalization", "answer_parser", "primary_metric", "diagnostic_metric"):
        _required(scorer, field, "scorer provenance")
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
        "scorer": {
            key: scorer[key] for key in (
                "protocol", "normalization", "answer_parser",
                "primary_metric", "diagnostic_metric",
            )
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, help="first aggregate score report JSON")
    parser.add_argument("--right", required=True, help="second aggregate score report JSON")
    parser.add_argument("--output", required=True, help="comparison JSON output")
    parser.add_argument(
        "--allow-different-bootstrap-settings", action="store_true",
        help="allow different bootstrap seeds/resample counts; point estimates only",
    )
    args = parser.parse_args()
    try:
        left = json.loads(Path(args.left).read_text(encoding="utf-8"))
        right = json.loads(Path(args.right).read_text(encoding="utf-8"))
        result = compare_reports(
            left, right,
            compare_bootstrap=not args.allow_different_bootstrap_settings,
        )
    except (OSError, json.JSONDecodeError, IncompatibleReportsError) as exc:
        parser.error(str(exc))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("." + destination.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({
        "output": str(destination),
        "conditions": sorted(result["comparison"]["condition_deltas"]),
        "primary_metric": result["compatibility"]["scorer"]["primary_metric"],
        "significance_claim": False,
    }, indent=2))


if __name__ == "__main__":
    main()
