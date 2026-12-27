"""Paired seed-matched ablation of joint-span memory-key representations."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


MODES = ("contextual", "token_embedding")


def _input_fingerprint(path):
    source = Path(path).expanduser()
    digest = hashlib.sha256()
    size_bytes = 0
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size_bytes += len(chunk)
    return {"sha256": digest.hexdigest(), "size_bytes": size_bytes}


def _fingerprint_inputs(paths):
    return {label: _input_fingerprint(path) for label, path in paths.items()}


def _changed_inputs(paths, expected):
    try:
        current = _fingerprint_inputs(paths)
    except OSError:
        return list(paths)
    return [label for label, fingerprint in current.items()
            if fingerprint != expected[label]]


def _verify_child_input_snapshots(payload, expected):
    """Require each child run to report the exact inputs fingerprinted by the sweep."""
    metadata = payload.get("training_metadata")
    if not isinstance(metadata, dict):
        return ["training_metadata"]
    mapping = {
        "training_data": "training_data",
        "base_checkpoint": "base_checkpoint",
        "evaluation_cases": "evaluation_cases",
    }
    return [
        label for label, metadata_key in mapping.items()
        if metadata.get(metadata_key) != expected.get(label)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval-cases", required=True)
    parser.add_argument("--output-dir", default="joint-span-key-ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="explicitly replace artifacts from a prior ablation in the output directory",
    )
    args = parser.parse_args()

    if (
        args.steps < 1 or args.batch_size < 1
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("steps and batch-size must be positive; learning-rate must be finite and positive")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be non-empty and unique")

    output_dir = Path(args.output_dir).expanduser()
    output_names = [
        name for seed in args.seeds for mode in MODES for name in (
            f"seed-{seed}-{mode}.pt",
            f"seed-{seed}-{mode}.json",
            f"seed-{seed}-{mode}.log",
        )
    ] + ["paired-key-ablation-summary.json"]
    input_paths = {
        "training_data": args.input,
        "base_checkpoint": args.checkpoint,
        "evaluation_cases": args.eval_cases,
    }
    inputs = [Path(args.input), Path(args.checkpoint), Path(args.eval_cases)]
    outputs = [output_dir / name for name in output_names]
    resolved_outputs = [path.resolve() for path in outputs]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        parser.error("seed values produce colliding output paths")
    for output in outputs:
        for source in inputs:
            if output.resolve() == source.expanduser().resolve() or (
                output.exists() and source.exists() and output.samefile(source)
            ):
                parser.error(f"output path aliases input file: {source}")
    existing = [path for path in outputs if path.exists()]
    if existing and not args.overwrite:
        parser.error(
            "output artifacts already exist; choose a fresh --output-dir or pass --overwrite"
        )
    try:
        input_fingerprints = _fingerprint_inputs(input_paths)
    except OSError as exc:
        parser.error(f"cannot fingerprint experiment inputs: {exc}")
    output_dir.mkdir(parents=True, exist_ok=True)
    paired = []
    for seed in args.seeds:
        metrics = {}
        for mode in MODES:
            stem = f"seed-{seed}-{mode}"
            checkpoint = output_dir / f"{stem}.pt"
            result = output_dir / f"{stem}.json"
            log = output_dir / f"{stem}.log"
            command = [
                sys.executable, "scripts/train_tiny_lm_joint_span.py",
                "--input", args.input,
                "--checkpoint", args.checkpoint,
                "--output-checkpoint", str(checkpoint),
                "--eval-cases", args.eval_cases,
                "--output", str(result),
                "--steps", str(args.steps),
                "--batch-size", str(args.batch_size),
                "--learning-rate", str(args.learning_rate),
                "--seed", str(seed),
                "--device", args.device,
                "--memory-key-mode", mode,
            ]
            if args.overwrite:
                command.append("--overwrite")
            changed = _changed_inputs(input_paths, input_fingerprints)
            if changed:
                parser.error("experiment inputs changed during sweep: " + ", ".join(changed))
            from src.ltm.secure_io import open_private_log
            with open_private_log(log, overwrite=args.overwrite) as stream:
                subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
            changed = _changed_inputs(input_paths, input_fingerprints)
            if changed:
                parser.error("experiment inputs changed during sweep: " + ", ".join(changed))
            payload = json.loads(result.read_text(encoding="utf-8"))
            mismatched = _verify_child_input_snapshots(payload, input_fingerprints)
            if mismatched:
                parser.error(
                    "child run consumed input snapshots different from the sweep: "
                    + ", ".join(mismatched)
                )
            metrics[mode] = payload["after_joint_span_supervision"]
        contextual = metrics["contextual"]
        raw = metrics["token_embedding"]
        paired_row = {
            "seed": seed,
            "examples": contextual["examples"],
            "contextual_exact_span_accuracy": contextual["joint_exact_span_accuracy"],
            "token_embedding_exact_span_accuracy": raw["joint_exact_span_accuracy"],
            "exact_accuracy_delta_contextual_minus_token_embedding": (
                contextual["joint_exact_span_accuracy"] - raw["joint_exact_span_accuracy"]
            ),
            "contextual_mean_joint_span_rank": contextual["mean_joint_span_rank"],
            "token_embedding_mean_joint_span_rank": raw["mean_joint_span_rank"],
            "mean_rank_delta_contextual_minus_token_embedding": (
                contextual["mean_joint_span_rank"] - raw["mean_joint_span_rank"]
            ),
            "results": {mode: f"seed-{seed}-{mode}.json" for mode in MODES},
        }
        paired.append(paired_row)
        print(json.dumps(paired_row, sort_keys=True), flush=True)

    deltas = [row["exact_accuracy_delta_contextual_minus_token_embedding"] for row in paired]
    summary = {
        "protocol": (
            "paired per-seed runs; same copy-enabled base checkpoint, seed, training examples, "
            "optimizer settings, steps, and evaluation cases; both model and span head fine-tuned; "
            "no gold answer length; only memory-key representation differs"
        ),
        "seeds": args.seeds,
        "inputs": {
            **input_fingerprints,
        },
        "source_revision": os.getenv("GITHUB_SHA"),
        "sweep_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "paired_runs": paired,
        "mean_contextual_exact_span_accuracy": sum(
            row["contextual_exact_span_accuracy"] for row in paired
        ) / len(paired),
        "mean_token_embedding_exact_span_accuracy": sum(
            row["token_embedding_exact_span_accuracy"] for row in paired
        ) / len(paired),
        "mean_paired_exact_accuracy_delta": sum(deltas) / len(deltas),
        "contextual_wins": sum(delta > 0 for delta in deltas),
        "ties": sum(delta == 0 for delta in deltas),
        "token_embedding_wins": sum(delta < 0 for delta in deltas),
    }
    path = output_dir / "paired-key-ablation-summary.json"
    from src.ltm.secure_io import write_private_text
    write_private_text(path, json.dumps(summary, indent=2) + "\n", overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
