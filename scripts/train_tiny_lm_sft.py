"""Supervised instruction-tuning for the from-scratch byte-level TinyLM.

Input is JSONL with {"prompt": "...", "response": "..."}. Loss is applied
only to response bytes (and the final newline), never to prompt bytes.
"""
import argparse
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.runtime_provenance import runtime_provenance as _runtime_provenance
from src.ltm.secure_io import (
    read_private_bytes, validate_distinct_output_paths,
    write_private_torch_checkpoint, write_private_json,
)
from src.ltm.tiny_lm import ByteTokenizer, TinyLanguageModel, build_memory_prompt, tokenizer_from_checkpoint, load_checkpoint


def load_examples_text(text):
    """Parse and validate SFT rows from an already-read text snapshot."""
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"line {line_no}: expected a JSON object")
        if not isinstance(item.get("prompt"), str) or not isinstance(item.get("response"), str):
            raise ValueError(f"line {line_no}: prompt and response must be strings")
        if not item["prompt"].strip() or not item["response"].strip():
            raise ValueError(f"line {line_no}: prompt and response cannot be empty")
        rows.append(item)
    if not rows:
        raise ValueError("dataset contains no examples")
    return rows


def load_examples(path):
    return load_examples_text(read_private_bytes(path, "SFT dataset").decode("utf-8"))


def encode_example(prompt, response, block_size, tokenizer=None):
    """Return input IDs and labels; preserve memory and question when possible."""
    import re
    tokenizer = tokenizer or ByteTokenizer()
    response_ids = tokenizer.encode(response.rstrip() + "\n")
    # Match the canonical M/Q/A examples and allocate answer space before
    # constructing the prompt, mirroring the inference-time context budget.
    match = re.fullmatch(r"M:(.*?)\nQ:(.*?)\nA:", prompt, flags=re.DOTALL)
    if match and len(response_ids) < block_size:
        prompt = build_memory_prompt(
            match.group(2), [match.group(1)], block_size,
            include_memory=True, reserve_new_tokens=len(response_ids), tokenizer=tokenizer
        )
    prompt_ids = tokenizer.encode(prompt)
    if len(response_ids) >= block_size:
        raise ValueError(
            "SFT response exceeds the model context window; filter or shorten the example "
            "instead of silently training on an answer suffix"
        )
    else:
        prompt_ids = prompt_ids[-(block_size - len(response_ids)):]
    tokens = prompt_ids + response_ids
    if len(tokens) < 2:
        raise ValueError("encoded example must contain at least two bytes")
    inputs = tokens[:-1]
    labels = tokens[1:]
    first_response_target = max(0, len(prompt_ids) - 1)
    labels[:first_response_target] = [-100] * first_response_target
    return inputs, labels


def make_batch(rows, block_size, device, tokenizer=None):
    encoded = [encode_example(row["prompt"], row["response"], block_size, tokenizer) for row in rows]
    width = min(block_size - 1, max(len(x) for x, _ in encoded))
    inputs, labels = [], []
    for x, y in encoded:
        x, y = x[:width], y[:width]
        pad = width - len(x)
        inputs.append(x + [0] * pad)
        labels.append(y + [-100] * pad)
    return (torch.tensor(inputs, dtype=torch.long, device=device),
            torch.tensor(labels, dtype=torch.long, device=device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL prompt/response examples")
    parser.add_argument("--checkpoint", required=True, help="Base randomly initialized/trained checkpoint")
    parser.add_argument("--output", default="models/tiny-memory-lm-instruct.pt")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--legacy-byte-tokenizer", action="store_true",
        help="Explicitly treat a checkpoint with missing tokenizer metadata as a legacy byte-tokenizer checkpoint",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="explicitly replace an existing output checkpoint",
    )
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {"training data": args.input, "base checkpoint": args.checkpoint},
            {"output checkpoint": args.output},
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    if (
        args.steps < 1 or args.batch_size < 1
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("steps and batch-size must be positive; learning-rate must be finite and positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    training_bytes = read_private_bytes(args.input, "SFT dataset")
    rows = load_examples_text(training_bytes.decode("utf-8"))
    checkpoint_bytes = read_private_bytes(args.checkpoint, "base checkpoint")
    checkpoint = load_checkpoint(io.BytesIO(checkpoint_bytes), map_location=device)
    model = TinyLanguageModel.from_checkpoint(checkpoint, map_location=device)
    tokenizer = tokenizer_from_checkpoint(checkpoint, allow_legacy_missing=args.legacy_byte_tokenizer)
    for index, row in enumerate(rows):
        try:
            encode_example(row["prompt"], row["response"], model.config.block_size, tokenizer)
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"invalid SFT example at row {index + 1}: {exc}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    for step in range(1, args.steps + 1):
        batch = random.choices(rows, k=min(args.batch_size, len(rows)))
        x, labels = make_batch(batch, model.config.block_size, device, tokenizer)
        logits, _ = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, model.config.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % max(1, args.steps // 10) == 0 or step == args.steps:
            print(f"step={step} response_only_loss={loss.item():.4f}")
    payload = model.checkpoint()
    payload["tokenizer"] = checkpoint.get("tokenizer", "utf8-byte-v1")
    payload.update({
        "stage": "supervised_instruction_tuning",
        "base_checkpoint_step": checkpoint.get("step"),
        "sft_steps": args.steps,
        "training_examples": len(rows),
        "training_metadata": {
            "seed": args.seed,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "device": device,
        "runtime": _runtime_provenance(torch, sys.version, sys.implementation.name, device),
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "training_data": {
                "sha256": hashlib.sha256(training_bytes).hexdigest(),
                "size_bytes": len(training_bytes),
            },
            "base_checkpoint": {
                "sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
                "size_bytes": len(checkpoint_bytes),
            },
        },
        "loss_mask": "prompt_bytes_ignored",
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_private_torch_checkpoint(payload, output, overwrite=args.overwrite)
    print(f"Saved instruction-tuned checkpoint to {output}")


if __name__ == "__main__":
    main()
