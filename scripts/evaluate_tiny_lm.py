"""Evaluate next-byte cross-entropy and perplexity on a held-out text file."""
import argparse
import io
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.tiny_lm import TinyLanguageModel, tokenizer_from_checkpoint, load_checkpoint
from src.ltm.secure_io import read_private_bytes
from src.ltm.tiny_lm_eval_utils import (
    byte_cross_entropy_metric, bytes_fingerprint, iter_next_token_windows,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Held-out UTF-8 text file")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--legacy-byte-tokenizer", action="store_true",
        help="Explicitly treat a checkpoint with missing tokenizer metadata as a legacy byte-tokenizer checkpoint",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    checkpoint_bytes = read_private_bytes(args.checkpoint, "model checkpoint")
    checkpoint = load_checkpoint(io.BytesIO(checkpoint_bytes), map_location=device)
    model = TinyLanguageModel.from_checkpoint(checkpoint, map_location=device)
    raw = read_private_bytes(args.input, "evaluation corpus")
    tokenizer = tokenizer_from_checkpoint(checkpoint, allow_legacy_missing=args.legacy_byte_tokenizer)
    tokens = torch.tensor(tokenizer.encode(raw.decode("utf-8", errors="replace")), dtype=torch.long)
    block = model.config.block_size
    if len(tokens) < 2:
        parser.error("evaluation file must contain at least two tokens")

    weighted_loss = 0.0
    token_count = 0
    model.eval()
    with torch.no_grad():
        for start, end in iter_next_token_windows(len(tokens), block):
            x = tokens[start:end].unsqueeze(0).to(device)
            y = tokens[start + 1:end + 1].unsqueeze(0).to(device)
            logits, _ = model(x)
            count = y.numel()
            loss = F.cross_entropy(logits.reshape(-1, model.config.vocab_size), y.reshape(-1), reduction="sum")
            weighted_loss += float(loss)
            token_count += count
    mean_loss = weighted_loss / token_count
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = None
    tokenizer_metadata = checkpoint.get("tokenizer", "utf8-byte-v1")
    per_byte = byte_cross_entropy_metric(
        mean_loss, len(tokens), len(raw), tokenizer_metadata
    )
    tokenizer_name = (
        tokenizer_metadata if isinstance(tokenizer_metadata, str)
        else tokenizer_metadata.get("type")
    )
    print(json.dumps({
        "checkpoint_step": checkpoint.get("step"),
        "input_provenance": {
            "checkpoint": bytes_fingerprint(checkpoint_bytes),
            "evaluation_text": bytes_fingerprint(raw),
        },
        "evaluation_bytes": len(raw),
        "evaluated_next_tokens": token_count,
        "tokenizer": tokenizer_name,
        "mean_cross_entropy_nats_per_token": mean_loss,
        "perplexity_per_token": perplexity,
        "mean_cross_entropy_nats_per_byte_approx": per_byte,
        "byte_metric_valid": per_byte is not None,
        "byte_metric_note": (
            "valid for the UTF-8 byte tokenizer only; null for BPE tokenizers"
        ),
        "device": device,
    }, indent=2))


if __name__ == "__main__":
    main()
