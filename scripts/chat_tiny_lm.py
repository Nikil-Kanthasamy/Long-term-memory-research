"""Run the locally trained tiny LM with external SQLite long-term memory."""
import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.config import db_path
from src.ltm.store import MemoryStore
from src.ltm.tiny_lm import TinyLanguageModel, build_memory_prompt, tokenizer_from_checkpoint, load_checkpoint
from src.ltm.secure_io import validate_distinct_output_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/tiny-memory-lm/best.pt")
    parser.add_argument("--user", required=True, help="Memory namespace/user ID")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--remember", action="store_true",
                        help="Explicitly store the question as a raw turn and memory")
    parser.add_argument("--database", default=db_path())
    parser.add_argument(
        "--legacy-byte-tokenizer", action="store_true",
        help="Explicitly treat a checkpoint with missing tokenizer metadata as a legacy byte-tokenizer checkpoint",
    )
    args = parser.parse_args()

    if not isinstance(args.user, str) or not args.user.strip():
        parser.error("--user must be a non-empty string")
    if not isinstance(args.question, str) or not args.question.strip():
        parser.error("--question must be a non-empty string")
    if args.top_k < 1:
        parser.error("--top-k must be a positive integer")
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be a non-negative integer")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive")
    try:
        # The database is writable; never let SQLite initialize over the
        # checkpoint if the two command-line paths alias (including symlinks).
        validate_distinct_output_paths(
            {"checkpoint": args.checkpoint}, {"database": args.database},
            overwrite=True,
        )
    except ValueError as exc:
        parser.error(str(exc))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    model = TinyLanguageModel.from_checkpoint(checkpoint, map_location=device)
    store = MemoryStore(args.database)
    memories = store.search(args.user, args.question, limit=args.top_k, mode="lexical")
    tokenizer = tokenizer_from_checkpoint(checkpoint, allow_legacy_missing=args.legacy_byte_tokenizer)
    prompt = build_memory_prompt(
        args.question, [item["content"] for item in memories],
        model.config.block_size, include_memory=True, tokenizer=tokenizer,
    )
    token_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(
        token_ids, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        stop_sequence_ids=tokenizer.encode("\n"),
    )
    response = tokenizer.decode(generated[0, token_ids.size(1):].tolist())
    print(response.strip())

    if args.remember:
        turn_id = store.add_turn(args.user, args.question)
        store.add_memory(args.user, args.question, category="conversation",
                         importance=0.4, confidence=1.0, source_turn_id=turn_id)
        print("\n[Saved this question to long-term memory]")


if __name__ == "__main__":
    main()
