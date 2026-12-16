"""Train a randomly initialized GPT-style model on plain text."""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import (
    validate_distinct_output_paths, write_private_torch_checkpoint, write_private_json,
)
from src.ltm.tiny_lm_eval_utils import (
    deterministic_window_starts, training_window_count,
)
from src.ltm.bpe_tokenizer import ByteBPETokenizer
from src.ltm.tiny_lm import ByteTokenizer, TinyLanguageModel, TinyLMConfig


def runtime_provenance(device):
    """Capture framework and accelerator settings that affect reproducibility."""
    cuda_device = None
    if device == "cuda":
        cuda_device = torch.cuda.get_device_name(torch.cuda.current_device())
    return {
        "python": sys.version,
        "python_implementation": sys.implementation.name,
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "device": device,
        "device_name": cuda_device,
        "cuda_available": torch.cuda.is_available(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": (
            torch.backends.cudnn.deterministic if torch.backends.cudnn.is_available()
            else None
        ),
        "cudnn_benchmark": (
            torch.backends.cudnn.benchmark if torch.backends.cudnn.is_available()
            else None
        ),
        "torch_num_threads": torch.get_num_threads(),
    }


def validate_explicit_validation_source(training_path, validation_path, training_bytes, validation_bytes):
    """Reject a validation file that aliases or duplicates the training corpus."""
    training = Path(training_path).expanduser()
    validation = Path(validation_path).expanduser()
    if training.resolve() == validation.resolve() or (
        training.exists() and validation.exists() and training.samefile(validation)
    ):
        raise ValueError("training and validation inputs must be different files")
    if hashlib.sha256(training_bytes).digest() == hashlib.sha256(validation_bytes).digest():
        raise ValueError("training and validation corpora are byte-identical")


def batches(data, batch_size, block_size, device):
    starts = torch.randint(
        0, training_window_count(len(data), block_size), (batch_size,)
    )
    x = torch.stack([data[i:i + block_size] for i in starts]).to(device)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts]).to(device)
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--validation-input")
    parser.add_argument("--output-dir", default="models/tiny-memory-lm")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--tokenizer", choices=["byte", "bpe"], default="byte")
    parser.add_argument("--vocab-size", type=int, default=512,
                        help="Target BPE vocabulary size; base byte IDs are always retained")
    parser.add_argument("--copy-mechanism", action="store_true",
                        help="Enable a causal pointer distribution over prior input tokens")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="explicitly replace best.pt and final.pt in the output directory",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir).expanduser()
    input_paths = {"training data": args.input}
    if args.validation_input:
        input_paths["validation data"] = args.validation_input
    try:
        validate_distinct_output_paths(
            input_paths,
            {
                "best checkpoint": output_dir / "best.pt",
                "final checkpoint": output_dir / "final.pt",
            },
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))

    if (
        args.steps < 1 or args.batch_size < 1 or args.block_size < 8
        or args.eval_interval < 1 or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0 or args.d_model < 1 or args.layers < 1
        or args.heads < 1 or args.d_model % args.heads != 0
        or args.vocab_size < 256
    ):
        parser.error(
            "steps, batch-size, and eval-interval must be positive; block-size must be >= 8"
        )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    raw = Path(args.input).read_bytes()
    if args.validation_input:
        validation_raw = Path(args.validation_input).read_bytes()
        try:
            validate_explicit_validation_source(
                args.input, args.validation_input, raw, validation_raw
            )
        except ValueError as error:
            parser.error(str(error))
    else:
        split = int(len(raw) * 0.9)
        validation_raw, raw = raw[split:], raw[:split]
    if len(raw) < args.block_size * 4 or len(validation_raw) <= args.block_size:
        parser.error("training and validation corpora must each exceed block-size requirements")

    if args.tokenizer == "bpe":
        tokenizer = ByteBPETokenizer.train(raw.decode("utf-8", errors="replace"),
                                           vocab_size=args.vocab_size)
        tokenizer_metadata = tokenizer.to_dict()
    else:
        tokenizer = ByteTokenizer()
        tokenizer_metadata = "utf8-byte-v1"
    train_ids = tokenizer.encode(raw.decode("utf-8", errors="replace"))
    val_ids = tokenizer.encode(validation_raw.decode("utf-8", errors="replace"))
    if len(train_ids) <= args.block_size or len(val_ids) <= args.block_size:
        parser.error("tokenized training and validation corpora must each exceed block-size")
    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)
    validation_sha256 = hashlib.sha256(validation_raw).hexdigest()
    training_metadata = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "eval_interval": args.eval_interval,
        "device": device,
        "training_data": {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
        },
        "validation_data": {
            "sha256": validation_sha256,
            "size_bytes": len(validation_raw),
        },
        "runtime": runtime_provenance(device),
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    config = TinyLMConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size,
                          d_model=args.d_model, n_heads=args.heads, n_layers=args.layers,
                          copy_enabled=args.copy_mechanism)
    model = TinyLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    validation_starts = deterministic_window_starts(
        len(val_data), args.block_size, max_windows=20 * args.batch_size
    )

    def estimate(data_source, count=20, fixed_starts=None):
        model.eval()
        weighted_loss = 0.0
        token_count = 0
        if fixed_starts is None:
            start_batches = [
                torch.randint(
                    0, training_window_count(len(data_source), args.block_size),
                    (args.batch_size,),
                )
                for _ in range(count)
            ]
        else:
            start_batches = [
                torch.tensor(fixed_starts[index:index + args.batch_size], dtype=torch.long)
                for index in range(0, len(fixed_starts), args.batch_size)
            ]
        with torch.no_grad():
            for starts in start_batches:
                x = torch.stack([
                    data_source[index:index + args.block_size] for index in starts
                ]).to(device)
                y = torch.stack([
                    data_source[index + 1:index + args.block_size + 1] for index in starts
                ]).to(device)
                _, loss = model(x, y)
                weighted_loss += float(loss) * y.numel()
                token_count += y.numel()
        model.train()
        return weighted_loss / token_count

    print(json.dumps({
        "device": device, "training_bytes": len(raw), "validation_bytes": len(validation_raw),
        "training_tokens": len(train_ids), "validation_tokens": len(val_ids),
        "tokens_per_byte": len(train_ids) / len(raw),
        "parameters": sum(p.numel() for p in model.parameters()),
        "config": config.__dict__, "tokenizer": tokenizer_metadata,
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "validation_sha256": validation_sha256,
        "training_metadata": training_metadata,
    }, indent=2))
    best_checkpoint_written = False
    for step in range(1, args.steps + 1):
        model.train()
        x, y = batches(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            train_loss = estimate(train_data, count=5)
            val_loss = estimate(val_data, fixed_starts=validation_starts)
            print(f"step={step} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                write_private_torch_checkpoint(
                    {**model.checkpoint(), "step": step,
                     "best_val_loss": best_val,
                     "corpus_sha256": hashlib.sha256(raw).hexdigest(),
                     "validation_sha256": validation_sha256,
                     "tokenizer": tokenizer_metadata,
                     "training_metadata": training_metadata},
                    output_dir / "best.pt",
                    overwrite=args.overwrite or best_checkpoint_written,
                )
                best_checkpoint_written = True
    write_private_torch_checkpoint({**model.checkpoint(), "step": args.steps, "best_val_loss": best_val,
                "corpus_sha256": hashlib.sha256(raw).hexdigest(),
                "validation_sha256": validation_sha256,
                "tokenizer": tokenizer_metadata,
                "training_metadata": training_metadata}, output_dir / "final.pt",
                overwrite=args.overwrite)
    print(f"Saved checkpoints to {output_dir}")


if __name__ == "__main__":
    main()
