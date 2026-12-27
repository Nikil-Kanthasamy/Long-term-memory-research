"""Pure helpers for TinyLM text-evaluation windowing and metric validity."""

import hashlib
import math
from pathlib import Path


def bytes_fingerprint(payload):
    """Fingerprint the exact in-memory byte snapshot consumed by a workflow."""
    if not isinstance(payload, bytes):
        raise ValueError("fingerprint payload must be bytes")
    return {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}


def file_fingerprint(path):
    """Return a stable SHA-256 and byte count for a training/evaluation input."""
    digest = hashlib.sha256()
    size_bytes = 0
    with Path(path).expanduser().open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size_bytes += len(chunk)
    return {"sha256": digest.hexdigest(), "size_bytes": size_bytes}


def iter_next_token_windows(token_count, block_size):
    """Yield (start, end) input slices that cover every next-token target once."""
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 2:
        raise ValueError("token_count must be an integer of at least two")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    for start in range(0, token_count - 1, block_size):
        yield start, min(start + block_size, token_count - 1)


def byte_cross_entropy_metric(mean_loss, token_count, byte_count, tokenizer_metadata):
    """Return a valid per-byte estimate only for the UTF-8 byte tokenizer."""
    is_byte_tokenizer = tokenizer_metadata in (None, "utf8-byte-v1")
    if not is_byte_tokenizer:
        return None
    if (
        isinstance(byte_count, bool) or not isinstance(byte_count, int)
        or byte_count < 1
        or isinstance(token_count, bool) or not isinstance(token_count, int)
        or token_count != byte_count
        or isinstance(mean_loss, bool)
        or not isinstance(mean_loss, (int, float))
        or not math.isfinite(mean_loss) or mean_loss < 0
    ):
        return None
    return float(mean_loss)

def training_window_count(token_count, block_size):
    """Return the number of valid next-token training windows."""
    if isinstance(token_count, bool) or not isinstance(token_count, int):
        raise ValueError("token_count must be an integer")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    count = token_count - block_size
    if count < 1:
        raise ValueError("training corpus must contain at least block_size + 1 tokens")
    return count

def deterministic_window_starts(token_count, block_size, max_windows):
    """Choose evenly spaced, deterministic starts across a validation corpus."""
    available = training_window_count(token_count, block_size)
    if isinstance(max_windows, bool) or not isinstance(max_windows, int) or max_windows < 1:
        raise ValueError("max_windows must be a positive integer")
    count = min(available, max_windows)
    if count == 1:
        return [0]
    return sorted({
        round(index * (available - 1) / (count - 1))
        for index in range(count)
    })
