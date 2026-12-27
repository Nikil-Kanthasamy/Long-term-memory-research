"""Deterministic byte-level BPE tokenizer trained from local text; no pretrained assets."""
from collections import Counter
import re


class ByteBPETokenizer:
    """UTF-8 byte fallback plus learned adjacent-byte merges."""

    _pattern = re.compile(r"\w+|[^\w\s]+|\s+", re.UNICODE)

    def __init__(self, merges=None):
        if merges is None:
            merges = []
        if not isinstance(merges, (list, tuple)):
            raise ValueError("tokenizer merges must be a list")
        normalized = []
        seen = set()
        for rank, pair in enumerate(merges):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"tokenizer merge {rank} must contain exactly two token IDs")
            if any(
                isinstance(token, bool)
                or not isinstance(token, int)
                or token < 0
                or token >= 256 + rank
                for token in pair
            ):
                raise ValueError(f"tokenizer merge {rank} contains an invalid token ID")
            normalized_pair = tuple(pair)
            if normalized_pair in seen:
                raise ValueError(f"tokenizer merge {rank} duplicates an earlier merge")
            seen.add(normalized_pair)
            normalized.append(normalized_pair)
        self.merges = normalized
        self.ranks = {pair: 256 + rank for rank, pair in enumerate(self.merges)}
        self.vocab_size = 256 + len(self.merges)

    @classmethod
    def train(cls, text, vocab_size=512, min_pair_frequency=2):
        if not isinstance(text, str):
            raise ValueError("training text must be a string")
        if type(vocab_size) is not int or vocab_size < 256:
            raise ValueError("vocab_size must be an integer of at least 256")
        if type(min_pair_frequency) is not int or min_pair_frequency < 1:
            raise ValueError("min_pair_frequency must be a positive integer")
        counts = Counter(cls._pattern.findall(text))
        sequences = {
            tuple(token.encode("utf-8")): frequency
            for token, frequency in counts.items()
        }
        merges = []
        while 256 + len(merges) < vocab_size:
            pair_counts = Counter()
            for sequence, frequency in sequences.items():
                for pair in zip(sequence, sequence[1:]):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break
            pair, frequency = min(
                pair_counts.items(), key=lambda item: (-item[1], item[0])
            )
            if frequency < min_pair_frequency:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            updated = {}
            for sequence, count in sequences.items():
                result = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and sequence[index:index + 2] == pair:
                        result.append(new_id)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                updated[tuple(result)] = updated.get(tuple(result), 0) + count
            sequences = updated
        return cls(merges)

    def encode(self, text):
        output = []
        for piece in self._pattern.findall(text):
            sequence = list(piece.encode("utf-8"))
            while len(sequence) > 1:
                best_rank = None
                best_index = None
                for index, pair in enumerate(zip(sequence, sequence[1:])):
                    rank = self.ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank, best_index = rank, index
                if best_index is None:
                    break
                sequence[best_index:best_index + 2] = [best_rank]
            output.extend(sequence)
        return output

    def decode(self, token_ids):
        """Decode IDs iteratively so deep, valid merge chains cannot exhaust recursion."""
        expansions = {256 + i: pair for i, pair in enumerate(self.merges)}
        output = bytearray()
        for index, token in enumerate(token_ids):
            if (
                isinstance(token, bool)
                or not isinstance(token, int)
                or token < 0
                or token >= self.vocab_size
            ):
                raise ValueError(f"token ID at index {index} is outside the tokenizer vocabulary")
            pending = [token]
            while pending:
                current = pending.pop()
                if current < 256:
                    output.append(current)
                else:
                    left, right = expansions[current]
                    pending.append(right)
                    pending.append(left)
        return output.decode("utf-8", errors="replace")

    def to_dict(self):
        return {"type": "byte-bpe-v1", "vocab_size": self.vocab_size,
                "merges": [list(pair) for pair in self.merges]}

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError("tokenizer metadata must be an object")
        if payload.get("type") != "byte-bpe-v1":
            raise ValueError("unsupported tokenizer format")
        if "merges" not in payload or not isinstance(payload["merges"], list):
            raise ValueError("tokenizer metadata must contain a merge list")
        vocab_size = payload.get("vocab_size")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ValueError("tokenizer vocabulary size must be an integer")
        tokenizer = cls(payload["merges"])
        if tokenizer.vocab_size != vocab_size:
            raise ValueError("tokenizer vocabulary size does not match merges")
        return tokenizer
