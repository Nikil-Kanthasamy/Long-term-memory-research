"""Small decoder-only Transformer language model trained from random initialization.

This module is optional: install requirements-tiny-lm.txt to use it. The
byte tokenizer deliberately has a fixed 256-token vocabulary, avoiding any
pretrained tokenizer or downloaded model weights.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class TinyLMConfig:
    vocab_size: int = 256
    block_size: int = 256
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    copy_enabled: bool = False

    def __post_init__(self):
        for name in ("vocab_size", "block_size", "d_model", "n_heads", "n_layers"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout <= 1
        ):
            raise ValueError("dropout must be finite and between 0 and 1")
        if type(self.copy_enabled) is not bool:
            raise ValueError("copy_enabled must be a boolean")


class ByteTokenizer:
    """UTF-8 byte tokenizer with no learned or downloaded vocabulary."""

    vocab_size = 256

    @staticmethod
    def encode(text):
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(token_ids):
        output = bytearray()
        for index, token in enumerate(token_ids):
            if (
                isinstance(token, bool)
                or not isinstance(token, int)
                or token < 0
                or token >= ByteTokenizer.vocab_size
            ):
                raise ValueError(
                    f"token ID at index {index} is outside the tokenizer vocabulary"
                )
            output.append(token)
        return output.decode("utf-8", errors="replace")


def build_memory_prompt(question, memories, block_size, include_memory=True, reserve_new_tokens=32, tokenizer=None):
    """Fit memory and question into the byte context without dropping the memory prefix.

    The question is prioritized; remaining context is allocated to the leading
    bytes of retrieved memory. This prevents a long prompt header from silently
    evicting all evidence when the caller truncates to the model context window.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if type(reserve_new_tokens) is not int or reserve_new_tokens < 0:
        raise ValueError("reserve_new_tokens must be a non-negative integer")
    if type(include_memory) is not bool:
        raise ValueError("include_memory must be a boolean")
    if not isinstance(question, str):
        raise ValueError("question must be a string")
    tokenizer = tokenizer or ByteTokenizer()
    question_ids = tokenizer.encode(f"Q:{question}\nA:")
    if len(question_ids) >= block_size:
        question_ids = question_ids[-block_size:]
    # Leave room for generated answer bytes so retrieved evidence does not
    # immediately slide out of the causal context window during decoding.
    generation_reserve = min(max(0, reserve_new_tokens), block_size // 2)
    prompt_budget = max(1, block_size - generation_reserve)
    if len(question_ids) > prompt_budget:
        question_ids = question_ids[-prompt_budget:]
    available = prompt_budget - len(question_ids)
    memory_ids = []
    if include_memory and memories and available > 0:
        memory_text = "M:" + "\n".join(str(item) for item in memories) + "\n"
        memory_ids = tokenizer.encode(memory_text)[:available]
    return tokenizer.decode(memory_ids + question_ids)


class TinyLanguageModel(nn.Module):
    """Compact GPT-style causal Transformer; all weights start randomly."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TinyLMConfig()
        c = self.config
        if c.d_model % c.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.token_embedding = nn.Embedding(c.vocab_size, c.d_model)
        self.position_embedding = nn.Embedding(c.block_size, c.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=4 * c.d_model,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=c.n_layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(c.d_model)
        self.output = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight
        if c.copy_enabled:
            # Pointer head: query each prediction position against token embeddings
            # already present in its causal context, then scatter attention mass
            # onto the corresponding vocabulary IDs.
            self.copy_query = nn.Linear(c.d_model, c.d_model, bias=False)
            self.copy_gate = nn.Linear(c.d_model, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, targets=None, return_copy_attention=False, return_hidden=False):
        batch, length = input_ids.shape
        if length > self.config.block_size:
            raise ValueError("input exceeds configured block_size")
        positions = torch.arange(length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        # True entries are masked by PyTorch: tokens cannot attend to the future.
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=input_ids.device),
            diagonal=1,
        )
        hidden = self.blocks(hidden, mask=causal_mask)
        normalized_hidden = self.final_norm(hidden)
        logits = self.output(normalized_hidden)
        if self.config.copy_enabled:
            keys = self.token_embedding(input_ids)
            queries = self.copy_query(normalized_hidden)
            copy_scores = torch.matmul(queries, keys.transpose(1, 2))
            copy_scores = copy_scores / (self.config.d_model ** 0.5)
            copy_scores = copy_scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
            copy_attention = F.softmax(copy_scores, dim=-1)
            copy_probs = torch.zeros_like(logits).scatter_add(
                dim=-1,
                index=input_ids.unsqueeze(1).expand(-1, length, -1),
                src=copy_attention,
            )
            generation_gate = torch.sigmoid(self.copy_gate(normalized_hidden))
            vocab_probs = F.softmax(logits, dim=-1)
            mixed_probs = generation_gate * vocab_probs + (1.0 - generation_gate) * copy_probs
            logits = torch.log(mixed_probs.clamp_min(1e-9))
        else:
            copy_attention = None
        if return_copy_attention and not self.config.copy_enabled:
            raise ValueError("copy attention requires copy_enabled=True")
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(batch * length, self.config.vocab_size),
                targets.reshape(batch * length),
            )
        if return_copy_attention and return_hidden:
            return logits, loss, copy_attention, normalized_hidden
        if return_copy_attention:
            return logits, loss, copy_attention
        if return_hidden:
            return logits, loss, normalized_hidden
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=200, temperature=0.8, top_k=40, stop_sequence_ids=None):
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        if (
            not torch.is_tensor(input_ids) or input_ids.ndim != 2
            or input_ids.size(0) < 1 or input_ids.size(1) < 1
            or input_ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("input_ids must be a non-empty 2D integer tensor")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input_ids contain token IDs outside the configured vocabulary")
        if stop_sequence_ids is not None:
            if not isinstance(stop_sequence_ids, (list, tuple)) or any(
                type(token) is not int or token < 0 or token >= self.config.vocab_size
                for token in stop_sequence_ids
            ):
                raise ValueError("stop_sequence_ids must be a list or tuple of valid token IDs")
        self.eval()
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.block_size:]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k and top_k > 0:
                count = min(int(top_k), logits.size(-1))
                threshold = torch.topk(logits, count).values[:, [-1]]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            input_ids = torch.cat((input_ids, next_token), dim=1)
            if stop_sequence_ids:
                stop = [int(token) for token in stop_sequence_ids]
                if stop and input_ids.size(1) >= len(stop):
                    suffixes = input_ids[:, -len(stop):].tolist()
                    if all(suffix == stop for suffix in suffixes):
                        break
        return input_ids

    def checkpoint(self):
        return {
            "format_version": 1,
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }

    @classmethod
    def from_checkpoint(cls, checkpoint, map_location="cpu"):
        if not isinstance(checkpoint, dict):
            raise ValueError("model checkpoint must be an object")
        version = checkpoint.get("format_version", 1)
        if type(version) is not int or version != 1:
            raise ValueError(f"unsupported TinyLM checkpoint format version: {version!r}")
        config_data = checkpoint.get("config")
        state_dict = checkpoint.get("state_dict")
        if not isinstance(config_data, dict):
            raise ValueError("checkpoint config must be an object")
        if not isinstance(state_dict, dict):
            raise ValueError("checkpoint state_dict must be an object")
        try:
            config = TinyLMConfig(**config_data)
            model = cls(config)
            model.load_state_dict(state_dict)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"invalid TinyLM checkpoint contents: {error}") from error
        return model.to(map_location)


def load_checkpoint(path, map_location="cpu"):
    """Load tensor-and-primitive checkpoints without enabling pickle execution.

    Checkpoints from the TinyLM scripts contain tensors and plain Python
    containers/scalars only. Deliberately do not fall back to unrestricted
    pickle loading when a checkpoint contains unsupported objects.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as error:
        raise RuntimeError(
            "This PyTorch version does not support safe weights-only checkpoint "
            "loading; upgrade PyTorch rather than loading this file unsafely."
        ) from error


def byte_tokenizer_from_checkpoint(checkpoint):
    """Require the UTF-8 byte encoding used by extractive span experiments."""
    tokenizer = tokenizer_from_checkpoint(checkpoint)
    if not isinstance(tokenizer, ByteTokenizer):
        raise ValueError(
            "this experiment requires a utf8-byte-v1 checkpoint; "
            "byte-BPE checkpoints use incompatible token IDs"
        )
    return tokenizer


def tokenizer_from_checkpoint(checkpoint, allow_legacy_missing=False):
    """Restore tokenizer metadata and verify its vocabulary matches the model."""
    if not isinstance(checkpoint, dict):
        raise ValueError("model checkpoint must be an object")
    if "tokenizer" not in checkpoint:
        if allow_legacy_missing:
            tokenizer = ByteTokenizer()
        else:
            raise ValueError(
                "checkpoint is missing tokenizer metadata; pass "
                "--legacy-byte-tokenizer only for a known legacy byte-tokenizer checkpoint"
            )
    else:
        metadata = checkpoint["tokenizer"]
        if metadata == "utf8-byte-v1":
            tokenizer = ByteTokenizer()
        elif isinstance(metadata, dict) and metadata.get("type") == "byte-bpe-v1":
            from src.ltm.bpe_tokenizer import ByteBPETokenizer
            tokenizer = ByteBPETokenizer.from_dict(metadata)
        else:
            raise ValueError("checkpoint contains unsupported or malformed tokenizer metadata")

    model_checkpoint = checkpoint
    if "config" not in model_checkpoint and isinstance(checkpoint.get("model"), dict):
        model_checkpoint = checkpoint["model"]
    if "config" in model_checkpoint:
        config = model_checkpoint["config"]
        if not isinstance(config, dict):
            raise ValueError("checkpoint model config must be an object")
        model_vocab_size = config.get("vocab_size")
        if (
            isinstance(model_vocab_size, bool)
            or not isinstance(model_vocab_size, int)
            or model_vocab_size < 256
        ):
            raise ValueError("checkpoint model vocabulary size must be an integer of at least 256")
        if not isinstance(tokenizer, ByteTokenizer) and model_vocab_size != tokenizer.vocab_size:
            raise ValueError(
                "checkpoint model vocabulary size does not match tokenizer metadata"
            )
    return tokenizer
