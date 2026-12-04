"""Prepare primary MemoryAgentBench contexts as ordered, local chunk groups.

This reproduces the upstream sentence-boundary chunking algorithm for EventQA
and FactConsolidation. Output contains benchmark text and must stay local under
the git-ignored data/ directory; never upload or commit it.
"""
import argparse
import json
from pathlib import Path

from src.ltm.secure_io import write_private_text

PRIMARY_PREFIXES = ("eventqa_", "factconsolidation_")
QUESTION_METADATA_FIELDS = (
    "qa_pair_ids", "question_ids", "question_dates",
    "question_types", "previous_events",
)
QUESTION_METADATA_OUTPUT_NAMES = {
    "qa_pair_ids": "qa_pair_id",
    "question_ids": "question_id",
    "question_dates": "question_date",
    "question_types": "question_type",
    "previous_events": "previous_event",
}


def _official_tokenizer():
    try:
        import nltk
        import tiktoken
    except ImportError as exc:
        raise SystemExit(
            "Install optional chunking dependencies: pip install nltk tiktoken"
        ) from exc
    nltk.download("punkt", quiet=True)
    # Newer NLTK releases split the punkt tables into a separate package.
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    encoding = tiktoken.encoding_for_model("gpt-4o-mini")
    return nltk.sent_tokenize, lambda sentence: len(
        encoding.encode(sentence, allowed_special={"<|endoftext|>"})
    )


def chunk_text_into_sentences(text, chunk_size=4096, sentence_splitter=None,
                              token_counter=None):
    """Match upstream chunk_text_into_sentences (sentence boundaries, token cap).

    The upstream implementation does not count inter-sentence spaces. We retain
    that behavior for parity. A single sentence longer than chunk_size remains
    intact, also matching upstream behavior.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if sentence_splitter is None or token_counter is None:
        default_splitter, default_counter = _official_tokenizer()
        sentence_splitter = sentence_splitter or default_splitter
        token_counter = token_counter or default_counter

    chunks = []
    current_sentences = []
    current_tokens = 0
    for sentence in sentence_splitter(text):
        sentence_tokens = token_counter(sentence)
        if current_tokens + sentence_tokens > chunk_size:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
            current_sentences = [sentence]
            current_tokens = sentence_tokens
        else:
            current_sentences.append(sentence)
            current_tokens += sentence_tokens
    if current_sentences:
        chunks.append(" ".join(current_sentences))
    return chunks


def _metadata_value(metadata, field, index):
    value = metadata.get(field)
    if isinstance(value, list) and index < len(value):
        return value[index]
    return value


def prepare_rows(rows, split, chunk_size=4096, sentence_splitter=None,
                 token_counter=None):
    """Return one ordered record per primary source context row."""
    prepared = []
    for row_index, row in enumerate(rows):
        metadata = row.get("metadata") or {}
        source = str(metadata.get("source", "")).strip().lower()
        if not source.startswith(PRIMARY_PREFIXES):
            continue
        context = row.get("context")
        questions = row.get("questions")
        answers = row.get("answers")
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f"row {row_index + 1}: missing context")
        if not isinstance(questions, list) or not questions:
            raise ValueError(f"row {row_index + 1}: missing questions")
        if not isinstance(answers, list) or len(answers) != len(questions):
            raise ValueError(f"row {row_index + 1}: questions/answers misaligned")

        chunks = chunk_text_into_sentences(
            context, chunk_size, sentence_splitter, token_counter
        )
        if not chunks:
            raise ValueError(f"row {row_index + 1}: chunker returned no chunks")
        qa_pair_ids = metadata.get("qa_pair_ids")
        if qa_pair_ids is not None:
            if not isinstance(qa_pair_ids, list) or len(qa_pair_ids) != len(questions):
                raise ValueError(
                    f"row {row_index + 1}: metadata.qa_pair_ids must align with questions"
                )
            normalized_ids = [str(value) for value in qa_pair_ids]
            if any(not value.strip() for value in normalized_ids):
                raise ValueError(f"row {row_index + 1}: qa_pair_ids must be non-empty")
            if len(set(normalized_ids)) != len(normalized_ids):
                raise ValueError(f"row {row_index + 1}: qa_pair_ids must be unique")
        qa_pairs = []
        for index, (question, aliases) in enumerate(zip(questions, answers)):
            if not isinstance(question, str) or not question.strip():
                raise ValueError(
                    f"row {row_index + 1}: question at index {index} must be non-empty text"
                )
            if (
                not isinstance(aliases, list) or not aliases
                or any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
            ):
                raise ValueError(
                    f"row {row_index + 1}: answer aliases at index {index} "
                    "must be a non-empty list of non-empty strings"
                )
            pair = {"question": question, "answers": aliases}
            for field in QUESTION_METADATA_FIELDS:
                values = metadata.get(field)
                if values is None:
                    continue
                if not isinstance(values, list) or len(values) != len(questions):
                    raise ValueError(
                        f"row {row_index + 1}: metadata.{field} must align with questions"
                    )
                value = values[index]
                if value is not None:
                    pair[QUESTION_METADATA_OUTPUT_NAMES.get(field, field)] = value
            qa_pairs.append(pair)
        prepared.append({
            "split": split,
            "source": source,
            "context_index": row_index,
            "chunk_size": chunk_size,
            "chunks": chunks,
            "qa_pairs": qa_pairs,
        })
    return prepared


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", help="local JSONL from export_memoryagentbench.py")
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True, help="local output JSONL under data/")
    parser.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args()
    records = prepare_rows(read_jsonl(args.jsonl), args.split, args.chunk_size)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({
        "split": args.split,
        "primary_contexts": len(records),
        "chunks": sum(len(record["chunks"]) for record in records),
        "questions": sum(len(record["qa_pairs"]) for record in records),
        "output": str(destination),
        "contains_benchmark_text": True,
    }, indent=2))


if __name__ == "__main__":
    main()
