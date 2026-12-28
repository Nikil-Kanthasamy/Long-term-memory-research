"""Aggregate-only lexical evidence coverage diagnostic for MemoryAgentBench.

For each QA pair, check whether a normalized answer alias occurs literally in
any BM25-ranked chunk at K=1/5/10, and in the full context (oracle ceiling).
This is a lexical proxy, not semantic evidence recall or answer accuracy.
Input/output files contain benchmark text locally; the report contains counts only.
"""
import argparse
import hashlib
import json
import sys
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import read_private_bytes, validate_distinct_output_paths, write_private_json
from src.ltm.memoryagentbench_artifacts import count_prepared_contexts_and_questions
from evaluate_memoryagentbench_evidence import (
    read_jsonl_with_sha256, verify_prepared_manifest,
)

ARTICLE_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text):
    text = str(text).lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = ARTICLE_RE.sub(" ", text)
    return " ".join(text.split())


def flatten_aliases(values):
    result = []
    pending = list(reversed(values))
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(reversed(value))
        elif isinstance(value, str):
            normalized = normalize_answer(value)
            if normalized:
                result.append(normalized)
    return result


def prepare_bm25_documents(documents):
    """Tokenize each chunk once per context and cache corpus statistics."""
    tokenize = lambda value: re.findall(r"[a-z0-9_]+", str(value).lower())
    tokens = [tokenize(document) for document in documents]
    lengths = [len(doc) for doc in tokens]
    frequencies = [Counter(doc) for doc in tokens]
    document_terms = [set(freq) for freq in frequencies]
    dfs = defaultdict(int)
    for terms in document_terms:
        for term in terms:
            dfs[term] += 1
    normalized_chunks = [normalize_answer(document) for document in documents]
    return frequencies, lengths, document_terms, dict(dfs), (sum(lengths) / len(lengths) if lengths else 0.0), normalized_chunks


def bm25_ranked_indices(query, prepared):
    """Return BM25-ranked chunk indices using cached document statistics."""
    import math
    frequencies, lengths, document_terms, dfs, avg_len, _ = prepared
    terms = set(re.findall(r"[a-z0-9_]+", str(query).lower()))
    count = len(frequencies)
    if not count or not terms:
        return list(range(count))
    scores = []
    for index, (length, present) in enumerate(zip(lengths, document_terms)):
        freqs = frequencies[index]
        score = 0.0
        for term in terms:
            freq = freqs.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (count - dfs.get(term, 0) + 0.5) / (dfs.get(term, 0) + 0.5))
            score += idf * freq * 2.5 / (freq + 1.5 * (0.25 + 0.75 * length / (avg_len or 1.0)))
        scores.append((score, index))
    scores.sort(key=lambda pair: (-pair[0], pair[1]))
    return [index for _, index in scores]


def retrieval_query(pair, source, eventqa_query_mode="previous_event_only_candidate_blind"):
    """Build an explicitly selected EventQA query; never silently strip candidate text."""
    if source.startswith("eventqa_"):
        if eventqa_query_mode == "full_question":
            question = pair.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("question must be non-empty text")
            return question, "full_question"
        if eventqa_query_mode != "previous_event_only_candidate_blind":
            raise ValueError("unsupported EventQA query mode")
        previous_event = pair.get("previous_event")
        if isinstance(previous_event, str):
            query = previous_event.strip()
        elif isinstance(previous_event, list):
            if any(not isinstance(value, str) for value in previous_event):
                raise ValueError("previous_event list must contain only strings")
            query = " ".join(value.strip() for value in previous_event if value.strip())
        else:
            query = ""
        if not query:
            raise ValueError("EventQA question is missing previous_event retrieval context")
        return query, "previous_event_only_candidate_blind"
    question = pair.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be non-empty text")
    return question, "full_question"


def alias_covered(normalized_chunks, aliases):
    if not aliases:
        return False
    # Match complete normalized token sequences. Plain substring matching
    # incorrectly counts aliases such as "ann" inside "annual" as evidence.
    return any(
        f" {alias} " in f" {chunk} "
        for alias in aliases
        for chunk in normalized_chunks
    )


def evaluate(prepared_rows, ks=(1, 5, 10), eventqa_query_mode="previous_event_only_candidate_blind"):
    if not isinstance(prepared_rows, (list, tuple)):
        raise ValueError("prepared rows must be a list or tuple")
    if eventqa_query_mode not in ("previous_event_only_candidate_blind", "full_question"):
        raise ValueError("unsupported EventQA query mode")
    if (not isinstance(ks, (list, tuple)) or not ks
            or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks)
            or len(set(ks)) != len(ks)):
        raise ValueError("ks must contain distinct positive integers")
    aggregates = defaultdict(lambda: defaultdict(lambda: {"covered": 0, "questions": 0}))
    for row_index, context in enumerate(prepared_rows):
        if not isinstance(context, dict):
            raise ValueError(f"prepared context row {row_index} must be a JSON object")
        chunks = context.get("chunks")
        if (not isinstance(chunks, list) or not chunks
                or any(not isinstance(chunk, str) or not chunk.strip() for chunk in chunks)):
            raise ValueError(f"prepared context row {row_index} must contain a non-empty list of non-empty string chunks")
        source = context.get("source")
        if (not isinstance(source, str) or not source.strip()
                or source != source.strip()):
            raise ValueError(f"prepared context row {row_index} source must be a trimmed, non-empty string")
        qa_pairs = context.get("qa_pairs")
        if not isinstance(qa_pairs, list):
            raise ValueError(f"prepared context row {row_index} qa_pairs must be a list")
        prepared_documents = prepare_bm25_documents(chunks)
        normalized_chunks = prepared_documents[5]
        for pair_index, pair in enumerate(qa_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"prepared QA pair {row_index}:{pair_index} must be a JSON object")
            answers = pair.get("answers")
            if not isinstance(answers, list):
                raise ValueError(f"prepared QA pair {row_index}:{pair_index} answers must be a list")
            pending_aliases = list(reversed(answers))
            while pending_aliases:
                value = pending_aliases.pop()
                if isinstance(value, list):
                    pending_aliases.extend(reversed(value))
                elif not isinstance(value, str):
                    raise ValueError(
                        f"prepared QA pair {row_index}:{pair_index} answer aliases must contain only strings or lists"
                    )
            aliases = flatten_aliases(answers)
            if not aliases:
                raise ValueError("question has no non-empty normalized answer aliases")
            query, _ = retrieval_query(pair, source, eventqa_query_mode)
            ranked_indices = bm25_ranked_indices(query, prepared_documents)
            for k in ks:
                key = f"bm25_top_{k}"
                bucket = aggregates[source][key]
                bucket["questions"] += 1
                bucket["covered"] += int(alias_covered(
                    [normalized_chunks[i] for i in ranked_indices[:k]], aliases
                ))
            bucket = aggregates[source]["full_context"]
            bucket["questions"] += 1
            bucket["covered"] += int(alias_covered(normalized_chunks, aliases))

    source_reports = {}
    query_protocols = {}
    total = defaultdict(lambda: {"covered": 0, "questions": 0})
    for source, measures in sorted(aggregates.items()):
        source_reports[source] = {}
        query_protocols[source] = (
            eventqa_query_mode if source.startswith("eventqa_") else "full_question"
        )
        for metric, counts in sorted(measures.items()):
            source_reports[source][metric] = {
                **counts,
                "coverage": counts["covered"] / counts["questions"] if counts["questions"] else 0.0,
            }
            total[metric]["covered"] += counts["covered"]
            total[metric]["questions"] += counts["questions"]
    overall = {
        metric: {
            **counts,
            "coverage": counts["covered"] / counts["questions"] if counts["questions"] else 0.0,
        }
        for metric, counts in sorted(total.items())
    }
    return {
        "benchmark": "MemoryAgentBench",
        "diagnostic": "literal normalized answer-alias occurrence in retrieved chunks",
        "interpretation": (
            "lexical answer-alias containment only; not semantic recall or answer accuracy. "
            "Pooled overall values mix heterogeneous tasks and query protocols and must not "
            "be interpreted as a cross-task retrieval score."
        ),
        "query_protocols": query_protocols,
        "sources": source_reports,
        "overall": overall,
    }


def _reject_path_aliases(parser, named_paths):
    resolved = []
    for label, original in named_paths:
        path = original.expanduser().resolve()
        for previous_label, previous_original, previous_path in resolved:
            if path == previous_path or (
                original.exists() and previous_original.exists()
                and original.samefile(previous_original)
            ):
                parser.error(f"{label} must refer to a different file than {previous_label}")
        resolved.append((label, original, path))


def validate_prepared_manifest_counts(manifest, prepared_rows):
    """Require prepared context/question counts to match the verified JSONL."""
    if not isinstance(manifest, dict):
        raise ValueError("prepared manifest must be a JSON object")
    for field in ("prepared_contexts", "prepared_questions"):
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"prepared manifest {field} is invalid")
    context_count, question_count = count_prepared_contexts_and_questions(
        prepared_rows
    )
    if manifest["prepared_contexts"] != context_count:
        raise ValueError("prepared context count does not match its provenance manifest")
    if manifest["prepared_questions"] != question_count:
        raise ValueError("prepared question count does not match its provenance manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace the aggregate report")
    parser.add_argument(
        "--eventqa-query-mode",
        choices=("previous_event_only_candidate_blind", "full_question"),
        default="previous_event_only_candidate_blind",
        help="EventQA query arm; full_question may include answer choices and is not candidate-blind.",
    )
    args = parser.parse_args()
    try:
        validate_distinct_output_paths(
            {
                "prepared input": args.prepared,
                "prepared provenance manifest": str(args.prepared) + ".manifest.json",
            },
            {"report output": args.output},
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    manifest_path = Path(str(args.prepared) + ".manifest.json")
    try:
        rows, prepared_digest = read_jsonl_with_sha256(args.prepared)
        manifest_payload = read_private_bytes(manifest_path, "prepared manifest")
        prepared_manifest = verify_prepared_manifest(
            args.prepared, prepared_digest=prepared_digest,
            manifest_payload=manifest_payload,
        )
        validate_prepared_manifest_counts(prepared_manifest, rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = evaluate(rows, eventqa_query_mode=args.eventqa_query_mode)
    report["reproducibility"] = {
        "dataset_id": prepared_manifest["dataset_id"],
        "dataset_revision": prepared_manifest["dataset_revision"],
        "prepared_split": prepared_manifest["split"],
        "prepared_jsonl_sha256": prepared_digest,
        "prepared_manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_private_json(destination, report, overwrite=args.overwrite)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
