"""Aggregate-only lexical evidence coverage diagnostic for MemoryAgentBench.

For each QA pair, check whether a normalized answer alias occurs literally in
any BM25-ranked chunk at K=1/5/10, and in the full context (oracle ceiling).
This is a lexical proxy, not semantic evidence recall or answer accuracy.
Input/output files contain benchmark text locally; the report contains counts only.
"""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

ARTICLE_RE = re.compile(r"\\b(a|an|the)\\b")


def normalize_answer(text):
    text = str(text).lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = ARTICLE_RE.sub(" ", text)
    return " ".join(text.split())


def flatten_aliases(values):
    result = []
    for value in values:
        if isinstance(value, list):
            result.extend(flatten_aliases(value))
        elif isinstance(value, str):
            normalized = normalize_answer(value)
            if normalized:
                result.append(normalized)
    return result


def bm25_scores(query, documents):
    """Small dependency-free Okapi BM25 implementation."""
    tokenize = lambda value: re.findall(r"[a-z0-9_]+", str(value).lower())
    terms = set(tokenize(query))
    docs = [tokenize(doc) for doc in documents]
    count = len(docs)
    if not count or not terms:
        return [0.0] * count
    lengths = [len(doc) for doc in docs]
    avg_len = sum(lengths) / count or 1.0
    dfs = {term: sum(term in set(doc) for doc in docs) for term in terms}
    scores = []
    for doc, length in zip(docs, lengths):
        freqs = defaultdict(int)
        for term in doc:
            freqs[term] += 1
        score = 0.0
        for term in terms:
            freq = freqs[term]
            if not freq:
                continue
            idf = __import__("math").log(1 + (count - dfs[term] + 0.5) / (dfs[term] + 0.5))
            score += idf * freq * 2.5 / (freq + 1.5 * (0.25 + 0.75 * length / avg_len))
        scores.append(score)
    return scores


def alias_covered(chunks, aliases):
    if not aliases:
        return False
    normalized_chunks = [normalize_answer(chunk) for chunk in chunks]
    return any(alias in chunk for alias in aliases for chunk in normalized_chunks)


def evaluate(prepared_rows, ks=(1, 5, 10)):
    aggregates = defaultdict(lambda: defaultdict(lambda: {"covered": 0, "questions": 0}))
    for context in prepared_rows:
        chunks = context["chunks"]
        if not chunks:
            raise ValueError("prepared context has no chunks")
        source = context["source"]
        for pair in context["qa_pairs"]:
            aliases = flatten_aliases(pair.get("answers", []))
            if not aliases:
                raise ValueError("question has no non-empty normalized answer aliases")
            scores = bm25_scores(pair["question"], chunks)
            ranked_indices = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
            for k in ks:
                key = f"bm25_top_{k}"
                bucket = aggregates[source][key]
                bucket["questions"] += 1
                bucket["covered"] += int(alias_covered(
                    [chunks[i] for i in ranked_indices[:k]], aliases
                ))
            bucket = aggregates[source]["full_context"]
            bucket["questions"] += 1
            bucket["covered"] += int(alias_covered(chunks, aliases))

    source_reports = {}
    total = defaultdict(lambda: {"covered": 0, "questions": 0})
    for source, measures in sorted(aggregates.items()):
        source_reports[source] = {}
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
        "interpretation": "lexical evidence-coverage proxy only; not semantic recall or answer accuracy",
        "sources": source_reports,
        "overall": overall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    with Path(args.prepared).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{args.prepared}:{line_no}: invalid JSON") from exc
    report = evaluate(rows)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
