"""Offline retrieval evaluation for annotated query/memory relevance sets."""
import io
import json
from pathlib import Path

from .secure_io import open_private_read


def _validate_k(k):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")


def _validate_ids(values, field):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{field} must be a list of positive integer IDs")
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{field}[{index}] must be a positive integer")


def _validate_case(case, index, default_user_id=None):
    if not isinstance(case, dict):
        raise ValueError(f"case {index} must be a JSON object")
    query = case.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"case {index} query must be a non-empty string")
    if "user_id" in case:
        user_id = case["user_id"]
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"case {index} user_id must be a non-empty string")
    else:
        user_id = default_user_id
    relevant_ids = case.get("relevant_memory_ids", [])
    _validate_ids(relevant_ids, f"case {index} relevant_memory_ids")
    validated = {
        "query": query,
        "relevant_memory_ids": list(relevant_ids),
    }
    if user_id is not None:
        validated["user_id"] = user_id
    return validated


def score_ranking(ranked_ids, relevant_ids, k=5):
    _validate_k(k)
    _validate_ids(ranked_ids, "ranked_ids")
    _validate_ids(relevant_ids, "relevant_ids")
    relevant = set(relevant_ids)
    if not relevant:
        return {
            "precision_at_k": None, "recall_at_k": None,
            "reciprocal_rank": None, "hits": 0,
            "no_gold_evidence": True,
        }
    ranked = list(ranked_ids[:k])
    hits = [1 if item in relevant else 0 for item in ranked]
    hit_count = sum(hits)
    precision = hit_count / max(1, k)
    recall = hit_count / len(relevant)
    reciprocal_rank = next((1.0 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0)
    return {
        "precision_at_k": precision, "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank, "hits": hit_count,
        "no_gold_evidence": False,
    }


def evaluate_cases(store, cases, user_id, mode="hybrid", k=5, embed_fn=None,
                   embedding_model="legacy-unspecified"):
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    if not isinstance(mode, str) or mode not in {"lexical", "semantic", "hybrid"}:
        raise ValueError("mode must be lexical, semantic, or hybrid")
    _validate_k(k)
    if not isinstance(cases, (list, tuple)):
        raise ValueError("cases must be a list")
    # Validate the complete input before any embedding callback or store access.
    validated = [
        _validate_case(case, index, user_id)
        for index, case in enumerate(cases)
    ]
    rows = []
    for case in validated:
        query = case["query"]
        case_user = case["user_id"]
        vector = None
        if mode in {"semantic", "hybrid"} and embed_fn:
            try:
                vector = embed_fn(query)
            except Exception:
                vector = None
        results = store.search(
            case_user, query, query_embedding=vector, limit=k, mode=mode,
            query_embedding_model=embedding_model if vector is not None else None,
        )
        scores = score_ranking(
            [item["id"] for item in results], case["relevant_memory_ids"], k
        )
        rows.append({
            "query": query, "user_id": case_user, **scores,
            "retrieved_ids": [int(item["id"]) for item in results],
        })
    n = len(rows)
    metric_keys = ("precision_at_k", "recall_at_k", "reciprocal_rank")
    metrics = {}
    for key in metric_keys:
        values = [row[key] for row in rows if row[key] is not None]
        metrics[key] = sum(values) / len(values) if values else None
    no_gold = sum(1 for row in rows if row["no_gold_evidence"])
    return {
        "mode": mode, "k": k, "cases": n,
        "cases_with_gold_evidence": n - no_gold,
        "no_gold_evidence_cases": no_gold,
        "metrics": metrics, "results": rows,
    }


def load_cases(path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with open_private_read(path, "retrieval evaluation cases") as binary_handle, io.TextIOWrapper(binary_handle, encoding="utf-8") as handle:
            payload = [json.loads(line) for line in handle if line.strip()]
    else:
        with open_private_read(path, "retrieval evaluation cases") as binary_handle, io.TextIOWrapper(binary_handle, encoding="utf-8") as handle:
            payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("Evaluation data must contain a list of cases")
    return [
        _validate_case(case, index)
        for index, case in enumerate(payload)
    ]
