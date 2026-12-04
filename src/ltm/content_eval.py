"""Controlled content-generation comparisons and human-rating templates."""
import csv
import io
import json
import random
from pathlib import Path

from .content import create_content, editorial_review, revise_content
from .secure_io import write_private_text

RATING_FIELDS = (
    "relevance", "personalization", "factual_consistency", "style_consistency",
    "completeness", "readability", "unsupported_claims",
)


def load_content_cases(path):
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or not payload:
        raise ValueError("Content evaluation dataset must be a non-empty JSON list")
    for index, case in enumerate(payload):
        if not isinstance(case, dict) or "topic" not in case or not str(case["topic"]).strip():
            raise ValueError(f"Case {index} must be an object with a non-empty topic")
    return payload


def run_content_evaluation(store, user_id, cases, output_dir, top_k=5,
                           include_review=True, generator=None, retriever=None,
                           random_seed=2026):
    """Generate matched drafts, a private provenance manifest, and blinded rating rows.

    Draft filenames contain only blind IDs. Keep manifest.jsonl private: it maps
    blind IDs to experimental conditions and memory provenance.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not cases:
        raise ValueError("cases must not be empty")
    output = Path(output_dir)
    drafts_dir = output / "drafts"
    reviewer_packet = output / "reviewer_packet"
    reviewer_drafts_dir = reviewer_packet / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    reviewer_drafts_dir.mkdir(parents=True, exist_ok=True)
    records = []
    total_conditions = 3 if include_review else 2
    blind_ids = [f"D{number:04d}" for number in range(1, len(cases) * total_conditions + 1)]
    rng = random.Random(random_seed)
    rng.shuffle(blind_ids)
    blind_id_iter = iter(blind_ids)
    for index, case in enumerate(cases, start=1):
        common = {key: case.get(key, default) for key, default in {
            "topic": "", "content_type": "blog", "audience": "general readers",
            "tone": "professional", "length": "medium", "keywords": [], "instructions": "",
        }.items()}
        common.update({"top_k": top_k, "generator": generator, "retriever": retriever})
        conditions = [("no_memory", False), ("memory", True)]
        if include_review:
            conditions.append(("memory_plus_review", True))
        for condition, use_memory in conditions:
            result = create_content(store, user_id, use_memory=use_memory, **common)
            blind_id = next(blind_id_iter)
            filename = f"{blind_id}.md"
            final_content = result["content"]
            record = {
                "blind_draft_id": blind_id,
                "case_id": case.get("id", f"case-{index:03d}"),
                "condition": condition,
                "draft_file": f"drafts/{filename}",
                "content_type": result["content_type"],
                "topic": result["topic"],
                "memory_count": result["memory_count"],
                "memory_ids": result["memory_ids"],
            }
            if condition == "memory_plus_review":
                review = editorial_review(result["content"], generator=generator)
                review_text = json.dumps(review, ensure_ascii=False, indent=2)
                pre_review_path = output / "intermediate"
                pre_review_path.mkdir(parents=True, exist_ok=True)
                pre_review_filename = f"{blind_id}.pre-review.md"
                write_private_text(
                    pre_review_path / pre_review_filename,
                    result["content"].rstrip() + "\n",
                )
                final_content = revise_content(
                    result["content"],
                    "Apply the following editorial review to improve the draft. "
                    "Preserve supported facts, do not introduce unsupported claims, "
                    "and keep the original brief, audience, and tone.\n\n"
                    + review_text,
                    generator=generator,
                )
                record["editorial_review"] = review
                record["pre_review_draft_file"] = f"intermediate/{pre_review_filename}"
            # Keep the reviewer-facing packet physically separate from the
            # provenance manifest and operator summary in the output root.
            draft_text = final_content.rstrip() + "\n"
            write_private_text(drafts_dir / filename, draft_text)
            write_private_text(reviewer_drafts_dir / filename, draft_text)
            record["review_applied"] = condition == "memory_plus_review"
            records.append(record)

    manifest_text = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    )
    write_private_text(output / "manifest.jsonl", manifest_text)

    # One row per draft is a starting template. Add one duplicate row per
    # additional reviewer and fill reviewer_id; do not share the manifest.
    rating_ids = [record["blind_draft_id"] for record in records]
    rng.shuffle(rating_ids)
    ratings_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        ratings_buffer,
        fieldnames=["reviewer_id", "blind_draft_id", *RATING_FIELDS, "reviewer_notes"],
    )
    writer.writeheader()
    for blind_id in rating_ids:
        writer.writerow({"reviewer_id": "", "blind_draft_id": blind_id})
    ratings_text = ratings_buffer.getvalue()
    write_private_text(output / "ratings_template.csv", ratings_text)
    write_private_text(reviewer_packet / "ratings_template.csv", ratings_text)
    write_private_text(
        reviewer_packet / "README.txt",
        "BLINDED CONTENT REVIEW PACKET\\n\\n"
        "Rate each draft using only its opaque draft ID. Do not attempt to infer "
        "or discuss experimental conditions. Enter your reviewer ID and ratings "
        "in ratings_template.csv; duplicate a draft row if multiple ratings are "
        "requested from you. Do not rename draft files or add condition labels. "
        "Return the completed ratings sheet separately from the drafts.\\n",
    )

    summary = {
        "cases": len(cases),
        "drafts": len(records),
        "conditions": list(dict.fromkeys(record["condition"] for record in records)),
        "rating_fields": list(RATING_FIELDS),
        "rating_order_seed": random_seed,
        "manifest_is_private": True,
        "reviewer_packet": "reviewer_packet/",
        "reviewer_packet_excludes_manifest": True,
        "note": (
            "No quality scores are inferred. Complete ratings_template.csv with "
            "blinded human ratings; duplicate rows for additional reviewers."
        ),
    }
    write_private_text(
        output / "summary.json", json.dumps(summary, indent=2) + "\n"
    )
    return summary
