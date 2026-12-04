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
        "BLINDED CONTENT REVIEW PACKET\n\n"
        "Rate each draft using only its opaque draft ID. Do not attempt to infer "
        "or discuss experimental conditions. Enter your reviewer ID and ratings "
        "in ratings_template.csv; duplicate a draft row if multiple ratings are "
        "requested from you. Do not rename draft files or add condition labels. "
        "Return the completed ratings sheet separately from the drafts.\n",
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


def validate_content_ratings(ratings_path, manifest_path, output_path=None):
    """Validate blinded ratings and write a condition-level aggregate report.

    Scores are integers from 1 to 5; blank cells remain missing. Reviewer notes
    and reviewer identities are never copied into the aggregate report.
    """
    with Path(manifest_path).open(encoding="utf-8") as handle:
        manifest = [json.loads(line) for line in handle if line.strip()]
    if not manifest:
        raise ValueError("Content evaluation manifest must not be empty")
    mapping = {}
    for record in manifest:
        blind_id = record.get("blind_draft_id")
        case_id = record.get("case_id")
        condition = record.get("condition")
        if not all(isinstance(value, str) and value.strip()
                   for value in (blind_id, case_id, condition)):
            raise ValueError("Manifest records require draft, case, and condition IDs")
        if blind_id in mapping:
            raise ValueError(f"Duplicate draft ID in manifest: {blind_id}")
        mapping[blind_id] = {"case_id": case_id, "condition": condition}

    required = {"reviewer_id", "blind_draft_id", *RATING_FIELDS}
    seen = set()
    scores = {condition: {field: [] for field in RATING_FIELDS}
              for condition in sorted({item["condition"] for item in mapping.values()})}
    missing = {condition: {field: 0 for field in RATING_FIELDS} for condition in scores}
    reviewers = set()
    row_count = 0
    with Path(ratings_path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Ratings CSV is missing required columns")
        for line_number, row in enumerate(reader, start=2):
            reviewer = (row.get("reviewer_id") or "").strip()
            blind_id = (row.get("blind_draft_id") or "").strip()
            if not reviewer:
                raise ValueError(f"Missing reviewer_id on ratings row {line_number}")
            if blind_id not in mapping:
                raise ValueError(f"Unknown blind_draft_id on ratings row {line_number}")
            key = (reviewer, blind_id)
            if key in seen:
                raise ValueError(f"Duplicate reviewer/draft rating on row {line_number}")
            seen.add(key)
            reviewers.add(reviewer)
            condition = mapping[blind_id]["condition"]
            for field in RATING_FIELDS:
                raw = (row.get(field) or "").strip()
                if not raw:
                    missing[condition][field] += 1
                    continue
                try:
                    value = int(raw)
                except ValueError as exc:
                    raise ValueError(
                        f"{field} must be an integer from 1 to 5 on row {line_number}"
                    ) from exc
                if str(value) != raw or not 1 <= value <= 5:
                    raise ValueError(
                        f"{field} must be an integer from 1 to 5 on row {line_number}"
                    )
                scores[condition][field].append(value)
            row_count += 1

    report = {
        "schema_version": 1,
        "ratings_rows": row_count,
        "reviewer_count": len(reviewers),
        "draft_count": len(mapping),
        "missing_rating_cells": sum(sum(fields.values()) for fields in missing.values()),
        "conditions": {},
        "notes": [
            "Blank ratings are missing, never converted to zero.",
            "Reviewer identities and free-text notes are excluded.",
            "Unsupported-claims scores are reported as supplied; interpret their direction separately.",
            "This report is descriptive and does not establish statistical significance.",
        ],
    }
    for condition in scores:
        report["conditions"][condition] = {
            field: {
                "n": len(scores[condition][field]),
                "missing": missing[condition][field],
                "mean": (
                    sum(scores[condition][field]) / len(scores[condition][field])
                    if scores[condition][field] else None
                ),
            }
            for field in RATING_FIELDS
        }
    if output_path is not None:
        write_private_text(
            output_path, json.dumps(report, ensure_ascii=False, indent=2) + "\\n"
        )
    return report
