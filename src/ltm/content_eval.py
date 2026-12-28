"""Controlled content-generation comparisons and human-rating templates."""
import csv
import datetime
import io
import json
import os
import hashlib
import random
import shutil
from pathlib import Path

from .content import CONTENT_TYPES, LENGTH_TOKEN_BUDGETS, create_content, editorial_review, revise_content
from .secure_io import open_private_read, read_private_bytes, sha256_private_file, validate_distinct_output_paths, write_private_text

RATING_FIELDS = (
    "relevance", "personalization", "factual_consistency", "style_consistency",
    "completeness", "readability", "unsupported_claims",
)

RATING_RUBRIC = """# Content quality rating rubric

Score the draft against the supplied brief and its stated audience, tone, and
content type. Use the whole draft, not personal preference for a writing style.
Use integer scores only. Scores 2 and 4 are intermediate between the anchors.

For relevance, personalization, factual consistency, style consistency,
completeness, and readability: 1 = very poor, 3 = adequate, 5 = excellent.
Higher is better for these six dimensions.

- relevance: 1 = largely off-topic or misses the brief; 3 = addresses the main
  topic but misses notable requirements; 5 = directly fulfils the brief and
  keeps nearly all content focused on the requested purpose.
- personalization: 1 = ignores supplied audience/context or invents personal
  details; 3 = some appropriate adaptation but generic or uneven; 5 = clearly
  adapts to the supplied audience and context without inventing user facts.
- factual_consistency: 1 = major contradictions or factual errors; 3 = mostly
  plausible but contains a questionable or weakly supported statement; 5 = all
  checkable claims are consistent with the brief and supplied source material.
- style_consistency: 1 = substantially conflicts with requested tone or format;
  3 = generally appropriate with noticeable inconsistencies; 5 = consistently
  matches the requested tone, format, and voice.
- completeness: 1 = omits most essential requirements; 3 = covers the core but
  misses one or more meaningful requirements; 5 = covers all material
  requirements without important omissions.
- readability: 1 = difficult to follow; 3 = understandable but uneven or
  awkward; 5 = clear, coherent, well-structured, and easy to follow.

unsupported_claims uses the opposite direction: 1 = no identifiable
unsupported claims; 2 = one isolated, low-impact unsupported detail; 3 =
multiple unsupported details or one materially misleading claim; 4 = frequent
or materially consequential unsupported claims; 5 = pervasive unsupported
claims that substantially undermine trust. Higher is worse. Count claims that
cannot be supported by the brief or supplied source material; do not penalize
clearly labelled opinion, hypothetical examples, or ordinary connective prose.

Do not infer facts that are absent from the brief. If a claim cannot be checked
from the provided material, treat it as unsupported rather than assuming it is
true. Judge each dimension independently. Leave a field blank only when the
draft cannot reasonably be assessed for that dimension; explain the reason in
reviewer_notes without including sensitive information. Do not use zero.
"""


def _validate_content_case(case, index):
    if (
        not isinstance(case, dict)
        or not isinstance(case.get("topic"), str)
        or not case["topic"].strip()
    ):
        raise ValueError(
            f"Case {index} must be an object with a non-empty string topic"
        )
    content_type = case.get("content_type", "blog")
    if not isinstance(content_type, str) or content_type not in CONTENT_TYPES:
        raise ValueError(f"Case {index} has an unsupported content_type")
    length = case.get("length", "medium")
    if not isinstance(length, str) or length not in LENGTH_TOKEN_BUDGETS:
        raise ValueError(f"Case {index} has an unsupported length")
    for field, default in (("audience", "general readers"), ("tone", "professional")):
        value = case.get(field, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Case {index} {field} must be a non-empty string")
    instructions = case.get("instructions", "")
    if instructions is not None and not isinstance(instructions, str):
        raise ValueError(f"Case {index} instructions must be a string or None")
    keywords = case.get("keywords", [])
    if keywords is not None and (
        not isinstance(keywords, (list, tuple))
        or any(not isinstance(keyword, str) or not keyword.strip() for keyword in keywords)
    ):
        raise ValueError(f"Case {index} keywords must be a list or tuple of non-empty strings")


def _validate_content_cases(cases):
    seen_ids = set()
    for index, case in enumerate(cases):
        _validate_content_case(case, index)
        case_id = case.get("id", f"case-{index + 1:03d}")
        if (not isinstance(case_id, str) or not case_id.strip()
                or case_id != case_id.strip()):
            raise ValueError(f"Case {index} id must be a trimmed, non-empty string")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate content evaluation case id: {case_id}")
        seen_ids.add(case_id)


def load_content_cases(path):
    with open_private_read(path, "content evaluation input") as binary_handle, io.TextIOWrapper(binary_handle, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or not payload:
        raise ValueError("Content evaluation dataset must be a non-empty JSON list")
    _validate_content_cases(payload)
    return payload


def run_content_evaluation(store, user_id, cases, output_dir, top_k=5,
                           include_review=True, generator=None, retriever=None,
                           random_seed=2026, overwrite=False):
    """Generate matched drafts, a private provenance manifest, and blinded rating rows.

    Draft filenames contain only blind IDs. Keep manifest.jsonl private: it maps
    blind IDs to experimental conditions and memory provenance.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(include_review) is not bool:
        raise ValueError("include_review must be a boolean")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("random_seed must be an integer")
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    # Validate every case before touching output paths, retrieving memories,
    # or invoking a generator. A malformed later case must not leave a partial
    # blinded evaluation packet or consume provider calls for earlier cases.
    _validate_content_cases(cases)
    output = Path(output_dir)
    # Never follow an output-root symlink during overwrite cleanup: deleting
    # owned child paths through it could recursively remove an external tree.
    if output.is_symlink():
        raise ValueError("content-evaluation output directory must not be a symlink")
    if os.path.lexists(output) and not output.is_dir():
        raise ValueError("content-evaluation output path must be a directory")
    drafts_dir = output / "drafts"
    reviewer_packet = output / "reviewer_packet"
    reviewer_drafts_dir = reviewer_packet / "drafts"
    reviewer_briefs_dir = reviewer_packet / "briefs"
    owned_outputs = [
        output / "manifest.jsonl", output / "ratings_template.csv",
        output / "adjudications_template.csv", output / "summary.json",
        drafts_dir, reviewer_packet, output / "intermediate",
    ]
    existing_outputs = [path for path in owned_outputs if os.path.lexists(path)]
    if existing_outputs and not overwrite:
        raise FileExistsError(
            "content-evaluation output already contains artifacts; choose a fresh "
            "output directory or explicitly set overwrite=True"
        )
    if overwrite:
        for path in owned_outputs:
            if path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            elif os.path.lexists(path):
                path.unlink()
    drafts_dir.mkdir(parents=True, exist_ok=True)
    reviewer_drafts_dir.mkdir(parents=True, exist_ok=True)
    reviewer_briefs_dir.mkdir(parents=True, exist_ok=True)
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
            brief = {
                key: common[key] for key in (
                    "topic", "content_type", "audience", "tone", "length",
                    "keywords", "instructions",
                )
            }
            write_private_text(
                reviewer_briefs_dir / f"{blind_id}.json",
                json.dumps(brief, ensure_ascii=False, indent=2) + "\n",
                overwrite=overwrite,
            )
            final_content = result["content"]
            record = {
                "blind_draft_id": blind_id,
                "case_id": case.get("id", f"case-{index:03d}"),
                "condition": condition,
                "draft_file": f"drafts/{filename}",
                "reviewer_draft_file": f"reviewer_packet/drafts/{filename}",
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
                    overwrite=overwrite,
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
            write_private_text(drafts_dir / filename, draft_text, overwrite=overwrite)
            write_private_text(reviewer_drafts_dir / filename, draft_text, overwrite=overwrite)
            record["review_applied"] = condition == "memory_plus_review"
            record["draft_sha256"] = hashlib.sha256(draft_text.encode("utf-8")).hexdigest()
            records.append(record)

    manifest_text = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    )
    write_private_text(output / "manifest.jsonl", manifest_text, overwrite=overwrite)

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
    write_private_text(output / "ratings_template.csv", ratings_text, overwrite=overwrite)
    write_private_text(reviewer_packet / "ratings_template.csv", ratings_text, overwrite=overwrite)
    adjudication_buffer = io.StringIO(newline="")
    adjudication_writer = csv.DictWriter(
        adjudication_buffer,
        fieldnames=["blind_draft_id", "dimension", "final_score", "adjudicator_id", "decision_date", "rationale"],
    )
    adjudication_writer.writeheader()
    write_private_text(output / "adjudications_template.csv", adjudication_buffer.getvalue(), overwrite=overwrite)
    write_private_text(reviewer_packet / "RUBRIC.md", RATING_RUBRIC, overwrite=overwrite)

    write_private_text(
        reviewer_packet / "README.txt",
        "BLINDED CONTENT REVIEW PACKET\n\n"
        "Each file in briefs/ contains the topic, audience, tone, length, keywords, "
        "and instructions for the matching opaque draft ID. These briefs provide "
        "review context and do not identify the experimental condition. "
        "Rate each draft using only its opaque draft ID. Do not attempt to infer "
        "or discuss experimental conditions. Enter your reviewer ID and ratings "
        "in ratings_template.csv; duplicate a draft row if multiple ratings are "
        "requested from you. Do not rename draft files or add condition labels. "
        "Return the completed ratings sheet separately from the drafts.\n",
        overwrite=overwrite,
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
        "reviewer_packet_includes_blinded_briefs": True,
        "note": (
            "No quality scores are inferred. Complete ratings_template.csv with "
            "blinded human ratings; duplicate rows for additional reviewers."
        ),
    }
    write_private_text(
        output / "summary.json", json.dumps(summary, indent=2) + "\n",
        overwrite=overwrite
    )
    return summary


def _bootstrap_mean_interval(values, resamples, seed):
    """Percentile bootstrap interval over independent case-level differences."""
    if resamples < 1:
        raise ValueError("bootstrap_resamples must be at least 1")
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(resamples)
    )
    lower = means[int(0.025 * (resamples - 1))]
    upper = means[int(0.975 * (resamples - 1))]
    return {"lower_95": lower, "upper_95": upper}



def _cohens_kappa(pairs, weighted=False):
    """Return Cohen's kappa for paired 1-5 ratings, or None if undefined."""
    if not pairs:
        return None
    categories = range(1, 6)
    observed = sum(
        (1 - ((left - right) / 4) ** 2) if weighted and left != right
        else (1.0 if left == right else 0.0)
        for left, right in pairs
    ) / len(pairs)
    left_counts = {value: sum(left == value for left, _ in pairs) for value in categories}
    right_counts = {value: sum(right == value for _, right in pairs) for value in categories}
    expected = 0.0
    for left in categories:
        for right in categories:
            probability = left_counts[left] * right_counts[right] / (len(pairs) ** 2)
            if weighted:
                agreement = 1 - ((left - right) / 4) ** 2
            else:
                agreement = 1.0 if left == right else 0.0
            expected += probability * agreement
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def _inter_rater_agreement(reviewer_values, fields):
    """Calculate pairwise reviewer agreement without exposing reviewer IDs."""
    reviewer_ids = sorted({reviewer for per_draft in reviewer_values.values() for reviewer in per_draft})
    result = {}
    for field in fields:
        all_pairs = []
        pair_kappas = []
        weighted_kappas = []
        reviewer_pair_count = 0
        for index, left_reviewer in enumerate(reviewer_ids):
            for right_reviewer in reviewer_ids[index + 1:]:
                pairs = []
                for per_draft in reviewer_values.values():
                    left = per_draft.get(left_reviewer, {}).get(field)
                    right = per_draft.get(right_reviewer, {}).get(field)
                    if left is not None and right is not None:
                        pairs.append((left, right))
                if not pairs:
                    continue
                reviewer_pair_count += 1
                all_pairs.extend(pairs)
                kappa = _cohens_kappa(pairs)
                weighted_kappa = _cohens_kappa(pairs, weighted=True)
                if kappa is not None:
                    pair_kappas.append(kappa)
                if weighted_kappa is not None:
                    weighted_kappas.append(weighted_kappa)
        result[field] = {
            "paired_ratings": len(all_pairs),
            "reviewer_pairs_with_overlap": reviewer_pair_count,
            "exact_agreement": (
                sum(left == right for left, right in all_pairs) / len(all_pairs)
                if all_pairs else None
            ),
            "cohens_kappa_unweighted_macro": (
                sum(pair_kappas) / len(pair_kappas) if pair_kappas else None
            ),
            "cohens_kappa_quadratic_weighted_macro": (
                sum(weighted_kappas) / len(weighted_kappas) if weighted_kappas else None
            ),
            "reviewer_pair_kappas_defined": len(pair_kappas),
            "reviewer_pair_weighted_kappas_defined": len(weighted_kappas),
        }
    return result



def _validate_adjudications(path, mapping):
    """Validate separate adjudication records; never alter original ratings."""
    if path is None:
        return {"records": 0, "by_dimension": {field: 0 for field in RATING_FIELDS}}
    counts = {field: 0 for field in RATING_FIELDS}
    seen = set()
    rows = 0
    required = {"blind_draft_id", "dimension", "final_score", "adjudicator_id", "decision_date", "rationale"}
    with open_private_read(path, "adjudications CSV") as binary_handle, io.TextIOWrapper(binary_handle, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Adjudications CSV is missing required columns")
        for line_number, row in enumerate(reader, start=2):
            blind_id = (row.get("blind_draft_id") or "").strip()
            dimension = (row.get("dimension") or "").strip()
            adjudicator = (row.get("adjudicator_id") or "").strip()
            decision_date = (row.get("decision_date") or "").strip()
            rationale = (row.get("rationale") or "").strip()
            if blind_id not in mapping:
                raise ValueError(f"Unknown adjudication draft ID on row {line_number}")
            if dimension not in RATING_FIELDS:
                raise ValueError(f"Unknown adjudication dimension on row {line_number}")
            if not adjudicator or not rationale:
                raise ValueError(f"Adjudicator and rationale are required on row {line_number}")
            try:
                parsed_date = datetime.date.fromisoformat(decision_date)
            except ValueError as exc:
                raise ValueError(f"decision_date must be YYYY-MM-DD on row {line_number}") from exc
            if parsed_date.isoformat() != decision_date:
                raise ValueError(f"decision_date must be YYYY-MM-DD on row {line_number}")
            raw_score = (row.get("final_score") or "").strip()
            try:
                score = int(raw_score)
            except ValueError as exc:
                raise ValueError(f"final_score must be an integer from 1 to 5 on row {line_number}") from exc
            if str(score) != raw_score or not 1 <= score <= 5:
                raise ValueError(f"final_score must be an integer from 1 to 5 on row {line_number}")
            key = (blind_id, dimension)
            if key in seen:
                raise ValueError(f"Duplicate adjudication for draft/dimension on row {line_number}")
            seen.add(key)
            counts[dimension] += 1
            rows += 1
    return {"records": rows, "by_dimension": counts}


def validate_content_ratings(ratings_path, manifest_path, output_path=None,
                             bootstrap_resamples=10000, bootstrap_seed=2026,
                             adjudications_path=None, overwrite=False):
    """Validate ratings and compare conditions using matched case-level drafts.

    Reviewer scores are averaged within each draft first. Draft means are then
    paired by case_id, so extra reviewers do not inflate the analysis sample.
    """
    if (isinstance(bootstrap_resamples, bool) or not isinstance(bootstrap_resamples, int)
            or not 1 <= bootstrap_resamples <= 1_000_000):
        raise ValueError("bootstrap_resamples must be an integer from 1 to 1000000")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int):
        raise ValueError("bootstrap_seed must be an integer")
    if output_path is not None:
        inputs = {"ratings": ratings_path, "manifest": manifest_path}
        if adjudications_path is not None:
            inputs["adjudications"] = adjudications_path
        validate_distinct_output_paths(
            inputs, {"report": output_path}, overwrite=overwrite,
        )
    with open_private_read(manifest_path, "content evaluation manifest") as binary_handle, io.TextIOWrapper(binary_handle, encoding="utf-8") as handle:
        manifest = [json.loads(line) for line in handle if line.strip()]
    if not manifest:
        raise ValueError("Content evaluation manifest must not be empty")
    if any(not isinstance(record, dict) for record in manifest):
        raise ValueError("Content evaluation manifest records must be JSON objects")
    manifest_root = Path(manifest_path).resolve().parent
    for record in manifest:
        expected_hash = record.get("draft_sha256") if isinstance(record, dict) else None
        if expected_hash is None:
            continue  # Legacy manifests predate draft-integrity metadata.
        for path_field in ("draft_file", "reviewer_draft_file"):
            draft_file = record.get(path_field)
            if not isinstance(draft_file, str) or not draft_file.strip():
                raise ValueError(
                    f"Manifest draft integrity metadata requires {path_field}"
                )
            draft_path = (manifest_root / draft_file).resolve()
            try:
                draft_path.relative_to(manifest_root)
            except ValueError:
                raise ValueError(
                    f"Manifest {path_field} escapes the evaluation output directory"
                ) from None
            if not draft_path.is_file():
                raise ValueError(
                    "Manifest draft file is missing; draft integrity cannot be verified"
                )
            actual_hash = sha256_private_file(draft_path, "content evaluation draft")[0]
            if actual_hash != expected_hash:
                raise ValueError(
                    "Manifest draft integrity check failed; draft content has changed"
                )
    mapping = {}
    case_conditions = {}
    for record in manifest:
        blind_id = record.get("blind_draft_id")
        case_id = record.get("case_id")
        condition = record.get("condition")
        if not all(
            isinstance(value, str) and value.strip() and value == value.strip()
            for value in (blind_id, case_id, condition)
        ):
            raise ValueError(
                "Manifest draft, case, and condition IDs must be trimmed, non-empty strings"
            )
        if condition not in ("no_memory", "memory", "memory_plus_review"):
            raise ValueError(f"Unknown content evaluation condition: {condition}")
        if blind_id in mapping:
            raise ValueError(f"Duplicate draft ID in manifest: {blind_id}")
        if condition in case_conditions.setdefault(case_id, {}):
            raise ValueError("Manifest has more than one draft for a case/condition")
        mapping[blind_id] = {"case_id": case_id, "condition": condition}
        case_conditions[case_id][condition] = blind_id

    condition_set = {item["condition"] for item in mapping.values()}
    preferred_order = ["no_memory", "memory", "memory_plus_review"]
    conditions = [name for name in preferred_order if name in condition_set] + sorted(condition_set - set(preferred_order))
    draft_values = {blind_id: {field: [] for field in RATING_FIELDS} for blind_id in mapping}
    reviewer_values = {blind_id: {} for blind_id in mapping}
    missing = {condition: {field: 0 for field in RATING_FIELDS} for condition in conditions}
    reviewers = set()
    seen = set()
    row_count = 0
    with open_private_read(ratings_path, "ratings CSV") as binary_handle, io.TextIOWrapper(binary_handle, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"reviewer_id", "blind_draft_id", *RATING_FIELDS}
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
            reviewer_values[blind_id][reviewer] = {}
            for field in RATING_FIELDS:
                raw = (row.get(field) or "").strip()
                if not raw:
                    missing[condition][field] += 1
                    continue
                try:
                    value = int(raw)
                except ValueError as exc:
                    raise ValueError(f"{field} must be an integer from 1 to 5 on row {line_number}") from exc
                if str(value) != raw or not 1 <= value <= 5:
                    raise ValueError(f"{field} must be an integer from 1 to 5 on row {line_number}")
                draft_values[blind_id][field].append(value)
                reviewer_values[blind_id][reviewer][field] = value
            row_count += 1

    adjudication_summary = _validate_adjudications(adjudications_path, mapping)

    draft_means = {
        blind_id: {
            field: (sum(values) / len(values) if values else None)
            for field, values in fields.items()
        }
        for blind_id, fields in draft_values.items()
    }
    condition_summary = {}
    for condition in conditions:
        condition_summary[condition] = {}
        for field in RATING_FIELDS:
            values = [
                draft_means[blind_id][field]
                for blind_id, meta in mapping.items()
                if meta["condition"] == condition and draft_means[blind_id][field] is not None
            ]
            condition_summary[condition][field] = {
                "drafts_rated": len(values),
                "missing_rating_rows": missing[condition][field],
                "mean": sum(values) / len(values) if values else None,
                "mean_of_draft_means": sum(values) / len(values) if values else None,
            }

    comparisons = {}
    for left_index, left in enumerate(conditions):
        for right in conditions[left_index + 1:]:
            key = f"{right}_minus_{left}"
            comparisons[key] = {}
            for field in RATING_FIELDS:
                differences = []
                complete_cases = 0
                for case_id, by_condition in case_conditions.items():
                    left_id, right_id = by_condition.get(left), by_condition.get(right)
                    if left_id is None or right_id is None:
                        continue
                    left_score = draft_means[left_id][field]
                    right_score = draft_means[right_id][field]
                    if left_score is None or right_score is None:
                        continue
                    complete_cases += 1
                    differences.append(right_score - left_score)
                interval = _bootstrap_mean_interval(
                    differences, bootstrap_resamples,
                    bootstrap_seed + left_index * 1009 + conditions.index(right) * 9176 + RATING_FIELDS.index(field),
                )
                comparisons[key][field] = {
                    "n_matched_cases": len(differences),
                    "cases_missing_or_unrated": len(case_conditions) - complete_cases,
                    "mean_paired_difference": sum(differences) / len(differences) if differences else None,
                    "bootstrap_95_percentile_interval": interval,
                }

    report = {
        "schema_version": 2,
        "ratings_rows": row_count,
        "reviewer_count": len(reviewers),
        "draft_count": len(mapping),
        "case_count": len(case_conditions),
        "missing_rating_cells": sum(sum(fields.values()) for fields in missing.values()),
        "aggregation": "reviewer mean per draft, then paired draft means per case",
        "bootstrap": {"resamples": bootstrap_resamples, "seed": bootstrap_seed,
                      "unit": "matched case-level paired differences"},
        "conditions": condition_summary,
        "inter_rater_agreement": _inter_rater_agreement(reviewer_values, RATING_FIELDS),
        "adjudications": adjudication_summary,
        "matched_condition_comparisons": comparisons,
        "notes": [
            "Blank ratings are missing, never converted to zero.",
            "Reviewer identities, case IDs, blind draft IDs, and free-text notes are excluded.",
            "Each draft contributes one mean regardless of how many reviewers rated it.",
            "Pairwise differences are right-hand condition minus left-hand condition.",
            "Bootstrap intervals resample matched cases, not reviewer rows or individual drafts.",
            "Unsupported-claims scores are adverse: higher means more unsupported claims and worse performance; do not reverse this scale when interpreting condition differences.",
            "Adjudicated scores are reported as separate counts and never replace original reviewer ratings or enter agreement calculations.",
            "Inter-rater agreement uses all overlapping reviewer pairs per dimension; kappa values are macro-averaged across reviewer pairs where defined.",
            "Quadratic-weighted kappa treats the 1-5 scores as ordinal; kappa is undefined for some degenerate marginal distributions and is reported as null in those cases.",
            "These descriptive paired estimates and percentile intervals do not establish statistical significance or causality.",
        ],
    }
    if output_path is not None:
        write_private_text(output_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n", overwrite=overwrite)
    return report
