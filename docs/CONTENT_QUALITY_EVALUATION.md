# Content quality evaluation and ratings

## Run a controlled generation comparison

Prepare a JSON list of cases. Each case must include a non-empty `topic`; optional
fields include `id`, `content_type`, `audience`, `tone`, `length`,
`keywords`, and `instructions`.

Run:

```bash
python -m src.ltm.cli content evaluate --user USER --dataset cases.json --output-dir results/content-eval
```

The runner creates three conditions by default: `no_memory`, `memory`, and
`memory_plus_review`. Use `--no-review` to omit the third condition. It writes
an operator-only manifest and a separate `reviewer_packet/`; see
[BLINDED_CONTENT_REVIEW.md](BLINDED_CONTENT_REVIEW.md). Inspect drafts for
sensitive content before sharing the reviewer packet.

## Collect and validate ratings

Each reviewer should use the packet's `RUBRIC.md` and their own copy of `reviewer_packet/ratings_template.csv`. The rubric defines 1/3/5 anchors for all dimensions and intermediate scores 2/4.
Set `reviewer_id`, retain the opaque draft IDs, and enter integer scores from 1
to 5 for each completed field:

- relevance
- personalization
- factual_consistency
- style_consistency
- completeness
- readability
- unsupported_claims

Blank cells are allowed and remain missing. Do not use zero to mean missing.
For multiple reviewers, append one row per reviewer and draft. A reviewer may
rate a given draft only once; duplicate reviewer/draft pairs are rejected.
Keep reviewer notes free of sensitive information. The validation output never
copies reviewer IDs or free-text notes.

The operator validates the returned ratings against the private manifest:

```bash
python -m src.ltm.cli content rate \
  --ratings completed-ratings.csv \
  --manifest results/content-eval/manifest.jsonl \
  --output results/content-ratings-summary.json \\
  --adjudications completed-adjudications.csv
```

The report gives per-condition means after averaging reviewers within each draft, matched-case pairwise differences and deterministic case-level bootstrap intervals. It reports complete-pair and missing-pair counts. For each rating dimension it also reports paired-rating coverage, exact agreement, unweighted Cohen's kappa, and quadratic-weighted Cohen's kappa. With more than two reviewers, kappa values are macro-averaged over overlapping reviewer pairs where defined; undefined kappa is `null`, not zero. These are diagnostics, not proof of reliability. The generation runner creates a blank operator-only `adjudications_template.csv` beside the manifest (never in the reviewer packet). Optional completed adjudications are supplied separately with `--adjudications`; required columns are `blind_draft_id`, `dimension`, `final_score`, `adjudicator_id`, `decision_date` (YYYY-MM-DD), and `rationale`. Adjudication counts are aggregated separately; final scores never overwrite original ratings or enter condition comparisons. It is written using private local file permissions where supported. The manifest is required to map opaque IDs back to conditions and must never be shared with reviewers.

## Reviewer calibration and adjudication

Before formal ratings, follow [CONTENT_REVIEW_CALIBRATION.md](CONTENT_REVIEW_CALIBRATION.md). Two reviewers independently score a small pilot packet before discussing differences. Preserve original ratings; record any adjudicated score separately with a rationale. Freeze the rubric and analysis protocol after calibration, and use fresh pilot material if the rubric changes.

## Scoring direction and interpretation limits

Six dimensions are positive (higher is better): relevance, personalization,
factual consistency, style consistency, completeness, and readability.
`unsupported_claims` is adverse (higher is worse): 1 means no identifiable
unsupported claims and 5 means pervasive unsupported claims. Keep this metric
separate from positive quality dimensions; do not combine it into an unqualified
overall score. The full anchors and examples are in `RUBRIC.md` inside the
reviewer packet and are also maintained in the runner's rubric constant. Before comparing conditions, freeze the rubric version, reviewer assignment,
treatment of missing values, and aggregation unit. Prefer complete matched case-level comparisons when
estimating condition differences; multiple ratings of the same draft are not
independent samples. Do not claim memory improves content quality until human
ratings and an appropriate analysis support that conclusion.

This workflow does not provide a formal human-subjects protocol, guarantee
reviewer blinding against inference from draft wording, or encrypt artifacts.
