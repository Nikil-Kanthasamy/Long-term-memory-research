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

Each reviewer should use their own copy of `reviewer_packet/ratings_template.csv`.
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
  --output results/content-ratings-summary.json
```

The report gives per-condition descriptive means, observed rating counts, and
missing counts. It is written using private local file permissions where
supported. The manifest is required to map opaque IDs back to conditions and
must never be shared with reviewers.

## Interpretation limits

The report is descriptive only. It does not calculate confidence intervals,
paired effects, p-values, or statistical significance. Do not treat
`unsupported_claims` as a positive quality dimension: interpret it separately,
with the scale direction documented to reviewers. Before comparing conditions,
predefine the rating rubric, reviewer assignment, treatment of missing values,
and aggregation unit. Prefer complete matched case-level comparisons when
estimating condition differences; multiple ratings of the same draft are not
independent samples. Do not claim memory improves content quality until human
ratings and an appropriate analysis support that conclusion.

This workflow does not provide a formal human-subjects protocol, guarantee
reviewer blinding against inference from draft wording, or encrypt artifacts.
