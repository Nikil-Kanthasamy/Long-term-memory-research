# Blinded content-review packet

The content evaluation runner writes two deliberately separate areas:

- The output root contains operator-only provenance, including `manifest.jsonl`,
  `summary.json`, the full draft copies, and intermediate pre-review drafts.
- `reviewer_packet/` contains only opaque-ID draft files, a ratings template,
  neutral reviewer instructions, and the condition-neutral scoring rubric. Share this directory—not the output root—with
  reviewers.

The packet does not include condition names, memory IDs, retrieval counts,
editorial-review metadata, or the condition-mapping manifest. The ratings
template uses the same opaque draft IDs as the packet filenames.

## Reviewer handling

1. Give each reviewer the complete `reviewer_packet/` directory.
2. Ask reviewers to rate drafts independently without discussing conditions.
3. Each reviewer should read `RUBRIC.md` before rating and fill their own copy of `ratings_template.csv`, setting
   `reviewer_id` and one row per draft. Keep reviewer notes free of personal
   or sensitive information.
4. Collect completed sheets separately from the operator-only output.
5. Validate IDs and rating ranges, retain missing ratings as missing, and
   predefine how disagreements and multiple ratings will be handled before
   calculating aggregate results.
6. Do not publish draft text, reviewer notes, memory IDs, or the provenance
   manifest. Publish only reviewed aggregate results and disclose the number
   of briefs, drafts, reviewers, missing ratings, and analysis choices.

## Calibration and adjudication

Follow the staged procedure in [CONTENT_REVIEW_CALIBRATION.md](CONTENT_REVIEW_CALIBRATION.md) before formal scoring. Do not describe reviewers as calibrated until the independent pilot, discussion, and rubric freeze have actually occurred.

## Limits of blinding

Opaque filenames and packet separation prevent direct disclosure of the
condition mapping through the intended reviewer handoff. They do not guarantee
that a draft's wording cannot reveal memory use, that a reviewer cannot infer
conditions from content, or that the operator's filesystem is access-controlled.
The packet is not encrypted. Drafts may themselves contain private information
or identifiable phrasing; inspect the synthetic brief and draft content before
sharing. Do not use real personal memory data for an external review without
appropriate consent and data-handling approval.

The packet is generated locally and makes no model or network calls. The
operator must keep the output root, especially `manifest.jsonl`, separate from
reviewers. File mode `0600` on POSIX systems is a local permission safeguard,
not encryption or a substitute for controlled sharing.
