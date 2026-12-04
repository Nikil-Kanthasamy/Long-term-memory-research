# Content-review calibration and adjudication protocol

## Purpose and status

This protocol reduces avoidable reviewer drift before the formal content-quality comparison. It does not itself establish inter-rater reliability or demonstrate that memory improves content quality.

**Status:** protocol documented; no calibration, adjudication, or formal human ratings have been performed.

## 1. Prepare a calibration pilot

1. Select a small set of pilot drafts that cover the intended content types and likely scoring edge cases. Prefer briefs and drafts that will not be reused in the formal evaluation.
2. Give both reviewers the same pilot packet, brief/source material, and rubric version. Do not provide condition labels, the provenance manifest, or each other's ratings.
3. Assign distinct reviewer IDs. Each reviewer scores independently and records uncertainty or a short rationale in reviewer notes. Notes must not contain sensitive personal information.
4. Preserve each reviewer's submitted file as an immutable original. Do not reconcile scores while independent scoring is underway.

If a separate pilot packet cannot be generated, explicitly document which pilot items overlap the formal set and exclude those items from the primary formal analysis where feasible.

## 2. Discuss disagreements after independent submission

1. Compare scores dimension by dimension only after both original submissions are received.
2. Discuss what evidence in the brief and draft supports each score, using the rubric anchors rather than personal taste.
3. Record unresolved disagreements and the reason they remain unresolved.
4. If an adjudicated value is needed for a downstream operational decision, store it in a separate adjudication record with the opaque draft ID, dimension, final score, adjudicator, date, and concise rationale. Never overwrite either original rating.
5. Keep original ratings as the source for inter-rater agreement reporting. Do not substitute adjudicated scores into agreement calculations.

Adjudication is not a mechanism for forcing consensus. If reviewers cannot resolve a difference, retain both original scores and report the disagreement.

## 3. Freeze the rubric and formal protocol

After calibration, either retain the rubric unchanged or revise it based on documented ambiguity. If it changes, increment its version and repeat calibration using fresh pilot material where feasible. Do not silently change anchors after formal ratings begin.

Before formal rating starts, freeze and archive the following operator-only protocol details:

- rubric version and exact rubric text;
- brief dataset and draft packet identifiers;
- generation model/provider, prompt/configuration, and generation date;
- reviewer assignment and blinding/handoff procedure;
- dimensions, score directions, missing-rating policy, and duplicate handling;
- reviewer-averaging and matched-case analysis rules;
- bootstrap resample count and seed, if intervals are reported;
- adjudication policy and the treatment of unresolved disagreements.

Do not expose condition mappings or provenance to reviewers. Record any deviations from the frozen plan.

## 4. Report calibration and formal-review diagnostics

The `ltm content rate` report now calculates, for each dimension, paired-rating coverage, exact agreement, unweighted Cohen's kappa, and quadratic-weighted Cohen's kappa. With more than two reviewers, it evaluates each overlapping reviewer pair and macro-averages defined kappa values; reviewer IDs are not included in the report. Kappa is `null` when undefined (for example, when both reviewers use a single category and expected agreement is 1). Interpret kappa alongside raw agreement and category distributions; it is not a substitute for adjudication.

Report the number of items discussed, adjudicated, and left unresolved. Keep reviewer identities, free-text notes, draft text, and condition mappings out of public aggregate reports. Do not claim calibration succeeded solely because reviewers discussed disagreements.

## 5. Formal rating and analysis

Only begin formal scoring after the packet, rubric, and analysis protocol are frozen. Reviewers independently complete their own ratings sheets. Preserve missing values as missing; never convert blanks to zero. Average multiple reviewer scores within each draft before matched-case comparisons, so a draft with more reviewers does not receive extra weight.

The generation runner now creates an operator-only blank `adjudications_template.csv` beside the private manifest; it is deliberately excluded from the reviewer packet. The content-rating CLI accepts a completed adjudication CSV via `--adjudications`. Each record must include an opaque draft ID, dimension, final score, adjudicator ID, ISO date, and rationale. It validates IDs, score range, dates, and duplicate draft/dimension entries. The aggregate report exposes only adjudication counts by dimension; adjudicator IDs and rationales are excluded. Adjudicated scores never replace original reviewer ratings and are not used in agreement or condition comparisons.

## 6. Interpretation

The pilot is for rubric comprehension and process refinement, not evidence of treatment effectiveness. Report sample sizes, missingness, overlap between calibration and formal data, and any protocol deviations. No memory-quality claim is warranted until formal human ratings are collected and the paired analysis is reviewed.
