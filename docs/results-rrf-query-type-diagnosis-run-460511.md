# Query-type diagnosis of BM25–Jaccard RRF across LoCoMo and PRAGMA

**Evaluation date:** 29 November 2026  
**Source benchmark runs:** LoCoMo 46051165905; PRAGMA 46051171760  
**Code branch:** `research/long-term-memory-starter`  
**Scope:** post-hoc subgroup analysis of already completed benchmark artifacts; descriptive, not a new held-out validation.

## Question

The aggregate RRF experiment showed a strong regression on LoCoMo turn retrieval and an improvement on PRAGMA whole-session retrieval. Is that direction consistent across the question types within each benchmark?

For each matched question, this analysis compares the already-recorded BM25 and BM25+Jaccard RRF per-question metrics. It does not re-rank any documents or tune parameters.

## LoCoMo: RRF regresses in every question category

| Question type | Questions | Recall@5 change | MRR change | Hit@5 change | Recall@5 improved / regressed / tied |
|---|---:|---:|---:|---:|---:|
| Multi-hop | 89 | -7.05 pp | -9.67 pp | -10.11 pp | 2 / 10 / 77 |
| Open-domain | 841 | -17.24 pp | -14.75 pp | -17.60 pp | 7 / 154 / 680 |
| Single-hop | 281 | -5.78 pp | -6.30 pp | -11.03 pp | 0 / 40 / 241 |
| Temporal | 320 | -20.47 pp | -16.55 pp | -20.31 pp | 3 / 71 / 246 |

The RRF regression is not isolated to one LoCoMo category. It is largest for temporal and open-domain retrieval. Even multi-hop and single-hop categories regress on average.

## PRAGMA: RRF improves Recall@5 in all four session-query categories

| Query type | Questions | Recall@5 change | MRR change | Hit@5 change | Recall@5 improved / regressed / tied |
|---|---:|---:|---:|---:|---:|
| Event-Align | 100 | +11.75 pp | +9.13 pp | +8.00 pp | 54 / 4 / 42 |
| Event-Correct | 100 | +1.77 pp | 0.00 pp | 0.00 pp | 18 / 9 / 73 |
| Trajectory-Align | 100 | +6.40 pp | +4.31 pp | +2.00 pp | 45 / 16 / 39 |
| Trajectory-Correct | 100 | +7.43 pp | +5.21 pp | +5.00 pp | 36 / 9 / 55 |

The largest PRAGMA gain is Event-Align. Event-Correct has a smaller Recall@5 gain and no average MRR or Hit@5 change. This indicates that the overall PRAGMA gain is not uniform in magnitude.

## What this adds to the aggregate result

The cross-benchmark contrast is systematic at the category level:

- LoCoMo: all four question types show lower Recall@5 and MRR under RRF.
- PRAGMA: all four query types show nonnegative Recall@5 change; three show positive MRR change, while Event-Correct is flat on MRR.

A plausible hypothesis is that the whole-session representation and personalized event/trajectory queries in PRAGMA benefit from the broader overlap signal introduced by Jaccard, whereas short evidence-turn retrieval in LoCoMo is harmed when the overlap ranking is fused with BM25. This remains a hypothesis. The datasets differ in retrieval unit, query formulation, corpus construction, and annotation process, so this comparison cannot isolate document length or task semantics as the cause.

## Important limitations

1. These are post-hoc subgroups on benchmark sets already used to compare RRF. They are not held-out evidence.
2. The subgroup deltas are descriptive means. The overall paired bootstrap intervals reported in the cross-benchmark RRF report are not subgroup-specific confidence intervals.
3. LoCoMo contains ten conversation clusters. The table does not establish that every future conversation will show the same effect.
4. PRAGMA uses 100 user clusters; query-type breakdowns each contain 100 questions but are still repeated observations from those users.
5. Evidence retrieval is not answer accuracy. No generated response was scored here.

## Decision

Keep BM25 as the default general-purpose retriever. Keep RRF as a candidate only for PRAGMA-like whole-session personalized guidance, and only behind a task-specific experimental switch. Do not claim it is a universal hybrid-retrieval improvement.

## Next experiment

A query-adaptive retriever is now a better hypothesis than a global fusion rule. Design its selection policy on development data only, with query type and retrieval-unit metadata available at runtime; freeze the policy and evaluate it on a new held-out user/conversation cohort. Compare against unchanged BM25 and report both evidence retrieval and downstream answer quality.

## Reproduction

- LoCoMo artifact: workflow [46051165905](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051165905), artifact ID 15224297933.
- PRAGMA artifact: workflow [46051171760](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051171760), artifact ID 15224452074.
- Aggregate results and overall cluster-bootstrap intervals: [cross-benchmark RRF report](results-rrf-bm25-jaccard-cross-benchmark-run-460511.md).
