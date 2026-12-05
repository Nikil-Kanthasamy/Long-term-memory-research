# Reciprocal-rank fusion (BM25 + Jaccard) across three memory-retrieval benchmarks

**Evaluation date:** 27 November 2026  
**Branch:** `research/long-term-memory-starter`  
**Status:** Exploratory cross-benchmark comparison; no retriever promoted to default.

## Research question

Does reciprocal-rank fusion (RRF) of the existing BM25 ranking and token-set Jaccard ranking improve evidence retrieval consistently across conversational-memory tasks?

The RRF implementation uses:

\[
\operatorname{RRF}(d)=\frac{1}{60+\operatorname{rank}_{BM25}(d)}
+\frac{1}{60+\operatorname{rank}_{Jaccard}(d)}
\]

The control is unchanged Okapi BM25 (`k1=1.5`, `b=0.75`). All comparisons use the same per-question candidate set and benchmark evidence labels. Retrieval units differ by benchmark (turns versus whole sessions), so absolute scores must not be compared across datasets.

## Aggregate results

All changes are RRF minus default BM25, in percentage points (pp).

| Benchmark / retrieval unit | Eligible questions | Recall@5 BM25 | Recall@5 RRF | Δ R@5 | MRR BM25 | MRR RRF | Δ MRR | Recall@10 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LongMemEval-S / turns | 470 | 67.15% | 63.07% | -4.08 pp | 66.30% | 58.20% | -8.10 pp | -3.38 pp |
| LoCoMo / turns | 1,531 | 41.20% | 25.98% | -15.22 pp | 34.96% | 21.68% | -13.28 pp | -13.82 pp |
| PRAGMA / sessions | 400 | 62.95% | 69.79% | +6.84 pp | 84.16% | 88.82% | +4.66 pp | +9.05 pp |

Hit@5 changes:
- LongMemEval-S: 79.36% → 75.53% (-3.83 pp).
- LoCoMo: 45.72% → 29.20% (-16.53 pp).
- PRAGMA: 96.25% → 100.00% (+3.75 pp).

## Paired uncertainty

### LoCoMo

The paired bootstrap resampled the ten conversations as clusters (20,000 resamples; seed 20261127). RRF minus BM25:

| Metric | Mean change | 95% cluster-bootstrap CI |
|---|---:|---:|
| Recall@5 | -15.22 pp | [-17.81, -13.09] pp |
| Hit@5 | -16.53 pp | [-19.12, -14.53] pp |
| MRR | -13.28 pp | [-14.62, -11.95] pp |
| Recall@10 | -13.82 pp | [-16.46, -11.71] pp |
| Hit@10 | -15.15 pp | [-18.10, -12.85] pp |

RRF improved Recall@5 on 12 questions and regressed on 275; 1,244 were unchanged. The large negative aggregate change is not a marginal fluctuation in this benchmark. The bootstrap has only ten conversation clusters, which limits generalization despite the clear within-dataset direction.

### PRAGMA

The paired bootstrap resampled 100 users, retaining all four query types per user (20,000 resamples; seed 20261127). RRF minus BM25:

| Metric | Mean change | 95% user-cluster bootstrap CI |
|---|---:|---:|
| Recall@5 | +6.84 pp | [+5.12, +8.59] pp |
| Hit@5 | +3.75 pp | [+2.00, +5.75] pp |
| MRR | +4.66 pp | [+2.44, +6.92] pp |
| Recall@10 | +9.05 pp | [+7.85, +10.23] pp |
| Hit@10 | +0.50 pp | [0.00, +1.25] pp |

RRF improved Recall@5 on 153 queries and regressed on 38; 209 were unchanged. The gains are positive across the aggregate metrics shown. Hit@10 was already 99.5% under BM25, so its ceiling leaves little room for improvement.

### LongMemEval-S

The available artifact reports aggregate BM25 and RRF metrics over the same 470 answerable questions but does not include a paired bootstrap interval for this comparison. The observed declines are descriptive and should not be presented as statistically significant.

## Interpretation

The result is **task-dependent**:

- RRF is a substantial negative result on LoCoMo turn retrieval.
- RRF is also worse than BM25 on LongMemEval-S turn retrieval.
- RRF improves PRAGMA whole-session retrieval, including ranking metrics and Recall@5.

A plausible explanation is that Jaccard's overlap signal can complement BM25 for PRAGMA's longer, timestamped, structured session documents, while diluting BM25's stronger term-frequency/IDF signal for short evidence turns. This is a hypothesis, not a causal finding; the three tasks also differ in corpus size, document length, query style, evidence multiplicity, and relevance labels.

## Research decision

1. **Keep BM25 as the default cross-task baseline.** Do not globally replace it with RRF.
2. Preserve RRF as an optional, explicitly task-specific experiment. The PRAGMA result is promising, but the LoCoMo and LongMemEval regressions rule out a universal improvement claim.
3. Do not tune the RRF constant or blend weights on these already inspected test sets and then call the result held-out validation.
4. Next, investigate a development-set-controlled hybrid using query/document features (for example, document length, query type, temporal cues, and evidence multiplicity). Freeze the policy before evaluating on a new user/conversation cohort.
5. Evaluate downstream answer correctness separately. These metrics measure annotated evidence retrieval, not answer generation, personalization quality, or user benefit.

## Reproduction

- PRAGMA benchmark: [workflow 46051171760](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051171760); artifact ID 15224452074.
- LoCoMo benchmark: [workflow 46051165905](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051165905); artifact ID 15224297933.
- LongMemEval-S benchmark: [workflow 46051157419](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051157419); artifact ID 15224527102.
- Latest unit tests at the branch head: [workflow 46051171703](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051171703).

All three benchmark workflows completed successfully. PRAGMA histories and LoCoMo dialogue text are not included in the metrics-only artifacts. The LongMemEval workflow artifact contains benchmark outputs; no source dataset is committed to the repository.
