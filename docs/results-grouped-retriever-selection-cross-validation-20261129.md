# Grouped cross-validation for BM25 vs RRF retriever selection

**Date:** 29 November 2026  
**Branch:** `research/long-term-memory-starter`  
**Artifacts:** LoCoMo run 46051165905; PRAGMA run 46051171760  
**Code:** `scripts/evaluate_grouped_retriever_selection.py`

## Research question

Can a simple training-only selector choose between unchanged BM25 and BM25+Jaccard reciprocal-rank fusion (RRF), and retain the appropriate choice on held-out users or conversations?

This is a first check of a query-adaptive direction. It is deliberately simpler than a learned router: within each fold, choose the retrieval arm with higher training Recall@5, then score that selected arm only on held-out groups.

## Protocol

- Inputs are the already-produced metrics-only benchmark artifacts; no dialogue text or user histories are needed.
- Deterministic five-fold assignment: SHA-256 of the group identifier, first eight hex digits interpreted as an integer modulo five.
- PRAGMA grouping unit: user; all four queries for a user stay in one fold.
- LoCoMo grouping unit: conversation; all questions from a conversation stay in one fold.
- In each fold, compare training-set mean Recall@5 for BM25 and RRF. Select the higher-scoring arm. Break exact ties in favor of BM25.
- Evaluate the selected arm on the held-out users/conversations.
- Aggregate the out-of-fold predictions across all folds.
- No model parameters, fusion constants, or query terms are tuned.

The benchmark artifacts were already examined in earlier experiments. Therefore this is grouped internal cross-validation, not a new untouched external validation. The small number of LoCoMo conversation clusters is a particular limitation.

## Results

All values are percentages; deltas are percentage points (pp).

### LoCoMo turn retrieval

The training selector chose BM25 in all five folds.

| Metric | BM25 baseline | Grouped out-of-fold selector | Change |
|---|---:|---:|---:|
| Recall@5 | 41.20 | 41.20 | 0.00 pp |
| Hit@5 | 45.72 | 45.72 | 0.00 pp |
| MRR | 34.96 | 34.96 | 0.00 pp |
| Recall@10 | 48.49 | 48.49 | 0.00 pp |
| Hit@10 | 53.63 | 53.63 | 0.00 pp |

This is the expected conservative outcome: the selector did not import RRF into a benchmark where training groups consistently favored BM25. The five folds contain one to four held-out conversations each, with uneven sizes because the hash assignment is deterministic rather than stratified. Only ten independent conversations exist, so this is weak evidence about new populations.

### PRAGMA whole-session retrieval

The training selector chose RRF in all five folds.

| Metric | BM25 baseline | Grouped out-of-fold selector | Change |
|---|---:|---:|---:|
| Recall@5 | 62.95 | 69.79 | +6.84 pp |
| Hit@5 | 96.25 | 100.00 | +3.75 pp |
| MRR | 84.16 | 88.82 | +4.66 pp |
| Recall@10 | 80.27 | 89.32 | +9.05 pp |
| Hit@10 | 99.50 | 100.00 | +0.50 pp |

The selector chose RRF in every fold, and its out-of-fold metrics match the RRF arm. This shows that the aggregate RRF advantage is not dependent on one small subset of PRAGMA users under this fixed split.

## Interpretation

The train-only selector reproduces the same simple division across both benchmarks:

- BM25 for LoCoMo turn retrieval.
- RRF for PRAGMA whole-session retrieval.

That is a useful stability check, but it is **not yet a general query-adaptive retriever**. It is effectively a retrieval-unit/benchmark-family routing result, and only one session-level benchmark is represented. It does not establish that RRF should be used for arbitrary session retrieval or that BM25 should always be used for arbitrary turn retrieval.

The split was defined after prior inspection of these benchmark families, so the results should not be described as independent confirmation. No confidence intervals are reported here; with only ten LoCoMo conversations, a five-fold bootstrap would risk overstating precision.

## Decision

1. Keep BM25 as the general-purpose default.
2. Retain RRF behind an experimental session-retrieval option.
3. Do not enable automatic production routing from this result alone.
4. Validate the routing rule on a new, untouched session-level dataset and a larger independent set of turn-level conversations.
5. Score downstream answer correctness and unsupported claims, not just evidence retrieval.

## Reproduction

After downloading the two metrics-only ZIP artifacts, extract their JSON files and run:

```bash
python scripts/evaluate_grouped_retriever_selection.py \
  --locomo-artifact /path/to/locomo_turn_retrieval.json \
  --pragma-artifact /path/to/pragma_session_retrieval.json \
  --output /path/to/grouped-selection-results.json \
  --folds 5
```

Source workflows:
- [LoCoMo run 46051165905](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051165905)
- [PRAGMA run 46051171760](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46051171760)

The analysis uses only per-question metrics in the artifacts. Source conversations and user histories are not needed or included.
