# Retrieval evaluation results

**Reviewed:** 5 December 2026  
**Branch:** `research/long-term-memory-starter`

This report summarizes retrieval-only runs. It does not measure generated-answer
quality, factual correctness of answers, or whether memory improves a user
experience. Results from different datasets and retrieval units are not
directly comparable.

## Summary

| Dataset / unit | Eligible cases | Baseline | Baseline result | Exploratory finding |
|---|---:|---|---|---|
| LongMemEval S, session | 470 / 500 | BM25 | hit@1 0.870; recall@5 0.914; MRR 0.907 | Stronger than lexical Jaccard on this session-retrieval protocol |
| LongMemEval S, turn | 470 answerable questions; 231,595 turns | BM25 | hit@10 0.849; recall@10 0.762; MRR 0.663 | Broad stopword ablation hit@10 0.872; no paired uncertainty in this run |
| LoCoMo, turn | 1,531 questions; 10 conversation clusters | BM25 | hit@10 0.536 | Broad stopword ablation +0.0418 hit@10 (cluster-bootstrap 95% CI 0.0268–0.0556); selective ablation unclear |
| PRAGMA, session | 400 questions; 100 users | BM25 | hit@1 0.735; hit@5 0.963; hit@10 0.995; MRR 0.842 | BM25+Jaccard RRF improved recall@10 by 0.0905 (user-bootstrap 95% CI 0.0785–0.1023) and MRR by 0.0466 (0.0244–0.0692) |

## LongMemEval S

- Session-level BM25: hit@1 0.8702, recall@5 0.9144, reciprocal rank 0.9075.
- Session-level lexical Jaccard: hit@1 0.1170, recall@5 0.3209, reciprocal rank 0.2098.
- 500 total questions: 470 with gold evidence, 30 no-evidence/abstention cases.
- Turn-level BM25: hit@10 0.8489, recall@10 0.7623, MRR 0.6630.
- Broad stopword turn-level ablation: hit@10 0.8723 and recall@10 0.7890. No paired uncertainty is reported for this ablation in this run; it remains exploratory.
- Official turn-level `has_answer` labels define evidence relevance. This is not answer generation or semantic correctness.

[GitHub Actions run 47460972057](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47460972057)

## LoCoMo

- 1,531 eligible questions across 10 conversation clusters; 455 excluded for abstention/adversarial or invalid/missing evidence.
- Baseline BM25 hit@10: 0.5363.
- Broad stopword ablation hit@10: 0.5781; paired mean change +0.0418, conversation-cluster bootstrap 95% CI [0.0268, 0.0556].
- Selective stopword ablation hit@10 change: +0.0026, 95% CI [-0.0050, 0.0091], consistent with no clear effect.
- The ten conversation clusters, not the 1,531 question rows, are the independent resampling unit.

[GitHub Actions run 47460971904](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47460971904)

## PRAGMA

- 400 eligible questions from 100 users; session visibility is restricted to sessions at or before the query timestamp.
- Baseline BM25: hit@1 0.7350, hit@5 0.9625, hit@10 0.9950, MRR 0.8416.
- BM25+Jaccard RRF: hit@1 0.8075, hit@5 1.0000, hit@10 1.0000, MRR 0.8882.
- Paired user-cluster bootstrap: recall@10 change +0.0905 (95% CI [0.0785, 0.1023]); MRR change +0.0466 (95% CI [0.0244, 0.0692]).
- Broad stopword removal reduced MRR and recall; selective stopword removal was negligible.
- PRAGMA is licensed for non-commercial research/evaluation use only; follow its license and do not redistribute the dataset.

[GitHub Actions run 47460971922](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47460971922)

## Interpretation and limits

1. Keep BM25 as the default. Task-specific results do not justify a global
   retriever change. PRAGMA's RRF result and LoCoMo's broad-stopword result
   should be treated as dataset-specific findings requiring replication.
2. Retrieval metrics measure evidence/session/turn ranking, not answer quality.
   MemoryAgentBench full answer generation, official scoring, FactConsolidation
   update diagnostics, and blinded evidence annotations remain outstanding.
3. LoCoMo's paired intervals resample only 10 conversation clusters; uncertainty
   is sensitive to the small cluster count.
4. PRAGMA and LongMemEval runs are offline retrieval evaluations and make no
   hosted generation-provider calls.
5. CI artifacts are sanitized aggregate reports. Raw datasets, dialogue text,
   per-question cases, predictions, and model checkpoints are not published.
