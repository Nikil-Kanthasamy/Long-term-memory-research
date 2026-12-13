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
| LongMemEval S, session | 470 / 500 | BM25 | hit@1 0.870; hit@5 0.914; MRR 0.907 | Stronger than lexical Jaccard on this session-retrieval protocol |
| LongMemEval S, turn | 470 answerable questions; 231,595 turns | BM25 | hit@10 0.849; recall@10 0.762; MRR 0.663 | Broad stopword ablation hit@10 0.872; no paired uncertainty in this run |
| LoCoMo, turn | 1,531 questions; 10 conversation clusters | BM25 | hit@10 0.536 | Broad stopword ablation +0.0418 hit@10 (cluster-bootstrap 95% CI 0.0268–0.0556); selective ablation unclear |
| PRAGMA, session | 400 questions; 100 users | BM25 | hit@1 0.735; hit@5 0.963; hit@10 0.995; MRR 0.842 | BM25+Jaccard RRF improved recall@10 by 0.0905 (user-bootstrap 95% CI 0.0785–0.1023) and MRR by 0.0466 (0.0244–0.0692) |

For the session-ranking results below, `hit@k` is question-level hit rate:
the fraction of questions with at least one relevant evidence session in the
top-k results. It is not conventional recall over all gold evidence sessions.
Turn-level evidence recall and PRAGMA evidence-set recall retain their distinct
definitions.

## LongMemEval S

- Session-level BM25: hit@1 0.8702, hit@5 0.9144, reciprocal rank 0.9075.
- Session-level lexical Jaccard: hit@1 0.1170, hit@5 0.3209, reciprocal rank 0.2098.
- 500 total questions: 470 with gold evidence, 30 no-evidence/abstention cases.
- Turn-level BM25: hit@10 0.8489, recall@10 0.7623, MRR 0.6630.
- Broad stopword turn-level ablation: hit@10 0.8723 and recall@10 0.7890. No paired uncertainty is reported for this ablation in this run; it remains exploratory.
- Official turn-level `has_answer` labels define evidence relevance. This is not answer generation or semantic correctness.

[GitHub Actions run 47463286648](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286648)

## Additional full-session LongMemEval diagnostic

The TinyLM workflow also constructed a separate session-ranking diagnostic over
all 500 LongMemEval S questions using benchmark evidence-session labels. This
uses a different eligibility/protocol path from the 470 answerable-question
session and turn results above, so it is reported separately rather than
replacing them.

| Retriever | Hit rate@1 | Hit rate@3 | Hit rate@5 | Hit rate@10 | MRR |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.862 | 0.944 | 0.968 | 0.982 | 0.906 |
| Lexical Jaccard | 0.090 | 0.232 | 0.346 | 0.608 | 0.230 |

BM25 outperformed the simple Jaccard baseline on this protocol. The workflow
records 500 eligible questions and no build-time exclusions. This remains
session retrieval against evidence labels, not generated-answer accuracy or
semantic evidence quality.

[GitHub Actions run 47463286623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286623)

## LoCoMo

- 1,531 eligible questions across 10 conversation clusters; 455 excluded for abstention/adversarial or invalid/missing evidence.
- Baseline BM25 hit@10: 0.5363.
- Broad stopword ablation hit@10: 0.5781; paired mean change +0.0418, conversation-cluster bootstrap 95% CI [0.0268, 0.0556].
- Selective stopword ablation hit@10 change: +0.0026, 95% CI [-0.0050, 0.0091], consistent with no clear effect.
- The ten conversation clusters, not the 1,531 question rows, are the independent resampling unit.

[GitHub Actions run 47463286833](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286833)

## PRAGMA

- 400 eligible questions from 100 users; session visibility is restricted to sessions at or before the query timestamp.
- Baseline BM25: hit@1 0.7350, hit@5 0.9625, hit@10 0.9950, MRR 0.8416.
- BM25+Jaccard RRF: hit@1 0.8075, hit@5 1.0000, hit@10 1.0000, MRR 0.8882.
- Paired user-cluster bootstrap: recall@10 change +0.0905 (95% CI [0.0785, 0.1023]); MRR change +0.0466 (95% CI [0.0244, 0.0692]).
- Broad stopword removal reduced MRR and recall; selective stopword removal was negligible.
- PRAGMA is licensed for non-commercial research/evaluation use only; follow its license and do not redistribute the dataset.

[GitHub Actions run 47463286686](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286686)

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


## Repeat retrieval runs — 5 December 2026

The independent LoCoMo and PRAGMA workflows were rerun on the hardened research tree. The aggregate artifacts were downloaded and inspected; they contain metric summaries and protocol metadata only.

### LoCoMo repeat

[Run 47554701104](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701104) completed successfully on 1,531 eligible turn-retrieval questions across 10 conversation clusters.

- BM25 baseline repeated hit@10 0.5363, recall@10 0.4849, and MRR 0.3496.
- Broad stopword removal improved hit@10 by 0.0418 (conversation-cluster bootstrap 95% CI [0.0268, 0.0556]) and recall@10 by 0.0397 ([0.0275, 0.0513]).
- Selective stopword removal was inconclusive: hit@10 change +0.0026 (95% CI [-0.0050, 0.0091]).
- BM25+Jaccard RRF was substantially worse on this turn-level protocol: hit@10 change -0.1515 (95% CI [-0.1810, -0.1285]) and recall@10 change -0.1382 ([-0.1646, -0.1171]).

The negative RRF result is important: the PRAGMA fusion improvement below does not generalize to LoCoMo. Keep BM25 as the default and treat fusion as dataset- and retrieval-unit-specific.

### PRAGMA repeat

[Run 47554701121](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701121) completed successfully on 400 session-retrieval questions from 100 users.

- BM25 repeated hit@10 0.9950 and MRR 0.8416.
- BM25+Jaccard RRF improved recall@10 by 0.0905 (user-cluster bootstrap 95% CI [0.0785, 0.1023]) and MRR by 0.0466 ([0.0244, 0.0692]); hit@10 changed by only +0.0050 ([0.0000, 0.0125]).
- Broad stopword removal reduced recall@10 by 0.0151 ([-0.0226, -0.0076]) and MRR by 0.0117 ([-0.0193, -0.0052]).

The 100-user bootstrap unit is retained; question rows are not treated as independent. These remain retrieval-only results, not answer accuracy.



### LongMemEval S repeat

[Run 47554701116](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701116) completed successfully on 500 questions (470 answerable, 30 abstentions) and 231,595 candidate turns.

- BM25 repeated hit@10 0.8489, recall@10 0.7623, and MRR 0.6630.
- Broad stopword removal produced hit@10 0.8723, recall@10 0.7890, and MRR 0.6617. These are descriptive ablation results; this artifact does not report paired uncertainty for the change.
- Selective stopword removal produced hit@10 0.8553, recall@10 0.7682, and MRR 0.6644.
- BM25+Jaccard RRF was worse than BM25 on this turn-level protocol: hit@10 0.8277, recall@10 0.7286, and MRR 0.5820.

The relevance definition remains the official turn-level `has_answer=true` label. The result is retrieval-only, not answer generation or semantic judging. It reinforces that the positive PRAGMA RRF result must not be generalized to other datasets or retrieval units.



## Aggregate artifact follow-up — LongMemEval per-question rank map (5 Dec 2026)

A follow-up audit of the LongMemEval turn-retrieval artifact [run 47556220165](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556220165) found a 470-entry mapping from hashed question IDs to individual first-relevant ranks. This contained no raw question text, but was not aggregate-only and should not be redistributed as such. The sanitizer now removes all fields ending in `_by_question`.

The corrected rerun [run 47557251780](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251780) passed. Its downloaded artifact was inspected: the rank map and question IDs are absent, while aggregate results are unchanged from the prior run. BM25 hit@10 remains 0.848936, recall@10 0.762340, and MRR 0.663039; broad stopword BM25 hit@10 0.872340 / recall@10 0.789043; BM25+Jaccard RRF hit@10 0.827660 / recall@10 0.728582. The LoCoMo [47557251712](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251712) and PRAGMA [47557251717](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251717) reruns also passed and their artifacts were checked for example-level rows.
