# MemoryAgentBench full-scope no-call preflight results

**Date:** 5 December 2026  
**Workflow:** [Pinned export, audit, and preflight run 47467013049](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47467013049)  
**Artifact:** [Aggregate audit artifact 15910053888](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47467013049/artifacts/15910053888)

## Scope and dataset audit

| Reader split | Primary context groups | QA questions | Structural audit |
|---|---:|---:|---|
| Accurate_Retrieval | 15 EventQA groups | 1,500 | 0 warnings |
| Conflict_Resolution | 8 FactConsolidation groups | 800 | 0 warnings |
| **Total** | **23** | **2,300** | **0 warnings** |

The Accurate_Retrieval export has 22 source rows / 2,000 questions overall. Seven non-primary rows containing 500 LongMemEval/RULER questions are excluded from the reader scope; the 15 primary EventQA rows account for the 1,500 in-scope questions.

## Full-scope request and input-token envelope

The preflight samples 10 QA pairs per context to estimate prompt tokens, then scales each context's token estimate to its full in-scope question count. Request counts are exact for the configured limits; token counts are estimates.

| Split | QA requests (4 conditions) | Extraction requests | Total requests | Proxy input tokens | Output-token cap |
|---|---:|---:|---:|---:|---:|
| Accurate_Retrieval | 6,000 | 919 | 6,919 | 808,814,879 | 885,632 |
| Conflict_Resolution | 3,200 | 190 | 3,390 | 186,994,776 | 433,920 |
| **Total** | **9,200** | **1,109** | **10,309** | **995,809,655** | **1,319,552** |

Per-condition QA input-token estimates across both splits:

| Condition | Proxy input tokens |
|---|---:|
| Oracle | 452,881,110 |
| BM25 | 45,382,650 |
| LTM lexical store | 39,950,740 |
| LTM extracted memory (full-context fallback) | 452,881,110 |
| Extraction prompts | 4,714,045 |
| **Total** | **995,809,655** |

The run sampled 920 QA prompts (600 Accurate_Retrieval and 320 Conflict_Resolution) and scaled estimates to 9,200 full-scope QA requests. The tokenizer is GPT-4o-mini via tiktoken; it is not Gemini's tokenizer. The extracted-memory QA condition uses a full-context fallback because extraction is not run during preflight. Extraction input estimates assume an empty active-memory list and are lower bounds because active memories accumulate during replay.

**No price estimate is provided.** The report records `price_estimate: null`. The workflow's `max_total_requests=1` guard is deliberately far below the 10,309-request plan, so `within_request_budget=false`. This is a planning artifact only: it made no Gemini requests, did not generate answers, and does not authorize a provider run.

## Candidate-blind literal answer-alias diagnostic

This diagnostic counts literal normalized answer aliases in the retrieved text. It does not measure semantic evidence recall or answer accuracy.

| Task family | Questions | BM25@1 | BM25@5 | BM25@10 | Full context |
|---|---:|---:|---:|---:|---:|
| EventQA (candidate-blind `previous_event` query) | 1,500 | 2 / 1,500 (0.13%) | 3 / 1,500 (0.20%) | 5 / 1,500 (0.33%) | 8 / 1,500 (0.53%) |
| FactConsolidation (full question) | 800 | 485 / 800 (60.63%) | 685 / 800 (85.63%) | 744 / 800 (93.00%) | 800 / 800 (100%) |

EventQA uses the aligned `previous_event` field instead of multiple-choice candidate text. Its very low literal-alias containment is a warning that the simple lexical diagnostic does not capture this task well; it is **not** proof that retrieval fails, because relevant evidence can be paraphrased or inferential. FactConsolidation's much higher alias containment is task-specific and should not be pooled with EventQA as a single retrieval score.

## Artifact and next gate

The successful workflow uploaded six aggregate JSON files: two structural audits, two lexical coverage summaries, and two preflight summaries. The artifact contains no raw dataset rows, dialogue text, per-question records, generated answers, or model checkpoints. The downloaded ZIP is 4,449 bytes (13,809 uncompressed bytes across six files); its SHA-256 is `8da4704e8ea6856c89f27e866cf9cd0d89aada360e7aece960c324a60bbfaf6d`.

Before any answer-generation run:
1. Review this full request/token envelope and decide whether the experiment is scientifically and financially justified.
2. Confirm the exact Gemini model, tokenizer implications, endpoint, output limits, retry policy, and a provider-specific budget.
3. Freeze the dataset revision, prompts, reader conditions, retrieval configuration, scorer, and analysis plan.
4. Obtain explicit approval for provider calls. The no-call workflow itself is not authorization.

Human evidence annotations remain necessary for evidence-level quality claims. No MemoryAgentBench generation or paid provider benchmark has been run.


## Repeat full-scope no-call verification (5 December 2026)

The later pinned export/audit workflow [run 47552802998](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998) completed successfully. Its six-file aggregate artifact [15947680994](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998/artifacts/15947680994) was downloaded and inspected. It contains only structural audit counts, lexical coverage summaries, and the two no-call preflight summaries; no raw dataset rows, dialogue, per-question records, generated answers, or checkpoints were present.

The full-scope estimates repeated exactly:

- Accurate_Retrieval: 6,919 total planned requests and 808,814,879 proxy input tokens.
- Conflict_Resolution: 3,390 total planned requests and 186,994,776 proxy input tokens.
- Combined: 10,309 requests, 995,809,655 proxy input tokens, and a 1,319,552 output-token cap.
- `preflight_only=true`, `max_total_requests=1`, `within_request_budget=false`, and `price_estimate=null` in both reports.

This confirms the earlier no-call estimate; it does not authorize or perform generation. Any provider-backed run still requires a frozen protocol, provider-specific price estimate, and explicit owner budget approval.



## Repeat no-call validation — run 47552802998

The full-scope no-call export, preparation, lexical diagnostic, structural audit, and token/request preflight completed successfully in [run 47552802998](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998).

The repeated run confirmed the same scope and request envelope:

| Split | Contexts | Questions | QA requests | Extraction requests | Total requests | Proxy input tokens |
|---|---:|---:|---:|---:|---:|---:|
| Accurate_Retrieval | 15 | 1,500 in-scope | 6,000 | 919 | 6,919 | 808,814,879 |
| Conflict_Resolution | 8 | 800 | 3,200 | 190 | 3,390 | 186,994,776 |
| **Total** | **23** | **2,300** | **9,200** | **1,109** | **10,309** | **995,809,655** |

The run retained the one-request guard (`max_total_requests=1`), reported `within_request_budget=false`, and made **no Gemini API calls**. The two structural audits reported zero warnings. No provider price estimate is available; GPT-4o-mini tiktoken counts remain a proxy, not Gemini billed-token counts.

The uploaded artifact contains six aggregate JSON files (4,449 bytes compressed; 13,809 bytes uncompressed), SHA-256 `084e363b04a6c1ebf3737e513ee920b5406d590beccf58786908903576174937`. I downloaded and inspected it: the files contain aggregate counts, structural summaries, lexical coverage summaries, and preflight estimates only; no raw dialogue, question/answer text, per-question rows, or generated answers were present.

This repeat confirms preflight reproducibility. It is still not a benchmark generation run and does not authorize the 10,309-request provider experiment.
