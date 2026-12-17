# MemoryAgentBench primary-source export and audit

**Run:** GitHub Actions `46288761148`  
**Code revision:** `f1ddb3b5f75031f6d021815f83b20fcf1c4430c5`  
**Dataset:** `ai-hyz/MemoryAgentBench`, pinned data revision `00d1946269e29b41eed74511997afa8171b91e08`  
**Status:** export, preparation, lexical diagnostic, structural audits, aggregate summary, and aggregate-only artifact upload all succeeded.

## Scope and source accounting

| Split | Included primary source | Included rows | Included questions | Excluded rows / questions |
|---|---|---:|---:|---:|
| Accurate Retrieval | EventQA (`eventqa_131072`, `eventqa_65536`, `eventqa_full`) | 15 | 1,500 | 7 / 500 |
| Conflict Resolution | FactConsolidation (`factconsolidation_mh_*`, `factconsolidation_sh_*`) | 8 | 800 | 0 / 0 |

Accurate Retrieval's 7 excluded rows comprise 5 LongMemEval-S-derived rows (300 questions) and 2 RULER-derived rows (200 questions). These are excluded from the primary-source evaluation to avoid mixing reused benchmark sources with EventQA. The export audit reports 2,000 total Accurate Retrieval questions across all source rows, of which 1,500 are in the primary EventQA subset. Conflict Resolution contains 800 FactConsolidation questions across 8 rows.

Structural audit results:
- Accurate Retrieval: 2,000 QA-pair IDs, all unique within rows; 15 primary-source rows; no warnings.
- Conflict Resolution: 800 QA-pair IDs, all unique within rows; 8 primary-source rows; no warnings.
- Accurate Retrieval's exported source metadata includes 6,484 turns and 300 chunk sessions for the excluded LongMemEval-S-derived rows; these are not counted as primary EventQA evidence.
- Conflict Resolution has no `haystack_sessions` turn structure in this export; its content is represented through the prepared context/chunk format.

## Literal answer-alias coverage diagnostic

This diagnostic asks whether any normalized accepted-answer alias occurs literally as a substring in the retrieved chunk text. It is a narrow lexical proxy, **not** semantic evidence recall, retrieval quality, or answer accuracy.

| Primary split | Questions | BM25 top 1 | BM25 top 5 | BM25 top 10 | Full context |
|---|---:|---:|---:|---:|---:|
| EventQA / Accurate Retrieval | 1,500 | 2 (0.13%) | 5 (0.33%) | 6 (0.40%) | 8 (0.53%) |
| FactConsolidation / Conflict Resolution | 800 | 485 (60.63%) | 685 (85.63%) | 744 (93.00%) | 800 (100%) |

### EventQA by context variant

| Source | Questions | BM25 top 1 | BM25 top 5 | BM25 top 10 | Full context |
|---|---:|---:|---:|---:|---:|
| `eventqa_131072` | 500 | 1 (0.2%) | 3 (0.6%) | 3 (0.6%) | 3 (0.6%) |
| `eventqa_65536` | 500 | 1 (0.2%) | 1 (0.2%) | 1 (0.2%) | 1 (0.2%) |
| `eventqa_full` | 500 | 0 (0%) | 1 (0.2%) | 2 (0.4%) | 4 (0.8%) |

### FactConsolidation by context variant

| Source | Questions | BM25 top 1 | BM25 top 5 | BM25 top 10 |
|---|---:|---:|---:|---:|
| `factconsolidation_mh_6k` | 100 | 65% | 100% | 100% |
| `factconsolidation_mh_32k` | 100 | 43% | 78% | 100% |
| `factconsolidation_mh_64k` | 100 | 45% | 66% | 86% |
| `factconsolidation_mh_262k` | 100 | 25% | 51% | 61% |
| `factconsolidation_sh_6k` | 100 | 90% | 100% | 100% |
| `factconsolidation_sh_32k` | 100 | 82% | 99% | 100% |
| `factconsolidation_sh_64k` | 100 | 69% | 98% | 100% |
| `factconsolidation_sh_262k` | 100 | 66% | 93% | 97% |

Full-context alias coverage is 100% for all FactConsolidation variants. The corresponding EventQA result remains below 1%, even with full context. This is a warning that literal answer-string matching is poorly aligned with EventQA's answer/evidence representation; it is **not** evidence that BM25 retrieves no useful EventQA evidence. A semantic or evidence-span relevance annotation is needed before drawing retrieval-quality conclusions.

## Interpretation and next evaluation steps

1. Treat these numbers only as a lexical diagnostic. Do not report them as benchmark scores or semantic recall.
2. For EventQA, inspect answer normalization, alias availability, and question-to-evidence alignment; add a separately annotated evidence-recall measure before comparing retrievers.
3. For FactConsolidation, the lexical proxy is more informative, but still does not establish answer correctness or correct temporal/conflict resolution.
4. Run the benchmark's official answer metric only after generating predictions for all included QA keys under each frozen condition. Keep answer correctness, evidence retrieval, stale-answer rate, and unsupported-answer rate separate.
5. Preserve the source exclusions and context-grouped evaluation protocol; do not tune on the final held-out questions.

## Reproducibility and artifacts

- Workflow run: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46288761148
- Code commit: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/commit/f1ddb3b5f75031f6d021815f83b20fcf1c4430c5
- The workflow uploaded only four aggregate JSON reports. Raw exported/prepared benchmark text was not uploaded or committed.
- No Gemini/API generation calls were made.


## Prepared artifact count verification — 2026-12-17

The reader now validates the prepared manifest's `exported_rows`,
`prepared_contexts`, and `prepared_questions` fields as non-negative
integers (explicitly rejecting booleans). It counts prepared context rows and
their `qa_pairs` after loading the prepared JSONL and rejects malformed rows
or any context/question count mismatch before preflight, resume validation, or
provider work. The evidence evaluator already performs prepared-count checks;
this closes the reader-side enforcement gap without changing benchmark data
or scoring semantics.

The manifest hash still provides integrity detection, not authenticity: a
party able to replace both the prepared JSONL and its manifest can replace the
recorded digest and counts as well. Raw benchmark text remains local. No
provider-backed generation or paid benchmark run was started for this change.

Prepared context/question counting is now implemented once in
`src/ltm/memoryagentbench_artifacts.py` and shared by the reader and evidence
evaluator. Both consumers reject non-object context rows and require each row's
`qa_pairs` field to be a list, avoiding drift between the two validation paths.
