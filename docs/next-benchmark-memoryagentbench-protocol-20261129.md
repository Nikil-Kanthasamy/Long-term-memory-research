# External benchmark selection: MemoryAgentBench EventQA and FactConsolidation

**Decision date:** 29 November 2026  
**Status:** Selected for the next independent evaluation; no benchmark score claimed yet.

## Why add another benchmark

The current retrieval experiments use LongMemEval-S, LoCoMo, and PRAGMA. They establish that BM25, stopword removal, and BM25+Jaccard RRF behave differently across turn-level factual QA and whole-session personalized guidance. They do not yet test the full memory lifecycle: ingesting information incrementally, then resolving later updates and contradictions.

A new benchmark should therefore contribute capabilities and data that are not just another re-scoring of the existing test sets.

## Selected source

**MemoryAgentBench** (Hu, Wang, and McAuley; ICLR 2026) is designed around incremental multi-turn interaction. Its four stated competencies are accurate retrieval, test-time learning, long-range understanding, and conflict resolution. The benchmark's protocol feeds conversation chunks incrementally, then asks multiple questions against the accumulated history.

- Paper: https://arxiv.org/abs/2507.05257
- Official code: https://github.com/HUST-AI-HYZ/MemoryAgentBench
- Dataset: https://huggingface.co/datasets/ai-hyz/MemoryAgentBench
- Declared dataset and code license: MIT (verify the exact upstream revision and license files before redistribution).
- Data-bearing Hugging Face revision pinned for the initial audit: `00d1946269e29b41eed74511997afa8171b91e08` (the dataset-card README was subsequently updated at `7ea0669`; the parquet data files were last changed at the pinned data revision).
- Dataset card reports four splits: Accurate_Retrieval (22 context examples), Test_Time_Learning (6), Long_Range_Understanding (110), and Conflict_Resolution (8).

## First evaluation targets

### 1. EventQA — accurate retrieval with temporal event chains

Use EventQA as the first external retrieval evaluation. It is one of the newly constructed MemoryAgentBench datasets, rather than a re-use of LongMemEval or LoCoMo. The task involves event sequences and questions over incrementally supplied chunks.

Initial protocol:
1. Pin the dataset revision and record the upstream source field for every example.
2. Replay chunks in their prescribed order; never expose future chunks to the memory index.
3. Index the same units for all retrieval arms.
4. Compare BM25, the frozen BM25+Jaccard RRF arm, and the existing experimental selective lexical policy only if the upstream annotation supports evidence-level scoring.
5. Report exact-match/substring answer score only if a deterministic reader is included; keep retrieval recall and answer accuracy separate.
6. Group all questions sharing a context/sequence in the same evaluation unit.

### 2. FactConsolidation — update and contradiction resolution

Use FactConsolidation as the next capability test. This is the most direct external test of the project's known weakness: stale facts and conflicting updates.

Initial protocol:
1. Replay each fact/conversation chunk chronologically.
2. Compare append-only memory against a simple versioned-fact memory that records entity, attribute, value, timestamp/order, and source.
3. At query time, retrieve both current and superseded values when the question asks about change history; otherwise rank the current supported value first.
4. Score single-hop and multi-hop conflict-resolution cases separately, using the benchmark's official answer metric and parser.
5. Record stale-answer rate, unsupported-answer rate, and update correctness in addition to aggregate accuracy.

Do not use LLM-as-judge scores as the only metric. First reproduce the official deterministic metric and strict answer parsing.

## Leakage and scope controls

- The MemoryAgentBench dataset includes reformulated data from existing benchmarks as well as new EventQA and FactConsolidation datasets. Filter to the new-source examples for the primary independent evaluation; report any reused-source examples separately.
- Do not use the LongMemEval-derived portion as evidence of external generalization, because LongMemEval has already been used in this repository.
- At the pinned data revision, the dataset card reports 22 Accurate_Retrieval rows and 8 Conflict_Resolution rows, but these are context-level rows, not necessarily question counts. The Hugging Face card's nested schema includes context, aligned question/answer arrays, source labels, QA-pair IDs, and nested haystack sessions. The number of independent context groups is small; use grouped reporting and avoid overconfident significance claims.
- Preserve the official incremental order and metadata. A static full-context dump would no longer test test-time memory updates.
- Download the dataset at evaluation time; do not commit conversation text or user-like histories to this repository.
- Pin the immutable Hugging Face revision and record checksums, license metadata, code revision, model/prompt, and any exclusions.
- Do not tune ranking weights, chunking, or answer prompts against the final evaluation. Use separate development contexts if the upstream release provides them; otherwise treat the benchmark as a one-shot external test.

## What this benchmark can and cannot establish

EventQA can test whether the memory index retrieves information from incrementally accumulated histories and whether temporal event sequences remain accessible. FactConsolidation can test whether memory updates supersede stale values and preserve the distinction between current state and historical state.

Neither task alone establishes general-purpose personal-assistant quality. MemoryAgentBench also includes test-time learning and long-range understanding, but those require different algorithms and evaluation harnesses; they are explicitly out of scope for the first integration.

## Implementation sequence

1. Inspect the pinned dataset rows and source metadata; establish the exact EventQA and FactConsolidation subsets and query counts.
2. Install the optional reader (`python -m pip install 'datasets>=3,<5'`), then export the pinned upstream data locally with `python scripts/export_memoryagentbench.py --output-dir data/memoryagentbench-local`. The exporter pins revision `00d1946269e29b41eed74511997afa8171b91e08` and defaults to `Accurate_Retrieval` and `Conflict_Resolution`. Run `python scripts/audit_memoryagentbench.py data/memoryagentbench-local/Accurate_Retrieval.jsonl --split Accurate_Retrieval --output results/memoryagentbench-accurate-retrieval-audit.json` (and repeat for Conflict_Resolution). The standard-library audit checks source counts, question/answer alignment, duplicate QA-pair IDs, optional metadata alignment, nested session-turn structure, and answer-marked turns; its output contains aggregate metadata only and never writes benchmark text. It is a structural audit, not proof of chronological correctness or answerability.
3. Add deterministic baseline evaluation for incremental BM25 retrieval and versioned-fact conflict resolution.
4. Add tests for future-chunk leakage, group splits, duplicate facts, and update ordering.
5. Run the benchmark once with frozen settings and publish all exclusions and per-task outcomes.

## References

- Hu, Y., Wang, Y., and McAuley, J. *Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions*. ICLR 2026. https://arxiv.org/abs/2507.05257
- Official implementation and protocol: https://github.com/HUST-AI-HYZ/MemoryAgentBench
- Official dataset card and schema: https://huggingface.co/datasets/ai-hyz/MemoryAgentBench


## Data-audit implementation status

A standard-library JSONL audit utility and synthetic unit tests are now in the repository:

- `scripts/audit_memoryagentbench.py`
- `tests/test_memoryagentbench_audit.py`

The audit deliberately separates the three new-source labels (`event_qa`, `fact_mh`, `fact_sh`) from all other sources. The official harness maps Accurate Retrieval (`event_qa`, alongside the reused RULER sources) and Conflict Resolution (`fact_mh`, `fact_sh`) to `substring_exact_match`; LRU and TTL use strict `exact_match`, so those metrics must not be conflated. It reports context-row and question counts separately, validates question/answer and `qa_pair_ids` alignment, detects duplicate pair IDs across rows, traverses the nested `haystack_sessions` structure, and reports `has_answer` annotations. It does not retain or emit context, question, answer, or turn text.

**Not yet done:** the actual upstream parquet files have not yet been exported and audited. Therefore no actual EventQA/FactConsolidation row counts, question counts, or annotation coverage are claimed here. The pinned revision is the data-bearing commit; the current dataset card may continue to change independently.


The exporter is implemented as `scripts/export_memoryagentbench.py`. It writes only to the locally ignored `data/` directory; do not commit exported JSONL because it contains benchmark context, questions, and answers. The audit outputs aggregate counts and should be stored under the ignored `results/` directory.

Official metric mapping is documented in the upstream benchmark README: EventQA and FactConsolidation use `substring_exact_match`; the strict `exact_match` metric applies to other task families such as LRU and TTL. The project will report the official metric plus a stricter exact-match diagnostic to expose any verbosity-related scoring sensitivity.
