# External benchmark selection: MemoryAgentBench EventQA and FactConsolidation

**Decision date:** 29 November 2026  
**Status (3 Dec 2026):** Pinned export and structural audit completed. The reader now has a distinct `ltm_extracted_memory` condition that replays chunks chronologically through the real `remember` extraction/versioning pipeline, retrieves only active extracted memories for current-state questions, but can include superseded versions for explicit historical questions, and keeps raw-chunk and extracted-memory arms isolated. A no-call preflight separately counts QA generation and extraction requests; extraction replay disables optional embeddings so the counted extraction request is one generation call per chunk. Full benchmark execution and results remain outstanding.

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
- At the pinned data revision, the export contains 22 Accurate_Retrieval context rows with 2,000 questions and 8 Conflict_Resolution context rows with 800 questions. These are context rows, not independent question-level groups. The Hugging Face schema includes context, aligned question/answer arrays, source labels, QA-pair IDs, and nested haystack sessions. The number of independent context groups is small; use grouped reporting and avoid overconfident significance claims.
- Preserve the official incremental order and metadata. A static full-context dump would no longer test test-time memory updates.
- Download the dataset at evaluation time; do not commit conversation text or user-like histories to this repository.
- Pin the immutable Hugging Face revision and record checksums, license metadata, code revision, model/prompt, and any exclusions.
- Do not tune ranking weights, chunking, or answer prompts against the final evaluation. Use separate development contexts if the upstream release provides them; otherwise treat the benchmark as a one-shot external test.

## What this benchmark can and cannot establish

EventQA can test whether the memory index retrieves information from incrementally accumulated histories and whether temporal event sequences remain accessible. FactConsolidation can test whether memory updates supersede stale values and preserve the distinction between current state and historical state.

Neither task alone establishes general-purpose personal-assistant quality. MemoryAgentBench also includes test-time learning and long-range understanding, but those require different algorithms and evaluation harnesses; they are explicitly out of scope for the first integration.

## Implementation sequence

1. Completed: inspect the pinned dataset rows and source metadata; establish the EventQA and FactConsolidation subsets and query counts.
2. Install the optional reader (`python -m pip install 'datasets>=3,<5'`), then export the pinned upstream data locally with `python scripts/export_memoryagentbench.py --output-dir data/memoryagentbench-local`. The exporter pins revision `00d1946269e29b41eed74511997afa8171b91e08` and defaults to `Accurate_Retrieval` and `Conflict_Resolution`. Run `python scripts/audit_memoryagentbench.py data/memoryagentbench-local/Accurate_Retrieval.jsonl --split Accurate_Retrieval --output results/memoryagentbench-accurate-retrieval-audit.json` (and repeat for Conflict_Resolution). The standard-library audit checks source counts, question/answer alignment, within-row QA-pair ID uniqueness, optional metadata alignment, nested session-turn structure, and answer-marked turns; its output contains aggregate metadata only and never writes benchmark text. It is a structural audit, not proof of chronological correctness or answerability.
3. Prepare primary-source contexts using `python scripts/prepare_memoryagentbench.py data/memoryagentbench-local/Accurate_Retrieval.jsonl --split Accurate_Retrieval --output data/memoryagentbench-prepared/accurate-retrieval.jsonl` and repeat for Conflict_Resolution. The preparer filters out reused benchmark sources, applies the official NLTK sentence segmentation and `gpt-4o-mini` tiktoken encoding at 4,096 tokens, and preserves each context with all aligned QA pairs. Install `nltk` and `tiktoken` locally for this step. Prepared JSONL contains raw benchmark chunks, questions, and answers and must remain in ignored `data/`; do not upload it as a CI artifact.

4. **Implemented reader conditions:** `scripts/run_memoryagentbench_reader.py` supports oracle/full-context, BM25 top-k, `ltm_lexical_store` (verbatim chunks stored in SQLite), and `ltm_extracted_memory` (ordered chunks processed through the real extraction and versioning pipeline). The raw and extracted conditions use separate user-scoped stores so one arm cannot contaminate the other. Store identities include split, source, and context index; the harness rejects duplicate `(split, source, context_index)` identities instead of silently merging groups. This also prevents collisions if separately prepared source files are later combined. The extracted arm maps active extracted memories back to source chunk indices for provenance in the prompt; superseded facts are excluded by default; questions explicitly asking about prior state (for example, 'before', 'previously', or 'originally') opt into version-history retrieval, while current-state questions remain active-only. Extraction replay deliberately disables optional embedding calls, making its external request count one extraction generation request per chunk. `--preflight-only` counts remaining QA calls and extraction calls separately and estimates their input tokens; the extraction estimate starts with an empty active-memory list and is therefore a lower bound as active context accumulates; during actual replay, each extraction prompt is re-estimated with the accumulated active memories and checked against `--max-input-tokens` before its Gemini call. `--resume` skips completed predictions and avoids re-extracting contexts whose extracted-condition predictions are already complete. Deterministic tests verify chronological correction, no stale fact in current-state retrieval, historical retrieval of superseded values, multi-step lineage, user isolation, request accounting, and resume behavior. Example:
   ```bash
   python scripts/run_memoryagentbench_reader.py --prepared data/memoryagentbench-prepared/accurate-retrieval.jsonl --output data/memoryagentbench-predictions/accurate-retrieval.jsonl --max-contexts 1 --limit-per-context 1 --preflight-only
   ```
   To include the application store arm in a small smoke preflight, add `--conditions oracle bm25 ltm_lexical_store`. Remove `--preflight-only` only after reviewing the request count, estimated input tokens, model configuration, and budget. To resume an interrupted paid pilot, add `--resume`. Token counts use the GPT-4o-mini tokenizer as a proxy, not Gemini's exact tokenizer; no dollar estimate is emitted.
5. **Still required for benchmark fidelity:** add prepared-data tests for future-chunk leakage, group splits, duplicate facts, and multi-step conflict/update behavior; inspect actual EventQA and FactConsolidation examples before freezing prompts. The new extracted-memory condition tests the real extraction pipeline, but no official benchmark predictions or scores have been generated.
6. Run the full benchmark only after the incremental harness, official scorer, complete prediction coverage, and a reviewed budget are ready. Publish exclusions and per-task outcomes; do not claim benchmark results from the static pilot.

## References

- Hu, Y., Wang, Y., and McAuley, J. *Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions*. ICLR 2026. https://arxiv.org/abs/2507.05257
- Official implementation and protocol: https://github.com/HUST-AI-HYZ/MemoryAgentBench
- Official row-to-QA and chunk construction: https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/main/conversation_creator.py
- Official sentence-boundary token chunker: https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/main/utils/eval_other_utils.py
- Official EventQA / FactConsolidation task configurations: https://github.com/HUST-AI-HYZ/MemoryAgentBench/tree/main/configs/data_conf
- Official dataset card and schema: https://huggingface.co/datasets/ai-hyz/MemoryAgentBench


## Data-audit implementation status

A standard-library JSONL audit utility and synthetic unit tests are now in the repository:

- `scripts/audit_memoryagentbench.py`
- `tests/test_memoryagentbench_audit.py`

The audit classifies the actual new-source label families by prefix: `eventqa_*` and `factconsolidation_*`. The exported Accurate_Retrieval split contains 15 EventQA rows and 1,500 EventQA questions (500 questions each at `eventqa_65536`, `eventqa_131072`, and `eventqa_full`). Its remaining 7 rows and 500 questions are reused sources (`longmemeval_s*` and the two RULER sources), excluded from the primary independent evaluation. The Conflict_Resolution split contains 8 FactConsolidation rows and 800 questions: 4 multi-hop (`factconsolidation_mh_*`) and 4 single-hop (`factconsolidation_sh_*`) source/size groups, each with 100 questions.

The 300 chunk sessions, 6,484 turns, and 546 `has_answer`-marked turns in Accurate_Retrieval belong to the reused `longmemeval_s*` rows (300 questions), not to EventQA. EventQA and FactConsolidation do not expose per-question `has_answer` turn labels in these exports. Conflict_Resolution has no `haystack_sessions` field; this is expected. Do not treat the LongMemEval-derived annotation counts as EventQA evidence labels. The source family, context-row, and question counts are structural dataset counts, not benchmark scores or independent sample sizes.

The audit validates question/answer and `qa_pair_ids` alignment, checks QA-pair ID uniqueness within each context row (the upstream IDs legitimately repeat across different context rows), traverses nested `haystack_sessions`, and reports `has_answer` annotations by source family. It does not retain or emit context, question, answer, or turn text. Both exported splits passed the structural audit at pinned revision `00d1946269e29b41eed74511997afa8171b91e08`.

The scorer keys each QA by `(split, source, context_index, question_index)` so source groups with reused numeric indices cannot collide; legacy prediction files without `source` remain supported only when the remaining identity is unambiguous. Partial-score reports include question and context coverage fractions for each condition, in addition to overall coverage. Empty prediction strings are rejected. The official `ConversationCreator` treats each dataset row as one shared context with multiple QA pairs, then calls `chunk_text_into_sentences(context, chunk_size=4096)`. The official EventQA configs use a 4,096-token chunk size and context limits of 65,536, 131,072, and 800,000 tokens; each of the five context rows in each size group carries 100 questions. FactConsolidation uses the same 4,096-token chunk size, with four single-hop and four multi-hop context rows at 6k, 32k, 64k, and 262k context sizes; each row carries 100 questions. Thus the primary evaluation has 15 EventQA context groups and 8 FactConsolidation context groups, not 2,300 independent samples. Preserve each row as a group and feed its chunks in the official order before asking its aligned questions.


The exporter is implemented as `scripts/export_memoryagentbench.py`. It writes only to the locally ignored `data/` directory; do not commit exported JSONL because it contains benchmark context, questions, and answers. The audit outputs aggregate counts and should be stored under the ignored `results/` directory. The final GitHub Actions run (`46283614599`) successfully exported both pinned splits, passed the corrected structural audit, and uploaded only the aggregate audit JSON files. A follow-up audit now attributes the `haystack_sessions` and `has_answer` annotations to their source family, confirming that these labels belong to the reused LongMemEval rows rather than EventQA. An earlier audit exposed two assumptions that were corrected: QA-pair IDs can repeat across different context rows, and the new-source labels use `eventqa_*` / `factconsolidation_*` prefixes.

Official metric mapping is documented in the upstream benchmark README: EventQA and FactConsolidation use `substring_exact_match`; the strict `exact_match` metric applies to other task families such as LRU and TTL. The project will report the official metric plus a stricter exact-match diagnostic to expose any verbosity-related scoring sensitivity.


## Official chunk preparation implementation

`scripts/prepare_memoryagentbench.py` now mirrors the upstream `chunk_text_into_sentences` behavior: NLTK sentence boundaries, `tiktoken.encoding_for_model("gpt-4o-mini")`, a 4,096-token target, and ordered sentence packing. It filters to `eventqa_*` and `factconsolidation_*` rows, emits one record per original context row, and keeps that row's QA pairs together with question metadata. The pure preparation function accepts injected sentence/token functions so tests run without downloading NLTK data or installing benchmark dependencies. Preparation now rejects blank questions, empty/non-string answer aliases, and misaligned per-question metadata before writing prepared rows; this prevents malformed QA records from silently entering reader preflight or scoring. This is a chunk-preparation step only; it does not call a model, answer questions, or claim benchmark performance.


## Scoring report provenance

Every report written by `score_memoryagentbench.py` now includes a privacy-preserving reproducibility block: SHA-256 hashes of the exact prepared JSONL and prediction JSONL, the scorer source file hash/name, schema version, bootstrap seed, resample count, confidence level, context-group bootstrap unit, and whether partial scoring was enabled. The block contains no raw benchmark or prediction text. Report output is written via a same-directory temporary file, flushed and fsynced, then atomically replaced; an interrupted scoring write therefore cannot leave a partially written final JSON report. The report hash itself is intentionally not self-embedded (which would be circular); archive/hash the completed report externally when publishing it.

## Scorer compatibility audit

The scoring helpers were cross-checked against the upstream `utils/eval_other_utils.py` implementation. The official normalization lowercases text, removes ASCII `string.punctuation`, removes the articles `a/an/the`, and collapses whitespace. Its answer parser searches for the first line containing `Answer:` (case-insensitive), otherwise falls back to the first line. EventQA and FactConsolidation use `substring_exact_match`, where the normalized gold alias must be a substring of the normalized parsed prediction; normalized exact match is retained as a stricter diagnostic. Both metrics take the maximum across answer aliases, including nested-list aliases. The local scorer now also accepts the official scalar-string answer representation and rejects malformed non-string nested aliases instead of silently dropping them.

The upstream benchmark README documents the metric mapping: Accurate Retrieval and Conflict Resolution use `substring_exact_match`; exact match is used for other task families. References: upstream [evaluation utilities](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/main/utils/eval_other_utils.py) and [benchmark metric mapping](https://github.com/HUST-AI-HYZ/MemoryAgentBench#-clarification-on-evaluation-metrics).

## Deterministic answer scoring

`scripts/score_memoryagentbench.py` scores local prediction JSONL against the prepared QA groups. It reproduces the upstream answer normalization (lowercase, ASCII punctuation removal, article removal, whitespace collapse), first-line `Answer:` parsing, and max-over-aliases behavior. It reports official SubEM (`substring_exact_match`) and normalized exact match separately, by source, plus context-row bootstrap intervals and paired context-cluster differences. Prediction coverage must match across all conditions; duplicate or unpaired QA predictions are rejected. Only aggregate metrics are written to the report. Example:

```bash
python scripts/score_memoryagentbench.py \
  --prepared data/memoryagentbench-prepared/accurate-retrieval.jsonl \
  --predictions data/memoryagentbench-predictions.jsonl \
  --output results/memoryagentbench-accurate-retrieval-scores.json
```

The scorer does not generate predictions or imply any results; it is ready for use once a fixed reader produces the local prediction file.


## Budget-limited reader pilot

`scripts/run_memoryagentbench_reader.py` provides an opt-in Gemini reader comparison. It uses the repository's configured `GEMINI_MODEL` (default `gemini-2.5-flash`) and fixed reader instructions for both conditions: all chunks (`oracle`) versus BM25 top-k chunks. The default is intentionally restricted to one context and one question per context, so it makes two generation requests. It does not run automatically in CI. Install `tiktoken`, set `GEMINI_API_KEY`, and run:

```bash
python scripts/run_memoryagentbench_reader.py \
  --prepared data/memoryagentbench-prepared/accurate-retrieval.jsonl \
  --output data/memoryagentbench-predictions.jsonl
python scripts/score_memoryagentbench.py \
  --prepared data/memoryagentbench-prepared/accurate-retrieval.jsonl \
  --predictions data/memoryagentbench-predictions.jsonl \
  --output results/memoryagentbench-reader-pilot.json \
  --allow-partial
```

The reader estimates input size with the GPT-4o tokenizer as a conservative guard; it is not Gemini's exact token count. Raw predictions are benchmark-derived text and remain in ignored `data/`; scoring writes aggregate metrics only. The pilot is a pipeline smoke test, not a benchmark result. Increase `--max-contexts` and `--limit-per-context` only after reviewing expected request count and token cost. A complete run requires paired predictions for every question under every condition and should omit `--allow-partial`.

### Pilot resource accounting and interpretation

The scorer also aggregates each prediction row's optional `estimated_input_tokens_gpt4o` by condition. It reports how many estimates are present or missing, their total, and their mean. These are answer-prompt estimates only, produced with the GPT-4o-mini tiktoken encoding; they are not Gemini billing-token measurements and do not include the additional chronological extraction calls required by `ltm_extracted_memory`. The reader preflight reports extraction-call counts and a separate extraction-token estimate, but its extraction estimate assumes an empty active-memory list and can understate later accumulated prompts. During an actual replay, the reader re-estimates each accumulated extraction prompt and enforces the per-request ceiling before calling the model.

The reader also enforces a hard cap on the total number of remaining generation requests (QA plus extraction) before loading the Gemini environment or making any paid call. The default cap is 10 requests and can be adjusted explicitly with `--max-total-requests`. Preflight always reports the remaining request count, configured cap, and whether the plan fits; it does not make calls or write predictions. A non-preflight run that exceeds the cap exits before model generation. This request cap complements, rather than replaces, the per-request input-token ceiling.

The available reader conditions are `oracle` (all original chunks), `bm25` (top-k chunks ranked directly), `ltm_lexical_store` (ordered raw chunks inserted into the SQLite memory store and retrieved lexically), and `ltm_extracted_memory` (ordered chunks replayed through the Gemini-backed extraction/versioning pipeline, then retrieved from active or historically superseded extracted facts). The latter two are separate experimental arms, not interchangeable implementations of BM25. Report extraction requests and answer requests separately; do not interpret QA-only token totals as total experiment cost.

Before any paid pilot, run `--preflight-only`, inspect contexts, questions, condition count, remaining QA requests, extraction requests, token estimates, and per-request ceilings. No full benchmark or paid generation should be launched without explicit budget approval. A partial pilot is a smoke test and should be labeled with its actual question/context coverage; it must not be presented as a full benchmark result.
### Reproducible experiment manifests

Every completed reader run now writes a machine-readable manifest beside its predictions by default (`<output>.manifest.json`); override the location with `--manifest`. The manifest records the pinned dataset ID/revision, prepared-input SHA-256, configured Gemini model identifier, reader conditions and limits, prompt-template hashes, retrieval implementation labels, tokenizer-proxy description, source-control revision (`--code-revision`, falling back to `GITHUB_SHA`), Python version, aggregate prediction counts, output SHA-256, and the preflight request/token plan.

The manifest deliberately excludes prepared benchmark text, questions, answers, generated predictions, API keys, and other credentials. It stores hashes rather than raw file contents. It is written atomically after the prediction run completes; a prediction checkpoint from an interrupted run remains resumable even if no final manifest was written. When `--resume` finds an existing manifest, it refuses to silently replace it if immutable run configuration differs. Use the original settings or a distinct output/manifest path for a genuinely different experiment. It also verifies that the current checkpoint's SHA-256, total row count, and per-condition row counts exactly match the manifest before allowing continuation. If the output has changed since that manifest was written, resume fails closed; restore the matching checkpoint or use a new output path. The manifest timestamp and output hash change when a resumed run completes. Before resuming, every checkpoint row is validated against the current prepared input and requested conditions; foreign/stale QA identities, source mismatches, empty predictions, invalid token estimates, and duplicate identities fail closed before any new model generation. A malformed or truncated JSONL row also fails with its file and line number; repair or restore the checkpoint explicitly rather than silently discarding a possibly completed paid response. Each QA generation is preceded by an atomically replaced `.pending.json` journal containing only the request identity and metadata. After the response, the prediction JSONL is rewritten through a temporary file, flushed with `fsync`, and atomically replaced before the journal is removed. If a process stops with a journal whose identity is absent from the checkpoint, resume stops and requires explicit human resolution instead of automatically repeating a potentially submitted paid request. A journal whose identity is already checkpointed is safe to clear. The atomic writer also refuses to append to a checkpoint with a truncated final line. The extracted-memory arm now persists a separate SQLite store and progress journal per `(split, source, context_index)` beneath `<output>.extraction/`. It records the exact ordered chunk-sequence SHA-256, the SQLite store SHA-256, and a durable completion marker after each successful extraction, then resumes at the first uncompleted chunk. Preflight and resume verify both hashes before further generation. When an extracted-memory run completes, the experiment manifest also validates that every in-scope context has a complete extraction checkpoint, rejects unexpected context directories and unresolved pending journals, and records per-context progress/store hashes plus an aggregate checkpoint SHA-256 and aggregate completed/expected chunk counts. It also validates that the persisted extraction events form a complete, unique, chronological sequence with well-typed source-turn provenance and nonnegative saved-memory counts. The manifest contains hashed context identities only; it does not expose context text, questions, answers, or extracted memory content. This ties the final prediction manifest to the exact durable extraction state used by the run. Preflight reads this progress state and counts only uncompleted extraction chunks; it also rejects mismatched chunk hashes and unresolved extraction journals before calculating the remaining request budget. A per-chunk pending journal is written immediately before the extraction call. If a process stops while that journal is present and no completion marker exists, resume fails closed and requires inspection rather than automatically repeating a possibly submitted paid extraction call. Completed chunks are not replayed. Extraction state is local benchmark-derived data and must remain under ignored `data/`; use `--resume` with the same prepared input/output to continue, or choose a new output path for a fresh experiment. This narrows the interruption risk to an ambiguous in-flight extraction request rather than replaying every chunk.

Example:

```bash
python scripts/run_memoryagentbench_reader.py \
  --prepared data/memoryagentbench-prepared/accurate-retrieval.jsonl \
  --output data/memoryagentbench-predictions/accurate-retrieval.jsonl \
  --manifest data/memoryagentbench-predictions/accurate-retrieval.manifest.json \
  --preflight-only
```

The preflight command remains read-only and does not create a manifest. `GITHUB_SHA` is recorded when available; otherwise the manifest explicitly records that the code revision was not supplied. For local experiments, pass the checked-out commit with `--code-revision` (or set `GITHUB_SHA` in the run environment).


### Scoring-to-reader manifest verification

The scorer now auto-detects the adjacent reader manifest at `<predictions>.manifest.json`; pass `--manifest PATH` when it is stored elsewhere. When a manifest is present or explicitly requested, scoring fails closed unless its schema is supported and its prepared-input SHA-256, prediction-output SHA-256, total row count, per-condition counts, and configured conditions match the exact files being scored. Every configured condition must be represented; a manifest cannot silently omit an entire experimental arm. The report records the manifest fingerprint and its dataset ID/revision, model, code revision, and configured conditions. A stale or mismatched manifest is an error, not a warning. For standalone/legacy prediction files with no reader manifest, scoring remains available and the report records `reader_manifest: null`.

Every report now labels `evaluation_status` as `complete` or `partial` and includes `is_complete_evaluation`; a partial report cannot be mistaken for a complete run based only on aggregate metrics. Its reproducibility block identifies the scorer protocol, normalization and parser rules, primary official metric (SubEM), diagnostic exact-match metric, input/scorer/manifest hashes, and bootstrap settings. The report still excludes raw benchmark text and predictions.

When scoring a reader run, use the same prepared input and prediction file used by the runner. The adjacent manifest is verified automatically:

```bash
python scripts/score_memoryagentbench.py \
  --prepared data/memoryagentbench-prepared/accurate-retrieval.jsonl \
  --predictions data/memoryagentbench-predictions/accurate-retrieval.jsonl \
  --output results/memoryagentbench-accurate-retrieval-scores.json
```


#### Declared reader scope and coverage denominator

When a reader manifest is verified, the scorer applies the manifest's `max_contexts` and `limit_per_context` to the prepared rows before computing the evaluation denominator. Thus `complete` means every QA in the declared reader scope has paired predictions for every configured condition; it does not claim that the entire prepared dataset was evaluated. The report includes `reader_evaluation_scope` with the configured limits and exact scoped context/question counts. The provenance block continues to hash the full prepared JSONL file, so the source artifact remains unambiguous. Without a reader manifest, scoring retains the legacy behavior of treating the entire prepared file as the evaluation scope.


## Cross-run report comparability contract

Use `scripts/compare_memoryagentbench_reports.py` only for aggregate score reports produced by the manifest-aware scorer. It rejects partial evaluations and legacy reports without reader-manifest provenance or declared scope. The compatibility signature requires the same benchmark dataset ID and immutable revision, full prepared-input SHA-256, declared reader limits and exact scoped context/question counts, split-level and source-level coverage counts, exact configured condition set, and scorer protocol/normalization/parser/metric definitions.

The scorer now records question and context counts alongside each source's metrics and adds per-split question/context coverage. This metadata is aggregate-only and does not expose benchmark text, questions, answers, or predictions. Every condition in a report must have identical split/source coverage before a comparison is accepted.

Bootstrap seed, resample count, cluster unit, and confidence level must also match by default. If only point estimates are being compared and bootstrap settings differ, pass `--allow-different-bootstrap-settings`; the output explicitly says that confidence-interval widths are not comparable. This option does not relax dataset, input, scope, coverage, condition, or scorer checks.

Example:

```bash
python scripts/compare_memoryagentbench_reports.py \
  --left results/run-a.json \
  --right results/run-b.json \
  --output results/run-a-vs-run-b.json
```

The utility reports descriptive right-minus-left differences for the primary official metric and diagnostic exact match, per condition. It does not claim a cross-run paired test or statistical significance: the aggregate reports intentionally do not retain question-level predictions. For inferential cross-run testing, preserve a separately governed local analysis dataset and implement a valid paired design before making such claims. Never publish benchmark-derived raw rows or predictions in the repository.


### Optional paired cross-run inference with private score sidecars

For a complete manifest-backed scoring run, add `--paired-scores-output results/private-run-a-paired-scores.json`. The sidecar contains only SHA-256 fingerprints of QA/context identities and binary correctness values for SubEM and exact match. It does not contain source text, questions, answers, or generated predictions. The score report records the sidecar's SHA-256 so later analysis can verify that the exact artifact is being used.

Keep these sidecars local in the ignored `results/` directory. Although identifiers are hashed, treat the files as private benchmark-analysis artifacts and do not commit or publish them.

When two compatible reports and their matching sidecars are available, request a paired context-cluster bootstrap comparison:

```bash
python scripts/score_memoryagentbench.py \
  --prepared data/memoryagentbench-prepared/accurate-retrieval.jsonl \
  --predictions data/run-a-predictions.jsonl \
  --output results/run-a.json \
  --paired-scores-output results/private-run-a-paired-scores.json

python scripts/compare_memoryagentbench_reports.py \
  --left results/run-a.json --right results/run-b.json \
  --left-paired-scores results/private-run-a-paired-scores.json \
  --right-paired-scores results/private-run-b-paired-scores.json \
  --output results/run-a-vs-run-b.json \
  --paired-bootstrap-seed 20261203 \
  --paired-bootstrap-resamples 20000
```

The paired analysis aligns hashed QA identities, verifies identical context-cluster assignments, calculates right-minus-left per-question correctness differences, and resamples context clusters with replacement. It reports a 95% cluster-bootstrap interval for the mean paired difference by condition and metric. It does not calculate a p-value or claim formal statistical significance. The bootstrap seed and resample count for this cross-run analysis are explicit in the comparison output; they are separate from the within-run bootstrap settings used by each scorer report.
