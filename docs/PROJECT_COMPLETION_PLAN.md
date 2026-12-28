# Project completion plan

**Project:** Long-Term Memory Model with content-creation integration  
**Working branch:** `integration/research-audit-2026-12-05`  
**Status reviewed:** 13 December 2026  

> **Historical snapshot notice:** The branch and review date above describe the original baseline of this plan, not the current branch tip. Later dated entries record subsequent work and verification. The local web-interface milestone and its CI records are documented in the 29 December 2026 sections below; the current working branch for those changes is `feature/web-app-local-first-2026-12-27`. Earlier status statements remain historical unless explicitly refreshed.

**Purpose:** define the remaining work and the evidence required before calling this project complete.

This repository contains several related research tracks. They must not be collapsed into one claim of a finished "memory model". The current system is a persistent memory application using a hosted generation model, plus a separate small from-scratch language-model experiment. The latter has not yet demonstrated reliable memory-grounded QA.

## 1. Current baseline

| Area | Current state | What remains before completion |
|---|---|---|
| Persistent store | SQLite conversation and memory records, migrations, user-scoped search | Full lifecycle/security review, migration tests, backup/restore and deletion verification |
| Memory extraction | Gemini-based durable-fact extraction and consolidation | Error visibility, extraction quality evaluation, adversarial and correction tests |
| Temporal memory | Versioning, supersession, validity windows, history/timeline | Strong chronological conflict-resolution tests and benchmark evidence |
| Retrieval | BM25 default; semantic embeddings optional; LongMemEval-S, LoCoMo, PRAGMA research | Keep defaults evidence-led; evaluate answer quality separately from retrieval |
| Content creation | Eight formats, optional memory context, revision, advisory review | Human quality ratings, factuality/privacy red-team tests, end-to-end release validation |
| From-scratch LM | Small byte/BPE decoder-only Transformer, local training and memory prompting | Improve instruction following and unseen-fact generalization; do not integrate as default until it passes gates |
| MemoryAgentBench | Pinned export, source audit, chunk preparation, lexical and extraction-based reader conditions, request/token preflight, scorer | Complete frozen EventQA and FactConsolidation answer evaluation; human evidence annotations still outstanding |
| Packaging and release | CLI, docs, unit-test workflow, research branch and open PR | Reproducible install, full CI, privacy review, release notes, reviewed merge to `main` |

### Important existing evidence

- Cross-benchmark retrieval experiments show that retrieval changes are task-dependent. BM25 remains the default; neither broad nor selective stopword variants nor BM25+Jaccard RRF should be promoted globally on current evidence.
- The from-scratch model is a research prototype, not a production content model. Earlier unseen-fact tests did not demonstrate exact-answer generalization. Retrieval finding the answer in memory is not proof the generator understood or used it.
- The content-quality pilot has eight synthetic briefs. It defines a blind human-rating workflow but has no completed human ratings and therefore no evidence that memory improves content quality.
- MemoryAgentBench's primary subset contains 15 EventQA context groups / 1,500 questions and 8 FactConsolidation context groups / 800 questions. Context groups—not individual questions—are the independent grouping unit. The existing tiny reader pilot is a pipeline smoke test, not benchmark performance.

## 2. Workstreams and acceptance gates

### A. Stabilize and protect the baseline

**Acceptance criteria**
- All standard-library unit tests pass on the active branch.
- Optional PyTorch tests run in their dedicated workflow and are reported separately when dependencies are unavailable.
- Every bug fix adds or restores a regression test.
- No benchmark data, personal memory data, API keys, model checkpoints, or corpora are committed.
- CI artifacts contain aggregate metrics only unless the artifact has been explicitly reviewed as safe.

**Current action completed (3 Dec 2026):** repaired a malformed MemoryAgentBench evidence evaluator, restored the removed dataset-revision regression tests, fixed nested subgroup aggregation, and observed the branch unit-test workflow pass: [run 46957192073](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/46957192073).

### B. Complete memory lifecycle correctness

**Required test matrix**
- Same-user retrieval and strict cross-user isolation.
- Add, retrieve, deduplicate, supersede, inspect history, forget/delete, and restart persistence.
- Old facts remain auditable but do not override current facts in present-state answers.
- Historical questions can still retrieve superseded values with temporal context.
- Invalid, stale, cross-user, and repeated supersession IDs are rejected safely.
- Database migrations work from every supported prior schema.
- Extraction/API failures are visible to callers and logs; a stored conversation turn must not silently look like successful memory extraction.
- Hostile text in conversation/memory is treated as data, not executable instructions.

**Release gate:** all behaviors covered by deterministic tests, with no external model calls required for the core storage/retrieval test suite.

**Current action completed (3 Dec 2026):** hardened memory provenance and deletion semantics. `add_memory` now rejects missing or cross-user source-turn references. Memory-only deletion re-parents direct supersession descendants to the deleted record's predecessor so the remaining history chain stays connected. Added regression coverage for both cases; full source erasure remains the distinct `forget-turn` operation. This does not yet satisfy encryption, backup/restore, or complete operational privacy gates.

**Current action completed (3 Dec 2026):** added consistent SQLite backup and guarded restore primitives using SQLite's online backup API. Restore validates database integrity and required tables before atomically replacing the configured database; overwrite requires explicit `--force`. Added CLI commands and offline tests for round-trip consistency, overwrite protection, invalid snapshots, and same-path rejection. Operational restore still requires other writers to be stopped, and backup encryption/retention remain deployment responsibilities.

**Current action completed (3 Dec 2026):** tightened local SQLite handling: POSIX database files are owner-only (`0600`), connections enable `secure_delete` and a bounded busy timeout, and tests verify these settings. These measures reduce accidental local exposure but are not encryption or guaranteed physical erasure; backup protection and host-level controls remain open.

### C. Complete MemoryAgentBench

**Frozen primary scope**
- EventQA: 15 context groups / 1,500 questions.
- FactConsolidation: 8 context groups / 800 questions.
- Dataset revision: `00d1946269e29b41eed74511997afa8171b91e08`.
- Keep all questions from a context group together. Preserve upstream chunk order and do not expose future chunks during incremental replay.

**Required evaluation**
1. Freeze code revision, prompts, model ID, decoding settings, retriever settings, chunking, and dataset revision.
2. Implement a resumable reader, no-call budget preflight, and application retrieval arms. **Implemented:** `--resume` loads completed prediction identities and appends/flushed each new prediction; `--preflight-only` estimates remaining answer requests and input tokens without calling Gemini; `ltm_lexical_store` inserts prepared chunks verbatim and in order into SQLite; `ltm_extracted_memory` replays each chunk through the real `remember` extraction/versioning pipeline, then retrieves active extracted facts for current-state questions and can retrieve superseded versions when a question explicitly asks about prior state. The raw and extracted arms use isolated user-scoped stores. The extracted condition disables optional embedding requests, so preflight separately counts one extraction-generation request per replayed chunk plus the missing QA-generation requests. Extraction token estimates assume an empty active-memory list and may undercount later extraction prompts; the live replay path re-estimates each accumulated extraction prompt and enforces the same token ceiling before making its request. Resume skips extraction replay for contexts whose extracted-condition predictions are already complete. Deterministic tests cover correction lineage, current-versus-historical retrieval, multi-step history, user isolation, stale-fact exclusion from current-state prompts, request accounting, and completed-checkpoint behavior.
3. Record per-condition prediction coverage and estimated token/request budget before a full run.
4. Run the official SubEM metric and strict normalized exact match for each condition, separately by task/source and context-size group.
5. Report stale-answer, unsupported-answer, abstention, and update-correctness diagnostics for FactConsolidation.
6. Keep oracle/full-context and retrieved-context results separate; do not describe answer score as retrieval recall.
7. Complete blinded human evidence annotations before publishing evidence-retrieval metrics. Use at least two independent annotators on the pilot and adjudicate disagreements. Annotation files and benchmark text remain local.
8. Report uncertainty at context-group level and state the small number of independent groups.

**Cost boundary:** each QA condition requires one answer-generation request per QA pair. The `ltm_extracted_memory` condition additionally requires one extraction-generation request per chunk for each context that still has missing predictions. The preflight counts these calls separately and estimates input tokens, but extraction estimates are lower bounds because active memories accumulate across chunks. Do not start the full run without reviewing the actual preflight, model configuration, and budget. Begin with a small smoke run, verify coverage/scoring, then execute the frozen full run.

**Release gate:** complete paired predictions for every included QA key under every condition, valid official scoring, transparent exclusions, and no benchmark text in public artifacts.

- **Implemented (5 Dec 2026):** strengthened MemoryAgentBench reader provenance for local runs. The run manifest now resolves the source revision in priority order from an explicit `--code-revision`, GitHub Actions `GITHUB_SHA`, or local Git `HEAD`, and records a SHA-256 fingerprint of the exact reader script. If Git metadata is unavailable, it explicitly retains `not-recorded` rather than inventing a revision. Added deterministic tests for resolution precedence, missing Git metadata, and script fingerprinting. This is provenance-only; it does not invoke the benchmark model or alter predictions.

- **Implemented (5 Dec 2026):** made reader decoding settings explicit constants and included the actual temperature, output-token cap, and provider API path in the experiment manifest. The request now consumes the same constants that the manifest records, preventing documentation/config drift. Added a manifest regression assertion. No API calls were made.

- **Implemented (5 Dec 2026):** hardened MemoryAgentBench prediction checkpoint integrity. Resume validation now requires checkpoint rows to be an exact prefix of the deterministic prepared request order, in addition to rejecting duplicate, foreign, and malformed rows. The reader refuses to publish a completed manifest unless every expected QA-condition prediction is present, and records expected totals, per-condition expected counts, and an explicit complete flag. The scorer independently recomputes expected coverage from the prepared input and manifest scope, then rejects incomplete or inconsistent manifests before scoring. Added regression tests for reordered/holed checkpoints and complete-manifest coverage. This is deterministic integrity validation only; no benchmark or provider calls were made.

- **Implemented (5 Dec 2026):** linked MemoryAgentBench source exports to prepared inputs with text-free provenance manifests. Each export records the pinned dataset ID/revision, split, row count, exporter fingerprint, and JSONL SHA-256. Preparation now requires and verifies that export manifest, checks row count and split, and writes a prepared manifest binding the exact prepared JSONL to its source export manifest/data, dataset revision, split, chunk size, and preparation-script fingerprint. Reader execution fails closed when the prepared manifest is missing or its content hash differs; reader and scoring provenance carry and verify the manifest hash and dataset identity. Cross-run comparison also includes prepared-manifest fingerprint and split in its compatibility signature. Tests cover export metadata, source tampering, prepared-input tampering, and scoring/reader linkage. CI regression coverage is included in the current green Python matrix; benchmark and provider calls were not made.

- **Implemented (5 Dec 2026):** closed a cross-run comparability gap in MemoryAgentBench provenance. Score reports now retain the complete reader configuration, and comparison compatibility requires matching model ID, reader code revision and script SHA-256, reader/extraction prompt fingerprints, top-k, retrieval configuration, generation settings, and token-estimator declaration in addition to the existing dataset, prepared-input, scope, condition, and scorer checks. Added regression tests for reader implementation, model, and retrieval-setting mismatches. This prevents reports produced under materially different reader protocols from being presented as directly comparable. CI regression coverage is included in the current green Python matrix; no benchmark or provider calls were made.

- **Implemented (5 Dec 2026):** strengthened paired-score sidecar verification during cross-run inference. After validating the sidecar hash, schema, per-condition alignment, question IDs, and context clusters, the comparison now independently recomputes each condition/metric mean from the binary per-question sidecar and requires it to match the aggregate score report. This prevents a separately altered aggregate report from being silently combined with a valid sidecar. Added a regression test that mutates an aggregate mean and confirms comparison fails closed. No benchmark generation or provider calls were made. A further compatibility gate now requires the same SHA-256 fingerprint of the scorer implementation across compared reports, preventing comparisons across different scorer code revisions that happen to advertise identical metric labels. Added a mismatch regression test.

### D. Evaluate memory-aware content creation

**Existing capability:** blog, article, social, email, newsletter, report, script, and product-description formats; memory retrieval can be disabled; drafts can be revised and editorially reviewed.

**Required evaluation**
- Run the existing synthetic pilot with a fresh test database and record model/version, prompt/config, date, request count, token use, latency, and estimated cost.
- Obtain independent blind ratings for relevance, personalization, factual consistency, style consistency, completeness, readability, and unsupported-claim count.
- Keep the provenance manifest hidden from reviewers and publish only aggregate results.
- **Implemented:** the `memory_plus_review` condition now applies the advisory review to produce a revised draft and preserves the pre-review draft for local audit. Still obtain human ratings and validate that the review improves quality rather than merely changing text.
- **Implemented (4 Dec 2026):** `run_content_evaluation` now writes a separate `reviewer_packet/` containing only opaque-ID drafts, a ratings template, and neutral reviewer instructions. The condition/provenance manifest, condition-bearing summary, memory IDs, and intermediate drafts remain outside that packet. Added deterministic tests for packet contents and documentation in `docs/BLINDED_CONTENT_REVIEW.md`. This is operational blinding, not a guarantee against inference from draft wording; inspect content before external sharing. No human ratings have been collected.
- **Implemented (4 Dec 2026):** added `validate_content_ratings` and `ltm content rate` to validate opaque IDs against the operator manifest, require reviewer IDs, reject duplicate reviewer/draft pairs and non-integer/out-of-range scores, and preserve blank scores as missing. The redacted per-condition report contains descriptive means/counts only and excludes reviewer IDs and notes. Added regression tests and `docs/CONTENT_QUALITY_EVALUATION.md`. No ratings have been collected; no statistical-significance claims are supported by this descriptive report.
- **Implemented (4 Dec 2026):** extended rating analysis to average multiple reviewer scores within each draft, then compare conditions on complete matched cases using right-minus-left effects and deterministic 95% percentile bootstrap intervals resampled at the case level. Reports disclose matched-case and incomplete-pair counts and omit reviewer IDs, draft IDs, case IDs, and notes. Added CLI controls `--bootstrap-resamples` (default 10,000) and `--bootstrap-seed` (default 2026), regression tests for reviewer weighting, missing pairs, output redaction, and deterministic intervals. These are descriptive estimates, not significance tests; human ratings remain uncollected. The updated code and regression suite passed GitHub Actions run [47395324815](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47395324815): **302 tests passed, 0 failures, 56 optional PyTorch skips**.
- **Implemented (4 Dec 2026):** froze a condition-neutral seven-dimension reviewer rubric with explicit 1/3/5 anchors and intermediate 2/4 scores. Six positive dimensions use higher-is-better scoring; `unsupported_claims` is adverse (1 = none identifiable, 5 = pervasive). The rubric is included as `reviewer_packet/RUBRIC.md`, with regression coverage that verifies its presence and adverse-metric direction. This makes the rating scale explicit but does not replace reviewer calibration or adjudication. The implementation and tests passed GitHub Actions run [47397837348](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47397837348): **302 tests passed, 0 failures, 56 optional PyTorch skips**.
  GitHub Actions run [47394084069](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47394084069) passed **300 tests, 0 failures, 56 optional PyTorch skips**.
  GitHub Actions run [47393358443](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47393358443) passed 298 tests with 0 failures and 56 optional PyTorch skips.
- **Implemented (4 Dec 2026):** documented a two-reviewer independent calibration pilot, immutable original scores, separate adjudication records, rubric version freeze, and formal-rating freeze checklist in `docs/CONTENT_REVIEW_CALIBRATION.md`. This is a protocol only; calibration and adjudication have not been performed. Implemented per-dimension exact agreement plus unweighted and quadratic-weighted Cohen's kappa over overlapping reviewer pairs; undefined kappa is represented as null. Regression tests cover agreement, missing/undefined cases, and reviewer-ID redaction. Added optional `--adjudications` CSV validation with strict opaque-ID, dimension, score, date, and duplicate checks; aggregate output contains counts only and never changes original ratings. The runner also writes a blank operator-only adjudication template outside the reviewer packet. GitHub Actions run [47399971162](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47399971162) passed **306 tests, 0 failures, 56 optional PyTorch skips**. GitHub Actions run [47399797727](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47399797727) passed **306 tests, 0 failures, 56 optional PyTorch skips**. GitHub Actions run [47399560521](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47399560521) passed **304 tests, 0 failures, 56 optional PyTorch skips**. Corrected the generated report note so `unsupported_claims` is explicitly interpreted as adverse (higher = worse), consistent with the frozen rubric; added a regression assertion. The complete branch passed GitHub Actions run [47398389831](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47398389831): **302 tests passed, 0 failures, 56 optional PyTorch skips**.
- Expand the brief set before making broad claims. Eight synthetic briefs are only a workflow pilot.
- Add tests for private-memory leakage, irrelevant-memory interference, prompt injection, unsupported factual claims, and `--no-memory` behavior.

**Release gate:** no quality-improvement claim until ratings are complete, paired analysis is reviewed, and limitations/sample size are reported.

### E. Decide and validate the trained-model integration

The current content creator uses the configured Gemini API. The separate local Transformer is not yet a suitable replacement. Do not wire an unreliable prototype into the default user-facing path simply to claim integration.

**Required path**
1. Define target use: memory extraction, memory-grounded QA, content drafting, or a narrower component. These are different tasks and need separate metrics.
2. Establish a frozen hosted-model baseline on held-out tasks.
3. Improve the local model with an appropriate licensed corpus, tokenizer, instruction data, and memory-grounding training.
4. Evaluate exact match / token F1 / factual consistency on both familiar and unseen fact values, with no-memory, relevant-memory, and irrelevant-memory controls.
5. Demonstrate that relevant memory improves held-out performance without increasing unsupported answers or privacy leakage.
6. Add a model-provider interface so local and hosted models can be compared without changing memory-store semantics.
7. Keep Gemini as the safe fallback until the local model passes the agreed acceptance threshold.

**Release gate:** a reproducible held-out improvement and safety check, not merely a successful training run or retrieval hit.

### F. Security, privacy, and operational readiness

- Document exactly what is sent to hosted embedding and generation APIs for add, ask, content create, revise, and review.
- Verify API-key handling, log redaction, local database permissions, and user-scoped access.
- Test forget/delete semantics against both active records and raw conversation history; document what deletion does and does not erase.
- Add backup/restore guidance and database migration/rollback notes.
- State clearly that `--no-memory` prevents memory retrieval but does not make hosted generation local.
- Add a synthetic end-to-end demo with no real personal data.
- Record supported Python versions, optional dependencies, model IDs, and reproducible commands.

**Release gate:** a documented privacy/data-flow review and successful clean-environment installation/demo.

**Current action completed (4 Dec 2026):** audited benchmark artifact writers and
closed a permissions gap in the resumable reader's control files, prediction
checkpoints, and manifests, plus score reports, paired score sidecars, and
cross-run comparison reports. These writers now apply owner-only POSIX mode
`0600` to the temporary file before atomic publication. Added regression tests
for the reader, scorer, and comparison writers. Added
`docs/DATA_RETENTION_INVENTORY.md` to distinguish live SQLite rows, backups,
prepared benchmark data, predictions, manifests, extraction checkpoints,
sidecars, content drafts, logs, and hosted-provider copies. Audited the existing
read-only `scripts/inventory_local_artifacts.py` scanner, documented its
explicit-root usage and limitations, and expanded tests for artifact categories
and symlink-directory boundaries. The scanner reports local metadata only; it
does not inspect contents, delete artifacts, or discover provider/cloud copies.
GitHub Actions run [47251900032](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47251900032)
passed 298 tests with 0 failures and 56 optional PyTorch skips.

### G. Integrate and release

- Keep development on `research/long-term-memory-starter` until the gates above are met.
- Keep the open PR to `main` updated, but do not merge while CI is red or major evaluation is incomplete.
- Reconcile README claims with actual test/evaluation evidence.
- Publish a final report with architecture, reproducibility, benchmark results, negative results, limitations, privacy/data flow, setup, and future work.
- Tag a release only after a reviewed merge and a clean CI run on the release commit.

## 3. Execution order

The work should proceed as parallel workstreams where possible, but release gates remain ordered:

1. **Baseline repair and regression protection** — currently repaired; verify the green run remains the latest branch status.
2. **Memory lifecycle hardening** — close correctness and privacy gaps while benchmark preparation proceeds.
3. **MemoryAgentBench execution readiness** — resumable reader, cost/coverage preflight, frozen protocol, and human annotation workflow.
4. **Content evaluation** — run the synthetic workflow, collect ratings, and improve the experiment design.
5. **Trained-model decision and integration** — improve and evaluate the local model; keep it experimental until it passes.
6. **Security, packaging, documentation, and release** — final end-to-end verification and reviewed merge.

## 4. Definition of project completion

The project is complete only when all of the following are true:

- Core memory lifecycle and privacy guarantees have deterministic regression coverage.
- Standard and optional-model CI workflows are green and their skips are disclosed.
- MemoryAgentBench has a complete, reproducible, correctly scored frozen evaluation; human evidence metrics are only published after annotation/adjudication.
- Content creation has a completed human evaluation or is explicitly released as an unevaluated experimental feature.
- The local trained model is either validated against held-out memory-grounding tasks and integrated behind a provider interface, or clearly retained as a separate research prototype with no unsupported performance claim.
- A clean install, synthetic end-to-end demo, data-flow/privacy documentation, and final technical report are available.
- The research branch is merged to `main` only after review and green CI.

**No single benchmark score is the definition of success.** The final system must show reliable memory updates, retrieval, grounded generation, privacy boundaries, and reproducibility—and must clearly label any experimental component that has not met those standards.


- **Implemented (5 Dec 2026):** completed a MemoryAgentBench experiment-environment audit. Reader manifests now capture the full Python runtime string, implementation, exact tiktoken package version and resolved gpt-4o-mini encoding name; reader generation provenance includes the resolved Gemini model, API path, request timeout, temperature, and output-token limit. The reader passes the same temperature constant to the Gemini client that is written to the manifest. Preparation manifests now identify the sentence-boundary chunking algorithm, chunk size, NLTK/tiktoken versions, tokenizer alias/encoding, join behavior, oversize-sentence policy, and SHA-256 fingerprints of the actual Punkt and English punkt_tab resources. The reader requires this chunking provenance, the scorer verifies it against the prepared sidecar, and cross-run comparison treats runtime/tokenizer/chunking differences as protocol incompatibilities. Tests cover the explicit generation setting, prepared provenance, and compatibility checks. **Limitations:** NLTK may download tokenizer resources during preparation, so reproducibility depends on retaining the prepared manifest and using the recorded resource hashes; this does not vendor or automatically restore those resources. The recorded tiktoken estimate remains a GPT-4o-mini proxy, not Gemini's exact tokenizer or billed-token count. No benchmark, Gemini, or embedding calls were made.


- **Implemented (5 Dec 2026):** the pinned dataset export, preparation, structural audit, and aggregate-only artifact workflow completed successfully for Accurate_Retrieval (22 context rows / 2,000 questions; 15 primary EventQA context groups / 1,500 questions) and Conflict_Resolution (8 context rows / 800 FactConsolidation questions). Structural audits emitted no warnings. The initial lexical diagnostic exposed an invalid EventQA query protocol: full multiple-choice question text contains all candidate events. The evaluator now uses the aligned `previous_event` field as a candidate-blind query for EventQA and records the protocol per source; other source families use the full question. Literal answer-alias containment remains an exploratory lexical measure, not semantic evidence recall or answer accuracy, and pooled cross-task values are not interpretable. The workflow publishes six aggregate JSON reports (two structural audits, two lexical coverage summaries, and two no-call preflight reports; no raw dataset rows). The successful audit is [run 47460370073](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47460370073). **Remaining:** the updated candidate-blind diagnostic rerun passed in [run 47461436216](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47461436216). Complete the frozen answer-generation evaluation only after reviewing the full-scope preflight and receiving explicit provider budget approval; evidence-level metrics still require blinded annotations.

- **Implemented (5 Dec 2026):** added an aggregate-only CI artifact sanitizer and applied it to LongMemEval, LoCoMo, PRAGMA, and TinyLM evaluation workflows. Public artifacts no longer include per-question/per-case result arrays, question/dialogue text, failure examples, generated answers, or raw case JSONL; TinyLM model checkpoints and generated chat output are also excluded. Regression tests cover nested example/text removal while retaining aggregate metrics. The privacy threat model and retention inventory now describe this publication boundary. The sanitizer is defense in depth; future report schemas and artifact globs still require review.


### Independent retrieval benchmark evidence (5 Dec 2026)

- **LoCoMo:** retrieval-only evaluation covered 1,531 eligible questions across 10 conversation clusters; 455 questions were excluded for abstention/adversarial, missing, or invalid evidence. Baseline BM25 hit@10 was 0.5363. The broad stopword ablation reached 0.5781, with a paired mean change of +0.0418 and conversation-cluster bootstrap 95% CI [0.0268, 0.0556]. The selective stopword ablation changed hit@10 by +0.0026 (95% CI [-0.0050, 0.0091]), consistent with no clear effect. These results are task-specific, based on 10 independent conversation clusters, and do not establish answer accuracy. [Run 47463286833](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286833).
- **PRAGMA:** retrieval-only evaluation covered 400 questions across 100 users under the dataset's temporal visibility rule. BM25 achieved hit@1 0.735, hit@5 0.9625, hit@10 0.995, and MRR 0.8416. BM25+Jaccard RRF achieved hit@1 0.8075, hit@5 1.000, hit@10 1.000, and MRR 0.8882; paired user-cluster bootstrap showed recall@10 change +0.0905 (95% CI [0.0785, 0.1023]) and MRR change +0.0466 (95% CI [0.0244, 0.0692]). The broad stopword ablation reduced MRR and recall, while selective stopword changes were negligible. This supports a PRAGMA-specific RRF result, not a global retriever-default change. PRAGMA's dataset license restricts use to non-commercial research/evaluation. [Run 47463286686](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286686).
- Both workflows uploaded aggregate-only sanitized reports; no dialogue text, question-level arrays, or raw datasets were included. Neither workflow called a generation provider. LongMemEval's separate retrieval workflow is still being evaluated; it must be reviewed before adding any result to this table.

- **LongMemEval S retrieval (5 Dec 2026):** retrieval-only run covered 500 questions, of which 470 had gold evidence and 30 were abstention/no-evidence cases. Session-level BM25 achieved hit@1 0.8702, hit@5 0.9144, and MRR 0.9075; lexical Jaccard reached hit@1 0.1170, hit@5 0.3209, and MRR 0.2098. Separately, turn-level BM25 over 231,595 turns and 470 answerable questions achieved hit@10 0.8489, recall@10 0.7623, and MRR 0.6630. A broad stopword ablation reached hit@10 0.8723 and recall@10 0.7890, but this run does not provide paired uncertainty for that change; it remains exploratory and does not change the default. The turn-level labels are official `has_answer` evidence labels, not answer generation or semantic correctness. [Run 47463286648](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286648). The uploaded artifact was inspected and contains aggregate-only metrics, not questions, dialogue text, or per-question arrays.

- **Implemented (5 Dec 2026):** added a distributable, dependency-light wheel and the `ltm` console entry point. The package uses Python 3.11+ and no mandatory third-party runtime dependencies; MemoryAgentBench dependencies are available through the `memoryagentbench` extra. Standard CI now builds the wheel, installs it without optional dependencies, invokes the installed CLI from outside the repository, and then runs the unit suite. The optional-environment smoke workflow now installs the packaged extra. This closes the basic packaging/installability gap; a clean external-user install walkthrough and deployment-specific secret/configuration review remain release checks.

- **Implemented (5 Dec 2026):** extended the pinned dataset audit to run a no-call, full-scope preflight for all four MemoryAgentBench reader conditions across the 15 EventQA and 8 FactConsolidation context groups. It reports QA/extraction request counts and GPT-4o-mini proxy input-token estimates. The preflight is explicitly capped at one request so it cannot be mistaken for generation approval; no Gemini API key or provider call is involved. Extraction estimates remain lower bounds and no Gemini price estimate is provided. The full-scope no-call preflight passed in [run 47467013049](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47467013049), and uploaded six aggregate-only reports. Across the four QA conditions and extraction replay it estimates 10,309 requests, 995,809,655 GPT-4o-mini proxy input tokens, and a 1,319,552 output-token cap. The run is explicitly capped at one request, `within_request_budget=false`, and makes no Gemini calls. The extracted-memory QA token estimate uses a full-context fallback; extraction-input estimates assume empty active memory and are lower bounds. No Gemini price estimate is available. Full details: [MemoryAgentBench Preflight Results](MEMORYAGENTBENCH_PREFLIGHT_RESULTS.md).

- **Implemented (5 Dec 2026):** standard packaging and unit CI now runs on Python 3.11, 3.12, and 3.13. All three matrix jobs built/installed the wheel and passed 327 tests each (56 optional PyTorch skips). GitHub Actions used by workflows are pinned to verified Node 24 release commit SHAs; heavy TinyLM workflows remain manually dispatchable or code-path triggered to avoid rerunning CPU training merely because their workflow YAML changes. Dependabot weekly GitHub Actions and Python dependency updates are enabled.

- **TinyLM training-pilot smoke (5 Dec 2026):** a 100-step CPU byte-tokenized Transformer training pilot completed, held-out validation loss moved from 5.2491 at step 1 to 2.8449 at step 100, and the trained checkpoint passed the memory-backed inference smoke command. This is only a pipeline check, not evidence of reliable memory-grounded QA. The uploaded artifact was inspected and contains training metrics/provenance only; the checkpoint and generated chat text were not uploaded. [Run 47461007270](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47461007270).

- **TinyLM full offline experiment (5 Dec 2026):** byte, BPE, and causal-copy generators completed the familiar (16), unseen-fact (64), and paraphrase-alias (16) synthetic QA sets with **0 exact generated answers in every condition**, despite retrieval evidence hits of 16/16, 59/64, and 16/16. Teacher-forced gold-answer NLL often improved with memory, but that is not free-generation accuracy and irrelevant-memory NLL sometimes improved too. Extractive joint-span selection reached a three-seed mean 48.0% on 57 synthetic cases, 69.0% on 14 paraphrased-question cases, but only 28.3% on 40 independent paraphrase-fact cases and 3.3% on 20 LongMemEval oracle-evidence cases. This does not pass the memory-grounded QA gate; keep TinyLM experimental. All training/evaluation steps completed in [run 47461096990](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47461096990), but artifact sanitization failed on a top-level JSON array and upload was skipped. The sanitizer now redacts top-level arrays and per-case records; corrected full workflow [run 47463286623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286623) passed and uploaded an inspected aggregate-only artifact with no per-case or generated-text fields. Details: [TinyLM Experiment Results](docs/TINY_LM_EXPERIMENT_RESULTS.md).

- **TinyLM reproducibility caveat:** the first full run log records Python 3.11, CPU PyTorch 2.15.0+cpu, datasets 4.8.5, and NumPy 2.4.6, but the TinyLM workflow does not yet use a fully resolved lockfile. The observed environment is documented in [TinyLM Experiment Results](docs/TINY_LM_EXPERIMENT_RESULTS.md); pinning a reproducible CPU training environment remains a follow-up before publishing weights.

- **Implemented (5 Dec 2026):** the dedicated offline joint-span error-analysis workflow has now passed its first run, including signed-error analyzer tests, CLI checks, decoder tests, and fact-cluster-held-out development fixture validation. [Run 47463971458](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463971458). This verifies the analysis utilities only; it does not retrain the model or establish model quality.

- **Release governance:** no repository `LICENSE` file is currently provided. Select and add an appropriate project license only after owner approval; separately review each benchmark dataset's terms before redistribution or public artifacts. The PR remains open and unmerged; explicit approval is required before merging to `main`.

- **Full TinyLM run and artifact gate passed (5 Dec 2026):** corrected [run 47463286623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286623) completed all training, held-out QA, independent paraphrase, full-session LongMemEval retrieval, oracle-span evaluation, sanitization, and aggregate-only upload steps. The uploaded 43-file archive (32,812 bytes) was inspected locally: it contains aggregate metrics and protocol metadata, not raw question/answer text, per-case rows, checkpoints, or generated chats. New full-session BM25 diagnostic: 500 questions, question hit@1 0.862, hit@5 0.968, hit@10 0.982, MRR 0.906; the strict oracle-span subset retained only 20/500 examples and reached 3.3% mean exact span across three seeds. These findings do not change the TinyLM no-go decision.
- **Latest standard CI matrix (5 Dec 2026):** [run 47469468845](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47469468845) passed 327 tests on each of Python 3.11, 3.12, and 3.13 (56 optional PyTorch skips per version).

- **Preliminary dataset licence review (5 Dec 2026):** added [Third-party Dataset Notices](THIRD_PARTY_DATASET_NOTICES.md). Official dataset cards/repos declare MemoryAgentBench MIT (but embedded source-passage rights remain unresolved), LongMemEval MIT, LoCoMo CC BY-NC 4.0, and PRAGMA NVIDIA License/non-commercial research and evaluation. No raw datasets or per-case text are included in the repository or aggregate CI artifacts. The project still has no software `LICENSE`; owner selection is required before public release.

- **Latest optional dependency smoke (5 Dec 2026):** [run 47469356731](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47469356731) installed the MemoryAgentBench extra, passed `pip check` with “No broken requirements found,” verified NLTK Punkt/tiktoken resource provenance, and passed 327 tests (56 optional PyTorch skips). The optional smoke and dataset-audit workflows now also trigger when any imported LTM module changes, closing a prior CI path-filter gap.

- **Implemented (5 Dec 2026):** closed a local artifact-permission gap found during source review. Added `write_private_json` on top of the existing atomic owner-only text writer, then migrated sensitive content-rating, MemoryAgentBench, LongMemEval, LoCoMo, PRAGMA, and TinyLM evaluation report/case outputs to private atomic writes. Added a POSIX permission/atomicity regression test and an AST guard covering the sensitive evaluation scripts so direct `.write_text()` output cannot silently return. The helper uses mode `0600` on POSIX; this remains access control, not encryption. The first workflow run exposed missing repository-root import setup in standalone scripts; this was corrected before the latest standard matrix. Latest standard CI [run 47552802971](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802971) passed on Python 3.11, 3.12, and 3.13. Dataset-specific workflows are still being checked on the hardened branch.

- **Implemented (5 Dec 2026):** created the isolated `integration/research-audit-2026-12-05` branch from the current `main` commit and synced the hardened research tree into it as a snapshot, preserving both existing branches. The integration snapshot's standard wheel-build and unit-test matrix passed on Python 3.11, 3.12, and 3.13 in [run 47552960110](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552960110). The research branch's corresponding matrix passed in [run 47552946076](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552946076). This is isolated validation only: `main` is unchanged, PR #1 remains open, and no merge/rebase/force-push has been performed.

- **Status refresh (5 Dec 2026):** the research and isolated integration branches now point to the same source tree, and the latest standard CI matrices pass on Python 3.11–3.13. Current compare counts are 1,125 commits ahead / 6 behind for the research branch and 7 ahead / 0 behind for the isolated integration branch. The integration snapshot remains unmerged; PR #1 is still dirty because it targets `main` from the divergent research history. Do not infer that green unit CI closes the human-evaluation, provider-budget, dataset-rights, license, or final security-review gates.

- **Repeat TinyLM validation (5 Dec 2026):** full CPU training/evaluation [run 47552708754](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552708754) completed successfully. I downloaded and inspected its aggregate-only artifact (43 JSON files, 32,808 compressed bytes; SHA-256 `5df2fbaa5545fb6991cbef88abbb79491d24d0f9f3ebae443fabb3d8f10a61f0`): no checkpoints, raw question/answer text, dialogue, generated chats, or per-case rows. Full-session LongMemEval BM25 metrics repeated at question hit@1 0.862, hit@5 0.968, hit@10 0.982, MRR 0.906 on 500 questions; the strict 20-question oracle-span subset remained 3.3% mean exact span across three seeds. This is repeatability evidence only; TinyLM remains experimental and is not approved as the default generator.


- **Artifact sanitizer regression fix (5 Dec 2026):** inspection of the successful repeat TinyLM artifact [run 47552708754](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552708754) found that the sanitizer's private-key list removed the aggregate `memory` condition from QA summaries. This was over-redaction, not exposure. The sanitizer now renames a structured condition object to `relevant_memory` and retains only allowlisted numeric metrics; raw strings and arbitrary nested values are dropped. Added regression coverage with a private text field, an age-like numeric field, and nested content to ensure only the approved metrics survive. Latest PR-head standard CI [run 47554583912](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554583912) passed **330 tests on Python 3.11, 3.12, and 3.13**, with 56 optional PyTorch skips in this standard environment. The prior artifact remains safe but incomplete; rerun the artifact workflow with the corrected sanitizer before republishing. This does not authorize provider calls or change the TinyLM no-go decision.


## Latest review snapshot — 5 December 2026

- Integration review branch head before this note: `15da459b19004cb7b3e2b787addc8c84eb87f483`; comparison was 22 commits ahead and 0 behind `main`, with 165 changed files.
- [PR #3](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/pull/3) remains open as a draft and GitHub reports it mergeable. It has not been approved or merged.
- Latest PR-head standard CI: [run 47554722848](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554722848) passed 330 tests on each of Python 3.11, 3.12, and 3.13, with 56 optional PyTorch skips in the standard matrix.
- The dedicated CPU/PyTorch TinyLM workflow [run 47552708754](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552708754) passed its full model/training/evaluation pipeline and uploaded aggregate reports. Artifact review found the `memory` condition metrics had been over-redacted; the corrected sanitizer is now covered by the 330-test CI suite. The old artifact is safe but incomplete and should not be treated as a complete condition-comparison report.
- The latest MemoryAgentBench no-call preflight [run 47552802998](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998) completed successfully. It repeated the 10,309-request / 995,809,655 proxy-input-token estimate, retained the one-request cap, made no Gemini calls, and uploaded six aggregate-only reports. The downloaded 4,449-byte artifact was inspected; it contained no raw dialogue, question/answer text, per-question rows, or generated answers. Full details are in [MemoryAgentBench Preflight Results](MEMORYAGENTBENCH_PREFLIGHT_RESULTS.md).
- No Gemini or other paid provider benchmark calls were made or authorized. Human content ratings, evidence annotations, license selection, embedded-source rights review, external deployment walkthrough, and final privacy/security approval remain owner/reviewer gates.


- **Repeat benchmark and preflight validation (5 Dec 2026):** LoCoMo [run 47554701104](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701104) and PRAGMA [run 47554701121](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701121) completed successfully. The reruns confirm that BM25+Jaccard RRF is dataset-specific: PRAGMA session recall@10 improves by 9.05 percentage points (100-user bootstrap CI +7.85 to +10.23 pp), while LoCoMo turn hit@10 falls by 15.15 pp (10-conversation bootstrap CI -18.10 to -12.85 pp). Broad stopword removal improves LoCoMo hit@10 by 4.18 pp but reduces PRAGMA recall@10 by 1.51 pp. Keep BM25 as the default; do not promote one global hybrid/stopword configuration.
- **MemoryAgentBench no-call preflight completed (5 Dec 2026):** [run 47552802998](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998) passed and uploaded six aggregate-only reports. The estimates repeated at 10,309 requests, 995,809,655 GPT-4o-mini proxy input tokens, and 1,319,552 output-token cap. It remained preflight-only with a one-request guard, no price estimate, and no provider calls. [MemoryAgentBench preflight results](MEMORYAGENTBENCH_PREFLIGHT_RESULTS.md).
- **Optional benchmark environment smoke (5 Dec 2026):** [run 47554708319](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554708319) installed the MemoryAgentBench extra, passed dependency consistency and tokenizer-resource provenance checks, and passed the complete unit suite. This does not substitute for the full answer-generation benchmark or human evidence annotation.



## Status refresh after repeat preflight — 5 December 2026

At the start of this refresh, the curated integration branch was at `10758596a8364bbd0f1b5ac62f20c6a5005cb3e7`, 23 commits ahead and 0 behind `main`, with 165 changed files. PR #3 remains a draft review; it has not been merged.

The integration and research branches had identical Git trees at this checkpoint (tree SHA `a32c1484e16fe5dd2c50b92182f5d35d6485550c`). The latest PR-head standard CI [run 47554837592](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554837592) passed 330 tests on Python 3.11, 3.12, and 3.13, with 56 optional PyTorch skips per standard job.

The repeat MemoryAgentBench no-call preflight [run 47552802998](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998) completed successfully and its aggregate-only artifact was inspected. The dedicated TinyLM rerun [run 47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086) and LongMemEval retrieval rerun [run 47554701116](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701116) were still running at this checkpoint; do not treat them as completed. LoCoMo and PRAGMA reruns on the same research snapshot completed successfully.

Provider-backed MemoryAgentBench generation, human ratings, evidence annotations, software-license selection, third-party source-rights review, and final deployment/security sign-off remain explicit owner/reviewer gates.


- **Current curated review checkpoint (5 Dec 2026):** PR #3 head `a17bc0e9d2e40bc79a37961995773f709c155315` compares 29 commits ahead / 0 behind `main`, with 165 changed files. It remains a draft and unmerged. Exact-head standard CI passed twice (runs [47555140712](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47555140712) and [47555145002](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47555145002)): 330 tests per Python 3.11–3.13, 56 optional PyTorch skips. The repeated MemoryAgentBench no-call preflight and optional environment smoke passed; LoCoMo, PRAGMA, and LongMemEval retrieval reruns passed. The corrected full CPU TinyLM rerun [47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086) was still in progress; wait for its artifact before finalizing the updated sanitized report. External human review, license/rights decisions, final security sign-off, and owner approval are still required.



## Corrected TinyLM artifact verified — 5 December 2026

The corrected full CPU/PyTorch rerun [47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086) completed successfully. It ran 329 tests with 0 failures and no optional PyTorch skips, completed all training/evaluation steps, sanitized the reports, and uploaded a 43-file aggregate-only artifact (33,210 bytes compressed; SHA-256 `416738c205149ccf97cc0790743b7fa6f4ef196e7617fbc06b3f4c6d1c21a34e`). I downloaded and inspected the artifact: all `relevant_memory` condition summaries are now retained with the numeric allowlist, while raw text, per-case data, checkpoints, and generated chats remain absent. The artifact correction is verified; the model-quality conclusion remains unchanged (0 exact generated-answer matches in tested memory-QA conditions and only 3.33% exact span accuracy on the strict LongMemEval oracle subset).

This resolves the artifact-publishing defect. It does not resolve the remaining project gates: provider-backed MemoryAgentBench answer generation still requires explicit budget approval; human content/evidence review, software-license choice, third-party rights review, and final external security sign-off still require owner/reviewer action.


## Latest engineering checkpoint — 5 December 2026

The corrected TinyLM artifact gate is closed: [workflow 47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086) passed the full CPU/PyTorch workflow, and its 43-file aggregate-only ZIP was downloaded and inspected (SHA-256 `416738c205149ccf97cc0790743b7fa6f4ef196e7617fbc06b3f4c6d1c21a34e`). Relevant-memory numeric condition summaries are retained; raw question/answer text, dialogue, per-case rows, checkpoints, and generated chats are absent. The model remains a no-go for default generation because exact generated-answer matches remained zero in tested QA conditions and strict LongMemEval oracle span accuracy was only 3.33%.

A further defense-in-depth change now redacts direct `relevant_memory`, `relevant_memories`, `irrelevant_memory`, and `irrelevant_memories` input aliases. Regression tests were added on both research and integration branches. Both current integration-head standard CI runs passed on Python 3.11–3.13: [47556235561](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556235561) and [47556234260](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556234260).

Current curated integration status: PR #3 is 37 commits ahead / 0 behind `main`, has 165 changed files, remains draft and unmerged, and the research/integration trees match. The base `main` head remains `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`.

Remaining completion gates are not engineering tasks that can be truthfully self-certified: human content ratings; independent evidence annotation and adjudication; explicit budget authorization before any provider-backed MemoryAgentBench generation; owner/legal choice of project license and review of third-party source-passage rights; external installation/deployment walkthrough; final privacy/security sign-off; and owner approval before PR merge. TinyLM remains experimental.


## SQLite connection lifecycle hardening — 5 December 2026

Python 3.13 CI logs exposed that sqlite3's built-in connection context manager commits/rolls back but does not close the connection. The store now uses a closing connection subclass for normal operations and backup/restore paths. Added regression tests for closure after successful and exceptional context exits. The full standard matrix passed 332 tests on Python 3.11, 3.12, and 3.13 (56 optional PyTorch skips): research [run 47556632971](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556632971), integration [runs 47556673350](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556673350) and [47556669052](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556669052). Python 3.13 logs no longer contain the unclosed-database warnings. The MemoryAgentBench optional-environment smoke also passed after the change [run 47556633001](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556633001).


## Retrieval artifact sanitizer correction — 5 December 2026

A second artifact audit found that LongMemEval run [47556220165](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556220165) uploaded a `first_relevant_rank_by_question` map (470 hashed question IDs with individual ranks). No raw question text was present, but per-question rows violate the aggregate-only publication rule. The sanitizer now drops every key ending in `_by_question`; regression coverage ensures grouped aggregate metrics remain.

The corrected LongMemEval rerun [47557251780](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251780) passed. Its 8,366-byte artifact was downloaded and inspected: no per-question map or question IDs remain, and aggregate metrics match the prior run. SHA-256: `0641a4e12b69391decec7394e9bfc7f1272d1ce4fd9e31b876ba4ddf57b878a0`. Post-hardening LoCoMo [47557251712](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251712) and PRAGMA [47557251717](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251717) reruns passed and their artifacts were inspected as aggregate-only. The older artifact 15947609644 remains available until 4 January 2027 unless manually deleted by the repository owner; it contains hashed IDs and ranks, not raw question text.


## Full TinyLM rerun and artifact verification — 5 December 2026

The sanitizer-hardened full CPU/PyTorch workflow [run 47557251696](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251696) passed all 40 steps. Artifact 15948956160 was downloaded and inspected: 43 JSON files, no model checkpoints or weights, no logs, and no raw question/answer/memory/conversation text or per-question rank records. The strict numeric relevant-memory metric allowlist retained aggregate metrics. ZIP SHA-256: `c356d0307a98b75a9ad4d4f080233277b2c7b0534451f097c3efd5804806b026`.

The new evaluation confirms that retrieval can expose the gold answer (16/16 synthetic QA examples and 59/64 unseen-fact examples), and teacher-forced answer-token likelihood improves with relevant memory, but exact free-generation accuracy remains zero in all tested QA conditions. LongMemEval S full-session BM25 retrieval is strong (MRR 0.90635, question hit@10 0.982), but is a retrieval-only result. Oracle-evidence span selection averages 0.0333 exact-span accuracy across three seeds (20 examples, max 0.10). These findings do not pass the TinyLM answer-generation quality gate; keep it experimental and do not make it the default generator.


## Engineering and governance refresh — 6 December 2026

The following updates supersede earlier branch-head and test-count snapshots where they differ:

- **Retrieval API validation:** `MemoryStore.search()` and `search_turns()` reject boolean, non-integer, zero, and negative limits with a consistent `ValueError`. Regression tests cover both methods. Exact code-head CI [run 47595119121](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47595119121) passed 334 tests on each of Python 3.11, 3.12, and 3.13; 56 optional PyTorch tests were skipped in each standard job.
- **GitHub Actions permissions:** all nine workflows were reviewed. Four workflows that lacked explicit token permissions now declare `contents: read`; the other five already had that setting. The exact permission-change matrix [run 47594969497](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47594969497) passed 332 tests on each supported Python version.
- **Current integration review state:** curated PR #3 remains open, draft, unmerged, and without submitted reviews. The integration branch is 63 commits ahead / 0 behind `main`, with 165 changed files. The latest integration audit is in `docs/BRANCH_INTEGRATION_AUDIT_2026-12-05.md`.
- **Base-branch protection:** the GitHub branches listing reports `main` as not protected. The integration could not read the branch-protection endpoint (HTTP 403), so repository ruleset coverage is unverified. The owner must verify required checks and review protections in repository settings before merge.
- **Historical PR:** PR #1 remains open, non-draft, and not mergeable because it carries the long-diverged 1,100+ commit research history. Do not merge it in place of the curated integration.
- **No release approval implied:** human content ratings, independent evidence annotation/adjudication, explicit budget authorization before any provider-backed MemoryAgentBench generation, project software-license selection, embedded third-party source-rights review, deployment-specific security review, and owner approval before merge remain open. No paid provider calls were made and `main` remains unchanged.

## Memory API preflight validation — 6 December 2026

The public `retrieve()` and `answer()` APIs now reject invalid result limits before embedding or answer-generation provider calls. Tests cover zero, negative, boolean, float, and string limits and verify no provider calls occur for invalid input. Exact-head standard CI [run 47595465034](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47595465034) passed wheel build/install and 336 tests on each of Python 3.11, 3.12, and 3.13 (56 optional PyTorch tests skipped per job; zero failures). This is a local API correctness/cost guard, not evidence of benchmark quality or production readiness.


## Integration and research audit refresh — 6 December 2026

This section supersedes earlier integration-head and test-count snapshots above.

- **Current curated integration head:** `940840a01256187a667f5a03acb91d6085a84312` on `integration/research-audit-2026-12-05`. PR #3 remains open and draft, compares 72 commits ahead / 0 behind its `main` base, and contains 165 changed files. GitHub currently reports the PR as mergeable/clean. It has no submitted reviews, review threads, or PR comments. No merge has been performed; `main` remains unchanged.
- **MemoryAgentBench summary rendering:** corrected the audit workflow's GitHub step-summary writer to emit actual newline characters rather than literal backslash-n sequences. The fix is committed in `48f74382334341d3836185a94f36e708bd95f951`. Standard CI passed on the resulting tree. The dedicated MemoryAgentBench audit workflow has not yet been rerun against this correction.
- **Content-review CSV compatibility:** changed both ratings and adjudications CSV readers to accept UTF-8 BOM files, and added a regression test. The final fixture correction is in the current head. Exact-head standard CI [run 47596851441](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47596851441) passed **337 tests on each of Python 3.11, 3.12, and 3.13**, with 56 optional PyTorch skips per job and zero failures. A second run [47596856246](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47596856246) also completed successfully.
- **Research-method review:** the MemoryAgentBench scorer enforces prepared-question coverage, paired conditions, context-group bootstrap units, and aggregate-only paired score artifacts. The evidence evaluator validates pinned dataset revision, QA identity, span offsets, and complete multi-hop evidence sets. These are implementation/protocol checks; no human evidence annotations or full provider-backed answer evaluation have been completed.
- **Content-quality review:** the current CLI validator supports matched case-level comparisons, bootstrap intervals, reviewer agreement diagnostics including unweighted and quadratic-weighted Cohen's kappa, and separately recorded adjudications. The older standalone `scripts/analyze_content_eval.py` remains a simpler descriptive pilot analyzer; documentation should distinguish the legacy pilot script from the current CLI workflow to avoid implying that they calculate the same statistics. The older content-evaluation pages also incorrectly described `memory_plus_review` as review-only and understated the default pilot's generation calls; those pages now document the actual review-plus-revision treatment and the 40-call eight-brief default (16 calls with `--no-review`), excluding embeddings.
- **Release/governance gates remain open:** human content ratings; independent evidence annotation and adjudication; explicit provider budget approval before any full MemoryAgentBench generation; software-license selection; embedded third-party source-passage rights review; external installation/deployment walkthrough; final deployment-specific security review; owner review and approval before merge. No paid provider calls were made.

**Current decision:** engineering and CI are in good shape for a reviewed research integration, but the project is not research-complete, release-approved, or production-certified. Green unit tests do not close the human, legal, provider-budget, or deployment-review gates.


## Follow-up integration verification — 6 December 2026

This is the newest status snapshot and supersedes the head SHA, ahead/behind count, and workflow status recorded in earlier sections.

- **Integration head:** `4452f75f0520d478a530acf4178f48b1192a1a85`. PR #3 remains open and draft. It is 74 commits ahead and 0 behind `main` at the time of this check; GitHub reports it mergeable. No merge, main-branch write, or review approval has occurred.
- **Standard CI:** exact-head run [47597040426](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597040426) passed on the current integration commit. The immediately preceding full three-version test run recorded 337 tests passing per Python 3.11, 3.12, and 3.13 job, with 56 optional PyTorch tests skipped per job.
- **MemoryAgentBench no-call audit:** run [47597035643](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597035643) completed dataset export, primary-source preparation, lexical coverage diagnostics, and structural audits. Its no-call token/request preflight was still running at this status check; downstream validation, aggregate summary, and artifact upload had not yet run. Do not describe this as a completed benchmark or provider-backed evaluation.
- **Workflow boundary:** the audit workflow has `contents: read` permission, intentionally caps preflight requests at one, does not call Gemini in preflight-only mode, and is configured to upload aggregate JSON reports only. The workflow step label "Check out research branch" is misleading on integration-branch runs; GitHub checks out the triggering ref by default. Rename the step to "Check out repository branch" in a follow-up workflow-only correction after the active run completes.
- **Repository hygiene:** checked 56 Markdown documents and found no broken relative Markdown links. No `LICENSE` or `COPYING` file is present, so reuse/distribution rights remain undefined until the owner selects and adds a license. Optional benchmark dependencies use bounded version ranges rather than a fully locked dependency set; artifacts record runtime/tokenizer fingerprints, but repeatability still depends on resolving the exact environment.
- **Scoring interpretation:** the evidence scorer's complete evidence-set hit/MRR measures whether all required chunks for at least one sufficient evidence set appear in the top-K ranking; it is not answer accuracy. The lexical alias coverage script is only a literal normalized-string diagnostic and must not be presented as semantic evidence recall.

**Current decision:** current integration code has passing standard CI and the benchmark's no-call audit is progressing, but the research remains unvalidated by independent human annotation, the generation evaluation is not complete, and release/legal/security approval is outstanding.

## Live workflow follow-up — 6 December 2026, 02:18 UTC

- The current PR #3 head is `6f1e4e348ac98642454773bcfde330ad5ce1cec6`; the MemoryAgentBench no-call audit run [47597035643](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597035643) was triggered on the immediately preceding integration commit `4452f75f0520d478a530acf4178f48b1192a1a85`. The PR head advanced after that workflow started, so this run is evidence for its recorded run SHA, not a fresh audit of the newer docs-only head.
- At the latest step inspection (02:18 UTC), export, preparation, lexical coverage, and structural audit steps were successful. The no-call full-scope request/token preflight remained in progress; report validation, summary publication, and aggregate-artifact upload were pending. GitHub's job-log endpoint did not yet provide a downloadable log, so the reason for the long-running preflight is not established. Do not infer a failure or completion from the delay.
- The preflight command builds the request plan across the configured contexts and conditions and estimates prompt tokens in bounded batches. It is still strictly `--preflight-only`, with `--max-total-requests 1`; no provider-backed answer generation is authorized or performed by this step.
- The workflow's checkout step label remains inaccurate for integration-triggered runs. Defer changing the workflow file until this active run finishes, to avoid cancelling/restarting the audit through the workflow's concurrency group.
- Standard CI exact-head run [47597040426](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597040426) passed. The preceding full matrix verified 337 tests per Python 3.11, 3.12, and 3.13 job, with 56 optional PyTorch skips per job and no failures.

**Decision remains unchanged:** engineering CI is green; the dedicated no-call benchmark audit is not yet complete; human annotation/ratings, provider-budget approval, licensing and dataset-rights review, deployment/security sign-off, and owner approval remain release gates.

## PR and governance refresh — 6 December 2026

- PR #3 description was rewritten to remove stale branch SHAs, commit counts, test totals, and outdated benchmark status. It now records head `9f0ff5ae14936a41eaeb4c3b1be752ff24a278b0`, base `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`, 80 commits ahead / 0 behind, and 165 changed files. PR remains draft and unmerged.
- Rechecked PR reviews, inline review threads, and conversation comments: all are empty. No independent review or approval has been recorded.
- Rechecked branch metadata and repository rulesets: all listed branches (`main`, research, integration, and assessment) report `protected=false`; the rulesets endpoint returns an empty list. Required review/check protection is therefore not configured through repository rulesets in this inspection. Enable appropriate protections before merge.
- The last completed standard matrix is run [47597040426](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597040426), on parent commit `4452f75f0520d478a530acf4178f48b1192a1a85`; the current head's intervening commits are documentation-only. All three Python-version jobs succeeded. The full test logs recorded 337 passing tests and 56 optional PyTorch skips per job.
- The MemoryAgentBench no-call audit [47597035643](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597035643) remains active at this check: preflight is in progress, and downstream report validation/summary/artifact steps are pending. The run is on parent commit `4452f75f0520d478a530acf4178f48b1192a1a85`, not the current docs-only head. GitHub has not provided the active job log; cause of delay remains unknown.

**Governance decision:** no merge until owner review, independent research validation, licensing/dataset-rights review, deployment/security sign-off, and branch protection are complete.


## MemoryAgentBench no-call preflight results — 6 December 2026

The previously running no-call audit [workflow run 47597035643](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597035643) completed successfully on integration commit `4452f75f0520d478a530acf4178f48b1192a1a85`. All 12 substantive steps succeeded, including full-scope preflight, report validation, aggregate summary, and aggregate-only artifact upload. Artifact `memoryagentbench-aggregate-audits` (4,449 bytes; SHA-256 `34c062f4288b5ba91eb0baa845554d75af767060fbf42d7fcc1ebdfda20ccf27`) was downloaded and inspected. It contains six aggregate JSON reports only; no raw QA text or prediction outputs were included. Artifact expires 20 December 2026.

**Preflight budget finding:** the frozen primary scope contains 2,300 QA pairs across 23 context groups: 1,500 Accurate_Retrieval (15 groups) and 800 Conflict_Resolution (8 groups). The preflight estimates 10,309 remaining generation requests in total (6,919 Accurate_Retrieval plus 3,390 Conflict_Resolution), comprising 9,200 QA requests and 1,109 extraction requests. Estimated input is 995,809,655 GPT-4o-mini-tokenizer tokens (808,814,879 Accurate_Retrieval + 186,994,776 Conflict_Resolution); the output cap is 1,319,552 tokens (885,632 + 433,920). This estimate uses tiktoken's GPT-4o-mini tokenizer, not Gemini's exact tokenizer; no price estimate is provided. Extracted-memory prompt estimates assume an empty active-memory list and may undercount as memory accumulates. The preflight is explicitly `preflight_only=true`, `max_total_requests=1`, and `within_request_budget=false`. This is a strong stop signal: do not run full generation until the actual provider/model, tokenization, budget and cap are explicitly approved.

**Lexical coverage diagnostic (not semantic recall or answer accuracy):** Accurate_Retrieval EventQA alias containment is extremely low: pooled BM25 top-1 2/1,500 (0.13%), top-5 3/1,500 (0.20%), top-10 5/1,500 (0.33%), and full-context 8/1,500 (0.53%). The three EventQA query protocols use previous-event-only, candidate-blind queries. Conflict_Resolution FactConsolidation alias containment is much higher: BM25 top-1 485/800 (60.63%), top-5 685/800 (85.63%), top-10 744/800 (93.0%), full-context 800/800 (100%). Per-source/context-size results remain heterogeneous; pooled values must not be interpreted as a cross-task retrieval score. The sharp task difference should guide diagnostic review, not be generalized as overall MemoryAgentBench performance.

**Structural audit:** Accurate_Retrieval export contains 2,000 QA IDs, 1,500 primary-source questions, 500 excluded-source questions, and 6,484 source turns; Conflict_Resolution contains 800 QA IDs and 800 primary-source questions. Both structural reports have empty warnings arrays. No provider answer-generation calls were made, and no official answer score was produced.

**Follow-up:** the checkout step is mislabeled "Check out research branch" although the workflow correctly checks out the triggering integration ref. Correct the label in a later workflow-only commit. The standard CI and PR status must be rechecked against the current head separately. Human evidence annotation, human content ratings, legal/license and dataset-rights review, provider budget authorization, deployment/security sign-off, branch protection, and owner PR approval remain open.


## Post-preflight workflow correction and current head — 6 December 2026

After run [47597035643](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47597035643) completed and its aggregate artifact was inspected, corrected the misleading checkout step name from "Check out research branch" to "Check out repository branch" in `.github/workflows/memoryagentbench-audit.yml`. This is label-only; checkout behavior was already correct. The correction is commit `df436a0ca4941ed63d4cfbeceea0c562c50ffd5c` on the integration branch.

The updated workflow correctly triggered a fresh push test run [47598508315](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598508315) and fresh MemoryAgentBench no-call audit [47598508318](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598508318). Both were in progress at the time of this checkpoint; inspect their final outcomes before treating the new head as fully validated. The prior no-call audit results above remain valid for their recorded commit and workflow version.

PR #3 is open, draft, and unmerged. Its current head is `df436a0ca4941ed63d4cfbeceea0c562c50ffd5c`, base is `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`, and GitHub's compare endpoint reports 84 commits ahead / 0 behind and 165 changed files. GitHub reports it mergeable but its mergeable state is unstable while checks are running. No merge or main-branch write has occurred.


## Exact workflow-correction commit CI result — 6 December 2026

The standard CI triggered by checkout-label correction commit `df436a0ca4941ed63d4cfbeceea0c562c50ffd5c` completed successfully: [run 47598508315](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598508315). Wheel build/install and unit tests passed on Python 3.11, 3.12, and 3.13; each version ran 337 tests with 56 optional PyTorch skips and zero failures. The run logs were inspected for all three jobs.

The matching fresh no-call MemoryAgentBench workflow [run 47598508318](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598508318) has successfully checked out the triggering integration ref under the corrected label, installed dependencies, and exported the pinned splits. At the latest inspection it was preparing primary-source chunks; later audit/preflight/validation/artifact steps were still pending. It remains preflight-only and makes no provider answer-generation calls. Await its final result and inspect its aggregate artifact before closing this follow-up.


## Latest integration-head CI confirmation — 6 December 2026

The current integration head `2af605fab117e3e9551fe99c1bd645e4329c9701` passed standard CI in [run 47598600783](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598600783). Wheel build/install and all 337 tests passed on Python 3.11, 3.12, and 3.13; each job reported 56 optional PyTorch skips and zero failures. Logs were inspected for all three jobs. This exact-head result supersedes earlier references to the previous completed matrix for standard CI status.

The dedicated fresh MemoryAgentBench no-call audit [47598508318](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598508318) remains in progress on code-equivalent commit `df436a0ca4941ed63d4cfbeceea0c562c50ffd5c`; export, preparation, lexical diagnostics, and structural audit succeeded, while the full-scope no-call preflight was still running at the latest check. No provider answer generation is involved.


## Evidence-annotation validator hardening — 6 December 2026

Hardened `scripts/evaluate_memoryagentbench_evidence.py` so malformed JSON shapes fail with actionable `ValueError` messages rather than incidental `AttributeError`/`TypeError`: prepared contexts and QA pairs, annotations, evidence sets, spans, and rankings must be JSON objects/lists of the expected shape; identity fields are type-checked (non-empty split/source/QA ID and non-negative integer context index); annotation status and non-answerable reason codes are validated before set membership/use. Added regression coverage for malformed annotation/evidence-set/span/ranking records, invalid identity types, and unhashable statuses.

Current head `1c7fe6366a4f6006b4d7d984778b6984ccb498c6` passed both push CI [47599270008](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47599270008) and PR CI [47599273734](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47599273734). All three Python versions passed **343 tests** each with 56 optional PyTorch skips and zero failures; logs were inspected for each push-matrix job. This is a validator robustness improvement, not a substitute for completing human annotations.

The repeat no-call benchmark audit [47598508318](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598508318), running on checkout-label-correction commit `df436a0ca4941ed63d4cfbeceea0c562c50ffd5c`, remains stuck at the full-scope token/request preflight step in the latest API inspection. Earlier export, preparation, lexical coverage, and structural audit steps succeeded; GitHub's active job-log endpoint has returned BlobNotFound, and no aggregate artifact exists yet. Workflow timeout is 30 minutes. Do not infer a result or launch a concurrent rerun while its concurrency group remains active. The previously completed no-call run remains the verified preflight source of record.

PR #3 current head is `1c7fe6366a4f6006b4d7d984778b6984ccb498c6`, 91 commits ahead / 0 behind its unchanged `main` base, 165 changed files. It remains draft and unmerged. No reviewer approvals, branch protections, or repository rulesets have been added.


## Repeat MemoryAgentBench no-call audit completed — 6 December 2026

The repeat audit [workflow run 47598508318](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47598508318), triggered by checkout-label correction commit `df436a0ca4941ed63d4cfbeceea0c562c50ffd5c`, completed successfully. All 12 substantive workflow steps passed, including full-scope no-call preflight, report validation, aggregate-only summary, and artifact upload. Artifact `memoryagentbench-aggregate-audits` (4,449 bytes; SHA-256 `d1561c58017e74d0a81e6d835bed7057402e80cb62442518550db8ef85dc0dd2`) was downloaded and inspected; it contains six aggregate JSON reports only and no raw QA text or prediction outputs. It expires 20 December 2026.

**Confirmed request/token preflight:** Accurate_Retrieval estimates 6,919 remaining requests (6,000 QA + 919 extraction) and 808,814,879 proxy input tokens. Conflict_Resolution estimates 3,390 requests (3,200 QA + 190 extraction) and 186,994,776 proxy input tokens. Combined: 10,309 requests (9,200 QA + 1,109 extraction), 995,809,655 proxy input tokens, and an output-token cap of 1,319,552. Both split reports have `max_total_requests=1`, `preflight_only=true`, and `within_request_budget=false`. Token counts use the GPT-4o-mini tiktoken tokenizer as a proxy, not Gemini's exact tokenizer; price estimate is null pending confirmation of provider/model/pricing. Extracted-memory QA estimates use a full-context fallback; extraction estimates assume an empty active-memory list and may undercount as memory accumulates. This remains a hard stop before provider-backed generation; no provider calls or benchmark predictions were made.

**Task-specific lexical diagnostic (not semantic recall or answer accuracy):** Accurate_Retrieval alias containment is BM25 top-1 2/1,500 (0.13%), top-5 3/1,500 (0.20%), top-10 5/1,500 (0.33%), full-context 8/1,500 (0.53%). Conflict_Resolution is BM25 top-1 485/800 (60.63%), top-5 685/800 (85.63%), top-10 744/800 (93.0%), full-context 800/800 (100%). Query protocols differ (previous-event-only/candidate-blind EventQA versus full-question FactConsolidation); do not pool these values or treat them as answer accuracy. The sharp gap is a diagnostic for task/query mismatch and requires human evidence review.

**Structural audit:** Accurate_Retrieval contains 2,000 QA IDs, 1,500 primary-source questions and 500 excluded-source questions; Conflict_Resolution contains 800 QA IDs and 800 primary-source questions. Both audit reports have empty warnings arrays. The repeat audit validates the workflow and estimate pipeline, not benchmark answer quality. Human evidence annotation/adjudication, human content ratings, provider budget/model approval, license and dataset-rights review, deployment/security sign-off, branch protection, and owner PR approval remain open.


- **Implemented (6 Dec 2026):** hardened the human evidence annotation evaluator against malformed prepared-input identities and incomplete ranking coverage. Prepared QA IDs must be non-empty strings rather than being silently coerced; prepared split/source/context index fields are validated before forming lookup keys; malformed temporal-role values fail with explicit validation errors; blank evidence-set IDs are rejected. Evidence scoring now requires at least one ranking condition when answerable annotations exist and rejects rankings for questions without answerable annotations. Added six regression tests covering these cases. Latest exact-head push workflow [47600544206](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600544206) and PR workflow [47600547919](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600547919) both passed all Python 3.11, 3.12, and 3.13 jobs. This validates evaluator input integrity only; it does not substitute for human annotation or adjudication.

## Evidence scorer identity-integrity follow-up — 6 December 2026

Reviewed the evidence annotation validator against the current integration head and added two fail-closed checks in `scripts/evaluate_memoryagentbench_evidence.py`: (1) reject duplicate prepared context identities `(split, source, context_index)`, even when the duplicate rows contain different QA IDs, and (2) reject whitespace-only ranking condition names. These prevent duplicated context groups from silently entering the prepared index and malformed condition labels from creating apparently valid score groups. Added regression tests in `tests/test_memoryagentbench_evidence.py`.

The change is on integration head `3ca16f287616c4b3e140c60bda7d30f94beff654`. Exact-head push CI [47600650728](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600650728) and PR CI [47600652693](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600652693) were running at the time this note was written; do not treat them as passed until all Python-version jobs finish successfully. This remains deterministic input-validation work; no dataset text was published and no provider calls were made.

The repeat MemoryAgentBench preflight is complete and remains a hard budget stop: 10,309 estimated requests and 995,809,655 proxy input tokens, with `within_request_budget=false`. The human annotation/adjudication, provider approval, content ratings, legal/license review, deployment/security sign-off, owner PR review, and governance configuration gates remain open.


The evidence scorer also now rejects duplicate top-K cutoffs and invalid cutoff container types, preventing repeated aggregation into the same output bucket. Additional regression tests cover duplicate cutoffs, invalid cutoff containers, duplicate prepared context identities, and blank ranking condition names. Exact-head CI for integration commit `20035752e8bde552884bd99b164fb84719a6754f` passed both [push run 47600675592](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600675592) and [PR run 47600678437](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600678437): **353 tests, 0 failures, 56 optional PyTorch skips** on each of Python 3.11, 3.12, and 3.13. These are deterministic validator/scorer checks, not human evidence annotation results.


- **Implemented (6 Dec 2026):** added a local-only two-annotator agreement analyzer for MemoryAgentBench evidence labels. It validates each annotator's file against the prepared QA identities, requires distinct annotator IDs, one shared guideline version, and exact QA-key coverage, then emits aggregate-only answerability agreement/Cohen's kappa, full status agreement, exact span-set agreement, exact evidence-set-structure agreement, character-interval IoU, and counts requiring adjudication. Unresolved `needs_adjudication` pairs are excluded from resolved answerability/status agreement; the tool does not adjudicate or rewrite original labels. Added seven regression tests for perfect agreement, boundary overlap, coverage mismatch, reviewer identity, guideline consistency, and required metadata. Updated `docs/memoryagentbench-evidence-annotation-protocol.md` with the separate-file workflow and local CLI command. Exact-head push CI [47600958639](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600958639) and PR CI [47600961328](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47600961328) passed **360 tests, 0 failures, and 56 optional PyTorch skips** on Python 3.11, 3.12, and 3.13. This is tooling readiness only; no human annotations have been collected or adjudicated.


The agreement analyzer's undefined-kappa edge case is now explicitly tested: Cohen's kappa is reported as null when both reviewers use only one answerability class, while perfect agreement across both classes reports 1.0. The expanded suite passed exact-head push CI [47601131262](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47601131262) and PR CI [47601136108](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47601136108): **361 tests, 0 failures, 56 optional PyTorch skips** on each of Python 3.11, 3.12, and 3.13.

## Annotation agreement metadata validation follow-up — 6 December 2026

A final review of the two-reviewer agreement utility found that reviewer IDs and guideline versions were checked for non-empty values but whitespace-padded values were still accepted. This could allow visually identical reviewer identifiers (for example, `reviewer-a` and ` reviewer-a `) to be treated as distinct. The utility now requires both metadata fields to be trimmed, non-empty strings, with regression tests for padded reviewer IDs and guideline versions. This is a fail-closed metadata-integrity check; it does not alter labels or claim that human annotation has occurred.

The code and tests are on the integration branch after the last verified 361-test head. Exact-head CI must finish successfully before this follow-up is considered validated. Human reviewers must still annotate independently, resolve disagreements, and freeze adjudicated labels; tooling alone cannot satisfy that research gate.

The reviewer-metadata normalization follow-up at `d4bf5a322699e40748bb475049706630983148a4` is now validated. Exact-head push CI [47601951336](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47601951336) and PR CI [47601954743](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47601954743) both completed successfully on Python 3.11, 3.12, and 3.13. Each job ran **363 tests with zero failures**. This confirms the metadata validation regression tests pass; it does not mean human annotations have been completed.


## Evidence annotation identity canonicalization — 7 December 2026

A further scorer review found that non-empty identity fields could still contain leading/trailing whitespace. The evidence validator now requires canonical trimmed values for prepared split/source/QA IDs, annotation and ranking identity fields, evidence-set IDs, and non-answerable reason codes. This prevents visually equivalent identifiers from being treated as separate QA groups or labels. Added five regression tests. The first CI pass correctly caught one stale assertion message from an existing non-string QA-ID test; the assertion was updated to match the stricter validation message.

The final exact-head commit is `0898f6ef3fd1a99c370b1f3e602f97032ec4ce8f`. Push CI [47728183753](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47728183753) and PR CI [47728188896](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47728188896) both completed successfully. Each Python 3.11, 3.12, and 3.13 job ran **369 tests with zero failures and 56 optional PyTorch skips**. This confirms deterministic validator behavior only; it does not replace independent human annotation/adjudication or complete benchmark answer evaluation.

PR #3 remains open and draft, with this exact head and unchanged `main` base. No merge or main-branch write was made. Remaining research, legal, provider-budget, deployment/security, governance, and owner-approval gates remain open.


## Agreement metric naming clarification — 7 December 2026

A code review found that the agreement analyzer's private helper name `_token_iou` was inaccurate: it computes intersection-over-union over merged character-offset intervals, not tokenized text. Renamed it to `_character_interval_iou` and renamed the internal accumulator to `interval_ious`. The calculation, report field (`mean_character_interval_iou`), and published metric values are unchanged. This is a terminology-only correction; it does not alter annotation results or complete human review.

Exact-head push CI [47730048506](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47730048506) and PR CI [47730055509](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47730055509) both completed successfully on Python 3.11, 3.12, and 3.13. Each matrix job passed. This validates the rename against the existing test suite; it does not constitute human annotation or adjudication.


## Temporal-role schema validation — 7 December 2026

A scorer audit found that `temporal_role` was required for Conflict Resolution spans but could also be supplied on other splits without validation. The validator now requires one of `current`, `superseded`, or `context_only` for every `Conflict_Resolution` span and rejects the field on other splits. Added a regression test for cross-split misuse and clarified the annotation protocol. This is input-schema integrity only; it does not establish temporal correctness of human labels or complete conflict-resolution evaluation.

The code/test commit `d4e860dde1887f12cf7dd225ff5d425ae4b4fac1` passed exact-head push CI [47730310504](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47730310504) and PR CI [47730316512](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47730316512), with Python 3.11, 3.12, and 3.13 jobs all successful. The protocol clarification commit `77a3d5fb031738e0bb5a67833ed329ba99ddccbe` has push CI [47730335325](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47730335325) successful across all three Python versions; its PR CI [47730340940](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47730340940) is still running at the time of this update.


## Temporal-role scoring limitation surfaced — 7 December 2026

A review comparing the Conflict Resolution annotation protocol with the scorer found an important gap: span-level temporal roles are validated, but the retrieval scorer does not yet use them, distinguish current-state from history questions, or report temporal-role-stratified metrics. The aggregate evidence-set hit, gold-chunk recall, and MRR therefore do not measure temporal correctness.

The scorer now emits `temporal_role_analysis.status = not_implemented` for Conflict Resolution reports, with an explanatory note; a regression test verifies this disclosure. The protocol now explicitly records the gap and the need for a validated question-scope label plus temporal-role-aware metrics. This improves report transparency but does not close the Conflict Resolution evaluation gate. The next engineering step is to design and validate that question-scope schema against the pinned prepared dataset before implementing subgroup scoring. Human annotation/adjudication and all other release gates remain open.


## Question-type metadata audit tooling — 7 December 2026

The prepared-data pipeline already carries upstream per-question `question_type` metadata into QA records when supplied. Added `scripts/audit_memoryagentbench_question_types.py` to inspect its value distribution and missing/invalid coverage locally, grouped by split/source, while emitting aggregate counts and provenance hashes only. The tool verifies the pinned dataset revision and prepared JSONL hash and never outputs benchmark questions, answers, or QA IDs. Added regression tests and documented the local command in the evidence annotation protocol.

This is tooling readiness, not evidence that upstream `question_type` values distinguish current-state from history questions. Their semantics must be verified against the pinned source data/implementation before any mapping or temporal subgroup scoring. If the upstream field does not encode temporal scope, obtain a separate human-validated scope label. No benchmark/provider calls or human annotation were performed.


### Upstream question-type semantics cross-check — 7 December 2026

Inspected upstream `conversation_creator.py` and `utils/templates.py`. The creator passes per-question `question_types` through its metadata dictionary, but the FactConsolidation query template does not consume that field; instead it instructs the agent to resolve conflicts by selecting the fact with the newest/largest serial number. Therefore `question_type` cannot currently be treated as a documented current-state/history classifier. The evidence protocol now records this source-level finding and requires a local aggregate audit of the pinned prepared data before interpreting values. Any historical-question subgroup would need a separate human-validated, adjudicated scope label; if the pinned benchmark is latest-fact-only, do not fabricate a history subgroup.

Sources inspected: upstream [conversation creator](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/main/conversation_creator.py) and [template definitions](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/main/utils/templates.py). These are upstream `main` sources inspected on 7 December 2026, not proof that their revision exactly matches the pinned dataset snapshot.


## Live assessment refresh — 7 December 2026, 01:57 UTC

- **Current curated integration:** PR #3 remains open, draft, and unmerged. Head `1e57a104080908ba8b1db4398fcc62ba2cfe8f61`, base `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`; 142 commits and 169 changed files are reported by GitHub. The PR is currently mergeable, but no independent review/owner approval is implied. No merge or write to `main` was made.
- **Exact-head standard CI:** push run [47731494332](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47731494332) and PR run [47731499072](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47731499072) completed successfully on this head. Inspected Python 3.13 logs: 376 tests ran, 56 optional PyTorch tests skipped because PyTorch was not installed, zero failures. The 3.11 and 3.12 jobs also completed successfully.
- **Fresh pinned-data audit:** run [47731494456](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47731494456) is still in progress on the same head. Export, preparation, aggregate-only question-type audit, lexical diagnostics, and structural audit steps succeeded. The full-scope no-call request/token preflight is still running; report validation, summary, and artifact upload are pending. Job logs are not currently downloadable (GitHub returned BlobNotFound), so the question-type counts and updated preflight totals cannot yet be independently read. Do not call this workflow complete or infer results from step completion alone. Its 30-minute timeout remains in force.
- **Temporal evaluation decision:** upstream source inspection indicates `question_type` is carried as metadata but is not consumed by the FactConsolidation query template as a current-state/history classifier. The aggregate audit can reveal values/coverage, but cannot establish semantics. Do not map these values to temporal scope without pinned-source evidence; otherwise introduce a separately human-validated and adjudicated question-scope label. Existing span `temporal_role` validation is not temporal scoring.
- **Budget boundary unchanged:** the last completed no-call preflight remains the verified source of record: 10,309 estimated requests and 995,809,655 proxy input tokens, with `within_request_budget=false`. The new run is also preflight-only; no provider-backed answer generation is authorized or performed.

**Next actions:** wait for run 47731494456 to finish or time out; inspect the aggregate artifact and exact step outputs if uploaded; use the verified metadata audit to decide whether a separate human scope label is required; only then design temporal-stratified scoring. Independent evidence annotation/adjudication, blinded content ratings, full benchmark answer evaluation and explicit budget approval, license/source-rights review, deployment/security sign-off, repository branch protection, and owner/reviewer approval remain open completion gates.


## Completed pinned MemoryAgentBench audit — 7 December 2026, 02:08 UTC

The previously running aggregate-only audit has now completed successfully. Workflow [47731494456](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47731494456) completed with conclusion `success` on workflow code head `1e57a104080908ba8b1db4398fcc62ba2cfe8f61`. All substantive steps passed: pinned export, preparation, aggregate question-type audit, lexical coverage, structural audit, sampled-token/full-request preflight, report validation, summary publication, and artifact upload. The artifact is [memoryagentbench-aggregate-audits](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47731494456/artifacts/16022438989), 5,764 bytes, SHA-256 `092b18f106135771cf02d80af7530dd855d8da474672828f6d61a52dc7c0e3fb`, with 14-day retention. It contains eight aggregate JSON reports only; raw prepared conversations and QA text were not uploaded.

### Pinned export and structural audit

Dataset revision: `00d1946269e29b41eed74511997afa8171b91e08`.

| Split | Context rows | Questions | Primary-source rows | Primary-source questions | Structural warnings |
|---|---:|---:|---:|---:|---:|
| Accurate Retrieval | 22 | 2,000 | 15 | 1,500 | 0 |
| Conflict Resolution | 8 | 800 | 8 | 800 | 0 |

Accurate Retrieval includes 500 excluded-source EventQA rows in addition to the 1,500 primary-source questions; the audit explicitly reports those exclusions. QA-pair IDs were unique within rows in both splits (2,000/2,000 and 800/800). These are export/structure findings, not answer-quality results.

### Question-type coverage and temporal implication

The pinned prepared-data audit reports `question_type` as missing for **all 2,300 primary-source questions**: 1,500/1,500 Accurate Retrieval and 800/800 Conflict Resolution. Thus this pinned prepared snapshot cannot supply question-type strata for temporal scoring. Combined with the upstream FactConsolidation template inspection above, there is no defensible basis to derive current-state/history classes from this field. If temporal scope is part of the research question, add a separate human-authored scope label, with independent annotation and adjudication; otherwise report temporal-stratified evaluation as unavailable rather than inventing labels.

### No-call full-scope request/token preflight

| Split | Contexts | QA requests | Extraction requests | Total requests | Proxy input tokens | Output-token cap |
|---|---:|---:|---:|---:|---:|---:|
| Accurate Retrieval | 15 | 6,000 | 919 | 6,919 | 808,814,879 | 885,632 |
| Conflict Resolution | 8 | 3,200 | 190 | 3,390 | 186,994,776 | 433,920 |
| **Combined** | **23** | **9,200** | **1,109** | **10,309** | **995,809,655** | **1,319,552** |

The preflight used deterministic samples of 10 QA pairs per context to estimate prompt tokens, while retaining exact full-scope request counts. Each split set `max_total_requests=1`, `preflight_only=true`, and `within_request_budget=false`; it made no Gemini calls and generated no predictions. Input tokens are a GPT-4o-mini tiktoken proxy, not Gemini's exact tokenizer. Extracted-memory QA uses a full-context fallback because extraction is not executed during preflight; extraction token estimates assume an empty active-memory list and are lower bounds. No provider price estimate is supplied. Therefore the counts are a reproducible planning signal, not a price quote or authorization to run.

### Literal lexical coverage diagnostic

| Split/source family | Questions | BM25@1 alias coverage | BM25@5 | BM25@10 | Full-context alias coverage |
|---|---:|---:|---:|---:|---:|
| Accurate Retrieval / EventQA (candidate-blind previous-event query) | 1,500 | 2/1,500 (0.13%) | 3/1,500 (0.20%) | 5/1,500 (0.33%) | 8/1,500 (0.53%) |
| Conflict Resolution / FactConsolidation | 800 | 485/800 (60.63%) | 685/800 (85.63%) | 744/800 (93.00%) | 800/800 (100%) |

These values measure literal normalized answer-alias containment only. They are **not** semantic evidence recall, answer accuracy, or comparable pooled benchmark scores. EventQA's query protocol uses `previous_event` only and is candidate-blind; FactConsolidation uses the full question. The very low EventQA alias containment is a diagnostic requiring task/protocol investigation, not proof that retrieval or answers fail. The stronger FactConsolidation values indicate lexical answer strings frequently occur in top-ranked chunks, not that the system selects the correct temporally valid fact.

### Current repository state and next actions

At the time this update is being committed, PR #3 is still open, draft, and unmerged. The current integration branch includes subsequent documentation/CI updates beyond the workflow's code head; this audit artifact is tied to the exact pinned dataset revision and workflow code head stated above. No merge or write to `main` is made.

1. Preserve the aggregate artifact and its hashes as the pinned export/preflight evidence.
2. Investigate the EventQA query/alias diagnostic with a task-faithful retrieval protocol before interpreting it as a system limitation.
3. Decide whether temporal scope is required; if yes, create a separately adjudicated question-scope annotation protocol and scorer tests before temporal metrics are claimed.
4. Keep provider generation blocked until the owner explicitly approves provider/model, tokenizer, output cap, and financial budget.
5. Complete independent human evidence annotations/adjudication, blinded content ratings, licensing and third-party dataset rights review, deployment/security sign-off, branch protection, and owner/reviewer approval.

This audit closes the **pinned export, aggregate structure/metadata, lexical diagnostic, and no-call preflight tooling checkpoint only**. It does not close answer-generation evaluation, human research, temporal scoring, or release approval.


## Follow-up protocol design and exact-head validation — 7 December 2026, 02:12 UTC

- Added a **proposal-only** Conflict Resolution question-scope sidecar to `docs/memoryagentbench-evidence-annotation-protocol.md`. It defines `current_state`, `historical_state`, `temporal_sequence`, `non_temporal`, and `ambiguous`, with independent annotation, adjudication, identity joins, fail-closed handling, and metric guardrails. No labels were assigned; the scorer was not changed.
- The completion-plan refresh commit `19f21bfa53f82188d08bb0c5ab0915c38fce0fbe` passed exact-head push CI [47733937104](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47733937104) and PR CI [47733941504](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47733941504), with Python 3.11, 3.12, and 3.13 jobs all successful; each ran 376 tests, 56 optional PyTorch skips, and zero failures.
- The protocol proposal commit `4e3cb6089322fc35bbbd7f7a882d05b3d82b975a` passed exact-head push CI [47733997579](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47733997579) and PR CI [47734004973](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47734004973), again with 376 tests per Python version, 56 optional PyTorch skips, and zero failures.
- Current integration head is `4e3cb6089322fc35bbbd7f7a882d05b3d82b975a`; PR #3 remains draft/open/unmerged. `main` remains `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`. No reviews have been submitted. Human scope labels, evidence annotation/adjudication, answer generation, provider-budget approval, licensing/data rights, security/deployment, branch protection, and owner approval remain outstanding.



## EventQA lexical-diagnostic protocol review — 7 December 2026

A source-level review identified a query-protocol mismatch that must be resolved before interpreting the very low EventQA literal alias-containment figures as a retrieval limitation.

- The local diagnostic in `scripts/evaluate_memoryagentbench_lexical_coverage.py` selects only the prepared `previous_event` metadata for EventQA (`previous_event_only_candidate_blind`). Its tests explicitly lock in this behavior.
- The upstream MemoryAgentBench EventQA query template inspected at repository commit `538026089d1a8a8eff05121d0db89b388f360eba` interpolates the complete `{question}` into the query prompt ("Based on the context you memorized, complete the task below ... The event that happens next is:"). This is not equivalent, on the available evidence, to querying only `previous_event`.
- The diagnostic therefore measures a deliberately restricted candidate-blind query condition, not yet a verified reproduction of the benchmark's query input. The 2/1,500 to 8/1,500 EventQA alias-containment counts remain valid for that restricted condition, but must not be presented as official-protocol BM25 coverage or as proof that retrieval fails.
- No raw question text was published or uploaded in this review. The exact relationship between each pinned question, its `previous_event` metadata, and any answer candidates still needs local inspection against dataset revision `00d1946269e29b41eed74511997afa8171b91e08`.

**Next diagnostic design (no scorer or retrieval-default change yet):**
1. Locally inspect a small, representative sample of EventQA question/metadata pairs without exporting benchmark text. Establish whether `previous_event` is a complete query stem, a context feature, or only one component of the task.
2. Add separate, clearly named diagnostic arms: (a) the existing `previous_event`-only baseline; (b) the complete official question input; and, only if candidate boundaries can be identified deterministically and validated against the pinned format, (c) a candidate-blind stem-preserving query. Never silently strip text with an unvalidated heuristic.
3. Preserve context-group boundaries and compare literal alias containment separately from semantic evidence annotation. Treat the complete-question arm as potentially candidate-informed if answer choices appear in the question; disclose that distinction.
4. Add tests for the exact query construction and malformed/ambiguous candidate formats before updating any aggregate report.

This review changes no retrieval behavior, benchmark predictions, scorer, or default configuration. It is a protocol-investigation checkpoint only. The existing lexical numbers remain diagnostic-only until query construction is reconciled with the pinned benchmark format.


## EventQA query-protocol sensitivity tooling — 7 December 2026

Extended `scripts/evaluate_memoryagentbench_lexical_coverage.py` with an explicit `--eventqa-query-mode` selector. The default preserves the prior `previous_event_only_candidate_blind` diagnostic. A second `full_question` arm passes the stored question verbatim, with tests for verbatim behavior, missing questions, unsupported modes, and report protocol labels. No heuristic candidate stripping was added. The evidence protocol documents running both arms against the same pinned prepared file and warns that full-question inputs may contain answer choices, so this arm is not candidate-blind. Full-context alias containment should be invariant across arms; the two ranking outputs must remain separately labeled and unpooled.

- Query-mode implementation commit: `06a94e50f4a7e00d48d526d79112dfeb97a5a0f5`.
- Regression tests commit: `83c3dec6095f12aaa0d5316586282cf310ed02e8`.
- Evidence protocol update: `7921a7f62cc6fe52c4ae3661d9feb1581a4ff69d`.
- Exact-head CI must be verified for the current branch tip before considering this tooling validated. The new full-question arm has not yet been run against the pinned prepared dataset; no new benchmark result is claimed.

This improves diagnostic capability only. It does not establish which query arm best represents the official end-to-end retrieval agent, does not change BM25 defaults, and does not close human evidence annotation, temporal evaluation, provider budget, licensing, deployment/security, or owner-approval gates.


## EventQA dual-arm audit workflow integration — 7 December 2026

Updated `.github/workflows/memoryagentbench-audit.yml` so the pinned no-call audit runs the Accurate Retrieval lexical diagnostic twice against the same prepared data: the preserved candidate-blind `previous_event` arm and the explicit full-question arm. Both aggregate reports are uploaded under the existing aggregate-only artifact pattern and shown as separate rows in the workflow summary. The summary warns that the full-question arm may include answer choices and is not candidate-blind. Conflict Resolution retains its existing full-question diagnostic. This workflow still makes no provider answer-generation calls and uploads no raw benchmark text.

- Workflow integration commit: `32319518254b9d9fe37ab761994dc0bccb06e185`.
- Exact-head CI must pass before treating the workflow change as validated. The dedicated pinned-data audit must then be dispatched and inspected to obtain the second arm's actual counts; no second-arm benchmark result is claimed yet.


## Exact-head validation — EventQA query-sensitivity tooling — 7 December 2026

- Current integration branch head: `15793c8fbe7238e11d4eec09e76c363a4e979a06`.
- Push CI [47735521628](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47735521628) and PR CI [47735529347](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47735529347) both passed Python 3.11, 3.12, and 3.13.
- All six jobs ran 380 tests, with 56 optional PyTorch skips and zero failures.
- Dedicated pinned-data no-call audit [47735505319](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47735505319), running the new two-arm EventQA lexical comparison, was still in progress at the time of this plan update. Inspect its aggregate reports and workflow summary before recording actual full-question coverage. No provider calls are part of this workflow.


## Follow-up poll — two-arm audit still active — 7 December 2026

A follow-up inspection of workflow run [47735505319](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47735505319) confirms the job remains `in_progress`. Export, preparation, question-type audit, both EventQA lexical arms, and both split structural audits are complete. The no-call full-scope token/request preflight remains the active step; report validation, aggregate summary publication, and artifact upload are pending. The job-log endpoint returns `BlobNotFound`, and the run has no published artifacts at this poll. Do not infer a failure or a result from the elapsed time.

The workflow's sampled QA-token estimator processes 10 QA pairs per context for each of four conditions, scales token estimates to the full in-scope question count, and retains exact full-scope QA request counts. Extraction token estimation still traverses all in-scope chunks. This implementation inspection explains the work being performed but does not establish the cause of the current delay.

The PR remains open, draft, and unmerged at head `56c09b8ffbb9d1b5058ddf2b82793cafd69bf253`, with 169 changed files and 154 commits; no independent reviews have been submitted. This documentation-only status update does not change the running audit's pinned code commit. Do not merge or launch provider-backed generation. The prior completed no-call audit remains the verified source for the previously recorded preflight totals; no new two-arm EventQA counts are available from this run yet.


## Completed dual-arm MemoryAgentBench audit — 7 December 2026

Workflow run [47735505319](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47735505319) completed successfully. All 16 job steps succeeded, including both lexical query arms, both split audits, no-call full-scope preflight, preflight assertions, aggregate summary publication, and aggregate-only artifact upload. Artifact: [memoryagentbench-aggregate-audits, ID 16024492889](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47735505319/artifacts/16024492889), 6,472 bytes, SHA-256 `1c81b4662fe88c9fe68f0f1135aecee5e5419781396a795a46e5e50bf513264c`, expires 21 December 2026. The ZIP contains nine aggregate JSON files only; no raw benchmark conversations or prediction outputs were uploaded.

### Verified new preflight

The no-call preflight reports validate successfully:
- Accurate Retrieval: 15 contexts; 6,000 full-scope QA requests plus 919 extraction requests = 6,919 total; 808,814,879 estimated input tokens; output cap 885,632.
- Conflict Resolution: 8 contexts; 3,200 full-scope QA requests plus 190 extraction requests = 3,390 total; 186,994,776 estimated input tokens; output cap 433,920.
- Combined: 23 contexts; 9,200 QA requests plus 1,109 extraction requests = 10,309 requests; 995,809,655 estimated input tokens; output cap 1,319,552.
- Both reports explicitly state `preflight_only=true`, `max_total_requests=1`, `within_request_budget=false`, and `price_estimate=null`. No provider calls or benchmark predictions were made. Token counts use GPT-4o-mini via tiktoken as a proxy, not Gemini's exact tokenizer. Extraction estimates assume an empty active-memory list; extracted-memory QA prompts use a full-context fallback and may differ from actual extracted-memory prompts.

### EventQA two-arm lexical sensitivity results

Both arms contain 1,500 EventQA questions, and all full-context alias-containment counts are at least as high as their corresponding BM25 counts. These are literal normalized answer-alias containment diagnostics only—not semantic recall or answer accuracy.

| Query protocol | BM25@1 | BM25@5 | BM25@10 | Full-context |
|---|---:|---:|---:|---:|
| Candidate-blind previous-event-only | 2/1,500 (0.13%) | 3/1,500 (0.20%) | 5/1,500 (0.33%) | 8/1,500 (0.53%) |
| Full question | 2/1,500 (0.13%) | 5/1,500 (0.33%) | 6/1,500 (0.40%) | 8/1,500 (0.53%) |

Per-source differences are not uniform: full-question BM25@10 increases from 3 to 3 for eventqa_131072, remains 1 for eventqa_65536, and increases from 1 to 2 for eventqa_full. The full-question condition may include answer choices and is not candidate-blind. Do not pool these arms as if they were equivalent protocols, and do not treat either arm as an official benchmark score. The earlier low candidate-blind result remains a protocol-specific diagnostic, not proof that retrieval generally fails.

### Other verified dataset findings

- Accurate Retrieval: 2,000 questions across 22 rows; 1,500 primary-source EventQA questions and 500 excluded-source questions; 2,000 unique QA IDs; 6,484 turns; 300 chunk sessions; no structural warnings.
- Conflict Resolution: 800 primary-source questions across 8 rows; 800 unique QA IDs; no structural warnings.
- Dataset `question_type` is missing for all 1,500 primary EventQA questions and all 800 Conflict Resolution questions. No temporal/current-state semantics can be inferred from those absent labels.
- Conflict Resolution lexical diagnostic remains BM25@1 485/800 (60.63%), @5 685/800 (85.63%), @10 744/800 (93.00%), full-context 800/800 (100%). This is literal alias containment, not correctness or temporal validity.

### CI and PR state after documentation update

The documentation-update commit is `710b64f8c0a5fc82884ef74a8fd7236eaafae3ee`. Push CI run [47737441382](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47737441382) and PR CI run [47737447117](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47737447117) both completed successfully across Python 3.11, 3.12, and 3.13. The audit run itself used source commit `32319518254b9d9fe37ab761994dc0bccb06e185`; the documentation update does not alter its measured code.

### Still open — project is not complete

1. Investigate task-faithful EventQA query construction and decide the intended primary protocol with benchmark-source evidence; preserve both sensitivity arms meanwhile.
2. Obtain two independent blind human annotators and adjudication for Conflict Resolution temporal scope; no labels are currently assigned.
3. Complete human evidence annotation and blinded content ratings; do not fabricate labels or claim annotation completion.
4. Obtain explicit owner authorization for provider/model, tokenizer, budget, output cap, and full answer-generation run; the current preflight says the full run does not fit the one-request cap.
5. Complete software-license and dataset-rights review, security/deployment review, branch-protection verification, independent PR review, and owner approval.
6. Keep PR #3 draft and unmerged until required evidence and approvals exist.

This successful workflow closes the pinned export/structural/lexical/no-call-preflight automation milestone only. It does not close the human-evaluation, full-generation, legal, security, or governance gates.


## Post-audit exact-head validation — 7 December 2026

The audit-results documentation update is commit `0dd7b4299e4ecc21599f7c52cbaee80e11c02ab0`.
- Push CI [47737632073](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47737632073) completed successfully.
- PR CI [47737637038](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47737637038) completed successfully; all three Python 3.11, 3.12, and 3.13 jobs passed.
- PR #3 remains open, draft, and unmerged. No independent PR reviews are recorded.
- A direct repository-content check at this branch tip returned not found for root `LICENSE` and `SECURITY.md`. Treat repository licensing and security-policy documentation as unresolved until the owner confirms whether these are intentionally absent, supplies the applicable license/data-rights evidence, and completes a security review. This check does not establish the legal status of the upstream benchmark or its data.

The audit automation milestone and exact-head CI validation are now complete. Remaining human, legal, security, provider-budget, and governance gates still prevent an overall completion claim.


## Benchmark output overwrite safeguard — 7 December 2026

A source review found that the MemoryAgentBench reader removed an existing prediction JSONL file when a new run was started without `--resume`. That behavior could silently destroy a prior local experiment. The reader now fails closed if either the prediction output or its manifest already exists, unless the caller explicitly resumes the matching checkpoint. It no longer unlinks an existing prediction file automatically. A regression test verifies that both existing files remain unchanged and that the resume path is permitted. This guard does not authorize overwriting extraction checkpoint directories; those continue to require explicit checkpoint handling.

- Reader safeguard commit: `9f0afefd8fa90b6e799ba2ff45c737f3d5e5fbf0`.
- Regression test commit / current code head at this validation: `c1cbe6a3e6e0ee9e76c8f2966f9415583ebb0e76`.
- Exact-head push CI [47738383235](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47738383235) passed Python 3.11, 3.12, and 3.13. Each job ran 381 tests, with 56 optional PyTorch tests skipped and zero failures.

This is a local data-loss prevention fix. It does not change benchmark protocol, request counts, provider settings, or the no-call status of the previous audit. Full benchmark generation remains blocked on explicit owner authorization and budget approval.


## Benchmark experiment path-collision safeguard — 7 December 2026

A second reader safety review found that an explicitly supplied `--manifest` could resolve to the same path as `--output`, allowing the completed manifest write to replace the prediction JSONL. The reader now validates resolved paths before preflight/provider work and rejects collisions or ancestor/descendant overlap among the prepared input, prepared provenance manifest, prediction output, experiment manifest, pending-request journal, and extraction checkpoint directory. This also prevents the prediction output from aliasing the prepared input. Three regression tests cover prediction/manifest collision, input/output collision, and a valid distinct-path configuration.

- Reader safeguard commit: `6c3efdd3de8cc4fb3dfba42cee98193b7a75448a`.
- Regression test commit: `3f0927a7661ad7248a2c56555c466f1993f4b60d`.
- Exact-head push CI [47738673135](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47738673135) passed Python 3.11, 3.12, and 3.13. Each job ran 384 tests, with 56 optional PyTorch tests skipped and zero failures.

The guard is path-integrity protection only. It does not authorize provider calls, alter request budgets, or close any human, legal, security, or governance release gate.


## Incomplete resume artifact safeguard — 7 December 2026

A follow-up review found that `--resume` could encounter an existing completed experiment manifest after its prediction checkpoint had been removed. The prior code skipped manifest/checkpoint validation when the prediction file was absent, potentially allowing provider work to begin before the inconsistency was detected during final manifest writing. The reader now rejects this manifest-without-checkpoint state before request execution. Two regression tests cover rejection of the incomplete pair and acceptance when both paths exist.

- Reader safeguard commit: `a1b4014794bf4e5761873376fc798311c6066d02`.
- Regression test commit: `475e9057f506549d254a23634b35b9e61d86944d`.
- Exact-head push CI [47738809822](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47738809822) passed Python 3.11, 3.12, and 3.13. Each job ran 386 tests, with 56 optional PyTorch tests skipped and zero failures.

The guard prevents an inconsistent resume from progressing to provider execution. It does not relax the separate owner-authorization and budget gates for benchmark generation.


## Extraction checkpoint schema hardening — 8 December 2026

A recovery-path audit found that Python boolean values could compare equal to integer chunk indexes, and malformed completed-index collections could raise incidental `TypeError` exceptions rather than a controlled validation failure. Added shared strict validators for completed chunk indexes and pending journal indexes. They reject booleans, non-integers, negative/out-of-range indexes, duplicate completed indexes, and malformed event collections. Both durable extraction replay and no-call preflight use the same index validation, so preflight cannot approve a checkpoint that execution interprets differently. Added two regression tests for malformed index and pending-journal values.

- Validator implementation commit: `71202808cb09414cacb07a3c261f6aae0ec0bedd`.
- Regression test commit/current code head: `b1d78003b19496c43f5943eae64b84b4affe37c1`.
- Exact-head push CI [47961456516](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47961456516) and PR CI [47961464970](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47961464970) both passed Python 3.11, 3.12, and 3.13. Each job built and installed the wheel, ran the CLI help smoke test, then ran 388 unit tests with 56 optional PyTorch skips and zero failures.

This hardening validates checkpoint structure; it does not resolve ambiguous provider-call outcomes. Those continue to require explicit journal inspection rather than automatic retry, to avoid duplicate paid calls.

## Extraction checkpoint event-to-SQLite consistency — 8 December 2026

A further recovery audit found that the live resume path validated completed chunk indexes and the SQLite file hash, but did not verify that the progress journal contained exactly one chronological event per completed chunk or that each event's turn actually existed in the same user's SQLite history with text matching the original prepared chunk. The final checkpoint-summary path already enforced event structure/order, so runtime recovery and final validation could disagree.

Added validate_extraction_events to the live replay path. It now rejects missing/extra events, invalid event fields, duplicate turn IDs, missing or foreign-user turns, chunk-index mismatches, and turn text that differs from the corresponding prepared chunk. Pending-journal uncertainty is checked first, preserving the existing fail-closed behavior and leaving ambiguous paid extraction calls for explicit manual resolution. The pending journal is removed only after the completed event history validates.

- Runtime validation commit: bbc954b4860ac7769decf8a98dec3de7f0e1e77c.
- Regression tests commit: 16df534711632ad30b8503eb8e099dc8149872de.
- Final recovery-order correction: 44f86097a8adcf8887053a9afd4b62ddd094ff09.
- Exact-head push CI [47962680997](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47962680997) and PR CI [47962687900](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47962687900) passed Python 3.11, 3.12, and 3.13. Each job ran 390 tests, with 56 optional PyTorch tests skipped and zero failures.

This closes the event-journal/SQLite provenance consistency check for the extraction replay path. It does not prove that every possible operating-system crash or storage-device failure is recoverable, and it does not resolve uncertain provider submissions automatically.



## Repository assessment checkpoint — 13 December 2026

The active remediation branch is `fix/repository-assessment-remediation`, targeting `integration/research-audit-2026-12-05` through [draft PR #4](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/pull/4). The current head at this checkpoint is `e3f81be14d6d587956384d7a836fe519302c678d`. PR #4 remains open and draft; it has not been merged, and no change to `main` is authorized by this work.

Recent remediation includes temporal and linear-supersession SQLite guards, safe conditional trigger migration, memory deletion/reparenting regression coverage, private no-follow TinyLM sweep log handling, and explicit overwrite authorization for WikiText, MemoryAgentBench, LongMemEval, LoCoMo, and PRAGMA preparation/evaluation artifacts. The standard exact-head workflow [49069478675](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49069478675) passed on Python 3.11, 3.12, and 3.13: **532 tests per version, zero failures, and 64 optional PyTorch-dependent skips per version**. This does not validate the skipped runtime paths; the dedicated CPU/PyTorch training workflow was not run in this checkpoint.

The project is not release-approved or research-complete. The repository still has no `LICENSE` or `COPYING` file and `pyproject.toml` does not declare a project license. The owner/legal reviewer must select the project license and review third-party dataset/source-passage rights. Human content ratings and independent MemoryAgentBench evidence annotation/adjudication remain outstanding. Provider-backed MemoryAgentBench generation remains blocked pending explicit budget/model approval; no paid provider calls were made. Deployment-specific security/privacy review, clean external installation/deployment walkthrough, verified branch protection/ruleset settings, independent review, and owner approval before merge remain open. GitHub branch metadata currently reports both `main` and `integration/research-audit-2026-12-05` as `protected=false`; the integration connection cannot read the branch-protection endpoint (HTTP 403), so ruleset and required-check details remain unverified. Enable and verify required checks/reviews before any merge.

TinyLM remains an experimental research prototype, not an approved default generator. Green standard CI establishes regression-suite health only; it does not establish benchmark quality, human validity, legal rights, or production readiness.


## Artifact-writer follow-up — 13 December 2026

Extended the explicit no-clobber policy to MemoryAgentBench scoring, evidence and lexical-coverage reports, and cross-run comparison reports. These CLIs now reject output/input aliases and existing output files unless `--overwrite` is supplied; paired-score sidecars are included in the same preflight. The retrieval-builder follow-up also covers LongMemEval session/turn/span, LoCoMo, and PRAGMA output artifacts. These are filesystem-safety changes only and do not alter benchmark metrics or authorize new benchmark execution.

Exact-head PR CI [run 49069595341](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49069595341) passed on commit `5922c7b79dd2339ec5cd46c5d0b5af5eae01b549`: **532 tests on each of Python 3.11, 3.12, and 3.13; 64 optional PyTorch-dependent tests skipped per version; zero failures**. The standard suite does not validate the skipped PyTorch runtime paths.

The assessment remains open. PR #4 is still a draft and unmerged; no `main` changes were made. Project license selection, third-party source rights, human content ratings, independent evidence annotation/adjudication, provider budget/model approval, external deployment/security review, verified branch protection, and owner approval remain unresolved. No paid provider benchmark calls were made.


## Backup/restore symlink-safety follow-up — 13 December 2026

Review found that resolving the complete destination path before publication followed an existing final-component symlink. With explicit overwrite enabled, backup/restore could therefore replace the symlink target rather than replace the requested destination entry. The destination parent is now canonicalized while the final component is preserved; existing and dangling symlinks count as occupied paths unless overwrite is explicit. Same-file aliases (including symlinks to the source) remain rejected. Regression tests verify backup and restore replace the symlink itself while preserving unrelated targets, and that a dangling symlink is not silently accepted without overwrite.

Exact-head push CI [49070081006](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49070081006) passed on `c84bdf93276636b99d0a4c73514d753af2404dfe`; all three standard Python versions passed (534 tests per version). The preceding PR CI [49070068942](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49070068942) passed for the immediately preceding backup/restore implementation commit `acd9154fb38cc0176f31b7b81d2111e7510c1b01`. The latest exact-head PR workflow should be checked after the final commit.


## Repository assessment checkpoint — 18 December 2026

The active remediation branch remains `fix/repository-assessment-remediation`, targeting `integration/research-audit-2026-12-05` through [draft PR #4](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/pull/4). The pre-checkpoint branch head was `ad4bbccce3634aab85de71978430b431e9be74a3`; exact-head push CI was queued, PR unit tests were queued, and the optional CPU/PyTorch runtime workflow was in progress at the time of this update. Do not infer a pass until those exact-head runs complete.

Recent December 18 follow-ups added strict direct-API and record validation to the MemoryAgentBench lexical/evidence evaluators, annotation-agreement CLI wiring, grouped retriever selection, PRAGMA/LoCoMo paired bootstrap APIs, PRAGMA session-record ingestion, and LongMemEval session/turn/span retrieval builders. The latest retrieval-builder changes reject malformed non-evidence turn content and roles rather than silently omitting or coercing them; PRAGMA now distinguishes out-of-range evidence indexes from evidence that is genuinely after the query cutoff. Regression tests and the detailed implementation/test commit trail are recorded in `docs/REPOSITORY_ASSESSMENT_FOLLOWUP_2026-12-15.md`.

PR #4 remains open, draft, and unmerged. The review timeline currently contains no submitted reviews, inline review threads, or comments. No changes to `main`, branch protection, or rulesets were made. The integration connection cannot verify classic branch protection; an authorized repository administrator must confirm required checks and review rules. Independent review, project license selection, third-party dataset/source-rights review, blinded human content ratings, independent evidence annotation/adjudication, deployment-specific security/privacy review, and owner approval remain open. MemoryAgentBench provider generation remains blocked pending explicit model/budget approval; no paid provider calls, full benchmark generation, or full TinyLM training were started.

These follow-ups improve input and artifact integrity but do not close scientific-protocol, human-evaluation, legal, deployment, or governance gates. Keep PR #4 in draft until the owner and independent reviewers clear them.


### Engineering checkpoint update — 18 December 2026 (later review)

After the earlier checkpoint above, the evidence scorer added explicit top-level collection validation, and grouped retriever cross-validation changed from per-group hash-modulo assignment to deterministic SHA-256 ordering with round-robin fold allocation. The latter prevents accidental empty folds when there are enough independent groups. Both changes include regression tests and are recorded in the assessment follow-up.

The reviewed implementation/test/documentation head `e56cf39f2efd893fa510a54138ec5d4378449760` passed the PR Python 3.11/3.12/3.13 matrix and optional TinyLM CPU/PyTorch runtime. Its push-triggered Python 3.11 and 3.12 jobs passed; Python 3.13 was queued. A subsequent interim-report addendum and README wording update are at `2e95a25a6b1d78b98da94ac24a1e7596c2784493`; CI for those documentation-only commits must still be checked at their exact head. PR #4 remains draft and unmerged.


### Engineering checkpoint — 19 December 2026

Two additional validation improvements are now committed: lexical answer-alias coverage uses complete normalized token boundaries (avoiding substring false positives), and the annotation-agreement API rejects malformed top-level prepared/reviewer collections with targeted `ValueError`s. Regression tests cover both. See the 19 December entries in `docs/REPOSITORY_ASSESSMENT_FOLLOWUP_2026-12-15.md`.

At implementation/documentation head `00d2f9b7bc64ea0309056f0f4a3f805501234ccc`, push and PR unit tests passed on Python 3.11/3.12/3.13 and the PR optional TinyLM CPU/PyTorch runtime passed. The latest interim research report was then updated at `9e3370ce1c9c23053ec887185e3b9527f00f3f9d`; CI for that documentation-only head must be checked separately. PR #4 remains open, draft, and unmerged, with no independent review submitted as of the latest PR review check.

No additional benchmark generation, paid provider use, full training, human ratings, or evidence annotations were initiated. Remaining legal, human, security, branch-protection, and owner-approval gates remain unchanged.

### Engineering checkpoint — 19 December 2026 (TinyLM generation API)

A further direct-API boundary review tightened `TinyLanguageModel.generate()`: token limits/top-k must be non-negative integers, and temperature must be finite and positive. Regression tests cover malformed numeric types and non-finite values. Implementation/test head: `d702d148632a8e106aa06363cb69c3020215948f`; exact-head CI is pending. This is defensive input validation, not evidence of model quality or benchmark readiness.

### Engineering checkpoint — 19 December 2026 (TinyLM generation inputs)

The TinyLM generation boundary now also validates non-empty 2D integer input tensors, vocabulary bounds, and list/tuple stop sequences containing valid token IDs. Regression coverage was added for malformed shapes, dtypes, token IDs, and stop-sequence values. Implementation/test head: `89189d41c511504c357a802a78fda35bffc990c7`; exact-head CI pending.

### Engineering checkpoint — 19 December 2026 (retrieval evaluator)

The shared retrieval evaluator now validates the ranking cutoff as a positive integer at both direct ranking and case-evaluation entry points. This prevents negative Python slicing from generating misleading metrics and validates even when the case set is empty. Implementation/test head: `91f423528862b5e0d778968a4d4083dd66c0d3cc`; exact-head CI pending.

### Exact-head CI checkpoint — 19 December 2026

The TinyLM generation parameter/tensor/stop-token validation and retrieval-evaluator cutoff validation changes at head `e9c7c5f4039467791b6696b9cc29ee20c369d9b7` passed exact-head CI: push unit tests [50364110796](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364110796), PR unit tests [50364114579](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364114579), and optional TinyLM CPU/PyTorch runtime [50364114588](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364114588). All three Python versions passed in both unit-test workflows; the optional runtime passed. This verifies the engineering changes only, not model quality or research conclusions.

### Engineering checkpoint — 19 December 2026 (report-comparison metadata)

The report-comparison API now rejects malformed condition metadata at the boundary: top-level conditions must be a non-empty object with non-empty string names, manifest conditions a non-empty distinct string list, and coverage dimension keys non-empty strings. Regression tests exercise malformed shapes and values. Implementation/test head: `f05a95bcfdb514df3ee77368508568c5ad6b9f6a`; exact-head CI pending.

### Exact-head CI checkpoint — 19 December 2026 (comparison validation)

Report-comparison condition-metadata validation at implementation/test head `f05a95bcfdb514df3ee77368508568c5ad6b9f6a` passed push unit tests [50364896799](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364896799), PR unit tests [50364902586](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364902586), and optional TinyLM CPU/PyTorch runtime [50364902638](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364902638). Both unit-test workflows passed on Python 3.11, 3.12 and 3.13. The runtime passed. These automated checks verify engineering regressions only, not research validity or release readiness.


Latest follow-up (19 Dec 2026): `scripts/run_memoryagentbench_reader.py` now strictly validates the BM25 `top_k` argument as a positive integer (booleans and coercible/non-integer values rejected); regression coverage added. Await exact-head CI before considering this checkpoint verified.


Latest engineering checkpoint (19 Dec 2026): exact-head CI for `b1e57e1768899eb76c2b527ee2ebabc6574253b6` passed on Python 3.11/3.12/3.13 (695 tests per version; 71 optional-dependency skips), plus the CPU-PyTorch runtime workflow (92 tests). The MemoryAgentBench BM25 helper now rejects invalid `top_k` types and values. Human evaluation, dataset-rights/legal review, deployment security/privacy review, independent review, and owner/governance approvals remain release gates.


Latest follow-up (19 Dec 2026): `create_content()` and `run_content_evaluation()` now require a positive-integer `top_k`, rejecting booleans and malformed values before external callbacks or filesystem output. Regression tests cover invalid values and no-side-effect behavior. Exact-head CI is pending.


Latest verified engineering checkpoint (19 Dec 2026): exact-head `f6fde74eed169b088097259477022f076f9b7a03` passed push and PR matrices on Python 3.11/3.12/3.13 (697 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). Content generation and content evaluation now reject invalid `top_k` values before invoking external callbacks or creating outputs. Research and release gates remain outstanding.


Latest follow-up (19 Dec 2026): the content-evaluation loader and direct API now strictly validate a non-empty list of case objects with non-empty string topics, with no-side-effect regression tests for malformed inputs. Exact-head CI pending.


Latest verified checkpoint (19 Dec 2026): exact head `37be991841cb262d9085216754acb20e9302831e` passed push and PR tests on Python 3.11/3.12/3.13 (698 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). Content-evaluation inputs are validated before any output or external callback. Human evaluation, rights/legal review, deployment security/privacy review, independent review, and owner approvals remain outstanding.


Latest follow-up (19 Dec 2026): content-rating validation now rejects non-object JSONL manifest rows with a deliberate `ValueError`, with regression tests. Exact-head CI pending.


Latest verified checkpoint (19 Dec 2026): exact head `7d3535ffd29f6ac1c1f787c812b5d947a69668d1` passed push and PR matrices on Python 3.11/3.12/3.13 (699 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). Content-rating validation rejects non-object JSONL rows. A fixture-only failure was corrected and the complete matrix rerun successfully. Research/release gates remain open.


### Latest verified engineering checkpoint — 19 December 2026 (content API validation)

At exact head `26151760ef3b572cd655a12f3bc199a3bbba46e9`, content topic/format validation and revision/editorial-review input checks passed push CI [50369684223](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50369684223), PR CI [50369691077](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50369691077), and CPU-PyTorch runtime [50369691031](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50369691031). All Python 3.11/3.12/3.13 suites passed (704 tests per version; 71 optional-dependency skips); the runtime suite passed 92 tests. Remaining research, legal, privacy/security, independent-review, and owner-approval gates are unchanged.


### Latest verified engineering checkpoint — 19 December 2026 (conversation-ingestion validation)

At exact head `f9794464b91cb780faa04e8f85d3d7fc7de98c99`, conversation-ingestion input validation passed push CI [50370329021](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370329021), PR CI [50370333699](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370333699), and CPU-PyTorch runtime [50370333623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370333623). All Python 3.11/3.12/3.13 suites passed (706 tests per version; 71 optional-dependency skips), and the runtime suite passed 92 tests. Legal, independent research validation, privacy/security, and owner-approval gates remain open.


### Latest verified engineering checkpoint — 19 December 2026 (Gemini response validation)

At exact head `310761e1479ba6e4fb30048ac69f20fff412faf6`, malformed Gemini response handling passed push CI [50370630654](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370630654), PR CI [50370634656](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370634656), and CPU-PyTorch runtime [50370634681](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370634681). All Python 3.11/3.12/3.13 suites passed (707 tests per version; 71 optional-dependency skips); the runtime suite passed 92 tests. Provider-backed generation, paid benchmarks, human evaluation, legal review, privacy/security review, and owner approval remain separate gates.


### Latest verified engineering checkpoint — 19 December 2026 (user-scope validation)

At exact head `ad005d3027aa7b96bfd8f8a380990c5b3129c5f2`, user-scope and raw-turn validation passed push CI [50371311650](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371311650), PR CI [50371315596](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371315596), and CPU-PyTorch runtime [50371315583](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371315583). All Python 3.11/3.12/3.13 suites passed (711 tests per version; 71 optional-dependency skips); runtime passed 92 tests. Deployment security/privacy review, independent human evaluation, legal review, and owner approval remain open.


### Latest verified engineering checkpoint — 19 December 2026 (Gemini request validation)

At exact head `f5f2afa9d53c18d0f4793c6e6dfbb2d1e46804ae`, Gemini request-input validation passed push CI [50371821730](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371821730), PR CI [50371825989](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371825989), and CPU-PyTorch runtime [50371825767](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371825767). All Python 3.11/3.12/3.13 suites passed (712 tests per version; 71 optional-dependency skips); runtime passed 92 tests. Remaining research validation, legal, deployment privacy/security, independent review, and owner approvals remain open.


### Retrieval evaluation API boundary validation — 19 December 2026

The legacy LongMemEval adapter now rejects non-integer, boolean, zero, and negative `k`/ `limit` values before opening the dataset. The generic retrieval-evaluation API and JSON/JSONL case loader now validate the full case set before embedding or store access: query text must be non-empty, user partition keys must be explicit non-empty strings when supplied, and relevance/ranking IDs must be positive integers. Optional per-case user scope remains optional when absent; malformed values are not coerced to strings or integers. Regression tests cover invalid types, no-callback behavior, and the optional-scope loader path.

Exact head `e48c05cb41cdf12e9827c59408ac201b10818bd7` passed:
- Push CI [50374925181](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50374925181): Python 3.11, 3.12, and 3.13 passed; 717 tests per version, 71 optional PyTorch-dependent skips.
- PR CI [50374933875](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50374933875): all three Python versions passed; same counts.
- CPU-PyTorch runtime [50374934024](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50374934024): passed 92 tests across six focused suites.

These are engineering validation results only. They do not alter retrieval metrics, establish answer quality, or close human, legal, deployment-security, independent-review, or owner-approval gates.


### LongMemEval download staging hardening — 19 December 2026

A filesystem race was identified in the revision-pinned LongMemEval downloader: closing the `mkstemp` descriptor and then calling path-based `urlretrieve` allowed a writable shared output directory to replace the staging pathname with a symlink before the downloader reopened it. The downloader now stages in a private owner-only temporary directory, streams into an already-open file descriptor, hashes and fsyncs that same inode, verifies the path still identifies it, and publishes with an atomic no-clobber hard link. Failure cleanup checks inode identity so it does not remove a competing writer's replacement. Regression tests cover streaming, fsync-before-publication, interruption cleanup, manifest races, replacement races, and no-clobber behavior.

Exact head `ce10ca105be495e3b04dd70ae1e152c19887bd8d` passed:
- Push CI [50375305691](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50375305691): Python 3.11, 3.12, and 3.13 passed; 717 tests per version, 71 optional PyTorch-dependent skips.
- PR CI [50375315611](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50375315611): all three Python versions passed; same counts.
- CPU-PyTorch runtime [50375315695](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50375315695): passed 92 tests across six focused suites.

This closes the identified local staging-path race in this downloader. It does not provide encryption, protect a compromised same-user process, or change the external dataset-rights review requirement.


### Governance and release-readiness snapshot — 19 December 2026

The current PR graph remains deliberately staged and unmerged:
- PR #4 is open, draft, and unmerged; it targets `integration/research-audit-2026-12-05` at `e842e5c834cb3d76f300a4f12fc257fa6939c2e4`. Its current head is `be2f3feb2869b207cec19106a7334e4c588e88f1`, with 104 changed files and 895 commits. It has no submitted reviews or inline review threads.
- PR #3 is open, draft, and unmerged; it targets `main` at `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad` from integration head `e842e5c834cb3d76f300a4f12fc257fa6939c2e4`, with 169 changed files and 174 commits. It has no submitted reviews or inline review threads.
- PR #1 remains open and non-draft but is not mergeable; it proposes the long-diverged research branch directly to `main` (165 changed files, 1,167 commits). Do not use it as the integration path. PR #2 is closed and unmerged.
- The repository branches endpoint reports all five listed branches as `protected: false`; the repository rulesets endpoint returns an empty list. Required reviews/checks are therefore not evidenced as enforced. Configure and verify protection before any merge.

Release metadata is still incomplete: the remediation branch has no `LICENSE` or `COPYING`, no `SECURITY.md`, `CODE_OF_CONDUCT.md`, or `CONTRIBUTING.md`, and no dependency lockfile. Optional dependencies are specified as version ranges. CI builds and tests a wheel, but this is not a signed/published release or a reproducible fully locked environment. The dataset-rights inventory remains separate from the missing project software license.

**Decision:** keep PR #4 and PR #3 draft and unmerged. The green engineering matrices do not substitute for independent review, owner approval, project-license selection, source-dataset rights review, human research evaluation/adjudication, provider budget approval, or deployment privacy/security sign-off. No merge, rebase, force-push, or write to `main` was performed.


### POSIX staging-directory descriptor anchoring — 19 December 2026

The LongMemEval downloader's POSIX staging operations are now anchored to an open descriptor for the owner-only temporary directory. It verifies directory ownership and permissions, opens and stats the payload relative to that descriptor, and uses descriptor-relative no-follow hard-link publication and cleanup. This prevents a parent-directory pathname swap from redirecting the staging file between validation and publication. Non-POSIX platforms retain the private temporary-directory path fallback.

Exact head `fbacbcd91c449ff80e5db7f9955cff82ac7d82c2` passed:
- Push CI [50375984423](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50375984423): Python 3.11, 3.12, and 3.13 passed; 717 tests per version, 71 optional PyTorch-dependent skips.
- PR CI [50375993767](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50375993767): all three Python versions passed; same counts.
- CPU-PyTorch runtime [50375993710](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50375993710): passed 92 tests across six focused suites.


### Exact-head engineering checkpoint — 20 December 2026

The MemoryAgentBench reader now validates prepared-manifest provenance values and types rather than accepting field presence alone. It enforces the supported non-pickle Punkt-tab tokenizer resource, the recorded tiktoken model/encoding and chunking policy, a patched NLTK version floor, and a well-formed resource hash. It also preflights selected prepared contexts and QA pairs before token estimation or provider work. Regression tests cover malformed provenance, context identity/schema, question and answer-alias values, and CLI no-output behavior on malformed inputs.

Exact head f7eacc374ceeb2ee00ff0d2df8d5ad38affa6eab passed:
- Push CI [50649679541](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649679541): Python 3.11, 3.12, and 3.13 passed; 746 tests per version, 71 optional-dependency skips.
- PR CI [50649686251](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649686251): all three Python versions passed with the same counts.
- MemoryAgentBench optional-environment smoke [50649686338](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649686338): dependency consistency, tokenizer provenance, and full optional-dependency suite passed; pip check reported no broken requirements.
- CPU-PyTorch runtime [50649686256](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649686256): passed 92 focused tests.

This is engineering validation only. PR #4 remains open, draft, and unmerged; main remains unchanged. No paid provider generation, full benchmark generation, or full TinyLM training was started. The project remains not release-approved: software-license selection, dataset/source rights, blinded human content ratings, independent evidence annotation/adjudication, provider budget/model approval, production deployment security/privacy review, branch-protection verification, independent review, and owner approval remain open. Keep the PR draft until the owner and independent reviewers clear those gates.


### Reader identity-validation follow-up — 23 December 2026

The MemoryAgentBench prepared-manifest validator now rejects non-string Punkt-tab hashes with a deliberate validation error. Reader preflight additionally rejects duplicate QA-pair IDs after normalization and explicit null IDs, preventing malformed benchmark rows from creating colliding prediction/checkpoint identities.

Exact implementation/test head 66a0e2c05a0ac3734c3424ecd1871947d6e35891 passed:
- Push CI [51219566397](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219566397): 748 tests on each of Python 3.11, 3.12, and 3.13; 71 optional-dependency skips.
- PR CI [51219574570](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219574570): same three-version matrix and test counts passed.
- MemoryAgentBench optional-environment smoke [51219574577](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219574577): passed dependency consistency, tokenizer provenance, and the full optional-dependency suite; pip check reported no broken requirements.
- CPU-PyTorch runtime [51219574517](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219574517): 92 focused tests passed.

This remains engineering evidence only. PR #4 stays draft and unmerged; no paid provider run, full benchmark generation, or full TinyLM training was started. Legal/data rights, project license, blinded human evaluation, evidence adjudication, provider budget, production security/privacy, branch protection, independent review, and owner approval remain release gates.


### Prepared QA completeness gate — 23 December 2026

Reader preflight now requires every prepared QA pair to include a non-empty list of non-empty answer aliases. The preparation pipeline already enforces question/answer alignment; this reader-side check prevents provider generation for a prepared artifact that cannot support subsequent scoring. The reader also rejects malformed Punkt resource hash types and duplicate QA-pair IDs after normalization, including integer/string collisions.

Exact head b4c34112920647827c3a64e177fde740eae0f9f5 passed:
- Push CI [51219828097](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219828097): 748 tests on each of Python 3.11, 3.12, and 3.13; 71 optional-dependency skips.
- PR CI [51219836107](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219836107): all three versions passed. The initial Python 3.11 attempt failed during isolated build dependency installation due to a transient BrokenPipeError; the failed job was rerun and passed.
- MemoryAgentBench optional-environment smoke [51219836149](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219836149): full optional-dependency suite and dependency checks passed; pip check reported no broken requirements.
- CPU-PyTorch runtime [51219836126](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219836126): 92 focused tests passed.

This is engineering validation, not release approval. PR #4 remains draft and unmerged; all owner-controlled legal, research, provider-budget, production security/privacy, branch-protection, independent-review, and approval gates remain open.


### QA identifier compatibility follow-up — 23 December 2026

The reader's prepared-row preflight now uses the same QA identifier fallback as request generation (qa_pair_id, then qa_pair_ids, then question index), and rejects malformed legacy list-valued IDs before request estimation. This prevents preflight from validating a different identity than the checkpoint writer will use.

Exact head 684919f9c7f8844d128de499ee6437e6a90eeb62 passed push and PR Python 3.11/3.12/3.13 matrices (748 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 focused tests). The MemoryAgentBench environment-smoke workflow was still pending at this checkpoint; the immediately preceding reader-validation head passed it. No provider generation or full training was performed. Release gates remain open.


## Local web interface milestone — 29 December 2026

The local-first browser interface is implemented on the separate feature branch
`feature/web-app-local-first-2026-12-27` at commit
`03a1562a9f54c4372597d771768aad0bada047eb`. It is a loopback-only,
single-operator development interface, not a production or multi-user service.
The implementation includes memory browsing and lexical search, manual memory
creation, individual memory deletion, bounded listing, request and origin
validation, accessible navigation and keyboard focus behavior, and optional
Gemini question answering guarded by server opt-in and fresh per-request
consent. The user partition is selected by server configuration, not by a
browser-supplied user ID. The interface does not provide authentication,
encryption at rest, encrypted backups, or production session security; it must
not be exposed to a LAN, public internet, proxy, tunnel, or hosted deployment.

Packaging and documentation include the `ltm-web` entry point,
`docs/LOCAL_WEB_INTERFACE.md`, and root `SECURITY.md`. The exact-head GitHub
Actions run [52401988032](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/52401988032)
passed its Python 3.11, 3.12, and 3.13 wheel-build and test jobs. This verifies
the tested engineering paths only.

This milestone does not close the broader project gates: independent research
and human evaluation, full provider-backed benchmark generation and explicit
budget approval, software-license and dataset-rights review, production
security/privacy review, verified branch protection, independent review, and
owner approval. No merge, release, deployment, full benchmark generation, or
paid provider run is authorized by this entry. Earlier dated entries in this
plan remain historical snapshots; in particular, the 19 December statement
that the remediation branch lacked a root `SECURITY.md` predates the file's
addition on this separate feature branch and should not be read as a statement
about the current feature-branch tree.


### Exact-head CI verification — 29 December 2026

The documentation checkpoint commit `1eb1b0ddecdd67eeab037a4ac37b895fc96090c7`
passed exact-head push CI in workflow run
[52404341401](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/52404341401).
The Python 3.11, 3.12, and 3.13 jobs all completed successfully, including
distributable-wheel build/install and unit-test steps. No pull-request event
run was returned for this feature-branch commit. This confirms the standard
push workflow only; it does not constitute independent review or close the
research, legal, security, governance, or production-readiness gates.

### Exact-head CI verification — 29 December 2026 (latest documentation checkpoint)

The historical-baseline clarification commit `b8fc478db39a97e8ae75ce9932800ec979e1ad1d` passed exact-head push CI in workflow run [52405383573](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/52405383573). The Python 3.11, 3.12, and 3.13 jobs all completed successfully, including distributable-wheel build/install and unit-test steps. This verifies the standard push workflow for this exact commit; it does not constitute independent review or close research, legal, security, governance, or production-readiness gates.

### Feature-branch integration boundary — 29 December 2026

A read-only GitHub compare at feature-branch head `348be51cc18db431e9f33feb7a8c35d7b418b381` found that the branch is 1,090 commits ahead of `integration/research-audit-2026-12-05` and 1,264 commits ahead of `main`, with neither target ahead of the feature branch. The integration branch head is the merge base for the first comparison. These counts show that this feature branch carries a large pre-existing history in addition to the local web-interface work; it is not a narrowly scoped web-only branch relative to either target. Do not open or retarget a pull request to either target based solely on the branch name or the local web milestone. Before proposing integration, an owner should select the intended base and an independent reviewer should inspect the full commit/file diff and ancestry. No pull request, merge, rebase, or branch rewrite was performed as part of this audit.


### Latest feature-branch verification — 29 December 2026

A subsequent read-only audit at feature-branch head
`99a8a98a46f64c25bd312303b7830d929cb50d62` confirmed the exact-head push
workflow run [52407964032](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/52407964032)
completed successfully. The Python 3.11, 3.12, and 3.13 jobs all passed both
the distributable-wheel build/install step and the unit-test step.

The refreshed compare against `integration/research-audit-2026-12-05`
reported 1,091 commits ahead and 0 behind; the compare against `main`
reported 1,265 commits ahead and 0 behind. The integration-base comparison
reported 125 changed files, 14,358 additions, and 930 deletions. These are
branch-wide comparison statistics, not a web-interface-only diff. The three
currently open pull requests checked (#1, #3, and #4) had no submitted reviews
or inline review threads in the returned GitHub review data. No pull request
was created or retargeted, and no merge, rebase, deployment, provider-backed
benchmark, or paid operation was performed.

This verification confirms the standard push CI only. It does not provide
independent code/research review, establish production security, resolve
licensing or dataset redistribution rights, or close human-evaluation and
owner-approval gates.


### Documentation checkpoint CI — 29 December 2026

The documentation update commit
`c6418d0c1771599bcd12105daa45f004e116c692` passed exact-head push CI in
workflow run [52410470661](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/52410470661).
All three Python jobs (3.11, 3.12, and 3.13) completed successfully,
including distributable-wheel build/install and unit-test steps. This closes
the pending standard-CI verification for that documentation checkpoint; it
does not change the previously stated research, independent-review, legal,
security, or production-readiness gates.
