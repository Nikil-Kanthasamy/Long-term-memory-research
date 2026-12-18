# Long-term memory research: interim technical report

**Status date:** 5 December 2026  
**Research branch:** `research/long-term-memory-starter`  
**Status:** implementation and retrieval infrastructure substantially complete; human and provider-dependent research gates remain open.

## 1. Scope and claims

This repository contains three related but distinct tracks:

1. A local-first persistent memory application built around SQLite.
2. A Gemini-backed content creation and revision workflow that uses the memory application.
3. A separate from-scratch byte/BPE Transformer experiment intended to investigate memory-conditioned generation and extractive evidence selection.

These tracks must not be collapsed into a claim that a reliable "memory model" has been trained. The hosted Gemini model performs generation in the application. The from-scratch TinyLM remains experimental and currently fails the memory-grounded free-generation quality gate.

This report distinguishes implementation tests, retrieval-only evidence, synthetic model diagnostics, and human evaluation. None is a substitute for the others.

## 2. Application architecture

### Persistent memory

- SQLite stores user-scoped conversation turns and derived memories.
- Memories retain source-turn lineage and temporal/supersession relationships so corrections do not silently erase history.
- Retrieval combines lexical/BM25 search with optional semantic retrieval and rank fusion.
- Current-state questions can avoid superseded facts; explicit historical questions can recover earlier versions.
- Memory-only deletion is distinct from source erasure. Whole-user deletion operates transactionally on the live database; backups, exports, provider data, and external copies require separate retention handling.

### Content workflow

- Hosted Gemini REST generation supports content creation, revision, and advisory editorial review across multiple formats.
- Retrieved memory and draft content are treated as untrusted data in prompts.
- Provider error messages are sanitized, and a no-memory path supports controlled comparison.
- The workflow is not a fine-tuned local content model.

### TinyLM research track

- A small from-scratch byte/BPE Transformer, causal-copy variants, and extractive span-selection heads are trained separately from the application.
- Its results are negative for free-generation exact answer accuracy; see [TinyLM Experiment Results](TINY_LM_EXPERIMENT_RESULTS.md).
- Do not make TinyLM the default generator or claim that the local model provides reliable memory-grounded answers.

## 3. Privacy and data lifecycle

Implemented controls include user-scoped source lineage, explicit forget/forget-turn/forget-user semantics, SQLite backup/restore, private local artifact writes, prompt-injection boundaries, and a documented retention inventory.

Important limits remain:

- File mode 0600 on supported POSIX systems is not encryption.
- SQLite secure-delete settings are not a guarantee of physical erasure on SSDs, snapshots, backups, or external copies.
- Whole-user deletion applies to the live database; backups, exports, generated drafts, benchmark artifacts, and provider-side retention are separate.
- CI benchmark workflows publish aggregate-only reports. Raw datasets, dialogue text, question-level/per-case rows, generated answers, and model checkpoints are excluded from public artifacts. The sanitizer is defense in depth and report schemas still require review.

See [Privacy and Security Threat Model](PRIVACY_SECURITY_THREAT_MODEL.md) and [Data Retention Inventory](DATA_RETENTION_INVENTORY.md).

## 4. Reproducibility and test evidence

- The core package builds as a wheel and exposes the `ltm` CLI.
- Standard CI builds and installs the wheel and runs 327 tests on Python 3.11, 3.12, and 3.13; 56 optional PyTorch tests are skipped in this minimal environment.
- Optional MemoryAgentBench dependencies are isolated in the `memoryagentbench` extra.
- GitHub Actions are pinned to release commit SHAs, with Dependabot monitoring GitHub Actions and Python dependencies.
- MemoryAgentBench exports and prepared JSONL are linked through sidecar manifests, dataset revision, file hashes, exporter/preparer fingerprints, tokenizer versions, NLTK resource hashes, and explicit chunking protocol.
- Reader manifests record Python/runtime, tokenizer, model, endpoint, generation limits, timeout, prompts, and retrieval protocol. Scoring and cross-run comparison fail closed on provenance mismatches.

See [MemoryAgentBench Reproducibility](MEMORYAGENTBENCH_REPRODUCIBILITY.md).

## 5. Retrieval-only evaluation

LongMemEval S, LoCoMo, and PRAGMA retrieval-only evaluations have completed. The main findings are:

- **LongMemEval S:** session BM25 hit@1 0.870 and hit@5 0.914 on 470 answerable questions; turn BM25 hit@10 0.849 on 470 answerable questions over 231,595 turns.
- **LoCoMo:** turn BM25 hit@10 0.536 across 1,531 eligible questions and 10 conversation clusters. Broad stopword removal improved hit@10 by 4.18 percentage points, but the evidence is based on only 10 independent clusters.
- **PRAGMA:** session BM25 hit@10 0.995 across 400 questions/100 users. BM25+Jaccard RRF improved paired recall@10 by 9.05 percentage points and MRR by 4.66 points in user-cluster bootstrap analysis.

These results are task-specific retrieval evidence, not answer accuracy. BM25 remains the default; no global retriever change is justified by the current cross-dataset evidence. A separate 500-question full-session LongMemEval diagnostic in [TinyLM run 47463286623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286623) measured BM25 question hit@1 0.862, hit@5 0.968, hit@10 0.982, and MRR 0.906; lexical Jaccard was substantially lower. This distinct protocol is documented separately and does not supersede the 470-answerable-question result.

See [Retrieval Evaluation Results](RETRIEVAL_EVALUATION_RESULTS.md).

## 6. MemoryAgentBench status

The pinned dataset export, preparation, structural audit, and candidate-blind EventQA lexical diagnostic have completed. Accurate_Retrieval contains 22 source rows / 2,000 questions in total; 7 non-primary rows (500 LongMemEval/RULER questions) are excluded from this reader scope, leaving 15 primary EventQA context groups / 1,500 questions. Conflict_Resolution contains 8 FactConsolidation groups / 800 questions. Structural audit warnings: none.

The EventQA lexical diagnostic uses the aligned `previous_event` field rather than multiple-choice candidate text. Literal answer-alias containment is still not semantic recall or answer accuracy.

A full-scope no-call preflight for all four reader conditions is running in [CI run 47462688906](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47462688906). It is capped at one request, makes no Gemini calls, and reports GPT-4o-mini proxy input-token estimates and output-token caps. The extracted-memory prompt estimate uses a full-context fallback because extraction is not performed during preflight; no provider price estimate is available.

**No full MemoryAgentBench reader generation or paid provider benchmark has been run.** It requires review of the preflight and explicit budget approval, followed by a frozen experiment protocol.

## 7. Human evaluation status

A blinded content-rating rubric, reviewer packet workflow, inter-rater agreement, matched-case bootstrap analysis, and separate adjudication process are implemented. However, **no human content ratings have been collected**.

Evidence-level retrieval claims also require blinded evidence annotations from at least two independent reviewers and adjudication. Until then, do not claim evidence-grounded answer quality from retrieval-only metrics.

## 8. Remaining release gates

1. Review the full-scope MemoryAgentBench preflight and approve a provider budget before any Gemini generation.
2. Freeze model ID, prompts, temperature, output limits, retrieval settings, dataset revision, scoring, and analysis before the answer-generation run.
3. Collect blinded content ratings and evidence annotations with independent reviewers.
4. Resolve the TinyLM CPU dependency environment into a lockfile before publishing weights; current TinyLM results do not meet the answer-quality gate.
5. Complete external install walkthrough, deployment-specific secrets/configuration review, dataset-license review, and final security review.
6. Complete the [third-party dataset license review](THIRD_PARTY_DATASET_NOTICES.md), especially the non-commercial LoCoMo/PRAGMA restrictions and MemoryAgentBench source-passage provenance.
7. Choose and add a repository software license; no project-level `LICENSE` file is currently present.
8. Obtain explicit approval before merging the research branch into `main`.

## 9. Setup

Use Python 3.11–3.13:

    python -m pip install -e .
    python -m unittest discover -s tests -v

For MemoryAgentBench preparation and preflight:

    python -m pip install -e '.[memoryagentbench]'
    python scripts/export_memoryagentbench.py --help
    python scripts/prepare_memoryagentbench.py --help
    python scripts/run_memoryagentbench_reader.py --help

A real reader run requires a configured Gemini API key and can incur provider charges. Do not run it without explicit budget approval.


## Technical remediation addendum — 18 December 2026

The research findings and human-evaluation status above remain unchanged; this addendum updates the engineering/reproducibility status only. Since the 5 December report, the remediation branch has added regression-tested validation across MemoryAgentBench export, preparation, scoring, reader checkpoint/resume, evidence and lexical evaluation, annotation agreement, LoCoMo/PRAGMA retrieval construction, and LongMemEval session/turn/span retrieval builders. The latest 18 December implementation checkpoint is recorded in [Repository Assessment Follow-up](REPOSITORY_ASSESSMENT_FOLLOWUP_2026-12-15.md) and [Project Completion Plan](PROJECT_COMPLETION_PLAN.md).

The latest reviewed PR head at this addendum was `e56cf39f2efd893fa510a54138ec5d4378449760`. Its pull-request Python 3.11/3.12/3.13 matrix and optional TinyLM CPU/PyTorch runtime passed. The push-triggered Python 3.13 job remained queued at the time of the check; Python 3.11 and 3.12 passed. This is automated regression evidence, not independent review or release approval. PR #4 remains open, draft, and unmerged.

No new benchmark answer-generation, provider-paid run, full TinyLM training, blinded human content rating, or independent evidence annotation is claimed by this engineering addendum. Dataset rights/legal review, software license selection, administrator confirmation of branch protection, deployment-specific security review, independent human review, and owner approval remain outstanding. Do not interpret the engineering fixes as resolving those gates.


### Engineering addendum — 19 December 2026

Subsequent to the 18 December checkpoint, the MemoryAgentBench lexical answer-alias diagnostic was tightened to require complete normalized token sequences rather than arbitrary substrings, preventing false positives such as `ann` matching `annual`. The annotation-agreement direct API now validates all three top-level collection arguments (prepared rows and both annotator files) before iteration. Both changes have targeted regression tests and are documented in the repository assessment follow-up.

At reviewed code/documentation head `00d2f9b7bc64ea0309056f0f4a3f805501234ccc`, push and pull-request Python unit-test matrices passed on Python 3.11, 3.12, and 3.13; the optional TinyLM CPU/PyTorch runtime check also passed. The preceding implementation head `56f3a3c596709197a76be793feb737b3aac45751` independently passed push and PR unit-test matrices. These are automated CI results only. PR #4 remains open, draft, and unmerged; no independent submitted reviews or review comments were present at the latest check.

The engineering status does not change scientific or release readiness. No blinded human content ratings or independent evidence annotations have been collected; no full provider-backed MemoryAgentBench generation, paid benchmark, or full training run is claimed. Dataset/source rights review, project license selection, deployment/security review, administrator verification of branch protection, independent human review, and explicit owner approval remain open.

### Engineering addendum — 19 December 2026 (TinyLM generation validation)

The TinyLM generation API now rejects invalid sampling controls before decoding: negative, fractional, boolean, or string token limits/top-k values are rejected; temperature must be finite and positive. Regression tests include NaN and infinite temperatures. Implementation/test head: `d702d148632a8e106aa06363cb69c3020215948f`; exact-head CI remains pending. This engineering hardening does not change the model's experimental status or establish benchmark performance.

### Engineering addendum — 19 December 2026 (TinyLM generation inputs)

Additional generation-boundary checks now reject empty or malformed input tensors, unsupported dtypes, token IDs outside the configured vocabulary, and invalid stop-token sequences. These are input-integrity safeguards only; they do not imply any change in the experimental model's measured capability. Implementation/test head: `89189d41c511504c357a802a78fda35bffc990c7`; exact-head CI pending.

### Engineering addendum — 19 December 2026 (retrieval cutoff)

The offline retrieval-ranking API now rejects invalid `k` cutoffs before scoring, including negative, zero, boolean, fractional, and string values. This avoids silently misleading metric calculations from Python negative slicing. Regression tests cover direct scoring and empty evaluation sets. Implementation/test head: `91f423528862b5e0d778968a4d4083dd66c0d3cc`; exact-head CI pending.

### CI verification addendum — 19 December 2026

The implementation/test head `e9c7c5f4039467791b6696b9cc29ee20c369d9b7` passed push unit tests ([50364110796](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364110796)) and PR unit tests ([50364114579](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364114579)) on Python 3.11, 3.12, and 3.13. The optional TinyLM CPU/PyTorch runtime ([50364114588](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364114588)) also passed. These results are automated regression evidence only and do not establish scientific performance, independent review, or release readiness.

### Engineering addendum — 19 December 2026 (comparison metadata)

The comparison-report compatibility validator now checks condition metadata container shapes and key types before attempting iteration or sorting. The added tests ensure malformed condition lists/objects and coverage keys fail with domain-specific validation errors rather than incidental Python exceptions. Implementation/test head: `f05a95bcfdb514df3ee77368508568c5ad6b9f6a`; exact-head CI pending. This is defensive artifact validation, not a change in benchmark findings.

### CI verification addendum — report-comparison validation

The implementation/test head `f05a95bcfdb514df3ee77368508568c5ad6b9f6a` passed push unit tests ([50364896799](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364896799)) and PR unit tests ([50364902586](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364902586)) on Python 3.11, 3.12 and 3.13. The optional TinyLM CPU/PyTorch runtime ([50364902638](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364902638)) also passed. This is regression-test evidence only and does not change the research conclusions or experimental status.


Engineering validation update — 19 December 2026: the MemoryAgentBench BM25 ranking helper now enforces a positive-integer cutoff, with regression tests. Exact implementation/test head `17e4497c5f5bbbd286cb133467e08a96e41e4c15` and subsequent documentation checkpoint `b1e57e1768899eb76c2b527ee2ebabc6574253b6` passed standard CI on Python 3.11/3.12/3.13 (695 tests per version; 71 optional-dependency skips) and the CPU-PyTorch runtime suite (92 tests). This is software validation only; no new benchmark outcomes or human-evaluation claims are implied.


Engineering validation update — 19 December 2026: content-generation and blinded content-evaluation APIs now enforce positive-integer retrieval cutoffs and reject invalid values without invoking callbacks or creating output artifacts. Exact-head `f6fde74eed169b088097259477022f076f9b7a03` passed push and PR Python 3.11/3.12/3.13 suites (697 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime tests (92 focused tests). This is software validation only and does not represent human-rating or benchmark-result evidence.


Engineering validation update — 19 December 2026: content-evaluation input schema validation passed exact-head CI at `37be991841cb262d9085216754acb20e9302831e`: push and PR Python 3.11/3.12/3.13 suites (698 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime suite (92 tests). Malformed case collections and non-string/empty topics are rejected before output or external callbacks. No new research outcomes or human-rating evidence are implied.


Engineering validation update — 19 December 2026: malformed content-evaluation manifest rows are now rejected with a clear `ValueError`. Exact head `7d3535ffd29f6ac1c1f787c812b5d947a69668d1` passed push and PR Python 3.11/3.12/3.13 suites (699 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). The prior failed run was caused by a newline-escaping defect in the test fixture and was corrected before successful reruns. No human-rating outcomes or research improvements are asserted.


### Engineering addendum — 19 December 2026 (content API boundary validation)

Content creation now rejects malformed topic and format inputs before retrieval; content revision and editorial review reject non-string/empty inputs before generation. Regression tests cover invalid input values and no-side-effect behavior. Exact-head `26151760ef3b572cd655a12f3bc199a3bbba46e9` passed push and PR Python 3.11/3.12/3.13 suites (704 tests per version; 71 optional-dependency skips) and the CPU-PyTorch runtime suite (92 tests). This is software validation only and does not imply improved generated-content quality or new research findings.


### Engineering addendum — 19 December 2026 (conversation-ingestion validation)

The memory-ingestion entry points now reject null, non-text, empty, and whitespace-only conversation inputs before persistence or provider generation. Exact-head `f9794464b91cb780faa04e8f85d3d7fc7de98c99` passed push and PR Python 3.11/3.12/3.13 suites (706 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). This verifies input-boundary behavior only and does not establish research or benchmark outcomes.


### Engineering addendum — 19 December 2026 (Gemini response validation)

The Gemini client now fails closed on malformed candidate/content/parts structures and non-text or empty generated content, with sanitized errors and regression tests. Exact-head `310761e1479ba6e4fb30048ac69f20fff412faf6` passed push and PR Python 3.11/3.12/3.13 suites (707 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). This is defensive provider-client validation; no new research outcomes or provider-backed benchmark runs are claimed.


### Engineering addendum — 19 December 2026 (user-scope validation)

The SQLite store now requires non-blank string user IDs across user-scoped operations and rejects invalid raw-turn text; the memory API checks user scope before provider work. Exact-head `ad005d3027aa7b96bfd8f8a380990c5b3129c5f2` passed push and PR Python 3.11/3.12/3.13 suites (711 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). These are local input-partition regression tests, not a substitute for deployment authorization or privacy review.


### Engineering addendum — 19 December 2026 (Gemini request-input validation)

The Gemini client now rejects malformed/blank prompts and system instructions before network access, with regression tests for no-call behavior. Exact-head `f5f2afa9d53c18d0f4793c6e6dfbb2d1e46804ae` passed push and PR Python 3.11/3.12/3.13 suites (712 tests per version; 71 optional-dependency skips) and CPU-PyTorch runtime (92 tests). This is request-boundary hardening only; no provider-backed benchmark run or new research result is claimed.
