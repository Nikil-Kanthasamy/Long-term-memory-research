# Repository assessment follow-up — 15 December 2026

## Scope and status

- Repository: `Nikil-Kanthasamy/Long-term-memory-research`
- Working branch: `fix/repository-assessment-remediation`
- Pull request: [#4](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/pull/4)
- Exact reviewed head: `6c072c7512840ef397df84171303983f3e1ae2fc`
- PR #4 remains open, draft, and unmerged. This follow-up does not authorize merge, release, paid benchmark generation, or changes to branch protection.

This is a focused continuation of the repository assessment, not a declaration that the project is complete or production-ready.

## LongMemEval benchmark integrity

The official LongMemEval schema includes `question_date`, `haystack_dates`, `haystack_session_ids`, `haystack_sessions`, turn-level `has_answer` labels, and session-level `answer_session_ids`.

The session, turn, and oracle-span builders now enforce the following:

1. `question_date` is present and parseable; each session has exactly one non-empty, parseable date aligned with its session ID and content.
2. Supported documented date forms include weekday-decorated LongMemEval timestamps and ISO-8601 values. Comparisons are normalized to UTC.
3. A haystack session dated after its question is rejected. Histories need not be sorted, preserving support for the official unsorted oracle variant.
4. The set of sessions containing turns labeled `has_answer=true` must exactly match `answer_session_ids`.
5. A present `has_answer` field must be boolean. A turn marked true must have non-empty string content.
6. The session builder accepts the official `answer_session_ids` field rather than a generic `evidence` fallback.
7. Generated session/turn cases retain the question timestamp and the aligned session timestamps where applicable.

Regression coverage exercises missing and misaligned date arrays, malformed dates, same-day future evidence, weekday and ISO-8601 parsing, unsorted histories, cross-level evidence-label mismatches, malformed labels, and empty labeled evidence content.

## LoCoMo benchmark integrity

The LoCoMo builder now:

- Rejects malformed `session_N` values, non-positive session numbers, and duplicate numeric session numbers (including aliases such as `session_01` and `session_1`).
- Requires a non-empty timestamp string for each session.
- Rejects non-object turns, blank/non-string turn text, invalid dialog IDs, and missing/blank speakers instead of silently dropping malformed dialogue.
- Records each turn's zero-based index within its own session, not a conversation-global index.
- Accepts only the official QA categories 1–5.
- Requires non-adversarial QA answers to be non-empty strings.
- Retains the earlier duplicate dialog-ID and complete evidence-ID checks.

## Exact-head verification

For exact head `6c072c7512840ef397df84171303983f3e1ae2fc`:

- [Standard push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49467402820): passed on Python 3.11, 3.12, and 3.13; 579 tests per version.
- [Standard PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49467407895): passed on Python 3.11, 3.12, and 3.13; 579 tests per version.
- [CPU-PyTorch runtime workflow](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49467407945): passed, including focused TinyLM joint-span and PyTorch-backed secure-I/O runtime tests.

The standard suite still skips optional PyTorch-dependent tests when PyTorch is absent. The dedicated CPU-PyTorch workflow covers selected runtime paths; it is not a full TinyLM training run.

## Limits and remaining release gates

- The full pinned LongMemEval corpus was not downloaded or re-evaluated as part of this code-only remediation. Tests use deterministic fixtures; the schema and date rules were checked against the official published format.
- No paid/provider-backed benchmark generation or full TinyLM training was run.
- Human content ratings and independent MemoryAgentBench evidence annotation/adjudication remain outstanding.
- Project license selection and third-party dataset/source-rights review remain unresolved.
- Deployment security/privacy review, external installation/deployment validation, deletion/backup operational guarantees, verified branch-protection/ruleset configuration, independent PR review, and owner approval remain outstanding.
- The repository's earlier branch-protection inspection reported `main` and the integration base as unprotected. Required checks and review rules must be configured and verified by the owner before merge.
- TinyLM remains an experimental research prototype, not an approved default generator.

Green CI demonstrates regression-suite health only. It does not establish benchmark quality, human validity, legal rights, deployment security, or release readiness.


## Subsequent continuation — 16 December 2026

The original review above was performed at `6c072c7512840ef397df84171303983f3e1ae2fc`. The remediation branch subsequently advanced; the latest inspected PR #4 head is `9cd90faafed83ab19a7fdf3826b2d716716877b4`. The following checks were independently re-read from GitHub Actions for that exact commit:

- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49468195845): completed successfully.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49468203048): completed successfully.
- [CPU-PyTorch runtime tests](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49468202996): completed successfully; 89 focused runtime tests.

The standard workflows exercised Python 3.11, 3.12, and 3.13 with 580 tests per version. This confirms the repository's recorded exact-head verification, not a fresh benchmark run or a production-readiness assessment. No source-code changes or benchmark generation were performed in this continuation.

A packaging workflow review also confirms that CI builds a wheel, installs it without optional dependencies, invokes the installed `ltm --help` from outside the checkout, and then runs the test suite. Optional PyTorch runtime coverage is kept in a separate CPU-only workflow. These checks reduce packaging and dependency-boundary risk but do not replace testing on supported deployment hosts.

### Exact-head verification and workflow audit — 16 December 2026

The assessment follow-up itself was updated at commit `f297cdaa02ef93aea6a02d3ee30892bad2e2c50b`. Its exact-head checks were re-read from GitHub Actions:

- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49693875417): passed; wheel build/install, installed `ltm --help` smoke test, and unit suite on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49693885146): passed on Python 3.11, 3.12, and 3.13.
- [CPU-PyTorch runtime tests](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49693885176): passed; 89 tests across TinyLM, evaluation utilities, span-copy, boundary-span, joint-span, and secure-I/O modules.

A further workflow review found that the MemoryAgentBench audit job has read-only repository permissions, pins its dataset revision, sets a one-request preflight cap, and uploads aggregate JSON reports rather than raw benchmark exports. The LongMemEval, LoCoMo, and PRAGMA retrieval workflows similarly upload sanitized aggregate reports; the PRAGMA workflow records the resolved immutable dataset revision and license-file hash. These workflow controls do not substitute for a separate legal review of dataset terms or validation of benchmark results.

The TinyLM WikiText-2 pilot is manually dispatched, CPU-only, and limited to 100 training steps; it uploads the training log and corpus provenance, not the checkpoint or generated chat transcript. It was inspected but not run as part of this assessment.

No full benchmark corpus evaluation, provider-backed generation, or full model training was started. PR #4 remains draft/open/unmerged, and the previously listed legal, human-evaluation, security, branch-protection, independent-review, and owner-approval gates remain open.
 
### Governance and scientific-interpretation review — 16 December 2026

The current PR #4 review endpoint returned no submitted reviews, and the repository rulesets endpoint returned an empty list. The GitHub integration could not read the branch-protection endpoint (HTTP 403), so branch protection and required-review/check enforcement are not independently verified by this pass. Do not treat successful CI as a required merge gate until repository-owner settings are confirmed directly in GitHub.

The privacy threat model accurately records important limits: no encryption at rest or encrypted backup format, no formal penetration test/external security audit, no deployment-specific multi-tenant review, and no guarantee of provider-side deletion. The forget-user command purges the selected user's live SQLite rows only; backups, exports, snapshots, logs, sync copies, and provider records require separate handling.

The benchmark protocols also disclose a substantive research limitation: MemoryAgentBench Conflict_Resolution temporal roles are validated but not used to score current-state versus history-question retrieval. The evidence scorer explicitly labels this analysis as not implemented. Evidence retrieval metrics must therefore not be presented as temporal correctness or answer accuracy. Its annotation protocol calls for independent blinded annotators, adjudication, and context-grouped uncertainty estimates; those steps still require completed human work and documented results before strong benchmark claims.

The MemoryAgentBench reproducibility guide estimates a large provider request/token envelope and explicitly requires budget approval before generation. This review did not invoke provider generation or run the benchmark. The pinned dataset metadata and notices are a starting inventory, not a legal opinion or complete chain-of-title determination; in particular, embedded MemoryAgentBench source passages require independent rights review, and LoCoMo/PRAGMA carry non-commercial restrictions in the documented terms.

**Governance status:** no independent PR review is recorded; rulesets are absent; branch protection could not be confirmed through the available API; repository software license selection and dataset-rights review remain owner/legal decisions. PR #4 remains draft and unmerged.


### Full TinyLM training workflow approval gate — 16 December 2026

A workflow-trigger audit found that `.github/workflows/tiny-lm-tests.yml` combined regression checks with long CPU training/evaluation jobs and was configured to run automatically on pushes to the research and integration branches when selected TinyLM files changed. Several of those files are part of PR #4. Integrating the branch could therefore have launched full model training without a separate explicit training decision.

The workflow now retains only its `workflow_dispatch` trigger and requires the explicit boolean input `confirm_full_training=true` before its job can run. Standard unit CI and the targeted CPU-PyTorch runtime workflow remain the automated regression gates; the long training/evaluation workflow requires a deliberate manual dispatch plus confirmation. This change does not run training, download a corpus, or consume provider budget.

Workflow change commits: `f665b9a6f90a076cc7825900119b1624e689d75f` (remove automatic push trigger) and `f6f8f30f3a26d15daf469f15d54b6ff1cad1cad4` (require explicit confirmation). Exact-head CI for the subsequent documentation commit is required before this workflow-gating change is considered verified. The manual workflow remains available and should only be dispatched after the owner approves the training scope and resource budget.


The gate change was present on exact PR head `4772ea729ed1ad36e4989e63bd734661819d7740`. Its [standard CI run](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49695354788) completed successfully on Python 3.11, 3.12, and 3.13, with 580 tests passing per version. GitHub reports the edited manual workflow as active. The CPU-PyTorch runtime workflow was not triggered by these workflow/documentation-only changes; no training job was dispatched.


### TinyLM training provenance coverage — 16 December 2026

A follow-up audit found that the initial randomly initialized TinyLM trainer recorded runtime provenance, but the supervised fine-tuning, joint-span, boundary-span, and span-copy trainers recorded only selected run parameters and input fingerprints. Their checkpoint metadata now also captures Python/PyTorch/CUDA runtime details, deterministic/cuDNN settings, thread count, and the SHA-256 of the exact training script. The shared provenance helper does not import PyTorch, preserving the repository's optional-dependency behavior.

The multi-seed sweep summary now records its steps, batch size, and device in addition to seeds and input fingerprints. Both sweep summaries record the orchestration script SHA-256. The per-run checkpoints retain their own training-script hash and runtime metadata.

The regression test statically checks all four fine-tuning trainers for runtime and script provenance fields without importing PyTorch. The standard and CPU-PyTorch CI workflows are running against the current PR head; record their final conclusions only after those exact-head runs complete. No model training or benchmark generation was run as part of this audit.


### Multi-seed sweep learning-rate provenance — 16 December 2026

The joint-span multi-seed runner previously relied on the child trainer's default learning rate without exposing or recording it in the sweep-level summary. The runner now accepts a finite positive `--learning-rate` (defaulting to the trainer's current value), passes it explicitly to every seed run, and records it in the summary alongside steps, batch size, device, input fingerprints, and sweep-script hash. Regression tests verify non-finite values are rejected before output creation and that the setting is passed and recorded.

Standard CI passed on Python 3.11, 3.12, and 3.13 at commit `7f48a31aa00e805deec218716cf089839ae8379a`. The CPU-PyTorch runtime workflow for the preceding source-code commit `343dd4d2c440ef8a93047f4f08fd8f8a6583335a` was still running at the time of this note; the change at `7f48a31` adds tests only. No training or benchmark run was launched.


### MemoryAgentBench streaming export — 16 December 2026

The exporter previously joined every serialized row into one in-memory string before writing the JSONL artifact. It now passes a generator of serialized rows to `write_private_text_chunks`, which writes incrementally to a same-directory private temporary file, fsyncs it, and publishes atomically. The writer retains explicit overwrite/no-clobber behavior and removes its temporary file if serialization or writing fails. Tests cover incremental consumption, no-clobber preservation, and cleanup/preservation on a failed chunk stream.

The JSONL and manifest remain two separately published files; filesystem atomicity across both files is not claimed. Consumers should validate the manifest's JSONL SHA-256 before using an export, especially after an interrupted export. No benchmark split was downloaded or exported during this change.

## MemoryAgentBench export-pair verification follow-up — 2026-12-16

- Added `verify_export_manifest()` to fail closed when an exported JSONL file is missing, unreadable, has a digest mismatch, or has a row count inconsistent with its manifest. The verifier also checks the manifest schema version and artifact type.
- Added regression coverage for a valid export, a modified JSONL payload, and a missing JSONL artifact.
- JSONL and manifest publication still consists of two separate atomic replacements; this is not a multi-file transaction. Consumers that need provenance assurance must verify the pair before use. A failed overwrite can leave a stale pair, which the verifier detects.
- Standard CI passed on exact head `8ca3866ba5e67d5de1c97168cc769844b942ca2b`: Python 3.11/3.12/3.13, run [49700605322](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49700605322).
- PR CI passed on the same exact head, run [49700613012](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49700613012).
- CPU-PyTorch runtime CI passed on the same exact head, run [49700612946](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49700612946).
- Evidence retrieval scoring review found no basis to relabel its aggregate metrics as answer accuracy or temporal correctness. Conflict_Resolution temporal roles remain schema-validated but intentionally unscored; the report explicitly discloses this limitation. Independent blinded annotation and adjudication remain outstanding.

## MemoryAgentBench preparation memory-efficiency follow-up — 2026-12-16

- Audited the preparation stage after fixing streaming hashes in the raw exporter. Found that `scripts/prepare_memoryagentbench.py` still used `Path.read_bytes()` for SHA-256 and materialized the complete prepared JSONL string before writing.
- Changed file hashing to 1 MiB streaming reads, including tokenizer-resource directory members, and changed prepared JSONL output to the existing private atomic chunk writer.
- Added a regression test hashing a 1.3 MB fixture and comparing with the standard SHA-256 digest.
- This reduces duplicate memory use during preparation and hashing; the current preparation algorithm still retains parsed source rows and prepared records in memory. A full streaming transformation would require a broader change to preserve validation and manifest counts.
- Changes are on the active remediation branch; CI status for the newest code commit is pending and must be checked before treating it as verified.

## MemoryAgentBench prepared-artifact verification — 2026-12-16

- The resumable reader already verified the prepared JSONL against its adjacent provenance manifest, but the separate evidence evaluator accepted the prepared JSONL without verifying that manifest. This allowed accidental or post-preparation edits to alter the evidence-scoring input without being detected by that entry point.
- Added fail-closed prepared-manifest verification to the evidence evaluator, including artifact/schema identity, streamed JSONL SHA-256, source provenance digest formats, and prepared context/question counts.
- Added tests for a valid manifest, modified prepared JSONL, and a missing manifest.
- This is integrity checking against accidental/stale artifact changes, not a cryptographic signature or proof of trusted authorship: a party able to modify both the JSONL and manifest can recompute the digest. Keep the prepared data and manifests in the same trusted local workspace.
- The preceding streaming preparation change passed all three standard CI Python jobs (3.11, 3.12, 3.13) in run 49701303949. The evidence-evaluator verification change is on the current branch; its new CI run is pending.


## Prepared-manifest count validation hardening — 2026-12-16

- Follow-up inspection found that the evaluator's manifest-count comparison called `row.get(...)` before validating each prepared JSONL row. A malformed top-level row could therefore raise an incidental `AttributeError` or `TypeError` instead of a controlled validation error.
- Added a dedicated count-validation helper that requires the prepared payload to be a list, every context row to be an object, and each `qa_pairs` field to be a list before counting.
- Manifest context/question counts must now be non-negative integers (booleans are explicitly rejected) and must match the validated payload counts.
- Added regression coverage for non-object rows, malformed `qa_pairs`, and valid counts.
- Source change commit: `a8c5fb64eef4ac1005675bcc093bce2fdfb7e79e`; test commit: `b596a15cb7d1c629507bd9d2b029fe5b2ecf323c`.
- Standard CI must be checked for the latest PR head before this change is considered verified. No benchmark data, provider generation, or training was run.


## Raw export-manifest validation hardening — 2026-12-16

- Tightened the preparation-stage source export manifest checks: schema version and row count reject booleans (which Python otherwise treats as integers), dataset identifiers/revisions must be trimmed non-empty strings, and the JSONL digest must be a lowercase 64-character SHA-256 value before it is compared with the streamed source hash.
- Missing/unreadable source JSONL now produces a controlled validation error.
- Added regressions for boolean schema-version and row-count fields. This closes a type-coercion edge at the preparation boundary; it does not authenticate the manifest or make the JSONL/manifest pair atomic.
- Code commit: `3ca79923b8213a0bba9ef18748c0452ce79c6e85`; tests commit: `5daaa0cff61a8bd3a9be5aad74598fcf1b11cb12`.
- CI for the latest PR head must complete before considering this change verified. No benchmark dataset was downloaded or processed.


## Export-verifier type strictness — 2026-12-16

- Applied the same strict manifest typing to the standalone raw-export verifier. It now rejects boolean/non-integer schema versions and row counts, negative row counts, and blank dataset/split identity fields before hashing or accepting the JSONL.
- Added a regression that mutates an otherwise valid export manifest with boolean schema-version and row-count values and confirms fail-closed behavior.
- Code commit: `a6b0d402f6cac75e56be45728ec162f63a03b377`; test commit: `fd3fb7be370e3a977c880c38a6124cbfb3081bbf`.
- This is schema/integrity validation, not a signature. The JSONL and manifest remain separately published files and both can be rewritten by a party with write access.
- CI for the resulting PR head is pending; no benchmark corpus was downloaded, exported, or scored.


## Prepared-reader manifest type checks — 2026-12-16

- The resumable MemoryAgentBench reader's prepared-manifest loader now rejects boolean/non-integer schema versions, whitespace-padded dataset identity fields, and boolean/non-positive chunk-size values. Unicode decode failures are normalized to a controlled unreadable-manifest error.
- Added regression tests for boolean schema version and boolean chunk size. This aligns the reader with the stricter evidence evaluator and source-preparation checks.
- Code commit: `71b64228307fa8b4de86ff979cd1796e1cef65a0`; test commit: `5866312042f5d963638b8ef254fd43caa6d8180a`.
- CI for the latest PR head remains to be checked. No benchmark/provider run was started.


## Evidence-evaluator manifest schema strictness — 2026-12-16

- Aligned the evidence evaluator's prepared-manifest validation with the preparation and reader paths: boolean schema versions are rejected, and dataset identity fields must be trimmed non-empty strings.
- Added regressions for boolean schema version and whitespace-padded dataset ID.
- Code commit: `bae9fd6beceaa8159d40223c132da247a9b297cb`; test commit: `6792fbdf6a9404d0d908f822fbf08719aadcba76`.
- This remains consistency/integrity validation, not cryptographic authenticity. Exact-head CI is pending.


## Export-manifest parser boundary — 2026-12-16

- Final preparation-boundary review found that the raw export manifest loader rejected booleans but still accepted a JSON floating-point schema value such as `1.0`, because Python compares it equal to integer `1`. It now requires an actual integer schema version.
- Invalid UTF-8 in the manifest is now normalized to the same controlled unreadable-manifest error as missing or malformed JSON.
- Added a regression test for the floating-point schema version case.
- Code commit: `8c4b5a4d94a404032cf3b1745b0341f961e34e48`; test commit: `2a30d2a35851723cb571033c39483a504a0365ad`.
- Exact-head CI is pending. No source benchmark data was downloaded or processed.


## Benchmark JSONL decoding hardening — 2026-12-16

- Preparation and evidence-evaluation JSONL readers now convert invalid UTF-8 into explicit line-numbered validation errors rather than leaking a decoder exception. Added regression tests to both readers.
- The preceding raw-export manifest parser hardening passed all three standard CI jobs (Python 3.11/3.12/3.13), run [49702805397](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49702805397).
- JSONL decoding code commits: `c8e42dd60ebf058bafdc222ff9fed0138382e9bb`, `d4321e7f5a90cd7ced6ceae57b104d3a689e94af`; regression test commits: `6cd83ab3dd9a5cdd3005fa1767021316203c0877`, `1bb4649d000f4c70d7049e71c1cdbdb76bb3f71d`.
- CI for the current head remains pending. No benchmark corpus or provider-backed work was run.


### UTF-8 regression-fixture correction

- First CI attempt for the JSONL UTF-8 tests failed because the test fixtures contained literal backslash escape characters instead of actual newline and invalid-byte boundaries; the production readers were not the cause.
- Corrected both fixture byte strings so the invalid byte is on a subsequent JSONL line. The failed run was [49702890241](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49702890241); rerun status for the corrected fixtures is pending.
- Fixture corrections: `88867333a61faf0170ac3d0a82d443ebdd904e0c`, `806df9bf306f2099b414e1c472c7c972770d25cf`.


### JSONL decoder correction after CI

- The first corrected-fixture CI run exposed a production-reader issue: UTF-8 decoding errors are raised while the text iterator fetches the next line, before the loop body can catch them. The initial inner exception handlers therefore did not normalize the exception.
- Both JSONL readers now iterate over binary lines and decode each line explicitly, preserving the line number in the validation error. This is the actual production fix; the earlier CI failure was not merely a fixture issue.
- Code commits: `c45dba659dd3df51e5d62aa50cf8a26ae7ca9d0d`, `b31782ffad9110420aa8612a5e23c22cec4bfed2`. Exact-head CI pending.


## Consistent UTF-8 handling across benchmark utilities — 2026-12-16

- Extended the byte-by-byte JSONL decoding boundary to the remaining MemoryAgentBench audit, question-type audit, lexical-coverage, reader-resume, and scoring loaders. Invalid UTF-8 now reports the affected input line rather than leaking a decoder exception from text iteration.
- The preparation and evidence readers' implementation is already covered by dedicated malformed-byte regression tests. The broader utility-loader consistency changes are subject to the current standard CI run.
- No benchmark data was downloaded, scored, or sent to a provider.


## Exact-head checkpoint and artifact-publication workflow review — 2026-12-17

The remediation branch was rechecked at exact PR head `e09962bce48c4dd433327b46ca74aadcba0ff961`.

- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49947833570): passed on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49947840026): passed on Python 3.11, 3.12, and 3.13.
- [CPU-PyTorch runtime tests](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49947839907): passed.

The sanitizer review confirmed that retained report structures, metric names, metadata enums, protocol versions, and dataset revisions are allowlisted; free-text metadata and unknown nested fields are dropped. The protocol-version regex correction on this exact head restores recognition of ordinary dotted versions such as `v1.2`. Regression tests cover free-text metadata rejection, nested example removal, non-finite metrics, invalid UTF-8, and private output permissions.

The MemoryAgentBench preparation boundary was also rechecked: the source JSONL SHA-256 is streamed, the export manifest's schema and row-count types are strict, and the declared row count is compared with the number of parsed JSONL rows before preparation. This is integrity checking, not signed provenance. The prepared JSONL and its manifest are separate publications; a crash can leave an incomplete pair, which consumers must reject by verifying the manifest before use.

The retrieval workflow review found explicit read-only repository-token permissions and aggregate-only sanitized artifact upload for the LoCoMo, LongMemEval, and PRAGMA workflows. The manually dispatched full TinyLM experiment workflow is gated by an explicit confirmation input; it was inspected but not run. No full benchmark evaluation, provider-backed generation, or full model training was started.

PR #4 remains draft/open/unmerged. No independent submitted review was present in the PR metadata. This checkpoint does not close the outstanding human-evaluation, source-rights/legal, deployment-security, deletion-operational, branch-protection, independent-review, or owner-approval gates. Green CI is not release approval.


## Live SQLite permission enforcement — 17 Dec 2026

A threat-model-to-implementation audit found a real mismatch: the documentation described the live POSIX SQLite database as owner-only, but initialization relied on the process umask. Under a common umask, a newly created database could be readable by other local users.

- Implementation commit: `a3ff7eef2136514269bdf3ed49f63b7f4029ac84`.
- Regression-test commit: `4c7447e2006a09b9446c9b966d9931b4c604251d`.
- Store initialization now creates/tightens regular database files to POSIX mode `0600` before SQLite opens them, creates newly needed final parent directories with mode `0700`, and rejects symlink database paths where `O_NOFOLLOW` is available.
- Tests cover new-file permissions, tightening an existing database, and rejecting a symlink path.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49948400912) passed on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49948408674) passed on Python 3.11, 3.12, and 3.13.
- [CPU-PyTorch runtime CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49948408691) passed.

The threat model was updated separately at commit `fef4a49480c94e98073ec80d30cb40eb5049d38a`. It now distinguishes newly created private parent directories from pre-existing parent directories, whose permissions remain the operator's responsibility. This control is not encryption and does not protect against the owning account, root, malware running as that account, compromised hosts, or copies outside the protected path.

No benchmark dataset was downloaded or processed, no provider-backed generation or training was started, and PR #4 remains open/draft/unmerged.


## SQLite hard-link path protection — 17 Dec 2026

The follow-up filesystem review identified that tightening permissions on an
existing SQLite path could also change permissions on another file if the path
was a hard link. Database initialization now rejects existing regular files
whose link count is not exactly one before changing permissions or opening
SQLite. A regression test verifies that the linked original file's contents and
mode remain unchanged. This does not eliminate path replacement races in
operator-managed shared directories; existing parent-directory permissions
remain an explicit deployment responsibility.

Implementation commit: `24b996c3071f56ebbf63d87ba27f1df540c2a77e`.
Regression test commit: `497e75782b452b523e5a2c2bb4f1df3ec17880dd`.
CI validation is pending for the updated code head.


### SQLite pathname chmod removal — 17 Dec 2026

The store constructor previously repeated a pathname-based `chmod(0600)`
after schema initialization. That was redundant because the database file
permissions are established before SQLite opens the file through a verified
file descriptor. The pathname-based chmod was removed to avoid following a
directory entry that could have been replaced in a writable parent directory.

Code commit: `93bc4ee97d1e13ed2bfb5a40436b946cfb931fba`.
Exact-head validation for code head `93bc4ee97d1e13ed2bfb5a40436b946cfb931fba`:
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49949404508): passed on Python 3.11, 3.12, and 3.13.
- [CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49949414793): passed.
- PR-triggered standard CI also passed on Python 3.11, 3.12, and 3.13: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49949414352.


## Backup/restore and artifact-publication boundary review — 17 Dec 2026

The backup and restore paths were rechecked for destination aliasing, final-component symlink handling, no-clobber publication, snapshot integrity/schema validation, and POSIX output mode. Existing tests cover backup/restore round trips, legacy migration, invalid snapshots preserving destinations, explicit overwrite, dangling symlinks, symlink-target preservation, and owner-only artifact modes. The backup and restore files are created through `NamedTemporaryFile` (normally mode `0600`) and are atomically published by replace or no-clobber hard link.

A residual local-filesystem boundary remains: the temporary snapshot pathname is closed and later reopened by SQLite, and shared artifact writers publish by temporary pathname after writing. If an existing destination parent is writable by another local principal, that principal may be able to race temporary pathnames or publication. The project does not claim race-free operation in attacker-writable parent directories; operators must keep database, backup, restore, and private artifact parent directories owner-controlled. This is separate from the already documented limitation that existing parent-directory permissions are not changed automatically. No code change was made in this review because fully defending an attacker-controlled parent namespace requires directory-descriptor-relative creation and publication across the affected writers, not merely another pathname check.

Live branch head at this checkpoint: `f7ebc0d01f481cf0622b447bdb615eaa55213e61`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49949553935): passed; Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49949561340): passed; Python 3.11, 3.12, and 3.13.
- [CPU-PyTorch runtime CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49949561438): passed.

The latest docs-only head therefore has completed CI; the earlier statement that no workflow runs were reported is superseded. PR #4 remains open, draft, and unmerged. No independent review, license decision, source-rights review, deployment security sign-off, or deletion/retention operations approval is implied by these green workflows.


## MemoryAgentBench prediction checkpoint concurrency — 17 Dec 2026

A further artifact-writer audit found that `scripts/run_memoryagentbench_reader.py` uses atomic replacement for prediction checkpoints, but `atomic_append_jsonl` implements append as read-existing-file, write a temporary complete file, then replace the destination. The CLI validates a frozen resume-configuration journal, but that journal is not an exclusive process lock. Two reader processes targeting the same output can both pass preflight and race their checkpoint replacements; a later replacement can discard rows written by the other process. Concurrent invocation against the same output path is therefore unsupported and must be avoided.

Existing tests cover sequential complete-row appends, truncated-checkpoint rejection, private permissions, and resume-configuration consistency; they do not cover competing processes. Recommended follow-up before concurrent or automated shared-workspace use: acquire an OS-level exclusive lock for the output run before any provider request or checkpoint mutation, hold it through final manifest publication, and add a multiprocessing regression test. A persistent lock file must not be unlinked while held, since that can create a second lock inode and defeat mutual exclusion. No provider-backed generation was run and no concurrent execution test was attempted during this assessment.

This finding is distinct from atomic-file integrity: atomic replacement prevents readers from seeing a partially written checkpoint, but does not make a read-modify-replace sequence safe against concurrent writers. It is also distinct from the documented attacker-writable-parent-directory race.



### Exclusive MemoryAgentBench reader run lock — 17 Dec 2026

The MemoryAgentBench reader now takes an OS-level nonblocking exclusive lock adjacent to the prediction output before rechecking checkpoint state, writing the resume configuration, making provider requests, appending predictions, or publishing the final manifest. The checkpoint and request journal are reloaded/revalidated after lock acquisition, so a process cannot continue from a stale pre-lock snapshot. POSIX uses `flock`; Windows uses a one-byte `msvcrt` lock. The lock file is private on POSIX, must be a regular singly-linked file, and is deliberately retained after release; unlinking a held lock could allow another process to lock a different inode at the same path. Preflight-only remains read-only and does not acquire/create a run lock.

Added a subprocess regression test proving a competing Python process cannot acquire the same lock while it is held, and that a new process can acquire the persistent lock after release. The test does not issue provider requests. The lock serializes invocations using the same output pathname; it does not replace the operator requirement to keep artifact parent directories owner-controlled.

Implementation/test head: `a0cf8ec8039bcb38b6b06048bb358ea6dc62cb54`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49951459058): passed on Python 3.11, 3.12, and 3.13; 620 tests per version.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49951466051): passed on Python 3.11, 3.12, and 3.13; 620 tests per version.
- [CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49951466077): passed; 43 targeted runtime tests.

An earlier intermediate test commit failed only because the new subprocess regression omitted its `subprocess` import; the import was added and all three exact-head workflows above passed on the corrected implementation/test head. No benchmark generation, paid provider calls, or full training were run.


### Shared-manifest concurrency boundary — 17 Dec 2026

Extended the reader's lock set to cover both the prediction output and experiment manifest paths. This closes the cross-invocation case where two distinct prediction outputs could be configured with the same custom manifest path: locking only the output would not serialize their final manifest publication. Both lock paths are acquired in stable sorted order to avoid lock-order deadlocks, and the existing output lock still protects shared checkpoint/journal state. Added a regression test that holds one output plus a manifest lock and verifies a second output cannot acquire that shared manifest lock.

Implementation/test head: `41c58e5f3cff7990c0f51b3025d4441582b0e6f3`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49951917505): passed on Python 3.11, 3.12, and 3.13; 621 tests per version.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49951926302): passed on Python 3.11, 3.12, and 3.13; 621 tests per version.
- [CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49951926086): passed; 43 targeted runtime tests.

No provider-backed generation or paid calls were run.


### Directory-entry durability after atomic publication — 17 Dec 2026

A focused durability review found that the shared private text/JSON/chunk writers and SQLite backup/restore publication used file-level `fsync` followed by atomic rename or hard-link publication, but did not sync the containing directory entry. The TinyLM checkpoint writer already did so. Under filesystems that require it, a sudden power loss after a successful rename/link could therefore lose the directory-entry update even though file contents had been flushed.

Added a shared POSIX `fsync_directory` helper and applied it after publication in:
- private text and streaming text-chunk writers (JSON inherits the text writer);
- private PyTorch checkpoint writer (centralized its existing directory sync);
- SQLite backup and restore publication;
- MemoryAgentBench scoring JSON report writer.

The MemoryAgentBench reader's dedicated checkpoint and journal writers already sync the containing directory (best-effort on filesystems that reject directory fsync), so they were left unchanged. Added focused tests for the text/chunk writers, SQLite backup/restore, and scoring report writer. On non-POSIX platforms the helper is a no-op; this makes no claim of equivalent directory-fsync semantics on Windows. Owner-controlled artifact parent directories remain an operator requirement.

Implementation/test head: `727174040bf66b52547a3a501527e6d1b355c558`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49952767367): passed on Python 3.11, 3.12, and 3.13; 624 tests per version.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49952775425): passed on Python 3.11, 3.12, and 3.13; 624 tests per version.
- [CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49952775353): passed; 43 targeted runtime tests.

No benchmark generation, paid provider calls, or full training were run.


### LongMemEval download durability — 17 Dec 2026

The downloader previously read the complete downloaded dataset into memory to compute its SHA-256 and published the temporary file by hard link without first syncing the downloaded bytes. A successful manifest publication could therefore outlive an unsynced dataset payload after a power loss. It now opens the completed temporary artifact with no-follow semantics where available, verifies it is a regular singly-linked file owned by the current POSIX user, enforces mode 0600, streams the SHA-256/byte count through that descriptor, and calls file `fsync` before hard-link publication. Streaming avoids allocating the entire benchmark dataset in memory. The existing rollback identity guard and no-clobber manifest publication remain unchanged.

Added a regression test with a multi-megabyte payload that verifies file sync occurs before the dataset hard link, checks the fingerprint and byte count, and checks private mode on POSIX. Implementation/test head: `4162e303c8ff3cb3ec564138402b16ecc6a270f4`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49953292803): passed on Python 3.11, 3.12, and 3.13; 625 tests per version.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49953299432): passed on Python 3.11, 3.12, and 3.13; 625 tests per version.
- [CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49953299465): passed; 43 targeted runtime tests.

No dataset download from the network was run; tests use a local fixture callback.


### MemoryAgentBench completion-manifest directory durability — 17 Dec 2026

A final artifact-writer pass found that the reader's prediction checkpoint and small control-file writers synced their containing directory after atomic replacement, but `write_experiment_manifest` did not. Because this manifest is the completion record for a reader run, a power loss after a successful replacement could leave the manifest directory entry less durable than the checkpoint it describes. The writer now calls the shared `fsync_directory` helper after replacing the manifest. Added a regression test that verifies directory sync follows the atomic replacement. Platform caveat is unchanged: the shared helper performs directory fsync on POSIX and is a no-op on non-POSIX platforms.

Implementation/test head: `16bedbe13e9897eb39e25d74dd263f2db740e49d`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49954313798): passed on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49954325798): passed on Python 3.11, 3.12, and 3.13.
- [CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49954325791): passed; all 43 targeted runtime tests succeeded.

No benchmark generation or provider calls were run.


### MemoryAgentBench comparison-report directory durability — 17 Dec 2026

The specialized paired-report comparison writer used private temporary files and atomic rename/hard-link publication but did not sync the destination directory. It now calls the shared `fsync_directory` helper after publication. Added a regression test verifying the sync follows publication. This closes the remaining custom report-writer gap found in the current changed-file sweep; the shared private writers, SQLite backup/restore, scorer report, and reader checkpoint/manifest writers have corresponding directory-sync handling. POSIX-only guarantee; non-POSIX remains a no-op.

Implementation/test head: `93b178cb0fc7bfedd8667b6dfb505aa9147a8ab8` (writer implementation `78343a2ff7cb7be251221350d41a9c7f9745c36c`; regression test import corrected after the first CI run exposed a missing `os` import).
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49954835444): passed; 627 tests on Python 3.11, 3.12, and 3.13 (69 optional skips per version).
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49954841025): passed; same three Python versions and test counts.
- [CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49954840771): passed; 16 tests.

No benchmark generation or provider calls were run.


### Manual training workflow authorization boundary — 17 Dec 2026

A workflow review found that `.github/workflows/tiny-lm-tests.yml` requires a boolean `confirm_full_training` input, but that input is a self-attestation supplied by whoever dispatches the workflow; the YAML does not verify that the dispatcher is the project owner or that a protected environment reviewer approved the run. The separate `tiny-lm-training-pilot.yml` workflow is manually dispatchable without an equivalent confirmation input (it performs a bounded 100-step CPU pilot, downloads WikiText-2, and uploads a training log/provenance artifact). Both workflows currently grant only `contents: read`, pin their third-party Actions, and do not receive provider API credentials; nevertheless, they consume runner time and perform model training/data download.

No workflow was dispatched as part of this review. Before treating either manual trigger as owner approval, the repository owner should restrict Actions write access and/or configure a protected GitHub Environment with required reviewers, then gate the jobs on that approval. The boolean input alone is not an authorization control. Full training remains blocked pending explicit owner approval and scientific protocol review.


### Pull-request governance verification — 17 Dec 2026

A read-only check of the current PR and repository governance endpoints found no submitted PR review comments/reviews for PR #4 and no repository rulesets (`[]`). The branch-protection endpoint returned HTTP 403 ("Resource not accessible by integration"), so this connection cannot verify whether the target branch has classic branch protection. Do not interpret the empty rulesets response as proof that classic branch protection is absent, or the 403 as proof that protection is enabled. An authorized repository administrator must verify required reviews, status checks, force-push/deletion restrictions, and rulesets directly in GitHub settings before merge. PR #4 remains open, draft, and unmerged; its base is `integration/research-audit-2026-12-05`. No merge or repository-setting changes were made.


## Content-evaluation output-root symlink boundary — 17 Dec 2026

- A privacy/data-lifecycle review of `run_content_evaluation(..., overwrite=True)` found that cleanup correctly unlinked symlinked child artifacts, but did not reject a symlink used as the output directory itself. Child-path cleanup could therefore traverse the output-root symlink and recursively delete directories in the symlink target.
- The runner now rejects a symlinked output root and rejects an existing non-directory output path before examining or deleting owned artifacts. A regression test creates an output-root directory symlink and verifies overwrite fails closed while an external sentinel remains intact.
- This protects the output-root symlink case; operators should still use a trusted, access-controlled parent directory and avoid concurrent writers to the same evaluation output.
- Source commit: `13a8c382c93c85b950462340396c1922256c68f3`; regression-test commit: `55686e4d4ad50ca8a6c663cdab46220543c16461`. Exact-head CI is pending; do not treat this remediation as validated until standard push/PR and applicable optional-runtime workflows complete.
- Content-evaluation artifacts include raw drafts, reviewer-facing copies and briefs, pre-review drafts, a condition/provenance manifest, ratings/adjudication templates, and aggregate summary. Overwrite cleanup removes only the runner's enumerated owned paths; it is not a secure-erasure guarantee and does not remove separately copied reviewer packets, exported ratings, backups, filesystem snapshots, or synced copies.



### Content-evaluation output-root symlink boundary — exact-head verification

The earlier note's pending-CI status is superseded: all three applicable workflows completed successfully on exact PR head `e434866cc026e2005eb8faeac1af78e7bfb622f8`.

- [Push tests](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958000977): passed on Python 3.11, 3.12, and 3.13.
- [PR tests](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958008117): passed on Python 3.11, 3.12, and 3.13.
- [TinyLM optional runtime tests](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958008104): passed.

The output-root symlink regression is therefore included in a passing exact-head test matrix. This validation does not change the stated trusted-parent-directory or concurrent-writer limitations. No benchmark generation, provider calls, or training were run.


## Paired-score sidecar boundary validation — 17 Dec 2026

A follow-up malformed-artifact review found that a correctly hashed paired-score sidecar could declare zero scored questions and reach a division-by-zero during aggregate-mean binding. The comparator now rejects non-positive or non-integer question/context counts before processing rows, rejects boolean schema versions, and rejects non-object score rows with a domain-specific compatibility error. Added regression tests for empty sidecars and malformed row values.

Exact implementation/test head: `b520ba1995a74bc01fd1644913519f63860b3bf8`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958676407): passed on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958685147): passed on Python 3.11, 3.12, and 3.13.
- [TinyLM optional runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958685166): passed.

The change only validates report inputs; it does not modify scoring, bootstrap calculations, or existing benchmark artifacts. No provider-backed generation, benchmark run, or training was started.


### Paired-score metric type validation — exact-head follow-up

A second pass tightened the paired-score row schema further: metrics are now required to be actual integer values `0` or `1`; JSON floats such as `1.0` are rejected even though they compare numerically equal to integers in Python. A regression test covers this case.

Exact implementation/test head: `aa094c46386e3aa0e18635aea7d1e21a52166fd1`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958855602): passed on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958859455): passed on Python 3.11, 3.12, and 3.13.
- [TinyLM optional runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49958859483): passed.

This remains a strict input-schema correction only; no benchmark scores, inference procedure, or source artifacts were changed.


## Nested comparison-report metadata validation — 17 Dec 2026

Malformed but valid JSON could place arrays or scalar values where the MemoryAgentBench report comparator expects condition metric objects or per-source/per-split coverage objects. The comparator previously attempted mapping access and could raise an unhandled `AttributeError`. It now rejects malformed nested coverage metadata with `IncompatibleReportsError`, and regression tests cover malformed condition objects, source entries, and split containers.

Exact implementation/test head: `d835cd90cdb9b7053d9fc5c54d42d2e6a31463cf`.
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49959700127): passed on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49959703297): passed on Python 3.11, 3.12, and 3.13.
- [TinyLM optional runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/49959703264): passed.

This change only hardens invalid-input handling; it does not alter scoring, paired inference, or report values. No benchmark generation or training was run.


## Aggregate score-report schema validation — 17 Dec 2026

The comparator now validates that scorer primary and diagnostic metric names are supported string identifiers, distinct from one another, and that each condition's aggregate means are finite numeric values in the inclusive [0, 1] range. This prevents malformed report JSON from producing uncaught type errors, key errors, or meaningless deltas. Regression tests cover unsupported and non-string metric names, booleans, non-finite values, out-of-range values, and non-numeric means.

Implementation/test head: `c91e2f1089202212dd40b734fad770010f816f2d`. CI validation is pending at the time of this documentation update; no pass status is claimed here. This is report input validation only and does not change scorer outputs or benchmark methodology.


### Reader run-lock cleanup reliability — 17 Dec 2026

- Hardened `exclusive_run_lock` cleanup so the lock descriptor is closed in a nested `finally` even when explicit OS unlock raises. Closing the descriptor is the final release mechanism and must not be skipped on an exceptional unlock path.
- Added a POSIX regression test that injects an unlock error and verifies the descriptor is closed. The test is platform-guarded because it specifically exercises `fcntl.flock`.
- Validation: push unit tests and PR unit tests passed on Python 3.11, 3.12, and 3.13 at head `b97bb11b7ac86c802b4cbff276fc9729b64678b9`; TinyLM optional CPU runtime tests also passed at that head.
- This is a local lock-lifecycle hardening change; it does not authorize provider generation or benchmark execution.


### Scorer prediction-row schema validation — 17 Dec 2026

- `validate_reader_manifest` now delegates prediction condition counting to a strict row validator. Every JSONL row must be an object and its condition must be a non-empty string; malformed arrays/objects/scalars and empty labels now raise a clear `ValueError` instead of leaking `AttributeError`/`TypeError` from the manifest check.
- Added regression coverage for non-object rows and invalid condition values.
- Validation at head `bb68f572f53167714477c6db9349ee25c332346f`: push and PR unit-test matrices passed on Python 3.11, 3.12, and 3.13. Optional TinyLM CPU runtime check was still running when this note was prepared.
- No benchmark data was downloaded and no provider generation was run.


### Prepared scoring-context shape validation — 17 Dec 2026

- The scoring reader-scope boundary now rejects non-object prepared context rows and non-list `qa_pairs` values with row-specific `ValueError` messages rather than leaking `AttributeError`/conversion errors.
- Added regression tests for both malformed shapes.
- Validation at head `f4d24c5f778a033ae74f1dff2c06a3f6cf857180`: push and PR unit-test matrices passed on Python 3.11, 3.12, and 3.13. The optional TinyLM CPU runtime suite passed at preceding head `6e80585c8610dfc55ec5473e68f9cbfbf29e049e`; these scorer-only changes do not modify TinyLM code.


### Strict prepared-row validation in direct scorer API — 17 Dec 2026

- The scorer now validates prepared context rows before building gold QA keys: each context must be an object with non-empty string split/source, a non-negative integer context index (booleans rejected), and a list of QA pairs. Each QA pair must be an object containing `answers`.
- This validation applies even when scoring is invoked without a reader manifest, not only through the manifest/scope path.
- Added regression cases for scalar context rows, missing/non-list QA lists, boolean context indices, and non-object/missing-answer question rows.
- Validation at head `b259aa9618a15c793dfac41a56ec4f09299330d7`: push and PR unit-test matrices passed on Python 3.11, 3.12, and 3.13. Optional TinyLM CPU runtime was still in progress when this note was prepared.


### MemoryAgentBench preparation QA identifier validation — 17 Dec 2026

- The preparation builder no longer coerces arbitrary JSON values into QA-pair identifiers. Optional `qa_pair_ids` entries must be non-empty strings or integers; booleans, nulls, arrays, objects, and blank strings are rejected. Normalized identifier collisions (for example, integer `1` and string `"1"`) are rejected rather than silently conflated.
- Added regression coverage for malformed identifier types and normalized collisions. The first CI attempt exposed an outdated error-message assertion; the message and assertion were aligned, then all standard unit-test jobs passed on Python 3.11, 3.12, and 3.13 at head `50fb2a6e17400e110ae782f798fec86f72f52f61`.
- The TinyLM optional CPU runtime workflow also passed at preceding code/test head `4e48a9e42ca146193d4dc24f36b0e66eda5be7fe`; the follow-up after that head changed only the validation message and its assertion.
- No benchmark dataset was downloaded and no provider-backed generation was run.


### MemoryAgentBench preparation metadata and publication preflight — 17 Dec 2026

- Preparation now resolves chunking/tokenizer provenance before publishing the prepared JSONL, so missing tokenizer packages or resources cannot leave a newly written data file without its required manifest. A regression test verifies neither output artifact is published when provenance resolution fails.
- Optional per-question `question_ids`, `question_dates`, and `question_types` values must be non-empty strings when present; `previous_events` must be a list of non-empty strings when present. Explicit null values remain allowed and omitted from prepared output, preserving optional-field semantics. Malformed value types are rejected with row/field/index context.
- The first metadata-test run revealed two incorrect test expectations (null optional metadata and the retained QA-pair ID); these were corrected. The full Python 3.11, 3.12, and 3.13 unit-test matrix passed at head `4fcbf1fea286f17b492bb0fcec92ecec2105472e`.
- The provenance preflight change and its regression test passed the full unit-test matrix at head `93fe1b9d910b23ca1de6839033dc8b4a37712bbc`; TinyLM optional CPU runtime tests also passed at that head.
- No benchmark dataset was downloaded and no provider-backed generation was run.

- The preparation chunker now rejects non-integer, boolean, zero, and negative `chunk_size` values at its public function boundary. Regression tests cover these malformed inputs; the full Python 3.11, 3.12, and 3.13 unit-test matrix passed at head `504147b1fe2d35f0e6a1c3ff8e72f7b7723dd502`.


### MemoryAgentBench chunker and scorer API validation — 17 Dec 2026

- The preparation chunker rejects empty/non-text context input, empty sentence-splitter output, empty/non-text sentences, and non-positive/non-integer token counts. It also requires a positive integer chunk limit. This prevents silently producing a context with no retrievable chunks or accepting malformed injected tokenizer callbacks.
- The scorer's direct API now requires a positive integer bootstrap resample count and an integer seed; booleans and fractional values are rejected before bootstrap execution.
- Chunker hardening passed the Python 3.11/3.12/3.13 unit-test matrix and TinyLM optional CPU runtime at head `85ae2267bc255f8936b16f402526a22099c7c202`.
- Scorer bootstrap validation passed Python 3.11/3.12/3.13 at head `2f4af3d9bd39f757290aa5d46dd4c2f5d53f8cf0`. The optional TinyLM runtime workflow for that head was still running at the time of this note.



### MemoryAgentBench scorer boolean-option validation — 17 Dec 2026

- The public `score()` API now requires `allow_partial` and `overwrite` to be actual booleans. Previously, arbitrary truthy/falsy values could silently change evaluation coverage or artifact replacement behavior.
- Added regression coverage for integer, string, and null values for both options.
- Implementation commit: `5dbc0646d979edad3476a25ef2616cf5e1884c4a`; test head: `c6bfe287bbd1abcaab7efcfb33de3bf64227cdb8`.
- Python 3.11/3.12/3.13 unit-test and optional TinyLM runtime CI were running when this note was added; no pass status is claimed yet.
- This is API input validation only. It does not change valid scoring outputs, benchmark methodology, or trigger benchmark generation.


### MemoryAgentBench reader checkpoint identity validation — 18 Dec 2026

- Resume validation now checks checkpoint identity fields before using them in hash/set/dictionary comparisons: split, source, and condition must be non-empty strings; context and question indexes must be non-negative integers (booleans rejected); optional QA pair IDs must be non-empty strings or integers (booleans rejected).
- This converts malformed JSON checkpoint values such as arrays/objects in identity fields into explicit row-specific `ValueError` failures rather than uncaught `TypeError` during resume validation.
- Implementation commit: `4a7de8a840d244fdfdb77a4917489a6eae273198`; test head: `fe49f55b89bff1a9a886243d3c852b75125d3fc0`.
- Python 3.11/3.12/3.13 push and PR test runs were still queued/running when this note was written; no pass status is claimed.
- No provider request or benchmark generation was started.


### MemoryAgentBench exporter provenance API preflight — 18 Dec 2026

- The public `export_split()` API now rejects blank/non-text split, dataset ID, and dataset revision values before creating either export artifact. This prevents publishing a manifest that the export verifier would subsequently reject.
- The same API now requires `overwrite` to be an actual boolean, preventing truthy/falsy coercion at the artifact replacement boundary.
- Regression tests assert invalid provenance and overwrite values leave both JSONL and manifest paths unpublished.
- Implementation commit: `0844b50c11ff0e9ca6dd5acf3fa6d290b619da2a`; test commit: `52057166401e1c568aedbc8d803db48a88a194f8`.
- CI for this follow-up has not yet completed; no pass status is claimed here.
- No benchmark dataset was downloaded and no provider-backed generation was run.

- The first test run exposed a test-harness argument-routing error for the invalid `split` case (the test passed the split both positionally and by keyword); production validation behaved as intended. The test now supplies the invalid split positionally and uses unique artifact paths. Corrected test commit: `c86b68e96ad597e12bca79aa7b67e45353dda4e4`; rerun CI is pending.


### MemoryAgentBench lexical-coverage input validation — 18 Dec 2026

The aggregate lexical-coverage evaluator now validates prepared input row objects, trimmed source identifiers, non-empty string chunk lists, QA-pair list/object shapes, and nested answer-alias structures before ranking. It also rejects malformed or duplicate top-K cutoffs. This replaces incidental attribute/type failures and prevents malformed alias values from being silently ignored. Regression tests cover malformed contexts, QA rows, aliases, chunks, and cutoffs.

Implementation commit: `a8d08cdcce872593db0cb38fe0c522aff9b7753d`; regression-test commit: `a646fc76639bcdf0a6288d100a79b7b5c239aef4`. Exact-head CI has not yet been confirmed. No benchmark generation or provider calls were run.


### MemoryAgentBench evidence-scoring revision binding — 18 Dec 2026

A provenance consistency gap was found in the evidence-scoring CLI: the prepared artifact manifest was hash-verified, but its recorded dataset revision was not compared with the revision selected for annotation/ranking validation. The CLI now fails closed when the selected revision is blank/malformed or differs from the prepared manifest. The direct annotation-validation API also rejects malformed revision identifiers. Regression coverage exercises matching, mismatching, and malformed revisions.

Implementation commit: `2025faf796b957affbe920d6431246bf12275928`; regression-test commit: `992e31c2f613c705fc3571aeb61c732f6ecec163`. Exact-head CI is pending. No benchmark generation or provider calls were run.


### Annotation-agreement partial-coverage CLI wiring — 18 Dec 2026

A CLI wiring defect was found in the inter-annotator agreement tool: `--allow-partial-coverage` was parsed but not forwarded to `analyze_agreement`, so the documented pilot option still failed on incomplete annotation subsets. The CLI now forwards the flag, and the direct API rejects non-boolean values rather than interpreting arbitrary truthy/falsy objects. Regression tests cover CLI forwarding and API type validation.

Implementation commit: `0b4897b82727f1e4c0e17811516db70cdbe4913d`; regression-test commit: `43619372776f9bc1c75aeaab28d35ca251812901`. Exact-head CI pending.


### Grouped retriever-selection artifact validation — 18 Dec 2026

The grouped BM25/RRF policy evaluator previously trusted the metrics-only artifact structure and built dictionaries directly from rows. Duplicate question IDs could silently overwrite earlier observations, malformed rows could raise incidental exceptions, and invalid metric values (including booleans, non-finite values, or values outside [0, 1]) could contaminate selection and held-out summaries. The loader now validates artifact and arm shapes, unique trimmed question IDs, cluster identity format, matching non-empty arms, and every required metric before cross-validation. Fold-count and group inputs are validated at the direct API boundary. Regression tests cover malformed roots/arms/rows, duplicate IDs, invalid metrics, and invalid folds/IDs.

Implementation commits: `f8c4cae38711fff24e7ae2313de01d4728eec72d`, `2f43aa6551c273301aae47088fc09d13c8036a9f`, and `db404daa314f5ca02f106c84898fa4d2f6bd635a`; regression-test commit: `9600bbcda72df9ab8baaea9924f86d20f6c354a3`. Exact-head CI pending.


The grouped-selection validator also checks per-question metric coherence: Recall@5 cannot exceed Recall@10, and Hit@5 cannot exceed Hit@10. These are required monotonicity invariants for nested retrieval cutoffs; malformed artifacts now fail before fold selection. Regression tests cover both cases (implementation `1dc89e006bda13a9bb8c295952b74310c90b1d4f`; tests `bb3cb5e17848829591578ac091febf1d39656fd1`).


### PRAGMA paired-bootstrap API validation — 18 Dec 2026

The PRAGMA paired user-bootstrap helper previously intersected baseline and ablation question IDs silently, which could hide missing observations, and accepted malformed rows/metrics or invalid resampling parameters when called directly (outside the CLI). It now requires complete matching question identity sets, unique valid IDs, finite bounded metrics with consistent nested cutoffs, and valid integer seed/resample settings. Regression tests cover mismatched IDs, malformed/duplicate rows, invalid metrics, and invalid statistics. Implementation commit: `b650ad0bf8c9f7e5ad7ff4d715f026be2ae304d1`; test commit: `efee9eed12775963ac1a65344d4c11e8f2b497c5`. Exact-head CI pending.


### EventQA lexical-query shape validation — 18 Dec 2026

The lexical-coverage query builder silently discarded non-string entries inside EventQA `previous_event` lists, potentially scoring on incomplete query context. It now rejects malformed list members, and the evaluator validates the selected query mode even when the supplied data has no EventQA rows. Regression tests cover both boundaries. Implementation commit: `37bb51910974e69afb5d3ce7e8fbf51ce06c132e`; test commit: `02f49b990293d55812cb1840757af532f2df6693`. Exact-head CI pending.


### LoCoMo paired-bootstrap API validation — 18 Dec 2026

The LoCoMo conversation-cluster paired bootstrap had the same direct-API weakness as the PRAGMA helper: it intersected question IDs and could silently omit unmatched observations, while trusting row shapes, metric values, and resampling parameters. It now requires identical unique question IDs, valid per-question metric records, finite bounded metrics with monotonic nested cutoffs, and valid seed/resample values. Regression tests cover mismatched/duplicate identities and malformed statistics. Implementation commit: `6dc269e5fed9bf974b4cf2e4321200392911a876`; test commit: `c12bce54fcfcaf94e2923612ffba54a5f87c2b5a`. Exact-head CI pending.


### PRAGMA session-record integrity — 18 Dec 2026

A follow-up review found that malformed PRAGMA conversation records could be silently skipped while constructing retrieval sessions. This could change the searchable history without an explicit data-quality failure. User IDs were also string-coerced, allowing malformed identifiers to collide with valid IDs. The builder now requires trimmed string user IDs, validates session-type and query-type identifiers, and rejects malformed message objects, non-text content, and invalid roles instead of dropping them. Non-string metadata user IDs are counted as unknown users rather than coerced.

Implementation commit: `c9b827c41783e269059ba9fca19d35bfa5d5f4a8`; regression-test commit: `9f5b02b6a22d4708c342008f4c53282550c8e1b9`. Exact-head CI is pending. No benchmark download or provider-backed generation was run.


Follow-up: the same PRAGMA review distinguished out-of-range evidence-session indices from genuinely future evidence. Out-of-range indices are now counted as invalid input, while valid indices that occur after the query cutoff remain classified as future evidence. Regression coverage verifies the two exclusion reasons remain distinct. Implementation commit: `47eaa2eec71778d6be0c3d7bc93a270f111dc8ac`; test commit: `ba799637b7babb3c49d6fe46cafd0e615b01e72b`.


### LongMemEval session-turn text integrity — 18 Dec 2026

A retrieval-corpus review found that malformed non-evidence LongMemEval turns could be silently omitted: the session text helper skipped turns whose content was missing or non-text, and malformed roles could be string-coerced. The builder now validates non-empty textual content on every turn (not only turns carrying has_answer=True) and validates a supplied role as trimmed non-empty text. Missing roles remain accepted for compatibility with existing source records. Regression tests cover malformed ordinary-history content and roles.

Implementation commit: `e81fae6e439f51406e38f11763f268c2e91c8e99`; test commit: `c1e6c427dc2776263d63dfbf9d3d8421d190dcaa`. Exact-head CI pending. No benchmark generation or provider calls were run.


### LongMemEval turn-level retrieval text integrity — 18 Dec 2026

The turn-level retrieval builder had a parallel gap: malformed non-evidence turn content could be silently skipped, and supplied roles were string-coerced. It now rejects non-text content on every turn and validates any supplied role as trimmed, non-empty text. Blank text remains excluded as an empty turn, while malformed non-text values fail closed. Regression tests cover malformed ordinary-history content and roles.

Implementation commit: `2f393ee76a309b493b3b8012dfdcd682615342ad`; test commit: `414c4d675837dc3a42942cbe0658fe957de85e41`. Exact-head CI pending. No benchmark generation or provider calls were run.


### LongMemEval span-builder API validation — 18 Dec 2026

The public span-case builder accepted invalid block sizes when called directly (booleans, non-integers, zero, or negative values), which could silently classify valid cases as context-overflow exclusions or raise incidental type errors. It now requires a positive integer block size and a trimmed, non-empty question-type label. Regression tests cover malformed values. This is input validation only; no span training or benchmark evaluation was run.

Implementation commit: `6aa403847ffdc0cb4eb88a776aa31aac62ee0a7a`; test commit: `f7546814f4a76f530b85e9d106ccfc9c73eaa518`. Exact-head CI pending.


### LongMemEval question-type metadata validation — 18 Dec 2026

The session- and turn-level retrieval builders previously string-coerced question_type values, allowing nulls or structured values to appear as misleading subgroup labels. Both now require a trimmed, non-empty string when the field is supplied (defaulting to `unknown` only when absent). Regression tests cover null, list, and blank values. No benchmark generation was run.

Implementation commits: `12198c4aa8f5a2f1865b7c4d92425b0db7091f1e` and `a51081104452fba02adacba768f8eda4e0470c05`; test commits: `4b1beb9cc251eae97cec9c34cf177f876260eccf` and `263735eaacf2b7c8aa5a8cbcb8a3ed079573cfe0`. Exact-head CI pending.


### MemoryAgentBench evidence scorer collection API validation — 18 Dec 2026

The public evidence-scoring API iterated caller-supplied prepared rows, annotations, and rankings without first validating their collection shapes. Passing `None` or a mapping could therefore raise incidental `TypeError` or be interpreted as an iterable of unintended records. The scorer now requires each top-level collection to be a list or tuple and raises a targeted `ValueError` before validation/scoring. Regression tests cover all three inputs and a mapping supplied as rankings. This does not change scoring semantics for valid inputs.

Implementation commit: `ae7b52423120a0a21a02cec9ecc60051550f050c`; test commit: `728132e45cb031b16728a2de146c6d44485ed8fb`. Exact-head CI pending.


### Grouped retriever cross-validation fold balance — 18 Dec 2026

A deterministic-fold review found that assigning each group independently by SHA-256 modulo the fold count can collide: even with at least as many groups as folds, one or more folds may be empty and evaluation aborts. The evaluator now sorts the complete set of group IDs by SHA-256 digest and distributes them round-robin, preserving deterministic group separation while guaranteeing non-empty folds whenever `groups >= folds`. Regression coverage uses three known group IDs that previously collided into only two folds. This changes only fold assignment, not training-only arm selection or held-out scoring.

Implementation commit: `975d2fffb3d524b31aa3700ae63dfd120734c2b3`; test commit: `0067b57dcf02656d5e0dea0549f550c67c6c5c94`. Exact-head CI pending.


### MemoryAgentBench lexical alias boundary correctness — 19 Dec 2026

A final metric-validity review found that lexical answer-alias coverage used raw substring containment after normalization. This could count a short alias (for example, `ann`) inside a longer unrelated token (`annual`) as evidence. Coverage now requires a complete normalized token sequence, with regression tests for false-positive substring cases and valid single-/multi-token matches. This tightens the existing literal lexical diagnostic; it does not turn it into semantic evidence recall or answer accuracy.

Implementation: `51105c4117a409dad44242b105139ab737fd681f`; tests: `d89ae64ada10c6cc4934ecd272bdccb95b0f3fc3`. Exact-head CI pending.


### MemoryAgentBench annotation agreement API collection validation — 19 Dec 2026

The direct `analyze_agreement()` API now validates that prepared rows and both independent annotation collections are lists or tuples before iterating. Invalid `None`/mapping inputs raise targeted `ValueError`s instead of incidental iteration/type failures. Regression tests cover all three collection arguments. CLI JSONL behavior and agreement calculations are unchanged.

Implementation: `4c2097383cba6814d6f73acf60fde7d013ec0bdd`; tests: `61cac576cab0692f459ba8c58ab014adaa8c8ca9`. Exact-head CI pending.

### TinyLM generation API sampling-parameter validation — 19 Dec 2026

The shared TinyLM generation API now validates its public sampling controls before entering the decode loop: `max_new_tokens` and `top_k` must be non-negative integers (booleans and fractional values rejected), and `temperature` must be a finite positive number. This prevents malformed direct API inputs such as NaN temperature from propagating non-finite logits into sampling, and prevents negative/fractional token limits from silently producing surprising behavior. Regression tests cover negative, fractional, boolean, string, zero-temperature, NaN, and infinite values. Existing valid generation defaults and `top_k=0` (sampling without top-k filtering) remain supported.

Implementation: `441df0cc008d62a3e8a254516a8a0dffe097630c`; tests: `d702d148632a8e106aa06363cb69c3020215948f`. Exact-head CI pending.

### TinyLM generation tensor and stop-token validation — 19 Dec 2026

The same generation API review also closed malformed tensor/stop-token inputs: `input_ids` must be a non-empty two-dimensional int32/int64 tensor with token IDs inside the configured vocabulary; stop sequences must be a list/tuple of valid vocabulary IDs. This converts empty, wrongly shaped, floating-point, out-of-range, or ambiguous stop-sequence inputs into targeted `ValueError`s before model execution. Regression tests cover each invalid class.

Implementation: `cef9f048e3f4ef3bf2c31fbfc542b0c1dbb937a2`; tests: `89189d41c511504c357a802a78fda35bffc990c7`. Exact-head CI pending.

### Retrieval evaluation cutoff validation — 19 Dec 2026

The shared offline retrieval-evaluation API now rejects non-positive, boolean, fractional, and string `k` cutoffs before scoring or iterating cases. Previously, direct `score_ranking()` calls could silently apply Python's negative slicing semantics and produce misleading metrics; empty `evaluate_cases()` inputs could also bypass the store-level limit check. Regression tests cover both APIs and invalid values.

Implementation: `61929cab9438f0c99a1caaf404e5d9581c2bff35`; tests: `91f423528862b5e0d778968a4d4083dd66c0d3cc`. Exact-head CI pending.

### Exact-head verification — TinyLM generation and retrieval evaluator follow-up

The combined implementation/test head `e9c7c5f4039467791b6696b9cc29ee20c369d9b7` passed all exact-head workflows:
- Push unit tests: [run 50364110796](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364110796), Python 3.11/3.12/3.13.
- PR unit tests: [run 50364114579](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364114579), Python 3.11/3.12/3.13.
- Optional TinyLM CPU/PyTorch runtime: [run 50364114588](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364114588), passed.

The unit-test jobs and optional runtime all completed successfully. The next documentation-only checkpoint, if any, requires its own exact-head check. No benchmark generation or full training was run.

### Report-comparison condition metadata validation — 19 Dec 2026

The report-comparison compatibility API now validates the top-level `conditions` object and reader-manifest condition list before iteration/comparison. Condition names must be non-empty strings; manifest conditions must be a non-empty list of distinct strings; per-source and per-split coverage keys must be non-empty strings. This prevents malformed direct-API inputs from escaping as raw `AttributeError`/sorting errors and ensures report and manifest condition metadata have an explicit shape. Regression tests cover malformed containers, duplicate/empty/non-string manifest entries, and non-string coverage keys.

Implementation: `48f1ad8f5b6d188f07d953b197a0ec1f3946a116`; tests: `f05a95bcfdb514df3ee77368508568c5ad6b9f6a`. Exact-head CI pending.

### Exact-head CI verification — report-comparison validation

The implementation/test head `f05a95bcfdb514df3ee77368508568c5ad6b9f6a` passed all exact-head checks:
- Push unit tests: [run 50364896799](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364896799), Python 3.11/3.12/3.13.
- PR unit tests: [run 50364902586](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364902586), Python 3.11/3.12/3.13.
- Optional TinyLM CPU/PyTorch runtime: [run 50364902638](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50364902638), passed.

All six unit-test jobs and the optional runtime completed successfully. The documentation-only follow-up will have a new exact-head workflow run.


### MemoryAgentBench BM25 cutoff API validation — 19 Dec 2026

The direct `rank_chunks()` helper now rejects boolean, fractional, string, null, zero, and negative `top_k` values with a deliberate `ValueError`, rather than accepting `True` as one result or leaking a Python slicing `TypeError`. Added focused regression coverage for each invalid value. This is input-boundary hardening only; it does not change benchmark ranking behavior for valid positive integer cutoffs.


### Exact-head verification — MemoryAgentBench BM25 cutoff validation

The `rank_chunks()` positive-integer `top_k` validation and regression tests passed on exact head `b1e57e1768899eb76c2b527ee2ebabc6574253b6`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50366140309 — Python 3.11, 3.12, and 3.13 passed; 695 tests per version, 71 optional PyTorch-dependent skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50366146938 — Python 3.11, 3.12, and 3.13 passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50366146664 — passed; 92 focused runtime tests across six suites.

No provider-backed benchmark generation, paid calls, or full training were run. The current follow-up is a narrow API-boundary correction, not research-result validation.


### Content-generation cutoff validation — 19 Dec 2026

The public content-generation and blinded content-evaluation APIs now validate `top_k` as a positive integer, rejecting booleans, fractional values, strings, `None`, zero, and negatives before retrieval, generation, or output-directory creation. Regression tests verify that invalid values do not invoke injected retrieval/generation callbacks or create output artifacts. This aligns these APIs with the strict retrieval-cutoff validation already applied to the benchmark reader and retrieval evaluator.


### Exact-head verification — content-generation cutoff validation

The strict positive-integer `top_k` checks in `create_content()` and `run_content_evaluation()`, including regression tests for booleans, floats, strings, null, zero, and negative values and for no-side-effect rejection, passed exact-head CI at `f6fde74eed169b088097259477022f076f9b7a03`:
- Push workflow: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50367122747 — Python 3.11, 3.12, and 3.13 passed, 697 tests per version, 71 optional-dependency skips.
- PR workflow: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50367128628 — Python 3.11, 3.12, and 3.13 passed, same test counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50367128568 — passed; 92 tests across six focused suites.

This verifies the software change only; it does not establish content-quality outcomes or human-evaluation evidence.


### Content-evaluation case schema validation — 19 Dec 2026

The JSON case loader and direct `run_content_evaluation()` API now require a non-empty list of objects whose `topic` is a non-empty string. Previously, numeric/null topics could pass the loader's `str()` check and fail later, while direct callers could pass malformed top-level case collections and trigger incidental exceptions after output setup. New tests cover malformed collection shapes and topics and verify rejection occurs before retrieval, generation, or output creation.


### Exact-head verification — content-evaluation case schema validation

Strict case validation in the JSON loader and direct evaluation API passed exact-head CI at `37be991841cb262d9085216754acb20e9302831e`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50367588702 — Python 3.11, 3.12, and 3.13 passed; 698 tests per version, 71 optional-dependency skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50367597230 — all three Python versions passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50367597358 — passed; 92 tests across six focused suites.

The same exact head also contains the earlier content retrieval-cutoff fix, which passed in these runs. These results establish software regression coverage only, not human evaluation or content-quality improvement.


### Content-evaluation manifest row validation — 19 Dec 2026

`validate_content_ratings()` now rejects JSONL manifest rows that decode to arrays, strings, numbers, or null with a deliberate `ValueError` before accessing record fields. Previously, non-object rows could raise incidental `AttributeError`. Added regression cases for all four malformed JSON value types. Exact-head CI pending.


### Exact-head verification — content-evaluation manifest row validation

After correcting a test-fixture newline escaping error (the production validator was not weakened), exact-head CI passed at `7d3535ffd29f6ac1c1f787c812b5d947a69668d1`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50368215914 — Python 3.11, 3.12, and 3.13 passed; 699 tests per version, 71 optional-dependency skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50368223648 — all three Python versions passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50368223349 — passed; 92 tests across six focused suites.

The new manifest-row tests cover JSON arrays, null, strings, and numbers. The failure in the preceding run was isolated to the test fixture writing a literal backslash-n; the corrected fixture writes a real JSONL line ending. No research or human-evaluation claims are implied.


### Content-creation and editing API input validation — 19 Dec 2026

The content-generation API now rejects non-string/empty topics and unsupported content formats before memory retrieval. The prompt builder independently validates topic and format types. The revision and editorial-review APIs now reject non-string or empty draft/instruction inputs before calling the generator, rather than relying on coercion and then failing later on string methods. Regression tests verify invalid inputs do not invoke retrieval or generation callbacks.

### Exact-head verification — content API validation

The content topic, format, revision, and editorial-review input checks passed exact-head CI at `26151760ef3b572cd655a12f3bc199a3bbba46e9`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50369684223 — Python 3.11, 3.12, and 3.13 passed; 704 tests per version, 71 optional PyTorch-dependent skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50369691077 — all three Python versions passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50369691031 — passed; 92 tests across six focused suites.

These checks establish software regression coverage only. They do not establish content quality, human-evaluation outcomes, benchmark performance, or release readiness.


### Conversation-ingestion input validation — 19 Dec 2026

`remember()` now validates that conversation input is non-empty text before persisting a raw turn. The direct `extract_memories()` API applies the same check before invoking the configured generator. Regression tests cover null, numeric, collection, empty, and whitespace-only inputs and verify that invalid data causes no turn write or generation call.

### Exact-head verification — conversation-ingestion validation

The conversation-input validation passed exact-head CI at `f9794464b91cb780faa04e8f85d3d7fc7de98c99`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370329021 — Python 3.11, 3.12, and 3.13 passed; 706 tests per version, 71 optional PyTorch-dependent skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370333699 — all three Python versions passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370333623 — passed; 92 tests across six focused suites.

This is engineering regression evidence only; no new benchmark, research, or human-evaluation claims are made.


### Gemini provider-response schema validation — 19 Dec 2026

The Gemini client now validates the candidate, content, and parts structure before reading generated text. Malformed candidate shapes, missing/non-list parts, non-text part values, and empty text now produce a sanitized `GeminiError` rather than incidental attribute/type errors. Regression tests cover malformed provider payloads and ensure exception messages do not disclose malformed private content.

### Exact-head verification — Gemini response validation

The provider-response validation passed exact-head CI at `310761e1479ba6e4fb30048ac69f20fff412faf6`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370630654 — Python 3.11, 3.12, and 3.13 passed; 707 tests per version, 71 optional PyTorch-dependent skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370634656 — all three Python versions passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50370634681 — passed; 92 tests across six focused suites.

This is provider-response robustness testing only; no provider-backed generation or paid benchmark call was made.


### User-scope and raw-turn validation — 19 Dec 2026

The SQLite store now rejects blank/non-string user partition keys at every user-scoped read, write, search, history, and deletion boundary. Direct turn insertion also requires non-empty text. The memory API validates user scope before extraction or embedding-provider calls, preventing invalid identity values from reaching provider work. Regression tests exercise invalid user IDs across all store operations and verify invalid turn text or scope does not persist data or trigger provider callbacks.

### Exact-head verification — user-scope validation

These safeguards passed exact-head CI at `ad005d3027aa7b96bfd8f8a380990c5b3129c5f2`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371311650 — Python 3.11, 3.12, and 3.13 passed; 711 tests per version, 71 optional PyTorch-dependent skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371315596 — all three Python versions passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371315583 — passed; 92 tests across six focused suites.

This establishes software regression coverage for local user partition boundaries; it does not substitute for deployment threat modeling, authorization review, or privacy assessment.


### Gemini request-input validation — 19 Dec 2026

The Gemini generation API now rejects non-string or blank prompts and system instructions before attempting provider access. Regression tests verify that invalid request inputs do not call the network client. This complements the earlier malformed-response schema checks.

### Exact-head verification — Gemini request-input validation

The request-input checks passed exact-head CI at `f5f2afa9d53c18d0f4793c6e6dfbb2d1e46804ae`:
- Push CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371821730 — Python 3.11, 3.12, and 3.13 passed; 712 tests per version, 71 optional PyTorch-dependent skips.
- PR CI: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371825989 — all three Python versions passed; same counts.
- CPU-PyTorch runtime: https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50371825767 — passed; 92 tests across six focused suites.

No paid or provider-backed benchmark generation was started.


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



### CLI content-create overwrite flag — 20 December 2026

A final CLI/artifact-writer pass found that `ltm content create --overwrite` allowed the preflight path check to proceed but did not pass the overwrite authorization into `write_content`. The writer therefore still rejected an existing destination. The CLI now forwards the explicit flag, and a command-level regression test verifies the writer receives `overwrite=True`. This was a usability/contract defect; the previous behavior did not overwrite existing files.

Implementation commit: `38acd022c6b1d0369809638dab9b9e3f022f3ea2`.
Regression test/current code head: `96031237c8c1ec282c31d356c8cd4339e80dc0db`.
- Push CI [50607476940](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50607476940): passed on Python 3.11, 3.12, and 3.13.
- CPU-PyTorch runtime [50607476934](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50607476934): the runtime test step passed; workflow cleanup was still completing at the time this note was prepared.

This fix does not change the release decision. PR #4 remains draft and unmerged; independent review, governance, licensing and dataset-rights, human research, budget, and deployment/security gates remain open.


### Content-rating report source preservation — 20 December 2026

The programmatic `validate_content_ratings()` entry point previously relied on its CLI caller to reject output/input path aliases. A direct library caller could set `overwrite=True` and select the ratings CSV, private manifest, or adjudication CSV as the aggregate report destination, replacing original research input. The function now independently validates that its report destination is distinct from all supplied source files before reading or writing. Regression tests cover all three source types and verify bytes remain unchanged.

Implementation commit: `c87797161a8d4387452308edecd2b4a7da7adab5`.
Regression test commit: `41290ab49487cf286f3447ecb8adf8b0446564c9`.
- Standard CI [50608169884](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50608169884): passed on Python 3.11, 3.12, and 3.13.
- CPU-PyTorch runtime [50608169771](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50608169771): passed.

This is a defensive library-API correction; the CLI already rejected these path aliases. It does not change the release decision. PR #4 remains draft and unmerged pending independent review and outstanding governance, licensing, dataset-rights, research-quality, budget, and deployment/security gates.


### Content keyword API-boundary validation — 20 December 2026

A further public-library API pass found that `create_content()` validated the topic, format, length, and retrieval limit, but did not validate `keywords` before constructing the retrieval query. A scalar string was treated as an iterable of characters, while mixed/non-string sequences could fail with an incidental `TypeError` during query construction. The function now accepts only a list or tuple of non-empty strings (or `None`) and rejects malformed values before memory retrieval. A regression test verifies rejection and confirms the retriever is not called.

Implementation commit: `bd358dad3c8807674e2ac390bee798e83d8aa51f`.
Regression test commit: `13bb6434ac16a20943df4e6447d20e163f428164`.

CI for this latest change is pending; no passing status is claimed yet. The change remains on the remediation branch and does not alter the release decision. PR #4 remains draft and unmerged pending independent review and the outstanding governance, licensing, dataset-rights, research-quality, budget, and deployment/security gates.


### Content evaluation whole-dataset preflight — 20 December 2026

A review of the public content-evaluation API found that it validated only case topics before creating its output packet. Generation-specific fields such as content type, length, and keywords were otherwise validated later by `create_content()`, after output directories had been created and earlier cases could already have triggered retrieval/provider calls. A malformed later case could therefore leave a partial evaluation packet and incur unnecessary work.

A shared case validator now checks topic, supported content type, supported length, and keyword shape for every case before output cleanup, retrieval, or generation. The JSON dataset loader uses the same validation. The lower-level `build_content_prompt()` entry point now enforces the same keyword type rules as `create_content()`.

Implementation commits: `f955cda0d84b604e827cab46dab4a889fb933634`, `f7ee1390079e4933d0299412a0afaf47ad9df854`.
Regression test commits: `967c0202ec01d888878e9d3c06329d98944d8ce8`, `caba4831a09585184d0bd00658e348c0d30aabf2`.

CI is pending for this change; no passing status is claimed yet. Changes remain isolated to the remediation branch.


A related case-identity issue was found in the same evaluation boundary: arbitrary or duplicate case IDs could be written into the manifest, although the ratings validator requires stable, unique string case IDs for matched-case analysis. Whole-dataset preflight now also requires each explicit/default case ID to be a unique non-empty string. Regression coverage verifies invalid and duplicate IDs are rejected before output creation or provider/retriever calls.

Implementation commit: `e286f26b0e8d2516e5a9b2a9ca2f1c5b59038144`.
Regression test commit: `533e82a57d3c72cf6a56a9ecb51c6dc71a253941`.
CI is pending for the combined preflight and identity changes.


The first test run for the case-ID guard exposed a test-only assertion-message matcher mismatch (the implementation raised the intended `ValueError`; the test regex expected a different capitalization/word order). The matcher was corrected in `a265cfdb4743bbc855a35b4a87ef7cf8d985e6b5`. The PyTorch runtime workflow passed; the standard push workflow for the corrected test is running.


### LongMemEval adapter whole-dataset validation — 20 December 2026

A further benchmark adapter review found that `run_longmemeval()` assumed each JSON array element was an object and coerced question/session identities with `str()`. Duplicate question IDs were particularly problematic: the adapter uses the question ID as the temporary SQLite user partition, so duplicates could mix separate questions' session memories and then fail during ID mapping or contaminate retrieval. Malformed nested fields could also fail later with incidental exceptions, after initialization.

The adapter now preflights all selected questions before constructing the temporary store or making optional provider calls. It requires unique non-empty string question IDs, non-empty string questions, array-shaped session/evidence fields, aligned session arrays, valid session IDs/dates, valid turn objects/string fields, and a well-formed answer-session ID list. Duplicate session IDs within a question remain permitted because the cleaned benchmark contains intentional repeated session identities and the ranking path deduplicates them.

Implementation commit: `dfa77b341bc2375f2d3a3517aa30bbce504df2de`.
Regression test commit: `a3b5841664aabb1ce510ebdeabc0dad2e89cafcf`.
CI pending; no validation claim yet.


The same evaluation preflight now validates its own control arguments (`include_review`, `random_seed`, and `overwrite`) before output creation. Invalid values could otherwise fail only after output directories were created or an existing packet was cleared. Regression tests cover invalid control values and assert that no output directory is created. This latest extension is pending CI.


The evaluation preflight also now validates the user partition key before any output work. An invalid user ID previously could allow the no-memory draft to be generated and written before the subsequent memory-enabled condition failed at retrieval. The API now rejects non-string/blank user IDs before touching the output directory; a regression test verifies no generation, retrieval, or output creation occurs.


### Validation results for evaluation preflight and LongMemEval adapter — 20 December 2026

The completed content-evaluation preflight and case-identity changes passed standard CI on Python 3.11, 3.12, and 3.13:
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609134221)
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609153499)

The LongMemEval schema/identity preflight passed standard CI on Python 3.11, 3.12, and 3.13:
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609213090)
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609222949)
- [TinyLM optional CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609213063): passed.

The content-evaluation control-parameter and user-ID preflight changes passed standard CI on Python 3.11, 3.12, and 3.13:
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609360233)
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609365076)

The corresponding latest optional CPU-PyTorch runtime check is still running as this note is prepared. No full TinyLM training or provider-backed benchmark generation was launched.


### Release-engineering follow-up and dotenv ignore hardening — 20 December 2026

A final workflow and repository-hygiene pass verified that the checked-in GitHub Actions workflows declare read-only `contents: read` permissions, use commit-SHA-pinned third-party actions, and do not use `pull_request_target`. The full TinyLM training workflow is manual-only and requires explicit boolean confirmation; the separate training pilot requires the owner to select `confirm_training=yes`. No training workflow was dispatched as part of this assessment.

The repository ignore rules previously excluded only the exact `.env` path. They now also exclude dotenv variants such as `.env.local` and `.env.production`, while explicitly retaining `.env.example`. The tracked example was verified after the change.

Implementation commit: `27706dcf02fb915a98fae11f0000f7480421da49`.

Exact-head validation:
- [Push CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609929594): passed on Python 3.11, 3.12, and 3.13.
- [PR CI](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609934360): passed.
- [Optional TinyLM CPU-PyTorch runtime](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50609934454): passed.

The open remediation PR remains a draft targeting the exact current integration branch head and is reported mergeable, but it has not been merged. The main branch remains unchanged. Workflow review is not a substitute for independent security review, owner-controlled branch protection, licensing decisions, research validation, or production deployment approval.


## Workflow artifact-retention follow-up — 20 December 2026

A fresh pass over all ten workflow files on the assessment branch checked every `upload-artifact` use, retention setting, and uploaded path. The four benchmark/retrieval publication workflows upload sanitized aggregate JSON only: LoCoMo and LongMemEval aggregate reports retain for 30 days, PRAGMA aggregate reports retain for 30 days, and MemoryAgentBench structural/audit aggregates retain for 14 days. Their workflow steps explicitly identify that raw dataset/dialogue/history text is not part of the published artifact paths. The TinyLM experiment evaluation workflow likewise sanitizes JSON reports before uploading aggregate metrics for 30 days.

The manual TinyLM training pilot has a separate 30-day artifact containing `training.log` and public-corpus `PROVENANCE.txt`; its upload step explicitly excludes the model checkpoint and generated chat output. This is consistent with the pilot's no-checkpoint-publication control. The standard test, TinyLM runtime-test, environment-smoke, and joint-span-analysis workflows do not upload artifacts.

**Operational caveat:** GitHub Actions artifact retention is a bounded retention control, not a complete data-retention policy. Repository readers with access to workflow artifacts may be able to download them during the retention window; repository-level artifact access and deletion behavior remain subject to GitHub settings and owner governance. The 14/30-day values are workflow-declared settings, not proof that all copies or logs are erased on that schedule. The review checked configured upload paths and retention values; it did not independently inspect every historical artifact payload or repository-level retention override.

**Result:** no new code defect was confirmed in this pass. Keep aggregate-only publication, bounded retention, and explicit exclusion of raw datasets/checkpoints as release controls; retain owner review of artifact access and repository retention settings as an operational gate.


## Dotenv symlink and descriptor-race hardening — 20 December 2026

A targeted follow-up to the local secret/configuration boundary review found that `load_env_file()` checked the owner and mode of the target reached by `.env`, but used path-based `stat()` followed by `read_text()`. It therefore followed a symbolic link to another owner-only file and left a path-replacement window between metadata validation and reading. Existing tests covered broad permissions but not symlink targets or non-regular files.

The loader now opens the dotenv path with `O_NOFOLLOW` where available, adds close-on-exec and nonblocking flags, validates regular-file type, ownership, and owner-only permissions using `fstat()` on the opened descriptor, and reads from that same descriptor. On POSIX systems without `O_NOFOLLOW`, it fails closed rather than claiming race-safe protection. Platforms without that flag receive a symlink precheck, but cannot claim the same atomic no-follow guarantee. Missing dotenv files remain optional; directories and other non-regular targets are rejected.

Regression tests now cover an owner-only symlink target (must not be loaded) and a directory path (must be rejected), in addition to the existing owner-only acceptance and broad-permission rejection cases.

**Commits:**
- `f503c6bddb48a9948c66ffd996aaa740ccf83e37` — no-follow descriptor-based loader.
- `c9e4a91d8e99828252f0257587eb96ed98c55306` — symlink and non-regular-file regression tests.
- `eddc9d7f4474f86a8b86144c2ca73cbded0b310c` — fail closed when POSIX no-follow open is unavailable.

**Exact-head validation for `eddc9d7f4474f86a8b86144c2ca73cbded0b310c`:** push standard CI [50610812010](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50610812010) and PR standard CI [50610817707](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50610817707) passed all Python 3.11/3.12/3.13 jobs; each ran 729 tests with 71 optional-dependency skips. The optional CPU-PyTorch runtime workflow [50610817745](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50610817745) also passed. The standard jobs built and installed the wheel before running the test suite.

**Scope note:** this closes the identified final-component dotenv symlink and path-replacement gap on POSIX systems with `O_NOFOLLOW`; it does not protect against a compromised same-user process, untrusted parent directories, or provide encryption/key management. It is not an independent security audit.


### Dotenv portability correction and final exact-head validation — 20 December 2026

A follow-up portability correction ensures that a missing optional `.env` remains a no-op even on POSIX platforms where `O_NOFOLLOW` is unavailable; an existing dotenv file on such a platform still fails closed because atomic no-follow opening cannot be guaranteed. Commit: `62c8f1693451e7860664530dcf447d9b2ffa99fa`.

At this exact head, push CI [50610964879](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50610964879) and PR CI [50610968595](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50610968595) both passed all Python 3.11/3.12/3.13 jobs. Each job built and installed the wheel and ran 729 tests with 71 optional-dependency skips. Optional CPU-PyTorch runtime [50610968573](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50610968573) passed. This is the latest verified code head; this documentation addendum itself will receive a separate docs-only CI run.

## MemoryAgentBench manifest and reader preflight hardening — 20 December 2026

A follow-up review found that the prepared-manifest reader verified the presence of chunking provenance fields but did not verify several recorded algorithm values, types, or the patched NLTK version floor. The reader now validates the supported sentence splitter, non-pickle punkt_tab/english resource, tiktoken estimator/model/encoding, joiner and oversize-sentence policy, boolean provenance type, NLTK version (at least 3.10.3 within major version 3), and the English Punkt-tab SHA-256 format. Chunk-size agreement is checked before the remaining provenance fields.

A second boundary review found that prepared QA records were not fully validated before token estimation. The reader now preflights selected contexts and QA pairs before estimating prompts or entering any provider/extraction work. It checks context identity and uniqueness, split and chunk-size agreement, chunk text, QA object/question shape, optional QA-pair IDs, and optional answer aliases. Regression coverage includes malformed manifest fields, invalid context/question data, duplicate context identity, scope validation, and a CLI test proving malformed QA data fails before output creation.

The earlier tokenizer security correction remains in force: preparation uses only the plain-text punkt_tab resource and requires NLTK >=3.10.3,<4; no legacy Punkt pickle is downloaded or hashed.

**Exact-head validation at f7eacc374ceeb2ee00ff0d2df8d5ad38affa6eab:**
- Push unit-test workflow [50649679541](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649679541): Python 3.11, 3.12, and 3.13 passed; 746 tests per version, 71 optional-dependency skips.
- PR unit-test workflow [50649686251](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649686251): all three Python versions passed with the same test counts.
- MemoryAgentBench optional-environment smoke [50649686338](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649686338): dependency consistency, tokenizer-resource provenance, and the complete optional-dependency test suite passed; pip check reported no broken requirements.
- TinyLM CPU-PyTorch runtime [50649686256](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50649686256): passed its focused runtime suites (92 tests).

The assessment branch remains separate from main; PR #4 remains draft and unmerged. No paid provider generation, full TinyLM training, or benchmark answer generation was initiated. This engineering checkpoint does not close dataset/source rights, software-license selection, human annotation/adjudication, provider-budget approval, production security/privacy, independent review, branch protection, or owner-approval gates.

### Follow-up validation hardening and exact-head CI — 23 December 2026

The manifest hash validator now checks that the Punkt-tab digest is a string before applying the hexadecimal SHA-256 pattern, so malformed JSON types produce the intended validation error rather than a regex TypeError. The reader preflight also rejects duplicate QA-pair identifiers after string normalization (for example, integer 7 and string "7") and rejects explicit null IDs; these conditions could otherwise collide in prediction/checkpoint identities. Targeted regression tests cover non-string hashes, normalized duplicate IDs, and null IDs.

Exact head 66a0e2c05a0ac3734c3424ecd1871947d6e35891 passed:
- Push CI [51219566397](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219566397): Python 3.11, 3.12, and 3.13 passed; 748 tests per version, 71 optional-dependency skips.
- PR CI [51219574570](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219574570): all three Python versions passed with the same counts.
- MemoryAgentBench optional-environment smoke [51219574577](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219574577): dependency consistency, Punkt-tab resource provenance, and all 748 tests passed with optional dependencies installed; pip check reported no broken requirements.
- TinyLM CPU-PyTorch runtime [51219574517](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219574517): passed its focused runtime suites (92 tests).

The branch remains unmerged and separate from main. This verification does not authorize provider generation or training and does not close legal, human-evaluation, production security/privacy, independent-review, or owner-governance gates.

### Required answer-alias preflight and final CI — 23 December 2026

The prepared-data contract was tightened one step further: each prepared QA pair must contain a non-empty list of non-empty answer aliases. The official preparation pipeline already requires aligned answer lists and emits them for every question; allowing them to be absent in the reader could permit generation of predictions that could not be scored. The CLI resume fixture now matches that contract, and regression coverage checks missing aliases.

Exact implementation/test head b4c34112920647827c3a64e177fde740eae0f9f5 passed:
- Push CI [51219828097](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219828097): Python 3.11, 3.12, and 3.13 passed; 748 tests per version, 71 optional-dependency skips.
- PR CI [51219836107](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219836107): all three Python versions passed with the same counts. The first 3.11 attempt hit a transient PyPI/build-environment BrokenPipeError before tests started; the failed job was rerun, the wheel built successfully, and all tests passed.
- MemoryAgentBench optional-environment smoke [51219836149](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219836149): dependency consistency, tokenizer provenance, and the full 748-test suite passed; pip check reported no broken requirements.
- TinyLM CPU-PyTorch runtime [51219836126](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51219836126): 92 focused tests passed.

No provider-backed benchmark generation or full training was started. PR #4 remains draft and unmerged; the project is not release-approved until the independent research, legal, production security/privacy, branch-protection, and owner-approval gates are cleared.

### QA identity fallback consistency — 23 December 2026

A final compatibility check aligned preflight ID validation with the reader's existing identity fallback: when qa_pair_id is absent, the reader may use qa_pair_ids before falling back to the question index. Preflight now validates that same value and rejects malformed legacy list-valued IDs instead of allowing an identity shape that the checkpoint writer stringifies inconsistently. A regression case covers the legacy list form.

Exact implementation/test head 684919f9c7f8844d128de499ee6437e6a90eeb62 passed:
- Push unit-test matrix [51220073435](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51220073435): Python 3.11, 3.12, and 3.13 passed; 748 tests per version, 71 optional-dependency skips.
- PR unit-test matrix [51220081673](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51220081673): all three Python versions passed with the same counts.
- CPU-PyTorch runtime [51220081468](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51220081468): passed 92 focused tests.
- MemoryAgentBench environment smoke [51220081535](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/51220081535) was still pending at this documentation checkpoint; the immediately preceding implementation head's environment smoke had passed.

No paid provider generation or full training was performed. The PR remains draft and unmerged; legal, human-evaluation, provider-budget, production security/privacy, independent-review, branch-protection, and owner-approval gates remain open.
