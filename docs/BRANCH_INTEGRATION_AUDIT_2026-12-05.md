# Branch integration audit — 5 December 2026

## Decision

**Do not merge or rebase the research branch into `main` blindly.** Preserve the research branch as the source of truth for the current work until a reviewed integration plan is approved. No branch ref was moved, no history was rewritten, and no merge was attempted during this audit.

## Repository snapshot

- Repository: `Nikil-Kanthasamy/Long-term-memory-research`
- Research branch: `research/long-term-memory-starter`
- Research head inspected: `0e92b9274fae0e119639ff07a501d2d51e545f9c`
- `main` head inspected: `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`
- Common merge base reported by GitHub: `8f6c19d028cbcb9614063669b931d97a71647807`
- Compare result: research branch is 1,110 commits ahead and 6 commits behind `main`.
- Pull request #1 is open, GitHub reports `mergeable=false` and `mergeable_state=dirty`.
- The PR reports 163 changed files (+21,503 / -1) and 1,110 commits.
- No PR reviews were returned by the reviews endpoint at the time of this audit.
- Latest standard CI run inspected: 47470236738, completed successfully on the research head. The documented matrix reports 327 passing tests per Python 3.11, 3.12, and 3.13, with 56 optional PyTorch tests skipped per version.

## What the six commits on main contain

Comparing the common merge base with `main` identifies six commits:

1. `7daaceb` — Add paired memory versus no-memory QA evaluation.
2. `349b114` — Add synthetic held-out memory QA evaluation cases.
3. `08f2df5` — Test invalid and duplicate span predictions.
4. `e459412` — Require complete eligible span evaluation coverage.
5. `6af9e06` — Add fixed span-width penalty to joint span decoder.
6. `fa468bd` — Restore main after accidental branch-targeted file update.

The net tree difference from the merge base lists four paths:

- `examples/tiny_lm_memory_qa_eval.jsonl`
- `scripts/analyze_tiny_lm_joint_span_errors.py`
- `scripts/evaluate_tiny_lm_memory_qa.py`
- `tests/test_tiny_lm_joint_span_error_analysis.py`

The corresponding versions on `main` and the research branch have different Git blob hashes. These paths require content-level reconciliation; matching filenames do not mean the changes are equivalent. The evaluation JSONL is especially different in schema and scope: main has a compact question/answer/memory format, while the research branch has identified cases with memory lists, expected answers, and irrelevant-memory controls. The research version of `scripts/evaluate_tiny_lm_memory_qa.py` is substantially longer (434 lines versus 117 lines in the inspected main version).

## Safe integration procedure

1. Keep `research/long-term-memory-starter` unchanged as the protected working branch.
2. Fetch and inspect the latest `main` and research heads again immediately before integration; branch refs may move after this report.
3. Create a new integration branch from the latest `main`. Do not force-push either existing branch.
4. Reconcile the four overlapping paths explicitly. Preserve the stronger test coverage and evaluation protocol only after reviewing semantic differences; do not resolve by blindly choosing one side.
5. Bring the research implementation into the integration branch using a reviewed merge/cherry-pick or curated tree transfer. Because the PR carries 1,110 commits, first establish whether that history is intentional and useful to retain. If not, prefer a curated integration with a documented provenance link to the research head rather than importing unrelated or accidental history.
6. Run the full standard matrix, optional MemoryAgentBench dependency smoke, joint-span analysis tests, and relevant offline benchmark tests on the integration branch.
7. Review the resulting diff for secrets, generated datasets, local databases, benchmark dialogue/question-answer data, prediction rows, model checkpoints, and license notices. Confirm that only permitted aggregate artifacts are publishable.
8. Obtain human review and explicit owner approval before merging to `main`.

## Work not authorized or performed by this audit

- No merge, rebase, cherry-pick, force-push, branch deletion, or PR closure.
- No Gemini or other paid provider calls.
- No dataset redistribution or license selection.
- No claim that CI success proves benchmark answer quality or production readiness.

## Next integration gate

The next engineering task is a reviewed, path-by-path reconciliation of the four overlapping files on a disposable integration branch. The research branch remains the working source until that branch passes all relevant tests and the project owner approves the integration.

## Isolated integration snapshot and validation

A non-destructive integration branch was created from the inspected `main` head:

- Integration branch: `integration/research-audit-2026-12-05`
- Base commit: `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`
- Initial snapshot commit: `6cfca3463c6aaa5ca22099a7d53c9e9c64acc06f`
- Latest synced integration commit: `5b5b4359c37c46fef0ac37c1badba180a551ed9c`
- Research tree synced into that snapshot: `d4ec2d092f52b9546f615b6f6cd9644a6545c7e9`
- Latest standard integration CI: [run 47552960110](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552960110) — passed on Python 3.11, 3.12, and 3.13.
- Latest standard research-branch CI: [run 47552946076](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552946076) — passed on Python 3.11, 3.12, and 3.13.

The integration snapshot uses the research-branch versions of the four overlapping paths, based on the inspected compatibility differences:

- The research QA fixture uses identified cases, a list of memory records, canonical expected answers, and optional irrelevant-memory controls. This matches the expanded research evaluator's input contract; the older main fixture uses a different compact schema.
- The research evaluator compares no-memory, relevant-memory, and (where provided) irrelevant-memory conditions, reports generated-answer metrics separately from retrieval-only evidence, and includes fact-cluster bootstrap and teacher-forced likelihood diagnostics. The older main evaluator is a smaller byte-tokenizer paired-F1 diagnostic. The research evaluator is the intended protocol for the current TinyLM experiment; the main version remains recoverable from the parent history.
- The research span-error analyzer retains the joint-boundary summary metrics and adds explicit rejection of empty expected answers; its test suite covers that edge case.

This is a deliberate tree-snapshot integration, not a merge of the 1,110-commit research history. The research branch remains intact. The integration branch is still isolated and is not merged into `main`; the project release gates and explicit owner approval remain outstanding.

## Latest branch snapshot verification

After the private-output hardening and status-document updates:

- Research branch head: `b3888edda72ce7565a597a77929d6558d6407ff8`
- Integration branch head: `20b6b9ea599b1ae3271da31c0d2207e272014e11`
- Both commits point to the identical tree: `ae617817e95d49676a94dcdbc6af79e7cc994bf1`.
- Latest integration matrix: [run 47553143357](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47553143357) — success.
- Latest research matrix after the status-document update: [run 47553086843](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47553086843) — success.
- Current compare counts: research branch is 1,125 commits ahead and 6 behind `main`; isolated integration branch is 7 commits ahead and 0 behind `main`.
- The original PR #1 still targets `main` from the research branch and remains dirty/not mergeable. The integration branch has not been made into a PR and has not been merged.

The snapshot is therefore reproducible and standard-CI green on both branches, while the original history divergence and external research/release gates remain open.


## Addendum — current integration review snapshot

This addendum supersedes the earlier "Latest branch snapshot verification" counts above; those counts describe the historical snapshot at the time they were written.

- Current curated integration head at PR #3 creation: `c812c7bff976460aaf5019e36c15b8fa9f49e074`.
- Current comparison with `main`: 9 commits ahead, 0 behind; 165 changed files.
- Curated integration PR: [PR #3](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/pull/3), open as draft. GitHub currently reports it as mergeable, but it has not been reviewed or merged.
- Latest standard matrix on this head: [run 47553801379](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47553801379), successful on Python 3.11, 3.12, and 3.13.
- Each matrix job built and installed the wheel, ran the installed `ltm` CLI from outside the checkout, and ran 329 tests successfully; 56 optional PyTorch-dependent tests were skipped in this standard environment.
- The optional PyTorch/TinyLM workflow is a separate gate. The standard test matrix's skipped tests do not count as model validation.
- The initial documentation-only completion-readiness PR #2 was corrected after the repository-wide branch discovery; it now explicitly distinguishes the minimal `main` branch from the complete integration snapshot.

The recommended next step is human review of PR #3, including its 165-file diff and release gates. Do not merge solely because standard CI is green.


## Status refresh — repeat TinyLM validation and current PR head (5 Dec 2026)

This note supersedes older branch-count and PR-head figures above for the current review state.

- The integration branch now includes the repeated TinyLM validation record and its aggregate-artifact audit. The source and integration trees are being kept in sync; no changes are being made to `main`.
- Immediately before this status refresh, the integration branch compared with `main` at 13 commits ahead, 0 behind, with 165 changed files.
- PR #3 remains open as a draft, targeting `main`; GitHub reports it mergeable, but it is not approved or merged.
- The latest integration matrix on the then-current PR head passed all Python 3.11, 3.12, and 3.13 jobs: [run 47554322914](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554322914). A second overlapping matrix also passed: [run 47554327919](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554327919). Each job built and installed the wheel and passed 329 tests, with 56 optional PyTorch tests skipped.
- Research-branch documentation commits recording the repeat TinyLM result passed standard CI: [run 47554288712](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554288712).
- PR #1 remains open and dirty/not mergeable because it targets `main` from the long-diverged research history. PR #3 is the curated integration candidate; keep it draft until external review and owner approval.
- The MemoryAgentBench full-scope no-call workflow [run 47552802998](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998) was still in progress at the last check, specifically during its no-call token/request preflight step. It has a 30-minute job timeout; no paid provider calls are authorized or performed.


## Status refresh — current curated PR head (5 December 2026)

- Integration head before this note: `a17bc0e9d2e40bc79a37961995773f709c155315`; compare with `main`: 29 commits ahead, 0 behind, 165 changed files.
- The research and integration branch trees match at this checkpoint; branch histories remain separate.
- PR #3 remains open as a draft and is mergeable according to GitHub, but is not approved or merged.
- Exact-head standard CI passed twice: [run 47555140712](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47555140712) and [run 47555145002](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47555145002), each with 330 tests passing on Python 3.11–3.13 and 56 optional PyTorch skips.
- MemoryAgentBench no-call full-scope preflight [run 47552802998](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552802998) passed and repeated the earlier request/token estimate without making provider calls. Optional environment smoke [run 47554708319](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554708319) also passed.
- Retrieval reruns passed for LongMemEval [47554701116](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701116), LoCoMo [47554701104](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701104), and PRAGMA [47554701121](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701121). The fusion results are dataset-specific: RRF improves PRAGMA but harms LoCoMo and LongMemEval.
- Corrected full CPU TinyLM workflow [run 47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086) was still running at this refresh. Do not report it as passed until its final status and sanitized artifact are inspected.
- Human evaluation, license/rights decisions, external deployment review, and owner approval remain release blockers. `main` is unchanged.



## Status refresh — sanitizer hardening and current review head (5 December 2026)

- Integration head: `5d6807c3720e0c99a12dbd307b336f22f6307c3f`; research head: `9a0a2fd1af435cf215c0f2e56b148a97ef23ac0c`. Both point to identical tree `acd420c940e48ff73c11c79fc85851b1fa8d4aa2`.
- Integration compares 37 commits ahead / 0 behind `main`, with 165 changed files. `main` remains at `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`.
- PR #3 remains open, draft, and unmerged. Latest PR-head standard CI passed twice on Python 3.11, 3.12, and 3.13: [47556235561](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556235561) and [47556234260](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556234260).
- The corrected TinyLM full CPU/PyTorch workflow [47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086) passed all steps. Its 43-file aggregate-only artifact was downloaded and inspected; SHA-256 `416738c205149ccf97cc0790743b7fa6f4ef196e7617fbc06b3f4c6d1c21a34e`.
- A follow-up sanitizer review identified direct `relevant_memory` / `irrelevant_memory` aliases as a possible bypass of the input-field redaction list. Those aliases are now explicitly removed and regression-tested on both branches. Current-head standard CI passed after this change.
- Retrieval reruns for LoCoMo [47556220175](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556220175) and PRAGMA [47556220113](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556220113) were started after sanitizer changes; LoCoMo has passed, PRAGMA was still running at the time of this note.
- Human ratings, evidence annotation/adjudication, software-license choice, third-party source-rights review, provider budget approval, external deployment/security review, and owner approval remain open. No merge or change to `main` was performed.


## SQLite connection lifecycle follow-up — 5 December 2026

A Python 3.13 CI log review found repeated `ResourceWarning: unclosed database` messages: sqlite3's connection context manager commits or rolls back but does not close the connection. The store now uses a connection subclass that closes in `__exit__`, and all store/backup/restore connection paths use it. Regression tests verify closure after both normal and exceptional context exits. Research and integration branches have identical tree SHA `8227008af213ad17a8abcbaac43402d07bd3f856`. Latest standard CI passed on both branches: research [47556632971](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556632971), integration [47556673350](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556673350) and [47556669052](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556669052). Each matrix ran 332 tests on Python 3.11–3.13 with 56 optional PyTorch skips; the Python 3.13 logs no longer emitted unclosed-database warnings.


## Aggregate artifact audit follow-up — LongMemEval question-rank map (5 December 2026)

A second inspection of the post-hardening LongMemEval retrieval artifact [run 47556220165](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47556220165), artifact 15947609644, found a 470-entry `first_relevant_rank_by_question` mapping. Its keys were hashed question IDs and its values individual ranks; no raw question text was present, but it still violated the aggregate-only artifact contract. The sanitizer now drops keys ending in `_by_question`, and a regression test confirms grouped aggregate metrics remain.

The clean LongMemEval rerun [run 47557251780](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251780), artifact 15948651354, was downloaded and inspected: the per-question map and question IDs are absent; aggregate metric values match the earlier run. Artifact SHA-256: `0641a4e12b69391decec7394e9bfc7f1272d1ce4fd9e31b876ba4ddf57b878a0`. Post-hardening LoCoMo [47557251712](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251712) and PRAGMA [47557251717](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251717) reruns also passed; their downloaded artifacts contain aggregate summaries only.

The earlier artifact 15947609644 remains in GitHub Actions artifact storage until its retention expiry (4 January 2027) unless the repository owner deletes it manually. It contains pseudonymous IDs and ranks, not raw question text, but should not be described as aggregate-only. The sanitizer fix passed standard CI on both branches.


## Full TinyLM workflow and aggregate artifact verified — 5 December 2026

The sanitizer-hardened full CPU/PyTorch workflow [run 47557251696](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251696) passed all 40 steps. Artifact 15948956160 was downloaded and inspected: 43 JSON files; no checkpoints/weights, logs, raw QA/dialogue/memory text, or per-question rank maps. The aggregate numeric relevant-memory metrics remain available. SHA-256: `c356d0307a98b75a9ad4d4f080233277b2c7b0534451f097c3efd5804806b026`.

The run confirms TinyLM remains below the answer-generation gate: exact free-generation accuracy is zero in the tested synthetic and unseen-fact QA conditions, even where retrieval found gold evidence. LongMemEval full-session BM25 retrieval (500 questions) is strong (MRR 0.90635; recall@10 0.982), but this is retrieval-only. Oracle-evidence span selection averaged 0.0333 exact-span accuracy over three seeds. Keep TinyLM experimental; do not promote it to the production/default generator.


## Workflow token-permission hardening — 6 December 2026

A review of all nine GitHub Actions workflows found four workflows without an explicit token-permission declaration: `.github/workflows/tests.yml`, `joint-span-analysis-tests.yml`, `tiny-lm-tests.yml`, and `tiny-lm-training-pilot.yml`. These workflows do not require repository write access. Added top-level least-privilege permissions (`contents: read`) to each. The other five workflows already declared `contents: read`.

- Updated integration branch head: `6ecb579e15a6a356bb709b3dd0e3fb78415dde9a`.
- Exact-head standard CI: [run 47594969497](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47594969497) passed wheel build/install and all three Python jobs (3.11, 3.12, 3.13).
- Each Python job passed 332 tests with 56 optional PyTorch tests skipped; no failures.
- PR #3 remains open, draft, mergeable, and unreviewed; it now compares 58 commits ahead / 0 behind `main`, with 165 changed files.
- `main` remains unchanged at `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`.

This change narrows the GitHub Actions token available to these jobs. It does not replace repository-level Actions settings, branch protection, external security review, or owner approval. No branch was merged and no provider-backed benchmark calls were made.


## Retrieval API input validation — 6 December 2026

Code review found that `MemoryStore.search()` and `MemoryStore.search_turns()` accepted invalid result limits. Zero returned no results, negative values produced surprising Python-slice behavior, and non-integer values raised inconsistent exceptions. Both public retrieval methods now reject booleans, non-integers, zero, and negative limits with a consistent `ValueError` stating that the limit must be a positive integer. Added regression tests for both APIs.

- Code commit: `0633d1ea684ffd8a1700ee64cc47c482bd1fb56e`.
- Regression-test commit: `348c7784f0dbc857b042d60e288fd9ff99098d85`.
- Exact PR-head CI [run 47595119121](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47595119121) passed wheel build/install and all three Python jobs.
- Each Python 3.11, 3.12, and 3.13 job passed 334 tests with 56 optional PyTorch skips and no failures.
- The change is isolated to retrieval argument validation; default valid limits and ranking behavior are unchanged.

This closes the identified API-boundary defect. It does not close external review, release, or benchmark-quality gates.


## Pull-request governance and base-branch protection check — 6 December 2026

- PR #3 is open as a draft and GitHub reports it mergeable; the review-submissions endpoint currently returns no reviews. Keep it draft until the complete diff receives human review and the repository owner approves release.
- PR #1 remains open, non-draft, and not mergeable: it proposes the 1,100+ commit divergent research history directly into `main`. Do not merge it as a substitute for curated PR #3.
- PR #2 is closed and unmerged.
- The GitHub branches listing reports `main` as `protected: false`. The integration could not read the branch-protection endpoint (HTTP 403), so repository ruleset coverage could not be verified. The owner should verify and configure appropriate required checks/review protection in GitHub repository settings before merge; do not assume that green CI or a mergeable PR enforces review.
- `main` remains at `fa468bdca2fb3d3cbf3ae5b7e83c19b3e3460fad`; no merge was performed.

## Memory API preflight validation — 6 December 2026

The public `retrieve()` path previously attempted an embedding-provider call before `MemoryStore.search()` rejected an invalid result limit. `answer()` inherited the same unnecessary provider work. Added matching positive-integer validation at the memory API boundary so invalid limits fail before embedding or answer generation. Regression tests cover zero, negative, boolean, float, and string limits for both APIs and assert that neither provider function is called.

- Code commit: `1ffc3dd7f35469e7532242e6bfd68b0eb60170bb`.
- Regression-test commit: `46fa3aecbb03c2201492643d98ee8d5f24cf7d74`.
- Exact-head CI [run 47595465034](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47595465034) passed wheel build/install and all Python 3.11, 3.12, and 3.13 jobs.
- Each job passed 336 tests with 56 optional PyTorch skips and zero failures.
- No provider-backed benchmark or paid API calls were made by this validation.
