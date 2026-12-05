# Branch integration audit — 5 December 2026

## Decision

**Do not merge or rebase the research branch into `main) blindly.** Preserve the research branch as the source of truth for the current work until a reviewed integration plan is approved. No branch ref was moved, no history was rewritten, and no merge was attempted during this audit.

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
