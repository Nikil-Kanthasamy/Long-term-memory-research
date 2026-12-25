# Runtime security and data-integrity review — 2026-12-19

## Scope

Reviewed the remediation branch at `e0ad5886fe15e234e6c801e5ebcfd80884bc4f58` on 2026-12-19. This pass inspected:

- `src/ltm/store.py`: SQLite initialization and migrations, database snapshot validation, backup/restore, memory insertion, retrieval, lineage, and deletion.
- `src/ltm/secure_io.py`: atomic private text/JSON/checkpoint writes and private log opening.
- `src/ltm/memory.py`: extraction validation, retrieval, historical queries, and grounded answer prompt construction.
- `src/ltm/content.py`: memory-aware prompt construction, revision, editorial review, and output writing.
- `src/ltm/llm.py`: Gemini request construction, response validation, and error handling.
- Repository tree and the current branch head/CI metadata.

This is a source review, not a penetration test, production deployment review, or independent security audit.

## Positive controls observed

- SQLite user partition keys are validated at API boundaries; SQL operations use bound parameters.
- Database initialization rejects POSIX symlink database paths where `O_NOFOLLOW` is available, checks regular-file ownership and hard-link count for existing databases, and tightens file mode to owner-only.
- Database schema triggers enforce same-user source-turn and supersession references, allowed statuses, and linear supersession lineage.
- Memory writes validate confidence/importance, identifiers, timestamps, and finite embedding vectors. Batch writes execute within one transaction.
- User deletion and turn deletion are transactional and explicitly scoped by user ID. Turn deletion removes dependent memory lineage when no other provenance remains.
- Backup and restore validate SQLite integrity and expected schema before atomic publication; overwrite is explicit by default.
- Private output helpers use same-directory temporary files, owner-only POSIX modes, fsync, and atomic replace or no-clobber publication. Log opening rejects symlinks and multiply-linked files.
- Retrieved memory and conversation text are serialized as JSON and delimited as untrusted data in extraction and answering prompts. Content creation similarly labels retrieved memories as untrusted.
- Provider error messages avoid echoing submitted prompt bodies or raw HTTP error bodies.

## New confirmed findings

No additional high-confidence exploitable defect was confirmed in this pass. No code change is proposed solely on speculative grounds.

## Residual risks and review limits

- Local filesystem safety still depends on operator-controlled parent directories. File mode 0600 and symlink checks do not provide encryption at rest, protect against a compromised same-user process, or secure backups and filesystem snapshots.
- SQLite `secure_delete` is not a substitute for encryption, secure key management, storage-layer sanitization, or backup lifecycle controls.
- The CLI and library are local research tooling; this review does not establish production authentication, authorization, tenant isolation across a service boundary, rate limiting, or deployment hardening.
- Prompt delimiting reduces instruction-confusion risk but cannot guarantee that a language model will never follow malicious retrieved content. Provider-side retention and processing remain separate privacy concerns.
- The Gemini client has only basic timeout/error handling and was not subjected to network fault injection, provider contract testing, quota stress testing, or adversarial response fuzzing in this pass.
- This review did not execute destructive deletion against real user data, test crash consistency on multiple filesystems, run fuzzers, or conduct a full manual review of every script and workflow.
- The branch remains unprotected and unsigned commits are not verified. Human review and required status-check enforcement remain governance gates.

## Status

This review does not change the release-readiness decision. Keep PR #3 and PR #4 unmerged and keep `main` unchanged until independent human review, branch/ruleset enforcement, software licensing and dataset-rights decisions, content-quality evaluation, and deployment privacy/security sign-off are complete.
