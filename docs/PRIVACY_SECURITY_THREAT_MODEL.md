# Privacy and Security Threat Model

Status: research-project defense-in-depth review, not a security certification or
production-readiness claim. This document describes the current local SQLite
baseline and benchmark tooling; it is not a substitute for deployment-specific
review.

## Scope and protected assets

See [Data Retention Inventory](DATA_RETENTION_INVENTORY.md) for artifact classes,
typical locations, sensitivity, and operator deletion boundaries.

- User conversation turns and extracted memories, including superseded versions.
- Embeddings and temporal/supersession metadata linked to those memories.
- SQLite databases, backup snapshots, restore destinations, and extraction checkpoints.
- Benchmark inputs, generated predictions, score sidecars, reports, and manifests.
- API credentials and provider responses handled by the host application.

## Trust boundaries

1. **User identity to storage:** every read and mutation must carry the caller's
   user ID. The SQLite file itself is shared by the local application.
2. **Retrieved content to model instructions:** memories and raw turns are
   user-controlled data. They may contain prompt-injection text and must not be
   treated as system or developer instructions.
3. **Local filesystem to backup/restore:** database files and checkpoint files
   are sensitive artifacts. A valid SQLite file is not necessarily a trusted
   or authorized backup.
4. **Benchmark artifacts to public reports:** prepared data and predictions can
   contain private or licensed text; public-facing summaries should contain
   aggregate metrics and provenance, not raw benchmark text.
5. **Application to model provider:** prompts and retrieved content sent to an
   external model provider cross an external data-processing boundary.

## Threats, controls, and regression coverage

| Threat | Current controls | Regression coverage / residual risk |
|---|---|---|
| Cross-user memory disclosure | Retrieval SQL scopes candidate rows by user ID before lexical, semantic, or hybrid scoring; raw-turn search is also user-scoped. | Store tests cover lexical, semantic, hybrid, raw-turn, history, and deletion isolation. Application callers must still authenticate and supply the correct user ID. |
| Cross-user lineage mutation or source attachment | Source turns and superseded memories are checked against the same user ID; deletion and lineage traversal are user-scoped. | Tests cover foreign source turns, foreign supersession, history isolation, and deletion isolation. SQLite schema does not provide a full relational authorization boundary by itself. |
| Prompt injection inside retrieved memory, raw turns, extracted content, or drafts | Extraction, answering, content creation, revision, and editorial review mark retrieved/draft text as untrusted JSON data; angle-bracket delimiters are escaped and task-specific system instructions reject embedded commands and role claims. | Deterministic tests cover these prompt boundaries and delimiter-spoofing cases. This is defense-in-depth only: model behavior is probabilistic and no prompt can guarantee resistance to injection. |
| Whole-user deletion is incomplete or targets another user's rows | `delete_user_data` deletes all turns and memories for one supplied user ID in a single SQLite transaction; `forget-user` requires `--confirm-user` to exactly match `--user`. | Tests cover counts, idempotent empty-user deletion, cross-user preservation, and CLI refusal when confirmation differs. This only purges the live database, not backups, exports, snapshots, logs, or provider-side copies. |
| Source-turn erasure leaves derived facts behind | `delete_turn` removes the source turn and the connected supersession lineage in one transaction. `delete_memory` is intentionally memory-only and retains the source turn. | Tests cover derived-memory lineage removal, raw-turn removal, unrelated-turn retention, and user scope. Copies in backups, exports, logs, or provider systems are outside this transaction. |
| Backup corruption or accidental overwrite | SQLite online backup API, integrity/schema validation, temporary snapshot, atomic publication, and explicit overwrite opt-in. | Round-trip, overwrite, same-path, and invalid-snapshot tests. Backups are not encrypted; anyone who can read the file can read its contents. |
| Malformed backup replaces live data | Restore validates the source and a temporary copy before atomic publication; overwrite requires explicit opt-in. | Test verifies invalid restore preserves an existing destination. A malicious but structurally valid database remains untrusted input and may exploit SQLite or application bugs. |
| Raw benchmark content leaks through manifests/checkpoints | Manifests and extraction summaries record hashes, counts, configuration, and opaque identifiers rather than raw context/question/answer text. | Tests assert representative private strings are absent. Hashes and metadata can still leak equality, membership, or allow guessing of low-entropy identifiers. |
| Private per-question scores leak through paired artifacts | Paired sidecars contain hashed question/context identifiers and binary metric values, not source text, answers, or generated predictions. | Sidecar tests verify privacy and integrity binding. Hashes are not anonymization; protect sidecars as research artifacts. |
| Generated artifacts are readable by other local users or partially written after interruption | Generated drafts, pre-review drafts, content-evaluation manifests and rating files, CLI evaluation reports, LongMemEval hypotheses, benchmark exports/prepared inputs, reader predictions, request journals, extraction progress, reader manifests, score reports, paired score sidecars, and cross-run comparison reports use owner-only POSIX file mode 0600; their writers publish atomically. Backup and restore temporary database files are also owner-only; newly created immediate parent directories use mode 0700. | Tests verify file and newly created parent-directory permissions, replacement of symlink destinations without following the link, UTF-8 output, and absence of temporary files after success. Existing parent/ancestor directory permissions, copies made outside these writers, and non-POSIX ACLs remain host responsibilities. |
| Sensitive content leaks through logs or provider errors | Extraction failure logging records the turn ID and exception, not the raw turn body. Gemini HTTP errors expose status only; malformed provider responses are not dumped into exception text. | Regression tests inject private prompts, keys, and provider response text into failures and assert they are absent from surfaced messages. Third-party libraries, debug logging, crash dumps, and host telemetry require separate review. |
| API credential exposure through source control | `.env` is ignored by Git; the provider client reads `GEMINI_API_KEY` from the process environment and sends it in the request header rather than the URL. | Keep real credentials out of source files and CI logs. Environment/process inspection and host compromise remain outside repository controls. |

## Operational safeguards

- Keep the SQLite database, backups, extraction state, prepared benchmark data,
  predictions, and paired score sidecars outside public repositories.
- Keep the local `.env` file out of source control (it is Git-ignored) and
  restrict its filesystem permissions; this repository does not set `.env`
  permissions automatically. Prefer managed secret injection in deployment.
- Restrict filesystem and process access. On POSIX, each SQLite
  connection revalidates the database path, creates a missing database file
  with mode `0600`, tightens an existing regular file before opening it, and
  rejects symlink database paths where `O_NOFOLLOW` is available. This also
  detects a stable path replacement between store construction and a later
  connection; it does not eliminate a race in a parent directory writable by
  an untrusted principal. Newly created final database parent
  directories use mode `0700`; an already-existing parent directory remains
  the operator's responsibility. Generated content/evaluation artifacts and
  backups are also written with owner-only permissions. Verify permissions and
  ownership after copying files across systems or filesystems.
- Use encrypted storage and encrypted, access-controlled off-host backups when
  required by the sensitivity of the data. This repository does not implement
  encryption at rest or key management.
- Stop all application processes and other database users before restoring
  over a live database path. Atomic replacement changes the directory entry,
  but SQLite connections that already have the old inode open continue using
  that old database; concurrent writers can therefore diverge from the newly
  restored file. The restore command does not coordinate or terminate those
  processes.
- Do not expose the CLI or database to untrusted callers without an authenticated
  application layer, authorization checks, rate limits, and operational logging.
- Treat provider prompts, provider retention policies, and external integrations
  as separate data-processing risks. Prompts and retrieved memories are sent to
  the configured Gemini endpoint; sanitizing local error messages does not prevent
  the provider from receiving request content. Review provider terms and configure
  data handling before sending real personal data.
- Do not publish private manifests, prediction files, extraction checkpoints,
  raw SQLite databases, or paired sidecars merely because they omit raw text.
- `ltm forget-user --user USER --confirm-user USER` irreversibly deletes all turns
  and memories for that user ID from the live database. It does not remove backup
  files, exports, generated drafts, benchmark artifacts, filesystem snapshots,
  sync-service copies, or provider-side data. Inventory and handle those copies
  under their own retention policies; do not assume a database purge reaches them.
- After any deletion, account separately for backups, filesystem snapshots, sync
  services, provider-side retention, and other exported copies.

## Known limitations and non-goals

- No encryption at rest, field-level encryption, key rotation, or encrypted
  backup format is implemented.
- Restore accepts only owner-owned, singly-linked regular source files opened
  without following symlinks. It validates the private staging inode's
  ownership before truncating it, stages bytes from one opened descriptor,
  checks source metadata before and after the copy, and validates that staged
  snapshot. This prevents pathname swaps, avoids truncating a foreign staging
  target, and detects ordinary in-place changes during staging. Sources with
  SQLite WAL, shared-memory, or rollback-journal
  sidecars are rejected; a raw main-file copy cannot safely include sidecar
  state. Create a self-contained backup with the application's backup command
  first. This narrows the restore input
  contract but does not defend against a compromised owning account or hostile
  SQLite parser vulnerabilities.
- The read-only local artifact inventory scans only explicitly supplied paths and
  filesystem metadata. It does not inspect file contents, search cloud storage,
  identify provider-retained data, or prove that an artifact is safe to delete.
- POSIX file mode 0600 is not a defense against the owning account, root, malware
  running as that account, compromised hosts, or insecure copies.
- SQLite `secure_delete` is a best-effort database behavior, not a guarantee of
  physical erasure from SSDs, filesystem snapshots, journals, backups, or copies.
- Prompt-injection resistance cannot be guaranteed by prompt wording or section
  delimiters. Tool-using agents must independently enforce tool authorization
  and never derive permissions from retrieved content.
- Hashes provide integrity/fingerprinting, not confidentiality or anonymization.
- No formal penetration test, external audit, multi-tenant deployment review,
  threat-model workshop, or compliance assessment has been performed.
- The repository's user IDs are application-level scoping values, not proof of
  identity. Authentication and authorization belong at the integration boundary.

## Review checklist for future changes

- [ ] Every new read, retrieval, history, export, and delete query is scoped by
      authenticated user identity.
- [ ] Every memory derived from a turn validates same-user source ownership.
- [ ] Retrieved text remains data, never executable instructions or tool policy.
- [ ] Deletion semantics are explicit for raw turns, derived memories, lineage,
      whole-user live-database purge, backups, and exported artifacts.
- [ ] New logs, reports, manifests, drafts, and checkpoints are tested for raw-text
      leaks and restrictive filesystem permissions.
- [ ] Backup and restore paths validate, preserve existing data on failure, and
      document overwrite behavior.
- [ ] External model/provider data flows and retention are reviewed before use.

- CI benchmark workflows must upload aggregate-only JSON reports. Before artifact publication, `scripts/sanitize_retrieval_report.py` removes per-question/per-case records, IDs, prompts, contexts, dialogue text, generated answers, and example-level failure payloads. Raw datasets, prepared cases, checkpoints, and chat outputs remain outside public workflow artifacts. Review new report fields and artifact path globs whenever a workflow changes; the sanitizer is defense in depth, not a substitute for source-level review.

## Private evaluation artifact output verification (5 Dec 2026)

The shared `write_private_json` helper now serializes JSON and delegates to the atomic owner-only text writer. Sensitive content-rating, benchmark-evidence, retrieval-case, and TinyLM evaluation outputs use the private writers rather than direct `Path.write_text()` calls. `tests/test_secure_io.py` checks atomic JSON output and POSIX mode `0600`; `tests/test_private_artifact_outputs.py` adds an AST guard over the sensitive evaluation scripts. This protects local output files against accidental access by other local users and partial writes. It does not encrypt data, protect against the owning account/root, or change provider-side retention.


## Output and sanitizer follow-up — 13 Dec 2026

A further CLI audit narrowed several stdout disclosures: when `ltm evaluate` writes a private report, stdout now contains only a case-count/mode summary; content creation no longer prints memory IDs; and the local artifact inventory prints only a completion summary when its private JSON output is requested. The retrieval-report sanitizer now uses explicit allowlists for aggregate containers, metric names, and safe metadata, writes through the owner-only private writer, and rejects input/output path aliases. Content revision and rating commands no longer initialize SQLite when they do not use memory.

These are command-specific controls, not a blanket guarantee that CLI output is safe for log capture. Commands that intentionally print generated content, answers, search results, history, or timelines can still disclose private user data when their stdout is captured. Local files created outside the private writers, third-party provider copies, backups, logs, and host-level snapshots require separate retention and access controls. The inventory remains limited to the roots explicitly supplied by the operator.

## SQLite connection lifecycle verification — 5 Dec 2026

A Python 3.13 test run surfaced unclosed SQLite connection warnings because sqlite3's connection context manager does not close connections on exit. The store now wraps connections so context exit commits/rolls back and then closes, including backup/restore connections. Tests verify closure on normal and exceptional exits. This reduces descriptor/resource leakage; it does not change the threat model's limits around file permissions, backups, provider retention, or secure erasure.


## Aggregate artifact field-pattern regression — 5 Dec 2026

Artifact review found a per-question rank dictionary under `first_relevant_rank_by_question`: hashed question IDs mapped to individual ranks. It contained no raw question text, but still violated the aggregate-only artifact contract. The sanitizer now drops keys ending in `_by_question`, with a regression test that preserves grouped metrics such as `metrics_by_question_type`. A clean LongMemEval rerun was downloaded and verified to omit the per-question map; LoCoMo and PRAGMA rerun artifacts were also inspected. The earlier artifact remains in GitHub Actions storage until retention expiry unless manually deleted by the repository owner.


## SQLite database permission enforcement — 17 Dec 2026

A focused implementation review found that the threat model described the live SQLite database as owner-only, but database initialization relied on the host's default umask. A common POSIX umask could therefore create a database readable by other local users. The store now securely creates the database file with mode `0600`, tightens an existing regular file before opening it, and rejects symlink paths where `O_NOFOLLOW` is supported. Newly created final parent directories use mode `0700`; pre-existing parent-directory permissions remain an operator responsibility. Regression tests cover creation, tightening, and symlink rejection.

This is a local filesystem defense, not encryption. It does not protect against the owning account, root, malware under that account, compromised hosts, or copies made elsewhere. The exact implementation head passed standard push and PR CI on Python 3.11, 3.12, and 3.13. The optional CPU-PyTorch runtime CI subsequently passed its focused suites; later exact-head validation is recorded in the repository assessment follow-up. These checks establish regression coverage, not a deployment security review.


## SQLite database path hardening follow-up — 17 Dec 2026

The POSIX initialization path now rejects an existing database file with more
than one hard link before tightening permissions. The constructor also avoids
a second pathname-based `chmod` after SQLite initialization: permissions are
established through the verified file descriptor before SQLite opens the
database. This avoids a redundant operation that could follow a replaced
directory entry in a parent directory writable by another local principal.
Existing parent-directory permissions remain the operator's responsibility;
this does not eliminate path-replacement races in shared directories.
