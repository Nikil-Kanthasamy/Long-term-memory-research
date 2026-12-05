# Data Retention Inventory

**Status:** operator guide for the research branch; includes a read-only local metadata scanner, not an automated deletion system.

This inventory separates live application records from exported artifacts and copies
held by external systems. Paths below are defaults or common conventions; CLI
arguments can place outputs elsewhere. Always inspect the actual configured paths
before retention work. Do not delete an artifact while a benchmark run, resume,
restore, or evaluation is using it.

## Inventory

| Data class | Typical location / identifier | Sensitivity | Retention and deletion boundary |
|---|---|---|---|
| Live conversation turns and memories | Configured SQLite database (for example, the path selected by the application configuration) | High: raw conversation text, extracted facts, embeddings and lineage | Use `ltm forget-turn` for one source turn and its derived lineage, `ltm forget` for memory-only deletion, or `ltm forget-user` for all live rows belonging to a user. These commands do not purge copies. |
| SQLite backups | Operator-selected path from `ltm backup --output` | High: database contents | Apply an explicit backup retention schedule. Delete expired backup files through the host's approved storage process; verify encrypted/off-host replicas and snapshots separately. |
| Restored database copies | Operator-selected destination from `ltm restore --input` | High | Treat each restored copy as a separate live database. A purge in one copy does not update other copies. |
| MemoryAgentBench prepared/exported inputs | Paths passed to `scripts/export_memoryagentbench.py` and `scripts/prepare_memoryagentbench.py` (often under `data/`) | High: licensed benchmark contexts, questions and answers | Keep local and access-controlled. Remove only after the evaluation and any approved reproducibility window; follow dataset license and institutional retention requirements. |
| Reader predictions | `--output` path passed to `scripts/run_memoryagentbench_reader.py` | Very high: generated answers and benchmark-linked identifiers; may include model output derived from source text | Keep private. Remove after the approved analysis/reproduction period. The adjacent manifest and extraction directory are separate artifacts. |
| Reader manifests and request journals | Default `<output>.manifest.json`; pending request journals adjacent to extraction checkpoint files | Medium/high: configuration, hashes, opaque IDs, timing and run state | Retain with the predictions for reproducibility, or remove as a set once no resume or audit is needed. Hashes are not anonymization. |
| Extraction checkpoints | Default `<output>.extraction/`, including per-context SQLite databases, `progress.json`, and pending journals | Very high: extracted memories, source turns, IDs and temporal lineage | Treat checkpoint SQLite files as sensitive user/benchmark data. Remove only after confirming no resume is needed and the final run is validated. |
| Score reports | Output path passed to `scripts/score_memoryagentbench.py` | Medium: aggregate results, provenance, hashes and configuration | May be suitable for controlled sharing after review; inspect provenance and metadata before publication. |
| Paired score sidecars | Optional `--paired-scores-output` path | High: hashed per-question/context identifiers and binary scores | Keep private; hashes can reveal equality/membership and do not anonymize. Delete with associated reports when the analysis window ends. |
| Cross-run comparison reports | `--output` path passed to `scripts/compare_memoryagentbench_reports.py` | Medium: aggregate deltas and provenance | Review before sharing; it is a separate copy from source reports and sidecars. |
| Content drafts and evaluation artifacts | Output directory passed to the content evaluation workflow; includes drafts, pre-review drafts, `manifest.jsonl`, ratings template and summary | Very high: personalized generated content and a mapping between blind IDs and conditions | Restrict reviewer access. Keep the blind manifest separate from reviewer-facing drafts. Delete drafts, manifest, ratings and intermediate copies under one documented study-retention decision. |
| LongMemEval hypotheses / evaluation outputs | Output path passed to the LongMemEval workflow | High: generated hypotheses and benchmark-linked data | Keep local and remove after approved analysis/reproduction period. |
| Logs, temporary files, caches and copied exports | Host-specific paths, CI logs, editor backups, sync folders and removable media | Variable, potentially high | This repository does not discover or erase these locations. Apply host, CI, sync-provider and media-retention policies separately. |
| Hosted model-provider request/response records | Configured Gemini endpoint and provider account | Potentially very high: prompts, retrieved memories, source text and generated outputs | Governed by provider terms, account settings, region, retention and deletion mechanisms. Local deletion does not delete provider-side records. Verify provider policy independently. |

## Read-only local inventory

The repository includes `scripts/inventory_local_artifacts.py`. Supply each local
file or directory explicitly; the scanner does not search the entire machine:

```bash
python scripts/inventory_local_artifacts.py --root data --root results
python scripts/inventory_local_artifacts.py --root results --output results/artifact-inventory.json
```

It reports paths, categories, sizes, modification timestamps, POSIX mode bits,
and symlink status. It does not open artifact contents, hash files, delete or move
anything, or discover provider-side/cloud copies. The report includes full local
paths, so treat both stdout and any saved inventory as potentially sensitive.
The scanner does not traverse symlinked directories; symlink entries are reported
without following their targets. Classification is heuristic and should be
reviewed before using it to make deletion decisions.

## Operational deletion procedure

1. Identify the exact user, run, study, and artifact paths in scope. Record the owner
   and the retention reason before deleting.
2. Stop writers and confirm there is no active generation, extraction, scoring,
   resume, restore, or review process using those files.
3. Apply the relevant application-level deletion command to live database rows.
   Do not mistake memory-only deletion for raw-turn erasure.
4. Enumerate and separately handle backups, restored copies, benchmark inputs,
   predictions, manifests, journals, extraction stores, sidecars, reports, drafts,
   ratings, logs, sync replicas and host snapshots.
5. Apply the retention/deletion controls of any external provider or storage service.
   Record what was requested and what the provider confirms; do not infer deletion
   from a local file disappearing.
6. Preserve only the minimum audit record permitted by policy. Avoid retaining
   raw text, credentials, or unnecessary user identifiers in deletion logs.

## Important limitations

- There is no universal artifact-discovery or artifact-erasure command. The local scanner only inventories explicitly supplied paths and cannot discover all copies.
- `forget-user` purges only the selected user's rows from the live configured
  SQLite database. It does not traverse the filesystem or enumerate other DB copies.
- POSIX mode `0600` and atomic replacement reduce accidental local exposure and
  partial writes; they do not encrypt data or protect against the owning account,
  root, malware, backups, snapshots, or insecure copies.
- Provider-side retention and deletion are outside this repository's control.
- Follow the benchmark dataset license, applicable research ethics approvals,
  institutional policy and applicable law when defining retention periods.


## CI artifact publication boundary

Retrieval and benchmark workflows may process raw datasets and per-example
cases in ephemeral runners. Public workflow artifacts are intended to contain
aggregate JSON metrics only. The workflows create sanitized copies with
`scripts/sanitize_retrieval_report.py`; raw dataset downloads, per-question/per-case
records, text-bearing cases, predictions, checkpoints, and generated chat are
not artifact upload inputs. GitHub Actions logs and artifact retention remain
separate copies governed by repository/organization retention settings. Review
actual artifact contents and workflow path globs after changing any evaluation
report schema.
