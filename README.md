# Long-term Memory Research

This repository contains a research implementation of a persistent, user-scoped
long-term memory system, content-generation workflows, and reproducible memory
benchmark tooling. It is an evolving research project, not a production-ready
multi-tenant service.

## Privacy and data lifecycle

See [Privacy and Security Threat Model](docs/PRIVACY_SECURITY_THREAT_MODEL.md) and [Data Retention Inventory](docs/DATA_RETENTION_INVENTORY.md)
for trust boundaries, regression coverage, data-flow risks, and known limitations.

The local SQLite database and covered generated/benchmark artifacts are written
with owner-only POSIX permissions where supported. Atomic replacement is used
for private output files and benchmark checkpoints. SQLite connections enable
secure_delete and a 5-second busy timeout. These are defense-in-depth controls,
not encryption or guaranteed physical erasure.

### Deletion

- ltm forget --user USER --memory-id ID removes one memory but retains its
  source conversation turn.
- ltm forget-turn --user USER --turn-id ID removes a turn and its connected
  derived-memory lineage.
- ltm forget-user --user USER --confirm-user USER removes all turns and
  memories for that user ID from the live database. The confirmation value must
  exactly match the user ID.

**Deletion scope:** these commands do not erase database backups, exported files,
generated drafts, benchmark inputs/predictions/checkpoints, filesystem snapshots,
sync-service copies, or provider-side data. Handle those copies under their own
retention policies. Do not interpret live-database deletion as complete erasure
from every system.

### Inventory local research artifacts

The read-only inventory reports file paths, categories, sizes, modification
times, POSIX modes, and symlink status. It never reads file contents, hashes
files, or deletes anything. Supply only the local roots you want inspected:

    python scripts/inventory_local_artifacts.py --root data --root results --root content

To save a private JSON inventory:

    python scripts/inventory_local_artifacts.py \
      --root data --root results --root content \
      --output results/local-artifact-inventory.json

The inventory covers only the paths supplied. It cannot discover provider-side
copies, cloud snapshots, unmounted backups, deleted-file remnants, or files
outside those roots. Review the inventory before any manual retention or
deletion action; the command itself is deliberately non-destructive.
