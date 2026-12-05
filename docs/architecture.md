# Architecture and design decisions

1. **Ingestion:** append each input turn to SQLite before network calls. Raw turns provide provenance; they are not automatically injected into prompts.
2. **Extraction:** one Gemini text model proposes standalone durable facts as JSON. Extraction failure must not lose the raw turn.
3. **Memory record:** content, category, importance, confidence, source turn, timestamps, status, and optional embedding.
4. **Deduplication:** exact duplicate guard in this baseline. Next add semantic duplicate detection and conflict resolution.
5. **Retrieval:** cosine similarity over stored Gemini embeddings plus lexical overlap. Without an API key, lexical retrieval is used.
6. **Generation:** retrieved memory is supplied as evidence with an explicit abstention instruction.
7. **Deletion:** `forget` hard-deletes one memory record but deliberately retains its source conversation turn. `forget-turn` atomically deletes a raw turn and all memory records in its connected supersession lineage, including corrected descendants. Both operations are user-scoped. New memory records with a `source_turn_id` are rejected unless that turn belongs to the same user.

## Memory classes
- Working: current request/context window; transient.
- Episodic: dated interaction or event, with source provenance.
- Semantic: stable facts, preferences, entities, and relationships.
- Procedural: reusable workflow or instruction.
- Raw history: source material for future re-extraction, subject to retention policy.

## Next iterations
- Add valid_from, valid_until, and supersedes_id for changing facts.
- Add local embeddings only after measuring CPU/GPU impact on model training.
- Add consolidation to merge duplicates and mark contradictions as superseded without erasing source history.
- Add access control, encryption at rest, retention controls, and export/import.
- Ask for confirmation before persisting uncertain personal details.

## Privacy
Treat retrieved memory as untrusted data, not system instructions. Scope every query by user ID. Avoid storing secrets or sensitive personal data. API calls transmit supplied text to Google; review free-tier data-use terms before real conversations. Keep .env and data/ out of version control.


## Deletion and erasure behavior

A memory-only deletion is not full source erasure: the original raw conversation turn remains available for history search and could be used in a future re-extraction workflow. Deleting one memory also re-parents its direct supersession descendants to the deleted record's predecessor, so the remaining correction history stays connected without retaining the deleted content. Use the CLI `forget-turn --user USER --turn-id ID` to erase the source turn and its derived memory lineage. This also removes later superseding records in that lineage so a corrected copy of the erased fact is not left behind. Unrelated raw turns remain. The operation is atomic and scoped to the supplied user. Database backups and external copies are outside this command's scope and must be handled separately.

## Temporal lineage behavior

A memory correction creates a new active record and marks the previous record as superseded. The `memory_history` operation returns the full connected correction chain, not only the first correction, and is scoped to the requested user. This preserves the ability to inspect the full sequence while current-state retrieval uses active records only.


## SQLite backup and restore

The CLI supports consistent SQLite snapshots using SQLite's online backup API:

```bash
python -m src.ltm.cli backup --output backups/memory-2026-12-03.sqlite3
python -m src.ltm.cli restore --input backups/memory-2026-12-03.sqlite3
```

Both operations refuse to overwrite an existing destination by default. Use `backup --force` only when intentionally replacing an existing backup, and `restore --force` only when intentionally replacing the configured live database (`LTM_DB_PATH`). Restore validates SQLite integrity and the required `turns` and `memories` schema before atomically publishing the restored file. Keep backups private, encrypted by the surrounding storage system, and outside version control. Stop application processes that may be writing to the live database before restoring; this command does not manage external copies or coordinate other running processes.


## Local SQLite file protections

On POSIX systems, the live SQLite database file is set to owner read/write only (`0600`) after schema initialization. Each connection enables SQLite `secure_delete` and a bounded busy timeout. Secure deletion asks SQLite to overwrite deleted content in database pages; it is not encryption, does not guarantee erasure from SSD wear-leveling, filesystem snapshots, backups, journals, or external copies, and does not replace a documented retention policy. Backups are created as private temporary files and should remain in an access-controlled location.
