[object Object]

### SQLite backup and restore

Create a consistent local database snapshot and restore it later:

```bash
python -m src.ltm.cli backup --output backups/memory.sqlite3
python -m src.ltm.cli restore --input backups/memory.sqlite3
```

Existing files are never overwritten unless `--force` is explicitly supplied. Restore validates the SQLite database and required schema before replacing the configured database. Keep backups private and out of Git; stop any other process writing to the database before restore. See [backup and restore safety notes](docs/architecture.md#sqlite-backup-and-restore).
