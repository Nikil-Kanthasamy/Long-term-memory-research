"""SQLite persistence with temporal validity and versioned memories."""
import json
import math
import os
import re
import sqlite3
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .secure_io import fsync_directory, open_private_read


def _validate_user_id(user_id):
    """Require an explicit, non-blank user partition key."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    return user_id


def _validate_positive_id(value, field):
    """Accept only positive integer identifiers; never coerce bools, floats, or strings."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    if value > 9_223_372_036_854_775_807:
        raise ValueError(f"{field} must not exceed SQLite's maximum integer")
    return value


def _validate_embedding(value, field="embedding"):
    """Require a finite, non-empty one-dimensional numeric vector."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field} must be a non-empty list of finite numbers")
    normalized = []
    for index, component in enumerate(value):
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise ValueError(f"{field}[{index}] must be a finite number")
        try:
            converted = float(component)
        except (OverflowError, ValueError):
            raise ValueError(f"{field}[{index}] must be a finite number") from None
        if not math.isfinite(converted):
            raise ValueError(f"{field}[{index}] must be a finite number")
        normalized.append(converted)
    return normalized


def _sqlite_timestamp_microseconds(expression):
    """Build a SQL expression for exact microsecond comparison of ISO timestamps."""
    return f"""(
        CAST(strftime('%s', {expression}) AS INTEGER) * 1000000 +
        CASE WHEN substr({expression}, 20, 1)='.' THEN
            CAST(substr((
                CASE
                    WHEN instr(substr({expression}, 21), '+') > 0
                        THEN substr({expression}, 21,
                            instr(substr({expression}, 21), '+') - 1)
                    WHEN instr(substr({expression}, 21), '-') > 0
                        THEN substr({expression}, 21,
                            instr(substr({expression}, 21), '-') - 1)
                    WHEN instr(substr({expression}, 21), 'Z') > 0
                        THEN substr({expression}, 21,
                            instr(substr({expression}, 21), 'Z') - 1)
                    ELSE substr({expression}, 21)
                END
            ) || '000000', 1, 6) AS INTEGER)
        ELSE 0 END
    )"""


def _validate_supersession_interval(previous_valid_from, replacement_valid_from):
    """Prevent a replacement from closing its predecessor before it began."""
    if previous_valid_from is None:
        return
    previous_start = _parse_aware_timestamp(previous_valid_from, "stored valid_from")
    replacement_start = _parse_aware_timestamp(replacement_valid_from, "valid_from")
    if replacement_start <= previous_start:
        raise ValueError(
            "A superseding memory must start after the memory it supersedes"
        )


def _validate_unit_interval(value, field):
    """Validate finite numeric confidence/importance values in the closed unit interval."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number between 0 and 1")
    try:
        normalized = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{field} must be a finite number between 0 and 1") from None
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{field} must be a finite number between 0 and 1")
    return normalized


class _ClosingConnection(sqlite3.Connection):
    """Commit/roll back on context exit and always release the connection."""

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()




def _prepare_private_database_path(path):
    """Create or tighten a SQLite file before opening it on POSIX systems.

    The containing directory remains the operator's responsibility when it
    already exists; newly created final parent directories are owner-only.
    """
    if os.name != "posix" or str(path) == ":memory:":
        return
    database = Path(path)
    database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(
            database,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | nofollow
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
    except FileExistsError:
        if not nofollow:
            raise OSError(
                "safe SQLite database opening is unavailable on this POSIX platform"
            )
        descriptor = os.open(
            database,
            os.O_RDONLY | nofollow | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0),
        )
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("SQLite database path must be a regular file")
            if metadata.st_uid != os.getuid():
                raise PermissionError("SQLite database must be owned by the current user")
            if metadata.st_nlink != 1:
                raise ValueError("SQLite database must not have multiple hard links")
            os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)
    else:
        os.close(descriptor)

def _sqlite_connect(path):
    return sqlite3.connect(path, factory=_ClosingConnection)

def now():
    return datetime.now(timezone.utc).isoformat()


def _parse_aware_timestamp(value, field_name):
    """Parse an ISO-8601 timestamp and reject timezone-naive values."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty timezone-aware ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone offset")
    return parsed.astimezone(timezone.utc)


class MemoryStore:
    def __init__(self, path):
        if str(path) == ":memory:":
            raise ValueError(
                "MemoryStore requires a file-backed database because it opens "
                "short-lived SQLite connections"
            )
        self.path = path
        _prepare_private_database_path(path)
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
                text TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_turns_user_id_id
                ON turns(user_id, id);
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
                content TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'fact',
                importance REAL NOT NULL DEFAULT 0.5, confidence REAL NOT NULL DEFAULT 0.7,
                embedding TEXT, embedding_model TEXT, source_turn_id INTEGER,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_mem_user_status ON memories(user_id,status);
            CREATE TABLE IF NOT EXISTS memory_sources (
                memory_id INTEGER NOT NULL,
                user_id TEXT NOT NULL,
                source_turn_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(memory_id, source_turn_id)
            );
            CREATE INDEX IF NOT EXISTS idx_memory_sources_user_turn
                ON memory_sources(user_id, source_turn_id);
            """)
            # Serialize additive schema migrations across concurrent processes.
            # The lock makes the column check + ALTER TABLE sequence atomic.
            db.execute("BEGIN IMMEDIATE")
            # Additive migrations preserve databases created by Phase 1.
            # Backfill the many-to-many provenance table from the legacy
            # source_turn_id column. INSERT OR IGNORE makes startup idempotent.
            db.execute("""INSERT OR IGNORE INTO memory_sources
                (memory_id, user_id, source_turn_id, created_at)
                SELECT id, user_id, source_turn_id, created_at
                FROM memories WHERE source_turn_id IS NOT NULL""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(memories)")}
            for name, declaration in (
                ("embedding_model", "TEXT"),
                ("valid_from", "TEXT"),
                ("valid_until", "TEXT"),
                ("supersedes_id", "INTEGER"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE memories ADD COLUMN {name} {declaration}")
            db.execute("COMMIT")
            # Triggers enforce same-user provenance and supersession links even
            # for direct SQL writers that bypass MemoryStore's API checks.
            insert_valid_from_us = _sqlite_timestamp_microseconds("NEW.valid_from")
            insert_valid_until_us = _sqlite_timestamp_microseconds("NEW.valid_until")
            predecessor_valid_from_us = _sqlite_timestamp_microseconds(
                "previous.valid_from"
            )
            db.executescript(f"""
            CREATE TRIGGER IF NOT EXISTS memories_validate_temporal_insert
            BEFORE INSERT ON memories
            -- temporal_insert_trigger_version_6
            WHEN
                (NEW.valid_from IS NOT NULL AND julianday(NEW.valid_from) IS NULL)
                OR (NEW.valid_until IS NOT NULL AND julianday(NEW.valid_until) IS NULL)
                OR (NEW.valid_until IS NOT NULL AND NEW.valid_from IS NULL)
                OR (NEW.supersedes_id IS NOT NULL AND NEW.valid_from IS NULL)
                OR (NEW.valid_from IS NOT NULL AND NEW.valid_until IS NOT NULL
                    AND (
                        {insert_valid_from_us} >= {insert_valid_until_us}
                    ))
                OR (NEW.supersedes_id IS NOT NULL AND EXISTS (
                    SELECT 1 FROM memories AS previous
                    WHERE previous.id=NEW.supersedes_id
                      AND previous.user_id=NEW.user_id
                      AND previous.valid_from IS NOT NULL
                      AND NEW.valid_from IS NOT NULL
                      AND (
                          {insert_valid_from_us} <= {predecessor_valid_from_us}
                      )
                ))
            BEGIN
                SELECT RAISE(ABORT, 'memory temporal interval or supersession start is invalid');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_category_insert
            BEFORE INSERT ON memories
            WHEN typeof(NEW.category) <> 'text' OR length(trim(NEW.category, char(9)||char(10)||char(11)||char(12)||char(13)||' ')) = 0
            BEGIN
                SELECT RAISE(ABORT, 'memory category must be non-empty text');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_category_update
            BEFORE UPDATE OF category ON memories
            WHEN typeof(NEW.category) <> 'text' OR length(trim(NEW.category, char(9)||char(10)||char(11)||char(12)||char(13)||' ')) = 0
            BEGIN
                SELECT RAISE(ABORT, 'memory category must be non-empty text');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_status_insert
            BEFORE INSERT ON memories
            WHEN NEW.status NOT IN ('active', 'superseded')
            BEGIN
                SELECT RAISE(ABORT, 'memory status must be active or superseded');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_status_update
            BEFORE UPDATE OF status ON memories
            WHEN NEW.status NOT IN ('active', 'superseded')
            BEGIN
                SELECT RAISE(ABORT, 'memory status must be active or superseded');
            END;

            -- A predecessor with a successor must never become active again.
            -- Keep this as a separate additive trigger so existing databases
            -- receive the invariant without rebuilding their status trigger.
            CREATE TRIGGER IF NOT EXISTS memories_validate_successor_status_update
            BEFORE UPDATE OF status ON memories
            WHEN NEW.status = 'active' AND EXISTS (
                SELECT 1 FROM memories AS successor
                WHERE successor.supersedes_id=OLD.id
            )
            BEGIN
                SELECT RAISE(ABORT, 'a superseded predecessor cannot become active');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_relations_insert
            BEFORE INSERT ON memories
            WHEN
                (NEW.source_turn_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM turns
                    WHERE id=NEW.source_turn_id AND user_id=NEW.user_id
                ))
                OR
                (NEW.supersedes_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM memories
                    WHERE id=NEW.supersedes_id AND user_id=NEW.user_id
                ))
            BEGIN
                SELECT RAISE(ABORT, 'memory provenance and supersession must remain user-scoped');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_relations_update
            BEFORE UPDATE OF user_id, source_turn_id, supersedes_id ON memories
            WHEN
                (NEW.source_turn_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM turns
                    WHERE id=NEW.source_turn_id AND user_id=NEW.user_id
                ))
                OR
                (NEW.supersedes_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM memories
                    WHERE id=NEW.supersedes_id AND user_id=NEW.user_id
                ))
                OR EXISTS (
                    SELECT 1 FROM memory_sources AS ms
                    JOIN turns AS t ON t.id=ms.source_turn_id
                    WHERE ms.memory_id=OLD.id
                      AND (ms.user_id<>NEW.user_id OR t.user_id<>NEW.user_id)
                )
            BEGIN
                SELECT RAISE(ABORT, 'memory provenance and supersession must remain user-scoped');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_lineage_insert
            BEFORE INSERT ON memories
            WHEN NEW.supersedes_id IS NOT NULL AND (
                NOT EXISTS (
                    SELECT 1 FROM memories AS previous
                    WHERE previous.id=NEW.supersedes_id
                      AND previous.user_id=NEW.user_id
                      AND previous.status='superseded'
                )
                OR EXISTS (
                    SELECT 1 FROM memories AS existing_successor
                    WHERE existing_successor.supersedes_id=NEW.supersedes_id
                )
            )
            BEGIN
                SELECT RAISE(ABORT, 'supersession lineage must remain linear');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_validate_lineage_update
            BEFORE UPDATE OF supersedes_id, user_id ON memories
            WHEN NEW.supersedes_id IS NOT NULL AND (
                NOT EXISTS (
                    SELECT 1 FROM memories AS previous
                    WHERE previous.id=NEW.supersedes_id
                      AND previous.user_id=NEW.user_id
                      AND previous.status='superseded'
                )
                OR EXISTS (
                    SELECT 1 FROM memories AS existing_successor
                    WHERE existing_successor.supersedes_id=NEW.supersedes_id
                      AND existing_successor.id<>OLD.id
                )
            )
            BEGIN
                SELECT RAISE(ABORT, 'supersession lineage must remain linear');
            END;

            -- A direct SQL update can otherwise point a legacy row with NULL
            -- temporal metadata at one of its own descendants and create a cycle.
            CREATE TRIGGER IF NOT EXISTS memories_prevent_lineage_cycles_update
            BEFORE UPDATE OF supersedes_id, user_id ON memories
            WHEN NEW.supersedes_id IS NOT NULL AND EXISTS (
                WITH RECURSIVE predecessor_chain(id, supersedes_id) AS (
                    SELECT id, supersedes_id FROM memories
                    WHERE id=NEW.supersedes_id AND user_id=NEW.user_id
                    UNION
                    SELECT previous.id, previous.supersedes_id
                    FROM memories AS previous
                    JOIN predecessor_chain AS chain
                      ON previous.id=chain.supersedes_id
                    WHERE previous.user_id=NEW.user_id
                )
                SELECT 1 FROM predecessor_chain WHERE id=OLD.id
            )
            BEGIN
                SELECT RAISE(ABORT, 'supersession lineage must not contain a cycle');
            END;

            CREATE TRIGGER IF NOT EXISTS memory_sources_validate_insert
            BEFORE INSERT ON memory_sources
            WHEN
                NOT EXISTS (
                    SELECT 1 FROM memories
                    WHERE id=NEW.memory_id AND user_id=NEW.user_id
                )
                OR
                NOT EXISTS (
                    SELECT 1 FROM turns
                    WHERE id=NEW.source_turn_id AND user_id=NEW.user_id
                )
            BEGIN
                SELECT RAISE(ABORT, 'memory source links must reference same-user rows');
            END;

            CREATE TRIGGER IF NOT EXISTS memory_sources_validate_update
            BEFORE UPDATE OF memory_id, user_id, source_turn_id ON memory_sources
            WHEN
                NOT EXISTS (
                    SELECT 1 FROM memories
                    WHERE id=NEW.memory_id AND user_id=NEW.user_id
                )
                OR
                NOT EXISTS (
                    SELECT 1 FROM turns
                    WHERE id=NEW.source_turn_id AND user_id=NEW.user_id
                )
            BEGIN
                SELECT RAISE(ABORT, 'memory source links must reference same-user rows');
            END;
            -- Referenced primary keys and partition keys cannot be rewritten
            -- behind the provenance triggers; SQLite has no declared foreign keys.
            CREATE TRIGGER IF NOT EXISTS turns_prevent_referenced_identity_update
            BEFORE UPDATE OF id, user_id ON turns
            WHEN (NEW.id<>OLD.id OR NEW.user_id<>OLD.user_id) AND (
                EXISTS (
                    SELECT 1 FROM memories
                    WHERE source_turn_id=OLD.id
                )
                OR EXISTS (
                    SELECT 1 FROM memory_sources
                    WHERE source_turn_id=OLD.id
                )
            )
            BEGIN
                SELECT RAISE(ABORT, 'cannot change the identity of a referenced turn');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_prevent_referenced_identity_update
            BEFORE UPDATE OF id, user_id ON memories
            WHEN (NEW.id<>OLD.id OR NEW.user_id<>OLD.user_id) AND (
                EXISTS (
                    SELECT 1 FROM memory_sources WHERE memory_id=OLD.id
                )
                OR EXISTS (
                    SELECT 1 FROM memories WHERE supersedes_id=OLD.id
                )
            )
            BEGIN
                SELECT RAISE(ABORT, 'cannot change the identity of a referenced memory');
            END;

            CREATE TRIGGER IF NOT EXISTS turns_prevent_provenance_orphans
            BEFORE DELETE ON turns
            WHEN
                EXISTS (
                    SELECT 1 FROM memory_sources
                    WHERE source_turn_id=OLD.id
                )
                OR EXISTS (
                    SELECT 1 FROM memories
                    WHERE source_turn_id=OLD.id
                )
            BEGIN
                SELECT RAISE(ABORT, 'cannot delete a turn while memories reference it');
            END;

            CREATE TRIGGER IF NOT EXISTS memories_prevent_provenance_orphans
            BEFORE DELETE ON memories
            WHEN EXISTS (
                SELECT 1 FROM memory_sources WHERE memory_id=OLD.id
            )
            BEGIN
                SELECT RAISE(ABORT, 'cannot delete a memory while source links remain');
            END;
            """)
            # Replace the temporal update trigger only when its definition is
            # stale. Avoid rewriting the database on every open: durable
            # extraction checkpoints hash the SQLite file, and concurrent
            # initializers must serialize this migration.
            new_us = _sqlite_timestamp_microseconds("NEW.valid_from")
            new_until_us = _sqlite_timestamp_microseconds("NEW.valid_until")
            previous_us = _sqlite_timestamp_microseconds("previous.valid_from")
            successor_us = _sqlite_timestamp_microseconds("successor.valid_from")
            db.execute("BEGIN IMMEDIATE")
            try:
                trigger = db.execute(
                    "SELECT sql FROM sqlite_master WHERE type='trigger' "
                    "AND name='memories_validate_temporal_update'"
                ).fetchone()
                if trigger is None or "temporal_trigger_version_6" not in trigger["sql"]:
                    db.execute("DROP TRIGGER IF EXISTS memories_validate_temporal_update")
                    db.execute(f"""CREATE TRIGGER memories_validate_temporal_update
BEFORE UPDATE OF valid_from, valid_until, supersedes_id, user_id ON memories
-- temporal_trigger_version_6
WHEN
    (NEW.valid_from IS NOT NULL AND julianday(NEW.valid_from) IS NULL)
    OR (NEW.valid_until IS NOT NULL AND julianday(NEW.valid_until) IS NULL)
    OR (NEW.valid_until IS NOT NULL AND NEW.valid_from IS NULL)
    OR (NEW.supersedes_id IS NOT NULL AND NEW.valid_from IS NULL)
    OR (OLD.valid_from IS NOT NULL AND NEW.valid_from IS NULL)
    OR (NEW.valid_from IS NOT NULL AND NEW.valid_until IS NOT NULL
        AND {new_us} >= {new_until_us})
    OR (NEW.supersedes_id IS NOT NULL AND EXISTS (
        SELECT 1 FROM memories AS previous
        WHERE previous.id=NEW.supersedes_id
          AND previous.user_id=NEW.user_id
          AND previous.valid_from IS NOT NULL
          AND NEW.valid_from IS NOT NULL
          AND {new_us} <= {previous_us}
    ))
    OR EXISTS (
        SELECT 1 FROM memories AS successor
        WHERE successor.supersedes_id=OLD.id
          AND successor.user_id=NEW.user_id
          AND successor.valid_from IS NOT NULL
          AND NEW.valid_from IS NOT NULL
          AND {new_us} >= {successor_us}
    )
BEGIN
    SELECT RAISE(ABORT, 'memory temporal interval or supersession start is invalid');
END;
""")
                insert_trigger = db.execute(
                    "SELECT sql FROM sqlite_master WHERE type='trigger' "
                    "AND name='memories_validate_temporal_insert'"
                ).fetchone()
                if (
                    insert_trigger is None
                    or "temporal_insert_trigger_version_6" not in insert_trigger["sql"]
                ):
                    db.execute("DROP TRIGGER IF EXISTS memories_validate_temporal_insert")
                    db.execute(f"""CREATE TRIGGER memories_validate_temporal_insert
BEFORE INSERT ON memories
-- temporal_insert_trigger_version_6
WHEN
    (NEW.valid_from IS NOT NULL AND julianday(NEW.valid_from) IS NULL)
    OR (NEW.valid_until IS NOT NULL AND julianday(NEW.valid_until) IS NULL)
    OR (NEW.valid_until IS NOT NULL AND NEW.valid_from IS NULL)
    OR (NEW.supersedes_id IS NOT NULL AND NEW.valid_from IS NULL)
    OR (NEW.valid_from IS NOT NULL AND NEW.valid_until IS NOT NULL
        AND {new_us} >= {new_until_us})
    OR (NEW.supersedes_id IS NOT NULL AND EXISTS (
        SELECT 1 FROM memories AS previous
        WHERE previous.id=NEW.supersedes_id
          AND previous.user_id=NEW.user_id
          AND previous.valid_from IS NOT NULL
          AND NEW.valid_from IS NOT NULL
          AND {new_us} <= {previous_us}
    ))
BEGIN
    SELECT RAISE(ABORT, 'memory temporal interval or supersession start is invalid');
END;
""")
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS memories_validate_temporal_order_insert
BEFORE INSERT ON memories
WHEN NEW.supersedes_id IS NOT NULL AND EXISTS (
    SELECT 1 FROM memories AS previous
    WHERE previous.id=NEW.supersedes_id
      AND previous.user_id=NEW.user_id
      AND previous.valid_from IS NOT NULL
      AND NEW.valid_from IS NOT NULL
      AND {new_us} <= {previous_us}
)
BEGIN
    SELECT RAISE(ABORT, 'memory temporal interval or supersession start is invalid');
END;
""")
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS memories_validate_temporal_order_update
BEFORE UPDATE OF valid_from, valid_until, supersedes_id, user_id ON memories
WHEN (
    NEW.supersedes_id IS NOT NULL AND EXISTS (
        SELECT 1 FROM memories AS previous
        WHERE previous.id=NEW.supersedes_id
          AND previous.user_id=NEW.user_id
          AND previous.valid_from IS NOT NULL
          AND NEW.valid_from IS NOT NULL
          AND {new_us} <= {previous_us}
    )
) OR EXISTS (
    SELECT 1 FROM memories AS successor
    WHERE successor.supersedes_id=OLD.id
      AND successor.user_id=NEW.user_id
      AND successor.valid_from IS NOT NULL
      AND NEW.valid_from IS NOT NULL
      AND {new_us} >= {successor_us}
)
BEGIN
    SELECT RAISE(ABORT, 'memory temporal interval or supersession start is invalid');
END;
""")
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        # _prepare_private_database_path established owner-only permissions
        # through a verified file descriptor before SQLite opened the path.
        # Do not chmod by pathname here: a writable parent could have replaced
        # the directory entry between initialization and this point.

    def connect(self):
        # Revalidate the pathname before every SQLite open. A database can be
        # unlinked or replaced after store construction; without this check,
        # SQLite may recreate it with umask-dependent permissions or follow a
        # replacement symlink.
        _prepare_private_database_path(self.path)
        db = _sqlite_connect(self.path)
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA busy_timeout=5000")
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _publish_database_snapshot(temporary_path, destination, overwrite):
        if overwrite:
            os.replace(temporary_path, destination)
        else:
            # A hard link publishes atomically without clobbering a file that
            # appeared after the initial existence check.
            os.link(temporary_path, destination)
            os.unlink(temporary_path)
        fsync_directory(destination.parent)

    @staticmethod
    def _validate_database_snapshot(path, require_current=True):
        with _sqlite_connect(path) as db:
            result = db.execute("PRAGMA integrity_check").fetchone()[0]
            if result != "ok":
                raise ValueError(f"SQLite integrity check failed: {result}")
            tables = {
                row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if not {"turns", "memories"}.issubset(tables):
                raise ValueError("Database snapshot is missing required turns/memories tables")
            turn_columns = {
                row[1] for row in db.execute("PRAGMA table_info(turns)")
            }
            memory_columns = {
                row[1] for row in db.execute("PRAGMA table_info(memories)")
            }
            if not {"id", "user_id", "text", "created_at"}.issubset(turn_columns):
                raise ValueError("Database snapshot has an unsupported turns schema")
            legacy_memory_columns = {
                "id", "user_id", "content", "source_turn_id", "status",
                "created_at", "updated_at"
            }
            if not legacy_memory_columns.issubset(memory_columns):
                raise ValueError("Database snapshot has an unsupported memories schema")
            if not require_current:
                return
            required_memory_columns = {
                "id", "user_id", "content", "category", "importance",
                "confidence", "embedding", "embedding_model", "source_turn_id", "status",
                "created_at", "updated_at", "valid_from", "valid_until",
                "supersedes_id",
            }
            if not required_memory_columns.issubset(memory_columns):
                raise ValueError("Database snapshot has an unsupported memories schema")
            if "memory_sources" not in tables:
                raise ValueError("Database snapshot is missing required memory_sources table")
            source_columns = {
                row[1] for row in db.execute("PRAGMA table_info(memory_sources)")
            }
            if not {"memory_id", "user_id", "source_turn_id", "created_at"}.issubset(source_columns):
                raise ValueError("Database snapshot has an unsupported memory_sources schema")
            # Partition keys are security boundaries. A structurally valid
            # SQLite file can weaken NOT NULL constraints, so validate stored
            # values rather than relying on the source schema declarations.
            for table in ("turns", "memories", "memory_sources"):
                for partition_row in db.execute(
                    f"SELECT user_id FROM {table}"
                ):
                    partition = partition_row[0]
                    if not isinstance(partition, str) or not partition.strip():
                        raise ValueError(
                            "Database snapshot contains an invalid user partition key"
                        )

            for turn in db.execute(
                "SELECT text, created_at FROM turns"
            ):
                if (
                    not isinstance(turn[0], str) or not turn[0].strip()
                    or not isinstance(turn[1], str) or not turn[1].strip()
                ):
                    raise ValueError(
                        "Database snapshot contains invalid turn data"
                    )
                try:
                    _parse_aware_timestamp(turn[1], "stored turn created_at")
                except ValueError:
                    raise ValueError(
                        "Database snapshot contains invalid turn data"
                    ) from None
            for memory in db.execute("""
                SELECT content, category, importance, confidence, embedding,
                       created_at, updated_at
                FROM memories
            """):
                if (
                    not isinstance(memory[0], str) or not memory[0].strip()
                    or not isinstance(memory[1], str) or not memory[1].strip()
                    or isinstance(memory[2], bool)
                    or not isinstance(memory[2], (int, float))
                    or not math.isfinite(memory[2])
                    or not 0 <= memory[2] <= 1
                    or isinstance(memory[3], bool)
                    or not isinstance(memory[3], (int, float))
                    or not math.isfinite(memory[3])
                    or not 0 <= memory[3] <= 1
                    or not isinstance(memory[5], str) or not memory[5].strip()
                    or not isinstance(memory[6], str) or not memory[6].strip()
                ):
                    raise ValueError(
                        "Database snapshot contains invalid memory data"
                    )
                try:
                    _parse_aware_timestamp(memory[5], "stored memory created_at")
                    _parse_aware_timestamp(memory[6], "stored memory updated_at")
                except ValueError:
                    raise ValueError(
                        "Database snapshot contains invalid memory data"
                    ) from None
                if memory[4] is not None:
                    try:
                        _validate_embedding(json.loads(memory[4]))
                    except (TypeError, ValueError, RecursionError):
                        raise ValueError(
                            "Database snapshot contains invalid memory embedding"
                        ) from None
            for source in db.execute(
                "SELECT created_at FROM memory_sources"
            ):
                if not isinstance(source[0], str) or not source[0].strip():
                    raise ValueError(
                        "Database snapshot contains invalid memory source data"
                    )
                try:
                    _parse_aware_timestamp(source[0], "stored memory source created_at")
                except ValueError:
                    raise ValueError(
                        "Database snapshot contains invalid memory source data"
                    ) from None

            # Structural integrity does not establish that provenance rows
            # reference existing records in the same user partition. Treat
            # restored snapshots as untrusted and reject semantic orphans.
            invalid_source = db.execute("""
                SELECT 1
                FROM memory_sources AS ms
                LEFT JOIN memories AS m ON m.id=ms.memory_id
                LEFT JOIN turns AS t ON t.id=ms.source_turn_id
                WHERE m.id IS NULL OR t.id IS NULL
                   OR ms.user_id<>m.user_id OR ms.user_id<>t.user_id
                LIMIT 1
            """).fetchone()
            if invalid_source is not None:
                raise ValueError(
                    "Database snapshot contains invalid or cross-user memory provenance"
                )
            invalid_legacy_source = db.execute("""
                SELECT 1
                FROM memories AS m
                LEFT JOIN turns AS t ON t.id=m.source_turn_id
                WHERE m.source_turn_id IS NOT NULL
                  AND (t.id IS NULL OR t.user_id<>m.user_id)
                LIMIT 1
            """).fetchone()
            if invalid_legacy_source is not None:
                raise ValueError(
                    "Database snapshot contains invalid or cross-user legacy provenance"
                )
            invalid_supersession = db.execute("""
                SELECT 1
                FROM memories AS m
                LEFT JOIN memories AS previous ON previous.id=m.supersedes_id
                WHERE m.supersedes_id IS NOT NULL
                  AND (previous.id IS NULL OR previous.user_id<>m.user_id)
                LIMIT 1
            """).fetchone()
            if invalid_supersession is not None:
                raise ValueError(
                    "Database snapshot contains invalid or cross-user supersession"
                )
            cyclic_lineage = db.execute("""
                WITH RECURSIVE lineage(start_id, current_id, next_id) AS (
                    SELECT id, id, supersedes_id
                    FROM memories
                    WHERE supersedes_id IS NOT NULL
                    UNION
                    SELECT lineage.start_id, previous.id, previous.supersedes_id
                    FROM lineage
                    JOIN memories AS previous ON previous.id=lineage.next_id
                    WHERE lineage.next_id IS NOT NULL
                )
                SELECT 1 FROM lineage
                WHERE next_id=start_id
                LIMIT 1
            """).fetchone()
            if cyclic_lineage is not None:
                raise ValueError(
                    "Database snapshot contains cyclic supersession lineage"
                )
            invalid_status = db.execute("""
                SELECT 1 FROM memories
                WHERE status IS NULL OR status NOT IN ('active', 'superseded')
                LIMIT 1
            """).fetchone()
            if invalid_status is not None:
                raise ValueError("Database snapshot contains an invalid memory status")
            invalid_lineage_status = db.execute("""
                SELECT 1
                FROM memories AS m
                WHERE
                    (m.status='superseded' AND NOT EXISTS (
                        SELECT 1 FROM memories AS successor
                        WHERE successor.supersedes_id=m.id
                    ))
                    OR
                    (m.status='active' AND EXISTS (
                        SELECT 1 FROM memories AS successor
                        WHERE successor.supersedes_id=m.id
                    ))
                    OR
                    (SELECT COUNT(*) FROM memories AS successor
                     WHERE successor.supersedes_id=m.id) > 1
                LIMIT 1
            """).fetchone()
            if invalid_lineage_status is not None:
                raise ValueError(
                    "Database snapshot contains inconsistent supersession status"
                )

            # Parse timestamps in Python rather than relying on SQLite's
            # julianday(), which accepts some non-canonical input and has
            # insufficient precision for exact interval comparisons.
            for memory in db.execute("""
                SELECT id, valid_from, valid_until, supersedes_id, status
                FROM memories
            """):
                start = end = None
                try:
                    if memory[1] is not None:
                        start = _parse_aware_timestamp(
                            memory[1], "stored valid_from"
                        )
                    if memory[2] is not None:
                        end = _parse_aware_timestamp(
                            memory[2], "stored valid_until"
                        )
                except ValueError:
                    raise ValueError(
                        "Database snapshot contains invalid temporal metadata"
                    ) from None
                if (
                    (end is not None and start is None and memory[4] != "superseded")
                    or (end is not None and start is not None and end <= start)
                    or (memory[3] is not None and start is None)
                ):
                    raise ValueError(
                        "Database snapshot contains invalid temporal metadata"
                    )
                if memory[3] is not None:
                    predecessor = db.execute("""
                        SELECT valid_from FROM memories WHERE id=?
                    """, (memory[3],)).fetchone()
                    if predecessor is None:
                        raise ValueError(
                            "Database snapshot contains invalid temporal metadata"
                        )
                    if predecessor[0] is not None:
                        try:
                            predecessor_start = _parse_aware_timestamp(
                                predecessor[0], "stored predecessor valid_from"
                            )
                        except ValueError:
                            raise ValueError(
                                "Database snapshot contains invalid temporal metadata"
                            ) from None
                        if start <= predecessor_start:
                            raise ValueError(
                                "Database snapshot contains invalid temporal metadata"
                            )
                if memory[4] == "superseded":
                    successor = db.execute("""
                        SELECT valid_from FROM memories WHERE supersedes_id=?
                    """, (memory[0],)).fetchone()
                    if successor is None or successor[0] is None:
                        raise ValueError(
                            "Database snapshot contains invalid temporal metadata"
                        )
                    try:
                        successor_start = _parse_aware_timestamp(
                            successor[0], "stored successor valid_from"
                        )
                    except ValueError:
                        raise ValueError(
                            "Database snapshot contains invalid temporal metadata"
                        ) from None
                    if end != successor_start:
                        raise ValueError(
                            "Database snapshot contains invalid temporal metadata"
                        )

    @staticmethod
    def _temporary_database_path(destination):
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle = tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", suffix=".tmp",
            dir=destination.parent, delete=False,
        )
        path = Path(handle.name)
        handle.close()
        return path

    def backup(self, destination, overwrite=False):
        """Create a consistent SQLite snapshot without overwriting by default."""
        if type(overwrite) is not bool:
            raise ValueError("overwrite must be a boolean")
        source = Path(self.path).expanduser().resolve()
        requested_destination = Path(destination).expanduser()
        # Resolve the parent, not the final component: overwrite should replace
        # a symlink itself rather than silently following it to another file.
        destination = requested_destination.parent.resolve() / requested_destination.name
        if source == destination or (
            os.path.exists(destination) and os.path.samefile(source, destination)
        ):
            raise ValueError("Backup destination must differ from the live database")
        if os.path.lexists(destination) and not overwrite:
            raise FileExistsError(destination)
        temporary = self._temporary_database_path(destination)
        try:
            with self.connect() as source_db, _sqlite_connect(temporary) as target_db:
                source_db.backup(target_db)
            self._validate_database_snapshot(temporary)
            self._publish_database_snapshot(temporary, destination, overwrite)
        finally:
            if temporary.exists():
                temporary.unlink()
        return str(destination)

    @staticmethod
    def _sanitize_snapshot_schema(path):
        """Discard backup-supplied triggers, indexes, and views before migrations.

        A SQLite backup is data input, not trusted executable schema. Triggers
        can run during migration backfills or alter later writes. Explicit
        indexes can also shadow canonical application indexes by name, so
        remove them and let normal initialization recreate the trusted set.
        SQLite's internal autoindexes represent table constraints and cannot
        be dropped independently; they are intentionally retained.
        """
        with _sqlite_connect(path) as db:
            schema_objects = [
                (row[0], row[1]) for row in db.execute("""
                    SELECT type, name FROM sqlite_master
                    WHERE type IN ('trigger', 'index', 'view')
                      AND name NOT LIKE 'sqlite_autoindex_%'
                """)
            ]
            for object_type, name in schema_objects:
                quoted_name = '"' + name.replace('"', '""') + '"'
                db.execute("DROP " + object_type.upper() + " " + quoted_name)

    @staticmethod
    def _stage_restore_source(source, temporary):
        """Copy one no-follow source descriptor into a private stable snapshot."""
        sidecars = tuple(
            Path(str(source) + suffix) for suffix in ("-wal", "-shm", "-journal")
        )
        if any(os.path.lexists(sidecar) for sidecar in sidecars):
            raise ValueError("restore source must not have SQLite sidecar files")
        with open_private_read(source, "restore source") as source_handle:
            source_before = os.fstat(source_handle.fileno())
            flags = (os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0)
                     | getattr(os, "O_NONBLOCK", 0))
            descriptor = os.open(temporary, flags)
            try:
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                    raise ValueError("restore staging path is not a private regular file")
                if os.name == "posix" and metadata.st_uid != os.geteuid():
                    raise PermissionError("restore staging file is not owned by the current user")
                # Validate the opened inode before truncating it: a writable
                # parent directory must not let a path swap truncate a foreign
                # file before the ownership check runs.
                with os.fdopen(descriptor, "wb") as target_handle:
                    descriptor = None
                    target_handle.seek(0)
                    target_handle.truncate(0)
                    header = bytearray()
                    while True:
                        chunk = source_handle.read(1024 * 1024)
                        if not chunk:
                            break
                        if len(header) < 20:
                            header.extend(chunk[:20 - len(header)])
                        target_handle.write(chunk)
                    # A raw main-file copy cannot include a concurrently
                    # changing SQLite WAL sidecar. Require a self-contained
                    # rollback-journal snapshot rather than silently omitting
                    # committed pages that still reside in -wal.
                    if len(header) >= 20 and header[18:20] == b"\x02\x02":
                        raise ValueError(
                            "restore source must be a self-contained SQLite snapshot, not WAL mode"
                        )
                    target_handle.flush()
                    os.fsync(target_handle.fileno())
                source_after = os.fstat(source_handle.fileno())
                source_identity_before = (
                    source_before.st_dev, source_before.st_ino,
                    source_before.st_size, source_before.st_mtime_ns,
                    source_before.st_ctime_ns,
                )
                source_identity_after = (
                    source_after.st_dev, source_after.st_ino,
                    source_after.st_size, source_after.st_mtime_ns,
                    source_after.st_ctime_ns,
                )
                if source_identity_after != source_identity_before:
                    raise ValueError("restore source changed while being staged")
                if any(os.path.lexists(sidecar) for sidecar in sidecars):
                    raise ValueError("restore source must not have SQLite sidecar files")
            finally:
                if descriptor is not None:
                    os.close(descriptor)

    @classmethod
    def restore_from_backup(cls, source, destination, overwrite=False):
        """Restore a validated snapshot atomically; require explicit overwrite."""
        if type(overwrite) is not bool:
            raise ValueError("overwrite must be a boolean")
        # Keep the source's final component intact: open_private_read must
        # reject symlinks rather than silently resolving them.
        source = Path(source).expanduser()
        requested_destination = Path(destination).expanduser()
        # Preserve the final path component so atomic replace replaces a
        # symlink itself, never the unrelated target it points to.
        destination = requested_destination.parent.resolve() / requested_destination.name
        if source.absolute() == destination or (
            os.path.exists(source) and os.path.exists(destination)
            and os.path.samefile(source, destination)
        ):
            raise ValueError("Restore source and destination must differ")
        if os.path.lexists(destination) and not overwrite:
            raise FileExistsError(destination)
        temporary = cls._temporary_database_path(destination)
        try:
            # Stage and validate the exact same descriptor-backed bytes. This
            # prevents pathname replacement between validation and SQLite copy.
            cls._stage_restore_source(source, temporary)
            cls._validate_database_snapshot(temporary, require_current=False)
            # Never execute backup-supplied trigger SQL during migration or
            # preserve it as executable schema in the restored database.
            cls._sanitize_snapshot_schema(temporary)
            cls(str(temporary))
            cls._validate_database_snapshot(temporary)
            cls._publish_database_snapshot(temporary, destination, overwrite)
        finally:
            if temporary.exists():
                temporary.unlink()
        return str(destination)

    def add_turn(self, user_id, text):
        user_id = _validate_user_id(user_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("turn text must be a non-empty string")
        with self.connect() as db:
            cur = db.execute("INSERT INTO turns(user_id,text,created_at) VALUES(?,?,?)",
                             (user_id, text, now()))
            return int(cur.lastrowid)

    def add_memory(self, user_id, content, category="fact", importance=0.5,
                   confidence=0.7, embedding=None, source_turn_id=None,
                   valid_from=None, valid_until=None, supersedes_id=None,
                   embedding_model=None):
        user_id = _validate_user_id(user_id)
        if not isinstance(content, str):
            raise ValueError("Memory content must be a string")
        content = content.strip()
        if not content:
            raise ValueError("Memory content cannot be empty")
        if not isinstance(category, str) or not category.strip():
            raise ValueError("Memory category must be a non-empty string")
        category = category.strip()
        importance = _validate_unit_interval(importance, "importance")
        confidence = _validate_unit_interval(confidence, "confidence")
        if source_turn_id is not None:
            source_turn_id = _validate_positive_id(source_turn_id, "source_turn_id")
        if supersedes_id is not None:
            supersedes_id = _validate_positive_id(supersedes_id, "supersedes_id")
        if embedding is not None:
            embedding = _validate_embedding(embedding)
            if embedding_model is None:
                embedding_model = "legacy-unspecified"
            if not isinstance(embedding_model, str) or not embedding_model.strip():
                raise ValueError("embedding_model must be a non-empty string when an embedding is supplied")
        elif embedding_model is not None:
            raise ValueError("embedding_model cannot be set without an embedding")
        timestamp = now()
        parsed_valid_from = (
            _parse_aware_timestamp(valid_from, "valid_from")
            if valid_from is not None else _parse_aware_timestamp(timestamp, "valid_from")
        )
        parsed_valid_until = (
            _parse_aware_timestamp(valid_until, "valid_until")
            if valid_until is not None else None
        )
        if parsed_valid_until is not None and parsed_valid_from >= parsed_valid_until:
            raise ValueError("valid_from must be earlier than valid_until")
        valid_from = parsed_valid_from.isoformat()
        valid_until = parsed_valid_until.isoformat() if parsed_valid_until is not None else None
        with self.connect() as db:
            if source_turn_id is not None:
                source = db.execute(
                    "SELECT id FROM turns WHERE user_id=? AND id=?",
                    (user_id, source_turn_id),
                ).fetchone()
                if source is None:
                    raise ValueError("The source turn does not exist for this user")
            if supersedes_id is not None:
                old = db.execute(
                    "SELECT id, valid_from FROM memories WHERE id=? AND user_id=? AND status='active'",
                    (supersedes_id, user_id)).fetchone()
                if old is None:
                    raise ValueError("The memory to supersede does not exist or is not active for this user")
                _validate_supersession_interval(old["valid_from"], valid_from)
                db.execute("UPDATE memories SET status='superseded', valid_until=?, updated_at=? WHERE id=?",
                           (valid_from, timestamp, supersedes_id))
            else:
                old = db.execute("""SELECT id FROM memories WHERE user_id=? AND status='active'
                    AND lower(content)=lower(?)""", (user_id, content)).fetchone()
                if old:
                    memory_id = int(old["id"])
                    if embedding is not None:
                        db.execute(
                            "UPDATE memories SET updated_at=?, embedding=?, embedding_model=? WHERE id=?",
                            (timestamp, json.dumps(embedding), embedding_model, memory_id),
                        )
                    else:
                        db.execute(
                            "UPDATE memories SET updated_at=? WHERE id=?",
                            (timestamp, memory_id),
                        )
                    if source_turn_id is not None:
                        db.execute("""INSERT OR IGNORE INTO memory_sources
                            (memory_id, user_id, source_turn_id, created_at)
                            VALUES(?,?,?,?)""",
                            (memory_id, user_id, source_turn_id, timestamp))
                        # Keep the legacy single-source column populated for
                        # older consumers; memory_sources is authoritative.
                        db.execute("UPDATE memories SET source_turn_id=? WHERE id=? AND source_turn_id IS NULL",
                                   (source_turn_id, memory_id))
                    return memory_id
            cur = db.execute("""INSERT INTO memories
                (user_id,content,category,importance,confidence,embedding,embedding_model,
                 source_turn_id,status,created_at,updated_at,valid_from,valid_until,supersedes_id)
                VALUES(?,?,?,?,?,?,?,?,'active',?,?,?,?,?)""",
                (user_id, content, category, float(importance), float(confidence),
                 json.dumps(embedding) if embedding is not None else None, embedding_model,
                 source_turn_id, timestamp, timestamp, valid_from or timestamp,
                 valid_until, supersedes_id))
            memory_id = int(cur.lastrowid)
            if source_turn_id is not None:
                db.execute("""INSERT OR IGNORE INTO memory_sources
                    (memory_id, user_id, source_turn_id, created_at)
                    VALUES(?,?,?,?)""",
                    (memory_id, user_id, source_turn_id, timestamp))
            return memory_id

    def add_memories_batch(self, user_id, records):
        """Atomically insert or update a batch of memories and their provenance."""
        user_id = _validate_user_id(user_id)
        timestamp = now()
        ids = []
        with self.connect() as db:
            for record in records:
                if not isinstance(record, dict):
                    raise ValueError("Each memory batch record must be an object")
                raw_content = record.get("content", "")
                if not isinstance(raw_content, str):
                    raise ValueError("Memory batch content must be a string")
                content = raw_content.strip()
                if not content:
                    continue
                category = record.get("category", "session")
                if not isinstance(category, str) or not category.strip():
                    raise ValueError("Memory batch category must be a non-empty string")
                category = category.strip()
                importance = _validate_unit_interval(
                    record.get("importance", 0.5), "importance"
                )
                confidence = _validate_unit_interval(
                    record.get("confidence", 1.0), "confidence"
                )
                embedding = record.get("embedding")
                embedding_model = record.get("embedding_model")
                if embedding is not None:
                    embedding = _validate_embedding(embedding)
                    if embedding_model is None:
                        embedding_model = "legacy-unspecified"
                    if not isinstance(embedding_model, str) or not embedding_model.strip():
                        raise ValueError("embedding_model must be a non-empty string")
                elif embedding_model is not None:
                    raise ValueError("embedding_model cannot be set without an embedding")
                source_turn_id = record.get("source_turn_id")
                if source_turn_id is not None:
                    source_turn_id = _validate_positive_id(source_turn_id, "source_turn_id")
                    source = db.execute(
                        "SELECT id FROM turns WHERE id=? AND user_id=?",
                        (source_turn_id, user_id),
                    ).fetchone()
                    if source is None:
                        raise ValueError("The source turn does not exist for this user")
                supersedes_id = record.get("supersedes_id")
                if supersedes_id is not None:
                    supersedes_id = _validate_positive_id(supersedes_id, "supersedes_id")
                record_valid_from = record.get("valid_from")
                record_valid_until = record.get("valid_until")
                parsed_from = (
                    _parse_aware_timestamp(record_valid_from, "valid_from")
                    if record_valid_from is not None else None
                )
                parsed_until = (
                    _parse_aware_timestamp(record_valid_until, "valid_until")
                    if record_valid_until is not None else None
                )
                if parsed_from is not None and parsed_until is not None and parsed_from >= parsed_until:
                    raise ValueError("valid_from must be earlier than valid_until")
                record_valid_from = parsed_from.isoformat() if parsed_from else None
                record_valid_until = parsed_until.isoformat() if parsed_until else None
                if supersedes_id is not None:
                    old = db.execute(
                        "SELECT id, valid_from FROM memories WHERE id=? AND user_id=? AND status='active'",
                        (supersedes_id, user_id),
                    ).fetchone()
                    if old is None:
                        raise ValueError(
                            "The memory to supersede does not exist or is not active for this user"
                        )
                    replacement_start = record_valid_from or timestamp
                    _validate_supersession_interval(old["valid_from"], replacement_start)
                    # The database requires every supersession link to have a
                    # temporal start; persist the same fallback used to close
                    # the predecessor when callers omit valid_from.
                    record_valid_from = replacement_start
                    db.execute(
                        "UPDATE memories SET status='superseded', valid_until=?, updated_at=? WHERE id=?",
                        (replacement_start, timestamp, supersedes_id),
                    )
                else:
                    old = db.execute(
                        """SELECT id FROM memories WHERE user_id=? AND status='active'
                        AND lower(content)=lower(?)""",
                        (user_id, content),
                    ).fetchone()
                    if old:
                        memory_id = int(old["id"])
                        if embedding is not None:
                            db.execute(
                                "UPDATE memories SET updated_at=?, embedding=?, embedding_model=? WHERE id=?",
                                (timestamp, json.dumps(embedding), embedding_model, memory_id),
                            )
                        else:
                            db.execute(
                                "UPDATE memories SET updated_at=? WHERE id=?",
                                (timestamp, memory_id),
                            )
                        if source_turn_id is not None:
                            db.execute(
                                """INSERT OR IGNORE INTO memory_sources
                                (memory_id, user_id, source_turn_id, created_at)
                                VALUES(?,?,?,?)""",
                                (memory_id, user_id, source_turn_id, timestamp),
                            )
                            db.execute(
                                "UPDATE memories SET source_turn_id=? WHERE id=? AND source_turn_id IS NULL",
                                (source_turn_id, memory_id),
                            )
                        ids.append(memory_id)
                        continue
                cur = db.execute(
                    """INSERT INTO memories
                    (user_id,content,category,importance,confidence,embedding,embedding_model,
                     source_turn_id,status,created_at,updated_at,valid_from,valid_until,supersedes_id)
                    VALUES(?,?,?,?,?,?,?,?,'active',?,?,?,?,?)""",
                    (
                        user_id, content, category,
                        importance, confidence,
                        json.dumps(embedding) if embedding is not None else None,
                        embedding_model, source_turn_id, timestamp, timestamp,
                        record_valid_from, record_valid_until, supersedes_id,
                    ),
                )
                memory_id = int(cur.lastrowid)
                if source_turn_id is not None:
                    db.execute(
                        """INSERT OR IGNORE INTO memory_sources
                        (memory_id, user_id, source_turn_id, created_at)
                        VALUES(?,?,?,?)""",
                        (memory_id, user_id, source_turn_id, timestamp),
                    )
                ids.append(memory_id)
        return ids

    def active_memories(self, user_id):
        user_id = _validate_user_id(user_id)
        with self.connect() as db:
            rows = db.execute("SELECT * FROM memories WHERE user_id=? AND status='active' ORDER BY updated_at DESC",
                              (user_id,)).fetchall()
        return [dict(row) for row in rows]

    def all_memories(self, user_id):
        """Return active and superseded memory versions for explicit history queries."""
        user_id = _validate_user_id(user_id)
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM memories WHERE user_id=? ORDER BY created_at, id",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def memory_history(self, user_id, memory_id):
        """Return the complete supersession lineage containing this memory.

        The recursive query follows both parent and child links while remaining
        scoped to the requesting user. UNION (rather than UNION ALL) prevents
        accidental cycles from causing unbounded recursion.
        """
        user_id = _validate_user_id(user_id)
        memory_id = _validate_positive_id(memory_id, "memory_id")
        with self.connect() as db:
            rows = db.execute("""WITH RECURSIVE lineage(id, supersedes_id) AS (
                    SELECT id, supersedes_id FROM memories WHERE user_id=? AND id=?
                    UNION
                    SELECT m.id, m.supersedes_id FROM memories AS m
                    JOIN lineage AS l
                      ON m.supersedes_id=l.id OR l.supersedes_id=m.id
                    WHERE m.user_id=?
                )
                SELECT m.* FROM memories AS m
                JOIN lineage AS l ON l.id=m.id
                WHERE m.user_id=?
                ORDER BY m.created_at, m.id""",
                (user_id, memory_id, user_id, user_id)).fetchall()
        return [dict(row) for row in rows]

    def delete_memory(self, user_id, memory_id):
        """Delete one memory while preserving the remaining supersession chain.

        Direct descendants are re-parented to the deleted record's predecessor.
        Raw source turns are intentionally retained; use delete_turn for source
        erasure and removal of the entire connected memory lineage.
        """
        user_id = _validate_user_id(user_id)
        memory_id = _validate_positive_id(memory_id, "memory_id")
        with self.connect() as db:
            target = db.execute(
                "SELECT id, supersedes_id FROM memories WHERE user_id=? AND id=?",
                (user_id, memory_id),
            ).fetchone()
            if target is None:
                return False
            children = db.execute(
                "SELECT id, valid_from FROM memories "
                "WHERE user_id=? AND supersedes_id=?",
                (user_id, memory_id),
            ).fetchall()
            parent = None
            if target["supersedes_id"] is not None:
                parent = db.execute(
                    "SELECT id, valid_from FROM memories "
                    "WHERE user_id=? AND id=?",
                    (user_id, target["supersedes_id"]),
                ).fetchone()
            db.execute(
                "DELETE FROM memory_sources WHERE user_id=? AND memory_id=?",
                (user_id, memory_id),
            )
            # Delete the intermediate node before re-parenting its children;
            # the lineage trigger then sees no stale successor on the ancestor.
            db.execute(
                "DELETE FROM memories WHERE user_id=? AND id=?",
                (user_id, memory_id),
            )
            db.execute(
                "UPDATE memories SET supersedes_id=?, updated_at=? "
                "WHERE user_id=? AND supersedes_id=?",
                (target["supersedes_id"], now(), user_id, memory_id),
            )
            # When an intermediate version is erased, the surviving parent
            # remains valid until the surviving child begins. Otherwise the
            # historical timeline would retain a gap at the deleted version's
            # former start. Legacy undated rows remain untouched.
            if parent is not None:
                if not children:
                    # Removing the latest version reopens its predecessor;
                    # leaving the deleted version's start as valid_until would
                    # make the surviving active fact appear already expired.
                    db.execute(
                        "UPDATE memories SET status='active', valid_until=NULL, updated_at=? "
                        "WHERE user_id=? AND id=?",
                        (now(), user_id, parent["id"]),
                    )
                elif parent["valid_from"] is not None and len(children) == 1:
                    child_start = children[0]["valid_from"]
                    if child_start is not None:
                        db.execute(
                            "UPDATE memories SET valid_until=?, updated_at=? "
                            "WHERE user_id=? AND id=?",
                            (child_start, now(), user_id, parent["id"]),
                        )
            return True

    def delete_turn(self, user_id, turn_id):
        """Erase a raw turn and every memory in its connected supersession lineage.

        The operation is user-scoped and atomic. Removing a predecessor also
        removes corrected descendants so the erased source cannot remain
        represented by later versions of the same fact.
        """
        user_id = _validate_user_id(user_id)
        turn_id = _validate_positive_id(turn_id, "turn_id")
        with self.connect() as db:
            turn = db.execute(
                "SELECT id FROM turns WHERE user_id=? AND id=?",
                (user_id, turn_id),
            ).fetchone()
            if turn is None:
                return False

            # Remove only this source association first. A duplicate fact may
            # still be supported by another turn and must remain available.
            linked = db.execute("""SELECT id FROM memories
                WHERE user_id=? AND source_turn_id=?
                UNION
                SELECT memory_id FROM memory_sources
                WHERE user_id=? AND source_turn_id=?""",
                (user_id, turn_id, user_id, turn_id)).fetchall()
            db.execute("DELETE FROM memory_sources WHERE user_id=? AND source_turn_id=?",
                       (user_id, turn_id))

            orphaned = []
            for linked_row in linked:
                memory_id = int(linked_row["id"])
                remaining = db.execute("""SELECT source_turn_id FROM memory_sources
                    WHERE user_id=? AND memory_id=? ORDER BY source_turn_id""",
                    (user_id, memory_id)).fetchall()
                if remaining:
                    db.execute("UPDATE memories SET source_turn_id=?, updated_at=? WHERE user_id=? AND id=?",
                               (int(remaining[0]["source_turn_id"]), now(), user_id, memory_id))
                else:
                    # A memory with no remaining source cannot be retained as
                    # a sourced fact. Preserve the existing privacy-first rule
                    # by erasing its connected supersession lineage.
                    orphaned.append(memory_id)

            for memory_id in orphaned:
                db.execute("""WITH RECURSIVE lineage(id, supersedes_id) AS (
                        SELECT id, supersedes_id FROM memories
                        WHERE user_id=? AND id=?
                        UNION
                        SELECT m.id, m.supersedes_id FROM memories AS m
                        JOIN lineage AS l
                          ON m.supersedes_id=l.id OR l.supersedes_id=m.id
                        WHERE m.user_id=?
                    )
                    DELETE FROM memory_sources WHERE user_id=? AND memory_id IN (
                        SELECT id FROM lineage
                    )""", (user_id, memory_id, user_id, user_id))
                db.execute("""WITH RECURSIVE lineage(id, supersedes_id) AS (
                        SELECT id, supersedes_id FROM memories
                        WHERE user_id=? AND id=?
                        UNION
                        SELECT m.id, m.supersedes_id FROM memories AS m
                        JOIN lineage AS l
                          ON m.supersedes_id=l.id OR l.supersedes_id=m.id
                        WHERE m.user_id=?
                    )
                    DELETE FROM memories WHERE user_id=? AND id IN (
                        SELECT id FROM lineage
                    )""", (user_id, memory_id, user_id, user_id))

            db.execute("DELETE FROM turns WHERE user_id=? AND id=?",
                       (user_id, turn_id))
            return True

    def delete_user_data(self, user_id):
        """Erase every local turn and memory for one user in a single transaction.

        This affects only the live database. Backups, exported files, provider-side
        copies, and filesystem snapshots must be handled separately.
        """
        user_id = _validate_user_id(user_id)
        with self.connect() as db:
            memory_count = db.execute(
                "SELECT COUNT(*) FROM memories WHERE user_id=?", (user_id,)
            ).fetchone()[0]
            turn_count = db.execute(
                "SELECT COUNT(*) FROM turns WHERE user_id=?", (user_id,)
            ).fetchone()[0]
            db.execute("DELETE FROM memory_sources WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM memories WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM turns WHERE user_id=?", (user_id,))
            return {"memories_deleted": int(memory_count), "turns_deleted": int(turn_count)}

    def search_turns(self, user_id, query, limit=5):
        user_id = _validate_user_id(user_id)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        _validate_limit(limit)
        query_terms = set(_terms(query))
        with self.connect() as db:
            rows = db.execute("SELECT * FROM turns WHERE user_id=? ORDER BY id DESC",
                              (user_id,)).fetchall()
        found = []
        for row in rows:
            terms = set(_terms(row["text"]))
            score = len(query_terms & terms) / max(1, len(query_terms | terms))
            if score:
                item = dict(row)
                item["score"] = score
                found.append(item)
        return sorted(found, key=lambda x: x["score"], reverse=True)[:limit]

    def search(self, user_id, query, query_embedding=None, limit=5, as_of=None,
               mode="hybrid", include_superseded=False, query_embedding_model=None):
        user_id = _validate_user_id(user_id)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        _validate_limit(limit)
        if type(include_superseded) is not bool:
            raise ValueError("include_superseded must be a boolean")
        if not isinstance(mode, str) or mode not in {"lexical", "semantic", "hybrid"}:
            raise ValueError("mode must be lexical, semantic, or hybrid")
        if mode == "semantic" and query_embedding is None:
            raise ValueError("semantic retrieval requires a query embedding")
        if query_embedding is not None:
            query_embedding = _validate_embedding(query_embedding, "query_embedding")
            if query_embedding_model is None:
                query_embedding_model = "legacy-unspecified"
            if not isinstance(query_embedding_model, str) or not query_embedding_model.strip():
                raise ValueError("query_embedding_model must be a non-empty string")
        query_terms = set(_terms(query))
        explicit_as_of = as_of is not None
        as_of = _parse_aware_timestamp(as_of if explicit_as_of else now(), "as_of")
        results = []
        if include_superseded or explicit_as_of:
            with self.connect() as db:
                rows = db.execute(
                    "SELECT * FROM memories WHERE user_id=? ORDER BY updated_at DESC",
                    (user_id,),
                ).fetchall()
            candidates = [dict(row) for row in rows]
        else:
            candidates = self.active_memories(user_id)
        for row in candidates:
            row_valid_from = (
                _parse_aware_timestamp(row["valid_from"], "stored valid_from")
                if row.get("valid_from") else None
            )
            row_valid_until = (
                _parse_aware_timestamp(row["valid_until"], "stored valid_until")
                if row.get("valid_until") else None
            )
            if row_valid_from is not None and row_valid_from > as_of:
                continue
            if (not include_superseded or explicit_as_of) and row_valid_until is not None and row_valid_until <= as_of:
                continue
            terms = set(_terms(row["content"]))
            lexical = len(query_terms & terms) / max(1, len(query_terms | terms))
            semantic = 0.0
            semantic_available = (
                query_embedding is not None
                and row["embedding"] is not None
                and row.get("embedding_model") == query_embedding_model
            )
            if semantic_available:
                try:
                    stored_vector = json.loads(row["embedding"])
                    if len(stored_vector) != len(query_embedding):
                        semantic_available = False
                    else:
                        semantic = cosine(query_embedding, stored_vector)
                except (ValueError, TypeError):
                    semantic_available = False
            if mode == "semantic":
                score = semantic if semantic_available else 0.0
            elif mode == "hybrid":
                # Do not penalize rows that lack a compatible stored vector:
                # use their lexical score until a matching embedding is available.
                score = (
                    0.75 * semantic + 0.25 * lexical
                    if semantic_available else lexical
                )
            else:
                score = lexical
            if score > 0:
                score += 0.05 * float(row["importance"])
                row["score"] = score
                results.append(row)
        return sorted(results, key=lambda x: x["score"], reverse=True)[:limit]

def _validate_limit(limit):
    """Reject invalid result limits instead of applying surprising Python slicing."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if limit > 9_223_372_036_854_775_807:
        raise ValueError("limit must not exceed SQLite's maximum integer")


def _terms(text):
    """Tokenize with conservative morphology and a few transparent paraphrase aliases.

    This remains lexical retrieval (not embeddings): aliases only normalize common
    surface forms such as 'data store'/'database' and 'forecast'/'prediction'.
    """
    raw = re.findall(r"[a-z0-9_]+", text.lower())
    terms = []
    for token in raw:
        if len(token) <= 1:
            continue
        if token in {"persists", "persistent", "persistence"}:
            token = "database"
        elif token in {"forecast", "forecasts", "forecasting", "prediction", "predictions"}:
            token = "predict"
        elif token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
            token = token[:-1]
        terms.append(token)
    if {"data", "store"}.issubset(terms):
        terms.append("database")
    return terms

def cosine(a, b):
    """Compute cosine similarity without overflow/underflow on finite vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    a = _validate_embedding(a, "left vector")
    b = _validate_embedding(b, "right vector")
    scale_a = max(abs(value) for value in a)
    scale_b = max(abs(value) for value in b)
    if scale_a == 0.0 or scale_b == 0.0:
        return 0.0
    scaled_a = [value / scale_a for value in a]
    scaled_b = [value / scale_b for value in b]
    norm_a = math.sqrt(math.fsum(value * value for value in scaled_a))
    norm_b = math.sqrt(math.fsum(value * value for value in scaled_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return math.fsum(
        (left / norm_a) * (right / norm_b)
        for left, right in zip(scaled_a, scaled_b)
    )
