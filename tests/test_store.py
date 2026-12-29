import concurrent.futures
import json
import os
import threading
import sqlite3
import stat
import tempfile
import unittest
from pathlib import Path
from src.ltm.store import MemoryStore, cosine

class MemoryStoreTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "POSIX database permissions are platform-specific")
    def test_existing_database_fails_closed_without_no_follow_support(self):
        from unittest.mock import patch
        target = Path(self.tmp.name) / "existing-target.sqlite3"
        target.write_bytes(b"not a database")
        link = Path(self.tmp.name) / "existing-link.sqlite3"
        link.symlink_to(target)
        with patch("src.ltm.store.os.O_NOFOLLOW", 0, create=True):
            with self.assertRaisesRegex(OSError, "safe SQLite database opening"):
                MemoryStore(str(link))
        self.assertEqual(target.read_bytes(), b"not a database")

    def test_in_memory_database_is_rejected_instead_of_silently_losing_state(self):
        with self.assertRaisesRegex(ValueError, "file-backed database"):
            MemoryStore(":memory:")

    def test_user_scoped_operations_reject_blank_and_non_string_ids(self):
        operations = (
            lambda value: self.store.add_turn(value, "A turn"),
            lambda value: self.store.add_memory(value, "A fact"),
            lambda value: self.store.add_memories_batch(value, []),
            lambda value: self.store.active_memories(value),
            lambda value: self.store.all_memories(value),
            lambda value: self.store.memory_history(value, 1),
            lambda value: self.store.delete_memory(value, 1),
            lambda value: self.store.delete_turn(value, 1),
            lambda value: self.store.delete_user_data(value),
            lambda value: self.store.search_turns(value, "query"),
            lambda value: self.store.search(value, "query"),
        )
        for operation_index, operation in enumerate(operations):
            for value in (None, 1, [], "", "   "):
                with self.subTest(operation=operation_index, user_id=value):
                    with self.assertRaisesRegex(ValueError, "user_id must be a non-empty string"):
                        operation(value)

    def test_add_turn_rejects_non_text_or_empty_turns(self):
        for value in (None, 1, [], {}, "", "   "):
            with self.subTest(text=value):
                with self.assertRaisesRegex(ValueError, "turn text must be a non-empty string"):
                    self.store.add_turn("alice", value)
        with self.store.connect() as db:
            count = db.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        self.assertEqual(count, 0)

    def test_live_database_file_is_owner_only_on_posix(self):
        if os.name != "posix":
            self.skipTest("POSIX file permissions are unavailable")
        database = Path(self.tmp.name) / "private-db" / "memory.sqlite3"
        store = MemoryStore(str(database))
        self.assertTrue(database.is_file())
        self.assertEqual(stat.S_IMODE(database.stat().st_mode), 0o600)
        self.assertEqual(
            stat.S_IMODE(database.parent.stat().st_mode), 0o700
        )
        store.add_memory("alice", "Private database fact")
        self.assertEqual(stat.S_IMODE(database.stat().st_mode), 0o600)

    def test_existing_database_permissions_are_tightened_before_use(self):
        if os.name != "posix":
            self.skipTest("POSIX file permissions are unavailable")
        database = Path(self.tmp.name) / "existing.sqlite3"
        database.touch(mode=0o644)
        os.chmod(database, 0o644)
        MemoryStore(str(database))
        self.assertEqual(stat.S_IMODE(database.stat().st_mode), 0o600)

    def test_database_path_rejects_symlink_on_posix(self):
        if os.name != "posix" or not getattr(os, "O_NOFOLLOW", 0):
            self.skipTest("POSIX O_NOFOLLOW is unavailable")
        target = Path(self.tmp.name) / "target.sqlite3"
        target.touch(mode=0o600)
        link = Path(self.tmp.name) / "linked.sqlite3"
        link.symlink_to(target)
        with self.assertRaises(OSError):
            MemoryStore(str(link))
        self.assertTrue(link.is_symlink())

    @unittest.skipUnless(os.name == "posix", "POSIX database permissions")
    def test_recreated_database_remains_owner_only(self):
        database = Path(self.store.path)
        database.unlink()
        previous_umask = os.umask(0)
        try:
            with self.store.connect() as db:
                db.execute("CREATE TABLE recreated_probe (value TEXT)")
        finally:
            os.umask(previous_umask)
        self.assertEqual(stat.S_IMODE(database.stat().st_mode), 0o600)

    @unittest.skipUnless(
        os.name == "posix" and getattr(os, "O_NOFOLLOW", 0),
        "POSIX O_NOFOLLOW is required",
    )
    def test_database_path_rejects_symlink_replacement_after_initialization(self):
        database = Path(self.store.path)
        target = Path(self.tmp.name) / "replacement-target.sqlite3"
        target.write_bytes(b"preserve unrelated file")
        os.chmod(target, 0o600)
        database.unlink()
        database.symlink_to(target)
        with self.assertRaises(OSError):
            self.store.connect()
        self.assertEqual(target.read_bytes(), b"preserve unrelated file")

    def test_database_path_rejects_fifo_without_blocking(self):
        if os.name != "posix":
            self.skipTest("POSIX FIFO support is unavailable")
        fifo = Path(self.tmp.name) / "database.fifo"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(ValueError, "regular file"):
            MemoryStore(str(fifo))
        self.assertTrue(fifo.is_fifo())

    def test_database_path_rejects_multiple_hard_links_without_chmod(self):
        if os.name != "posix":
            self.skipTest("POSIX hard-link metadata is unavailable")
        original = Path(self.tmp.name) / "original-data.txt"
        original.write_text("preserve this file", encoding="utf-8")
        os.chmod(original, 0o644)
        database_alias = Path(self.tmp.name) / "memory.sqlite3"
        try:
            os.link(original, database_alias)
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "multiple hard links"):
            MemoryStore(str(database_alias))
        self.assertEqual(original.read_text(encoding="utf-8"), "preserve this file")
        self.assertEqual(stat.S_IMODE(original.stat().st_mode), 0o644)
        self.assertEqual(original.stat().st_nlink, 2)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(str(Path(self.tmp.name) / "test.sqlite3"))
    def tearDown(self):
        self.tmp.cleanup()
    def test_sqlite_rejects_reactivating_a_superseded_predecessor(self):
        predecessor = self.store.add_memory("alice", "Original fact")
        successor = self.store.add_memory(
            "alice", "Corrected fact", supersedes_id=predecessor
        )
        with self.assertRaisesRegex(
            sqlite3.IntegrityError, "superseded predecessor cannot become active"
        ):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET status='active' WHERE id=?",
                    (predecessor,),
                )
        history = self.store.memory_history("alice", predecessor)
        by_id = {row["id"]: row for row in history}
        self.assertEqual(by_id[predecessor]["status"], "superseded")
        self.assertEqual(by_id[successor]["status"], "active")

    def test_store_installs_successor_status_trigger_on_existing_database(self):
        predecessor = self.store.add_memory("alice", "Original fact")
        self.store.add_memory(
            "alice", "Corrected fact", supersedes_id=predecessor
        )
        with self.store.connect() as db:
            db.execute("DROP TRIGGER memories_validate_successor_status_update")
        MemoryStore(self.store.path)
        with self.assertRaisesRegex(
            sqlite3.IntegrityError, "superseded predecessor cannot become active"
        ):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET status='active' WHERE id=?",
                    (predecessor,),
                )

    def test_sqlite_rejects_unknown_memory_status_values(self):
        memory_id = self.store.add_memory("alice", "Known fact")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "memory status"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET status='archived' WHERE id=?",
                    (memory_id,),
                )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "memory status"):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO memories(user_id,content,category,importance,confidence,"
                    "status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                    ("alice", "Unknown state", "fact", 0.5, 0.7, "deleted",
                     "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
                )
        self.assertEqual(self.store.active_memories("alice")[0]["content"], "Known fact")

    def test_sqlite_rejects_invalid_temporal_intervals_from_direct_writes(self):
        created = "2026-01-01T00:00:00+00:00"
        invalid_rows = [
            ("bad interval", "2025-01-02T00:00:00+00:00",
             "2025-01-01T00:00:00+00:00", None),
            ("bad timestamp", "not-a-date", None, None),
            ("expiry without start", None, "2025-01-01T00:00:00+00:00", None),
        ]
        for content, valid_from, valid_until, supersedes_id in invalid_rows:
            with self.subTest(content=content):
                with self.assertRaisesRegex(
                    sqlite3.IntegrityError, "temporal interval"
                ):
                    with self.store.connect() as db:
                        db.execute(
                            "INSERT INTO memories(user_id,content,category,importance,"
                            "confidence,status,created_at,updated_at,valid_from,"
                            "valid_until,supersedes_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                            ("alice", content, "fact", 0.5, 0.7, "active",
                             created, created, valid_from, valid_until, supersedes_id),
                        )

    def test_sqlite_rejects_missing_temporal_start_on_supersession(self):
        predecessor = self.store.add_memory(
            "alice", "Dated predecessor",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        with self.store.connect() as db:
            db.execute(
                "UPDATE memories SET status='superseded' WHERE id=?",
                (predecessor,),
            )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "temporal interval"):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO memories(user_id,content,category,importance,"
                    "confidence,status,created_at,updated_at,supersedes_id) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    ("alice", "Missing start", "fact", 0.5, 0.7, "active",
                     "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00",
                     predecessor),
                )

    def test_sqlite_rejects_nulling_an_existing_temporal_start(self):
        predecessor = self.store.add_memory(
            "alice", "Dated predecessor",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        self.store.add_memory(
            "alice", "Dated successor",
            valid_from="2021-01-01T00:00:00+00:00",
            supersedes_id=predecessor,
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "temporal interval"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET valid_from=NULL, valid_until=NULL WHERE id=?",
                    (predecessor,),
                )

    def test_sqlite_accepts_strict_microsecond_supersession_ordering(self):
        predecessor = self.store.add_memory(
            "alice", "Microsecond predecessor",
            valid_from="2020-01-01T00:00:00.000000+00:00",
        )
        with self.store.connect() as db:
            db.execute(
                "UPDATE memories SET status='superseded' WHERE id=?",
                (predecessor,),
            )
            db.execute(
                "INSERT INTO memories(user_id,content,category,importance,"
                "confidence,status,created_at,updated_at,valid_from,supersedes_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("alice", "One microsecond later", "fact", 0.5, 0.7, "active",
                 "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00",
                 "2020-01-01T00:00:00.000001+00:00", predecessor),
            )
        self.assertEqual(len(self.store.memory_history("alice", predecessor)), 2)

    def test_sqlite_accepts_predecessor_update_one_microsecond_before_successor(self):
        predecessor = self.store.add_memory(
            "alice", "Microsecond predecessor",
            valid_from="2020-01-01T00:00:00.000000+00:00",
        )
        successor = self.store.add_memory(
            "alice", "Microsecond successor",
            valid_from="2020-01-01T00:00:00.000002+00:00",
            supersedes_id=predecessor,
        )
        with self.store.connect() as db:
            db.execute(
                "UPDATE memories SET valid_from=? WHERE id=?",
                ("2020-01-01T00:00:00.000001+00:00", predecessor),
            )
        history = self.store.memory_history("alice", predecessor)
        by_id = {row["id"]: row for row in history}
        self.assertEqual(
            by_id[predecessor]["valid_from"], "2020-01-01T00:00:00.000001+00:00"
        )
        self.assertEqual(by_id[successor]["supersedes_id"], predecessor)

    def test_sqlite_rejects_equal_instant_supersession_with_different_offsets(self):
        predecessor = self.store.add_memory(
            "alice", "Predecessor at UTC midnight",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        with self.store.connect() as db:
            db.execute(
                "UPDATE memories SET status='superseded' WHERE id=?",
                (predecessor,),
            )
        created = "2026-01-01T00:00:00+00:00"
        with self.assertRaisesRegex(sqlite3.IntegrityError, "temporal interval"):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO memories(user_id,content,category,importance,"
                    "confidence,status,created_at,updated_at,valid_from,supersedes_id) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    ("alice", "Equal-instant replacement", "fact", 0.5, 0.7,
                     "active", created, created, "2020-01-01T01:00:00+01:00",
                     predecessor),
                )

    def test_sqlite_rejects_predecessor_start_equal_to_successor_instant_with_offset(self):
        predecessor = self.store.add_memory(
            "alice", "Dated predecessor",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        successor = self.store.add_memory(
            "alice", "Dated successor",
            valid_from="2021-01-01T00:00:00+00:00",
            supersedes_id=predecessor,
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "temporal interval"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET valid_from=? WHERE id=?",
                    ("2021-01-01T01:00:00+01:00", predecessor),
                )
        history = self.store.memory_history("alice", predecessor)
        by_id = {row["id"]: row for row in history}
        self.assertEqual(by_id[predecessor]["valid_from"], "2020-01-01T00:00:00+00:00")
        self.assertEqual(by_id[successor]["valid_from"], "2021-01-01T00:00:00+00:00")

    def test_sqlite_rejects_direct_supersession_before_predecessor_start(self):
        old = self.store.add_memory(
            "alice", "Dated predecessor",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        successor = self.store.add_memory(
            "alice", "Valid direct replacement",
            valid_from="2021-01-01T00:00:00+00:00",
            supersedes_id=old,
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "temporal interval"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET valid_from=? WHERE id=?",
                    ("2019-12-31T23:59:59+00:00", successor),
                )

    def test_sqlite_rejects_direct_update_that_inverts_temporal_interval(self):
        memory_id = self.store.add_memory(
            "alice", "Initially valid",
            valid_from="2020-01-01T00:00:00+00:00",
            valid_until="2021-01-01T00:00:00+00:00",
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "temporal interval"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET valid_until=? WHERE id=?",
                    ("2019-12-31T00:00:00+00:00", memory_id),
                )
        row = self.store.memory_history("alice", memory_id)[0]
        self.assertEqual(row["valid_until"], "2021-01-01T00:00:00+00:00")

    def test_sqlite_rejects_predecessor_update_that_invalidates_successor(self):
        predecessor = self.store.add_memory(
            "alice", "Dated predecessor",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        successor = self.store.add_memory(
            "alice", "Dated successor",
            valid_from="2021-01-01T00:00:00+00:00",
            supersedes_id=predecessor,
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "temporal interval"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET valid_from=?, valid_until=NULL WHERE id=?",
                    ("2022-01-01T00:00:00+00:00", predecessor),
                )
        history = self.store.memory_history("alice", predecessor)
        by_id = {row["id"]: row for row in history}
        self.assertEqual(by_id[predecessor]["valid_from"], "2020-01-01T00:00:00+00:00")
        self.assertEqual(by_id[successor]["supersedes_id"], predecessor)

    def test_sqlite_rejects_direct_branching_supersession_lineage(self):
        predecessor = self.store.add_memory(
            "alice", "Original fact",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        first_successor = self.store.add_memory(
            "alice", "First correction",
            valid_from="2021-01-01T00:00:00+00:00",
            supersedes_id=predecessor,
        )
        created = "2026-01-01T00:00:00+00:00"
        with self.assertRaisesRegex(sqlite3.IntegrityError, "lineage must remain linear"):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO memories(user_id,content,category,importance,"
                    "confidence,status,created_at,updated_at,valid_from,supersedes_id) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    ("alice", "Second conflicting correction", "fact", 0.5, 0.7,
                     "active", created, created, "2022-01-01T00:00:00+00:00",
                     predecessor),
                )
        history = self.store.memory_history("alice", first_successor)
        self.assertEqual(
            [row["content"] for row in history],
            ["Original fact", "First correction"],
        )

    def test_sqlite_rejects_direct_supersession_cycles_with_legacy_null_dates(self):
        with self.store.connect() as db:
            for trigger in (
                "memories_validate_temporal_insert",
                "memories_validate_temporal_update",
                "memories_validate_temporal_order_insert",
                "memories_validate_temporal_order_update",
            ):
                db.execute(f"DROP TRIGGER {trigger}")
            created = "2026-01-01T00:00:00+00:00"
            db.execute(
                "INSERT INTO memories(user_id,content,category,importance,confidence,"
                "status,created_at,updated_at,valid_from,valid_until) "
                "VALUES(?,?,?,?,?,?,?,?,NULL,NULL)",
                ("alice", "First lineage row", "fact", 0.5, 0.7, "superseded",
                 created, created),
            )
            first = db.execute("SELECT last_insert_rowid()").fetchone()[0]
            db.execute(
                "INSERT INTO memories(user_id,content,category,importance,confidence,"
                "status,created_at,updated_at,valid_from,valid_until,supersedes_id) "
                "VALUES(?,?,?,?,?,?,?,?,NULL,NULL,?)",
                ("alice", "Second lineage row", "fact", 0.5, 0.7, "superseded",
                 created, created, first),
            )
            second = db.execute("SELECT last_insert_rowid()").fetchone()[0]
            db.execute(
                "INSERT INTO memories(user_id,content,category,importance,confidence,"
                "status,created_at,updated_at,valid_from,valid_until,supersedes_id) "
                "VALUES(?,?,?,?,?,?,?,?,NULL,NULL,?)",
                ("alice", "Third lineage row", "fact", 0.5, 0.7, "superseded",
                 created, created, second),
            )
            third = db.execute("SELECT last_insert_rowid()").fetchone()[0]
        MemoryStore(self.store.path)
        with self.store.connect() as db:
            db.execute("DROP TRIGGER memories_validate_temporal_update")
            db.execute("DROP TRIGGER memories_validate_temporal_order_update")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "must not contain a cycle"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET supersedes_id=? WHERE id=?",
                    (third, first),
                )
        history = self.store.memory_history("alice", first)
        self.assertEqual([row["id"] for row in history], [first, second, third])

    def test_store_recreates_temporal_insert_trigger_on_existing_database(self):
        with self.store.connect() as db:
            db.execute("DROP TRIGGER memories_validate_temporal_insert")
            db.execute("""
                CREATE TRIGGER memories_validate_temporal_insert
                BEFORE INSERT ON memories
                BEGIN
                    SELECT RAISE(ABORT, 'stale insert trigger definition');
                END
            """)
        MemoryStore(self.store.path)
        with self.store.connect() as db:
            trigger_sql = db.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' "
                "AND name='memories_validate_temporal_insert'"
            ).fetchone()["sql"]
        self.assertIn("temporal_insert_trigger_version_6", trigger_sql)
        self.assertNotIn("stale insert trigger definition", trigger_sql)

    def test_store_recreates_temporal_update_trigger_on_existing_database(self):
        with self.store.connect() as db:
            db.execute("DROP TRIGGER memories_validate_temporal_update")
            db.execute("""
                CREATE TRIGGER memories_validate_temporal_update
                BEFORE UPDATE OF valid_from ON memories
                BEGIN
                    SELECT RAISE(ABORT, 'stale trigger definition');
                END
            """)
        MemoryStore(self.store.path)
        with self.store.connect() as db:
            trigger_sql = db.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' "
                "AND name='memories_validate_temporal_update'"
            ).fetchone()["sql"]
        self.assertIn("successor", trigger_sql)
        self.assertIn("temporal_trigger_version_6", trigger_sql)
        self.assertNotIn("stale trigger definition", trigger_sql)

    def test_store_rejects_coerced_memory_and_turn_identifiers(self):
        turn_id = self.store.add_turn("alice", "Source turn")
        memory_id = self.store.add_memory(
            "alice", "Sourced fact", source_turn_id=turn_id
        )
        invalid_ids = (True, False, 0.5, "1", 0)
        for value in invalid_ids:
            with self.subTest(operation="source_turn_id", value=value):
                with self.assertRaisesRegex(ValueError, "source_turn_id"):
                    self.store.add_memory("alice", "New fact", source_turn_id=value)
            with self.subTest(operation="supersedes_id", value=value):
                with self.assertRaisesRegex(ValueError, "supersedes_id"):
                    self.store.add_memory("alice", "Correction", supersedes_id=value)
            with self.subTest(operation="memory_history", value=value):
                with self.assertRaisesRegex(ValueError, "memory_id"):
                    self.store.memory_history("alice", value)
            with self.subTest(operation="delete_memory", value=value):
                with self.assertRaisesRegex(ValueError, "memory_id"):
                    self.store.delete_memory("alice", value)
            with self.subTest(operation="delete_turn", value=value):
                with self.assertRaisesRegex(ValueError, "turn_id"):
                    self.store.delete_turn("alice", value)
        self.assertEqual(
            [row["content"] for row in self.store.active_memories("alice")],
            ["Sourced fact"],
        )
        self.assertTrue(self.store.memory_history("alice", memory_id))

    def test_memory_importance_and_confidence_require_finite_unit_interval(self):
        invalid_values = (True, False, float("nan"), float("inf"), -0.01, 1.01, "0.5")
        for field in ("importance", "confidence"):
            for value in invalid_values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        self.store.add_memory("alice", "Invalid value", **{field: value})
        memory_id = self.store.add_memory(
            "alice", "Valid value", importance=0, confidence=1
        )
        self.assertGreater(memory_id, 0)

    def test_memory_scores_reject_integer_overflow_as_value_error(self):
        for field in ("importance", "confidence"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "finite number between 0 and 1"):
                    self.store.add_memory(
                        "alice", "Overflow score", **{field: 10 ** 10000}
                    )
                with self.assertRaisesRegex(ValueError, "finite number between 0 and 1"):
                    self.store.add_memories_batch(
                        "alice",
                        [{"content": "Overflow batch score", field: 10 ** 10000}],
                    )

    def test_batch_memory_import_validates_importance_and_confidence(self):
        for field in ("importance", "confidence"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    self.store.add_memories_batch("alice", [
                        {"content": "valid first row"},
                        {"content": "invalid row", field: float("nan")},
                    ])
                self.assertEqual(self.store.active_memories("alice"), [])
        ids = self.store.add_memories_batch("alice", [{
            "content": "valid batch row", "importance": 0.25, "confidence": 0.75,
        }])
        self.assertEqual(len(ids), 1)

    def test_memory_categories_must_be_non_empty_strings(self):
        invalid = (None, 1, [], "", "   ")
        for category in invalid:
            with self.subTest(operation="add_memory", category=category):
                with self.assertRaisesRegex(ValueError, "category"):
                    self.store.add_memory("alice", "invalid category", category=category)
            with self.subTest(operation="batch", category=category):
                with self.assertRaisesRegex(ValueError, "category"):
                    self.store.add_memories_batch("alice", [
                        {"content": "valid earlier row"},
                        {"content": "invalid category", "category": category},
                    ])
                self.assertEqual(self.store.active_memories("alice"), [])
        memory_id = self.store.add_memory("alice", "trim category", category="  fact  ")
        self.assertEqual(self.store.active_memories("alice")[0]["category"], "fact")
        batch_ids = self.store.add_memories_batch("alice", [
            {"content": "trim batch category", "category": "  preference  "}
        ])
        self.assertEqual(
            next(row for row in self.store.active_memories("alice")
                 if row["id"] == batch_ids[0])["category"],
            "preference",
        )

        with self.assertRaisesRegex(sqlite3.IntegrityError, "memory category"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET category=? WHERE id=?", (" \t\n", memory_id)
                )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "memory category"):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO memories(user_id,content,category,importance,confidence,"
                    "status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                    ("alice", "direct SQL invalid category", "", 0.5, 0.7, "active",
                     "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
                )

    def test_sqlite_connection_context_closes_connection(self):
        db = self.store.connect()
        with db:
            self.assertEqual(db.execute("SELECT 1").fetchone()[0], 1)
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_sqlite_connection_closes_after_exception(self):
        db = self.store.connect()
        with self.assertRaisesRegex(RuntimeError, "expected"):
            with db:
                raise RuntimeError("expected")
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_sqlite_connection_enables_secure_delete_and_busy_timeout(self):
        with self.store.connect() as db:
            self.assertEqual(db.execute("PRAGMA secure_delete").fetchone()[0], 1)
            self.assertEqual(db.execute("PRAGMA busy_timeout").fetchone()[0], 5000)

    @unittest.skipUnless(os.name == "posix", "POSIX file permissions are platform-specific")
    def test_live_database_file_is_owner_only(self):
        mode = stat.S_IMODE(Path(self.store.path).stat().st_mode)
        self.assertEqual(mode & 0o077, 0)
        self.assertEqual(mode & 0o700, 0o600)

    def test_concurrent_store_initialization_serializes_schema_migrations(self):
        path = Path(self.tmp.name) / "concurrent.sqlite3"
        barrier = threading.Barrier(6)

        def initialize():
            barrier.wait(timeout=5)
            return MemoryStore(str(path))

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            stores = list(executor.map(lambda _: initialize(), range(6)))
        self.assertEqual(len(stores), 6)
        with sqlite3.connect(path) as db:
            columns = {
                row[1] for row in db.execute("PRAGMA table_info(memories)")
            }
        self.assertTrue({
            "embedding_model", "valid_from", "valid_until", "supersedes_id"
        }.issubset(columns))

    def test_additive_migration_upgrades_legacy_memories_table(self):
        legacy_path = Path(self.tmp.name) / "legacy.sqlite3"
        with sqlite3.connect(legacy_path) as db:
            db.execute("""CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL, content TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'fact',
                importance REAL NOT NULL DEFAULT 0.5,
                confidence REAL NOT NULL DEFAULT 0.7,
                embedding TEXT, source_turn_id INTEGER,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )""")
            db.execute("""INSERT INTO memories
                (user_id, content, created_at, updated_at)
                VALUES ('alice', 'Legacy fact', '2020-01-01', '2020-01-01')""")
        migrated = MemoryStore(str(legacy_path))
        row = migrated.active_memories("alice")[0]
        self.assertEqual(row["content"], "Legacy fact")
        self.assertIn("valid_from", row)
        self.assertIn("valid_until", row)
        self.assertIn("supersedes_id", row)
        self.assertIsNone(row["supersedes_id"])

    def test_search_rejects_non_positive_or_non_integer_limits(self):
        for limit in (0, -1, True, 1.5, "2"):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "limit must be a positive integer"):
                    self.store.search("alice", "anything", limit=limit)

    def test_retrieval_rejects_blank_or_non_string_queries_and_non_boolean_history_flag(self):
        for query in (None, 1, [], "", "   "):
            with self.subTest(operation="search", query=query):
                with self.assertRaisesRegex(ValueError, "query must be a non-empty string"):
                    self.store.search("alice", query)
            with self.subTest(operation="search_turns", query=query):
                with self.assertRaisesRegex(ValueError, "query must be a non-empty string"):
                    self.store.search_turns("alice", query)
        for value in (None, 0, 1, "false", []):
            with self.subTest(include_superseded=value):
                with self.assertRaisesRegex(ValueError, "include_superseded must be a boolean"):
                    self.store.search("alice", "query", include_superseded=value)

        for mode in (None, [], {}, 1):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "mode must be lexical"):
                    self.store.search("alice", "query", mode=mode)

    def test_turn_retrieval_has_user_id_ordering_index(self):
        with self.store.connect() as db:
            indexes = {
                row[1] for row in db.execute("PRAGMA index_list(turns)")
            }
            self.assertIn("idx_turns_user_id_id", indexes)
            plan = db.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM turns WHERE user_id=? ORDER BY id DESC",
                ("alice",),
            ).fetchall()
        self.assertTrue(any("idx_turns_user_id_id" in row[3] for row in plan))

    def test_search_turns_rejects_non_positive_or_non_integer_limits(self):
        for limit in (0, -1, True, 1.5, "2"):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "limit must be a positive integer"):
                    self.store.search_turns("alice", "anything", limit=limit)

    def test_user_isolation(self):
        self.store.add_memory("alice", "Uses PyTorch for model training")
        self.store.add_memory("bob", "Uses TensorFlow for experiments")
        self.assertEqual(len(self.store.search("alice", "PyTorch")), 1)
        self.assertEqual(self.store.search("alice", "TensorFlow"), [])
    def test_embedding_vectors_reject_empty_nonfinite_and_non_numeric_values(self):
        invalid_vectors = ([], [float("nan")], [float("inf")], [True], ["1.0"])
        for vector in invalid_vectors:
            with self.subTest(vector=vector):
                with self.assertRaisesRegex(ValueError, "embedding"):
                    self.store.add_memory("alice", "Invalid vector", embedding=vector)
                with self.assertRaisesRegex(ValueError, "query_embedding"):
                    self.store.search(
                        "alice", "query", query_embedding=vector,
                        query_embedding_model="model-a",
                    )

    def test_duplicate_memory_refreshes_embedding_when_model_changes(self):
        memory_id = self.store.add_memory(
            "alice", "Stable fact", embedding=[1.0, 0.0],
            embedding_model="model-a",
        )
        duplicate_id = self.store.add_memory(
            "alice", "Stable fact", embedding=[0.0, 1.0],
            embedding_model="model-b",
        )
        self.assertEqual(memory_id, duplicate_id)
        with self.store.connect() as db:
            row = db.execute(
                "SELECT embedding, embedding_model FROM memories WHERE id=?",
                (memory_id,),
            ).fetchone()
        self.assertEqual(row["embedding_model"], "model-b")
        self.assertEqual(json.loads(row["embedding"]), [0.0, 1.0])

    def test_semantic_retrieval_never_compares_different_embedding_models(self):
        self.store.add_memory(
            "alice", "Vector fact from model A", embedding=[1.0, 0.0],
            embedding_model="model-a",
        )
        self.store.add_memory(
            "alice", "Vector fact from model B", embedding=[0.0, 1.0],
            embedding_model="model-b",
        )
        model_a = self.store.search(
            "alice", "unrelated query", query_embedding=[1.0, 0.0],
            query_embedding_model="model-a", mode="semantic",
        )
        model_b = self.store.search(
            "alice", "unrelated query", query_embedding=[0.0, 1.0],
            query_embedding_model="model-b", mode="semantic",
        )
        self.assertEqual([row["content"] for row in model_a], ["Vector fact from model A"])
        self.assertEqual([row["content"] for row in model_b], ["Vector fact from model B"])

    def test_hybrid_retrieval_uses_full_lexical_score_without_compatible_vector(self):
        memory_id = self.store.add_memory(
            "alice", "Gardening facts and tomato plants", importance=0.4
        )
        lexical = self.store.search(
            "alice", "tomato plants", mode="lexical"
        )
        hybrid = self.store.search(
            "alice", "tomato plants", query_embedding=[1.0, 0.0],
            query_embedding_model="model-a", mode="hybrid",
        )
        self.assertEqual([row["id"] for row in hybrid], [memory_id])
        self.assertEqual(hybrid[0]["score"], lexical[0]["score"])

    def test_hybrid_retrieval_falls_back_when_embedding_dimensions_differ(self):
        self.store.add_memory(
            "alice", "Tomato plants need water", importance=0.4,
            embedding=[1.0, 0.0, 0.0], embedding_model="model-a",
        )
        lexical = self.store.search("alice", "tomato plants", mode="lexical")
        hybrid = self.store.search(
            "alice", "tomato plants", query_embedding=[1.0, 0.0],
            query_embedding_model="model-a", mode="hybrid",
        )
        self.assertEqual(hybrid[0]["score"], lexical[0]["score"])

    def test_legacy_embedding_without_model_identity_is_not_used_with_named_model(self):
        memory_id = self.store.add_memory(
            "alice", "Legacy vector fact", embedding=[1.0, 0.0]
        )
        with self.store.connect() as db:
            db.execute(
                "UPDATE memories SET embedding_model=NULL WHERE id=?", (memory_id,)
            )
        results = self.store.search(
            "alice", "unrelated query", query_embedding=[1.0, 0.0],
            query_embedding_model="gemini-embedding-001", mode="semantic",
        )
        self.assertEqual(results, [])

    def test_user_isolation_applies_to_semantic_and_hybrid_retrieval(self):
        self.store.add_memory(
            "alice", "Private vector fact", embedding=[1.0, 0.0]
        )
        self.store.add_memory(
            "bob", "Bob vector fact", embedding=[1.0, 0.0]
        )
        for mode in ("semantic", "hybrid"):
            with self.subTest(mode=mode):
                rows = self.store.search(
                    "alice", "unrelated query", query_embedding=[1.0, 0.0],
                    mode=mode,
                )
                self.assertEqual([row["content"] for row in rows], ["Private vector fact"])

    def test_duplicate_guard(self):
        a = self.store.add_memory("alice", "Prefers concise answers")
        b = self.store.add_memory("alice", "Prefers concise answers")
        self.assertEqual(a, b)
        self.assertEqual(len(self.store.active_memories("alice")), 1)

    def test_duplicate_memory_preserves_all_source_turns(self):
        first_turn = self.store.add_turn("alice", "I prefer concise answers")
        second_turn = self.store.add_turn("alice", "I still prefer concise answers")
        first = self.store.add_memory(
            "alice", "Prefers concise answers", source_turn_id=first_turn
        )
        second = self.store.add_memory(
            "alice", "Prefers concise answers", source_turn_id=second_turn
        )
        self.assertEqual(first, second)
        with self.store.connect() as db:
            sources = db.execute(
                "SELECT source_turn_id FROM memory_sources "
                "WHERE user_id=? AND memory_id=? ORDER BY source_turn_id",
                ("alice", first),
            ).fetchall()
        self.assertEqual(
            [row["source_turn_id"] for row in sources],
            [first_turn, second_turn],
        )

    def test_deleting_one_duplicate_source_preserves_fact_until_last_source_is_deleted(self):
        first_turn = self.store.add_turn("alice", "I prefer concise answers")
        second_turn = self.store.add_turn("alice", "I still prefer concise answers")
        memory_id = self.store.add_memory(
            "alice", "Prefers concise answers", source_turn_id=first_turn
        )
        self.assertEqual(
            self.store.add_memory(
                "alice", "Prefers concise answers", source_turn_id=second_turn
            ),
            memory_id,
        )

        self.assertTrue(self.store.delete_turn("alice", first_turn))
        remaining = self.store.active_memories("alice")
        self.assertEqual([row["id"] for row in remaining], [memory_id])
        self.assertEqual(remaining[0]["source_turn_id"], second_turn)
        with self.store.connect() as db:
            sources = db.execute(
                "SELECT source_turn_id FROM memory_sources WHERE memory_id=?",
                (memory_id,),
            ).fetchall()
        self.assertEqual([row["source_turn_id"] for row in sources], [second_turn])

        self.assertTrue(self.store.delete_turn("alice", second_turn))
        self.assertEqual(self.store.active_memories("alice"), [])

    def test_startup_migration_backfills_legacy_memory_source(self):
        legacy_path = Path(self.tmp.name) / "legacy_sources.sqlite3"
        with sqlite3.connect(legacy_path) as db:
            db.executescript("""
                CREATE TABLE turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL, text TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL, content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'fact',
                    importance REAL NOT NULL DEFAULT 0.5,
                    confidence REAL NOT NULL DEFAULT 0.7,
                    embedding TEXT, source_turn_id INTEGER,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                INSERT INTO turns(user_id, text, created_at)
                    VALUES ('alice', 'Legacy source', '2020-01-01T00:00:00+00:00');
                INSERT INTO memories(user_id, content, source_turn_id, created_at, updated_at)
                    VALUES ('alice', 'Legacy fact', 1, '2020-01-01T00:00:00+00:00',
                            '2020-01-01T00:00:00+00:00');
            """)
        migrated = MemoryStore(str(legacy_path))
        with migrated.connect() as db:
            sources = db.execute(
                "SELECT memory_id, user_id, source_turn_id FROM memory_sources"
            ).fetchall()
        self.assertEqual(
            [(row["memory_id"], row["user_id"], row["source_turn_id"]) for row in sources],
            [(1, "alice", 1)],
        )
    def test_delete(self):
        mid = self.store.add_memory("alice", "Temporary fact")
        self.assertTrue(self.store.delete_memory("alice", mid))
        self.assertFalse(self.store.active_memories("alice"))
    def test_delete_memory_reparents_descendants_and_preserves_history(self):
        first = self.store.add_memory("alice", "Uses TensorFlow")
        second = self.store.add_memory("alice", "Uses PyTorch", supersedes_id=first)
        third = self.store.add_memory("alice", "Uses JAX", supersedes_id=second)
        self.assertTrue(self.store.delete_memory("alice", second))
        history = self.store.memory_history("alice", third)
        self.assertEqual([row["id"] for row in history], [first, third])
        self.assertEqual(
            next(row for row in history if row["id"] == third)["supersedes_id"],
            first,
        )
        self.assertEqual(
            [row["id"] for row in self.store.active_memories("alice")],
            [third],
        )

    def test_delete_memory_is_user_scoped_and_does_not_rewire_other_users(self):
        first = self.store.add_memory("alice", "Alice original")
        second = self.store.add_memory("alice", "Alice corrected", supersedes_id=first)
        bob = self.store.add_memory("bob", "Bob independent")
        self.assertFalse(self.store.delete_memory("bob", second))
        self.assertEqual(
            [row["id"] for row in self.store.memory_history("alice", second)],
            [first, second],
        )
        self.assertEqual(self.store.active_memories("bob")[0]["id"], bob)

    def test_sqlite_triggers_enforce_same_user_provenance_and_supersession(self):
        alice_turn = self.store.add_turn("alice", "Alice source")
        bob_turn = self.store.add_turn("bob", "Bob source")
        alice_memory = self.store.add_memory(
            "alice", "Alice fact", source_turn_id=alice_turn
        )
        bob_memory = self.store.add_memory("bob", "Bob fact")

        with self.assertRaises(sqlite3.IntegrityError):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET source_turn_id=? WHERE id=?",
                    (bob_turn, alice_memory),
                )
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET supersedes_id=? WHERE id=?",
                    (bob_memory, alice_memory),
                )
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO memory_sources(memory_id,user_id,source_turn_id,created_at) "
                    "VALUES(?,?,?,?)",
                    (alice_memory, "alice", bob_turn, "2026-01-01T00:00:00+00:00"),
                )
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO memory_sources(memory_id,user_id,source_turn_id,created_at) "
                    "VALUES(?,?,?,?)",
                    (999999, "alice", alice_turn, "2026-01-01T00:00:00+00:00"),
                )

    def test_sqlite_rejects_identity_changes_for_referenced_turns_and_memories(self):
        turn_id = self.store.add_turn("alice", "Source turn")
        memory_id = self.store.add_memory(
            "alice", "Sourced fact", source_turn_id=turn_id
        )
        successor_id = self.store.add_memory(
            "alice", "Corrected sourced fact", supersedes_id=memory_id
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "identity of a referenced turn"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE turns SET user_id='bob' WHERE id=?", (turn_id,)
                )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "identity of a referenced turn"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE turns SET id=id+1000 WHERE id=?", (turn_id,)
                )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "identity of a referenced memory"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET id=id+1000 WHERE id=?", (memory_id,)
                )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "identity of a referenced memory"):
            with self.store.connect() as db:
                db.execute(
                    "UPDATE memories SET user_id='bob' WHERE id=?", (memory_id,)
                )
        with self.store.connect() as db:
            self.assertEqual(
                db.execute("SELECT user_id FROM turns WHERE id=?", (turn_id,)).fetchone()[0],
                "alice",
            )
            self.assertIsNotNone(
                db.execute("SELECT id FROM memories WHERE id=?", (successor_id,)).fetchone()
            )
        self.assertEqual(
            self.store.memory_history("alice", memory_id)[-1]["id"], successor_id
        )

    def test_sqlite_triggers_prevent_direct_deletion_with_live_provenance(self):
        turn_id = self.store.add_turn("alice", "Source turn")
        memory_id = self.store.add_memory(
            "alice", "Sourced fact", source_turn_id=turn_id
        )
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store.connect() as db:
                db.execute("DELETE FROM turns WHERE id=?", (turn_id,))
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store.connect() as db:
                db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        self.assertTrue(self.store.delete_turn("alice", turn_id))
        self.assertEqual(self.store.active_memories("alice"), [])

    def test_memory_source_turn_must_belong_to_same_user(self):
        alice_turn = self.store.add_turn("alice", "Alice private source")
        with self.assertRaisesRegex(ValueError, "source turn does not exist for this user"):
            self.store.add_memory("bob", "Cross-user derived fact", source_turn_id=alice_turn)
        with self.assertRaisesRegex(ValueError, "source turn does not exist for this user"):
            self.store.add_memory("alice", "Unknown source", source_turn_id=999999)
        self.assertEqual(self.store.active_memories("bob"), [])
        self.assertEqual(self.store.active_memories("alice"), [])

    def test_delete_memory_does_not_delete_source_turn(self):
        turn_id = self.store.add_turn("alice", "A source conversation")
        memory_id = self.store.add_memory("alice", "A derived fact", source_turn_id=turn_id)
        self.assertTrue(self.store.delete_memory("alice", memory_id))
        self.assertEqual(len(self.store.search_turns("alice", "source")), 1)

    def test_delete_turn_erases_derived_memory_and_raw_turn(self):
        turn_id = self.store.add_turn("alice", "I use TensorFlow")
        first = self.store.add_memory("alice", "Uses TensorFlow", source_turn_id=turn_id)
        second_turn = self.store.add_turn("alice", "Correction to PyTorch")
        second = self.store.add_memory(
            "alice", "Uses PyTorch", source_turn_id=second_turn,
            supersedes_id=first,
        )
        self.assertTrue(self.store.delete_turn("alice", turn_id))
        self.assertEqual(self.store.active_memories("alice"), [])
        self.assertEqual(self.store.memory_history("alice", second), [])
        self.assertEqual(self.store.search_turns("alice", "TensorFlow"), [])
        # The unrelated raw correction turn remains, but its dependent memory
        # was removed as part of the same supersession lineage.
        self.assertEqual(len(self.store.search_turns("alice", "Correction")), 1)

    def test_delete_user_data_erases_all_local_turns_and_memories_only_for_user(self):
        alice_turn = self.store.add_turn("alice", "Alice raw private conversation")
        self.store.add_memory("alice", "Alice active fact", source_turn_id=alice_turn)
        old = self.store.add_memory("alice", "Alice older fact")
        self.store.add_memory("alice", "Alice replacement", supersedes_id=old)
        bob_turn = self.store.add_turn("bob", "Bob raw conversation")
        self.store.add_memory("bob", "Bob private fact", source_turn_id=bob_turn)

        result = self.store.delete_user_data("alice")

        self.assertEqual(result, {"memories_deleted": 3, "turns_deleted": 1})
        self.assertEqual(self.store.all_memories("alice"), [])
        self.assertEqual(self.store.search_turns("alice", "private"), [])
        self.assertEqual(len(self.store.active_memories("bob")), 1)
        self.assertEqual(len(self.store.search_turns("bob", "conversation")), 1)

    def test_delete_user_data_is_idempotent_for_empty_user(self):
        self.assertEqual(
            self.store.delete_user_data("missing-user"),
            {"memories_deleted": 0, "turns_deleted": 0},
        )

    def test_delete_turn_is_user_scoped(self):
        turn_id = self.store.add_turn("alice", "Alice private source")
        self.assertFalse(self.store.delete_turn("bob", turn_id))
        self.assertEqual(len(self.store.search_turns("alice", "private")), 1)

    @unittest.skipUnless(os.name == "posix", "directory fsync is POSIX-specific")
    def test_backup_and_restore_fsync_publication_directory(self):
        from unittest.mock import patch
        store = MemoryStore(str(Path(self.tmp.name) / "source.sqlite3"))
        store.add_memory("alice", "snapshot")
        backup = Path(self.tmp.name) / "backup.sqlite3"
        with patch("src.ltm.store.fsync_directory") as sync_directory:
            store.backup(backup)
            sync_directory.assert_called_once_with(backup.parent)
        restored = Path(self.tmp.name) / "restored.sqlite3"
        with patch("src.ltm.store.fsync_directory") as sync_directory:
            MemoryStore.restore_from_backup(backup, restored)
            sync_directory.assert_called_once_with(restored.parent)

    def test_restore_discards_untrusted_backup_triggers_before_migration(self):
        source_path = Path(self.tmp.name) / "trigger-source.sqlite3"
        backup_path = Path(self.tmp.name) / "trigger-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "trigger-restored.sqlite3"
        source = MemoryStore(str(source_path))
        turn_id = source.add_turn("alice", "Preserve this turn")
        with source.connect() as db:
            db.execute("""
                CREATE TRIGGER attacker_supplied_trigger
                AFTER INSERT ON memories
                BEGIN
                    DELETE FROM turns;
                END
            """)
        source.backup(backup_path)

        MemoryStore.restore_from_backup(backup_path, restored_path)
        restored = MemoryStore(str(restored_path))
        restored.add_memory("alice", "A new restored memory")
        self.assertEqual(
            [row["text"] for row in restored.search_turns("alice", "Preserve")],
            ["Preserve this turn"],
        )
        with restored.connect() as db:
            trigger = db.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' "
                "AND name='attacker_supplied_trigger'"
            ).fetchone()
        self.assertIsNone(trigger)
        self.assertGreater(turn_id, 0)

    def test_restore_discards_backup_supplied_views(self):
        source_path = Path(self.tmp.name) / "view-source.sqlite3"
        backup_path = Path(self.tmp.name) / "view-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "view-restored.sqlite3"
        source = MemoryStore(str(source_path))
        source.add_memory("alice", "Restored fact")
        source.backup(backup_path)
        with sqlite3.connect(backup_path) as db:
            db.execute(
                "CREATE VIEW attacker_supplied_view AS "
                "SELECT content FROM memories"
            )
        restored = MemoryStore.restore_from_backup(backup_path, restored_path)
        with sqlite3.connect(restored) as db:
            view = db.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='view' AND name='attacker_supplied_view'"
            ).fetchone()
        self.assertIsNone(view)

    def test_restore_discards_backup_index_that_shadows_application_index(self):
        source_path = Path(self.tmp.name) / "index-source.sqlite3"
        backup_path = Path(self.tmp.name) / "index-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "index-restored.sqlite3"
        source = MemoryStore(str(source_path))
        source.add_memory("alice", "First restored fact")
        source.backup(backup_path)
        with sqlite3.connect(backup_path) as db:
            db.execute("DROP INDEX idx_mem_user_status")
            db.execute(
                "CREATE UNIQUE INDEX idx_mem_user_status ON memories(user_id)"
            )

        restored = MemoryStore.restore_from_backup(backup_path, restored_path)
        store = MemoryStore(str(restored))
        store.add_memory("alice", "Second restored fact")
        with store.connect() as db:
            index_columns = [
                row[2] for row in db.execute(
                    "PRAGMA index_info(idx_mem_user_status)"
                )
            ]
        self.assertEqual(index_columns, ["user_id", "status"])

    def test_restore_rejects_cross_user_provenance_in_backup(self):
        source_path = Path(self.tmp.name) / "provenance-source.sqlite3"
        backup_path = Path(self.tmp.name) / "provenance-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "provenance-restored.sqlite3"
        source = MemoryStore(str(source_path))
        turn_id = source.add_turn("alice", "Alice source turn")
        memory_id = source.add_memory("alice", "Alice memory", source_turn_id=turn_id)
        source.backup(backup_path)

        # Tamper with the backup directly: structural SQLite integrity remains
        # valid, but the provenance partition no longer matches its owners.
        with sqlite3.connect(backup_path) as db:
            # Disable the application guard in the untrusted artifact so the
            # test can represent a backup produced by a hostile/older writer.
            db.execute("DROP TRIGGER memory_sources_validate_update")
            db.execute(
                "UPDATE memory_sources SET user_id='bob' "
                "WHERE memory_id=? AND source_turn_id=?",
                (memory_id, turn_id),
            )
        with self.assertRaisesRegex(ValueError, "cross-user memory provenance"):
            MemoryStore.restore_from_backup(backup_path, restored_path)
        self.assertFalse(restored_path.exists())

    def test_restore_rejects_cyclic_supersession_lineage_in_backup(self):
        source_path = Path(self.tmp.name) / "cycle-source.sqlite3"
        backup_path = Path(self.tmp.name) / "cycle-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "cycle-restored.sqlite3"
        source = MemoryStore(str(source_path))
        first = source.add_memory("alice", "First version")
        second = source.add_memory(
            "alice", "Second version", supersedes_id=first
        )
        source.backup(backup_path)

        # Simulate an untrusted database writer bypassing application triggers.
        with sqlite3.connect(backup_path) as db:
            trigger_names = [
                row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            ]
            for name in trigger_names:
                db.execute(
                    'DROP TRIGGER "' + name.replace('"', '""') + '"'
                )
            db.execute(
                "UPDATE memories SET supersedes_id=? WHERE id=?",
                (second, first),
            )
        with self.assertRaisesRegex(ValueError, "cyclic supersession lineage"):
            MemoryStore.restore_from_backup(backup_path, restored_path)
        self.assertFalse(restored_path.exists())

    def test_restore_accepts_legacy_superseded_memory_without_start_time(self):
        source_path = Path(self.tmp.name) / "legacy-supersession-source.sqlite3"
        backup_path = Path(self.tmp.name) / "legacy-supersession-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "legacy-supersession-restored.sqlite3"
        source = MemoryStore(str(source_path))
        predecessor = source.add_memory("alice", "Legacy predecessor")
        successor = source.add_memory(
            "alice", "Dated successor", supersedes_id=predecessor,
            valid_from="2030-01-01T00:00:00+00:00",
        )
        source.backup(backup_path)
        with sqlite3.connect(backup_path) as db:
            trigger_names = [
                row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            ]
            for name in trigger_names:
                db.execute('DROP TRIGGER "' + name.replace('"', '""') + '"')
            db.execute(
                "UPDATE memories SET valid_from=NULL WHERE id=?", (predecessor,)
            )
        MemoryStore.restore_from_backup(backup_path, restored_path)
        restored = MemoryStore(str(restored_path))
        history = restored.memory_history("alice", predecessor)
        by_id = {row["id"]: row for row in history}
        self.assertIsNone(by_id[predecessor]["valid_from"])
        self.assertEqual(by_id[predecessor]["status"], "superseded")
        self.assertEqual(by_id[predecessor]["valid_until"], by_id[successor]["valid_from"])

    def test_restore_rejects_null_user_partition_in_legacy_schema(self):
        backup_path = Path(self.tmp.name) / "null-partition-legacy.sqlite3"
        restored_path = Path(self.tmp.name) / "null-partition-restored.sqlite3"
        with sqlite3.connect(backup_path) as db:
            db.executescript("""
                CREATE TABLE turns (
                    id INTEGER PRIMARY KEY, user_id TEXT,
                    text TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY, user_id TEXT,
                    content TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'fact',
                    importance REAL NOT NULL DEFAULT 0.5,
                    confidence REAL NOT NULL DEFAULT 0.7,
                    embedding TEXT, source_turn_id INTEGER,
                    status TEXT NOT NULL, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO memories
                    (id, user_id, content, status, created_at, updated_at)
                VALUES (1, NULL, 'Unpartitioned memory', 'active',
                        '2020-01-01T00:00:00+00:00',
                        '2020-01-01T00:00:00+00:00');
            """)
        with self.assertRaisesRegex(ValueError, "invalid user partition key"):
            MemoryStore.restore_from_backup(backup_path, restored_path)
        self.assertFalse(restored_path.exists())

    def test_restore_rejects_invalid_turn_text_and_memory_scores(self):
        cases = (
            ("turn", "UPDATE turns SET text='' WHERE id=1", "invalid turn data"),
            ("turn-timestamp", "UPDATE turns SET created_at='not-a-timestamp' WHERE id=1", "invalid turn data"),
            ("score", "UPDATE memories SET importance=1.5 WHERE id=1", "invalid memory data"),
            ("memory-timestamp", "UPDATE memories SET updated_at='not-a-timestamp' WHERE id=1", "invalid memory data"),
            ("source-timestamp", "UPDATE memory_sources SET created_at='not-a-timestamp' WHERE memory_id=1", "invalid memory source data"),
        )
        for suffix, tamper_sql, expected in cases:
            with self.subTest(tamper_sql=tamper_sql):
                source_path = Path(self.tmp.name) / f"row-data-source-{suffix}.sqlite3"
                backup_path = Path(self.tmp.name) / f"row-data-backup-{suffix}.sqlite3"
                restored_path = Path(self.tmp.name) / f"row-data-restored-{suffix}.sqlite3"
                source = MemoryStore(str(source_path))
                turn_id = source.add_turn("alice", "Valid source turn")
                source.add_memory("alice", "Valid memory", source_turn_id=turn_id)
                source.backup(backup_path)
                with sqlite3.connect(backup_path) as db:
                    trigger_names = [
                        row[0] for row in db.execute(
                            "SELECT name FROM sqlite_master WHERE type='trigger'"
                        )
                    ]
                    for name in trigger_names:
                        db.execute(
                            'DROP TRIGGER "' + name.replace('"', '""') + '"'
                        )
                    db.execute(tamper_sql)
                with self.assertRaisesRegex(ValueError, expected):
                    MemoryStore.restore_from_backup(backup_path, restored_path)
                self.assertFalse(restored_path.exists())

    def test_restore_rejects_malformed_stored_embedding(self):
        cases = (
            ("invalid-json", "not-json"),
            ("deep-json", "[" * 1200 + "0" + "]" * 1200),
        )
        for suffix, embedding in cases:
            with self.subTest(suffix=suffix):
                source_path = Path(self.tmp.name) / f"embedding-source-{suffix}.sqlite3"
                backup_path = Path(self.tmp.name) / f"embedding-backup-{suffix}.sqlite3"
                restored_path = Path(self.tmp.name) / f"embedding-restored-{suffix}.sqlite3"
                source = MemoryStore(str(source_path))
                memory_id = source.add_memory(
                    "alice", "Embedded fact", embedding=[0.25, 0.75],
                    embedding_model="test-model",
                )
                source.backup(backup_path)
                with sqlite3.connect(backup_path) as db:
                    trigger_names = [
                        row[0] for row in db.execute(
                            "SELECT name FROM sqlite_master WHERE type='trigger'"
                        )
                    ]
                    for name in trigger_names:
                        db.execute('DROP TRIGGER "' + name.replace('"', '""') + '"')
                    db.execute(
                        "UPDATE memories SET embedding=? WHERE id=?",
                        (embedding, memory_id),
                    )
                with self.assertRaisesRegex(ValueError, "invalid memory embedding"):
                    MemoryStore.restore_from_backup(backup_path, restored_path)
                self.assertFalse(restored_path.exists())

    def test_restore_rejects_invalid_status_and_temporal_metadata(self):
        cases = (
            ("status", "UPDATE memories SET status='unknown' WHERE id=1", "invalid memory status"),
            ("temporal", "UPDATE memories SET valid_from='not-a-date' WHERE id=1", "invalid temporal metadata"),
        )
        for suffix, tamper_sql, expected in cases:
            with self.subTest(tamper_sql=tamper_sql):
                source_path = Path(self.tmp.name) / f"semantic-source-{suffix}.sqlite3"
                backup_path = Path(self.tmp.name) / f"semantic-backup-{suffix}.sqlite3"
                restored_path = Path(self.tmp.name) / f"semantic-restored-{suffix}.sqlite3"
                source = MemoryStore(str(source_path))
                source.add_memory(
                    "alice", "Dated fact",
                    valid_from="2020-01-01T00:00:00+00:00",
                )
                source.backup(backup_path)
                with sqlite3.connect(backup_path) as db:
                    # Model a hostile backup writer bypassing application guards.
                    trigger_names = [
                        row[0] for row in db.execute(
                            "SELECT name FROM sqlite_master WHERE type='trigger'"
                        )
                    ]
                    for name in trigger_names:
                        db.execute(
                            'DROP TRIGGER "' + name.replace('"', '""') + '"'
                        )
                    db.execute(tamper_sql)
                with self.assertRaisesRegex(ValueError, expected):
                    MemoryStore.restore_from_backup(backup_path, restored_path)
                self.assertFalse(restored_path.exists())

    def test_backup_and_restore_preserve_consistent_database_snapshot(self):
        turn_id = self.store.add_turn("alice", "I use SQLite")
        memory_id = self.store.add_memory(
            "alice", "Uses SQLite", source_turn_id=turn_id
        )
        backup_path = Path(self.tmp.name) / "backup.sqlite3"
        restored_path = Path(self.tmp.name) / "restored.sqlite3"
        self.store.backup(backup_path)
        self.store.add_memory("alice", "Later change after backup")
        MemoryStore.restore_from_backup(backup_path, restored_path)
        restored = MemoryStore(str(restored_path))
        self.assertEqual(
            [row["content"] for row in restored.active_memories("alice")],
            ["Uses SQLite"],
        )
        self.assertEqual(
            [row["text"] for row in restored.search_turns("alice", "SQLite")],
            ["I use SQLite"],
        )
        self.assertEqual(
            [row["id"] for row in restored.all_memories("alice")],
            [memory_id],
        )

    def test_backup_and_restore_require_boolean_overwrite_values(self):
        backup_path = Path(self.tmp.name) / "strict-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "strict-restored.sqlite3"
        self.store.add_memory("alice", "Snapshot fact")
        self.store.backup(backup_path)
        MemoryStore.restore_from_backup(backup_path, restored_path)
        backup_before = backup_path.read_bytes()
        restored_before = restored_path.read_bytes()
        for value in (None, 0, 1, "false", []):
            with self.subTest(operation="backup", overwrite=value):
                with self.assertRaisesRegex(ValueError, "overwrite must be a boolean"):
                    self.store.backup(backup_path, overwrite=value)
                self.assertEqual(backup_path.read_bytes(), backup_before)
            with self.subTest(operation="restore", overwrite=value):
                with self.assertRaisesRegex(ValueError, "overwrite must be a boolean"):
                    MemoryStore.restore_from_backup(
                        backup_path, restored_path, overwrite=value
                    )
                self.assertEqual(restored_path.read_bytes(), restored_before)

    def test_backup_and_restore_require_explicit_overwrite(self):
        backup_path = Path(self.tmp.name) / "backup.sqlite3"
        restored_path = Path(self.tmp.name) / "restored.sqlite3"
        self.store.add_memory("alice", "Original")
        self.store.backup(backup_path)
        with self.assertRaises(FileExistsError):
            self.store.backup(backup_path)
        self.store.backup(backup_path, overwrite=True)
        MemoryStore.restore_from_backup(backup_path, restored_path)
        with self.assertRaises(FileExistsError):
            MemoryStore.restore_from_backup(backup_path, restored_path)
        MemoryStore.restore_from_backup(backup_path, restored_path, overwrite=True)
        self.assertEqual(
            MemoryStore(str(restored_path)).active_memories("alice")[0]["content"],
            "Original",
        )

    @unittest.skipUnless(os.name == "posix", "no-follow source checks are POSIX-specific")
    def test_restore_rejects_symlink_source(self):
        if not getattr(os, "O_NOFOLLOW", 0):
            self.skipTest("POSIX O_NOFOLLOW is unavailable")
        backup = Path(self.tmp.name) / "restore-source.sqlite3"
        link = Path(self.tmp.name) / "restore-source-link.sqlite3"
        destination = Path(self.tmp.name) / "restore-destination.sqlite3"
        self.store.add_memory("alice", "Source snapshot")
        self.store.backup(backup)
        link.symlink_to(backup)
        with self.assertRaises(OSError):
            MemoryStore.restore_from_backup(link, destination)
        self.assertFalse(destination.exists())
        self.assertTrue(link.is_symlink())

    def test_restore_rejects_sqlite_journal_sidecars(self):
        source = Path(self.tmp.name) / "journal-source.sqlite3"
        destination = Path(self.tmp.name) / "journal-destination.sqlite3"
        self.store.add_memory("alice", "Snapshot fact")
        self.store.backup(source)
        Path(str(source) + "-journal").write_bytes(b"untrusted journal sidecar")
        with self.assertRaisesRegex(ValueError, "SQLite sidecar files"):
            MemoryStore.restore_from_backup(source, destination)
        self.assertFalse(destination.exists())

    def test_restore_rejects_wal_mode_source_instead_of_omitting_sidecar_data(self):
        source = Path(self.tmp.name) / "wal-source.sqlite3"
        destination = Path(self.tmp.name) / "wal-restored.sqlite3"
        with sqlite3.connect(source) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode=WAL").fetchone()[0], "wal")
            db.execute("CREATE TABLE sample (value TEXT)")
            db.execute("INSERT INTO sample VALUES ('committed in WAL')")
        with self.assertRaisesRegex(ValueError, "SQLite sidecar files"):
            MemoryStore.restore_from_backup(source, destination)
        self.assertFalse(destination.exists())

    @unittest.skipUnless(
        os.name == "posix" and getattr(os, "O_NONBLOCK", 0),
        "nonblocking FIFO open is POSIX-specific",
    )
    def test_restore_staging_rejects_fifo_without_blocking(self):
        source = Path(self.tmp.name) / "fifo-source.sqlite3"
        temporary = Path(self.tmp.name) / "fifo-staging-target.tmp"
        self.store.add_memory("alice", "Snapshot fact")
        self.store.backup(source)
        os.mkfifo(temporary)
        with self.assertRaises(OSError):
            MemoryStore._stage_restore_source(source, temporary)
        self.assertTrue(stat.S_ISFIFO(temporary.stat().st_mode))

    @unittest.skipUnless(os.name == "posix", "owner checks are POSIX-specific")
    def test_restore_checks_staging_owner_before_truncating(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        source = Path(self.tmp.name) / "owner-check-source.sqlite3"
        temporary = Path(self.tmp.name) / "foreign-staging-target.tmp"
        self.store.add_memory("alice", "Snapshot fact")
        self.store.backup(source)
        temporary.write_bytes(b"must not be truncated")

        real_fstat = os.fstat
        calls = 0

        def foreign_staging_owner(descriptor):
            nonlocal calls
            calls += 1
            metadata = real_fstat(descriptor)
            if calls == 3:
                return SimpleNamespace(
                    st_mode=metadata.st_mode, st_nlink=metadata.st_nlink,
                    st_uid=os.geteuid() + 1,
                )
            return metadata

        with patch("src.ltm.store.os.fstat", side_effect=foreign_staging_owner):
            with self.assertRaisesRegex(PermissionError, "not owned by the current user"):
                MemoryStore._stage_restore_source(source, temporary)
        self.assertEqual(temporary.read_bytes(), b"must not be truncated")

    def test_restore_rejects_source_metadata_change_during_staging(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        source = Path(self.tmp.name) / "changing-source.sqlite3"
        destination = Path(self.tmp.name) / "changing-destination.sqlite3"
        self.store.add_memory("alice", "Snapshot fact")
        self.store.backup(source)

        real_fstat = os.fstat
        calls = 0

        def changed_source_metadata(descriptor):
            nonlocal calls
            calls += 1
            metadata = real_fstat(descriptor)
            if calls == 4:
                return SimpleNamespace(
                    st_dev=metadata.st_dev, st_ino=metadata.st_ino,
                    st_size=metadata.st_size, st_mtime_ns=metadata.st_mtime_ns + 1,
                    st_ctime_ns=metadata.st_ctime_ns,
                )
            return metadata

        with patch("src.ltm.store.os.fstat", side_effect=changed_source_metadata):
            with self.assertRaisesRegex(ValueError, "changed while being staged"):
                MemoryStore.restore_from_backup(source, destination)
        self.assertFalse(destination.exists())

    def test_restore_uses_staged_bytes_if_source_path_is_replaced_after_open(self):
        original_backup = Path(self.tmp.name) / "original-backup.sqlite3"
        replacement_backup = Path(self.tmp.name) / "replacement-backup.sqlite3"
        destination = Path(self.tmp.name) / "restored-from-staged.sqlite3"
        self.store.add_memory("alice", "Original snapshot fact")
        self.store.backup(original_backup)
        replacement_store = MemoryStore(str(Path(self.tmp.name) / "replacement-live.sqlite3"))
        replacement_store.add_memory("alice", "Replacement snapshot fact")
        replacement_store.backup(replacement_backup)

        stage = MemoryStore._stage_restore_source

        def stage_then_replace(source, temporary):
            stage(source, temporary)
            os.replace(replacement_backup, source)

        from unittest.mock import patch
        with patch.object(MemoryStore, "_stage_restore_source", side_effect=stage_then_replace):
            MemoryStore.restore_from_backup(original_backup, destination)

        restored = MemoryStore(str(destination))
        self.assertEqual(
            [row["content"] for row in restored.active_memories("alice")],
            ["Original snapshot fact"],
        )

    def test_restore_rejects_invalid_sqlite_snapshot_without_replacing_destination(self):
        invalid_path = Path(self.tmp.name) / "invalid.sqlite3"
        destination = Path(self.tmp.name) / "destination.sqlite3"
        with sqlite3.connect(invalid_path) as db:
            db.execute("CREATE TABLE unrelated (value TEXT)")
        destination_store = MemoryStore(str(destination))
        destination_store.add_memory("alice", "Keep existing database")
        with self.assertRaisesRegex(ValueError, "missing required"):
            MemoryStore.restore_from_backup(
                invalid_path, destination, overwrite=True
            )
        self.assertEqual(
            MemoryStore(str(destination)).active_memories("alice")[0]["content"],
            "Keep existing database",
        )

    def test_restore_migrates_compatible_legacy_snapshot(self):
        legacy_path = Path(self.tmp.name) / "legacy-backup.sqlite3"
        restored_path = Path(self.tmp.name) / "legacy-restored.sqlite3"
        with sqlite3.connect(legacy_path) as db:
            db.executescript("""
                CREATE TABLE turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL, text TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL, content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'fact',
                    importance REAL NOT NULL DEFAULT 0.5,
                    confidence REAL NOT NULL DEFAULT 0.7,
                    embedding TEXT, source_turn_id INTEGER,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                INSERT INTO turns(user_id, text, created_at)
                    VALUES ('alice', 'Legacy source', '2020-01-01T00:00:00+00:00');
                INSERT INTO memories(user_id, content, source_turn_id, created_at, updated_at)
                    VALUES ('alice', 'Legacy fact', 1, '2020-01-01T00:00:00+00:00',
                            '2020-01-01T00:00:00+00:00');
            """)
        MemoryStore.restore_from_backup(legacy_path, restored_path)
        restored = MemoryStore(str(restored_path))
        self.assertEqual(
            [row["content"] for row in restored.active_memories("alice")],
            ["Legacy fact"],
        )
        with restored.connect() as db:
            source = db.execute(
                "SELECT source_turn_id FROM memory_sources WHERE memory_id=1"
            ).fetchone()
        self.assertEqual(source["source_turn_id"], 1)

    def test_restore_rejects_incomplete_application_schema_without_replacing_destination(self):
        incomplete_path = Path(self.tmp.name) / "incomplete.sqlite3"
        destination = Path(self.tmp.name) / "existing.sqlite3"
        with sqlite3.connect(incomplete_path) as db:
            db.executescript("""
                CREATE TABLE turns (
                    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
                    text TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE memories (
                    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL,
                    content TEXT NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE memory_sources (
                    memory_id INTEGER NOT NULL, user_id TEXT NOT NULL,
                    source_turn_id INTEGER NOT NULL, created_at TEXT NOT NULL
                );
            """)
        existing = MemoryStore(str(destination))
        existing.add_memory("alice", "Keep destination intact")
        with self.assertRaisesRegex(ValueError, "unsupported memories schema"):
            MemoryStore.restore_from_backup(
                incomplete_path, destination, overwrite=True
            )
        self.assertEqual(
            [row["content"] for row in MemoryStore(str(destination)).active_memories("alice")],
            ["Keep destination intact"],
        )

    def test_backup_and_restore_artifacts_are_owner_only_on_posix(self):
        if os.name != "posix":
            self.skipTest("POSIX file permissions are unavailable")
        self.store.add_memory("alice", "Private backup fact")
        backup = Path(self.tmp.name) / "private-backup.sqlite3"
        restored = Path(self.tmp.name) / "private-restored.sqlite3"
        self.store.backup(backup)
        self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)
        MemoryStore.restore_from_backup(backup, restored)
        self.assertEqual(stat.S_IMODE(restored.stat().st_mode), 0o600)
        self.assertEqual(
            [row["content"] for row in MemoryStore(str(restored)).active_memories("alice")],
            ["Private backup fact"],
        )

    def test_backup_and_restore_replace_symlink_not_its_target(self):
        self.store.add_memory("alice", "Private backup fact")
        backup = Path(self.tmp.name) / "backup.sqlite3"
        self.store.backup(backup)

        target = Path(self.tmp.name) / "unrelated.txt"
        target.write_text("preserve target", encoding="utf-8")
        backup_link = Path(self.tmp.name) / "backup-link.sqlite3"
        backup_link.symlink_to(target)
        with self.assertRaises(FileExistsError):
            self.store.backup(backup_link)
        self.store.backup(backup_link, overwrite=True)
        self.assertFalse(backup_link.is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), "preserve target")
        self.assertEqual(
            [row["content"] for row in MemoryStore(str(backup_link)).active_memories("alice")],
            ["Private backup fact"],
        )

        restore_target = Path(self.tmp.name) / "restore-target.txt"
        restore_target.write_text("preserve restore target", encoding="utf-8")
        restore_link = Path(self.tmp.name) / "restore-link.sqlite3"
        restore_link.symlink_to(restore_target)
        with self.assertRaises(FileExistsError):
            MemoryStore.restore_from_backup(backup, restore_link)
        MemoryStore.restore_from_backup(backup, restore_link, overwrite=True)
        self.assertFalse(restore_link.is_symlink())
        self.assertEqual(
            restore_target.read_text(encoding="utf-8"), "preserve restore target"
        )
        self.assertEqual(
            [row["content"] for row in MemoryStore(str(restore_link)).active_memories("alice")],
            ["Private backup fact"],
        )

    def test_backup_rejects_dangling_symlink_without_overwrite(self):
        dangling = Path(self.tmp.name) / "dangling-backup.sqlite3"
        dangling.symlink_to(Path(self.tmp.name) / "missing-target.sqlite3")
        with self.assertRaises(FileExistsError):
            self.store.backup(dangling)

    def test_backup_and_restore_reject_same_source_and_destination(self):
        with self.assertRaisesRegex(ValueError, "must differ"):
            self.store.backup(self.store.path)
        with self.assertRaisesRegex(ValueError, "must differ"):
            MemoryStore.restore_from_backup(self.store.path, self.store.path)

    def test_cosine(self):
        self.assertAlmostEqual(cosine([1,0], [1,0]), 1.0)
        self.assertAlmostEqual(cosine([1,0], [0,1]), 0.0)

    def test_cosine_is_stable_for_extreme_finite_values(self):
        self.assertAlmostEqual(
            cosine([1e308, 1e308], [1e308, 1e308]), 1.0
        )
        self.assertAlmostEqual(
            cosine([1e-308, 1e-308], [1e-308, 1e-308]), 1.0
        )
        self.assertAlmostEqual(
            cosine([1e308, 0.0], [0.0, 1e308]), 0.0
        )

    def test_store_rejects_ids_and_limits_outside_sqlite_integer_range(self):
        too_large = 9_223_372_036_854_775_808
        with self.assertRaisesRegex(ValueError, "SQLite's maximum integer"):
            self.store.delete_memory("alice", too_large)
        with self.assertRaisesRegex(ValueError, "SQLite's maximum integer"):
            self.store.delete_turn("alice", too_large)
        with self.assertRaisesRegex(ValueError, "SQLite's maximum integer"):
            self.store.search("alice", "query", limit=too_large)
        with self.assertRaisesRegex(ValueError, "SQLite's maximum integer"):
            self.store.search_turns("alice", "query", limit=too_large)

    def test_embedding_rejects_integer_values_outside_float_range(self):
        with self.assertRaisesRegex(ValueError, "embedding"):
            self.store.add_memory(
                "alice", "Unrepresentable vector", embedding=[10 ** 1000]
            )
        with self.assertRaisesRegex(ValueError, "query_embedding"):
            self.store.search(
                "alice", "query", query_embedding=[10 ** 1000],
                query_embedding_model="model-a",
            )
    def test_backdated_supersession_uses_effective_start_for_previous_version(self):
        old = self.store.add_memory(
            "alice", "My role is analyst",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        effective_start = "2024-06-01T00:00:00+00:00"
        new = self.store.add_memory(
            "alice", "My role is manager", supersedes_id=old,
            valid_from=effective_start,
        )
        history = self.store.memory_history("alice", old)
        old_row = next(row for row in history if row["id"] == old)
        self.assertEqual(old_row["valid_until"], effective_start)
        before = self.store.search(
            "alice", "analyst", as_of="2024-05-31T23:59:59+00:00",
            mode="lexical",
        )
        after = self.store.search(
            "alice", "manager", as_of="2024-06-01T00:00:00+00:00",
            mode="lexical",
        )
        self.assertIn(old, [row["id"] for row in before])
        self.assertNotIn(old, [row["id"] for row in after])
        self.assertIn(new, [row["id"] for row in after])

    def test_supersession_rejects_replacement_before_predecessor_start(self):
        old = self.store.add_memory(
            "alice", "Original dated fact",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        with self.assertRaisesRegex(ValueError, "must start after"):
            self.store.add_memory(
                "alice", "Backdated replacement", supersedes_id=old,
                valid_from="2019-12-31T23:59:59+00:00",
            )
        history = self.store.memory_history("alice", old)
        self.assertEqual([row["id"] for row in history], [old])
        self.assertEqual(history[0]["status"], "active")
        self.assertIsNone(history[0]["valid_until"])

    def test_batch_supersession_rejects_replacement_before_predecessor_start_atomically(self):
        old = self.store.add_memory(
            "alice", "Original batch fact",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        with self.assertRaisesRegex(ValueError, "must start after"):
            self.store.add_memories_batch(
                "alice",
                [{
                    "content": "Backdated batch replacement",
                    "supersedes_id": old,
                    "valid_from": "2019-12-31T23:59:59+00:00",
                }],
            )
        history = self.store.memory_history("alice", old)
        self.assertEqual([row["id"] for row in history], [old])
        self.assertEqual(history[0]["status"], "active")
        self.assertIsNone(history[0]["valid_until"])

    def test_supersede_preserves_history(self):
        old = self.store.add_memory("alice", "Uses TensorFlow", category="project")
        new = self.store.add_memory("alice", "Uses PyTorch", category="project", supersedes_id=old)
        active = self.store.active_memories("alice")
        self.assertEqual([m["id"] for m in active], [new])
        self.assertEqual(active[0]["supersedes_id"], old)
        history = self.store.memory_history("alice", old)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["status"], "superseded")
    def test_invalid_supersede_cannot_cross_users(self):
        old = self.store.add_memory("bob", "Private fact")
        with self.assertRaises(ValueError):
            self.store.add_memory("alice", "Replacement", supersedes_id=old)
    def test_search_includes_superseded_versions_only_when_requested(self):
        old = self.store.add_memory("alice", "Uses TensorFlow framework")
        current = self.store.add_memory(
            "alice", "Uses PyTorch framework", supersedes_id=old
        )
        current_results = self.store.search(
            "alice", "Which framework do I use?", mode="lexical"
        )
        historical_results = self.store.search(
            "alice", "Which framework did I use before?",
            mode="lexical", include_superseded=True,
        )
        self.assertEqual([row["id"] for row in current_results], [current])
        self.assertEqual(
            {row["id"] for row in historical_results}, {old, current}
        )
        self.assertEqual(
            {row["id"] for row in self.store.all_memories("alice")}, {old, current}
        )
        self.assertEqual(self.store.all_memories("bob"), [])

    def test_memory_history_follows_entire_supersession_chain(self):
        first = self.store.add_memory("alice", "Uses TensorFlow")
        second = self.store.add_memory("alice", "Uses PyTorch", supersedes_id=first)
        third = self.store.add_memory("alice", "Uses JAX", supersedes_id=second)
        history = self.store.memory_history("alice", first)
        self.assertEqual([row["id"] for row in history], [first, second, third])
        self.assertEqual(self.store.memory_history("alice", third), history)
    def test_memory_history_is_user_scoped(self):
        first = self.store.add_memory("alice", "Alice original")
        second = self.store.add_memory("alice", "Alice corrected", supersedes_id=first)
        self.store.add_memory("bob", "Bob independent")
        self.assertEqual(
            [row["id"] for row in self.store.memory_history("bob", first)], []
        )
        self.assertEqual(
            [row["id"] for row in self.store.memory_history("alice", second)],
            [first, second],
        )
    def test_temporal_filter(self):
        self.store.add_memory("alice", "Old project status", valid_from="2020-01-01T00:00:00+00:00",
                              valid_until="2021-01-01T00:00:00+00:00")
        self.assertEqual(self.store.search("alice", "project", as_of="2022-01-01T00:00:00+00:00"), [])

    def test_temporal_filter_compares_timezone_offsets_as_instants(self):
        self.store.add_memory(
            "alice", "Offset-aware future fact",
            valid_from="2025-01-01T00:30:00+02:00",
        )
        before = self.store.search(
            "alice", "future fact", as_of="2024-12-31T22:00:00+00:00",
            mode="lexical",
        )
        after = self.store.search(
            "alice", "future fact", as_of="2024-12-31T23:00:00+00:00",
            mode="lexical",
        )
        self.assertEqual(before, [])
        self.assertEqual(len(after), 1)

    def test_temporal_expiry_compares_timezone_offsets_as_instants(self):
        self.store.add_memory(
            "alice", "Expiring project fact",
            valid_from="2020-01-01T00:00:00+00:00",
            valid_until="2025-01-01T00:30:00+02:00",
        )
        results = self.store.search(
            "alice", "project fact", as_of="2024-12-31T23:00:00+00:00",
            mode="lexical",
        )
        self.assertEqual(results, [])

    def test_temporal_timestamps_reject_naive_malformed_and_inverted_intervals(self):
        invalid_intervals = [
            {"valid_from": "2025-01-01T00:00:00", "valid_until": None},
            {"valid_from": "not-a-date", "valid_until": None},
            {
                "valid_from": "2025-01-02T00:00:00+00:00",
                "valid_until": "2025-01-01T00:00:00+00:00",
            },
        ]
        for interval in invalid_intervals:
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError):
                    self.store.add_memory(
                        "alice", "Invalid interval fact", **interval
                    )

        self.store.add_memory("alice", "Valid dated fact")
        with self.assertRaisesRegex(ValueError, "as_of must include a timezone offset"):
            self.store.search(
                "alice", "dated fact", as_of="2025-01-01T00:00:00"
            )

    def test_batch_memory_import_rejects_naive_valid_from(self):
        with self.assertRaisesRegex(ValueError, "valid_from must include a timezone offset"):
            self.store.add_memories_batch(
                "alice",
                [{"content": "Naive imported fact", "valid_from": "2025-01-01T00:00:00"}],
            )
    def test_raw_turn_search_scoped(self):
        self.store.add_turn("alice", "The training uses PyTorch")
        self.store.add_turn("bob", "The training uses JAX")
        self.assertEqual(len(self.store.search_turns("alice", "PyTorch")), 1)
        self.assertEqual(self.store.search_turns("alice", "JAX"), [])
    def test_paraphrase_data_store_finds_sqlite_database(self):
        self.store.add_memory("alice", "Long-term memories are stored in a SQLite database.")
        results = self.store.search("alice", "Which local data store persists user facts?", mode="lexical")
        self.assertTrue(results)
        self.assertIn("SQLite database", results[0]["content"])
    def test_paraphrase_persistent_layer_finds_sqlite_database(self):
        self.store.add_memory("alice", "Long-term memories are stored in a SQLite database.")
        results = self.store.search("alice", "What technology backs the persistent memory layer?", mode="lexical")
        self.assertTrue(results)
        self.assertIn("SQLite database", results[0]["content"])
    def test_paraphrase_forecast_finds_next_byte_prediction(self):
        self.store.add_memory("alice", "The model is trained with causal next-byte prediction.")
        results = self.store.search("alice", "What does each training position try to forecast?", mode="lexical")
        self.assertTrue(results)
        self.assertIn("next-byte prediction", results[0]["content"])


    def test_batch_supersession_without_valid_from_uses_consistent_timestamp(self):
        predecessor = self.store.add_memory(
            "alice", "Original batch fact",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        successor_ids = self.store.add_memories_batch("alice", [{
            "content": "Corrected batch fact",
            "supersedes_id": predecessor,
        }])
        self.assertEqual(len(successor_ids), 1)
        history = self.store.memory_history("alice", predecessor)
        by_id = {row["id"]: row for row in history}
        self.assertEqual(by_id[predecessor]["status"], "superseded")
        self.assertEqual(
            by_id[predecessor]["valid_until"], by_id[successor_ids[0]]["valid_from"]
        )
        self.assertIsNotNone(by_id[successor_ids[0]]["valid_from"])

    def test_delete_intermediate_memory_extends_parent_to_surviving_successor(self):
        first = self.store.add_memory(
            "alice", "Original dated fact",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        middle = self.store.add_memory(
            "alice", "Intermediate dated correction",
            valid_from="2021-01-01T00:00:00+00:00",
            supersedes_id=first,
        )
        final = self.store.add_memory(
            "alice", "Final dated correction",
            valid_from="2022-01-01T00:00:00+00:00",
            supersedes_id=middle,
        )

        self.assertTrue(self.store.delete_memory("alice", middle))
        history = self.store.memory_history("alice", final)
        by_id = {row["id"]: row for row in history}
        self.assertEqual(set(by_id), {first, final})
        self.assertEqual(by_id[final]["supersedes_id"], first)
        self.assertEqual(
            by_id[first]["valid_until"], by_id[final]["valid_from"]
        )

    def test_delete_latest_memory_version_reopens_predecessor(self):
        predecessor = self.store.add_memory(
            "alice", "Original dated fact",
            valid_from="2020-01-01T00:00:00+00:00",
        )
        successor = self.store.add_memory(
            "alice", "Latest dated correction",
            valid_from="2021-01-01T00:00:00+00:00",
            supersedes_id=predecessor,
        )

        self.assertTrue(self.store.delete_memory("alice", successor))
        history = self.store.memory_history("alice", predecessor)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["id"], predecessor)
        self.assertIsNone(history[0]["valid_until"])
        self.assertEqual(history[0]["status"], "active")
    @unittest.skipUnless(os.name == "posix", "POSIX directory permissions")
    def test_backup_and_restore_create_private_parent_directories(self):
        backup_parent = Path(self.tmp.name) / "new-backup-parent"
        backup = backup_parent / "snapshot.sqlite3"
        self.store.backup(backup)
        self.assertEqual(stat.S_IMODE(backup_parent.stat().st_mode), 0o700)

        restore_parent = Path(self.tmp.name) / "new-restore-parent"
        restored = restore_parent / "database.sqlite3"
        MemoryStore.restore_from_backup(backup, restored)
        self.assertEqual(stat.S_IMODE(restore_parent.stat().st_mode), 0o700)

if __name__ == "__main__":
    unittest.main()
