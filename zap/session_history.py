"""Private, session-lifetime storage for old handle metadata and idempotent replies."""

import json
import sqlite3

from .ledger import Block


class SessionHistory:
    def __init__(self):
        self.db = None
        self.saved_rows = {}

    def _open(self):
        if self.db is None:
            # SQLite's empty filename creates a private temporary database that
            # disappears when the connection closes. Session.lock serializes access.
            db = sqlite3.connect("", check_same_thread=False)
            try:
                db.executescript("""
                    PRAGMA cache_size=-512;
                    CREATE TABLE blocks (id TEXT PRIMARY KEY, metadata TEXT);
                    CREATE TABLE operations (id TEXT PRIMARY KEY, receipt TEXT);
                """)
            except BaseException:
                db.close()
                raise
            self.db = db
        return self.db

    def store_blocks(self, blocks):
        db = self._open()
        with db:
            db.executemany(
                "INSERT INTO blocks VALUES (?, ?)",
                (
                    (b.id, json.dumps([b.kind, b.name, b.group, b.protected]))
                    for b in blocks
                ),
            )

    def block(self, key):
        if self.db is not None and isinstance(key, str) and key.isascii():
            row = self.db.execute(
                "SELECT metadata FROM blocks WHERE id=?", (key,)
            ).fetchone()
            if row is not None:
                kind, name, group, protected = json.loads(row[0])
                return Block(key, kind, (), name, group, protected)
        return None

    def store_operations(self, operations):
        db = self._open()
        with db:
            db.executemany(
                "INSERT INTO operations VALUES (?, ?)",
                (
                    (json.dumps(key), json.dumps(receipt))
                    for key, receipt in operations.items()
                ),
            )

    def operation(self, key):
        if self.db is not None:
            row = self.db.execute(
                "SELECT receipt FROM operations WHERE id=?", (json.dumps(key),)
            ).fetchone()
            if row is not None:
                return json.loads(row[0])
        return None

    def checkpoint_to(self, target):
        # These temporary tables are append-only. A high-water mark avoids
        # copying years of retired handles every time another tool finishes.
        marks = self.saved_rows.copy()
        if self.db is not None:
            for table in ("blocks", "operations"):
                last = marks.get(table, 0)
                high = (
                    self.db.execute(f"SELECT max(rowid) FROM {table}").fetchone()[0]
                    or 0
                )
                if high > last:
                    rows = self.db.execute(
                        f"SELECT * FROM {table} WHERE rowid > ?", (last,)
                    )
                    target.executemany(f"INSERT INTO {table} VALUES (?,?)", rows)
                    marks[table] = high
        return marks

    def restore_from(self, source):
        for table in ("blocks", "operations"):
            if source.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                temp = self._open()
                with temp:
                    temp.executemany(
                        f"INSERT INTO {table} VALUES (?,?)",
                        source.execute(f"SELECT * FROM {table}"),
                    )
                self.saved_rows[table] = temp.execute(
                    f"SELECT max(rowid) FROM {table}"
                ).fetchone()[0]

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
