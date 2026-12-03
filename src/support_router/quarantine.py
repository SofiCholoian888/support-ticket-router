"""Local durable quarantine and operator recovery CLI."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

DB_ENV = "SUPPORT_ROUTER_QUARANTINE_DB"


class Quarantine:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o600)
        os.close(fd)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY, request_id TEXT UNIQUE, text TEXT NOT NULL, reason TEXT NOT NULL,
                score REAL NOT NULL, model_id TEXT NOT NULL, created_at TEXT NOT NULL, released_at TEXT
            )""")

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def find_request(self, request_id):
        if request_id is None:
            return None
        with self.connect() as db:
            return db.execute("SELECT * FROM messages WHERE request_id = ?", (request_id,)).fetchone()

    def hold(self, *, text, request_id, decision, model_id):
        entry_id = uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as db:
            db.execute("""INSERT INTO messages (id, request_id, text, reason, score, model_id, created_at)
                          VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(request_id) DO NOTHING""",
                       (entry_id, request_id, text, decision.reason, decision.score, model_id, now))
            return db.execute("SELECT * FROM messages WHERE id = ? OR request_id = ?",
                              (entry_id, request_id)).fetchone()

    def release(self, entry_id):
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as db:
            db.execute("UPDATE messages SET released_at = COALESCE(released_at, ?) WHERE id = ?", (now, entry_id))
            return db.execute("SELECT * FROM messages WHERE id = ?", (entry_id,)).fetchone()

    def list(self, *, released=False):
        with self.connect() as db:
            return db.execute("""SELECT id, request_id, reason, score, model_id, created_at, released_at
                                 FROM messages WHERE (released_at IS NOT NULL) = ? ORDER BY created_at""",
                              (released,)).fetchall()

    def get(self, entry_id):
        with self.connect() as db:
            return db.execute("SELECT * FROM messages WHERE id = ?", (entry_id,)).fetchone()

    def purge(self, days):
        if days < 1:
            raise ValueError("Retention must be at least one day")
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self.connect() as db:
            return db.execute("DELETE FROM messages WHERE COALESCE(released_at, created_at) < ?", (cutoff,)).rowcount


def main():
    parser = argparse.ArgumentParser(description="Review support intake quarantine locally")
    parser.add_argument("--db", default=os.environ.get(DB_ENV))
    sub = parser.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--released", action="store_true")
    for command in ("show", "release"):
        sub.add_parser(command).add_argument("id")
    sub.add_parser("purge").add_argument("--days", type=int, required=True)
    args = parser.parse_args()
    if not args.db:
        parser.error(f"Specify --db or {DB_ENV}")
    store = Quarantine(args.db)
    if args.action == "list":
        result = [dict(row) for row in store.list(released=args.released)]
    elif args.action == "purge":
        if args.days < 1:
            parser.error("--days must be at least one")
        result = {"deleted": store.purge(args.days)}
    else:
        row = store.release(args.id) if args.action == "release" else store.get(args.id)
        if row is None:
            parser.error("Unknown quarantine ID")
        result = dict(row)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
