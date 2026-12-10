"""Deployment-owned SQLite traces and privacy-filtered service observations."""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .trace import MemoryTraceStore, validate_trace


class SQLiteTraceStore(MemoryTraceStore):
    """Persist only traces and whitelisted numerical service summaries, no content.

    Existing files must carry our owner marker before ANY writable connection.
    Shared model/cache/corpus roots are rejected before directory creation.
    """
    def __init__(self, path: Path, shared_roots: tuple[Path, ...] = ()) -> None:
        super().__init__()
        self.path = path.resolve()
        if any(self.path == root.resolve() or root.resolve() in self.path.parents for root in shared_roots):
            raise ValueError('Storage overlaps shared resources')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.path.open('xb'):
                pass
            new = True
        except FileExistsError:
            new = False
        if not new:
            with closing(sqlite3.connect(self.path.as_uri()+'?mode=ro', uri=True)) as db:
                if db.execute('SELECT owner FROM ag3_owner').fetchall() != [('pooladapt-ag3-v1',)]:
                    raise ValueError('Not AG3-owned storage')
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS ag3_owner(owner TEXT PRIMARY KEY)')
            db.execute('INSERT OR IGNORE INTO ag3_owner VALUES (?)', ('pooladapt-ag3-v1',))
            db.execute('CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, trace TEXT NOT NULL, summary TEXT)')

    def save(self, trace: dict[str, Any]) -> None:
        validate_trace(trace)
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            db.execute('INSERT INTO requests VALUES (?, ?, NULL)',
                       (trace['request_id'], json.dumps(trace, allow_nan=False)))
            self.events.pop(trace['request_id'], None)

    def get(self, request_id: str, access_request_id: str) -> dict[str, Any]:
        """Local capability read; request-ID equality is not user authentication."""
        if request_id != access_request_id:
            raise PermissionError('Trace identity mismatch')
        if not re.fullmatch('[a-f0-9]{32}', request_id):
            raise KeyError(request_id)
        with self.lock, closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT trace, summary FROM requests WHERE id=?', (request_id,)).fetchone()
        if row is None:
            raise KeyError(request_id)
        trace = json.loads(row[0]); validate_trace(trace)
        return {'schema_version': 'ag3-service-v1', 'engine_trace': trace,
                'service': json.loads(row[1]) if row[1] else None}

    def finish(self, request_id: str, summary: dict[str, Any]) -> None:
        """Accept only schema-checked aggregates, never raw provider data."""
        from .metrics import validate_observation
        validate_observation(summary)
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute('UPDATE requests SET summary=? WHERE id=?',
                                (json.dumps(summary, allow_nan=False), request_id))
            if cursor.rowcount != 1:
                raise KeyError(request_id)

    def observations(self) -> list[dict[str, Any]]:
        """Read a bounded local history; pagination/retention remains deployment work."""
        with self.lock, closing(sqlite3.connect(self.path)) as db:
            rows = db.execute('SELECT summary FROM requests WHERE summary IS NOT NULL ORDER BY rowid DESC LIMIT 10000').fetchall()
        return [json.loads(row[0]) for row in rows]
