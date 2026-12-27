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
            db.execute('CREATE TABLE IF NOT EXISTS ag4_metadata(id TEXT PRIMARY KEY, created_at TEXT NOT NULL, metadata TEXT NOT NULL, inspection TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS ag5_generation(id TEXT PRIMARY KEY, accounting TEXT NOT NULL)')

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
            generation = db.execute('SELECT accounting FROM ag5_generation WHERE id=?', (request_id,)).fetchone()
        if row is None:
            raise KeyError(request_id)
        trace = json.loads(row[0]); validate_trace(trace)
        return {'schema_version': 'ag3-service-v1', 'engine_trace': trace,
                'service': json.loads(row[1]) if row[1] else None,
                'generation_accounting': json.loads(generation[0]) if generation else None}

    def save_generation(self, request_id: str, accounting: dict[str, Any]) -> None:
        """Persist only a closed numerical sidecar; keep AG3 trace schema unchanged."""
        from ..adapters.generation_contract import GenerationAccounting
        safe = GenerationAccounting.model_validate(accounting).model_dump()
        if not re.fullmatch('[a-f0-9]{32}', request_id):
            raise ValueError('Invalid identity')
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            if not db.execute('SELECT 1 FROM requests WHERE id=?', (request_id,)).fetchone():
                raise KeyError(request_id)
            db.execute('INSERT INTO ag5_generation VALUES (?, ?)', (request_id, json.dumps(safe, allow_nan=False)))
            db.execute('DELETE FROM ag5_generation WHERE rowid NOT IN (SELECT rowid FROM ag5_generation ORDER BY rowid DESC LIMIT 10000)')

    def generation_metrics(self, strategy: str | None, record_kind: str) -> dict[str, Any]:
        """Aggregate known usage with missing counts over the same AG3 population."""
        from decimal import Decimal
        population = [(s, g) for s, _, g in self.population()]
        selected = [g for s, g in population if s['record_kind'] == record_kind
                    and (strategy is None or s['strategy'] == strategy)]
        valid = [g for g in selected if g is not None]
        usable = [g for g in valid if g['usage_status'] != 'invalid']
        token_totals = {key: {'known_sum': sum(g[key] for g in usable if g[key] is not None),
                              'n': sum(g[key] is not None for g in usable),
                              'missing': len(selected)-sum(g[key] is not None for g in usable)}
                        for key in ('input_tokens', 'output_tokens', 'total_tokens')}
        costs: dict[str, Any] = {}
        for g in valid:
            if g['monetary_cost'] is not None and g['pricing'] is not None:
                key = json.dumps(g['pricing'], sort_keys=True)
                group = costs.setdefault(key, {'pricing': g['pricing'], 'known_sum': Decimal(0), 'n': 0})
                group['known_sum'] += Decimal(g['monetary_cost']); group['n'] += 1
        for group in costs.values():
            group['known_sum'] = format(group['known_sum'], 'f')
        return {'schema_version': 'ag5-generation-v1', 'population_n': len(selected), 'metadata_n': len(valid),
                'missing_metadata': len(selected)-len(valid), 'tokens': token_totals,
                'invocations': {key: sum(g[key] for g in valid) for key in ('invocation_attempts',
                    'successful_provider_responses', 'valid_answers', 'failed_invocations', 'uncertain_invocations')},
                'cost_groups': list(costs.values()),
                'unknown_cost_invocations': sum(g['invocation_attempts'] for g in valid if g['cost_status'] == 'unavailable'),
                'invalid_usage_records': sum(g['usage_status'] == 'invalid' for g in valid),
                'scope': 'Latest 10000 persisted service observations; known sums are not complete totals when missing; no invoice claim'}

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

    def save_metadata(self, request_id: str, metadata: dict[str, Any], inspection: dict[str, Any] | None) -> None:
        """Store a closed service summary and bounded sidecar, never request bodies.

        Keep at most 100 inspection sidecars and 10,000 AG4 index rows. Historical
        AG3 traces remain untouched. Retention is row-bounded, not time-based.
        """
        encoded = self.validate_metadata(request_id, metadata, inspection)
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            db.execute('INSERT INTO ag4_metadata VALUES (?, ?, ?, ?)',
                       (request_id, metadata['created_at'], json.dumps(metadata, allow_nan=False), encoded))
            db.execute('UPDATE ag4_metadata SET inspection=NULL WHERE rowid NOT IN (SELECT rowid FROM ag4_metadata ORDER BY rowid DESC LIMIT 100)')
            db.execute('DELETE FROM ag4_metadata WHERE rowid NOT IN (SELECT rowid FROM ag4_metadata ORDER BY rowid DESC LIMIT 10000)')

    @staticmethod
    def validate_metadata(request_id: str, metadata: dict[str, Any], inspection: dict[str, Any] | None) -> str | None:
        """Shared privacy and size validation for SQLite and PostgreSQL backends."""
        from ..api.inspection_schema import validate_inspection
        required = {'request_id', 'trace_id', 'created_at', 'requested_strategy_id', 'effective_strategy_id',
                    'status', 'logical_limit', 'ce_attempt_limit', 'logical_spent', 'ce_attempts_dispatched',
                    'cache_hits', 'latency_ms', 'termination_reason', 'record_kind', 'action_counts',
                    'budget_violation', 'cache_regime', 'execution_regime'}
        optional={'auto_policy_sha256','auto_policy_version'}
        if not required<=set(metadata)<=required|optional or metadata['request_id'] != request_id:
            raise ValueError('Invalid service metadata')
        if optional & set(metadata):
            if not optional<=set(metadata) or not re.fullmatch('[a-f0-9]{64}',metadata['auto_policy_sha256']) or not re.fullmatch('[A-Za-z0-9_.-]{1,100}',metadata['auto_policy_version']):
                raise ValueError('Invalid AUTO policy identity')
        # Metadata is assembled from already validated trace/service values only;
        # refuse arbitrary text at this durable boundary even from future callers.
        if not re.fullmatch('[a-f0-9]{32}', request_id):
            raise ValueError('Invalid identity')
        for key in ('status', 'termination_reason', 'record_kind', 'cache_regime', 'execution_regime'):
            if not re.fullmatch('[A-Za-z_]+', metadata[key]):
                raise ValueError('Invalid code')
        if any(not re.fullmatch('[A-Z_]+', key) or type(count) is not int or count < 0
               for key, count in metadata['action_counts'].items()):
            raise ValueError('Invalid actions')
        if inspection is not None:
            validate_inspection(inspection)
            if inspection['request_id'] != request_id:
                raise ValueError('Inspection identity mismatch')
        encoded = json.dumps(inspection, allow_nan=False) if inspection is not None else None
        if encoded is not None and len(encoded.encode()) > 4*1024*1024:
            raise ValueError('Inspection size limit')
        return encoded

    def inspection(self, request_id: str) -> dict[str, Any]:
        """Read a saved sidecar; legacy/expired metadata is explicitly unavailable."""
        self.get(request_id, request_id)
        with self.lock, closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT inspection FROM ag4_metadata WHERE id=?', (request_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else {
            'schema_version': 'ag4-inspection-v1', 'request_id': request_id, 'pools': [],
            'availability_reasons': ['SNAPSHOT_NOT_RECORDED_OR_EXPIRED']}

    def history(self, *, limit: int = 25, cursor: str | None = None,
                strategy_id: str | None = None, status: str | None = None,
                from_time: str | None = None, to_time: str | None = None,
                request_id: str | None = None, budget: int | None = None) -> dict[str, Any]:
        """Filter bounded index without reading any raw content or trace bodies."""
        import base64
        clauses, args = [], []
        if cursor:
            try:
                last = int(base64.urlsafe_b64decode(cursor.encode()).decode())
                if last < 1:
                    raise ValueError('Invalid cursor')
            except Exception:
                raise ValueError('INVALID_CURSOR') from None
            clauses.append('rowid < ?'); args.append(last)
        for name, value in (('requested_strategy_id', strategy_id), ('status', status), ('request_id', request_id), ('logical_limit', budget)):
            if value is not None:
                clauses.append(f"json_extract(metadata, '$.{name}') = ?"); args.append(value)
        for op, value in (('>=', from_time), ('<=', to_time)):
            if value:
                clauses.append(f'created_at {op} ?'); args.append(value)
        sql = 'SELECT rowid, metadata FROM ag4_metadata' + (' WHERE '+' AND '.join(clauses) if clauses else '')
        with self.lock, closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(sql+' ORDER BY rowid DESC LIMIT ?', (*args, limit+1)).fetchall()
        return {'schema_version': 'ag4-requests-v1', 'items': [json.loads(r[1]) for r in rows[:limit]],
                'next_cursor': base64.urlsafe_b64encode(str(rows[limit-1][0]).encode()).decode() if len(rows)>limit else None,
                'coverage': 'AG4-indexed admitted executions only; last 10000; no raw queries'}

    def operational(self, strategy: str | None, record_kind: str) -> dict[str, Any]:
        """Summarize the SAME last-10000 AG3 population with explicit missingness."""
        from collections import Counter, defaultdict
        from .metrics import aggregate
        selected = [(s, m) for s, m, _ in self.population()
                    if s['record_kind'] == record_kind and (strategy is None or s['strategy'] == strategy)]
        actions: Counter = Counter(); buckets: dict = {}; regimes: dict = defaultdict(list)
        valid = [m for _, m in selected if m]
        for observation, meta in selected:
            regimes[meta['cache_regime'] if meta else 'unknown'].append(observation)
            if meta:
                actions.update(meta['action_counts'])
                hour = meta['created_at'][:13]+':00:00+00:00'
                bucket = buckets.setdefault(hour, {'start_utc': hour, 'n': 0, 'status_counts': {}, 'retry_count': 0})
                bucket['n'] += 1
                bucket['status_counts'][meta['status']] = bucket['status_counts'].get(meta['status'], 0)+1
                bucket['retry_count'] += int(observation['retry'])
        return {'schema_version': 'ag4-metrics-v1', 'action_counts': dict(actions),
                'action_definition': 'admitted action occurrences; null actions excluded; not request outcomes',
                'action_denominator': sum(actions.values()), 'metadata_n': len(valid), 'missing_metadata': len(selected)-len(valid),
                'budget_violations': {'n': len(valid), 'count': sum(m['budget_violation'] for m in valid) if valid else None,
                                      'missing': len(selected)-len(valid)},
                'regime_definition': 'pair-cache evidence only: no_reuse/all_reused/mixed; model/index lifecycle unknown',
                'execution_regime': 'unknown',
                'regimes': [{'regime': name, **aggregate(group, record_kind=record_kind)} for name, group in regimes.items()],
                'time_buckets': sorted(buckets.values(), key=lambda b: b['start_utc'])}

    def population(self) -> list[tuple[dict, dict | None, dict | None]]:
        """Read one bounded population for the shared numerical aggregators."""
        with self.lock, closing(sqlite3.connect(self.path)) as db:
            rows = db.execute('SELECT r.summary,m.metadata,g.accounting FROM requests r LEFT JOIN ag4_metadata m ON m.id=r.id LEFT JOIN ag5_generation g ON g.id=r.id WHERE r.summary IS NOT NULL ORDER BY r.rowid DESC LIMIT 10000').fetchall()
        return [(json.loads(s), json.loads(m) if m else None, json.loads(g) if g else None) for s,m,g in rows]
