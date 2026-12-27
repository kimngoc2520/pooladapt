"""Owner-only Neon operational store and request-scoped conservative reservations.

DDL is deliberately external. A failed/ambiguous transaction is never retried.
Connections may reconnect only before a new transaction, never replay its body.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
import base64
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
import zlib
from typing import Any, Iterator
from urllib.parse import urlsplit, parse_qs

from .storage import SQLiteTraceStore
from .trace import MemoryTraceStore, validate_trace

PRINCIPAL = 'pooladapt-owner'  # Trusted proxy identity; never accept owner IDs from clients.
request_principal: ContextVar[str | None] = ContextVar('pooladapt_principal', default=None)
MAX_PAYLOAD = 8 * 1024**2


class DatabaseUnavailable(RuntimeError):
    """Sanitized authoritative-store failure; no SQLite spending fallback."""


def database_config() -> dict[str, Any]:
    """Require the dedicated pooled runtime role and authenticated TLS."""
    raw = os.environ.get('POOLADAPT_DATABASE_URL', '')
    try:
        url = urlsplit(raw)
        params = parse_qs(url.query)
        if (url.scheme not in ('postgres', 'postgresql') or url.username != 'pooladapt_app'
                or url.path != '/neondb' or not url.hostname
                or not url.hostname.endswith('.neon.tech') or '-pooler.' not in url.hostname
                or params.get('sslmode') not in (['require'], ['verify-full'])
                or params.get('channel_binding', ['require']) != ['require']):
            raise ValueError
    except Exception:
        raise DatabaseUnavailable('DATABASE_CONFIGURATION_INVALID') from None
    return dict(conninfo=raw, sslmode='verify-full', sslrootcert='system', channel_binding='require',
                connect_timeout=15, prepare_threshold=None, autocommit=True)


def encoded(value: Any) -> str:
    """Bound JSON before dispatch to the database, without logging content."""
    result = json.dumps(value, allow_nan=False, separators=(',', ':'), sort_keys=True)
    if len(result.encode()) > MAX_PAYLOAD:
        raise ValueError('DATABASE_PAYLOAD_LIMIT')
    return result


def restore_response(details: dict) -> dict:
    """Expand only our bounded, versioned response; historical JSON stays readable."""
    if 'response_zlib_v1' not in details:
        return details
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(details['response_zlib_v1'], validate=True), MAX_PAYLOAD+1)
    if len(raw) > MAX_PAYLOAD or not decoder.eof or decoder.unused_data:
        raise ValueError('DATABASE_PAYLOAD_LIMIT')
    return {**details, 'response': json.loads(raw)}


class Postgres:
    """One reusable connection per CPU/GPU owner; no client pool inside PgBouncer."""
    def __init__(self, connect: Any = None) -> None:
        self.connect = connect
        self.connection: Any = None
        self.lock = threading.RLock()
        self.stats: dict[str, dict[str, float]] = {}

    @contextmanager
    def timing(self, name: str) -> Iterator[None]:
        started = time.perf_counter_ns()
        try:
            yield
        finally:
            row = self.stats.setdefault(name, {'count': 0, 'ms': 0.0})
            row['count'] += 1
            row['ms'] += (time.perf_counter_ns()-started)/1_000_000

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        with self.timing('lock_wait'):
            self.lock.acquire()
        try:
            if self.connection is None or self.connection.closed:
                with self.timing('connection'):
                    connector = self.connect
                    if connector is None:
                        import psycopg
                        connector = psycopg.connect
                    self.connection = connector(**database_config())
            db = self.connection
            # No GPU/network provider operation may occur inside this context.
            with self.timing('transaction'):
                # Pipeline preserves server execution order while amortizing TLS
                # round trips. It never replays statements after an ambiguous error.
                try:
                    with db.pipeline() if hasattr(db, 'pipeline') else nullcontext():
                        db.execute('BEGIN')
                        db.execute("SET LOCAL statement_timeout='10000ms'")
                        db.execute("SET LOCAL lock_timeout='3000ms'")
                    owner = self
                    class TimedSQL:
                        """Time each SQL round trip, including lock waits on server."""
                        def execute(self, *args: Any, **kwargs: Any) -> Any:
                            with owner.timing('sql'):
                                return db.execute(*args, **kwargs)
                        @property
                        def pgconn(self) -> Any:
                            return db.pgconn
                        def pipeline(self) -> Any:
                            return db.pipeline() if hasattr(db, 'pipeline') else nullcontext()
                    yield TimedSQL()
                    with self.timing('commit'):
                        db.execute('COMMIT')
                except BaseException:
                    db.execute('ROLLBACK')
                    raise
        except (ValueError, KeyError, PermissionError):
            raise
        except Exception:
            if self.connection is not None:
                self.connection.close()
            self.connection = None
            raise DatabaseUnavailable('AUTHORITATIVE_DATABASE_UNAVAILABLE') from None
        finally:
            self.lock.release()

    def verify(self) -> None:
        """Verify schema, actual runtime identity, client TLS and minimum grants."""
        with self.transaction() as db:
            row = db.execute("SELECT current_database(),current_user,has_schema_privilege(current_user,'pooladapt','CREATE')").fetchone()
            if row != ('neondb', 'pooladapt_app', False) or not db.pgconn.ssl_in_use:
                raise ValueError('DATABASE_IDENTITY_OR_TLS_INVALID')
            if db.execute('SELECT version FROM pooladapt.schema_version').fetchall() != [(1,)]:
                raise ValueError('DATABASE_SCHEMA_INCOMPATIBLE')
            expected = {
                'schema_version': {'version':'int4','installed_at':'timestamptz'},
                'runtime_state': {'name':'text','payload':'jsonb','updated_at':'timestamptz'},
                'allowance': {'scope':'text','name':'text','value':'numeric'},
                'dispatch': {'scope':'text','id':'text'},
                'executions': dict(sequence='int8',id='text',principal='text',client_id='text',
                    trace_id='text',dataset='text',strategy='text',owner='text',status='text',
                    ce_reserved='int4',ce_actual='int4',scopes='jsonb',details='jsonb',
                    created_at='timestamptz',finalized_at='timestamptz')}
            actual: dict[str, dict] = {}
            for table,column,kind in db.execute("SELECT table_name,column_name,udt_name FROM information_schema.columns WHERE table_schema='pooladapt'").fetchall():
                actual.setdefault(table,{})[column] = kind
            if actual != expected:
                raise ValueError('DATABASE_SCHEMA_INCOMPATIBLE')
            grants = db.execute("SELECT bool_and(has_table_privilege(current_user,'pooladapt.'||name,privilege)) FROM unnest(ARRAY['runtime_state','allowance','dispatch','executions']) AS name CROSS JOIN unnest(ARRAY['SELECT','INSERT','UPDATE']) AS privilege").fetchone()
            if grants != (True,):
                raise ValueError('DATABASE_RUNTIME_GRANTS_MISSING')


class RequestReservation:
    """A durably precharged maximum, spent locally before every physical dispatch.

    Unknown/stale owners retain the entire maximum. Only an owner that observes
    a complete execution may release the known-unused CE capacity at finalization.
    """
    def __init__(self, store: 'PostgresTraceStore', identity: str, maximum: int,
                 scopes: list[str], owner: str) -> None:
        self.store, self.identity, self.maximum = store, identity, maximum
        self.scopes, self.owner = scopes, owner
        self.physical = 0
        self.closed = False

    def dispatch(self, count: int) -> None:
        """No filesystem, SQL, Volume call or retry inside the CE hot loop."""
        if self.closed or type(count) is not int or count < 1 or self.physical+count > self.maximum:
            raise ValueError('REQUEST_CE_ALLOWANCE_EXHAUSTED')
        self.physical += count

    def reserve(self, name: str, amount: int = 1, dispatch_id: str | None = None) -> None:
        """Provider accounting stays separate and durable before Groq dispatch."""
        if name == 'ce_pairs':
            self.dispatch(amount)
            return
        if name not in ('generation', 'estimated_microusd') or type(amount) is not int or amount < 1:
            raise ValueError('INVALID_PROVIDER_RESERVATION')
        with self.store.database.transaction() as db:
            for scope in sorted(self.scopes):
                if name in self.store.scope_limits[scope]:
                    self.store.charge(db, scope, {name: amount}, self.store.scope_limits[scope])

    def reserve_estimate(self, seconds: float = 0, generation_usd: str = '0') -> None:
        from ..cloud.preflight import RATE_PER_SECOND
        self.reserve('estimated_microusd', max(1, math.ceil((seconds*RATE_PER_SECOND+float(generation_usd))*1e6)))


class PostgresTraceStore(MemoryTraceStore):
    """Buffer one single-flight execution, atomically persist at terminal boundary.

    Reads always include the trusted principal. Shared numerical aggregators are
    reused; the laptop is never an authoritative history or accounting store.
    """
    operational = SQLiteTraceStore.operational
    generation_metrics = SQLiteTraceStore.generation_metrics

    def __init__(self, database: Postgres, principal: str = PRINCIPAL) -> None:
        super().__init__()
        if not re.fullmatch('[A-Za-z0-9_-]{1,128}', principal):
            raise ValueError('INVALID_TRUSTED_PRINCIPAL')
        self.database, self.default_principal = database, principal
        self.pending: dict[str, Any] = {}
        self.scope_limits: dict[str, dict] = {}

    @property
    def principal(self) -> str:
        """Request-local identity survives async/thread boundaries without sharing users."""
        return request_principal.get() or self.default_principal

    @staticmethod
    def charge(db: Any, scope: str, charges: dict, limits: dict) -> None:
        """Serialize each allowance scope and conditionally charge all counters."""
        with db.pipeline() if hasattr(db, 'pipeline') else nullcontext():
            db.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', (scope,))
            cursor = db.execute('SELECT name,value FROM pooladapt.allowance WHERE scope=%s AND name=ANY(%s) FOR UPDATE',
                                (scope,list(charges)))
        existing = dict(cursor.fetchall())
        updated = {}
        for name, amount in charges.items():
            if name not in limits or type(amount) is not int or amount < 0:
                raise ValueError('ALLOWANCE_CONFIGURATION_INVALID')
            used = existing.get(name,0)
            if used+amount > limits[name]:
                raise ValueError('USER_SPENDING_ALLOWANCE_EXHAUSTED')
            updated[name] = str(used+amount)
        db.execute('INSERT INTO pooladapt.allowance SELECT %s,key,value::numeric FROM jsonb_each_text(%s::jsonb) ON CONFLICT (scope,name) DO UPDATE SET value=EXCLUDED.value',
                   (scope,encoded(updated)))

    def admit(self, *, identity: str, owner: str, dataset: str, strategy: str,
              maximum: int, scopes: dict[str, tuple[dict, dict]], fingerprint: str) -> RequestReservation | dict:
        """Reserve all daily/campaign maxima once, atomically, before initialization."""
        if not re.fullmatch('[a-f0-9]{32}', identity) or type(maximum) is not int or not 0 <= maximum <= 1010:
            raise ValueError('INVALID_REQUEST_RESERVATION')
        with self.database.transaction() as db:
            with db.pipeline() if hasattr(db, 'pipeline') else nullcontext():
                authority = db.execute("SELECT payload FROM pooladapt.runtime_state WHERE name='authority' FOR SHARE")
                db.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', (self.principal+identity,))
                previous = db.execute('SELECT owner,status,details FROM pooladapt.executions WHERE principal=%s AND client_id=%s', (self.principal,identity))
            control = authority.fetchone()
            if not control or control[0].get('active') is not True:
                raise ValueError('ACCOUNTING_CUTOVER_REQUIRED')
            if identity in control[0].get('legacy_unresolved_client_ids',[]):
                raise ValueError('EXECUTION_OUTCOME_UNKNOWN')
            # Serialize identical identities even when daily scope changes at midnight.
            existing = previous.fetchone()
            if existing:
                existing = (*existing[:2], restore_response(existing[2]))
                if existing[2].get('fingerprint') != fingerprint:
                    raise ValueError('IDEMPOTENCY_PAYLOAD_MISMATCH')
                if existing[1] == 'completed' and existing[2].get('response'):
                    return existing[2]['response']
                raise ValueError('EXECUTION_OUTCOME_UNKNOWN')
            if db.execute('SELECT 1 FROM pooladapt.dispatch WHERE scope=ANY(%s) AND id=%s LIMIT 1',
                          (sorted(set(control[0].get('legacy_scopes',[]))|set(scopes)),identity)).fetchone():
                raise ValueError('DUPLICATE_DISPATCH')
            # Acquire all shared scopes in a stable order. Every competing
            # provider/refund uses the same per-scope advisory lock namespace.
            with db.pipeline() if hasattr(db, 'pipeline') else nullcontext():
                db.execute('SELECT pg_advisory_xact_lock(hashtextextended(scope,0)) FROM (SELECT unnest(%s::text[]) AS scope ORDER BY scope) ordered', (sorted(scopes),))
                counters = db.execute('SELECT scope,name,value FROM pooladapt.allowance WHERE scope=ANY(%s) FOR UPDATE', (sorted(scopes),))
            existing_counters = {(s,n):v for s,n,v in counters.fetchall()}
            updates = []
            for scope, (charges, limits) in sorted(scopes.items()):
                for name,amount in charges.items():
                    if name not in limits or type(amount) is not int or amount<0:
                        raise ValueError('ALLOWANCE_CONFIGURATION_INVALID')
                    value = existing_counters.get((scope,name),0)+amount
                    if value>limits[name]:raise ValueError('USER_SPENDING_ALLOWANCE_EXHAUSTED')
                    updates.append({'scope':scope,'name':name,'value':str(value)})
                self.scope_limits[scope] = limits
            with db.pipeline() if hasattr(db, 'pipeline') else nullcontext():
                db.execute('INSERT INTO pooladapt.allowance SELECT scope,name,value FROM jsonb_to_recordset(%s::jsonb) AS v(scope text,name text,value numeric) ON CONFLICT(scope,name) DO UPDATE SET value=EXCLUDED.value',(encoded(updates),))
                db.execute('INSERT INTO pooladapt.dispatch SELECT unnest(%s::text[]),%s',(sorted(scopes),identity))
                db.execute("INSERT INTO pooladapt.executions(id,principal,client_id,dataset,strategy,owner,status,ce_reserved,scopes,details) VALUES (%s,%s,%s,%s,%s,%s,'reserved',%s,%s::jsonb,%s::jsonb)",
                    (identity,self.principal,identity,dataset,strategy,owner,maximum,encoded(sorted(scopes)),encoded({'fingerprint':fingerprint})))
        self.pending = {}
        self.events.clear()
        self.completed.clear()
        return RequestReservation(self,identity,maximum,sorted(scopes),owner)

    def save(self, trace: dict) -> None:
        validate_trace(trace)
        self.pending['trace'] = trace

    def finish(self, request_id: str, summary: dict) -> None:
        from .metrics import validate_observation
        validate_observation(summary)
        self.pending['summary'] = summary

    def save_generation(self, request_id: str, accounting: dict) -> None:
        from ..adapters.generation_contract import GenerationAccounting
        self.pending['generation'] = GenerationAccounting.model_validate(accounting).model_dump()

    def save_metadata(self, request_id: str, metadata: dict, inspection: dict | None) -> None:
        SQLiteTraceStore.validate_metadata(request_id,metadata,inspection)
        self.pending.update(metadata=metadata,inspection=inspection)

    def finalize(self, reservation: RequestReservation, response: dict | None) -> None:
        """A failed/unknown result never releases capacity; duplicate finalization is inert."""
        trace = self.pending.get('trace')
        complete = bool(response and trace and self.pending.get('metadata') and self.pending.get('summary')
                        and response.get('trace_id') == trace['request_id']
                        and response.get('status') not in ('failed','timed_out'))
        calibration = self.pending.get('calibration')
        if calibration and response and response.get('schema_version') == 'f76-calibration-group-v1':
            complete = response.get('physical_pairs') == reservation.physical
        details = dict(self.pending)
        if response is not None:
            # Bounded excerpts only; no raw query or complete corpus documents.
            response = json.loads(encoded(response))
            for item in response.get('evidence', []):
                if isinstance(item.get('text'),str):
                    item['text'] = item['text'][:1200]
            details['response'] = response
            raw_response = encoded(response).encode()
            if len(raw_response) > 4096:
                details['response_zlib_v1'] = base64.b64encode(zlib.compress(raw_response)).decode('ascii')
                del details['response']
        with self.database.transaction() as db:
            row = db.execute('SELECT status,owner,details FROM pooladapt.executions WHERE id=%s AND principal=%s FOR UPDATE', (reservation.identity,self.principal)).fetchone()
            if not row or row[1] != reservation.owner:
                raise ValueError('STALE_EXECUTION_OWNER')
            if row[0] != 'reserved':
                return
            details['fingerprint'] = row[2]['fingerprint']
            if complete:
                unused = reservation.maximum-reservation.physical
                for scope in sorted(reservation.scopes):
                    if 'ce_pairs' not in self.scope_limits.get(scope, {'ce_pairs':0}):
                        continue
                    db.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', (scope,))
                    changed = db.execute("UPDATE pooladapt.allowance SET value=value-%s WHERE scope=%s AND name='ce_pairs' AND value >= %s", (unused,scope,unused))
                    if changed.rowcount != 1:
                        raise ValueError('ACCOUNTING_RECONCILIATION_REQUIRED')
            if complete and calibration:
                db.execute("INSERT INTO pooladapt.runtime_state(name,payload) VALUES ('f76_timings',%s::jsonb) ON CONFLICT(name) DO UPDATE SET payload=pooladapt.runtime_state.payload||EXCLUDED.payload,updated_at=clock_timestamp()", (encoded(calibration),))
            db.execute('UPDATE pooladapt.executions SET status=%s,ce_actual=%s,trace_id=%s,details=%s::jsonb,finalized_at=clock_timestamp() WHERE id=%s AND principal=%s',
                ('completed' if complete else 'unknown',reservation.physical if complete else None,
                 trace['request_id'] if trace else None,encoded(details),reservation.identity,self.principal))
        reservation.closed = True
        self.pending = {}

    def _details(self, request_id: str, *, client: bool = False) -> dict:
        if not re.fullmatch('[a-f0-9]{32}', request_id):
            raise KeyError(request_id)
        column = 'client_id' if client else 'trace_id'
        with self.database.transaction() as db:
            row = db.execute(f'SELECT details FROM pooladapt.executions WHERE principal=%s AND {column}=%s', (self.principal,request_id)).fetchone()
        if row is None:
            raise KeyError(request_id)
        return restore_response(row[0])

    def get(self, request_id: str, access_request_id: str) -> dict:
        if request_id != access_request_id:
            raise PermissionError('TRACE_IDENTITY_MISMATCH')
        details = self._details(request_id)
        return {'schema_version':'ag3-service-v1','engine_trace':details['trace'],
                'service':details.get('summary'),'generation_accounting':details.get('generation')}

    def inspection(self, request_id: str) -> dict:
        return self._details(request_id).get('inspection') or {'schema_version':'ag4-inspection-v1',
            'request_id':request_id,'pools':[],'availability_reasons':['SNAPSHOT_NOT_RECORDED_OR_EXPIRED']}

    def history(self, *, limit: int = 25, cursor: str | None = None, strategy_id: str | None = None,
                status: str | None = None, from_time: str | None = None, to_time: str | None = None,
                request_id: str | None = None, budget: int | None = None) -> dict:
        clauses, args = ['principal=%s', "details ? 'metadata'"], [self.principal]
        if not 1 <= limit <= 100:
            raise ValueError('INVALID_LIMIT')
        if cursor:
            try:
                sequence = int(base64.urlsafe_b64decode(cursor).decode())
                if sequence < 1: raise ValueError
            except Exception:
                raise ValueError('INVALID_CURSOR') from None
            clauses.append('sequence < %s'); args.append(sequence)
        for field,value in (('requested_strategy_id',strategy_id),('status',status),('request_id',request_id),('logical_limit',budget)):
            if value is not None:
                clauses.append(f"details->'metadata'->>'{field}'=%s"); args.append(str(value))
        for op,value in (('>=',from_time),('<=',to_time)):
            if value:
                clauses.append(f'created_at {op} %s::timestamptz'); args.append(value)
        with self.database.transaction() as db:
            rows = db.execute("SELECT sequence,details->'metadata' FROM pooladapt.executions WHERE "+' AND '.join(clauses)+' ORDER BY sequence DESC LIMIT %s', (*args,limit+1)).fetchall()
        return {'schema_version':'ag4-requests-v1','items':[r[1] for r in rows[:limit]],
                'next_cursor':base64.urlsafe_b64encode(str(rows[limit-1][0]).encode()).decode() if len(rows)>limit else None,
                'coverage':'Neon owner-scoped persisted operational executions; no raw queries'}

    def population(self) -> list[tuple[dict, dict | None, dict | None]]:
        with self.database.transaction() as db:
            rows = db.execute("SELECT details->'summary',details->'metadata',details->'generation' FROM pooladapt.executions WHERE principal=%s AND details ? 'summary' ORDER BY sequence DESC LIMIT 10000", (self.principal,)).fetchall()
        return rows

    def research(self) -> dict:
        """Public numerical research snapshot, independent of operational histories."""
        with self.database.transaction() as db:
            row = db.execute("SELECT payload FROM pooladapt.runtime_state WHERE name='f76_research'").fetchone()
        return row[0] if row else {}

    def observations(self) -> list[dict]:
        return [s for s,_,_ in self.population()]


def request_fingerprint(body: bytes) -> str:
    """Keyed digest detects conflicting duplicate bodies without storing raw questions."""
    key = hashlib.sha256(os.environ['POOLADAPT_DATABASE_URL'].encode()).digest()
    return hmac.new(key, json.dumps(json.loads(body),sort_keys=True,separators=(',',':')).encode(),hashlib.sha256).hexdigest()


def migrate_sqlite(path: Any, database: Postgres, *, activate: bool = False) -> dict:
    """Import a quiescent, read-only owned operational archive exactly once.

    Caller must first verify the Neon-only replacement is deployed; activation
    then prevents stale SQLite rollback. No source file or historical row changes.
    Only whitelisted numerical/HMAC trace schemas pass this boundary.
    """
    import sqlite3
    from decimal import Decimal
    from contextlib import closing
    from ..adapters.generation_contract import GenerationAccounting
    from .metrics import validate_observation
    from ..api.inspection_schema import validate_inspection
    if not path.is_file() or path.stat().st_size < 512:
        raise ValueError('SOURCE_SNAPSHOT_REQUIRED')
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as source:
        source.execute('BEGIN')
        if source.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
            raise ValueError('SOURCE_INTEGRITY_FAILED')
        if source.execute('SELECT owner FROM ag3_owner').fetchall() != [('pooladapt-ag3-v1',)]:
            raise ValueError('SOURCE_OWNER_INVALID')
        rows = source.execute('SELECT r.id,r.trace,r.summary,m.metadata,m.inspection,g.accounting FROM requests r LEFT JOIN ag4_metadata m ON m.id=r.id LEFT JOIN ag5_generation g ON g.id=r.id ORDER BY r.rowid').fetchall()
        allowances = source.execute('SELECT approval,name,value FROM f74_allowance ORDER BY approval,name').fetchall()
        dispatches = source.execute('SELECT approval,id FROM f74_dispatch ORDER BY approval,id').fetchall()
    imports = []
    for identity,trace,summary,metadata,inspection,generation in rows:
        trace = json.loads(trace); validate_trace(trace)
        if trace['request_id'] != identity or trace['record_kind'] != 'measured':
            raise ValueError('SOURCE_IS_NOT_LIVE_OPERATIONAL')
        details = {'trace':trace}
        for name,raw in (('summary',summary),('metadata',metadata),('inspection',inspection),('generation',generation)):
            if raw is not None:
                details[name] = json.loads(raw)
        if summary: validate_observation(details['summary'])
        if metadata: SQLiteTraceStore.validate_metadata(identity,details['metadata'],details.get('inspection'))
        if inspection: validate_inspection(details['inspection'])
        if generation: GenerationAccounting.model_validate(details['generation'])
        imports.append((identity,details))
    def content_hash(items: Any) -> str:
        return hashlib.sha256(''.join(hashlib.sha256(encoded(item).encode()).hexdigest() for item in items).encode()).hexdigest()
    checksum = content_hash(imports)
    if hashlib.sha256(path.read_bytes()).hexdigest() != source_hash:
        raise ValueError('SOURCE_CHANGED_DURING_SNAPSHOT')
    dispatch_archive = path.parent/'dispatch.jsonl'
    legacy_started: dict[str, str | None] = {}
    legacy_completed: set[str] = set()
    archive_hash = None
    if dispatch_archive.is_file():
        if dispatch_archive.stat().st_size > 8*1024**2:
            raise ValueError('LEGACY_DISPATCH_ARCHIVE_LIMIT')
        archive = dispatch_archive.read_bytes()
        archive_hash = hashlib.sha256(archive).hexdigest()
        for line in archive.splitlines():
            event = json.loads(line)
            if event.get('state') == 'attempt_started':
                client_id = event.get('client_request_id')
                if client_id is not None and not re.fullmatch('[a-f0-9]{32}',client_id):
                    raise ValueError('LEGACY_DISPATCH_ID_INVALID')
                legacy_started[event['dispatch_id']] = client_id
            elif event.get('state') == 'attempt_completed':
                legacy_completed.add(event['dispatch_id'])
    unresolved = sorted({identity for key,identity in legacy_started.items()
                         if key not in legacy_completed and identity is not None})
    manifest = {'source_sha256':source_hash,'executions':len(imports),'allowances':len(allowances),
                'dispatches':len(dispatches),'content_sha256':checksum,
                'source_bytes':path.stat().st_size,'raw_questions':False,'legacy_scopes':sorted({s for s,_,_ in allowances}),
                'legacy_dispatch_archive_sha256':archive_hash,'legacy_dispatch_started':len(legacy_started),
                'legacy_dispatch_completed':len(legacy_completed),'legacy_unresolved_client_ids':unresolved,
                'rollback':'Stop billable work and reconcile Neon; never resume stale SQLite authority.'}
    if not activate:
        return manifest
    with database.transaction() as db:
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended('pooladapt-cutover',0))")
        prior = db.execute("SELECT payload FROM pooladapt.runtime_state WHERE name='authority' FOR UPDATE").fetchone()
        if prior:
            if (prior[0].get('source_sha256') != source_hash or prior[0].get('content_sha256') != checksum
                    or prior[0].get('legacy_dispatch_archive_sha256') != archive_hash):
                raise ValueError('CUTOVER_ALREADY_EXISTS_DIFFERENT_SOURCE')
            return prior[0]
        if db.execute('SELECT count(*) FROM pooladapt.executions').fetchone()[0]:
            raise ValueError('DESTINATION_NOT_EMPTY')
        for scope,name,value in allowances:
            # Bind NUMERIC directly: PostgreSQL float8->numeric casts round to
            # fewer significant digits, losing legacy started_at microseconds.
            db.execute('INSERT INTO pooladapt.allowance VALUES (%s,%s,%s)',(scope,name,Decimal(str(value))))
        for scope,identity in dispatches:
            db.execute('INSERT INTO pooladapt.dispatch VALUES (%s,%s)',(scope,identity))
        for identity,details in imports:
            meta = details.get('metadata',{})
            db.execute("INSERT INTO pooladapt.executions(id,principal,trace_id,dataset,strategy,owner,status,ce_reserved,details,created_at) VALUES (%s,%s,%s,'legacy_unknown',%s,'v10-archive','legacy',0,%s::jsonb,%s::timestamptz)",
                (identity,PRINCIPAL,identity,meta.get('requested_strategy_id',details['trace'].get('requested_strategy_id','legacy_unknown')),
                 encoded(details),meta.get('created_at','1970-01-01T00:00:00+00:00')))
        actual = db.execute('SELECT id,details FROM pooladapt.executions WHERE principal=%s ORDER BY sequence',(PRINCIPAL,)).fetchall()
        if content_hash(actual) != checksum:
            raise ValueError('MIGRATION_CONTENT_MISMATCH')
        dest_allow = db.execute('SELECT scope,name,value FROM pooladapt.allowance ORDER BY scope,name').fetchall()
        if [(s,n,float(v)) for s,n,v in dest_allow] != [(s,n,float(v)) for s,n,v in allowances]:
            raise ValueError('MIGRATION_ACCOUNTING_MISMATCH')
        dest_dispatch = db.execute('SELECT scope,id FROM pooladapt.dispatch ORDER BY scope,id').fetchall()
        if dest_dispatch != dispatches:
            raise ValueError('MIGRATION_DISPATCH_MISMATCH')
        manifest.update(active=True,activated_at=datetime.now(timezone.utc).isoformat())
        db.execute("INSERT INTO pooladapt.runtime_state(name,payload) VALUES ('authority',%s::jsonb)",(encoded(manifest),))
    return manifest
