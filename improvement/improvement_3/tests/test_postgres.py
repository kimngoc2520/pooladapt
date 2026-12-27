"""Offline Neon boundaries: no sockets, credentials, real provider or GPU."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ..monitoring.postgres import (Postgres, PostgresTraceStore, RequestReservation,
    DatabaseUnavailable, database_config, encoded, request_fingerprint)

URL = 'postgresql://pooladapt_app:fictional@ep-fixture-pooler.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require'


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv('POOLADAPT_DATABASE_URL',URL)


@pytest.mark.parametrize('change', [('', ''), ('pooladapt_app','neondb_owner'),
    ('neondb?','other?'), ('sslmode=require','sslmode=disable'),
    ('channel_binding=require','channel_binding=disable'), ('-pooler.','.'),
    ('.neon.tech','.attacker.invalid')])
def test_config_rejects_untrusted_or_insecure_connection(config,monkeypatch,change):
    value = '' if change == ('','') else URL.replace(*change)
    monkeypatch.setenv('POOLADAPT_DATABASE_URL',value)
    with pytest.raises(DatabaseUnavailable) as error:
        database_config()
    assert 'fictional' not in str(error.value)


def test_pooled_verified_tls_no_automatic_preparation(config):
    values = database_config()
    assert values['sslmode']=='verify-full' and values['sslrootcert']=='system'
    assert values['channel_binding']=='require' and values['prepare_threshold'] is None
    assert values['connect_timeout']==15


class Connection:
    def __init__(self, failure=None):
        self.closed=False; self.calls=[]; self.failure=failure
        self.pgconn=SimpleNamespace(ssl_in_use=True)
    def execute(self,sql,*args):
        self.calls.append(sql)
        if sql == self.failure:
            raise RuntimeError('secret-dsn-fictional')
        return SimpleNamespace(fetchone=lambda:(1,),fetchall=lambda:[(1,)])
    def close(self): self.closed=True


def test_transactions_reuse_connection_and_measure_each_sql(config):
    connection=Connection(); connect=Mock(return_value=connection)
    database=Postgres(connect)
    for _ in range(2):
        with database.transaction() as db:
            db.execute('SELECT 1')
    assert connect.call_count==1
    assert database.stats['sql']['count']==2
    assert database.stats['commit']['count']==2
    assert connection.calls.count('COMMIT')==2


@pytest.mark.parametrize('failure',['SELECT 1','COMMIT'])
def test_unknown_sql_or_commit_is_rolled_back_never_replayed(config,failure):
    connection=Connection(failure); connect=Mock(return_value=connection)
    database=Postgres(connect)
    with pytest.raises(DatabaseUnavailable) as error:
        with database.transaction() as db: db.execute('SELECT 1')
    assert 'secret' not in str(error.value)
    assert connection.calls.count('SELECT 1')==1
    assert connection.calls[-1]=='ROLLBACK' and connection.closed
    assert connect.call_count==1


def test_known_rejection_rolls_back_and_preserves_reusable_connection(config):
    connection=Connection(); database=Postgres(lambda **kwargs:connection)
    with pytest.raises(ValueError,match='EXHAUSTED'):
        with database.transaction(): raise ValueError('EXHAUSTED')
    assert connection.calls[-1]=='ROLLBACK' and not connection.closed


def test_ce_rounds_have_zero_sql_and_cannot_exceed_reserved_maximum():
    database=Mock(); store=PostgresTraceStore(database)
    reservation=RequestReservation(store,'a'*32,50,['daily'],'owner')
    for _ in range(5): reservation.dispatch(10)
    assert reservation.physical==50
    database.assert_not_called(); assert not database.method_calls
    with pytest.raises(ValueError): reservation.dispatch(1)
    assert reservation.physical==50
    reservation.closed=True
    with pytest.raises(ValueError): reservation.dispatch(1)


@pytest.mark.parametrize('count',[0,-1,True,1.5,51])
def test_invalid_pre_dispatch_never_consumes_or_dispatches(count):
    reservation=RequestReservation(Mock(),'a'*32,50,['daily'],'owner')
    with pytest.raises(ValueError): reservation.dispatch(count)
    assert reservation.physical==0


class ScriptDatabase:
    """SQL boundary spy; PostgreSQL syntax/concurrency require live integration."""
    def __init__(self, answer): self.calls=[]; self.answer=answer
    @contextmanager
    def transaction(self): yield self
    def execute(self,sql,args=()):
        self.calls.append((sql,args))
        value=self.answer(sql,args)
        return SimpleNamespace(fetchone=lambda:value,fetchall=lambda:value,rowcount=1)


def admission(store,**changes):
    return store.admit(**(dict(identity='a'*32,owner='owner',dataset='scifact',strategy='S0',
        maximum=50,scopes={'daily':({'ce_pairs':50},{'ce_pairs':100})},fingerprint='digest')|changes))


@pytest.mark.parametrize('status',['reserved','unknown'])
def test_duplicates_after_crash_disconnect_or_replacement_never_admit(status):
    database=ScriptDatabase(lambda sql,args: ({'active':True},) if 'runtime_state' in sql
        else ('old-owner',status,{'fingerprint':'digest'}) if 'SELECT owner,status' in sql else None)
    with pytest.raises(ValueError,match='EXECUTION_OUTCOME_UNKNOWN'):
        admission(PostgresTraceStore(database))
    assert not any(sql.startswith('INSERT') for sql,_ in database.calls)


def test_lost_response_recovers_completed_without_dispatch_or_charge():
    result={'request_id':'b'*32,'status':'evidence_only'}
    database=ScriptDatabase(lambda sql,args: ({'active':True},) if 'runtime_state' in sql
        else ('old','completed',{'fingerprint':'digest','response':result}) if 'SELECT owner,status' in sql else None)
    assert admission(PostgresTraceStore(database))==result
    assert not any(sql.startswith(('INSERT','UPDATE')) for sql,_ in database.calls)


def test_conflicting_duplicate_body_is_rejected():
    database=ScriptDatabase(lambda sql,args: ({'active':True},) if 'runtime_state' in sql
        else ('owner','completed',{'fingerprint':'different'}) if 'SELECT owner,status' in sql else None)
    with pytest.raises(ValueError,match='IDEMPOTENCY_PAYLOAD_MISMATCH'):
        admission(PostgresTraceStore(database))


def test_cutover_is_explicit_and_fails_closed():
    database=ScriptDatabase(lambda sql,args:None)
    with pytest.raises(ValueError,match='ACCOUNTING_CUTOVER_REQUIRED'):
        admission(PostgresTraceStore(database))
    assert not any(sql.startswith(('INSERT','UPDATE','DELETE')) for sql,_ in database.calls)


def test_compressed_response_roundtrip_is_bounded_and_legacy_is_unchanged():
    import base64,zlib
    from ..monitoring.postgres import restore_response,MAX_PAYLOAD
    response={'text':'bounded fixture '*1000,'value':42}
    packed=base64.b64encode(zlib.compress(encoded(response).encode())).decode()
    assert restore_response({'response_zlib_v1':packed})['response']==response
    assert restore_response({'response':response})=={'response':response}
    oversized=base64.b64encode(zlib.compress(b'x'*(MAX_PAYLOAD+1))).decode()
    with pytest.raises(ValueError,match='DATABASE_PAYLOAD_LIMIT'):
        restore_response({'response_zlib_v1':oversized})


def test_request_principals_are_isolated_across_async_tasks_and_worker_threads():
    import asyncio,anyio
    from ..monitoring.postgres import request_principal
    store=PostgresTraceStore(Mock())
    async def worker(principal):
        token=request_principal.set(principal)
        try:
            await asyncio.sleep(0)
            return await anyio.to_thread.run_sync(lambda:store.principal)
        finally:request_principal.reset(token)
    async def run():return await asyncio.gather(worker('user_a'),worker('user_b'))
    assert asyncio.run(run())==['user_a','user_b']
    assert store.principal=='pooladapt-owner'


def test_deployed_cloud_cannot_fall_back_to_sqlite_if_neon_secret_is_absent(monkeypatch,tmp_path):
    from ..cloud.runtime import create_cloud_app
    monkeypatch.delenv('POOLADAPT_DATABASE_URL',raising=False)
    with pytest.raises(ValueError,match='AUTHORITATIVE_DATABASE_CONFIGURATION_REQUIRED'):
        create_cloud_app(tmp_path/'resources',tmp_path/'runtime',lambda:None,require_neon=True)
    assert not (tmp_path/'runtime').exists()


def test_unknown_finalization_never_releases_capacity_and_stale_owner_fails():
    database=ScriptDatabase(lambda sql,args:('reserved','owner',{'fingerprint':'digest'}))
    store=PostgresTraceStore(database); reservation=RequestReservation(store,'a'*32,50,['daily'],'owner')
    reservation.dispatch(10)
    store.finalize(reservation,None)
    assert not any('value=value-' in sql for sql,_ in database.calls)
    terminal=next(args for sql,args in database.calls if sql.startswith('UPDATE pooladapt.executions'))
    assert terminal[0]=='unknown' and terminal[1] is None
    database=ScriptDatabase(lambda sql,args:('reserved','replacement',{}))
    store=PostgresTraceStore(database)
    with pytest.raises(ValueError,match='STALE_EXECUTION_OWNER'):
        store.finalize(RequestReservation(store,'a'*32,50,['daily'],'old'),None)


def test_completed_early_stop_releases_only_known_unused_capacity():
    database=ScriptDatabase(lambda sql,args:('reserved','owner',{'fingerprint':'digest'}))
    store=PostgresTraceStore(database); reservation=RequestReservation(store,'a'*32,60,['daily'],'owner')
    reservation.dispatch(40)
    store.pending={'trace':{'request_id':'b'*32},'metadata':{'status':'evidence_only'},'summary':{'status':'evidence_only'}}
    store.finalize(reservation,{'trace_id':'b'*32,'status':'evidence_only'})
    refunds=[args for sql,args in database.calls if 'value=value-' in sql]
    assert refunds==[(20,'daily',20)] and reservation.closed


def test_history_and_inspection_scope_trusted_principal_and_bind_filters():
    database=ScriptDatabase(lambda sql,args:None if 'SELECT details' in sql else [])
    store=PostgresTraceStore(database,'user_a')
    store.history(strategy_id="S0'; DROP TABLE",limit=10)
    sql,args=database.calls[-1]
    assert args[0]=='user_a' and "DROP TABLE" not in sql and args[1]=="S0'; DROP TABLE"
    with pytest.raises(KeyError):store.inspection('b'*32)
    assert database.calls[-1][1]==('user_a','b'*32)
    with pytest.raises(ValueError):store.history(cursor='not-a-cursor')
    with pytest.raises(PermissionError):store.get('a'*32,'b'*32)


def test_digest_and_bounded_json_no_credentials_or_raw_question(config):
    value=request_fingerprint(b'{"query":"fictional private question"}')
    assert len(value)==64 and 'fictional' not in value
    assert value==request_fingerprint(b'{ "query" : "fictional private question" }')
    assert value!=request_fingerprint(b'{"query":"different"}')
    with pytest.raises(ValueError):encoded({'x':'x'*(8*1024**2)})
    with pytest.raises(ValueError):encoded({'x':float('nan')})


def test_staging_uses_existing_engine_privacy_and_ranking(tmp_path):
    from ..api.service import QueryService
    from ..api.schemas import QueryRequest
    from ..api.dependencies import ResourceRegistry
    from ..monitoring.storage import SQLiteTraceStore
    from .test_api import resources
    body=QueryRequest(query='alpha synthetic question',strategy_id='S0',fixed_k=20)
    store=PostgresTraceStore(Mock())
    actual=QueryService(ResourceRegistry({'local':resources()}),store).execute(body)
    expected=QueryService(ResourceRegistry({'local':resources()}),SQLiteTraceStore(tmp_path/'fixture.sqlite3')).execute(body)
    assert actual.candidates==expected.candidates and actual.usage['logical_spent']==20
    text=encoded(store.pending)
    assert 'alpha synthetic question' not in text and 'private-document-body-fixture' not in text
    assert store.pending['metadata']['logical_spent']==20


def test_migration_is_owner_only_scoped_without_runtime_ddl():
    sql=(Path(__file__).parents[1]/'monitoring/001_neon.sql').read_text()
    assert "current_database() <> 'neondb'" in sql and "current_user <> 'neondb_owner'" in sql
    assert 'GRANT ALL' not in sql and ' TO PUBLIC' not in sql
    assert 'REVOKE CREATE ON SCHEMA pooladapt FROM pooladapt_app' in sql
    assert 'DROP TABLE' not in sql and 'DELETE FROM' not in sql


def test_migration_plan_never_opens_postgres_transaction_or_changes_source(tmp_path):
    import hashlib
    from ..monitoring.storage import SQLiteTraceStore
    from ..monitoring.postgres import migrate_sqlite
    from ..cloud.preflight import LiveBudget
    path=tmp_path/'empty-owned.sqlite3'
    SQLiteTraceStore(path)
    LiveBudget(path,{},lambda:None)
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    database=Mock()
    database.transaction.side_effect=AssertionError('Dry run attempted a PostgreSQL transaction')
    plan=migrate_sqlite(path,database,activate=False)
    assert plan['executions']==0 and plan['allowances']==0
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    database.transaction.assert_not_called()


def test_migration_rejects_foreign_sqlite_without_creating_or_mutating_it(tmp_path):
    from ..monitoring.postgres import migrate_sqlite
    path=tmp_path/'missing.sqlite3'
    with pytest.raises(ValueError,match='SOURCE_SNAPSHOT_REQUIRED'):
        migrate_sqlite(path,Mock())
    assert not path.exists()


def run_neon_integration() -> dict:
    """Exercise real SQL in an outer rollback; never retain synthetic test rows."""
    import uuid
    import psycopg
    token=uuid.uuid4().hex
    connection=psycopg.connect(**database_config())
    class Isolated(Postgres):
        @contextmanager
        def transaction(self):
            with connection.transaction():
                yield connection
    database=Isolated()
    store=PostgresTraceStore(database,'test_'+token)
    scopes={token:({'ce_pairs':50,'queries':1},{'ce_pairs':100,'queries':4})}
    identities=[uuid.uuid4().hex for _ in range(3)]
    assertions=0
    try:
        with connection.transaction():
            # Invisible to other connections and unconditionally rolled back.
            connection.execute("INSERT INTO pooladapt.runtime_state VALUES ('authority','{\"active\":true}',clock_timestamp()) ON CONFLICT(name) DO UPDATE SET payload=EXCLUDED.payload")
            first=admission(store,identity=identities[0],scopes=scopes)
            assert isinstance(first,RequestReservation); assertions+=1
            try: admission(store,identity=identities[0],scopes=scopes)
            except ValueError as exc: assert str(exc)=='EXECUTION_OUTCOME_UNKNOWN'; assertions+=1
            else: raise AssertionError('duplicate admitted')
            first.dispatch(10);store.finalize(first,None)
            value=connection.execute('SELECT value FROM pooladapt.allowance WHERE scope=%s AND name=%s',(token,'ce_pairs')).fetchone()[0]
            assert value==50; assertions+=1
            second=admission(store,identity=identities[1],scopes=scopes)
            second.dispatch(20)
            trace_id=uuid.uuid4().hex
            store.pending={'trace':{'request_id':trace_id},'metadata':{'status':'evidence_only'},'summary':{'status':'evidence_only'}}
            store.finalize(second,{'trace_id':trace_id,'status':'evidence_only'})
            assert connection.execute('SELECT value FROM pooladapt.allowance WHERE scope=%s AND name=%s',(token,'ce_pairs')).fetchone()[0]==70; assertions+=1
            recovered=admission(store,identity=identities[1],scopes=scopes)
            assert recovered['trace_id']==trace_id; assertions+=1
            try: admission(store,identity=identities[2],scopes=scopes)
            except ValueError as exc: assert str(exc)=='USER_SPENDING_ALLOWANCE_EXHAUSTED'; assertions+=1
            else: raise AssertionError('overspend admitted')
            assert not connection.execute('SELECT 1 FROM pooladapt.dispatch WHERE scope=%s AND id=%s',(token,identities[2])).fetchone(); assertions+=1
            assert store._details(trace_id)['trace']['request_id']==trace_id; assertions+=1
            try: PostgresTraceStore(database,'other_'+token)._details(trace_id)
            except KeyError: assertions+=1
            else: raise AssertionError('ownership leak')
            assert store.history(limit=1)['items']==[{'status':'evidence_only'}]; assertions+=1
            # Duplicate finalization never refunds a second time.
            store.finalize(second,{'trace_id':trace_id,'status':'evidence_only'})
            assert connection.execute('SELECT value FROM pooladapt.allowance WHERE scope=%s AND name=%s',(token,'ce_pairs')).fetchone()[0]==70; assertions+=1
            raise psycopg.Rollback()
        assert not connection.execute('SELECT 1 FROM pooladapt.executions WHERE principal=%s',(store.principal,)).fetchone(); assertions+=1
        # Independent pooled connections must serialize a shared spending scope.
        from concurrent.futures import ThreadPoolExecutor
        lock_scope=token+'_concurrency'
        def competing_charge():
            with psycopg.connect(**database_config()) as other:
                try:
                    with other.transaction():
                        other.execute("SET LOCAL lock_timeout='200ms'")
                        store.charge(other,lock_scope,{'ce_pairs':50},{'ce_pairs':50})
                except psycopg.errors.LockNotAvailable:
                    return True
            return False
        with connection.transaction():
            store.charge(connection,lock_scope,{'ce_pairs':50},{'ce_pairs':50})
            with ThreadPoolExecutor(max_workers=1) as executor:
                assert executor.submit(competing_charge).result(timeout=20); assertions+=1
            raise psycopg.Rollback()
        assert not connection.execute('SELECT 1 FROM pooladapt.allowance WHERE scope=%s',(lock_scope,)).fetchone(); assertions+=1
        return {'real_postgres_assertions':assertions,'all_test_rows_rolled_back':True,'providers':0,'gpu':0}
    finally:
        connection.close()
