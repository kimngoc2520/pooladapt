"""Create a dedicated proxy credential without printing it or touching other apps."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
CONNECTION = ROOT/'results/improvement_3/ag5/ag5_3b_modal/private/connection.json'


def load_connection() -> None:
    """Populate process-only server credentials from the private ignored file."""
    data = json.loads(CONNECTION.read_text())
    for key in ('POOLADAPT_BACKEND_URL', 'POOLADAPT_MODAL_KEY', 'POOLADAPT_MODAL_SECRET'):
        os.environ[key] = data[key]


def main() -> None:
    """Accept an actual endpoint, then create exactly one labelled proxy token."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint')
    parser.add_argument('--neon', choices=('audit','plan','import','verify','test','profile','rehearse','timings','research'),
                        help='CPU-only scoped Neon operations; import requires deployed Neon-only source.')
    args = parser.parse_args()
    if args.neon:
        neon_operation(args.neon)
        return
    if not args.endpoint:
        parser.error('--endpoint or --neon is required')
    url = urlparse(args.endpoint)
    if url.scheme != 'https' or not url.hostname or not url.hostname.endswith('.modal.run') or url.path not in ('', '/') or url.username or url.query or url.fragment:
        raise ValueError('MODAL_ENDPOINT_INVALID')
    if CONNECTION.exists():
        raise ValueError('CONNECTION_ALREADY_EXISTS_NO_TOKEN_ROTATION')
    import modal
    ws = modal.Workspace.from_context(); ws.hydrate()
    if ws.name != 'mth1805':
        raise ValueError('MODAL_WORKSPACE_MISMATCH')
    CONNECTION.parent.mkdir(parents=True, exist_ok=True)
    token = ws.proxy_tokens.create(name='pooladapt-api-ag5-3b')
    ws.proxy_tokens.allow(token.token_id, 'main')
    data = {'POOLADAPT_BACKEND_URL': args.endpoint.rstrip('/'),
            'POOLADAPT_MODAL_KEY': token.token_id, 'POOLADAPT_MODAL_SECRET': token.token_secret}
    fd = os.open(CONNECTION, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as handle:
        json.dump(data, handle)
    print('PoolAdapt proxy connection stored privately; credential values omitted.')


def neon_operation(operation: str) -> None:
    """Use the existing Secret inside a bounded CPU sandbox on the exact existing app.

    Secret values never leave Modal. Volumes are mounted read-only. Import is only
    permitted after the new fail-closed Neon deployment has replaced v10.
    """
    import modal
    import subprocess
    import sys
    os.environ['MODAL_PROFILE'] = 'mth1805'
    os.environ['MODAL_ENVIRONMENT'] = 'main'
    from .modal_app import SOURCE_SHA256, source_files
    app = modal.App.lookup('pooladapt-api',environment_name='main',create_if_missing=False)
    if app.app_id != 'ap-qisH1aGRACwUoReHFU2bHm':
        raise ValueError('MODAL_APP_IDENTITY_MISMATCH')
    if operation == 'import':
        from .redeploy import target
        rows = json.loads(subprocess.check_output([sys.executable,'-m','modal','--profile','mth1805',
            'app','list','--env','main','--json'],text=True))
        target(rows,app.app_id)
        load_connection()
        import urllib.request
        url = os.environ['POOLADAPT_BACKEND_URL'].replace('--pooladapt-api-backend.','--pooladapt-api-history.')
        request = urllib.request.Request(url+'/cloud/storage',headers={
            'Modal-Key':os.environ['POOLADAPT_MODAL_KEY'],'Modal-Secret':os.environ['POOLADAPT_MODAL_SECRET']})
        with urllib.request.urlopen(request,timeout=60) as response:
            identity = json.load(response)
        if identity != {'source_sha256':SOURCE_SHA256,'backend':'neon','principal':'pooladapt-owner','gpu':False}:
            raise ValueError('DEPLOYED_NEON_ONLY_SOURCE_REQUIRED')
    image = modal.Image.debian_slim(python_version='3.11').pip_install(
        'psycopg[binary]==3.3.3','pydantic==2.12.5','numpy==2.2.6','pyyaml==6.0.3','pytest==8.3.5')
    for path in source_files(ROOT):
        image = image.add_local_file(path,'/app/'+path.relative_to(ROOT).as_posix())
    if operation == 'research':
        path = ROOT/'results/improvement_3/f76.json'
        if path.stat().st_size>512*1024:raise ValueError('RESEARCH_SNAPSHOT_TOO_LARGE')
        image = image.add_local_file(path,'/app/results/improvement_3/f76.json')
    if operation == 'test':
        for name in ('__init__.py','test_postgres.py'):
            path = ROOT/'improvement/improvement_3/tests'/name
            image = image.add_local_file(path,'/app/'+path.relative_to(ROOT).as_posix())
    code = '''
import json,time,pathlib,sqlite3,statistics,os
from improvement.improvement_3.monitoring.postgres import Postgres,migrate_sqlite,database_config
operation=os.environ['POOLADAPT_NEON_OPERATION']
database=Postgres()
try:
 if operation=='audit':
  import psycopg
  start=time.perf_counter_ns()
  with psycopg.connect(**database_config()) as db:
   print(json.dumps({'connection_ms':(time.perf_counter_ns()-start)/1e6,'tls_client_verified':db.pgconn.ssl_in_use,
    'identity':db.execute("SELECT current_database(),current_user,has_schema_privilege(current_user,'pooladapt','USAGE'),has_schema_privilege(current_user,'pooladapt','CREATE')").fetchone(),
    'tables':db.execute("SELECT tablename FROM pg_tables WHERE schemaname='pooladapt'").fetchall()}))
 elif operation in ('timings','research'):
  database.verify()
  if operation=='timings':
   with database.transaction() as db:
    row=db.execute("SELECT payload FROM pooladapt.runtime_state WHERE name='f76_timings'").fetchone()
   print(json.dumps({'rows':row[0] if row else []}))
  else:
   value=json.loads(pathlib.Path('/app/results/improvement_3/f76.json').read_text())
   research=value['research']
   assert research['source_revision']==os.environ['POOLADAPT_SOURCE_SHA256']
   # Import only this public numerical projection, never local private evidence.
   assert set(research)<= {'source_revision','calibration','items','policy'}
   text=json.dumps({'research':research},allow_nan=False)
   with database.transaction() as db:
    db.execute("INSERT INTO pooladapt.runtime_state(name,payload) VALUES ('f76_research',%s::jsonb) ON CONFLICT(name) DO UPDATE SET payload=EXCLUDED.payload,updated_at=clock_timestamp()",(text,))
   print(json.dumps({'research_snapshot_published':True,'items':len(research.get('items',[])),'gpu':0}))
 elif operation=='profile':
  import tempfile
  temporary=tempfile.TemporaryDirectory()
  path=pathlib.Path(temporary.name)/'probe.sqlite3'
  records=[]
  try:
   db=sqlite3.connect(path)
   db.execute('CREATE TABLE allowance(name TEXT PRIMARY KEY,value INTEGER)')
   db.execute("INSERT INTO allowance VALUES ('fictional',0)");db.commit()
   for _ in range(3):
    row={}
    start=time.perf_counter_ns();db.execute('BEGIN IMMEDIATE');row['begin_lock_ms']=(time.perf_counter_ns()-start)/1e6
    start=time.perf_counter_ns();db.execute("UPDATE allowance SET value=value+1 WHERE name='fictional'");row['sql_ms']=(time.perf_counter_ns()-start)/1e6
    start=time.perf_counter_ns();db.commit();row['sqlite_commit_ms']=(time.perf_counter_ns()-start)/1e6
    records.append(row)
   db.close()
   print(json.dumps({'isolated_cpu_storage_probe':records,'volume_commit':'not measured by CPU filesystem probe; use request Server-Timing',
    'historical_files_modified':False,'gpu':0}))
  finally:
   temporary.cleanup()
 elif operation=='rehearse':
  import psycopg
  from contextlib import contextmanager
  database.verify()
  with psycopg.connect(**database_config()) as connection:
   class Isolated(Postgres):
    @contextmanager
    def transaction(self):
     with connection.transaction():
      yield connection
   before=connection.execute('SELECT count(*) FROM pooladapt.executions').fetchone()[0]
   with connection.transaction():
    manifest=migrate_sqlite(pathlib.Path('/runtime/traces.sqlite3'),Isolated(),activate=True)
    print(json.dumps({'rollback_rehearsal':manifest}))
    raise psycopg.Rollback()
   assert connection.execute('SELECT count(*) FROM pooladapt.executions').fetchone()[0]==before
   print(json.dumps({'migration_rehearsal_rolled_back':True}))
 elif operation=='test':
  database.verify()
  from improvement.improvement_3.tests.test_postgres import run_neon_integration
  print(json.dumps(run_neon_integration()))
 elif operation in ('plan','import'):
  database.verify()
  print(json.dumps(migrate_sqlite(pathlib.Path('/runtime/traces.sqlite3'),database,activate=operation=='import')))
 else:
  database.verify()
  samples=[]
  for _ in range(5):
   start=time.perf_counter_ns()
   with database.transaction() as db:
    db.execute('SELECT 1').fetchone()
   samples.append((time.perf_counter_ns()-start)/1e6)
  with database.transaction() as db:
   rows=db.execute("SELECT count(*),avg(pg_column_size(details)),sum(pg_column_size(details)) FROM pooladapt.executions").fetchone()
   state=db.execute("SELECT payload FROM pooladapt.runtime_state WHERE name='authority'").fetchone()
   campaign=db.execute("SELECT scope,name,value::text FROM pooladapt.allowance WHERE scope IN (SELECT DISTINCT jsonb_array_elements_text(scopes) FROM pooladapt.executions WHERE strategy='SAGE_CALIBRATION') ORDER BY scope,name").fetchall()
  print(json.dumps({'warm_transactions_ms':samples,'execution_count':rows[0],'average_details_bytes':float(rows[1] or 0),
   'total_details_bytes':int(rows[2] or 0),'cutover_active':bool(state and state[0].get('active')),'timings':database.stats,'calibration_campaign_allowances':campaign}))
except Exception as exc:
 import re
 code=str(exc) if re.fullmatch('[A-Z_]{1,100}',str(exc)) else None
 print(json.dumps({'error_type':type(exc).__name__,'safe_code':code,'safe_status':'NEON_OPERATION_FAILED; no inference or automatic retry'}))
 raise SystemExit(1)
'''
    sandbox = modal.Sandbox.create('python','-c',code,app=app,image=image,workdir='/app',
        env={'POOLADAPT_NEON_OPERATION':operation,'POOLADAPT_SOURCE_SHA256':SOURCE_SHA256},
        secrets=[modal.Secret.from_name('pooladapt-neon',environment_name='main',required_keys=['POOLADAPT_DATABASE_URL'])],
        volumes={'/runtime':modal.Volume.from_name('pooladapt-runtime',environment_name='main').with_mount_options(read_only=True)},
        cpu=(0.25,0.25),memory=512,timeout=180)
    try:
        print(sandbox.stdout.read())
        sandbox.wait()
        if sandbox.returncode:
            raise ValueError('CPU_NEON_OPERATION_FAILED')
    finally:
        sandbox.terminate()


if __name__ == '__main__':
    main()
