"""F5 missing FiQA DEV resources only: package, offline GPU cache, streaming import.

Importing this module never initializes a neural model. GPU execution is exposed
only by the generated notebook, behind native Linux/T4/environment checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import zipfile


def digest(path: Path) -> str:
    """Hash without loading an archive or model into RAM."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def demand(ok: bool, message: str) -> None:
    """Keep validation active with optimized Python."""
    if not ok:raise ValueError(message)


class Store:
    """Durable query checkpoints; uncertain in-flight neural work fails closed."""
    def __init__(self, path: Path, contract: str) -> None:
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=DELETE');self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (contract TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS records (qid TEXT PRIMARY KEY, embedding TEXT, pool TEXT, scores TEXT NOT NULL, inflight TEXT)')
        row=self.db.execute('SELECT contract FROM metadata').fetchall()
        if not row:self.db.execute('INSERT INTO metadata VALUES (?)',(contract,));self.db.commit()
        else:demand(row==[(contract,)],'Resume contract mismatch')
        demand(not self.db.execute('SELECT qid FROM records WHERE inflight IS NOT NULL').fetchall(),
               'Uncertain in-flight neural call: preserve checkpoint; no automatic replay or redundant inference')

    def get(self, qid: str) -> dict:
        """Hydrate only one query, not the complete CE matrix."""
        row=self.db.execute('SELECT embedding,pool,scores,inflight FROM records WHERE qid=?',(qid,)).fetchone()
        if row is None:
            self.db.execute('INSERT INTO records VALUES (?,NULL,NULL,?,NULL)',(qid,'[]'));self.db.commit()
            return dict(embedding=None,pool=None,scores=[],inflight=None)
        return {k:json.loads(v) if v is not None else None for k,v in zip(('embedding','pool','scores','inflight'),row)}

    def put(self, qid: str, field: str, value: object) -> None:
        """Commit before/after each neural sub-batch, with a column allowlist."""
        demand(field in {'embedding','pool','scores','inflight'},'Unknown checkpoint field')
        self.db.execute('UPDATE records SET '+field+'=? WHERE qid=?',(json.dumps(value,allow_nan=False) if value is not None else None,qid));self.db.commit()

    def complete_call(self, qid: str, field: str, value: object) -> None:
        """Persist returned values and clear the in-flight flag atomically."""
        demand(field in {'embedding','scores'},'Not a neural-result field')
        self.db.execute('UPDATE records SET '+field+'=?,inflight=NULL WHERE qid=?',(json.dumps(value,allow_nan=False),qid));self.db.commit()


def export(store: Store, root: Path, scope: dict, complete: bool) -> Path:
    """One JSONL stream and manifest in one ZIP; no qrels, texts or weights."""
    payload=root/'cache.jsonl'
    with payload.open('w',encoding='utf-8',newline='\n') as f:
        for qid,embedding,pool,scores,inflight in store.db.execute('SELECT * FROM records ORDER BY qid'):
            f.write(json.dumps(dict(query_id=qid,embedding=json.loads(embedding) if embedding else None,
                pool=json.loads(pool) if pool else None,scores=json.loads(scores),inflight=json.loads(inflight) if inflight else None),allow_nan=False,separators=(',',':'))+'\n')
    manifest=dict(format='pooladapt-f5-dev-cache-v1',dataset='fiqa',split='DEV',complete=complete,
        protocol_sha256=scope['protocol_sha256'],contract_sha256=scope['contract_sha256'],
        queries=500,max_ce_pairs=50000,documents_encoded=0,qrels_included=False,query_text_included=False,
        files={'cache.jsonl':dict(bytes=payload.stat().st_size,sha256=digest(payload))})
    target=root/'f5_dev_output.zip';tmp=root/'f5_dev_output.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.write(payload,'cache.jsonl');z.writestr('manifest.json',json.dumps(manifest,sort_keys=True))
    os.replace(tmp,target);payload.unlink()
    (root/'f5_dev_output.sha256.json').write_text(json.dumps(dict(archive_sha256=digest(target),bytes=target.stat().st_size)),encoding='utf-8')
    return target


def run(input_dir: Path, work: Path) -> None:
    """Native Kaggle Run All: 500 DEV queries, <=500 encodings, <=50k CE pairs."""
    demand(sys.platform.startswith('linux') and Path('/kaggle/working').is_dir(),'Native Kaggle only; local inference forbidden')
    scope=json.loads((input_dir/'scope_manifest.json').read_text(encoding='utf-8'))
    demand(scope['dataset']=='fiqa' and scope['split']=='DEV' and scope['queries']==500,'F5 scope')
    for name,row in scope['inputs'].items():demand(digest(input_dir/name)==row['sha256'],'Input checksum '+name)
    work.mkdir(parents=True,exist_ok=True)
    # Small input was already safely extracted by notebook bootstrap.
    sys.path.insert(0,str(work/'input'))
    # Original transport validates original archive and all member hashes.
    # Bootstrap copies only trusted transport/common from checksum-bound resource ZIP.
    from f1.transport import extract
    extract(input_dir/'fiqa_router_resources.bin',work/'resources',scope['inputs']['fiqa_router_resources.bin']['sha256'])
    sys.path.insert(0,str(work/'resources'/'code'));sys.path.insert(0,str(work/'resources'/'deps'))
    import f1
    f1.__path__=[str(work/'resources'/'code'/'f1')]
    from f1.gpu import offline,environment,Backend
    offline()
    config=scope['backend_config'];environment(config,work)
    rows=json.loads((work/'input'/'dev_queries.json').read_text(encoding='utf-8'))
    demand(len(rows)==500 and [r['query_id'] for r in rows]==scope['query_ids'],'Exact frozen DEV cohort')
    backend=Backend(work/'resources'/'resource',config)
    store=Store(work/'checkpoint.sqlite3',scope['contract_sha256'])
    demand(not ({r[0] for r in store.db.execute('SELECT qid FROM records')}-set(scope['query_ids'])),'Foreign checkpoint queries')
    from f1.frozen_core import fuse_ranked_lists
    import numpy as np
    started=time.monotonic();complete=False
    try:
        for i,row in enumerate(rows):
            q,query=row['query_id'],row['query'];state=store.get(q)
            if state['embedding'] is None:
                store.put(q,'inflight',{'kind':'query_embedding','count':1})
                vector=backend.encode_queries([query])[0].tolist();store.complete_call(q,'embedding',vector);state['embedding']=vector
            if state['pool'] is None:
                sparse=backend.bm25.retrieve(query,100);dense=backend.dense_batch(np.asarray([state['embedding']],dtype=np.float32))[0]
                bm={r['id']:r for r in sparse};de={r['id']:r for r in dense}
                pool=fuse_ranked_lists({'bm25':sparse,'dense':dense},top_n=100,k=60)
                for x in pool:
                    for label,source in [('bm25',bm),('dense',de)]:
                        x[label+'_rank']=source.get(x['id'],{}).get('rank');x[label+'_score']=source.get(x['id'],{}).get('score')
                demand(len(pool)==len({x['id'] for x in pool})==100,'Pool count')
                store.put(q,'pool',pool);state['pool']=pool
            pool=state['pool'];scores=state['scores']
            while len(scores)<100:
                if time.monotonic()-started>config['session_seconds']-config['export_reserve_seconds']:
                    print('Session reserve reached; resume same checkpoint in next free session');return
                stop=min(100,len(scores)+config['ce_batch_size']);batch=pool[len(scores):stop]
                store.put(q,'inflight',dict(kind='ce',start=len(scores),count=len(batch)))
                values=backend.score([(query,str(backend.corpus[x['id']]['text'])) for x in batch])
                demand(values.shape==(len(batch),) and np.isfinite(values).all(),'CE return schema')
                scores+=values.astype(float).tolist();store.complete_call(q,'scores',scores)
            if (i+1)%25==0:export(store,work,scope,False);print('Completed DEV',i+1,'/500',flush=True)
        complete=True
    finally:
        export(store,work,scope,complete)
        print('Physical calls this process:',dict(query_embeddings=backend.query_encoder_count,ce_pairs=backend.ce_pairs,document_encodings=backend.document_encoder_calls))
        store.db.close()


def import_output(path: Path, expected_sha: str, destination: Path) -> dict:
    """Stream verified DEV output; retain only the original archive and receipt.

    This performs no model inference and never changes expected checksums.
    """
    from . import f5 as c
    from .common import atomic,read,require,identity
    import numpy as np
    m=c.check_freeze();scope=read(c.OUT/'kaggle/input_upload/scope_manifest.json')
    require(identity({key:value for key,value in scope.items() if key!='contract_sha256'})==scope['contract_sha256'],'Input scope identity')
    corpus_ids=read(c.ROOT/'results/cross_domain/fiqa_cache_complete/cache/document_ids.json')
    require(identity(corpus_ids)==scope['backend_config']['document_order_sha256'],'Registered corpus identity')
    corpus_set=set(corpus_ids)
    require(digest(path)==expected_sha,'Downloaded archive SHA mismatch')
    require(not destination.exists(),'New empty import destination required')
    seen=set();count=0
    with zipfile.ZipFile(path) as z:
        require(set(z.namelist())=={'cache.jsonl','manifest.json'} and len(z.namelist())==2,'Unexpected/duplicate output members')
        require(z.getinfo('manifest.json').file_size<1024**2 and z.getinfo('cache.jsonl').file_size<64*1024**2,'Output size bound')
        meta=json.loads(z.read('manifest.json'))
        require(meta['format']=='pooladapt-f5-dev-cache-v1' and meta['dataset']=='fiqa' and meta['split']=='DEV' and meta['complete'] is True,'Incomplete/wrong output')
        require(meta.get('documents_encoded')==0 and meta.get('qrels_included') is False and meta.get('query_text_included') is False,'Output scope declaration')
        require(meta['protocol_sha256']==m['protocol_sha256'] and meta['contract_sha256']==scope['contract_sha256'],'Output contract mismatch')
        h=hashlib.sha256();size=0
        with z.open('cache.jsonl') as f:
            for line in f:
                require(len(line)<1024**2,'Oversized cache row');h.update(line);size+=len(line);r=json.loads(line);q=r['query_id']
                require(q in scope['query_ids'] and q not in seen and r['inflight'] is None,'Foreign/duplicate/in-flight query');seen.add(q)
                v=np.asarray(r['embedding']);scores=np.asarray(r['scores']);pool=r['pool']
                require(v.shape==(384,) and np.isfinite(v).all() and abs(np.linalg.norm(v)-1)<1e-5,'Query vector')
                require(scores.shape==(100,) and np.isfinite(scores).all(),'CE complete100')
                require({x['id'] for x in pool}<=corpus_set,'Unknown corpus document')
                from ..src.cache_adapter import Candidate,validate_pool
                validate_pool([Candidate(x['id'],i+1,float(x['rrf_score']),x['bm25_rank'],x['dense_rank']) for i,x in enumerate(pool)])
                count+=100
        require(seen==set(scope['query_ids']) and count==50000,'Incomplete DEV output')
        require(h.hexdigest()==meta['files']['cache.jsonl']['sha256'] and size==meta['files']['cache.jsonl']['bytes'],'Payload SHA/size mismatch')
    destination.mkdir(parents=True)
    receipt=dict(status='VERIFIED_READY_FOR_FROZEN_LOCAL_EVALUATION',archive_path=str(path.resolve()),archive_sha256=expected_sha,queries=len(seen),ce_pairs=count,protocol_sha256=m['protocol_sha256'])
    atomic(destination/'import_receipt.json',receipt)
    return receipt


def build() -> dict:
    """Prepare the only missing cohort; reuse original resources via a hard link."""
    from . import f5 as c
    from .common import atomic,identity,read,require,sha
    from .cohort import extract_queries
    from .transport import archive
    m=c.check_freeze();root=c.OUT/'kaggle';upload=root/'input_upload';upload.mkdir(parents=True,exist_ok=True)
    resource=c.ROOT/'results/pooladapt_router/fiqa/f1/final_upload_v1/fiqa_router_resources.bin'
    old=read(resource.parent/'input_manifest.json');expected=old['inputs'][resource.name]['sha256']
    require(sha(resource)==expected,'Original resource archive checksum mismatch')
    linked=upload/resource.name
    if not linked.exists():os.link(resource,linked)
    require(os.path.samefile(resource,linked),'Reuse must be a hard link, not a duplicate cache')
    rows=extract_queries(c.ROOT/'data/fiqa/queries.jsonl',m['protocol']['cohorts']['fiqa'])
    config=read(c.ROOT/'results/pooladapt_router/fiqa/f1/frozen_experiment_protocol.json')
    for key in ['action_space','feature_schemas','learning_curve','lambda_grid','budget_caps','soft_target_temperature','qrels_sha256','source_policy_identity']:
        config.pop(key,None)
    config.update(phase='F5',split='DEV',queries=500,max_new_query_embeddings=500,max_new_ce_pairs=50000,
        query_order_sha256=identity([r['query_id'] for r in rows]),queries_sha256=identity(rows),
        governance=dict(free_only=True,qrels_local=True,router_training=False,corpus_encoding=False,cloud_execution_authorized=False))
    with tempfile.TemporaryDirectory(prefix='pooladapt_f5_package_') as tmp:
        t=Path(tmp);(t/'dev_queries.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
        archive(upload/'f5_dev_input.bin',{'dev_queries.json':t/'dev_queries.json','f5_kaggle.py':Path(__file__)},
                dict(format='pooladapt-f5-private-dev-input-v1',split='DEV',queries=500,qrels_included=False))
    # Merge the transport receipt into the single scope manifest.
    (upload/'f5_dev_input.sha256.json').unlink()
    scope=dict(format='pooladapt-f5-execution-scope-v1',status='PREPARED_NOT_UPLOADED_NOT_EXECUTED',
        dataset='fiqa',split='DEV',queries=500,query_ids=[r['query_id'] for r in rows],protocol_sha256=m['protocol_sha256'],
        backend_config=config,limits=dict(query_encodings=500,ce_pairs=50000,corpus_encodings=0,training=0,external_llm_calls=0,paid_compute=False),
        transfer='Private DEV query text500 only plus existing corpus/model resource; qrels stay local; no TEST or TRAIN query payload',
        resource_reuse='Byte-identical original F1 resources via NTFS hard link; original code/protocol are inert except reused GPU/transport/core helpers; old TRAIN launcher and authorization never invoked',
        resume='Copy checkpoint.sqlite3 from previous output to /kaggle/working/f5/checkpoint.sqlite3 before Run All. Unknown in-flight work blocks automatically, never repeats.',
        inputs={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (linked,upload/'f5_dev_input.bin')})
    scope['contract_sha256']=identity(scope);atomic(upload/'scope_manifest.json',scope)
    # Trusted bootstrap validates every member hash before importing any uploaded code.
    code='''from pathlib import Path
import hashlib,json,zipfile,sys,stat
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
matches=list(Path('/kaggle/input').rglob('scope_manifest.json'))
assert len(matches)==1,'Attach exactly the private F5 input dataset'
source=matches[0].parent
assert sha(matches[0])=='SCOPE_SHA','Scope checksum mismatch'
scope=json.loads(matches[0].read_text())
for name,row in scope['inputs'].items():assert sha(source/name)==row['sha256'],name
work=Path('/kaggle/working/f5'); target=work/'input';target.mkdir(parents=True,exist_ok=True)
def extract_selected(path,dest,allowed):
    with zipfile.ZipFile(path) as z:
        names=z.namelist();assert len(names)==len(set(names))
        manifest=json.loads(z.read('manifest.json'))
        assert set(names)==set(manifest['files'])|{'manifest.json'}
        for name in allowed:
            p=Path(name);assert not p.is_absolute() and '..' not in p.parts and '\\\\' not in name and ':' not in name
            info=z.getinfo(name);assert not stat.S_ISLNK(info.external_attr>>16)
            out=dest/name;out.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256();count=0
            with z.open(name) as src,out.open('wb') as dst:
                for b in iter(lambda:src.read(1048576),b''):dst.write(b);h.update(b);count+=len(b)
            row=manifest['files'][name];assert h.hexdigest()==row['sha256'] and count==row['bytes']
extract_selected(source/'f5_dev_input.bin',target,{'dev_queries.json','f5_kaggle.py'})
extract_selected(source/'fiqa_router_resources.bin',target,{'code/f1/__init__.py','code/f1/transport.py','code/f1/common.py'})
sys.path.insert(0,str(target));sys.path.insert(0,str(target/'code'))
import f5_kaggle
f5_kaggle.run(source,work)
'''.replace('SCOPE_SHA',sha(upload/'scope_manifest.json'))
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),
        cells=[dict(cell_type='markdown',metadata={},source=['# F5 FiQA DEV — private, free T4 GPU0, Internet OFF\n','500 DEV queries; no qrels/TEST/training/corpus encoding. Review execution guide before Run All.']),
               dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))])
    atomic(root/'f5_dev_cache.ipynb',notebook)
    guide='''# F5 — Hướng dẫn Kaggle (CHỈ CHUẨN BỊ, chưa upload/chạy)

Upload riêng tư đúng ba file trong `input_upload/`: `fiqa_router_resources.bin`, `f5_dev_input.bin`, `scope_manifest.json`. Tạo một Kaggle Dataset private, gắn vào notebook `f5_dev_cache.ipynb`. File resources là hard link byte-identical tới tài nguyên F1 có sẵn, không phải cache bản sao mới; không chỉnh sửa file này. Không upload qrels hoặc các archive queries/qrels TRAIN cũ.

Chọn GPU Tesla T4 miễn phí, chỉ GPU0; Internet OFF. Dùng image Python3.13 và đúng versions trong scope_manifest.json. Guard sẽ dừng nếu image không khớp, không cài dependency và không dùng CPU fallback. Chủ sở hữu kiểm tra quota/free trước khi tự Run All; gói chuẩn bị này không cấp quyền cloud/upload và không tự chạy. Không có bước Modal/LLM.

Một Run All xử lý toàn bộ500 DEV: encode tối đa500 query; BM25+dense100/RRF60; tái sử dụng57.638 corpus vectors; CE raw-logit FP32 tối đa50.000 cặp, batch8, query+corpus text (không title). SciFact không chạy lại vì đủ16.200 cache local. Không lặp5.500 TRAIN; không huấn luyện router; không encode corpus. Không claim GPU/CPU bitwise parity hoặc E2E speedup. Selector timing đo riêng local từ cache.

Checkpoint `checkpoint.sqlite3` commit từng sub-batch; export `f5_dev_output.zip` và `.sha256.json` mỗi25 query/cuối session. Khi resume, tải checkpoint từ output cũ và đặt tại `/kaggle/working/f5/checkpoint.sqlite3` trước Run All với nguyên scope/input. Các query/scores đã commit được bỏ qua, không CE lặp. Nếu crash giữa call và commit, inflight còn lại sẽ chặn; giữ checkpoint và điều tra, không xóa flag để tự chạy lại. Checkpoint được xuất bởi Kaggle Save Version output, ZIP cuối phục vụ import. Không thể bảo đảm khôi phục điểm chưa từng được ghi xuống đĩa.

Sau khi Run All hoàn thành, tải ZIP và checksum về máy. Từ root repo chạy:

```powershell
.\\.f4-env\\Scripts\\python.exe -B -m improvement.pooladapt_router.fiqa.f5_kaggle import --archive <download.zip> --sha256 <archive_sha256_từ_receipt> --destination results/pooladapt_router/fiqa/f5/imports/dev_v1
```

Importer stream checksum archive+member, exact500 IDs×100 CE, poolRRF60, vector384/L2 và protocol. Không sửa checksum kỳ vọng. Importer chỉ xác minh/ghi receipt, không chạy model. Phần còn lại sau khi có cache: replay selectors cố định trên FiQA DEV, ablation, cập nhật bốn primary/families Holm, đánh giá chéo dataset và quyết định F5. Không coi báo cáo local hiện tại là hoàn tất FiQA/F5 validation; không F6 hay tích hợp agentic tự động.
'''
    (root/'README_vi.md').write_text(guide,encoding='utf-8')
    return scope


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['build','import']);p.add_argument('--archive',type=Path);p.add_argument('--sha256');p.add_argument('--destination',type=Path);a=p.parse_args()
    if a.command=='build':print(json.dumps(dict(status=build()['status'])))
    else:
        demand(a.archive is not None and bool(a.sha256) and a.destination is not None,'Import arguments required')
        print(json.dumps(import_output(a.archive,a.sha256,a.destination)))
