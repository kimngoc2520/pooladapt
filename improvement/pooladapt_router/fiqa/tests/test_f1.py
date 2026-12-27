"""Bounded synthetic tests only: 128 fake documents, three fake queries, no models."""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import zipfile
import numpy as np
import pytest
from improvement.pooladapt_router.fiqa import frozen_core as f
from improvement.pooladapt_router.fiqa import engine
from improvement.pooladapt_router.fiqa.common import read,atomic,identity,sha
from improvement.pooladapt_router.fiqa.cohort import extract_queries,train_qrels,nested_subsets
from improvement.pooladapt_router.fiqa.checkpoints import Store
from improvement.pooladapt_router.fiqa.transport import archive,extract,safe
from improvement.pooladapt_router.fiqa.verify import verify
from improvement.pooladapt_router.fiqa.import_fiqa_router_output import import_output
from improvement.pooladapt_router.fiqa.launch import discover


@pytest.mark.parametrize('seconds,valid',[(-1,False),(0,True),(1,True),(604799,True),(604800,False),(604801,False)])
def test_seven_day_authorization_window(seconds: int,valid: bool) -> None:
    from datetime import datetime,timedelta,timezone
    from improvement.pooladapt_router.fiqa.common import validate_authorization
    start=datetime(2026,12,20,tzinfo=timezone.utc); end=start+timedelta(days=7)
    receipt=dict(approved=True,status='OWNER_APPROVED_FREE_ONLY',activated_utc=start.isoformat(),expires_utc=end.isoformat(),expires=end.isoformat(),validity_days=7,
        limits=dict(train_queries=5500,train_qrel_rows=14166,max_unique_ce_pairs=550000,internal_batches=110,free_only=True,checkpoint_continuation=True,
            dev_test_access=False,router_training=False,paid_compute=False,modal=False,external_llm_calls=False))
    if valid: validate_authorization(receipt,start+timedelta(seconds=seconds))
    else:
        with pytest.raises(ValueError,match='window'): validate_authorization(receipt,start+timedelta(seconds=seconds))
    receipt['limits']['paid_compute']=True
    with pytest.raises(ValueError): validate_authorization(receipt,start)


def test_missing_and_invalid_authorization_rejected() -> None:
    from improvement.pooladapt_router.fiqa.common import validate_authorization
    with pytest.raises(ValueError,match='not active'): validate_authorization(dict(approved=False))


def test_expired_start_and_resume_stop_before_resource_access(tmp_path: Path) -> None:
    from datetime import datetime,timedelta,timezone
    from improvement.pooladapt_router.fiqa.launch import launch
    inputs=tmp_path/'inputs'; inputs.mkdir(); config=inputs/'execution_config.json'; atomic(config,dict(phase='F1'))
    manifest=inputs/'input_manifest.json'; atomic(manifest,dict(config_sha256=sha(config)))
    start=datetime.now(timezone.utc)-timedelta(days=8); end=start+timedelta(days=7)
    atomic(inputs/'execution_receipt.json',dict(approved=True,status='OWNER_APPROVED_FREE_ONLY',activated_utc=start.isoformat(),expires_utc=end.isoformat(),expires=end.isoformat(),validity_days=7))
    work=tmp_path/'work'
    with pytest.raises(ValueError,match='window'): launch(inputs,work,sha(manifest),'unused')
    assert not work.exists()
    work.mkdir(); checkpoint=work/'checkpoint'; checkpoint.mkdir(); sentinel=checkpoint/'preserved'; sentinel.write_text('keep')
    with pytest.raises(ValueError,match='window'): launch(inputs,work,sha(manifest),'unused')
    assert sentinel.read_text()=='keep'


class FakeBackend:
    """Deterministic synthetic matrices/scores, no neural dependency import."""
    def __init__(self,interrupt: bool=False) -> None:
        self.ids=[str(i) for i in range(128)]; self.mapping={d:i for i,d in enumerate(self.ids)}
        self.corpus={d:dict(title='Title '+d,text='Synthetic finance token'+str(int(d)%11)+' '+d) for d in self.ids}
        rng=np.random.default_rng(25); self.vectors=rng.normal(size=(128,384)).astype(np.float32)
        self.vectors/=np.linalg.norm(self.vectors,axis=1,keepdims=True)
        self.bm25=f.BM25Retriever(self.corpus); self.document_encoder_calls=0; self.query_encoder_count=0; self.ce_pairs=0; self.interrupt=interrupt

    def encode_queries(self,texts: list[str]) -> np.ndarray:
        self.query_encoder_count+=len(texts); rows=[]
        for text in texts:
            rng=np.random.default_rng(sum(text.encode())); row=rng.normal(size=384).astype(np.float32); rows.append(row/np.linalg.norm(row))
        return np.vstack(rows)

    def dense_batch(self,vectors: np.ndarray) -> list:
        return [[dict(id=self.ids[j],score=float(row[j]),rank=i+1) for i,j in enumerate(sorted(range(128),key=lambda j:(-row[j],self.ids[j]))[:100])] for row in vectors@self.vectors.T]

    def score(self,pairs: list) -> np.ndarray:
        self.ce_pairs+=len(pairs)
        if self.interrupt: self.interrupt=False; signal.raise_signal(signal.SIGINT)
        return np.array([sum((q+' '+text).encode())%157/157 for q,text in pairs],dtype=np.float32)


def fixture(root: Path) -> tuple:
    """Create a separate clearly marked fixture contract."""
    root.mkdir(parents=True,exist_ok=True); qp=root/'train_queries.json'; rp=root/'train_qrels.tsv'
    ids=['fake0','fake1','fake2']; atomic(qp,[dict(query_id=q,query='Synthetic finance '+str(i)) for i,q in enumerate(ids)])
    rp.write_text('query-id\tcorpus-id\tscore\n'+''.join(f'{q}\t{i}\t1\n' for i,q in enumerate(ids)),encoding='utf-8')
    config=dict(queries=3,query_order_sha256=identity(ids),queries_sha256=sha(qp),qrels_sha256=sha(rp),internal_batch_queries=2,
        ce_batch_size=8,session_seconds=3600,export_reserve_seconds=30,checkpoint_every_batches=1,
        lambda_grid=[0,.01,.025,.05,.1],budget_caps=[10,20,50],soft_target_temperature=.1,bootstrap=dict(seed=5401,resamples=100))
    cp=root/'execution_config.json'; atomic(cp,config); cohort=root/'train_cohort_manifest.json'; atomic(cohort,dict(query_order=ids))
    contract=dict(dataset='SYNTHETIC_FIXTURE_ONLY',queries=3,config_sha256=sha(cp)); mp=root/'input_manifest.json'
    atomic(mp,dict(contract=contract,config_sha256=sha(cp),cohort_sha256=sha(cohort)))
    receipt=dict(approved=True,contract=contract,input_manifest_sha256=sha(mp),status='FIXTURE_ONLY_NOT_CLOUD_APPROVAL')
    return qp,rp,config,contract,receipt,ids,mp,cp,cohort


def test_train_filter_never_decodes_excluded_text(tmp_path: Path) -> None:
    p=tmp_path/'queries.jsonl'; p.write_bytes(b'{"_id":"excluded", "text": INVALID_NOT_JSON}\n{"_id":"train", "text":"authorized"}\n')
    assert extract_queries(p,['train'])==[dict(query_id='train',query='authorized')]
    with pytest.raises(ValueError,match='Missing'): extract_queries(p,['missing'])
    p.write_text('{"_id":"train","text":"x"}\n{"_id":"train","text":"y"}\n')
    with pytest.raises(ValueError,match='Duplicate'): extract_queries(p,['train'])


@pytest.mark.parametrize('body',['q\tmissing\t1\n','q\t1\tnan\n','q\t1\t0\n','q\t1\t1\nq\t1\t1\n'])
def test_qrel_rejects_invalid(tmp_path: Path,body: str) -> None:
    p=tmp_path/'train.tsv'; p.write_text('query-id\tcorpus-id\tscore\n'+body)
    with pytest.raises(ValueError): train_qrels(p,{'1'})
    with pytest.raises(ValueError,match='TRAIN'): train_qrels(tmp_path/'test.tsv',{'1'})


def test_nested_id_subsets() -> None:
    subsets=nested_subsets([str(i) for i in range(30)],[5,10,30],[5401,5402,5403])
    assert subsets==nested_subsets([str(i) for i in range(30)],[5,10,30],[5401,5402,5403])
    for seed,data in subsets.items(): assert data['5']['query_ids']==data['10']['query_ids'][:5] and set(data['30']['query_ids'])==set(map(str,range(30)))


def test_full_fixture_resume_import(tmp_path: Path) -> None:
    qp,rp,config,contract,receipt,ids,mp,cp,cohort=fixture(tmp_path/'input'); checkpoint=tmp_path/'cache'; output=tmp_path/'full.bin'
    backend=FakeBackend(); result=engine.run(tmp_path,qp,rp,config,checkpoint,output,contract,receipt,backend)
    assert result['status']=='COMPLETE' and backend.ce_pairs==300 and backend.query_encoder_count==3 and backend.document_encoder_calls==0
    counts=verify(checkpoint,config,ids,True); assert counts['successful_ce_pairs']==300
    second=FakeBackend(); engine.run(tmp_path,qp,rp,config,checkpoint,output,contract,receipt,second)
    assert second.ce_pairs==second.query_encoder_count==0
    imported=import_output(output,output.with_suffix('.sha256.json'),tmp_path/'import_v1',mp,cp,cohort)
    assert imported['counts']['outcomes']==3 and output.exists()
    with pytest.raises(ValueError,match='new version'): import_output(output,output.with_suffix('.sha256.json'),tmp_path/'import_v1',mp,cp,cohort)
    row=read(checkpoint/'ce/q00000.json'); row['doc_ids'][0]=row['doc_ids'][1]; atomic(checkpoint/'ce/q00000.json',row)
    with pytest.raises(ValueError): verify(checkpoint,config,ids,True)


def test_clean_interruption_automatic_continuation(tmp_path: Path) -> None:
    qp,rp,config,contract,receipt,ids,*_=fixture(tmp_path/'input'); checkpoint=tmp_path/'cache'; output=tmp_path/'full.bin'
    first=FakeBackend(interrupt=True); result=engine.run(tmp_path,qp,rp,config,checkpoint,output,contract,receipt,first)
    assert result['status']=='PARTIAL' and result['completed_queries']==1 and first.ce_pairs==100
    assert (tmp_path/'fiqa_router_checkpoint.bin').exists()
    second=FakeBackend(); result=engine.run(tmp_path,qp,rp,config,checkpoint,output,contract,receipt,second)
    assert result['status']=='COMPLETE' and second.ce_pairs==200 and second.query_encoder_count==1
    assert verify(checkpoint,config,ids,True)['successful_ce_pairs']==300


def test_committed_ce_subbatch_recovery_and_uncertainty(tmp_path: Path) -> None:
    store=Store(tmp_path/'cache',dict(fixture=True)); docs=list(map(str,range(100))); calls=[]
    store.save('ce',0,dict(query_id='q',doc_ids=docs,pool_sha256='pool',scores=[.1]*8,attempted_pairs=8,successful_pairs=8,failed_pairs=0,inflight=None,status='PARTIAL'))
    def score(pairs: list) -> list:
        calls.extend(pairs); return [.5]*len(pairs)
    scores,counts=store.score(0,'q',docs,'pool',score,[('q',d) for d in docs],8)
    assert len(scores)==100 and counts['reused_pairs']==8 and len(calls)==92
    def fail(pairs: list) -> None: raise RuntimeError('simulated GPU failure')
    with pytest.raises(RuntimeError): store.score(1,'q',docs,'pool',fail,[('q',d) for d in docs],8)
    with pytest.raises(ValueError,match='Uncertain CE'): store.score(1,'q',docs,'pool',score,[('q',d) for d in docs],8)
    with pytest.raises(ValueError,match='contract'): Store(tmp_path/'cache',dict(fixture=False))


def test_policy_feature_parity_and_no_leakage() -> None:
    from improvement.pooladapt_router.src import strategies as original
    from improvement.pooladapt_router.src.cache_adapter import Candidate
    from src.evaluation.phase2_inputs import frozen_features as original_features
    b=FakeBackend(); sparse=b.bm25.retrieve('finance 1',100); dense=b.dense_batch(b.vectors[:1])[0]
    pool=f.fuse_ranked_lists({'bm25':sparse,'dense':dense})
    for c in pool:
        for name,rows in [('bm25',sparse),('dense',dense)]:
            source={d['id']:d for d in rows}; c[name+'_rank']=source.get(c['id'],{}).get('rank'); c[name+'_score']=source.get(c['id'],{}).get('score')
    r=dict(pool=pool,bm25=sparse,dense=dense); pre=engine.pre_ce('finance 1',r,b)
    assert len(pre['features'])==16 and len(pre['selected'])==11
    assert engine.pre_ce('finance 1',r,b)==pre
    assert f.frozen_features('finance 1',pool,sparse,dense,b.corpus,b.bm25)==original_features('finance 1',pool,sparse,dense,b.corpus,b.bm25)
    vectors=b.vectors[[b.mapping[c['id']] for c in pool]].astype(float); vectors/=np.linalg.norm(vectors,axis=1,keepdims=True); sim=np.clip(vectors@vectors.T,0,1)
    candidates=[Candidate(c['id'],c['rank'],c['rrf_score'],c['bm25_rank'],c['dense_rank']) for c in pool]
    for a in original.ACTIONS: assert original.select(original.order(candidates,a.policy,sim),a.k)==pre['selected'][a.id]
    assert list(ast.parse(__import__('inspect').getsource(engine.pre_ce)).body[0].args.args[i].arg for i in range(3))==['query','retrieval','backend']
    contaminated=copy.deepcopy(pool); contaminated[0]['relevance']=1
    with pytest.raises(ValueError,match='relevance'): f.frozen_features('x',contaminated,sparse,dense,b.corpus,b.bm25)


def test_ranking_reward_soft_oracle() -> None:
    pool=[dict(id=str(i)) for i in range(100)]; selections={a.id:[str(i) for i in range(a.k)] for a in (*f.ACTIONS,f.FULL)}
    r=engine.replay(pool,selections,list(map(float,range(100))),{'9':1})
    assert r['final_top10']['A0']==list(map(str,range(10))) and r['final_top10']['A1'][0]=='9'
    assert r['metrics']['A1']['ndcg']==1 and r['metrics']['A0']['mrr']==.1
    q=np.array([[.3,.4,.1,.2,.5,.6,.2,.4,.3,.5],[.1]*10]); costs=np.array([a.k/100 for a in f.ACTIONS]); mask=costs*100<=10
    values=f.reward(q,costs,.1); assert np.allclose(values,q-.1*costs)
    targets=f.soft_targets(values,mask,.1); assert np.allclose(targets.sum(axis=1),1) and (targets[:,~mask]==0).all()
    assert f.winners(q,costs,mask).tolist()==[4,0]
    bootstrap=f.bootstrap(q,costs,dict(bootstrap=dict(seed=5401,resamples=10000),lambda_grid=[0],budget_caps=[10]))
    assert len(bootstrap)==6 and all(row['resamples']==10000 and row['ci95_low']<=row['point']+1e-12<=row['ci95_high']+1e-12 for row in bootstrap)


@pytest.mark.parametrize('name',['../x','/x','C:/x','a\\x','a/../x','a//x'])
def test_unsafe_members(name: str) -> None:
    with pytest.raises(ValueError): safe(name)


def test_archive_integrity_and_discovery(tmp_path: Path) -> None:
    source=tmp_path/'a'; source.write_text('safe fixture'); p=tmp_path/'test.bin'; archive(p,{'safe/a':source},dict(format='fixture'))
    extract(p,tmp_path/'extract',sha(p),{'safe/a'}); extract(p,tmp_path/'extract',sha(p),{'safe/a'})
    with pytest.raises(ValueError,match='SHA'): extract(p,tmp_path/'bad','0'*64)
    with pytest.raises(ValueError,match='scope'): extract(p,tmp_path/'bad',sha(p),{'other'})
    with pytest.raises(ValueError,match='exactly one'): discover(tmp_path,'missing.bin')
    (tmp_path/'duplicate').mkdir(); (tmp_path/'duplicate/test.bin').write_bytes(p.read_bytes())
    with pytest.raises(ValueError,match='exactly one'): discover(tmp_path,'test.bin')
    raw=p.read_bytes(); p.write_bytes(raw[:-50]+b'corrupt')
    with pytest.raises(ValueError,match='SHA'): extract(p,tmp_path/'bad',hashlib.sha256(raw).hexdigest())


def test_member_corruption_duplicate_symlink_rejected(tmp_path: Path) -> None:
    import stat
    source=tmp_path/'a'; source.write_text('original'); p=tmp_path/'good.bin'; archive(p,{'safe':source},dict(format='fixture'))
    with zipfile.ZipFile(p) as z: manifest=z.read('manifest.json')
    bad=tmp_path/'bad.bin'
    with zipfile.ZipFile(bad,'w') as z: z.writestr('safe','modified'); z.writestr('manifest.json',manifest)
    with pytest.raises(ValueError,match='SHA'): extract(bad,tmp_path/'bad_extract',sha(bad))
    with zipfile.ZipFile(bad,'w') as z:
        info=zipfile.ZipInfo('safe'); info.create_system=3; info.external_attr=(stat.S_IFLNK|0o777)<<16
        z.writestr(info,'original'); z.writestr('manifest.json',manifest)
    with pytest.raises(ValueError,match='symlink'): extract(bad,tmp_path/'link_extract',sha(bad))
    with zipfile.ZipFile(bad,'w') as z:
        z.writestr('safe','original')
        with pytest.warns(UserWarning): z.writestr('safe','original')
        z.writestr('manifest.json',manifest)
    with pytest.raises(ValueError,match='Duplicate'): extract(bad,tmp_path/'dup_extract',sha(bad))


def test_notebook_syntax_and_frozen_source_spans() -> None:
    from improvement.pooladapt_router.fiqa.audit import OUT,ROOT
    notebook=OUT/'fiqa_router_full_cohort.ipynb'
    if notebook.exists():
        for cell in read(notebook)['cells']:
            if cell['cell_type']=='code': ast.parse(''.join(cell['source']))
    for row in read(OUT/'frozen_source_manifest.json')['spans']:
        path=ROOT/row['source']; assert sha(path)==row['source_sha256']
        lines=path.read_text(encoding='utf-8-sig').splitlines(keepends=True)
        assert hashlib.sha256(''.join(lines[row['first_line']-1:row['last_line']]).encode()).hexdigest()==row['span_sha256']


def test_extracted_import_closure(tmp_path: Path) -> None:
    from improvement.pooladapt_router.fiqa.audit import OUT
    p=OUT/'final_upload_v1/fiqa_router_resources.bin'
    if not p.exists(): pytest.skip('Run package build before final packaging validation')
    with zipfile.ZipFile(p) as z:
        names=[n for n in z.namelist() if n.startswith(('code/','deps/'))]
        for name in names:
            safe(name); target=tmp_path/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(z.read(name))
        allnames=z.namelist(); assert not any(n.endswith(('.pyd','.dll','.exe')) for n in allnames)
        assert not any('test' in n.lower() or 'scifact' in n.lower() for n in allnames)
    env=dict(os.environ); env['PYTHONPATH']=os.pathsep.join([str(tmp_path/'code'),str(tmp_path/'deps'),str(Path(__file__).resolve().parents[4]/'.venv/Lib/site-packages')])
    code="import f1.engine,f1.gpu,f1.evaluation,f1.launch,f1.verify; import importlib.metadata; assert importlib.metadata.version('rank-bm25')=='0.2.2'; assert len(f1.engine.__dict__)>0; print('EXTRACTED_CLOSURE_OK')"
    proc=subprocess.run([sys.executable,'-B','-c',code],cwd=tmp_path,env=env,text=True,capture_output=True)
    assert proc.returncode==0,proc.stdout+proc.stderr
