"""Streaming semantic verification shared by continuation and local import."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .common import require,read,identity,sha,csv_rows


def verify(root: Path,config: dict,ids: list[str],complete: bool) -> dict:
    """Verify stored facts and alignment without recomputing research outcomes."""
    from . import frozen_core as f
    counts=dict(query_embeddings=0,retrieval=0,pre_ce=0,ce=0,outcomes=0,successful_ce_pairs=0,attempted_ce_pairs=0,failed_ce_pairs=0)
    expected={a.id:a.k for a in (*f.ACTIONS,f.FULL)}
    allowed={f'q{i:05d}' for i in range(len(ids))}
    for stage in ('query_embeddings','retrieval','pre_ce','ce','outcomes'):
        for path in (root/stage).glob('*'):
            require(path.stem in allowed and path.suffix==('.npy' if stage=='query_embeddings' else '.json'),'Unexpected stage query or temporary file')
    for i,q in enumerate(ids):
        def get(stage: str) -> dict | None:
            path=root/stage/f'q{i:05d}.json'
            if not path.exists(): require(not complete,'Missing '+stage); return None
            row=read(path); require(row['query_id']==q,'Query identity mismatch'); counts[stage]+=1; return row
        vp=root/'query_embeddings'/f'q{i:05d}.npy'
        if vp.exists():
            v=np.load(vp,mmap_mode='r',allow_pickle=False)
            require(v.shape==(384,) and v.dtype==np.float32 and np.isfinite(v).all() and abs(float(np.linalg.norm(v))-1)<2e-4,'Invalid query embedding')
            counts['query_embeddings']+=1
        else: require(not complete,'Missing query vector')
        r=get('retrieval'); p=get('pre_ce'); c=get('ce'); o=get('outcomes')
        if r:
            require(vp.exists(),'Retrieval without vector'); pool=r['pool']; f.validate_pool(pool)
            docs=[d['id'] for d in pool]; digest=identity(pool)
            require(digest==r['pool_sha256'] and [d['rank'] for d in pool]==list(range(1,101)),'Pool order/hash')
            require(pool==sorted(pool,key=lambda d:(-d['rrf_score'],d['id'])),'RRF deterministic order')
            for name in ('bm25','dense'):
                rows=r[name]; require(len(rows)==100 and len({d['id'] for d in rows})==100 and [d['rank'] for d in rows]==list(range(1,101)),'Retriever duplicates/order')
                source={d['id']:d for d in rows}
                for d in rows: require(np.isfinite(d['score']),'Invalid source score')
                for d in pool:
                    original=source.get(d['id']); require(d[name+'_rank']==(original['rank'] if original else None) and d[name+'_score']==(original['score'] if original else None),'Missing-retriever membership')
            require(all(np.isfinite(d['rrf_score']) and d['rrf_score']>0 for d in pool),'RRF numerical validity')
        else: require(not(p or c or o),'Later stage without retrieval')
        if p:
            require(p['pool_sha256']==digest and p['feature_schema']==f.SCHEMAS['FULL'] and len(p['features'])==16,'Feature contract')
            require(all(x is None or np.isfinite(x) for x in p['features']),'Nonfinite raw features')
            require(set(p['selected'])==set(expected),'Action-space identity')
            require(set(p)=={'query_id','features','selected','pool_sha256','feature_schema'},'Pre-CE schema leakage')
            for a,k in expected.items():
                s=p['selected'][a]; require(len(s)==len(set(s))==k and set(s)<=set(docs),'Selection budget/duplicates')
        if c:
            require(p is not None and c['pool_sha256']==digest and c['doc_ids']==docs,'CE candidate/pool mapping')
            size=len(c['scores']); require(0<=size<=100 and np.isfinite(c['scores']).all(),'CE score validity')
            require(c['successful_pairs']==size and c['attempted_pairs']>=size+c['failed_pairs'],'CE accounting')
            require(c['status']==('COMPLETE' if size==100 else 'PARTIAL'),'CE completion flag')
            if complete: require(size==100 and c['status']=='COMPLETE' and c['inflight'] is None,'Incomplete CE query')
            for key in ('successful','attempted','failed'): counts[key+'_ce_pairs']+=c[key+'_pairs']
        if o:
            require(p is not None and c is not None and len(c['scores'])==100 and o['pool_sha256']==digest,'Outcome dependencies')
            require(set(o['metrics'])==set(o['final_top10'])==set(expected),'Outcome action identity')
            for a,k in expected.items():
                m=o['metrics'][a]; require(m['logical_ce_pairs']==k and m['ce_pair_ratio']==k/100 and m['ce_pair_reduction']==1-k/100,'Logical cost contract')
                require(all(np.isfinite(m[key]) and 0<=m[key]<=1+1e-12 for key in ('ndcg','recall','mrr')),'Invalid quality metric')
                top=o['final_top10'][a]; require(len(top)==len(set(top))==10 and set(top)<=set(docs if k==0 else p['selected'][a]),'Final ranking reference')
    for path in (root/'batch_checksums').glob('*.json'):
        for name,digest in read(path)['files'].items():
            from .transport import safe
            require(sha(root/safe(name))==digest,'Completed batch hash mismatch')
    if complete:
        require(all(counts[s]==len(ids) for s in ('query_embeddings','retrieval','pre_ce','ce','outcomes')),'Full cohort incomplete')
        require(counts['successful_ce_pairs']==len(ids)*100,'Full CE row count')
        analysis=root/'analysis'; required={'quality_matrix':(len(ids),10),'cost_matrix':(len(ids),10),'cost_vector':(10,), 'feature_matrix':(len(ids),16),'full100_quality':(len(ids),)}
        for name,shape in required.items():
            a=np.load(analysis/(name+'.npy'),mmap_mode='r',allow_pickle=False); require(a.shape==shape,'Matrix shape '+name)
            if name!='feature_matrix': require(np.isfinite(a).all(),'Matrix validity '+name)
        require(read(analysis/'query_order.json')==ids,'Analysis query ordering')
        for name,mult in [('action_outcomes',10),('full100_references',1)]:
            count=0
            for row in csv_rows(analysis/(name+'.csv')):
                i=count//mult; j=count%mult; require(i<len(ids) and row['query_id']==ids[i] and row['action']==(f.ACTIONS[j].id if mult==10 else f.FULL.id),'Outcome table alignment'); count+=1
            require(count==len(ids)*mult,'Outcome table row count')
        require(read(analysis/'reproduction.json')['protocol']==config,'Analysis configuration identity')
        for row in csv_rows(analysis/'bootstrap.csv'): require(int(row['resamples'])==config['bootstrap']['resamples'],'Bootstrap count')
    return counts
