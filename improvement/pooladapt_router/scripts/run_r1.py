"""Offline R1 entry point; audited inputs, pre-outcome freeze and guarded outputs."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
# The original .venv launcher is stale; use the existing stdlib environment and
# its existing compatible numerical packages. Never install or load a model.
if (ROOT/'.venv/Lib/site-packages').is_dir():
    sys.path.append(str(ROOT/'.venv/Lib/site-packages'))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.dont_write_bytecode=True


def main() -> int:
    """Audit, freeze, execute once, or verify an existing isolated R1 run."""
    import json
    import time
    import platform
    import importlib.metadata as metadata
    from dataclasses import asdict
    from datetime import datetime,timezone
    import numpy as np
    from improvement.pooladapt_router.src import io, cache_adapter, resource_inventory, strategies, replay, rewards, oracle, feasibility, reporting
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('audit','freeze','run','verify'),required=True)
    p.add_argument('--output-dir',type=Path,default=io.OUT)
    args=p.parse_args()
    out=args.output_dir.resolve()
    io.require(out.is_relative_to(ROOT/'results/pooladapt_router'),'Output must stay in new Router results')
    for module in (io,cache_adapter,resource_inventory,strategies,replay,rewards,oracle,feasibility,reporting):
        if hasattr(module,'OUT'):
            module.OUT=out
    out.mkdir(parents=True,exist_ok=True)
    config_path=io.BASE/'configs/r1_protocol.yaml'; config=io.read_json(config_path)
    source_paths=sorted(x for x in io.BASE.rglob('*') if x.is_file() and x.suffix in {'.py','.md','.yaml'})
    imported_paths=[ROOT/x for x in ['src/baselines/pace_ef.py','src/evaluation/retrieval_metrics.py',
        'improvement/improvement_2b/cs1_analysis.py','src/retrieval/rrf.py']]
    def code_hashes() -> dict[str,str]:
        return {str(x.relative_to(ROOT)).replace('\\','/'):io.digest(x) for x in source_paths+imported_paths}
    if args.stage=='audit':
        io.require(not (out/'protocol_freeze.json').exists() and not (out/'action_outcomes.csv').exists(),'Frozen audit exists; use fresh output')
        if not (out/'workspace_before.json').exists():
            io.write_json(out/'workspace_before.json',io.snapshot())
        data=resource_inventory.inventory()
        io.write_json(out/'strategy_definitions.json',dict(actions=[asdict(a) for a in strategies.ACTIONS],
           reference=asdict(strategies.FULL),policies=config['policies'],parameters=config['policy_parameter_rationale']))
        print(json.dumps(dict(stage='audit',status='PASSED',queries=len(data['train']))),flush=True)
        return 0
    integrity=io.read_json(out/'resource_integrity.json')
    if args.stage=='freeze':
        io.require(not (out/'protocol_freeze.json').exists() and not (out/'action_outcomes.csv').exists(),'Freeze/outcomes already exist')
        io.require(integrity['status']=='PASSED_PRE_OUTCOME','Resource audit required')
        io.write_json(out/'protocol_freeze.json',dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            config_sha256=io.digest(config_path),source_hashes=code_hashes(),
            inputs=integrity['inputs'],inventory_sha256=io.digest(out/'resource_reuse_matrix.csv'),
            strategy_definitions_sha256=io.digest(out/'strategy_definitions.json'),
            new_aggregate_outcomes_computed=False,git_head=io.git('rev-parse','HEAD')))
        print('Protocol frozen before outcomes',flush=True)
        return 0
    frozen=io.read_json(out/'protocol_freeze.json')
    io.require(frozen['config_sha256']==io.digest(config_path) and frozen['source_hashes']==code_hashes(),'Frozen code/config changed')
    for item in frozen['inputs']:
        io.require(io.digest(ROOT/item['path'])==item['sha256'],'Input changed since freeze: '+item['name'])
    def preservation() -> dict:
        before=io.read_json(out/'workspace_before.json'); after=io.snapshot()
        changed=[name for name,sha in before['preserved_source_hashes'].items() if not (ROOT/name).is_file() or io.digest(ROOT/name)!=sha]
        new_status=[line for line in after['status'].splitlines() if not line[3:].startswith(('improvement/pooladapt_router/','results/pooladapt_router/'))]
        old_status=[line for line in before['status'].splitlines() if not line[3:].startswith(('improvement/pooladapt_router/','results/pooladapt_router/'))]
        result=dict(existing_sources_unchanged=not changed,changed_existing_paths=changed,
            existing_git_status_unchanged=old_status==new_status,index_unchanged=before['index_sha256']==after['index_sha256'],
            branch_unchanged=before['branch']==after['branch'],head_unchanged=before['head']==after['head'],
            branch=after['branch'],head=after['head'],preexisting_tracked_changes=len(before['modified']),
            preexisting_untracked_paths=len(before['untracked']),checked_existing_source_files=len(before['preserved_source_hashes']),
            historical_input_hashes_unchanged=True,git_status=after['status'])
        io.require(all(result[k] for k in ('existing_sources_unchanged','existing_git_status_unchanged','index_unchanged','branch_unchanged','head_unchanged')),'Preservation check failed')
        return result
    if args.stage=='verify':
        manifest=io.read_json(out/'manifest.json')
        for item in manifest['outputs']:
            io.require(io.digest(out/item['path'])==item['sha256'],'Output checksum failed: '+item['path'])
        outcomes=list(io.rows(out/'action_outcomes.csv'))
        train,_=cache_adapter.split_ids()
        io.require(len(outcomes)==6470 and {r['query_id'] for r in outcomes}==set(train),'Outcome split/count')
        io.require(len({(r['query_id'],r['action_id']) for r in outcomes})==6470,'Duplicate outcomes')
        checks=preservation()
        print(json.dumps(dict(status='VERIFIED',queries=647,action_outcomes=6470,
            preservation=all(checks[k] for k in ('index_unchanged','head_unchanged','existing_sources_unchanged')))),flush=True)
        return 0
    io.require(not (out/'action_outcomes.csv').exists() and not (out/'run_started.json').exists(),'R1 run exists; use fresh directory')
    io.write_json(out/'run_started.json',dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),argv=sys.argv))
    started=time.perf_counter(); cpu=time.process_time()
    train,_=cache_adapter.split_ids(); pools=cache_adapter.load_pools(train)
    vectors,mapping,embedding_check=cache_adapter.embeddings()
    selections={}; timings={}; stored=[]
    print('Constructing all pre-CE selections first',flush=True)
    for qi,q in enumerate(train):
        pool=pools[q]; t=time.perf_counter()
        v=np.asarray(vectors[[mapping[c.doc_id] for c in pool]],dtype=np.float64)
        # Normalize again in float64 solely for numerically consistent cosine.
        v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
        similarity=np.clip(v@v.T,0,1); preparation=(time.perf_counter()-t)*1000
        selections[q]={}; timings[q]={}
        for policy in ('skip','prefix','anchor','coverage','full'):
            t=time.perf_counter(); ordered=strategies.order(pool,policy,similarity)
            ordering_ms=(time.perf_counter()-t)*1000
            for action in (*strategies.ACTIONS,strategies.FULL):
                if action.policy!=policy:
                    continue
                subset=strategies.select(ordered,action.k)
                selections[q][action.id]=subset
                timings[q][action.id]=ordering_ms+(preparation if policy in {'anchor','coverage'} else 0)
                stored.append(dict(query_id=q,action_id=action.id,logical_ce_pairs=action.k,
                    selected_document_ids=json.dumps(subset,separators=(',',':'))))
        if (qi+1)%150==0:
            print(f'Selected {qi+1}/647 TRAIN pools',flush=True)
    io.write_csv(out/'selected_candidate_ids.csv',stored)
    print('Selection complete; now opening historical CE and TRAIN qrels',flush=True)
    ce=cache_adapter.load_ce(train,pools); qrels=cache_adapter.load_qrels(train)
    predictions=io.read_json(cache_adapter.PATHS['train_predictions'])
    io.require(predictions['split']=='train' and predictions['num_queries']==647,'Historical prediction split')
    saved={name:{r['query_id']:r['document_ids'] for r in predictions['methods'][name]['predictions']}
           for name in ('fixed_prefix_10','fixed_prefix_20','fixed_prefix_50','full_rerank')}
    io.require(all(set(s)==set(train) and len(predictions['methods'][name]['predictions'])==647 for name,s in saved.items()),'Historical prediction coverage')
    canonical={r['query_id']:r for r in io.rows(cache_adapter.PATHS['canonical']) if r['query_id'] in pools}
    io.require(len(canonical)==647 and all(r['split']=='TRAIN' for r in canonical.values()),'Canonical TRAIN alignment')
    outcomes=[]; full=[]; parity=[]
    quality=np.empty((647,10)); summaries=[]
    for i,q in enumerate(train):
        for j,a in enumerate((*strategies.ACTIONS,strategies.FULL)):
            ranked=replay.reconstruct(pools[q],selections[q][a.id],ce[q]); metrics=replay.evaluate(ranked,qrels[q])
            record=dict(query_id=q,split='TRAIN',action_id=a.id,is_reference=a.id=='REF_FULL',policy=a.policy,
                **metrics,logical_ce_pairs=a.k,ce_pair_ratio=a.k/100,ce_pair_reduction=1-a.k/100,selection_wall_ms_on_cpu=timings[q][a.id])
            (full if a.id=='REF_FULL' else outcomes).append(record)
            if a.id!='REF_FULL':
                quality[i,j]=metrics['ndcg_at_10']
            if a.policy in {'prefix','full'}:
                method='full_rerank' if a.policy=='full' else f'fixed_prefix_{a.k}'
                io.require(ranked[:10]==saved[method][q],f'Historical top10 mismatch {q}/{method}')
                delta=metrics['ndcg_at_10']-float(canonical[q][f'ndcg10_K{a.k}'])
                io.require(abs(delta)<1e-9,f'Canonical metric mismatch {q}/{method}')
                parity.append(dict(query_id=q,method=method,top10_exact=True,ndcg_abs_difference=abs(delta)))
    io.write_json(out/'baseline_parity.json',dict(status='PASSED',train_queries=647,comparisons=len(parity),
        methods=['prefix10','prefix20','prefix50','full100'],exact_top10=True,
        maximum_ndcg_error=max(x['ndcg_abs_difference'] for x in parity),ce_pairs=64700,ce_provenance='OBSERVED_ONLY'))
    io.write_csv(out/'baseline_parity_by_query.csv',parity)
    io.write_csv(out/'action_outcomes.csv',outcomes); io.write_csv(out/'full_reference_outcomes.csv',full)
    for a in (*strategies.ACTIONS,strategies.FULL):
        data=[r for r in (full if a.id=='REF_FULL' else outcomes) if r['action_id']==a.id]
        summaries.append(dict(action_id=a.id,policy=a.policy,logical_ce_pairs=a.k,is_reference=a.id=='REF_FULL',
            **{metric:float(np.mean([r[metric] for r in data])) for metric in ('ndcg_at_10','recall_at_10','mrr_at_10')},
            ce_pair_ratio=a.k/100,ce_pair_reduction=1-a.k/100,
            selection_p50_ms=float(np.median([r['selection_wall_ms_on_cpu'] for r in data])),
            selection_p95_ms=float(np.quantile([r['selection_wall_ms_on_cpu'] for r in data],.95))))
    io.write_csv(out/'strategy_summary.csv',summaries)
    print('Historical TRAIN baseline parity PASSED; computing paired bootstrap and Oracle bounds',flush=True)
    analysis=feasibility.analyze(train,quality,config,selections)
    telemetry=dict(wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,
                   rss_bytes=__import__('psutil').Process().memory_info().rss,
                   timing_interpretation='CPU offline selection/replay/analysis; excludes inference and resource audit')
    reporting.figures(); reporting.reports(analysis,telemetry)
    checks=preservation(); io.write_json(out/'preservation_checks.json',checks)
    # List the complete final deliverable set, including the inventory and manifest themselves.
    paths=sorted({str(x.relative_to(ROOT)).replace('\\','/') for folder in (io.BASE,out) for x in folder.rglob('*') if x.is_file() and '__pycache__' not in x.parts}
        |{str((out/'manifest.json').relative_to(ROOT)).replace('\\','/'),str((out/'created_files.txt').relative_to(ROOT)).replace('\\','/')})
    (out/'created_files.txt').write_text('\n'.join(paths)+'\n',encoding='utf-8')
    packages={name:metadata.version(name) for name in ('numpy','scipy','matplotlib','pytest','psutil','rank-bm25')}
    io.write_json(out/'manifest.json',dict(status='COMPLETED_R1',created_at_utc=datetime.now(timezone.utc).isoformat(),
        command=' '.join(sys.argv),python=sys.version,python_executable=sys.executable,
        platform=platform.platform(),processor=platform.processor(),packages=packages,threads=1,
        telemetry=telemetry,protocol_sha256=io.digest(out/'protocol_freeze.json'),inputs=frozen['inputs'],
        source_hashes=code_hashes(),ce_provenance='OBSERVED_ONLY',outcome_counts=dict(TRAIN=647,actions=6470,full_reference=647),
        restrictions=dict(new_inference=0,training=False,validation_outcomes=0,test_access=False,commit=False,push=False),
        outputs=[dict(path=str(x.relative_to(out)).replace('\\','/'),sha256=io.digest(x),bytes=x.stat().st_size)
                 for x in sorted(out.rglob('*')) if x.is_file() and x.name!='manifest.json']))
    print(json.dumps(analysis['decision'],ensure_ascii=False),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
