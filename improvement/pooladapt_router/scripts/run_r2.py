"""Guarded TRAIN-only R2A/R2B campaign using existing CPU dependencies."""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT)); sys.path.append(str(ROOT/'.venv/Lib/site-packages'))
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'):
    os.environ[name]='1'
sys.dont_write_bytecode=True


def main() -> int:
    """Prepare/freeze, test, train, analyze or verify without changing R1."""
    import argparse
    import importlib.metadata as metadata
    import json
    import platform
    import threading
    import time
    from datetime import datetime,timezone
    import numpy as np
    import psutil
    from improvement.pooladapt_router.src import r2_io as io,features,training,oof_evaluation,r2_reporting
    from improvement.pooladapt_router.src.cache_adapter import PATHS,split_ids
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('prepare','test','train','analyze','verify'))
    parser.add_argument('--output-dir',type=Path,default=io.OUT)
    args=parser.parse_args(); io.OUT=args.output_dir.resolve()
    io.require(io.OUT.is_relative_to(ROOT/'results/pooladapt_router') and io.OUT!=io.R1,'R2 output path')
    config_path=io.BASE/'configs/r2_protocol.yaml'; config=io.read_json(config_path)
    before_path=io.OUT/'shared/workspace_before.json'
    io.require(before_path.exists(),'Pre-R2 preservation snapshot required; see reproduction_commands.md')
    before=io.read_json(before_path)
    existing={str((ROOT/p).resolve()) for p in before['existing_router_source_hashes']}
    new_source=sorted(p for p in io.BASE.rglob('*') if p.is_file() and p.suffix in {'.py','.md','.yaml'} and str(p.resolve()) not in existing)
    def hashes() -> dict[str,str]:
        return {str(p.relative_to(ROOT)).replace('\\','/'):io.digest(p) for p in new_source}
    if args.stage=='prepare':
        io.require(not(io.OUT/'shared/protocol_freeze.json').exists(),'R2 protocol already frozen; preserve it')
        # Verify the exact R1 frozen file set; adding R2 never expands that set.
        r1_manifest=io.read_json(io.R1/'manifest.json'); r1_freeze=io.read_json(io.R1/'protocol_freeze.json')
        checked=[]
        for item in r1_manifest['outputs']:
            path=io.R1/item['path']; io.require(io.digest(path)==item['sha256'],'R1 output changed: '+item['path'])
            checked.append(dict(path=str(path.relative_to(ROOT)),sha256=item['sha256'],role='immutable R1 artifact'))
        for name,sha in r1_freeze['source_hashes'].items():
            io.require(io.digest(ROOT/name)==sha,'R1 frozen source changed: '+name)
            checked.append(dict(path=name,sha256=sha,role='R1 frozen source'))
        # Only pre-CE inputs and declarations are opened; no CE score/qrels access.
        allowed={'train_ids','validation_ids','split_metadata','query_features','pool_features','candidate_features','feature_metadata'}
        for item in r1_freeze['inputs']:
            if item['name'] in allowed:
                path=ROOT/item['path']; io.require(io.digest(path)==item['sha256'],'Historical feature/split hash changed')
                checked.append(dict(path=item['path'],sha256=item['sha256'],role='pre-CE features or split declaration'))
        ids,_=split_ids(); x,inventory,feature_info=features.load_features(ids)
        q,recall,mrr,full=features.load_targets(ids)
        outer,fold_source=training.folds(ids,config['seed'])
        if training.LEGACY_FOLDS.is_file():
            checked.append(dict(path=str(training.LEGACY_FOLDS.relative_to(ROOT)),sha256=io.digest(training.LEGACY_FOLDS),role='outer fold declaration; ignores historical selected_C'))
        io.require(x.shape==(647,16) and set(outer)==set(range(5)),'Feature/fold shape')
        # Verify cached rewards/soft targets, without rerunning historical metrics.
        lookup={q:i for i,q in enumerate(ids)}; seen=set(); reward_count=0
        for r in io.rows(io.R1/'reward_matrix.csv'):
            i=lookup[r['query_id']]; j=int(r['action_id'][1:]); penalty=float(r['penalty']); reward_count+=1
            io.require(abs(float(r['reward'])-(q[i,j]-penalty*features.COSTS[j]/100))<1e-12,'R1 reward consistency')
        for r in io.rows(io.R1/'soft_targets.csv'):
            i=lookup[r['query_id']]; j=int(r['action_id'][1:]); cap=int(r['budget_cap']); penalty=float(r['penalty'])
            feasible=features.COSTS<=cap; values=(q[i]-penalty*features.COSTS/100)/.1
            weights=np.where(feasible,np.exp(values-np.max(values[feasible])),0); probability=weights[j]/weights.sum()
            io.require(abs(probability-float(r['probability']))<1e-12,'R1 soft-target consistency')
        io.require(reward_count==32350,'R1 reward coverage')
        io.write_csv(io.OUT/'shared/feature_matrix.csv',[dict(query_id=query,**{f:float(x[i,j]) if np.isfinite(x[i,j]) else '' for j,f in enumerate(features.SCHEMAS['FULL'])}) for i,query in enumerate(ids)])
        io.write_csv(io.OUT/'shared/feature_inventory.csv',inventory)
        io.write_json(io.OUT/'shared/feature_contract.json',dict(ordered_schemas=features.SCHEMAS,features=inventory,
            production_overhead=feature_info,forbidden_predictors='anything outside explicit allowlist'))
        io.write_csv(io.OUT/'shared/fold_assignments.csv',[dict(query_id=query,group_id=query,outer_fold=int(outer[i]),source=fold_source) for i,query in enumerate(ids)])
        io.write_json(io.OUT/'shared/model_configurations.json',dict(models=config['models'],ridge=config['inner_cv'],mlp=config['mlp'],lightgbm=config['lightgbm']))
        io.write_json(io.OUT/'shared/input_manifest.json',dict(status='VERIFIED',train_queries=647,action_outcomes=6470,reference_outcomes=647,
            inputs=checked,fold_source=fold_source,feature_info=feature_info,feature_shape=list(x.shape),
            ce_provenance='OBSERVED_ONLY',no_ce_qrels_or_query_text_parsing=True,initial_ram=psutil.virtual_memory()._asdict(),
            r1_manifest_sha256=io.digest(io.R1/'manifest.json')))
        (io.OUT/'reproduction_commands.md').write_text((io.BASE/'docs/r2_reproduction_commands.md').read_text(encoding='utf-8'),encoding='utf-8')
        io.write_csv(io.OUT/'shared/full100_reference.csv',[dict(query_id=query,ndcg=float(full[i,0]),recall=float(full[i,1]),mrr=float(full[i,2]),logical_ce_pairs=100,eligible_router_action=False) for i,query in enumerate(ids)])
        io.write_json(io.OUT/'shared/protocol_freeze.json',dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
            config_sha256=io.digest(config_path),source_hashes=hashes(),input_manifest_sha256=io.digest(io.OUT/'shared/input_manifest.json'),
            feature_matrix_sha256=io.digest(io.OUT/'shared/feature_matrix.csv'),fold_sha256=io.digest(io.OUT/'shared/fold_assignments.csv'),
            models_fitted_before_freeze=False,seed=5401,git_head=io.git('rev-parse','HEAD')))
        print(json.dumps(dict(stage='prepare',status='FROZEN_BEFORE_TRAINING',queries=647,features=16,fold_source=fold_source)),flush=True)
        return 0
    frozen=io.read_json(io.OUT/'shared/protocol_freeze.json')
    io.require(frozen['source_hashes']==hashes() and frozen['config_sha256']==io.digest(config_path),'Frozen R2 source/config changed')
    for key,name in [('input_manifest_sha256','input_manifest.json'),('feature_matrix_sha256','feature_matrix.csv'),('fold_sha256','fold_assignments.csv')]:
        io.require(frozen[key]==io.digest(io.OUT/'shared'/name),'Frozen prepared artifact changed')
    manifest_input=io.read_json(io.OUT/'shared/input_manifest.json')
    for record in manifest_input['inputs']:
        io.require(io.digest(ROOT/record['path'])==record['sha256'],'Input changed after freeze: '+record['path'])
    if args.stage=='test':
        import pytest
        status=pytest.main([str(io.BASE/'tests/test_r1.py'),str(io.BASE/'tests/test_r2.py'),'-q','-p','no:cacheprovider',f'--junitxml={io.OUT / "shared/tests.xml"}'])
        io.require(status==0,'Tests failed; training prohibited')
        io.write_json(io.OUT/'shared/test_status.json',dict(status='PASSED',junit_sha256=io.digest(io.OUT/'shared/tests.xml'),frozen_source_hashes=hashes()))
        return 0
    if args.stage=='verify':
        manifest=io.read_json(io.OUT/'manifest.json')
        for record in manifest['outputs']:
            io.require(io.digest(io.OUT/record['path'])==record['sha256'],'Output changed: '+record['path'])
        io.preserve()
        print(json.dumps(dict(status='VERIFIED',R2A=manifest['acceptance']['R2A'],R2B=manifest['acceptance']['R2B'],r1_byte_identical=True)),flush=True)
        return 0
    ids,_=split_ids(); table=features.aligned_table(io.OUT/'shared/feature_matrix.csv',ids,features.SCHEMAS['FULL'])
    x=np.array([[float(table[q][f]) if table[q][f]!='' else np.nan for f in features.SCHEMAS['FULL']] for q in ids])
    q,recall,mrr,_=features.load_targets(ids)
    assignment=features.aligned_table(io.OUT/'shared/fold_assignments.csv',ids,['outer_fold'])
    outer=np.array([int(assignment[q]['outer_fold']) for q in ids])
    if args.stage=='train':
        io.require(not(io.OUT/'shared/training_started.json').exists(),'Training already started; no automatic refits')
        test=io.read_json(io.OUT/'shared/test_status.json'); io.require(test['status']=='PASSED' and test['frozen_source_hashes']==hashes(),'Matching synthetic/regression tests required')
        io.write_json(io.OUT/'shared/training_started.json',dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),ram=psutil.virtual_memory()._asdict()))
        start=time.perf_counter(); cpu=time.process_time(); process=psutil.Process(); peak=[process.memory_info().rss]; done=threading.Event()
        def sample() -> None:
            while not done.wait(.02): peak[0]=max(peak[0],process.memory_info().rss)
        thread=threading.Thread(target=sample,daemon=True); thread.start()
        try:
            summary,_,_=training.train_campaign(ids,x,q,outer,config)
        finally:
            done.set(); thread.join()
            io.write_json(io.OUT/'shared/campaign_runtime.json',dict(wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                peak_sampled_rss_bytes=peak[0],sample_interval_seconds=.02,ram_after=psutil.virtual_memory()._asdict(),
                notes='includes nested search, neural inner stopping/refit, prediction and checkpoint reload; one CPU thread; no external inference'))
        io.write_json(io.OUT/'shared/training_complete.json',dict(status='COMPLETED_AVAILABLE_FAMILIES',trained_folds=sum(r['fold']>=0 for r in summary),blocked_rows=sum(r['fold']<0 for r in summary)))
        print('Training complete; no all-647 final model fitted',flush=True)
        return 0
    io.require((io.OUT/'shared/training_complete.json').exists() and not(io.OUT/'acceptance_decision.json').exists(),'Complete training required; analysis already exists guard')
    result=oof_evaluation.evaluate_campaign(ids,q,recall,mrr,outer,config)
    runtime=io.read_json(io.OUT/'shared/campaign_runtime.json')
    r2_reporting.figures(result); r2_reporting.reports(result,runtime,manifest_input['feature_info'])
    io.write_json(io.OUT/'shared/preservation_checks.json',io.preserve())
    inventory=sorted({str(p.relative_to(ROOT)).replace('\\','/') for p in new_source}|{str(p.relative_to(ROOT)).replace('\\','/') for p in io.OUT.rglob('*') if p.is_file()}
        |{str((io.OUT/name).relative_to(ROOT)).replace('\\','/') for name in ('created_files.txt','manifest.json')})
    (io.OUT/'created_files.txt').write_text('\n'.join(inventory)+'\n',encoding='utf-8')
    versions={p:metadata.version(p) for p in ('numpy','scipy','scikit-learn','torch','matplotlib','joblib','pytest','psutil')}
    io.write_json(io.OUT/'manifest.json',dict(status='COMPLETED_R2_AVAILABLE_MODELS',timestamp_utc=datetime.now(timezone.utc).isoformat(),
        acceptance=result['acceptance'],runtime=runtime,packages=versions,python=sys.version,python_executable=sys.executable,platform=platform.platform(),
        source_hashes=hashes(),protocol_sha256=io.digest(io.OUT/'shared/protocol_freeze.json'),
        restrictions=dict(validation_outcomes=0,test_outcomes=0,new_ce_calls=0,new_embeddings=0,candidate_selection_reruns=0,external_providers=0,final_all_train_fit=False,R3=False,commit=False,push=False),
        outputs=[dict(path=str(p.relative_to(io.OUT)).replace('\\','/'),sha256=io.digest(p),bytes=p.stat().st_size) for p in sorted(io.OUT.rglob('*')) if p.is_file() and p.name!='manifest.json']))
    print(json.dumps(result['acceptance']),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
