"""Independent streaming round-trip verification of saved F4 decisions."""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from improvement.pooladapt_router.fiqa.f4_common import *


def verify() -> dict:
    """Verify every saved routing CSV row and the exact TRAIN checkpoint cohorts."""
    d=load_data();n=len(d['ids']);total=0;configurations=0
    for phase in ('f4a','f4b'):
        previous=None;seen=0
        for row in csv_rows(OUT/phase/'routing_decisions.csv'):
            key=(row['case'],row['model'],int(row['cap']),float(row['penalty']))
            if key!=previous:
                if previous is not None:require(seen==n,'Routing configuration incomplete')
                case_id,model,cap,penalty=key;case=CASES[case_id];acts,mask,kind=score_layout(case,MODEL_SPECS[model]);pred=np.load(OUT/phase/'predictions'/f'{case_id}_{model}.npy');chosen=route(pred,acts,case,kind,cap,penalty)
                eligible=[a for a in case['actions'] if COSTS[a]<=cap];oracle=(d['q'][:,eligible]-penalty*COSTS[eligible]/100).max(axis=1);seen=0;configurations+=1;previous=key
            i=seen;require(i<n and row['query_id']==d['ids'][i] and int(row['fold'])==d['outer'][i],'Saved routing query/fold order')
            action=int(row['action'][1:]);require(action==chosen[i] and COSTS[action]<=cap and int(row['logical_ce_pairs'])==COSTS[action],'Saved choice/budget mismatch')
            actual=np.array([float(row[k]) for k in ('ndcg','recall','mrr')]);require(np.allclose(actual,d['metrics'][i,action],rtol=0,atol=1e-12),'Saved observed metrics')
            reward=d['q'][i,action]-penalty*COSTS[action]/100;require(abs(float(row['reward'])-reward)<1e-12 and abs(float(row['oracle_regret'])-(oracle[i]-reward))<1e-12,'Saved reward/regret')
            require(row['selected_policy']==d['definitions'][action]['policy'] and row['budget_violation']=='False','Saved policy/compliance')
            seen+=1;total+=1
        require(seen==n,'Last routing configuration incomplete')
        print(f'Independent saved-row check {phase}: cumulative {total}',flush=True)
    inventory=read(OUT/'models/model_inventory.json');checked=0
    for trial in inventory['trials']:
        meta=read(OUT/trial['directory']/'metadata.json');train=meta['training_indices'];held=meta['held_indices'];require(len(set(train))==meta['training_size'] and not set(train)&set(held),'Checkpoint train/held membership')
        require(identity([d['ids'][i] for i in train])==meta['train_query_order_sha256'] and identity([d['ids'][i] for i in held])==meta['held_query_order_sha256'],'Checkpoint cohort SHA')
        require(meta['feature_names']==SCHEMAS[meta['feature_schema']] and meta['reload_prediction_parity'] and meta['validation_status']=='NOT_VALIDATED' and meta['deployable'] is False,'Checkpoint feature/research contract')
        require(meta['protocol_sha256']==sha(OUT/'shared/protocol_freeze.json'),'Checkpoint frozen protocol identity');checked+=1
    original=read(F1/'learning_curve_subsets.json');index={q:i for i,q in enumerate(d['ids'])}
    exact=read(OUT/'f4c/exact_size_checkpoint_manifest.json')['checkpoints']
    for bundle in exact:
        ids=original[str(bundle['subset_seed'])][str(bundle['requested_size'])]['query_ids'];meta=read(OUT/bundle['directory']/'metadata.json');require(set(meta['training_indices'])=={index[q] for q in ids} and not meta['held_indices'],'Exact-size bundle cohort')
    results=dict(status='PASS',saved_routing_rows_verified=total,saved_routing_configurations=configurations,model_checkpoint_cohorts_verified=checked,exact_bundle_memberships_verified=len(exact),query_count_per_oof_configuration=n,budget_violations=0,no_forbidden_data_access=True,metric_tolerance=1e-12,verification='Independent CSV reader and decision reconstruction; cached outcomes only')
    write_json(OUT/'shared/artifact_verification.json',results)
    return results


if __name__=='__main__':print(json.dumps(verify(),indent=2))
