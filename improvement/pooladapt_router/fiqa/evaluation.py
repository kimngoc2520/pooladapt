"""TRAIN-only CPU analysis over committed scores; never invokes a model."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .common import atomic,read,require,csv_write


def analyze(root: Path,ids: list[str],config: dict) -> None:
    """Export raw matrices, frozen rewards/targets and paired Oracle diagnostics."""
    from . import frozen_core as f
    out=root/'analysis'; out.mkdir(exist_ok=True)
    actions=(*f.ACTIONS,f.FULL); n=len(ids); costs=np.array([a.k/100 for a in f.ACTIONS])
    quality=np.empty((n,10)); features=np.empty((n,16)); full=np.empty(n)
    overlap=np.zeros((10,10)); identical_selections=np.zeros((10,10)); pair_counts=dict(attempted=0,successful=0,failed=0)
    with (out/'action_outcomes.csv').open('w',newline='',encoding='utf-8') as af,(out/'full100_references.csv').open('w',newline='',encoding='utf-8') as rf:
        fields=['query_id','action','ndcg','recall','mrr','logical_ce_pairs','ce_pair_ratio','ce_pair_reduction']
        aw=csv.DictWriter(af,fields,lineterminator='\n'); rw=csv.DictWriter(rf,fields,lineterminator='\n'); aw.writeheader(); rw.writeheader()
        for i,q in enumerate(ids):
            row=read(root/'outcomes'/f'q{i:05d}.json'); pre=read(root/'pre_ce'/f'q{i:05d}.json')
            ce=read(root/'ce'/f'q{i:05d}.json')
            require(row['query_id']==pre['query_id']==ce['query_id']==q,'Analysis query alignment')
            for key in pair_counts: pair_counts[key]+=ce[key+'_pairs']
            features[i]=[np.nan if x is None else x for x in pre['features']]
            for j,a in enumerate(actions):
                m=row['metrics'][a.id]; (rw if j==10 else aw).writerow(dict(query_id=q,action=a.id,**m))
                if j<10: quality[i,j]=m['ndcg']
                else: full[i]=m['ndcg']
            for j,a in enumerate(f.ACTIONS):
                left=set(pre['selected'][a.id])
                for k,b in enumerate(f.ACTIONS):
                    right=set(pre['selected'][b.id]); overlap[j,k]+=len(left&right)/len(left|right) if left|right else 1
                    identical_selections[j,k]+=left==right
    for name,array in [('quality_matrix',quality),('cost_vector',costs),('cost_matrix',np.broadcast_to(costs,quality.shape)),('feature_matrix',features),('full100_quality',full)]:
        np.save(out/(name+'.npy'),array,allow_pickle=False)
    atomic(out/'query_order.json',ids)
    atomic(out/'action_definitions.json',[dict(id=a.id,policy=a.policy,k=a.k) for a in actions])
    atomic(out/'feature_missingness_report.json',dict(rows=n,columns=16,counts=dict(zip(f.SCHEMAS['FULL'],np.isnan(features).sum(axis=0).tolist())),fitted_normalization=False))
    csv_write(out/'static_strategies.csv',[dict(action=a.id,mean_ndcg=float(quality[:,j].mean()),mean_pairs=a.k,reduction=1-a.k/100) for j,a in enumerate(f.ACTIONS)]+[dict(action=f.FULL.id,mean_ndcg=float(full.mean()),mean_pairs=100,reduction=0)])
    summaries=[]; winning=[]; same=[]
    for k in (10,20,50):
        mask=costs*100==k; ix=f.winners(quality,costs,mask); static=int(np.flatnonzero(mask)[np.argmax(quality[:,mask].mean(axis=0))])
        same.append(dict(k=k,oracle=float(quality[np.arange(n),ix].mean()),best_static=f.ACTIONS[static].id,static_quality=float(quality[:,static].mean()),headroom=float(quality[np.arange(n),ix].mean()-quality[:,static].mean())))
    for penalty in config['lambda_grid']:
        values=f.reward(quality,costs,penalty); np.save(out/f'reward_lambda_{penalty:g}.npy',values,allow_pickle=False)
        for cap in config['budget_caps']:
            mask=costs*100<=cap; budget=mask&(np.arange(10)<4)
            joint=f.winners(values,costs,mask); bw=f.winners(values,costs,budget)
            static=int(np.flatnonzero(mask)[np.argmax(values[:,mask].mean(axis=0))]); observed=values[np.arange(n),joint]
            targets=f.soft_targets(values,mask,config['soft_target_temperature'])
            require(np.allclose(targets.sum(axis=1),1) and (targets[:,~mask]==0).all(),'Soft-target normalization')
            np.save(out/f'soft_targets_cap{cap}_lambda{penalty:g}.npy',targets,allow_pickle=False)
            sorted_values=np.sort(values[:,mask],axis=1); margins=sorted_values[:,-1]-sorted_values[:,-2]
            np.save(out/f'oracle_choices_cap{cap}_lambda{penalty:g}.npy',np.column_stack((joint,bw,margins)),allow_pickle=False)
            summaries.append(dict(cap=cap,penalty=penalty,best_static=f.ACTIONS[static].id,static_reward=float(values[:,static].mean()),joint_reward=float(observed.mean()),budget_only_reward=float(values[np.arange(n),bw].mean()),headroom=float(observed.mean()-values[:,static].mean()),joint_mean_pairs=float(costs[joint].mean()*100),joint_quality=float(quality[np.arange(n),joint].mean()),budget_mean_pairs=float(costs[bw].mean()*100),budget_quality=float(quality[np.arange(n),bw].mean()),mean_reward_margin=float(margins.mean()),positive_margin_fraction=float(np.mean(margins>1e-12))))
            for j,a in enumerate(f.ACTIONS): winning.append(dict(cap=cap,penalty=penalty,action=a.id,joint_count=int(np.sum(joint==j)),budget_count=int(np.sum(bw==j))))
    csv_write(out/'oracle_summary.csv',summaries); csv_write(out/'same_budget_oracle.csv',same); csv_write(out/'winning_distribution.csv',winning)
    csv_write(out/'selection_overlap.csv',[dict(left=a.id,right=b.id,mean_jaccard=float(overlap[j,k]/n),identical_fraction=float(identical_selections[j,k]/n)) for j,a in enumerate(f.ACTIONS) for k,b in enumerate(f.ACTIONS)])
    spread=np.ptp(quality,axis=1)
    atomic(out/'supervision_diagnostics.json',dict(queries=n,action_outcomes=n*10,full100_references=n,ce_pairs=n*100,pair_counts=pair_counts,identical_quality_fraction=float(np.mean(spread<=1e-12)),informative_supervision_fraction=float(np.mean(spread>1e-12)),tie_tolerance=1e-12,interpretation='Observed TRAIN Oracle upper bounds, not learned Router performance. Unmatched-cost comparisons are labeled in bootstrap.'))
    print('[09/10] Paired query bootstrap: '+str(config['bootstrap']['resamples'])+' resamples; chunks <=250',flush=True)
    csv_write(out/'bootstrap.csv',f.bootstrap(quality,costs,config))
    atomic(out/'reproduction.json',dict(protocol=config,steps=['Verify input/source identity in identity.json','Read query_order.json and per-query stage caches','Use frozen_core actions/features/reward/soft_targets/bootstrap','No additional inference for offline replay; no Router training'],complete=True))
