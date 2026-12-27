"""Frozen TRAIN-only action analyses and transparent supervision diagnostics."""
from __future__ import annotations
from collections import Counter
from typing import Any
import numpy as np
from .io import OUT, write_csv, write_json
from .oracle import winners, matched_cost, bootstrap
from .rewards import reward, soft_targets
from .strategies import ACTIONS


def analyze(train: list[str], quality: np.ndarray, config: dict[str,Any], selections: dict[str,dict[str,list[str]]]) -> dict[str,Any]:
    """Write raw matrices, masked rewards, Oracles, bootstrap and decision."""
    n=len(train); costs=np.array([a.k/100 for a in ACTIONS]); arange=np.arange(n)
    for name,values in [('quality_matrix',quality),('cost_matrix',np.tile(costs,(n,1)))]:
        write_csv(OUT/(name+'.csv'),[dict(query_id=q,**{a.id:float(values[i,j]) for j,a in enumerate(ACTIONS)}) for i,q in enumerate(train)])
    reward_rows=[]; soft_rows=[]; oracle_rows=[]; diagnostics=[]; margins=[]; winning=[]
    def diag(context: str,metric: str,value: float,action: str = '') -> None:
        diagnostics.append(dict(context=context,metric=metric,action_id=action,value=float(value),train_queries=n))
    spreads=np.ptp(quality,axis=1)
    diag('all','identical_action_quality_fraction',np.mean(spreads<=1e-12))
    diag('all','meaningful_quality_spread_fraction',np.mean(spreads>.005))
    diag('all','positive_oracle_quality_gain_over_skip_fraction',np.mean(quality.max(axis=1)-quality[:,0]>.005))
    for penalty in config['lambda_grid']:
        r=reward(quality,costs,penalty)
        for i,q in enumerate(train):
            for j,a in enumerate(ACTIONS):
                reward_rows.append(dict(query_id=q,action_id=a.id,penalty=penalty,quality=float(quality[i,j]),cost=float(costs[j]),reward=float(r[i,j])))
        for cap in config['budget_caps']:
            feasible=costs*100<=cap
            p=soft_targets(r,feasible,config['soft_targets']['temperature'])
            joint=winners(r,costs,feasible); budget=winners(r,costs,feasible&(np.arange(10)<4))
            static=int(winners(r.mean(axis=0,keepdims=True),costs,feasible)[0])
            budget_static=int(winners(r.mean(axis=0,keepdims=True),costs,feasible&(np.arange(10)<4))[0])
            context=f'B{cap}_lambda{penalty}'
            sorted_r=np.sort(r[:,feasible],axis=1)
            margin=sorted_r[:,-1]-sorted_r[:,-2]
            diag(context,'reward_top_tie_fraction',np.mean(margin<=1e-12))
            diag(context,'reward_margin_mean',np.mean(margin))
            diag(context,'reward_margin_median',np.median(margin))
            diag(context,'reward_margin_p95',np.quantile(margin,.95))
            counts=Counter(joint.tolist())
            diag(context,'oracle_max_action_share',max(counts.values())/n)
            for j,a in enumerate(ACTIONS):
                diag(context,'winner_fraction',counts[j]/n,a.id)
                winning.append(dict(budget_cap=cap,penalty=penalty,action_id=a.id,count=counts[j],fraction=counts[j]/n))
            for i,q in enumerate(train):
                margins.append(dict(query_id=q,budget_cap=cap,penalty=penalty,top1_top2_reward_margin=float(margin[i]),winner=ACTIONS[joint[i]].id))
                for j,a in enumerate(ACTIONS):
                    soft_rows.append(dict(query_id=q,action_id=a.id,budget_cap=cap,penalty=penalty,feasible=bool(feasible[j]),temperature=.1,probability=float(p[i,j])))
            for name,chosen in [('best_static',np.repeat(static,n)),('oracle_joint',joint),('oracle_budget_only',budget),('best_static_budget_only',np.repeat(budget_static,n))]:
                oracle_rows.append(dict(budget_cap=cap,penalty=penalty,method=name,
                    static_action=ACTIONS[int(chosen[0])].id if 'static' in name else '',
                    quality=float(quality[arange,chosen].mean()),mean_ce_pairs=float((costs[chosen]*100).mean()),
                    reward=float(r[arange,chosen].mean()),
                    reward_headroom_over_static=float(r[arange,joint].mean()-r[:,static].mean()) if name=='oracle_joint' else ''))
    write_csv(OUT/'reward_matrix.csv',reward_rows); write_csv(OUT/'soft_targets.csv',soft_rows)
    write_csv(OUT/'oracle_summary.csv',oracle_rows); write_csv(OUT/'reward_margins.csv',margins)
    write_csv(OUT/'winning_actions.csv',winning)
    same=[]; differences=[]
    for offset,k in enumerate((10,20,50)):
        ix=np.array([1,4,7])+offset; q=quality[:,ix]; best=int(q.mean(axis=0).argmax())
        perquery=q.max(axis=1); delta=perquery-q[:,0]
        sw=winners(q,np.zeros(3),np.ones(3,dtype=bool))
        useful_winners=[int(np.sum((sw==j)&(q[:,j]-q[:,0]>.005))) for j in (1,2)]
        for name,value in [('selector_helps_prefix_fraction',np.mean(delta>.005)),('all_selector_quality_equal_fraction',np.mean(np.ptp(q,axis=1)<=1e-12))]:
            diag(f'K{k}',name,value)
        for j,policy in enumerate(('prefix','anchor','coverage')):
            d=q[:,j]-q[:,0]
            diag(f'K{k}','positive_vs_prefix_fraction',np.mean(d>1e-12),ACTIONS[ix[j]].id)
            diag(f'K{k}','negative_vs_prefix_fraction',np.mean(d<-1e-12),ACTIONS[ix[j]].id)
            diag(f'K{k}','zero_vs_prefix_fraction',np.mean(abs(d)<=1e-12),ACTIONS[ix[j]].id)
            for i,qid in enumerate(train):
                differences.append(dict(query_id=qid,budget=k,selector=policy,quality_difference_vs_prefix=float(d[i])))
        counts=Counter(sw.tolist())
        # A useful action must win on queries where not all selectors tie.
        useful_action_count=sum(np.sum((sw==j)&(np.ptp(q,axis=1)>.005))>=int(np.ceil(.01*n)) for j in range(3))
        same.append(dict(budget=k,prefix_quality=float(q[:,0].mean()),anchor_quality=float(q[:,1].mean()),
            coverage_quality=float(q[:,2].mean()),best_static_action=ACTIONS[ix[best]].id,
            best_static_quality=float(q[:,best].mean()),oracle_quality=float(perquery.mean()),
            headroom=float(perquery.mean()-q[:,best].mean()),selector_helps_prefix_fraction=float(np.mean(delta>.005)),
            useful_action_count=int(useful_action_count),anchor_useful_wins=useful_winners[0],coverage_useful_wins=useful_winners[1],
            prefix_wins=counts[0],anchor_wins=counts[1],coverage_wins=counts[2]))
    write_csv(OUT/'same_budget_headroom.csv',same)
    write_csv(OUT/'per_query_selector_differences.csv',differences)
    overlaps=[]
    for a in ACTIONS[1:]:
        for b in ACTIONS[1:]:
            jac=[]; shared=[]; exact=[]
            for q in train:
                left=set(selections[q][a.id]); right=set(selections[q][b.id])
                jac.append(len(left&right)/len(left|right)); shared.append(len(left&right)/min(a.k,b.k)); exact.append(left==right)
            overlaps.append(dict(action_a=a.id,action_b=b.id,mean_jaccard=float(np.mean(jac)),
                mean_intersection_over_smaller=float(np.mean(shared)),identical_set_fraction=float(np.mean(exact))))
    write_csv(OUT/'selection_overlap.csv',overlaps)
    for a in ACTIONS[1:]:
        frequencies=Counter(d for q in train for d in selections[q][a.id])
        diag('all','unique_selected_document_ids',len(frequencies),a.id)
        diag('all','maximum_document_selection_share',max(frequencies.values())/n,a.id)
    for j,a in enumerate(ACTIONS):
        for h,b in enumerate(ACTIONS[:j]):
            diag('redundancy','identical_quality_fraction',np.mean(abs(quality[:,j]-quality[:,h])<=1e-12),f'{b.id}/{a.id}')
    write_csv(OUT/'supervision_diagnostics.csv',diagnostics)
    boot=bootstrap(quality,costs,config); write_csv(OUT/'bootstrap_results.csv',boot)
    matched=[]
    # Equal realized mean-cost ceiling, not just equal maximum K.
    for cap in config['budget_caps']:
        feasible=costs*100<=cap; prefix=feasible&(np.arange(10)<4)
        for penalty in config['lambda_grid']:
            r=reward(quality,costs,penalty); bw=winners(r,costs,prefix)
            ceiling=float(costs[bw].mean())
            left=matched_cost(quality,costs,prefix,ceiling); right=matched_cost(quality,costs,feasible,ceiling)
            matched.append(dict(budget_cap=cap,penalty=penalty,mean_pairs_ceiling=ceiling*100,
                budget_only_quality=left['quality'],joint_quality=right['quality'],
                quality_gap=right['quality']-left['quality'],budget_only_actual_pairs=left['mean_pairs'],
                joint_actual_pairs=right['mean_pairs'],fractional_variables=right['fractional_variables'],
                interpretation='fractional Oracle LP upper bounds at common mean ceiling; actual costs may differ; no CI'))
    write_csv(OUT/'matched_cost_oracle.csv',matched)
    intervals={r['budget']:r for r in boot if r['comparison']=='same_budget'}
    promising=any(intervals[r['budget']]['ci95_low']>.005 and r['selector_helps_prefix_fraction']>=.05 and r['useful_action_count']>=2 for r in same)
    limited=all(r['ci95_high']<.005 for r in intervals.values())
    status='PROMISING' if promising else 'LIMITED_HEADROOM' if limited else 'INCONCLUSIVE'
    decision=dict(classification=status,train_queries=n,action_outcomes=n*10,full_reference_outcomes=n,
        new_model_inference_pairs=0,ce_provenance='OBSERVED_ONLY',validation_outcomes_computed=0,test_access=False,
        r2_recommendation='A bounded, separately frozen CPU learning pilot is justified by available headroom; predictability remains unproven.' if promising else 'Do not advance a joint learned Router yet; resolve limited or uncertain matched-cost selector headroom first.',
        training_executed=False,training_compute_estimate='Planning only: 647 query rows x ~13 historical aggregate features, 10 soft targets; shallow linear/tree model on 1-2 CPU threads, seconds to minutes per fit and <1 GB incremental RAM expected, unbenchmarked; five folds minutes, no CE/embedding inference.',
        criteria='predeclared same-K quality delta0.005, query support5%, at least2 useful actions with >=1% wins',
        supervision_independent_units=n,limitations=['TRAIN exploratory only; no guarantee of learnability',
          'Sparse/incomplete relevance judgments; zero gain is not nonrelevance','CE cache provenance OBSERVED_ONLY',
          'Imported embeddings differ in runtime from historical retrieval; no bitwise equivalence claim',
          'LP is a fractional upper bound; no bootstrap CI; same-K is primary matched-cost evidence',
          'Useful-action ties favor prefix and may reduce apparent action diversity'])
    write_json(OUT/'feasibility_decision.json',decision)
    return dict(decision=decision,same=same,oracle=oracle_rows,bootstrap=boot,diagnostics=diagnostics,matched=matched)
