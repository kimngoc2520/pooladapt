"""Evaluate saved OOF decisions against immutable R1 counterfactual outcomes."""
from __future__ import annotations
from collections import Counter
from typing import Any
import numpy as np
from . import r2_io as io
from .features import COSTS
from .router_models import decisions
from .router_statistics import paired_statistics,recovery,cost_mixture


def read_predictions(path: Any,ids: list[str],outer: np.ndarray) -> tuple[np.ndarray,list[int],str,str]:
    """Validate one exact OOF prediction per query/action and fold assignment."""
    data=list(io.rows(path)); mapping={q:i for i,q in enumerate(ids)}
    actions=sorted({int(r['action_id'][1:]) for r in data},key=lambda a:(COSTS[a],a))
    col={a:j for j,a in enumerate(actions)}; values=np.full((len(ids),len(actions)),np.nan); seen=set()
    for r in data:
        q=r['query_id']; a=int(r['action_id'][1:]); io.require(q in mapping and (q,a) not in seen,'OOF split/duplicate')
        i=mapping[q]; io.require(int(r['fold'])==outer[i],'OOF fold mismatch')
        values[i,col[a]]=float(r['score']); seen.add((q,a))
    io.require(len(data)==len(ids)*len(actions) and np.isfinite(values).all(),'OOF incomplete/nonfinite')
    return values,actions,data[0]['score_kind'],data[0]['model']


def training_static(quality: np.ndarray,outer: np.ndarray,actions: list[int],cap: int,penalty: float) -> np.ndarray:
    """Pick static strategy exclusively using each outer training partition."""
    chosen=np.empty(len(quality),dtype=int)
    for fold in range(5):
        score=quality[outer!=fold][:,actions].mean(axis=0,keepdims=True)
        chosen[outer==fold]=decisions(score,actions,COSTS,cap,penalty)[0]
    return chosen


def evaluate_campaign(ids: list[str],quality: np.ndarray,recall: np.ndarray,mrr: np.ndarray,
                      outer: np.ndarray,config: dict[str,Any]) -> dict[str,Any]:
    """Create all locked OOF summaries, comparisons, diagnostics and decisions."""
    n=len(ids); index=np.arange(n); metrics=(quality,recall,mrr)
    all_a=[]; all_b=[]; route_a=[]; route_b=[]; distributions=[]; diagnostics=[]; errors=[]; probabilities=[]
    recovery_rows=[]; switches=[]; matched_rows=[]; predictions=[]; feature_ablation=[]; fold_summary=[]
    vectors={}; chosen_map={}; reward_map={}; summaries={}; oracle_map={}
    def collect(phase: str,family: str,method: str,cap: int,penalty: float,chosen: np.ndarray | None,
                expected: np.ndarray | None = None,expected_cost: np.ndarray | None = None,
                is_oracle: bool = False) -> dict[str,Any]:
        feasible=[a for a in ([1,4,7] if phase=='r2a' else range(4) if family=='budget_only' else range(10)) if COSTS[a]<=cap]
        reward_matrix=quality-penalty*COSTS/100
        oracle=reward_matrix[:,feasible].max(axis=1); static_best=float(reward_matrix[:,feasible].mean(axis=0).max())
        if chosen is not None:
            observed=np.column_stack([v[index,chosen] for v in metrics]); cost=COSTS[chosen]
            row_reward=reward_matrix[index,chosen]
        else:
            observed=expected; cost=expected_cost; row_reward=observed[:,0]-penalty*cost/100
        key=(phase,family,method,cap,penalty)
        vectors[key]=observed[:,0]; reward_map[key]=row_reward; chosen_map[key]=chosen; oracle_map[key]=oracle
        row=dict(phase=phase,family=family,method=method,budget_cap=cap,penalty=penalty,
            ndcg_at_10=float(observed[:,0].mean()),recall_at_10=float(observed[:,1].mean()),mrr_at_10=float(observed[:,2].mean()),
            mean_ce_pairs=float(cost.mean()),median_ce_pairs=float(np.median(cost)),p95_ce_pairs=float(np.quantile(cost,.95)),
            ce_reduction=float(1-cost.mean()/100),budget_utilization=float(cost.mean()/cap),
            budget_violation_rate=float(np.mean(cost>cap)),mean_reward=float(row_reward.mean()),
            oracle_regret=float((oracle-row_reward).mean()),oracle_recovery=recovery(float(row_reward.mean()),static_best,float(oracle.mean())),
            delta_vs_anchor10=float(observed[:,0].mean()-quality[:,4].mean()),
            fraction_skip=float(np.mean(chosen==0)) if chosen is not None else '',
            max_action_share=max(Counter(chosen.tolist()).values())/n if chosen is not None else '',
            is_oracle=is_oracle,reference_kind='observed-outcome upper bound' if is_oracle else 'analytical expectation' if chosen is None else 'fixed or held-out decision')
        io.require(row['budget_violation_rate']==0,'Budget violation')
        summaries[key]=row; (all_a if phase=='r2a' else all_b).append(row)
        if chosen is not None:
            for i,q in enumerate(ids):
                record=dict(query_id=q,fold=int(outer[i]),family=family,method=method,budget_cap=cap,penalty=penalty,
                    action_id=f'A{chosen[i]}',observed_ndcg=float(observed[i,0]),observed_recall=float(observed[i,1]),observed_mrr=float(observed[i,2]),
                    logical_ce_pairs=float(cost[i]),observed_reward=float(row_reward[i]),oracle_regret=float(oracle[i]-row_reward[i]),
                    oracle_tie_agreement=bool(abs(oracle[i]-row_reward[i])<=1e-12),is_oracle=is_oracle)
                (route_a if phase=='r2a' else route_b).append(record)
            for a in feasible:
                distributions.append(dict(phase=phase,family=family,method=method,budget_cap=cap,penalty=penalty,action_id=f'A{a}',count=int(np.sum(chosen==a)),fraction=float(np.mean(chosen==a))))
            for fold in range(5):
                h=outer==fold
                fold_summary.append(dict(phase=phase,family=family,method=method,budget_cap=cap,penalty=penalty,fold=fold,
                    ndcg=float(observed[h,0].mean()),reward=float(row_reward[h].mean()),mean_ce_pairs=float(cost[h].mean()),
                    max_action_share=max(Counter(chosen[h].tolist()).values())/int(h.sum())))
        recovery_rows.append(dict(phase=phase,family=family,method=method,budget_cap=cap,penalty=penalty,
            metric='quality' if phase=='r2a' else 'reward',router=float(row_reward.mean()),
            baseline=float(quality[:,4].mean()) if phase=='r2a' else static_best,oracle=float(oracle.mean()),
            recovery=recovery(float(row_reward.mean()),float(quality[:,4].mean()) if phase=='r2a' else static_best,float(oracle.mean()))))
        return row
    for phase in ('r2a','r2b'):
        conditions=[(10,0)] if phase=='r2a' else [(cap,penalty) for cap in config['caps'] for penalty in config['lambdas']]
        for family in ('selection',) if phase=='r2a' else ('joint','budget_only'):
            available=[1,4,7] if phase=='r2a' else list(range(4)) if family=='budget_only' else list(range(10))
            for cap,penalty in conditions:
                feasible=[a for a in available if COSTS[a]<=cap]
                for a in feasible:
                    collect(phase,family,f'Fixed_A{a}',cap,penalty,np.repeat(a,n))
                collect(phase,family,'FoldBestStatic',cap,penalty,training_static(quality,outer,feasible,cap,penalty))
                observed=np.column_stack([v[:,feasible].mean(axis=1) for v in metrics])
                collect(phase,family,'ExpectedRandom',cap,penalty,None,observed,np.repeat(COSTS[feasible].mean(),n))
                win=decisions(quality[:,feasible],feasible,COSTS,cap,penalty)
                collect(phase,family,'Oracle',cap,penalty,win,is_oracle=True)
            for path in sorted((io.OUT/phase/'predictions').glob(f'{family}_*.csv')):
                predicted,actions,kind,model=read_predictions(path,ids,outer)
                if kind=='quality' or kind=='relative_gain':
                    target=quality[:,actions] if kind=='quality' else quality[:,actions]-quality[:,[4]]
                    for j,a in enumerate(actions):
                        delta=predicted[:,j]-target[:,j]
                        errors.append(dict(phase=phase,family=family,model=model,action_id=f'A{a}',score_kind=kind,
                            mae=float(np.mean(abs(delta))),rmse=float(np.sqrt(np.mean(delta**2))),prediction_variance=float(np.var(predicted[:,j]))))
                    # Absolute difficulty and action differences are different prediction tasks.
                    observed=quality[:,actions]; pred_centered=predicted-predicted.mean(axis=1,keepdims=True)
                    truth_centered=observed-observed.mean(axis=1,keepdims=True)
                    diagnostics.append(dict(phase=phase,family=family,model=model,metric='centered_between_action_rmse',value=float(np.sqrt(np.mean((pred_centered-truth_centered)**2)))))
                elif kind=='routing_logit':
                    from .soft_router import masked_distribution
                    penalty=0 if phase=='r2a' else .05
                    target=masked_distribution(quality[:,actions]-penalty*COSTS[actions]/100,np.ones(len(actions),dtype=bool))
                    z=predicted-predicted.max(axis=1,keepdims=True); prob=np.exp(z); prob/=prob.sum(axis=1,keepdims=True)
                    for label,array in [('soft_target',target),('predicted',prob)]:
                        entropy=-np.sum(array*np.log(np.maximum(array,1e-300)),axis=1)
                        diagnostics.append(dict(phase=phase,family=family,model=model,metric=f'{label}_entropy_mean',value=float(entropy.mean())))
                        diagnostics.append(dict(phase=phase,family=family,model=model,metric=f'{label}_entropy_fraction_near_uniform',value=float(np.mean(entropy>.95*np.log(len(actions))))))
                    for i,q in enumerate(ids):
                        for j,a in enumerate(actions):
                            probabilities.append(dict(phase=phase,family=family,model=model,query_id=q,action_id=f'A{a}',
                                routing_probability=float(prob[i,j]),reference_soft_reward_target=float(target[i,j]),
                                note='hard model trained on one-hot target' if model=='M5_HARD' else 'soft-label training; probabilities are not quality'))
                active_conditions=conditions if kind!='routing_logit' or phase=='r2a' else [(50,.05)]
                for cap,penalty in active_conditions:
                    chosen=decisions(predicted,actions,COSTS,cap,penalty,kind)
                    summary=collect(phase,family,model,cap,penalty,chosen)
                    if phase=='r2a':
                        delta=quality[index,chosen]-quality[:,4]; switch=chosen!=4
                        useful=(delta>1e-12)&switch; harmful=(delta<-1e-12)&switch; neutral=(abs(delta)<=1e-12)&switch
                        opportunity=quality[:,[1,4,7]].max(axis=1)-quality[:,4]>.005
                        switches.append(dict(method=model,changed=int(switch.sum()),useful=int(useful.sum()),harmful=int(harmful.sum()),neutral=int(neutral.sum()),
                            missed_beneficial=int(np.sum(opportunity & (delta<=1e-12))),opportunity_queries=int(opportunity.sum()),
                            useful_rate=float(useful.mean()),harmful_rate=float(harmful.mean()),neutral_rate=float(neutral.mean()),
                            switched_when_anchor_optimal=int(np.sum(switch & (quality[:,4]>=quality[:,[1,4,7]].max(axis=1)-1e-12)))))
                    else:
                        for reference,knots in [('prefix',[0,1,2,3]),('anchor',[0,4,5,6])]:
                            left,right,w=cost_mixture(summary['mean_ce_pairs'])
                            li=knots[[0,10,20,50].index(left)]; ri=knots[[0,10,20,50].index(right)]
                            reference_quality=(1-w)*quality[:,li]+w*quality[:,ri]
                            matched_rows.append(dict(family=family,model=model,budget_cap=cap,penalty=penalty,reference_family=reference,
                                lower_action=f'A{li}',upper_action=f'A{ri}',upper_probability=w,
                                router_mean_cost=summary['mean_ce_pairs'],reference_mean_cost=(1-w)*left+w*right,
                                router_quality=summary['ndcg_at_10'],reference_expected_quality=float(reference_quality.mean()),
                                quality_difference=float(summary['ndcg_at_10']-reference_quality.mean()),
                                interpretation='query-independent adjacent fixed-policy mixture; weights depend only on OOF realized mean cost'))
                        extra=COSTS[chosen]>10; gain=quality[index,chosen]-quality[:,4]
                        diagnostics.extend([dict(phase=phase,family=family,model=model+f'_B{cap}_L{penalty}',metric=label,value=float(value)) for label,value in
                            [('extra_cost_fraction',extra.mean()),('extra_cost_quality_improves_fraction',np.mean(extra & (gain>1e-12))),
                             ('extra_cost_neutral_or_harmful_fraction',np.mean(extra & (gain<=1e-12)))]] )
    comparisons=[]
    def compare(cid: str,phase: str,left: tuple,right: tuple,metric: str,primary: bool = False) -> None:
        source=vectors if metric=='ndcg_at_10' else reward_map
        comparisons.append(dict(id=cid,phase=phase,metric=metric,method=left[2],baseline=right[2],difference=source[left]-source[right],primary=primary))
    a=lambda method:('r2a','selection',method,10,0)
    b=lambda family,method:('r2b',family,method,50,.05)
    compare('C1','r2a',a('M2_FULL'),a('Fixed_A4'),'ndcg_at_10',True)
    compare('C2','r2a',a('M2_FULL'),a('M1_QUERY'),'ndcg_at_10',True)
    compare('C3','r2b',b('joint','M2_FULL'),b('budget_only','M2_FULL'),'reward',True)
    compare('C4','r2b',b('joint','M2_FULL'),b('joint','FoldBestStatic'),'reward',True)
    for key in summaries:
        if key[0]=='r2a' and key[2].startswith('M') and key[2]!='M2_FULL':
            compare('secondary_'+key[2],'r2a',key,a('Fixed_A4'),'ndcg_at_10')
    compare('secondary_B_pool_contribution','r2b',b('joint','M2_FULL'),b('joint','M1_QUERY'),'reward')
    compare('secondary_A_soft_hard','r2a',a('M4_SOFT'),a('M5_HARD'),'ndcg_at_10')
    compare('secondary_B_soft_hard','r2b',b('joint','M4_SOFT'),b('joint','M5_HARD'),'reward')
    stats=paired_statistics(comparisons,config['seed'],config['statistics']['bootstrap'])
    byid={r['comparison']:r for r in stats}
    c1,c3,c4=(byid[x] for x in ('C1','C3','C4'))
    status_a='PROMISING_FOR_VALIDATION' if c1['holm_p']<.05 and c1['ci95_low']>.005 else 'LIMITED_LEARNABILITY' if c1['ci95_high']<.005 else 'INCONCLUSIVE'
    status_b='PROMISING_FOR_VALIDATION' if all(c['holm_p']<.05 and c['ci95_low']>0 for c in (c3,c4)) else 'LIMITED_LEARNABILITY' if all(c['ci95_high']<=0 for c in (c3,c4)) else 'INCONCLUSIVE'
    best_a=max((r for r in all_a if r['method'].startswith('M')),key=lambda r:r['ndcg_at_10'])
    best_b=max((r for r in all_b if r['method'].startswith('M') and r['family']=='joint' and r['budget_cap']==50 and r['penalty']==.05),key=lambda r:r['mean_reward'])
    acceptance=dict(R2A=status_a,R2B=status_b,primary_method='M2_FULL; nested Ridge',
        R3_candidate='M2_FULL for '+','.join(p for p,s in [('R2A',status_a),('R2B',status_b)] if s=='PROMISING_FOR_VALIDATION') if 'PROMISING_FOR_VALIDATION' in (status_a,status_b) else None,
        R3_started=False,best_observed_exploratory_R2A=best_a['method'],best_observed_exploratory_R2B=best_b['method'],
        conclusions='Classification follows frozen primary criteria. Exploratory model ranking does not replace primary method.',
        limitations=['647 independent TRAIN queries; no fresh held-out evaluation','Conditional OOF bootstrap omits full model-refitting variability',
            'Incomplete SciFact qrels and OBSERVED_ONLY CE provenance','LightGBM dependency unavailable; optional family blocked',
            'MLP R2B only primary cap50/lambda0.05; no MLP sensitivity claims','Overlap features require pre-CE selection computation in production',
            'No text-duplicate group declaration found; query identities kept together','No final all-647 fit, model registration or deployment'])
    io.write_json(io.OUT/'acceptance_decision.json',acceptance)
    for phase,summary_rows,route_rows in [('r2a',all_a,route_a),('r2b',all_b,route_b)]:
        io.write_csv(io.OUT/phase/('quality_comparison.csv' if phase=='r2a' else 'reward_comparison.csv'),summary_rows)
        io.write_csv(io.OUT/phase/'routing_decisions.csv',route_rows)
        io.write_csv(io.OUT/phase/'strategy_distribution.csv',[r for r in distributions if r['phase']==phase])
        io.write_csv(io.OUT/phase/'oracle_recovery.csv',[r for r in recovery_rows if r['phase']==phase])
        io.write_csv(io.OUT/phase/'statistical_results.csv',[r for r in stats if r['phase']==phase])
    io.write_csv(io.OUT/'r2a/switch_diagnostics.csv',switches)
    io.write_csv(io.OUT/'r2b/cost_matched_comparison.csv',matched_rows)
    io.write_csv(io.OUT/'diagnostics/per_action_prediction_error.csv',errors)
    io.write_csv(io.OUT/'diagnostics/soft_probabilities.csv',probabilities)
    io.write_csv(io.OUT/'diagnostics/learning_diagnostics.csv',diagnostics)
    io.write_csv(io.OUT/'diagnostics/fold_variation.csv',fold_summary)
    io.write_csv(io.OUT/'shared/statistical_results.csv',stats)
    io.write_csv(io.OUT/'r2b/lambda_sensitivity.csv',[r for r in all_b if r['method'].startswith('M')])
    budget_rows=[]
    for key,row in summaries.items():
        if key[0]=='r2b' and key[1]=='joint' and key[2].startswith('M'):
            control=summaries.get(('r2b','budget_only',*key[2:]))
            if control:
                budget_rows.append(dict(model=key[2],budget_cap=key[3],penalty=key[4],joint_quality=row['ndcg_at_10'],budget_quality=control['ndcg_at_10'],
                    quality_difference=row['ndcg_at_10']-control['ndcg_at_10'],joint_mean_pairs=row['mean_ce_pairs'],budget_mean_pairs=control['mean_ce_pairs'],
                    cost_difference=row['mean_ce_pairs']-control['mean_ce_pairs'],joint_reward=row['mean_reward'],budget_reward=control['mean_reward'],
                    reward_difference=row['mean_reward']-control['mean_reward'],matched_realized_cost=abs(row['mean_ce_pairs']-control['mean_ce_pairs'])<1e-12))
    io.write_csv(io.OUT/'r2b/budget_only_comparison.csv',budget_rows)
    frontier=[]
    primary=[r for r in all_b if r['family']=='joint' and r['budget_cap']==50 and r['penalty']==.05 and not r['is_oracle']]
    for r in primary:
        dominated=any(s['ndcg_at_10']>=r['ndcg_at_10'] and s['mean_ce_pairs']<=r['mean_ce_pairs'] and
            (s['ndcg_at_10']>r['ndcg_at_10'] or s['mean_ce_pairs']<r['mean_ce_pairs']) for s in primary)
        frontier.append(dict(**r,pareto_dominated=dominated))
    io.write_csv(io.OUT/'r2b/quality_cost_frontier.csv',frontier)
    ablation=[r for r in all_a+all_b if r['method'] in {'M1_QUERY','M2_POOL','M2_FULL','M2_NO_DIVERSITY'} and (r['phase']=='r2a' or r['budget_cap']==50 and r['penalty']==.05)]
    io.write_csv(io.OUT/'ablations/feature_ablation.csv',ablation)
    io.write_csv(io.OUT/'ablations/model_ablation.csv',[r for r in all_a+all_b if r['method'].startswith('M') and (r['phase']=='r2a' or r['budget_cap']==50 and r['penalty']==.05)])
    io.write_csv(io.OUT/'diagnostics/error_analysis.csv',diagnostics)
    # Consolidate model-specific predictions without changing their score semantics.
    for phase,name in [('r2a','oof_predictions.csv'),('r2b','oof_quality_predictions.csv')]:
        data=[r for path in sorted((io.OUT/phase/'predictions').glob('*.csv')) for r in io.rows(path)]
        io.write_csv(io.OUT/phase/name,data)
    return dict(acceptance=acceptance,statistics=stats,r2a=all_a,r2b=all_b,budget_comparisons=budget_rows,
        matched_cost=matched_rows,diagnostics=diagnostics,switches=switches,frontier=frontier)
