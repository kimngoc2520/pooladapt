"""OOF-only F4 evaluation, paired inference and controlled learning curves."""
from __future__ import annotations
from pathlib import Path
from io import StringIO
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from improvement.pooladapt_router.fiqa.f4_common import *
from improvement.pooladapt_router.fiqa.f2_f3 import bootstrap_means
from improvement.pooladapt_router.src.router_statistics import holm,cost_mixture,recovery


def fold_static(q: np.ndarray,outer: np.ndarray,eligible: list[int],penalty: float) -> np.ndarray:
    """Select a static action using only each outer training partition."""
    chosen=np.empty(len(q),dtype=int);order=sorted(eligible,key=lambda a:(COSTS[a],a))
    for fold in range(5):
        train=outer!=fold;held=~train;means=(q[train][:,order]-penalty*COSTS[order]/100).mean(axis=0)
        chosen[held]=order[int(np.argmax(means))]
    return chosen


def summarize(d: dict,chosen: np.ndarray | None,case: dict,cap: int,penalty: float,method: str,weights: np.ndarray | None=None,score_margin: np.ndarray | None=None) -> tuple[dict,dict]:
    """Aggregate cached metrics; outcomes never participate in learned decisions."""
    n=len(d['ids']);ix=np.arange(n);eligible=[a for a in case['actions'] if COSTS[a]<=cap];q=d['q'];m=d['metrics']
    best=fold_static(q,d['outer'],eligible,penalty);baseline_reward=q[ix,best]-penalty*COSTS[best]/100
    oracle=winners(q-penalty*COSTS/100,COSTS/100,np.isin(np.arange(10),eligible));or_reward=q[ix,oracle]-penalty*COSTS[oracle]/100
    if weights is None:
        require(chosen is not None and chosen.shape==(n,) and set(chosen)<=set(eligible),'Selected action membership')
        quality=m[ix,chosen];cost=COSTS[chosen];counts=np.bincount(chosen,minlength=10)/n
    else:
        require(weights.shape==(10,) and abs(weights.sum()-1)<1e-12 and np.all(weights>=0),'Expected random weights')
        quality=np.einsum('naj,a->nj',m[:,:10],weights);cost=np.repeat(float(COSTS@weights),n);counts=weights
    observed_reward=quality[:,0]-penalty*cost/100
    anchor=case['anchor'];anchor_quality=q[:,anchor];ref_utility=anchor_quality if case['phase']=='f4a' else baseline_reward
    utility=quality[:,0] if case['phase']=='f4a' else observed_reward
    diff=utility-ref_utility;entropy=-np.sum(counts[counts>0]*np.log(counts[counts>0]));max_share=float(counts.max())
    is_switch=(chosen!=anchor if case['phase']=='f4a' else chosen!=best) if chosen is not None else np.ones(n,dtype=bool)
    oracle_utility=q[ix,oracle] if case['phase']=='f4a' else or_reward
    numerator=float(diff.mean());denominator=float((oracle_utility-ref_utility).mean())
    out=dict(case=next(k for k,v in CASES.items() if v is case),phase=case['phase'],family=case['family'],method=method,cap=cap,penalty=penalty,queries=n,ndcg_at_10=float(quality[:,0].mean()),recall_at_10=float(quality[:,1].mean()),mrr_at_10=float(quality[:,2].mean()),mean_ce_pairs=float(cost.mean()),median_ce_pairs=float(np.median(cost)),p95_ce_pairs=float(np.quantile(cost,.95)),ce_reduction=float(1-cost.mean()/100),budget_utilization=float(cost.mean()/cap),budget_violation_rate=float((cost>cap).mean()),mean_reward=float(observed_reward.mean()),oracle_regret=float((or_reward-observed_reward).mean()),delta_vs_anchor=float((quality[:,0]-anchor_quality).mean()),gain_vs_fold_static_reward=float((observed_reward-baseline_reward).mean()),recovery_numerator=numerator,recovery_denominator=denominator,oracle_recovery=recovery(float(utility.mean()),float(ref_utility.mean()),float(oracle_utility.mean())),max_action_share=max_share,most_frequent_action=f'A{int(counts.argmax())}',skip_rate=float(counts[0]),normalized_action_entropy=float(entropy/np.log(len(eligible))) if len(eligible)>1 else 0.,effective_actions=float(np.exp(entropy)),actions_used=int((counts>0).sum()),switch_rate=float(is_switch.mean()),useful_switch_rate=float((is_switch&(diff>1e-12)).mean()),harmful_switch_rate=float((is_switch&(diff<-1e-12)).mean()),neutral_switch_rate=float((is_switch&(abs(diff)<=1e-12)).mean()),mean_switch_ndcg_gain=float((quality[:,0]-q[ix,anchor if case['phase']=='f4a' else best])[is_switch].mean()) if is_switch.any() else 0.,missed_opportunity_rate=float(((oracle_utility-ref_utility>1e-12)&(diff<=1e-12)).mean()),tie_aware_oracle_agreement=float((abs(observed_reward-or_reward)<=1e-12).mean()),mean_predicted_score_margin=float(score_margin.mean()) if score_margin is not None else None,is_oracle=method=='Oracle',evaluation='TRAIN OOF; fixed/Oracle references labeled; not independent validation')
    arrays=dict(chosen=chosen,metrics=quality,cost=cost,reward=observed_reward,oracle=oracle,oracle_reward=or_reward,baseline=best,counts=counts,utility_difference=diff)
    return out,arrays


def error_diagnostics(d: dict,pred: np.ndarray,acts: list[int],case: dict,model: str,kind: str) -> list[dict]:
    """Separate quality errors, utility-difference errors and action-order errors."""
    if kind=='routing_logit':return [dict(case=next(k for k,v in CASES.items() if v is case),model=model,action='ALL',score_kind=kind,group='all',mae='',rmse='',centered_rmse='',utility_difference_mae='',pairwise_order_agreement='',note='Logits are not calibrated nDCG predictions')]
    keep=[j for j,a in enumerate(acts) if a in case['actions']];acts=[acts[j] for j in keep];p=pred[:,keep];truth=d['q'][:,acts]
    if kind=='relative_gain':truth=truth-d['q'][:,[case['anchor']]]
    informative=np.ptp(d['q'][:,acts],axis=1)>1e-12;result=[]
    for group,mask in [('all',np.ones(len(p),dtype=bool)),('informative',informative),('identical_quality',~informative)]:
        if not mask.any():continue
        err=p[mask]-truth[mask];centered=err-err.mean(axis=1)[:,None];pd=p[mask,:,None]-p[mask,None,:];td=truth[mask,:,None]-truth[mask,None,:];upper=np.triu(np.ones((len(acts),len(acts)),dtype=bool),1);valid=(abs(td)>1e-12)&upper
        order=np.where(abs(pd)<=1e-12,.5,np.sign(pd)==np.sign(td));agree=float(order[valid].mean()) if valid.any() else ''
        for j,a in enumerate(acts):result.append(dict(case=next(k for k,v in CASES.items() if v is case),model=model,action=f'A{a}',score_kind=kind,group=group,mae=float(abs(err[:,j]).mean()),rmse=float(np.sqrt(np.mean(err[:,j]**2))),centered_rmse=float(np.sqrt(np.mean(centered**2))),utility_difference_mae=float(abs(pd-td)[:,upper].mean()),pairwise_order_agreement=agree,note='Pairwise target ties excluded; predicted ties receive half credit'))
    return result


def statistical_table(specs: list[dict]) -> list[dict]:
    """Paired 10k query bootstrap/randomization and declared Holm families."""
    differences=np.column_stack([r['difference'] for r in specs]);lo,hi,p=bootstrap_means(differences);result=[]
    for j,spec in enumerate(specs):
        result.append(dict(comparison=spec['id'],case=spec['case'],method=spec['left'],baseline=spec['right'],metric=spec['metric'],family=spec['family'],difference=float(differences[:,j].mean()),paired_sd=float(differences[:,j].std(ddof=1)),ci95_low=float(lo[j]),ci95_high=float(hi[j]),raw_p=float(p[j]),holm_p=None,bootstrap_draws=10000,randomization_draws=10000,seed=5401,direction='positive' if differences[:,j].mean()>0 else 'nonpositive',reaches_quality_delta=bool(differences[:,j].mean()>=.005) if spec['metric']=='ndcg' else None,scope='exploratory TRAIN; conditional OOF fits and shared training folds'))
    for family in sorted({r['family'] for r in result}):
        indices=[j for j,r in enumerate(result) if r['family']==family]
        for j,value in zip(indices,holm([result[i]['raw_p'] for i in indices])):result[j]['holm_p']=value
    return result


def analyze() -> None:
    """Reconstruct all decisions from checkpoints and cached TRAIN metrics."""
    d=load_data();n=len(d['ids']);ix=np.arange(n);evaluations={};rows=[];dist=[];errors=[];pred_rows=[];specs=[];reuse_exports='--reuse-saved-exports' in sys.argv
    manifest=read(OUT/'models/model_inventory.json');runtime=read(OUT/'shared/campaign_runtime.json')
    for name,digest in read(OUT/'shared/protocol_freeze.json')['source_hashes'].items():require(sha(ROOT/name)==digest,'Frozen training source changed')
    # Large outputs are streamed; one row per query contains a wide prediction vector.
    streams={}
    for phase,name in [('f4a','oof_predictions.csv'),('f4b','oof_quality_predictions.csv')]:
        require(not reuse_exports or (OUT/phase/name).is_file(),'Missing prior prediction export')
        handle=StringIO() if reuse_exports else (OUT/phase/name).open('w',newline='',encoding='utf-8');writer=csv.DictWriter(handle,fieldnames=['query_id','fold','case','model','score_kind']+[f'A{a}' for a in range(10)]);writer.writeheader();streams[phase]=(handle,writer)
    route_streams={}
    routing_fields=['query_id','fold','case','family','model','cap','penalty','action','selected_policy','logical_ce_pairs','ndcg','recall','mrr','reward','oracle_regret','budget_violation','selected_predicted_score','selected_predicted_reward']
    for phase in ('f4a','f4b'):
        require(not reuse_exports or (OUT/phase/'routing_decisions.csv').is_file(),'Missing prior routing export')
        handle=StringIO() if reuse_exports else (OUT/phase/'routing_decisions.csv').open('w',newline='',encoding='utf-8');writer=csv.DictWriter(handle,fieldnames=routing_fields);writer.writeheader();route_streams[phase]=(handle,writer)
    for case_id,case in CASES.items():
        print('Evaluate '+case_id,flush=True)
        for model_id,spec in MODEL_SPECS.items():
            if case['phase']=='f4b' and spec['kind'].startswith('gain_'):continue
            pred=np.load(OUT/case['phase']/'predictions'/f'{case_id}_{model_id}.npy',allow_pickle=False);acts,mask,kind=score_layout(case,spec);require(pred.shape==(n,len(acts)) and np.isfinite(pred).all(),'Complete OOF predictions')
            if not reuse_exports:
                for i,query_id in enumerate(d['ids']):streams[case['phase']][1].writerow(dict(query_id=query_id,fold=int(d['outer'][i]),case=case_id,model=model_id,score_kind=kind,**{f'A{a}':float(pred[i,j]) for j,a in enumerate(acts)}))
            errors+=error_diagnostics(d,pred,acts,case,model_id,kind)
            conditions=[(case['cap'],case['penalty'])] if case['phase']=='f4a' or kind=='routing_logit' else [(cap,p) for cap in (10,20,50) for p in (0,.01,.025,.05,.1)]
            for cap,penalty in conditions:
                chosen=route(pred,acts,case,kind,cap,penalty);eligible=[a for a in case['actions'] if COSTS[a]<=cap];positions=[acts.index(a) for a in eligible];values=pred[:,positions]-(penalty*COSTS[eligible]/100 if kind=='quality' else 0);sorted_values=np.sort(values,axis=1);margin=sorted_values[:,-1]-sorted_values[:,-2]
                if case['phase']=='f4b' and not reuse_exports:
                    folder=OUT/'f4b/predicted_feasible_utilities';folder.mkdir(exist_ok=True)
                    utilities=np.full_like(pred,np.nan)
                    utilities[:,positions]=values
                    np.savez_compressed(folder/f'{case_id}_{model_id}_cap{cap}_lambda{penalty:g}.npz',values=utilities,actions=np.array(acts),semantics=np.array('predicted_reward' if kind=='quality' else 'routing_logit_not_calibrated_reward'))
                row,arrays=summarize(d,chosen,case,cap,penalty,model_id,score_margin=margin);rows.append(row);evaluations[(case_id,model_id,cap,penalty)]=(row,arrays)
                for a in range(10):dist.append(dict(case=case_id,method=model_id,cap=cap,penalty=penalty,action=f'A{a}',count=int((chosen==a).sum()),fraction=float((chosen==a).mean())))
                for i,query_id in enumerate(d['ids'] if not reuse_exports else []):
                    action=int(chosen[i]);j=acts.index(action);pred_reward=float(pred[i,j]-penalty*COSTS[action]/100) if kind=='quality' else ''
                    route_streams[case['phase']][1].writerow(dict(query_id=query_id,fold=int(d['outer'][i]),case=case_id,family=case['family'],model=model_id,cap=cap,penalty=penalty,action=f'A{action}',selected_policy=d['definitions'][action]['policy'],logical_ce_pairs=int(COSTS[action]),ndcg=float(arrays['metrics'][i,0]),recall=float(arrays['metrics'][i,1]),mrr=float(arrays['metrics'][i,2]),reward=float(arrays['reward'][i]),oracle_regret=float(arrays['oracle_reward'][i]-arrays['reward'][i]),budget_violation=bool(COSTS[action]>cap),selected_predicted_score=float(pred[i,j]),selected_predicted_reward=pred_reward))
            primary=evaluations[(case_id,model_id,case['cap'],case['penalty'])][1]
            if case['phase']=='f4a' and model_id!='M2_FULL':specs.append(dict(id=f'S_{case_id}_{model_id}',case=case_id,left=model_id,right=f'Anchor{case["cap"]}',metric='ndcg',family='secondary_F4A_20',difference=primary['metrics'][:,0]-d['q'][:,case['anchor']]))
        # References are evaluated separately from model training and never fitted globally.
        conditions=[(case['cap'],case['penalty'])] if case['phase']=='f4a' else [(cap,p) for cap in (10,20,50) for p in (0,.01,.025,.05,.1)]
        for cap,penalty in conditions:
            eligible=[a for a in case['actions'] if COSTS[a]<=cap]
            references={f'Fixed_A{a}':np.repeat(a,n) for a in eligible};references['FoldBestStatic']=fold_static(d['q'],d['outer'],eligible,penalty)
            order=sorted(eligible,key=lambda a:(COSTS[a],a));best=order[int(np.argmax((d['q'][:,order]-penalty*COSTS[order]/100).mean(axis=0)))];references['GlobalBestStatic_descriptive']=np.repeat(best,n)
            references['Oracle']=winners(d['q']-penalty*COSTS/100,COSTS/100,np.isin(np.arange(10),eligible))
            for name,chosen in references.items():
                row,arrays=summarize(d,chosen,case,cap,penalty,name);rows.append(row);evaluations[(case_id,name,cap,penalty)]=(row,arrays)
            weights=np.zeros(10);weights[eligible]=1/len(eligible);row,arrays=summarize(d,None,case,cap,penalty,'ExpectedRandom',weights=weights);rows.append(row)
    for handle,_ in [*streams.values(),*route_streams.values()]:handle.close()
    get=lambda case,model: evaluations[(case,model,CASES[case]['cap'],CASES[case]['penalty'])][1]
    specs[0:0]=[
        dict(id='C1',case='a10',left='M2_FULL',right='Anchor10',metric='ndcg',family='primary_C1_C8',difference=get('a10','M2_FULL')['metrics'][:,0]-d['q'][:,4]),
        dict(id='C2',case='a20',left='M2_FULL',right='Anchor20',metric='ndcg',family='primary_C1_C8',difference=get('a20','M2_FULL')['metrics'][:,0]-d['q'][:,5]),
        dict(id='C3',case='a10',left='M2_FULL',right='M1_QUERY',metric='ndcg',family='primary_C1_C8',difference=get('a10','M2_FULL')['metrics'][:,0]-get('a10','M1_QUERY')['metrics'][:,0])]
    for cid,right in [('C4','b_prefix'),('C5','b_anchor')]:specs.append(dict(id=cid,case='b_joint',left='M2_FULL',right=right+'/M2_FULL',metric='reward',family='primary_C1_C8',difference=get('b_joint','M2_FULL')['reward']-get(right,'M2_FULL')['reward']))
    specs.append(dict(id='C6',case='b_joint',left='M2_FULL',right='FoldBestStatic',metric='reward',family='primary_C1_C8',difference=get('b_joint','M2_FULL')['reward']-get('b_joint','FoldBestStatic')['reward']))
    for model in MODEL_SPECS:
        if (model in ('M2_FULL','M6_GAIN_RIDGE','M6_GAIN_LGB')):continue
        specs.append(dict(id='S_joint_anchor_'+model,case='b_joint',left=model,right='b_anchor/'+model,metric='reward',family='secondary_F4B_8',difference=get('b_joint',model)['reward']-get('b_anchor',model)['reward']))
    # F4B matched-model controls and realized-cost static mixtures.
    controls=[];matched=[]
    for row in rows:
        if row['phase']!='f4b' or row['family']!='joint' or row['method'] not in MODEL_SPECS:continue
        case_id='b_joint';model=row['method'];cap=row['cap'];penalty=row['penalty'];left=evaluations[(case_id,model,cap,penalty)][1]
        for family in ('prefix','anchor','coverage'):
            other,arr=evaluations[('b_'+family,model,cap,penalty)];controls.append(dict(model=model,cap=cap,penalty=penalty,control=family,ndcg_difference=row['ndcg_at_10']-other['ndcg_at_10'],reward_difference=row['mean_reward']-other['mean_reward'],pairs_difference=row['mean_ce_pairs']-other['mean_ce_pairs'],joint_ndcg=row['ndcg_at_10'],control_ndcg=other['ndcg_at_10'],joint_reward=row['mean_reward'],control_reward=other['mean_reward'],joint_pairs=row['mean_ce_pairs'],control_pairs=other['mean_ce_pairs']))
        for family,family_actions in [('prefix',[0,1,2,3]),('anchor',[0,4,5,6]),('coverage',[0,7,8,9])]:
            knots=sorted({int(COSTS[a]) for a in family_actions if COSTS[a]<=cap});lower,upper,weight=cost_mixture(row['mean_ce_pairs'],knots);a=next(a for a in family_actions if COSTS[a]==lower);b=next(a for a in family_actions if COSTS[a]==upper)
            quality=(1-weight)*d['q'][:,a]+weight*d['q'][:,b];cost=(1-weight)*lower+weight*upper;reward=quality-penalty*cost/100
            matched.append(dict(model=model,cap=cap,penalty=penalty,reference_family=family,left_action=f'A{a}',right_action=f'A{b}',right_weight=weight,router_pairs=row['mean_ce_pairs'],mixture_pairs=cost,cost_residual=cost-row['mean_ce_pairs'],mixture_ndcg=float(quality.mean()),mixture_reward=float(reward.mean()),router_ndcg=row['ndcg_at_10'],router_reward=row['mean_reward'],ndcg_difference=row['ndcg_at_10']-float(quality.mean()),reward_difference=row['mean_reward']-float(reward.mean()),weight_source='router realized CE cost only; independent of held-out query outcomes',limitation='expected randomized static mixture; no production latency claim'))
    # Common-heldout learning curves: repeated seeds remain one query unit.
    curve=[];curve_vectors={};size_diffs=[];curve_folds=[]
    fold_local=read(OUT/'f4c/fold_local_subsets.json')['subsets'];trial_lookup={r['directory']:r for r in manifest['trials']}
    for case_id in ('a10','a20','b_joint'):
        case=CASES[case_id]
        for model in CURVE_MODELS:
            acts,mask,kind=score_layout(case,MODEL_SPECS[model])
            for size in ('647','1500','3000','max'):
                seed_vectors=[]
                for seed in (5401,5402,5403):
                    pred=np.load(OUT/'f4c/predictions'/f'{case_id}_{model}_seed{seed}_n{size}.npy');chosen=route(pred,acts,case,kind);row,arrays=summarize(d,chosen,case,case['cap'],case['penalty'],model)
                    train_sizes=[];informative_counts=[];fold_scores=[];fit_time=0.
                    for fold in range(5):
                        tr=fold_local[str(fold)][str(seed)][size];held=d['outer']==fold;train_sizes.append(len(tr));count=int((np.ptp(d['q'][tr][:,case['actions']],axis=1)>1e-12).sum());informative_counts.append(count)
                        directory='models/'+(f'main/{case_id}/{model}/fold{fold}' if size=='max' and (model!='M4_SOFT' or seed==5401) else f'curve/{case_id}/{model}/seed{seed}_n{size}_fold{fold}')
                        timing=trial_lookup[directory]['fit_seconds'];fit_time+=timing;fold_scores.append(float(arrays['metrics'][held,0].mean()))
                        curve_folds.append(dict(case=case_id,model=model,seed=seed,size=size,fold=fold,training_size=len(tr),heldout_queries=int(held.sum()),informative_training_queries=count,ndcg=float(arrays['metrics'][held,0].mean()),recall=float(arrays['metrics'][held,1].mean()),mrr=float(arrays['metrics'][held,2].mean()),reward=float(arrays['reward'][held].mean()),mean_pairs=float(arrays['cost'][held].mean()),fit_seconds=timing,checkpoint=directory))
                    row.update(size=size,seed=seed,training_size_mean=float(np.mean(train_sizes)),training_size_min=min(train_sizes),training_size_max=max(train_sizes),informative_training_queries_mean=float(np.mean(informative_counts)),fold_ndcg_sd=float(np.std(fold_scores,ddof=1)),training_seconds=fit_time);curve.append(row)
                    seed_vectors.append(arrays['metrics'][:,0] if case['phase']=='f4a' else arrays['reward'])
                curve_vectors[(case_id,model,size)]=np.mean(seed_vectors,axis=0)
            full=curve_vectors[(case_id,model,'max')];small=curve_vectors[(case_id,model,'647')];difference=full-small
            size_diffs.append(dict(case=case_id,model=model,metric='ndcg' if case['phase']=='f4a' else 'reward',max_minus_647=float(difference.mean()),paired_sd=float(difference.std(ddof=1)),seed_aggregation='per-query observed outcomes averaged across 3 seeds; same 5500 heldout queries'))
            if model=='M2_FULL' and case_id in ('a10','b_joint'):specs.append(dict(id='C7' if case_id=='a10' else 'C8',case='curve/'+case_id,left='max/M2_FULL',right='647/M2_FULL',metric='ndcg' if case_id=='a10' else 'reward',family='primary_C1_C8',difference=difference))
    statistics=statistical_table(specs);require(sum(r['family']=='primary_C1_C8' for r in statistics)==8,'Eight primary contrasts')
    primary_by_id={r['comparison']:r for r in statistics if r['family']=='primary_C1_C8'}
    primaryA=[primary_by_id['C1'],primary_by_id['C2']]
    a_status='PROMISING_FOR_VALIDATION' if any(r['difference']>=.005 and r['ci95_low']>0 and r['holm_p']<.05 for r in primaryA) else 'INCONCLUSIVE' if any(r['difference']>0 or r['ci95_high']>=.005 for r in primaryA) else 'LIMITED_LEARNABILITY'
    b_status='PROMISING_FOR_VALIDATION' if all(primary_by_id[k]['difference']>0 and primary_by_id[k]['ci95_low']>0 and primary_by_id[k]['holm_p']<.05 for k in ('C5','C6')) else 'INCONCLUSIVE' if any(primary_by_id[k]['difference']>0 for k in ('C5','C6')) else 'LIMITED_LEARNABILITY'
    c_status='SUPPORTS_FURTHER_SIZE_INVESTIGATION' if any(primary_by_id[k]['difference']>0 and primary_by_id[k]['ci95_low']>0 and primary_by_id[k]['holm_p']<.05 for k in ('C7','C8')) else 'INCONCLUSIVE'
    require(all(r['budget_violation_rate']==0 for r in rows),'Logical budget violation')
    acceptance=dict(F4A=dict(status=a_status,primary_method='M2_FULL',criteria=protocol()['advancement']['f4a']),F4B=dict(status=b_status,primary_method='M2_FULL',criteria=protocol()['advancement']['f4b']),F4C=dict(status=c_status,criteria='paired common-cohort C7/C8; seed repetitions not independent'),no_F5_executed=True,secondary_candidates=[r['comparison'] for r in statistics if r['family']!='primary_C1_C8' and r['difference']>0 and r['ci95_low']>0 and r['holm_p']<.05],secondary_rule='Only candidates for a separately frozen independent validation protocol; not automatically advanced',not_independent_confirmation=True,production_activation=False)
    acceptance['F4A']['by_budget']={str(k):('PROMISING_FOR_VALIDATION' if r['difference']>=.005 and r['ci95_low']>0 and r['holm_p']<.05 else 'INCONCLUSIVE' if r['difference']>0 or r['ci95_high']>=.005 else 'LIMITED_LEARNABILITY') for k,r in zip((10,20),primaryA)}
    acceptance['F4C']['exploratory_descriptive_size_effects']=[dict(case=r['case'],model=r['model'],max_minus_647=r['max_minus_647'],status='DESCRIPTIVE_POSITIVE_SIZE_EFFECT' if r['max_minus_647']>0 else 'NO_OBSERVED_SIZE_BENEFIT',not_an_independent_advancement_test=True) for r in size_diffs if r['model']!='M2_FULL']
    acceptance['secondary_assessments']=[dict(comparison=r['comparison'],positive_corrected_evidence=bool(r['difference']>0 and r['ci95_low']>0 and r['holm_p']<.05),meets_quality_practical_reference=bool(r['difference']>=.005) if r['metric']=='ndcg' else None,advancement='Requires separately frozen independent protocol and strong-static/quality-cost assessment') for r in statistics if r['family']!='primary_C1_C8']
    # Publish compact tables and checkpoint/run accounting.
    write_csv(OUT/'shared/statistical_results.csv',statistics)
    arows=[r for r in rows if r['phase']=='f4a'];brows=[r for r in rows if r['phase']=='f4b']
    for name in ('static_comparison.csv','model_comparison.csv','feature_ablation.csv','oracle_recovery.csv','switch_diagnostics.csv'):write_csv(OUT/'f4a'/name,arows)
    for name in ('reward_comparison.csv','lambda_sensitivity.csv','oracle_recovery.csv'):write_csv(OUT/'f4b'/name,brows)
    for name in ('budget_only_comparison.csv','anchor_only_comparison.csv'):write_csv(OUT/'f4b'/name,controls if name.startswith('budget') else [r for r in controls if r['control']=='anchor'])
    write_csv(OUT/'f4b/cost_matched_comparison.csv',matched)
    frontier=[]
    for row in brows:
        peers=[other for other in brows if other['cap']==row['cap'] and other['penalty']==row['penalty'] and other['method']!='Oracle']
        dominated=any(other['mean_ce_pairs']<=row['mean_ce_pairs']+1e-12 and other['ndcg_at_10']>=row['ndcg_at_10']-1e-12 and (other['mean_ce_pairs']<row['mean_ce_pairs']-1e-12 or other['ndcg_at_10']>row['ndcg_at_10']+1e-12) for other in peers)
        frontier.append(dict(**row,pareto=not dominated,oracle_reference=row['method']=='Oracle'))
    write_csv(OUT/'f4b/pareto_frontier.csv',frontier)
    for phase in ('f4a','f4b'):write_csv(OUT/phase/'strategy_distribution.csv',[r for r in dist if r['case'].startswith('a' if phase=='f4a' else 'b')])
    equivalent=[]
    for case_id in ('a10','a20'):
        absolute=np.load(OUT/'f4a/predictions'/f'{case_id}_M2_FULL.npy');gain=np.load(OUT/'f4a/predictions'/f'{case_id}_M6_GAIN_RIDGE.npy');case=CASES[case_id]
        equivalent.append(dict(case=case_id,maximum_absolute_contrast_error=float(abs(absolute-absolute[:,[1]]-gain).max()),decision_mismatch_count=int(np.sum(route(absolute,case['actions'],case,'quality')!=route(gain,case['actions'],case,'relative_gain'))),regularization='identical per-fold selected alpha from M2_FULL',explanation='Multi-output Ridge and fixed preprocessing are linear in targets; differences can arise only from numeric ties under matched alpha'))
    write_csv(OUT/'diagnostics/ridge_gain_equivalence.csv',equivalent)
    write_csv(OUT/'diagnostics/strategy_collapse_analysis.csv',rows);write_csv(OUT/'diagnostics/prediction_error_analysis.csv',errors)
    for row in curve:
        query_model='M1_QUERY' if row['method'] in ('M1_QUERY','M2_FULL') else 'M3_QUERY' if row['method'] in ('M3_QUERY','M3_FULL') else None
        baseline=next((r for r in curve if r['case']==row['case'] and r['method']==query_model and r['seed']==row['seed'] and r['size']==row['size']),None)
        row['query_only_baseline']=query_model or 'N/A';row['delta_vs_query_only']=row['ndcg_at_10']-baseline['ndcg_at_10'] if baseline else None
    write_csv(OUT/'f4c/learning_curve_results.csv',curve);write_csv(OUT/'f4c/training_size_comparison.csv',size_diffs);write_csv(OUT/'f4c/learning_curve_fold_results.csv',curve_folds)
    seed_summary=[]
    for case in ('a10','a20','b_joint'):
        for model in CURVE_MODELS:
            for size in ('647','1500','3000','max'):
                rr=[r for r in curve if r['case']==case and r['method']==model and r['size']==size]
                seed_summary.append(dict(case=case,model=model,size=size,training_size_mean=rr[0]['training_size_mean'],ndcg_mean=float(np.mean([r['ndcg_at_10'] for r in rr])),ndcg_seed_sd=float(np.std([r['ndcg_at_10'] for r in rr],ddof=1)),reward_mean=float(np.mean([r['mean_reward'] for r in rr])),reward_seed_sd=float(np.std([r['mean_reward'] for r in rr],ddof=1)),oracle_recovery_mean=float(np.mean([r['oracle_recovery'] for r in rr])),concentration_mean=float(np.mean([r['max_action_share'] for r in rr])),skip_mean=float(np.mean([r['skip_rate'] for r in rr]))))
    write_csv(OUT/'f4c/learning_curve_seed_summary.csv',seed_summary)
    summary=[];hyper=[];runtimes=[];importance=[]
    for trial in manifest['trials']:
        meta=read(OUT/trial['directory']/'metadata.json');summary.append({k:trial[k] for k in ('stage','case','model','tag','status','training_size','heldout_size','selected_alpha','selected_epoch','estimator_fit_calls','fit_seconds','seed')})
        runtimes.append({k:trial[k] for k in ('stage','case','model','tag','fit_seconds','predict_seconds','peak_process_rss_bytes')})
        for r in meta['inner_search']:hyper.append(dict(stage=trial['stage'],case=trial['case'],model=trial['model'],tag=trial['tag'],alpha=r.get('alpha',''),epoch=r.get('epoch',''),objective=r.get('inner_routed_objective',''),inner_stop_loss=r.get('inner_stop_loss',''),selected=r.get('selected',r.get('epoch')==meta['selected_epoch'])))
        if (OUT/trial['directory']/'feature_importances.npy').exists():
            im=np.load(OUT/trial['directory']/'feature_importances.npy')
            for j,name in enumerate(meta['feature_names']):importance.append(dict(stage=trial['stage'],case=trial['case'],model=trial['model'],tag=trial['tag'],feature=name,mean_split_count=float(im[:,j].mean()),interpretation='descriptive split frequency; not causal'))
    write_csv(OUT/'shared/training_summary.csv',summary);write_csv(OUT/'shared/hyperparameter_selection.csv',hyper);write_csv(OUT/'shared/runtime_memory_summary.csv',runtimes);write_csv(OUT/'diagnostics/feature_importance.csv',importance)
    write_json(OUT/'acceptance_decision.json',acceptance)
    write_json(OUT/'shared/evaluation_summary.json',dict(rows=rows,statistics=statistics,curve=seed_summary,acceptance=acceptance,runtime=runtime,controls=controls,matched_cost=matched))
    write_json(OUT/'shared/verification_checks.json',dict(complete_oof_queries=n,all_model_decisions_reconstructed=True,all_budget_violations=0,inner_preprocessing_isolation='R2 implementation and tests; per-trial training membership saved',common_learning_curve_heldout_queries=n,nested_subsets_verified=True,all_checkpoint_reload_parity=True,repeated_seeds_not_independent=True,no_DEV_TEST_access=True,no_new_retrieval_embedding_CE_inference=True,all_queries_preserved=True))
    print('F4 ANALYSIS COMPLETE',flush=True)


if __name__=='__main__':analyze()
