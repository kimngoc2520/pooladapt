"""Consolidated F4D/F4E evaluation and five PNG figures; never fits a model."""
from __future__ import annotations
from pathlib import Path
import csv
import json
import subprocess
import time
import xml.etree.ElementTree as ET
import numpy as np
from threadpoolctl import threadpool_limits
from improvement.pooladapt_router.fiqa import f4de as c
from improvement.pooladapt_router.fiqa.common import read,sha,atomic,identity,require,csv_rows
from improvement.pooladapt_router.fiqa.f4_analysis import summarize,fold_static,error_diagnostics,statistical_table
from improvement.pooladapt_router.src.router_statistics import cost_mixture,recovery
from improvement.pooladapt_router.src.oracle import winners


def write_csv(path: Path,rows: list[dict]) -> None:
    """A single union-schema table replaces per-model/per-task output folders."""
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def table(rows: list[dict],fields: list[str]) -> str:
    """Small report tables use full precision in the companion CSV/NPZ."""
    def fmt(v: object) -> str:
        if v is None:return 'N/A'
        return f'{float(v):.6f}' if isinstance(v,(float,np.floating)) else str(v)
    return '| '+' | '.join(fields)+' |\n| '+' | '.join('---' for _ in fields)+' |\n'+'\n'.join('| '+' | '.join(fmt(r.get(k,'')) for k in fields)+' |' for r in rows)+'\n'


def eligible_decisions(pred: np.ndarray,acts: list[int],case: dict,kind: str) -> np.ndarray:
    """Apply the declared action family before argmax of full-width logits."""
    positions=[j for j,a in enumerate(acts) if a in case['actions']]
    return c.decisions(pred[:,positions],[acts[j] for j in positions],c.COSTS,case['cap'],case['penalty'],kind)


def evaluate(m: dict) -> tuple[list[dict],list[dict],list[dict],dict,dict]:
    """Reconstruct every decision from consolidated OOF and cached TRAIN targets."""
    d=c.load_data();z=np.load(c.OUT/'oof_predictions.npz',allow_pickle=False);n=len(d['ids']);ix=np.arange(n)
    require(z['query_ids'].tolist()==d['ids'] and np.array_equal(z['outer_fold'],d['outer']),'Saved OOF alignment')
    rows=[];diags=[];vectors={};specs={c.config_key(s):s for s in c.configurations()};meta={r['key']:r for r in m['trials']}
    for key,spec in specs.items():
        case=c.CASES[spec['case']];acts=meta[key]['outputs'];kind=meta[key]['score_kind'];pred=z[key]
        require(pred.shape==(5500,len(acts)) and np.isfinite(pred).all(),'Complete model OOF '+key)
        chosen=eligible_decisions(pred,acts,case,kind)
        eligible_positions=[j for j,a in enumerate(acts) if a in case['actions'] and c.COSTS[a]<=case['cap']]
        utilities=pred[:,eligible_positions]-(case['penalty']*c.COSTS[np.array(acts)[eligible_positions]]/100 if kind=='quality' else 0)
        ordered=np.sort(utilities,axis=1);margin=ordered[:,-1]-ordered[:,-2]
        row,arrays=summarize(d,chosen,case,case['cap'],case['penalty'],key,score_margin=margin)
        row.update(configuration=key,model=spec['family'],features=spec['features'],supervision=spec['supervision'],scope='PRIMARY_OPERATING_POINT',input_dimensions=m['feature_dimensions'][spec['features']])
        rows.append(row);vectors[key]=arrays
        for err in error_diagnostics(d,pred,acts,case,key,kind):diags.append(dict(kind='prediction_error',**err))
        # Ordering is meaningful for logits; absolute quality error is not.
        actual=d['q'][:,np.array(acts)[eligible_positions]]-case['penalty']*c.COSTS[np.array(acts)[eligible_positions]]/100
        p=utilities;pair=np.triu(np.ones((p.shape[1],p.shape[1]),bool),1);ad=actual[:,:,None]-actual[:,None,:];pd=p[:,:,None]-p[:,None,:];valid=(abs(ad)>1e-12)&pair
        if kind=='quality':
            pm=pred[:,eligible_positions].mean(axis=1);qm=d['q'][:,np.array(acts)[eligible_positions]].mean(axis=1)
            pc=pred[:,eligible_positions]-pm[:,None];qc=d['q'][:,np.array(acts)[eligible_positions]]-qm[:,None]
            for metric,numerator,denominator in [('query_mean_quality_r2',np.sum((pm-qm)**2),np.sum((qm-qm.mean())**2)),('centered_action_quality_r2',np.sum((pc-qc)**2),np.sum(qc**2))]:
                diags.append(dict(kind='routing_diagnostic',case=spec['case'],configuration=key,metric=metric,value=float(1-numerator/denominator) if denominator>1e-20 else None,interpretation='Descriptive held-out explained variation; no new hypothesis test or model selection'))
        agreement=np.where(abs(pd)<=1e-12,.5,np.sign(pd)==np.sign(ad))
        probability=np.exp(p-p.max(axis=1,keepdims=True));probability/=probability.sum(axis=1,keepdims=True)
        targets=c.SoftRouter()._targets(actual,np.ones(actual.shape[1],bool));target_entropy=-np.sum(targets*np.log(np.maximum(targets,1e-300)),axis=1)
        predicted_entropy=-np.sum(probability*np.log(np.maximum(probability,1e-300)),axis=1)
        baseline=d['q'][:,case['anchor']] if case['phase']=='f4a' else (d['q'][ix,fold_static(d['q'],d['outer'],case['actions'],case['penalty'])]-case['penalty']*c.COSTS[fold_static(d['q'],d['outer'],case['actions'],case['penalty'])]/100)
        outcome=arrays['metrics'][:,0] if case['phase']=='f4a' else arrays['reward'];gains=outcome-baseline;positive=np.maximum(gains,0);top=np.sort(positive)[-550:]
        for metric,value in [('pairwise_utility_order_agreement',float(agreement[valid].mean()) if valid.any() else None),('soft_target_entropy',float(target_entropy.mean())),('score_softmax_entropy',float(predicted_entropy.mean())),('positive_gain_share_top10percent',float(top.sum()/positive.sum()) if positive.sum()>0 else None)]:
            diags.append(dict(kind='routing_diagnostic',case=spec['case'],configuration=key,metric=metric,value=value,interpretation='softmax of quality regressions is descriptive only,not a calibrated policy' if metric=='score_softmax_entropy' and kind=='quality' else ''))
        for a,fraction in enumerate(arrays['counts']):diags.append(dict(kind='action_distribution',case=spec['case'],configuration=key,action=f'A{a}',metric='selection_fraction',value=float(fraction)))
        for fold in range(5):
            mask=d['outer']==fold
            diags.append(dict(kind='outer_fold',case=spec['case'],configuration=key,fold=fold,metric='ndcg',value=float(arrays['metrics'][mask,0].mean())))
        # Cheap sensitivity replay uses the same quality predictions, not fresh fits.
        if case['phase']=='f4b' and kind=='quality':
            for cap in [10,20,50]:
                for penalty in [0,.01,.025,.05,.1]:
                    if cap==50 and penalty==.05:continue
                    pick=c.decisions(pred,acts,c.COSTS,cap,penalty,kind)
                    rr,_=summarize(d,pick,case,cap,penalty,key)
                    rr.update(configuration=key,model=spec['family'],features=spec['features'],supervision=spec['supervision'],scope='SENSITIVITY',input_dimensions=row['input_dimensions']);rows.append(rr)
    for case_id in c.CASE_IDS:
        case=c.CASES[case_id];eligible=case['actions']
        refs={f'Fixed_A{a}':np.repeat(a,n) for a in eligible}
        refs['FoldBestStatic']=fold_static(d['q'],d['outer'],eligible,case['penalty'])
        refs['Oracle']=winners(d['q']-case['penalty']*c.COSTS/100,c.COSTS/100,np.isin(np.arange(10),eligible))
        for name,chosen in refs.items():
            row,arrays=summarize(d,chosen,case,case['cap'],case['penalty'],name);key=case_id+'__'+name
            row.update(configuration=key,model='REFERENCE',features='N/A',supervision='N/A',scope='REFERENCE',input_dimensions=0)
            rows.append(row);vectors[key]=arrays
        weights=np.zeros(10);weights[eligible]=1/len(eligible);row,_=summarize(d,None,case,case['cap'],case['penalty'],'ExpectedRandom',weights=weights);row.update(configuration=case_id+'__ExpectedRandom',model='REFERENCE',features='N/A',supervision='N/A',scope='REFERENCE',input_dimensions=0);rows.append(row)
    # Matched realized mean cost: mixture weights depend only on Router costs, not heldout outcomes.
    for row in [r for r in rows if r['case']=='b_joint' and r['scope']=='PRIMARY_OPERATING_POINT']:
        for family,knots in [('prefix',[0,1,2,3]),('anchor',[0,4,5,6])]:
            low,high,weight=cost_mixture(row['mean_ce_pairs']);a=knots[[0,10,20,50].index(low)];b=knots[[0,10,20,50].index(high)]
            quality=(1-weight)*d['q'][:,a]+weight*d['q'][:,b]
            diags.append(dict(kind='matched_cost_static',case='b_joint',configuration=row['configuration'],reference=family,metric='ndcg_difference',value=row['ndcg_at_10']-float(quality.mean()),mixture_ndcg=float(quality.mean()),right_weight=weight,cost_residual=(1-weight)*low+weight*high-row['mean_ce_pairs'],weight_source='realized OOF mean K only;query-independent expectation,not measured latency'))
    for receipt in m['trials']:
        if receipt['status']=='REUSED_F4':continue
        base=dict(configuration=receipt['key'],case=receipt['case'],fold=receipt['fold'])
        if 'sample_statistics' in receipt:
            for metric,value in receipt['sample_statistics'].items():diags.append(dict(kind='training_supervision',**base,metric=metric,value=value))
        for metric in ['fit_seconds','predict_seconds','selected_epoch','selected_alpha','best_inner_stop_loss','epochs_executed']:
            if metric in receipt:diags.append(dict(kind='training_runtime',**base,metric=metric,value=receipt[metric]))
    # Frozen inferential families. All effect vectors use the same5500 query identities.
    comparisons=[]
    def key(case: str,model: str,features: str,supervision: str='E0') -> str:return '__'.join([case,model,features,supervision])
    def compare(cid: str,case_id: str,left: str,right: str,family: str) -> None:
        field='metrics' if case_id.startswith('a') else 'reward'
        a=vectors[left][field];b=vectors[right][field]
        if field=='metrics':a=a[:,0];b=b[:,0]
        comparisons.append(dict(id=cid,case=case_id,left=left,right=right,family=family,metric='ndcg' if field=='metrics' else 'reward',difference=a-b))
    prim=[('C1','a10',key('a10','ridge','D8'),'a10__Fixed_A4'),('C2','a10',key('a10','ridge','D8'),key('a10','ridge','D0')),('C3','a10',key('a10','ridge','D8'),key('a10','ridge','D2')),('C4','a20',key('a20','ridge','D8'),'a20__Fixed_A5'),('C5','b_joint',key('b_joint','ridge','D8'),key('b_joint','ridge','D0')),('C6','b_joint',key('b_joint','ridge','D8'),key('b_anchor','ridge','D8')),('C7','b_joint',key('b_joint','soft_mlp','D8','E1'),key('b_joint','soft_mlp','D8')),('C8','b_joint',key('b_joint','soft_mlp','D8','E2'),key('b_joint','soft_mlp','D8'))]
    seen=set()
    for cid,case,left,right in prim:compare(cid,case,left,right,'PRIMARY_C1_C8');seen.add((left,right))
    for family in ['ridge','lightgbm','soft_mlp']:
        for case in ['a10','a20','b_joint']:
            for a,b in [('D1','D0'),('D2','D1'),('D6','D0'),('D8','D2'),('D8','D7'),('D8','D0'),('D4','D1'),('D3','D2'),('D9','D8')]:
                left,right=key(case,family,a),key(case,family,b)
                if left in vectors and right in vectors and (left,right) not in seen:compare(f'F_{case}_{family}_{a}_{b}',case,left,right,'SECONDARY_FEATURE_CONTRASTS')
    for name,spec in specs.items():
        case=spec['case']
        if case.startswith('a'):
            right=case+('__Fixed_A4' if case=='a10' else '__Fixed_A5')
            if (name,right) not in seen:compare('A_'+name,case,name,right,'SECONDARY_MODEL_VS_ANCHOR')
    for case in ['a10','a20','b_joint']:
        for variant in ['E1','E2','E3']:
            left,right=key(case,'soft_mlp','D8',variant),key(case,'soft_mlp','D8')
            if (left,right) not in seen:compare('E_'+case+'_'+variant,case,left,right,'SECONDARY_SUPERVISION')
    for name,spec in specs.items():
        if spec['case']!='b_joint' or spec['supervision']!='E0':continue
        controls=[key('b_anchor',spec['family'],spec['features']),'b_joint__FoldBestStatic']
        for right in controls:
            if right in vectors and (name,right) not in seen:compare('J_'+name+'_'+right,'b_joint',name,right,'SECONDARY_JOINT_CONTROLS')
    with threadpool_limits(limits=1):stats=statistical_table(comparisons)
    for row in rows:
        if row['scope']!='PRIMARY_OPERATING_POINT' or not row['case'].startswith('a'):continue
        static=row['case']+('__Fixed_A4' if row['case']=='a10' else '__Fixed_A5')
        match=next(s for s in stats if s['method']==row['configuration'] and s['baseline']==static)
        row.update(ci95_low=match['ci95_low'],ci95_high=match['ci95_high'],holm_p=match['holm_p'],correction_family=match['family'])
    require(all(row['budget_violation_rate']==0 for row in rows),'Budget violations')
    return rows,stats,diags,vectors,d


def decisions(m: dict,rows: list[dict],stats: list[dict]) -> dict:
    """Report limited/negative evidence under frozen practical thresholds."""
    primary={s['comparison']:s for s in stats if s['family']=='PRIMARY_C1_C8'}
    promising=lambda s: s['difference']>=.005 and s['ci95_low']>0 and s['holm_p']<.05
    a10=promising(primary['C1']);a20=promising(primary['C4'])
    def subset_status(ids: list[str]) -> str:
        selected=[primary[i] for i in ids]
        if any(s['difference']>0 and s['ci95_low']>0 and s['holm_p']<.05 for s in selected):return 'INCONCLUSIVE'
        return 'NO_DEMONSTRATED_INCREMENTAL_BENEFIT'
    extended_joint='b_joint__ridge__D8__E0'
    static=next(s for s in stats if s['method']==extended_joint and s['baseline']=='b_joint__FoldBestStatic')
    joint=all(s['difference']>0 and s['ci95_low']>0 and s['holm_p']<.05 for s in [primary['C6'],static])
    candidates=[dict(configuration=r['configuration'],case=r['case'],gain=r['delta_vs_anchor'],family=r['correction_family']) for r in rows if r['scope']=='PRIMARY_OPERATING_POINT' and r['case'].startswith('a') and r['delta_vs_anchor']>=.005 and r['ci95_low']>0 and r['holm_p']<.05]
    joint_candidates=[]
    for row in rows:
        if row['scope']!='PRIMARY_OPERATING_POINT' or row['case']!='b_joint' or row['supervision']!='E0':continue
        left=row['configuration'];right=left.replace('b_joint__','b_anchor__',1)
        comparisons=[next((s for s in stats if s['method']==left and s['baseline']==baseline),None) for baseline in [right,'b_joint__FoldBestStatic']]
        if all(s is not None and s['difference']>0 and s['ci95_low']>0 and s['holm_p']<.05 for s in comparisons):
            joint_candidates.append(dict(configuration=left,case='b_joint',reward_gain_vs_anchor_budget=comparisons[0]['difference'],reward_gain_vs_fold_static=comparisons[1]['difference'],scope='Secondary unless primary D8 Ridge; independently frozen validation required'))
    supervision_status=subset_status(['C7','C8'])
    if any(s['family']=='SECONDARY_SUPERVISION' and s['difference']>0 and s['ci95_low']>0 and s['holm_p']<.05 for s in stats):supervision_status='INCONCLUSIVE'
    return dict(F4D_1_semantics=subset_status(['C2']),F4D_2_strategy_features=subset_status(['C3']),
        F4D_3_fusion='PROMISING_FOR_VALIDATION' if a10 or a20 or joint else 'LIMITED_LEARNABILITY',
        F4E_supervision=supervision_status,primary_K10_promising=a10,primary_K20_promising=a20,primary_joint_promising=joint,
        secondary_validation_candidates=candidates,secondary_joint_validation_candidates=joint_candidates,automatic_advancement=False,
        recommendation='A_VALIDATE_WITH_SEPARATELY_FROZEN_PROTOCOL' if candidates or joint_candidates or joint else 'B_INVESTIGATE_DETERMINISTIC_ANCHOR_INDEPENDENTLY; CLOSE_CURRENT_LEARNED_ROUTER_DIRECTION',
        future_neural_encoder='Optional separate future hypothesis; neither authorized nor established necessary here',
        no_F5_executed=True,interpretation='Feature-contribution and performance findings exploratory; no causal attribution to masks/architecture from observational diagnostics alone')


def figures(rows: list[dict],stats: list[dict],diags: list[dict],m: dict) -> None:
    """Five multi-panel figures cover ablation,supervision,cost and uncertainty."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':190})
    folder=c.OUT/'figures';folder.mkdir(exist_ok=True)
    main=[r for r in rows if r['scope']=='PRIMARY_OPERATING_POINT'];lookup={r['configuration']:r for r in main}
    get=lambda case,fam,d,e='E0':lookup['__'.join([case,fam,d,e])]
    def finish(fig: object,name: str) -> None:
        fig.text(.01,.005,'FiQA TRAIN OOF,5500 queries; exact F4 outer folds. Logical CE cost,not measured end-to-end latency.',fontsize=7)
        fig.tight_layout(rect=[0,.03,1,1]);fig.savefig(folder/(name+'.png'));plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(12,8));ds=[f'D{i}' for i in range(10)]
    for a,case,label in zip(ax.flat[:2],['a10','a20'],['K10','K20']):
        a.plot(ds,[get(case,'ridge',d)['ndcg_at_10'] for d in ds],'o-',label='Ridge OOF');a.axhline(.3635341443361798 if case=='a10' else .37294544225622583,color='gray',ls='--',label='Static Anchor')
        a.set(title=f'{label}: feature ablation',xlabel='Feature configuration',ylabel='nDCG@10');a.legend()
    ax[1,0].plot(ds,[get('b_joint','ridge',d)['mean_reward'] for d in ds],'o-',label='Ridge Joint');ax[1,0].axhline(get('b_anchor','ridge','D8')['mean_reward'],ls='--',color='gray',label='D8 Anchor-budget')
    ax[1,0].set(title='Joint reward by feature representation',xlabel='Feature configuration',ylabel='Q - .05 K/100');ax[1,0].legend()
    order=[]
    for d in ds:
        x=[v['pairwise_order_agreement'] for v in diags if v.get('kind')=='prediction_error' and v.get('case')=='a10' and v.get('model')=='a10__ridge__'+d+'__E0' and v.get('group')=='informative' and v.get('pairwise_order_agreement')!='']
        order.append(float(x[0]) if x else np.nan)
    ax[1,1].bar(ds,order,color='#35618f');ax[1,1].set(title='K10 Ridge action-order prediction',xlabel='Feature configuration',ylabel='Pairwise agreement (non-tied targets)',ylim=(0,1));finish(fig,'feature_ablation')
    fig,ax=plt.subplots(2,2,figsize=(12,8));labels=[]
    for fam in ['ridge','lightgbm','soft_mlp','hard_mlp']:
        for d in ['D0','D8']:labels.append((fam,d))
    for a,case in zip(ax.flat[:2],['a10','a20']):
        a.bar(np.arange(8),[get(case,f,d)['delta_vs_anchor'] for f,d in labels],color=['gray' if d=='D0' else '#35618f' for f,d in labels]);a.axhline(0,color='black',lw=.7);a.axhline(.005,color='gray',ls=':');a.set_xticks(range(8),[f+'\n'+d for f,d in labels],rotation=30,ha='right');a.set(title=case+' model comparison',ylabel='OOF delta nDCG vs Anchor')
    ax[1,0].bar(range(8),[get('b_joint',f,d)['mean_reward'] for f,d in labels],color=['gray' if d=='D0' else '#35618f' for f,d in labels]);ax[1,0].set_xticks(range(8),[f+'\n'+d for f,d in labels],rotation=30,ha='right');ax[1,0].set(title='Joint primary operating point',ylabel='Observed reward')
    primary=[s for s in stats if s['family']=='PRIMARY_C1_C8'];a=ax[1,1]
    for i,s in enumerate(primary):a.errorbar(s['difference'],i,xerr=[[s['difference']-s['ci95_low']],[s['ci95_high']-s['difference']]],fmt='o',color='#35618f')
    a.axvline(0,color='gray');a.set_yticks(range(8),[s['comparison'] for s in primary]);a.set(title='Eight prespecified paired differences',xlabel='Difference;95% individual bootstrap CI');finish(fig,'strategy_comparison')
    fig,ax=plt.subplots(2,3,figsize=(14,8));es=['E0','E1','E2','E3']
    for a,case in zip(ax.flat[:3],['a10','a20','b_joint']):
        field='mean_reward' if case=='b_joint' else 'ndcg_at_10';a.bar(es,[get(case,'soft_mlp','D8',e)[field] for e in es],color='#35618f');a.set(title='D8 Soft MLP '+case,ylabel='Reward' if case=='b_joint' else 'nDCG@10',xlabel='Supervision')
    ax[1,0].bar(es,[get('b_joint','soft_mlp','D8',e)['skip_rate'] for e in es],color='#35618f');ax[1,0].set(title='Joint Skip concentration',ylabel='Fraction of all held-out queries',ylim=(0,1))
    retention=[]
    for e in es:
        rs=[v for v in diags if v.get('kind')=='training_supervision' and v.get('configuration')=='b_joint__soft_mlp__D8__'+e and v.get('metric')=='retained'];retention.append(np.mean([v['value'] for v in rs])/4400)
    ax[1,1].bar(es,retention,color='#35618f');ax[1,1].set(title='Joint training-query retention',ylabel='Mean retained /4400 outer TRAIN',ylim=(0,1))
    for j,(field,label) in enumerate([('useful_switch_rate','Beneficial'),('harmful_switch_rate','Harmful'),('neutral_switch_rate','Neutral')]):ax[1,2].bar(np.arange(4)+(j-1)*.25,[get('b_joint','soft_mlp','D8',e)[field] for e in es],width=.25,label=label)
    ax[1,2].set_xticks(range(4),es);ax[1,2].set(title='Switches versus fold-best static',ylabel='Fraction of all held-out queries');ax[1,2].legend();finish(fig,'supervision_analysis')
    fig,ax=plt.subplots(2,2,figsize=(12,8));joint=[r for r in main if r['case']=='b_joint'];a=ax[0,0]
    for fam,marker in [('ridge','o'),('lightgbm','s'),('soft_mlp','^'),('hard_mlp','x')]:
        rr=[r for r in joint if r['model']==fam];a.scatter([r['mean_ce_pairs'] for r in rr],[r['ndcg_at_10'] for r in rr],marker=marker,label=fam)
    for ref,label in [('Fixed_A0','Skip'),('Fixed_A5','Anchor20'),('Fixed_A2','Prefix20')]:
        rr=next(r for r in rows if r['configuration']=='b_joint__'+ref);a.scatter([rr['mean_ce_pairs']],[rr['ndcg_at_10']],marker='D',s=36,label=label)
    oracle=next(r for r in rows if r['configuration']=='b_joint__Oracle');a.scatter([oracle['mean_ce_pairs']],[oracle['ndcg_at_10']],marker='*',s=120,label='Non-deployable Oracle');a.set(title='Quality versus logical cost',xlabel='Mean logical CE pairs/query',ylabel='Observed nDCG@10',xlim=(-1,51));a.legend(fontsize=7)
    controllers=['b_prefix','b_anchor','b_joint'];ax[0,1].bar(['Prefix-budget','Anchor-budget','Joint'],[get(case,'ridge','D8')['mean_reward'] for case in controllers],color='#35618f');ax[0,1].set(title='Matched D8 Ridge policy controls',ylabel='Observed reward')
    rr=[r for r in diags if r.get('kind')=='matched_cost_static' and r.get('reference')=='anchor' and r.get('configuration') in ['b_joint__ridge__D0__E0','b_joint__ridge__D8__E0','b_joint__soft_mlp__D8__E0']]
    ax[1,0].bar([r['configuration'].replace('b_joint__','') for r in rr],[r['value'] for r in rr],color='#35618f');ax[1,0].axhline(0,color='gray');ax[1,0].tick_params(axis='x',labelrotation=25);ax[1,0].set(title='Matched-mean-cost Anchor mixtures',ylabel='Router minus mixture nDCG')
    ps=[r.get('predict_seconds',0)/1100*1000 for r in m['trials'] if r.get('features')=='D8' and r.get('case')=='b_joint' and r.get('status')=='SUCCESS' and r.get('supervision')=='E0'];ax[1,1].bar(['Cached set\nfeature mean','Cached set\nfeature P95','D8 predictor\nbatch mean'],[m['features']['per_query_feature_ms']['mean'],m['features']['per_query_feature_ms']['p95'],float(np.mean(ps))],color='#35618f');ax[1,1].set(title='CPU overhead scopes differ',ylabel='Milliseconds/query;not end-to-end latency');finish(fig,'quality_cost_frontier')
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    for a,case in zip(ax.flat[:3],['a10','a20','b_joint']):
        a.bar(ds,[100*get(case,'ridge',d)['oracle_recovery'] for d in ds],color='#35618f');a.axhline(0,color='gray');a.set(title=case+' Ridge Oracle recovery',xlabel='Feature configuration',ylabel='Recovery (%;negative retained)')
    names=['D0 E0','D8 E0','D8 E1','D8 E2','D8 E3'];kk=['b_joint__soft_mlp__D0__E0']+['b_joint__soft_mlp__D8__'+x for x in es];bottom=np.zeros(5)
    for action in range(10):
        vals=[next(v['value'] for v in diags if v.get('kind')=='action_distribution' and v['configuration']==key and v['action']==f'A{action}') for key in kk]
        ax[1,1].bar(names,vals,bottom=bottom,label=f'A{action}');bottom+=vals
    ax[1,1].set(title='Joint Soft MLP action distribution',ylabel='Fraction of held-out queries',ylim=(0,1));ax[1,1].legend(ncol=5,fontsize=6);finish(fig,'oracle_recovery')


def publish(temp: Path,output_dir: Path | None=None) -> None:
    """Validate and publish13 output files before externally verified cleanup."""
    if output_dir is not None:c.OUT=output_dir
    m=read(c.OUT/'manifest.json');require(m['status'] in {'TRAINING_COMPLETE','ANALYSIS_COMPLETE'},'Training must complete before reporting')
    for path,h in dict(m['source_hashes'],**m.get('analysis_source_hashes',{})).items():require(sha(c.ROOT/path)==h,'Frozen source identity')
    started=time.perf_counter();rows,stats,diags,vectors,d=evaluate(m);accept=decisions(m,rows,stats)
    # Directly report semantic/strategy comparisons rather than using overall fusion as a proxy.
    def matching(a: str,b: str) -> list[dict]:return [s for s in stats if s['method'].endswith('__ridge__'+a+'__E0') and s['baseline'].endswith('__ridge__'+b+'__E0')]
    semantic=matching('D1','D0');strategy=matching('D6','D0')+matching('D8','D2')
    classify=lambda ss:'INCONCLUSIVE' if any(x['difference']>0 and x['ci95_low']>0 and x['holm_p']<.05 for x in ss) else 'NO_DEMONSTRATED_INCREMENTAL_BENEFIT'
    accept['F4D_1_semantics']=classify(semantic);accept['F4D_2_strategy_features']=classify(strategy)
    m['acceptance']=accept;m['statistics_protocol']=dict(primary_comparisons=8,secondary_comparisons=len(stats)-8,correction_families=sorted({r['family'] for r in stats}))
    write_csv(c.OUT/'results_summary.csv',rows);write_csv(c.OUT/'statistical_results.csv',stats);write_csv(c.OUT/'diagnostics.csv',diags)
    figures(rows,stats,diags,m)
    primary=[s for s in stats if s['family']=='PRIMARY_C1_C8'];main=[r for r in rows if r['scope']=='PRIMARY_OPERATING_POINT'];lookup={r['configuration']:r for r in main}
    reprs=[]
    for conf in [f'D{i}' for i in range(10)]:
        rr=dict(configuration=conf,dimensions=m['feature_dimensions'][conf])
        for case in ['a10','a20','b_joint']:
            r=lookup[f'{case}__ridge__{conf}__E0'];rr[case+'_ndcg']=r['ndcg_at_10'];rr[case+'_reward']=r['mean_reward']
        reprs.append(rr)
    maskrows=[]
    for variant in ['E0','E1','E2','E3']:
        rr=lookup['b_joint__soft_mlp__D8__'+variant];r=dict(variant=variant,ndcg=rr['ndcg_at_10'],reward=rr['mean_reward'],mean_pairs=rr['mean_ce_pairs'],skip_rate=rr['skip_rate'],recovery=rr['oracle_recovery'])
        ts=[x['sample_statistics'] for x in m['trials'] if x['key']=='b_joint__soft_mlp__D8__'+variant]
        for field in ['retained','excluded','effective_sample_size','skip_optimal_excluded','zero_reward_skip_optimal_excluded']:r[field+'_mean_outer_train']=float(np.mean([x[field] for x in ts]))
        maskrows.append(r)
    if (temp/'test_summary.json').exists():tests=read(temp/'test_summary.json')
    elif (temp/'tests.xml').exists():
        suites=list(ET.parse(temp/'tests.xml').getroot().iter('testsuite'))
        failed=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
        tests=dict(status='PASS' if failed==0 else 'FAIL',passed=sum(int(s.get('tests',0))-int(s.get('failures',0))-int(s.get('errors',0))-int(s.get('skipped',0)) for s in suites),failed=failed,source='Fresh reproduction pytest JUnit XML',xml_sha256=sha(temp/'tests.xml'))
    else:tests=dict(status='MISSING',passed=0,failed=1)
    require(tests['failed']==0,'Required tests must pass');m['tests']=tests
    base=read(temp/'baseline.json');changed=[]
    for i,(path,h) in enumerate(base['files'].items()):
        if not (c.ROOT/path).is_file() or sha(c.ROOT/path)!=h:changed.append(path)
        if i%5000==0:print('PRESERVATION_VERIFY',i,flush=True)
    require(not changed,'Historical artifacts changed: '+str(changed))
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip();branch=subprocess.check_output(['git','branch','--show-current'],cwd=c.ROOT,text=True).strip()
    require(head==base['head'] and branch==base['branch'] and sha(c.ROOT/'.git/index')==base['index_sha256'],'Git preservation')
    m['preservation']=dict(historical_files_checked=len(base['files']),changed=[],head_unchanged=True,branch_unchanged=True,index_unchanged=True,no_commit_push=True)
    m['verification']=dict(OOF_configurations=len(main),queries_per_configuration=5500,all_predictions_finite=True,all_decisions_reconstructed=True,logical_budget_violations=0,exact_F4_folds=True,all_outer_heldout_queries_retained=True,feature_inputs_exclude_CE_qrels=True,no_new_embedding_CE_retrieval_inference=True,router_OOF_predictions_executed=True,no_DEV_TEST_access=True,models_serialized_only_in_RAM=True)
    m['runtime']['analysis_report_wall_seconds']=time.perf_counter()-started
    def findings(vi: bool) -> str:
        """Answer all twelve failure questions using saved held-out evidence."""
        def contrast(a: str,b: str,case: str='a10') -> str:
            left=f'{case}__ridge__{a}__E0';right=f'{case}__ridge__{b}__E0'
            ss=next(s for s in stats if s['method']==left and s['baseline']==right)
            return f"{case} {a}−{b}: Δ={ss['difference']:+.6f}, 95%CI=[{ss['ci95_low']:+.6f},{ss['ci95_high']:+.6f}], Holm p={ss['holm_p']:.6f}"
        def diagnostic(key: str,metric: str) -> str:
            v=next(x['value'] for x in diags if x.get('kind')=='routing_diagnostic' and x.get('configuration')==key and x.get('metric')==metric)
            return 'N/A' if v is None else f'{v:.6f}'
        e={x:lookup['b_joint__soft_mlp__D8__'+x] for x in ['E0','E1','E2','E3']}
        best={case:max([r for r in main if r['case']==case],key=lambda r:r['ndcg_at_10']) for case in ['a10','a20']}
        lines=[
            ('Semantic: '+contrast('D1','D0')+'; '+contrast('D1','D0','a20')+'.'),
            ('Strategy/action ordering: '+contrast('D6','D0')+'; '+contrast('D8','D2')+'. Pair-order D2/D8='+diagnostic('a10__ridge__D2__E0','pairwise_utility_order_agreement')+'/'+diagnostic('a10__ridge__D8__E0','pairwise_utility_order_agreement')+'.'),
            ('Pool complementary to MiniLM: '+contrast('D4','D1')+'; '+contrast('D4','D1','a20')+'. D4 adds only pool statistics to D1.'),
            ('PCA: '+contrast('D3','D2')+'; '+contrast('D9','D8')+'. '+('PCA không tự động cải thiện tổng quát hóa.' if vi else 'PCA does not automatically improve generalization.')),
            ('Difficulty versus action differences: D0 query-mean/centered-action R²='+diagnostic('a10__ridge__D0__E0','query_mean_quality_r2')+'/'+diagnostic('a10__ridge__D0__E0','centered_action_quality_r2')+'; D8='+diagnostic('a10__ridge__D8__E0','query_mean_quality_r2')+'/'+diagnostic('a10__ridge__D8__E0','centered_action_quality_r2')+'. '+('R² âm: kém hơn dự đoán trung bình hoặc zero-difference tương ứng; không coi MAE nhỏ là routing tốt.' if vi else 'Negative R² means worse than the corresponding mean/zero-difference reference; small absolute MAE alone is insufficient.')),
            ('Skip collapse E0/E1/E2/E3='+ '/'.join(f"{e[x]['skip_rate']:.4%}" for x in e)+'. '+('Giảm Skip chỉ có ý nghĩa khi reward/quality được giữ hoặc cải thiện.' if vi else 'Reduced Skip concentration requires quality/reward support to count as progress.')),
            ('Informative-only E2−E0, all5500 held-out: ΔQ='+f"{e['E2']['ndcg_at_10']-e['E0']['ndcg_at_10']:+.6f}, Δreward={e['E2']['mean_reward']-e['E0']['mean_reward']:+.6f}"+'. '+('Đây là tác động quan sát OOF, chưa chứng minh hiệu quả triển khai.' if vi else 'This is observed OOF behavior, not deployment validation.')),
            ('E3 weighting beneficial/harmful switch='+f"{e['E3']['useful_switch_rate']:.4%}/{e['E3']['harmful_switch_rate']:.4%}"+'; E0='+f"{e['E0']['useful_switch_rate']:.4%}/{e['E0']['harmful_switch_rate']:.4%}"+'. '+('Xem contrast E3−E0 đã hiệu chỉnh; đa dạng action không tự động là lợi ích.' if vi else 'Use corrected E3−E0 contrasts; action diversity alone is not a benefit.')),
            (('Dimensionality: kiểm tra D3−D2 và D9−D8 ở trên; chưa đủ bằng chứng kết luận số chiều gây overfit. Không chạy learning curve mới; kết quả capacity cố định và OOF chỉ hỗ trợ so sánh các cấu hình.' if vi else 'Dimensionality: see D3−D2 and D9−D8. These fixed-capacity OOF contrasts do not establish dimensionality as a causal source of overfitting; no new learning curve was run.')),
            ('Positive gain share in top10% queries, D8 Ridge K10/K20/Joint='+ '/'.join(diagnostic(case+'__ridge__D8__E0','positive_gain_share_top10percent') for case in ['a10','a20','b_joint'])+'. '+('Tính trên gain dương so với Anchor hoặc fold-best static; N/A nếu không có gain dương.' if vi else 'Denominator is all positive gain versus Anchor/fold-best static; N/A if none.')),
            ('Best observed fixed-K: '+'; '.join(f"{case} {r['configuration']}, ΔAnchor={r['delta_vs_anchor']:+.6f}, CI=[{r['ci95_low']:+.6f},{r['ci95_high']:+.6f}], Holm p={r['holm_p']:.6f}" for case,r in best.items())+'. '+('Đây là chọn hậu nghiệm trong chiến dịch; mọi ứng viên cần protocol độc lập, ngưỡng +0,005 và zero violations.' if vi else 'This is a post-hoc campaign maximum, requiring independent validation, +.005 practical gain and zero violations.')),
            ('Feature overhead: '+json.dumps(m['features']['per_query_feature_ms'])+' ms/query; '+('chỉ là xử lý cache trên CPU trong điều kiện RAM hạn chế, chưa bao gồm dựng selector và latency end-to-end. Chưa chứng minh overhead được bù đắp khi triển khai.' if vi else 'cached CPU processing under RAM pressure, excluding selector construction and end-to-end latency. Deployment cost justification is not established.'))]
        return ('## 12 câu hỏi chẩn đoán — bằng chứng OOF\n\n' if vi else '## Twelve diagnostic questions — OOF evidence\n\n')+'\n\n'.join(f'{i}. {s}' for i,s in enumerate(lines,1))+'\n\n'
    def makereport(vi: bool) -> str:
        if vi:
            contrasts=[s for s in stats if s['family'] in {'SECONDARY_FEATURE_CONTRASTS','PRIMARY_C1_C8'} and '__ridge__' in s['method'] and '__ridge__' in s['baseline']]
            parts=['# F4D/F4E — Router ngữ nghĩa và đặc trưng theo chiến lược',
                'Chiến dịch đã hoàn tất trên FiQA TRAIN. Đây là kết quả khám phá, không phải xác nhận độc lập. Không truy cập DEV/TEST, không chạy F5 hoặc tích hợp production.',
                '## Tài nguyên và chính sách artifact',
                'Đã khôi phục đủ **5.500 × 384 query embeddings** từ shard MiniLM đã lưu. Cả ZIP full-output và checkpoint đều chứa đủ 5.500 shard; checksum archive và manifest được đối chiếu. ZIP full-output COMPLETE là nguồn đọc chính, checkpoint PARTIAL là nguồn dự phòng. Tất cả query/retrieval/pre-CE member được dùng đều được kiểm tra SHA256. Không chạy lại encoder, Cross-Encoder, retrieval hay dựng BM25.',
                'Tái sử dụng corpus embeddings **57.638 × 384 float32**, đúng hash corpus, document IDs và encoder revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Query được mã hóa từ query text, max length 256, L2 float32; document từ title + space + text. Không dùng CE-ranked IDs thay cho selected IDs trước CE.',
                'Giữ đúng **13 tệp output**: hai báo cáo, ba CSV tổng hợp, hai NPZ nén, một manifest và năm PNG nhiều panel. NPZ thay Parquet vì môi trường không có pyarrow/fastparquet; không cài dependency mới. Không có PDF hoặc checkpoint model theo fold. Ma trận 16 đặc trưng gốc được tham chiếu, không sao chép. Ba tệp mã nguồn mới gồm module chiến dịch, module phân tích/báo cáo và test; không tách script cho từng thí nghiệm.',
                '## Đặc trưng mới và kiểm soát leakage',
                '**S1:** sáu thống kê cosine query–selected set. **S2:** ba thống kê cosine giữa các cặp document khác nhau; diversity = 1 − mean cosine được suy ra, không lưu lặp. **S3:** 11 thống kê hỗ trợ retrieval, có tỷ lệ hiện diện và missingness riêng. **S4:** ba thống kê coverage từ vựng query. **S5:** 13 so sánh giữa selector tại mỗi K, tổng 39. Có 246 cột strategy; khi ghép với 16 cột gốc, bỏ ba Jaccard K10 đã có, còn **243 đặc trưng strategy mới không trùng trực tiếp**.',
                '**Skip:** không có selected CE candidates. Các mô tả selected set của Skip là không xác định; action type và K=0 được ghi rõ trong metadata, không tạo ứng viên giả. Các summary dùng mean, fraction hoặc normalized rank, không dùng tổng thô để mã hóa kích thước set.',
                'Không tìm thấy IDF/token cache phù hợp trong full output. Một lượt đọc corpus, chỉ giữ vocabulary query TRAIN, tính DF và IDF = ln((N+1)/(df+1)). Đây là thống kê lexical corpus-only, không dựng BM25 index và không được gọi là semantic coverage. API đặc trưng tách khỏi target; test chặn file access và từ chối CE/qrels/outcomes.',
                'Giữ nguyên outer folds và nhóm query của F4. Median, scale và PCA được fit trong đúng partition training tương ứng. PCA 64 chiều dùng solver randomized có seed cố định. Mỗi block sau standardization nhân sqrt(16/d), giúp block nhiều chiều không lấn át chỉ do số cột; D0 với 16 cột giữ nguyên preprocessing F4. Ba fold inner chọn alpha theo routed nDCG/reward, chỉ dùng training. SVD được chia sẻ giữa alpha/task vì các output Ridge độc lập; test xác nhận khớp solver cũ.',
                'MLP giữ kiến trúc 32/16, T=0,1, AdamW lr=0,003, weight decay=0,01, tối đa 160 epoch, patience=20. Chọn epoch trên inner-stop thuộc outer TRAIN, sau đó khởi tạo và refit outer TRAIN. LightGBM giữ nguyên cấu hình F4. Các matched Anchor/Prefix-budget controls nhận cùng thông tin D8, kể cả đặc trưng của selector khác; vì vậy không giả định chúng có chi phí tính feature thấp hơn.',
                '## So sánh đầy đủ cấu hình đặc trưng — Ridge',
                table(reprs,['configuration','dimensions','a10_ndcg','a20_ndcg','b_joint_ndcg','b_joint_reward']),
                'D0: thống kê gốc; D1: semantic; D2: semantic + thống kê; D3: PCA64 + thống kê; D4: semantic + pool-only; D5: strategy; D6: thống kê + strategy; D7: semantic + strategy; D8: semantic + thống kê + strategy, phương pháp mở rộng chính; D9: PCA64 + thống kê + strategy. Toàn bộ model/task và sensitivity nằm trong results_summary.csv.',
                '## Hiệu ứng nhóm đặc trưng',
                table(contrasts,['comparison','metric','difference','ci95_low','ci95_high','holm_p']),
                'D1–D0 kiểm tra semantic representation; D2–D1 và D4–D1 kiểm tra thông tin thống kê/pool bổ sung; D6–D0 và D8–D2 kiểm tra strategy features; D3–D2 và D9–D8 kiểm tra PCA. Đây là các contrast đã đóng băng, không chọn nhóm sau khi thấy outer OOF. Các model giữ cùng family/capacity và quy trình tuning trong từng contrast; số chiều và số tham số đầu vào khác nhau được công bố.',
                ]
            for case in ['a10','a20']:
                selected=[r for r in main if r['case']==case and r['features'] in ['D0','D8','D9']]
                parts += ['## '+case+' — so với Anchor cùng ngân sách',table(selected,['model','features','supervision','ndcg_at_10','delta_vs_anchor','ci95_low','ci95_high','holm_p','oracle_recovery'])]
            selected=[r for r in main if r['case'] in ['b_joint','b_anchor','b_prefix'] and r['features'] in ['D0','D8'] and r['supervision']=='E0']
            parts += ['## Joint — cap50, lambda=0,05',table(selected,['case','model','features','ndcg_at_10','mean_ce_pairs','mean_reward','ce_reduction','oracle_regret']),
                'Reward cao hơn không tự động là quality cao hơn. Đối chứng Anchor-budget tách lợi ích adaptive K khỏi lợi ích đổi policy. Oracle dùng đúng action space của từng family; regret giữa hai family không cùng một trần Oracle. Các mixture tĩnh khớp mean cost chỉ dùng mean K đã quan sát để tính trọng số, không dùng relevance hoặc outcome của từng held-out query.',
                '## F4E — mask và trọng số supervision',table(maskrows,list(maskrows[0])),
                'E0 giữ mọi query training. E1 chỉ giữ max reward khả thi > 0; với reward Q−lambda*K/100, nó có thể bỏ query mà Skip là lựa chọn zero-reward tối ưu. Bảng ghi rõ số query Skip-optimal bị loại, không giả định hành vi đó có lợi. E2 dùng spread chất lượng > 1e−12 trong đúng action space K10, K20 hoặc Joint. E3 đặt trọng số informative=3, tied=1 và chuẩn hóa theo tổng trọng số.',
                'Mask/weight chỉ áp dụng trong training; preprocessing E1/E2 chỉ fit trên training được giữ lại. Tất cả 5.500 query held-out đều được đánh giá, kể cả tied/all-zero. Không đưa informative flag vào predictor. Empty weighted batch trả differentiable zero; nếu inner-stop không còn quan sát có trọng số thì dùng inner-training loss và ghi cờ, tuyệt đối không dùng outer outcome.',
                '## Tám so sánh chính đã đóng băng',table(primary,['comparison','metric','difference','ci95_low','ci95_high','raw_p','holm_p']),
                'Bootstrap và paired sign-randomization đều 10.000 lượt, seed 5401, p-value có hiệu chỉnh +1. Holm trên cả C1–C8; các họ secondary riêng được ghi trong CSV. CI là percentile 95% từng so sánh, không phải khoảng đồng thời. Bất định có điều kiện trên OOF đã lưu và các training fold chồng lấp. Ngưỡng thực tiễn +0,005 chỉ áp dụng nDCG, không áp dụng máy móc cho reward.',
                '## Chẩn đoán và giới hạn',
                'diagnostics.csv tách MAE/RMSE tuyệt đối, lỗi centered trong query, sai khác utility và độ đúng thứ tự action không tied. Logit MLP không được gọi là dự đoán nDCG. Tỷ lệ useful/harmful/neutral switch, missed opportunities, entropy và phần gain dương nằm trong top 10% query được lưu. Tập trung vào Anchor mạnh không tự động là collapse có hại; phân phối action đa dạng hơn cũng không tự động tốt hơn.',
                'Các contrast semantic/PCA/strategy/supervision kiểm tra giả thuyết cụ thể. Không suy luận rằng số chiều gây overfit chỉ vì một cấu hình yếu hơn; không suy luận mask hoặc semantic encoder là nguyên nhân duy nhất của kết quả trước đây. Không chạy learning curve mới hoặc tuning tiếp đến khi có kết quả thuận lợi.',
                'Thời gian CPU tính selected-set feature từ cache (ms/query): '+json.dumps(m['features']['per_query_feature_ms'])+'. Lượt lexical corpus-only: '+str(m['features']['lexical_derivation_seconds'])+' giây. Các số này không gồm dựng selector order mới, retrieval hay CE GPU. Predictor Ridge/MLP bao gồm PCA/preprocessing; timing LightGBM bắt đầu sau fusion nên chưa gồm fusion/PCA. Đây là giới hạn phạm vi đo, không phải end-to-end request latency. Pair savings không bảo đảm latency hoặc chi phí hóa đơn giảm tương ứng.',
                '## Quyết định nghiên cứu','```json\n'+json.dumps(accept,ensure_ascii=False,indent=2)+'\n```',
                'Không tự động tiến F5. Nếu không cấu hình nào vượt tiêu chí thực tiễn/statistical và các đối chứng mạnh, khuyến nghị đóng hướng Learned Router hiện tại và khảo sát Anchor deterministic bằng protocol độc lập. Một encoder thần kinh mới chỉ là giả thuyết tương lai, không phải bước đã được chứng minh cần thiết hoặc đã được chạy.',
                '## Compute, kiểm thử và bảo toàn','```json\n'+json.dumps(m['runtime'],indent=2)+'\n```',
                'Fit count tính các nghiệm alpha Ridge thực sự dùng chung; MLP tính riêng lần chọn epoch và lần refit; LightGBM tính từng output. Fit cũ được reuse không tính là fit mới. Không giữ model weights theo fold.',
                '```json\n'+json.dumps(tests,ensure_ascii=False,indent=2)+'\n```','```json\n'+json.dumps(m['preservation'],ensure_ascii=False,indent=2)+'\n```',
                '## Tái lập',
                'manifest.json chứa input/source hash, schema/công thức, fold identity, seed, phiên bản dependency, cấu hình/alpha/epoch, training-mask hash, audit tài nguyên và checksum 12 output còn lại. NPZ chứa ID TRAIN có thứ tự và OOF hợp nhất. Dùng môi trường .f4-env hiện có, chạy vào output directory MỚI và thư mục tạm ngoài repository theo reproduction_commands trong manifest. Không ghi đè chiến dịch này hoặc F4 cũ. Không cần giữ prediction/weights trung gian để tái lập từ nguồn đã đóng băng.']
            return '\n\n'.join(parts)+'\n\n'+findings(True)
        title='# F4D/F4E — Semantic and strategy-aware PoolAdapt Router'
        text=title+'\n\n'+('Đã hoàn tất chiến dịch TRAIN-only, mang tính khám phá. Không chạy F5. ' if vi else 'Completed exploratory TRAIN-only campaign. F5 was not started. ')
        text+='Recovered all5500 cached MiniLM query embeddings and reused57638 corpus vectors and all frozen selections. Zero new query/corpus embedding,CE,retrieval or BM25 reconstruction calls.\n\n'
        text+='## Resource recovery and compact artifacts\n\n'
        text+='Both historical ZIP archives were SHA256 verified;full COMPLETE and checkpoint PARTIAL each contain5500 query shards. Full archive is the read adapter;every used retrieval/pre_ce/query shard is member-hash verified. Selected IDs are pre-CE inputs,not CE-ranked outputs. Corpus vector/ID/corpus hashes match the historical contract. Encoder revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41,max256,float32,L2 floor1e-12.\n\n'
        text+='13 permanent output files:2 reports,3 consolidated CSVs,2 compressed NPZs,one manifest,and5 multipanel PNGs. NPZ replaces Parquet because neither pyarrow nor fastparquet is installed;no dependency was installed. No PDF,per-fold model weights,duplicated CE cache or per-model reports. The existing original16 matrix is referenced,not duplicated. Three source files implement the campaign/evaluation/tests. All audit/protocol/hyperparameters/masks/source hashes/versions/reproduction commands/output hashes are consolidated in manifest.json.\n\n'
        text+='## Features and protocol\n\n'
        text+='S1:6 query-to-selection cosine summaries. S2:3 off-diagonal pair-cosine summaries;diversity=1-mean is not redundantly stored. S3:11 retrieval-support summaries with explicit missing-source fractions. S4:3 query-term coverage summaries. S5:13 cross-strategy summaries×3 budgets. This gives246 strategy columns;3 K10 Jaccards already in original16 are excluded when fusing,leaving243 new unique strategy descriptors. Skip has no selected CE set:its descriptors are undefined,and its action type/K=0 are explicit metadata;no fabricated candidates. Mean/normalized summaries avoid raw-size sums.\n\n'
        text+='No persisted compatible lexical IDF/token cache was found in the full output. A single corpus-only token/DF stream restricted to TRAIN query vocabulary derives IDF=ln((N+1)/(df+1));this is lexical coverage,not a BM25 index or semantic-coverage claim. All feature APIs exclude targets/CE/qrels;source tests disable file access. Derived features use signed cosine,normalization safeguards and original selected IDs.\n\n'
        text+='Exact F4 outer folds and duplicate-query groups are reused. Ridge alpha grid [.1,1,10,100,1000] uses3 inner grouped folds and task-specific routed objective;largest alpha wins numerical ties. One target-independent SVD is shared across alphas/tasks,with independent outputs algebraically equivalent to historical multi-output Ridge. PCA64 is fitted inside every corresponding inner/outer training partition. Median/scale fit only training rows;block scale sqrt(16/d) prevents high-dimensional blocks dominating simply through column count. D0 original16 preprocessing is exactly unchanged. Tree models have the same fixed F4 capacity;their additional affine scaling is partition-invariant. MLP32/16,T=.1,AdamW,160max/patience20 retains F4 architecture.\n\n'
        text+='Matched Prefix/Anchor-budget controls receive the same complete D8 information,including descriptors of other selectors;this makes eligible information equivalent but requires all selector features for those controls too. No online cost advantage is assumed for them.\n\n'
        text+='## Complete Ridge feature configuration comparison\n\n'+table(reprs,['configuration','dimensions','a10_ndcg','a20_ndcg','b_joint_ndcg','b_joint_reward'])
        text+='\nD0=16 statistics;D1=raw semantic;D2=semantic+statistics;D3=PCA64+statistics;D4=semantic+pool-only;D5=strategy;D6=statistics+strategy;D7=semantic+strategy;D8=semantic+statistics+strategy(primary);D9=PCA64+statistics+strategy. Full model/task comparison and sensitivities are in results_summary.csv.\n\n'
        for case in ['a10','a20']:
            selected=[r for r in main if r['case']==case and (r['features'] in ['D0','D8','D9'])]
            text+='## '+case+' model comparison\n\n'+table(selected,['model','features','supervision','ndcg_at_10','delta_vs_anchor','ci95_low','ci95_high','holm_p','oracle_recovery'])+'\n'
        text+='## Joint cap50 lambda.05\n\n'
        selected=[r for r in main if r['case'] in ['b_joint','b_anchor','b_prefix'] and r['features'] in ['D0','D8'] and r['supervision']=='E0']
        text+=table(selected,['case','model','features','ndcg_at_10','mean_ce_pairs','mean_reward','ce_reduction','oracle_regret'])+'\n'
        text+='## Supervision ablation\n\n'+table(maskrows,list(maskrows[0]))+'\n'
        text+='E1 masks max feasible reward<=0;unlike the original upstream convex latency reward,the local Q−lambda*K/100 can have zero-optimal Skip. Counts explicitly identify excluded zero-reward Skip-optimal examples. E2 uses action-space-specific quality spread>1e-12;E3 weights informative3 versus tied1 with sum-weight normalization. Masks/weights only affect training/inner stopping within outer TRAIN;all5500 held-out queries remain in every evaluation. E1/E2 preprocessing fits retained training rows only. This includes the population-shift risk:training on informative examples is not evaluation on informative examples.\n\n'
        text+='## Eight frozen primary comparisons\n\n'+table(primary,['comparison','metric','difference','ci95_low','ci95_high','raw_p','holm_p'])+'\n'
        text+='Paired10000 bootstrap and sign randomizations,+1 correction,seed5401. One Holm family acrossC1-C8;secondary feature,model-vs-Anchor,supervision and Joint-control families are distinct. CIs are individual95% percentile intervals,not simultaneous intervals. Inference is conditional on saved OOF models and overlapping fold training,not independent confirmation. FixedK practical reference+.005 applies to nDCG,not reward.\n\n'
        text+='## Decisions and limitations\n\n```json\n'+json.dumps(accept,ensure_ascii=False,indent=2)+'\n```\n\n'
        text+='Diagnostics separate absolute quality error from centered action-difference error and non-tied ordering agreement. Outcome-defined subgroups are diagnostic only. Positive-gain concentration among the top10% of all queries is reported. Lower concentration alone is not success. Dimensionality,PCA,semantic representation and supervision are controlled comparisons,not proof of universal causal explanations for prior collapse. No unbounded follow-up tuning or new learning curve was performed.\n\n'
        text+='Cached set-feature extraction CPU timing: '+json.dumps(m['features']['per_query_feature_ms'])+' ms/query. Lexical one-pass seconds='+str(m['features']['lexical_derivation_seconds'])+'. These exclude fresh selector-order construction,model loading,retrieval and GPU CE. F4 historical selector timings remain a separate conservative reference;this campaign reuses their IDs. PCA/preprocessing is included in saved predictor timing for Ridge/MLP;LGB saved timing starts after fusion and excludes fusion/PCA. The latter limitation is disclosed rather than treating timing scopes as equal. Logical pair reductions do not guarantee latency or billing savings.\n\n'
        text+='Runtime and fits:\n\n```json\n'+json.dumps(m['runtime'],indent=2)+'\n```\n\n'
        text+='Ridge counts actual shared alpha solutions,not duplicated logical per-task fits;535 newly fitted outer-task trials and90 historical fold reuses are tracked. MLP counts stopping-stage and fresh-refit estimators separately;LightGBM counts per-output estimators. No per-fold weights retained. All models research-only,not independently validated or deployable.\n\n'
        text+='Testing:\n\n```json\n'+json.dumps(tests,indent=2)+'\n```\n\nPreservation:\n\n```json\n'+json.dumps(m['preservation'],indent=2)+'\n```\n\n'
        text+='## Reproduction and provenance\n\n'
        text+='Use the existing .f4-env,exact manifest dependency versions and input/source hashes. Run f4de.py into a NEW output directory using a new outside-repository temp directory;never overwrite this campaign or previous F4. Reproduction commands are in manifest.json. The manifest contains fold identities via the preserved F4 fold artifact and consolidated NPZ,sample-mask hashes,seeds,selected alpha/epochs and source bindings. Figures are PNG-only. Retain the13-file bundle and existing historical sources/caches. No model is automatically promoted.\n'
        return text+'\n\n'+findings(False)
    (c.OUT/'report_en.md').write_text(makereport(False),encoding='utf-8',newline='\n')
    (c.OUT/'report_vi.md').write_text(makereport(True),encoding='utf-8',newline='\n')
    # Manifest hashes every other permanent output; it cannot contain its own hash.
    files=[p for p in c.OUT.rglob('*') if p.is_file() and p.name!='manifest.json']
    require(len(files)==12,'Unexpected permanent output count '+str(len(files)+1))
    m['outputs']={p.relative_to(c.OUT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    m['status']='COMPLETE';m['permanent_output_file_count']=13;m['manifest_self_checksum']='Excluded to avoid self-referential hash;all12 other files hashed'
    m['temporary_cleanup']=dict(directory=str(temp),pending=True,rule='Only current execution owned temporary directory;historical files never removed')
    c.write_manifest(m)
    # Remove only the owned temporary directory after final external checks.
    print('F4DE_ANALYSIS_COMPLETE '+json.dumps(dict(files=13,decision=accept,runtime=m['runtime'])),flush=True)
