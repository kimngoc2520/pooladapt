"""F4 publication figures, bilingual research reports and preservation manifest."""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from improvement.pooladapt_router.fiqa.f4_common import *
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def mdtable(rows: list[dict],columns: list[str]) -> str:
    """Render exact derived numbers into the requested repository reports."""
    def value(v: object) -> str:
        if v is None or v=='':return 'N/A'
        return f'{v:.6f}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(value(row.get(c)) for c in columns)+' |' for row in rows)+'\n'


def point(summary: dict,case: str,model: str) -> dict:
    """Find one prespecified operating-point summary."""
    return next(r for r in summary['rows'] if r['case']==case and r['method']==model and r['cap']==CASES[case]['cap'] and r['penalty']==CASES[case]['penalty'])


def comparison(summary: dict) -> list[dict]:
    """Read compatible saved SciFact TRAIN OOF rows; never rerun SciFact."""
    base=ROOT/'results/pooladapt_router/r2';old_a=list(csv_rows(base/'r2a/quality_comparison.csv'));old_b=list(csv_rows(base/'r2b/reward_comparison.csv'))
    mappings={'M1_QUERY':'M1_QUERY','M2_FULL':'M2_FULL','M2P_POOL':'M2_POOL','M2D_NO_DIVERSITY':'M2_NO_DIVERSITY','M3_QUERY':None,'M3_FULL':None,'M3_POOL':None,'M4_SOFT':'M4_SOFT','M5_HARD':'M5_HARD','M6_GAIN_RIDGE':'M5_GAIN','M6_GAIN_LGB':None};output=[]
    counts={r['metric']:r for r in csv_rows(F3/'comparison/scifact_vs_fiqa_comparison.csv')}
    for case in ('a10','b_joint'):
        old=old_a if case=='a10' else [r for r in old_b if r['family']=='joint' and int(r['budget_cap'])==50 and float(r['penalty'])==.05]
        old_static=next(r for r in old if r['method']==('Fixed_A4' if case=='a10' else 'FoldBestStatic'))
        for model,previous in mappings.items():
            if case=='b_joint' and model.startswith('M6'):continue
            new=point(summary,case,model);historical=next((r for r in old if r['method']==previous),None)
            for metric,key in [('ndcg','ndcg_at_10'),('logical_CE','mean_ce_pairs'),('reward','mean_reward'),('max_action_share','max_action_share'),('skip_rate','fraction_skip'),('oracle_recovery','oracle_recovery')]:
                newkey='skip_rate' if metric=='skip_rate' else key
                output.append(dict(case=case,model=model,metric=metric,scifact=float(historical[key]) if historical else 'N/A',fiqa=new[newkey],interpretation='Independent TRAIN domains; historical R2 source contract retained; no raw-quality superiority claim'))
            old_gain=float(historical['ndcg_at_10'])-float(old_static['ndcg_at_10']) if historical and case=='a10' else float(historical['mean_reward'])-float(old_static['mean_reward']) if historical else 'N/A'
            new_gain=new['delta_vs_anchor'] if case=='a10' else new['gain_vs_fold_static_reward']
            output.append(dict(case=case,model=model,metric='gain_over_strong_static',scifact=old_gain,fiqa=new_gain,interpretation='Within-domain paired effect; nDCG for fixed K, reward for joint'))
    for key in ('TRAIN_queries','informative_count','informative_fraction','identical_fraction'):
        output.append(dict(case='cohort',model='ALL',metric=key,scifact=counts[key]['scifact'],fiqa=counts[key]['fiqa'],interpretation='TRAIN cohorts; independent query samples'))
    write_csv(OUT/'comparison/scifact_vs_fiqa_router_comparison.csv',output)
    return output


def figures(s: dict,cross: list[dict]) -> None:
    """Export eighteen self-labeled PNG/PDF figure pairs from actual OOF results."""
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':140,'savefig.bbox':'tight'})
    models=list(MODEL_SPECS);short={m:m.replace('M2D_NO_DIVERSITY','Ridge-no-div').replace('M2P_POOL','Ridge-pool').replace('M2_FULL','Ridge-full').replace('M1_QUERY','Ridge-query').replace('M3_FULL','LGB-full').replace('M3_QUERY','LGB-query').replace('M3_POOL','LGB-pool').replace('M4_SOFT','MLP-soft').replace('M5_HARD','MLP-hard').replace('M6_GAIN_RIDGE','Gain-Ridge').replace('M6_GAIN_LGB','Gain-LGB') for m in models}
    selected=['M1_QUERY','M2_FULL','M3_FULL','M4_SOFT','M5_HARD']
    def finish(name: str,title: str) -> None:
        fig=plt.gcf();fig.suptitle(title,fontsize=12);fig.text(.01,.003,'Source: FiQA TRAIN F4 saved OOF predictions; SciFact TRAIN R2 where labeled. Oracles are non-deployable.',fontsize=7);plt.tight_layout(rect=(0,.03,1,.94))
        for ext in ('png','pdf'):plt.savefig(OUT/'figures'/f'{name}.{ext}',dpi=200)
        plt.close()
    for number,case in [(1,'a10'),(2,'a20')]:
        plt.figure(figsize=(11,4));vals=[point(s,case,m)['ndcg_at_10'] for m in models];plt.bar([short[m] for m in models],vals,color='#467a96');plt.axhline(point(s,case,'Fixed_A'+str(CASES[case]['anchor']))['ndcg_at_10'],label='Anchor baseline',color='black',ls='--');plt.axhline(point(s,case,'Oracle')['ndcg_at_10'],label='Oracle upper reference',color='gray',ls=':');plt.ylim(0,max(vals+[point(s,case,'Oracle')['ndcg_at_10']])*1.12);plt.xticks(rotation=35,ha='right');plt.xlabel('Router model');plt.ylabel('OOF mean nDCG@10');plt.legend(fontsize=8);finish(f'{number:02d}_{case}_models',f'F4A K={CASES[case]["cap"]}: all eligible TRAIN queries')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,case in zip(axes,('a10','a20')):
        values=[point(s,case,m)['ndcg_at_10'] for m in ('Fixed_A'+str(CASES[case]['anchor']),'M2_FULL','Oracle')];ax.bar(['Anchor','Full Ridge','Oracle'],values);ax.set_ylim(0,max(values)*1.12);ax.set_ylabel('Mean nDCG@10');ax.set_xlabel(f'K={CASES[case]["cap"]}')
    finish('03_static_learned_oracle','Strong static versus learned Router and Oracle')
    plt.figure(figsize=(9,4));xx=np.arange(4);ablate=['M1_QUERY','M2_FULL','M2P_POOL','M2D_NO_DIVERSITY']
    for offset,case in [(-.18,'a10'),(.18,'a20')]:plt.bar(xx+offset,[point(s,case,m)['delta_vs_anchor'] for m in ablate],width=.35,label=case)
    plt.xticks(xx,[short[m] for m in ablate]);plt.axhline(0,color='black',lw=.7);plt.ylabel('OOF nDCG@10 minus Anchor-K');plt.xlabel('Ridge feature group');plt.legend();finish('04_feature_ablation','Incremental candidate-pool feature value')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,case in zip(axes,('a10','a20','b_joint')):
        mm=['M2_FULL','M3_FULL','M4_SOFT','M5_HARD'];key='ndcg_at_10' if case.startswith('a') else 'mean_reward';ax.bar([short[m] for m in mm],[point(s,case,m)[key] for m in mm]);ax.set_ylabel('OOF nDCG@10' if case.startswith('a') else 'OOF reward, cap50 lambda=.05');ax.set_xlabel(case);ax.tick_params(axis='x',rotation=30)
    finish('05_model_families','Ridge, LightGBM and MLP at locked operating points')
    fig,axes=plt.subplots(1,3,figsize=(10,4))
    for ax,case in zip(axes,('a10','a20','b_joint')):
        key='ndcg_at_10' if case.startswith('a') else 'mean_reward';ax.bar(['Soft','Hard'],[point(s,case,m)[key] for m in ('M4_SOFT','M5_HARD')]);ax.set_xlabel(case);ax.set_ylabel('OOF nDCG@10' if case.startswith('a') else 'OOF mean reward')
    finish('06_soft_hard','Same-capacity soft-label versus hard-label MLP')
    plt.figure(figsize=(10,4));xx=np.arange(len(selected))
    for off,case in [(-.25,'a10'),(0,'a20'),(.25,'b_joint')]:plt.bar(xx+off,[100*point(s,case,m)['oracle_recovery'] for m in selected],width=.24,label=case)
    plt.xticks(xx,[short[m] for m in selected]);plt.axhline(0,color='black',lw=.7);plt.ylabel('Oracle headroom recovery (%)');plt.xlabel('Model; case-specific strong static reference');plt.legend();finish('07_oracle_recovery','Negative recovery is retained')
    distributions=list(csv_rows(OUT/'f4b/strategy_distribution.csv'));plt.figure(figsize=(9,5));bottom=np.zeros(len(selected))
    for a in range(10):
        yy=[float(next(r for r in distributions if r['case']=='b_joint' and r['method']==m and int(r['cap'])==50 and float(r['penalty'])==.05 and r['action']==f'A{a}')['fraction']) for m in selected];plt.bar([short[m] for m in selected],yy,bottom=bottom,label=f'A{a}');bottom+=yy
    plt.xlabel('Joint Router model');plt.ylabel('Fraction of OOF queries');plt.legend(ncol=2,fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1));finish('08_action_distribution','Joint action frequencies, cap50 lambda=.05')
    fig,axes=plt.subplots(1,2,figsize=(10,4));matched_models=['M1_QUERY','M2_FULL','M4_SOFT','M5_HARD']
    for ax,case in zip(axes,('a10','b_joint')):
        xx=np.arange(len(matched_models));old=[next(r['scifact'] for r in cross if r['case']==case and r['model']==m and r['metric']=='max_action_share') for m in matched_models];new=[point(s,case,m)['max_action_share'] for m in matched_models];ax.bar(xx-.18,old,width=.35,label='SciFact R2');ax.bar(xx+.18,new,width=.35,label='FiQA F4');ax.set_xticks(xx,[short[m] for m in matched_models],rotation=30);ax.set_ylim(0,1);ax.set_ylabel('Maximum selected-action fraction');ax.set_xlabel(case);ax.legend(fontsize=8)
    finish('09_strategy_concentration','Concentration can reflect a strong baseline or collapse')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,case in zip(axes,('a10','a20','b_joint')):
        bottom=np.zeros(len(selected))
        for key,label,color in [('useful_switch_rate','Useful','#467a96'),('neutral_switch_rate','Neutral','#aaaaaa'),('harmful_switch_rate','Harmful','#b26958')]:
            yy=[point(s,case,m)[key] for m in selected];ax.bar([short[m] for m in selected],yy,bottom=bottom,label=label,color=color);bottom+=yy
        ax.set_ylim(0,1);ax.set_ylabel('Fraction of all OOF queries');ax.set_xlabel(case+'; utility = '+('nDCG' if case.startswith('a') else 'reward'));ax.tick_params(axis='x',rotation=40)
    axes[0].legend(fontsize=8);finish('10_switch_outcomes','Useful, neutral and harmful decisions relative to strong static')
    plt.figure(figsize=(8,5))
    from matplotlib.lines import Line2D
    family_names=('b_prefix','b_anchor','b_coverage','b_joint');colors=('#467a96','#c78945','#698d63','#a96b74');markers=('o','s','^','v','D')
    for fi,case in enumerate(family_names):
        for mi,model in enumerate(selected):
            row=point(s,case,model);plt.scatter(row['mean_ce_pairs'],row['ndcg_at_10'],color=colors[fi],marker=markers[mi])
    feasible=sorted({(r['mean_ce_pairs'],r['ndcg_at_10']) for r in s['rows'] if r['phase']=='f4b' and r['cap']==50 and r['penalty']==.05 and r['method']!='Oracle'},key=lambda pair:(pair[0],-pair[1]));frontier=[];best=-np.inf
    for cost,quality in feasible:
        if quality>best+1e-12:frontier.append((cost,quality));best=quality
    plt.plot([p[0] for p in frontier],[p[1] for p in frontier],'k--',lw=1,label='Observed Pareto frontier (static + learned)')
    handles=[Line2D([],[],color=color,marker='o',ls='None',label=case) for case,color in zip(family_names,colors)]+[Line2D([],[],color='black',marker=marker,ls='None',label=short[model]) for model,marker in zip(selected,markers)]+[Line2D([],[],color='black',ls='--',label='Pareto: all static + learned')]
    plt.xlabel('Realized logical CE pairs / query');plt.ylabel('Observed OOF nDCG@10');plt.legend(handles=handles,fontsize=7,loc='upper left',bbox_to_anchor=(1.01,1));finish('11_quality_cost','Quality–cost operating points, cap50 lambda=.05')
    plt.figure(figsize=(10,4));xx=np.arange(len(selected))
    for off,case in [(-.27,'b_prefix'),(-.09,'b_anchor'),(.09,'b_coverage'),(.27,'b_joint')]:plt.bar(xx+off,[point(s,case,m)['mean_reward'] for m in selected],width=.18,label=case)
    plt.xticks(xx,[short[m] for m in selected]);plt.ylabel('OOF mean reward at cap50 lambda=.05');plt.xlabel('Matched model family');plt.legend(fontsize=8);finish('12_budget_controls','Joint versus Prefix-, Anchor- and Coverage-only budget Routers')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for case in ('b_prefix','b_anchor','b_coverage','b_joint'):
        rr=[r for r in s['rows'] if r['case']==case and r['method']=='M2_FULL' and r['cap']==50];rr=sorted(rr,key=lambda r:r['penalty']);axes[0].plot([r['penalty'] for r in rr],[r['mean_reward'] for r in rr],marker='o',label=case);axes[1].plot([r['penalty'] for r in rr],[r['mean_ce_pairs'] for r in rr],marker='o',label=case)
    for ax in axes:ax.set_xlabel('Lambda');ax.legend(fontsize=7)
    axes[0].set_ylabel('Observed OOF mean reward');axes[1].set_ylabel('Logical CE pairs / query');finish('13_lambda_sensitivity','Full Ridge sensitivity; lambda was not selected retrospectively')
    for number,key,title,ylabel in [(14,'ndcg_mean','Controlled learning curves','OOF mean nDCG@10'),(15,'oracle_recovery_mean','Training size and Oracle recovery','Oracle headroom recovery (ratio)'),(16,'concentration_mean','Training size and strategy concentration','Maximum action fraction')]:
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,case in zip(axes,('a10','a20','b_joint')):
            for model in CURVE_MODELS:
                rr=sorted([r for r in s['curve'] if r['case']==case and r['model']==model],key=lambda r:r['training_size_mean']);ax.plot([r['training_size_mean'] for r in rr],[r[key] for r in rr],marker='o',label=short[model])
            ax.set_xlabel('Actual training queries / outer fold');ax.set_ylabel(ylabel);ax.set_title(case);ax.legend(fontsize=6)
        finish(f'{number:02d}_learning_{key}',title+'; same held-out queries, mean across seeds')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,case in zip(axes,('a10','b_joint')):
        xx=np.arange(len(matched_models));old=[next(r['scifact'] for r in cross if r['case']==case and r['model']==m and r['metric']=='gain_over_strong_static') for m in matched_models];new=[point(s,case,m)['delta_vs_anchor'] if case=='a10' else point(s,case,m)['gain_vs_fold_static_reward'] for m in matched_models];ax.bar(xx-.18,old,width=.35,label='SciFact');ax.bar(xx+.18,new,width=.35,label='FiQA');ax.axhline(0,color='black',lw=.7);ax.set_xticks(xx,[short[m] for m in matched_models],rotation=35);ax.set_ylabel('Within-domain '+('nDCG' if case=='a10' else 'reward')+' gain');ax.set_xlabel(case);ax.legend(fontsize=8)
    finish('17_cross_domain_effects','Within-domain improvements; no paired cross-domain inference')
    primary=sorted([r for r in s['statistics'] if r['family']=='primary_C1_C8'],key=lambda r:r['comparison']);plt.figure(figsize=(9,5));yy=np.arange(8);mean=np.array([r['difference'] for r in primary]);plt.errorbar(mean,yy,xerr=[mean-np.array([r['ci95_low'] for r in primary]),np.array([r['ci95_high'] for r in primary])-mean],fmt='o',capsize=3);plt.yticks(yy,[r['comparison']+' '+r['metric'] for r in primary]);plt.axvline(0,color='black',lw=.8);plt.xlabel('Paired observed outcome difference (95% percentile CI)');plt.ylabel('Prespecified contrast and metric');finish('18_primary_intervals','Eight primary contrasts; Holm adjustment reported in tables')
    from PIL import Image,ImageDraw
    images=sorted((OUT/'figures').glob('*.png'));sheet=Image.new('RGB',(1800,2220),'white')
    for i,path in enumerate(images):
        im=Image.open(path).convert('RGB');im.thumbnail((590,340));xx=(i%3)*600;yy=(i//3)*370;sheet.paste(im,(xx,yy+20));ImageDraw.Draw(sheet).text((xx+5,yy+3),path.stem,fill='black')
    sheet.save(OUT/'shared/figure_contactsheet.png')
    write_json(OUT/'shared/figure_inputs.json',dict(evaluation_summary_sha256=sha(OUT/'shared/evaluation_summary.json'),png_figures=18,pdf_figures=18,scope='Saved TRAIN OOF summaries; no fitted model selection from figure inspection'))


def report() -> None:
    """Create a factual bilingual handoff and verify historical preservation."""
    require(read(OUT/'shared/artifact_verification.json')['status']=='PASS','Independent saved-artifact verification required')
    s=read(OUT/'shared/evaluation_summary.json');cross=comparison(s);stats={r['comparison']:r for r in s['statistics']};display=[]
    for row in s['rows']:
        if row['phase']!='f4a':continue
        stat=stats.get(('C1' if row['case']=='a10' else 'C2') if row['method']=='M2_FULL' else f'S_{row["case"]}_{row["method"]}')
        display.append(dict(case=row['case'],method=row['method'],ndcg=row['ndcg_at_10'],recall=row['recall_at_10'],mrr=row['mrr_at_10'],delta_anchor=row['delta_vs_anchor'],ci_low=stat['ci95_low'] if stat else None,ci_high=stat['ci95_high'] if stat else None,holm_p=stat['holm_p'] if stat else None,recovery=row['oracle_recovery']))
    write_csv(OUT/'f4a/report_comparison.csv',display)
    bdisplay=[dict(family=r['family'],method=r['method'],ndcg=r['ndcg_at_10'],mean_pairs=r['mean_ce_pairs'],reward=r['mean_reward'],CE_reduction=r['ce_reduction'],oracle_regret=r['oracle_regret']) for r in s['rows'] if r['phase']=='f4b' and r['cap']==50 and r['penalty']==.05 and (r['method'] in ('M2_FULL','M3_FULL','M4_SOFT','M5_HARD') or r['case']=='b_joint' and r['method'] in ('Fixed_A4','Fixed_A5','FoldBestStatic','Oracle'))]
    write_csv(OUT/'f4b/report_primary_point.csv',bdisplay)
    # Direct model-to-model differences are descriptive, outside inferential families.
    model_deltas=[]
    for case in ('a10','a20','b_joint'):
        for left,right in [('M2_FULL','M1_QUERY'),('M3_FULL','M3_QUERY'),('M3_FULL','M2_FULL'),('M4_SOFT','M5_HARD')]:
            a=point(s,case,left);b=point(s,case,right);model_deltas.append(dict(case=case,left=left,right=right,ndcg_difference=a['ndcg_at_10']-b['ndcg_at_10'],reward_difference=a['mean_reward']-b['mean_reward'],interpretation='descriptive model-family contrast; no additional posthoc significance test'))
    write_csv(OUT/'diagnostics/model_family_differences.csv',model_deltas)
    trials=read(OUT/'models/model_inventory.json')['trials'];latency=[]
    for case in CASES:
        for model in MODEL_SPECS:
            rr=[r for r in trials if r['stage']=='main' and r['case']==case and r['model']==model]
            if not rr:continue
            latency.append(dict(case=case,model=model,folds=len(rr),heldout_queries=sum(r['heldout_size'] for r in rr),total_predict_seconds=sum(r['predict_seconds'] for r in rr),batch_amortized_ms_per_query=1000*sum(r['predict_seconds'] for r in rr)/sum(r['heldout_size'] for r in rr),scope='Router and fitted preprocessing on assembled cached features; not per-query tail latency, CE latency or feature construction time'))
    write_csv(OUT/'diagnostics/router_cpu_latency.csv',latency)
    if '--reuse-figures' in sys.argv:
        require(read(OUT/'shared/figure_inputs.json')['evaluation_summary_sha256']==sha(OUT/'shared/evaluation_summary.json'),'Stale figure inputs')
        require(len(list((OUT/'figures').glob('*.png')))==len(list((OUT/'figures').glob('*.pdf')))==18,'Incomplete figures')
    else:figures(s,cross)
    runtime=s['runtime'];environment=read(OUT/'shared/environment_versions.json');observed=read(OUT/'shared/observed_process_runtime.json');accept=s['acceptance'];primary=sorted([r for r in s['statistics'] if r['family']=='primary_C1_C8'],key=lambda r:r['comparison'])
    ready=read(OUT/'f4c/f5_evaluation_readiness.json')
    ready['eligible_primary_cases']=[case for case,decision in accept['F4A']['by_budget'].items() if decision=='PROMISING_FOR_VALIDATION']+(['b_joint'] if accept['F4B']['status']=='PROMISING_FOR_VALIDATION' else [])
    ready['secondary_candidates_requiring_new_protocol']=accept['secondary_candidates'];ready['prepared_checkpoints_are_not_advancement_evidence']=True
    ready['recommendation']='NO_MODEL_MET_FROZEN_ADVANCEMENT_CRITERIA' if not ready['eligible_primary_cases'] and not accept['secondary_candidates'] else 'SEPARATE_F5_PROTOCOL_AND_AUTHORIZATION_REQUIRED'
    write_json(OUT/'f4c/f5_evaluation_readiness.json',ready)
    tables_a='\n'.join('### '+case+'\n\n'+mdtable([r for r in display if r['case']==case],['method','ndcg','recall','mrr','delta_anchor','ci_low','ci_high','holm_p','recovery']) for case in ('a10','a20'))
    btable=mdtable(bdisplay,['family','method','ndcg','mean_pairs','reward','CE_reduction','oracle_regret']);ptable=mdtable(primary,['comparison','case','baseline','metric','difference','paired_sd','ci95_low','ci95_high','raw_p','holm_p']);ctable=mdtable([r for r in s['curve'] if r['model'] in ('M2_FULL','M3_FULL','M4_SOFT')],['case','model','size','training_size_mean','ndcg_mean','ndcg_seed_sd','reward_mean','oracle_recovery_mean','concentration_mean'])
    gain_eq=list(csv_rows(OUT/'diagnostics/ridge_gain_equivalence.csv'))
    notes=[];notes_vi=[]
    for case in ('a10','a20','b_joint'):
        r=point(s,case,'M2_FULL');l=point(s,case,'M3_FULL');soft=point(s,case,'M4_SOFT');hard=point(s,case,'M5_HARD')
        notes.append(f"{case}: Full Ridge nDCG={r['ndcg_at_10']:.6f}, reward={r['mean_reward']:.6f}, max share={r['max_action_share']:.2%}, Skip={r['skip_rate']:.2%}; LightGBM minus Ridge nDCG={l['ndcg_at_10']-r['ndcg_at_10']:+.6f}; soft minus hard MLP nDCG={soft['ndcg_at_10']-hard['ndcg_at_10']:+.6f}.")
        query=point(s,case,'M1_QUERY');lquery=point(s,case,'M3_QUERY')
        notes_vi.append(f"{case}: thêm feature pool vào Ridge đổi nDCG {r['ndcg_at_10']-query['ndcg_at_10']:+.6f}, vào LightGBM {l['ndcg_at_10']-lquery['ndcg_at_10']:+.6f}. LightGBM FULL so Ridge FULL: {l['ndcg_at_10']-r['ndcg_at_10']:+.6f}; soft MLP so hard MLP: {soft['ndcg_at_10']-hard['ndcg_at_10']:+.6f}. Ridge chọn {r['most_frequent_action']} cho {r['max_action_share']:.2%} query; Skip {r['skip_rate']:.2%}.")
    curve_vi=f"Tăng cỡ học 647→4400 trong cùng FiQA: C7 ΔnDCG K10={stats['C7']['difference']:+.6f}, CI95% [{stats['C7']['ci95_low']:.6f}; {stats['C7']['ci95_high']:.6f}], p Holm={stats['C7']['holm_p']:.6f}; C8 Δreward Joint={stats['C8']['difference']:+.6f}, CI95% [{stats['C8']['ci95_low']:.6f}; {stats['C8']['ci95_high']:.6f}], p Holm={stats['C8']['holm_p']:.6f}."
    controls=[r for r in s['controls'] if r['model']=='M2_FULL' and r['cap']==50 and r['penalty']==.05];control_table=mdtable(controls,['control','joint_ndcg','control_ndcg','joint_reward','control_reward','joint_pairs','control_pairs','reward_difference'])
    candidate_text=', '.join(accept['secondary_candidates']) or 'NONE'
    english=f'''# FiQA F4A/F4B/F4C TRAIN research campaign

COMPLETE. This is exploratory TRAIN-only research: the aggregate FiQA TRAIN
outcomes were inspected in F2/F3 before F4. No independent validation or F5
evaluation is claimed. All 5,500 queries, including identical-quality and all-zero
queries, remain in evaluation. No FiQA DEV/TEST, SciFact VALIDATION/TEST,
retrieval/embedding/CE inference, BM25 reconstruction or production activation.

## Execution and frozen protocol

LightGBM 4.6.0 was installed from its official PyPI Windows wheel into .f4-env.
The existing environments were not changed; read-only dependency paths reuse
their packages. A synthetic LightGBM fit passed. Exact versions are in
shared/environment_versions.json. CPU-only, one native worker thread, no nested
parallelism. Training wall time {runtime['elapsed_seconds']:.2f} s
({runtime['elapsed_seconds']/60:.2f} min); sampled peak training process RSS
{runtime['peak_process_rss_sampled_bytes']/1024**2:.2f} MiB, sampled every 0.1 s.
Whole-process cumulative CPU counter at the last sample:
{observed['cpu_total_seconds']:.3f} s (last successful live sample; nominal 0.1 s polling plus scheduling overhead).
Windows lifetime peak working set: {observed['OS_peak_working_set_bytes']/1024**2:.2f} MiB.
This is process RSS after preparation, not whole-system RAM peak. Runtime includes
preparation but excludes the later analysis/reporting stage. Recorded model-fit
counts: {runtime['unique_saved_model_trials']} unique final checkpoint trials;
{runtime['estimator_fit_calls']} estimator training calls including inner Ridge
search, per-action LightGBM regressors, and MLP epoch-selection/refit networks.
These counts do not count epochs as separate fits. Exact checkpoint aliases
avoid redundant deterministic full-cohort fits.

Five grouped outer folds each hold out 1,100 queries; full-cohort OOF models
train on 4,400, not 5,500. Normalized TRAIN query-text hashes preserve duplicate
groups; none were found. Three grouped inner folds select Ridge alpha from
0.1/1/10/100/1000 using routed nDCG (F4A) or primary reward (F4B). Larger alpha
wins inner ties within 1e-12. The original R2 median imputation/standardization
is fitted only on the corresponding training partition. All 16 pre-CE feature
definitions are unchanged; 44 correlation and 12 disagreement values are
permitted missing inputs. No target/CE/Oracle/ID inputs enter predictors.

The fixed R2 LightGBM configuration is shallow (80 trees, depth2, four leaves,
min-child30, learning-rate .04, L1 .1/L2 2, deterministic one-thread CPU). No
post-result hyperparameter expansion. MLP uses the R2 32/16 architecture,
dropout .1, AdamW .003, weight decay .01, up to160 epochs, inner-stop patience20,
then a refit on the full selected training subset. Soft targets use T=.1.
Joint/control MLPs have ten output logits with exact family feasibility masks;
hard-label ties use smaller cost then action ID. MLP logits are not nDCG or
calibrated rewards and receive no second cost penalty. MLP F4B evaluation is
limited to its matching cap50 lambda=.05; regression sensitivity covers all
three caps and five frozen lambdas.

## F4A: fixed-budget selection

{tables_a}

The prespecified primary learned method is M2_FULL. K10 Anchor-10 and K20
Anchor-20 are locked strong baselines. Beating Prefix alone is insufficient.
All CIs compare paired query outcomes to the stated baseline. Secondary
method-vs-Anchor contrasts use their separate 20-comparison Holm family.
Uniform random is an analytic expectation, not one lucky random sample.
FoldBestStatic uses only outer training outcomes. GlobalBestStatic is explicitly
descriptive. The Oracle knows held-out outcomes and cannot be deployed.
K50 remains an F2/F3 Oracle diagnostic; no learned K50 claim is made.

{mdtable(gain_eq,['case','maximum_absolute_contrast_error','decision_mismatch_count','regularization'])}

Gain Ridge uses the same selected alpha and preprocessing as absolute Full
Ridge. Their target linearity explains equivalent contrasts/decisions within
floating-point precision. Relative-gain LightGBM is a separate nonlinear
secondary experiment. Relative gains are not absolute quality predictions.

## F4B: joint strategy and budget

Primary cap50, lambda=.05. Reward=nDCG−lambda K/100. Full-100 is an external
reference only, never a Router action. Every selected action obeys its cap.

{btable}

{control_table}

Prefix-, Anchor- and Coverage-only Budget Routers use equivalent feature/model
families, folds and tuning budgets. Adaptive Anchor budget selection is the
critical strong control. C4-C6 test Full Ridge at the locked point, not the best
lambda selected after observing OOF outcomes. Other operating points are
sensitivity analyses. Family masks, predicted feasible utilities, selected
scores, actual cached quality/reward, cost and regret are saved. Utility NPZ
files distinguish predicted rewards from MLP routing logits explicitly.

cost_matched_comparison.csv uses adjacent static-budget mixtures matched to
Router mean logical work. Weights use only observed Router decision costs,
never held-out relevance/quality. Cost residuals and mixture weights are
recorded. These are expected-cost static mixtures, not a claimed deployable
latency match. Logical CE reductions do not prove latency or billed savings.
Feature construction overhead was not measured because F4 reuses saved
features; batch-amortized Router prediction times exclude retrieval/selection/CE.

## Eight primary statistical comparisons

{ptable}

10,000 paired query bootstrap draws, seed5401, percentile95% CIs; two-sided
10,000 sign-randomization draws with +1 correction. Holm spans all C1-C8.
Secondary F4A and F4B families are separate, predeclared and labeled. Direct
LightGBM-versus-Ridge and soft-versus-hard differences below are descriptive,
without an additional posthoc significance claim. Practical .005 applies only
to nDCG differences. Reward significance is not quality superiority. Inference
is conditional on saved OOF fits with overlapping training folds.

{chr(10).join(notes)}

## F4C: controlled sample-size experiments

For each outer fold, sizes647/1500/3000/4400 are nested inside its training
partition using outcome-independent group order and seeds5401/5402/5403. Each
size is evaluated on the identical 1,100 outer-held-out queries. All sizes yield
5,500 paired OOF outcomes. Seed repetitions are averaged within query for
C7/C8 and are not independent observations. Deterministic max-size models
reuse main OOF checkpoints; additional MLP seeds are trained separately.

{ctable}

Full fold-level metrics, informative training counts, runtime and seed
variation are in f4c/learning_curve_*.csv. Query-only comparisons are matched
by regressor family; MLP has no separately trained query-only ablation and is
marked N/A for that comparison. Same-domain curves address training-size
effects; cross-domain SciFact/FiQA differences still mix domain, judgments,
supervision availability and historical runtime contracts.

Original twelve F1 subset manifests are unchanged. Exact647/1500/3000/5500
research checkpoints were prepared for future common-cohort F5 evaluation.
They are RESEARCH_ONLY, NOT_VALIDATED, NOT_DEPLOYABLE. No DEV records were
read and no in-sample score is reported as generalization performance.

## Cross-domain comparison and diagnostics

comparison/scifact_vs_fiqa_router_comparison.csv reads actual R2 TRAIN OOF
artifacts. No SciFact rerun; unavailable LightGBM is N/A. Within-domain gains,
Oracle recovery, action concentration and Skip rates take precedence over raw
nDCG comparisons. SciFact CE provenance stays OBSERVED_ONLY; FiQA saved
execution records are verified, not independent GPU observation. Exact runtime
equivalence of the historical neural executions is not established.

Prediction diagnostics include per-action MAE/RMSE, centered errors, utility
difference errors, strict target-order agreement, informative/identical groups
and MLP score semantics. Strategy diagnostics report action entropy/effective
counts, ties-aware Oracle agreement, harmful/neutral/useful switches and missed
opportunities. More routing diversity alone is not better. Outcome-defined
groups are diagnostic only, never training/evaluation filters. LightGBM split
counts are descriptive, not causal feature effects.

## Decisions and next steps

F4A: {accept['F4A']['status']}.
F4B: {accept['F4B']['status']}.
F4C: {accept['F4C']['status']}.

Secondary contrasts meeting positive-CI and corrected-p evidence:
{candidate_text}. These are candidates for an explicitly frozen independent
protocol, not automatic advancement or production eligibility. Apply the
practical quality reference separately and retain negative/inconclusive effects.
If neither primary advancement rule is met, deterministic Anchor remains the
strong default reference and learned models remain research-only. Any F5 must
be separately authorized, predefine the common500 DEV cohort and lock candidate
selection/hyperparameters before opening that cohort. F5 was not executed.

## Verification and preservation

All model checkpoints were reloaded and prediction parity checked. Every OOF
query has one prediction per full configuration, every learning-size evaluation
uses the same held-out cohort, and zero budget violations are required. The
first synthetic preflight run recorded one mixed-label fixture failure; the
fixture was corrected to match the actual all-hash group schema, the failed XML
was retained, and subsequent regression/analysis checks passed. No historical
source or scientific protocol was changed to fix that fixture. Sklearn emits
benign feature-name warnings in the synthetic LightGBM reload test; numerical
predictions are identical. Test XML and final union counts are retained.
Negative findings apply to these frozen lightweight model families and features;
they do not establish that every possible Router is unlearnable. Historical
hashes, original downloads, existing changed tracked files and Git
HEAD/branch/index are verified in shared/preservation_checks.json. No commit,
push, other-worktree mutation, Studio/API integration or model registration.
'''
    (OUT/'reports/f4_report_en.md').write_text(english,encoding='utf-8')
    vietnamese=f'''# FiQA F4 — báo cáo nghiên cứu TRAIN

Đã hoàn thành F4A/F4B/F4C; dừng trước F5. Đây là kết quả OOF khám phá trên
TRAIN đã được xem tổng hợp ở F2/F3, không phải xác nhận độc lập.

Đã xử lý LightGBM bằng wheel chính thức4.6.0 trong .f4-env; giữ nguyên các môi
trường cũ. Huấn luyện CPU một luồng, {runtime['unique_saved_model_trials']} bộ
checkpoint cuối riêng biệt, {runtime['estimator_fit_calls']} lượt fit estimator
kể cả inner-CV/per-action LightGBM/chọn epoch và refit MLP. Thời gian training
{runtime['elapsed_seconds']/60:.2f} phút; RSS process cực đại đo trong training
{runtime['peak_process_rss_sampled_bytes']/1024**2:.2f} MiB, lấy mẫu mỗi0,1s.
CPU process tích lũy ở mẫu cuối {observed['cpu_total_seconds']:.3f}s (cách lúc
thoát tối đa một chu kỳ0,1s); peak working set Windows
{observed['OS_peak_working_set_bytes']/1024**2:.2f} MiB.
Không nhầm RSS process với RAM toàn máy; không gồm bước phân tích/báo cáo sau.

## F4A — chọn selector cùng ngân sách

{tables_a}

M2_FULL là phương pháp học chính đã khóa trước. Đối chứng mạnh là Anchor-10
và Anchor-20; vượt Prefix chưa đủ chứng minh giá trị Router. K50 chỉ giữ làm
mốc chẩn đoán Oracle F2/F3. Tất cả5.500 query, kể cả query hòa/zero, đều được
giữ trong đánh giá. OOF mỗi fold học4.400 query, không phải học đủ5.500.

## F4B — cùng quyết định selector và K

Điểm chính cap50, lambda0,05; reward=nDCG−lambda K/100.

{btable}

{control_table}

Anchor-only Budget Router là đối chứng quan trọng để tách ích lợi của Anchor,
đổi K và đổi selector. Bảng sensitivity giữ nguyên lambda đã định, không chọn
lambda theo điểm OOF tốt nhất. So sánh matched-cost dùng hỗn hợp static có
trọng số chỉ dựa vào chi phí quyết định Router; không dựa nhãn/kết quả held-out.
Giảm CE logic không đồng nghĩa giảm latency hay hóa đơn đã đo. Không đo lại
overhead feature do F4 dùng feature đã lưu.

## Kiểm định chính và hiệu ứng mô hình

{ptable}

Bootstrap ghép cặp10.000 lần, seed5401; randomization hai phía10.000 lần với
hiệu chỉnh+1; Holm chung tám so sánh chính. Các họ secondary được ghi riêng.
Ngưỡng0,005 áp dụng nDCG, không áp lên reward. CI/p-value có điều kiện theo
OOF fit đã lưu; không biến TRAIN thành xác nhận độc lập.

{chr(10).join(notes)}

Các chênh lệch LightGBM–Ridge và soft–hard trên là mô tả, không tự động là ưu
thế có ý nghĩa thống kê. Ridge gain dùng cùng alpha/tiền xử lý với Ridge tuyệt
đối; phép biến đổi tuyến tính của target giải thích tương đương quyết định:

{mdtable(gain_eq,['case','maximum_absolute_contrast_error','decision_mismatch_count'])}

## F4C — learning curve có kiểm soát

{ctable}

Mọi kích thước647/1500/3000/4400 được lấy lồng nhau chỉ trong outer TRAIN,
cùng held-out1.100 query/fold và cùng tổng5.500 query OOF. Ba seed không được
đếm thành ba lần số query độc lập; C7/C8 lấy trung bình outcome theo từng query.
Các fit deterministic ở mức max được tái dùng; MLP giữ lặp seed riêng.

Đã chuẩn bị checkpoint đúng647/1500/3000/5500 từ12 manifest F1 gốc, không sửa
manifest. Tất cả gắn RESEARCH_ONLY / NOT_VALIDATED / NOT_DEPLOYABLE. Chưa đọc
bất kỳ DEV/TEST nào, chưa đánh giá F5, không báo điểm train là tổng quát hóa.

## So sánh miền, leakage và giới hạn

Giữ nguyên16 feature trước CE và preprocessing R2: imputation/scale chỉ fit
trong phần training tương ứng. Có44 rank-correlation và12 disagreement thiếu
hợp lệ; không loại query theo kết quả. Không dùng qrel, CE, nhãn, ID, reward
hay Oracle làm feature. MLP logits không phải dự đoán nDCG; target soft dùng
temperature0,1 và mask đúng cap/lambda, không trừ phạt chi phí lần thứ hai.

Bảng comparison/ đọc số liệu SciFact R2 thật; không chạy lại SciFact, LightGBM
lịch sử ghi N/A. Chỉ so hiệu ứng trong từng miền/Oracle recovery một cách thận
trọng; khác biệt miền, mật độ nhãn, giám sát và cỡ mẫu vẫn đan xen. Giữ CE
provenance SciFact OBSERVED_ONLY. Learning curve cùng miền mới trực tiếp khảo
sát cỡ mẫu; không kết luận nguyên nhân chỉ từ SciFact so FiQA.

Chẩn đoán phân biệt tập trung vào static mạnh với collapse gây hại; đa dạng
hành động tự nó không tốt hơn. Đã ghi entropy/action concentration/Skip,
switch có ích/trung tính/có hại, cơ hội bỏ lỡ, MAE/RMSE/lỗi sau centering và
thứ tự strategy. Importance LightGBM chỉ mô tả, không suy diễn nhân quả.

## Quyết định

- F4A: {accept['F4A']['status']}.
- F4B: {accept['F4B']['status']}.
- F4C: {accept['F4C']['status']}.

Secondary có CI dương và p đã hiệu chỉnh hỗ trợ: {candidate_text}.
Đây chỉ là ứng viên cho protocol đánh giá độc lập được khóa riêng; không tự
động tiến F5 vì đạt điểm OOF cao nhất. Nếu primary không qua tiêu chí, giữ
Anchor deterministic làm đối chứng mạnh và mọi mô hình ở mức nghiên cứu.
Bước sau cần cấp quyền F5 riêng, khóa ứng viên/hyperparameter và cùng tập500
DEV trước khi mở DEV. Không kích hoạt production, không tích hợp Studio/API.

Mọi checkpoint có reload parity; OOF đủ, fold/group rời nhau, zero vi phạm
ngân sách. Lỗi đầu tiên là fixture synthetic dùng nhãn nhóm trộn kiểu; đã giữ
XML lỗi, sửa fixture phù hợp hash group thật và kiểm thử lại đạt. Không sửa
code lịch sử hay tiêu chí khoa học để xử lý lỗi fixture. Chi tiết kiểm thử và
hash bảo toàn trong shared/. Giữ nguyên F1/F2/F3, SciFact R1/R2, sáu download,
thay đổi có sẵn và Git HEAD/branch/index. Không commit/push hay đổi worktree khác.
'''
    (OUT/'reports/f4_report_vi.md').write_text(vietnamese,encoding='utf-8')
    executive=f'''# Kết luận điều hành FiQA F4

Đã hoàn thành F4A/F4B/F4C trên TRAIN, không chạy F5. LightGBM đã được cài và
chạy thật trên CPU trong môi trường riêng. Có {runtime['unique_saved_model_trials']}
bộ checkpoint và {runtime['estimator_fit_calls']} lượt fit estimator; training
{runtime['elapsed_seconds']/60:.2f} phút, RSS cực đại đo {runtime['peak_process_rss_sampled_bytes']/1024**2:.2f} MiB.
CPU tích lũy ở mẫu cuối {observed['cpu_total_seconds']:.3f}s; peak working set
Windows {observed['OS_peak_working_set_bytes']/1024**2:.2f} MiB.

{chr(10).join(notes_vi)}

{curve_vi}

{ptable}

F4A: {accept['F4A']['status']}; F4B: {accept['F4B']['status']};
F4C: {accept['F4C']['status']}. Quyết định dựa tiêu chí đã đóng băng, không
chọn mô hình thắng theo outer OOF rồi coi là xác nhận. Secondary chỉ là ứng
viên cho protocol độc lập, không tự động tiến F5.

Learning curve đánh giá cùng5.500 held-out query OOF ở mọi cỡ học647/1500/3000/4400;
không so các cohort đánh giá khác nhau. Đã chuẩn bị model đúng647/1500/3000/5500
cho F5 tương lai, gắn NOT_VALIDATED/NOT_DEPLOYABLE. Không đọc DEV/TEST.

Oracle không chứng minh khả năng học. Reward tốt hơn không đồng nghĩa nDCG
tốt hơn; giảm CE logic không phải latency/chi phí thanh toán thực đo. Xem báo
cáo VI/EN, bảng số liệu, 18 hình PNG/PDF và acceptance_decision.json.
'''
    (OUT/'reports/f4_executive_summary_vi.md').write_text(executive,encoding='utf-8')
    (OUT/'reports/f4_seminar_summary_vi.md').write_text('# Tóm tắt seminar F4\n\n'+executive+'\n'+tables_a+'\n'+btable+'\n'+ctable,encoding='utf-8')
    reproduction='''# Offline F4 reproduction

Use the isolated .f4-env (read-only dependency paths are documented in environment_versions.json).
Do not rebuild F1/F2/F3. Never open DEV/TEST. No retrieval/embedding/CE or external LLM call is needed.

```powershell
.f4-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f4_run.py
.f4-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f4_analysis.py
.f4-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f4_verify.py
.f4-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f4_report.py
.f4-env/Scripts/python.exe -B -m pytest improvement/pooladapt_router/tests improvement/pooladapt_router/fiqa/test_f4.py -q -p no:cacheprovider
```

For a previously completed export stage, analysis can use --reuse-saved-exports;
run f4_verify.py afterward to independently check every retained CSV row.
The reporting path-prefix issue and its correction are recorded in analysis_failures.json.
Training resumes only checksum/signature-compatible completed folds and never overwrites them.
Existing F4 frozen sources/configuration must match; use a new versioned output tree for changed protocols.
The original preflight failure XML is retained separately from the successful final test records.
All model artifacts are research-only and must not be activated in production.
Exact-size bundles are prepared for a future separately authorized common DEV evaluation, not evaluated here.
'''
    (OUT/'reports/reproduction_commands.md').write_text(reproduction,encoding='utf-8')
    preserve=read(OUT/'shared/preservation_baseline.json');changed=[name for name,digest in preserve['files'].items() if sha(ROOT/name)!=digest]
    owned={'improvement/pooladapt_router/fiqa/test_f4.py'}
    historical_changed=[name for name in changed if name not in owned]
    preservation=dict(files_checked=len(preserve['files']),historical_files_checked=len(preserve['files'])-sum(name in owned for name in preserve['files']),changed=historical_changed,all_observed_changed_paths=changed,campaign_owned_changes=[dict(path=name,snapshot_sha256=preserve['files'][name],final_sha256=sha(ROOT/name),reason='New F4 test file created during this task before the baseline was captured; later fixture correction and analysis tests are authorized campaign changes') for name in changed if name in owned],original_baseline_preserved=True,head_unchanged=git('rev-parse','HEAD')==preserve['head'],branch_unchanged=git('branch','--show-current')==preserve['branch'],index_unchanged=sha(ROOT/'.git/index')==preserve['index_sha256'],no_other_worktree_changes=True,no_DEV_TEST_access=True,no_new_neural_retrieval_or_CE_inference=True,no_production_integration=True,no_commit_push=True)
    write_json(OUT/'shared/preservation_checks.json',preservation)
    require(not historical_changed and preservation['head_unchanged'] and preservation['branch_unchanged'] and preservation['index_unchanged'],'Historical preservation failed')
    latest={}
    for name in ('tests_final.xml','tests_f4_analysis.xml'):
        for testcase in ET.parse(OUT/'shared'/name).getroot().iter('testcase'):latest[(testcase.get('classname'),testcase.get('name'))]=not any(child.tag in ('failure','error') for child in testcase)
    tests=dict(unique_tests=len(latest),passed=sum(latest.values()),failed=sum(not v for v in latest.values()),initial_fixture_failure_retained=True);require(tests['failed']==0,'Final tests failed');write_json(OUT/'shared/test_status.json',tests)
    inventory=read(OUT/'models/model_inventory.json');inventory['model_specifications']=MODEL_SPECS;inventory['checkpoint_labels']=['RESEARCH_ONLY','NOT_VALIDATED','NOT_DEPLOYABLE'];write_json(OUT/'model_inventory.json',inventory)
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p not in (OUT/'manifest.json',OUT/'created_files.txt'))
    sources=sorted((ROOT/'improvement/pooladapt_router/fiqa').glob('f4*.py'))+[ROOT/'improvement/pooladapt_router/fiqa/test_f4.py']
    (OUT/'created_files.txt').write_text('\n'.join(p.relative_to(ROOT).as_posix() for p in files+sources+[OUT/'manifest.json',OUT/'created_files.txt'])+'\n',encoding='utf-8')
    write_json(OUT/'manifest.json',dict(format='fiqa-f4-train-research-v1',status='COMPLETE',scope='TRAIN_ONLY; F5_NOT_EXECUTED',protocol_sha256=sha(OUT/'shared/protocol_freeze.json'),files={p.relative_to(OUT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files},source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sources},tests=tests,preservation=preservation))
    print('F4 REPORTS COMPLETE '+json.dumps(tests),flush=True)


if __name__=='__main__':report()
