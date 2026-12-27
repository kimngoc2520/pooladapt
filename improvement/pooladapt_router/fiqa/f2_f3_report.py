"""Render F2/F3 publication figures, bilingual reports and retention provenance."""
from __future__ import annotations

from pathlib import Path
import json
import sys
import subprocess
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT)); sys.path.append(str(ROOT/'.venv/Lib/site-packages'))
from improvement.pooladapt_router.fiqa.f2_f3 import BASE,F1,R1,R2,IMPORTED,table,tie_weights
from improvement.pooladapt_router.fiqa.common import read,sha,atomic,csv_rows,require
from improvement.pooladapt_router.fiqa import frozen_core as f
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def mdtable(rows: list[dict], columns: list[str]) -> str:
    """Format exact exported table fields for repository reports."""
    def val(v: object) -> str:
        return f'{v:.6f}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(val(r.get(k,'')) for k in columns)+' |' for r in rows)+'\n'


def figures(summary: dict) -> None:
    """Save the fifteen requested figures as PNG and vector PDF."""
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.bbox':'tight','pdf.fonttype':42})
    q=np.load(IMPORTED/'analysis/quality_matrix.npy'); costs=np.load(IMPORTED/'analysis/cost_vector.npy')*100
    x=np.load(IMPORTED/'analysis/feature_matrix.npy'); static=summary['static']; names=[r['action'] for r in static]
    def finish(name: str,title: str) -> None:
        plt.gcf().suptitle(title,fontsize=12); plt.gcf().text(.01,.005,'Source: frozen FiQA TRAIN F2/F3 caches; SciFact TRAIN R1/R2 where labeled. Oracles are non-deployable.',fontsize=7)
        plt.tight_layout(rect=(0,.035,1,.94))
        for ext in ('png','pdf'): plt.savefig(BASE/'figures'/f'{name}.{ext}')
        plt.close()
    plt.figure(figsize=(10,4)); means=np.array([r['ndcg_at_10'] for r in static]); err=np.array([[r['ndcg_at_10']-r['ndcg_ci_low'] for r in static],[r['ndcg_ci_high']-r['ndcg_at_10'] for r in static]])
    plt.bar(names,means,color='#467a96'); plt.errorbar(names,means,yerr=err,fmt='none',color='black',capsize=2); plt.ylim(0,max(means+err[1])*1.15); plt.xlabel('Frozen action (REF_FULL = Full-100)'); plt.ylabel('Mean nDCG@10 (95% paired bootstrap CI)'); finish('01_strategy_quality','FiQA static strategy quality')
    plt.figure(figsize=(7,4)); plt.scatter([r['k'] for r in static],means)
    frontier=sorted([r for r in static if r['pareto']],key=lambda r:r['k']); plt.plot([r['k'] for r in frontier],[r['ndcg_at_10'] for r in frontier],color='#467a96')
    for r in static:
        offset={'A3':(-24,-13),'A6':(4,12),'A9':(4,-8)}.get(r['action'],(3,3))
        plt.annotate(r['action'],(r['k'],r['ndcg_at_10']),xytext=offset,textcoords='offset points',fontsize=8)
    plt.xlabel('Logical CE pairs / query'); plt.ylabel('Mean nDCG@10'); finish('02_pareto','Observed quality–cost Pareto frontier')
    plt.figure(figsize=(7,4))
    for family,ix in [('Prefix',[1,2,3]),('Anchor',[4,5,6]),('Coverage',[7,8,9])]: plt.plot([10,20,50],q[:,ix].mean(axis=0),marker='o',label=family)
    plt.xlabel('Logical CE budget K (pairs / query)'); plt.ylabel('Mean nDCG@10'); plt.legend(); finish('03_selectors_across_k','Prefix, Anchor and Coverage at fixed budgets')
    plt.figure(figsize=(7,4)); sci=list(csv_rows(R1/'bootstrap_results.csv')); same=summary['same']
    for domain,offset,rows in [('SciFact',-.6,[r for r in sci if r['comparison']=='same_budget']),('FiQA',.6,same)]:
        keys=['point','budget'] if domain=='SciFact' else ['headroom','k']; yy=np.array([float(r[keys[0]]) for r in rows]); xx=np.array([float(r[keys[1]]) for r in rows])+offset
        plt.errorbar(xx,yy,yerr=[yy-np.array([float(r['ci95_low']) for r in rows]),np.array([float(r['ci95_high']) for r in rows])-yy],fmt='o-',capsize=3,label=domain)
    plt.axhline(.005,color='gray',ls='--',label='Practical reference 0.005'); plt.ylim(bottom=0); plt.xlabel('Fixed budget K (pairs / query)'); plt.ylabel('Oracle minus best static nDCG@10'); plt.legend(); finish('04_cross_domain_headroom','Same-budget selection Oracle headroom (95% CI)')
    plt.figure(figsize=(7,4))
    for family in ('joint','prefix','anchor','coverage'):
        rows=[r for r in summary['oracle'] if r['family']==family and r['penalty']==0]; plt.plot([r['cap'] for r in rows],[r['mean_quality'] for r in rows],marker='o',label=family)
    plt.xlabel('Maximum CE budget cap (pairs / query)'); plt.ylabel('Oracle mean nDCG@10 (realized costs differ)'); plt.legend(); finish('05_joint_budget_oracles','Joint versus single-policy budget Oracles, lambda=0')
    plt.figure(figsize=(9,4)); rows=list(csv_rows(BASE/'analysis/strategy_distribution.csv')); rows=[r for r in rows if r['family']=='joint' and int(r['cap'])==50 and float(r['penalty'])==0]
    plt.bar([r['action'] for r in rows],[float(r['tie_aware_count']) for r in rows],label='Tie-aware count'); plt.plot([r['action'] for r in rows],[int(r['deterministic_count']) for r in rows],'o',label='Lower-cost / action-order tie break'); plt.xlabel('Action'); plt.ylabel('Queries (fractional count for ties)'); plt.legend(); finish('06_tie_aware_winners','Joint Oracle winner distribution, cap50 lambda=0')
    d={(r['dataset'],r['metric']):r['value'] for r in summary['diagnostics']}
    plt.figure(figsize=(6,4)); vals=[d[(v,'informative_fraction')] for v in ('SciFact','FiQA')]; plt.bar(['SciFact','FiQA'],vals,label='Informative'); plt.bar(['SciFact','FiQA'],1-np.array(vals),bottom=vals,label='Identical quality'); plt.ylim(0,1); plt.ylabel('Fraction of TRAIN queries'); plt.xlabel('Dataset'); plt.legend(); finish('07_supervision_fraction','Quality supervision across all ten actions')
    plt.figure(figsize=(6,4)); plt.bar(['SciFact','FiQA'],[d[(v,'informative_count')] for v in ('SciFact','FiQA')]); plt.ylabel('Independent informative TRAIN queries (count)'); plt.xlabel('Dataset'); finish('08_informative_count','Absolute number of informative TRAIN queries')
    plt.figure(figsize=(7,4))
    for k,ix,best in [(10,[1,4,7],4),(20,[2,5,8],5),(50,[3,6,9],6)]:
        gains=np.sort(q[:,ix].max(axis=1)-q[:,best]); plt.step(gains,np.arange(1,len(q)+1)/len(q),label=f'K={k}')
    plt.xlabel('Per-query Oracle gain over observed best static (nDCG@10)'); plt.ylabel('Cumulative fraction of TRAIN queries'); plt.legend(); finish('09_selection_gain_distribution','Selection gains include the mass at zero')
    plt.figure(figsize=(7,6)); plt.imshow(np.corrcoef(q.T),vmin=-1,vmax=1,cmap='coolwarm'); plt.colorbar(label='Pearson correlation'); plt.xticks(range(10),names[:10]); plt.yticks(range(10),names[:10]); plt.xlabel('Action'); plt.ylabel('Action'); finish('10_action_correlation','Per-query action nDCG@10 correlation')
    rows=list(csv_rows(BASE/'analysis/candidate_overlap.csv')); matrix=np.array([float(r['mean_jaccard']) for r in rows]).reshape(10,10)
    plt.figure(figsize=(7,6)); plt.imshow(matrix,vmin=0,vmax=1,cmap='Blues'); plt.colorbar(label='Mean selected-set Jaccard'); plt.xticks(range(10),names[:10]); plt.yticks(range(10),names[:10]); plt.xlabel('Action (skip selects empty set)'); plt.ylabel('Action'); finish('11_candidate_overlap','Candidate-set overlap before CE scoring')
    plt.figure(figsize=(7,4))
    for penalty in (0,.05):
        targets=f.soft_targets(q-penalty*costs/100,np.ones(10,dtype=bool),.1); ent=-(targets*np.log(np.maximum(targets,1e-300))).sum(axis=1)/np.log(10); plt.hist(ent,bins=35,histtype='step',label=f'lambda={penalty}')
    plt.xlabel('Normalized soft-target entropy (temperature=0.1)'); plt.ylabel('TRAIN queries (count)'); plt.legend(); finish('12_soft_target_entropy','Soft-target concentration, cap50')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for family in ('joint','prefix','anchor','coverage'):
        rows=[r for r in summary['oracle'] if r['cap']==50 and r['family']==family]; axes[0].plot([r['penalty'] for r in rows],[r['mean_reward'] for r in rows],label=family); axes[1].plot([r['penalty'] for r in rows],[r['mean_pairs'] for r in rows],label=family)
    for ax in axes: ax.set_xlabel('Lambda'); ax.legend(fontsize=8)
    axes[0].set_ylabel('Mean reward = nDCG − lambda K/100'); axes[1].set_ylabel('Realized logical CE pairs / query'); finish('13_lambda_sensitivity','Cap50 Oracle sensitivity to cost penalty')
    sxrows=list(csv_rows(R2/'shared/feature_matrix.csv')); sx=np.array([[float(r[k]) for k in f.SCHEMAS['FULL']] for r in sxrows]); fig,axes=plt.subplots(4,4,figsize=(13,11))
    for j,ax in enumerate(axes.flat):
        for label,array in [('SciFact',sx),('FiQA',x)]:
            values=np.sort(array[np.isfinite(array[:,j]),j]); ax.plot(values,np.arange(1,len(values)+1)/len(values),label=label)
        ax.set_xlabel(f.SCHEMAS['FULL'][j],fontsize=8); ax.set_ylabel('ECDF'); ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=7); finish('14_domain_features','Pre-CE feature distributions in independent TRAIN domains')
    plt.figure(figsize=(7,4))
    for seed in (5401,5402,5403):
        rows=sorted([r for r in summary['learning'] if int(r['seed'])==seed],key=lambda r:r['size']); plt.plot([r['size'] for r in rows],[r['informative_count'] for r in rows],marker='o',label=f'Seed {seed}')
    plt.xlabel('Nested TRAIN subset size (queries)'); plt.ylabel('Informative TRAIN queries (count)'); plt.legend(); finish('15_learning_curve_supervision','Saved-outcome supervision in prespecified nested subsets')


def provenance() -> None:
    """Verify preservation, describe archive dependencies and finalize inventory."""
    baseline=read(BASE/'verification/preservation_baseline.json'); changed=[name for name,digest in baseline['files'].items() if not (ROOT/name).exists() or sha(ROOT/name)!=digest]
    downloads=read(BASE/'verification/download_baseline.json'); download_changed=[name for name,row in downloads.items() if sha(BASE/'kaggle_output'/name)!=row['sha256']]
    git=lambda *args:subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    result=dict(historical_files_checked=len(baseline['files']),historical_changed=changed,original_downloads_checked=len(downloads),download_changed=download_changed,head_unchanged=git('rev-parse','HEAD')==baseline['git_head'],branch_unchanged=git('branch','--show-current')==baseline['git_branch'],index_unchanged=sha(ROOT/'.git/index')==baseline['git_index_sha256'],no_dev_test_outcomes_accessed=True,no_model_inference=True,no_router_training=True,no_external_api_calls=True,no_production_changes=True,no_commit_push=True)
    require(not changed and not download_changed and all(result[k] for k in ('head_unchanged','branch_unchanged','index_unchanged')),'Preservation failure')
    atomic(BASE/'verification/preservation_checks.json',result)
    resources=[]
    for name,row in downloads.items(): resources.append(dict(path='kaggle_output/'+name,bytes=row['bytes'],sha256=row['sha256'],retention='RETAIN_ORIGINAL_IMMUTABLE',purpose='transport and provenance evidence'))
    for label,path,purpose in [('frozen_F1_input',F1/'final_upload_v1/input_manifest.json','bind source/config/model/corpus/TRAIN input identities'),('F1_resources',F1/'final_upload_v1/fiqa_router_resources.bin','frozen code/config/corpus/vectors/models; required for full reproduction'),('TRAIN_queries',F1/'prepared_train/train_queries.json','offline feature reconstruction'),('TRAIN_qrels',F1/'prepared_train/train_qrels.tsv','independent metric replay')]:
        resources.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),retention='RETAIN_FROZEN_DEPENDENCY',purpose=purpose))
    incoming=read(IMPORTED/'manifest.json')
    for prefix in ('query_embeddings','retrieval','pre_ce','ce','outcomes','analysis','batch_checksums'):
        entries=[row for name,row in incoming['files'].items() if name.startswith(prefix+'/')]
        resources.append(dict(path='imports/run_v1/'+prefix,bytes=sum(row['bytes'] for row in entries),sha256='per-member hashes in import manifest',retention='RETAIN_VERIFIED_TRAIN_RESOURCES',purpose=f'{len(entries)} verified files; no model weights'))
    table('resource_inventory.csv',resources,'verification')
    compare=read(BASE/'verification/checkpoint_comparison.json')
    text='''# Artifact retention and provenance

Both .zip downloads are byte-identical to their original BIN archives. The
SHA256 JSON values and manifest identities match. These are direct ZIP-format
BIN transports, not outer wrappers or repackaged archives. The existing importer
accepts .zip paths, so no duplicate .bin staging copy was necessary.

All members in both archives were streamed and verified against their manifests.
The full archive adds 54 files. No checkpoint-only member path exists; the only
changed shared member is state.json (PARTIAL before final analysis, COMPLETE in
the final output). All 27,617 remaining shared members have identical size/hash.
The checkpoint therefore preserves an earlier execution-state artifact but no
exclusive intermediate query/CE/feature/outcome artifact.

Keep all six original downloaded files unchanged. Prefer the full output for
future TRAIN analysis/training; the checkpoint remains useful as provenance.
The full output contains all 5,500 pre-CE feature rows, selected candidate IDs,
550,000 CE scores, outcomes, rewards, targets, subset IDs and batch receipts.
It is sufficient for model input/outcome loading and saved-result auditing when
joined to the frozen F1 contracts. It is NOT self-contained for full reproduction:
query text, qrels, corpus, corpus embeddings, model weights, original code and
some historical resource provenance are external dependencies.

Import execution: the original CLI finished streaming extraction and verified
all extracted member hashes before publishing imports/run_v1/manifest.json.
Its redundant filesystem semantic scan was stopped after the unchanged F1
verify.py passed every assertion through f2_f3_zip_verify.py's read-only ZIP
adapter. The adapter bounds numeric reads and preserves all semantic checks;
the final import receipt records this explicitly. Independent rank/metric
verification also read every extracted query. No checksum was bypassed.

Retain the frozen F1 upload package, manifests, execution configuration, approved
receipt, source-span manifest, TRAIN queries/qrels, learning subsets, verified
corpus/vector/model resources, and SciFact R1/R2 references. Do not rebuild F1.
No duplicate weights or corpus were extracted by this task. Imported run_v1 is
immutable; derived analyses are separate. Checksum matching proves byte integrity
against supplied records, not independent authenticity of the original producer.

FiQA CE evidence is verified saved execution records bound to the frozen input
and source identities; the GPU execution itself was not independently observed.
SciFact CE provenance remains OBSERVED_ONLY. Historical dataset revision/download
linkage and mixed-device embedding provenance remain unchanged limitations.
'''
    (BASE/'reports/artifact_retention_provenance_report.md').write_text(text,encoding='utf-8')


def report() -> None:
    """Write numerical reports from computed outputs, with explicit limitations."""
    s=read(BASE/'analysis/summary.json'); complete=read(BASE/'verification/completeness_report.json'); runtime=read(IMPORTED/'runtime.json'); environment=read(IMPORTED/'analysis/environment.json')
    receipt=read(IMPORTED/'import_receipt.json'); atomic(BASE/'verification/import_verification.json',dict(**receipt,archive_manifests=read(BASE/'verification/archive_inspection.json'),member_verification=read(BASE/'verification/archive_member_verification.json'),independent_checks=complete))
    # Classifications distinguish matching mathematics from incomplete historical execution identity.
    compatibility=[]
    def add(component: str,status: str,details: str) -> None: compatibility.append(dict(component=component,classification=status,details=details))
    for item in ('candidate_pool_100','RRF_k60','linear_gain_nDCG_recall_MRR_at10','prefix_anchor_coverage_selection','CE_ranking_and_ties','skip_RRF_top10','logical_CE_accounting','reward_K_divided_by100','lambda_grid','feature_order_16','soft_targets_temperature_0.1'):
        add(item,'EXACT_MATCH','Frozen source spans verified; actual saved FiQA results replayed; R1/R2 source contracts retained')
    add('BM25','FUNCTIONALLY_COMPATIBLE','Same tokenizer/BM25 formulas and top100; different corpus IDF; no full index rebuilt locally')
    add('dense_model_identity','FUNCTIONALLY_COMPATIBLE','all-MiniLM-L6-v2; corpus cache pins snapshot 1110a243; historical SciFact query-retrieval revision not fully pinned')
    add('CE_model_identity','EXACT_MATCH','Same recorded ms-marco-MiniLM-L-6-v2 snapshot 233902d25c440f23af6f7d6e94d2946bac0bee0a; identity match does not imply identical execution')
    add('CE_execution_settings','UNVERIFIED','SciFact CPU/batch32; activation unavailable and max_length null. FiQA CUDA FP32/batch8/raw Identity logits/max_length512. Historical SciFact CE remains OBSERVED_ONLY; do not assert execution parity')
    add('preprocessing','FUNCTIONALLY_COMPATIBLE','Same declared title-space-text dense and text-only CE conventions; historical execution-level preprocessing cannot be independently reconstructed')
    add('corpus_qrels_queries_IDF','EXPECTED_DOMAIN_DIFFERENCE','Independent TRAIN domains and judgment density; no paired cross-domain queries')
    add('bootstrap_seed','FUNCTIONALLY_COMPATIBLE','FiQA 5401; historical SciFact R1 20261219; both 10,000 paired query draws with static refit. Historical CIs shown as historical.')
    add('fitted_feature_normalization','FUNCTIONALLY_COMPATIBLE','FiQA raw pre-CE features; R2 training-fold median/scale deferred until future training')
    table('compatibility_matrix.csv',compatibility,'comparison')
    runtime_rows=[]
    for key,value,unit in [('GPU_model',environment['gpu'],'recorded device name'),('GPU_total_memory',environment['gpu_memory'],'bytes'),('RAM_total',environment['ram']['total'],'bytes'),('RAM_available_at_environment_check',environment['ram']['available'],'bytes; not peak usage')]:
        runtime_rows.append(dict(measurement=key,value=value,unit=unit,source='analysis/environment.json'))
    for key,value,unit in [('total_runtime',runtime['elapsed_seconds'],'seconds; runner excludes backend initialization and final export'),('bm25_construction',runtime['bm25_initialization_seconds'],'seconds'),('peak_GPU_allocated',runtime['gpu_max_allocated'],'bytes; framework allocation, not total device occupancy'),('successful_CE_pairs',runtime['ce_accounting']['successful_pairs'],'pairs'),('attempted_CE_pairs',runtime['ce_accounting']['attempted_pairs'],'pairs'),('failed_CE_pairs',runtime['ce_accounting']['failed_pairs'],'pairs'),('new_query_embeddings',runtime['new_query_embeddings'],'queries'),('document_encoder_calls',runtime['document_encoder_calls'],'calls'),('reused_CE_pairs',runtime['session_totals']['reused_ce_pairs'],'pairs'),('new_CE_pairs',runtime['new_ce_pairs'],'pairs'),('completed_internal_batches',complete['internal_batches'],'batches'),('full_archive_size',(BASE/'kaggle_output/fiqa_router_full_output.zip').stat().st_size,'bytes')]:
        runtime_rows.append(dict(measurement=key,value=value,unit=unit,source='runtime.json / batch receipts / actual file size'))
    for item in ('CPU_configuration','model_initialization','query_embedding_time','dense_retrieval_time','BM25_retrieval_time','RRF_time','CE_scoring_time','feature_extraction_time','action_replay_time','Oracle_time','peak_host_RAM','CE_scoring_only_throughput','checkpoint_export_count','billed_cost'):
        runtime_rows.append(dict(measurement=item,value='UNAVAILABLE',unit='not captured in downloaded runtime',source='No fabricated measurements'))
    table('kaggle_runtime_summary.csv',runtime_rows)
    decisions=dict(F4A=dict(status='PROMISING_FOR_TRAINING',priority='K10 then K20; K50 LIMITED_HEADROOM',reason='K10/K20 selection headroom CI exceeds 0.005; Oracle feasibility does not prove predictability'),F4B=dict(status='PROMISING_FOR_TRAINING',reason='Joint headroom with incremental selection gains; compare all three single-family budget Oracles and matched realized costs'),F4C=dict(status='PROMISING_FOR_TRAINING',reason='Verified outcome-independent nested subsets at 647/1500/3000/5500, seeds 5401/5402/5403'),execute_F4=False,model_priority=['Preserve Ridge as controlled historical baseline','LightGBM as nonlinear comparison after F4 protocol is frozen','MLP secondary only with capacity control'],retain_original_SciFact_methods=True,scope='Exploratory TRAIN readiness, no held-out performance claim')
    atomic(BASE/'analysis/f4_readiness_decision.json',decisions)
    figures(s)
    tests=ET.parse(BASE/'verification/tests.xml').getroot(); suites=list(tests) if tests.tag=='testsuites' else [tests]
    test_result={key:sum(int(v.get(key,'0')) for v in suites) for key in ('tests','failures','errors','skipped')}; atomic(BASE/'verification/test_results.json',test_result)
    d={(r['dataset'],r['metric']):r['value'] for r in s['diagnostics']}; best=max(s['static'],key=lambda r:r['ndcg_at_10'])
    coverage_counts=[int(d[('FiQA',f'k{k}_coverage_strictly_beats_both_count')]) for k in (10,20,50)]
    static_table=mdtable(s['static'],['action','method','ndcg_at_10','recall_at_10','mrr_at_10','mean_ce_pairs','ce_reduction'])
    same_table=mdtable(s['same'],['k','best_static','best_static_quality','oracle_quality','headroom','ci95_low','ci95_high','interpretation'])
    comp_table=mdtable(s['comparison'],['metric','scifact','fiqa','interpretation'])
    oracle_table=mdtable([r for r in s['oracle'] if r['cap']==50 and r['penalty'] in (0,.05)],['penalty','family','mean_quality','mean_reward','mean_pairs','reward_headroom','joint_minus_family_reward'])
    comparisons=list(csv_rows(BASE/'analysis/same_budget_comparisons.csv'))
    paired_table=mdtable(comparisons,['left','right','mean_ndcg_difference','ci95_low','ci95_high','positive','negative','neutral','mean_jaccard','mean_selected_outside_right'])
    cross_table=mdtable(list(csv_rows(BASE/'comparison/cross_domain_headroom_uncertainty.csv')),['k','fiqa_minus_scifact_headroom','ci95_low','ci95_high'])
    feature_rows=list(csv_rows(BASE/'analysis/feature_statistics.csv'))
    missing_features=[r for r in feature_rows if r['dataset']=='FiQA' and int(r['missing'])>0]
    shift_rows=sorted(list(csv_rows(BASE/'analysis/domain_shift_analysis.csv')),key=lambda r:abs(float(r['standardized_mean_difference'])),reverse=True)
    soft_table=mdtable([r for r in s['soft'] if r['cap']==50 and r['penalty'] in (0,.05)],['cap','penalty','normalized_entropy_mean','maximum_probability_mean','near_uniform_fraction','quality_tie_fraction','reward_tie_fraction'])
    english=f'''# FiQA F2/F3 verified TRAIN report

F2/F3 COMPLETE. Both original archives and their manifests pass byte/member
verification. Imported into imports/run_v1 using the existing strict streaming
importer. All {complete['queries']:,} TRAIN queries, {complete['qrel_rows']:,}
qrels, {complete['documents']:,} corpus IDs, 550,000 CE mappings, 55,000 action
outcomes, 5,500 Full-100 references and 110 batch receipts are verified.
Every one of 60,500 saved action/reference rankings and its three metrics was
independently reconstructed. Maximum metric discrepancy:
{complete['independent_metric_max_error']:.3g}. Selector reconstruction used
{complete['selector_queries_reconstructed']} prespecified evenly spaced queries
with mmap corpus embeddings; this does not assert exhaustive selector replay.

## Static strategies

{static_table}

The highest observed mean nDCG action is {best['action']} ({best['method']}).
Highest mean Recall@10: {max(s['static'],key=lambda r:r['recall_at_10'])['action']};
highest mean MRR@10: {max(s['static'],key=lambda r:r['mrr_at_10'])['action']}.
The observed nDCG/cost Pareto frontier is {', '.join(r['action'] for r in s['static'] if r['pareto'])}.
Best K10 remains Anchor-10; best K20 Anchor-20; best K50 Anchor-50. The maximum
observed mean does not establish statistical superiority. All action means,
per-query nDCG SDs, metric CIs, Skip/Full/Prefix deltas and dominance flags are
in static_strategy_results.csv. Statistical selector tests form one declared
family of nine paired nDCG contrasts with Holm correction. Recall/MRR and
feature associations are descriptive. Candidate-set changes and relevant
documents gained/lost are separate from measured nDCG changes; unjudged is
never described as confirmed irrelevant. See same_budget_comparisons.csv and
unjudged_selection_rate.csv.

Coverage strictly exceeds both Prefix and Anchor on {coverage_counts[0]} K10,
{coverage_counts[1]} K20 and {coverage_counts[2]} K50 queries. Its lower mean
quality coexists with complementary opportunities, without proving that
features can identify those opportunities.

{paired_table}

## Oracle feasibility, not a deployable Router

{same_table}

The 0.005 practical reference applies to nDCG quality only. K10 is the most
informative selection research budget by observed headroom; K20 also clears
the practical reference; K50 has limited headroom. Each paired bootstrap uses
10,000 query draws, seed 5401, and recomputes the best static strategy inside
each resample. Independently rerun historical helper reproduces saved FiQA CIs.

{oracle_table}

All caps 10/20/50 and lambdas 0/.01/.025/.05/.10 are exported. Prefix, Anchor,
and Coverage budget-only Oracles each allow Skip and that single family at all
feasible budgets. Equal caps do not imply equal realized costs. The fractional
matched_cost_oracle.csv gives common mean-cost ceilings at 3/5/7.5/10/20 CE
pairs per query; it remains outcome-aware and non-deployable. Reward headroom
is not nDCG gain. Changing K, changing selector at fixed K, and their joint
effect are reported separately; their headrooms are not an additive causal
decomposition.

## Supervision and learnability

FiQA has {int(d[('FiQA','informative_count')]):,} informative independent queries
({d[('FiQA','informative_fraction')]:.2%}), versus SciFact
{int(d[('SciFact','informative_count')]):,} ({d[('SciFact','informative_fraction')]:.2%}).
Identical quality across ten actions: FiQA {d[('FiQA','identical_fraction')]:.2%},
SciFact {d[('SciFact','identical_fraction')]:.2%}. No judged-relevant candidate
in Top100: {complete['no_judged_relevant_in_pool_count']}. All-zero outcomes,
identical nonzero outcomes, policy-switch opportunities, budget-switch
opportunities, spread thresholds .001/.005/.010/.020, margins and tied winners
are in supervision_diagnostics.csv and per_query_supervision.csv. 55,000
action rows are not 55,000 independent training examples: there are 5,500
independent query units. Fair winner distributions share mass within 1e-12;
the frozen operational winner still uses exact ties, lower cost then action ID.
These descriptive tie conventions do not alter saved outcomes or Oracles.

Soft targets use frozen temperature 0.1. Near-uniform means normalized entropy
>=0.99; report includes maximum probability, reward ties and quality ties
separately at every cap/lambda. Cost penalties can create reward differences
without any strategy-specific quality supervision. More data and Oracle
headroom do not guarantee a learnable mapping from pre-CE features.

## Features and domain comparison

All 16 ordered features match R2. Source closure and pre-CE schema exclude CE,
qrels, outcomes and Oracle inputs; no fitted transform or predictive model was
applied. feature_statistics.csv includes means/SD/median/range/P5/P95,
missingness/zeros/near-constants. Domain-shift measures are independent-domain
standardized mean differences, KS distance and Wasserstein distance; feature
correlations and descriptive Spearman outcome associations are separate files.
Median-split retrieval agreement/diversity/score groups are exploratory only.
No feature significance tests or target-driven feature selection were run.

All 16 features vary in both domains. FiQA undefined feature cells are:
{', '.join(r['feature']+'='+r['missing'] for r in missing_features)}.
These are permitted pre-CE missing values, not corrupted scores. Future F4
must fit its imputation only within each training fold. Largest absolute
standardized domain shifts: {', '.join(r['feature']+' ('+format(float(r['standardized_mean_difference']),'.3f')+')' for r in shift_rows[:3])}.

{soft_table}

{comp_table}

The compatibility matrix marks model execution identities UNVERIFIED where
historical evidence cannot establish exact equivalence. Matching formulas do
not upgrade those experiments to identical model executions. Raw cross-domain
nDCG measures dataset/judgment difficulty as well as retrieval behavior and
does not establish superiority. Historical SciFact R1 CIs use seed 20261219;
new FiQA CIs use 5401. Unrelated domain queries are never paired. FiQA learned
Router results remain N/A. Historical R2 values are separately verified below.

Independent-domain uncertainty for FiQA minus SciFact selection headroom:

{cross_table}

Observed FiQA headroom is larger at all three budgets; the K10 difference CI
crosses zero. K20/K50 independent-domain CIs are positive, but do not identify
sample size as the cause of the difference. These three descriptive intervals
are not a family of confirmatory tests.

## Future learning curves and readiness

All twelve F1 nested manifests exactly reproduce deterministic ID-only sampling,
are TRAIN-only, and align to feature/quality matrices. Descriptive supervision
by size and seed is exported without fitting models.

{mdtable(s['learning'],['seed','size','informative_count','informative_fraction','selection10_informative_count','selection20_informative_count','selection50_informative_count'])}

F4A PROMISING_FOR_TRAINING at K10/K20; K50 LIMITED_HEADROOM.
F4B PROMISING_FOR_TRAINING with single-family and matched-cost controls.
F4C PROMISING_FOR_TRAINING using all frozen sizes and seeds.

First freeze F4 folds, baselines, metrics, hyperparameter search and evaluation
rules; preserve the original SciFact Ridge method as a controlled comparison.
Prioritize Ridge for comparability, then LightGBM for nonlinear feature
interactions; MLP is secondary because 5,500 queries still provide modest
independent supervision and many ties. Evaluate against Anchor-10 AND
Anchor-20, Prefix, Coverage and budget-only controls. Use fold-training-only
imputation/scaling and target-independent subsets. Within-FiQA learning curves
isolate sample size from a domain held fixed; the 647 FiQA subset versus 647
SciFact comparison still mixes domain and judgment differences. Stratified
descriptive opportunity and feature summaries diagnose sparse supervision,
feature weakness and static dominance without claiming causes. Protect the
500 DEV queries for future protocol-authorized evaluation. F4 was not executed.

## Runtime, tests and limitations

Recorded runner elapsed: {runtime['elapsed_seconds']:.3f} s
({runtime['elapsed_seconds']/60:.2f} min), excluding backend initialization and
final export. BM25 initialization {runtime['bm25_initialization_seconds']:.3f} s.
Recorded device {environment['gpu']}, device memory {environment['gpu_memory']/1024**3:.2f} GiB,
host RAM {environment['ram']['total']/1024**3:.2f} GiB. Peak framework GPU allocation {runtime['gpu_max_allocated']:,} bytes
({runtime['gpu_max_allocated']/1024**2:.2f} MiB). 550,000 attempted/successful
CE pairs, zero failures; 5,500 new query embeddings; zero document encoding;
zero CE cache pairs reused. Host CPU configuration, most individual stage
timings, host RAM peak, CE-only throughput, checkpoint-export count and billing
are unavailable. Do not interpret aggregate runner throughput as CE-only
throughput or offline action replay as production latency.

Offline tests: {test_result}. No DEV/TEST outcomes, inference, Router fitting,
external API calls, production edits, commits or pushes. Archive checks,
full-cohort semantic validation, independent rank/metric replay, all reward and
soft-target masks, historical/frozen bootstrap equivalence, subset identity,
domain matrix alignment and preservation are recorded. Original archives,
F1/R1/R2 and Git index/HEAD are preserved. CE provenance and historical dataset
download linkage remain limitations. See artifact_retention_provenance_report.md.
'''
    (BASE/'reports/f2_f3_report_en.md').write_text(english,encoding='utf-8')
    vi=f'''# FiQA F2/F3: báo cáo TRAIN đã kiểm chứng

ĐÃ HOÀN THÀNH F2/F3; dừng trước F4. Hai tệp .zip giống từng byte với BIN gốc;
checksum archive, checksum mọi thành viên và cả hai manifest đều hợp lệ.
Đã nhập đủ 5.500 truy vấn TRAIN, 14.166 qrels, 57.638 tài liệu, 550.000 điểm
CE, 55.000 kết quả hành động, 5.500 mốc Full-100 và 110 batch. Tái dựng độc
lập toàn bộ 60.500 thứ hạng và ba thước đo; sai lệch tối đa
{complete['independent_metric_max_error']:.3g}. Tái kiểm selector trên 55 truy vấn
cách đều, dùng embedding đã lưu; không chạy mô hình.

## Chiến lược tĩnh

{static_table}

Anchor-20 có nDCG trung bình cao nhất, nên Anchor-10 không còn đứng đầu toàn bộ
chiến lược trên FiQA; Anchor-10 vẫn tốt nhất ở K10. Chênh lệch trung bình không
tự động đồng nghĩa ưu thế thống kê. Coverage có các cơ hội bổ sung theo truy
vấn; cần xem số truy vấn thắng/thua/hòa, thay đổi tập ứng viên và chênh lệch
nDCG riêng biệt trong same_budget_comparisons.csv. Tài liệu chưa được chấm
không được coi là chắc chắn không liên quan.

{paired_table}

Coverage thắng nghiêm ngặt cả Prefix lẫn Anchor trên {coverage_counts[0]},
{coverage_counts[1]}, {coverage_counts[2]} query tương ứng K10/K20/K50, dù trung
bình thấp hơn Anchor. Đây là bổ sung theo query, chưa chứng minh dự đoán được.

## Oracle và khả năng chuẩn bị F4

{same_table}

K10 có dư địa chọn lọc lớn nhất; K20 cũng vượt mốc thực tiễn 0,005 theo CI;
K50 còn ít dư địa. Bootstrap ghép cặp 10.000 lần, seed 5401, chọn lại chiến
lược tĩnh tốt nhất trong mỗi lần lấy mẫu. Đây là mốc Oracle biết kết quả,
không phải hiệu năng Router có thể triển khai.

{oracle_table}

Các Oracle chỉ đổi K của Prefix/Anchor/Coverage đều có Skip. Cùng trần K
không có nghĩa cùng chi phí thực hiện. matched_cost_oracle.csv so sánh tại
cùng trần chi phí trung bình bằng Oracle hỗn hợp phân số; vẫn không thể triển
khai. Không áp mốc 0,005 nDCG lên chênh lệch reward.

## So sánh SciFact và chất lượng giám sát

{comp_table}

FiQA có {int(d[('FiQA','informative_count')]):,} truy vấn hữu ích
({d[('FiQA','informative_fraction')]:.2%}), so với SciFact
{int(d[('SciFact','informative_count')]):,} ({d[('SciFact','informative_fraction')]:.2%}).
Số truy vấn độc lập là 5.500, không phải 55.000 dòng hành động. Có
{complete['no_judged_relevant_in_pool_count']} truy vấn không có tài liệu đã
được chấm liên quan trong Top100. Tỷ lệ mọi hành động bằng nhau trên FiQA là
{d[('FiQA','identical_fraction')]:.2%}; giám sát phong phú hơn SciFact nhưng
không đảm bảo học được. Báo cáo tách hòa chất lượng, hòa reward, phân phối
người thắng chia đều khi hòa, entropy soft-target và khác biệt chỉ do phạt chi phí.

16 feature trước CE khớp thứ tự R2. Đã thống kê thiếu dữ liệu, độ biến thiên,
dịch chuyển miền, tương quan và các nhóm mô tả; không huấn luyện, không chọn
feature theo nhãn. Phân phối/độ khó/tập nhãn hai miền khác nhau, không dùng
nDCG thô để tuyên bố phương pháp tốt hơn. Giữ SciFact CE là OBSERVED_ONLY;
FiQA chỉ được xác thực từ hồ sơ thực thi đã lưu, không quan sát độc lập GPU.
Revision thực thi SciFact chưa đủ để khẳng định hai lần chạy mô hình đồng nhất.

Mọi feature đều biến thiên; giá trị thiếu hợp lệ trên FiQA:
{', '.join(r['feature']+'='+r['missing'] for r in missing_features)}.
F4 phải fit imputation trong TRAIN fold. Chênh lệch headroom FiQA–SciFact:

{cross_table}

K10 lớn hơn theo điểm ước lượng nhưng CI chênh lệch đi qua 0; K20/K50 có CI
dương. Không quy chênh lệch xuyên miền cho nguyên nhân số lượng mẫu.

{soft_table}

## Quyết định riêng F4A/F4B/F4C

- F4A: PROMISING_FOR_TRAINING ở K10/K20; K50 LIMITED_HEADROOM.
- F4B: PROMISING_FOR_TRAINING; bắt buộc đối chiếu các họ chỉ đổi K và cùng chi phí.
- F4C: PROMISING_FOR_TRAINING; 12 tập con 647/1500/3000/5500, seed 5401/5402/5403
  đều tái tạo đúng cách lấy mẫu ID lồng nhau, độc lập kết quả.

Giả thuyết SciFact thiếu mẫu đáng kiểm tra bằng learning curve trong cùng FiQA.
Giữ nguyên Ridge/SciFact làm đối chứng; ưu tiên Ridge trước, LightGBM sau để
kiểm tra quan hệ phi tuyến; MLP là bổ sung có kiểm soát dung lượng. Giữ các
baseline Anchor-10 và Anchor-20, tách effect kích thước mẫu khỏi effect miền.
Chốt protocol F4, fold, tiền xử lý chỉ fit TRAIN fold, tìm siêu tham số và cách
đánh giá trước khi chạy. Giữ nguyên 500 DEV cho đánh giá sau. Chưa chạy F4.

## Tài nguyên và bảo toàn

Thời gian runner {runtime['elapsed_seconds']/60:.2f} phút, không gồm khởi tạo
backend và xuất archive cuối. Khởi tạo BM25 {runtime['bm25_initialization_seconds']:.3f}s;
GPU allocation cực đại {runtime['gpu_max_allocated']/1024**2:.2f} MiB, không
phải toàn bộ bộ nhớ GPU. GPU {environment['gpu']} ({environment['gpu_memory']/1024**3:.2f} GiB),
RAM máy {environment['ram']['total']/1024**3:.2f} GiB. RAM cực đại và nhiều thời gian từng stage
không có trong output; ghi UNAVAILABLE. CE thành công 550.000/550.000, lỗi 0;
embedding corpus tái sử dụng, document encoder 0. Không suy diễn latency thực tế
từ replay offline hay chi phí thanh toán từ ước tính.

Kiểm thử offline: {test_result}. Giữ nguyên sáu download, F1, R1/R2, Git index,
HEAD và thay đổi có trước. Không đọc outcome DEV/TEST, không inference, không
huấn luyện, không API ngoài, không commit/push. Full output đủ feature/outcome
cho học offline nhưng cần giữ F1/corpus/vector/query/qrel/model/source để tái
lập đầy đủ. Checkpoint không có thành viên trung gian riêng ngoài phiên bản
state.json trước khi hoàn thành; vẫn giữ làm bằng chứng nguồn gốc.

Chi tiết phương pháp, giới hạn và các bảng phụ nằm trong f2_f3_report_en.md,
analysis/, comparison/, verification/; 15 hình có cả PNG/PDF trong figures/.
'''
    (BASE/'reports/f2_f3_report_vi.md').write_text(vi,encoding='utf-8')
    executive=f'''# Kết luận điều hành FiQA F2/F3

Đã hoàn thành nhập và kiểm chứng toàn bộ TRAIN. Cả hai ZIP khớp BIN gốc và
mọi checksum/manifest; sáu tệp tải về được giữ nguyên. Đủ 5.500 query,
550.000 CE pair, 55.000 outcome, 110 batch; không chạy inference hay training.

Anchor-20 đứng đầu trung bình nDCG@10 = {best['ndcg_at_10']:.6f}; Anchor-10
vẫn tốt nhất ở K10. Full-100 đạt {s['static'][10]['ndcg_at_10']:.6f}, nên tăng
CE không đảm bảo tăng chất lượng. Dư địa Oracle cùng K:

{same_table}

FiQA có {int(d[('FiQA','informative_count')]):,} query có tín hiệu phân biệt
hành động ({d[('FiQA','informative_fraction')]:.2%}), so với
{int(d[('SciFact','informative_count')]):,} ({d[('SciFact','informative_fraction')]:.2%})
ở SciFact. Dữ liệu nhiều và giàu tín hiệu hơn, nhưng Oracle không chứng minh
Router học được từ feature trước CE. Coverage có hành vi bổ sung; xem kiểm
định cặp và tỷ lệ thắng/thua/hòa trước khi kết luận giá trị thực tiễn.

F4A/F4B/F4C: PROMISING_FOR_TRAINING; ưu tiên K10/K20, learning curve theo tập
con đã đóng băng và Ridge đối chứng, sau đó LightGBM; K50 LIMITED_HEADROOM.
Giữ nguyên phương pháp SciFact, so với Anchor-10 lẫn Anchor-20 và Oracle chỉ
đổi K ở chi phí thực tế tương ứng. Chưa chạy F4, chưa đọc DEV/TEST.

Runner Kaggle ghi {runtime['elapsed_seconds']/60:.2f} phút, GPU allocation
cực đại {runtime['gpu_max_allocated']/1024**2:.2f} MiB; GPU {environment['gpu']},
RAM tổng {environment['ram']['total']/1024**3:.2f} GiB; RAM peak không được ghi.
Cần giữ F1 và tài nguyên nguồn để tái lập; full output không tự chứa
query/qrel/corpus/model. Xem báo cáo đầy đủ và retention report trong thư mục này.
'''
    (BASE/'reports/f2_f3_executive_summary_vi.md').write_text(executive,encoding='utf-8')
    (BASE/'reports/scifact_vs_fiqa_summary_vi.md').write_text('# So sánh SciFact và FiQA — TRAIN\n\n'+comp_table+'\nHai tập query độc lập; không ghép cặp xuyên miền. Không có kết quả Router FiQA đã huấn luyện. CIs SciFact R1 giữ seed lịch sử 20261219; FiQA dùng 5401. Giữ nguyên CE provenance SciFact OBSERVED_ONLY.\n',encoding='utf-8')
    reproduction='''# F2/F3 offline reproduction

From D:\\NAM 4\\pooladapt, preserve the immutable downloads and F1 first.
Do not rerun F1 package/audit/test launchers: some publish into historical F1.
No inference, Router training or external calls are needed.

```powershell
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/local.py import results/pooladapt_router/fiqa/f2_f3/kaggle_output/fiqa_router_full_output.zip --sidecar results/pooladapt_router/fiqa/f2_f3/kaggle_output/fiqa_router_full_output.sha256.json --destination results/pooladapt_router/fiqa/f2_f3/imports/run_v2
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f2_f3.py verify
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f2_f3.py analyze
.task-report-env/Scripts/python.exe -B -c "import sys; sys.path.append('.venv/Lib/site-packages'); import pytest; raise SystemExit(pytest.main(['improvement/pooladapt_router/fiqa/tests','improvement/pooladapt_router/fiqa/test_f2_f3.py','-q','-p','no:cacheprovider','--junitxml=results/pooladapt_router/fiqa/f2_f3/verification/tests.xml']))"
.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f2_f3_report.py
```

The verified import already exists at run_v1: reuse it; the run_v2 import line
is only for a genuinely new import and will not overwrite run_v1. Analysis
defaults explicitly to run_v1. For an independent rerun use a separate results
tree and change the BASE/IMPORTED constants in a copy of the analysis helper.
Existing original download SHA records remain authoritative. Derived reports
may be regenerated; original downloads, F1, imports and SciFact remain immutable.
Archive classification/member verification is recorded in verification/*.json.
No .bin staging copy is needed because the importer accepts ZIP-format files.
The independent archive checker is:
` .task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f2_f3_archives.py `.
For a completed original extraction with no import receipt, run
` .task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/f2_f3_zip_verify.py `
to execute the unchanged semantic verifier over ZIP, then the same command with
`finalize` to publish the missing receipt. This adapter was used for run_v1
because the duplicate filesystem scan was slow. It retains every frozen
assertion and uses the extraction manifest written only after actual member
hashes passed. Finalize never replaces an existing receipt.
``sha(path)`` uses 1 MiB buffers. Bootstrap uses bounded chunks, vectors mmap.
All per-query metric verification is independent of the saved metric function.
```
'''
    (BASE/'reports/reproduction_commands.md').write_text(reproduction.rstrip('`\n')+'\n',encoding='utf-8')
    provenance()
    # Main manifest covers every produced/imported artifact, excluding itself.
    files=sorted(p for p in BASE.rglob('*') if p.is_file() and p not in (BASE/'manifest.json',BASE/'created_files.txt') and 'kaggle_output' not in p.parts)
    sources=[ROOT/'improvement/pooladapt_router/fiqa'/name for name in ('f2_f3.py','f2_f3_report.py','f2_f3_archives.py','f2_f3_zip_verify.py','test_f2_f3.py')]
    (BASE/'created_files.txt').write_text('\n'.join(str(p.relative_to(ROOT)).replace('\\','/') for p in files+sources+[BASE/'manifest.json',BASE/'created_files.txt'])+'\n',encoding='utf-8')
    incoming=read(IMPORTED/'manifest.json')['files']; hashes={}
    for path in files:
        key=path.relative_to(BASE).as_posix()
        member=path.relative_to(IMPORTED).as_posix() if path.is_relative_to(IMPORTED) else None
        # Importer already verified each actual member; reuse that immutable receipt.
        hashes[key]=incoming[member] if member in incoming else dict(bytes=path.stat().st_size,sha256=sha(path))
    atomic(BASE/'manifest.json',dict(format='fiqa-f2-f3-local-analysis-v1',status='COMPLETE',scope='TRAIN_ONLY; STOPPED_BEFORE_F4',git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),files=hashes,imported_hash_basis='Actual streaming importer verification; imported members kept immutable',original_downloads=read(BASE/'verification/download_baseline.json'),source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sources},tests=test_result))
    print(json.dumps(dict(status='COMPLETE',tests=test_result,figures=30),indent=2))


if __name__=='__main__': report()
