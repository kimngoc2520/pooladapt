"""Build claim traces, inventories, retention/reproduction guidance and closure records only."""
from __future__ import annotations
from closure_support import *
import hashlib

# Claim schema is explicit so every substantive finding has a source and a limit.
CLAIMS=[]
def claim(cid: str,rq: str,text: str,numeric: str,path: str,locator: str,scope: str,conclusion: str,avoid: str,status: str='VERIFIED_SAVED_TRAIN_OR_METADATA') -> None:
    CLAIMS.append(dict(claim_id=cid,research_question=rq,claim=text,numerical_evidence=numeric,artifact_path=path,locator=locator,scope=scope,verification_status=status,appropriate_conclusion=conclusion,unsupported_interpretation=avoid))

claim('C01','RQ1','Development and split scope','809=647+162; N100;80,900 pairs','results/improvement_2C/2c_0/artifact_verification.json','queries,split_queries,pairs','Development metadata','TRAIN-only pilots; VALIDATION counts only','809-query quality is matched to647-query models')
claim('C02','RQ1','Positive-only pool judgments','875 RELEVANT;80,025 UNJUDGED;0 explicit NON_RELEVANT','results/improvement_2C/2c_0/artifact_verification.json','relevant_pairs,unjudged_pairs,explicit_non_relevant_pairs','Development metadata','Proxy supervision under incomplete judgments','UNJUDGED is confirmed irrelevant')
claim('C03','RQ1','Label counts verified','64,720 total;51,760 TRAIN;12,960 VALIDATION metadata','results/improvement_2C/2c_1/utility_label_validation.json','total_labels;splits.TRAIN.labels;splits.VALIDATION.labels','Split metadata + TRAIN audit','80 labels/query; VALIDATION kept isolated','VALIDATION outcome statistics were inspected')
claim('C04','RQ4','Population-specific baselines','Development0.7123967538743238; TRAIN0.7018923994571848','results/improvement_2C/2c_0/artifact_verification.json; results/improvement_2C/2c_2/feasibility_decision.json','baseline_mean_ndcg_at_10;fixed_prefix_20_ndcg_at_10','Separate809/647 populations','Use TRAIN baseline for all pilot contrasts','Cross-population subtraction is model gain')
claim('C05','RQ1','Sparse TRAIN labels','965 positive;576 negative;50,219 zero;97.022797527% zero','results/improvement_2C/2c_2/utility_distribution.csv','group_type=all,group=TRAIN','51,760 TRAIN candidates','Zeros dominate diagnostic loss and labels','Zero means semantic irrelevance')
f=B['feasibility']
claim('C06','RQ2','Oracle headroom exists',f"gain={f['mean_oracle_gain']};CI={f['paired_bootstrap_ci95']}",'results/improvement_2C/2c_2/feasibility_decision.json','mean_oracle_gain,paired_bootstrap_ci95','TRAIN647 restricted single swap','Outcome-aware reference supports bounded pilot','Deployable model can attain oracle')
claim('C07','RQ2','Query support is limited','37 positive opportunities;63 harm;1 both;548 all-zero;610 without improvement','results/improvement_2C/2c_2/oracle_headroom.csv','positive_candidates,negative_candidates; aggregate counts','TRAIN647','Useful actions concentrated in few queries','51,760 independent positive-opportunity trials')
claim('C08','RQ1','Feasibility gate was prospective','δ=.005;minimum support33;lowerCI>.005;37>=33','improvement/improvement_2C/configs/2c_config.yaml; results/improvement_2C/2c_0/protocol_freeze.json','delta_min,minimum_positive_queries;frozen_at_utc','2C.0–2C.2','GO_FOR_BOUNDED_TRAINING_PILOT retained','GO establishes learnability or deployment')
claim('C09','RQ1','TRAIN qrels/pool coverage','730 known-positive pairs;694 in pool;29 queries no known positive in pool','results/improvement_2C/2c_1/train/top10_supervision_audit.csv; results/improvement_2C/2c_2/supervision_summary.json','one row/query:known_positives_in_qrels,known_positives_in_pool;queries_zero_known_positive_in_pool','TRAIN647','Pool misses some known relevance','No positive in pool means no relevant corpus evidence')
claim('C10','RQ1','Affected ranking coverage is low','47,680/517,600 baseline slots;47,528/517,600 swapped;604/37,768 membership changes','results/improvement_2C/2c_2/supervision_analysis.csv','group=all','Repeated TRAIN query-swap instances','Judgment incompleteness limits utility interpretation','Counts are unique corpus documents')
claim('C11','RQ1','Unjudged insertions can have positive utility','937/965 positive labels insert UNJUDGED;64 known-positive insertion candidates','results/improvement_2C/2c_2/utility_distribution.csv','group_type=candidate_judgment','TRAIN eligible insertion pairs','Utility differs from candidate relevance','Positive utility proves inserted document relevant')
claim('C12','RQ3','Feature dimensions and missingness','M0=1→1;M1/M3=23→46;M2=8→16;displacements44,859 missing','results/improvement_2C/2c_3/feature_schema_leakage_audit.json; improvement/improvement_2C/scripts/pilot_core.py','fields;model_raw_schemas;FoldPreprocessor','TRAIN features','Audited pre-CE allowlists and fold-local handling','All source ranks are observed')
claim('C13','RQ3','Grouped OOF implementation','647 queries;fold sizes130/130/129/129/129;one OOF/candidate/model','results/improvement_2C/2c_3/fold_assignments.csv; results/improvement_2C/2c_3/fold_leakage_audit.json','query_id,fold;eligible_candidates','TRAIN647','No direct query overlap in fit/held-out sets','OOF predictions are independent across overlapping folds')
for cid,method in [('C14','M0'),('C15','M1'),('C16','M2')]:
    r=next(x for x in B['standard'] if x['method']==method)
    claim(cid,'RQ3/RQ4',method+' fixed reference',f"nDCG={r['ndcg_at_10']};Recall={r['recall_at_10']};MRR={r['mrr_at_10']}",'results/improvement_2C/2c_4/matched_budget_comparison.csv','method='+method,'TRAIN647,K20','Descriptive fixed reference; M1 not promoted post hoc','Point ranking establishes statistical superiority')
for cid,phase,a,b in [('C17','2C.4','M3','FixedPrefix20'),('C18','2C.4','M3','M2'),('C22','2C.4B','W-M3','FixedPrefix20'),('C23','2C.4B','W-M3','M3'),('C24','2C.4B','W-M3','W-M2')]:
    r=next(x for x in B['primary'] if x['phase']==phase and x['method_a']==a and x['method_b']==b)
    claim(cid,'RQ5' if b in ('M2','W-M2') else 'RQ6' if b=='M3' else 'RQ4',a+' versus '+b,
        f"mean={r['mean_difference']};CI=[{r['ci95_low']},{r['ci95_high']}];Holm={r['holm_adjusted_p']}",
        'results/improvement_2C/'+('2c_4/primary_comparisons.csv' if phase=='2C.4' else '2c_4b/statistical_comparisons.csv'),
        f'method_a={a},method_b={b}',phase+' TRAIN647,K20','INCONCLUSIVE_EVIDENCE; benefit unsupported','Positive point estimate proves superiority')
claim('C19','RQ4','M3 swap behavior','475 swaps;13 useful;12 harmful;450 neutral;172 abstain;precision2.736842%','results/improvement_2C/2c_4/per_query_evaluation.csv','method=M3;swapped,delta_ndcg_vs_prefix20','TRAIN647,K20','High neutral-action rate and low positive precision','Unchanged622 means622 abstentions')
claim('C20','RQ3','Zero predictor is a diagnostic comparator','Always-zero MAE0.005541055948589235;all learned overall MAE worse','results/improvement_2C/2c_4/utility_prediction_diagnostics.csv; results/improvement_2C/2c_4b/prediction_diagnostics.csv','all-target group:mae,zero_predictor_mae','TRAIN51,760','Regression error alone does not establish selection','Low MAE guarantees useful actions')
claim('C21','RQ6','Only objective weighting changed','zero1;positive5;negative5;10 new folds;unchanged preprocessing','improvement/improvement_2C/scripts/weighted_pilot.py; results/improvement_2C/2c_4b/training_integrity.json','sample_weights,weighted_fit,train_weighted;folds','W-M2/W-M3 TRAIN','Controlled one-weight follow-up','Hyperparameters or labels were optimized')
claim('C25','RQ6','Weighted actions mostly neutral','510 swaps;15 useful;12 harmful;483 neutral;precision2.941176%','results/improvement_2C/2c_4b/model_comparison.csv','method=W-M3','TRAIN647,K20','No sufficient weighting-quality evidence','Weighting reliably improves useful identification')
claim('C26','RQ6','Net swap change is not added-query count','+35 net=68 added−33 ceased;114 changed candidate;432 same','results/improvement_2C/2c_4b/swap_transition_analysis.csv','model=W-M3;transition rows','Paired TRAIN query masks','67/68 added swaps are metric-neutral','Exactly35 queries newly swapped')
claim('C27','RQ3/RQ6','Technical tests recorded','8 early;9 standard;7 weighted;not rerun2C.5','results/improvement_2C/2c_2/final_validation.json; results/improvement_2C/2c_3/focused_test_results.json; results/improvement_2C/2c_4b/focused_tests.json','focused_tests;tests_run;tests','Historical technical records','Technical completion is separate from research acceptance','Passing unit tests validates the research hypothesis')
claim('C28','RQ3','Saved fold models actually exist','55 files:25 boosters×80 trees and30 JSONs;30 fitted fold models total','results/improvement_2C/2c_5/model_file_inventory.csv','phase,model,format,trees,sha256','Six config ×five folds','Experimental fold artifacts retained','Final accepted deployment model exists')
claim('C29','Efficiency','Early measured resources','CPU24.25s;maximum sampled stage RSS170.0625MiB','results/improvement_2C/2c_2/runtime.json','sum cpu_seconds;max peak_sampled_rss_bytes','Final recorded2C.0–2C.2 executions','Phase-scoped compute timing','Total project effort or live CE latency')
claim('C30','Efficiency','Standard/weighted timings are scoped','Standard CPU27.828125+15.625s;weighted29.1875s;weighted peak208.17MiB','results/improvement_2C/2c_4/runtime_memory.json; results/improvement_2C/2c_4b/runtime_memory.json','training/evaluation/resources','Recorded runs','Actual measured scoped CPU/RSS','Controlled cross-run hardware speed comparison')
claim('C31','Efficiency','Full Rerank unmatched reference','Full100 nDCG0.6980072495859766 versus Prefix20 at20 pairs','results/improvement_2C/2c_4/matched_budget_comparison.csv','method=FullRerank100;logical_ce_pairs_per_query','TRAIN647','Point estimate/cost reference only','All full reranking is inferior or5× slower')
claim('C32','RQ4','Uniform random is an expectation','Expected useful12.0625;harm7.2;neutral627.7375;query mean signs37/62/548','improvement/improvement_2C/scripts/evaluate_pilot.py; results/improvement_2C/2c_2/utility_distribution.csv','random_quality,positive_fraction;TRAIN counts /80','Uniform80 actions/query','Do not mix expectation counts with realized swaps','Random37 improved queries equals37 useful selections')
claim('C33','Reproducibility','Cache provenance remains limited','OBSERVED_ONLY;revision233902d25c440f23af6f7d6e94d2946bac0bee0a','results/improvement_2C/2c_0/artifact_verification.json','cache_provenance_status,model_provenance','Offline CE supervision','Fingerprint/parity consistency with caveats','Hash equality certifies complete independent lineage')
claim('C34','Governance','Held-out policy evaluation absent','VALIDATION/TEST/cross-domain NOT_EXECUTED','results/improvement_2C/2c_4/pilot_decision.json; results/improvement_2C/2c_4b/final_decision.json','validation_evaluated;scope restrictions','Learned selectors only','No independent generalization claim','Separate validation label existence is a validation model result')
claim('C35','Closure','No accepted deployment selector','NOT_ACCEPTED;UNAVAILABLE;CLOSED_WITH_INCONCLUSIVE_FINDINGS','results/improvement_2C/2c_5/final_decision.json','advancement_decision,final_deployment_selector,research_closure','Documentary conclusion from preserved decisions','Close this bounded research scope','All future utility-learning approaches are impossible')
claim('C36','Handoff','S2/S4 unavailable;AG5.2 deferred','S0/S1/S3 can proceed under intended plan;AG5.2 NOT_AUTHORIZED','improvement/improvement_2C/docs/final/final_research_decision.md','Intended handoff section','Owner-defined documentation only','No Improvement3 implementation accessed/certified','Other worktree strategy implementation was verified')
claim('C37','Reproducibility','README change is explicit','Pre2C.5 README archived;old manifests unchanged','improvement/improvement_2C/docs/final/historical_readme_pre_2c5.md; results/improvement_2C/2c_5/integrity_verification.json','authorized README exception','Documentation navigation only','Preserve scientific evidence and disclose guard implications','Historical guards can be blindly rerun after README changes')
for i,c in enumerate(B['cases'],38):
    claim('C'+str(i),'Discussion','Traceable '+c['case'],'TRAIN query'+c['row']['query_id']+';utility='+str(c['row'].get('chosen_true_utility',c['row'].get('realized_utility'))),c['source'],'CSV line'+str(c['csv_line'])+';model/query keys','Illustrative TRAIN case','Case illustration with exact source; not population proof','Manual relevance or causal explanation was verified')


def claims_markdown() -> str:
    rows=[[r[k] for k in ('claim_id','research_question','claim','numerical_evidence','artifact_path','locator','scope','verification_status','appropriate_conclusion','unsupported_interpretation')] for r in CLAIMS]
    return '# Claims-to-evidence matrix / Ma trận luận điểm–bằng chứng\n\nRepository-relative paths use WORKTREE; SHARED_ROOT identifies the original read-only artifact root. CSV header is line1. Display rounding never changes saved decisions. Claims C35–C37 are documentary closure/authorization, not new empirical hypotheses.\n\n'+table(['ID','RQ','Claim','Numerical evidence','Exact artifact path','Row/key/symbol','Scope','Verification','Appropriate conclusion','Avoid'],rows)


def save_json(path: Path,value: Any) -> None:
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def inventory() -> None:
    """Inventory preserved files without opening isolated validation contents."""
    snapshot=json.loads((D/'preservation_snapshot.json').read_text(encoding='utf-8'))
    rows=[]
    for item in snapshot:
        p=Path(item['path'])
        try: rp=p.relative_to(ROOT).as_posix();root='WORKTREE'
        except ValueError: rp=str(p);root='SHARED_ROOT'
        parts=rp.split('/');phase=next((x for x in parts if x.startswith('2c_')),'source')
        purpose=('Frozen protocol/configuration' if 'protocol' in rp or 'config' in rp else 'Saved model and preprocessing' if 'fold_models' in rp else 'Evaluation/report evidence' if '/results/' in '/'+rp else 'Implementation/documentation/test')
        rows.append(dict(root=root,path=rp,phase=phase,purpose=purpose,producer='Historical phase source/manifests; see experiment_matrix.md',input_dependencies='Frozen configuration + verified metadata; phase manifest specifies exact inputs',format=p.suffix.lstrip('.'),bytes=item['bytes'],sha256=item.get('sha256'),verification='METADATA_ONLY_NO_CONTENT_ACCESS' if item['metadata_only'] else 'SHA256_RECHECKED',report_required=True,reproduction_required=True,retention='Existing ignored local artifact' if root=='SHARED_ROOT' or rp.startswith('results/') else 'Source retention candidate; not staged'))
    local_count=len(rows)
    for name,item in B['artifact_verification']['hashes'].items():
        p=Path(item['path'])
        rows.append(dict(root='SHARED_ROOT',path=str(p),phase='external_historical_dependency',purpose=name,producer='Historical shared artifact; recorded by 2c_0/artifact_verification.json',input_dependencies='Original retrieval/data/cache pipeline; provenance limitations preserved',format=p.suffix.lstrip('.'),bytes=item['bytes'],sha256=item['raw_sha256'],verification='PRIOR_RECORDED_METADATA_ONLY_NOT_REHASHED_2C5',report_required=True,reproduction_required=True,retention='Read-only external dependency; owner archive required'))
    def csvout(path: Path,records: list[dict]) -> None:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    csvout(D/'artifact_inventory.csv',rows);csvout(F/'artifact_inventory.csv',rows)
    write('artifact_inventory.md','# Artifact inventory / Danh mục hiện vật\n\n'+str(local_count)+' preserved local files plus '+str(len(rows)-local_count)+' external dependencies described by prior metadata. The full inventory records root, exact path, phase, purpose, producer, dependencies, format, bytes, fingerprint, verification, report/reproduction requirements and retention. See [complete CSV](artifact_inventory.csv). All paths are rooted in WORKTREE unless SHARED_ROOT is explicit. This is a closure inventory, not a claim that ignored data are versioned or portable. Validation files use previously recorded fingerprints and current file metadata only; their contents were neither read nor rehashed.\n\n'+table(['Phase','Path','Bytes','Verification','Retention'],[[r['phase'],r['path'],r['bytes'],r['verification'],r['retention']] for r in rows])+'\n\nNew closure artifacts are enumerated with hashes in results/improvement_2C/2c_5/manifest.json and closure_output_inventory.csv. Self-hashing manifests are excluded from their own digest lists. Inputs outside this worktree remain read-only dependencies, not bundled assets.')


def reproduce() -> None:
    write('reproduction_guide.md',r'''# Reproduction guide / Hướng dẫn tái lập

This guide distinguishes historical experimental reproduction from documentation reconstruction. **No experimental command below was executed in 2C.5.** Existing experimental tests are recorded as 8 early, 9 standard and 7 weighted tests; closure checks inspect saved artifacts and documentation only.

## Roots and existing environment

WORKTREE: `D:\NAM 4\pooladapt-2c`; branch `mth/improvement_2C`. SHARED_ROOT: `D:\NAM 4\pooladapt` is read-only for this scope. The existing interpreter is `D:\NAM 4\pooladapt\.task-report-env\Scripts\python.exe`; historical numerical packages are in the shared `.venv\Lib\site-packages`, and LightGBM 4.6.0 was already installed in the isolated `.pilot-deps` during the approved earlier pilot. No installation or environment repair was performed in closure.

Recorded versions: Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, LightGBM 4.6.0, matplotlib 3.11.2. Exact frozen configurations and fold models are authoritative; versions are not a promise of bit-identical results on other hardware. Use CPU, two training threads and recorded seed 20261205. No GPU, search, new weights or thresholds.

## Required retained inputs and outputs

Use [artifact inventory](artifact_inventory.csv), [experiment matrix](experiment_matrix.md), [feature dictionary](feature_dictionary.md), [full English report](improvement_2c_final_report_en.md) and original phase manifests. Required inputs include saved TRAIN IDs, feature/label schemas, candidate rank/score features, cached CE scores, known TRAIN qrels, and the frozen protocols. Required comparison outputs include five-fold assignments, unweighted and weighted OOF predictions, per-query metrics, exact random expectation, full-pool reference, statistical tables, saved models and fold preprocessing states. Ignored raw artifacts and external shared-root dependencies must be archived separately by the owner; source documentation alone cannot regenerate absent data.

## Historical entry points — do not run inside this completed closure

These are actual scripts, in chronological order; inspect each frozen protocol and path before any separately authorized historical reproduction:

```powershell
$python2c = 'D:\NAM 4\pooladapt\.task-report-env\Scripts\python.exe'
# Historical 2C.0–2C.2 only; these originally include isolated validation label construction:
& $python2c -B improvement/improvement_2C/scripts/verify_artifacts.py
& $python2c -B improvement/improvement_2C/scripts/build_utility_labels.py
& $python2c -B improvement/improvement_2C/scripts/analyze_feasibility.py
# Historical bounded pilots, TRAIN only:
& $python2c -B improvement/improvement_2C/scripts/run_bounded_pilot.py
& $python2c -B improvement/improvement_2C/scripts/weighted_pilot.py
```

The first two commands are **incompatible with this closure's prohibition on validation contents** and were not rerun. Do not call `src/data/scifact_phase2.py prepare_split`: it reads TEST. Do not regenerate retrieval, embeddings, CE scores, qrels, labels, predictions, bootstrap or permutation results in 2C.5. The pilot entry point imports training/evaluation modules and enforces artifact guards; it is not a documentation verifier.

## Immutable history and the README guard exception

The explicitly authorized navigation update to `improvement/improvement_2C/README.md` changes a file included in old frozen manifests. Its exact previous bytes are saved in [historical_readme_pre_2c5.md](historical_readme_pre_2c5.md). Old protocols/manifests remain unchanged. `pilot_core.check_freeze` and the weighted history verification can therefore reject the current navigation README. This is disclosed, not silently repaired.

Historical replay requires a **separately authorized isolated historical snapshot** with original README bytes restored from the archive, compatible absolute paths and dependencies, and an empty output destination satisfying existing no-repeat guards. Never delete/overwrite the original outputs, change old hashes, bypass guards or repair manifests merely to make a rerun pass. Path/layout portability and an end-to-end replay after closure were not tested.

## Documentation reconstruction

`consolidate_research.py` performed the initial snapshot and TRAIN artifact audit. It assumes the historical README: do not rerun it after the authorized navigation update. Saved `results/improvement_2C/2c_5/evidence_bundle.json` is the frozen documentary input for the following existing standard-library-only builders:

```powershell
& $python2c -B improvement/improvement_2C/scripts/closure_reports.py
& $python2c -B improvement/improvement_2C/scripts/closure_package.py
& $python2c -B improvement/improvement_2C/scripts/closure_handoff.py
& $python2c -B improvement/improvement_2C/scripts/closure_finalize.py
```

These builders write only new closure documents/results (finalizer audits the authorized README state). They do not fit models, regenerate OOF/labels or conduct statistical tests. Run the finalizer last to refresh closure output fingerprints after any authorized documentation correction. It is a documentation integrity check, not an experimental reproducibility certification.

## Limits / Giới hạn

Cache provenance is OBSERVED_ONLY: recorded hashes, revision metadata and baseline parity do not independently establish complete model lineage. Historical embedding revision, CE activation and baseline version provenance are incomplete. Validation file fingerprints here are prior recorded metadata, not a fresh content audit. No held-out model evaluation or cross-domain evidence was executed. These limitations must accompany any research reuse.

Tái lập thí nghiệm cần một bản lịch sử cô lập được cho phép riêng, môi trường và dữ liệu gốc, README nguyên bản và đầu ra trống theo cơ chế bảo vệ. Không sửa manifest cũ, không ghi đè kết quả, không mở TEST hoặc chạy lại suy luận. Các lệnh dựng tài liệu chỉ sử dụng gói bằng chứng đã lưu; 2C.5 không tạo kết quả khoa học mới.
''')


def closure() -> None:
    decision=dict(stage='2C.5',scope='Documentation and evidence consolidation only; no new empirical evaluation',technical_integrity='COMPLETED_WITH_PROVENANCE_LIMITATIONS',utility_labels='COMPLETED',feasibility='COMPLETED_BOUNDED_GO_ONLY',standard_pilot='COMPLETED',weighted_pilot='COMPLETED',research_evidence='INCONCLUSIVE_EVIDENCE',advancement_decision='NOT_ACCEPTED',final_deployment_selector='UNAVAILABLE',independent_VALIDATION='NOT_EXECUTED',TEST='NOT_EXECUTED',cross_domain='NOT_EXECUTED',AG5_2='NOT_AUTHORIZED',research_closure='CLOSED_WITH_INCONCLUSIVE_FINDINGS',reason='Neither registered M3 nor weighted W-M3 comparisons establish a practically meaningful baseline gain or pool-aware advantage.',practical_ndcg_threshold=0.005,new_experiments_executed=False,historical_artifacts_preserved=True,authorized_exception='Source README navigation update; exact pre-update archive retained, old manifests untouched',intended_strategy_handoff={'S0_static_prefix':'CAN_PROCEED_WITHOUT_ACCEPTED_LEARNED_SELECTOR','S1_static_full':'CAN_PROCEED_WITHOUT_ACCEPTED_LEARNED_SELECTOR','S2_static_learned':'UNAVAILABLE','S3_agentic_incremental':'CAN_PROCEED_WITHOUT_ACCEPTED_LEARNED_SELECTOR','S4_agentic_learned':'UNAVAILABLE'},handoff_limit='Intended planning only; Improvement3 worktree not inspected or modified')
    save_json(D/'final_decision.json',decision);save_json(F/'research_closure.json',decision)
    contributions={'methodological':[{'claim':'Pool-aware features and signed independent single-swap utility under fixed K20','evidence':['C03','C12']}], 'implementation':[{'claim':'Auditable offline labels, grouped OOF pipelines, feature/preprocessing contracts, immutable model evidence','evidence':['C13','C21','C27','C28','C37']}], 'empirical':[{'claim':'Positive TRAIN oracle headroom but no accepted learned or pool-aware selector in bounded pilots','evidence':['C06','C17','C18','C22','C23','C24']}], 'diagnostic':[{'claim':'Sparse nonzero labels and many neutral swaps constrain usefulness; fixed weighting adds mostly neutral swaps','evidence':['C05','C19','C25','C26']}], 'scope':'SciFact TRAIN, proxy cached reranking, exploratory weighted follow-up; no SOTA, causal or generalization claim'}
    save_json(D/'research_contributions.json',contributions)
    write('final_research_decision.md','# Final research closure / Kết luận đóng nghiên cứu\n\n**CLOSED_WITH_INCONCLUSIVE_FINDINGS. No learned selector is accepted for deployment or advancement.** Technical labeling, bounded feasibility and both model pilots are complete; scientific evidence remains inconclusive. An oracle feasibility GO authorized the bounded learning pilot only. It never established learnability.\n\n'+stats_table()+'\n\nThe practical baseline threshold is 0.005 nDCG@10. All five registered confidence intervals include zero; each within-family Holm result is nonsignificant. W-M3 gains 0.003097 over Prefix, below the point practical threshold, and 0.000680 over M3. Weighting changes 475 swaps to 510, including 68 newly swapped queries and 33 ceased swaps: the net increase is 35, with net 33 neutral and 2 positive swaps. It does not establish improved useful-candidate identification. The W-M3 versus W-M2 comparison does not establish a pool-aware benefit. M1 has a higher point estimate but was not a registered promotion candidate.\n\n**ĐÓNG VỚI BẰNG CHỨNG CHƯA KẾT LUẬN. Không chấp nhận bộ chọn đã học để triển khai hoặc tiến bước.** Hoàn thành kỹ thuật không đồng nghĩa với xác nhận đóng góp hiệu quả. Oracle chỉ cho thấy dư địa trên TRAIN. Cả năm khoảng tin cậy chứa 0; hiệu chỉnh Holm theo hai họ so sánh riêng không hỗ trợ tuyên bố cải thiện. W-M3 tăng số swap chủ yếu bằng các thay đổi có utility bằng 0; chưa chứng minh lợi ích đặc trưng pool-aware. Không chọn M1 sau khi xem kết quả.\n\n## Intended handoff, not verified implementation\n\nS0 static Prefix, S1 static Full and S3 agentic incremental may proceed under the intended separate plan without an accepted learned selector. S2 static learned and S4 agentic learned remain unavailable. AG5.2 integration is deferred and NOT_AUTHORIZED. This is a planning handoff; the parallel Improvement3 worktree was never accessed.\n\nTheo kế hoạch bàn giao, S0/S1/S3 không cần bộ chọn học được chấp nhận; S2/S4 chưa khả dụng. Không thực hiện AG5.2, không xác minh cài đặt của Improvement3. Independent VALIDATION, TEST and cross-domain learned-selector evaluation are NOT_EXECUTED. Future experiments require a separate protocol and authorization.\n\nSee [machine-readable closure](research_closure.json), [claims matrix](claims_evidence_matrix.md), [reproduction guide](reproduction_guide.md) and both full reports. Historical scientific artifacts are unchanged. The sole historical-file exception is the explicitly requested README navigation update; original bytes are archived and the impact on old freeze guards is disclosed.')


def retention() -> None:
    candidates=sorted(p.relative_to(ROOT).as_posix() for p in BASE.rglob('*') if p.is_file() and (p.suffix in ('.md','.py','.yaml','.yml') or p.parent==F and p.suffix in ('.json','.csv')) and '__pycache__' not in str(p))
    write('git_retention.md','# Retention and Git readiness / Lưu giữ và Git\n\nNo files were staged, committed, pushed or merged. Ignore policies were not modified. The source package is a retention candidate, not a commit instruction. Numerical evidence under results remains subject to the existing ignore policy; local existence does not establish durable version control.\n\n## Exact source retention candidates\n\nThe following scoped list preserves source, frozen protocols/configurations, historical tests, closure reports, the pre-update README archive and small durable evidence copies. A later owner review must distinguish pre-existing untracked work from this documentation addition; do not stage other improvements.\n\n```text\n'+'\n'.join(candidates)+'\n```\n\n## Keep outside ordinary source staging\n\nDo not stage `.pilot-deps`, shared numerical environments, retrieval/CE caches, large candidate/label/OOF CSVs, serialized fold models, raw data, credentials or unrelated improvement work. Keep an owner-controlled immutable artifact archive indexed by phase manifests and closure inventory. The 2C.5 results directory is ignored by current policy. No force-add or ignore-policy change was performed or is necessary for the Markdown source package.\n\nFigures are linked to existing ignored result artifacts. A future public package should copy only owner-approved figures/small evidence into a durable destination or archive; no such policy exception was applied here. An authorized future retention decision must address missing external raw dependencies and cache provenance. Báo cáo nguồn có thể lưu trong Git sau khi chủ sở hữu xét duyệt; dữ liệu và mô hình lớn cần kho hiện vật riêng, không coi các tệp bị bỏ qua là đã được lưu bền vững.')


def main() -> None:
    CLAIMS.sort(key=lambda r:r['claim_id'])
    write('claims_evidence_matrix.md',claims_markdown())
    with (D/'claims_evidence_matrix.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(CLAIMS[0]));writer.writeheader();writer.writerows(CLAIMS)
    inventory();reproduce();closure();retention()
    (D/'figures').mkdir(exist_ok=True)
    (D/'figures/README.md').write_text('# Existing figures only\n\nNo new empirical figure is computed in 2C.5. See [standard quality/cost](../../2c_4/quality_cost.png) and [weighted quality/cost](../../2c_4b/quality_cost.png). Interpret cost as logical cached CE pairs, not a new live CE benchmark.\n',encoding='utf-8')
    print('Wrote claims, inventory, reproduction, retention and final closure records.')

if __name__=='__main__':main()
