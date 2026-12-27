"""Twelve local publication figures and bilingual R2 research reports."""
from __future__ import annotations
from typing import Any
import numpy as np
from . import r2_io as io


def figures(result: dict[str,Any]) -> None:
    """Render clearly labeled observed-OOF figures as PNG and vector PDF."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':200})
    a=result['r2a']; b=result['r2b']; stats=result['statistics']
    learned=[r for r in a if r['method'].startswith('M')]
    primary=[r for r in b if r['family']=='joint' and r['budget_cap']==50 and r['penalty']==.05]
    folder=io.OUT/'figures'; folder.mkdir(exist_ok=True)
    def save(fig: Any,name: str) -> None:
        fig.text(.01,.005,'SciFact TRAIN647 · observed OOF / cached outcomes · exploratory · Oracle is an upper bound',fontsize=7)
        fig.tight_layout(rect=(0,.045,1,1))
        for ext in ('png','pdf'): fig.savefig(folder/f'{name}.{ext}')
        plt.close(fig)
    def bars(data: list[dict],metric: str,title: str,ylabel: str,name: str,zero: bool = True) -> None:
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar([r['method'] for r in data],[r[metric] for r in data],color='#477797')
        ax.tick_params(axis='x',rotation=35); ax.set(xlabel='Method',ylabel=ylabel,title=title)
        if zero and 'recovery' not in metric: ax.set_ylim(bottom=0)
        ax.axhline(0,color='gray',linewidth=.7); save(fig,name)
    bars([r for r in a if r['method'] in {'Fixed_A4','M1_QUERY','M2_FULL','M2_POOL','M2_NO_DIVERSITY','M4_SOFT','M5_HARD','M5_GAIN'}],
         'ndcg_at_10','R2A observed out-of-fold nDCG@10','Mean nDCG@10','01_r2a_model_quality')
    bars([next(r for r in a if r['method']==m) for m in ('Fixed_A4','M2_FULL','Oracle')],
         'ndcg_at_10','Anchor-10, primary Router and selection Oracle','Mean nDCG@10 at10 CE pairs','02_anchor_router_oracle')
    bars(learned,'oracle_recovery','R2A recovery of Anchor-to-Oracle quality headroom','Recovered quality headroom (fraction)','03_oracle_recovery',False)
    dist=list(io.rows(io.OUT/'r2a/strategy_distribution.csv')); fig,ax=plt.subplots(figsize=(8,4))
    names=[r['method'] for r in learned]; base=np.zeros(len(names))
    for action in ('A1','A4','A7'):
        values=[float(next(r['fraction'] for r in dist if r['method']==name and r['action_id']==action)) for name in names]
        ax.bar(names,values,bottom=base,label=action); base+=values
    ax.set(xlabel='Learned method',ylabel='Fraction of TRAIN queries',title='R2A selector distribution',ylim=(0,1)); ax.tick_params(axis='x',rotation=35); ax.legend(); save(fig,'04_r2a_action_distribution')
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(result['switches']))
    for j,key in enumerate(('useful','neutral','harmful')):
        ax.bar(x+(j-1)*.25,[r[key] for r in result['switches']],.25,label=key)
    ax.set(xticks=x,xticklabels=[r['method'] for r in result['switches']],xlabel='Learned method',ylabel='Switched TRAIN query count',title='R2A switches away from Anchor-10'); ax.tick_params(axis='x',rotation=35); ax.legend(); save(fig,'05_switch_outcomes')
    bars([r for r in learned if r['method'] in {'M1_QUERY','M2_POOL','M2_FULL','M2_NO_DIVERSITY'}],
         'ndcg_at_10','R2A nested Ridge feature ablation','Observed OOF mean nDCG@10','06_feature_ablation')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for r in primary:
        if r['method'].startswith('M') or r['method'] in {'Fixed_A0','Fixed_A4','FoldBestStatic','Oracle'}:
            ax.scatter(r['mean_ce_pairs'],r['ndcg_at_10'],marker='*' if r['is_oracle'] else 'o',label=r['method'])
    ax.set(xlabel='Mean logical CE pairs / query',ylabel='Observed OOF mean nDCG@10',
        title='R2B quality versus realized cost (cap50, lambda0.05)',ylim=(.66,.79),xlim=(-.5,15))
    ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),fontsize=7,title='Method (Oracle is a bound)')
    save(fig,'07_quality_cost_frontier')
    fig,ax=plt.subplots(figsize=(7,4))
    for family in ('joint','budget_only'):
        for cap in (10,20,50):
            data=[r for r in b if r['method']=='M2_FULL' and r['family']==family and r['budget_cap']==cap]
            ax.plot([r['penalty'] for r in data],[r['mean_reward'] for r in data],marker='o',linestyle='-' if family=='joint' else '--',label=f'{family}, cap{cap}')
    ax.set(xlabel='Penalty lambda (reward / normalized CE cost)',ylabel='Observed OOF mean reward',title='Frozen Ridge lambda sensitivity'); ax.legend(fontsize=7,ncol=2); save(fig,'08_lambda_sensitivity')
    fig,axes=plt.subplots(1,3,figsize=(10,3.8))
    data=[next(r for r in b if r['method']=='M2_FULL' and r['family']==family and r['budget_cap']==50 and r['penalty']==.05) for family in ('joint','budget_only')]
    for ax,key,label in zip(axes,('ndcg_at_10','mean_ce_pairs','mean_reward'),('Mean nDCG@10','Mean logical CE pairs','Mean reward')):
        ax.bar(['joint','budget-only'],[r[key] for r in data]); ax.set(xlabel='Matched Ridge family',ylabel=label,title=label,ylim=(0,None))
    save(fig,'09_joint_vs_budget')
    d=list(io.rows(io.OUT/'r2b/strategy_distribution.csv')); fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    for ax,cap in zip(axes,(10,20,50)):
        data=[r for r in d if r['family']=='joint' and r['method']=='M2_FULL' and int(r['budget_cap'])==cap and float(r['penalty'])==.05]
        ax.bar([r['action_id'] for r in data],[float(r['fraction']) for r in data]); ax.set(xlabel='R1 action ID',title=f'Cap{cap}, lambda0.05',ylim=(0,1)); ax.tick_params(axis='x',rotation=60)
    axes[0].set_ylabel('Fraction of TRAIN queries'); save(fig,'10_actions_by_cap')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,phase in zip(axes,('r2a','r2b')):
        data=[r for r in stats if r['primary'] and r['phase']==phase]; point=np.array([r['difference'] for r in data])
        low=np.array([r['ci95_low'] for r in data]); high=np.array([r['ci95_high'] for r in data])
        ax.errorbar(range(len(data)),point,yerr=[point-low,high-point],fmt='o',capsize=4); ax.axhline(0,color='gray',linestyle='--')
        if phase=='r2a': ax.axhline(.005,color='gray',linestyle=':',label='quality delta0.005'); ax.legend(fontsize=7)
        ax.set(xticks=range(len(data)),xticklabels=[r['comparison'] for r in data],xlabel='Prespecified comparison',ylabel='Mean nDCG difference' if phase=='r2a' else 'Mean reward difference',title=f'{phase.upper()} 95% paired bootstrap CI')
    save(fig,'11_primary_confidence_intervals')
    fig,ax=plt.subplots(figsize=(7,4))
    for phase in ('r2a','r2b'):
        values=[float(r['oracle_regret']) for r in io.rows(io.OUT/phase/'routing_decisions.csv') if r['method']=='M2_FULL' and (phase=='r2a' or r['family']=='joint' and int(r['budget_cap'])==50 and float(r['penalty'])==.05)]
        ax.hist(values,bins=np.linspace(0,1.1,45),histtype='step',label=f'{phase}: quality regret' if phase=='r2a' else 'r2b: reward regret (B50,L0.05)')
    ax.set(xlabel='Observed Oracle regret (quality or reward units as labeled)',ylabel='TRAIN query count',title='Primary Router Oracle regret'); ax.legend(fontsize=8); save(fig,'12_oracle_regret')


def markdown_table(rows: list[dict],columns: list[str]) -> str:
    """Render the user-requested exact numerical report tables."""
    def value(v: Any) -> str:
        return f'{v:.6f}' if isinstance(v,float) else str(v)
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join('---' for _ in columns)+'|']+
        ['| '+' | '.join(value(r.get(c,'')) for c in columns)+' |' for r in rows])


def reports(result: dict[str,Any],runtime: dict[str,Any],feature_info: dict[str,Any]) -> None:
    """Save English/Vietnamese research reports and a Vietnamese executive summary."""
    a=result['r2a']; b=result['r2b']; acceptance=result['acceptance']; stats=result['statistics']
    learned_a=[r for r in a if r['method'].startswith('M') or r['method'] in {'Fixed_A1','Fixed_A4','Fixed_A7','FoldBestStatic','Oracle','ExpectedRandom'}]
    primary_b=[r for r in b if r['budget_cap']==50 and r['penalty']==.05 and (r['method'].startswith('M') or r['method'] in {'Fixed_A4','FoldBestStatic','Oracle'})]
    atable=[]
    for r in learned_a:
        s=next((s for s in stats if s['phase']=='r2a' and s['method']==r['method'] and s['baseline']=='Fixed_A4'),None)
        atable.append(dict(method=r['method'],ndcg=r['ndcg_at_10'],recall=r['recall_at_10'],mrr=r['mrr_at_10'],mean_pairs=r['mean_ce_pairs'],
            delta_anchor=r['delta_vs_anchor10'],CI95=f"[{s['ci95_low']:.6f},{s['ci95_high']:.6f}]" if s else '',Holm_p=s['holm_p'] if s else ''))
    folder=io.OUT/'reports'; folder.mkdir(exist_ok=True)
    lines=['# PoolAdapt Router R2A + R2B — exploratory learnability campaign','',
        f"R2A: **{acceptance['R2A']}**. R2B: **{acceptance['R2B']}**. Primary method remains M2_FULL nested Ridge. No R3, final all-647 fit, registration, activation or deployment.",
        '', '## Execution and resources','',
        '647 TRAIN queries receive exactly one held-out outer-fold prediction per trained method/action/condition. Action labels for each query remain together. R1 action definitions, outcomes, raw matrices, selected IDs, reports, source and frozen hashes remain unchanged. No CE cache/qrels or query text was semantically loaded; supervision/evaluation comes only from R1 metrics. No candidate selection, retrieval, embedding or CE inference was rerun. Historical CE provenance stays OBSERVED_ONLY.',
        '', 'Reused12 historical numeric features and derived4 compact pre-CE structural features: retained dual-retriever fraction and three size10 selection-set Jaccards. F_QUERY4, F_POOL12, F_FULL16, F_FULL_NO_DIVERSITY12. Sparse-dense agreement was omitted because it is an exact complement of disagreement. Entity count is unavailable; no query text was opened to invent token-ratio features. Feature contract records definitions and missingness. Cached overlap computation is cheap, but production must execute the deterministic candidate selectors before routing; this creates overhead and limits the single-pass aspiration. Diversity ablation isolates that requirement.',
        '',f"Feature assembly: {feature_info}. Measured campaign runtime and sampled process memory: {runtime}.",
        '', 'Ridge used alpha[0.1,1,10,100,1000] selected by three inner query-group folds using routed nDCG for R2A and reward at cap50/lambda0.05 for R2B. Each outer/inner fit has its own median imputer and scaler. The existing compatible TRAIN-filtered legacy full/repeat0 fold declaration was preferred; inspect fold_assignments.csv and input_manifest.json for the actual choice. Historical selected hyperparameters/outcomes were not read as model inputs. No stricter duplicate-text grouping declaration was available; text duplicates were not independently checked.',
        '', 'M4 uses the32/16 ReLU network, dropout0.1, AdamW, soft cross-entropy, T0.1 and inner-only early stopping, then reinitializes and fits all outer-training rows for the selected epoch. M5_HARD uses the same training budget with one-hot reward winners. R2B soft/hard models are separate joint/budget models for cap50/lambda0.05 only; logits are routing probabilities after softmax, never calibrated quality. Ridge fits quality once per outer fold and applies all15 frozen cap/lambda conditions. M5_GAIN predicts relative gains versus exact zero Anchor10 only in R2A. M3 LightGBM code is implemented but its dependency is absent, so both QUERY/FULL variants are explicitly BLOCKED_DEPENDENCY_LIGHTGBM; no substitute or installation was used.',
        '', '## R2A observed OOF results','',markdown_table(atable,['method','ndcg','recall','mrr','mean_pairs','delta_anchor','CI95','Holm_p']),
        '', 'Primary baseline is locked Anchor10; all learned R2A decisions use exactly10 pairs. Oracle is a nondeployable observed-outcome upper bound. Negative recovery is retained. Confidence intervals for secondary methods are descriptive; only C1/C2 belong to the primary family.',
        '', '## R2B primary operating condition','',markdown_table(primary_b,['family','method','budget_cap','penalty','ndcg_at_10','mean_ce_pairs','mean_reward','ce_reduction','oracle_regret']),
        '', 'Other cap/lambda conditions are frozen sensitivity analyses in lambda_sensitivity.csv, not selected operating points. Equal caps do not imply equal realized cost. Budget-only regressors are independently inner-tuned with the same features, folds, family and alpha search budget. Fixed-policy matched-cost references randomize independently of each query among adjacent predeclared Prefix or Anchor cost knots, using only Router mean realized K for their mixture weights. No per-query qrels/Oracle choices enter these reference mixtures. Exact expected quality/cost are in cost_matched_comparison.csv; randomized references are not learned policies.',
        '', '## Prespecified uncertainty','',markdown_table([r for r in stats if r['primary']],['comparison','metric','difference','ci95_low','ci95_high','raw_p','holm_p']),
        '', '10,000 paired query bootstraps and10,000 two-sided paired sign-randomization draws, seed5401, +1 p correction, Holm across C1–C4. Randomization relies on sign exchangeability/symmetry under the null. Bootstrap treats saved OOF predictions as fixed; it does not refit models or fully account for overlapping training sets. All findings are exploratory, not independent confirmation. Practical nDCG delta0.005 is applied only to R2A quality, never imported as a reward threshold.',
        '', '## Diagnostics and interpretation','']
    primary_a=next(r for r in a if r['method']=='M2_FULL'); query_a=next(r for r in a if r['method']=='M1_QUERY')
    full_b=next(r for r in primary_b if r['method']=='M2_FULL' and r['family']=='joint')
    soft_a=next(r for r in a if r['method']=='M4_SOFT'); hard_a=next(r for r in a if r['method']=='M5_HARD')
    comp=next(r for r in result['budget_comparisons'] if r['model']=='M2_FULL' and r['budget_cap']==50 and r['penalty']==.05)
    lines.extend([f"- Pool contribution: R2A M2−M1 quality{primary_a['ndcg_at_10']-query_a['ndcg_at_10']:+.6f}; C2 CI/test above determines evidence, not the point estimate alone.",
        f"- Soft supervision: R2A soft−hard quality{soft_a['ndcg_at_10']-hard_a['ndcg_at_10']:+.6f}. Secondary_A_soft_hard and secondary_B_soft_hard report uncertainty; no posthoc method promotion.",
        f"- Joint versus budget-only primary Ridge: quality delta{comp['quality_difference']:+.6f}, mean CE delta{comp['cost_difference']:+.6f}, reward delta{comp['reward_difference']:+.6f}. These realized costs are {'equal' if comp['matched_realized_cost'] else 'different'}.",
        f"- Primary R2A maximum action concentration{primary_a['max_action_share']:.2%}; quality Oracle recovery{primary_a['oracle_recovery']:.2%}.",
        f"- Primary R2B maximum action concentration{full_b['max_action_share']:.2%}; reward Oracle recovery{full_b['oracle_recovery']:.2%}; mean Oracle regret{full_b['oracle_regret']:.6f}.",
        f"- Best observed exploratory models: R2A{acceptance['best_observed_exploratory_R2A']}, R2B{acceptance['best_observed_exploratory_R2B']}; these do not replace M2 as primary.",
        '', 'switch_diagnostics.csv reports useful, neutral, harmful changes, missed benefits and switches when Anchor was already optimal. learning_diagnostics.csv reports centered action-difference errors, entropy/uniformity and cost allocation; per_action_prediction_error.csv separates absolute-quality/gain prediction error and variance. fold_variation.csv discloses fold stability/concentration. Raw routing_decisions.csv records exact held-out actions, metrics, costs and regret. The majority-tie/sparse-utility issue from2C persists: accurate absolute difficulty prediction alone cannot establish accurate between-action choice. R1 Oracle headroom is not evidence that a predictor can recover it.',
        '', f"R3 candidate under the frozen primary gates: {acceptance['R3_candidate']}. R2A advancement requires C1 Holm<0.05 and lower CI>0.005. R2B requires both C3/C4 Holm<0.05 and lower reward CIs>0 with no violations. Otherwise follow the separate LIMITED_LEARNABILITY/INCONCLUSIVE rules. An interesting secondary point estimate motivates a separately frozen study, not a rewritten primary method. No R3 was started.",
        '', '## Limitations and preservation','',*['- '+x for x in acceptance['limitations']],
        '', 'The process samples RSS rather than system peak committed memory. CPU inference timings are batch amortized and exclude the cached feature assembly/selection cost; no CE/GPU/Modal latency claim is made. Static expected random policy is an analytical uniform feasible-action expectation, so it needs no random draws; all learning/CV seeds are5401-based.',
        '', 'All existing sources and R1 outputs were verified byte-identical; branch/HEAD/index and pre-existing changes were preserved. New files are isolated to the Router source directory and results/pooladapt_router/r2. The R1 legacy verify script scans all current source descendants, so newly added R2 files expand its set; R2 verifies the exact source list in the frozen R1 manifest without editing or weakening that historical manifest. R1 regression tests are run with a new R2 JUnit destination.',
        '', '## Preserved amendments','',
        'Amendment1 corrected only an exact floating-point equality in a synthetic test before real TRAIN fitting; its original failure/source/freeze are archived. Amendment2 moved overlapping figure labels to a legend and disclosed the plotted quality/cost window; reporting only, with no changed predictions, statistics, policies or model fits. Earlier source, figure, reports and manifests are retained under shared/amendments/.',
        '', '## Reproduction','', 'See reproduction_commands.md, shared/protocol_freeze.json, shared/input_manifest.json, shared/model_configurations.json and manifest.json. Exact new-file inventory is created_files.txt. Models are fold-specific trusted local research artifacts only. Do not unpickle untrusted checkpoints. No model was fit on all647 rows.'])
    (folder/'r2_report_en.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    vi=['# PoolAdapt Router R2A + R2B — báo cáo nghiên cứu','',
        f"Kết luận riêng: R2A **{acceptance['R2A']}**; R2B **{acceptance['R2B']}**. Phương pháp chính giữ nguyên M2_FULL Ridge; không bắt đầu R3.",
        '', '647 truy vấn TRAIN; mỗi truy vấn nhận đúng một dự đoán ngoài fold cho từng mô hình/điều kiện được hỗ trợ. Tái sử dụng kết quả R1 và12 đặc trưng lịch sử; tạo4 đặc trưng cấu trúc nhẹ, tổng16. Không đọc nội dung truy vấn, qrels hoặc điểm CE để tính mới kết quả; không suy luận embedding/CE, không chạy lại chọn ứng viên. Không tính VALIDATION/TEST. Giữ nhãn CE OBSERVED_ONLY.',
        '', 'Ridge chọn alpha bằng3 inner folds theo chất lượng định tuyến (R2A) hoặc reward cap50/lambda0,05 (R2B); outer5 folds dùng chung. Imputer/scaler chỉ fit trên phần huấn luyện tương ứng. Soft MLP dùng cross-entropy với phân phối mục tiêu thực sự, T0,1, dừng sớm chỉ bằng inner data rồi fit lại outer-training theo số epoch đã chọn. Hard MLP là ablation riêng. M5_GAIN dự đoán chênh so Anchor0, không phải chất lượng tuyệt đối. LightGBM chưa cài: ghi rõ BLOCKED_DEPENDENCY, không thay bằng mô hình khác. Soft/hard R2B chỉ chạy điểm vận hành chính.',
        '', '## R2A: chất lượng OOF cùng10 cặp CE','',markdown_table(atable,['method','ndcg','recall','mrr','mean_pairs','delta_anchor','CI95','Holm_p']),
        '', '## R2B: cap50, lambda0,05','',markdown_table(primary_b,['family','method','ndcg_at_10','mean_ce_pairs','mean_reward','ce_reduction','oracle_regret']),
        '', '## Bốn so sánh chính','',markdown_table([r for r in stats if r['primary']],['comparison','difference','ci95_low','ci95_high','raw_p','holm_p']),
        '', 'Bootstrap ghép theo truy vấn10.000 lần và kiểm định đổi dấu10.000 lần, seed5401, hiệu chỉnh+1 và Holm trên C1–C4. CI có điều kiện trên dự đoán OOF đã lưu, không phản ánh đầy đủ biến thiên do huấn luyện lại hoặc các tập train chồng lấn. Đây là TRAIN thăm dò, không phải xác nhận độc lập. Ngưỡng0,005 chỉ áp dụng cho nDCG cùng chi phí, không tự áp vào reward.',
        '', '## Diễn giải','',
        f"Đóng góp pool: M2−M1 R2A={primary_a['ndcg_at_10']-query_a['ndcg_at_10']:+.6f}. Soft−hard R2A={soft_a['ndcg_at_10']-hard_a['ndcg_at_10']:+.6f}. Joint−budget-only Ridge tại điểm chính: reward{comp['reward_difference']:+.6f}, chất lượng{comp['quality_difference']:+.6f}, chi phí{comp['cost_difference']:+.6f} cặp CE/truy vấn. Cùng trần không đồng nghĩa cùng chi phí thực tế.",
        '',f"M2 R2A chọn hành động phổ biến nhất{primary_a['max_action_share']:.2%}; phục hồi dư địa Oracle{primary_a['oracle_recovery']:.2%}. M2 R2B tập trung{full_b['max_action_share']:.2%}; phục hồi dư địa reward{full_b['oracle_recovery']:.2%}. Giá trị âm được giữ nguyên.",
        '',f"Mô hình có điểm thăm dò cao nhất: R2A{acceptance['best_observed_exploratory_R2A']}, R2B{acceptance['best_observed_exploratory_R2B']}. Không thay thế phương pháp chính sau khi xem OOF. Ứng viên R3 theo tiêu chí đã đóng băng: {acceptance['R3_candidate']}.",
        '', 'Các bảng switch, entropy, sai số theo hành động, biến thiên giữa fold, phân bố lựa chọn và regret làm rõ nguyên nhân. Dự đoán đúng độ khó tuyệt đối không đảm bảo dự đoán đúng chênh lệch giữa các hành động. Nhiều truy vấn có chất lượng bằng nhau, tương tự bài học utility thưa2C. Các đặc trưng overlap cần chạy các selector trước CE ở production, làm tăng overhead; ablation bỏ diversity giúp đánh giá phần này.',
        '', 'Đối chiếu cùng chi phí dùng hỗn hợp hai chính sách cố định lân cận đã định trước, độc lập với nội dung/nhãn từng truy vấn; xác suất chỉ phụ thuộc chi phí trung bình thực tế của Router. Không dùng qrels để chọn tham chiếu cho từng truy vấn. Oracle chỉ là cận trên, không phải kết quả triển khai.',
        '', '## Tài nguyên, giới hạn và bảo toàn','',str(runtime),
        '',*['- '+x for x in acceptance['limitations']],
        '', 'Lưu hai sửa đổi có phiên bản: sửa so sánh floating-point tuyệt đối trong test trước khi fit TRAIN; và bố trí chú giải hình để tránh nhãn chồng nhau. Không đổi kết quả, thống kê hoặc mô hình; bản cũ nằm trong shared/amendments/.',
        '', 'Không fit mô hình cuối trên toàn647 truy vấn, không đăng ký/triển khai, không sửa Studio/API/AUTO/S2/S4; không gọi nhà cung cấp bên ngoài. Mã nguồn và đầu ra R1 giữ nguyên byte; branch/HEAD/index và công việc có sẵn được bảo toàn. Lệnh tái lập trong reproduction_commands.md; phiên bản gói và hash trong manifest; danh sách chính xác tệp mới trong created_files.txt. Báo cáo tiếng Anh chứa đầy đủ định nghĩa và giải thích từng bảng.']
    (folder/'r2_report_vi.md').write_text('\n'.join(vi)+'\n',encoding='utf-8')
    executive=['# Tóm tắt điều hành R2','',f"R2A: **{acceptance['R2A']}**. R2B: **{acceptance['R2B']}**.",'',
        f"Hoàn thành OOF trên647 truy vấn TRAIN,16 đặc trưng (12 tái sử dụng +4 suy ra). M2_FULL là phương pháp chính: R2A nDCG{primary_a['ndcg_at_10']:.6f}, chênh Anchor{primary_a['delta_vs_anchor10']:+.6f}, phục hồi Oracle{primary_a['oracle_recovery']:.2%}.",
        '',f"R2B M2 joint: nDCG{full_b['ndcg_at_10']:.6f}, CE trung bình{full_b['mean_ce_pairs']:.3f}, reward{full_b['mean_reward']:.6f}; chênh reward so budget-only{comp['reward_difference']:+.6f}.",
        '',f"Ứng viên được phép đề xuất cho R3 theo tiêu chí chính: {acceptance['R3_candidate']}. Không thực hiện R3. LightGBM thiếu dependency; các mô hình độc lập còn lại hoàn tất. Không xem VALIDATION/TEST, không chạy CE/embedding mới, không deploy.",
        '', 'Khoảng tin cậy và Holm cho bốn so sánh chính ở báo cáo đầy đủ; kết quả TRAIN thăm dò không phải chứng minh tổng quát hóa. Oracle không triển khai được và mô hình có điểm thăm dò cao nhất không tự động được chọn.']
    (folder/'r2_executive_summary_vi.md').write_text('\n'.join(executive)+'\n',encoding='utf-8')
