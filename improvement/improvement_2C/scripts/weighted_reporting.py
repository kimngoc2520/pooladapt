"""Scientific figure and bilingual reports for the one frozen weighted experiment."""
from __future__ import annotations
from pilot_core import *
from weighted_pilot import D,MODELS


def plot_and_report(data: dict[str,Any],resources: dict[str,Any],train_seconds: float) -> None:
    """Render actual fixed-budget results without modifying model or decision settings."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=data['summary'];sm={r['method']:r for r in summary};primary=data['primary'];decision=data['decision']
    fig,axes=plt.subplots(1,2,figsize=(12,5.5));names=[r['method'] for r in summary]
    for i,name in enumerate(names):
        r=sm[name]
        axes[0].scatter(20,r['ndcg_at_10'],marker=['o','v','^','s','D','*','P'][i],color='#176b87' if name.startswith('W-') else '#777777',s=65,label=f"{name}: {r['ndcg_at_10']:.4f}")
    axes[0].set(xlabel='Logical CE pairs / query',ylabel='Mean TRAIN OOF nDCG@10',title='Quality at fixed K=20',xticks=[20],xlim=(18,22));axes[0].legend(frameon=False,fontsize=8,loc='center right')
    differences={r['method_a']:r for r in data['secondary'] if r['method_b']=='FixedPrefix20' and r['metric']=='ndcg_at_10'}
    forest=[n for n in names if n!='FixedPrefix20']
    for i,name in enumerate(forest):
        r=differences[name];v=r['mean_difference']
        axes[1].errorbar(v,i,xerr=[[v-r['ci95_low']],[r['ci95_high']-v]],fmt='o',capsize=3,color='#176b87' if name.startswith('W-') else '#777777')
    axes[1].axvline(0,color='black',linewidth=.8);axes[1].axvline(.005,color='#176b87',linestyle='--',label='Proposed meaningful gain .005')
    axes[1].set(yticks=range(len(forest)),yticklabels=forest,xlabel='Paired delta nDCG@10 vs Prefix-20',ylabel='Policy / reference',title='Marginal 95% paired query-bootstrap CIs');axes[1].invert_yaxis();axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('PoolAdapt 2C.4B: two weighted configurations, 647 TRAIN queries',fontsize=12)
    fig.text(.02,.015,'Source: original and weighted grouped OOF results; 10,000 paired query resamples. All policies cost 20 logical CE pairs.\nRandom is exact uniform expectation; oracle is non-deployable. Fixed-cost comparison does not measure CE latency.',fontsize=8)
    fig.tight_layout(rect=(0,.08,1,.94));fig.savefig(D/'quality_cost.png',dpi=180);plt.close(fig)
    lines=['# 2C.4B weighted utility learning: exploratory TRAIN-only report','',f"Decision: **{decision['decision']}**. Sufficient evidence to advance: **{decision['sufficient_evidence_to_advance']}**.",
        '', '## Frozen design and preflight',
        'Exactly two additional configurations, W-M2 and W-M3, were fit in the original five query-grouped folds. Same 647 TRAIN queries/51,760 signed labels; zero/positive/negative counts 50,219/965/576. Every sample retained, targets unchanged. Objective sample weights 1/5/5 use the original numerical zero tolerance 1e-12. No changes to features, medians/indicators, hyperparameters, seeds, strict prediction>0 single-swap policy or K=20. Each new preprocessing state exactly matches its original unweighted fold. Ten new fold fits only; original OOF models/results reused, no unweighted refit or final full-TRAIN refit.',
        'Preflight verified branch mth/improvement_2C, prior reports/implementation/configurations/manifests, installed LightGBM binary/package versions, original fold/candidate/target alignment, features and shared TRAIN cache/qrel hashes. Feature allowlists exclude IDs, CE, qrels, targets and oracle outcomes. IDs are alignment/grouping only. Selector sees predictions and original ranks/IDs; evaluator uses cached CE/qrels only after choices. Every selected subset preserves ranks 1-19 and exactly 20 unique logical pairs.',
        'Prior 2C results are preserved and checksummed without interpreting VALIDATION outcomes. No parallel Improvement 3 access, VALIDATION evaluation, frozen TEST, FiQA, embedding/CE inference, Kaggle, dependency installation, search, integration or git mutation. This hypothesis was fixed after inspecting 2C.4 and before any weighted fitting.',
        '', '## Actual quality and realized selection']
    for r in summary:
        precision='undefined' if r['positive_selection_precision'] is None else f"{100*r['positive_selection_precision']:.3f}%"
        lines.append(f"- {r['method']}: nDCG@10={r['ndcg_at_10']:.6f}; Recall@10={r['recall_at_10']:.6f}; MRR@10={r['mrr_at_10']:.6f}; swap rate={100*r['swap_rate']:.2f}%; positive precision={precision}; improved/harmed/unchanged={r['improved_queries']}/{r['harmed_queries']}/{r['unchanged_queries']}; mean realized utility/query={r['mean_realized_utility']:+.6f}; zero-utility swaps={r['zero_utility_swaps']}.")
    lines+=['RandomSingleSwap is the exact uniform expectation over 80 replacements per query, not a realized random candidate; its query signs and precision concern expectations. The zero-utility-swap entry for this reference counts zero expected-query utility, not individual realized swaps. Oracle uses true utility and is non-deployable. Mean utility per actual swap is separately recorded in model_comparison.csv; no-swap precision is undefined.', '', '## Exactly three primary comparisons']
    for r in primary:
        lines.append(f"- {r['method_a']} vs {r['method_b']}: delta={r['mean_difference']:+.9f}, CI95% [{r['ci95_low']:+.9f}, {r['ci95_high']:+.9f}], raw sign-flip p={r['permutation_p']:.6f}, Holm p={r['holm_adjusted_p']:.6f}; improved/harmed/unchanged={r['improved_queries']}/{r['harmed_queries']}/{r['unchanged_queries']}.")
    lines+=['10,000 paired query percentile bootstrap and 10,000 two-sided paired sign flips; seed 20261205 and the original SeedSequence child streams. The Holm family is exactly three primary nDCG tests. Secondary metric/other CIs are marginal. Intervals condition on OOF fits and omit refitting uncertainty; overlapping training folds and prior use of TRAIN limit inference. Practical threshold remains 0.005. Meaningful acceptance requires the baseline CI lower bound above 0.005 with Holm p<.05; weighting and pool contributions additionally need positive CIs and Holm p<.05.',
        f"Weighting-quality benefit supported: {decision['weighting_quality_benefit_supported']}. Pool-aware benefit supported: {decision['pool_aware_benefit_supported']}. Recommendation: {decision['recommendation']}.",
        '', '## Useful identification versus unnecessary swaps']
    for name,original in MODELS.items():
        w=sm[name];u=sm[original];fs=[r for r in data['failures'] if r['model']==name]
        lines.append(f"- {name} vs {original}: swap-rate change={100*(w['swap_rate']-u['swap_rate']):+.2f} percentage points; useful selected queries={w['improved_queries']} vs {u['improved_queries']}; harmful selected queries={w['harmed_queries']} vs {u['harmed_queries']}; zero-utility swaps={w['zero_utility_swaps']} vs {u['zero_utility_swaps']}; missed positive-opportunity queries={sum(r['missed_opportunity'] for r in fs)}/37. These counts alone do not establish benefit.")
    lines+=['swap_transition_analysis.csv separates added, ceased, changed-candidate and unchanged decisions, including actual gain/harm relative to the original policy. failure_analysis.csv records each query and judgment status. Zero measured utility does not prove irrelevance or no semantic effect: qrels are incomplete and positive-only; UNJUDGED is not negative. CE provenance remains OBSERVED_ONLY. Low overall MAE does not establish effective selection.']
    for r in data['diagnostics']:
        if r['true_sign']=='all':lines.append(f"- {r['model']}: MAE={r['mae']:.6f} vs always-zero MAE={r['zero_predictor_mae']:.6f}; prediction mean={r['prediction_mean']:+.6f}, SD={r['prediction_std']:.6f}, P05/P95={r['prediction_q05']:+.6f}/{r['prediction_q95']:+.6f}; candidate positive-prediction rate={100*r['positive_prediction_rate']:.2f}%.")
    lines+=['Separate positive/negative/zero-target prediction diagnostics expose the dominance of 97.02% zero labels. Weighting changes objective contribution, not label frequencies. New mask-matched random expectations are descriptive controls outside the primary family.', '', '## Runtime, reproducibility and next step']
    for r in data['overhead']:lines.append(f"- {r['model']}: selector-only mean/P50/P95={r['selector_only_mean_ms']:.3f}/{r['selector_only_p50_ms']:.3f}/{r['selector_only_p95_ms']:.3f} ms; with full-schema feature construction mean/P95={r['combined_full_schema_mean_ms']:.3f}/{r['combined_full_schema_p95_ms']:.3f} ms.")
    lines.append(f"Measured computation wall={resources['wall_seconds']:.3f}s, CPU={resources['cpu_seconds']:.3f}s, peak sampled RSS={resources['peak_sampled_rss_bytes']/1024**2:.2f}MiB. Training phase={train_seconds:.3f}s; cached selected-ranking/metric reconstruction={data['cached_seconds']:.3f}s. RSS sampling interval 10ms; excludes interpreter/package startup, authoring and final report rendering. Full-schema construction is shared and overstates the minimum candidate-only cost. Historical overhead is not a controlled run-to-run comparison. No actual CE inference or end-to-end RAG latency was measured.")
    lines+=['All quality-cost points use 20 logical pairs and show quality at fixed cost, not a cost sweep or measured speedup. Exact source/config/input/output hashes and versions are in manifest.json, with prior preservation hashes in protocol_freeze.json. Reproduce from the 2C worktree using the existing report Python: `python -B improvement/improvement_2C/scripts/weighted_pilot.py`. The runner refuses another fit after implementation freeze/OOF output exists. No dependencies are installed automatically.',
        'This follow-up remains exploratory because it was designed after 2C.4. No alternative weight, threshold or model/feature search followed outcomes. Independent VALIDATION evaluation requires a separately authorized frozen policy. Preserve the actual result; STOP after 2C.4B.']
    (D/'report_en.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    p=primary[0];w=sm['W-M3'];u=sm['M3']
    vi=f'''# 2C.4B — Học utility có trọng số

Kết luận: **{decision['decision']}**. Đủ bằng chứng để tiếp tục: **{decision['sufficient_evidence_to_advance']}**. Chỉ huấn luyện W-M2/W-M3 trong đúng 5 fold TRAIN; giữ nguyên 647 truy vấn, 51.760 nhãn, đặc trưng, tiền xử lý, tham số, seed và chính sách thay một ứng viên K=20. Trọng số nhãn bằng không=1; dương/âm=5 với dung sai 1e-12. Giữ mọi mẫu và mục tiêu gốc; không tìm trọng số hoặc ngưỡng khác.

W-M3 nDCG@10={w['ndcg_at_10']:.6f}; Prefix-20={sm['FixedPrefix20']['ndcg_at_10']:.6f}; chênh lệch={p['mean_difference']:+.6f}, CI95% [{p['ci95_low']:+.6f}, {p['ci95_high']:+.6f}], p Holm={p['holm_adjusted_p']:.6f}. Ngưỡng thực tiễn 0,005. Bằng chứng trọng số cải thiện chất lượng so với M3: {decision['weighting_quality_benefit_supported']}; lợi ích pool-aware so với W-M2: {decision['pool_aware_benefit_supported']}.

Tỷ lệ thay W-M3={100*w['swap_rate']:.2f}% so với M3={100*u['swap_rate']:.2f}%; số truy vấn cải thiện/gây hại/không đổi={w['improved_queries']}/{w['harmed_queries']}/{w['unchanged_queries']}; số phép thay có utility bằng không={w['zero_utility_swaps']}. Độ chính xác chọn utility dương={w['positive_selection_precision']}. CSV tách quyết định thêm/bỏ/đổi ứng viên và MAE theo dấu nhãn so với dự đoán luôn bằng không; MAE thấp hoặc nhiều phép thay không chứng minh hiệu quả lựa chọn.

Đúng 3 so sánh nDCG chính với 10.000 bootstrap truy vấn cặp đôi và hiệu chỉnh Holm. Qrels không đầy đủ; UNJUDGED không phải nhãn âm, CE vẫn OBSERVED_ONLY. Tất cả tập chọn có 20 cặp CE logic; không đo suy luận CE mới. CPU={resources['cpu_seconds']:.3f}s; RSS cực đại lấy mẫu={resources['peak_sampled_rss_bytes']/1024**2:.2f}MiB; không gồm khởi động thư viện.

Khuyến nghị: {decision['recommendation']}. Kết quả vẫn mang tính thăm dò do thiết kế sau 2C.4. Không đánh giá VALIDATION/TEST, không cài phụ thuộc, không sửa kết quả cũ hoặc truy cập worktree Improvement 3, không commit/push/merge hay tích hợp. Dừng tại 2C.4B.
'''
    (D/'report_vi.md').write_text(vi,encoding='utf-8')
