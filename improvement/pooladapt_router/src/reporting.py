"""Publication figures and bilingual local research reports from R1 tables."""
from __future__ import annotations
from typing import Any
import numpy as np
from .io import ROOT, OUT, BASE, rows, read_json


def figures() -> None:
    """Render seven honest, labeled PDF/PNG figures without inference."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':220,'pdf.fonttype':42})
    folder=OUT/'figures'; folder.mkdir(exist_ok=True)
    summary=list(rows(OUT/'strategy_summary.csv')); same=list(rows(OUT/'same_budget_headroom.csv'))
    oracle=list(rows(OUT/'oracle_summary.csv')); boot=list(rows(OUT/'bootstrap_results.csv'))
    def save(fig: Any,name: str) -> None:
        fig.text(.01,.005,'SciFact TRAIN647 · cached CE replay · exploratory Oracle bounds are not deployable performance',fontsize=7)
        fig.tight_layout(rect=(0,.035,1,1))
        for extension in ('png','pdf'):
            fig.savefig(folder/f'{name}.{extension}')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for policy,marker in [('skip','s'),('prefix','o'),('anchor','^'),('coverage','D'),('full','x')]:
        r=[s for s in summary if s['policy']==policy]
        ax.plot([float(s['logical_ce_pairs']) for s in r],[float(s['ndcg_at_10']) for s in r],marker=marker,label=policy)
    ax.set(xlim=(-2,103),ylim=(0,1),xlabel='Logical CE pairs / query',ylabel='Mean nDCG@10',title='Strategy quality versus logical CE cost'); ax.legend()
    save(fig,'01_strategy_quality_cost')
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
    for ax,cap in zip(axes,(10,20,50)):
        for method in ('best_static','oracle_budget_only','oracle_joint'):
            r=[x for x in oracle if int(x['budget_cap'])==cap and x['method']==method]
            ax.plot([float(x['penalty']) for x in r],[float(x['reward']) for x in r],marker='o',label=method)
        ax.set(title=f'Cap {cap} pairs',xlabel='Penalty lambda (reward / normalized cost)',ylim=(0,1))
    axes[0].set_ylabel('Mean quality − lambda × K/100'); axes[-1].legend(fontsize=8)
    save(fig,'02_oracle_static_reward')
    fig,ax=plt.subplots(figsize=(6,4))
    ci=[next(b for b in boot if b['comparison']=='same_budget' and int(b['budget'])==int(r['budget'])) for r in same]
    point=np.array([float(r['headroom']) for r in same]); low=np.array([float(r['ci95_low']) for r in ci]); high=np.array([float(r['ci95_high']) for r in ci])
    ax.errorbar([10,20,50],point,yerr=[point-low,high-point],fmt='o',capsize=4,label='Oracle − refitted best static; 95% paired CI')
    ax.axhline(.005,linestyle='--',color='gray',label='Practical delta = 0.005')
    ax.set(xlabel='Fixed CE pairs / query',ylabel='Mean nDCG@10 headroom',title='Same-budget selector headroom',ylim=(0,max(high)*1.2)); ax.legend(fontsize=8)
    save(fig,'03_same_budget_headroom')
    win=list(rows(OUT/'winning_actions.csv')); fig,ax=plt.subplots(figsize=(8,4))
    x=np.arange(10); width=.25
    for j,cap in enumerate((10,20,50)):
        r=[r for r in win if int(r['budget_cap'])==cap and float(r['penalty'])==0]
        ax.bar(x+(j-1)*width,[float(r['fraction']) for r in r],width,label=f'cap {cap}')
    ax.set(xticks=x,xticklabels=[f'A{i}' for i in range(10)],ylabel='Fraction of TRAIN queries',xlabel='Oracle action ID (lambda = 0)',title='Winning action distribution',ylim=(0,1)); ax.legend()
    save(fig,'04_winning_actions')
    margins=list(rows(OUT/'reward_margins.csv')); fig,ax=plt.subplots(figsize=(7,4))
    for penalty in (0,.05,.1):
        v=[float(r['top1_top2_reward_margin']) for r in margins if int(r['budget_cap'])==50 and float(r['penalty'])==penalty]
        ax.hist(v,bins=np.linspace(0,1,41),histtype='step',label=f'lambda={penalty}')
    ax.set(xlabel='Top1 − top2 reward (cap50)',ylabel='TRAIN query count',title='Reward margin distribution'); ax.legend()
    save(fig,'05_reward_margins')
    overlap=list(rows(OUT/'selection_overlap.csv')); matrix=np.array([float(r['mean_jaccard']) for r in overlap]).reshape(9,9)
    fig,ax=plt.subplots(figsize=(6.5,5.5)); im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
    labels=[f'A{i}' for i in range(1,10)]; ax.set(xticks=range(9),yticks=range(9),xticklabels=labels,yticklabels=labels,
       xlabel='Selection action',ylabel='Selection action',title='Mean selected-ID Jaccard overlap'); fig.colorbar(im,ax=ax,label='Intersection / union (mean across queries)')
    save(fig,'06_selection_overlap')
    fig,ax=plt.subplots(figsize=(7,4))
    for cap in (10,20,50):
        r=[x for x in boot if x['comparison']=='oracle_minus_refitted_static_reward' and int(x['budget'])==cap]
        p=np.array([float(x['point']) for x in r]); l=np.array([float(x['ci95_low']) for x in r]); h=np.array([float(x['ci95_high']) for x in r])
        ax.errorbar([float(x['penalty']) for x in r],p,yerr=[p-l,h-p],marker='o',capsize=2,label=f'cap {cap}')
    ax.set(xlabel='Penalty lambda (reward / normalized cost)',ylabel='Mean Oracle − best static reward',title='Lambda sensitivity with 95% paired bootstrap CIs',ylim=(0,None)); ax.legend()
    save(fig,'07_lambda_sensitivity')


def reports(analysis: dict[str,Any], telemetry: dict[str,Any]) -> None:
    """Write self-contained English and Vietnamese local reports with exact inventories."""
    d=analysis['decision']; summary=list(rows(OUT/'strategy_summary.csv'))
    frozen=read_json(OUT/'protocol_freeze.json')
    lines=['# PoolAdapt Router — Phase R1 exploratory feasibility','',
      f"Decision: **{d['classification']}**. Evaluated647 TRAIN queries, 6,470 Router outcomes and647 separate Full100 references. No model training or inference. Validation outcomes0; TEST access0.",
      '', '## Resources and provenance','',
      'Reused Phase2 candidate ranks/scores (64,700 TRAIN rows), four usable query features and nine pool aggregates, frozen seed42 split IDs, physical TRAIN qrels, 2B pointwise CE cache, historical TRAIN prefix/full predictions and canonical nDCG. Features are inventoried for future prediction, not fitted. The policy projection uses only ID mapping, RRF rank/score and source ranks. Candidate IDs identify documents; they are not proposed learned predictors.',
      '', 'The imported AG5.3B SciFact5183×384 embeddings were memory-mapped and verified by corpus/order/model/preprocessing and file hashes, finite values and unit norms. Derived only 100×100 similarities, selections, replay metrics, rewards, soft targets, Oracle/LP bounds and statistical summaries. No BM25 rebuild or embedding/CE inference.',
      '', 'CE provenance remains **OBSERVED_ONLY**. Source fingerprints and all64,700 mappings are checked; historical activation is unavailable and original defaults/truncation and baseline revision are not fully pinned. Imported GPU embeddings are not asserted bitwise identical to historical dense retrieval. Recorded local dense revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41; CE revision233902d25c440f23af6f7d6e94d2946bac0bee0a.',
      '', 'Missing/nonblocking: original complete retriever union lists, independent CE lineage, lexical query-term vectors and local raw2C outputs. None requires inference for R1. The mixed queries.jsonl file was never opened. Coverage uses semantic facets, not query terms.',
      '', 'Actual producer inspection found `rank_correlation_union` computed over the original source-list intersection before pool truncation; this is not necessarily reconstructible from retained candidates. `top20_overlap` also uses full source lists. Sparse–dense disagreement uses retained common candidates; lexical redundancy is token Jaccard, not cosine. Similar names are not equated.',
      '', '## Frozen policies and correctness','',
      'See configuration, strategy_definitions.json and source for the exact action mapping, parameters and fallbacks. The two source-best retained anchors are forced, then equal-weight RRF/anchor similarity ranks the rest. Semantic Coverage greedily maximizes retrieval-weighted facility coverage of nonnegative cosine. It reuses PACE-EF RRF normalization and its marginal maximum-coverage form but is not faithful PACE, SPLADE or soft-anchor reproduction. All definitions were fixed before aggregate outcomes.',
      '', f"Protocol freeze timestamp: {frozen['frozen_at_utc']}. Configuration SHA256: `{frozen['config_sha256']}`. See protocol_freeze.json for all source/input hashes. TRAIN-only exact historical top10 and canonical nDCG parity must pass for prefix10/20/50 and Full100 before analysis; see baseline_parity.json.",
      '', 'Project metrics use linear-gain nDCG@10 with all positive TRAIN qrels in the ideal denominator; recall/MRR use positive IDs. Unjudged is scored zero without claiming nonrelevance. A reranked result contains selected IDs only, ordered by descending raw cached CE, original RRF rank, string ID. Skip uses RRF. Full100 is not a Router action.',
      '', '## Strategy outcomes','']
    for s in summary:
        lines.append(f"- {s['action_id']} ({s['policy']}, K{s['logical_ce_pairs']}): nDCG {float(s['ndcg_at_10']):.6f}; Recall {float(s['recall_at_10']):.6f}; MRR {float(s['mrr_at_10']):.6f}; selection p50/p95 {float(s['selection_p50_ms']):.3f}/{float(s['selection_p95_ms']):.3f} ms.")
    lines.extend(['','## Same-budget quality and uncertainty',''])
    for r in analysis['same']:
        b=next(b for b in analysis['bootstrap'] if b['comparison']=='same_budget' and b['budget']==r['budget'])
        lines.append(f"- K{r['budget']}: best static {r['best_static_action']} quality{r['best_static_quality']:.6f}; selection Oracle{r['oracle_quality']:.6f}; headroom{r['headroom']:.6f}, 95% CI[{b['ci95_low']:.6f}, {b['ci95_high']:.6f}]. Selector helps Prefix by>0.005 for{r['selector_helps_prefix_fraction']:.2%} of queries; useful actions{r['useful_action_count']}.")
    lines.extend(['','## Joint routing versus budget-only routing','',
      'The following lambda0 values are descriptive; all five fixed penalties and three caps are in oracle_summary.csv. Static action choice is recomputed inside every bootstrap resample. Equal maximum budgets do not imply equal realized cost.'])
    for cap in (10,20,50):
        r=[x for x in analysis['oracle'] if x['budget_cap']==cap and x['penalty']==0]
        for x in r:
            lines.append(f"- Cap{cap}, {x['method']} {x['static_action']}: quality{x['quality']:.6f}, mean pairs{x['mean_ce_pairs']:.3f}, reward{x['reward']:.6f}.")
        b=next(b for b in analysis['bootstrap'] if b['comparison']=='oracle_minus_refitted_static_reward' and b['budget']==cap and b['penalty']==0)
        lines.append(f"  Oracle reward headroom{b['point']:.6f}, 95% CI[{b['ci95_low']:.6f}, {b['ci95_high']:.6f}]. This is reward, so the nDCG delta threshold is not automatically applied.")
    lines.extend(['','Matched-cost supplemental comparisons use fractional multiple-choice LP bounds at the same mean-cost ceiling, set by each budget-only lambda-Oracle. Both action families can reoptimize. Actual costs and fractional variable counts are disclosed. These are randomized-mixture bounds, not executable routing results; no LP CIs are claimed. Same-K headroom is the primary exact matched-cost comparison.'])
    for x in analysis['matched']:
        if x['penalty']==0:
            lines.append(f"- Cap{x['budget_cap']}: common mean ceiling{x['mean_pairs_ceiling']:.3f}; LP joint-minus-budget quality{x['quality_gap']:.6f}; actual pairs{x['joint_actual_pairs']:.3f}/{x['budget_only_actual_pairs']:.3f}.")
    lines.extend(['','## Supervision feasibility',''])
    for x in analysis['diagnostics']:
        if x['context']=='all' and not x['action_id']:
            lines.append(f"- {x['metric']}: {x['value']:.6f}.")
    lines.extend(['','Full tie fractions, winning-action concentration, top1/top2 margins, per-query quality deltas, positive/negative/zero changes versus Prefix, document diversity, quality-redundancy pairs and selected-ID overlap are saved. Cost penalties alone can separate equal-quality actions, so reward diversity is not counted as quality diversity. A0 duplicates skipped-quality outcomes at zero cost where reranking does not help. There are647 independent query units, not6,470 independent training observations.',
      '', '## Interpretation and Phase R2','',d['r2_recommendation'],
      '', 'Improvement2A warns that larger budgets and allocation accuracy do not guarantee realized quality gains; R1 therefore separates quality, cost and reward and compares same-K policies. Improvement2C warns of sparse useful swaps and inconclusive learned-selector gains despite Oracle opportunity. R1 explicitly reports zero/tie prevalence and support; it does not reverse prior conclusions. Oracle headroom is an observed-outcome upper bound, never deployable performance or evidence of predictability.',
      '', 'The predeclared delta0.005 applies to matched-cost nDCG. PROMISING requires a same-K lower95% bound above delta, at least5% improved-over-Prefix queries and at least2 useful winning actions with1% support; LIMITED_HEADROOM requires all same-K upper bounds below delta; otherwise INCONCLUSIVE. Interpret all intervals as exploratory conditional TRAIN estimates, with no multiplicity-adjusted confirmation. Incomplete SciFact qrels, historical provenance limitations, small independent cohort and policy-specific Oracle bounds limit generalization.',
      '',d['training_compute_estimate'],
      '', 'Selection timing includes shared similarity preparation and a full policy order, conservatively attributed to every K; measured CPU timing is not production latency. Cached replay runtime is not GPU CE latency. '+str(telemetry),
      '', '## Reproduction and file inventory','',
      'Use the exact commands in README.md. The default output is guarded against overwrite; reproduce into a fresh `--output-dir` using the frozen inputs and sources. Package versions, interpreter, hardware and command are in manifest.json. Seven figures are available as PNG and vector PDF. `created_files.txt` is the exact created-file inventory; no pre-existing file was modified. `preservation_checks.json` compares original changed/untracked source hashes, index identity, branch, HEAD and input hashes. No commit, push, deploy, other-worktree operation or Studio modification was performed.'])
    (OUT/'r1_report_en.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    vi=['# PoolAdapt Router — Báo cáo khả thi R1','',
        f"Kết luận thăm dò: **{d['classification']}**. Đã đánh giá647 truy vấn TRAIN, 6.470 kết quả hành động và647 tham chiếu Full100. Không huấn luyện, không suy luận mô hình mới; không tính kết quả VALIDATION và không truy cập TEST.",
        '', '## Tài nguyên và tái sử dụng','',
        'Tái sử dụng64.700 dòng ứng viên TRAIN, đặc trưng truy vấn/pool Phase2, phân chia647/162 với seed42, qrels TRAIN riêng, bộ đệm CE2B, dự đoán Prefix/Full TRAIN và bảng chuẩn2A. Embedding tài liệu5183×384 nhập từ AG5.3B được kiểm tra checksum, thứ tự ID, chuẩn hóa, revision và ánh xạ. Đặc trưng lịch sử chỉ được kiểm kê, không huấn luyện. Chỉ tạo mới độ tương đồng, tập chọn, kết quả replay, phần thưởng, soft target và thống kê.',
        '', 'Giữ nguyên nhãn nguồn gốc CE **OBSERVED_ONLY**. Kiểm tra tính nhất quán không chứng minh đầy đủ nguồn gốc mô hình lịch sử. Không khẳng định embedding GPU mới giống bit với truy xuất CPU cũ. Thiếu không gây chặn: danh sách đầy đủ của hai bộ truy xuất, lineage CE độc lập, vector từ vựng truy vấn và đầu ra2C thô tại checkout này. Không mở queries.jsonl chứa cả TRAIN/TEST; không xây BM25 hoặc tạo lại embedding.',
        '', '## Phương pháp','',
        'Đóng băng cấu hình, mã nguồn và hash đầu vào trước khi tính kết quả. Anchor giữ ứng viên đứng đầu của từng bộ truy xuất rồi kết hợp đều điểm RRF chuẩn hóa và cosine không âm tới anchor. Coverage dùng tham lam facility-location trên độ tương đồng embedding không âm, có trọng số RRF. Đây là thích nghi ngữ nghĩa, không phải tái lập PACE nguyên bản hoặc phủ từ truy vấn. Chính sách không nhận CE/qrels. Tất cả tập chọn được tạo trước khi đọc điểm CE và nhãn TRAIN.',
        '', 'Khớp chính xác top10 lịch sử và nDCG chuẩn cho Prefix10/20/50, Full100 là điều kiện bắt buộc. nDCG dùng gain tuyến tính theo mã nguồn dự án; recall/MRR chỉ tính tài liệu có qrel dương. Thiếu đánh giá được tính0 trong metric, không được diễn giải là nhãn không liên quan.',
        '', '## Dư địa chọn ở cùng chi phí và khoảng tin cậy','']
    for r in analysis['same']:
        b=next(b for b in analysis['bootstrap'] if b['comparison']=='same_budget' and b['budget']==r['budget'])
        vi.append(f"- K{r['budget']}: chiến lược cố định tốt nhất{r['best_static_action']}; nDCG{r['best_static_quality']:.6f}; Oracle{r['oracle_quality']:.6f}; chênh{r['headroom']:.6f}, CI95%[{b['ci95_low']:.6f}, {b['ci95_high']:.6f}]; cải thiện Prefix>0,005 ở{r['selector_helps_prefix_fraction']:.2%} truy vấn.")
    vi.extend(['','## Router kết hợp và định tuyến ngân sách',''])
    for cap in (10,20,50):
        for r in analysis['oracle']:
            if r['budget_cap']==cap and r['penalty']==0:
                vi.append(f"- Trần{cap}, {r['method']} {r['static_action']}: nDCG{r['quality']:.6f}; CE trung bình{r['mean_ce_pairs']:.3f}; reward{r['reward']:.6f}.")
    vi.extend(['','Phần thưởng Q−lambda×K/100 được lưu cho lambda0/0,01/0,025/0,05/0,10; mask ngân sách10/20/50 độc lập. Softmax ổn định T0,1 giữ mọi truy vấn, kể cả reward không dương. Bootstrap ghép theo truy vấn10.000 lần, seed20261219, chọn lại chiến lược cố định trong mỗi mẫu; bảng bootstrap_results.csv chứa điểm và CI95%. Không áp ngưỡng nDCG0,005 máy móc cho reward.',
        '', 'Oracle ngân sách và Oracle kết hợp phải báo cả chất lượng lẫn CE thực tế: cùng trần không có nghĩa cùng chi phí trung bình. So sánh LP bổ sung dùng cùng trần chi phí trung bình, cho phép hỗn hợp phân số; đây là cận trên không triển khai được và không có CI bootstrap. So sánh cùng K là bằng chứng chính về chất lượng ở cùng chi phí.',
        '', '## Giám sát, giới hạn và R2',''])
    for x in analysis['diagnostics']:
        if x['context']=='all' and not x['action_id']:
            vi.append(f"- {x['metric']}: {x['value']:.6f}.")
    vi.extend(['','Các bảng kèm theo ghi phân bố hành động thắng, tie/margin, thay đổi dương/âm/0 so Prefix, trùng lặp chất lượng, đa dạng ID và Jaccard tập chọn. Reward khác do phạt chi phí không đồng nghĩa chất lượng khác.647 truy vấn mới là đơn vị độc lập;6.470 hành động không tạo thêm6.470 mẫu độc lập.',
        '', 'Bài học2A: tăng K hoặc dự đoán ngân sách chính xác chưa chắc tăng chất lượng; cần kiểm tra chi phí thực tế. Bài học2C: nhãn utility hữu ích thưa và kết quả học chưa kết luận được; Oracle dương không chứng minh khả năng dự đoán. R1 bảo toàn các kết luận trước, không dùng TEST để thiết kế hay chọn tham số.',
        '', 'PROMISING chỉ khi có CI dưới của cùng-K vượt0,005, ít nhất5% truy vấn cải thiện và2 hành động hữu ích có ít nhất1% hỗ trợ. LIMITED_HEADROOM khi mọi CI trên thấp hơn0,005; còn lại INCONCLUSIVE. Đây chỉ là TRAIN thăm dò; qrels không đầy đủ, provenance hạn chế và số truy vấn nhỏ. Oracle không phải kết quả triển khai.',
        '', ('Dư địa đủ để cân nhắc một pilot học CPU có giới hạn với giao thức riêng; chưa chứng minh học được.' if d['classification']=='PROMISING' else 'Chưa nên chuyển sang huấn luyện Router kết hợp; cần giải quyết dư địa cùng chi phí còn nhỏ hoặc chưa chắc chắn.'),
        '', 'Ước lượng lập kế hoạch R2, chưa đo:647 hàng với khoảng13 đặc trưng và10 soft target; mô hình tuyến tính/cây nông1–2 luồng CPU có thể mất vài giây đến vài phút mỗi fit, RAM tăng dưới1GB;5 folds vài phút. Không thực hiện huấn luyện trong R1.',
        '', 'Thời gian chọn là CPU tại máy hiện tại, gồm chuẩn bị similarity dùng chung và thứ tự đầy đủ; không phải latency GPU/CE hoặc production. Số liệu đầy đủ: strategy_summary.csv và manifest.json.',
        '', '## Tái lập và bảo toàn','',
        'Lệnh chính xác trong README.md; dùng thư mục đầu ra mới với --output-dir để không ghi đè. manifest.json ghi phiên bản gói, môi trường và hash; protocol_freeze.json ghi dấu đóng băng. created_files.txt liệt kê chính xác mọi tệp mới. preservation_checks.json kiểm tra branch/HEAD/index, byte mã nguồn có sẵn và đầu vào. Không sửa tệp cũ, Studio, worktree khác; không commit/push/deploy. Bảy hình có cả PNG và PDF. Báo cáo tiếng Anh chứa toàn bộ giá trị, định nghĩa và liên kết đối chiếu.'])
    (OUT/'r1_report_vi.md').write_text('\n'.join(vi)+'\n',encoding='utf-8')
