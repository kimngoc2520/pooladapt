"""Shared documentation-only tables and feature dictionary; reads the saved 2C.5 bundle."""
from __future__ import annotations
import json,csv,math,statistics
from pathlib import Path
from typing import Any
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'improvement/improvement_2C';R=ROOT/'results/improvement_2C';D=R/'2c_5';F=BASE/'docs/final'
B=json.loads((D/'evidence_bundle.json').read_text(encoding='utf-8'))

def write(name: str,text: str) -> None:
    """Write new closure documentation only."""
    (F/name).write_text(text.strip()+'\n',encoding='utf-8')

def fmt(v: Any,n: int=6) -> str:
    if v in ('',None):return '—'
    return f'{float(v):.{n}f}'

def table(headers: list[str],rows: list[list[Any]]) -> str:
    """Render an explicit Markdown table for the user-requested Markdown reports."""
    esc=lambda v:str(v).replace('|','\\|').replace('\n','<br>')
    return '\n'.join(['| '+' | '.join(map(esc,headers))+' |','| '+' | '.join('---' for _ in headers)+' |']+['| '+' | '.join(map(esc,row))+' |' for row in rows])

def link(path: str,label: str|None=None) -> str:
    return f'[{label or path}](../../../../{path})'

def evidence(*paths: str) -> str:
    return '\n\n**Evidence / Bằng chứng:** '+ '; '.join(link(p) for p in paths)+'.\n'

def quality_table(vi: bool=False) -> str:
    return table(['Policy','TRAIN nDCG@10','Recall@10','MRR@10','CE pairs','Swaps','Swap %','Positive precision %'],
        [[r['method'],fmt(r['ndcg_at_10']),fmt(r['recall_at_10']),fmt(r['mrr_at_10']),r['logical_ce_pairs'],r['swap_count'] if r['swap_count'] is not None else 'N/A',fmt(100*r['swap_rate'],2) if r['swap_rate'] is not None else 'N/A',fmt(100*r['positive_precision'],2) if r['positive_precision'] is not None else 'N/A'] for r in B['consolidated']])

def stats_table(phase: str|None=None) -> str:
    return table(['Family','Comparison','Mean Δ nDCG','95% CI','Raw p','Holm p','Improved / harmed / same'],
        [[r['phase'],r['method_a']+' − '+r['method_b'],fmt(r['mean_difference'],9),'['+fmt(r['ci95_low'],9)+', '+fmt(r['ci95_high'],9)+']',fmt(r['permutation_p']),fmt(r['holm_adjusted_p']),'/'.join(r[k] for k in ('improved_queries','harmed_queries','unchanged_queries'))] for r in B['primary'] if phase is None or r['phase']==phase])

def distribution_table(kind: str='all') -> str:
    return table(['Group','n','Positive','Negative','Zero','Mean utility','Median','SD','P01','P99'],
        [[r['group'],r['count'],r['positive'],r['negative'],r['zero'],fmt(r['mean'],9),fmt(r['median']),fmt(r['std_population']),fmt(r['q01']),fmt(r['q99'])] for r in B['distribution'] if r['group_type']==kind])

def swap_table() -> str:
    rows=[]
    for r in B['consolidated']:
        if r['method'] in ('M0','M1','M2','M3','W-M2','W-M3','OracleSingleSwap'):
            neutral=r['swap_count']-r['improved_queries']-r['harmed_queries']
            rows.append([r['method'],r['swap_count'],r['improved_queries'],r['harmed_queries'],neutral,647-r['swap_count'],r['unchanged_queries'],fmt(r['mean_realized_utility'],9)])
    return table(['Policy','Swaps','Useful','Harmful','Neutral swaps','Abstain','Unchanged quality','Mean utility/query'],rows)

def prediction_table() -> str:
    rows=[]
    for r in B['standard_prediction']:
        if r['true_utility_group']=='all':
            groups={x['true_utility_group']:x for x in B['standard_prediction'] if x['model']==r['model']}
            rows.append([r['model'],fmt(r['mae']),fmt(r['zero_predictor_mae']),fmt(groups['positive']['mae']),fmt(groups['negative']['mae']),fmt(groups['zero']['mae']),fmt(r['mean_prediction']),fmt(r['std_prediction']),fmt(100*float(r['positive_prediction_rate']),2)])
    for name in ('W-M2','W-M3'):
        groups={r['true_sign']:r for r in B['weighted_prediction'] if r['model']==name};r=groups['all']
        rows.append([name,fmt(r['mae']),fmt(r['zero_predictor_mae']),fmt(groups['positive']['mae']),fmt(groups['negative']['mae']),fmt(groups['zero']['mae']),fmt(r['prediction_mean']),fmt(r['prediction_std']),fmt(100*float(r['positive_prediction_rate']),2)])
    return table(['Model','MAE all','Zero MAE','MAE positive','MAE negative','MAE zero','Prediction mean','Prediction SD','Candidate pred>0 %'],rows)

def overhead_table() -> str:
    rows=[]
    for r in B['standard_overhead']:
        rows.append([r['model'],fmt(r['selector_only_mean_ms'],3),fmt(r['selector_only_p50_ms'],3),fmt(r['selector_only_p95_ms'],3),fmt(r['with_feature_construction_mean_ms'],3),fmt(r['with_features_p95_ms'],3),'2C.4'])
    for r in B['weighted_overhead']:
        rows.append([r['model'],fmt(r['selector_only_mean_ms'],3),fmt(r['selector_only_p50_ms'],3),fmt(r['selector_only_p95_ms'],3),fmt(r['combined_full_schema_mean_ms'],3),fmt(r['combined_full_schema_p95_ms'],3),'2C.4B'])
    return table(['Model','Selector mean ms','P50 ms','P95 ms','With full features mean ms','With features P95 ms','Run'],rows)

def resources_table() -> str:
    rows=[]
    for name,r in B['resources_early'].items():rows.append([name,fmt(r['wall_seconds'],3),fmt(r['cpu_seconds'],3),fmt(r['peak_sampled_rss_bytes']/1024**2,2),'computation snapshot'])
    for name,key in [('2C.3','training'),('2C.4','evaluation')]:
        r=B['resources_standard'][key];rows.append([name,fmt(r['wall_seconds'],3),fmt(r['cpu_seconds'],3),fmt(r['peak_sampled_rss_bytes']/1024**2,2),'recorded phase boundary'])
    r=B['resources_weighted']['resources'];rows.append(['2C.4B',fmt(r['wall_seconds'],3),fmt(r['cpu_seconds'],3),fmt(r['peak_sampled_rss_bytes']/1024**2,2),'before figure/report rendering'])
    return table(['Phase','Wall s','CPU s','Peak sampled RSS MiB','Scope'],rows)

def training_table() -> str:
    rows=[]
    for name,raw,dim,algorithm,weight in [('M0',1,1,'GBDT','1'),('M1',23,46,'Ridge','1'),('M2',8,16,'GBDT','1'),('M3',23,46,'GBDT','1'),('W-M2',8,16,'GBDT','1 / 5 / 5'),('W-M3',23,46,'GBDT','1 / 5 / 5')]:
        src=B['weighted_fit'] if name.startswith('W-') else B['standard_fit'];sec=sum(float(r['fit_preprocess_seconds']) for r in src if r['model']==name)
        files=[r for r in B['model_files'] if r['model']==name]
        rows.append([name,algorithm,raw,dim,'5 × grouped',weight,fmt(sec,3),len(files),sum(r['bytes'] for r in files)])
    return table(['Model','Learner','Raw features','Transformed','Fold fits','Weights zero / + / −','Σ fit+preprocess s','Model files','Bytes'],rows)

# Definitions: exact code names, formulas, scope, motivations in both languages.
FEATURES=[
('bm25_rank','candidate','r_B(q,d)','candidate_features.csv','ordinal → float64','none','Lexical retriever order','Thứ hạng truy hồi từ vựng'),
('bm25_score','candidate','BM25Okapi score(query, title + text)','candidate_features.csv','real float64','raw','Lexical match strength','Độ khớp từ vựng'),
('dense_rank','candidate','r_D(q,d)','candidate_features.csv','ordinal → float64','none','Semantic retriever order','Thứ hạng truy hồi ngữ nghĩa'),
('dense_score','candidate','L2-normalized document embedding · L2-normalized query embedding','candidate_features.csv','real float64','cosine retrieval score','Semantic match strength','Độ khớp ngữ nghĩa'),
('rrf_rank','candidate','r_RRF(q,d), ranks 21…100 at prediction','candidate_features.csv','ordinal → float64','none','Rank-only reference and candidate position','Tham chiếu chỉ theo hạng và vị trí ứng viên'),
('rrf_score','candidate','sum over present source m of 1/(60+r_m(q,d))','candidate_features.csv','positive real float64','raw RRF fusion','Evidence from both retrieval orders','Tín hiệu kết hợp hai thứ hạng truy hồi'),
('rank_displacement','candidate','abs(r_B-r_D), only when both present','candidate_features.csv','nonnegative real float64','none','Magnitude of sparse/dense disagreement','Độ lớn bất đồng sparse/dense'),
('signed_rank_displacement','candidate','r_B-r_D; positive means Dense ranks better','pilot_core.query_features','signed real float64','none','Direction of source disagreement','Hướng bất đồng giữa hai nguồn'),
('top1_top2_rrf_margin','pool','s_RRF(C1)-s_RRF(C2)','pool_features.csv','real float64','raw difference','Pool head separation','Độ tách biệt đầu nhóm ứng viên'),
('top20_overlap','pool','size(BM25_Top20 ∩ Dense_Top20)/20','pool_features.csv','real float64','divide by 20','Sparse/dense agreement','Mức đồng thuận sparse/dense'),
('rank_correlation_union','pool','Pearson(r_B,r_D) on documents present in both original Top100 lists; computed while iterating their union','pool_features.csv','real float64','Pearson correlation','Global source-rank agreement','Đồng thuận thứ hạng hai nguồn'),
('score_entropy','pool','-sum_i p_i ln(p_i), p_i=s_RRF(Ci)/sum_j s_RRF(Cj), i=1…100','pool_features.csv','real float64','probabilities sum to 1','Score dispersion','Độ phân tán điểm'),
('score_gini','pool','2 sum_i i*s_(i)/(100*sum_i s_(i)) -101/100; s_(i) ascending RRF scores','pool_features.csv','real float64','Gini normalization','Score concentration inequality','Độ bất bình đẳng phân bố điểm'),
('redundancy','pool','mean token-set Jaccard for all nonempty-union pairs of original RRF Top20 title+text','pool_features.csv','real float64','intersection/union per pair','Lexical redundancy of top candidates','Trùng lặp từ vựng ở các ứng viên đầu'),
('concentration','pool','sum_i=1..10 s_RRF(Ci) / sum_i=1..100 s_RRF(Ci)','pool_features.csv','real float64','score mass fraction','Top-heavy fusion score distribution','Mức tập trung điểm ở đầu nhóm'),
('sparse_dense_disagreement','pool','mean abs(r_B-r_D)/99 over retained pool documents with both source ranks','pool_features.csv','real float64','divide by 99','Pool-average disagreement','Bất đồng trung bình trong nhóm'),
('local_rrf_margin','relative','s_RRF(Ci)-s_RRF(Ci+1); missing at i=100','candidate_features.csv','real float64','raw local difference','Local position separation','Độ tách biệt vị trí cục bộ')]
for score in ('bm25_score','dense_score','rrf_score'):
    FEATURES += [(score+'_pool_z','relative','(score - mean_available_pool_score)/population_SD_available_pool_score; 0 if SD=0 and score available','pilot_core.query_features','real float64','within-query z score','Relative score extremeness','Mức nổi bật của điểm trong nhóm'),
                 (score+'_pool_percentile','relative','(count(pool score < value) + 0.5*count(pool score = value))/n_available','pilot_core.query_features','real float64','within-query midrank percentile','Comparable within-pool score position','Vị trí điểm tương đối trong nhóm')]
# Match model input order from the actual configuration, never a post-hoc feature ordering.
order=B['config']['candidate_features']+B['config']['pool_features']+B['config']['relative_features'];FEATURES.sort(key=lambda r:order.index(r[0]))

def feature_dictionary(vi: bool=False) -> str:
    audit={r['feature']:r for r in B['feature_audit']['fields']};sections=[]
    for i,(name,group,definition,source,dtype,norm,motivation,motivation_vi) in enumerate(FEATURES,1):
        models='M0, M1, M2, M3, W-M2, W-M3' if name=='rrf_rank' else 'M1, M2, M3, W-M2, W-M3' if group=='candidate' else 'M1, M3, W-M3'
        missing=audit[name]['missing'];src='experiments/run_candidate_logging.py::main' if source.endswith('.csv') else 'improvement/improvement_2C/scripts/pilot_core.py::query_features'
        handling=('Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0.' if vi else 'Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0.')
        sections.append(f"### F{i:02d} — `{name}`\n\n"+table(['Field / Trường','Value / Giá trị'],[
            ['Group / Nhóm',group],['Definition / Định nghĩa',definition],['Input source / Nguồn',source],['Value type / Kiểu',dtype],['Normalization / Chuẩn hóa',norm],
            ['Missing eligible TRAIN rows / Số thiếu',f'{missing}/51760 ({100*missing/51760:.4f}%)'],['Missing-value handling / Xử lý thiếu',handling],
            ['Motivation / Động cơ',motivation_vi if vi else motivation],['Available before CE / Có trước CE','Yes / Có; no CE/qrels input'],['Models / Mô hình',models],['Source symbol / Mã',src]]))
    return '\n\n'.join(sections)

def compact_features() -> str:
    audit={r['feature']:r for r in B['feature_audit']['fields']}
    return table(['Feature','Group','Definition','Missing / 51760','Models'],[[n,g,definition,audit[n]['missing'],'all six' if n=='rrf_rank' else 'M1/M2/M3/W-M2/W-M3' if g=='candidate' else 'M1/M3/W-M3'] for n,g,definition,*_ in FEATURES])

def cases_table() -> str:
    return table(['Case','TRAIN query','Candidate / RRF rank','Baseline → swapped','Utility','Source CSV line'],[[c['case'],c['row']['query_id'],c['row']['selected_candidate_id']+' / '+(c['label_row']['original_rrf_rank'] if c['label_row'] else 'abstain'),fmt(c['label_row']['baseline_ndcg_at_10'])+' → '+fmt(c['label_row']['swapped_ndcg_at_10']) if c['label_row'] else 'N/A',fmt(c['row'].get('chosen_true_utility',c['row'].get('realized_utility')),9),c['source']+':'+str(c['csv_line'])] for c in B['cases']])
