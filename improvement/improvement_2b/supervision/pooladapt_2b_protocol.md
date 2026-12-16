# PoolAdapt 2B Supervision Protocol — Bước 1 (v2.6-draft)

**Trạng thái:** `READY_FOR_OWNER_FREEZE`
**Phiên bản:** `2.6-draft`
**Phạm vi:** Candidate-level selective reranking cho Improvement 2B trên SciFact.
**B1 không sinh utility labels và không train model.** Các phase trước đã đọc SciFact TEST qrels; TEST không được mô tả là untouched. Trong 2B, TEST qrels và TEST CE cache bị khóa với selector development cho đến TEST gate.

## 1. Scope và quyết định đã duyệt

### 1.1 Quan hệ giữa 2A và 2B

- **2A — how many candidates to rerank:** xác định số lượng `K(q)` candidates cần rerank.
- **2B — which candidates are reranked:** chọn tập `S(q)` candidates trong candidate pool, với `|S(q)|=K(q)`.
- 2A và 2B là hai nhánh nghiên cứu song song, độc lập về câu hỏi nghiên cứu và bổ sung cho nhau về chức năng khi tích hợp pipeline.
- 2A xác định `K(q)` (how many); 2B chọn `S(q)` (which), với `|S(q)|=K(q)`. Không nhánh nào được mặc định là contribution chính hoặc nhánh hỗ trợ của nhánh còn lại.
- Agentic Router/Workflow chỉ điều phối; PoolAdapt Selector thực hiện candidate selection. Hai nhánh hiện chưa được tích hợp thành pipeline hoàn chỉnh.
- Framing cuối cùng trong RQ/abstract/contribution vẫn cần Supervisor/nhóm xác nhận.
- **Quyết định Research Owner (2026-12-15): S01 không chặn B2.** Xác nhận của Supervisor/nhóm về framing 2A/2B phải hoàn tất trước khi viết RQ, abstract, contribution statement và báo cáo. Nếu Supervisor yêu cầu đổi phạm vi thực nghiệm (ví dụ bắt buộc hoàn thành 2A), việc đó xử lý riêng và không làm thay đổi protocol 2B đã freeze.

### 1.2 Owner decisions

| ID | Quyết định | Trạng thái |
|---|---|---|
| D01 | Fixed candidate ranking; không nhận budget input; inference lấy Top-K theo predicted score; giữ `observed_qrels_utility`. | APPROVED |
| D02 | UNJUDGED gain=0 theo quy ước nDCG; không diễn giải là non-relevant; thêm `judged@K`, mean/std. | APPROVED |
| D03 | Zero-positive queries giữ trong end-to-end evaluation; loại khỏi utility fitting/noise-gate denominator. | APPROVED |
| D04 | K=20 primary; K=10/30/50 sensitivity; Full-100 descriptive; Random 200 draws seed 42. | APPROVED |
| D05 | Chỉ pre-CE BM25/Dense/RRF features; preprocessing fit TRAIN; missing-indicator; whitelist 11 cột đã duyệt (mục 8). Implementation, synthetic unit tests và schema-order hash đã hoàn tất; các artifacts và hash được đưa vào B1 freeze evidence. | APPROVED_WITH_CONDITION |
| D06 | Ridge alpha theo one-standard-error rule trên TRAIN GroupKFold CV nDCG@10 tại K=20. | APPROVED |
| D07 | Primary τ=0.50; sensitivity τ=0.3/0.5/0.7; giữ các gate khác theo protocol. | APPROVED |
| D08 | Audit lịch sử truy cập/sử dụng TEST qrels và CE cache. | RESOLVED_WITH_LIMITATION (Owner accepted limited-independence) |
| S02 | Tái chạy CE trên toàn bộ TRAIN+VALIDATION bằng pinned revision. | ACCEPTED_WITHOUT_RERUN_WITH_LIMITATION (T-06 accepted) |
| B1-1.1 | Pinned snapshots + file-level manifest; không claim historical Phase-2 byte identity. | APPROVED_WITH_CONDITION |
| B1-1.3 | Final CE tie-break `(ce_score DESC, rrf_rank ASC, doc_id ASC)`. | APPROVED |

### 1.3 Ký hiệu (v2.4)

| Ký hiệu | Ý nghĩa |
|---|---|
| `B` ≡ `K` | Budget = số candidates được rerank. `B` dùng trong định nghĩa utility; `K` dùng trong inference/evaluation (Top-K, `judged@K`). |
| `K(q)` | Budget theo từng query của nhánh 2A. |
| `S(q)` | Tập candidates được chọn, `S(q) ⊆ C(q)`, `|S(q)|=K(q)`. |
| `R` | Số context draws trên mỗi (query, candidate, budget); `R=32`. Chỉ số draw là `m`. |
| `@10` | Cutoff đầu ra của nDCG/Recall/MRR, luôn viết bằng số, không dùng ký hiệu `K`. |

## 2. Data split và leakage boundary

- SciFact TRAIN: 647 query IDs; VALIDATION: 162; TEST: 300.
- TRAIN/VALIDATION overlap: 0.
- TEST qrels đã được đọc trong các phase trước. Mức độ sử dụng cụ thể và ảnh hưởng lịch sử không thể xác minh đầy đủ từ execution logs; lịch sử truy cập TEST CE cache cũng không thể xác minh đầy đủ. Không gọi TEST là untouched/never-opened hoặc khẳng định TEST hoàn toàn độc lập.
- Trong 2B, không sử dụng TEST qrels hoặc TEST CE cache cho feature selection, threshold selection, alpha/checkpoint selection, utility generation hoặc selector development.
- Full Reranker TEST results không được cung cấp cho PoolAdapt Selector.
- B2 chỉ dùng TRAIN IDs/qrels; CV group theo `query_id`.
- VALIDATION đã được xem trong CS1/CS-D và K=20 được chọn sau khi xem Development. Vì vậy Validation result tại K=20 là exploratory, không phải independent confirmation.
- Chỉ chạy TEST đúng một lần sau khi validation gate đạt và toàn bộ artifacts đã freeze.
- FiQA/HotpotQA chỉ được gọi là independent held-out nếu historical-use audit xác nhận.

## 3. Pinned model snapshots và provenance

| Thành phần | Model | Revision | `model.safetensors` SHA-256 |
|---|---|---|---|
| Dense | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae` |

Model bundle ZIP SHA-256: `9f53167d69bf9e897ff36d7d8335d9ef75b6a6ce2f4e66ac8b282d787709b174`. Extracted directory: `results/cross_domain/fiqa_transfer/fiqa_models/`.

Các snapshots được chấp nhận làm pinned reproduction inputs. Điều này không chứng minh byte-identical với historical Phase-2 weights hoặc historical SciFact provenance. Phải xác minh file-level hashes theo model manifest trước freeze. Tên thư mục `fiqa_transfer` chỉ là vị trí lưu model bundle; không sử dụng FiQA embeddings, candidate pools, qrels hoặc cache cho SciFact reproduction.

Historical CE cache là `OBSERVED_ONLY`, không dùng làm nguồn utility labels:
- CRLF SHA-256: `17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37`
- LF-normalized SHA-256: `283484f13efe716115bba98c686140a51458066f6362a29bb6a82c94327b52f6`

**B2 artifact policy:** luôn regenerate Dense/retrieval artifacts và CE scores trên TRAIN+VALIDATION bằng pinned snapshots. Historical artifacts chỉ dùng parity comparison, không reuse dù parity đạt.

Parity requirements:
- Dense/retrieval: candidate document IDs và `rrf_rank` của pool 100 khớp chính xác theo query; `max_abs_delta_dense_score ≤ 1e-5`.
- Cross-Encoder: `max_abs_delta_score ≤ 1e-4`; Top-10 final ranking khớp chính xác theo query.
- Expected scope: 809 queries × 100 candidates = 80,900 pairs, nếu split/artifacts đầy đủ.
- Parity status: `BEHAVIORALLY_EQUIVALENT` hoặc `PARITY_FAIL`; không thay đổi policy regenerate.
- Hệ quả của `PARITY_FAIL` (v2.4): không chặn freeze nhưng phải báo cáo; mọi baseline (Fixed Prefix, Random, Full-100) và số liệu so sánh phải tính lại từ artifacts đã regenerate, không dùng số từ CS1/CS-D hoặc phase trước.

Runtime/retrieval manifest phải ghi: BM25 implementation/version, `k1`, `b`, epsilon/parameters, tokenizer/analyzer, regex, lowercase, stopword/stemming, corpus/index fingerprint, retrieval depth trước RRF, RRF `k=60`, dense implementation/search parameters, library versions, tokenizer revision, dtype, device, batch size, max length, preprocessing và artifact SHA-256.

### 3.1 Provenance limitations được Owner chấp nhận

- **T-04 — canonical retrieval artifact:** Owner chọn CUDA `candidate_features_rebuilt.csv` làm canonical artifact, SHA-256 `4051e5dffef2b59877f9ec4a9ae590c9a07dc5b13e54278e44184d53186aaa92`. CPU artifact `regenerated_candidate_pool.csv`, SHA-256 `0e011bfa...`, được giữ làm đối chiếu. Không rerun retrieval chỉ để thay đổi lựa chọn canonical đã được Owner chốt.
- **T-06 — CE cache:** canonical CE cache là `improvement/artifacts_import/b1_pinned_rebuild_001/cross_encoder_scores.csv`, SHA-256 `5ae3eeb6effb994148397a8560572bb253dc7f43ad4e35c90bd016af9dc3cf20`, sử dụng Cross-Encoder revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, gồm 80,900 pairs. Owner chấp nhận thiếu inference-time execution log/timestamp và không yêu cầu rerun inference. Đây là limitation về provenance cần công bố; không được mô tả như thể execution log đầy đủ đã tồn tại.
- **D08 — historical TEST access:** các phase trước đã đọc TEST qrels; mức độ ảnh hưởng lịch sử và việc truy cập historical TEST CE cache không thể xác minh đầy đủ. Owner chấp nhận limited-independence với điều kiện công bố rõ trong report. TEST vẫn phải bị khóa đối với selector development cho đến TEST gate. Không tuyên bố TEST hoàn toàn untouched hoặc fully independent.

## 4. Candidate ranking và inference

- Candidate pool: `N=100`.
- Input order: `(rrf_rank ASC, doc_id ASC)`.
- `doc_id` là string; tie-break lexicographic ascending.
- Mỗi query phải có 100 candidate IDs duy nhất; duplicate ID phải fail-fast.
- Selector tạo **một fixed ranking/query**, không nhận budget input và không train model riêng theo budget.
- Tại inference, chọn Top-K theo predicted score.
- Prediction tie-break: `(predicted_score DESC, rrf_rank ASC, doc_id ASC)`.
- Với budget K, chỉ rerank K candidates đã chọn; không append candidates chưa rerank.
- Final CE ranking: `(ce_score DESC, rrf_rank ASC, doc_id ASC)`.
- Final output: Top-10 từ tập candidates đã rerank.

## 5. Utility definition

Supervision target: `observed_qrels_utility`, không phải ground-truth utility.

Với query `q`, pool `P` gồm 100 candidates, candidate mục tiêu `i`, budget `B∈{10,20,30,50}` và context draw `m`:

1. Sample context `S` gồm `B−1` candidates uniform without replacement từ `P \ {i}`.
2. Sample replacement `r` uniform từ `P \ (S ∪ {i})`.
3. So sánh `S ∪ {i}` và `S ∪ {r}`, đều có B unique candidates.
4. Áp dụng final CE ranking rule tại Mục 4 và tính:

\[
d_m=nDCG@10(S^{(m)}\cup\{i\})-nDCG@10(S^{(m)}\cup\{r^{(m)}\})
\]

\[
\hat y_{q,i,B}=\frac{1}{R}\sum_{m=1}^{R}d_m,\qquad SE_{q,i,B}=\frac{s(d_1,\ldots,d_R)}{\sqrt{R}}
\]

- Context draws: `R=32`.
- Seed: `42`; RNG `numpy.random.SeedSequence`.
- Deterministic stream key: `(query_id, doc_id, budget)`.
- Sampling without replacement; fail-fast nếu duplicate xuất hiện.

### 5.1 UNJUDGED và IDCG

- Candidate UNJUDGED nhận gain=0 trong phép tính nDCG. Đây là metric convention, không xác nhận candidate non-relevant.
- `IDCG@10` dùng toàn bộ positive judgments trong official query qrels, không giới hạn trong candidate pool.
- Nếu `IDCG@10=0`, quy ước `nDCG@10=0`.
- Không tạo pseudo-negative labels.
- Báo cáo `judged@K`: fraction selected candidates có ít nhất một official qrels judgment; báo mean và std theo query. Metric này không đo completeness vì qrels positive-only.

### 5.2 Scalar target

Vì selector tạo fixed ranking không phụ thuộc budget:

\[
\hat y_{q,i}=\frac{1}{4}\sum_{B\in\{10,20,30,50\}}\hat y_{q,i,B}
\]

Không inverse-SE weighting, không budget normalization, không budget interaction. Lưu per-budget utility/SE để audit; Ridge học scalar mean không trọng số.

### 5.3 Zero-positive queries

Zero-positive-in-pool queries vẫn nằm trong end-to-end evaluation. Loại khỏi utility fitting và noise-gate denominator. Báo cáo subgroup riêng; không diễn giải utility bằng 0 trong pool là bằng chứng candidate non-relevant.

## 6. Label validity và limitations

TRAIN historical audit ghi nhận 64,700 candidate pairs; 694 judged positives; 0 judged negatives; 64,006 unjudged; 29 queries không có in-pool positive. Các con số này phải được đối chiếu lại với artifacts được regenerate trước khi dùng như final result.

Các giới hạn cần báo cáo:

1. **Positive-only qrels:** relevant-but-unjudged candidates có thể nhận utility thấp/âm do qrels thiếu judgment.
2. **Context mismatch:** labels được ước lượng trên uniform random contexts, trong khi inference dùng selector Top-K; utility không phải ước lượng không chệch cho marginal contribution trong deployed context.
3. **Judgment coverage:** `judged@K` chỉ mô tả coverage judgment, không chứng minh completeness.
4. CS2.5 pilot annotations không được dùng làm qrels, utility labels, training labels hoặc validation labels. Không chuyển `NOINFO` thành negative.
5. **Provenance limitations:** CE cache được Owner chấp nhận dù thiếu inference-time execution log/timestamp; lịch sử truy cập TEST qrels và TEST CE cache không thể xác minh đầy đủ. Các giới hạn này phải được nêu trong report và không được chuyển thành claim về provenance hoàn chỉnh hoặc TEST độc lập tuyệt đối.

## 7. Noise gate, Ridge training và evaluation

### 7.1 Noise gate

Eligible query: TRAIN query có ít nhất một positive judgment trong candidate pool N=100. Tất cả gates tính trên scalar target là mean không trọng số qua bốn budgets.

1. Fraction scalar candidate targets có `abs(value)>1e-12` phải `≥0.05`.
2. Fraction eligible queries có ít nhất một scalar target khác 0 phải `≥0.50`.
3. Split-half reliability:
   - 32 contexts/candidate/budget; draws được đánh số `m=1..32` theo thứ tự sinh từ RNG stream `(query_id, doc_id, budget)`; half A = 16 draws đầu (`m=1..16`), half B = 16 draws cuối (`m=17..32`), theo từng budget.
   - Tạo hai scalar half-target vectors bằng mean không trọng số qua bốn budgets.
   - Tính raw Pearson correlation riêng từng query. Pearson chỉ tính trên các candidates có ít nhất một half-target với `abs(value)>1e-12` (candidate có cả hai half-target bằng 0 bị loại khỏi vector của query đó).
   - Query có variance bằng 0 ở một trong hai vector không có correlation hợp lệ.
   - Coverage = valid eligible TRAIN queries / all eligible TRAIN queries; yêu cầu `≥0.50`.
   - Mean raw Pearson correlation trên valid queries phải `≥τ`.

Primary `τ=0.50`; sensitivity `τ∈{0.3,0.5,0.7}`. Không hạ threshold hậu nghiệm. `ε=1e-12`. `SE/abs(mean)` report-only. Nếu bất kỳ gate nào fail: `NOISE_GATE_FAIL`, dừng trước training.

**Vị trí của noise gate (v2.4):** noise gate tính trên utility labels nên không thể chạy trong B1 (B1 không sinh labels). Gate là **entry criterion của B2**, chạy sau freeze và trước Ridge training với ngưỡng đã khóa. Fail → `NOISE_GATE_FAIL`, dừng; không điều chỉnh ngưỡng hay protocol sau khi quan sát.

### 7.2 Ridge và alpha selection

- Model: Ridge.
- Features: chỉ pre-CE BM25/Dense/RRF theo exact whitelist đã freeze.
- Forbidden: qrels, CE scores, `M*`, oracle/teacher outcomes, teacher Top-10, CS2.5 annotations, post-rerank metrics, budget `B`, normalized budget `B/100`.
- Preprocessing: điền cố định theo mục 8, sau đó `StandardScaler` fit trong training fold.
- CV: `GroupKFold(n_splits=5)`, group=`query_id`, TRAIN only.
- Alpha grid: 9 log-spaced values từ `1e-4` đến `1e4`.
- Scoring: held-out query-level `nDCG@10` tại K=20.
- **One-standard-error rule:** tìm alpha có mean CV nDCG@10 cao nhất; tính SE từ 5 fold-level scores của alpha tốt nhất; chọn alpha lớn nhất có mean score `≥ best_mean − SE(best_alpha)`.
- MSE chỉ diagnostic.
- Định nghĩa (v2.4): fold-level score = trung bình query-level nDCG@10 của các query trong held-out fold; mean score của một alpha = trung bình số học (không trọng số) của 5 fold-level scores; `SE(best_alpha) = std(5 fold scores, ddof=1)/√5`. Cùng một đại lượng (fold-level score) dùng cho cả mean và SE.
- Làm rõ (v2.4): Scoring chọn alpha loại 29 zero-positive-in-pool queries (nDCG@10 = 0 với mọi alpha); đây là một phần của fitting theo D03. Các query này vẫn nằm trong end-to-end evaluation.
- Ghi fold assignment, alpha scores, preprocessing parameters và CV artifacts trước khi mở Validation.

### 7.3 Baselines và metrics

| Nhóm | Phương pháp | Vai trò |
|---|---|---|
| Main | Fixed Prefix-K | Matched-budget baseline bắt buộc |
| Main | PoolAdapt | Candidate-level selector |
| Baseline | Full Rerank-100 | Descriptive reference |
| Baseline | Random | 200 draws, seed 42; mean/std |
| Literature | PACE hoặc PACE-EF | Baseline theo khả năng tái lập |
| Literature | SAGE-SLO | Baseline theo khả năng tái lập |

Primary: PoolAdapt-20 vs Fixed Prefix-20. Sensitivity: K=10/30/50 so với Fixed Prefix cùng K. Full-100 không phải quality ceiling. Không dùng compression ratio một mình để kết luận.

Metrics: nDCG@10 primary; Recall@10, MRR@10 secondary; reranked pairs/query, compression ratio, P50/P95 latency, selector latency; selected candidate RRF-rank distribution, overlap với Fixed Prefix, `judged@K` mean/std.

Random baseline: 200 independent draws với seed 42; mỗi draw chọn K candidates ngẫu nhiên/query và dùng CE score tương ứng. Báo cáo mean/std trên draws. Cần CE scores cho toàn bộ 100 candidates/query.

### 7.4 Statistical testing

- Paired query bootstrap: 10,000 resamples, seed 42, 95% percentile CI.
- Primary paired two-sided sign-flip permutation test trên per-query nDCG@10 difference tại K=20, α=0.05: Monte Carlo sign-flip với 10,000 resamples, seed 42; `p = (1 + #{|T*| ≥ |T_obs|}) / (10,000 + 1)`, thống kê `T` = mean per-query nDCG@10 difference.
- Một primary contrast nên không có Holm adjustment giữa budgets.
- K=10/30/50 là sensitivity, không được thay thế primary hoặc tạo success claim hậu nghiệm.
- MDE tại K=20 là sensitivity analysis, không phải observed power: `MDE ≈ (z_{1−α/2} + z_{0.80}) · sd_diff / √n`, `α=0.05`, power mục tiêu 0.80, báo cáo cho `n=162` (VALIDATION) và `n=300` (TEST). `sd_diff` là độ lệch chuẩn của per-query nDCG@10 difference (PoolAdapt-20 − Fixed Prefix-20) ước lượng từ dự đoán held-out của TRAIN grouped CV, không lấy từ VALIDATION/TEST. Không báo cáo observed power.
- Giữ zero-positive queries trong end-to-end comparisons.

### 7.5 Validation gate

Primary success tại K=20 yêu cầu `ΔnDCG@10(PoolAdapt-20 − Fixed Prefix-20) > 0` và paired two-sided sign-flip permutation `p<0.05`.

Nếu không đạt: dừng, không chạy TEST; không chọn K sensitivity có kết quả tốt nhất để đổi kết luận. Validation result là exploratory do prior use.

### 7.6 TEST gate

Chỉ sau validation gate và freeze: chạy TEST đúng một lần với frozen selector/features/models/ranking/config; không cho selector nhìn Full Reranker TEST result; không tune sau TEST. Nếu CI rộng hoặc power không đủ, kết luận chưa đủ bằng chứng, không diễn giải thành equivalence.

## 8. Feature contract

Research Owner đã duyệt whitelist (v2.5-draft).

Whitelist 11 cột, đúng thứ tự: `rrf_rank`, `rrf_score`, `local_rrf_margin`, `bm25_rank`, `bm25_score_z`, `dense_rank`, `dense_score_z`, `rank_displacement`, `is_missing_bm25`, `is_missing_dense`, `is_last_rrf_rank`.

- Z-score BM25/Dense tính trên candidates có score trong pool của query, `ddof=0`; `std<1e-12` thì bằng 0.
- Điền cố định: rank thiếu = 101; z-score thiếu = 0; `rank_displacement` thiếu = 0; `local_rrf_margin` tại hạng 100 = 0. Không dùng median imputer.
- Code: `improvement/improvement_2b/features_2b.py` và `src/pooladapt/features.py` (`build_features_2b`, `verify_feature_schema_2b`). Cả hai implementation đã có parity đầy đủ trên pool hợp lệ và input lỗi (kiểm chứng trong `tests/test_pooladapt_2b.py`).
- Schema-order SHA-256 (UTF-8, tên feature nối bằng newline, không có newline cuối): `151df13785dcdcc8ab9a3aa30ee75aa99c335e22ef95860b843c115ed940142f`. Đây là hash thứ tự schema, không phải hash file hoặc freeze tag.
- Không gộp A1 query/pool-level schema với 2B candidate-level schema.

## 9. Checklist

### 9.1 Trước freeze (B1): không sinh labels thật

- [x] Decision register, protocol và config đồng bộ (`v2.6-draft`, `b2_authorized=false`, `READY_FOR_OWNER_FREEZE`).
- [x] Exact feature whitelist/formulas/order/missingness đã được source-audit; schema-order SHA-256 (`151df137...`) khớp trên `features_2b.py`, `src/pooladapt/features.py` và `feature_schema_manifest.json`.
- [x] BM25/retrieval implementation parameters (`rank-bm25==0.2.2`) và index fingerprint đã được audit (`results/improvement_2b/b1_reconstruction/retrieval_runtime_manifest.json`, `246e6b4b...`).
- [x] Dense/retrieval artifacts TRAIN+VALIDATION được regenerate từ pinned snapshot `1110a243...`: Owner chốt **CUDA `candidate_features_rebuilt.csv` (`4051e5df...`) làm canonical (`T-04`)**; bản CPU `regenerated_candidate_pool.csv` (`0e011bfa...`, `0.0` parity) lưu làm đối chiếu.
- [x] CE scores TRAIN+VALIDATION sử dụng revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` (`improvement/artifacts_import/b1_pinned_rebuild_001/cross_encoder_scores.csv`, SHA-256 `5ae3eeb6...`, `80,900` cặp, offline parity `1.1086e-05 <= 1e-4`, `0` top-10 mismatch); Owner chấp nhận thiếu inference-time log (`T-06`), không rerun inference.
- [x] Query-candidate alignment, completeness (`809×100 = 80,900`), finite scores, deterministic tie-break, 11D features trên 809 queries (`cuda==ce==11d`) và SHA-256 manifests được xác minh.
- [x] Feature-builder unit tests chạy trên **dữ liệu giả (synthetic)**, không sinh labels thật (`27 passed` ở `test_features_2b.py` + parity hợp lệ/không hợp lệ trong `tests/test_pooladapt_2b.py`).
- [x] Các test B1 khác và Parts 7–8 (prediction tie-break, final CE tie-break, deterministic RNG, split-half aggregation/coverage, `alpha_tolerance=1e-12`, FiQA `FrozenArtifact.score()`, B2 input interface guards) đã PASS (`205 passed, 10 subtests passed`).
- [x] D08 historical TEST qrels/CE-cache access audit hoàn tất; Owner chấp nhận *limited-independence* và bắt buộc công bố trong report. Mức độ ảnh hưởng lịch sử và việc truy cập historical TEST CE cache không thể xác minh đầy đủ.
- S01 supervisor confirmation: **không chặn B1 freeze hoặc B2** (quyết định Research Owner 2026-12-15); hoàn tất trước khi viết báo cáo.
- [ ] Research Owner ký freeze cuối, tạo freeze commit/tag và cấp phép `b2_authorized=true` trước khi chạy B2.

### 9.2 Sau freeze, trước training (B2 entry): chỉ chạy khi 9.1 hoàn tất và owner cấp `b2_authorized=true`

1. Sinh utility labels trên TRAIN eligible queries (loại 29 zero-positive-in-pool queries).
2. Chạy noise gate (mục 7.1) với ngưỡng đã khóa.
3. Gate fail → `NOISE_GATE_FAIL`, dừng; không train Ridge, không điều chỉnh ngưỡng hay protocol.
4. Gate đạt → Ridge training theo mục 7.2.

Cho đến khi Research Owner tạo freeze commit/tag và cấp `b2_authorized=true`: `READY_FOR_OWNER_FREEZE` (`NOT_FROZEN`); `b2_authorized=false`. B1 không tự cấp quyền sinh labels hoặc train.

## 10. Change log v2.3

- Đồng bộ D01–D07 theo owner decisions ngày 2026-12-13.
- D08 chuyển thành `PENDING_AUDIT`.
- Fixed ranking không nhận budget input; inference Top-K theo predicted score.
- Bổ sung `judged@K` mean/std và giới hạn positive-only qrels.
- Random baseline cập nhật 200 draws, seed 42.
- Noise gate primary τ=0.50; sensitivity 0.3/0.5/0.7.
- Ridge alpha selection dùng one-standard-error rule tại TRAIN CV nDCG@10 K=20.
- CE final tie-break thống nhất `(ce_score DESC, rrf_rank ASC, doc_id ASC)`.
- S02 yêu cầu regenerate CE scores trên toàn TRAIN+VALIDATION; historical `OBSERVED_ONLY` cache không được dùng làm labels.
- Ghi rõ 2A là “how many”, 2B là “which”; supervisor confirmation vẫn pending.

## 11. Change log v2.4-draft (chờ owner/Supervisor duyệt)

- Noise gate chuyển từ freeze checklist sang entry criterion của B2 (mục 7.1, 9).
- Thống nhất ký hiệu: budget `B ≡ K`; số context draws đổi `M → R`; thêm mục 1.3.
- Thêm unit test `missing indicator` vào checklist (đồng bộ với config).
- Định nghĩa hệ quả `PARITY_FAIL`: tính lại mọi baseline từ artifacts regenerate.
- D06: định nghĩa SE (ddof=1, `/√5`); đề xuất loại zero-positive queries khỏi CV scoring chọn alpha.
- S01: thêm đề xuất phân vai (2B chính, 2A là trục budget bổ sung) và evidence boundary; Supervisor chưa xác nhận.
- Tách checklist thành 9.1 (trước freeze, dữ liệu giả) và 9.2 (sau freeze, trước training: sinh labels, noise gate).
- D07: ghi rõ split-half = 16 draws đầu / 16 draws cuối theo thứ tự RNG, và Pearson chỉ tính trên candidates có ít nhất một half-target khác 0.
- D04: permutation test 10,000 resamples, seed 42, p-value add-one; khôi phục đặc tả MDE (power analysis).
- D06: mean score alpha = trung bình không trọng số của 5 fold-level scores; zero-positive queries loại khỏi CV scoring (một phần của fitting theo D03).

## 12. Change log v2.5-draft

- Duyệt whitelist 11 feature; thay median imputation bằng điền giá trị cố định.

## 12. Change log v2.6-draft

- S01 không chặn B2; bỏ khỏi checklist B1.

## 13. Change log B1 Completion & Freeze Preparation Sync (2026-12-15)

- Đồng bộ các hạng mục kỹ thuật B1 và các quyết định đã chốt của Research Owner: **T-04** chọn CUDA `candidate_features_rebuilt.csv` (`4051e5df...`) làm canonical (khớp `80,900` dòng với CE cache và các CSV 11D); **T-06** chấp nhận thiếu inference-time log của CE cache (`5ae3eeb6...`), không rerun inference; **D08** chấp nhận *limited-independence* và bắt buộc công bố. Implementation và synthetic unit-test evidence của B1 đã hoàn tất; formal Owner freeze commit/tag và B2 authorization vẫn đang chờ. Trạng thái giữ `READY_FOR_OWNER_FREEZE`, `b2_authorized=false`.