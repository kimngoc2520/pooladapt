# PoolAdapt 2B — Decision Register

**Ngày cập nhật:** 2026-12-13  
**Phiên bản:** `2.5-draft`  
**Trạng thái tổng thể:** `B1_PENDING_FREEZE_AUDIT`

> Các quyết định được owner duyệt không đồng nghĩa B1 đã frozen hoặc B2 được phép chạy. Các điều kiện audit, feature contract và provenance vẫn phải hoàn tất.

## 1. Tóm tắt trạng thái

| ID | Nội dung | Trạng thái |
|---|---|---|
| D01 | Supervision objective và fixed candidate ranking | `APPROVED` |
| D02 | UNJUDGED handling | `APPROVED` |
| D03 | Zero-positive queries | `APPROVED` |
| D04 | Evaluation budgets, Random protocol và statistical testing | `APPROVED` |
| D05 | Candidate feature contract | `APPROVED_WITH_CONDITION` |
| D06 | Ridge và alpha selection | `APPROVED` |
| D07 | Noise gate / split-half reliability | `APPROVED` |
| D08 | Historical TEST access và evaluation claims | `PENDING_AUDIT` |
| S01 | Scope 2A–2B | `SCOPE_CLARIFIED_SUPERVISOR_CONFIRMATION_PENDING` |
| S02 | CE score regeneration | `APPROVED_TO_REGENERATE` |
| B1-1.1 | Model snapshot provenance | `APPROVED_WITH_CONDITION` |
| B1-1.3 | Final CE tie-break | `APPROVED` |

## 2. Chi tiết quyết định

### D01 — Supervision objective và fixed candidate ranking

Dùng `observed_qrels_utility` làm supervision target. Selector học **một fixed candidate ranking/query**, không nhận budget `B` hoặc `B/100` làm input và không train model riêng theo budget. Tại inference, lấy Top-K theo predicted score. Không gọi target này là ground-truth relevance utility.

**Trạng thái:** `APPROVED`.

### D02 — UNJUDGED handling

Candidate UNJUDGED nhận gain=0 trong phép tính nDCG. Đây là metric convention, không xác nhận candidate non-relevant. Không tạo pseudo-negative labels hoặc chuyển UNJUDGED thành negative đã xác minh.

Bổ sung `judged@K`: tỷ lệ selected candidates có ít nhất một official qrels judgment; báo cáo mean và std theo query. Do qrels positive-only, metric này không đo completeness. Nêu rõ nguy cơ relevant-but-unjudged bị utility đánh giá thấp.

**Trạng thái:** `APPROVED`.

### D03 — Zero-positive queries

Giữ zero-positive-in-pool queries trong mọi end-to-end evaluation; loại khỏi utility fitting và noise-gate denominator; báo cáo subgroup riêng. Không diễn giải utility bằng 0 trong pool không có judged positive là bằng chứng candidate non-relevant.

**Trạng thái:** `APPROVED`.

### D04 — Evaluation budgets và statistical testing

- Primary: `K=20`; primary contrast duy nhất `PoolAdapt-20` vs `Fixed Prefix-20`.
- Sensitivity: `K ∈ {10,30,50}`; không thay thế primary hoặc chọn budget thắng hậu nghiệm.
- Full Rerank-100: descriptive reference, không phải quality ceiling, không thuộc matched-budget primary contrast.
- Random: **200 draws, seed 42**; mỗi draw chọn K candidates ngẫu nhiên và rerank bằng CE scores tương ứng; báo cáo mean/std. Cần CE scores cho toàn bộ 100 candidates/query.
- Paired bootstrap: 10,000 resamples, seed 42, 95% percentile CI, đơn vị query.
- Primary paired two-sided sign-flip permutation test, `α=0.05`: Monte Carlo sign-flip với 10,000 resamples, seed 42; `p = (1 + #{|T*| ≥ |T_obs|}) / (10,000 + 1)`, thống kê `T` = mean per-query nDCG@10 difference. Một primary contrast nên không cần Holm correction giữa bốn budgets.
- MDE tại K=20 là sensitivity analysis, không phải observed power: `MDE ≈ (z_{1−α/2} + z_{0.80}) · sd_diff / √n`, `α=0.05`, power mục tiêu 0.80, báo cáo cho `n=162` (VALIDATION) và `n=300` (TEST). `sd_diff` là độ lệch chuẩn của per-query nDCG@10 difference (PoolAdapt-20 − Fixed Prefix-20) ước lượng từ dự đoán held-out của TRAIN grouped CV, không lấy từ VALIDATION/TEST. Không báo cáo observed power.
- K=20 được chọn sau khi xem Development/Validation ở phase trước; kết quả SciFact Development tại K=20 là exploratory, không phải independent confirmation.
- Luôn so sánh với Fixed Prefix cùng budget; không kết luận chỉ từ compression ratio.

**Trạng thái:** `APPROVED`.

### D05 — Candidate feature contract

Chỉ dùng features từ BM25/Dense/RRF trước Cross-Encoder. Cấm qrels, CE scores, `M*`, oracle/teacher outcomes, teacher Top-10, post-reranking metrics, CS2.5 annotations, budget `B` và `B/100`.

Whitelist 11 cột, đúng thứ tự: `rrf_rank`, `rrf_score`, `local_rrf_margin`, `bm25_rank`, `bm25_score_z`, `dense_rank`, `dense_score_z`, `rank_displacement`, `is_missing_bm25`, `is_missing_dense`, `is_last_rrf_rank`.

- Z-score BM25/Dense tính trên candidates có score trong pool của query, `ddof=0`; `std<1e-12` thì bằng 0.
- Điền cố định: rank thiếu = 101; z-score thiếu = 0; `rank_displacement` thiếu = 0; `local_rrf_margin` tại hạng 100 = 0. Không dùng median imputer.
- Code: `improvement/improvement_2b/features_2b.py`. Hash schema chốt khi freeze.
- Không gộp A1 query/pool-level schema với 2B candidate-level schema.

Còn lại trước freeze: đưa code và unit test vào đúng branch/repo, chạy lại trong môi trường repo, hoàn tất các test B1 còn thiếu và freeze commit/tag. Schema-order SHA-256 đã tính từ đúng thứ tự 11 feature trong bộ file này; hash không đồng nghĩa B1 đã frozen.

**Trạng thái:** `APPROVED_WITH_CONDITION`.

### D06 — Ridge và alpha selection

Ridge với `GroupKFold(n_splits=5)`, group=`query_id`, TRAIN only; alpha grid 9 log-spaced values từ `1e-4` đến `1e4`. Preprocessing: điền cố định theo D05, sau đó `StandardScaler` fit trong từng training fold.

Chọn alpha theo **one-standard-error rule** trên mean CV query-level nDCG@10 tại K=20: tìm alpha có mean score cao nhất; tính SE từ 5 fold-level scores của alpha tốt nhất; chọn alpha lớn nhất có mean score `≥ best_mean − SE(best_alpha)`. MSE chỉ diagnostic. Fold-level score = trung bình query-level nDCG@10 của các query trong held-out fold; mean score của một alpha = trung bình số học (không trọng số) của 5 fold-level scores; `SE(best_alpha) = std(5 fold scores, ddof=1)/√5`. Cùng một đại lượng (fold-level score) dùng cho cả mean và SE. Scoring chọn alpha loại 29 zero-positive-in-pool queries (nDCG@10 = 0 với mọi alpha); đây là một phần của fitting theo D03. Các query này vẫn nằm trong end-to-end evaluation. Ghi fold assignments và CV artifacts trước khi mở Validation.

**Trạng thái:** `APPROVED`.

### D07 — Noise gate

Tính trên scalar target mà Ridge học: mean không trọng số utility qua budgets `{10,20,30,50}`.

- Gate 1: fraction scalar candidate targets có `abs(value)>1e-12` phải `≥0.05`.
- Gate 2: fraction eligible TRAIN queries có ít nhất một scalar target khác 0 phải `≥0.50`.
- Gate 3: 32 contexts/candidate/budget; draws được đánh số `m=1..32` theo thứ tự sinh từ RNG stream `(query_id, doc_id, budget)`; half A = 16 draws đầu (`m=1..16`), half B = 16 draws cuối (`m=17..32`), theo từng budget; raw Pearson riêng từng query, Pearson chỉ tính trên các candidates có ít nhất một half-target với `abs(value)>1e-12` (candidate có cả hai half-target bằng 0 bị loại khỏi vector của query đó); valid query cần variance khác 0 ở cả hai half-vectors; coverage `≥0.50` eligible TRAIN queries; mean raw Pearson `≥τ`.
- Primary `τ=0.50`; sensitivity `τ∈{0.3,0.5,0.7}`. Không hạ threshold hậu nghiệm.
- `SE/abs(mean)` report-only; epsilon `1e-12`.
- Nếu bất kỳ gate nào fail, dừng trước Ridge training.

*(v2.4)* Noise gate tính trên utility labels nên là **entry criterion của B2**: chạy sau freeze, trước Ridge training, với ngưỡng đã khóa. Không thuộc freeze checklist của B1.

**Trạng thái:** `APPROVED`.

### D08 — Historical access và evaluation claims

SciFact TRAIN=647, VALIDATION=162, TEST=300; TRAIN/VALIDATION overlap=0. TEST qrels đã được mở trong các phase trước. Chi tiết việc dùng để chọn design/features/threshold/checkpoint/hyperparameter cần execution-log audit. Không gọi TEST untouched.

Khóa TEST qrels và TEST CE cache với selector development; Full Reranker TEST results không được cung cấp cho selector. FiQA/HotpotQA chỉ được gọi là independent held-out nếu historical-use audit xác nhận. Validation đã được dùng trong CS1/CS-D; K=20 result là exploratory.

**Trạng thái:** `PENDING_AUDIT`.

## 3. Scope và provenance

### S01 — Quan hệ 2A–2B

- 2A trả lời “how many candidates to rerank”: xác định `K(q)`.
- 2B trả lời “which candidates are reranked”: chọn `S(q)`, với `|S(q)|=K(q)`.
- 2A và 2B là hai nhánh nghiên cứu song song, độc lập về câu hỏi nghiên cứu và bổ sung cho nhau về chức năng khi tích hợp pipeline. 2A xác định `K(q)` (how many); 2B chọn `S(q)` (which), với `|S(q)|=K(q)`. Không nhánh nào được mặc định là contribution chính hoặc nhánh hỗ trợ.
- Agentic Router/Workflow chỉ điều phối; PoolAdapt Selector thực hiện candidate selection. Hai nhánh hiện chưa được tích hợp thành pipeline hoàn chỉnh.
- Framing cuối cùng trong RQ, abstract và contribution statement vẫn chờ Supervisor/nhóm xác nhận.

**Trạng thái:** `SCOPE_CLARIFIED_SUPERVISOR_CONFIRMATION_PENDING`.

### S02 — Cross-Encoder scores

Không dùng historical `OBSERVED_ONLY` CE cache làm nguồn utility labels. Tái chạy CE trên toàn TRAIN+VALIDATION bằng revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Expected coverage `80,900` pairs nếu đủ `809×100`. Lưu file-level manifest, SHA-256, query-candidate alignment, finite-score và deterministic ranking checks. Không truy cập TEST qrels/CE cache.

**Trạng thái:** `APPROVED_TO_REGENERATE`; execution evidence vẫn cần được ghi nhận.

### B1-1.1 — Model snapshot provenance

Chấp nhận pinned snapshots và file-level manifest/SHA-256 làm reproduction provenance; không claim byte-identical với historical Phase-2 weights hoặc historical SciFact provenance.

**Trạng thái:** `APPROVED_WITH_CONDITION`.

### B1-1.3 — Final CE tie-break

Final order: `(ce_score DESC, rrf_rank ASC, doc_id ASC)`. `doc_id` là string, lexicographic ascending.

**Trạng thái:** `APPROVED`.

## 4. Checklist

### 4.1 Trước freeze (B1): không sinh labels thật

- [ ] D05: whitelist đã duyệt; commit `features_2b.py`, test và hash schema.
- [ ] BM25/retrieval implementation và runtime manifest audit.
- [ ] Regenerate TRAIN+VALIDATION Dense/retrieval artifacts bằng pinned snapshot.
- [ ] Regenerate CE scores TRAIN+VALIDATION bằng pinned revision.
- [ ] Xác minh 80,900 pairs nếu đủ dữ liệu, query-candidate alignment, finite scores, parity report và hashes.
- [ ] Code và unit tests hoàn tất trên dữ liệu giả (synthetic), không sinh labels thật.
- [ ] D08 historical TEST access audit hoàn tất.
- [ ] Supervisor/nhóm xác nhận S01.
- [ ] Đồng bộ protocol/config/register và tạo freeze commit/tag.

### 4.2 Sau freeze, trước training (B2 entry)

1. Sinh utility labels trên TRAIN eligible queries.
2. Chạy noise gate theo ngưỡng đã khóa; fail → `NOISE_GATE_FAIL`, dừng.
3. Gate đạt → Ridge training.

Hiện tại: `B1_PENDING_FREEZE_AUDIT`; `b2_authorized=false`.

## 5. Approval / audit log

| ID | Trạng thái | Người duyệt | Ngày | Ghi chú |
|---|---|---|---|---|
| D01 | APPROVED | Research Owner | 2026-12-13 | |
| D02 | APPROVED | Research Owner | 2026-12-13 | |
| D03 | APPROVED | Research Owner | 2026-12-13 | |
| D04 | APPROVED | Research Owner | 2026-12-13 | |
| D05 | APPROVED_WITH_CONDITION | Research Owner | 2026-12-13 | Whitelist 11 cột; code/test được chỉnh trong bộ bàn giao; chờ đồng bộ repo, audit và freeze |
| D06 | APPROVED | Research Owner | 2026-12-13 | One-standard-error |
| D07 | APPROVED | Research Owner | 2026-12-13 | τ=0.50 |
| D08 | PENDING_AUDIT | — | — | Historical TEST access |
| S01 | SCOPE_CLARIFIED | — | 2026-12-13 | Supervisor confirmation pending |
| S02 | APPROVED_TO_REGENERATE | Research Owner | 2026-12-13 | Execution pending |
| B1-1.1 | APPROVED_WITH_CONDITION | Research Owner | 2026-12-13 | File manifest required |
| B1-1.3 | APPROVED | Research Owner | 2026-12-13 | Deterministic tie-break |

## 6. Evidence boundary

Register ghi nhận owner decisions, không tự chứng minh artifacts đã được tạo hoặc audit đã hoàn tất. Mọi số liệu, hashes, source-code behavior và historical-access claims phải được đối chiếu với artifacts/execution logs thực tế trước khi freeze.

## 7. Change log v2.4-draft (chờ owner/Supervisor duyệt)

- Noise gate chuyển sang entry criterion của B2 (D07, checklist).
- Thống nhất ký hiệu budget `K` (Top-K, `judged@K`); số context draws là `R`.
- D06: định nghĩa SE; đề xuất loại zero-positive queries khỏi CV scoring chọn alpha.
- S01: thêm đề xuất phân vai 2A/2B; trạng thái vẫn `SCOPE_CLARIFIED_SUPERVISOR_CONFIRMATION_PENDING`.
- Hệ quả `PARITY_FAIL` được định nghĩa trong protocol mục 3.
- Checklist tách thành 4.1 (trước freeze) và 4.2 (sau freeze, trước training).
- D07: split-half 16 draws đầu / 16 draws cuối; Pearson chỉ tính trên candidates có ít nhất một half-target khác 0.
- D04: permutation 10,000 resamples, seed 42; khôi phục đặc tả MDE.
- D06: mean score alpha là trung bình không trọng số của 5 fold-level scores; zero-positive queries loại khỏi CV scoring.

## 8. Change log v2.5-draft

- D05: duyệt whitelist 11 feature; thay median imputation bằng điền giá trị cố định.
