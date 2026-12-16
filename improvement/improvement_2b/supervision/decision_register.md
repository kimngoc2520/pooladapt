# PoolAdapt 2B — Decision Register

**Ngày cập nhật:** 2026-12-15
**Phiên bản:** `2.6-draft`
**Trạng thái tổng thể:** `READY_FOR_OWNER_FREEZE`(`NOT_FROZEN`; `b2_authorized=false`)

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
| D08 | Historical TEST access và evaluation claims | `RESOLVED_WITH_LIMITATION` *(Owner accepted limited-independence; disclose in report)* |
| S01 | Scope 2A–2B | `SCOPE_CLARIFIED_SUPERVISOR_CONFIRMATION_PENDING_NOT_B2_BLOCKING` |
| S02 | CE score regeneration | `ACCEPTED_WITHOUT_RERUN_WITH_LIMITATION` *(T-06 accepted; integrity & offline parity PASS; no rerun)* |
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

Code và unit tests B1 đã được đưa vào bộ bàn giao và có evidence kiểm thử synthetic. Schema-order SHA-256 đã tính từ đúng thứ tự 11 feature trong bộ file này; hash không đồng nghĩa B1 đã frozen. Freeze commit/tag chính thức vẫn là bước cần thực hiện.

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

**Trạng thái:** `RESOLVED_WITH_LIMITATION` *(Research Owner quyết định 2026-12-15: chấp nhận limited-independence do Phase 1/2 từng mở `qrels_split="test"`; bắt buộc công bố rõ trong thesis/report; TEST qrels và TEST CE cache tiếp tục bị khóa tuyệt đối với selector development và tuning).*

## 3. Scope và provenance

### S01 — Quan hệ 2A–2B

- 2A trả lời “how many candidates to rerank”: xác định `K(q)`.
- 2B trả lời “which candidates are reranked”: chọn `S(q)`, với `|S(q)|=K(q)`.
- 2A và 2B là hai nhánh nghiên cứu song song, độc lập về câu hỏi nghiên cứu và bổ sung cho nhau về chức năng khi tích hợp pipeline. 2A xác định `K(q)` (how many); 2B chọn `S(q)` (which), với `|S(q)|=K(q)`. Không nhánh nào được mặc định là contribution chính hoặc nhánh hỗ trợ.
- Agentic Router/Workflow chỉ điều phối; PoolAdapt Selector thực hiện candidate selection. Hai nhánh hiện chưa được tích hợp thành pipeline hoàn chỉnh.
- Framing cuối cùng trong RQ, abstract và contribution statement vẫn chờ Supervisor/nhóm xác nhận.
- **Quyết định Research Owner (2026-12-15): S01 không chặn B2.** Xác nhận của Supervisor/nhóm về framing 2A/2B phải hoàn tất trước khi viết RQ, abstract, contribution statement và báo cáo. Nếu Supervisor yêu cầu đổi phạm vi thực nghiệm (ví dụ bắt buộc hoàn thành 2A), việc đó xử lý riêng và không làm thay đổi protocol 2B đã freeze.

**Trạng thái:** `SCOPE_CLARIFIED_SUPERVISOR_CONFIRMATION_PENDING_NOT_B2_BLOCKING`.

### S02 — Cross-Encoder scores

Không dùng historical `OBSERVED_ONLY` CE cache làm nguồn utility labels. Tái chạy CE trên toàn TRAIN+VALIDATION bằng revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Expected coverage `80,900` pairs nếu đủ `809×100`. Lưu file-level manifest, SHA-256, query-candidate alignment, finite-score và deterministic ranking checks. Không truy cập TEST qrels/CE cache.

**Trạng thái:** `ACCEPTED_WITHOUT_RERUN_WITH_LIMITATION` *(Research Owner quyết định 2026-12-15 [T-06]: chấp nhận `improvement/artifacts_import/b1_pinned_rebuild_001/cross_encoder_cache/cross_encoder_scores.csv` `5ae3eeb6...` với giới hạn thiếu inference-time execution log; đã xác minh đủ `80,900` cặp Dev hữu hạn khớp `100%` với CUDA canonical pool `4051e5df...` và đạt offline parity `max_abs_delta = 1.108646e-05 <= 1e-4`, `0` top-10 mismatch; không rerun inference).*

### B1-1.1 — Model snapshot provenance

Chấp nhận pinned snapshots và file-level manifest/SHA-256 làm reproduction provenance; không claim byte-identical với historical Phase-2 weights hoặc historical SciFact provenance.

**Trạng thái:** `APPROVED_WITH_CONDITION`.

### B1-1.3 — Final CE tie-break

Final order: `(ce_score DESC, rrf_rank ASC, doc_id ASC)`. `doc_id` là string, lexicographic ascending.

**Trạng thái:** `APPROVED`.

## 4. Checklist

### 4.1 Trước freeze (B1): không sinh labels thật

- [x] D05: whitelist 11 cột đã duyệt; `improvement/improvement_2b/features_2b.py`, `src/pooladapt/features.py`, unit tests và SHA-256 `151df137...` khớp chính xác (`feature_schema_manifest.json`).
- [x] BM25/retrieval implementation (`rank-bm25==0.2.2` pinned) và runtime manifest đã tạo & audit (`results/improvement_2b/b1_reconstruction/retrieval_runtime_manifest.json`, `246e6b4b...`).
- [x] Regenerate TRAIN+VALIDATION Dense/retrieval artifacts (`809` Dev queries, `80,900` cặp): Owner chốt **CUDA `candidate_features_rebuilt.csv` (`4051e5df...`) làm canonical (`T-04`)**; bản CPU `regenerated_candidate_pool.csv` (`0e011bfa...`, `0.0` parity) lưu đối chiếu.
- [x] Regenerate CE scores TRAIN+VALIDATION (`5ae3eeb6...`, `80,900` cặp, `cross_encoder_reference_parity.json` đạt `1.1086e-05 <= 1e-4`, `0` top-10 mismatch); Owner chấp nhận thiếu inference-time log (`T-06`), không rerun inference.
- [x] Query-candidate alignment, `80,900` pairs, finite scores, 11D features trên `809` queries (`cuda==ce==11d` khớp `100%`, `618` eligible / `29` zero-pos TRAIN) và SHA-256 manifests được xác minh (`results/improvement_2b/b1_closure/b1_freeze_manifest.json`).
- [x] Code và unit tests B1 (Parts 1–8, `205 passed, 10 subtests passed` và `27 passed` trên `test_features_2b.py`) hoàn tất trên dữ liệu giả (synthetic), không sinh labels thật.
- [x] D08 historical TEST access audit hoàn tất; Owner chấp nhận *limited-independence* và bắt buộc công bố trong report (`RESOLVED_WITH_LIMITATION`).
- S01 (Supervisor/nhóm xác nhận): **không chặn B1 freeze hoặc B2** (quyết định Research Owner 2026-12-15); hoàn tất trước khi viết RQ/abstract/contribution (xem S01).
- [ ] Research Owner tạo freeze commit/tag chính thức và cấp phép `b2_authorized=true` trước khi chạy B2.

### 4.2 Sau freeze, trước training (B2 entry)

1. Sinh utility labels trên TRAIN eligible queries (`618` queries).
2. Chạy noise gate theo ngưỡng đã khóa; fail → `NOISE_GATE_FAIL`, dừng.
3. Gate đạt → Ridge training.

Hiện tại: `READY_FOR_OWNER_FREEZE` (`NOT_FROZEN`); `b2_authorized=false`.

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
| D08 | RESOLVED_WITH_LIMITATION | Research Owner | 2026-12-15 | Chấp nhận limited-independence do TEST qrels đã mở ở các phase trước; bắt buộc công bố trong report; giữ khóa TEST cho selector/tuning |
| S01 | SCOPE_CLARIFIED | — | 2026-12-13 | Supervisor confirmation pending (non-blocking per 2026-12-15 owner decision) |
| S01-non-blocking | OWNER_DECISION | Research Owner | 2026-12-15 | S01 không chặn B2; chưa phải xác nhận của Supervisor |
| S02 | ACCEPTED_WITHOUT_RERUN_WITH_LIMITATION | Research Owner | 2026-12-15 | Chấp nhận `cross_encoder_scores.csv` (`5ae3eeb6...`, `80,900` pairs, offline parity `1.1086e-05`) dù thiếu inference-time log (T-06); không rerun |
| T-04 | OWNER_DECISION | Research Owner | 2026-12-15 | Chọn CUDA `candidate_features_rebuilt.csv` (`4051e5df...`) làm canonical retrieval pool cho B2; chấp nhận 1-rank float32 tie diff vs CPU |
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
- Technical clarification: chốt `alpha_tolerance = 1e-12` cho điều kiện eligible one-SE (`mean_score >= best_mean_score - best_se - 1e-12`) để xử lý sai số dấu phẩy động.

## 9. Change log v2.6-draft

- S01 không còn là điều kiện của B1 freeze/B2; vẫn pending Supervisor và phải xong trước khi viết báo cáo. Bỏ S01 khỏi checklist 4.1.

## 10. Change log B1 Completion & Freeze Package Sync (2026-12-15)

- Đồng bộ các quyết định chính thức của Research Owner cho B1 freeze package (`READY_FOR_OWNER_FREEZE`, `b2_authorized=false`):
  1. **T-04:** chọn CUDA `candidate_features_rebuilt.csv` (`4051e5df...`) làm canonical pool; kiểm tra trực tiếp xác nhận khớp `80,900/80,900` `(query_id, doc_id, rrf_rank)` với `cross_encoder_scores.csv` (`5ae3eeb6...`) và các CSV 11D, `618` TRAIN eligible / `29` zero-in-pool positive queries.
  2. **T-06 (`S02`):** chấp nhận `cross_encoder_scores.csv` (`5ae3eeb6...`) không cần rerun inference dù thiếu execution log lúc chạy CUDA; offline parity với historical CS1 đạt `max_abs_delta = 1.1086e-05 <= 1e-4`, `0` top-10 mismatch.
  3. **D08:** `RESOLVED_WITH_LIMITATION` — chấp nhận *limited-independence* (bắt buộc công bố trong report), giữ khóa TEST tuyệt đối cho phát triển/tuning selector.
- Đóng gói hoàn tất `results/improvement_2b/b1_closure/b1_freeze_manifest.json`, `b1_freeze_checklist.md`, `b1_closure_audit_report.md`, và `b2_execution_handoff.md`. Chờ Research Owner tạo commit/tag freeze và cấp phép `b2_authorized=true`.