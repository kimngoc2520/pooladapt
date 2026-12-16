# PoolAdapt 2B — Protocol Reconciliation Record (v2.6-reconciled)

- **Ngày đối chiếu:** 2026-12-15
- **Phiên bản mới:** `v2.6-reconciled` (kế thừa và giữ nguyên lịch sử `v2.3`, `v2.4-draft`, `v2.5-draft`)
- **Trạng thái B1:** `B1_INCOMPLETE_BLOCKED` (`NOT_FROZEN`)
- **Trạng thái B2:** `NOT_AUTHORIZED` (`b2_authorized = false`)
- **Branch / HEAD khi đối chiếu:** `lkn/improvement_2b` @ `99360724c89ba6c5a0565c1e4dd4fe168fc4f465`

---

## 1. Authoritative Source Hierarchy & Coverage (All 15 Source Documents Checked)

| # | Source path | Trạng thái đọc | Vai trò trong reconciliation |
|---:|---|---|---|
| 1 | `improvement/improvement_2b/supervision/pooladapt_2b_protocol.md` (`v2.5-draft`) | READ (`288` dòng) | Protocol nền trực tiếp của 2B |
| 2 | `improvement/improvement_2b/supervision/decision_register.md` (`v2.5-draft`) | READ (`196` dòng) | Đăng ký quyết định owner D01–D08, S01–S02, B1-1.1/1.3 |
| 3 | `improvement/improvement_2b/supervision/pooladapt_2b_config.yaml` (`v2.5-draft`) | READ (`466` dòng) | Cấu hình chuẩn thực thi B1/B2 |
| 4 | `improvement/improvement_2b/supervision/feature_schema_manifest.json` | READ (`36` dòng) | Schema 11D & fingerprint chính thức |
| 5 | `improvement/improvement_2b/supervision/pooladapt_2b_feature_whitelist.md` | READ (`72` dòng) | Đặc tả whitelist 11 cột và retrieval audit |
| 6 | `improvement/improvement_2b/cs2_4_open_decisions.md` | READ (`55` dòng) | Đăng ký các câu hỏi mở `OD-A`..`OD-E` |
| 7 | `improvement/improvement_2b/cs2_4_protocol_decision_matrix.md` | READ (`51` dòng) | Bằng chứng CS1 theo từng budget `K` |
| 8 | `improvement/improvement_2b/cs2_4_supervision_decision_analysis.md` | READ (`60` dòng) | Phân tích khả thi 6 objective & `UNJUDGED`/zero-positive |
| 9 | `improvement/improvement_2b/cs2_4_evaluation_protocol.md` | READ (`69` dòng) | Quy ước CV, isolation, baseline, bootstrap, leakage |
| 10 | `improvement/improvement_2b/cs2_2_supervision_framework.md` | READ (`115` dòng) | Khung chuẩn hóa supervision không phụ thuộc dataset |
| 11 | `improvement/improvement_2b/cs2_2_objective_feasibility.md` | READ (`45` dòng) | Ma trận giả định và điều kiện loại bỏ từng objective |
| 12 | `improvement/improvement_2b/cs2_2_canonical_judgment_schema.md` | READ (`80` dòng) | Phân loại `RELEVANT` / `NON_RELEVANT` / `UNJUDGED` / `UNKNOWN` |
| 13 | `improvement/improvement_2b/cs2_2_cross_dataset_protocol.md` | READ (`51` dòng) | Phân tách within-dataset vs zero-shot vs adaptation |
| 14 | `improvement/improvement_2b/supervision_decision.md` | READ (`62` dòng) | Quyết định đóng CS-D v4 |
| 15 | `improvement/improvement_2b/cs_d_protocol.md` | READ (`238` dòng) | Giao thức CS-D v4 đã đóng băng (tham chiếu hạn chế, không mở lại) |

Không có tài liệu nào trong 15 nguồn bị thiếu (`NOT_FOUND = 0`).

---

## 2. Mapping CS2.4 Open Decisions (`OD-A..OD-E`) -> 2B Register (`D01..D08`, `S01..S02`)

| CS2.4 ID | Nội dung CS2.4 | Ánh xạ sang 2B `v2.5` -> `v2.6` | Trạng thái reconciled | Ghi chú hợp nhất |
|---|---|---|---|---|
| **OD-A** | Primary budget `K=20`, sensitivity `{10,30,50}`, Full-100 ref, `@10` fixed | **D04** | `APPROVED` | Khớp hoàn toàn với chứng cứ CS1 (`RRF(20)=0.712397`). `K=20` là primary pilot, không tuyên bố tối ưu phổ quát; đánh giá VALIDATION vẫn là exploratory. |
| **OD-B** | Chọn supervision objective từ 6 phương án | **D01** | `APPROVED` | Owner chốt `observed_qrels_utility` (counterfactual $\Delta\text{nDCG@10}$ trên CE đã regenerate, $R=32$, `SeedSequence`) + Ridge fixed ranking (D06), bác bỏ Teacher Imitation làm primary theo CS2.4 (`Oracle-Teacher(20) < RRF(20)`). |
| **OD-C1** | Chính sách cho `80,025` cặp `UNJUDGED` | **D02** | `APPROVED` | `UNJUDGED` nhận `gain=0` **chỉ theo quy ước metric nDCG**; tuyệt đối không chuyển thành `NON_RELEVANT`; bắt buộc báo cáo `judged@K` (mean/std) và hạn chế relevant-but-unjudged. |
| **OD-C2** | Chính sách cho `29` TRAIN / `6` VAL zero-positive queries | **D03** | `APPROVED` | Loại khỏi utility fitting, noise-gate denominator và CV scoring chọn alpha; giữ nguyên trong mọi đánh giá end-to-end (`647` / `162`) và báo cáo subgroup riêng. |
| **OD-D** | Feature contract & missingness/collinearity | **D05** + **S01** | `D05`: `APPROVED_WITH_CONDITION` | Chốt schema 11D pre-CE (`151df137...`), bỏ `entity_count` (100% rỗng), bỏ raw `bm25_score`/`dense_score` thay bằng within-pool z-score (`ddof=0`, floor `1e-12`), thay median imputer bằng điền cấu trúc + missing indicators. Tách hoàn toàn khỏi 12/13 feature của A1. |
| **OD-E** | GroupKFold CV, isolation, matched baselines, bootstrap/permutation, TEST lock | **D04** + **D06** + **D07** + **D08** + **S02** + **B1-1.3** | `D04,D06,D07,B1-1.3`: `APPROVED`; `S02`: `APPROVED_TO_REGENERATE`; `D08`: `PENDING_AUDIT` | Đồng bộ GroupKFold(5) theo `query_id`, `StandardScaler` fit trong fold, one-SE rule + `alpha_tolerance=1e-12`, noise gate (`τ=0.50`, `{0.3,0.5,0.7}`), paired bootstrap + sign-flip permutation `10,000` draws (`seed=42`), CE tie-break `(ce_score DESC, rrf_rank ASC, doc_id ASC)`, regenerate CE (`S02`), và audit lịch sử TEST (`D08`). |
| *(Ngoài CS2.4)* | Phân vai 2A/2B và framing bài báo | **S01** | `SCOPE_CLARIFIED_SUPERVISOR_CONFIRMATION_PENDING` | 2A (`how many`, `K(q)`) và 2B (`which`, `S(q)`, `|S(q)|=K(q)`) là hai nhánh song song bổ sung; contribution framing cuối vẫn chờ Supervisor xác nhận. |

---

## 3. Quyết định giữ lại và chuẩn hóa trong `v2.6-reconciled`

- `[VE]` Candidate pool cố định `N=100` từ `BM25 + Dense -> RRF(k=60)`; tie-break RRF `(-rrf_score, doc_id ASC)`.
- `[VE]` Primary `K=20`; sensitivity `K ∈ {10, 30, 50}`; `Full Rerank-100` là descriptive reference; evaluation cutoff cố định `@10`.
- `[VE]` Primary comparison duy nhất: `PoolAdapt-20` vs `Fixed Prefix-20`. `Fixed Prefix-K` cùng budget và `Full Rerank-100` là đối chứng bắt buộc; Random baseline dùng `200` draws không hoàn lại, `seed=42`.
- `[VE]` Metrics: `nDCG@10` primary; `Recall@10` và `MRR@10` secondary; kiểm định paired bootstrap `10,000` resamples và sign-flip permutation `10,000` resamples (`alpha=0.05`, add-one p-value) tại primary `K=20`; `MDE` tại `K=20` chỉ là sensitivity (`sd_diff` từ TRAIN CV OOF, không lấy từ VAL/TEST, không báo cáo observed power).
- `[VE]` Supervision target là `observed_qrels_utility` (tuyệt đối không gọi là ground-truth utility); `R=32` uniform without-replacement draws/budget/`(query_id, doc_id)`, `seed=42`, `numpy.random.SeedSequence` với SHA-256 stream key `(query_id, doc_id, budget)`.
- `[VE]` `UNJUDGED` nhận `gain=0` trong nDCG như quy ước metric; tuyệt đối không chuyển thành `NON_RELEVANT`. Zero-positive-in-pool queries (`29` TRAIN trong dữ liệu lịch sử) bị loại khỏi utility fitting, noise-gate denominator và CV alpha selection, nhưng giữ trong mọi đánh giá end-to-end.
- `[VE]` Feature schema 11D khớp chính xác `feature_schema_manifest.json` (`151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f`), có parity code giữa `improvement/improvement_2b/features_2b.py` và `src/pooladapt/features.py::build_features_2b`.
- `[VE]` Model & selection: `Ridge`, `GroupKFold(n_splits=5)` theo `query_id`, `alpha` grid 9 giá trị `1e-4..1e4`, one-SE rule trên CV `nDCG@10` tại `K=20`, với `alpha_tolerance = 1e-12` (`mean_score >= best_mean_score - best_se - 1e-12`).
- `[VE]` Noise gate là B2 entry criterion: primary `τ=0.50`, sensitivity `τ ∈ {0.3, 0.5, 0.7}`, `ε=1e-12`, coverage `≥ 0.50`, `SE/abs(mean)` report-only. Fail -> `NOISE_GATE_FAIL`, dừng.
- `[VE]` VALIDATION (`162`) đã được xem trong CS1/CS-D nên chỉ mang tính exploratory, không phải independent confirmation; TEST (`300`) khóa hoàn toàn với feature selection, utility, threshold, alpha và phát triển selector.
- `[VE]` Historical CE cache (`cs1_cross_encoder_cache_scores.csv`) chỉ dùng để kiểm parity, **không** dùng sinh utility labels; utility labels B2 bắt buộc dùng pinned regenerated CE cache (`S02`).

---

## 4. Quyết định KHÔNG chấp nhận / Bác bỏ & Lý do

1. **Teacher Imitation làm mục tiêu chính:** Bác bỏ (`[VE]`, CS1 & `cs2_2_objective_feasibility.md`) vì `Full Rerank` (`0.706328`) thấp hơn `RRF(20)` (`0.712397`) và `Oracle-Teacher(10) - RRF(10) = +0.001060` chỉ bằng `0.066x` MDE sơ bộ. Chỉ giữ làm đối chiếu mô tả.
2. **PU learning / propensity weighting làm phương án mặc định:** Không duyệt (`[UA]` chưa kiểm chứng) vì giả định SCAR có khả năng bị vi phạm bởi pooling bias của BM25+Dense+RRF và chưa có nghiên cứu propensity/class prior $\pi_P$ độc lập.
3. **Thay đổi supervision target sang Pairwise / Listwise trực tiếp hoặc hạ `τ`:** Không duyệt; giữ nguyên `observed_qrels_utility` + Ridge + ngưỡng noise gate khóa sẵn trước B2.
4. **Dùng CS2.5 pilot (30 cặp) làm qrels / negatives:** Cấm tuyệt đối (`REQUIRES_MANUAL_REVIEW`, không có human adjudication thứ 3, `NOINFO` không được chuyển thành `NON_RELEVANT`).
5. **Điều kiện hóa theo budget (`B`, `B/100`) hoặc đổi sensitivity `K` thay `K=20`:** Bác bỏ (vi phạm `D01` fixed ranking và `D04` primary contrast).
6. **Tiếp tục feature/rule fishing trên CS-D v4 hoặc gộp 2A + 2B thành một contribution mới:** Cấm (`supervision_decision.md` đã đóng CS-D với `0/9` primary rules đạt).

---

## 5. Phân loại bằng chứng: `[VE]` vs `[INF]` vs `[UA]`

- **Verified Evidence `[VE]`:** Counts split/pool (`809` dev queries, `80,900` pairs, `919` dev positives, `875` in-pool positives, `80,025` `UNJUDGED`, `29` TRAIN / `6` VAL zero-positive pools); CS1 RRF/Teacher headroom; CS-D closure `0/9`; schema 11D code + hash `151df137...`; `rank-bm25==0.2.2` pin & runtime check; 202 unit/synthetic tests PASS; model bundle hashes trong `results/improvement_2b/b1_preflight/preflight_report.json`; bằng chứng lịch sử trong `experiments/` & `docs/phase2_final_evaluation.md` cho thấy `qrels/test.tsv` đã từng được đọc ở Phase 1/2.
- **Inference `[INF]`:** Một số phát hiện CS1 (`RRF(20) > Full Rerank`) suy ra việc dùng `observed_qrels_utility` với Ridge có thể ít rủi ro overfitting hơn Teacher Imitation, nhưng chưa có bằng chứng thực nghiệm về hiệu quả trên SciFact vì B2 chưa chạy.
- **Unresolved Assumptions `[UA]`:**
  1. `UNJUDGED` được xử lý bằng `gain=0` theo metric convention có đủ ít relevant-but-unjudged tại top ranks để không làm sai lệch thứ tự utility.
  2. Counterfactual draws đồng đều (`R=32`) phản ánh đủ thứ tự phân biệt ở inference-time Top-K.
  3. Mức độ ảnh hưởng lịch sử của Phase 1/2 TEST access đối với các quyết định thiết kế sau này (`D08` — chưa thể kiểm chứng đầy đủ).

---

## 6. Giới hạn bắt buộc (Mandatory Limitations)

1. **Positive-only qrels:** SciFact qrels chỉ có nhãn dương (`score=1`), không có explicit judged negatives (`0` `NON_RELEVANT`).
2. **Relevant-but-unjudged bias:** Ứng viên liên quan chưa được đánh giá sẽ nhận `gain=0` theo quy ước nDCG, làm tiện ích ước lượng thiên lệch giảm.
3. **Uniform context mismatch:** Utility $\hat y_{q,i,B}$ đo trên context ngẫu nhiên đều, có thể khác phân phối ứng viên trong Top-K khi suy luận thật.
4. **Coverage ≠ Completeness:** `judged@K` chỉ phản ánh độ phủ đánh giá hiện có trong qrels dương tính, không chứng minh tập đánh giá đầy đủ.
5. **Diễn giải đúng CS-D v4:** Kết quả âm `0/9` của CS-D v4 chỉ bác bỏ các heuristic đã đăng ký (`R1–R3`), không chứng minh learned candidate selector thất bại.
6. **Vai trò Full Rerank-100 & Cost:** Full Rerank-100 không phải trần chất lượng (`0.706328 < RRF(20) 0.712397`), và không được dùng compression ratio đơn lẻ để kết luận hiệu quả.

---

## 7. Trạng thái B1/B2 & Lịch sử thay đổi

- **Change log:** Đối chiếu v2.5-draft + CS2.4 (`OD-A..E`) + CS2.2 + quyết định đóng CS-D + làm rõ kỹ thuật `alpha_tolerance = 1e-12` + kiểm toán repo/code/artifacts B1 ngày 2026-12-15 -> ban hành `v2.6-reconciled`.
- **Trạng thái B1:** `B1_INCOMPLETE_BLOCKED` (`NOT_FROZEN`) — còn thiếu regenerated TRAIN+VALIDATION candidate/retrieval artifacts + runtime manifest, regenerated pinned CE scores/manifest tại repo, hoàn tất audit D08, xác nhận supervisor S01, và freeze commit/tag.
- **Trạng thái B2:** `NOT_AUTHORIZED` (`b2_authorized = false`). Không sinh utility labels thật, không chạy noise gate thật, không train Ridge.

## 8. B1 Closure Audit & Governance Update (2026-12-15)

- **Technical Audit Update (`results/improvement_2b/b1_closure/interim_audit.md`):**
  - Đã nhập và kiểm tra `improvement/artifacts_import/` (`147` files; `9/9` hash trong `manifest.json` khớp raw bytes). Cache Cross-Encoder `cross_encoder_scores.csv` (`5ae3eeb6...`, `80,900` cặp, `647` TRAIN + `162` VAL, tất cả hữu hạn) vượt qua kiểm tra tính toàn vẹn (§6.1) và khớp offline với historical CS1 cache (`max_abs_delta = 1.108646e-05`, `0` sai khác top-10 -> `BEHAVIORALLY_EQUIVALENT`), nhưng snapshot-to-cache binding giữ `UNVERIFIABLE` (thiếu execution timestamp/log/library versions tại thời điểm inference trong `manifest.json`).
  - `candidate_features_rebuilt.csv` (CUDA) khớp `cross_encoder_scores.csv` `0` diffs trên `rrf_rank` và khớp `features_2b_11d/candidate_features_11d.csv` qua `features_2b.build_features` (`8.88e-16`), nhưng có `3` `dense_rank` / `2` `rrf_rank` sai khác so với CPU `regenerated_candidate_pool.csv` và historical `candidate_features.csv` do làm tròn float32 CUDA (`3.874e-07`), trong khi `retrieval_parity.json` nhập khẩu không ghi tên file tham chiếu (`UNVERIFIABLE`).
- **Governance Update (2026-12-15):**
  - `D08`: Ghi nhận theo phát biểu của Research Owner trong task prompt ngày `2026-12-15` là **`RESOLVED_WITH_LIMITATION`** với 2 giới hạn tách biệt (selector isolation forward commitment vs. design-choice contamination do Phase 1/2 đã mở `qrels/test.tsv`).
  - `S01`: Ghi nhận xác nhận riêng của Research Owner (`2026-12-15`), nhưng `S01` giữ **`PENDING_SUPERVISOR`** (gating B1 freeze theo §9.1 protocol và §4.1 decision register); đã tạo `results/improvement_2b/b1_closure/supervisor_request.md`.
- **Trạng thái hiện tại:** `B1_INCOMPLETE_BLOCKED` (`NOT_FROZEN`); `b2_authorized = false`.
