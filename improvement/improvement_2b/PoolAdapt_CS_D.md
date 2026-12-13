# PoolAdapt Improvement 2B — Candidate-level Diagnostic Study (CS-D)

&#x20;**Mục đích:** Diagnostic study, không huấn luyện model\
&#x20;**Dataset:** SciFact Development — TRAIN 647 + VALIDATION 162 = 809 queries\
&#x20;**TEST:** 300 queries, không truy cập\
&#x20;**Candidate pool:** 100 candidates/query (hybrid BM25 + Dense → RRF)\
&#x20;**Cross-Encoder:** tái sử dụng cache hiện có, 80,900 candidate pairs

> **Cảnh báo về split:** VALIDATION đã được dùng trong CS1 và khi chọn K=20. TRAIN/VALIDATION chỉ dùng để kiểm tra tính nhất quán nội bộ; VALIDATION không phải holdout độc lập.

## 0. Thay đổi so với v3

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | Mức 1 chuyển sang kiểm định incremental AUC so với `−rrf_rank` trên cùng candidate pairs | AUC khác 0.5 chưa chứng minh feature có giá trị bổ sung ngoài vị trí RRF |
| 2 | AUC feature và reference dùng cùng query, cùng bin và cùng positive–negative pairs đủ điều kiện | Bảo đảm phép so sánh paired và tránh khác biệt do missingness |
| 3 | Chốt `rrf_margin` bằng cách tái sử dụng `local_rrf_margin` hiện có sau khi xác minh implementation | Không tự suy diễn định nghĩa “candidate liền kề” |
| 4 | Chốt Random sampling không hoàn lại, tách seed variability khỏi query variability | Tăng khả năng tái lập |
| 5 | Định nghĩa fallback rate ở cấp slot và cấp query | Tránh mơ hồ khi áp dụng ngưỡng DEGENERATE |
| 6 | Đổi cách diễn giải MDE thành preliminary detectable-effect reference | Không nhầm heuristic với power analysis hoặc significance threshold |
| 7 | Chuyển governance sang owner approval/freeze | Đây là nhánh cá nhân, không cần group approval |

## 1. Câu hỏi nghiên cứu

> Các tín hiệu trước reranking, đặc biệt sparse–dense disagreement, có nhận diện được candidate mà Cross-Encoder đưa vào Top-10 **khi đã kiểm soát vị trí RRF** hay không? Một rule dựa trên các tín hiệu này có đạt nDCG\@10 tốt hơn Fixed Prefix và Random ở cùng ngân sách reranking hay không?

Phạm vi trả lời:

- RQ2: giá trị diagnostic của tín hiệu sparse–dense ngoài vị trí RRF.
- RQ3, phần rule-based: các rule candidate-level với matched budget.
- Không trả lời RQ3 cho learned selector, không trả lời RQ4.
- Không huấn luyện selector hoặc thay đổi model hiện có.

## 2. Phạm vi dữ liệu và nguyên tắc

1. Chỉ dùng dữ liệu Development (809 query, 80,900 cặp).
2. Không huấn luyện model; không truy cập TEST.
3. Không chạy Cross-Encoder inference; chỉ đọc cache.
4. CE score, CE rank và qrels **không** được vào feature extractor hay rule ở bất kỳ bước nào.
5. Không thêm feature, đổi rule, đổi cửa sổ hoặc đổi T sau khi xem kết quả.
6. Không ghi đè artifact của 2A, CS1 hoặc CS4-N.
7. Không diễn giải UNJUDGED là negative đã xác minh.
8. Mọi biến thể phát sinh sau khi xem kết quả được ghi là post-hoc exploratory và không đưa vào kết luận.

## 3. Feature contract

### 3.1. Feature đóng băng

| Feature       | Định nghĩa                                  | Ghi chú chiều                                                             |
| ------------- | ------------------------------------------- | ------------------------------------------------------------------------- |
| `rrf_rank`    | Hạng RRF 1–100                              | Nhỏ hơn = tốt hơn                                                         |
| `bm25_rank`   | Hạng BM25                                   | Nhỏ hơn = tốt hơn                                                         |
| `dense_rank`  | Hạng Dense                                  | Nhỏ hơn = tốt hơn                                                         |
| `abs_disp`    | \|bm25_rank − dense_rank\|                  | Lớn = bất đồng mạnh                                                       |
| `signed_disp` | bm25_rank − dense_rank                      | **Dương = Dense xếp candidate tốt hơn BM25; âm = BM25 xếp tốt hơn Dense** |
| `rrf_margin`  | Giá trị `local_rrf_margin` đã có trong candidate feature artifact | Chỉ sử dụng sau khi preflight xác minh công thức, chiều, đơn vị và cách xử lý candidate đầu/cuối ranking; không tự tính lại                                                      |

**Điều kiện freeze đối với `rrf_margin`:** trước khi chạy, phải đọc implementation tạo `local_rrf_margin` và ghi nguyên văn công thức vào manifest/report (bao gồm candidate liền kề là predecessor hay successor, phép trừ có dấu hay trị tuyệt đối, và cách xử lý rank biên). Nếu không xác minh được định nghĩa từ code/artifact hiện có, `rrf_margin` chuyển thành `NOT_EVALUABLE` và phải được loại khỏi họ kiểm định chính trước khi freeze; không được tự chọn công thức thay thế sau khi xem kết quả.

### 3.2. Missingness

Nếu candidate không xuất hiện trong một retriever:

- Lưu rank sentinel = 101 chỉ để lưu trữ; ghi cờ `missing_bm25`, `missing_dense`. Không coi sentinel là rank quan sát thực.
- Không tính `abs_disp`, `signed_disp` cho candidate thiếu một trong hai rank.
- Không xem missingness là disagreement.

Phạm vi đánh giá từng feature:

- `bm25_rank`: chỉ candidate có BM25 rank. `dense_rank`: chỉ candidate có Dense rank.
- `abs_disp`, `signed_disp`: chỉ candidate có cả hai rank.
- `rrf_rank`, `rrf_margin`: mọi candidate có giá trị hợp lệ.

### 3.3. Tie-breaking

Không fit scaler, không dùng random tie-break. Thứ tự: (1) rule score theo chiều ưu tiên; (2) `rrf_rank` tăng dần; (3) `candidate_id` theo thứ tự từ điển.

## 4. Cửa sổ chọn candidate

| Cửa sổ  | Vai trò     | Khoảng RRF rank       |
| ------- | ----------- | --------------------- |
| **W50** | **Primary** | 11–50 (40 candidate)  |
| W100    | Exploratory | 11–100 (90 candidate) |

**Căn cứ đóng băng (mô tả từ CS1, không chọn bằng cách thử nhiều cửa sổ):** trong 129 positive nằm ngoài Prefix-10, có 62 ở rank 11–20, 21 ở rank 21–30, 29 ở rank 31–50 và chỉ 17 ở rank 51–100. Cửa sổ 11–50 chứa 112/129 (86.8%) positive; 50 cũng là K lớn nhất đã dùng trong 2B.

Cửa sổ này **không** nhằm giúp rule thắng: nó loại bỏ ưu thế cấu trúc của Fixed Prefix (prior theo rank), để phần còn lại phản ánh giá trị của disagreement. Kết quả W100 vẫn được báo cáo nhưng không vào tiêu chí quyết định.

## 5. Nhãn diagnostic (offline)

Chỉ xét candidate có `rrf_rank` ≥ 11.

### 5.1. L1 — CE-promoted (chính)

L1 = 1 nếu candidate nằm trong Top-10 của Full Rerank (xếp hạng trên toàn bộ 100 candidate), ngược lại 0. Nhãn luôn tính từ Full Rerank 100, kể cả khi phân tích giới hạn trong W50.

L1 đo hành vi của Cross-Encoder, không phải relevance ground truth.

### 5.2. L2 — mô tả có điều kiện

Trong nhóm qrels-positive nằm ngoài Prefix-10: tỷ lệ được CE đưa vào Top-10, theo bin RRF rank. Chỉ thống kê mô tả; không tính qua "không-qrels = negative"; không đưa vào họ giả thuyết. Nếu số query/candidate quá nhỏ, không suy luận.

### 5.3. Giới hạn nhãn

Qrels positive-only; candidate không có qrels-positive có thể là UNJUDGED. Không nhãn nào là fully judged relevance.

## 6. Phân tích mức 1 — Enrichment

### 6.1. Bin RRF rank

Bin: **11–20, 21–30, 31–50** (primary); 51–100 (exploratory).

### 6.2. Họ giả thuyết chính: incremental stratified AUC so với RRF rank

Features kiểm định chính: `abs_disp`, `signed_disp`, `rrf_margin` (chỉ feature đã vượt điều kiện xác minh ở mục 3.1).

Mục tiêu không chỉ là xác định feature có AUC khác 0.5, mà là kiểm tra feature có phân biệt CE-promoted tốt hơn thông tin vị trí RRF hay không.

Với mỗi query q và feature f:

1. Chia candidate theo ba bin primary: 11–20, 21–30, 31–50.
2. Trong mỗi bin, chỉ tạo các cặp (positive, negative) mà cả hai candidate đều có giá trị hợp lệ của f.
3. Trên **chính xác cùng tập candidate pairs**, tính:
   - `AUC_strat(q,f)`: concordance của feature f.
   - `AUC_strat_ref(q,f)`: concordance của `−rrf_rank`.
4. Tính hiệu số paired:

\[
\Delta AUC_f(q)=AUC_{strat}(q,f)-AUC_{strat,ref}(q,f)
\]

Trong đó:

\[
AUC_{strat}(q,f)=
\frac{\sum_b(C_{b,f}+0.5T_{b,f})}
{\sum_b(n^+_{b,f}\times n^-_{b,f})}
\]

`C` là số cặp positive–negative được xếp đúng chiều; `T` là số cặp hòa điểm. Tổng được tính trên ba bin primary. Reference `−rrf_rank` phải sử dụng đúng các cặp positive–negative mà feature f sử dụng, không được tính trên tập rộng hơn.

- Query đủ điều kiện khi tổng số positive–negative pairs hợp lệ trên ba bin ≥ 1.
- Tập query đủ điều kiện được xác định riêng cho từng feature.
- Thống kê chính: macro-average của `ΔAUC_f(q)` trên các query đủ điều kiện, mỗi query có trọng số bằng nhau.
- H0: mean `ΔAUC_f = 0`; kiểm định hai chiều.
- Feature score direction được freeze trước khi chạy:
  - `abs_disp` → `abs_disp` (giá trị lớn hơn đứng trước).
  - `signed_disp` → `signed_disp` (giữ nguyên dấu; không đảo chiều sau khi xem kết quả).
  - `rrf_margin` → dùng chiều đúng theo implementation đã xác minh và ghi trong manifest. Nếu implementation không xác định được chiều hợp lý, loại khỏi họ chính trước khi freeze.
- Họ Holm chính gồm ba kiểm định incremental AUC; nếu `rrf_margin` không qua preflight và bị loại trước freeze, họ kiểm định còn hai feature.

**Diễn giải:** `ΔAUC > 0` cho thấy feature có khả năng phân biệt CE-promoted tốt hơn `−rrf_rank` trong phạm vi candidate pairs và query đủ điều kiện. `ΔAUC ≤ 0` không chứng minh feature hoàn toàn không có tín hiệu; nó chỉ không cho thấy incremental discrimination theo score direction đã đăng ký. Với `signed_disp`, AUC dưới 0.5 biểu thị quan hệ ngược chiều với hướng score đã đăng ký; không được đảo dấu hậu nghiệm để tìm kết quả thuận lợi.

### 6.3. Vai trò của stratification và giới hạn

Bin stratification giảm confounding do khác biệt lớn về RRF rank nhưng không kiểm soát hoàn toàn rank variation bên trong từng bin. Do đó:

- Kết quả mức 1 được diễn giải là **incremental discrimination beyond coarse RRF-rank stratification**, không phải bằng chứng nhân quả hoặc kiểm soát hoàn toàn RRF rank.
- Báo cáo thêm AUC của `−rrf_rank` trên cùng candidate pairs làm reference.
- Báo cáo phân tích mô tả theo từng bin để thấy feature hoạt động ở vùng rank nào.
- Không tuyên bố đã loại bỏ hoàn toàn ảnh hưởng của RRF rank.

### 6.4. Phân tích mô tả (không vào họ chính)

- AUC không phân tầng của `rrf_rank`, `bm25_rank`, `dense_rank`, `abs_disp`, `signed_disp`, `rrf_margin` trên W50 và W100.
- AUC stratified của từng feature theo từng bin.
- AUC stratified của `−rrf_rank` trên đúng tập candidate pairs dùng cho feature tương ứng.
- L2 như mục 5.2.
- AUC feature so với 0.5 chỉ là mô tả; không dùng làm tiêu chí kết luận incremental value.
- W100 và bin 51–100 là exploratory.

### 6.5. Thống kê (mức 1)

- Paired query bootstrap 10,000 lần cho CI 95% của mean `ΔAUC_f`; resample query trong tập eligible của từng feature.
- Paired sign-flip permutation trên `ΔAUC_f(q)`, 10,000 hoán vị, hai chiều.
- Seed và luồng ngẫu nhiên lấy từ `SeedSequence` theo mục 8.
- Holm correction trên họ incremental tests đã freeze.
- **Tiêu chí significance duy nhất:** Holm-adjusted p < 0.05. CI 95% mô tả độ bất định, không thay thế kiểm định.
- Lưu cả `eligible_query_count`, `eligible_pair_count`, macro AUC feature, macro AUC reference, mean delta, CI, raw p và Holm-adjusted p.

## 7. Phân tích mức 2 — Rule-based selection với matched budget

### 7.1. Rule cố định (không tham số)

| Rule | Score (chọn giá trị lớn nhất trước) | Diễn giải                                 |
| ---- | ----------------------------------- | ----------------------------------------- |
| R1   | `+signed_disp`                      | **Dense-favored**: Dense xếp tốt hơn BM25 |
| R2   | `−signed_disp`                      | **BM25-favored**: BM25 xếp tốt hơn Dense  |
| R3   | `abs_disp`                          | Disagreement lớn, không phân biệt chiều   |
| R4   | `−rrf_rank`                         | Fixed Prefix đối chứng                    |

Rule chọn m giá trị lớn nhất trong cửa sổ kể cả khi điểm không dương (không ngưỡng, theo thiết kế). R4 trong W50 phải tái tạo chính xác Fixed Prefix-T.

### 7.2. Ngân sách

Giữ Prefix-10; chọn thêm m = T − 10 candidate **trong cửa sổ** (W50 là primary).

| T  | Prefix-10 |          Bổ sung m |
| -- | --------: | -----------------: |
| 10 |        10 | 0 (mốc tham chiếu) |
| 15 |        10 |                  5 |
| 20 |        10 |                 10 |
| 30 |        10 |                 20 |

Tổng số candidate rerank/query phải bằng T. Ở T=30 trong W50, rule chọn 20/40 candidate; cần ghi nhận khi diễn giải vì ngân sách này làm rule khó khác Prefix hơn.

### 7.3. Fallback và preflight

Rule R1–R3 chỉ chấm điểm candidate trong cửa sổ có cả BM25 và Dense rank. Nếu không đủ m candidate đủ điều kiện, lấp slot còn thiếu bằng candidate chưa chọn trong cùng cửa sổ có `rrf_rank` nhỏ nhất. Ghi riêng candidate fallback.

**Preflight (chỉ dùng pool, không dùng CE/qrels):** tính tỷ lệ slot fallback dự kiến cho từng (rule, T, cửa sổ) và lưu `preflight_fallback.csv`.

Định nghĩa fallback rate:
- `overall_fallback_rate` = tổng fallback slots / tổng slot bổ sung trên toàn bộ query.
- `mean_query_fallback_rate` = trung bình fallback rate theo query; báo cáo bổ sung.
- Query có m=0 không tham gia mẫu số.

**Ngưỡng đăng ký trước:** nếu `overall_fallback_rate` của một (rule, T) > 30% slot bổ sung trên ALL, ô đó gắn nhãn DEGENERATE: vẫn báo cáo nhưng **không được dùng để thỏa tiêu chí 1** (rule gần như là Fixed Prefix ở ô đó). Lưu thêm phân bố fallback/query và số query có fallback.

### 7.4. Baseline và Random

Với từng T: Fixed Prefix-T; Random-T chọn m candidate **không hoàn lại** trong cùng cửa sổ, sau khi loại candidate thuộc Prefix-10. Dùng seed 0–4 với `numpy.random.default_rng(seed)`.

Random selection phải deterministic theo cặp (query_id, T, seed); thứ tự candidate trong mỗi query được lấy từ pool đã sắp xếp ổn định theo `candidate_id` trước khi sampling. Ghi seed và selected candidate IDs vào output/manifest.

Random báo cáo mean và SD qua 5 seed; không gộp SD qua seed với biến thiên qua query. Giá trị Random theo query dùng để so sánh là trung bình metric của query đó qua 5 seed. Paired query bootstrap so sánh rule với vector mean-per-query này; SD qua seed được báo cáo riêng như seed sensitivity.

### 7.5. Metrics

Chính: nDCG\@10. Phụ: Recall\@10, số cặp rerank thực tế/query, số và tỷ lệ fallback. Không dùng compression ratio hay latency lịch sử làm bằng chứng.

### 7.6. Reporting split

ALL (809), TRAIN (647), VALIDATION (162), báo cáo riêng. **Họ kiểm định chính chỉ tính trên ALL.**

### 7.7. So sánh và thống kê (mức 2)

- **Họ chính:** 3 rule × 3 ngân sách (T = 15, 20, 30), cửa sổ W50, so với Fixed Prefix-T, trên ALL → 9 kiểm định, Holm.
- Họ exploratory riêng: cùng 9 so sánh trong W100, Holm riêng, không vào quyết định.
- Rule vs Random: báo cáo mô tả.
- CI 95%: paired query bootstrap 10,000 lần (cùng query indices cho hai phương pháp). P-value: paired sign-flip permutation, 10,000 hoán vị, hai chiều, trên hiệu số nDCG\@10 theo query.
- **Tiêu chí significance duy nhất:** Holm-adjusted p < 0.05 với hiệu số dương. CI 95% là mô tả.

## 8. Hằng số thống kê (đóng băng)

| Mục                   | Giá trị                                                                                                  |
| --------------------- | -------------------------------------------------------------------------------------------------------- |
| Seed gốc              | `20261205`, dùng `numpy.random.SeedSequence` rồi spawn con cho bootstrap, permutation, và các luồng khác |
| Seed Random selection | 0, 1, 2, 3, 4                                                                                            |
| Bootstrap             | 10,000                                                                                                   |
| Permutation           | 10,000, sign-flip, hai chiều                                                                             |
| α                     | 0.05                                                                                                     |
| Hiệu chỉnh            | Holm, theo họ đã nêu                                                                                     |
| Đơn vị lấy mẫu        | Query                                                                                                    |

## 9. Tiêu chí quyết định (đăng ký trước)

Một rule được **giữ làm giả thuyết cho nghiên cứu tiếp** chỉ khi đồng thời:

1. Ở ít nhất một T (ô không DEGENERATE), trong W50 và trên ALL: hiệu số nDCG\@10 so với Fixed Prefix-T dương và **Holm-adjusted p < 0.05** (họ 9).
2. Cùng T: hiệu số so với Random (trung bình 5 seed) dương.
3. Hiệu số cùng chiều dương ở TRAIN và VALIDATION (kiểm tra nhất quán nội bộ, không phải xác nhận độc lập).
4. Hiệu số ≥ preliminary detectable-effect reference của chính phép so sánh đó: `2.8 × SD(Δq) / √n`. Đây là heuristic dựa trên xấp xỉ hai phía (α=0.05, power=0.80), tính từ cùng dữ liệu; **không phải power analysis chính thức, không điều chỉnh theo Holm và không phải significance threshold**. Báo cáo riêng điều kiện này, không gọi là ngưỡng bảo thủ.

Nếu không rule nào đạt cả bốn điều kiện:

> Trong phạm vi SciFact Development, các feature và rule sparse–dense đã đăng ký không chọn được candidate tốt hơn Fixed Prefix ở cùng ngân sách reranking.

Không diễn giải thành bằng chứng candidate-level selective reranking nói chung không khả thi. Kết quả mức 1 được trình bày độc lập: một rule có thể thất bại dù disagreement có tín hiệu enrichment, và ngược lại; báo cáo cả hai.

## 10. Giới hạn

1. Một dataset (SciFact), một Cross-Encoder.
2. CE cache chưa có hash tham chiếu chính thức (chỉ OBSERVED_ONLY).
3. Qrels positive-only; đa số candidate là UNJUDGED.
4. 35 query không có positive trong pool (29 TRAIN, 6 VALIDATION); trần nDCG\@10 theo độ phủ pool ≈ .957.
5. VALIDATION đã được dùng ở CS1 và khi chọn K=20.
6. Prefix-20 đã ≥ Full Rerank, nên headroom thực tế cho rule rất nhỏ; kết quả không có ý nghĩa thống kê không chứng minh rule vô ích trên dataset khác.
7. Phân tầng theo bin vẫn còn confound dư theo rank trong bin.
8. Chọn W50 dựa trên mô tả phân bố của CS1 (cùng dữ liệu Development).
9. Số cặp rerank là cost proxy, không phải latency; không có latency end-to-end xác minh.
10. L1 là hành vi Cross-Encoder, không phải relevance đầy đủ.
11. MDE sơ bộ; nhiều phép so sánh exploratory không hiệu chỉnh chéo họ.
12. Không tự động tổng quát hóa sang FiQA, HotpotQA hay dataset khác.

## 11. Artifacts đầu ra

Thư mục mới: `improvement/improvement_2b/results/cs_d/`

- `preflight_fallback.csv`
- `enrichment_stratified.csv` (họ chính, W50 bins) và `enrichment_descriptive.csv`
- `rule_comparison.csv` (primary W50) và `rule_comparison_w100_exploratory.csv`
- `per_query_deltas.csv`
- `l2_positive_diagnostic.csv`
- `cs_d_summary.json`, `manifest.json`
- `improvement_2b_cs_d_report.md`

Tối thiểu cho `enrichment_stratified.csv`: feature, window, eligible_query_count, eligible_pair_count, auc_strat_feature_macro, auc_strat_rrf_reference_macro, mean_delta_auc, ci95_lower, ci95_upper, raw_p, holm_p, status.

Tối thiểu cho `rule_comparison.csv`: split, window, rule, budget_T, mean_ndcg10, mean_recall10, mean_reranked_pairs, fallback_count, overall_fallback_rate, mean_query_fallback_rate, degenerate_flag, delta_vs_fixed_prefix, ci95_lower, ci95_upper, raw_p, holm_p, delta_vs_random, mde_preliminary, decision_status.

`cs_d_summary.json` ghi: protocol version/hash, split counts, số query/candidate đủ điều kiện, feature contract, định nghĩa rule/window, seed, các họ hiệu chỉnh, MDE từng so sánh, PASS/FAIL/NOT_EVALUABLE cho từng tiêu chí, kết luận.

`manifest.json` ghi: protocol hash, owner approval/freeze date và owner, git HEAD + trạng thái worktree, đường dẫn và hash input (CE cache OBSERVED_ONLY, pool, qrels, script), lệnh chạy, phiên bản Python/package, seed, số query/candidate vào/ra, trạng thái TEST lock, deviation nếu có.

## 12. Quy tắc vận hành

**Trước khi chạy:**

1. Owner tự xác nhận protocol v4; ghi owner approval/freeze date; tính và lưu protocol hash.
2. Kiểm tra schema và số lượng: 809 query, 100 candidate/query.
3. Xác minh query ID và candidate ID khớp giữa pool, CE cache và qrels.
4. Xác minh script không đọc TEST.
5. Đối chiếu code tạo `local_rrf_margin`; ghi công thức, chiều và cách xử lý biên vào manifest. Nếu không xác minh được, dừng trước khi chạy và sửa protocol/họ giả thuyết.
6. Kiểm tra deterministic Random sampling trên một fixture nhỏ; xác minh không hoàn lại và không giao với Prefix-10.
7. Chạy preflight fallback (chỉ pool); ghi cả overall và mean-query fallback rates vào manifest.
8. Output directory mới, không ghi đè.

**Khi chạy:** chỉ đọc Development; không CE inference; không training; không tuning; không retry để đổi kết quả.

**Sau khi chạy:**

1. Kiểm tra mỗi query chọn đúng T candidate.
2. Kiểm tra R4 (W50) khớp Fixed Prefix-T.
3. Kiểm tra matched budget, tie-breaking, fallback.
4. Kiểm tra paired comparison và Holm.
5. Báo cáo cả kết quả âm lẫn dương, kèm failure analysis.

## 13. Trạng thái phê duyệt

**CS-D v4 — PROPOSED, chưa được phép chạy.**

Chỉ chuyển sang `APPROVED/FROZEN BY OWNER` khi owner xác nhận: feature contract và quy ước dấu; định nghĩa L1/L2; định nghĩa implementation của `rrf_margin`; cửa sổ W50/W100; incremental AUC và họ Holm; rule/fallback/ngưỡng 30%; Random sampling; hằng số thống kê; cách diễn giải MDE; tiêu chí quyết định; yêu cầu output/provenance. Sau khi freeze, ghi protocol hash và ngày freeze. Mọi thay đổi sau freeze phải được ghi thành deviation; nếu thay đổi ảnh hưởng hypothesis, feature, window, rule hoặc statistical family thì phải tạo protocol version mới trước khi chạy.

CS-D không chứng minh learned selector hiệu quả và không thay thế đánh giá trên dataset held-out.