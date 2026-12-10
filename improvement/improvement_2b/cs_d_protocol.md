# PoolAdapt Improvement 2B — Candidate-level Diagnostic Study (CS-D) [FROZEN PROTOCOL: CS-D v4]

- **Protocol Version:** `CS-D v4`
- **Freeze Status:** `FROZEN BY OWNER` (frozen from authoritative source `improvement/improvement_2b/PoolAdapt_CS_D.md`, SHA-256 `bcb190507f096273df1fe4d30082b60fc4eae68f0ec01d92cbd8edbedc2a42ce`)
- **Freeze Date (UTC):** `2026-12-09T11:46:00Z`
- **Governance:** Individually managed research branch (owner = user; group approval not required).
- **Deviations from Source Document (`PoolAdapt_CS_D.md`):** `none` (all research definitions, labels, features, windows, rules, fallback rules, seeds, statistical tests, and decision criteria are preserved verbatim/faithfully; §13 status transitions from `PROPOSED` to `FROZEN` upon this freeze).
- **Mục đích:** Diagnostic study, không huấn luyện model
- **Dataset:** SciFact Development — TRAIN 647 + VALIDATION 162 = 809 queries
- **TEST:** 300 queries, không truy cập (strictly locked)
- **Candidate pool:** 100 candidates/query (hybrid BM25 + Dense → RRF)
- **Cross-Encoder:** tái sử dụng cache hiện có (`improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv`), 80,900 candidate pairs

> **Cảnh báo về split:** VALIDATION đã được dùng trong CS1 và khi chọn K=20. TRAIN/VALIDATION chỉ dùng để kiểm tra tính nhất quán nội bộ; VALIDATION không phải holdout độc lập.

---

## 0. Thay đổi so với v3 (Preserved from Source)

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | Mức 1 chuyển sang kiểm định incremental AUC so với `−rrf_rank` trên cùng candidate pairs | AUC khác 0.5 chưa chứng minh feature có giá trị bổ sung ngoài vị trí RRF |
| 2 | AUC feature và reference dùng cùng query, cùng bin và cùng positive–negative pairs đủ điều kiện | Bảo đảm phép so sánh paired và tránh khác biệt do missingness |
| 3 | Chốt `rrf_margin` bằng cách tái sử dụng `local_rrf_margin` hiện có sau khi xác minh implementation | Không tự suy diễn định nghĩa “candidate liền kề” |
| 4 | Chốt Random sampling không hoàn lại, tách seed variability khỏi query variability | Tăng khả năng tái lập |
| 5 | Định nghĩa fallback rate ở cấp slot và cấp query | Tránh mơ hồ khi áp dụng ngưỡng DEGENERATE |
| 6 | Đổi cách diễn giải MDE thành preliminary detectable-effect reference | Không nhầm heuristic với power analysis hoặc significance threshold |
| 7 | Chuyển governance sang owner approval/freeze | Đây là nhánh cá nhân, không cần group approval |

---

## 1. Câu hỏi nghiên cứu

> Các tín hiệu trước reranking, đặc biệt sparse–dense disagreement, có nhận diện được candidate mà Cross-Encoder đưa vào Top-10 **khi đã kiểm soát vị trí RRF** hay không? Một rule dựa trên các tín hiệu này có đạt nDCG@10 tốt hơn Fixed Prefix và Random ở cùng ngân sách reranking hay không?

Phạm vi trả lời:
- RQ2: giá trị diagnostic của tín hiệu sparse–dense ngoài vị trí RRF.
- RQ3, phần rule-based: các rule candidate-level với matched budget.
- Không trả lời RQ3 cho learned selector, không trả lời RQ4.
- Không huấn luyện selector hoặc thay đổi model hiện có.

---

## 2. Phạm vi dữ liệu và nguyên tắc

1. Chỉ dùng dữ liệu Development (809 query, 80,900 cặp).
2. Không huấn luyện model; không truy cập TEST (`300` queries strictly locked).
3. Không chạy Cross-Encoder inference; chỉ đọc cache (`cs1_cross_encoder_cache_scores.csv`).
4. CE score, CE rank và qrels **không** được vào feature extractor hay rule ở bất kỳ bước nào.
5. Không thêm feature, đổi rule, đổi cửa sổ hoặc đổi T sau khi xem kết quả.
6. Không ghi đè artifact của 2A (`improvement/improvement_2/`), `src/`, CS1 hoặc CS4-N.
7. Không diễn giải `UNJUDGED` là negative đã xác minh.
8. Mọi biến thể phát sinh sau khi xem kết quả được ghi là post-hoc exploratory và không đưa vào kết luận.

---

## 3. Feature Contract

### 3.1. Feature đóng băng

| Feature | Định nghĩa | Ghi chú chiều |
|---|---|---|
| `rrf_rank` | Hạng RRF 1–100 | Nhỏ hơn = tốt hơn |
| `bm25_rank` | Hạng BM25 | Nhỏ hơn = tốt hơn |
| `dense_rank` | Hạng Dense | Nhỏ hơn = tốt hơn |
| `abs_disp` | `|bm25_rank − dense_rank|` | Lớn = bất đồng mạnh |
| `signed_disp` | `bm25_rank − dense_rank` | **Dương = Dense xếp candidate tốt hơn BM25; âm = BM25 xếp tốt hơn Dense** |
| `rrf_margin` | Giá trị `local_rrf_margin` đã có trong `results/phase2/01_candidate_logging/candidate_features.csv` | `+local_rrf_margin` (lớn hơn = khoảng cách RRF tới candidate kế tiếp `i+1` lớn hơn; terminal rank 100 là missing) |

### 3.2. Verified `local_rrf_margin` Evidence & Provenance Caveat
- **Source implementation:** `experiments/run_candidate_logging.py` (line 50) operating on `src/retrieval/rrf.py::fuse_ranked_lists` (lines 34–37).
- **Exact formula:** `local_rrf_margin[i] = rrf_score[i] - rrf_score[i+1]` for `i in 0..98` (`rrf_rank = 1..99`), where pool candidates are sorted by descending `rrf_score` with lexicographic `doc_id` ascending tie-break; terminal candidate `i = 99` (`rrf_rank = 100`) has no successor and is serialized as missing (`None` / `""`).
- **Independently audited evidence on `results/phase2/01_candidate_logging/candidate_features.csv` (SHA-256 `bab7bc8bafb5c60857cde13ee096ef76537694259f2f0eff14a93aa8e9404b0f`):**
  - `80,900` candidate rows (`809` queries × `100` candidates).
  - `80,091` non-terminal candidates (`rrf_rank = 1..99`) with `0` formula mismatches at tolerance `1e-12` (observed `max_abs_err = 0.000e+00`).
  - `809` terminal candidates (`rrf_rank = 100`) with missing margin (`0` empty before rank 100, `0` non-empty at rank 100).
  - `0` negative margins (`20,647` zero margins on RRF score ties), `0` RRF ordering violations, `0` duplicate `(query_id, doc_id)` pairs.
- **Freeze decision:** **RETAIN `local_rrf_margin`** in the primary CS-D feature family (`abs_disp`, `signed_disp`, `rrf_margin`).
- **Provenance caveat:** `results/phase2/01_candidate_logging/metadata.json` does not record the exact generating script commit hash or script SHA-256; therefore, formula implementation and value consistency are verified, but complete source-to-artifact lineage is not.

### 3.3. Missingness
Nếu candidate không xuất hiện trong một retriever:
- Lưu rank sentinel = `101` chỉ để lưu trữ; ghi cờ `missing_bm25`, `missing_dense`. Không coi sentinel là rank quan sát thực.
- Không tính `abs_disp`, `signed_disp` cho candidate thiếu một trong hai rank.
- Không xem missingness là disagreement.

Phạm vi đánh giá từng feature:
- `bm25_rank`: chỉ candidate có BM25 rank. `dense_rank`: chỉ candidate có Dense rank.
- `abs_disp`, `signed_disp`: chỉ candidate có cả hai rank.
- `rrf_rank`, `rrf_margin`: mọi candidate có giá trị hợp lệ (`rrf_margin` excludes terminal `rrf_rank == 100` where missing).

### 3.4. Tie-breaking
Không fit scaler, không dùng random tie-break. Thứ tự:
1. Rule score theo chiều ưu tiên;
2. `rrf_rank` tăng dần;
3. `candidate_id` (`doc_id`) theo thứ tự từ điển.

*(For CE reranking of any selected subset $S$, use the verified CE cache tie-break: `ce_score` descending, `rrf_rank` ascending, `doc_id` ascending.)*

---

## 4. Cửa sổ chọn candidate

| Cửa sổ | Vai trò | Khoảng RRF rank |
|---|---|---|
| **W50** | **Primary** | 11–50 (40 candidate) |
| W100 | Exploratory | 11–100 (90 candidate) |

**Căn cứ đóng băng:** trong 129 positive nằm ngoài Prefix-10, có 62 ở rank 11–20, 21 ở rank 21–30, 29 ở rank 31–50 và chỉ 17 ở rank 51–100; W50 chứa 112/129 (86.8%). W50 loại bỏ ưu thế cấu trúc của Fixed Prefix; W100 được báo cáo như exploratory nhưng không vào tiêu chí quyết định.

---

## 5. Nhãn diagnostic (offline)

Chỉ xét candidate có `rrf_rank >= 11`.
- **L1 — CE-promoted (chính):** `L1 = 1` nếu candidate nằm trong Top-10 của Full Rerank (xếp hạng trên toàn bộ 100 candidate), ngược lại `0`. Luôn tính từ Full Rerank 100, kể cả khi phân tích giới hạn trong W50. L1 đo hành vi của Cross-Encoder, không phải relevance ground truth.
- **L2 — mô tả có điều kiện:** Trong nhóm qrels-positive nằm ngoài Prefix-10: tỷ lệ được CE đưa vào Top-10, theo bin RRF rank. Chỉ thống kê mô tả; không tính qua "không-qrels = negative"; không đưa vào họ giả thuyết.
- **Giới hạn nhãn:** Qrels positive-only; candidate không có qrels-positive có thể là `UNJUDGED`. Không nhãn nào là fully judged relevance.

---

## 6. Phân tích mức 1 — Enrichment

### 6.1. Bin RRF rank
- Primary bins: **`11–20`, `21–30`, `31–50`**
- Exploratory bin: `51–100`

### 6.2. Họ giả thuyết chính: incremental stratified AUC so với RRF rank
Features kiểm định chính (3 features): `abs_disp`, `signed_disp`, `rrf_margin` (`local_rrf_margin`).

Với mỗi query $q$ và feature $f$:
1. Chia candidate theo ba bin primary: `11–20`, `21–30`, `31–50`.
2. Trong mỗi bin $b$, chỉ tạo các cặp $(\text{positive}, \text{negative})$ theo L1 mà cả hai candidate đều có giá trị hợp lệ của $f$.
3. Trên **chính xác cùng tập candidate pairs**, tính:
   - $\text{AUC}_{\text{strat}}(q, f) = \frac{\sum_b (C_{b,f} + 0.5 T_{b,f})}{\sum_b (n^+_{b,f} \times n^-_{b,f})}$
   - $\text{AUC}_{\text{strat,ref}}(q, f)$: concordance của `−rrf_rank` trên đúng các cặp positive–negative đó.
4. Tính hiệu số paired: $\Delta\text{AUC}_f(q) = \text{AUC}_{\text{strat}}(q, f) - \text{AUC}_{\text{strat,ref}}(q, f)$.

- Query đủ điều kiện khi tổng số positive–negative pairs hợp lệ trên ba bin $\ge 1$ (xác định riêng theo từng feature).
- Thống kê chính: macro-average của $\Delta\text{AUC}_f(q)$ trên các query đủ điều kiện (trọng số bằng nhau/query).
- $H_0$: mean $\Delta\text{AUC}_f = 0$, kiểm định hai chiều.
- Score directions đã đóng băng:
  - `abs_disp` → `+abs_disp` (giá trị lớn hơn đứng trước).
  - `signed_disp` → `+signed_disp` (giữ nguyên dấu; không đảo chiều sau khi xem kết quả).
  - `rrf_margin` → `+local_rrf_margin` (giá trị lớn hơn đứng trước theo công thức `rrf_score[i] - rrf_score[i+1] >= 0`; không đảo chiều sau khi xem kết quả).
- Họ Holm chính gồm **3** kiểm định incremental AUC (`abs_disp`, `signed_disp`, `rrf_margin`).
- **Diễn giải:** **Incremental discrimination beyond coarse RRF-rank stratification** (không phải bằng chứng nhân quả hoặc kiểm soát hoàn toàn RRF rank).

### 6.3. Phân tích mô tả (không vào họ chính)
- AUC không phân tầng của `rrf_rank`, `bm25_rank`, `dense_rank`, `abs_disp`, `signed_disp`, `rrf_margin` trên W50 và W100.
- AUC stratified từng feature theo từng bin; AUC stratified của `−rrf_rank` trên đúng cặp của feature tương ứng; L2 theo bin.
- W100 và bin 51–100 là exploratory.

### 6.4. Thống kê (mức 1)
- Paired query bootstrap `10,000` lần cho CI 95% của mean $\Delta\text{AUC}_f$ (resample query trong tập eligible của từng feature).
- Paired sign-flip permutation trên $\Delta\text{AUC}_f(q)$, `10,000` hoán vị, hai chiều.
- Stream ngẫu nhiên sinh từ `numpy.random.SeedSequence(20261205)`.
- Holm correction trên họ 3 kiểm định chính; **tiêu chí significance duy nhất:** `Holm-adjusted p < 0.05`.

---

## 7. Phân tích mức 2 — Rule-based Selection với Matched Budget

### 7.1. Rule cố định (không tham số)
| Rule | Score (chọn giá trị lớn nhất trước) | Diễn giải |
|---|---|---|
| R1 | `+signed_disp` | **Dense-favored**: Dense xếp tốt hơn BM25 |
| R2 | `−signed_disp` | **BM25-favored**: BM25 xếp tốt hơn Dense |
| R3 | `abs_disp` | Disagreement lớn, không phân biệt chiều |
| R4 | `−rrf_rank` | Fixed Prefix đối chứng |

Rule chọn $m$ giá trị lớn nhất trong cửa sổ kể cả khi điểm không dương; R4 trong W50 phải tái tạo chính xác Fixed Prefix-T.

### 7.2. Ngân sách
Giữ Prefix-10; chọn thêm $m = T - 10$ candidate **trong cửa sổ** (`W50` primary; `W100` exploratory):
- `T in {10, 15, 20, 30}` → $m \in \{0, 5, 10, 20\}$. Tổng candidate rerank/query = $T$.

### 7.3. Fallback & Preflight
Rule R1–R3 chỉ chấm điểm candidate trong cửa sổ có cả BM25 và Dense rank. Nếu không đủ $m$ candidate đủ điều kiện, lấp slot thiếu bằng candidate chưa chọn trong cùng cửa sổ có `rrf_rank` nhỏ nhất (tie-break `candidate_id` asc).
- `overall_fallback_rate` = tổng fallback slots / tổng slot bổ sung trên toàn bộ query (`m=0` không vào mẫu số).
- `mean_query_fallback_rate` = trung bình fallback rate theo query.
- Ngưỡng đăng ký trước: nếu `overall_fallback_rate > 30%` trên `ALL`, ô `(rule, T)` gắn nhãn `DEGENERATE` (vẫn báo cáo, không được dùng để thỏa tiêu chí 1).

### 7.4. Baseline và Random
- Fixed Prefix-T; Random-T chọn $m$ candidate **không hoàn lại** trong cùng cửa sổ (sau khi loại Prefix-10), dùng seed `0, 1, 2, 3, 4` với `numpy.random.default_rng(seed)`.
- Random deterministic theo `(query_id, T, seed)`; pool được sắp xếp ổn định theo `candidate_id` trước khi sampling.
- Báo cáo mean và SD qua 5 seed riêng; paired comparison so sánh rule với vector mean-per-query qua 5 seed.

### 7.5. Metrics, Splits & Thống kê (mức 2)
- Metrics: chính `nDCG@10`; phụ `Recall@10`, số cặp rerank thực tế/query, fallback counts/rates (không dùng compression ratio hay latency lịch sử làm bằng chứng).
- Splits: `ALL (809)`, `TRAIN (647)`, `VALIDATION (162)` báo cáo riêng. **Họ kiểm định chính chỉ tính trên `ALL`.**
- **Họ chính:** 3 rules (`R1, R2, R3`) × 3 budgets (`T = 15, 20, 30`) trong `W50` trên `ALL` vs Fixed Prefix-T → **9** kiểm định, Holm.
- **Họ exploratory riêng:** cùng 9 kiểm định trong `W100`, Holm riêng.
- Rule vs Random: mô tả.
- CI 95%: paired query bootstrap `10,000` lần; P-value: paired sign-flip permutation `10,000` hoán vị, hai chiều, trên hiệu số `nDCG@10` theo query; **tiêu chí significance duy nhất:** `Holm-adjusted p < 0.05` với hiệu số dương.

---

## 8. Hằng số thống kê (Đóng băng)

| Mục | Giá trị |
|---|---|
| Seed gốc | `20261205` (`numpy.random.SeedSequence` → spawn child streams) |
| Seed Random selection | `0, 1, 2, 3, 4` (`numpy.random.default_rng`) |
| Bootstrap | `10,000` |
| Permutation | `10,000`, sign-flip, hai chiều |
| $\alpha$ | `0.05` |
| Hiệu chỉnh | Holm (họ 3 ở mức 1; họ 9 ở mức 2 W50; họ 9 riêng ở W100) |
| Đơn vị lấy mẫu | Query |

---

## 9. Tiêu chí quyết định (Đăng ký trước)

Một rule được giữ làm giả thuyết cho nghiên cứu tiếp **chỉ khi đồng thời**:
1. Ở ít nhất một $T$ (ô không `DEGENERATE`), trong `W50` và trên `ALL`: $\Delta\text{nDCG@10}$ so với Fixed Prefix-T dương và **Holm-adjusted $p < 0.05$** (họ 9).
2. Cùng $T$: hiệu số so với Random (trung bình 5 seed) dương.
3. Hiệu số cùng chiều dương ở cả `TRAIN` (`647`) và `VALIDATION` (`162`).
4. Hiệu số $\ge$ preliminary detectable-effect reference của chính phép so sánh đó: `2.8 * SD(Δq) / sqrt(n)` (heuristic xấp xỉ hai phía $\alpha=0.05$, $\text{power}=0.80$; không phải power analysis chính thức và không phải significance threshold).

Nếu không rule nào đạt cả 4 điều kiện:
> Trong phạm vi SciFact Development, các feature và rule sparse–dense đã đăng ký không chọn được candidate tốt hơn Fixed Prefix ở cùng ngân sách reranking.

---

## 10. Giới hạn (Preserved)
1. Một dataset (SciFact), một Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
2. CE cache chưa có hash tham chiếu chính thức (`OBSERVED_ONLY`).
3. Qrels positive-only; đa số candidate là `UNJUDGED`.
4. `35` query không có positive trong pool (`29` TRAIN, `6` VALIDATION); trần `nDCG@10` theo độ phủ pool $\approx 0.957$.
5. `VALIDATION` đã được dùng ở CS1 và khi chọn `K=20`.
6. Prefix-20 đã $\ge$ Full Rerank, nên headroom thực tế cho rule rất nhỏ.
7. Phân tầng theo bin vẫn còn confound dư theo rank trong bin.
8. Chọn `W50` dựa trên mô tả phân bố của CS1 (cùng dữ liệu Development).
9. Số cặp rerank là cost proxy, không phải latency; không có latency end-to-end xác minh.
10. L1 là hành vi Cross-Encoder, không phải relevance đầy đủ.
11. MDE sơ bộ; nhiều phép so sánh exploratory không hiệu chỉnh chéo họ.
12. Không tự động tổng quát hóa sang FiQA, HotpotQA hay dataset khác.
