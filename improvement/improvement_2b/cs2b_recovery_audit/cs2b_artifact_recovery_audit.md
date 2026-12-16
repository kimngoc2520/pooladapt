# CS2B Artifact Recovery Audit (`cs2b_artifact_recovery_audit.md`)

**Chế độ thực hiện:** READ-ONLY AUDIT (không sửa/xóa/di chuyển file sẵn có, không train, không chạy benchmark, không mở nhãn/CE cache SciFact TEST, không `git checkout`/`reset`/`stash`).

---

## 1. Kết luận một câu về trạng thái 2B

**Nhánh Improvement 2B thuộc Trường hợp (c):** Không tồn tại bất kỳ `TRAINED_MODEL` hay script huấn luyện candidate selector nào trong toàn bộ repository (kể cả trên 23 nhánh/remote Git và các thư mục gitignored); thành phần chọn ứng viên duy nhất từng được cài đặt và thực thi ở 2B là các quy tắc `HEURISTIC` trong CS-D v4 (`R1`–`R3`), cho kết quả **âm (0/9 primary comparisons đạt tiêu chí, toàn bộ 9 point estimates đều thấp hơn Fixed Prefix)** và tuyệt đối **không** được coi là learned selector hay tích hợp cho C2/C3.

---

## 2. Bảng Inventory các Artifacts liên quan 2B (và checkpoint lân cận để phân biệt)

Nhãn phân loại bắt buộc: `TRAINED_MODEL` | `HEURISTIC` | `ANALYSIS` | `CACHE` | `METRICS` | `UNKNOWN`.

| Artifact | Loại | Đường dẫn | SHA-256 | Commit | Provenance | Load được? | Ghi chú |
|---|---|---|---|---|---|---|---|
| CS-D v4 Rule Selector & Evaluator | `HEURISTIC` | `improvement/improvement_2b/cs_d_analysis.py` | `71437a0b718698eff18fa9ae91eb027db6afce5f68c5b02d6039134ee0abae9d` | `7aa36b8` (merge `8adb12c`) | Frozen protocol `cs_d_protocol.md` (`cddbe196...`) + RNG addendum `cs_d_rng_addendum.md` (`0e538123...`, owner approved `2026-12-09`) | Có (Python script diagnostic offline) | Chỉ chạy rule tay `R1=+signed_disp`, `R2=-signed_disp`, `R3=abs_disp`, `R4=-rrf_rank`; không học trọng số |
| CS-D v4 Rule Comparison & Summary | `METRICS` | `improvement/improvement_2b/results/cs_d/rule_comparison.csv` (kèm `cs_d_summary.json`) | `d843b97a3d17c8066c9eb864c10c0de50fb00684a4160543a54b8dd211728a1d` | `7aa36b8` | SciFact Dev (647 TRAIN + 162 VAL), CE cache CS1 | Có (CSV/JSON) | **0/9** W50 đạt tiêu chí; mọi `delta_vs_fixed_prefix` từ `-0.005132` đến `-0.002240` (tốt nhất R2-T30 Holm `p=0.1242`) |
| CS-D v4 Enrichment & Diagnostics | `ANALYSIS` | `improvement/improvement_2b/results/cs_d/enrichment_stratified.csv` (và `per_query_deltas.csv`, `cs_d_closure_report.md`) | `edf62d3c2ffa3b0fd9cc6d0b7a6ede4b3dbb76ad735fd85f2753048035551061` | `7aa36b8` | CS-D v4 (`COMPLETED_WITH_DEVIATIONS`) | Có (CSV/MD) | Đã đóng chính thức trong `cs_d_closure_report.md` & `supervision_decision.md`; kết quả âm cho heuristic |
| CS1 Pointwise Cross-Encoder Cache | `CACHE` | `improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv` (+ `81` `chunk_*.csv`) | `17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37` | `d455b7d` | `80,900` cặp SciFact Dev (647 TRAIN + 162 VAL); `cs1_cross_encoder_cache_validation.json` parity `809/809 PASSED`; **provenance `OBSERVED_ONLY`** | Có (CSV 3.47 MB) | Không có reference hash gốc cho cache; là score cache của CE, **không** phải selector weights |
| CS1 Candidate & Oracle Analyses | `ANALYSIS` | `improvement/improvement_2b/cs1_analysis.py` (+ `cs1_promotion_*.csv`, `cs1_oracle_*.csv`, `cs1_preliminary_mde.csv`) | `6664290855df14c3418ad348cff14dc739e09cf4ca19d418c7771718b3c5f3e4` | `f4a3504` | Đọc CS1 CE cache + TRAIN/VAL qrels (919 pos) | Có (Python/CSV) | Thăm dò headroom & promotion, không train selector |
| CS1 Initial Baseline Recall | `METRICS` | `improvement/improvement_2b/cs1_initial_selection_recall.csv` | `ef6936c32f70a8adb87d3eeb509a68186b3037fc47830c64527c0558a8799266` | `f4a3504` | CS1 parity/baseline checks | Có (CSV) | Metric tham chiếu ban đầu, không phải model |
| CS4-N No-Training Baselines | `METRICS` | `improvement/improvement_2b/cs4n_baseline_matrix.csv` (+ `cs4n_analysis.py`, `cs4n_report.md`) | `a5788044b9b1ee7a4ce3d51cc742aae01378aad659617691081677be2d30ba26` | `75c931b` | No-training matched-budget baseline eval trên CS1 cache | Có (CSV/MD) | Không có training (`PENDING GROUP REVIEW`) |
| CS2.2 & CS2.4 Framework / Protocol Docs | `ANALYSIS` | `improvement/improvement_2b/cs2_2_*.md`, `cs2_4_*.md` | *(từng file xem git commit `3767cca`)* | `3767cca` | Design specs & feature contract proposal | Có (Markdown) | Chỉ là đặc tả/thiết kế giao thức; chưa có code train |
| CS2.5 Blind Pilot Annotation Package | `ANALYSIS` | `improvement/improvement_2b/cs2_5_annotation_pilot/` (`annotation_blind.csv`, `annotator_A/B_labeled.csv`, `quality_audit/`, `analysis/`) | `c9ef7998...` (blind), `e38356e0...` (A), `d1d304b5...` (B) | `UNTRACKED` (tạo sau `8adb12c`) | 30 cặp SciFact TRAIN UNJUDGED; đóng trạng thái `REQUIRES_MANUAL_REVIEW` | Có (CSV/JSON/MD) | **Không** được dùng làm supervision/qrels (`0` tham chiếu trong code train/eval) |
| **Đối chứng ngoài 2B:** Legacy 2A Budget Controller | `TRAINED_MODEL` *(Thuộc Phase 2 / 2A, KHÔNG phải 2B)* | `results/phase2/checkpoints/pooladapt.pkl` (+ `sage_slo.pkl`) | `6869aae042846631ce37cc568f51915bce1e61077e14c42fb8494abfcb3b6004` | Tracked ở `results/phase2/checkpoints/` | `LogisticRegression` dự đoán **budget `K` cấp query** (647 TRAIN queries, 13 features `FROZEN_FEATURES`) | Không thuộc 2B *(bỏ qua khi tích hợp 2B)* | **Không** phải 2B candidate selector; thiếu contract `FrozenArtifact` cho FiQA (`13` vs `12` A1 features); 2A đã đóng Gate E `NOT APPROVED` |
| **Trained 2B Candidate Selector** | `NOT FOUND` | *(Không tồn tại trong repo hay bất kỳ branch/ignored dir nào)* | N/A | N/A | N/A | N/A | Không có `.pt/.pth/.bin/.safetensors/.ckpt/.pkl/.joblib/.onnx` nào cho 2B candidate selector |

---

## 3. Đánh giá 6 hạng mục trọng tâm cho Trained 2B Selector

| Hạng mục | Trạng thái | Bằng chứng cụ thể |
|---|---|---|
| **1. Trained checkpoint** | **`MISSING`** | Quét toàn bộ working tree + file gitignored (`.pt`, `.pth`, `.bin`, `.safetensors`, `.ckpt`, `.pkl`, `.joblib`, `.onnx`, `.npz`) chỉ thấy `results/phase2/checkpoints/pooladapt.pkl` và `sage_slo.pkl` (cả hai là Phase 2 / 2A query-level budget classifier, không phải 2B candidate scorer). Quét `git ls-tree` trên **toàn bộ 23 local/remote branches** trả về `0` file checkpoint hay `train_selector` cho 2B. |
| **2. Feature schema** | **`PARTIAL`** *(chỉ tồn tại bản đề xuất/logging & rule tay, chưa có schema gắn weights đã train)* | Có 2 nơi định nghĩa feature tiền-rerank: (a) logging 8 features trong `results/phase2/01_candidate_logging/candidate_features.csv` (`bm25_rank`, `bm25_score`, `dense_rank`, `dense_score`, `rrf_rank`, `rrf_score`, `local_rrf_margin`, `rank_displacement` — cũng được `results/cross_domain/scripts/run_cross_domain.py` tham chiếu ở `candidate_feature_order` và `cs2_4_feature_contract_proposal.md` mở rộng thành proposal); (b) 6 features dùng trong CS-D v4 (`rrf_rank`, `bm25_rank`, `dense_rank`, `abs_disp`, `signed_disp`, `rrf_margin`). Chưa có code chuẩn hóa/train đã đóng băng cho 2B. |
| **3. Training provenance** | **`MISSING`** | Không tồn tại script `train_selector`, log training, hyperparameters, source split dùng để fit, hay label provenance của một mô hình 2B đã train. Các tài liệu `supervision_decision.md` và `cs_d_closure_report.md` xác nhận **không có selector training nào được thực hiện trong 2B**. |
| **4. Inference code** | **`PARTIAL`** *(chỉ có interface stub & rule tay, chưa có scorer thực)* | `results/cross_domain/scripts/run_cross_domain.py` chỉ định nghĩa interface `CandidateScorer` (`L194`), `select_exact()` (`L200–L216`), và `FrozenArtifact.score()` (`L251–L256`), nhưng `fiqa_preparation.yaml` gán `"candidate_scorer": null` và nếu gọi sẽ ném `RuntimeError("PENDING_INTEGRATION: frozen learned candidate scorer unavailable")`. `src/pooladapt/selector.py` (`PoolAdaptSelector`) là wrapper 2A cho adaptive-K + `select_rrf_prefix()`, không chấm điểm từng candidate. `cs_d_analysis.py` chỉ thực thi rule tay R1–R3. |
| **5. Validation results** | **`PARTIAL` (chỉ có kết quả `HEURISTIC` âm của CS-D v4; `MISSING` cho `TRAINED_MODEL`)** | Cho `TRAINED_MODEL`: **`MISSING`**. Cho `HEURISTIC` CS-D v4 (`cs_d/rule_comparison.csv`, SciFact Dev 809 queries, W50 `ALL`): **0/9** cells đạt tiêu chí; mọi ước lượng điểm đều **thấp hơn Fixed Prefix**: `R1-T15 = -0.004911`, `R1-T20 = -0.003808`, `R1-T30 = -0.002726`, `R2-T15 = -0.003393`, `R2-T20 = -0.003489`, `R2-T30 = -0.004310` (`holm_p = 0.1242`), `R3-T15 = -0.005132`, `R3-T20 = -0.004266`, `R3-T30 = -0.002240`. |
| **6. TEST isolation** | **`VERIFIED` cho CS1 / CS4-N / CS-D / CS2.5; `NOT_VERIFIABLE` cho lịch sử ngoài repo hoặc file 2A đã xóa** | Audit code/manifest của `cs1_cross_encoder_cache_metadata.json`, `cs4n_manifest.json`, `cs_d_summary.json`, `cs_d_closure_report.md` và `cs2_5_annotation_pilot/sampling_manifest.json` xác nhận chỉ dùng SciFact Development (`647` TRAIN + `162` VAL = `809` queries), không đọc `data/scifact/qrels/test.tsv` hay `final_gpu/`. Lưu ý: (a) `experiments/run_phase2_evaluation.py` và `notebooks/phase2_test_evaluation.ipynb` thuộc Phase 2 baseline có tham chiếu `test.tsv` (không chạm khi audit); (b) lịch sử xóa 7 file dưới `improvement/improvement_2/cross_domain/*` (`D` trong `git status`) và `fiqa_preparation` trên Kaggle khiến một phần ngữ cảnh ngoài repo là `NOT_VERIFIABLE`. Không có dấu hiệu TEST dùng cho 2B hay CS2.5. |

---

## 4. Artifact có thể khôi phục vs thực sự thiếu

- **Đã có sẵn / nguyên vẹn trên đĩa (chỉ dùng cho chẩn đoán & tham chiếu):**
  - Toàn bộ SciFact Dev pre-reranking pool & features (`results/phase2/01_candidate_logging/candidate_features.csv`, 80,900 rows) và CS1 CE cache (`cs1_cross_encoder_cache_scores.csv`, `80,900` scores, `OBSERVED_ONLY`).
  - Hạ tầng đánh giá không-training CS4-N (`cs4n_analysis.py`) và diagnostic rule CS-D v4 (`cs_d_analysis.py`) cùng toàn bộ kết quả âm đã chốt.
  - Đặc tả phương pháp luận (`cs2_2_*.md`, `cs2_4_*.md`) và gói pilot CS2.5 đã đóng (`REQUIRES_MANUAL_REVIEW`).
- **Thực sự thiếu (KHÔNG thể khôi phục từ repo vì chưa từng được tạo):**
  - Mọi `TRAINED_MODEL` checkpoint cho candidate-level scorer 2B.
  - Pipeline huấn luyện (`train_selector`), lựa chọn objective học chính thức (CS2.4 Decision B chưa được owner chốt giữa Pointwise / Pairwise / Listwise / PU / Teacher imitation), script fit preprocessing trên TRAIN-only và training manifest kèm sidecar JSON contract cho `FrozenArtifact`.
  - Bằng chứng thực nghiệm cho thấy một learned candidate selector vượt Fixed Prefix trên SciFact Validation/Dev độc lập.

---

## 5. Rủi ro nếu tích hợp hiện trạng vào FiQA (`C2` / `C3`)

1. **Nhầm lẫn artifact 2A thành 2B:** Tích hợp nhầm `results/phase2/checkpoints/pooladapt.pkl` (chỉ dự đoán budget `K` cấp query với 13 feature) làm scorer cho `C2`/`C3` sẽ sai bản chất đóng góp và gây lỗi contract ngay tại `FrozenArtifact` (`kind` & schema 12/8 feature).
2. **Ngụy tạo kết quả từ `HEURISTIC` hoặc mock scores:** Dùng các rule CS-D v4 (`R1`–`R3`, vốn thua Fixed Prefix `0/9` ngay trên in-domain SciFact Dev) hoặc `MockScorer` của Task A làm đại diện cho `C2`/`C3` trên FiQA sẽ biến `C2`/`C3` thành kết quả giả/kém hơn baseline và vi phạm nghiêm trọng nguyên tắc trung thực nghiên cứu.
3. **Ô nhiễm nhãn & lệch phân bố giám sát (CS1 / CS2.5):** Nếu sau này tự ý train scorer trực tiếp từ `cs1_cross_encoder_cache_scores.csv` (`OBSERVED_ONLY`) hoặc 30 nhãn CS2.5 (`REQUIRES_MANUAL_REVIEW`, chưa giải quyết `P16`/`P29`, AI-assisted) mà chưa có quyết định phương pháp luận CS2.4, mô hình sẽ học mục tiêu imitation CE thay vì relevance thật hoặc rò rỉ nhiễu quy trình.
4. **Rò rỉ xác nhận (Validation contamination) trên SciFact:** Như `cs_d_closure_report.md` và `supervision_decision.md` đã lưu ý, `VALIDATION` (162 queries) đã bị inspect qua CS1, chọn `K=20`, CS4-N và CS-D — nếu dùng lại tập này để chọn mô hình học mới rồi không có held-out độc lập, nguy cơ overfitting vào Dev rất cao.
5. **Lỗi runner & hạ tầng FiQA chưa sẵn sàng (`C2`/`C3` lẫn `C0`):** `run_cross_domain.py` đang thiếu matched-budget C2 vs C0 / C3 vs Prefix, `DEFAULT_CONFIG` trỏ file đã xóa, và model snapshot FiQA chưa giải nén/chưa chứng minh weight linkage lịch sử với SciFact (`NOT_READY`).

---

## 6. Câu hỏi cần Owner quyết định (không tự quyết)

1. **Hướng đi nghiên cứu cho 2B:** Sau khi CS-D v4 đóng với kết quả âm `0/9` và CS2.5 ở trạng thái `REQUIRES_MANUAL_REVIEW`, owner quyết định **dừng nhánh candidate-level selector (chỉ báo cáo negative/diagnostic result)** hay **mở một protocol huấn luyện learned candidate selector mới**?
2. **Xử lý C2 / C3 trong CS5 (FiQA):** Nếu không tiếp tục train learned 2B selector, có **loại bỏ hoặc đánh dấu `NOT_APPLICABLE / DEFERRED` cho C2 và C3** trong phạm vi CS5 cross-domain thay vì cố chạy C2/C3?
3. **Phê duyệt Supervision Objective & Xử lý UNJUDGED (CS2.4 Decisions B & C):** Nếu có ý định phát triển learned selector mới, chọn mục tiêu học nào trên positive-only SciFact (80,025 `UNJUDGED` pairs, 29 `TRAIN` queries zero in-pool positives) và có tách `VALIDATION` khỏi tuning hay không?
4. **Hòa giải CS2.5:** Hai thành viên có tiến hành hòa giải `P16` / `P29` và phê duyệt `label_mapping_proposed.csv` chỉ để chốt bài học quy trình, hay đóng vĩnh viễn hướng annotation mở rộng?
5. **Làm sạch repo & `improvement/improvement_3` / `results/cross_domain`:** Cách xử lý 7 file `D improvement/improvement_2/cross_domain/*` và sửa matched-budget protocol trong `run_cross_domain.py` (nếu còn chạy Reference/C0 trên FiQA).

---

## 7. Danh sách nơi đã tìm (Audit Search Scope)

- **Git refs đã kiểm tra bằng `git branch -a`, `git tag`, `git stash list`, `git log --all`, `git ls-tree -r` (23 refs):**
  - Local (`7`): `main`, `lkn/improvement_2`, `lkn/improvement_2b`, `lkn/p3_p4_baseline_allocation`, `lkn/p5_pareto_bounds`, `lkn/phase1`, `lkn/phase2`.
  - Remotes (`16`): `origin/HEAD`, `origin/main`, `origin/lkn/improvement_2`, `origin/lkn/improvement_2b`, `origin/lkn/p3_p4_baseline_allocation`, `origin/lkn/p5_pareto_bounds`, `origin/lkn/phase1`, `origin/lkn/phase2`, `origin/mth/cross_domain_preparation`, `origin/mth/imp2_methodology_approval`, `origin/mth/imp2_p5b`, `origin/mth/imp3_agentic_system`, `origin/mth/improvement_1`, `origin/mth/improvement_2`, `origin/mth/phrase1`, `origin/mth/phrase2`, `origin/mth/query_group_analysis`.
- **Working tree & file bị ignore (`git status --ignored --short --untracked-files=all`):** Toàn bộ cây thư mục gốc `.` (trừ `.git/`, `.venv/`, `.task-report-env/`, `__pycache__/`).
- **Thư mục đã kiểm tra chi tiết:**
  - `improvement/improvement_2b/` (gồm gốc thư mục, `cs1_cross_encoder_cache_checkpoints/` 81 chunks + `manifest.json`, `results/cs_d/`, `cs2_5_annotation_pilot/`, `cs2_5_annotation_pilot/quality_audit/`, `cs2_5_annotation_pilot/analysis/`).
  - `improvement/improvement_2/` (gồm `scripts/`, `configs/`, `docs/`, `results/`, `manifests/`, `reports/`).
  - `improvement/improvement_3/` (chỉ đối chiếu danh sách file; có `adapters/selector.py` trên nhánh `origin/mth/imp3_agentic_system` ngoài 2B, mặc định dùng `PrefixWindowSelector`).
  - `src/` (tất cả `.py` đặc biệt `src/pooladapt/`, `src/retrieval/`, `src/reranking/`, `src/evaluation/`).
  - `results/` (`results/phase2/checkpoints/`, `results/cross_domain/`, và danh sách các thư mục `results/*`; **không** mở nội dung `results/phase2/evaluation/final_gpu/` hay `data/scifact/qrels/test.tsv`).
  - `experiments/` và `notebooks/` (kiểm tra danh sách file và các lời gọi liên quan `selector`/`cs2_5`/`bm25`).
  - Các thư mục tên `outputs/`, `checkpoints/`, `models/`, `artifacts/`, `cache/`, `logs/`, `tmp/`, `temp/` ở root: xác nhận **`NOT FOUND`** (không tồn tại ở repo root).
