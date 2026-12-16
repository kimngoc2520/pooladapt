# PoolAdapt 2B — B1 Freeze Audit Report (Protocol v2.6-reconciled)

- **Ngày audit:** 2026-12-15
- **Repository:** `https://github.com/kimngoc2520/pooladapt`
- **Branch:** `lkn/improvement_2b`
- **HEAD tại thời điểm audit:** `99360724c89ba6c5a0565c1e4dd4fe168fc4f465`
- **Protocol nền:** `v2.6-reconciled` ([pooladapt_2b_protocol.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/supervision/pooladapt_2b_protocol.md))
- **Final B1 Verdict:** **`B1_INCOMPLETE_BLOCKED`** (`NOT_FROZEN`; `b2_authorized = false`)

> Tài liệu lịch sử [b1_report.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/supervision/b1_report.md) được giữ nguyên làm bằng chứng trước đó. Báo cáo này ghi nhận kết quả audit B1 toàn diện sau khi đối chiếu `v2.6-reconciled`. Không sinh real utility labels, không chạy noise gate thật, không train Ridge và không truy cập `data/scifact/qrels/test.tsv`, TEST CE cache hoặc `results/phase2/evaluation/final_gpu/`.

---

## 1. Bảng tổng hợp kết quả B1 Gate (B1–B6)

| Hạng mục | Mô tả kiểm tra | Trạng thái | Tóm tắt bằng chứng / Thiếu hụt |
|---|---|---|---|
| **B1.1** | Branch & HEAD (`lkn/improvement_2b`, `99360724...`) & bảo toàn working tree | `PASS` | `git branch --show-current` = `lkn/improvement_2b`; `git rev-parse HEAD` = `99360724c89ba6c5a0565c1e4dd4fe168fc4f465` |
| **B1.2** | Freeze commit/tag & khóa hash cuối của manifests | `BLOCKED` | Chưa tạo freeze commit/tag (`git_tag_or_commit = PENDING`); tồn tại thay đổi uncommitted trong working tree; không commit/push trong B1 |
| **B2** | Feature contract 11D, formula, missingness, z-score, forbidden columns & schema SHA-256 | `PASS` | Exact match `11` cột và SHA-256 `151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f` trên `features_2b.py`, `src/pooladapt/features.py`, `feature_schema_manifest.json` và `pooladapt_2b_feature_whitelist.md` (`D05` giữ `APPROVED_WITH_CONDITION` tới khi B1 freeze) |
| **B3.1** | Pinned model revisions & file-level hashes (`Dense 1110a243...`, `CE 233902d2...`) | `PASS` | `results/improvement_2b/b1_preflight/preflight_report.json` (`status: PASS`, `dense: 11/11`, `cross_encoder: 6/6`); xác minh trực tiếp SHA-256 `model.safetensors` |
| **B3.2** | Retrieval params & runtime manifest (`BM25Okapi`, `rank-bm25==0.2.2`, `RRF k=60`, `Dense 1110a243...`) | `PASS` | `results/improvement_2b/b1_reconstruction/retrieval_runtime_manifest.json` (`246e6b4b7c4f0b15ec01277accc11c51103b64b82c37eefa7373a456e729e169`): ghi đủ BM25/Dense/RRF config, corpus order & IDF fingerprints, `rank-bm25 0.2.2`, `max_seq_length=256`, `device=cpu`, `dtype=float32`, 11 snapshot hashes |
| **B3.3** | Query-level TRAIN/VAL split manifests (`647` / `162`, overlap `0`) | `PASS` | `data/scifact/splits/{train_query_ids.txt,validation_query_ids.txt,split_metadata.json}` & `results/improvement_2b/b1_preflight/dev_query_ids.csv` khớp SHA-256; `corpus=5183`, `queries=1109`, `overlap_count=0`, `test_overlap_count=0` |
| **B3.4** | `test_query_id_manifest` SHA-256 (không mở `qrels/test.tsv`) | `PASS` | `results/improvement_2b/b1_reconstruction/test_query_id_manifest.json` (`c2093367a6b5f87ead441ae7e55646701586326b94b3d2250a30b88245748cf6`): `300` TEST IDs, `dev_test_overlap=0`, `test_qrels_opened=false`, `test_ce_cache_opened=false`, sorted IDs SHA-256 `69a6209b96bf0ff7a6077aa3b4e424d28a60e8e3585d6f12db23ef957e96f53f` |
| **B3.5** | Regenerated TRAIN+VALIDATION candidate/retrieval artifacts (`80,900` pairs + parity) | `PASS` | `results/improvement_2b/b1_reconstruction/regenerated_candidate_pool.csv` (`0e011bfabcaa4915ce0333989456e541c9e1fba68c51dcfe4bbff710a792c214`, LF `0abe218e...`) & `retrieval_parity_report.json` (`9f4c33ef...`): `809/809` exact doc sets, `809/809` exact RRF/BM25/Dense ranks, `max_abs_delta = 0.0`, `status = BEHAVIORALLY_EQUIVALENT`, 0 tie violations |
| **B3.6** | Regenerated pinned CE scores (`80,900` pairs, runtime manifest, SHA-256) & parity binding | `BLOCKED` | Chưa có file CE scores regenerated (`cross_encoder_scores.csv`), `ce_runtime_manifest.json` và `ce_parity_report.json` trong repo để khớp path/SHA-256 với revision `233902d2...` (kết quả parity bên ngoài `status=BEHAVIORALLY_EQUIVALENT`, `max_abs_delta=1.1086463928222656e-05` chưa đủ ràng buộc file/hash tại workspace) |
| **B4** | Synthetic & B1 integrity tests (11 hạng mục B4 + retrieval parity + TEST manifest + FiQA schema) | `PASS` | `python -m pytest -q` -> `205 passed, 10 subtests passed in 12.92s`; `test_features_2b.py` -> `27 passed`; `git diff --check` -> exit code `0` |
| **B5** | `D08` historical TEST qrels & CE-cache access audit | `UNVERIFIABLE` *(BLOCKED)* | Code & git history xác nhận `qrels/test.tsv` đã mở ở Phase 1 & Phase 2 GPU (`final_gpu/`), nhưng không có audit log đầy đủ về mức độ ảnh hưởng design/threshold và `final_gpu/` bị khóa; giữ `D08 = PENDING_AUDIT` |
| **B6** | `S01` Supervisor confirmation & `v2.6-reconciled` owner freeze sign-off | `BLOCKED` | Scope 2A/2B đã rõ ở tầng Owner, nhưng `supervisor_confirmation = PENDING` (`S01`) và owner chưa ký freeze cuối |

---

## 2. Chi tiết bằng chứng kiểm toán từng phần

### B1. Repository State
- **Commands:** `git branch --show-current`, `git rev-parse HEAD`, `git status --short`
- **Observed:** Branch `lkn/improvement_2b`, HEAD `99360724c89ba6c5a0565c1e4dd4fe168fc4f465`. Working tree bảo toàn toàn bộ thay đổi trước phiên (gồm `D` dưới `improvement/improvement_2/cross_domain/` & `results/cross_domain/fiqa_task_a_release/`, các file 2B đã tích hợp, `improvement/improvement_3/`, và 3 file FiQA Task 5 mới thêm dưới `improvement/improvement_2/{scripts,configs}/`).

### B2. Feature Contract Audit (11D)
- **Files audited:**
  - `improvement/improvement_2b/features_2b.py` (SHA-256: `b55f8182f9bf111fd6bcdb0cb0e1dde85759d35c08680165e059f2055fe40af9`)
  - `src/pooladapt/features.py` (SHA-256: `88edb0fc6ce00730b04c49d890131d05da6332894f9c70a27302fcb9637506f7`)
  - `improvement/improvement_2b/supervision/feature_schema_manifest.json` (`151df137...`)
  - `improvement/improvement_2b/supervision/pooladapt_2b_feature_whitelist.md` (SHA-256: `38a6a7b08e1b3d6699c8a54344695bff41069f37ca6fb0fdaa6f42d05754cbde`)
- **Verification result:**
  - Exact 11 features & order khớp hoàn toàn giữa `FEATURE_NAMES`, `CANDIDATE_FEATURE_NAMES_2B`, và `feature_schema_manifest.json` (`MATCH_NAMES: True`).
  - Recomputed UTF-8 newline-joined (no trailing newline) SHA-256: `151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f` (khớp 5/5 nguồn kiểm tra).
  - Xác minh trực tiếp logic: `POOL_SIZE=100`, unique `query_id` & `doc_id`, `rrf_rank` permutation `1..100`, `RRF k=60` consistency, duplicate fail-fast, structural fills (`101`, `0.0`, `0.0`, `0.0`), `is_missing_bm25` / `is_missing_dense` / `is_last_rrf_rank`, z-score `ddof=0` với `std < 1e-12` floor, và bỏ qua mọi trường cấm (`qrels`, `ce_score`, `ce_rank`, `m_star`, `oracle_outcomes`, `teacher_top10`, `cs2_5_pilot_annotations`, `post_rerank_metrics`, `budget`, `normalized_budget`).

### B3. Pinned Artifacts, Retrieval & Split Audit
- **Splits & Data Hashes (Verified `PASS`):**
  - `data/scifact/splits/train_query_ids.txt` (`647`): `e31eb8ad41edaf534be7a0d9d83085e1bcdd9ca0aaf002a3eec166a8e27e3ad5`
  - `data/scifact/splits/validation_query_ids.txt` (`162`): `30a3ac2b85bea79525de755d7c036c1532efc889594df6a450ec5f7030557126`
  - `data/scifact/splits/split_metadata.json` (`overlap_count=0`, `test_overlap_count=0`): `3288fa76cb1c10b708255dde678f197a37daa86665fd01bd9c57bd9c7a1fc285`
  - `data/scifact/qrels/train_split.tsv`: `6e6c26aa9c320c5b4e922b83dc76e728e5dc3b71ce58906d6327d9eed683413e`
  - `data/scifact/qrels/validation.tsv`: `24e37902c9fd900049a5014b85372e7de871e511950fc00ac93df7844384f230`
- **Model Snapshots & Lock (Verified `PASS`):**
  - `results/cross_domain/fiqa_transfer/fiqa_models.zip`: `9f53167d69bf9e897ff36d7d8335d9ef75b6a6ce2f4e66ac8b282d787709b174`
  - Extracted Dense (`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) `model.safetensors`: `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` (`11/11` files checked, `0` failed in `preflight_report.json`)
  - Extracted Cross-Encoder (`233902d25c440f23af6f7d6e94d2946bac0bee0a`) `model.safetensors`: `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae` (`6/6` files checked, `0` failed in `preflight_report.json`)
- **Reconstructed Retrieval & TEST Query-ID Manifest (`PASS`):**
  - Command executed: `$env:PYTHONDONTWRITEBYTECODE="1"; $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; $env:USE_TF="0"; $env:USE_TORCH="1"; python -B improvement/improvement_2b/b1_reconstruction.py`
  - `results/improvement_2b/b1_reconstruction/regenerated_candidate_pool.csv`: raw SHA-256 `0e011bfabcaa4915ce0333989456e541c9e1fba68c51dcfe4bbff710a792c214`, LF SHA-256 `0abe218e512fdbdc1e4f20685e2266afc93780ffbd62f6c82f735268ad416241` (`80,900` rows = `809 × 100`, all validated by `build_features_2b`)
  - `results/improvement_2b/b1_reconstruction/retrieval_parity_report.json`: SHA-256 `9f4c33ef9b6768ccd82cfb22561d6f663dc49173838d3a5038dd4e1864fec65e` — `809/809` exact doc sets, `809/809` exact BM25/Dense/RRF ranks, `bm25_score_max_abs_delta=0.0`, `dense_score_max_abs_delta=0.0` (`52,079` common pairs), `rrf_score_max_abs_delta=0.0`, `0` tie-break violations, `status=BEHAVIORALLY_EQUIVALENT`
  - `results/improvement_2b/b1_reconstruction/retrieval_runtime_manifest.json`: SHA-256 `246e6b4b7c4f0b15ec01277accc11c51103b64b82c37eefa7373a456e729e169` — `corpus_sha256=dec31c81...`, `document_order_sha256=01003c58...`, `bm25_idf_sha256=1741a33b...` (`vocab=35,954`), `rank-bm25 0.2.2` (`k1=1.5, b=0.75, epsilon=0.25`), Dense `cpu`/`float32`/`max_seq_length=256`/`dim=384`/`batch_size=32`, `RRF k=60`
  - `results/improvement_2b/b1_reconstruction/test_query_id_manifest.json`: SHA-256 `c2093367a6b5f87ead441ae7e55646701586326b94b3d2250a30b88245748cf6` — `300` TEST IDs (`test_query_ids_sha256=69a6209b...`), `dev_test_overlap=0`, `test_qrels_opened=false`, `test_ce_cache_opened=false`
  - `results/improvement_2b/b1_reconstruction/artifact_sha256_manifest.json`: verifies raw & LF hashes for all 4 generated outputs above.
- **Missing Regenerated Cross-Encoder Artifacts (`BLOCKED`):**
  - Quét toàn workspace không thấy file regenerated pinned Cross-Encoder score CSV (`cross_encoder_scores.csv`), `ce_runtime_manifest.json`, hay `ce_parity_report.json` gắn SHA-256 tại repo.
  - Kết quả Cross-Encoder parity được owner báo cáo trước đó (`pairs_old=80900`, `pairs_new=80900`, `pair_set_exact=true`, `max_abs_delta=1.1086463928222656e-05`, `mean_abs_delta=1.2926515747808932e-06`, `pairs_over_1e-4=0`, `queries_compared=809`, `top10_mismatched_queries=0`, `status=BEHAVIORALLY_EQUIVALENT`) phù hợp ngưỡng `≤ 1e-4` & `top10_mismatched_queries=0`, nhưng **chưa thể chuyển B3.6 sang `PASS`** nếu chưa có artifact CSV + runtime manifest + SHA-256 trong repository để đối chiếu trực tiếp.

### B4. Unit Tests Audit (`PASS`)
- **`python -m pytest -q`**: **`205 passed, 10 subtests passed in 12.92s`** (`0 failed`, `0 skipped`, gồm `178` test trong `tests/` và `27` test trong `improvement/improvement_2b/tests/test_features_2b.py`).
- **`python -m pytest improvement/improvement_2b/tests/test_features_2b.py -q`**: **`27 passed`** (chạy trực tiếp ở bước kiểm tra trước, và nằm trong `205 passed` ở lần chạy cuối).
- **Bao phủ đầy đủ 11 hạng mục B4 trên dữ liệu synthetic:**
  - Whitelist / schema hash & parity (`test_schema_is_exact`, `test_feature_schema_parity_and_hash`, `test_builder_parity_valid_pools_edge_cases`)
  - Missingness (`test_missing_values_and_flags`, `test_nan_pair_is_missing`, `test_pandas_na_pair_is_missing`)
  - Z-score (`test_zscore_uses_present_candidates_only`, `test_constant_scores_give_zero`)
  - Rank domain/uniqueness & RRF consistency (`test_source_rank_out_of_domain`, `test_duplicate_source_rank`, `test_rrf_score_must_match_source_ranks`, `test_rrf_rank_must_follow_score`, `test_builder_parity_invalid_inputs`)
  - Duplicate IDs & forbidden feature exclusion (`test_invalid_pool_fails_fast`, `test_forbidden_columns_are_ignored`, `test_b1_contract_duplicate_ids_and_split_half_aggregation`)
  - Prediction tie-break & final CE tie-break (`test_selector_tie_break_and_cross_encoder_reranker_preservation`)
  - Deterministic RNG `SeedSequence` & split-half aggregation / coverage / Gate 1–3 (`test_rng_reproducibility_and_stream_isolation`, `test_utility_uses_all_qrels_for_idcg_and_excludes_zero_in_pool_pos`, `test_noise_gate_pass_fail_coverage_and_se_report`, `test_b1_contract_duplicate_ids_and_split_half_aggregation`)
  - One-SE `alpha_tolerance=1e-12` effectiveness & B2 interface isolation + FiQA `FrozenArtifact` (`test_ridge_one_se_alpha_tolerance_and_effectiveness`, `test_b2_interface_*`, `test_fiqa_*`).

### B5. TEST Access Audit (`D08` — `UNVERIFIABLE` / `BLOCKED`)
- **Evidence observed (không mở `test.tsv`, TEST CE cache hay `final_gpu/`):**
  - `src/data.py:17` đặt mặc định `qrels_split: str = "test"`.
  - `experiments/run_phase1_analysis.py:170`, `experiments/run_candidate_pool_diagnostics.py:70`, `experiments/run_evaluation.py:344` gọi `qrels_split="test"`.
  - Commit history (`ca609cb`, `0685b90`, `5a047dc`) và `docs/phase2_final_evaluation.md` (lines 93–101) xác nhận Phase 2 final GPU evaluation đã hoàn tất và ghi đầu ra vào `results/phase2/evaluation/final_gpu/`.
- **Why `D08` is `UNVERIFIABLE` (not `PASS`):**
  - Không có execution audit log đầy đủ chứng minh việc mở/đọc TEST ở Phase 1 hoặc Phase 2 GPU có hay không tác động gián tiếp đến các giả định thiết kế, threshold, hoặc lựa chọn K=20 sau đó; đồng thời `results/phase2/evaluation/final_gpu/` và `data/scifact/qrels/test.tsv` bị khóa không mở trong 2B. Do đó giữ nguyên `D08 = PENDING_AUDIT`, tuyệt đối không tuyên bố TEST "untouched".

### Reconciled Supervision & Reconstruction File Hashes
- `pooladapt_2b_protocol.md`: `5800b4d449d4176baa77eda6146f22d2b89e356061e95528a09afaba7ca7e59d`
- `protocol_reconciliation_v2.6.md`: `2bb9d469c7baf4b0c836319c7e1ba71eace8b6bc1bed4c3aa06a7827a5342f94`
- `decision_register.md`: `a608160cc00c1a065ee63875d926907edfa1a8675ee84d731cd17389a0af0749`
- `pooladapt_2b_config.yaml`: `9a98da471bf0925110172f9e26b8da14dd3bc4799b1ae4c52e965afb24ee7383`
- `feature_schema_manifest.json`: `ccec4cf434debcf3871c87ca2ddb064f1f729fca4374891371a644ae71f2e93b`
- `pooladapt_2b_feature_whitelist.md`: `38a6a7b08e1b3d6699c8a54344695bff41069f37ca6fb0fdaa6f42d05754cbde`
- `b1_reconstruction.py`: `0d49ea1f06b2629d9a3ca8aa71fbea703692e90c021a77d9649bbf503ca958dd`

---

## 3. Phân tích Blockers còn lại trước khi Freeze B1 (Mục C)

*(Blocker cũ về tái tạo retrieval TRAIN+VALIDATION, runtime retrieval manifest và `test_query_id_manifest.json` đã được giải quyết trong `results/improvement_2b/b1_reconstruction/`.)*

### Blocker 1 — Regenerated Pinned Cross-Encoder Scores & Runtime Manifest trong Repo (`B3.6`)
1. **Blocker chính xác:** Kết quả CE parity đã chạy bên ngoài chưa có artifact CSV, `ce_runtime_manifest.json` và `ce_parity_report.json` lưu tại workspace để xác minh path/SHA-256 gắn với `results/improvement_2b/b1_preflight/models/cross_encoder/233902d25c440f23af6f7d6e94d2946bac0bee0a`.
2. **Files/artifacts cần bổ sung:**
   - `results/improvement_2b/b1_reconstruction/regenerated_ce_scores.csv` (`80,900` pairs, TRAIN+VALIDATION only, pinned revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`)
   - `results/improvement_2b/b1_reconstruction/ce_runtime_manifest.json` và `results/improvement_2b/b1_reconstruction/ce_parity_report.json` kèm SHA-256.
3. **Thao tác / command cần chạy:** Nếu đã có file `cross_encoder_scores.csv` từ phiên chạy pinned CE trước, chép vào `results/improvement_2b/b1_reconstruction/` và chạy script tạo `ce_runtime_manifest.json` + `ce_parity_report.json`; nếu không còn file đó, chạy lại CE inference pinned (`local_files_only=True`, GPU khuyến nghị do 80,900 pairs) trên `results/improvement_2b/b1_reconstruction/regenerated_candidate_pool.csv` (tuyệt đối không đọc TEST).
4. **Evidence chứng minh PASS:** Đủ 3 files trong repo với SHA-256 khớp, `80,900` pairs hợp lệ hữu hạn, `max_abs_delta <= 1e-4`, `top10_mismatched_queries == 0`, zero TEST IDs, và `ce_runtime_manifest.json` ghi rõ revision, device, `max_length`, `activation_function`, batch size, package versions và `weights_sha256`.
5. **Phân loại:** **Thuần kỹ thuật** (cung cấp/tái tạo artifact + manifest trên 809 Dev IDs).

### Blocker 2 — Historical TEST Access Audit (`D08` / `B5`)
1. **Blocker chính xác:** `D08` vẫn ở trạng thái `PENDING_AUDIT` (`UNVERIFIABLE` về mức độ ảnh hưởng lịch sử của Phase 1/2 TEST access đối với các giả định thiết kế sau này); `test_query_id_manifest.json` chỉ là bookkeeping IDs và **không** nâng cấp trạng thái `D08`.
2. **Files/artifacts cần bổ sung:** Audit log / decision record xác nhận chính thức giới hạn lịch sử của Phase 1/2 TEST access và cam kết cô lập TEST hoàn toàn trong 2B.
3. **Thao tác / command cần chạy:** Rà soát bổ sung logs/notebooks lịch sử (nếu còn ngoài repo) hoặc Research Owner chốt giới hạn công bố trong `D08` (`decision_register.md`).
4. **Evidence chứng minh PASS:** Bản ghi `D08` cập nhật có căn cứ và chữ ký xác nhận.
5. **Phân loại:** **Cần quyết định của Research Owner**.

### Blocker 3 — Supervisor Confirmation (`S01`) & Final Owner Freeze Sign-Off (`B1.2`, `B6`)
1. **Blocker chính xác:** `S01` đang ở `SCOPE_CLARIFIED_SUPERVISOR_CONFIRMATION_PENDING`; `protocol_v2.6`, `decision_register`, `D05` conditional và freeze commit/tag chưa được Research Owner/Supervisor duyệt freeze.
2. **Files/artifacts cần bổ sung:** Chữ ký/ngày duyệt trong `decision_register.md` (§5), xác nhận S01, điền đủ SHA-256 cuối cùng (`protocol_sha256`, `config_sha256`, `regenerated_ce_scores_sha256`, `feature_schema_manifest_sha256`, `feature_whitelist_sha256`, `model_manifest_sha256`) vào `pooladapt_2b_config.yaml`, và git commit/tag freeze.
3. **Thao tác / command cần chạy:** Sau khi Blockers 1–2 hoàn tất, owner duyệt `v2.6-reconciled` và tạo freeze commit/tag trước khi bật `b2_authorized=true`.
4. **Evidence chứng minh PASS:** Commit hash cố định, không còn `PENDING` trong `freeze:`, `S01` & `D08` hoàn tất, `protocol.status = B1_FROZEN`.
5. **Phân loại:** **Cần quyết định của Research Owner / Supervisor**.
