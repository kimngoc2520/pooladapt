# PoolAdapt — Read-only Model Snapshot & Historical Cache Provenance Audit

**Chế độ thực hiện:** READ-ONLY AUDIT (không chạy model inference, không dùng GPU, không tải model từ Hugging Face/Internet, không giải nén đè lên repository, không đọc `data/scifact/qrels/test.tsv` hay TEST CE cache, không sửa đổi `protocol.md`, `config.yaml`, `b1_report.md` hay bất kỳ file sẵn có nào).

---

## 1. Executive Summary

- **Nội dung `results/cross_domain/fiqa_transfer/fiqa_models.zip`:** Gói ZIP lưu trữ **2 model snapshots đầy đủ** kèm `model_lock.json`:
  1. `dense/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/` (`sentence-transformers/all-MiniLM-L6-v2`, `11` files, `91,578,415` bytes chưa nén).
  2. `cross_encoder/233902d25c440f23af6f7d6e94d2946bac0bee0a/` (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `6` files, `91,815,758` bytes chưa nén).
- **Đối chiếu SciFact lịch sử:**
  - **Dense (`all-MiniLM-L6-v2`):** Metadata lịch sử SciFact Phase 2 **không ghi** bất kỳ HF commit revision, weight checksum, `max_seq_length`, hay device/batch nào, và cũng **không tồn tại** SciFact Dense embedding cache trên đĩa (chỉ có `candidate_features.csv` lưu rank/score). Verdict: **`MISSING`** provenance lịch sử.
  - **Cross-Encoder (`ms-marco-MiniLM-L-6-v2`):** Chuỗi viết tắt `233902d2...` tương ứng với full 40-char revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` trong `cs1_cross_encoder_cache_metadata.json`, trùng tên thư mục revision của Cross-Encoder trong `fiqa_models.zip`. **Tuy nhiên**, `cs1_cross_encoder_cache_metadata.json` **không** lưu SHA-256 trọng số `model.safetensors`, Phase 2 `reranking_results.json` gốc **không** lưu revision/device/batch, `cs1_cross_encoder_cache_scores.csv` ở trạng thái `OBSERVED_ONLY` (không có reference hash), và chính `model_lock.json` ghi rõ: *"Local snapshot identity; historical SciFact exact weight-revision linkage is not independently established here"*.
- **Verdict tổng hợp về khả năng tái sử dụng artifact SciFact lịch sử:** **`UNVERIFIED`** — **Không được tuyên bố** các snapshot trong `fiqa_models.zip` là historical SciFact snapshot đã xác minh, và giữ nguyên trạng thái **`B1_BLOCKED`** chờ quyết định của owner.

---

## 2. Repository State (Trước & Sau khi kiểm tra)

- **Vị trí repository:** `D:\Seminar KHDL\pooladapt`
- **Current branch:** `main`
- **Current HEAD commit:** `8adb12c11962d8e8c1ccfa628352accc620104c2` (`merge: integrate Improvement 2B research artifacts`)
- **Vị trí `fiqa_models.zip`:** `results/cross_domain/fiqa_transfer/fiqa_models.zip` (`167,562,757` bytes; SHA-256: `9f53167d69bf9e897ff36d7d8335d9ef75b6a6ce2f4e66ac8b282d787709b174`; gitignored dưới `results/cross_domain/*`).
- **Live HuggingFace cache trên máy hiện tại (`C:\Users\User\.cache\huggingface\hub`):** Chỉ có `bert-base-uncased`, `xlm-roberta-base`, `opus100`, `UIT-ViQuAD2.0`; **không có** snapshot `all-MiniLM-L6-v2` hay `ms-marco-MiniLM-L-6-v2`. Đường dẫn `C:/Users/PC/.cache/huggingface/hub/...` trong `model_lock.json` và `fiqa_preparation.yaml` cũng **không tồn tại** trên máy này.
- **Git status trước kiểm tra:** Giữ nguyên các thay đổi có sẵn trước phiên (`7` file `D improvement/improvement_2/cross_domain/*`, `?? improvement/improvement_2b/cs2_5_annotation_pilot/*`, `?? improvement/improvement_2b/cs2b_recovery_audit/*`, `?? improvement/improvement_3/*`, `?? supervision/{config.yaml,protocol.md,leakage_checks.json,model_revision_check.json,b1_report.md}`). Không chỉnh sửa bất kỳ file nào.

---

## 3. ZIP Inventory (`results/cross_domain/fiqa_transfer/fiqa_models.zip`)

Kiểm kê trực tiếp trong bộ nhớ qua `zipfile.ZipFile` (không giải nén ra đĩa). Lưu ý phân biệt:
- **HF revision directory name:** chuỗi thư mục 40 hex ký tự trong cache HF (`1110a243...` và `233902d2...`), được `model_lock.json` ghi là `local_snapshot_directory_revision`.
- **SHA-256 từng file:** hash trực tiếp từng member trong ZIP.
- **Deterministic directory manifest hash (audit tự tính để nhận diện nội dung thư mục):** SHA-256 của JSON sắp xếp `[(relative_path, uncompressed_size, file_sha256), ...]` — **không** phải HF Git commit revision.

### 3.1 Snapshot 1 — Dense (`dense/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/`)
- **Model ID (`model_lock.json`):** `sentence-transformers/all-MiniLM-L6-v2`
- **Kiến trúc (`config.json` & `modules.json`):** `BertModel` (`model_type="bert"`, `_name_or_path="nreimers/MiniLM-L6-H384-uncased"`, `6` layers, `hidden_size=384`, `12` heads, `intermediate_size=1536`, `max_position_embeddings=512`, `vocab_size=30522`, `transformers_version="4.8.2"`) $\rightarrow$ `Pooling (mean_tokens=True, word_embedding_dimension=384)` $\rightarrow$ `Normalize`. `sentence_bert_config.json`: `max_seq_length=256`, `do_lower_case=false`; `tokenizer_config.json`: `BertTokenizer`, `do_lower_case=true`, `model_max_length=512`.
- **HF revision directory:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **Tổng số file / Tổng kích thước chưa nén:** `11` files / `91,578,415` bytes
- **Deterministic manifest hash (tự tính):** `4c968590191eeda134b9125781b4027e22a82a813e6830552f5b3f44a173c950`

| Loại | Relative path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| Weight | `model.safetensors` | 90,868,376 | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| Config | `config.json` | 612 | `953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41` |
| Config | `config_sentence_transformers.json` | 116 | `061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3` |
| Config | `modules.json` | 349 | `84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf` |
| Config | `sentence_bert_config.json` | 53 | `fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7` |
| Config | `1_Pooling/config.json` | 190 | `4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23` |
| Tokenizer | `tokenizer.json` | 466,247 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| Tokenizer | `tokenizer_config.json` | 350 | `acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b` |
| Tokenizer | `special_tokens_map.json` | 112 | `303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3` |
| Tokenizer | `vocab.txt` | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| Doc | `README.md` | 10,502 | `dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0` |

### 3.2 Snapshot 2 — Cross-Encoder (`cross_encoder/233902d25c440f23af6f7d6e94d2946bac0bee0a/`)
- **Model ID (`model_lock.json`):** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Kiến trúc (`config.json`):** `BertForSequenceClassification` (`model_type="bert"`, `_name_or_path="cross-encoder/ms-marco-MiniLM-L-12-v2"` *(giá trị khai báo gốc trong `config.json`)*, `6` layers, `hidden_size=384`, `12` heads, `intermediate_size=1536`, `max_position_embeddings=512`, `vocab_size=30522`, `transformers_version="4.4.2"`, `sbert_ce_default_activation_function="torch.nn.modules.linear.Identity"`). `tokenizer_config.json`: `BertTokenizer`, `do_lower_case=true`, `model_max_length=512`.
- **HF revision directory:** `233902d25c440f23af6f7d6e94d2946bac0bee0a`
- **Tổng số file / Tổng kích thước chưa nén:** `6` files / `91,815,758` bytes
- **Deterministic manifest hash (tự tính):** `8395ff9cd2c75099c932f06965a38ec298317feafa8436253e145411ca6cab4e`

| Loại | Relative path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| Weight | `model.safetensors` | 90,870,598 | `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae` |
| Config | `config.json` | 794 | `380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc` |
| Tokenizer | `tokenizer.json` | 711,396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| Tokenizer | `tokenizer_config.json` | 1,330 | `a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8` |
| Tokenizer | `special_tokens_map.json` | 132 | `3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6` |
| Tokenizer | `vocab.txt` | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |

### 3.3 `model_lock.json` trong ZIP
- Path trong ZIP: `model_lock.json` (`4,288` bytes, SHA-256 `79718055dd07d25f6c3cd9cf1684ea0db8d55242fcf67f1a2360aa51f91d3a08`).
- Khớp 11/11 hash Dense và 6/6 hash Cross-Encoder bên trong ZIP; trùng bản `results/cross_domain/fiqa_transfer/model_lock.json` và bản redacted `_publication` tại `results/cross_domain/fiqa_task_a_release/model_lock.json`.

---

## 4. Dense Model Comparison (SciFact Historical vs ZIP)

| Thông tin | Source file | Actual value (Historical SciFact) | Expected / ZIP value | Comparison status | Missing evidence |
|---|---|---|---|---|---|
| Model ID | `results/phase2/01_candidate_logging/metadata.json`, `results/phase2/development_reranking/{train,validation}/reranking_results.json` | `sentence-transformers/all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | `MATCH_NAME_ONLY` | Không đủ chứng minh trọng số giống nhau chỉ qua model ID |
| HF Revision | `results/phase2/01_candidate_logging/metadata.json` & `reranking_results.json` | **Không ghi nhận (`MISSING`)** | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | **`MISSING`** | Không có commit/revision hash lịch sử SciFact để đối chiếu |
| Weight checksum | Tất cả metadata Phase 2 SciFact | **Không ghi nhận (`MISSING`)** | `53aa51172d14...fab128d9db` | **`MISSING`** | Không có checksum trọng số SciFact gốc |
| Config / seq_len / batch / device | `src/retrieval/dense.py` + `metadata.json` | Code ghi `batch_size=32`, text `title + ' ' + text`, L2 norm `1e-12`; `metadata.json` **không** lưu `max_seq_length`, `device`, package versions | `max_seq_length=256`, dim `384`, BERT 6L | **`PARTIAL / MISSING`** | Thiếu log runtime `max_seq_length`, `device`, và phiên bản thư viện lúc chạy SciFact Phase 2 |
| Linkage note | `results/cross_domain/fiqa_task_a_release/model_lock.json` | N/A | `"historical SciFact exact weight-revision linkage is not independently established here"` | **`UNVERIFIED`** | Thiếu mắt xích lịch sử từ SciFact Phase 2 tới snapshot khóa cho FiQA |

---

## 5. Cross-Encoder Comparison (SciFact Historical vs ZIP)

| Thông tin | Source file | Actual value (Historical SciFact) | Expected / ZIP value | Comparison status | Missing evidence |
|---|---|---|---|---|---|
| Model ID | `cs1_cross_encoder_cache_metadata.json`, `reranking_results.json`, `src/reranking/cross_encoder.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `MATCH_NAME_ONLY` | Tên khớp nhưng không đủ chứng minh byte-level identity |
| Revision (`233902d2...`) | `cs1_cross_encoder_cache_metadata.json` (`L3-4`) & `cs1_cross_encoder_cache_checkpoints/manifest.json` | **`233902d25c440f23af6f7d6e94d2946bac0bee0a`** (`model_revision` & `tokenizer_revision`; chính là của `cross-encoder/ms-marco-MiniLM-L-6-v2` trong CS1, còn `b1_report.md` viết rút gọn `233902d2...`) | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | **`MATCH_REVISION_STRING`** | Phase 2 `reranking_results.json` **không** ghi revision; `cs1` tự ghi hạn chế *"The baseline code does not pin a Hugging Face revision; this run records the single local cached revision used"* |
| Weight checksum | `cs1_cross_encoder_cache_metadata.json` & `reranking_results.json` | **Không ghi nhận (`MISSING`)** | `821d1aa69520...4aeb0ae` | **`MISSING`** | Không có SHA-256 của `model.safetensors` hay tokenizer trong metadata CS1/Phase 2 |
| Inference & runtime config | `cs1_cross_encoder_cache_metadata.json` | `device="cpu"`, `batch_size=32`, `max_length=null`, `activation_function="unavailable"`, `truncation="SentenceTransformers CrossEncoder default"`, `torch=2.14.0`, `transformers=4.57.6`, `sentence-transformers=3.4.1`; còn Phase 2 `reranking_results.json` ghi `"not recorded"` cho device/batch | ZIP `config.json`: `max_position_embeddings=512`, `Identity` activation | **`PARTIAL`** | CS1 thiếu `max_length` số nguyên & activation thực tế; Phase 2 gốc thiếu toàn bộ runtime config |
| Linkage note | `model_lock.json` | N/A | `"historical SciFact exact weight-revision linkage is not independently established here"` | **`UNVERIFIED`** | Không chứng minh được byte trọng số lúc chạy Phase 2 / CS1 trùng với byte trong ZIP |

---

## 6. Historical Cache Provenance

1. **Historical Dense Embeddings Cache (SciFact):**
   - **Tồn tại cache?** **Không (`MISSING`)**. Chỉ tồn tại file Dense cache cho **FiQA** (`results/cross_domain/fiqa_cache/dense/...`), **không** có file `.npy` embedding nào cho SciFact (vì `src/retrieval/dense.py` mã hóa trực tiếp trên RAM rồi lưu rank/score vào `results/phase2/01_candidate_logging/candidate_features.csv`).
   - **Đủ metadata không / Liên kết ZIP / Đủ tái sử dụng?** **`MISSING`**. Không thể liên kết `candidate_features.csv` với snapshot Dense trong ZIP ở mức trọng số/revision.
2. **Historical Cross-Encoder Cache (`improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv`):**
   - **Tồn tại cache?** **Có** (`80,901` dòng = header `query_id,doc_id,split,rrf_rank,ce_score` + `80,900` cặp; `3,472,489` bytes; SHA-256 `17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37`; kèm `81` chunk CSV tại `cs1_cross_encoder_cache_checkpoints/`).
   - **Dataset / Split / IDs:** SciFact Development (`TRAIN`: `647` queries / `64,700` rows; `VALIDATION`: `162` queries / `16,200` rows; tổng `809` queries; TEST tuyệt đối không có và không đọc). Có `query_id`, `doc_id`, `split`.
   - **Model revision & configuration:** Có `model_revision = 233902d25c440f23af6f7d6e94d2946bac0bee0a` trong `cs1_cross_encoder_cache_metadata.json` (`2026-12-08T08:59:27Z` $\rightarrow$ `10:15:30Z`), nhưng `max_length=null`, `activation_function="unavailable"`, và **thiếu weight checksum**.
   - **Checksum & Validation:** `cs1_cross_encoder_cache_checkpoints/manifest.json` chỉ có `candidate_sha256` (không có hash từng chunk); `cs1_cross_encoder_cache_metadata.json` và `cs1_cross_encoder_cache_validation.json` **không** ghi reference SHA-256 cho `cs1_cross_encoder_cache_scores.csv` (`OBSERVED_ONLY`), chỉ có content-based parity `809/809 PASSED` đối chiếu với `results/phase2/development_reranking/{train,validation}/reranking_results.json`.
   - **Liên kết ZIP & Reusability:** Trùng model ID và full 40-char HF revision string `233902d2...` với `cross_encoder/233902d2.../` trong `fiqa_models.zip`, nhưng thiếu SHA-256 trọng số tại thời điểm sinh CS1/Phase 2 $\Rightarrow$ chỉ đạt **`PARTIALLY_VERIFIED` (`UNVERIFIED` ở mức byte-level weight linkage)**.

---

## 7. Missing / Conflicting Evidence

1. **Missing historical SciFact Dense revision & weight checksums:** Không có record nào trong `results/phase2/01_candidate_logging/metadata.json` hay `reranking_results.json` khóa Dense revision hay SHA-256 trọng số.
2. **Missing SciFact Dense embedding cache:** Không tồn tại `.npy` embedding của SciFact để kiểm tra alignment/lặp lại.
3. **Missing weight checksums trong CS1 & Phase 2 CE metadata:** CS1 lưu `233902d2...` (revision string) nhưng không lưu `model.safetensors` SHA-256; Phase 2 `reranking_results.json` gốc không lưu cả revision, device lẫn batch size.
4. **Missing reference hash cho `cs1_cross_encoder_cache_scores.csv`:** File cache giữ nhãn `OBSERVED_ONLY` (chỉ có content parity với Phase 2, chưa có reference hash gốc).
5. **Missing live local HF snapshots trên máy:** Không có thư mục snapshot giải nén tại HF cache cục bộ (`C:\Users\User\.cache\huggingface\hub` hoặc `C:/Users/PC/.cache/...`), chỉ có bản ZIP nén dành cho FiQA transfer.
6. **Ghi chú cấu hình CE (`config.json`):** `_name_or_path` khai báo `"cross-encoder/ms-marco-MiniLM-L-12-v2"` trong khi `num_hidden_layers=6` (đây là trường config nội tại của checkpoint upstream `L-6-v2` trong ZIP, không suy ra mâu thuẫn ngoài việc thiếu bằng chứng đối chứng lịch sử).

---

## 8. Verdict theo từng Artifact

| Artifact | Historical expected | ZIP actual | Evidence | Verdict |
|---|---|---|---|---|
| **Dense model snapshot** | `sentence-transformers/all-MiniLM-L6-v2` (historical revision & checksum `MISSING`) | `sentence-transformers/all-MiniLM-L6-v2`, rev `1110a243...`, `11` files, `model.safetensors` `53aa5117...` | `fiqa_models.zip` khớp `model_lock.json` `11/11`; thiếu ở live cache cục bộ; `model_lock.json` ghi historical SciFact linkage unestablished | **`PARTIALLY_VERIFIED`** |
| **Cross-Encoder model snapshot** | `cross-encoder/ms-marco-MiniLM-L-6-v2`, CS1 rev `233902d25c440f23af6f7d6e94d2946bac0bee0a` (no weight hash) | `cross-encoder/ms-marco-MiniLM-L-6-v2`, rev `233902d25c440f23af6f7d6e94d2946bac0bee0a`, `6` files, `model.safetensors` `821d1aa6...` | `fiqa_models.zip` khớp `model_lock.json` `6/6` và khớp chuỗi revision `233902d2...` của CS1; thiếu checksum trọng số ở CS1/Phase 2 và thiếu ở live cache cục bộ | **`PARTIALLY_VERIFIED`** |
| **Historical Dense embeddings provenance** | `all-MiniLM-L6-v2` trên SciFact corpus (`candidate_features.csv`) | N/A (ZIP là snapshot trọng số, không chứa SciFact embeddings) | Không có file Dense embedding SciFact nào; `01_candidate_logging/metadata.json` thiếu revision, checksum, `max_seq_length`, `device`, `batch_size` | **`MISSING`** |
| **Historical Cross-Encoder cache provenance** | `cs1_cross_encoder_cache_scores.csv` (`80,900` cặp Dev) & Phase 2 `reranking_results.json` | Snapshot `233902d25c440f23af6f7d6e94d2946bac0bee0a` trong ZIP | CS1 có revision `233902d2...`, device/batch, parity `809/809 PASSED` với Phase 2, nhưng cache ở trạng thái `OBSERVED_ONLY` và thiếu weight checksum lúc tạo CS1/Phase 2 | **`PARTIALLY_VERIFIED`** |
| **Overall SciFact historical artifact reusability** | Có thể truy xuất & tái lập hoàn chỉnh chuỗi SciFact Phase 2 $\rightarrow$ CS1 $\rightarrow$ Bước 2 | Hai snapshot khóa cho FiQA trong `fiqa_models.zip` | Dense linkage & cache `MISSING`; CE weight checksum lúc chạy CS1 `MISSING`; `model_lock.json` xác nhận liên kết SciFact lịch sử chưa được xác lập độc lập | **`UNVERIFIED`** |

---

## 9. Recommendation cho Bước tiếp theo

Áp dụng bảng quyết định:

| Tình huống | Recommendation |
|---|---|
| Snapshot và historical provenance VERIFIED | Có thể xem xét tái sử dụng artifacts *(KHÔNG áp dụng — hiện chỉ đạt `UNVERIFIED`/`PARTIALLY_VERIFIED`)* |
| **Snapshot có nhưng historical linkage UNVERIFIED** *(TÌNH HUỐNG HIỆN TẠI)* | **Không được tuyên bố là historical snapshot.** Giữ nguyên **`B1_BLOCKED`**, không chuyển sang Bước 2; trình owner quyết định |
| Snapshot không khớp | Owner quyết định có tạo experimental run mới hay không |
| Snapshot MISSING | Dừng, không tải model thay thế *(lưu ý: snapshot hiện thiếu ở live HF cache nhưng có bản nén trong `fiqa_models.zip`)* |

**Câu hỏi cụ thể trình Owner (không tự quyết):**
1. Do historical weight-revision linkage cho SciFact Dense & CE không thể xác minh độc lập (`UNVERIFIED`), owner quyết định: **(a)** chấp nhận có điều kiện (`cs1_cross_encoder_cache_scores.csv` + `candidate_features.csv` như historical frozen inputs dựa trên content parity `809/809` và revision string `233902d2...`), **hay (b)** trích xuất `fiqa_models.zip` ra một thư mục cục bộ được phép và tạo experimental baseline/cache mới với checksum trọng số đầy đủ?
2. Song song, owner quyết định chuẩn hóa tie-break cho `1.3` (`(-ce_score, rrf_rank, doc_id)` vs input order) và các tham số `1.4`/`1.6` trong `supervision/protocol.md` trước khi mở khóa Bước 2.

---

## Xác nhận kiểm tra cuối & Integrity

- **SHA-256 của report:** Tự tính sau khi ghi file (xem kết quả lệnh kiểm tra ở phản hồi cuối; file không thể chứa trước SHA-256 của chính mình).
- **Git HEAD:** `8adb12c11962d8e8c1ccfa628352accc620104c2` (branch `main`).
- **Git status sau task:** Chỉ tạo duy nhất 1 file mới `supervision/model_snapshot_provenance_audit.md`.
- **Xác nhận không có file cũ bị sửa:** `True` (tất cả file trước đó, gồm `protocol.md`, `config.yaml`, `leakage_checks.json`, `model_revision_check.json`, `b1_report.md`, `fiqa_models.zip` đều giữ nguyên).
- **Xác nhận không sử dụng GPU:** `True`.
- **Xác nhận không tải model:** `True` (chưa tải từ Hugging Face hay Internet).
- **Xác nhận không truy cập TEST qrels/CE cache:** `True` (`data/scifact/qrels/test.tsv`, TEST CE cache và `final_gpu/` hoàn toàn không mở).
- **Xác nhận không chạy inference / training / Bước 2:** `True` (chưa chạy numerical matching, chưa recompute Dense/CE, chưa đổi `B1_BLOCKED`, chưa sửa code tie-break).
