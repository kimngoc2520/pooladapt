# PoolAdapt 2B — Feature whitelist và retrieval audit

**Bản chỉnh sửa:** đồng bộ S01 theo quan hệ 2A/2B song song; cập nhật tình trạng implementation theo hai file code được cung cấp.

**Trạng thái:** `OWNER_APPROVED` — code và unit tests đã có trong bộ file người dùng cung cấp; chưa xác minh đã nằm trên branch GitHub, chưa chạy test trong repo và chưa freeze/hash.
**Nguồn:** branch `lkn/improvement_2b`, commit `27e17b4`.

## 1. Whitelist đề xuất (11 cột, đúng thứ tự)

Ký hiệu: `br`, `bs` = BM25 rank/score; `dr`, `ds` = Dense rank/score. "Thiếu" = candidate không nằm trong top-100 của retriever đó. Mọi phép tính chỉ dùng pool 100 của chính query.

| # | Feature | Công thức | Khi thiếu |
|---|---|---|---|
| 1 | `rrf_rank` | hạng sau RRF, 1..100 | không thiếu |
| 2 | `rrf_score` | Σ 1/(60 + rank) trên các retriever có candidate | không thiếu |
| 3 | `local_rrf_margin` | `rrf_score[r] − rrf_score[r+1]` | hạng 100: điền 0 |
| 4 | `bm25_rank` | `br` | điền 101 |
| 5 | `bm25_score_z` | `(bs − mean) / std` trên candidate có BM25, `ddof=0` | điền 0 |
| 6 | `dense_rank` | `dr` | điền 101 |
| 7 | `dense_score_z` | `(ds − mean) / std` trên candidate có Dense, `ddof=0` | điền 0 |
| 8 | `rank_displacement` | `abs(br − dr)` | điền 0 |
| 9 | `is_missing_bm25` | 1 nếu thiếu `br` | — |
| 10 | `is_missing_dense` | 1 nếu thiếu `dr` | — |
| 11 | `is_last_rrf_rank` | 1 nếu `rrf_rank == 100` | — |

Nếu `std < 1e-12` thì z-score = 0.

**Lựa chọn thiết kế**

- Không có `is_missing_rank_displacement`: mỗi candidate trong pool đến từ ít nhất một retriever, nên cột này bằng đúng tổng cột 9 và 10.
- Không đưa feature cấp query hoặc pool: với Ridge cộng tính, chúng không đổi thứ tự candidate trong một query.
- Dùng z-score thay raw score: thang BM25 phụ thuộc query và corpus, ảnh hưởng đến chuyển sang FiQA.
- Đề xuất chỉ freeze một whitelist này. Ablation (nếu có) chạy bằng TRAIN CV và chỉ báo cáo mô tả.

**Source location**

- 8 cột raw: `experiments/run_candidate_logging.py` (hàm `main`).
- Adapter FiQA: `improvement/improvement_2/cross_domain/scripts/run_cross_domain.py` (hàm `candidate_features`).
- `rank_displacement`: `src/pooladapt/features.py` (`characterize_candidates`).
- `features_2b.py` trong bộ file hiện tại đã triển khai đủ 11 cột, z-score và structural fills. Bản cập nhật bổ sung kiểm tra miền/uniqueness của BM25/Dense ranks, tính nhất quán RRF score và thứ tự ranking.
- Unit tests hiện tại đã kiểm tra schema, missingness, z-score, margin, row-order invariance và forbidden columns; bản cập nhật mở rộng synthetic tests cho rank domain/uniqueness, score-rank consistency, RRF consistency và invalid numeric values.

**Đồng bộ với config/protocol v2.5-draft**

Config/protocol hiện đã ghi deterministic structural fill, không dùng fitted median imputer: rank thiếu = 101; score z thiếu = 0; displacement thiếu = 0; margin tại rank 100 = 0. Đây là quyết định owner-approved trong D05, không còn là đề xuất chờ duyệt.

## 2. Kết quả audit retrieval (một phần đã xác minh; các mục runtime còn pending)

| Mục | Giá trị trong code |
|---|---|
| BM25 | `rank_bm25.BM25Okapi`; code không truyền tham số tường minh; `k1=1.5`, `b=0.75`, `epsilon=0.25` là default của version 0.2.2, cần xác minh dependency thực tế trước freeze |
| Tokenizer | `re.findall(r"\w+", text.lower())`; không stopword, không stemming |
| Văn bản | `title + " " + text` |
| Độ sâu trước RRF | BM25 100, Dense 100 |
| Tie-break retriever | `(−score, doc_id)` |
| Dense | cosine trên embedding chuẩn hóa, sàn norm `1e-12`, corpus batch 32; revision, device và max length cần ghi trong runtime manifest |
| Fusion | RRF `k=60`, hòa theo `doc_id`, lấy top 100 |

## 3. Việc cần xử lý trước khi tái tạo artifacts

1. `DenseRetriever` gọi `SentenceTransformer(model_name)` **không truyền revision**. Phải truyền đường dẫn snapshot local qua `--model` và ghi hash vào manifest.
2. `pyproject.toml` chỉ ghi `rank-bm25>=0.2.2`. Chưa sửa dependency constraint trong repo; cần pin `==0.2.2` trong dependency lock/manifest và lưu phiên bản runtime thực tế trước freeze.
3. `src/data.py` trùng tên với package `src/data/` và mặc định `qrels_split="test"`. Cần xử lý naming/legacy-file riêng sau khi kiểm tra import graph; không xóa file trước khi xác minh dependency.
4. Chưa hoàn tất: Dense max length/device/dtype/revision thực tế; corpus/index fingerprint; exact package versions; snapshot file hashes. Không suy diễn các giá trị này từ cấu hình dự kiến.

## 4. Schema fingerprint

SHA-256 của danh sách tên feature theo đúng thứ tự, UTF-8, nối bằng newline và không có newline cuối: `151df13785dcdcc8ab3a9aa30ee75aa99c335e22ef95860b843c115ed940142f`. Đây chỉ là schema-order fingerprint; chưa phải file hash, freeze commit hoặc bằng chứng B1 hoàn tất.

## 5. Scope clarification

2A và 2B là hai nhánh nghiên cứu song song. 2A xác định `K(q)` (how many); 2B chọn `S(q)` (which), với `|S(q)|=K(q)`. Không mặc định 2B là contribution chính hay 2A là trục hỗ trợ. Agentic Router/Workflow chỉ orchestration; PoolAdapt Selector thực hiện candidate selection. Framing cuối cùng vẫn chờ Supervisor/nhóm xác nhận.
