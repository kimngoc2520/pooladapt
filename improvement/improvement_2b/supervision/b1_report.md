# PoolAdapt 2B Supervision — Bước 1 Report
**Trạng thái:** **`B1_BLOCKED`** (Dừng sau Bước 1; chưa sinh utility labels, chưa train model, không chạm TEST)

## 1. Bảng kiểm tra Bước 1 (1.1–1.6)
| Mục | Trạng thái | Tóm tắt bằng chứng |
|---|---|---|
| 1.1 Model revision | FAIL | Phase 2 Dense/CE chỉ ghi tên model (`MISSING` revision/checksum); `cs1_cross_encoder_cache_metadata.json` ghi `233902d2...` nhưng thiếu checksum & device/batch Phase 2 gốc; `model_lock.json` xác nhận liên kết lịch sử SciFact `UNVERIFIED` và live HF snapshot `MISSING` trên máy (chỉ có trong `fiqa_models.zip`) |
| 1.2 Split & Leakage | PASS | TRAIN `647` / VAL `162` (giao `0`); `queries.jsonl` còn đúng `300` ID ngoài Dev (`split_metadata.json`: `test_overlap_count=0`); `qrels/test.tsv` không mở theo policy; kiểm tra hậu Bước 2 (`utility_labels_exclude_test_query_ids`, freeze) đang `PENDING` |
| 1.3 Final ranking rule | FAIL | Toàn pipeline chỉ rerank $B$ ứng viên và cắt Top-10 (không nối `100-B`), nhưng **mâu thuẫn tie-break**: `src/reranking/cross_encoder.py` giữ input order còn CS1/CS4-N/CS-D/`ScoreCache` dùng `(rrf_rank asc, doc_id asc)` |
| 1.4 Utility proposal | PENDING_OWNER | Đề xuất `observed_qrels_utility` $\Delta$nDCG@10 ($B \in \{10,20,30,50\}$, $M=32$, `SeedSequence(42)`), giữ budget $B=(B-1)+1$, loại `29` TRAIN query không có in-pool positive khỏi loss, 1 model chung nhận $B/100$ |
| 1.5 Label validity & Judged-only | NOT_FEASIBLE | Tên bắt buộc `observed_qrels_utility`; coverage TRAIN thực tế `694/64,700` (`1.0726%`, `0` judged negatives, `98.9274%` `UNJUDGED`, `29` queries `0` in-pool pos); biến thể judged-only `NOT_FEASIBLE` |
| 1.6 Validation criteria | PENDING_OWNER | Tiêu chí chính trên VAL (`162` queries): nDCG@10/Recall@10/MRR@10 + 10k paired bootstrap CI thắng Fixed Prefix cùng `B` và Random; 1 model đơn giản `Ridge` (dừng ngay nếu không thắng Fixed Prefix) |

## 2. Câu hỏi cần Owner quyết định
1. **(Blocker 1.1)** Chấp nhận liên kết model lock hiện có + giải nén `fiqa_models.zip`, hay cung cấp provenance/revision gốc cho Phase 2 SciFact?
2. **(Blocker 1.3)** Chốt tie-break CE là `(-ce_score, rrf_rank, doc_id)` (giống CS1/CS-D/`ScoreCache`) hay giữ input order của `CrossEncoderReranker`?
3. **(1.4)** Duyệt replacement đều không hoàn lại (`S_{B-1}`, `j` trong phần còn lại), `M=32`, seed `42`, và loại `29` TRAIN queries có `0` in-pool positive khỏi fit utility?
4. **(1.4 & 1.6)** Chọn 1 model chung có input $B/100$ hay 4 model riêng theo $B$; chốt model `Ridge` và quy tắc dừng nếu không thắng Fixed Prefix trên VALIDATION?

## 3. Files đã tạo trong `supervision/`
- `config.yaml`: 4,518 bytes — SHA-256 `beeff077d220899b4939a089efec404777bad99576a158d3bd653ead95724be1`
- `protocol.md`: 11,393 bytes — SHA-256 `740e575fe5bbd77c8c9fc9f3856052e6f04a9cb53b18da6b38f05abebbfefb90`
- `leakage_checks.json`: 2,640 bytes — SHA-256 `13f09e28427df96f1a8e2ba7124415d2d28de1c4c311522bae932be98c233dd0`
- `model_revision_check.json`: 3,052 bytes — SHA-256 `1dfc63fe45df3a412b654aa002312838ea0fa54ed25b1e1015611576375ff802`
- `b1_report.md`: file báo cáo này (SHA-256 xác minh khi hoàn tất Bước 1).
