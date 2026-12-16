# CS2.5 Annotation Pilot — Quality Audit Report

**Kết luận kiểm định:** **`REQUIRES_MANUAL_REVIEW`**

> [!IMPORTANT]
> Báo cáo này tách biệt rõ: **(1) Kết quả gán nhãn của người gán**, **(2) Kiểm tra lập trình tất định (deterministic programmatic checks)**, **(3) Sàng lọc rủi ro ngữ nghĩa có hỗ trợ của AI**, và **(4) Các mục cần con người xem xét thủ công**. Sàng lọc AI **không** đóng vai trò trọng tài người gán thứ ba và **không** tự động sửa nhãn gốc.

---

## 1. Phạm vi & Bảo toàn tính mù / nguồn dữ liệu

- **Tập đầu vào được giữ nguyên vẹn (read-only):**
  - [`../annotation_blind.csv`](../annotation_blind.csv) (30 cặp từ SciFact TRAIN; không chứa `query_id`, `doc_id`, `rrf_rank`, vùng hay nguồn).
  - [`../annotator_A_labeled.csv`](../annotator_A_labeled.csv) (30 cặp).
  - [`../annotator_B_labeled.csv`](../annotator_B_labeled.csv) (30 cặp).
  - Tài liệu tham chiếu: [`../annotation_guidelines.md`](../annotation_guidelines.md), [`../pilot_protocol.md`](../pilot_protocol.md), [`../sampling_manifest.json`](../sampling_manifest.json).
- **Không truy cập:** TEST qrels, TEST queries, TEST results, Cross-Encoder scores, website hay LLM bên ngoài.
- **Tách pha mù (Blindness separation):** Toàn bộ kiểm tra cấu trúc, đối chiếu trích dẫn và sàng lọc rủi ro ngữ nghĩa được thực hiện **chỉ trên** `annotation_blind.csv`, `annotator_A_labeled.csv`, và `annotator_B_labeled.csv` trước khi đối chiếu phân bố tầng sau khóa từ [`../sampling_metadata.csv`](../sampling_metadata.csv). Không đưa `query_id`, `doc_id`, `rrf_rank` hay nguồn vào [`semantic_risk_flags.csv`](./semantic_risk_flags.csv).

---

## 2. Kết quả gán nhãn thô của hai Annotator (Human Annotation Results)

- **Annotator A (`annotator_A_labeled.csv`):**
  - Nhãn thô sử dụng: `NEI` (29/30), `CONTRADICT` (1/30 — `P29`).
  - `evidence_sentence`: điền 1/30 (`P29`), để trống 29/30.
  - `note`: điền 30/30 (chủ yếu câu mẫu `"Abstract không liên quan tới claim"`, có ghi chú cụ thể ở `P04`, `P06`, `P11`, `P16`, `P29`).
  - `minutes`: **trống 30/30** (không suy diễn/điền bù).
- **Annotator B (`annotator_B_labeled.csv`):**
  - Nhãn thô sử dụng: `NOT_ENOUGH_INFO` (29/30), `CONTRADICT` (1/30 — `P29`).
  - `evidence_sentence`: điền 1/30 (`P29`, trùng từng ký tự với A), để trống 29/30.
  - `note`: điền 30/30 (nhiều câu mẫu `"Abstract không đề cập đủ nội dung của claim."`, có ghi chú cụ thể ở `P01`, `P08`, `P11`, `P16`, `P17`, `P25`, `P26`, `P27`, `P29`, `P30`).
  - `minutes`: **trống 30/30** (không suy diễn/điền bù).

---

## 3. Kiểm tra lập trình tất định (Deterministic Programmatic Checks)

### 3.1 Kiểm tra cấu trúc ([`annotation_validation.json`](./annotation_validation.json))

| Hạng mục | Annotator A | Annotator B | Đánh giá |
|---|---:|---:|---|
| Số dòng dữ liệu | 30 | 30 | Đạt (khớp `annotation_blind.csv`) |
| `pair_id` duy nhất & khớp thứ tự `P01..P30` | 30 / 30 (0 trùng) | 30 / 30 (0 trùng) | Đạt |
| UTF-8 BOM (`0xEFBBBF`) | **Có (`True`)** | **Có (`True`)** | **Lỗi định dạng:** header thô là `\ufeffpair_id`, làm hỏng parser CSV không dùng `utf-8-sig` |
| Line ending | CRLF | LF | Khác biệt định dạng giữa hai file |
| Nhãn đúng enum guideline (`{SUPPORT, REFUTE, NOINFO, UNSURE}`) | **0 / 30** (`NEI`, `CONTRADICT`) | **0 / 30** (`NOT_ENOUGH_INFO`, `CONTRADICT`) | **Không đạt chuẩn enum** |
| Thiếu nhãn (`label` rỗng) | 0 | 0 | Đạt |
| Có `evidence_sentence` khi là `CONTRADICT` (`REFUTE`) | 1 / 1 (`P29`) | 1 / 1 (`P29`) | Có mặt & khớp nguyên văn |
| `minutes` hợp lệ (`> 0`) | **0 / 30 (thiếu 30/30)** | **0 / 30 (thiếu 30/30)** | **Không đạt yêu cầu đo thời gian** |

### 3.2 Chuẩn hóa nhãn & Độ đồng thuận ([`normalized_agreement.json`](./normalized_agreement.json), [`confusion_matrix.csv`](./confusion_matrix.csv))

Ánh xạ chuẩn hóa tường minh (chỉ dùng trong kiểm toán, **không sửa file CSV gốc**):

- `NEI` $\rightarrow$ `NOINFO`
- `NOT_ENOUGH_INFO` $\rightarrow$ `NOINFO`
- `CONTRADICT` $\rightarrow$ `REFUTE`

Kết quả đo đạc trên 30 cặp:
- **Raw agreement (khớp chuỗi nhãn thô):** `1 / 30` (`3.33%`) — chỉ khớp `P29` (`CONTRADICT`), 29 cặp còn lại lệch tên nhãn (`NEI` vs `NOT_ENOUGH_INFO`).
- **Normalized agreement (sau ánh xạ chuẩn hóa):** `30 / 30` (`100.00%`).
- **Tần suất nhãn sau chuẩn hóa (cả A và B):** `NOINFO`: `29` (`96.67%`), `REFUTE`: `1` (`3.33%`), `SUPPORT`: `0`, `UNSURE`: `0`.
- **Cohen's $\kappa$ (trên nhãn chuẩn hóa 4 lớp):** `1.0000` (với $p_o = 1.0000$, $p_e = 0.935556$; Gwet's AC1 bổ trợ = `1.0000`).

> [!WARNING]
> **Giới hạn thống kê nghiêm trọng của $\kappa = 1.0000$:** Do lệch phân bố cực độ (`29 NOINFO`, `1 REFUTE`, `0 SUPPORT`, `0 UNSURE`), xác suất đồng thuận ngẫu nhiên $p_e = 0.9356$ rất cao và toàn bộ giá trị $\kappa = 1.00$ phụ thuộc vào **duy nhất 1 cặp `P29`**. Nếu chỉ đảo nhãn hoặc bất đồng trên `P29`, Cohen's $\kappa$ sẽ tụt mạnh về gần `0.00`. Ngoài ra, không có quan sát nào cho `SUPPORT` và `UNSURE`, nên độ tin cậy của annotator đối với hai lớp này **chưa được kiểm chứng**.

### 3.3 Kiểm tra trích dẫn bằng chứng ([`evidence_audit.csv`](./evidence_audit.csv))

- `P29` (`CONTRADICT` $\rightarrow$ `REFUTE`): Cả A và B đều cung cấp `evidence_sentence` không rỗng, khớp nguyên văn 100% một câu trong `abstract` (`"CD200 deletion in vivo results in myeloid cell dysregulation..."`), nhưng **trích dẫn hai người giống nhau từng ký tự** và câu trích dẫn đơn lẻ này chưa chứa từ `"monocytes"` hay `"prolonged activation"` nếu tách khỏi các câu khác trong abstract.
- `P16` (`NEI`/`NOT_ENOUGH_INFO` $\rightarrow$ `NOINFO`): Cả hai annotator ghi `Borderline`/`CA BIÊN` trong `note`, trong đó Annotator B viết rõ *"Nếu guideline cho phép suy luận rộng thì có thể là SUPPORT"* — cho thấy nguy cơ lưỡng lự giữa `NOINFO` và `SUPPORT` nhưng không chọn `UNSURE`.
- 28 cặp `NOINFO` còn lại: `evidence_sentence` để trống phù hợp guideline và không ghi nhận luận cứ khẳng định có bằng chứng trực tiếp.

---

## 4. Sàng lọc rủi ro ngữ nghĩa có hỗ trợ AI (AI-Assisted Semantic Risk Screening)

Chi tiết đầy đủ nằm tại [`semantic_risk_flags.csv`](./semantic_risk_flags.csv). Tổng số cờ ghi nhận: **`7` cặp** (chia rõ 2 mức độ):

### Nhóm 1 — Rủi ro cao cần rà soát/hòa giải thủ công (`2` cặp)

1. **`P16`** (`NEI` / `NOT_ENOUGH_INFO` — **`partial_claim_support`**, mức `HIGH`):
   - Claim nói về *"Increased flux of microbial products provokes immune responses"*. Abstract nói hệ miễn dịch phát hiện *"features of microbial viability"* thông qua các checkpoint miễn dịch để kích hoạt đáp ứng kháng khuẩn mạnh.
   - Hai annotator tự nhận xét đây là ca biên (`Borderline` / `CA BIÊN... có thể là SUPPORT nếu suy luận rộng`), nhưng không dùng nhãn `UNSURE`. Cần chốt lại quy tắc ranh giới cho diễn đạt gần nghĩa / phạm vi cơ chế.
2. **`P29`** (`CONTRADICT` / `CONTRADICT` — **`refute_vs_noinfo_confusion`**, mức `HIGH`):
   - Đây là cặp `REFUTE` duy nhất trong toàn pilot. Claim nêu *"deregulated and prolonged activation of monocytes improves inflammatory disease outcomes"*.
   - Câu trích dẫn duy nhất được cả A và B chọn nói về *"CD200 deletion in vivo results in myeloid cell dysregulation and enhanced susceptibility to autoimmune inflammation"*, đòi hỏi suy luận gián tiếp nhiều bước (như chính Annotator B tự chú thích `"(suy luận gián tiếp)"`) và nên đối chiếu thêm các câu nói rõ về *monocytes* và *chronic inflammatory diseases* trong cùng abstract. Đồng thời, sự trùng khớp nguyên văn câu trích dẫn khi thiếu `minutes` khiến tính độc lập thao tác cần được xác minh lại.

### Nhóm 2 — Rủi ro thấp về độ phủ chủ đề & ghi chú mẫu chung chung (`5` cặp)

- **`P14`, `P13`, `P21`** (mức `LOW`, `keyword_overlap_without_direct_evidence`): Abstract có chia sẻ thực thể/cơ chế với claim (P14: *hematopoietic stem cells* trong tủy xương; P13: *Type 1 Diabetes*; P21: *PGE2*), nhưng thiếu đúng cơ chế được hỏi (`GATA3`, `Treg`, `15-ket-PGE2/PPARy`). Nhãn `NOINFO` hợp lý, nhưng cả hai annotator đều ghi chú mẫu chung chung thay vì nêu rõ thực thể còn thiếu.
- **`P04`, `P06`** (mức `LOW`, `keyword_overlap_without_direct_evidence`): Chia sẻ chủ đề (`alpha-thalassemia` + `protection` ở `P04`; vi sinh vật + đáp ứng miễn dịch ở `P06`); Annotator A đã ghi chú rõ điểm lệch, trong khi Annotator B dùng ghi chú mẫu chung chung.

---

## 5. Tổng hợp hậu kiểm phân tầng (Post-Lock Metadata Summary)

Chỉ kiểm tra sau khi các nhãn và cờ ngữ nghĩa đã khóa:
- Phân bố nhãn chuẩn hóa theo tầng `rrf_rank`:
  - Vùng `1-20` (10 cặp): `9 NOINFO`, `1 REFUTE` (`P29` tại `rrf_rank = 20`); ca biên `P16` nằm tại `rrf_rank = 1`.
  - Vùng `21-60` (10 cặp): `10 NOINFO`.
  - Vùng `61-100` (10 cặp): `10 NOINFO`.
- Tất cả các cặp được gán nhãn trùng khớp hoàn toàn với gói `30` cặp SciFact TRAIN UNJUDGED trong [`../sampling_manifest.json`](../sampling_manifest.json).

---

## 6. Danh sách mục cần con người xem xét & Kết luận

**Kết luận cuối cùng:** **`REQUIRES_MANUAL_REVIEW`**

Lý do không thể kết luận `PASS_WITH_LIMITATIONS`:
1. **Không tuân thủ schema và thiếu trường bắt buộc:** 100% file bị UTF-8 BOM, 100% nhãn thô sai chuẩn enum (`NEI`/`NOT_ENOUGH_INFO`/`CONTRADICT` thay vì `NOINFO`/`REFUTE`), và **100% thiếu `minutes`** nên không đánh giá được chi phí thời gian của pilot.
2. **$\kappa = 1.00$ không chứng minh được độ tin cậy:** Phân bố quá lệch (`29/30` là `NOINFO`, `0 SUPPORT`, `0 UNSURE`), toàn bộ $\kappa$ chỉ đứng trên 1 cặp `P29` có dấu hiệu suy luận gián tiếp.
3. **Hai ca trọng tâm chưa được giải quyết dứt điểm (`P16`, `P29`):** Cần người kiểm định/research-owner rà soát thủ công `P16` (ranh giới `NOINFO` vs `SUPPORT` vs `UNSURE`) và `P29` (mức độ chấp nhận suy luận cơ chế gián tiếp cho `REFUTE` và xác minh tính độc lập gán nhãn), bổ sung lại `minutes` hoặc chuẩn hóa quy trình nhập liệu trước khi chuyển sang gán nhãn quy mô lớn hơn.
