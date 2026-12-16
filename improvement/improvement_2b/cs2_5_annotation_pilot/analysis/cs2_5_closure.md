# CS2.5 Annotation Pilot Closure Document

**Trạng thái chính thức:** **`REQUIRES_MANUAL_REVIEW`**
**Phạm vi tài liệu:** Đóng pha pilot gán nhãn mù 30 cặp `SciFact TRAIN UNJUDGED` dựa trên 14 artifacts đã xác minh tại `improvement/improvement_2b/cs2_5_annotation_pilot/` và `quality_audit/`. Không sửa, ghi đè hay chuẩn hóa ngược vào các file annotation gốc (`annotator_A_labeled.csv`, `annotator_B_labeled.csv`, `annotation_blind.csv`).

---

## A. Overall Status

- CS2.5 pilot đã hoàn tất hai file gán nhãn ([`../annotator_A_labeled.csv`](../annotator_A_labeled.csv), [`../annotator_B_labeled.csv`](../annotator_B_labeled.csv)) và kiểm định chất lượng có hỗ trợ AI ([`../quality_audit/quality_audit_report.md`](../quality_audit/quality_audit_report.md)).
- Trạng thái đóng chính thức của CS2.5 là **`REQUIRES_MANUAL_REVIEW`**.
- **Giới hạn sử dụng bắt buộc:**
  - **Chưa đủ điều kiện** sử dụng làm dữ liệu giám sát (supervision) để train hoặc tune learned selector.
  - **Không đủ căn cứ** để xem 30 nhãn pilot là ground truth.
  - **Không** đưa 30 cặp/nhãn pilot vào benchmark official qrels, và **không** sử dụng để đánh giá `nDCG@10`, `Recall@10` hoặc `MRR@10`.
  - **Không** tự động coi `NOINFO` (hoặc `NEI`/`NOT_ENOUGH_INFO`) là `qrels = 0`.
  - CS2.5 chỉ phục vụ đánh giá tính khả thi của quy trình gán nhãn và ghi nhận các vấn đề cần hai thành viên rà soát thủ công.

---

## B. Technical Findings

Các phát hiện kỹ thuật đã được xác minh trực tiếp từ [`../quality_audit/annotation_validation.json`](../quality_audit/annotation_validation.json), [`../quality_audit/normalized_agreement.json`](../quality_audit/normalized_agreement.json) và [`../quality_audit/evidence_audit.csv`](../quality_audit/evidence_audit.csv):

1. **Enum nhãn chưa chuẩn theo [`../annotation_guidelines.md`](../annotation_guidelines.md):**
   - Guideline chuẩn quy định 4 nhãn: `SUPPORT`, `REFUTE`, `NOINFO`, `UNSURE`.
   - Annotator A thực tế sử dụng: `NEI` (29/30), `CONTRADICT` (1/30 — `P29`).
   - Annotator B thực tế sử dụng: `NOT_ENOUGH_INFO` (29/30), `CONTRADICT` (1/30 — `P29`).
   - Raw string agreement trước chuẩn hóa là `1 / 30` (`3.33%`, chỉ trùng trên `P29`).
2. **Cột `minutes` trống trên toàn bộ `30/30` dòng ở cả hai file:** Không có dữ liệu thời gian gán nhãn thực tế; Audit giữ nguyên trạng thái khuyết (`MISSING_NOT_RECORDED`), không suy diễn hoặc điền bù.
3. **UTF-8 BOM (`0xEFBBBF`) xuất hiện ở cả hai file gán nhãn đã điền:** Header thô bắt đầu bằng `\ufeffpair_id` (đồng thời A dùng CRLF, B dùng LF), làm hỏng các CSV parser UTF-8 tiêu chuẩn không xử lý BOM.
4. **Phân bố lớp sau ánh xạ chuẩn hóa đề xuất (`30` cặp):**
   - `NOINFO`: `29` (`96.67%`)
   - `REFUTE`: `1` (`3.33%`)
   - `SUPPORT`: `0` (`0.00%`)
   - `UNSURE`: `0` (`0.00%`)
5. **Normalized agreement = `100%`** (`30 / 30`).
6. **Cohen's Kappa = `1.0` (`p_e = 0.935556`) và Gwet's AC1 = `1.0`** theo `quality_audit/normalized_agreement.json`.
7. **Giới hạn diễn giải độ đồng thuận:** Giá trị agreement/Kappa cao **không chứng minh tính chính xác (accuracy) hay hiệu lực (validity)** của nhãn. Do lệch phân bố cực độ (`29 NOINFO`, `1 REFUTE`, `0 SUPPORT`, `0 UNSURE`) trên cỡ mẫu nhỏ (`30` cặp), giá trị chẩn đoán của $\kappa = 1.0$ rất hạn chế (phụ thuộc duy nhất vào `P29`) và hoàn toàn chưa đo được độ tin cậy cho hai nhãn `SUPPORT` và `UNSURE`.

---

## C. AI-Assisted Annotation Limitation

- Quá trình thực hiện/sàng lọc pilot có sự hỗ trợ của AI; quy trình này **không đáp ứng đầy đủ** yêu cầu gán nhãn độc lập hoàn toàn giữa hai người gán được nêu tại [`../annotation_guidelines.md`](../annotation_guidelines.md) (Mục 1 — Quy tắc mù / mục 1.3 kiểm soát quy trình).
- Sàng lọc rủi ro ngữ nghĩa bằng AI tại [`../quality_audit/semantic_risk_flags.csv`](../quality_audit/semantic_risk_flags.csv) **không phải** trọng tài con người độc lập (third-party human adjudication) và **không thể** dùng để xác nhận độ đúng của nhãn.
- Cỡ mẫu pilot `30` cặp (mỗi tầng RRF `1-20`, `21-60`, `61-100` chỉ có 10 cặp) **không đủ** để ước lượng hay suy rộng tỷ lệ bằng chứng bị bỏ sót (missing-evidence / false-negative rate) trên tổng `64,006` cặp `SciFact TRAIN UNJUDGED`.

---

## D. Cases Requiring Manual Review

Hai thành viên cần cùng xem xét độc lập, thảo luận hòa giải và ghi kết quả vào [`./adjudication_log.csv`](./adjudication_log.csv) (tài liệu này **không** tự adjudicate và **không** thay đổi nhãn gốc):

- **`P16`** (`A: NEI`, `B: NOT_ENOUGH_INFO` — cờ `partial_claim_support`, mức `HIGH`):
  - Claim đề cập *"Increased flux of microbial products provokes immune responses"*; abstract thảo luận hệ miễn dịch phát hiện *"features of microbial viability"* để kích hoạt đáp ứng kháng khuẩn.
  - Cả hai annotator tự ghi chú là ca biên (`Borderline` / `CA BIÊN... nếu guideline cho phép suy luận rộng thì có thể là SUPPORT`), cần xác định rõ evidence có hỗ trợ trực tiếp toàn bộ claim hay chỉ chạm một phần phạm vi chủ đề.
- **`P29`** (`A: CONTRADICT`, `B: CONTRADICT` — cờ `refute_vs_noinfo_confusion`, mức `HIGH`):
  - Cặp `CONTRADICT` duy nhất trong pilot. Câu trích dẫn duy nhất mô tả `CD200 deletion` gây `myeloid cell dysregulation` và tăng nhạy cảm `autoimmune inflammation` — suy luận gián tiếp tới mệnh đề *"deregulated and prolonged activation of monocytes improves inflammatory disease outcomes"* (như chính Annotator B ghi chú `"(suy luận gián tiếp)"`). Cần quyết định `REFUTE` hay `NOINFO` theo tiêu chí bằng chứng trực tiếp trong guideline, đồng thời kiểm tra ngữ cảnh câu liên quan tới `monocytes` trong abstract và xác minh tính độc lập gán nhãn.

*(Ngoài ra, 5 cặp mức `LOW` gồm `P04`, `P06`, `P13`, `P14`, `P21` được ghi nhận trong `semantic_risk_flags.csv` để rà soát nhanh vệ sinh ghi chú khi cần.)*

---

## E. Human Actions Pending

Các công việc bắt buộc do hai thành viên và/hoặc research-owner thực hiện trước bất kỳ bước gán nhãn mở rộng nào:

1. **Xác nhận label mapping chính thức:** Phê duyệt bảng ánh xạ tại [`./label_mapping_proposed.csv`](./label_mapping_proposed.csv), đặc biệt xác nhận ý nghĩa thực tế của nhãn thô `CONTRADICT` có tương ứng đúng với định nghĩa `REFUTE` trong guideline hay không (`PENDING_OWNER_APPROVAL`).
2. **Review và adjudicate `P16`:** Điền quyết định chính thức vào [`./adjudication_log.csv`](./adjudication_log.csv).
3. **Review và adjudicate `P29`:** Điền quyết định chính thức vào [`./adjudication_log.csv`](./adjudication_log.csv).
4. **Xác nhận quy tắc xử lý evidence gián tiếp:** Chốt rõ bằng văn bản mức độ suy luận bắc cầu tối đa được phép cho `SUPPORT` và `REFUTE` so với `NOINFO`.
5. **Xử lý trường `minutes` bị khuyết:** Xác nhận ghi nhận chính thức trạng thái **`MISSING_NOT_RECORDED`** và giữ nguyên giá trị trống trên pilot hiện tại (chỉ bổ sung nếu có log thời gian thực tế đáng tin cậy từ công cụ gán nhãn; **không** tự ước lượng hoặc điền bù hậu kiểm).
6. **Xác nhận quy chuẩn file đầu ra mới (nếu xuất bản bản chuẩn hóa riêng):** Thống nhất loại bỏ UTF-8 BOM, đồng nhất line ending (LF/CRLF) và bắt buộc chọn đúng 1 trong 4 nhãn enum chuẩn `{SUPPORT, REFUTE, NOINFO, UNSURE}` trong một file dẫn xuất mới, giữ nguyên hai file gốc bất biến.
