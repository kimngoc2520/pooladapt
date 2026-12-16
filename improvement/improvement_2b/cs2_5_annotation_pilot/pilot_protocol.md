# CS2.5 Pilot Annotation Protocol

**Phạm vi:** Pilot gán nhãn mù trên **30 cặp UNJUDGED** lấy mẫu phân tầng từ **SciFact TRAIN** (`10` cặp mỗi vùng RRF rank `1-20`, `21-60`, `61-100`; tối đa `1` cặp/query; seed `42`).
**Trạng thái tài liệu:** Quy trình thực thi và tiêu chuẩn kiểm tra sơ bộ cho pilot; **các ngưỡng chấp nhận định lượng dưới đây là ĐỀ XUẤT chờ research-owner phê duyệt chính thức**, không phải ngưỡng đã được xác nhận trước.

---

## 1. Cấu trúc gói dữ liệu Pilot

- [`annotation_blind.csv`](./annotation_blind.csv): 30 cặp `(pair_id, claim, title, abstract)` nguyên văn, không cắt gọn, đã xáo trộn thứ tự bằng seed `42`. `pair_id` (`P01`..`P30`) không mã hóa `query_id`, `doc_id`, `rrf_rank` hay vùng rank.
- [`annotator_A.csv`](./annotator_A.csv), [`annotator_B.csv`](./annotator_B.csv): Template trống cho 2 annotator độc lập (`pair_id,label,evidence_sentence,note,minutes`).
- [`sampling_metadata.csv`](./sampling_metadata.csv): Bảng ánh xạ đối chiếu sau khi hoàn tất gán nhãn (`pair_id,query_id,doc_id,rrf_rank,bm25_rank,dense_rank,vùng,nguồn`). **Giữ tách biệt khỏi annotator trong giai đoạn gán nhãn.**
- [`annotation_guidelines.md`](./annotation_guidelines.md): Quy định chi tiết 4 nhãn `SUPPORT`, `REFUTE`, `NOINFO`, `UNSURE`.
- [`sampling_manifest.json`](./sampling_manifest.json): Thông tin seed, đường dẫn & SHA-256 nguồn, phân bố vùng và bất biến lấy mẫu.

---

## 2. Quy trình thực hiện Pilot

1. **Khởi động & Hiệu chỉnh nhanh (Calibration đọc hiểu guideline):**
   - Hai annotator đọc kỹ [`annotation_guidelines.md`](./annotation_guidelines.md) trước khi mở file template (lưu ý đặc biệt quy tắc *cùng chủ đề nhưng không có bằng chứng trực tiếp $\Rightarrow$ `NOINFO`*).
2. **Gán nhãn mù độc lập (Independent Blind Annotation):**
   - Annotator A chỉ điền [`annotator_A.csv`](./annotator_A.csv); Annotator B chỉ điền [`annotator_B.csv`](./annotator_B.csv).
   - Cả hai chỉ đọc [`annotation_blind.csv`](./annotation_blind.csv). Tuyệt đối không mở `sampling_metadata.csv`, `qrels`, hay điểm Cross-Encoder.
   - Ghi nhận trung thực `evidence_sentence`, `note` và `minutes` cho từng cặp.
3. **Khóa file & Kiểm tra kỹ thuật (Validation Gate):**
   - Không sửa đổi sau khi nộp. Kiểm tra đủ 30/30 dòng, không có `label` ngoài `{SUPPORT, REFUTE, NOINFO, UNSURE}`, `SUPPORT`/`REFUTE` đều có `evidence_sentence`, `minutes > 0`.
4. **Tính toán độ đồng thuận & Giải mã đối chiếu (Unblinding & IAA):**
   - Chỉ sau khi cả hai file đã khóa hợp lệ mới tính chỉ số đồng thuận liên người gán (IAA) và ghép nối với [`sampling_metadata.csv`](./sampling_metadata.csv) để phân tích theo vùng (`1-20`, `21-60`, `61-100`) và nguồn (`both`, `bm25_only`, `dense_only`).
5. **Hòa giải bất đồng (Adjudication):**
   - Mọi cặp khác nhãn giữa A và B (và mọi cặp gán `UNSURE`) được thảo luận hậu kiểm để xác định nguyên nhân (thiếu rõ ràng trong guideline, nhầm lẫn chủ đề vs bằng chứng trực tiếp, hoặc giới hạn chuyên môn sinh học) nhằm cập nhật guideline trước khi xem xét mở rộng.

---

## 3. Tiêu chí và Ngưỡng chấp nhận (ĐỀ XUẤT — CHƯA PHÊ DUYỆT)

> [!NOTE]
> Vì bộ quy tắc CS2.5 chưa có ngưỡng chấp nhận được owner phê duyệt trước trong repo, các ngưỡng dưới đây được ghi nhận rõ là **ĐỀ XUẤT KỸ THUẬT** kèm cơ sở tham chiếu để owner xem xét phê duyệt hoặc điều chỉnh trước khi quyết định mở rộng annotation.

| Hạng mục | Chỉ số đo | Ngưỡng đề xuất *(PENDING OWNER APPROVAL)* | Cơ sở đề xuất |
|---|---|---|---|
| **1. Tính hoàn chỉnh kỹ thuật** | Tỷ lệ dòng hợp lệ (label hợp lệ, có `evidence_sentence` khi `SUPPORT`/`REFUTE`, `minutes > 0`) | **100% (30/30 cặp ở cả A & B)** | Điều kiện tất yếu về chất lượng dữ liệu trước khi tính IAA; không phụ thuộc giả định phân bố. |
| **2. Độ đồng thuận 4 nhãn** | Raw % agreement và Cohen's $\kappa$ (4 lớp) | **Đề xuất kiểm tra:** $\kappa \ge 0.60$ (*PASS sơ bộ*); $0.40 \le \kappa < 0.60$ (*Cần rà soát guideline & adjudication*); $\kappa < 0.40$ (*KHÔNG đạt — chỉnh sửa guideline trước khi tiếp tục*) | Tham chiếu thang Landis & Koch (1977) và khuyến nghị NLP của Artstein & Poesio (2008), trong đó $0.60$ thường là mốc tối thiểu cho độ tin cậy chấp nhận được ở bài toán NLI/evidence. **Cảnh báo:** Nếu lớp `NOINFO` chiếm tỷ lệ rất cao trong tập `UNJUDGED`, Cohen's $\kappa$ có thể bị kéo xuống do *prevalence paradox*; cần báo cáo song song ma trận nhầm lẫn và hệ số ít nhạy lệch lớp hơn (ví dụ Gwet's AC1) khi diễn giải. |
| **3. Độ đồng thuận nhị phân (Evidence vs No-evidence)** | Cohen's $\kappa$ trên nhóm gộp `{SUPPORT, REFUTE}` vs `{NOINFO, UNSURE}` | **Đề xuất:** $\kappa_{\text{bin}} \ge 0.60$ | Trong PoolAdapt, câu hỏi trọng tâm là phân biệt các cặp `UNJUDGED` thực sự mang bằng chứng (`SUPPORT`/`REFUTE`, tức false negatives tiềm ẩn của qrels) với cặp không có bằng chứng (`NOINFO`). |
| **4. Tỷ lệ `UNSURE`** | Tỷ lệ nhãn `UNSURE` trên mỗi annotator | **Đề xuất cờ cảnh báo:** $\le 15\%$ ($\le 4/30$ cặp mỗi người) | Pilot nhằm kiểm chứng guideline đủ rõ; tỷ lệ `UNSURE` cao cho thấy ranh giới `NOINFO` vs `SUPPORT`/`REFUTE` hoặc yêu cầu chuyên môn domain chưa được quy định đủ. |
| **5. Chi phí thời gian** | Tổng & trung vị `minutes`/cặp | **Không đặt ngưỡng cứng** (báo cáo thực nghiệm) | Chưa có baseline thời gian của team trên SciFact; dữ liệu pilot dùng để ước lượng nhân lực nếu mở rộng. |

---

## 4. Ranh giới sử dụng kết quả Pilot

- Pilot chỉ dùng **30 cặp thuộc SciFact TRAIN** và dùng để đánh giá độ khả thi / độ tin cậy gán nhãn, **không** dùng làm bộ đánh giá cuối và **không** được đụng tới tập **TEST**.
- Không tự suy diễn tỷ lệ false-negative toàn cục từ 30 cặp thành chứng minh thống kê cho toàn bộ 64,006 cặp UNJUDGED nếu không ước lượng sai số/khoảng tin cậy phù hợp theo tầng lấy mẫu (`1-20`, `21-60`, `61-100`).
