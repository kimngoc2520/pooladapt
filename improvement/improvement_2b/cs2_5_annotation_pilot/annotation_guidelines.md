# CS2.5 Pilot Annotation Guidelines (SciFact UNJUDGED Pairs)

**Mục đích:** Gán nhãn mức độ hỗ trợ/bác bỏ ở cấp độ **claim–abstract** cho 30 cặp `(claim, title + abstract)` thuộc tập **SciFact TRAIN UNJUDGED** (các cặp có mặt trong candidate pool N=100 nhưng không có bản ghi trong `data/scifact/qrels/train_split.tsv`).

> [!IMPORTANT]
> Kết quả pilot nhằm kiểm tra tỷ lệ dương tính tiềm ẩn trong vùng `UNJUDGED` và độ rõ ràng của hướng dẫn gán nhãn; **không** đánh đồng nhãn annotation với điểm Cross-Encoder hay thứ hạng retrieval.

---

## 1. Quy tắc mù (Blind Rules)

1. Chỉ sử dụng file [`annotation_blind.csv`](./annotation_blind.csv) (`pair_id`, `claim`, `title`, `abstract`).
2. **Không** mở [`sampling_metadata.csv`](./sampling_metadata.csv), không tra cứu `query_id`, `doc_id`, `rrf_rank`, `bm25_rank`, `dense_rank`, `qrels` hay điểm Cross-Encoder trong suốt quá trình gán nhãn độc lập.
3. Không tìm kiếm trên Internet, không dùng LLM bên ngoài để gán nhãn hộ; mọi quyết định phải dựa **duy nhất** vào `title` và `abstract` được cung cấp.
4. Annotator A và Annotator B gán nhãn **độc lập hoàn toàn**, không trao đổi trước khi khóa file đầu ra.

---

## 2. Định nghĩa 4 nhãn (`label`)

Chỉ sử dụng đúng một trong bốn giá trị viết hoa sau ở cột `label`:

### `SUPPORT`
- `title` và/hoặc `abstract` chứa **bằng chứng trực tiếp** (hoặc suy luận tất yếu trực tiếp từ kết quả nghiên cứu được trình bày trong abstract) khẳng định **toàn bộ mệnh đề chính** của `claim`.
- Các chi tiết định hướng (tăng/giảm, kích hoạt/ức chế, tương quan dương/âm, điều kiện bệnh lý/sinh học) trong `claim` phải khớp với kết luận trong `abstract`.

### `REFUTE`
- `title` và/hoặc `abstract` chứa **bằng chứng trực tiếp** mâu thuẫn hoặc bác bỏ `claim` (ví dụ: khẳng định hướng tác động ngược lại, phủ nhận mối liên hệ được nêu trong `claim`, hoặc báo cáo kết quả âm tính trực tiếp với đúng đối tượng/cơ chế trong `claim`).

### `NOINFO`
- `title` và `abstract` **không** cung cấp đủ bằng chứng trực tiếp để khẳng định hay bác bỏ `claim`.
- **QUY TẮC BẮT BUỘC (Cùng chủ đề $\neq$ Bằng chứng):**
  - **Cùng chủ đề, cùng gen/protein/bệnh/thuốc hoặc có từ khóa trùng khớp với `claim` nhưng KHÔNG có bằng chứng trực tiếp chứng minh hoặc bác bỏ chính mệnh đề của `claim` $\Rightarrow$ BẮT BUỘC gán `NOINFO`.**
  - Không suy diễn bắc cầu dựa trên kiến thức nền ngoài văn bản; nếu abstract chỉ nghiên cứu một khía cạnh liên quan nhưng không kiểm chứng mệnh đề trong `claim`, nhãn là `NOINFO`.

### `UNSURE`
- Chỉ dùng khi **đã đọc kỹ toàn bộ `title` và `abstract`** nhưng vẫn không thể quyết định giữa `SUPPORT` / `REFUTE` / `NOINFO` do câu văn mơ hồ về mặt ngữ nghĩa, thuật ngữ sinh học tối nghĩa cần đối chiếu chuyên môn sâu, hoặc mâu thuẫn nội tại trong chính abstract.
- **Lưu ý:** Không lạm dụng `UNSURE` cho trường hợp "không thấy bằng chứng"; nếu thiếu bằng chứng trực tiếp rõ ràng thì nhãn đúng là **`NOINFO`**.

---

## 3. Quy tắc điền các cột trong `annotator_A.csv` / `annotator_B.csv`

Schema: `pair_id,label,evidence_sentence,note,minutes`

1. **`pair_id`**: Giữ nguyên giá trị `P01`..`P30` và giữ nguyên thứ tự dòng như template.
2. **`label`**: Một trong `{SUPPORT, REFUTE, NOINFO, UNSURE}`. Không để trống.
3. **`evidence_sentence`**:
   - **Bắt buộc** khi `label` là `SUPPORT` hoặc `REFUTE`: trích dẫn nguyên văn câu (hoặc các câu ngắn gọn) trong `title`/`abstract` làm căn cứ cho nhãn. Nếu nhiều câu, nối bằng ` | `.
   - Để trống (hoặc ghi câu liên quan gần nhất kèm giải thích ở `note`) khi `label` là `NOINFO` hoặc `UNSURE`.
4. **`note`**:
   - Khuyến khích ghi ngắn gọn lý do quyết định đặc biệt (ví dụ: *"cùng chủ đề TNF-alpha nhưng chỉ xét trên mô hình khác, không kiểm chứng claim"* đối với `NOINFO`, hoặc lý do phân vân đối với `UNSURE`).
5. **`minutes`**:
   - Thời gian thực tế (phút, số thập phân dương, ví dụ `1.5`, `2.0`) để đọc và gán nhãn cho cặp đó, tính riêng cho từng cặp để ước lượng chi phí gán nhãn nếu mở rộng sau pilot.
