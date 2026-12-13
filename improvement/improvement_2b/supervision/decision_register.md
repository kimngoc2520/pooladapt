# PoolAdapt 2B -- Decision Register

**Trạng thái:** Revised decision proposal -- chờ Research Owner / nhóm /
giảng viên xác nhận.\
**Phạm vi:** Các quyết định cần chốt trước khi freeze protocol và
training nhánh 2B.\
**Nguyên tắc:** `PENDING`, `REVISE` và `PROPOSED` không được xem là đã phê duyệt.
Không training trước khi các điều kiện blocking được giải quyết.

## 1. Tóm tắt trạng thái

  -----------------------------------------------------------------------
  ID                      Nội dung                Trạng thái đề xuất
  ----------------------- ----------------------- -----------------------
  D01                     Supervision objective   APPROVE WITH CONDITION

  D02                     UNJUDGED handling       PROPOSED -- READY
                                                  FOR APPROVAL

  D03                     Zero-positive queries   APPROVE

  D04                     Evaluation budgets và   PROPOSED -- READY
                          statistical testing     FOR APPROVAL

  D05                     Candidate feature       APPROVE WITH CONDITION
                          contract

  D06                     Ridge và alpha          APPROVE WITH CONDITION
                          selection

  D07                     Noise gate / split-half PROPOSED -- READY
                          reliability             FOR APPROVAL

  D08                     Data split và           APPROVE WITH CONDITION
                          evaluation claims

  S01                     Phạm vi contribution và PENDING SUPERVISOR
                          nhánh 2A                CONFIRMATION

  S02                     Xác minh CE score cache BLOCKING
  -----------------------------------------------------------------------

## 2. Chi tiết quyết định

### D01 -- Supervision objective

**Đề xuất:** Sử dụng `observed_qrels_utility` làm supervision objective
cho candidate-level selector.

**Điều kiện:** Phải diễn giải cùng D02. Utility phản ánh qrels quan sát
được và quy ước metric đã chọn; không phải relevance utility đầy đủ hoặc
ground truth tuyệt đối.

**Evidence cần đối chiếu:** -
`improvement/improvement_2b/cs2_4_supervision_decision_analysis.md` -
`improvement/improvement_2b/cs2_4_evaluation_protocol.md`

**Trạng thái:** `APPROVE_WITH_CONDITION`

### D02 -- UNJUDGED handling

Qrels hiện có tính positive-only. Khi tính nDCG, candidate UNJUDGED được
gán gain = 0 theo quy ước metric. Điều này ảnh hưởng trực tiếp đến
utility labels.

**Câu chữ đề xuất đưa vào protocol:**

> Candidate không có qrels judgment được gán gain bằng 0 trong phép tính
> nDCG. Đây là giả định vận hành của phép đánh giá trên qrels hiện có,
> không đồng nghĩa với việc candidate đó đã được xác nhận là
> non-relevant. Vì qrels có tính positive-only, utility labels phản ánh
> observed-qrels utility, không phải relevance utility đầy đủ.

**Sensitivity analysis:** Hiện chưa xác định được sensitivity analysis hợp lệ từ judgments hiện có mà không bổ sung giả định không được hỗ trợ. Vì vậy, không tạo pseudo-negative labels và không chuyển UNJUDGED thành negative đã xác minh. Ghi nhận đây là **limitation**: observed-qrels utility có thể bị ảnh hưởng bởi incomplete/positive-only judgments; nghiên cứu không khẳng định đã đo được mức độ nhạy của kết quả đối với các unjudged candidates.

**Evidence cần đối chiếu:** `cs2_4_supervision_decision_analysis.md`,
`supervision_decision.md`.

**Trạng thái:** `PROPOSED -- READY FOR APPROVAL` (chưa freeze).

### D03 -- Zero-positive queries

**Đề xuất:** Giữ query không có positive qrels trong candidate pool;
không loại khỏi split chỉ vì không có in-pool positive.

Số liệu được ghi trong phân tích trước: - TRAIN: 29 zero-positive
queries. - VALIDATION: 6 zero-positive queries.

Giữ query trong split và end-to-end evaluation, loại 29 query TRAIN này khỏi utility fitting và noise-gate denominator. Báo cáo subgroup riêng. Query không có positive trong pool vẫn có IDCG > 0 vì IDCG được tính trên toàn bộ qrels; query đó nhận nDCG = 0 và vẫn được giữ trong phép tính trung bình. Không diễn giải utility
bằng 0 như bằng chứng selector không học được gì nếu query không có
judged positive trong pool.

**Evidence:** `cs2_4_supervision_decision_analysis.md`.

**Trạng thái:** `APPROVE` (câu chữ metric đã chỉnh theo implementation; cần giữ đúng trong protocol).

### D04 -- Evaluation budgets và statistical testing

**Budget đề xuất:** - Primary evaluation budget: `K=20`. - Sensitivity
budgets: `K ∈ {10, 30, 50}`. - Full Rerank `K=100`: chỉ là **Full Rerank reference**, không phải quality ceiling và không thuộc nhóm matched-budget comparisons. Trong kết quả hiện có, nDCG@10 của Full Rerank (0.7063) thấp hơn Fixed Prefix-20 (0.7124). - Nếu giữ
scalar utility target của B1, training utility có thể tổng hợp
`B ∈ {10,20,30,50}`. Phải phân biệt training utility budgets với primary
evaluation budget.

**Lịch sử lựa chọn K=20:** K=20 đã được lựa chọn sau khi xem kết quả
Development bao gồm 162 query Validation trong các phase trước. Không mô
tả K=20 là lựa chọn hoàn toàn pre-registered hoặc Validation chưa từng
được xem.

Kết quả tại K=20 trên SciFact Development, gồm cả Validation, là **exploratory**, vì K được chọn sau khi xem dữ liệu này.

**Holm correction -- phương án đề xuất để nhóm duyệt:**

- Chọn **Phương án 1 — Primary-only claim**.
- Primary hypothesis duy nhất: PoolAdapt so với Fixed Prefix-20 tại K=20.
- Holm correction chỉ áp dụng cho family hypothesis primary đã đăng ký; nếu chỉ có một contrast primary thì không phát sinh điều chỉnh giữa bốn budget.
- K=10/30/50 chỉ là sensitivity analyses mô tả/đánh giá độ ổn định; không dùng để thay thế primary contrast hoặc tuyên bố thành công khi K=20 không đạt.
- Full Rerank K=100 chỉ báo cáo như Full Rerank reference, không đưa vào family matched-budget primary tests.

Không được tuyên bố K=20 là primary duy nhất nhưng sau đó chọn budget có
kết quả tốt nhất để kết luận mà không điều chỉnh multiplicity.

Luôn so sánh với Fixed Prefix và baseline phù hợp tại cùng số candidate
được rerank. Full Rerank K=100 là reference, không thay thế
matched-budget comparison.

**Evidence:** `cs2_4_evaluation_protocol.md`; lịch sử lựa chọn K=20 cần
đối chiếu các tài liệu CS1/CS-D và execution records.

**Trạng thái:** `PROPOSED -- READY FOR APPROVAL` (chưa freeze).

### D05 -- Candidate feature contract

Chọn candidate-level features theo luật được định trước, chỉ sử dụng
TRAIN.

Trước khi freeze cần ghi rõ: - Whitelist cuối cùng và công thức từng
feature. - Normalization và missingness handling. - Tie-break và thứ tự
candidate đầu vào. - Feature bị cấm do leakage hoặc không khả dụng khi
inference. - Quy trình ablation/feature selection và tiêu chí quyết
định.

Không gộp A1 query/pool-level 12-feature schema với 2B candidate-level
schema. Đây là hai schema khác nhau. Tám raw candidate features trong
`candidate_features.csv` là evidence về dữ liệu hiện tại, không tự động
trở thành whitelist đã duyệt.

**Evidence:** `cs2_4_feature_contract_proposal.md`,
`experiments/run_candidate_logging.py`.

**Trạng thái:** `APPROVE_WITH_CONDITION`

### D06 -- Ridge và alpha selection

**Đề xuất:** Chọn alpha theo ranking metric, không chỉ theo regression
loss.

Quy trình: 1. Dùng 5-fold `GroupKFold` theo query trên TRAIN. 2. Với mỗi
alpha, train trên bốn folds và dự đoán fold còn lại. 3. Áp dụng
selector, candidate ordering và tie-break đã freeze. 4. Tính nDCG@10 tại
K=20 theo query trên held-out fold. 5. Aggregate metric theo query/fold
bằng quy tắc ghi trước; không gộp candidate rows thành các quan sát độc
lập. 6. Chọn alpha có mean CV nDCG@10 cao nhất. 7. Nếu hòa theo
precision/rounding rule đã định trước, chọn alpha lớn hơn để ưu tiên
regularization mạnh hơn. 8. MSE chỉ là diagnostic, không phải tiêu chí
chọn alpha.

Cần freeze alpha grid, fold aggregation, tie tolerance, seed và GroupKFold configuration trước khi chạy. Nếu `IDCG = 0` thì nDCG = 0 và báo cáo số query (theo protocol; TRAIN hiện không có query nào như vậy).

**Evidence:** B1 v2.2 là draft proposal; đối chiếu thêm
`cs2_4_evaluation_protocol.md`.

**Trạng thái:** `APPROVE_WITH_CONDITION`

### D07 -- Noise gate và split-half reliability

**Bộ quy tắc đề xuất để nhóm duyệt (chưa được freeze):**

- **Target tính gate:** split-half reliability, `SE/abs(mean)` và tỷ lệ utility khác 0 (`abs(utility) > ε`) được tính trên **scalar target** (trung bình không trọng số của utility ở 4 budget, đúng target Ridge sẽ học). Kết quả theo từng budget chỉ báo cáo thêm. Gate 2 dùng đơn vị eligible query.

- Chia 32 contexts thành hai nửa 16/16 theo quy trình deterministic và seed đã ghi trong manifest.
- Tính **Pearson correlation trên raw utility values trong từng query**; sau đó lấy trung bình các correlation hợp lệ ở cấp query. Không gộp candidate rows giữa các query.
- Ngưỡng đề xuất: **τ = 0.50 trên raw Pearson correlation**, không áp dụng Spearman--Brown correction cho gate primary.
- Query có variance bằng 0 ở một trong hai nửa không có correlation xác định: loại query đó khỏi phép tính tương quan và báo cáo rõ số query bị loại trên tổng số eligible TRAIN queries.
- Coverage tối thiểu (đề xuất): ít nhất **50% eligible TRAIN queries** (có positive trong pool) có correlation hợp lệ. Nếu thấp hơn, gate reliability được xem là không đạt.
- `SE/abs(mean)` là **report-only**, chỉ tính cho candidate có `abs(mean utility) > ε`, với **ε = 1e-12**. Báo cáo số candidate đủ điều kiện và số bị loại.
- Báo cáo thêm phân bố correlation theo query và số query hợp lệ; không chỉ báo cáo mean.

Spearman--Brown correction có thể được báo cáo như thông tin bổ sung, nhưng không thay thế raw correlation threshold trong quyết định gate này.

Các gate khác:
- Fraction `utility != 0 ≥ 5%`.
- Fraction eligible queries có ít nhất một scalar candidate target khác 0 `≥ 50%`.

Tính gate trên TRAIN; không hạ ngưỡng sau khi xem kết quả. Tỷ lệ
875/80,900 ≈ 1.08% là tỷ lệ positive qrels trong candidate pool theo
thống kê trước đó, không đồng nhất với tỷ lệ utility khác 0. Không thể
dùng con số này để kết luận gate 5% chắc chắn trượt hoặc đạt.

**Điều kiện dừng:** Nếu noise gate không đạt theo protocol đã freeze,
dừng trước training; không điều chỉnh ngưỡng hậu nghiệm.

**Evidence:** B1 v2.2 draft; `cs2_4_supervision_decision_analysis.md`;
`supervision_decision.md`.

**Trạng thái:** `PROPOSED -- READY FOR APPROVAL` (chưa freeze).

### D08 -- Data split, prior use và evaluation claims

Không gọi split là untouched/independent held-out nếu dữ liệu đã được
xem hoặc sử dụng trong các phase phát triển trước.

  -----------------------------------------------------------------------
  Dataset/split           Lịch sử đã ghi nhận     Cách mô tả thận trọng
  ----------------------- ----------------------- -----------------------
  SciFact TRAIN           Đã dùng trong           Có thể dùng training
                          development và          theo protocol mới; công
                          heuristic analysis      khai lịch sử

  SciFact VALIDATION      Đã được xem trong CS1   Không phải independent
                          và CS-D                 validation

  SciFact TEST            Các phase trước đã đọc  Không gọi untouched
                          qrels TEST; mức độ sử   test; khóa truy cập mới
                          dụng cụ thể cần đối     cho selector
                          chiếu logs

  FiQA                    Dự kiến cross-domain;   Chỉ gọi independent nếu
                          cần xác minh lịch sử    chưa dùng phát
                          thực tế                 triển/lựa chọn selector

  HotpotQA                Dự kiến stress test;    Không tuyên bố độc lập
                          cần xác minh lịch sử    trước khi audit
                          thực tế                 provenance
  -----------------------------------------------------------------------

Đề xuất: - Train và CV trên SciFact TRAIN theo protocol mới. - Không
dùng SciFact VALIDATION như independent confirmation. - Freeze selector,
features, alpha, thresholds và inference code trước cross-domain
evaluation. - Ưu tiên FiQA nếu xác minh chưa dùng để phát triển
selector. - HotpotQA là stress test bổ sung sau khi xác minh lịch sử. -
Không cho selector tiếp cận kết quả Full Reranker trên TEST để chọn
feature, threshold, checkpoint hoặc hyperparameter.

**Evidence:** `supervision_decision.md`, `cs_d_closure_report.md`; các
ghi chú phase trước về TEST qrels cần đối chiếu execution logs trước khi
đưa ra claim chi tiết.

**Trạng thái:** `APPROVE_WITH_CONDITION`

## 3. Hai quyết định ngoài D01--D08

### S01 -- Phạm vi contribution và nhánh 2A

Câu "candidate-level selective reranking là contribution duy nhất" có
thể loại nhánh 2A (chọn K) khỏi research story. Đây là quyết định phạm
vi seminar, cần nhóm và giảng viên xác nhận.

Cần xác nhận: - Nhánh 2A là baseline/tiền đề hay một phần
contribution? - Nếu 2A không còn thuộc contribution, điều chỉnh RQ,
abstract, contribution statement và báo cáo tương ứng. - Không tự coi
phạm vi contribution đã được thống nhất chỉ từ decision register kỹ
thuật.

**Trạng thái:** `PENDING_SUPERVISOR_CONFIRMATION`

### S02 -- Xác minh Cross-Encoder score cache

CE cache đang được ghi nhận là `OBSERVED_ONLY`. Không nâng thành
verified training labels chỉ bằng cách sử dụng lại cache.

Trước utility-label generation và validation evaluation:
- Xác minh Cross-Encoder model snapshot/revision là **`233902d…`** cho cả TRAIN và VALIDATION.
- Xác minh query-candidate alignment và coverage riêng cho TRAIN và VALIDATION.
- Kiểm tra score completeness, finite values, tie handling và deterministic ordering trên cả hai split.
- Kiểm tra provenance, execution metadata và khả năng tái lập.
- Nếu cache hiện tại không đủ evidence, chạy lại Cross-Encoder cho **cả TRAIN và VALIDATION**, cùng một revision `233902d…` và cùng execution manifest đã freeze.

**Điều kiện dừng:** Không sinh utility labels từ cache chưa được xác
minh.

**Trạng thái:** `BLOCKING`

## 4. Checklist trước training

-   [ ] B1 v2.2 đã được commit vào repo.
-   [ ] D01--D08 được Research Owner duyệt; các mục PROPOSED có quyết định
    cuối.
-   [ ] S01 -- phạm vi contribution được nhóm/giảng viên xác nhận.
-   [ ] D02 -- metric assumption và diễn giải UNJUDGED được ghi rõ.
-   [ ] D04 -- K=20 primary contrast với Fixed Prefix-20 và Holm family được chốt; K=10/30/50 chỉ là sensitivity; Full Rerank K=100 chỉ là reference.
-   [ ] D05 -- feature contract, formulas, normalization và missingness
    rules được freeze.
-   [ ] D06 -- alpha selection và fold aggregation được freeze.
-   [ ] D07 -- gate trên scalar target, gate 2 theo eligible query, Pearson raw per-query, τ=0.50, coverage tối thiểu 50% eligible TRAIN queries, ε=1e-12, SE/abs(mean) report-only được nhóm duyệt và freeze trước khi chạy.
-   [ ] D08 -- prior-use inventory và dataset eligibility được xác minh.
-   [ ] S02 -- CE cache được xác minh hoặc CE chạy lại trên cả TRAIN và VALIDATION, cùng revision `233902d…`.
-   [ ] Data split, config, seed, code revision và artifact hashes được
    ghi manifest.
-   [ ] Utility labels chỉ được tạo trên TRAIN; không sử dụng TEST qrels
    hoặc TEST CE cache.
-   [ ] Noise gate đạt theo ngưỡng đã freeze.

Nếu bất kỳ điều kiện blocking nào không đạt, dừng trước training và ghi
nhận kết quả. Không hạ threshold hoặc thay đổi protocol sau khi xem kết
quả.

## 5. Approval log

  ID    Người duyệt   Quyết định   Ngày   Ghi chú
  ----- ------------- ------------ ------ ---------
  D01                 PENDING
  D02                 PENDING
  D03                 PENDING
  D04                 PENDING
  D05                 PENDING
  D06                 PENDING
  D07                 PENDING
  D08                 PENDING
  S01                 PENDING
  S02                 PENDING

## 6. Evidence index

Đối chiếu đúng branch/commit trước khi xem các file dưới đây là bản hiện
hành:

-   `improvement/improvement_2b/supervision_decision.md`
-   `improvement/improvement_2b/cs_d_closure_report.md`
-   `improvement/improvement_2b/cs2_4_supervision_decision_analysis.md`
-   `improvement/improvement_2b/cs2_4_feature_contract_proposal.md`
-   `improvement/improvement_2b/cs2_4_evaluation_protocol.md`
-   `improvement/improvement_2b/cs2_4_protocol_decision_matrix.md`
-   `experiments/run_candidate_logging.py`

**Giới hạn evidence:** Các số liệu và trạng thái trong tài liệu này được
kế thừa từ audit/analysis notes trước đó. Việc tạo decision register
không đồng nghĩa đã chạy lại pipeline, tính lại số liệu, xác minh raw
ZIP hoặc xác nhận trạng thái mới nhất của mọi file trong repository.
