# PoolAdapt — Improvement 2C: Báo cáo nghiên cứu cuối cùng

Ngày đóng tài liệu:14-12-2026 (Asia/Saigon). Phạm vi2C.0–2C.4B;2C.5 chỉ tổng hợp và đóng nghiên cứu. Không thực nghiệm mới. Trạng thái: CLOSED_WITH_INCONCLUSIVE_FINDINGS / NOT_ACCEPTED. Mọi số là TRAIN trừ khi ghi Development hoặc metadata VALIDATION. Giá trị bảng được làm tròn để đọc; CSV nguồn và verified_results.csv/registered_comparisons.csv giữ độ chính xác máy.

1. [Giới thiệu và động cơ nghiên cứu](#chapter-1)
2. [Câu hỏi nghiên cứu và giả thuyết đã đóng băng](#chapter-2)
3. [Dữ liệu và tài nguyên thực nghiệm](#chapter-3)
4. [Phương pháp và mô hình hóa toán học](#chapter-4)
5. [Sinh nhãn utility và dữ liệu giám sát](#chapter-5)
6. [Phân tích khả thi và khoảng cải thiện oracle](#chapter-6)
7. [Thiết kế đặc trưng và ngăn rò rỉ](#chapter-7)
8. [Huấn luyện, triển khai và artifact mô hình](#chapter-8)
9. [Giao thức đánh giá và định nghĩa mẫu số](#chapter-9)
10. [Kết quả học utility chuẩn](#chapter-10)
11. [Học utility có trọng số](#chapter-11)
12. [Phân tích thống kê và quy tắc chấp nhận chính xác](#chapter-12)
13. [Ablation đặc trưng nhận biết nhóm ứng viên](#chapter-13)
14. [Phân tích thất bại và thảo luận nghiên cứu](#chapter-14)
15. [Quan hệ chất lượng–chi phí và bằng chứng tính toán](#chapter-15)
16. [Đóng góp và giá trị khoa học cần giữ](#chapter-16)
17. [Quan hệ với Improvement 3 và bàn giao dự kiến](#chapter-17)
18. [Hạn chế và đe dọa giá trị kết luận](#chapter-18)
19. [Hướng nghiên cứu tương lai — chưa thực hiện](#chapter-19)
20. [Kết luận cuối và đóng nghiên cứu](#chapter-20)

<a id="chapter-1"></a>

## Chương 1 — Giới thiệu và động cơ nghiên cứu

PoolAdapt nghiên cứu lựa chọn ứng viên để rerank bằng Cross-Encoder (CE) khi truy hồi lai tạo ra một nhóm lớn. Router điều phối truy hồi, lựa chọn, reranking và sinh câu trả lời; quyết định chọn ứng viên thuộc mô-đun PoolAdapt. Hai danh sách BM25 Top-100 và Dense Top-100 được hợp nhất thành nhóm N=100. Chấm điểm toàn bộ cặp truy vấn–tài liệu có khối lượng suy luận lớn hơn việc chọn một tập con. Improvement 2C nghiên cứu thành phần tập con với ngân sách logic cố định K=20; không thực nghiệm triển khai RAG agentic đầu cuối và không chứng minh tiết kiệm độ trễ.

Cần giữ đúng động cơ theo lịch sử. Improvement 2A nghiên cứu phân bổ K thích ứng. Quyết định đóng nghiên cứu ghi nhận controller hiện tại chưa đạt yêu cầu so sánh cùng chi phí và không chấp nhận H4 thay thế; ước lượng H4 trừ controller ở tiêu chí chính là +0,000373, CI [−0,002346,+0,003268]. Đây là kết quả của một nghiên cứu phân bổ cụ thể, không bác bỏ mọi phương pháp thích ứng. Improvement 2B đóng khảo sát heuristic lựa chọn cấp ứng viên đã đăng ký: không so sánh nào trong chín so sánh đạt đủ tiêu chí, và chưa xác nhận bộ chọn học được. Hạn chế giám sát gồm qrels chỉ có nhãn dương và nguồn gốc cache CE ở trạng thái OBSERVED_ONLY. 2C không thay đổi hai kết luận lịch sử này.

2C là mở rộng thăm dò mới: thay vì bắt chước các tài liệu được teacher CE ưu tiên hoặc dự đoán trực tiếp mức liên quan, xây dựng mục tiêu ngoại tuyến biểu diễn thay đổi nDCG@10 khi thực hiện một phép thay ứng viên cụ thể. Trước hết kiểm tra có phép thay hữu ích hay không; sau đó kiểm tra đặc trưng có trước CE có nhận diện được chúng trên truy vấn ngoài fold hay không. Utility và năng lực lựa chọn là hai khái niệm khác nhau: oracle được nhìn kết quả đánh giá, bộ chọn triển khai thì không. Fixed Prefix chọn hạng RRF gốc1–20. Phân bổ ngân sách thay đổi số cặp được chấm; phương pháp lựa chọn ở đây chỉ đổi đúng một thành viên trong tập có20 cặp.

Tài liệu tổng hợp 2C.0–2C.4B và đóng phạm vi nghiên cứu hữu hạn, phục vụ viết và bảo vệ báo cáo Seminar. Tài liệu không cho phép thực nghiệm tiếp. Bằng chứng số lấy từ tệp đã lưu; tài liệu bên ngoài chỉ cung cấp bối cảnh. Các cấu hình đã thử chưa tạo ra bộ chọn được chấp nhận để triển khai.



**Evidence / Bằng chứng:** [improvement/improvement_2/docs/improvement_2a_final_decision.md](../../../../improvement/improvement_2/docs/improvement_2a_final_decision.md); [improvement/improvement_2b/supervision_decision.md](../../../../improvement/improvement_2b/supervision_decision.md); [improvement/improvement_2C/docs/2c_research_protocol.md](../../../../improvement/improvement_2C/docs/2c_research_protocol.md).


<a id="chapter-2"></a>

## Chương 2 — Câu hỏi nghiên cứu và giả thuyết đã đóng băng

Các giao thức không đặt tên giả thuyết theo hệ H1–H6. Nhãn RQ trong bảng chỉ phục vụ biên tập cho câu hỏi và quy tắc quyết định đã thực sự tồn tại, không phải kiểm định mới. Ở2C.2, giả thuyết khả thi được vận hành bằng khoảng cải thiện oracle đủ ý nghĩa và có hỗ trợ trên đủ truy vấn. Ngưỡng đề xuất δ_min=0,005 và ít nhất max(33,ceil(0,05n)) truy vấn có cơ hội dương được đóng băng trước khi tính utility. GO đòi hỏi cận dưới CI95% vượt ngưỡng; cận trên dưới ngưỡng dẫn đến kết luận thiếu headroom; các trường hợp còn lại cần xem xét.

Trước huấn luyện chuẩn, bản sửa đổi chọn sẵn M3 là cấu hình quan tâm. Hai so sánh nDCG chính là M3−Prefix20 và M3−M2. Cải thiện có ý nghĩa thực tiễn so với baseline đòi hỏi p Holm<0,05 và cận dưới CI>0,005; việc tiến tiếp còn cần đóng góp pool dương với p Holm<0,05 và cận dưới>0. Không được chọn một mô hình khác sau kết quả để cứu cấu hình chính. M0/M1/M2 là các tham chiếu và ablation cố định.

Sau pilot chuẩn chưa kết luận,2C.4B đưa ra giả thuyết tiếp nối riêng rằng trọng số mục tiêu1/5/5 có thể cải thiện nhận diện utility khác không. Thực nghiệm cố định hai mô hình và đúng ba so sánh chính: W-M3−Prefix20, W-M3−M3, W-M3−W-M2. Cả ba điều kiện liên quan phải đạt mới đề nghị tiến tiếp. Trình tự đăng ký này ngăn diễn giải follow-up như xác nhận độc lập. Toàn bộ CV TRAIN vẫn mang tính thăm dò vì lựa chọn K=20, bằng chứng khả thi và giả thuyết trọng số đều đã sử dụng quan sát Development.

| RQ | Question / Câu hỏi | Frozen stage | Outcome scope |
| --- | --- | --- | --- |
| RQ1 | Is utility supervision feasible? / Giám sát utility có khả thi? | 2C.0–2C.2 | Restricted oracle screen, not learnability |
| RQ2 | Can original rank20 swaps improve quality? / Thay hạng20 có cải thiện? | 2C.0–2C.2 | 37 TRAIN queries; oracle reference |
| RQ3 | Can pre-CE features learn signed utility? / Đặc trưng trước CE học được utility có dấu? | 2C.3–2C.4 | OOF regression and selection diagnostics |
| RQ4 | Does M3 improve matched-budget nDCG? / M3 cải thiện cùng ngân sách? | 2C.3–2C.4 | M3−Prefix20 primary |
| RQ5 | Do pool features add benefit? / Đặc trưng nhóm có đóng góp? | 2C.3–2C.4; 2C.4B | M3−M2; W-M3−W-M2 primaries |
| RQ6 | Does fixed1/5/5 weighting help? / Trọng số1/5/5 có ích? | 2C.4B after observing2C.4 | Three-test follow-up family |

**Evidence / Bằng chứng:** [improvement/improvement_2C/configs/2c_config.yaml](../../../../improvement/improvement_2C/configs/2c_config.yaml); [improvement/improvement_2C/configs/2c_pilot_config.yaml](../../../../improvement/improvement_2C/configs/2c_pilot_config.yaml); [improvement/improvement_2C/configs/2c_weighted_config.yaml](../../../../improvement/improvement_2C/configs/2c_weighted_config.yaml).


<a id="chapter-3"></a>

## Chương 3 — Dữ liệu và tài nguyên thực nghiệm

SciFact được xây dựng cho xác minh phát biểu khoa học dựa trên abstract nghiên cứu; tác vụ gốc phân biệt bằng chứng hỗ trợ/phản bác và đoạn lý giải. Nghiên cứu này dùng bản thích ứng truy hồi BEIR có sẵn cùng qrels truy hồi dương, không xây dựng bộ phân loại support/refute mới. [Bài báo SciFact](https://aclanthology.org/2020.emnlp-main.609/) và [metadata nhà cung cấp](https://huggingface.co/datasets/allenai/scifact) mô tả bối cảnh công khai; corpus công khai có5.183 abstract, không được đếm lại từ dữ liệu thô trong nhiệm vụ này. Số truy vấn thực nghiệm dưới đây được xác minh cục bộ và không đồng nhất với cách chia của tác vụ công khai.

Development trong repository gồm809 truy vấn original-train, được chia lịch sử80/20 thành647 TRAIN và162 VALIDATION với seed42. Thực nghiệm học chuẩn và có trọng số chỉ đánh giá TRAIN. Nhãn VALIDATION được lưu riêng và chỉ được mô tả bằng metadata, không mở nội dung. Development từng được xem trong2B; vì vậy không được coi VALIDATION là xác nhận hoàn toàn mới. TEST đóng băng không được mở; việc loại trừ dựa trên hồ sơ thành viên đã khóa, không đọc lại ID TEST.

BM25 dùng token regex chữ thường, title cộng text, BM25Okapi và thứ tự điểm giảm dần/ID chuỗi khi hòa. Mặc định thư viện hiện cài là k1=1,5,b=0,75,epsilon=0,25; phiên bản sinh artifact lịch sử chưa được ghi đầy đủ. Dense dùng all-MiniLM-L6-v2, chuẩn hóa vector và tích vô hướng tương đương cosine; revision mô hình chưa được pin trong các artifact này. Mỗi nguồn trả100 ứng viên rồi RRF(k=60) cắt hợp nhất còn100. Cache CE ghi ms-marco-MiniLM-L-6-v2, model/tokenizer revision233902d25c440f23af6f7d6e94d2946bac0bee0a, CPU,batch32. Activation ghi không có thông tin, max_length null/mặc định; revision baseline lịch sử không pin. Việc đổi tên cs1_stage1_ce_scores.csv được lưu hồ sơ, không phải tạo cache mới.

RELEVANT là qrel dương; NON_RELEVANT cần nhãn không dương tường minh; UNJUDGED là không có qrel. Nhóm Development đã lưu có875 cặp liên quan,80.025 cặp chưa đánh giá và không có cặp không liên quan tường minh. Gán gain0 cho tài liệu chưa đánh giá là quy ước metric, không xác nhận tài liệu không liên quan. Mean Prefix20 toàn Development là0,7123967538743238; riêng TRAIN là0,7018923994571848 trong phân tích khả thi, khác khoảng2e-16 do số học tổng hợp chuẩn. Không dùng baseline Development để so khớp với mô hình TRAIN và không suy ra điểm VALIDATION từ hai tổng hợp này.

| Population / Phạm vi | Queries | Candidate pairs | Labels | Known positive qrels | Positive pairs in pool |
| --- | --- | --- | --- | --- | --- |
| Development | 809 | 80900 | 64720 | 919 | 875 |
| TRAIN | 647 | 64700 | 51760 | 730 | 694 |
| VALIDATION: metadata only | 162 | 16200 | 12960 | not inspected | not inspected |
| Frozen TEST | not opened | not opened | none produced in2C | not opened | not opened |

| Artifact / Resource | Root-relative location | What is verified | Caveat |
| --- | --- | --- | --- |
| Candidate ranks/scores | SHARED_ROOT/results/phase2/01_candidate_logging/candidate_features.csv | 80,900 registered pairs; hash/alignment; retained RRF source ranks | Full original source lists beyond retained pool not re-created |
| Pool features | SHARED_ROOT/results/phase2/01_candidate_logging/pool_features.csv | Existing pre-CE schema and fingerprint | Exact feature-generator commit absent |
| CE cache | SHARED_ROOT/improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv | Recorded revision; finite/aligned scores; baseline parity | OBSERVED_ONLY; historical checksum is not independent provenance |
| Split membership | SHARED_ROOT/data/scifact/splits/train_query_ids.txt; split_metadata.json | 647 TRAIN,162 VALIDATION; locked metadata | TEST IDs not opened in2C.5 |
| TRAIN targets | results/improvement_2C/2c_1/train/utility_labels.csv | 51,760 unique80/query; signed arithmetic | Incomplete positive-only qrels |
| VALIDATION targets | results/improvement_2C/2c_1/validation/ | Existence/size/registered metadata only | Contents/outcomes not opened in2C.5 |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_0/artifact_verification.json](../../../../results/improvement_2C/2c_0/artifact_verification.json); [results/improvement_2C/2c_1/utility_label_validation.json](../../../../results/improvement_2C/2c_1/utility_label_validation.json); [src/retrieval/bm25.py](../../../../src/retrieval/bm25.py); [src/retrieval/dense.py](../../../../src/retrieval/dense.py); [src/retrieval/rrf.py](../../../../src/retrieval/rrf.py); [src/data/loader.py](../../../../src/data/loader.py).


<a id="chapter-4"></a>

## Chương 4 — Phương pháp và mô hình hóa toán học

Chuỗi đã triển khai gồm tám bước: (1) truy hồi lai có sẵn; (2) tạo nhóm theo RRF gốc; (3) sinh nhãn utility ngoại tuyến; (4) đặc trưng ứng viên/nhóm/tương đối; (5) dự đoán utility bằng mô hình theo fold; (6) chọn một phép thay có dự đoán lớn nhất hoặc từ chối; (7) phát lại thứ tự CE từ cache cho đúng20 ứng viên; (8) tính metric đã có. 2C phát triển hoặc tái sử dụng các bước3–8; không sinh lại artifact truy hồi/CE đắt tiền. Công thức và giả mã dưới đây mô tả đúng triển khai, không phải mở rộng nhiều phép thay hoặc K thích ứng.

Dự đoán liên quan hỏi tài liệu có liên quan hay không. Bắt chước teacher hỏi tài liệu có khớp ưu tiên của teacher, chẳng hạn Top10 của CE toàn phần, hay không. Dự đoán utility ước lượng thay đổi metric phụ thuộc chính sách khi thay C20. Lựa chọn ứng viên biến dự đoán thành hành động có ngân sách. Phân bổ ngân sách quyết định kích thước tập được chọn và được giữ cố định ở đây. Các mục tiêu không hoán đổi cho nhau: ứng viên chèn chưa được đánh giá vẫn có utility đại diện dương do việc loại tài liệu khác làm đổi vị trí các tài liệu liên quan đã biết.

Tái tạo thứ tự từ cache giả định mỗi cặp truy vấn–tài liệu có một điểm pointwise cố định và không chuẩn hóa lại điểm. Hồ sơ xác thực cache lịch sử kiểm tra căn chỉnh/ổn định và parity baseline;2C.5 không chạy lại CE và không chứng minh hành vi trên phần cứng suy luận tương lai. Qrels chỉ hiện diện khi tạo mục tiêu và đánh giá ngoại tuyến, không có trong đầu vào dự đoán hoặc hàm chọn. Giả mã tách rõ hành động chọn với phần đánh giá dùng CE/qrels.

Trong ký hiệu dưới đây, q là truy vấn; P_q là thứ tự RRF gốc; r_m là hạng trong nguồn m; c là điểm CE đã lưu; g là mức liên quan trong qrels, bằng0 khi không có nhãn; T(S) là Top10 sau sắp xếp CE. Mẫu số IDCG dùng toàn bộ qrels đã biết của truy vấn, kể cả tài liệu ngoài nhóm. Ridge dùng tổng bình phương sai số không chia số mẫu, intercept không bị phạt. LightGBM tối ưu gần đúng bằng boosting cây, không bảo đảm nghiệm toàn cục. Ω biểu diễn phạt và ràng buộc cây đã cấu hình. Ngưỡng chọn đúng0 khác với dung sai phân loại dấu nhãn. Tỷ lệ cặp logic không phải hệ số tăng tốc độ trễ.


### Notation and implemented equations / Ký hiệu và phương trình đã triển khai

Let q be a query; P_q=(C_1,…,C_100) the original RRF order; d a candidate; r_m its rank in retriever m; c(q,d) its cached CE score; g(q,d) its qrel grade (0 if absent); T(S) the first10 documents after sorting subset S by (−CE score, original RRF rank, string document ID). The ideal denominator uses **all known qrels for q**, including known positives outside P_q. K=20 and cutoff10 are fixed throughout.

**E01 — RRF fusion.**
$$s_{RRF}(q,d)=\sum_{m\in\{B,D\}:d\in L_m}\frac{1}{60+r_m(q,d)}.$$
A missing source contributes0; the fused union is sorted by score descending and ID ascending, then truncated to100.

**E02 — Actual linear-gain nDCG.**
$$DCG@10(T)=\sum_{j=1}^{\min(10,|T|)}\frac{g(q,T_j)}{\log_2(j+1)},\quad IDCG@10(q)=\sum_{j=1}^{\min(10,|G_q|)}\frac{g^*_{q,j}}{\log_2(j+1)},$$
$$Q_q(S)=nDCG@10(T(S))=\begin{cases}DCG/IDCG&IDCG>0\\0&IDCG=0.\end{cases}$$
Here g* is the descending list of known grades. The implementation does **not** use 2^g−1 or pool-restricted IDCG. In these qrels, recorded relevance is positive-only.

**E03 — Fixed Prefix.** $S^0_K(q)=\{C_1,\ldots,C_K\}$, with K=20.

**E04 — Independent single swap.** $S_d(q)=\{C_1,\ldots,C_{19},d\}$ for d∈{C_21,…,C_100}; removed document is always original C_20.

**E05 — Signed supervision.** $u(q,d;20)=Q_q(S_d)-Q_q(S^0_{20})$. Positive if u>10^−12, negative if u<−10^−12, otherwise numerical zero; the raw signed target is retained.

**E06 — Restricted oracle.** $h(q)=\max(0,\max_{d\in P_q\setminus S^0_{20}}u(q,d;20))$, with oracle quality $Q_q(S^0_{20})+h(q)$. No-swap is permitted. This is an optimistic reference for this policy/qrels only, not an upper bound over every possible selector or complete relevance.

**E07 — Utility prediction.** $\hat u(q,d)=f_\theta(\phi(q,d,P_q))$, using the allowed pre-CE feature vector φ. IDs, qrels, CE and realized utility are excluded from φ.

**E08 — Ridge.** $\min_{\beta,b}\sum_{i\in train}(y_i-b-z_i^\top\beta)^2+\alpha\|\beta\|_2^2$, with α=1, training-fold transformed z, unpenalized intercept b and SVD solver. The scikit-learn Ridge loss is not divided by sample count.

**E09 — Standard tree regression.** $f(x)=b_0+\eta\sum_{t=1}^{T}h_t(x)$; conceptual training loss $\frac12\sum_i(y_i-f(x_i))^2+\Omega(f)$. LightGBM greedily fits regression trees using gradients/Hessians; this notation does not claim a globally solved minimum. Here η=.05,T=80; Ω represents configured tree/leaf regularization and constraints.

**E10 — Weighted regression.** $\frac12\sum_iw_i(y_i-f(x_i))^2+\Omega(f)$, where $w_i=1$ if abs(y_i)≤10^−12, and5 otherwise. No target replacement, weight normalization or sample resampling is performed. Weights enter LightGBM.fit(sample_weight=…), not preprocessing. Native regularization and weighted initial-average behavior remain those of the unchanged library configuration.

**E11 — Deployable selection rule.** $d^*=\arg\max_d(\hat u(q,d),-r_{RRF}(q,d))$ over original ranks21–100; choose $S_{d^*}$ if $\hat u(q,d^*)>0$, otherwise $S^0_{20}$. The decision threshold is strictly0, not the label-sign tolerance. The pair notation means highest prediction, then smallest RRF rank.

**E12 — Logical cost.** $|S(q)|=20$, rerank ratio $|S|/N=.2$, pair reduction $1-|S|/N=.8$, compression factor $N/|S|=5$. These are logical pair counts, not measured latency multipliers.

### Algorithm 1 — Utility Label Generation / Sinh nhãn utility

```text
for each authorized Development query q, keeping output split separate:
    sort original pool by RRF rank; validate100 unique documents and CE alignment
    B := original C1..C20; b := existing_nDCG10(CE_top10(B), all_qrels[q])
    for each d in original C21..C100:
        S := original C1..C19 plus d       # rebuild from original every time
        assert20 unique selected documents
        v := existing_nDCG10(CE_top10(S), all_qrels[q])
        emit query/split/IDs/rank/K/b/v/(v-b)/sign/judgment statuses
    assert original pool unchanged; assert80 labels
validate all mappings/arithmetic/budget/CSV roundtrip; store splits separately
```

### Algorithm 2 — Grouped Utility Model Training / Huấn luyện theo nhóm truy vấn

```text
construct φ from saved pre-CE features, then align signed TRAIN targets
shuffle numeric-sorted TRAIN query IDs with random.Random(20261205)
assign each whole query to shuffled_index modulo5
for fixed model M0,M1,M2,M3:
    for fold f in0..4:
        fit median/missing flags only on candidates of queries outside f
        for Ridge, also fit population mean/SD on that training matrix
        fit frozen regressor on all signed training-fold targets (weight1)
        warm predictor on a training-fold query
        for each query in held-out fold f:
            transform with saved fold statistics; predict80 utilities once
            apply Algorithm3 with no true target or CE
        persist fold model/preprocessor and OOF predictions
assert exactly one prediction/candidate/model; never refit on all TRAIN
```

### Algorithm 3 — Single-swap Learned Selection / Lựa chọn một phép thay

```text
input:80 candidate IDs, their original ranks21..100,80 predicted utilities
assert IDs/ranks unique and predictions finite
index := sort by prediction descending, original RRF rank ascending; take first
if prediction[index] >0: output selected candidate ID
else: output ABSTAIN
evaluator alone forms original C1..C19 + selected, or original C1..C20
assert20 unique documents; only then replay cached CE ranking and metrics
```

### Algorithm 4 — Weighted Utility Learning / Học utility có trọng số

```text
for W-M2 mapped to original M2, and W-M3 mapped to original M3 only:
    reuse exact TRAIN membership, target order, feature schema and5 folds
    fit original unweighted preprocessing on training-fold X
    assert its saved state equals corresponding original fold state
    w :=1 when abs(training_target)<=1e-12, otherwise5
    fit unchanged LightGBM(X_transformed, signed_target, sample_weight=w)
    predict held-out candidates once and apply unchanged Algorithm3
evaluate saved weighted OOF decisions against reused original references
apply exactly the three registered primary comparisons; no weight/threshold search
```


**Evidence / Bằng chứng:** [improvement/improvement_2C/scripts/common.py](../../../../improvement/improvement_2C/scripts/common.py); [improvement/improvement_2C/scripts/pilot_core.py](../../../../improvement/improvement_2C/scripts/pilot_core.py); [improvement/improvement_2C/scripts/train_pilot.py](../../../../improvement/improvement_2C/scripts/train_pilot.py); [improvement/improvement_2C/scripts/weighted_pilot.py](../../../../improvement/improvement_2C/scripts/weighted_pilot.py); [src/evaluation/retrieval_metrics.py](../../../../src/evaluation/retrieval_metrics.py).


<a id="chapter-5"></a>

## Chương 5 — Sinh nhãn utility và dữ liệu giám sát

Mục tiêu hẹp được chọn để tạo giám sát ngoại tuyến xác định với cache CE sẵn có và ngân sách cố định. Chỉ bỏ C20 gốc giúp bảo vệ19 tài liệu đầu và giới hạn thí nghiệm vào chính sách thay thế có thể kiểm toán rõ ràng. Đây là ràng buộc nghiên cứu, không phải bằng chứng C20 luôn là tài liệu tốt nhất để bỏ. Mỗi ứng viên hạng21–100 được thử độc lập, tạo80 mục tiêu/truy vấn. Nếu mỗi phép thay tiếp tục từ phép trước thì mục tiêu đã đổi và vi phạm giao thức; mã luôn dựng lại tập từ prefix gốc và kiểm tra nhóm nguồn không bị sửa.

Prefix20 được chấm trước; đầu ra từng truy vấn được đối chiếu baseline đã lưu trước khi sinh nhãn. Thứ tự CE tái tạo là điểm giảm dần, hạng RRF gốc tăng dần rồi ID tài liệu dạng chuỗi tăng dần; chỉ lấy Top10 và dùng nDCG gain tuyến tính không sửa đổi. Thiếu điểm CE, giá trị không hữu hạn, ID trùng hoặc ánh xạ/hạng sai đều là lỗi. Utility bằng nDCG sau thay trừ baseline. Dấu dùng dung sai ±1e-12; giá trị số có dấu gốc vẫn được giữ dù được phân loại bằng không về số học. Định dạng CSV được hỗ trợ sẵn, kèm nhãn theo split, audit giám sát, manifest và JSON xác thực.

Ví dụ minh họa **TRAIN có thật**: truy vấn18, ứng viên3899896 hạng RRF gốc38, bỏ tài liệu6078882 ở C20. Baseline0 thành0,2890648263178879 nên utility bằng+0,2890648263178879. Cả tài liệu chèn và bỏ đều UNJUDGED. Đây là thay đổi metric theo qrels đã biết, không phải gán nhãn liên quan mới cho3899896. Chương14 cung cấp dòng CSV truy vết chính xác.

Nhãn dương chỉ cải thiện nDCG quan sát; âm chỉ gây hại; bằng không chỉ không đổi theo dung sai, không đồng nghĩa thứ tự tài liệu không đổi, ngữ nghĩa không đổi hoặc tài liệu thật sự không liên quan. Các phép thay dương riêng lẻ không nhất thiết cộng tính khi ghép lại, vì tương tác tập chọn làm đổi vị trí CE Top10 và bối cảnh tài liệu bị bỏ. Không triển khai mục tiêu hay mô hình nhiều phép thay.

Huấn luyện cần đặc trưng và nhãn có dấu của TRAIN. Đánh giá ngoại tuyến còn có qrels, CE và oracle. Khi suy luận, mô hình chỉ nhận đặc trưng số trước CE; chính sách nhận dự đoán cùng ID căn chỉnh/hạng gốc. Bảng liệt kê trường giám sát/truy vết phải tách khỏi predictor. Tổng Development64.720 nhãn gồm51.760 TRAIN và12.960 VALIDATION riêng biệt; tài liệu không trình bày thống kê utility riêng của VALIDATION.

| Field / Trường | Role / Vai trò |
| --- | --- |
| query_id | Supervision/trace only; not a predictor |
| split | Supervision/trace only; not a predictor |
| candidate_id | Supervision/trace only; not a predictor |
| removed_candidate_id | Supervision/trace only; not a predictor |
| original_rrf_rank | Supervision/trace only; not a predictor |
| budget_k | Supervision/trace only; not a predictor |
| baseline_ndcg_at_10 | Supervision/trace only; not a predictor |
| swapped_ndcg_at_10 | Supervision/trace only; not a predictor |
| utility | Supervision/trace only; not a predictor |
| utility_sign | Supervision/trace only; not a predictor |
| candidate_judgment_status | Supervision/trace only; not a predictor |
| removed_candidate_judgment_status | Supervision/trace only; not a predictor |

| Group | n | Positive | Negative | Zero | Mean utility | Median | SD | P01 | P99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UNJUDGED | 51696 | 937 | 576 | 50183 | -0.001248973 | 0.000000 | 0.045366 | -0.017868 | 0.017868 |
| RELEVANT | 64 | 28 | 0 | 36 | 0.179743093 | 0.000000 | 0.247113 | 0.000000 | 0.767486 |

| Group | n | Positive | Negative | Zero | Mean utility | Median | SD | P01 | P99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UNJUDGED | 51280 | 965 | 257 | 50058 | 0.001808239 | 0.000000 | 0.027960 | 0.000000 | 0.022874 |
| RELEVANT | 480 | 0 | 319 | 161 | -0.303728930 | -0.347372 | 0.241146 | -0.630930 | 0.000000 |

**Evidence / Bằng chứng:** [improvement/improvement_2C/scripts/build_utility_labels.py](../../../../improvement/improvement_2C/scripts/build_utility_labels.py); [improvement/improvement_2C/scripts/common.py](../../../../improvement/improvement_2C/scripts/common.py); [results/improvement_2C/2c_1/utility_label_validation.json](../../../../results/improvement_2C/2c_1/utility_label_validation.json); [results/improvement_2C/2c_2/utility_distribution.csv](../../../../results/improvement_2C/2c_2/utility_distribution.csv).


<a id="chapter-6"></a>

## Chương 6 — Phân tích khả thi và khoảng cải thiện oracle

TRAIN có965 nhãn dương,576 âm và50.219 bằng không về số học, tương ứng1,864374%,1,112828% và97,022798%. Utility có dấu trung bình là−0,0010251809519160186; vì vậy thay đồng đều ngẫu nhiên có mức tăng kỳ vọng âm. Trung vị bằng0 và phân vị95% cũng bằng0. Bảng theo dải hạng cho thấy cơ hội nằm rải trong đuôi được phép, không phải kết quả tối ưu ngưỡng sau quan sát. Bảng oracle từng truy vấn đã lưu ghi37 truy vấn có ứng viên hữu ích,63 có ứng viên gây hại,1 có cả hai,548 có toàn mục tiêu0 và610 không có cải thiện quan sát được.

Mean Prefix20 TRAIN0,7018923994571848 tăng thành oracle giới hạn0,721180855610712. Mean gain oracle0,01928845615352714 có CI95% cặp đôi[0,012195211986694092;0,02699398341426738]. Cận dưới>0,005 và hỗ trợ37≥33 cùng thỏa quy tắc khả thi đã đóng băng, dẫn đến GO_FOR_BOUNDED_TRAINING_PILOT. Đây là quy ước sàng lọc mới được đề xuất, không phải ngưỡng chấp nhận từ nghiên cứu trước hoặc bằng chứng về công suất kiểm định.

Sự tồn tại ứng viên hữu ích chỉ có nghĩa một số hành động cải thiện metric đã ghi. Headroom oracle đo chất lượng tham chiếu được biết kết quả trong phạm vi một phép thay. Giám sát hiện có là nhãn đại diện theo qrels chưa đầy đủ. Khả năng học còn đòi hỏi đặc trưng trước CE dự đoán được hành động tốt trên truy vấn chưa gặp. Hiệu quả triển khai còn đòi hỏi chính sách cố định khai thác được dự đoán và đạt tiêu chí chấp nhận. Giai đoạn này mới xác lập ba yếu tố đầu; GO không chứng minh hai yếu tố sau hoặc cho phép triển khai.

Độ phủ đánh giá thấp. Chỉ64/51.760 ứng viên chèn có qrel dương đã biết;51.696 là UNJUDGED. Có937/965 nhãn dương chèn ứng viên UNJUDGED. Tất cả1.541 phép thay khác0 đổi ít nhất một vị trí tài liệu dương đã biết; một phép thay utility0 cũng đổi vị trí như vậy nhưng không đổi metric. Độ phủ slot Top10 baseline lặp là47.680/517.600≈9,21%, sau thay47.528/517.600≈9,18%. Độ phủ thay đổi thành viên604/37.768 và vị trí1.630/95.728 tính trên các trường hợp thay lặp, không phải tài liệu corpus duy nhất. TRAIN không có truy vấn thiếu mọi qrel dương, nhưng29 truy vấn không có dương đã biết trong nhóm. Các dữ kiện này giới hạn ý nghĩa giám sát.

Chẩn đoán đặc trưng sơ bộ chỉ là mô tả đã định trước. Hạng RRF trung bình theo nhãn dương/âm/0 là60,801/56,335/60,542. Mô tả cấp nhóm so37 truy vấn có cơ hội với610 truy vấn khác. Các liên hệ mô tả không xác lập mô hình, ngưỡng, tìm kiếm tương quan hay giả định các ứng viên độc lập.

| Group | n | Positive | Negative | Zero | Mean utility | Median | SD | P01 | P99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TRAIN | 51760 | 965 | 576 | 50219 | -0.001025181 | 0.000000 | 0.046599 | -0.017868 | 0.022874 |

| Statistic | Saved TRAIN value |
| --- | --- |
| mean | -0.0010251809519160186 |
| median | 0.0 |
| std_population | 0.046599224455113886 |
| minimum | -0.6309297535714575 |
| q01 | -0.01786845654760455 |
| q05 | 0.0 |
| q25 | 0.0 |
| q75 | 0.0 |
| q95 | 0.0 |
| q99 | 0.022873853774688868 |
| maximum | 1.0 |

| Group | n | Positive | Negative | Zero | Mean utility | Median | SD | P01 | P99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21-40 | 12940 | 238 | 186 | 12516 | -0.001068298 | 0.000000 | 0.049504 | -0.030646 | 0.022874 |
| 41-60 | 12940 | 236 | 144 | 12560 | -0.001000171 | 0.000000 | 0.046067 | -0.014435 | 0.022874 |
| 61-80 | 12940 | 247 | 130 | 12563 | -0.000889595 | 0.000000 | 0.045487 | -0.006548 | 0.022874 |
| 81-100 | 12940 | 244 | 116 | 12580 | -0.001142660 | 0.000000 | 0.045211 | 0.000000 | 0.017868 |

| Group | Swap instances | Baseline judged / slots | Swapped judged / slots | Changed membership judged / total | Changed position judged / total |
| --- | --- | --- | --- | --- | --- |
| all | 51760 | 47680/517600 | 47528/517600 | 604/37768 | 1630/95728 |
| positive | 965 | 973/9650 | 1198/9650 | 225/1930 | 1045/6979 |
| negative | 576 | 602/5760 | 225/5760 | 377/1152 | 583/4517 |
| zero | 50219 | 46105/502190 | 46105/502190 | 2/34686 | 2/84232 |

| Level | Feature | Group | n available | Missing | Mean | Median |
| --- | --- | --- | --- | --- | --- | --- |
| candidate | rrf_rank | positive | 965 | 0 | 60.801036 | 61.000000 |
| candidate | rrf_rank | negative | 576 | 0 | 56.335069 | 54.000000 |
| candidate | rrf_rank | zero | 50219 | 0 | 60.541986 | 61.000000 |
| candidate | bm25_rank | positive | 511 | 454 | 38.021526 | 37.000000 |
| candidate | bm25_rank | negative | 346 | 230 | 33.722543 | 32.000000 |
| candidate | bm25_rank | zero | 28443 | 21776 | 39.329642 | 38.000000 |
| candidate | dense_rank | positive | 580 | 385 | 38.441379 | 36.000000 |
| candidate | dense_rank | negative | 307 | 269 | 36.706840 | 33.000000 |
| candidate | dense_rank | zero | 28474 | 21745 | 39.129838 | 38.000000 |
| candidate | rrf_score | positive | 965 | 0 | 0.012022 | 0.011236 |
| candidate | rrf_score | negative | 576 | 0 | 0.012483 | 0.011905 |
| candidate | rrf_score | zero | 50219 | 0 | 0.011899 | 0.011111 |
| candidate | local_rrf_margin | positive | 954 | 11 | 0.000121 | 0.000095 |
| candidate | local_rrf_margin | negative | 571 | 5 | 0.000128 | 0.000099 |
| candidate | local_rrf_margin | zero | 49588 | 631 | 0.000126 | 0.000093 |
| candidate | rank_displacement | positive | 126 | 839 | 26.126984 | 21.500000 |
| candidate | rank_displacement | negative | 77 | 499 | 29.987013 | 24.000000 |
| candidate | rank_displacement | zero | 6698 | 43521 | 29.224395 | 25.000000 |
| pool | top20_overlap | positive_oracle_opportunity | 37 | 0 | 0.254054 | 0.200000 |
| pool | top20_overlap | no_oracle_opportunity | 610 | 0 | 0.301475 | 0.300000 |
| pool | score_entropy | positive_oracle_opportunity | 37 | 0 | 4.535418 | 4.532818 |
| pool | score_entropy | no_oracle_opportunity | 610 | 0 | 4.530925 | 4.530992 |
| pool | sparse_dense_disagreement | positive_oracle_opportunity | 37 | 0 | 0.280520 | 0.281104 |
| pool | sparse_dense_disagreement | no_oracle_opportunity | 610 | 0 | 0.260744 | 0.258457 |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_2/feasibility_decision.json](../../../../results/improvement_2C/2c_2/feasibility_decision.json); [results/improvement_2C/2c_2/oracle_headroom.csv](../../../../results/improvement_2C/2c_2/oracle_headroom.csv); [results/improvement_2C/2c_2/supervision_analysis.csv](../../../../results/improvement_2C/2c_2/supervision_analysis.csv); [results/improvement_2C/2c_2/feature_diagnostics.csv](../../../../results/improvement_2C/2c_2/feature_diagnostics.csv).


<a id="chapter-7"></a>

## Chương 7 — Thiết kế đặc trưng và ngăn rò rỉ

Schema thô đầy đủ có23 đặc trưng:8 cấp ứng viên,8 cấp nhóm và7 tương đối trong nhóm. M0 chỉ dùng hạng RRF gốc; M2/W-M2 dùng8 trường ứng viên; M1/M3/W-M3 dùng đủ23. Từ điển rút gọn dưới đây ghi công thức và số thiếu thực tế; Phụ lụcA lặp đầy đủ từng đặc trưng với nguồn/kiểu/chuẩn hóa/xử lý thiếu/động cơ/tính sẵn có trước CE/mô hình sử dụng/vị trí mã. Tệp feature_dictionary.md cung cấp cả hai ngôn ngữ và được giữ độc lập với đầu ra thực nghiệm.

Điểm/hạng nguồn và độ lệch tuyệt đối lấy từ candidate_features.csv đã lưu; các đại lượng nhóm lấy từ pool_features.csv. Độ lệch có dấu cùng z-score/phân vị theo truy vấn là biến đổi xác định trong pilot_core.query_features. Moment điểm tương đối chỉ dùng giá trị sẵn có trong100 ứng viên gốc, không dùng truy vấn khác hoặc CE. Phân vị xử lý hòa bằng midrank; phương sai0 của điểm sẵn có cho z=0; điểm nguồn thiếu vẫn thiếu. Riêng tương quan hạng nhóm được sinh từ cặp hạng có ở cả hai danh sách truy hồi gốc khi xét hợp của chúng; không nhầm phạm vi này với z-score của nhóm100 ở bước sau.

Thiếu thành viên nguồn khá lớn: hạng/điểm BM25 thiếu22.460/51.760; Dense thiếu22.399/51.760; mỗi độ lệch thiếu44.859/51.760. Local margin tại hạng100 thiếu ở647 ứng viên. Chuỗi rỗng thành NaN đến lúc điền trung vị từ fold huấn luyện; cột huấn luyện thiếu toàn bộ dùng0. Mỗi cột thô có thêm một cờ thiếu, trừ M0, tạo kích thước biến đổi1/46/16/46 cho M0/M1/M2/M3. Mô hình cây không chuẩn hóa; Ridge chuẩn hóa theo trung bình/độ lệch chuẩn tổng thể của ma trận đã điền, gồm cả cờ thiếu. Triển khai dùng FoldPreprocessor tự viết, không thực sự gọi đối tượng sklearn StandardScaler, dù phép biến đổi cấu hình tương đương.

Giá trị cấp nhóm giống nhau cho80 hành động của một truy vấn. Với mô hình tuyến tính cộng, đóng góp trực tiếp của nó dịch chuyển đều mọi dự đoán, có thể đổi quyết định thay hay từ chối nhưng triệt tiêu khi argmax trong truy vấn. Đặc trưng tương đối tạo chuẩn hóa ứng viên phụ thuộc truy vấn; cây có thể biểu diễn tương tác ứng viên–nhóm. Đây là năng lực biểu diễn có thể có, không chứng minh tương tác hữu ích đã được học. Đóng góp nhóm được kiểm tra qua M3−M2 và W-M3−W-M2.

Ngăn rò rỉ bằng cách cấm điểm/hạng CE, qrels, trạng thái đánh giá, utility thật, oracle, chất lượng baseline và ID truy vấn/tài liệu trong predictor. ID chỉ dùng ghép dòng, chia nhóm và trả tài liệu được chọn. Toàn bộ truy vấn ở một fold; điền thiếu/chuẩn hóa chỉ khớp trên ứng viên thuộc fold huấn luyện. Schema là allowlist tường minh, dựng đặc trưng trước khi tải mục tiêu. Không lựa chọn đặc trưng theo nhãn hay chỉnh ngưỡng sau quan sát.

| Feature | Group | Definition | Missing / 51760 | Models |
| --- | --- | --- | --- | --- |
| bm25_rank | candidate | r_B(q,d) | 22460 | M1/M2/M3/W-M2/W-M3 |
| bm25_score | candidate | BM25Okapi score(query, title + text) | 22460 | M1/M2/M3/W-M2/W-M3 |
| dense_rank | candidate | r_D(q,d) | 22399 | M1/M2/M3/W-M2/W-M3 |
| dense_score | candidate | L2-normalized document embedding · L2-normalized query embedding | 22399 | M1/M2/M3/W-M2/W-M3 |
| rrf_rank | candidate | r_RRF(q,d), ranks 21…100 at prediction | 0 | all six |
| rrf_score | candidate | sum over present source m of 1/(60+r_m(q,d)) | 0 | M1/M2/M3/W-M2/W-M3 |
| rank_displacement | candidate | abs(r_B-r_D), only when both present | 44859 | M1/M2/M3/W-M2/W-M3 |
| signed_rank_displacement | candidate | r_B-r_D; positive means Dense ranks better | 44859 | M1/M2/M3/W-M2/W-M3 |
| top1_top2_rrf_margin | pool | s_RRF(C1)-s_RRF(C2) | 0 | M1/M3/W-M3 |
| top20_overlap | pool | size(BM25_Top20 ∩ Dense_Top20)/20 | 0 | M1/M3/W-M3 |
| rank_correlation_union | pool | Pearson(r_B,r_D) on documents present in both original Top100 lists; computed while iterating their union | 0 | M1/M3/W-M3 |
| score_entropy | pool | -sum_i p_i ln(p_i), p_i=s_RRF(Ci)/sum_j s_RRF(Cj), i=1…100 | 0 | M1/M3/W-M3 |
| score_gini | pool | 2 sum_i i*s_(i)/(100*sum_i s_(i)) -101/100; s_(i) ascending RRF scores | 0 | M1/M3/W-M3 |
| redundancy | pool | mean token-set Jaccard for all nonempty-union pairs of original RRF Top20 title+text | 0 | M1/M3/W-M3 |
| concentration | pool | sum_i=1..10 s_RRF(Ci) / sum_i=1..100 s_RRF(Ci) | 0 | M1/M3/W-M3 |
| sparse_dense_disagreement | pool | mean abs(r_B-r_D)/99 over retained pool documents with both source ranks | 0 | M1/M3/W-M3 |
| local_rrf_margin | relative | s_RRF(Ci)-s_RRF(Ci+1); missing at i=100 | 647 | M1/M3/W-M3 |
| bm25_score_pool_z | relative | (score - mean_available_pool_score)/population_SD_available_pool_score; 0 if SD=0 and score available | 22460 | M1/M3/W-M3 |
| bm25_score_pool_percentile | relative | (count(pool score < value) + 0.5*count(pool score = value))/n_available | 22460 | M1/M3/W-M3 |
| dense_score_pool_z | relative | (score - mean_available_pool_score)/population_SD_available_pool_score; 0 if SD=0 and score available | 22399 | M1/M3/W-M3 |
| dense_score_pool_percentile | relative | (count(pool score < value) + 0.5*count(pool score = value))/n_available | 22399 | M1/M3/W-M3 |
| rrf_score_pool_z | relative | (score - mean_available_pool_score)/population_SD_available_pool_score; 0 if SD=0 and score available | 0 | M1/M3/W-M3 |
| rrf_score_pool_percentile | relative | (count(pool score < value) + 0.5*count(pool score = value))/n_available | 0 | M1/M3/W-M3 |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_3/feature_schema_leakage_audit.json](../../../../results/improvement_2C/2c_3/feature_schema_leakage_audit.json); [improvement/improvement_2C/scripts/pilot_core.py](../../../../improvement/improvement_2C/scripts/pilot_core.py); [experiments/run_candidate_logging.py](../../../../experiments/run_candidate_logging.py).


<a id="chapter-8"></a>

## Chương 8 — Huấn luyện, triển khai và artifact mô hình

Cả sáu cấu hình ước lượng cùng utility có dấu và dùng cùng fold truy vấn. M0 là LightGBM chỉ theo hạng, không phải Ridge: bản sửa đổi đã đóng băng giải quyết cách gọi rank-only bằng yêu cầu tham số cây giống M0/M2/M3. M1 là Ridge đủ đặc trưng, làm tham chiếu tuyến tính cố định. M2 là LightGBM chỉ ứng viên; M3 thêm đặc trưng nhóm và tương đối. W-M2/W-M3 chỉ đổi trọng số mục tiêu huấn luyện. Có hai họ thuật toán với sáu cấu hình, không phải sáu thuật toán khác nhau. Mục tiêu là so sánh hữu hạn, phù hợp CPU giữa thông tin hạng, dự đoán tuyến tính, đặc trưng phi tuyến và trọng số; không tuyên bố tham số tối ưu.

ID truy vấn được sắp theo số, xáo bằng Python random.Random(20261205), rồi gán chỉ số sau xáo modulo5. Hai fold ngoài có130 truy vấn/10.400 ứng viên và ba fold có129/10.320; phần huấn luyện có517 truy vấn/41.360 ứng viên hoặc518/41.440. Mỗi truy vấn luôn có80 ứng viên. Seed42 chia Development80/20 khác với seed CV này. Mỗi ứng viên/cấu hình có đúng một dự đoán OOF; bốn cấu hình chuẩn khớp20 mô hình fold, cặp có trọng số khớp10 mô hình nữa. Không early stopping, tìm trọng số, lấy mẫu lại, bỏ nhãn0 hoặc khớp cuối trên toàn TRAIN.

LightGBM dùng GBDT CPU xác định và hồi quy L2,80 cây,15 lá,độ sâu4,tốc độ học0,05,tối thiểu80 mẫu/lá,phạt lá L2=1,max_bin63 và2 luồng. Các giá trị tường minh được ghi dưới đây. Phụ lụcB liệt kê mọi tham số trong footer booster M3 có thật, kể cả mặc định không hoạt động: các trường GPU/DART/quantile không có nghĩa đã chạy những chế độ đó. Seed con như bagging3708,feature_fraction5356,data_random6016 do thư viện suy ra từ root đã ghi. Cả25 booster đều có80 cây. Ridge dùng đầy đủ giá trị constructor trong bảng; SVD giải hệ tuyến tính có regularization, không có trọng số mẫu.

Tiền xử lý tự viết được khớp trong từng fold huấn luyện. Các mô hình weighted giữ chính xác trạng thái tiền xử lý cũ, chỉ truyền1/5/5 vào LightGBM.fit(sample_weight=...). Nhãn0 chiếm ưu thế về tần suất và mục tiêu bình phương sai số không trọng số. Đổi trọng số thay đóng góp residual/curvature và cân bằng phạt của thư viện, không đổi nhãn hay chính sách ngưỡng0. Tham chiếu dự đoán luôn0 có MAE0,005541055948589235; với điều kiện dự đoán>0, nó từ chối mọi phép thay và tái hiện Prefix20. Vì vậy MAE thấp không đồng nghĩa chọn tốt.

Tệp mô hình đã được xác nhận tồn tại: M0/M2/M3 cùng W-M2/W-M3 mỗi cấu hình có5 booster văn bản và5 JSON tiền xử lý; M1 có5 JSON chứa hệ số, intercept và tiền xử lý. Tổng55 tệp biểu diễn25 mô hình cây và5 mô hình Ridge theo fold. Đây là artifact nghiên cứu, không phải checkpoint triển khai được chấp nhận. model_file_inventory.csv ghi đường dẫn, kích thước, hash và số cây. Thời gian khớp là tổng khoảng fit cộng tiền xử lý đã lưu theo fold, không gồm giai đoạn khác và không phải benchmark phần cứng được kiểm soát.

Môi trường đã ghi: CPython3.11.15,NumPy2.4.6,SciPy1.17.1,scikit-learn1.9.1,LightGBM4.6.0,matplotlib3.11.2. Interpreter report dùng chung được tái sử dụng chỉ đọc; launcher project từng bị hỏng. LightGBM được cài riêng vào .pilot-deps theo phê duyệt trước;2C.4B và2C.5 không cài thêm. Giới hạn OpenMP/BLAS và huấn luyện LightGBM dùng2 luồng CPU. Theo dõi bộ nhớ lấy mẫu dùng psutil đã có.

| Model | Learner | Raw features | Transformed | Fold fits | Weights zero / + / − | Σ fit+preprocess s | Model files | Bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | GBDT | 1 | 1 | 5 × grouped | 1 | 2.257 | 10 | 495576 |
| M1 | Ridge | 23 | 46 | 5 × grouped | 1 | 3.384 | 5 | 24902 |
| M2 | GBDT | 8 | 16 | 5 × grouped | 1 | 2.171 | 10 | 549440 |
| M3 | GBDT | 23 | 46 | 5 × grouped | 1 | 4.516 | 10 | 565940 |
| W-M2 | GBDT | 8 | 16 | 5 × grouped | 1 / 5 / 5 | 6.867 | 10 | 544395 |
| W-M3 | GBDT | 23 | 46 | 5 × grouped | 1 / 5 / 5 | 4.208 | 10 | 574683 |

| LightGBM explicit parameter | Frozen value |
| --- | --- |
| objective | "regression" |
| n_estimators | 80 |
| num_leaves | 15 |
| max_depth | 4 |
| learning_rate | 0.05 |
| min_child_samples | 80 |
| reg_lambda | 1.0 |
| max_bin | 63 |
| subsample | 1.0 |
| colsample_bytree | 1.0 |
| n_jobs | 2 |
| random_state | 20261205 |
| deterministic | true |
| force_col_wise | true |
| verbosity | -1 |
| device_type | "cpu" |

| Ridge parameter | Actual value |
| --- | --- |
| alpha | 1.0 |
| fit_intercept | True |
| copy_X | True |
| max_iter | None |
| tol | 1e-4 (inactive stopping tolerance for SVD) |
| solver | svd |
| positive | False |
| random_state | None; deterministic SVD |

**Evidence / Bằng chứng:** [improvement/improvement_2C/scripts/train_pilot.py](../../../../improvement/improvement_2C/scripts/train_pilot.py); [improvement/improvement_2C/scripts/weighted_pilot.py](../../../../improvement/improvement_2C/scripts/weighted_pilot.py); [results/improvement_2C/2c_3/training_runtime.csv](../../../../results/improvement_2C/2c_3/training_runtime.csv); [results/improvement_2C/2c_4b/training_folds.csv](../../../../results/improvement_2C/2c_4b/training_folds.csv); [results/improvement_2C/2c_3/environment.json](../../../../results/improvement_2C/2c_3/environment.json); [results/improvement_2C/2c_5/model_file_inventory.csv](../../../../results/improvement_2C/2c_5/model_file_inventory.csv).


<a id="chapter-9"></a>

## Chương 9 — Giao thức đánh giá và định nghĩa mẫu số

Chất lượng chuẩn và weighted được đánh giá từ quyết định OOF TRAIN đã lưu, không phải dự đoán trong mẫu. Cả80 hành động của truy vấn ngoài fold được dự đoán bởi mô hình không thấy truy vấn đó khi huấn luyện. Chính sách đã đóng băng chọn mà không dùng CE/qrels/mục tiêu; chỉ sau khi ghi ID hoặc từ chối, phần đánh giá mới dựng lại tập20 từ điểm CE thô trong cache. Mã chuẩn kiểm tra lại đủ51.760 tổ hợp utility so với nhãn; mã weighted kiểm tra mục tiêu của ứng viên đã chọn và parity baseline.2C.5 chỉ kiểm toán đầu ra, không suy luận hoặc chạy thực nghiệm metric mới.

Tham chiếu gồm Prefix20, RandomSingleSwap đồng đều chính xác, M0 theo hạng, Ridge M1, M2 chỉ ứng viên, M3 pool-aware, hai mô hình weighted, OracleSingleSwap giới hạn và FullRerank100. Full dùng100 cặp nên không cùng ngân sách; oracle được biết kết quả nên không triển khai được. RandomSingleSwap không phải một lần rút ứng viên phụ thuộc seed: evaluator lấy trung bình cả80 phép thay từng truy vấn để có metric và xác suất chọn hữu ích kỳ vọng chính xác. Số truy vấn tăng/giảm của chính sách kỳ vọng không nhất thiết bằng kỳ vọng số phép thay hữu ích/gây hại thực tế. Các random control mô tả còn giữ nguyên mask truy vấn được mô hình thay rồi lấy kỳ vọng đồng đều ứng viên trên đúng các truy vấn đó.

Khác biệt có ý nghĩa số học: số lượt chọn dương/âm/0 kỳ vọng đồng đều là965/80=12,0625;576/80=7,2;50.219/80=627,7375. Các giá trị37/62/548 trong dòng Random đã lưu là dấu của thay đổi chất lượng kỳ vọng theo truy vấn. Vì vậy trường neutral-swap548 ở bảng weighted lịch sử không phải số phép thay trung tính đã thực hiện; tài liệu giữ nguyên bằng chứng và giải thích, không âm thầm sửa.

Overhead được đo cho từng truy vấn ngoài fold: biến đổi→dự đoán→argmax, sau warm-up bằng truy vấn huấn luyện. Dựng đủ23 đặc trưng được đo riêng rồi cộng vào overhead tổng, kể cả M0/M2, nên cao hơn mức tối thiểu cần cho hai mô hình này. I/O và truy hồi ngoài phép đo selector. CPU/wall và RSS lấy mẫu của pipeline có ranh giới từng giai đoạn. Cùng20 cặp logic không suy ra độ trễ CE, chi phí chọn hoặc độ trễ hệ thống bằng nhau. Không chạy suy luận CE mới.

Trong các công thức, R_q là tập dương đã biết, tức khóa qrels của dữ liệu chỉ có nhãn dương; a_q chỉ có thay hay không; Δ_q là chênh nDCG so Prefix20; τ=1e-12. Precision có mẫu số số lần thay và không xác định khi không thay; harm rate mặc định chia647 truy vấn. Utility trung bình theo truy vấn khác utility điều kiện theo lần thay. MAE/RMSE chia51.760 ứng viên, không phải647 truy vấn. Các trường hợp không đổi chất lượng gồm từ chối và thay trung tính.


**E13 — Ranking/selection diagnostics.** For known-positive set R_q (all qrel keys in these positive-only files):
$$Recall@10(q)=|T_q\cap R_q|/|R_q|,\quad MRR@10(q)=1/\min\{j\le10:T_{q,j}\in R_q\},$$
with0 when the required relevant set/hit is absent. Let a_q=1 when the policy swaps, Δ_q its nDCG difference vs Prefix20, τ=10^−12:
$$SwapRate=\frac{\sum_q a_q}{n},\quad Precision_+=\frac{\sum_q a_q\mathbf1(\Delta_q>\tau)}{\sum_q a_q},\quad HarmRate=\frac{\sum_q\mathbf1(\Delta_q<-\tau)}{n}.$$
Precision is undefined with no swaps. Conditional harmful-swap fraction uses denominator Σa_q instead; it must be labeled separately. Improved/harmed/unchanged use Δ>τ, Δ<−τ and abs(Δ)≤τ. Unchanged quality includes both abstention and neutral swaps.
$$\overline u_{query}=\frac1n\sum_q\Delta_q,\quad \overline u_{swap}=\frac{\sum_q\Delta_q}{\sum_q a_q},\quad MAE=\frac1m\sum_{i=1}^m|\hat u_i-u_i|,\quad RMSE=\sqrt{\frac1m\sum_i(\hat u_i-u_i)^2}.$$
Here n=647 queries and m=51,760 eligible candidate targets. MRR uses the first known-positive position. Mean nDCG/Recall/MRR average queries equally; each query also contributes80 targets. Logical rerank ratio and compression definitions are E12.


**Evidence / Bằng chứng:** [improvement/improvement_2C/scripts/evaluate_pilot.py](../../../../improvement/improvement_2C/scripts/evaluate_pilot.py); [improvement/improvement_2C/scripts/weighted_pilot.py](../../../../improvement/improvement_2C/scripts/weighted_pilot.py); [src/evaluation/retrieval_metrics.py](../../../../src/evaluation/retrieval_metrics.py); [results/improvement_2C/2c_4/final_execution_notes.md](../../../../results/improvement_2C/2c_4/final_execution_notes.md); [results/improvement_2C/2c_4b/final_audit_notes.md](../../../../results/improvement_2C/2c_4b/final_audit_notes.md).


<a id="chapter-10"></a>

## Chương 10 — Kết quả học utility chuẩn

Bảng chất lượng đầy đủ gồm mọi cấu hình học chuẩn và tham chiếu chính; các dòng weighted được thêm để tài liệu bền vững có bối cảnh liên giai đoạn và được phân tích riêng ở Chương11. Tất cả dòng cùng647 truy vấn TRAIN. M0 đạt nDCG0,700680; M1 0,705175; M2 0,702610; M3 0,704309 so với Prefix20 0,701892. FullRerank100 đạt0,698007 với số cặp logic gấp5. Quan sát này không chứng minh prefix luôn tốt hơn rerank toàn bộ hoặc có lợi thế độ trễ suy luận thực.

M3 đã chọn trước có mean gain+0,0024161996703841782, CI[−0,0027597548304973715;+0,007950509500031596] và p Holm0,7671232876712328. Ước lượng điểm dương thấp hơn0,005 và khoảng tin cậy bao gồm cả gây hại lẫn cải thiện đủ ý nghĩa. Vì vậy kết quả chưa kết luận, không phải cải thiện dương nhỏ đã xác nhận và cũng không chứng minh không có tác động. M3−M2 cũng chưa kết luận. M1 có ước lượng chất lượng cao nhất trong các chính sách học nhưng không được chọn làm ứng viên chính hoặc được đẩy lên sau kết quả.

M3 thay475 lần, cải thiện13 truy vấn, gây hại12 và thay trung tính450; từ chối172 lần. Do đó622 truy vấn chất lượng không đổi gồm450 phép thay trung tính và172 lần từ chối. Positive precision13/475=2,736842%; tỷ lệ hại trên mọi truy vấn là12/647. M3 bỏ lỡ24/37 truy vấn có cơ hội dương. M2 chỉ ứng viên thay640 lần với16 hữu ích,13 gây hại,611 trung tính. Các số này chứng minh hành động trung tính thường xuyên và lựa chọn hữu ích hiếm, không cho biết đầy đủ mức liên quan của tài liệu UNJUDGED.

RandomSingleSwap đồng đều chính xác có mean nDCG0,700867 và positive precision kỳ vọng1,864374%. Random cùng mask truy vấn với M3 đạt0,700444; so sánh mô tả này không thay thế kiểm định chính đã đăng ký. Oracle cùng ngân sách0,721181 vẫn cao hơn đáng kể các mean học được. Bảng tỷ lệ hai mean gain bên dưới chỉ là mô tả, có thể âm; không phải tỷ lệ truy vấn nhận diện đúng hoặc bảo đảm thu hồi headroom khi triển khai.

Cả bốn mô hình chuẩn có MAE tổng thể kém hơn tham chiếu luôn0,005541. Sai số theo dấu nhãn và độ phân tán dự đoán thể hiện lỗi bị che bởi nhiều nhãn0. RMSE chỉ trình bày khi có tệp ghi; CSV weighted không ghi RMSE và không được sinh lại trong nhiệm vụ này. Tệp từng truy vấn/failure hỗ trợ ví dụ Chương14. Chương15 ghi thời gian/overhead cùng phạm vi đo. Quyết định nghiên cứu chuẩn vẫn là INCONCLUSIVE_EVIDENCE, không khẳng định lợi ích pool-aware.

| Policy | TRAIN nDCG@10 | Recall@10 | MRR@10 | CE pairs | Swaps | Swap % | Positive precision % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FixedPrefix20 | 0.701892 | 0.826533 | 0.667847 | 20 | 0 | 0.00 | N/A |
| RandomSingleSwap | 0.700867 | 0.824284 | 0.667218 | 20 | 647 | 100.00 | 1.86 |
| M0 | 0.700680 | 0.824214 | 0.667018 | 20 | 518 | 80.06 | 1.74 |
| M1 | 0.705175 | 0.831556 | 0.671417 | 20 | 509 | 78.67 | 2.36 |
| M2 | 0.702610 | 0.827692 | 0.668697 | 20 | 640 | 98.92 | 2.50 |
| M3 | 0.704309 | 0.829238 | 0.671635 | 20 | 475 | 73.42 | 2.74 |
| OracleSingleSwap | 0.721181 | 0.863756 | 0.682906 | 20 | 37 | 5.72 | 100.00 |
| FullRerank100 | 0.698007 | 0.819449 | 0.666528 | 100 | N/A | N/A | N/A |
| W-M2 | 0.702057 | 0.827692 | 0.668145 | 20 | 641 | 99.07 | 2.34 |
| W-M3 | 0.704989 | 0.832715 | 0.671122 | 20 | 510 | 78.83 | 2.94 |

| Policy | Swaps | Useful | Harmful | Neutral swaps | Abstain | Unchanged quality | Mean utility/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 518 | 9 | 7 | 502 | 129 | 631 | -0.001212611 |
| M1 | 509 | 12 | 11 | 486 | 138 | 624 | 0.003282643 |
| M2 | 640 | 16 | 13 | 611 | 7 | 618 | 0.000717618 |
| M3 | 475 | 13 | 12 | 450 | 172 | 622 | 0.002416200 |
| OracleSingleSwap | 37 | 37 | 0 | 0 | 610 | 610 | 0.019288456 |
| W-M2 | 641 | 15 | 13 | 613 | 6 | 619 | 0.000164787 |
| W-M3 | 510 | 15 | 12 | 483 | 137 | 620 | 0.003096679 |

| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4 | M3 − FixedPrefix20 | 0.002416200 | [-0.002759755, 0.007950510] | 0.383562 | 0.767123 | 13/12/622 |
| 2C.4 | M3 − M2 | 0.001698582 | [-0.003310346, 0.007050237] | 0.545345 | 0.767123 | 10/12/625 |

| Query-mask-matched random reference | nDCG@10 | Recall@10 | MRR@10 | Swap % | Expected positive precision % |
| --- | --- | --- | --- | --- | --- |
| RandomMatched_M0 | 0.700688 | 0.824168 | 0.667059 | 80.06 | 1.61 |
| RandomMatched_M1 | 0.699764 | 0.822950 | 0.666162 | 78.67 | 1.27 |
| RandomMatched_M2 | 0.700867 | 0.824284 | 0.667218 | 98.92 | 1.88 |
| RandomMatched_M3 | 0.700444 | 0.824844 | 0.666498 | 73.42 | 1.91 |

| Model | Oracle minus model nDCG | Observed gain / oracle mean gain % |
| --- | --- | --- |
| M0 | 0.020501067 | -6.29 |
| M1 | 0.016005813 | 17.02 |
| M2 | 0.018570839 | 3.72 |
| M3 | 0.016872256 | 12.53 |
| W-M2 | 0.019123670 | 0.85 |
| W-M3 | 0.016191777 | 16.05 |

| Model | MAE all | Zero MAE | MAE positive | MAE negative | MAE zero | Prediction mean | Prediction SD | Candidate pred>0 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.006637 | 0.005541 | 0.121990 | 0.294592 | 0.001118 | -0.001027 | 0.000827 | 14.71 |
| M1 | 0.010817 | 0.005541 | 0.128395 | 0.300727 | 0.005233 | -0.001107 | 0.007454 | 41.66 |
| M2 | 0.008667 | 0.005541 | 0.123105 | 0.296502 | 0.003167 | -0.001128 | 0.007695 | 52.58 |
| M3 | 0.012115 | 0.005541 | 0.132835 | 0.297603 | 0.006521 | -0.001232 | 0.027173 | 61.31 |
| W-M2 | 0.018049 | 0.005541 | 0.129198 | 0.301290 | 0.012664 | -0.004178 | 0.027248 | 51.92 |
| W-M3 | 0.018688 | 0.005541 | 0.154351 | 0.298653 | 0.012870 | -0.000840 | 0.038927 | 63.25 |

| Standard model | Saved overall RMSE |
| --- | --- |
| M0 | 0.046646112 |
| M1 | 0.048386082 |
| M2 | 0.047601128 |
| M3 | 0.055482993 |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_4/matched_budget_comparison.csv](../../../../results/improvement_2C/2c_4/matched_budget_comparison.csv); [results/improvement_2C/2c_4/primary_comparisons.csv](../../../../results/improvement_2C/2c_4/primary_comparisons.csv); [results/improvement_2C/2c_4/utility_prediction_diagnostics.csv](../../../../results/improvement_2C/2c_4/utility_prediction_diagnostics.csv); [results/improvement_2C/2c_4/failure_analysis.csv](../../../../results/improvement_2C/2c_4/failure_analysis.csv).


<a id="chapter-11"></a>

## Chương 11 — Học utility có trọng số

Follow-up được thiết kế sau pilot chuẩn với giả thuyết cố định rằng residual khác0 cần đóng góp mạnh hơn vào mục tiêu huấn luyện. E10 biểu diễn chính xác mục tiêu: nhãn dương và âm đều nhận5, nhãn0 về số học nhận1; giữ mọi mục tiêu và mẫu. Không tăng/giảm mẫu, cắt mục tiêu, tìm trọng số khác hoặc tìm ngưỡng. Tổng khối lượng trọng số mô tả là50.219 cho0,4.825 cho dương và2.880 cho âm, tổng57.924; phép tính này không thay tỷ lệ97,02% nhãn0. Chỉ huấn luyện W-M2/W-M3, mỗi cấu hình5 fold, giữ đúng đặc trưng/tiền xử lý/tham số/seed/chính sách của bản gốc. Trạng thái tiền xử lý đã được kiểm tra bằng nhau.

W-M2 đạt nDCG0,702057, thấp hơn ước lượng M2 gốc0,702610. W-M3 đạt0,7049890788837386; gain so Prefix20 là+0,0030966794265537482, CI[−0,0024542177608522686;+0,009065633935845044], p Holm0,6087391260873912. So với M3 gốc, gain chỉ+0,0006804797561695697, CI[−0,0028610667841824085;+0,004505001624770388], p Holm0,7317268273172682. Ablation pool weighted cũng chưa có hỗ trợ. Không điều kiện chấp nhận đã đóng băng nào được thỏa.

W-M3 thay510 lần so475; hữu ích15 so13, gây hại12 so12, trung tính483 so450. Precision tăng từ2,736842% lên2,941176%, nhưng tăng mô tả chưa xác lập nhận diện tốt hơn. Đặc biệt510−475=35 là **chênh lệch tổng ròng**, không phải35 truy vấn mới được thay. Bảng chuyển tiếp đã lưu ghi68 phép thay thêm,33 phép thay ngừng,114 quyết định đổi ứng viên trên truy vấn vẫn thay và432 quyết định giữ nguyên. Trong68 thêm,67 trung tính và1 cải thiện; trong33 ngừng,32 trung tính và1 loại một tác hại cũ. Trong nhóm đổi ứng viên,3 cải thiện và3 xấu đi so M3 gốc. Cách phân rã này đối soát tổng mà không coi mask truy vấn mới là tập chứa mask cũ.

Như vậy cấu hình trọng số đã thử chủ yếu thêm hành động trung tính theo metric và có gain nhỏ chưa chắc chắn; chưa chứng minh lợi ích trọng số hoặc pool-aware đáng tin cậy. Không được gọi mọi phép thêm là vô ích theo liên quan thật vì qrels chưa đầy đủ, hoặc suy rộng một thử nghiệm1/5/5 thành mọi cách weighting. Quyết định weighted cuối là INCONCLUSIVE_EVIDENCE và INSUFFICIENT_EVIDENCE_TO_ADVANCE. Không thử trọng số hay ứng viên khác sau đó.

| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4B | W-M3 − FixedPrefix20 | 0.003096679 | [-0.002454218, 0.009065634] | 0.304370 | 0.608739 | 15/12/620 |
| 2C.4B | W-M3 − M3 | 0.000680480 | [-0.002861067, 0.004505002] | 0.731727 | 0.731727 | 5/3/639 |
| 2C.4B | W-M3 − W-M2 | 0.002931893 | [-0.000991793, 0.007528485] | 0.189881 | 0.569643 | 10/9/628 |

| Model | Transition | Queries | Better / worse / same vs original | Neutral swaps | Mean change in group |
| --- | --- | --- | --- | --- | --- |
| W-M2 | added_swap | 6 | 0/0/6 | 6 | 0.000000000 |
| W-M2 | ceased_swap | 5 | 0/0/5 | 0 | 0.000000000 |
| W-M2 | changed_candidate | 227 | 3/4/220 | 215 | -0.001575690 |
| W-M2 | same_decision | 409 | 0/0/409 | 392 | 0.000000000 |
| W-M3 | added_swap | 68 | 1/0/67 | 67 | 0.000205887 |
| W-M3 | ceased_swap | 33 | 1/0/32 | 0 | 0.001327992 |
| W-M3 | changed_candidate | 114 | 3/3/108 | 108 | 0.003354793 |
| W-M3 | same_decision | 432 | 0/0/432 | 308 | 0.000000000 |

**Evidence / Bằng chứng:** [improvement/improvement_2C/docs/2c_weighted_protocol.md](../../../../improvement/improvement_2C/docs/2c_weighted_protocol.md); [results/improvement_2C/2c_4b/model_comparison.csv](../../../../results/improvement_2C/2c_4b/model_comparison.csv); [results/improvement_2C/2c_4b/statistical_comparisons.csv](../../../../results/improvement_2C/2c_4b/statistical_comparisons.csv); [results/improvement_2C/2c_4b/swap_transition_analysis.csv](../../../../results/improvement_2C/2c_4b/swap_transition_analysis.csv); [results/improvement_2C/2c_4b/final_decision.json](../../../../results/improvement_2C/2c_4b/final_decision.json).


<a id="chapter-12"></a>

## Chương 12 — Phân tích thống kê và quy tắc chấp nhận chính xác

Phân tích khả thi và đánh giá mô hình đều dùng10.000 bootstrap truy vấn cặp đôi với khoảng phân vị95%, nhưng khác bộ sinh số. Khả thi dùng Python random.Random(20261205), thứ tự ID theo số và vector oracle gain đã lưu. Đánh giá chuẩn/weighted dùng NumPy SeedSequence(20261205).spawn(2): con thứ nhất cho chỉ số bootstrap truy vấn dùng chung, con thứ hai cho dấu ngẫu nhiên kiểm định. Trong mỗi đánh giá, cùng bộ chỉ số/dấu được chia sẻ giữa so sánh và metric. CI và p dưới đây được sao từ bằng chứng, không tính lại trong2C.5.

Năm so sánh đăng ký giữ đúng hai family lịch sử kích thước2 và3. Holm kiểm soát p-value của từng family chính, không kiểm soát chung mọi metric phụ hay mọi giai đoạn nghiên cứu. CI là khoảng biên95%, không được biến thành khoảng đồng thời hiệu chỉnh Holm. Ngưỡng thực tiễn0,005 là quy ước đề xuất mới được đóng băng trước thực thi từng giai đoạn2C, không phải ngưỡng đã phê duyệt từ thực nghiệm lịch sử khác.

Phân loại chính xác cho so baseline: dương có ý nghĩa nếu p Holm<0,05 và cận dưới>0,005; dương nhỏ thực tiễn nếu p<0,05,cận dưới>0 và điểm<0,005; dương nhưng chưa chắc mức thực tiễn nếu p<0,05,cận dưới>0,điểm≥0,005,cận dưới≤0,005; âm/suy giảm nếu p<0,05 và cận trên<0; còn lại chưa kết luận. Tiến tiếp chuẩn còn cần M3−M2 dương có ý nghĩa thống kê. Tiến tiếp weighted còn cần W-M3−M3 và W-M3−W-M2 dương có ý nghĩa thống kê. Áp dụng bất đẳng thức chặt bằng giá trị gốc chưa làm tròn. Không cấu hình nào đạt.

Ước lượng điểm dương không tự chứng minh ưu thế thống kê hoặc thực tiễn. CI chứa0 còn cho phép không cải thiện và gây hại; CI đồng thời vượt0,005 còn cho phép lợi ích đủ ý nghĩa, nên chưa phải thành công hoặc bằng chứng loại trừ lợi ích đáng kể. Thiếu bằng chứng khác bằng chứng không có tác động; không đăng ký kiểm định tương đương. CI khả thi hỗ trợ headroom oracle, không hỗ trợ hiệu quả chính sách học. Đóng nghiên cứu không thêm kiểm định mới.

Chia theo truy vấn ngăn rò rỉ cùng truy vấn trực tiếp nhưng không làm các mô hình OOF độc lập: tập huấn luyện chồng lấn, dự đoán điều kiện theo mô hình đã khớp và bootstrap không huấn luyện lại. Chỉ37 truy vấn có cơ hội dương tạo hỗ trợ hữu hạn. Development từng được xem, K được chọn từ lịch sử và trọng số được đề xuất sau pilot làm giới hạn thêm giá trị kết luận thống kê. Vì vậy đây là chẩn đoán thăm dò trong phạm vi, không phải ước lượng khái quát hóa xác nhận.

Trong E14, Δ là chênh lệch trên cùng truy vấn; lấy lại toàn bộ truy vấn thay vì ứng viên. Kiểm định dấu hai phía dùng hiệu chỉnh cộng1 trên10.000 lần, kèm dung sai so sánh1e-15. Diễn giải randomization cần giả định trao đổi dấu/đối xứng thích hợp; không tự loại bỏ phụ thuộc do fold chồng lấn. Holm sắp p rồi lấy cực đại tích lũy để duy trì đơn điệu.


**E14 — Paired inference.** For query-level differences $\Delta_q=Q_q(A)-Q_q(B)$, resample n=647 query indices with replacement and calculate $\bar\Delta_b^*=n^{-1}\sum_{j=1}^n\Delta_{I_{b,j}}$ for b=1,…,10000. CI is the linearly interpolated2.5th and97.5th empirical percentiles. Resample whole queries, never80 correlated candidate rows independently.

The two-sided paired sign-flip test generates independent signs ε_bq∈{−1,+1} and uses
$$p=\frac{1+\#\{b:|n^{-1}\sum_q\epsilon_{bq}\Delta_q|\ge|\bar\Delta|\}}{10001}.$$
The implementation uses a1e-15 comparison tolerance for floating ties. This randomization inference relies on an appropriate sign-exchangeability/symmetry interpretation; it is not a proof that all overlapping-fold dependence is removed.

For sorted raw p-values $p_{(1)}\le\cdots\le p_{(m)}$, Holm-adjusted $\tilde p_{(i)}=\min(1,\max_{j\le i}(m-j+1)p_{(j)})$. Here m=2 in2C.4 and m=3 in2C.4B. The families are separate historical registrations; they were not combined post hoc into a new five-test family.


| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4 | M3 − FixedPrefix20 | 0.002416200 | [-0.002759755, 0.007950510] | 0.383562 | 0.767123 | 13/12/622 |
| 2C.4 | M3 − M2 | 0.001698582 | [-0.003310346, 0.007050237] | 0.545345 | 0.767123 | 10/12/625 |
| 2C.4B | W-M3 − FixedPrefix20 | 0.003096679 | [-0.002454218, 0.009065634] | 0.304370 | 0.608739 | 15/12/620 |
| 2C.4B | W-M3 − M3 | 0.000680480 | [-0.002861067, 0.004505002] | 0.731727 | 0.731727 | 5/3/639 |
| 2C.4B | W-M3 − W-M2 | 0.002931893 | [-0.000991793, 0.007528485] | 0.189881 | 0.569643 | 10/9/628 |

**Evidence / Bằng chứng:** [improvement/improvement_2C/scripts/analyze_feasibility.py](../../../../improvement/improvement_2C/scripts/analyze_feasibility.py); [improvement/improvement_2C/scripts/evaluate_pilot.py](../../../../improvement/improvement_2C/scripts/evaluate_pilot.py); [improvement/improvement_2C/scripts/weighted_pilot.py](../../../../improvement/improvement_2C/scripts/weighted_pilot.py); [results/improvement_2C/2c_5/statistical_comparisons.csv](../../../../results/improvement_2C/2c_5/statistical_comparisons.csv).


<a id="chapter-13"></a>

## Chương 13 — Ablation đặc trưng nhận biết nhóm ứng viên

Ablation hỏi bối cảnh nhóm có giá trị đo được vượt đặc trưng hạng/điểm ứng viên hay không khi cùng K,fold,họ loss và tham số LightGBM. M2 chuẩn có8 đặc trưng ứng viên; M3 thêm8 nhóm và7 tương đối. Cặp weighted lặp lại với cùng trọng số1/5/5. Vì vậy mỗi cặp cô lập việc thêm chung hai nhóm đặc trưng, không cô lập riêng từng nhóm hoặc từng đặc trưng.

M3−M2 bằng+0,001698582087941064, CI[−0,0033103456814310927;+0,007050237295487151], p Holm0,7671232876712328. W-M3−W-M2 bằng+0,0029318928040823603, CI[−0,0009917930960221851;+0,00752848485888959], p Holm0,5696430356964304. Cả hai ước lượng điểm dương nhưng CI đều chứa0. Do đó chưa có bằng chứng đóng góp tăng thêm của pool-aware trong cấu hình đã thử. Không thể suy ra đặc trưng luôn vô ích hoặc mô hình khác không thể khai thác.

M0 kiểm soát riêng thông tin hạng truy hồi, đạt nDCG0,700680; M2 thêm thông tin ứng viên, đạt0,702610. Đây là tham chiếu mô tả, không phải kiểm định ưu thế đăng ký mới. M1 và M3 dùng cùng schema đầy đủ nhưng khác thuật toán; thứ tự chất lượng không thể quy cho pool awareness. Không triển khai nghiên cứu bỏ từng đặc trưng, thăm dò tương tác, nhân quả từ feature importance hay family ý nghĩa thống kê mới. Tài liệu giữ ranh giới này, không gọi toàn thiết kế23 đặc trưng là đóng góp đã thành công về chất lượng.

| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4 | M3 − FixedPrefix20 | 0.002416200 | [-0.002759755, 0.007950510] | 0.383562 | 0.767123 | 13/12/622 |
| 2C.4 | M3 − M2 | 0.001698582 | [-0.003310346, 0.007050237] | 0.545345 | 0.767123 | 10/12/625 |
| 2C.4B | W-M3 − FixedPrefix20 | 0.003096679 | [-0.002454218, 0.009065634] | 0.304370 | 0.608739 | 15/12/620 |
| 2C.4B | W-M3 − M3 | 0.000680480 | [-0.002861067, 0.004505002] | 0.731727 | 0.731727 | 5/3/639 |
| 2C.4B | W-M3 − W-M2 | 0.002931893 | [-0.000991793, 0.007528485] | 0.189881 | 0.569643 | 10/9/628 |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_4/feature_ablation_results.csv](../../../../results/improvement_2C/2c_4/feature_ablation_results.csv); [results/improvement_2C/2c_4/primary_comparisons.csv](../../../../results/improvement_2C/2c_4/primary_comparisons.csv); [results/improvement_2C/2c_4b/statistical_comparisons.csv](../../../../results/improvement_2C/2c_4b/statistical_comparisons.csv); [improvement/improvement_2C/scripts/pilot_core.py](../../../../improvement/improvement_2C/scripts/pilot_core.py).


<a id="chapter-14"></a>

## Chương 14 — Phân tích thất bại và thảo luận nghiên cứu

Dữ kiện đã chứng minh gồm nhãn hữu ích thưa, chỉ37 truy vấn có cơ hội, tỷ lệ thay cao, precision dương thấp và nhiều hành động trung tính. M3 cải thiện13/gây hại12 truy vấn trong khi450 phép thay không tăng metric. M3 weighted cải thiện15/gây hại12 với483 phép thay trung tính. Đây là hành vi đo theo qrels chưa đầy đủ. Oracle chọn bằng kết quả và từ chối610 truy vấn; chính sách học lấy dự đoán dương lớn nhất thay trên nhiều truy vấn hơn, kể cả các môi trường truy vấn mà toàn bộ mục tiêu bằng0, tổng cộng548 môi trường như vậy.

Cần tách giải thích khả dĩ với nguyên nhân đã chứng minh. Bình phương sai số bị chi phối bởi nhãn0; lấy max trong80 dự đoán có thể biến sai số dương nhỏ thành nhiều phép thay; tín hiệu ứng viên/nhóm có thể không mã hóa được phản thực cần thiết; ngưỡng từ chối0 chưa được hiệu chuẩn. Mục tiêu hành động phụ thuộc C20 bị bỏ và thứ tự tập đang chọn, nhưng schema không có vector đầy đủ tường minh của C20 hoặc hành vi CE. Đây là giả thuyết bám mã, không phải kết luận nhân quả. Không thử mục tiêu khác, ngưỡng khác hay bối cảnh giàu hơn để xác lập tác động.

Các ví dụ dưới đây là dòng TRAIN có thật, chọn để minh họa bằng ID số nhỏ nhất trong các nhóm kết quả cố định, không dùng chỉnh mô hình. Truy vấn18 cho thấy M3 chèn tài liệu UNJUDGED có ích, nhấn mạnh utility không phải liên quan của tài liệu chèn. Truy vấn199 dự đoán utility dương sai: C20 gốc là RELEVANT và nDCG giảm0,630929754→0. Truy vấn186 bị M3 bỏ lỡ nhưng W-M3 lấy lại bằng đổi ứng viên; cùng bảng còn có truy vấn178 mất hành động hữu ích cũ. Hai chiều ví dụ ngăn suy từ một trường hợp phục hồi sang cải thiện tổng quát đáng tin cậy. Truy vấn14 minh họa phép thay weighted mới nhưng trung tính. ID chỉ để truy vết; không dựng lại nội dung phát biểu, gán nhãn tay hoặc giải thích nhân quả theo ngữ nghĩa.

Có29 truy vấn không có dương đã biết trong nhóm và độ phủ đánh giá rất thấp. Vì vậy kết quả đại diện trung tính có thể che thay đổi liên quan chưa được đánh giá. Ngược lại, gain oracle có thể phản ánh bỏ distractor theo metric thay vì chèn tài liệu dương xác nhận. Nguồn gốc CE OBSERVED_ONLY và thiếu suy luận thực/đánh giá độc lập là các hạn chế bổ sung. Đóng nghiên cứu giữ đúng bất định và dừng tìm kiếm sau quan sát trên cùng bằng chứng.

| Case | TRAIN query | Candidate / RRF rank | Baseline → swapped | Utility | Source CSV line |
| --- | --- | --- | --- | --- | --- |
| M3 improved | 18 | 3899896 / 38 | 0.000000 → 0.289065 | 0.289064826 | results/improvement_2C/2c_4/failure_analysis.csv:45 |
| M3 harmed | 199 | 6251620 / 28 | 0.630930 → 0.000000 | -0.630929754 | results/improvement_2C/2c_4/failure_analysis.csv:353 |
| M3 missed opportunity | 186 | 5850219 / 23 | 0.000000 → 0.000000 | 0.000000000 | results/improvement_2C/2c_4/failure_analysis.csv:333 |
| W-M3 added neutral swap | 14 | 3986403 / 70 | 0.386853 → 0.386853 | 0.000000000 | results/improvement_2C/2c_4b/failure_analysis.csv:17 |
| W-M3 improved vs M3 | 186 | 16855829 / 22 | 0.000000 → 0.630930 | 0.630929754 | results/improvement_2C/2c_4b/failure_analysis.csv:167 |
| W-M3 harmed vs M3 | 178 | 13831558 / 21 | 0.775739 → 0.775739 | 0.000000000 | results/improvement_2C/2c_4b/failure_analysis.csv:161 |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_4/failure_analysis.csv](../../../../results/improvement_2C/2c_4/failure_analysis.csv); [results/improvement_2C/2c_4b/failure_analysis.csv](../../../../results/improvement_2C/2c_4b/failure_analysis.csv); [results/improvement_2C/2c_1/train/utility_labels.csv](../../../../results/improvement_2C/2c_1/train/utility_labels.csv); [results/improvement_2C/2c_4b/swap_transition_analysis.csv](../../../../results/improvement_2C/2c_4b/swap_transition_analysis.csv).


<a id="chapter-15"></a>

## Chương 15 — Quan hệ chất lượng–chi phí và bằng chứng tính toán

Mọi mô hình học và tham chiếu một phép thay dùng20 cặp CE logic/truy vấn, tỷ lệ rerank20% và giảm80% số cặp so Full100. Chênh lệch chất lượng vì vậy nằm ở ngân sách logic cố định. FullRerank là tham chiếu100 cặp không cùng chi phí; nDCG TRAIN đã lưu0,698007 thấp hơn Prefix200,701892. Prefix20 chi phối theo ước lượng điểm trên phép chiếu số cặp/mean chất lượng, nhưng không thực hiện tối ưu Pareto, kiểm định dominance mới hoặc so sánh độ trễ thực. Oracle vẫn là tham chiếu trên không triển khai được trong phạm vi chính sách.

Hình chuẩn gồm Full100 và CI biên cho chênh chất lượng cặp đôi. Hình weighted là so ở chi phí cố định, không phải quét đường đánh đổi: mọi điểm ở20. Từ điển hình chỉ rõ bảng nguồn, population, trục và đơn vị. Hình đã xác minh được liên kết tại chỗ, không nhân bản tài nguyên lớn vào tài liệu nguồn cần giữ Git. Khoảng forest là CI biên; suy luận Holm thuộc các so sánh đăng ký.

Bảng tài nguyên xác minh CPU pipeline sớm24,25s qua2C.0–2C.2 và RSS lấy mẫu cực đại giữa các giai đoạn170,0625MiB, không cộng RSS. Huấn luyện/đánh giá chuẩn có timer riêng; weighted có một timer dừng trước dựng hình/báo cáo. Bộ nhớ lấy mẫu mỗi10ms, không phải high-water mark hệ điều hành chính xác. Các biên gồm hoặc loại import ban đầu, import bên trong hàm được đo, rendering và I/O được ghi trong chú giải gốc. Không trình bày tổng này như toàn bộ công sức dự án.

P50/P95 selector-only là thời gian tường theo truy vấn. W-M3 weighted có mean/P95 đã ghi cao hơn nhiều trung vị; không có benchmark được kiểm soát để quy nguyên nhân cho weighting, và tải/lập lịch máy có thể ảnh hưởng. Chi phí dựng schema đầy đủ cộng cho mọi mô hình làm cao hơn mức tối thiểu của rank-only/candidate-only. Phát lại cache, độ trễ selector, CPU huấn luyện và suy luận CE thật là các lượng khác nhau. Không có đo CE mới, nên20 cặp logic hoặc replay cache không chứng minh tăng tốc độ trễ CE thực.

| Model | Selector mean ms | P50 ms | P95 ms | With full features mean ms | With features P95 ms | Run |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.889 | 0.733 | 1.920 | 6.161 | 9.183 | 2C.4 |
| M1 | 0.938 | 0.832 | 1.831 | 6.209 | 9.117 | 2C.4 |
| M2 | 0.847 | 0.664 | 2.105 | 6.119 | 9.134 | 2C.4 |
| M3 | 0.792 | 0.682 | 1.850 | 6.063 | 9.203 | 2C.4 |
| W-M2 | 0.864 | 0.354 | 2.077 | 9.711 | 22.870 | 2C.4B |
| W-M3 | 8.081 | 0.522 | 42.728 | 16.928 | 58.617 | 2C.4B |

| Phase | Wall s | CPU s | Peak sampled RSS MiB | Scope |
| --- | --- | --- | --- | --- |
| 2c_0 | 5.145 | 3.703 | 170.06 | computation snapshot |
| 2c_1 | 16.131 | 11.500 | 164.96 | computation snapshot |
| 2c_2 | 11.797 | 9.047 | 162.28 | computation snapshot |
| 2C.3 | 26.294 | 27.828 | 285.88 | recorded phase boundary |
| 2C.4 | 18.597 | 15.625 | 300.06 | recorded phase boundary |
| 2C.4B | 61.901 | 29.188 | 208.17 | before figure/report rendering |

![Standard TRAIN quality and logical cost](../../../../results/improvement_2C/2c_4/quality_cost.png)

![Weighted TRAIN quality at K20](../../../../results/improvement_2C/2c_4b/quality_cost.png)

**Evidence / Bằng chứng:** [results/improvement_2C/2c_2/runtime.json](../../../../results/improvement_2C/2c_2/runtime.json); [results/improvement_2C/2c_4/runtime_memory.json](../../../../results/improvement_2C/2c_4/runtime_memory.json); [results/improvement_2C/2c_4b/runtime_memory.json](../../../../results/improvement_2C/2c_4b/runtime_memory.json); [results/improvement_2C/2c_4/final_execution_notes.md](../../../../results/improvement_2C/2c_4/final_execution_notes.md); [results/improvement_2C/2c_4b/final_audit_notes.md](../../../../results/improvement_2C/2c_4b/final_audit_notes.md).


<a id="chapter-16"></a>

## Chương 16 — Đóng góp và giá trị khoa học cần giữ

Đóng góp phương pháp là mô hình giám sát phụ thuộc chính sách có thể kiểm toán: thay đổi nDCG có dấu khi bỏ C20 gốc và bảo vệ19 tài liệu đã chọn. Oracle giới hạn tách sự tồn tại hành động tốt với thông tin thật sự có cho bộ chọn. Thiết kế đặc trưng ứng viên/nhóm/tương đối biến pool-awareness thành ablation cụ thể, thay vì quy chức năng điều phối hệ thống cho thuật toán chọn.

Đóng góp triển khai gồm pipeline nhãn tái sử dụng được và hồ sơ integrity, allowlist đặc trưng suy luận, tiền xử lý trong fold, hồi quy utility OOF theo nhóm, chính sách một phép thay max-positive xác định, weighting có kiểm soát và hạ tầng thống kê cặp đôi. Các artifact có thật và được giữ dù chưa đạt tiến tiếp nghiên cứu. Xác minh chứng minh bảng mục tiêu và căn chỉnh đã đăng ký, không biến thành sự thật liên quan đầy đủ hoặc chứng nhận giám sát CE độc lập.

Đóng góp thực nghiệm là định lượng giám sát đại diện thưa và headroom oracle, so sánh bộ chọn cùng chi phí logic, đánh giá thông tin nhóm bổ sung, và thử đúng một follow-up trọng số đã định trước mà không tìm trọng số thuận lợi. Kết quả khoa học phân biệt cơ hội oracle sẵn có với **năng lực lựa chọn đáng tin cậy chưa được chứng minh**. Kết quả hỗ trợ đóng các cấu hình đã thử, không phải định lý utility learning bất khả thi. Không tuyên bố vượt SOTA, kết quả khác miền, mô hình triển khai được chấp nhận hoặc tính mới toàn cục.

| Category / Nhóm | Completed contribution / Đóng góp | Evidence boundary / Giới hạn |
| --- | --- | --- |
| Methodological | Signed original-C20 single-swap utility; outcome-aware oracle; pre-CE candidate/pool design | New exploratory formulation within project, no global novelty claim |
| Implementation | Deterministic labeling/audits; six fixed configs; query-grouped OOF; strict policy; weighted objective | Saved reproducible research code/fold models, not accepted deployment |
| Empirical | Sparse supervision quantified; oracle headroom; matched-budget model and pool ablations; fixed1/5/5 follow-up | SciFact TRAIN only, positive-only qrels, one budget/CE model |
| Scientific | Utility existence ≠ demonstrated selection; oracle ≠ learnability; weighting and pool benefit unsupported | Inconclusive finite evidence, not universal impossibility |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_2/feasibility_decision.json](../../../../results/improvement_2C/2c_2/feasibility_decision.json); [results/improvement_2C/2c_4/pilot_decision.json](../../../../results/improvement_2C/2c_4/pilot_decision.json); [results/improvement_2C/2c_4b/final_decision.json](../../../../results/improvement_2C/2c_4b/final_decision.json); [results/improvement_2C/2c_5/integrity_verification.json](../../../../results/improvement_2C/2c_5/integrity_verification.json).


<a id="chapter-17"></a>

## Chương 17 — Quan hệ với Improvement 3 và bàn giao dự kiến

Improvement2C tạo ra các mô hình fold thực nghiệm và giao diện chính sách chọn, nhưng không cấu hình nào đạt tiêu chí tiến tiếp đã đăng ký. Có booster lưu trên đĩa hoặc hàm choose_candidate gọi được không đồng nghĩa mô hình triển khai đã được chấp nhận và đánh giá độc lập. Không có checkpoint cuối trên toàn TRAIN hoặc kết quả VALIDATION/TEST của chính sách học để bàn giao triển khai.

Bảng ghi kế hoạch chiến lược bàn giao do chủ nghiên cứu nêu, chỉ phục vụ tài liệu. Không truy cập/sửa worktree, mã, chiến lược hoặc trạng thái kiểm thử hiện tại của Improvement3. “Có thể tiếp tục” nghĩa không phụ thuộc bộ chọn học2C được chấp nhận, không xác nhận worktree kia đã triển khai hoặc kiểm thử xong. S2/S4 vẫn chưa khả dụng; AG5.2 Learned Selector Integration tiếp tục hoãn và NOT_AUTHORIZED trong quyết định đóng.

Giữ giao diện bộ chọn tương lai phù hợp với đóng phạm vi nghiên cứu. Tích hợp mô hình fold thực nghiệm là hành động riêng có mức bằng chứng khác; triển khai mô hình được chấp nhận còn đòi hỏi chính sách/mô hình cuối đóng băng, đánh giá độc lập được cho phép và xác thực hệ thống thích hợp. Chưa hoàn thành bước tích hợp hoặc triển khai nào ở đây. Nghiên cứu static và incremental-prefix có thể tiếp tục mà không hàm ý giả thuyết chọn học của PoolAdapt đã được xác lập.

| Strategy | Intended system handoff / Bàn giao dự kiến | 2C dependency |
| --- | --- | --- |
| S0 — Static Fixed Prefix | Can proceed / Có thể tiếp tục | No learned selector required |
| S1 — Static Full Rerank | Can proceed / Có thể tiếp tục | No learned selector required |
| S2 — Static Learned Selector | Unavailable / Chưa khả dụng | No accepted selector |
| S3 — Agentic Incremental Prefix | Can proceed / Có thể tiếp tục | Does not require this unaccepted model |
| S4 — Agentic Learned Selector | Unavailable / Chưa khả dụng | No accepted selector |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_4/pilot_decision.json](../../../../results/improvement_2C/2c_4/pilot_decision.json); [results/improvement_2C/2c_4b/final_decision.json](../../../../results/improvement_2C/2c_4b/final_decision.json); [improvement/improvement_2C/scripts/pilot_core.py](../../../../improvement/improvement_2C/scripts/pilot_core.py).


<a id="chapter-18"></a>

## Chương 18 — Hạn chế và đe dọa giá trị kết luận

Giá trị nội tại được củng cố bởi ID/hạng tường minh, từ chối trùng lặp, ngân sách logic chính xác, nhãn tách split, mỗi ứng viên có một dự đoán OOF, tiền xử lý trong fold và hash truy vết mã/cấu hình/đầu ra. Kiểm toán hữu hạn2C.5 kiểm tra lại bằng chứng TRAIN đã lưu, không chạy thực nghiệm lại. Tuy nhiên, dòng gốc tạo điểm CE, revision baseline, activation/truncation và commit sinh đặc trưng chưa được ghi đầy đủ. Khớp hash quan sát và parity baseline không nâng OBSERVED_ONLY thành ground truth được xác minh độc lập.

Giá trị cấu trúc bị giới hạn vì mục tiêu là thay đổi nDCG theo qrels đã biết trong một họ hành động cố định. UNJUDGED là chưa biết, không phải sai; độ phủ Top10 thấp có thể làm phép thay trung tính theo metric vẫn quan trọng về ngữ nghĩa hoặc gain đo được chưa đầy đủ. Chỉ thay C20 bảo vệ tài liệu khác nhưng loại nhiều tập con tiềm năng và chưa xét tương tác nhiều phép thay. Mục tiêu không phải liên quan trực tiếp, bắt chước teacher, độ đúng câu trả lời hay utility người dùng đầu cuối.

Giá trị kết luận thống kê bị giới hạn bởi hỗ trợ truy vấn dương ít, sử dụng lại Development, số cấu hình cố định hữu hạn, fold huấn luyện chồng lấn và bootstrap điều kiện trên mô hình OOF đã khớp. Các quan sát ứng viên cùng truy vấn phụ thuộc; không tuyên bố bất định độc lập cấp ứng viên. Các family Holm riêng không hiệu chỉnh toàn bộ phân tích thăm dò hoặc mọi giả thuyết qua lịch sử. Không tìm thấy cải thiện có ý nghĩa không chứng minh tương đương, mọi đặc trưng đều không học được hoặc mọi cách weighting đều thất bại.

Giá trị ngoại tại chỉ bao phủ647 truy vấn SciFact TRAIN, nhóm N100 sẵn có, K20 và một mô hình CE trong cache. Corpus dùng chung khiến holdout theo truy vấn không bảo đảm tài liệu hoàn toàn chưa gặp. Không có đánh giá chính sách học độc lập trên VALIDATION,TEST,miền khác,nhiều ngân sách hoặc suy luận thật. VALIDATION có phơi nhiễm lịch sử dù2C.5 không xem nội dung. Tải máy và biên timer hạn chế so overhead giữa lần chạy. Không suy ra suy luận CE mới, độ trễ thực hay tích hợp mô hình được chấp nhận từ replay cache.

Cập nhật README theo yêu cầu2C.5 được cho phép riêng và lưu bản trước sửa. Không viết lại manifest lịch sử để che khác biệt fingerprint README hiện tại. Tái lập phải tôn trọng bản lưu và guard không chạy lặp thay vì âm thầm sửa mã hoặc xóa bằng chứng. Nhãn VALIDATION chỉ kiểm tra metadata trong lần audit này, không đọc lại hash nội dung. Đây là giới hạn tái lập được công khai, không phải sửa kết quả lịch sử.

| Validity / Giá trị | Threat and evidence / Mối đe dọa | Conclusion boundary / Giới hạn |
| --- | --- | --- |
| Internal | Locked query folds, exact target/alignment/budget checks; possible historical provenance gaps | Integrity checks do not certify complete original model lineage |
| Construct | Positive-only qrels,97.02% zero utility, single original-C20 action | Proxy metric utility is not true relevance or general subset utility |
| Statistical conclusion | 37 opportunity queries; overlapping CV training sets; conditional bootstrap; separate families | CIs/p-values do not establish independent generalization or no effect |
| External | One SciFact TRAIN population,one CE model,N100/K20,limited fixed models | No cross-domain, new-model, multi-budget or deployment claim |
| Selection/history | Development already inspected; K20 chosen earlier; weighting after standard outcomes | All evidence remains exploratory; no held-out policy evaluation |
| Efficiency | Logical pairs and cached evaluation; noisy phase-specific CPU timing | No measured CE latency or end-to-end speedup |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_0/artifact_verification.json](../../../../results/improvement_2C/2c_0/artifact_verification.json); [results/improvement_2C/2c_3/fold_leakage_audit.json](../../../../results/improvement_2C/2c_3/fold_leakage_audit.json); [results/improvement_2C/2c_4b/integrity_checks.json](../../../../results/improvement_2C/2c_4b/integrity_checks.json); [results/improvement_2C/2c_5/integrity_verification.json](../../../../results/improvement_2C/2c_5/integrity_verification.json).


<a id="chapter-19"></a>

## Chương 19 — Hướng nghiên cứu tương lai — chưa thực hiện

Các hướng sau chỉ là đề xuất, không phải thực nghiệm đã hoàn thành hoặc cho phép tiếp tục. Mô hình hai giai đoạn/hurdle có thể dự đoán xác suất hành động có utility khác0/dương trước, rồi mô hình độ lớn có dấu; dạng zero-inflated có thể biểu diễn khối xác suất lớn tại0. Giá trị phải được đánh giá bằng hành động trên truy vấn giữ ngoài, không chỉ loss hồi quy tổng. Dữ liệu hiện tại không bảo đảm mô hình đề xuất nào thành công.

Loss nhạy chi phí hoặc Learning to Rank có thể làm huấn luyện gần mục tiêu chọn đúng một ứng viên hữu ích và tránh gây hại. Chính sách từ chối tốt hơn có thể hiệu chuẩn chỉ từ phần huấn luyện hoặc nested CV; nhưng chỉnh ngưỡng trên OOF đã xem sẽ sử dụng lại bằng chứng và không thể coi là xác nhận độc lập. Đặc trưng trước CE bổ sung có thể mô tả tài liệu bị bỏ và quan hệ ứng viên–prefix; mỗi đề xuất cần hợp đồng nguồn gốc/tính sẵn có chính xác và ablation cố định.

Độ phủ liên quan tốt hơn và bộ dữ liệu độc lập giúp tách hiệu ứng nDCG đại diện với liên quan thật và kiểm tra tính khái quát. Nhiều phép thay hoặc ngân sách thích ứng cần mục tiêu phản thực mới vì utility riêng lẻ không cộng tính và ràng buộc C20 gốc không còn xác định hành động. Tích hợp agentic nên diễn ra sau, không thay thế, chấp nhận nghiên cứu và đánh giá độc lập được cho phép. Không mở rộng mô hình, truy cập dữ liệu, tìm ngưỡng, gán nhãn hoặc tích hợp nào như vậy được thực hiện trong2C.5.

| Proposed only / Chỉ đề xuất | What it could address / Hướng xử lý | Required evidence / Cần có |
| --- | --- | --- |
| Two-stage / hurdle utility | Separate nonzero-event prediction and conditional signed utility | New prospective protocol; sparse-query support; leakage controls |
| Zero-inflated modeling | Represent mass at0 without treating low MAE as selection success | Query-level held-out action quality and calibrated uncertainty |
| Cost-sensitive selection | Penalize harmful or unnecessary actions explicitly | Prespecified cost definition and matched-budget comparisons |
| Learning to Rank | Optimize within-query ordering of candidate actions | Keep query grouping; avoid label-derived inference features |
| Improved abstention | Calibrated action/no-action decision instead of max>0 | Training-only or nested calibration; never tune on final held-out outcomes |
| More pre-CE context | Explicit removed-C20 context, richer pool/action features | Available at inference, audited lineage, fixed ablations |
| Better judgments / independent datasets | Reduce proxy ambiguity and examine generalization | Separately authorized data/evaluation; unjudged semantics retained |
| Multiple swaps / budgets | Model interacting actions and joint budget/selection | New utility definition, non-additivity tests, no extrapolation from single swap |
| Agentic integration after acceptance | Connect accepted frozen policy to orchestration | Independent evaluation and explicit integration authorization |

**Evidence / Bằng chứng:** .


<a id="chapter-20"></a>

## Chương 20 — Kết luận cuối và đóng nghiên cứu

Improvement2C nghiên cứu liệu dự đoán utility nhận biết nhóm ứng viên có thể chọn tập20 tài liệu cho CE tốt hơn từ nhóm truy hồi lai100 tài liệu bằng một phép thay bảo vệ prefix hay không. Nghiên cứu đã triển khai và xác minh kỹ thuật nhãn utility có dấu xác định, sàng lọc oracle giới hạn, hợp đồng đặc trưng trước CE, bốn cấu hình chuẩn và hai weighted theo CV nhóm, lựa chọn không nhìn nhãn, đánh giá cache và hồ sơ tái lập. Kết quả là triển khai nghiên cứu hoàn tất, không phải cải thiện đã được chấp nhận cho lựa chọn triển khai.

Cơ hội một phép thay hữu ích có tồn tại: oracle gain TRAIN+0,019288, CI[+0,012195;+0,026994] hợp lý hóa pilot hữu hạn. Cơ hội thưa:37/647 truy vấn và97,02% utility ứng viên bằng0. Gain M3+0,002416 và W-M3+0,003097 so Prefix20 đều có CI chứa0 và p Holm lớn hơn0,05 nhiều. Gain weighted so M3 chỉ+0,000680, bằng chứng chưa kết luận. Ablation pool chuẩn lẫn weighted không hỗ trợ đóng góp tăng thêm. Nhiều phép thay trung tính và precision chọn hữu ích thấp vẫn là hạn chế quan sát.

Do đó không cấu hình nào được chấp nhận tiến tiếp; chưa có bộ chọn triển khai cuối, kết quả VALIDATION/TEST độc lập cho chính sách học hoặc tích hợp AG5.2. Dừng tinh chỉnh vì phạm vi đã đăng ký đã hoàn tất; tiếp tục tìm trên cùng quan sát sẽ thay đổi ý nghĩa bằng chứng. Đóng nghiên cứu dựa trên phạm vi và dữ kiện, không chứng minh mọi phương pháp utility learning tương lai đều thất bại.

Khi viết Seminar cần giữ công thức utility/pipeline tái sử dụng, phân biệt oracle với khả năng học, đặc trưng hóa giám sát thưa, bằng chứng cùng ngân sách/ablation, follow-up weighted có kiểm soát và mọi kết quả âm/chưa kết luận. Ghi đúng population, metric,family tin cậy và nguồn gốc. Tài liệu tổng hợp đủ để giải thích phương pháp/quyết định và liên kết inventory, claims, hướng dẫn tái lập; báo cáo/manifest lịch sử được giữ làm bằng chứng những gì đã chạy. Dừng sau2C.5.

| Dimension / Thành phần | Closure status / Trạng thái |
| --- | --- |
| Technical implementation | COMPLETED |
| Utility labeling | COMPLETED |
| Feasibility analysis | COMPLETED; GO_FOR_BOUNDED_TRAINING_PILOT retained |
| Standard pilot | COMPLETED; INCONCLUSIVE_EVIDENCE |
| Weighted pilot | COMPLETED; INCONCLUSIVE_EVIDENCE |
| Research outcome | INCONCLUSIVE_EVIDENCE |
| Advancement | NOT_ACCEPTED |
| Final deployment selector | UNAVAILABLE |
| Independent VALIDATION evaluation | NOT_EXECUTED |
| TEST evaluation | NOT_EXECUTED |
| Cross-domain evaluation | NOT_EXECUTED |
| AG5.2 integration | NOT_AUTHORIZED |
| Research closure | CLOSED_WITH_INCONCLUSIVE_FINDINGS |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_2/feasibility_decision.json](../../../../results/improvement_2C/2c_2/feasibility_decision.json); [results/improvement_2C/2c_4/pilot_decision.json](../../../../results/improvement_2C/2c_4/pilot_decision.json); [results/improvement_2C/2c_4b/final_decision.json](../../../../results/improvement_2C/2c_4b/final_decision.json).


## Phụ lục A — Từ điển đầy đủ mọi đặc trưng

### F01 — `bm25_rank`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | r_B(q,d) |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | ordinal → float64 |
| Normalization / Chuẩn hóa | none |
| Missing eligible TRAIN rows / Số thiếu | 22460/51760 (43.3926%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Thứ hạng truy hồi từ vựng |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F02 — `bm25_score`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | BM25Okapi score(query, title + text) |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | raw |
| Missing eligible TRAIN rows / Số thiếu | 22460/51760 (43.3926%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Độ khớp từ vựng |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F03 — `dense_rank`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | r_D(q,d) |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | ordinal → float64 |
| Normalization / Chuẩn hóa | none |
| Missing eligible TRAIN rows / Số thiếu | 22399/51760 (43.2747%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Thứ hạng truy hồi ngữ nghĩa |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F04 — `dense_score`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | L2-normalized document embedding · L2-normalized query embedding |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | cosine retrieval score |
| Missing eligible TRAIN rows / Số thiếu | 22399/51760 (43.2747%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Độ khớp ngữ nghĩa |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F05 — `rrf_rank`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | r_RRF(q,d), ranks 21…100 at prediction |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | ordinal → float64 |
| Normalization / Chuẩn hóa | none |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Tham chiếu chỉ theo hạng và vị trí ứng viên |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M0, M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F06 — `rrf_score`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | sum over present source m of 1/(60+r_m(q,d)) |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | positive real float64 |
| Normalization / Chuẩn hóa | raw RRF fusion |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Tín hiệu kết hợp hai thứ hạng truy hồi |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F07 — `rank_displacement`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | abs(r_B-r_D), only when both present |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | nonnegative real float64 |
| Normalization / Chuẩn hóa | none |
| Missing eligible TRAIN rows / Số thiếu | 44859/51760 (86.6673%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Độ lớn bất đồng sparse/dense |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F08 — `signed_rank_displacement`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | r_B-r_D; positive means Dense ranks better |
| Input source / Nguồn | pilot_core.query_features |
| Value type / Kiểu | signed real float64 |
| Normalization / Chuẩn hóa | none |
| Missing eligible TRAIN rows / Số thiếu | 44859/51760 (86.6673%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Hướng bất đồng giữa hai nguồn |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M2, M3, W-M2, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

### F09 — `top1_top2_rrf_margin`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | s_RRF(C1)-s_RRF(C2) |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | raw difference |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Độ tách biệt đầu nhóm ứng viên |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F10 — `top20_overlap`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | size(BM25_Top20 ∩ Dense_Top20)/20 |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | divide by 20 |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Mức đồng thuận sparse/dense |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F11 — `rank_correlation_union`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | Pearson(r_B,r_D) on documents present in both original Top100 lists; computed while iterating their union |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | Pearson correlation |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Đồng thuận thứ hạng hai nguồn |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F12 — `score_entropy`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | -sum_i p_i ln(p_i), p_i=s_RRF(Ci)/sum_j s_RRF(Cj), i=1…100 |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | probabilities sum to 1 |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Độ phân tán điểm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F13 — `score_gini`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | 2 sum_i i*s_(i)/(100*sum_i s_(i)) -101/100; s_(i) ascending RRF scores |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | Gini normalization |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Độ bất bình đẳng phân bố điểm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F14 — `redundancy`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | mean token-set Jaccard for all nonempty-union pairs of original RRF Top20 title+text |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | intersection/union per pair |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Trùng lặp từ vựng ở các ứng viên đầu |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F15 — `concentration`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | sum_i=1..10 s_RRF(Ci) / sum_i=1..100 s_RRF(Ci) |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | score mass fraction |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Mức tập trung điểm ở đầu nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F16 — `sparse_dense_disagreement`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | pool |
| Definition / Định nghĩa | mean abs(r_B-r_D)/99 over retained pool documents with both source ranks |
| Input source / Nguồn | pool_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | divide by 99 |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Bất đồng trung bình trong nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F17 — `local_rrf_margin`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | relative |
| Definition / Định nghĩa | s_RRF(Ci)-s_RRF(Ci+1); missing at i=100 |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | raw local difference |
| Missing eligible TRAIN rows / Số thiếu | 647/51760 (1.2500%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Độ tách biệt vị trí cục bộ |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | experiments/run_candidate_logging.py::main |

### F18 — `bm25_score_pool_z`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | relative |
| Definition / Định nghĩa | (score - mean_available_pool_score)/population_SD_available_pool_score; 0 if SD=0 and score available |
| Input source / Nguồn | pilot_core.query_features |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | within-query z score |
| Missing eligible TRAIN rows / Số thiếu | 22460/51760 (43.3926%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Mức nổi bật của điểm trong nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

### F19 — `bm25_score_pool_percentile`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | relative |
| Definition / Định nghĩa | (count(pool score < value) + 0.5*count(pool score = value))/n_available |
| Input source / Nguồn | pilot_core.query_features |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | within-query midrank percentile |
| Missing eligible TRAIN rows / Số thiếu | 22460/51760 (43.3926%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Vị trí điểm tương đối trong nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

### F20 — `dense_score_pool_z`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | relative |
| Definition / Định nghĩa | (score - mean_available_pool_score)/population_SD_available_pool_score; 0 if SD=0 and score available |
| Input source / Nguồn | pilot_core.query_features |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | within-query z score |
| Missing eligible TRAIN rows / Số thiếu | 22399/51760 (43.2747%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Mức nổi bật của điểm trong nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

### F21 — `dense_score_pool_percentile`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | relative |
| Definition / Định nghĩa | (count(pool score < value) + 0.5*count(pool score = value))/n_available |
| Input source / Nguồn | pilot_core.query_features |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | within-query midrank percentile |
| Missing eligible TRAIN rows / Số thiếu | 22399/51760 (43.2747%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Vị trí điểm tương đối trong nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

### F22 — `rrf_score_pool_z`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | relative |
| Definition / Định nghĩa | (score - mean_available_pool_score)/population_SD_available_pool_score; 0 if SD=0 and score available |
| Input source / Nguồn | pilot_core.query_features |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | within-query z score |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Mức nổi bật của điểm trong nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

### F23 — `rrf_score_pool_percentile`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | relative |
| Definition / Định nghĩa | (count(pool score < value) + 0.5*count(pool score = value))/n_available |
| Input source / Nguồn | pilot_core.query_features |
| Value type / Kiểu | real float64 |
| Normalization / Chuẩn hóa | within-query midrank percentile |
| Missing eligible TRAIN rows / Số thiếu | 0/51760 (0.0000%) |
| Missing-value handling / Xử lý thiếu | Giữ NaN đến khi điền trung vị fold huấn luyện; cột toàn thiếu dùng 0. Thêm cờ thiếu cho mọi cột, trừ M0. |
| Motivation / Động cơ | Vị trí điểm tương đối trong nhóm |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

## Phụ lục B — Toàn bộ tham số LightGBM đã lưu

| Saved LightGBM parameter (including inactive defaults) | Recorded value |
| --- | --- |
| boosting | gbdt |
| objective | regression |
| metric | l2 |
| tree_learner | serial |
| device_type | cpu |
| data_sample_strategy | bagging |
| data | (empty / rỗng) |
| valid | (empty / rỗng) |
| num_iterations | 80 |
| learning_rate | 0.05 |
| num_leaves | 15 |
| num_threads | 2 |
| seed | 20261205 |
| deterministic | 1 |
| force_col_wise | 1 |
| force_row_wise | 0 |
| histogram_pool_size | -1 |
| max_depth | 4 |
| min_data_in_leaf | 80 |
| min_sum_hessian_in_leaf | 0.001 |
| bagging_fraction | 1 |
| pos_bagging_fraction | 1 |
| neg_bagging_fraction | 1 |
| bagging_freq | 0 |
| bagging_seed | 3708 |
| bagging_by_query | 0 |
| feature_fraction | 1 |
| feature_fraction_bynode | 1 |
| feature_fraction_seed | 5356 |
| extra_trees | 0 |
| extra_seed | 12731 |
| early_stopping_round | 0 |
| early_stopping_min_delta | 0 |
| first_metric_only | 0 |
| max_delta_step | 0 |
| lambda_l1 | 0 |
| lambda_l2 | 1 |
| linear_lambda | 0 |
| min_gain_to_split | 0 |
| drop_rate | 0.1 |
| max_drop | 50 |
| skip_drop | 0.5 |
| xgboost_dart_mode | 0 |
| uniform_drop | 0 |
| drop_seed | 2269 |
| top_rate | 0.2 |
| other_rate | 0.1 |
| min_data_per_group | 100 |
| max_cat_threshold | 32 |
| cat_l2 | 10 |
| cat_smooth | 10 |
| max_cat_to_onehot | 4 |
| top_k | 20 |
| monotone_constraints | (empty / rỗng) |
| monotone_constraints_method | basic |
| monotone_penalty | 0 |
| feature_contri | (empty / rỗng) |
| forcedsplits_filename | (empty / rỗng) |
| refit_decay_rate | 0.9 |
| cegb_tradeoff | 1 |
| cegb_penalty_split | 0 |
| cegb_penalty_feature_lazy | (empty / rỗng) |
| cegb_penalty_feature_coupled | (empty / rỗng) |
| path_smooth | 0 |
| interaction_constraints | (empty / rỗng) |
| verbosity | -1 |
| saved_feature_importance_type | 0 |
| use_quantized_grad | 0 |
| num_grad_quant_bins | 4 |
| quant_train_renew_leaf | 0 |
| stochastic_rounding | 1 |
| linear_tree | 0 |
| max_bin | 63 |
| max_bin_by_feature | (empty / rỗng) |
| min_data_in_bin | 3 |
| bin_construct_sample_cnt | 200000 |
| data_random_seed | 6016 |
| is_enable_sparse | 1 |
| enable_bundle | 1 |
| use_missing | 1 |
| zero_as_missing | 0 |
| feature_pre_filter | 1 |
| pre_partition | 0 |
| two_round | 0 |
| header | 0 |
| label_column | (empty / rỗng) |
| weight_column | (empty / rỗng) |
| group_column | (empty / rỗng) |
| ignore_column | (empty / rỗng) |
| categorical_feature | (empty / rỗng) |
| forcedbins_filename | (empty / rỗng) |
| precise_float_parser | 0 |
| parser_config_file | (empty / rỗng) |
| objective_seed | 29592 |
| num_class | 1 |
| is_unbalance | 0 |
| scale_pos_weight | 1 |
| sigmoid | 1 |
| boost_from_average | 1 |
| reg_sqrt | 0 |
| alpha | 0.9 |
| fair_c | 1 |
| poisson_max_delta_step | 0.7 |
| tweedie_variance_power | 1.5 |
| lambdarank_truncation_level | 30 |
| lambdarank_norm | 1 |
| label_gain | (empty / rỗng) |
| lambdarank_position_bias_regularization | 0 |
| eval_at | (empty / rỗng) |
| multi_error_top_k | 1 |
| auc_mu_weights | (empty / rỗng) |
| num_machines | 1 |
| local_listen_port | 12400 |
| time_out | 120 |
| machine_list_filename | (empty / rỗng) |
| machines | (empty / rỗng) |
| gpu_platform_id | -1 |
| gpu_device_id | -1 |
| gpu_use_dp | 0 |
| num_gpu | 1 |

## Phụ lục C — Điều hướng bằng chứng và tái lập

[Seminar handoff](seminar_report_handoff.md) · [Feature dictionary](feature_dictionary.md) · [Experiment matrix](experiment_matrix.md) · [Artifact inventory](artifact_inventory.md) · [Claims→evidence](claims_evidence_matrix.md) · [Reproduction guide](reproduction_guide.md) · [Final decision](final_research_decision.md).

Bản README trước cập nhật được lưu tại historical_readme_pre_2c5.md. Guard lịch sử kiểm tra hash README nên không chạy lại tại chỗ sau cập nhật điều hướng; không sửa manifest để bỏ qua. Hướng dẫn tái lập là chỉ dẫn lịch sử chưa chạy lại trong2C.5, yêu cầu môi trường/đường dẫn và phê duyệt tương ứng. Không đọc nội dung nhãn VALIDATION hoặc TEST.
