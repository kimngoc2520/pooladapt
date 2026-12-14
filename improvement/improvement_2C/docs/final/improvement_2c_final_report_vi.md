# PoolAdapt — Improvement 2C: Báo cáo nghiên cứu cuối cùng

Bản đọc cô đọng, 14-12-2026. Phạm vi: bằng chứng TRAIN lưu từ 2C.0–2C.4B; không thực nghiệm mới. Hai ngôn ngữ dùng cùng phương trình và bảng số. Bảng làm tròn để đọc; CSV giữ độ chính xác gốc. Mục tiêu khoảng 8–12 trang tương đương; phân trang tùy định dạng xuất.

1. [Động cơ nghiên cứu](#section-1)
2. [Phương pháp đề xuất](#section-2)
3. [Thiết lập thực nghiệm](#section-3)
4. [Phân tích khả thi](#section-4)
5. [Kết quả thực nghiệm và phân tích thống kê](#section-5)
6. [Thảo luận và hạn chế](#section-6)
7. [Đóng góp nghiên cứu](#section-7)
8. [Kết luận và quan hệ với Improvement 3](#section-8)

<a id="section-1"></a>

## 1. Động cơ nghiên cứu

PoolAdapt nghiên cứu chọn ứng viên để rerank bằng Cross-Encoder (CE) khi truy hồi lai tạo pool lớn. Improvement 2C cố định K=20 trong N=100 và kiểm tra liệu đặc trưng từ truy hồi có cải thiện thành phần tập được rerank hay không. Router điều phối hệ thống; PoolAdapt quyết định tập con. Nghiên cứu xét thành phần tập con, không xét phân bổ ngân sách thích ứng hoặc hiệu quả RAG agentic đầu cuối.

Improvement 2A không chấp nhận controller phân bổ đề xuất; Improvement 2B không giữ so sánh nào trong chín so sánh heuristic đăng ký. Các kết quả thúc đẩy học utility có giới hạn, không bác bỏ mọi lựa chọn thích ứng. Câu hỏi gồm: có swap hữu ích hay không, đặc trưng trước CE nhận diện được chúng hay không, ngữ cảnh pool có giá trị vượt đặc trưng ứng viên hay không, và trọng số cố định cho nhãn khác 0 có ích hay không.

Oracle biết kết quả offline; bộ chọn triển khai chỉ thấy đặc trưng cho phép. Headroom oracle chỉ cho phép pilot có giới hạn, không chứng minh bộ chọn thành công. Pilot chuẩn và một theo dõi trọng số đã hoàn tất. Bản biên tập không thêm thực nghiệm hoặc kiểm định; quyết định vẫn là **CLOSED_WITH_INCONCLUSIVE_FINDINGS; NOT_ACCEPTED; bộ chọn học cuối UNAVAILABLE**.

<a id="section-2"></a>

## 2. Phương pháp đề xuất

Quy trình tái sử dụng BM25 Top-100 và Dense Top-100, hợp nhất bằng RRF(k=60), tạo nhãn utility có dấu offline, dự đoán từ đặc trưng trước CE, chọn hai mươi tài liệu rồi đánh giá thứ tự CE cache. Bảo vệ hạng 1–19. Mỗi ứng viên hạng gốc 21–100 thay độc lập C20 gốc; không dùng kết quả swap khác. Mục tiêu là chênh lệch nDCG@10 so Prefix-20, không phải liên quan của tài liệu chèn hoặc bắt chước ưu tiên Full-CE.

Chọn dự đoán lớn nhất trong 80 dự đoán, phá hòa bằng hạng RRF gốc nhỏ hơn, chỉ swap khi dự đoán lớn hơn 0; nếu không giữ Prefix-20. Không dùng điểm CE, qrels, utility thật hoặc ID làm đặc trưng. CE/qrels chỉ thuộc sinh nhãn và đánh giá offline. Dung sai dấu nhãn là 1e−12; ngưỡng chọn vẫn đúng 0.

Schema gồm tám đặc trưng ứng viên, tám toàn pool và bảy tương đối, tất cả có trước CE. Nhóm ứng viên tóm tắt hạng, điểm và độ dịch hạng; nhóm pool tóm tắt đồng thuận, tách biệt, entropy, Gini, trùng lặp và tập trung; nhóm tương đối gồm margin cục bộ, z-score và phân vị. [Từ điển đặc trưng](feature_dictionary.md) ghi công thức chính xác, mức thiếu, mã nguồn và mô hình sử dụng. Tương quan hạng dùng các hạng đủ hai nguồn trong danh sách truy hồi gốc, không chỉ tài liệu giữ lại trong pool.

E01–E12 giữ mục tiêu đã triển khai. Thứ tự CE theo điểm giảm dần, hạng RRF gốc tăng dần, rồi ID chuỗi tăng dần. nDCG dùng **gain tuyến tính và mọi qrels đã biết của truy vấn cho IDCG**, gồm dương ngoài pool. Chi tiết triển khai nằm trong [mã sinh nhãn](../../scripts/build_utility_labels.py), [mã lựa chọn](../../scripts/pilot_core.py) và [hướng dẫn tái lập](reproduction_guide.md). Ký hiệu và phương trình dưới giống bản tiếng Anh.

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

<a id="section-3"></a>

## 3. Thiết lập thực nghiệm

Artifact phát triển SciFact có 809 truy vấn, chia lịch sử thành 647 TRAIN và 162 validation cô lập. Bằng chứng bộ chọn học chỉ là OOF năm fold trên cùng 647 truy vấn TRAIN. Pool phát triển có 80.900 cặp: 875 RELEVANT đã biết, 80.025 UNJUDGED, không có âm tường minh. Metadata population không phải kết quả mô hình held-out; bản biên tập không truy cập nội dung validation/TEST.

TRAIN có 730 cặp qrel dương đã biết, 694 trong pool, và 29 truy vấn không có dương đã biết trong pool. Mỗi truy vấn có 80 mục tiêu: 51.760 mẫu. Điền trung vị fold huấn luyện dùng 0 cho cột toàn thiếu. Mọi mô hình trừ M0 thêm cờ thiếu. Ridge còn chuẩn hóa theo mean/SD tổng thể của fold huấn luyện; cây không chuẩn hóa. Weighted tái sử dụng đúng trạng thái tiền xử lý không trọng số gốc.

Bảng dưới giữ sáu cấu hình cố định. ID truy vấn sắp theo số, xáo bằng Python random.Random(20261205), rồi lấy chỉ số sau xáo modulo năm. Fold ngoài có 130,130,129,129,129 truy vấn; phần huấn luyện có 517 hoặc 518. Mỗi ứng viên nhận một dự đoán OOF cho mỗi cấu hình. Giữ mọi mẫu; không lấy mẫu lại, tìm tham số, early stopping hoặc fit cuối toàn TRAIN.

LightGBM 4.6.0 dùng GBDT hồi quy CPU, 80 cây, 15 lá, sâu 4, learning rate 0,05, min_child_samples 80, reg_lambda 1, max_bin 63, subsample và colsample_bytree 1, n_jobs 2, random_state 20261205, deterministic=True, force_col_wise=True, verbosity −1. Ridge dùng alpha=1, solver=svd, fit_intercept=True, copy_X=True, max_iter=None, tol=1e−4, positive=False, random_state=None. W-M2/W-M3 chỉ đổi trọng số mục tiêu: nhãn 0 nhận 1, cả hai dấu khác 0 nhận 5. Mục tiêu, fold, đặc trưng, chính sách giữ nguyên.

30 lần fit được lưu trong 55 tệp: 25 booster cây và 30 JSON tiền xử lý/mô hình, gồm năm trạng thái Ridge. Đây là artifact nghiên cứu, không phải checkpoint triển khai. Phiên bản: Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1 và scikit-learn 1.9.1. Cache CE ghi cross-encoder/ms-marco-MiniLM-L-6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a; provenance vẫn OBSERVED_ONLY. Activation CE và nguồn baseline gốc chưa hoàn chỉnh. Dense dùng embedding all-MiniLM-L6-v2 chuẩn hóa, revision lịch sử chưa ghim. Không sinh lại truy hồi, embedding hoặc suy luận CE.

Mean chất lượng cho mọi truy vấn trọng số bằng nhau. E13 định nghĩa mẫu số: precision dương là swap hữu ích/số swap; harm và utility trung bình dùng mọi truy vấn; không đổi gồm swap trung tính và từ chối; MAE dùng mục tiêu ứng viên. Full-100 không cùng chi phí; oracle không triển khai được. Random Single-swap là kỳ vọng đều chính xác trên 80 hành động, không phải một lần lấy mẫu. Chi tiết ở [ma trận thực nghiệm](experiment_matrix.md), [danh mục artifact](artifact_inventory.md), [hướng dẫn tái lập](reproduction_guide.md).

| Population / Phạm vi | Queries | Candidate pairs | Labels | Known positive qrels | Positive pairs in pool |
| --- | --- | --- | --- | --- | --- |
| Development | 809 | 80900 | 64720 | 919 | 875 |
| TRAIN | 647 | 64700 | 51760 | 730 | 694 |
| VALIDATION: metadata only | 162 | 16200 | 12960 | not inspected | not inspected |
| Frozen TEST | not opened | not opened | none produced in2C | not opened | not opened |

| Model | Learner | Raw features | Transformed | Fold fits | Weights zero / + / − | Σ fit+preprocess s | Model files | Bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | GBDT | 1 | 1 | 5 × grouped | 1 | 2.257 | 10 | 495576 |
| M1 | Ridge | 23 | 46 | 5 × grouped | 1 | 3.384 | 5 | 24902 |
| M2 | GBDT | 8 | 16 | 5 × grouped | 1 | 2.171 | 10 | 549440 |
| M3 | GBDT | 23 | 46 | 5 × grouped | 1 | 4.516 | 10 | 565940 |
| W-M2 | GBDT | 8 | 16 | 5 × grouped | 1 / 5 / 5 | 6.867 | 10 | 544395 |
| W-M3 | GBDT | 23 | 46 | 5 × grouped | 1 / 5 / 5 | 4.208 | 10 | 574683 |


**E13 — Ranking/selection diagnostics.** For known-positive set R_q (all qrel keys in these positive-only files):
$$Recall@10(q)=|T_q\cap R_q|/|R_q|,\quad MRR@10(q)=1/\min\{j\le10:T_{q,j}\in R_q\},$$
with0 when the required relevant set/hit is absent. Let a_q=1 when the policy swaps, Δ_q its nDCG difference vs Prefix20, τ=10^−12:
$$SwapRate=\frac{\sum_q a_q}{n},\quad Precision_+=\frac{\sum_q a_q\mathbf1(\Delta_q>\tau)}{\sum_q a_q},\quad HarmRate=\frac{\sum_q\mathbf1(\Delta_q<-\tau)}{n}.$$
Precision is undefined with no swaps. Conditional harmful-swap fraction uses denominator Σa_q instead; it must be labeled separately. Improved/harmed/unchanged use Δ>τ, Δ<−τ and abs(Δ)≤τ. Unchanged quality includes both abstention and neutral swaps.
$$\overline u_{query}=\frac1n\sum_q\Delta_q,\quad \overline u_{swap}=\frac{\sum_q\Delta_q}{\sum_q a_q},\quad MAE=\frac1m\sum_{i=1}^m|\hat u_i-u_i|,\quad RMSE=\sqrt{\frac1m\sum_i(\hat u_i-u_i)^2}.$$
Here n=647 queries and m=51,760 eligible candidate targets. MRR uses the first known-positive position. Mean nDCG/Recall/MRR average queries equally; each query also contributes80 targets. Logical rerank ratio and compression definitions are E12.

<a id="section-4"></a>

## 4. Phân tích khả thi

Có 965 mục tiêu dương, 576 âm, 50.219 bằng 0 về số học (97,0228%). Chỉ 37 truy vấn có swap dương; 63 có swap hại, một truy vấn có cả hai, 548 chỉ có mục tiêu 0. Không có cải thiện dương trên 610 truy vấn trong không gian hành động đã thử. Đây là giới hạn cơ hội, không mô tả liên quan đầy đủ.

nDCG@10 Prefix-20 trong khả thi bằng 0,7018923994571848; oracle giới hạn đạt 0,721180855610712. Headroom trung bình 0,01928845615352714 có CI bootstrap cặp đôi 95% [0,012195211986694092; 0,02699398341426738]. Gate yêu cầu cận dưới>0,005 và ít nhất max(33,ceil(0,05n)) truy vấn có cơ hội. 37 truy vấn vượt tối thiểu 33. GO chỉ cho phép pilot học có giới hạn. Sai khác baseline khoảng 1e−16 giữa pha là do thứ tự số thực, không phải đổi chất lượng.

Độ phủ phán xét giới hạn proxy. Các vị trí Top-10 baseline lặp lại có 47.680 được phán xét/517.600; sau swap có 47.528 được phán xét. Thành viên đổi có 604 được phán xét/37.768; vị trí đổi có 1.630 được phán xét/95.728. Cả 1.541 nhãn khác 0 có đổi vị trí dương đã biết; 937 trong 965 swap dương chèn UNJUDGED. Utility dương có thể do bỏ distractor và đổi vị trí khác, không chứng minh tài liệu chèn liên quan. UNJUDGED không phải âm đã xác nhận.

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

<a id="section-5"></a>

## 5. Kết quả thực nghiệm và phân tích thống kê

**Xếp hạng và lựa chọn.** Các bảng giữ sáu cấu hình huấn luyện và tham chiếu chính trên cùng 647 truy vấn. M3 đạt nDCG@10 0,704309 so Prefix-20 0,701892. 475 swap tạo 13 truy vấn cải thiện, 12 hại, 450 swap trung tính và 172 lần từ chối: 622 truy vấn không đổi chất lượng. M2 swap 640 lần với 16 hữu ích, 13 hại. M1 có ước lượng điểm cao nhất trong chính sách học nhưng không phải ứng viên tiến bước đăng ký nên không chọn sau kết quả. Full-100 dùng số cặp logic gấp năm, chất lượng quan sát thấp hơn; không suy ra pool lớn luôn kém.

**Suy luận đăng ký.** Họ chuẩn gồm M3−Prefix và M3−M2. Họ weighted sau đó gồm W-M3−Prefix, W-M3−M3 và W-M3−W-M2. E14 mô tả 10.000 bootstrap cặp đôi theo truy vấn, CI phân vị biên 95%, p-value hoán dấu hai phía và Holm riêng từng họ. Đánh giá chuẩn/weighted dùng NumPy SeedSequence(20261205).spawn(2): con 0 cho chỉ số bootstrap, con 1 cho 10.000 hoán dấu, dùng chung trong mỗi đánh giá. Khả thi dùng Python random.Random(20261205). So sánh hoán dấu dùng dung sai 1e−15 và hiệu chỉnh +1. Chỉ tái sử dụng kết quả lưu, không tính lại.

Phân loại baseline giữ nguyên: cải thiện có ý nghĩa cần p Holm<0,05, cận dưới CI>0,005; cải thiện nhỏ thực tiễn cần p<0,05, cận dưới>0, điểm<0,005; dương chưa chắc độ lớn thực tiễn cần p<0,05, cận dưới>0, điểm≥0,005, cận dưới≤0,005; suy giảm cần p<0,05, cận trên<0; còn lại chưa kết luận. Tiến bước chuẩn còn cần M3−M2 dương có ý nghĩa; weighted còn cần W-M3−M3, W-M3−W-M2 dương có ý nghĩa. Dùng số chưa làm tròn. Không gộp họ thành năm kiểm định; CI không phải khoảng đồng thời hiệu chỉnh Holm.

Mọi khoảng đăng ký chứa 0. Gain M3 so baseline 0,002416 dưới ngưỡng điểm thực tiễn, p Holm=0,767123; W-M3 tăng 0,003097 cũng dưới ngưỡng, p Holm=0,608739. Đây là chưa kết luận, không phải cải thiện nhỏ đã xác nhận, tương đương hoặc chứng minh lợi ích hữu ích bất khả thi. Ablation M3−M2=0,001699 và W-M3−W-M2=0,002932 chưa được hỗ trợ. Mỗi so sánh kiểm tra thêm chung tám đặc trưng pool và bảy tương đối, không xác lập nhân quả từng đặc trưng.

**Random và oracle.** Random đều có nDCG kỳ vọng 0,700867, precision dương 1,864374%; control cùng mask chỉ là mô tả. Dấu truy vấn chính sách kỳ vọng 37/62/548 khác số swap dương/âm/trung tính thực hiện kỳ vọng 12,0625/7,2/627,7375 (=số nhãn/80). Trường neutral 548 lịch sử weighted thuộc cách thứ nhất, không phải swap trung tính thực hiện; chỉ giải thích, không sửa artifact. Tỷ lệ oracle-gap là tỷ lệ mean gain, không phải tỷ lệ truy vấn nhận diện đúng.

**Trọng số cố định.** Khối lượng trọng số là 50.219 cho 0, 4.825 dương, 2.880 âm, tổng 57.924; trọng số không đổi tần suất nhãn 0. W-M2 giảm nhẹ so M2; W-M3 chỉ tăng 0,000680 so M3, p Holm=0,731727. W-M3 swap 510 lần: 15 hữu ích, 12 hại, 483 trung tính. Tăng ròng 35 swap gồm tăng ròng 33 trung tính, hai hữu ích; precision dương từ 2,736842% lên 2,941176%. Chưa chứng minh nhận diện tốt hơn.

Mask không lồng nhau: W-M3 thêm 68 swap (67 trung tính, một hữu ích), dừng 33 (32 trung tính, một hại cũ), đổi ứng viên trên 114 truy vấn vẫn swap (ba tốt hơn, ba tệ hơn), giữ 432 quyết định. Bảng chuyển trạng thái giữ cả hai mô hình weighted. Theo dõi 1/5/5 được thiết kế sau khi xem pilot chuẩn nên kết quả là thăm dò. Không tìm trọng số hoặc ngưỡng khác sau đó.

**Dự đoán và chi phí.** MAE tổng thể mọi mô hình kém hơn dự đoán luôn 0 (0,005541055948589235). Luôn 0 từ chối mọi swap, tái hiện Prefix-20. Sai số theo dấu, mean/độ phân tán dự đoán và tỷ lệ dự đoán ứng viên dương thể hiện lỗi bị che bởi nhãn 0. Có RMSE chuẩn đã lưu; weighted chưa ghi nên không sinh lại. Mọi bộ chọn học dùng 20 cặp CE: giảm 80% cặp logic, nén năm lần so Full-100, không phải tăng tốc độ trễ đã đo.

Đo selector gồm transform→predict→argmax sau warm-up, loại truy hồi và I/O. Thời gian tổng cộng dựng toàn schema cả với mô hình nhỏ. Mean/P95 W-M3 cao hơn median không phải tác động trọng số đã kiểm soát. CPU sớm tổng 24,25 s, RSS lấy mẫu cực đại giữa pha 170,0625 MiB. RSS là lấy mẫu, không phải high-water mark chính xác. Timer weighted dừng trước dựng hình/báo cáo; import ban đầu và muộn có biên đo khác nhau. Không có phép đo CE mới. [Danh mục hình](seminar_report_handoff.md) mô tả hai hình chất lượng–chi phí; người đọc chỉ nguồn vẫn có mọi bảng số.


**E14 — Paired inference.** For query-level differences $\Delta_q=Q_q(A)-Q_q(B)$, resample n=647 query indices with replacement and calculate $\bar\Delta_b^*=n^{-1}\sum_{j=1}^n\Delta_{I_{b,j}}$ for b=1,…,10000. CI is the linearly interpolated2.5th and97.5th empirical percentiles. Resample whole queries, never80 correlated candidate rows independently.

The two-sided paired sign-flip test generates independent signs ε_bq∈{−1,+1} and uses
$$p=\frac{1+\#\{b:|n^{-1}\sum_q\epsilon_{bq}\Delta_q|\ge|\bar\Delta|\}}{10001}.$$
The implementation uses a1e-15 comparison tolerance for floating ties. This randomization inference relies on an appropriate sign-exchangeability/symmetry interpretation; it is not a proof that all overlapping-fold dependence is removed.

For sorted raw p-values $p_{(1)}\le\cdots\le p_{(m)}$, Holm-adjusted $\tilde p_{(i)}=\min(1,\max_{j\le i}(m-j+1)p_{(j)})$. Here m=2 in2C.4 and m=3 in2C.4B. The families are separate historical registrations; they were not combined post hoc into a new five-test family.


**Ranking quality / Chất lượng**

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

**Swaps and realized utility / Swap và utility**

| Policy | Swaps | Useful | Harmful | Neutral swaps | Abstain | Unchanged quality | Mean utility/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 518 | 9 | 7 | 502 | 129 | 631 | -0.001212611 |
| M1 | 509 | 12 | 11 | 486 | 138 | 624 | 0.003282643 |
| M2 | 640 | 16 | 13 | 611 | 7 | 618 | 0.000717618 |
| M3 | 475 | 13 | 12 | 450 | 172 | 622 | 0.002416200 |
| OracleSingleSwap | 37 | 37 | 0 | 0 | 610 | 610 | 0.019288456 |
| W-M2 | 641 | 15 | 13 | 613 | 6 | 619 | 0.000164787 |
| W-M3 | 510 | 15 | 12 | 483 | 137 | 620 | 0.003096679 |

**Registered paired comparisons / So sánh đăng ký**

| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4 | M3 − FixedPrefix20 | 0.002416200 | [-0.002759755, 0.007950510] | 0.383562 | 0.767123 | 13/12/622 |
| 2C.4 | M3 − M2 | 0.001698582 | [-0.003310346, 0.007050237] | 0.545345 | 0.767123 | 10/12/625 |
| 2C.4B | W-M3 − FixedPrefix20 | 0.003096679 | [-0.002454218, 0.009065634] | 0.304370 | 0.608739 | 15/12/620 |
| 2C.4B | W-M3 − M3 | 0.000680480 | [-0.002861067, 0.004505002] | 0.731727 | 0.731727 | 5/3/639 |
| 2C.4B | W-M3 − W-M2 | 0.002931893 | [-0.000991793, 0.007528485] | 0.189881 | 0.569643 | 10/9/628 |

**Query-mask-matched random / Random cùng mask**

| Query-mask-matched random reference | nDCG@10 | Recall@10 | MRR@10 | Swap % | Expected positive precision % |
| --- | --- | --- | --- | --- | --- |
| RandomMatched_M0 | 0.700688 | 0.824168 | 0.667059 | 80.06 | 1.61 |
| RandomMatched_M1 | 0.699764 | 0.822950 | 0.666162 | 78.67 | 1.27 |
| RandomMatched_M2 | 0.700867 | 0.824284 | 0.667218 | 98.92 | 1.88 |
| RandomMatched_M3 | 0.700444 | 0.824844 | 0.666498 | 73.42 | 1.91 |

**Oracle gap / Khoảng cách oracle**

| Model | Oracle minus model nDCG | Observed gain / oracle mean gain % |
| --- | --- | --- |
| M0 | 0.020501067 | -6.29 |
| M1 | 0.016005813 | 17.02 |
| M2 | 0.018570839 | 3.72 |
| M3 | 0.016872256 | 12.53 |
| W-M2 | 0.019123670 | 0.85 |
| W-M3 | 0.016191777 | 16.05 |

**Prediction diagnostics / Chẩn đoán dự đoán**

| Model | MAE all | Zero MAE | MAE positive | MAE negative | MAE zero | Prediction mean | Prediction SD | Candidate pred>0 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.006637 | 0.005541 | 0.121990 | 0.294592 | 0.001118 | -0.001027 | 0.000827 | 14.71 |
| M1 | 0.010817 | 0.005541 | 0.128395 | 0.300727 | 0.005233 | -0.001107 | 0.007454 | 41.66 |
| M2 | 0.008667 | 0.005541 | 0.123105 | 0.296502 | 0.003167 | -0.001128 | 0.007695 | 52.58 |
| M3 | 0.012115 | 0.005541 | 0.132835 | 0.297603 | 0.006521 | -0.001232 | 0.027173 | 61.31 |
| W-M2 | 0.018049 | 0.005541 | 0.129198 | 0.301290 | 0.012664 | -0.004178 | 0.027248 | 51.92 |
| W-M3 | 0.018688 | 0.005541 | 0.154351 | 0.298653 | 0.012870 | -0.000840 | 0.038927 | 63.25 |

**Saved standard RMSE / RMSE chuẩn**

| Standard model | Saved overall RMSE |
| --- | --- |
| M0 | 0.046646112 |
| M1 | 0.048386082 |
| M2 | 0.047601128 |
| M3 | 0.055482993 |

**Weighted transitions / Chuyển trạng thái weighted**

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

**Selector overhead / Chi phí chọn**

| Model | Selector mean ms | P50 ms | P95 ms | With full features mean ms | With features P95 ms | Run |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.889 | 0.733 | 1.920 | 6.161 | 9.183 | 2C.4 |
| M1 | 0.938 | 0.832 | 1.831 | 6.209 | 9.117 | 2C.4 |
| M2 | 0.847 | 0.664 | 2.105 | 6.119 | 9.134 | 2C.4 |
| M3 | 0.792 | 0.682 | 1.850 | 6.063 | 9.203 | 2C.4 |
| W-M2 | 0.864 | 0.354 | 2.077 | 9.711 | 22.870 | 2C.4B |
| W-M3 | 8.081 | 0.522 | 42.728 | 16.928 | 58.617 | 2C.4B |

**Pipeline resources / Tài nguyên pipeline**

| Phase | Wall s | CPU s | Peak sampled RSS MiB | Scope |
| --- | --- | --- | --- | --- |
| 2c_0 | 5.145 | 3.703 | 170.06 | computation snapshot |
| 2c_1 | 16.131 | 11.500 | 164.96 | computation snapshot |
| 2c_2 | 11.797 | 9.047 | 162.28 | computation snapshot |
| 2C.3 | 26.294 | 27.828 | 285.88 | recorded phase boundary |
| 2C.4 | 18.597 | 15.625 | 300.06 | recorded phase boundary |
| 2C.4B | 61.901 | 29.188 | 208.17 | before figure/report rendering |

<a id="section-6"></a>

## 6. Thảo luận và hạn chế

Phát hiện trung tâm là khoảng cách giữa hành động oracle và lựa chọn đáng tin cậy: nhãn hữu ích hiếm, mô hình swap thường xuyên, phần lớn trung tính theo metric. Học bình phương sai số với nhiều nhãn 0 và lấy max của 80 dự đoán không hoàn hảo có thể góp phần. Schema thiếu vector đầy đủ tường minh C20 và hành vi CE trực tiếp. Đây là giả thuyết, không phải nguyên nhân chứng minh; chưa thử mục tiêu, ngưỡng hoặc ngữ cảnh khác.

Các ca dưới minh họa cả hai chiều. M3 truy vấn 18 cải thiện khi chèn UNJUDGED; truy vấn 199 bỏ C20 dương đã biết, mất toàn nDCG baseline. Truy vấn 186 bị M3 bỏ lỡ nhưng W-M3 phục hồi, còn truy vấn 178 mất hành động hữu ích cũ; truy vấn 14 thêm swap weighted trung tính. Chọn ID số nhỏ nhất mỗi nhóm cố định để minh họa, không chỉnh mô hình. Không thêm giải thích nhân quả ngữ nghĩa hoặc phán xét liên quan thủ công.

Fold nguyên truy vấn, tiền xử lý trong fold và quyết định OOF đóng băng giảm rò rỉ trực tiếp. Tuy nhiên tập huấn luyện chồng lấn làm suy luận điều kiện theo mô hình; bootstrap không gồm bất định refit, hoán dấu cần trao đổi/đối xứng. Holm chỉ cho các họ chính đăng ký, không mọi phân tích phụ. Chỉ 37 truy vấn có cơ hội dương; thiết kế trọng số đến sau kết quả chuẩn.

Qrels chỉ dương chưa đầy đủ và CE cache giới hạn giá trị cấu trúc. Metric trung tính có thể che thay đổi liên quan chưa phán xét; utility dương không nhất thiết nhận diện chèn liên quan. Hash và parity chỉ cho nhất quán, không đầy đủ nguồn độc lập: provenance cache là OBSERVED_ONLY. Revision embedding, activation CE và phiên bản baseline chưa hoàn chỉnh. Một bộ dữ liệu, một K, một cache CE và OOF TRAIN không chứng minh hiệu quả validation độc lập, TEST, miền khác hoặc agentic trực tiếp.

Không suy ra mọi weighting hoặc học pool-aware vô hiệu; chỉ chưa đủ bằng chứng trong thiết lập đã thử. Ngữ cảnh hành động, loss gắn quyết định và từ chối hiệu chuẩn là đề xuất sau cần protocol tiền cứu riêng, bằng chứng mới được cho phép. Không tìm tiếp trong phạm vi này. [Ma trận bằng chứng](claims_evidence_matrix.md), [danh mục](artifact_inventory.md), [hướng dẫn tái lập](reproduction_guide.md) giữ luận điểm và giới hạn chính xác.

| Case | TRAIN query | Candidate / RRF rank | Baseline → swapped | Utility | Source CSV line |
| --- | --- | --- | --- | --- | --- |
| M3 improved | 18 | 3899896 / 38 | 0.000000 → 0.289065 | 0.289064826 | results/improvement_2C/2c_4/failure_analysis.csv:45 |
| M3 harmed | 199 | 6251620 / 28 | 0.630930 → 0.000000 | -0.630929754 | results/improvement_2C/2c_4/failure_analysis.csv:353 |
| M3 missed opportunity | 186 | 5850219 / 23 | 0.000000 → 0.000000 | 0.000000000 | results/improvement_2C/2c_4/failure_analysis.csv:333 |
| W-M3 added neutral swap | 14 | 3986403 / 70 | 0.386853 → 0.386853 | 0.000000000 | results/improvement_2C/2c_4b/failure_analysis.csv:17 |
| W-M3 improved vs M3 | 186 | 16855829 / 22 | 0.000000 → 0.630930 | 0.630929754 | results/improvement_2C/2c_4b/failure_analysis.csv:167 |
| W-M3 harmed vs M3 | 178 | 13831558 / 21 | 0.775739 → 0.775739 | 0.000000000 | results/improvement_2C/2c_4b/failure_analysis.csv:161 |

<a id="section-7"></a>

## 7. Đóng góp nghiên cứu

Đóng góp phương pháp là utility có dấu phụ thuộc chính sách được kiểm soát: thay C20 gốc tách liên quan khỏi giá trị biên tập con, oracle giới hạn tách headroom hành động khỏi khả năng học bằng đặc trưng. Schema ứng viên/pool/tương đối biến pool-aware thành ablation tường minh cùng ngân sách.

Đóng góp cài đặt gồm nhãn xác định và kiểm tra toàn vẹn, sáu cấu hình OOF theo nhóm truy vấn, tiền xử lý trong fold, một swap chặt chẽ, trọng số mục tiêu và trạng thái fold đã lưu. Hồ sơ lịch sử ghi 8 kiểm thử sớm, 9 chuẩn, 7 weighted; bản biên tập không chạy lại. Tóm tắt chính xác, ca minh họa, metadata mô hình và tài liệu song ngữ tạo gói nghiên cứu truy vết.

Đóng góp thực nghiệm là bằng chứng âm/chưa kết luận có giới hạn: giám sát thưa, headroom oracle đáng kể cùng tồn tại với chưa chứng minh cải thiện học; trọng số cố định chủ yếu thêm hành động trung tính. Kết quả giới hạn đúng tuyên bố, cung cấp chẩn đoán tái sử dụng. Không tuyên bố tiên tiến nhất, mới toàn lĩnh vực, nhân quả feature importance hoặc triển khai được chấp nhận. Hoàn thành kỹ thuật không đòi hỏi bộ chọn thành công.

<a id="section-8"></a>

## 8. Kết luận và quan hệ với Improvement 3

Improvement 2C ở trạng thái **CLOSED_WITH_INCONCLUSIVE_FINDINGS**. Nhãn, khả thi và hai pilot đã hoàn thành; không chấp nhận bộ chọn học để tiến bước/triển khai. Gain oracle 0,019288 cho headroom TRAIN giới hạn, nhưng gain M3/W-M3 so baseline 0,002416/0,003097 không đạt quy tắc thực tiễn/thống kê. Cả năm khoảng đăng ký chứa 0; không ablation pool nào hỗ trợ lợi ích. Trọng số cố định chưa đủ bằng chứng để tiến bước học utility, không cho phép chỉnh trọng số sau khi xem kết quả.

Bàn giao hệ thống riêng dự kiến cho S0 Prefix tĩnh, S1 Full tĩnh, S3 agentic tăng dần tiếp tục mà không cần bộ chọn học được chấp nhận. S2 học tĩnh, S4 agentic học chưa khả dụng. AG5.2 hoãn và NOT_AUTHORIZED. Đây là quan hệ dự kiến, không xác minh Improvement 3; không truy cập hoặc sửa worktree đó. Đánh giá bộ chọn độc lập trên VALIDATION, TEST và miền khác vẫn NOT_EXECUTED.

[JSON đóng nghiên cứu](research_closure.json), [quyết định cuối](final_research_decision.md) giữ nguyên. Dùng [bàn giao Seminar](seminar_report_handoff.md), [kết quả chính xác](verified_results.csv), [so sánh đăng ký](registered_comparisons.csv). Đây là bản đọc chính; artifact thực nghiệm thô vẫn là phụ thuộc tái lập riêng, không thành dữ liệu lưu Git.
