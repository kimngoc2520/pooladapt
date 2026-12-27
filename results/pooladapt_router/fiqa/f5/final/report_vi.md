# F5 hoàn tất — Anchor xác định, FiQA DEV và so sánh hai dataset

**Kết luận: B_ADAPTED_BASELINE_WITH_EMPIRICAL_VALUE.** Đã xác minh và đánh giá đủ SciFact162 VALIDATION và FiQA500 DEV bằng cache; không chạy inference mới. Giữ Anchor là phương án nghiên cứu, chưa chọn làm phương pháp trung tâm.

## Xác minh import và giao thức

Đã dùng importer F5 có sẵn. SHA256 ZIP: `69373c371ca1a48d04b2dddfcb72168c305f18effdf4459bf570886bde728c4e`; CRC ZIP và SHA member đều đúng. File checksum thực tế là `.sha256.json`, khác tên `.sha256` dự kiến; không sửa checksum. Đủ500 query DEV duy nhất,57.638 tài liệu corpus,500 query vector384 chiều,50.000 CE score hữu hạn. Checkpoint được mở read-only/immutable, SQLite integrity `ok`; mọi vector/pool/score khớp archive và không còn inflight. Không cần checkpoint để replay archive cuối tự chứa đủ dữ liệu.

Contract output khớp SHA-bound input, corpus order/hash, model revisions và preprocessing đã khóa. JSON không lưu dtype, nhưng toàn bộ vector/CE values roundtrip FP32 chính xác như backend. Archive sắp xếp query ID dạng chuỗi đúng lệnh SQL export; đánh giá reindex đúng cohort đã khóa, không đổi hay bỏ record. Qrels DEV vẫn local, đủ1.238 dòng. Không đọc TEST query bodies/qrels/outcomes; kiểm tra exact DEV allowlist.

Protocol SHA `0f7e6b78504aaea3dff2ca45c16fb2b7ce505220b0294238057027b5d030ec13` giữ nguyên. Thứ tự thật C1/C2=FiQA K10/K20, C3/C4=SciFact K10/K20; yêu cầu mới liệt kê SciFact trước không làm đổi contrast. Đã tính lại Holm với đủ4 p thật, không dùng p điều chỉnh SciFact partial trước đây. Bootstrap paired10.000 và sign-randomization hai phía10.000,seed5401,p+1,95%percentileCI,alpha0,05,ngưỡng point thực tiễn0,005. Family PACE/Coverage/Random mỗi6 contrast, ablation36 contrast đều đầy đủ. K50 Anchor−Prefix là mô tả/thăm dò, không được coi kiểm định xác nhận có điều chỉnh.

Đã dựng lại độc lập 7614 ranking SciFact từ16.200 CE mapping và qrels VALIDATION, sai số metric lớn nhất 0.0; Anchor policy khớp. SciFact VALIDATION đã dùng cho AUTO exploratory replay và các calibration trước đây nên chỉ là bằng chứng bổ sung. Threshold AUTO riêng được fit TRAIN-only. Không tìm thấy FiQA DEV ảnh hưởng F1–F4DE trong nguồn đã audit, nhưng không thể loại trừ lịch sử không được ghi nhận.

## Metric thật và frontier chất lượng–chi phí logic

| dataset | method | n | ndcg_at_10 | recall_at_10 | mrr_at_10 | logical_ce_pairs | pareto_efficient |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | skip | 162 | 0.731676 | 0.859568 | 0.693509 | 0 | True |
| scifact | full_100 | 162 | 0.739559 | 0.865741 | 0.705796 | 100 | False |
| scifact | prefix_10 | 162 | 0.736721 | 0.859568 | 0.699973 | 10 | False |
| scifact | prefix_20 | 162 | 0.754349 | 0.881173 | 0.719444 | 20 | True |
| scifact | prefix_50 | 162 | 0.741529 | 0.865741 | 0.708049 | 50 | False |
| scifact | anchor_10 | 162 | 0.746526 | 0.861111 | 0.714830 | 10 | False |
| scifact | anchor_20 | 162 | 0.748523 | 0.868827 | 0.715415 | 20 | False |
| scifact | anchor_50 | 162 | 0.744757 | 0.865741 | 0.712311 | 50 | False |
| scifact | coverage_10 | 162 | 0.720735 | 0.822531 | 0.692813 | 10 | False |
| scifact | coverage_20 | 162 | 0.740766 | 0.848765 | 0.708941 | 20 | False |
| scifact | coverage_50 | 162 | 0.741529 | 0.865741 | 0.708049 | 50 | False |
| scifact | random_10 | 162 | 0.086616 | 0.087757 | 0.094290 | 10 | False |
| scifact | pace_10 | 162 | 0.751299 | 0.873457 | 0.714847 | 10 | True |
| scifact | random_20 | 162 | 0.161014 | 0.169650 | 0.171630 | 20 | False |
| scifact | pace_20 | 162 | 0.751318 | 0.875000 | 0.717473 | 20 | False |
| scifact | random_50 | 162 | 0.402799 | 0.446605 | 0.406671 | 50 | False |
| scifact | pace_50 | 162 | 0.741529 | 0.865741 | 0.708049 | 50 | False |
| fiqa | skip | 500 | 0.336696 | 0.406037 | 0.409712 | 0 | True |
| fiqa | full_100 | 500 | 0.373388 | 0.447222 | 0.446437 | 100 | False |
| fiqa | prefix_10 | 500 | 0.358612 | 0.406037 | 0.444094 | 10 | False |
| fiqa | prefix_20 | 500 | 0.381730 | 0.456475 | 0.453817 | 20 | False |
| fiqa | prefix_50 | 500 | 0.380018 | 0.463366 | 0.451992 | 50 | False |
| fiqa | anchor_10 | 500 | 0.385578 | 0.446583 | 0.466933 | 10 | True |
| fiqa | anchor_20 | 500 | 0.391185 | 0.469642 | 0.463583 | 20 | True |
| fiqa | anchor_50 | 500 | 0.383180 | 0.465911 | 0.453825 | 50 | False |
| fiqa | coverage_10 | 500 | 0.339746 | 0.371216 | 0.432640 | 10 | False |
| fiqa | coverage_20 | 500 | 0.371669 | 0.436842 | 0.446390 | 20 | False |
| fiqa | coverage_50 | 500 | 0.380271 | 0.463866 | 0.452092 | 50 | False |
| fiqa | random_10 | 500 | 0.066431 | 0.068715 | 0.103912 | 10 | False |
| fiqa | pace_10 | 500 | 0.357325 | 0.405593 | 0.446213 | 10 | False |
| fiqa | random_20 | 500 | 0.110279 | 0.119307 | 0.163713 | 20 | False |
| fiqa | pace_20 | 500 | 0.380947 | 0.456720 | 0.453451 | 20 | False |
| fiqa | random_50 | 500 | 0.228841 | 0.260086 | 0.304455 | 50 | False |
| fiqa | pace_50 | 500 | 0.380018 | 0.463366 | 0.451992 | 50 | False |

- scifact: best at equal K {"10": "pace_10", "20": "prefix_20", "50": "anchor_50"}; observed Pareto skip, prefix_20, pace_10.
- fiqa: best at equal K {"10": "anchor_10", "20": "anchor_20", "50": "anchor_50"}; observed Pareto skip, anchor_10, anchor_20.

Các method có `pareto_efficient=False` trong metrics.csv bị một main baseline khác trội về nDCG/CE logic. Frontier tách dataset, không gộp query; ablation không dùng để chọn default mới. Best observed chỉ là mô tả, không phải tham số được tune trên DEV. Full100 là reference, không phải quality oracle. Tăng độ sâu reranking không bảo đảm tăng nDCG.

## Anchor so Prefix: thống kê và mức cải thiện thực tiễn

| dataset | K | prefix | anchor | delta | relative_percent | ci95_low | ci95_high | raw_p | holm_p | wins | ties | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | 10 | 0.736721 | 0.746526 | 0.009805 | 1.330892 | -0.007834 | 0.030012 | 0.326867 | 0.508349 | 9 | 145 | 8 |
| scifact | 20 | 0.754349 | 0.748523 | -0.005826 | -0.772327 | -0.015940 | 0.000823 | 0.254175 | 0.508349 | 5 | 152 | 5 |
| scifact | 50 | 0.741529 | 0.744757 | 0.003228 | 0.435265 | 0.000000 | 0.008875 | 0.243476 | N/A | 3 | 159 | 0 |
| fiqa | 10 | 0.358612 | 0.385578 | 0.026966 | 7.519536 | 0.016571 | 0.038087 | 0.000100 | 0.000400 | 66 | 398 | 36 |
| fiqa | 20 | 0.381730 | 0.391185 | 0.009455 | 2.476812 | 0.002892 | 0.016560 | 0.005399 | 0.016198 | 54 | 405 | 41 |
| fiqa | 50 | 0.380018 | 0.383180 | 0.003161 | 0.831847 | -0.001768 | 0.009141 | 0.279772 | N/A | 31 | 446 | 23 |

Độ lệch là Anchor−Prefix. Point dương vượt0,005 không đủ chứng minh cải thiện nếu CI chứa0 hoặc Holm không đạt0,05. Point/CI/p/relative% và win/tie/loss được giữ đầy đủ trong CSV; không suy ra tương đương từ kết quả không significant. Không có margin noninferiority được biện minh trong protocol nên không khẳng định bảo toàn quality so Full100. Giảm CE logic90%/80%/50% ở K10/20/50 không phải đo được giảm latency GPU hay tiền.

CI paired mô tả Anchor−Full100, không phải kiểm định noninferiority:

| dataset | method | difference | ci95_low | ci95_high |
| --- | --- | --- | --- | --- |
| scifact | anchor_10 | 0.006967 | -0.010262 | 0.023619 |
| scifact | anchor_20 | 0.008964 | -0.003528 | 0.020660 |
| scifact | anchor_50 | 0.005198 | 0.001006 | 0.011217 |
| fiqa | anchor_10 | 0.012190 | -0.001830 | 0.026091 |
| fiqa | anchor_20 | 0.017797 | 0.007442 | 0.027744 |
| fiqa | anchor_50 | 0.009792 | 0.005589 | 0.014226 |


## Ablation đã khóa và giải thích cơ chế

| dataset | method | difference | ci95_low | ci95_high | holm_p |
| --- | --- | --- | --- | --- | --- |
| scifact | no_similarity_10 | -0.002189 | -0.015423 | 0.009879 | 1.000000 |
| scifact | no_rrf_10 | -0.005016 | -0.034766 | 0.021681 | 1.000000 |
| scifact | no_forced_anchors_10 | 0.000089 | 0.000000 | 0.000267 | 1.000000 |
| scifact | bm25_only_10 | -0.007269 | -0.019438 | 0.001928 | 1.000000 |
| scifact | dense_only_10 | -0.000855 | -0.011601 | 0.009742 | 1.000000 |
| scifact | rrf_two_10 | -0.000185 | -0.013904 | 0.012319 | 1.000000 |
| scifact | no_similarity_20 | 0.004700 | -0.001709 | 0.014784 | 1.000000 |
| scifact | no_rrf_20 | -0.024481 | -0.053540 | 0.000728 | 1.000000 |
| scifact | no_forced_anchors_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| scifact | bm25_only_20 | -0.004906 | -0.014762 | 0.001238 | 1.000000 |
| scifact | dense_only_20 | 0.000795 | -0.007508 | 0.011684 | 1.000000 |
| scifact | rrf_two_20 | -0.001032 | -0.004034 | 0.001215 | 1.000000 |
| scifact | no_similarity_50 | -0.003228 | -0.008875 | 0.000000 | 1.000000 |
| scifact | no_rrf_50 | 0.001314 | -0.009886 | 0.010659 | 1.000000 |
| scifact | no_forced_anchors_50 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| scifact | bm25_only_50 | -0.000141 | -0.000424 | 0.000000 | 1.000000 |
| scifact | dense_only_50 | 0.000460 | 0.000000 | 0.001190 | 1.000000 |
| scifact | rrf_two_50 | -0.000664 | -0.006456 | 0.003898 | 1.000000 |
| fiqa | no_similarity_10 | -0.010292 | -0.016896 | -0.004173 | 0.041996 |
| fiqa | no_rrf_10 | -0.022337 | -0.041286 | -0.003402 | 0.623038 |
| fiqa | no_forced_anchors_10 | -0.007409 | -0.014246 | -0.001883 | 0.405859 |
| fiqa | bm25_only_10 | -0.023567 | -0.036190 | -0.011703 | 0.007199 |
| fiqa | dense_only_10 | 0.002196 | -0.005154 | 0.009301 | 1.000000 |
| fiqa | rrf_two_10 | -0.012580 | -0.024350 | -0.001440 | 0.820618 |
| fiqa | no_similarity_20 | -0.006672 | -0.012606 | -0.001168 | 0.582342 |
| fiqa | no_rrf_20 | -0.019496 | -0.036803 | -0.002455 | 0.740926 |
| fiqa | no_forced_anchors_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| fiqa | bm25_only_20 | -0.009246 | -0.016473 | -0.002720 | 0.251575 |
| fiqa | dense_only_20 | 0.004293 | -0.001463 | 0.009971 | 1.000000 |
| fiqa | rrf_two_20 | -0.006692 | -0.014254 | 0.000234 | 1.000000 |
| fiqa | no_similarity_50 | -0.003161 | -0.009141 | 0.001768 | 1.000000 |
| fiqa | no_rrf_50 | -0.002492 | -0.012355 | 0.006773 | 1.000000 |
| fiqa | no_forced_anchors_50 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| fiqa | bm25_only_50 | 0.002028 | -0.000704 | 0.005043 | 1.000000 |
| fiqa | dense_only_50 | -0.001140 | -0.006506 | 0.003133 | 1.000000 |
| fiqa | rrf_two_50 | -0.002456 | -0.008402 | 0.002460 | 1.000000 |

Các contrast component đạt Holm<0,05 trong family đủ36:

| dataset | method | difference | ci95_low | ci95_high | holm_p |
| --- | --- | --- | --- | --- | --- |
| fiqa | no_similarity_10 | -0.010292 | -0.016896 | -0.004173 | 0.041996 |
| fiqa | bm25_only_10 | -0.023567 | -0.036190 | -0.011703 | 0.007199 |

Độ lệch ablation là biến thể−Anchor đầy đủ. Sáu biến thể giữ nguyên: bỏ similarity, bỏ RRF, bỏ ép anchor, BM25-only, Dense-only, hai anchor RRF. Không tune trọng số/threshold, không thêm biến thể theo DEV. Trong Anchor không có diversity penalty/coverage update/agreement bonus riêng để ablate.

Anchor dùng hấp dẫn similarity tới1–2 seed bắt buộc và điểm0,5RRF+0,5cosine cố định. Khi K đổi, số ứng viên ngoài Prefix và tài liệu bị thay thế đổi; CE sau selection còn có thể thay Top10 ngay khi vẫn giữ relevant document. Việc Anchor tốt hơn ở một K nhưng kém ở K khác phải đọc cùng judged-relevant gains/losses, overlap và pool Recall@100; không quy thành nguyên nhân chung chỉ từ tương quan. Không đổi quality khi bỏ ép seed không có nghĩa phần similarity theo seed là vô dụng. Unjudged không đồng nghĩa irrelevant.

Riêng FiQA K10, bỏ similarity giảm0,010292 (Holm≈0,0420), dùng BM25-only giảm0,023567 (Holm≈0,00720): có bằng chứng trong ablation đã khóa về giá trị similarity và việc giữ thêm Dense anchor so BM25-only. Bỏ ép seed giảm point0,007409 nhưng Holm≈0,4059; chưa tách được đóng góp bắt buộc membership với độ chắc chắn tương tự. Bỏ RRF có point âm nhưng không qua Holm family36. Ở K20/K50, bỏ ép seed không đổi quality trong cả hai dataset. Những kết quả này là tác động có kiểm soát trong protocol/cache đang xét, không phải quy luật nhân quả phổ quát.

Dense-only K20 đạt point FiQA khoảng0,395478, cao hơn main Anchor20; đây là maximum mô tả trong ablation đã định trước, không phải selector mới được chọn/tune trên DEV. Chênh Dense-only−Anchor20≈0,004293, CI chứa0 và Holm=1. Không thay cấu hình cố định bằng biến thể này.

File ablation_diagnostics.csv có overlap Anchor, nhóm query thắng/thua/hòa, đặc trưng agreement/disagreement trên **pool được giữ lại**, phân bố RRF, replacement và các quartile mô tả. Các nhóm bổ sung đều ghi EXPLORATORY; không thử/tune rule hoặc threshold từ chúng. NPZ giữ query-level delta, selected IDs theo chỉ số pool, random repetitions và feature/timing cần tái lập. Không gán causal explanation vượt controlled ablation.

## So sánh TRAIN lịch sử và held-out

| dataset | split | prefix10 | anchor10 | prefix20 | anchor20 | prefix50 | anchor50 | Full100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | TRAIN | 0.697392 | 0.710312 | 0.701892 | 0.707426 | 0.701592 | 0.703620 | 0.698007 |
| scifact | VALIDATION | 0.736721 | 0.746526 | 0.754349 | 0.748523 | 0.741529 | 0.744757 | 0.739559 |
| fiqa | TRAIN | 0.348333 | 0.363534 | 0.366106 | 0.372945 | 0.367307 | 0.367992 | 0.364056 |
| fiqa | DEV | 0.358612 | 0.385578 | 0.381730 | 0.391185 | 0.380018 | 0.383180 | 0.373388 |

Coverage TRAIN lịch sử cũng có trong metrics.csv. R1/F2F3 không có campaign lexical PACE-EF/Random tương ứng: các ô lịch sử đó NOT_EVALUATED, không thay thuật toán khác vào. PACE hiện tại dùng helper lexical BM25/greedy đúng dự án, khác PACE paper về representation/soft refinement/pressure budgeting. SAGE fixed-K trùng Prefix nên không được tính như selector độc lập.

TRAIN và VALIDATION/DEV có query khác nhau, chỉ so sánh mô tả, không kiểm định paired giữa split. Learned Router cũ không vượt gate TRAIN-only, nhưng F5 không có phép so sánh held-out paired giữa router và Anchor. Không kết luận selector xác định luôn hơn learned routing, cũng không gọi hai phép đánh giá riêng từng dataset là cross-domain transfer.

## Overhead, inference thực và tài nguyên

| dataset | selection_mean_ms | selection_p50_ms | selection_p95_ms |
| --- | --- | --- | --- |
| scifact | 3.448422 | 2.880367 | 7.237535 |
| fiqa | 4.352506 | 3.554317 | 9.519333 |

Đơn vị ms/query. Một CPU/BLAS thread,1 warmup+3 repeats/query. Anchor/Coverage tính lookup vector cache, re-L2 float64, cosine100×100 và full ordering dùng chung K. PACE gồm lexical candidate factors và greedy ordering100; corpus lexical statistics là chuẩn bị một lần, không retrieval mới. Random timing là bundle5 seed. Adapter ablation có thêm validation bằng original selector, không coi chênh thời gian là chi phí thuần của phép tính bị bỏ.

Overhead SciFact được giữ từ lần F5 trước; FiQA được đo lần này trên cùng scope nhưng tài nguyên/tải máy có thể khác. Không trình bày chúng như benchmark hardware cross-dataset có kiểm soát. Mọi metric dùng CE cache:0 retrieval mới,0 embedding inference,0 CE inference local,0 training. Đã xác minh50.000 score mapping hoàn tất nhưng output không lưu per-batch GPU counter/timing, nên không bịa số call hay latency GPU. Không đo E2E hoặc monetary cost; runtime replay không phải inference latency.

Runtime tới lúc hoàn tất số học: 718.30s. RAM process: `{"available_bytes": 764002304, "peak_working_set_bytes": 178606080, "rss_at_analysis_end_bytes": 63062016}`. Thời gian toàn workflow, tests, preservation, file count/bytes cuối được ghi manifest sau kiểm tra cuối. Mọi file F5 cũ và download giữ nguyên.14 deliverable nghiên cứu mới đặt trong final/, không sinh model weights, training checkpoints, bản sao cache/archive, file từng query hay PDF trùng.

## Quyết định nghiên cứu, F6 và luận văn

**B_ADAPTED_BASELINE_WITH_EMPIRICAL_VALUE**. Giữ Anchor là experimental alternative; chưa có cơ sở chọn làm selector trung tâm/default hoặc tự động tích hợp Agentic PoolAdapt. Giữ Fixed Prefix làm default reference ổn định, không đổi production. Có thể nghiên cứu tiếp với câu hỏi hẹp nhưng chưa bắt đầu F6. Protocol khóa alpha/delta/family, không có ánh xạ số học A–D; mã khuyến nghị là tổng hợp bằng chứng định tính có giới hạn, không phải nới gate sau khi thấy outcome. Gate Learned Router trước đây không bị thay đổi.

Hai operating point FiQA K10/K20 có bằng chứng cải thiện đủ để biện minh **một thử nghiệm F6 tích hợp có kiểm soát**, với protocol và ủy quyền riêng, đo E2E/overhead/chi phí thực và khả năng khôi phục default. Điều này không phải phép bật production, không tự đổi default và không mở lại tối ưu Learned Router; phiên này dừng F5.

Mã Anchor vẫn ở strategies.py:44–56; epsilon1e-8, trọng số0,5/0,5, clip cosine, deduplicate source seeds, ép seed, tie RRF/ID và K giữ nguyên. PACE đóng góp motivation frontloading/coverage; SAGE đóng góp framing adaptive budget cũ; Retrieval-Router đóng góp inspiration routing/supervision trước đây. Tổ hợp forced seed của dự án không tự chứng minh novelty. N100 chưa chứng minh scalability lớn hơn; selector fixed-K không phải adaptive K hay quyết định agentic.

Phát biểu seminar phù hợp: hiện thực hóa và đánh giá có thể tái lập việc chọn tập con theo candidate pool dưới ngân sách CE, ghi rõ ý tưởng kế thừa, kỹ thuật hiện thực và những chỗ kết quả không khái quát. Chương4 mô tả thuật toán/giao thức/provenance/leakage controls; Chương5 tách TRAIN thăm dò, SciFact đã lộ, FiQA DEV, uncertainty và failure. Không claim faithful PACE reproduction, superiority phổ quát, quality equivalence, tiết kiệm GPU/tiền thực, novelty coverage chuẩn hoặc agentic gains đã chứng minh.

Tái lập bằng môi trường .f4-env và module f5_complete với baseline thư mục tạm của lần chạy; source/input/output SHA và lệnh kiểm thử ở manifest. Dừng sau F5; không commit/push/deploy, không đổi Improvement2/3, Studio hoặc policy.


F5 final verification: 94 tests passed; 34485 historical paths checked, 113 source hashes and22 original F5 output hashes unchanged. Git HEAD/branch/index and pre-existing work preserved. 16 newly created permanent files:14 research deliverables and2 consolidated source/test modules. Exact bytes/checksums in manifest. No new inference/training/cloud/TEST access; stop F5.
