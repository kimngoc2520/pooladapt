# F6 — Tích hợp agentic có kiểm soát và dọn Improvement 3

**Kết luận:** tích hợp đúng nhưng không thiết lập lợi ích bổ sung của Agentic Anchor. Fixed Anchor-20 trên FiQA đạt nDCG .391185/20 pairs, cao hơn Agentic cap50 (.383948/44.98 pairs) và cap100 (.382276/51.86 pairs). SciFact Fixed Prefix-20 đạt .754349/20 pairs, cao hơn Agentic Anchor cap50 (.746250/41.728 pairs) và cap100 (.745190/47.346 pairs). Các operating point adaptive50/100 bị static baseline chi phối theo point estimates. Cap20 adaptive bằng fixed20 theo construction. Không B contrast nào đạt quy tắc hỗ trợ đã đóng băng.

FiQA Fixed Anchor-10 tiếp tục có giá trị thăm dò: delta +.026966 so Prefix10, CI95% [.016571,.038087], Holm12=.001200. Anchor20 có p Holm12=.059394 trong F6, khác family4 của F5 (.016198); không nới family/alpha hậu nghiệm. Secondary FiQA Agentic Anchor100 hơn Full100 +.008888 (CI [.004783,.013139], Holm18=.001800), nhưng vẫn kém Fixed Anchor20 và dùng nhiều pairs hơn. Không biến so sánh thuận lợi với Full100 thành claim lợi ích adaptive.

F6 là kiểm tra kỹ thuật và replay thăm dò có kiểm soát trên cohort đã được dùng ở F5: SciFact VALIDATION 162 truy vấn và FiQA DEV 500 truy vấn. Không phải xác nhận độc lập, đánh giá TEST hay bằng chứng production. Tách biệt thành công tích hợp với ưu thế khoa học. Không huấn luyện, không truy hồi/embedding/CE inference mới, không gọi nhà cung cấp, Kaggle hoặc Modal; không deploy/commit/push.

## Thiết kế đóng băng và quy tắc diễn giải

`config.json` được đóng băng trước outcome F6; SHA256 `e6ece7a1d21862c417495991e4f61b0078500eae90bf62c974103712c5a4bc91`. Fixed K=10/20/50; adaptive cap=20/50/100. Primary A: Anchor−Prefix tại cùng K (6); primary B: Anchor Agentic−Prefix Agentic tại cùng cap (6). Holm chung 12. Secondary: adaptive−fixed cùng cap (12) và tương tác selection×budget (6), Holm chung 18. nDCG@10 chính; Recall@10/MRR@10 phụ. Bootstrap paired và sign-randomization 10.000 lần, seed5401, p có +1, CI percentile95%, alpha=.05, điểm khác biệt thực tiễn .005. Không có margin noninferiority được biện minh; nonsignificance không chứng minh bảo toàn chất lượng. A tái sử dụng bằng chứng F5 trên cùng cohort; p Holm F6 có family12, không thay đổi p Holm family4 lịch sử của F5.

Matched-work theo từng truy vấn là kiểm tra cùng ID/cùng CE score phải có cùng ranking, không phải chính sách triển khai hay bằng chứng adaptive tăng chất lượng. Không có matched-mean policy khả thi được đóng băng trước đó; không nội suy/chọn K sau khi nhìn kết quả. Cùng cap, cùng realized work, cùng mean work, cùng latency và cùng tiền là các điều kiện khác nhau.

## Audit baseline và ranh giới đóng góp

- **PACE-EF: IMPLEMENTED_AND_VERIFIED, research-only adaptation.** [evidence_frontload](../../../src/baselines/pace_ef.py:60), `marginal_contribution`:48, `evidence_coverage`:35; [pace_order](../../../src/evaluation/phase2_inputs.py:49). Greedy lexical coverage `F(S)=sum_t IDF(t) max_{i in S} rho_i BM25_i(t)`, rho min-max RRF với epsilon1e-8, cập nhật maxima sau mỗi chọn, tie tolerance1e-12 rồi RRF/ID. Cần query tokens, title+text, corpus IDF/avgdl (k1=1.5,b=.75); không cần cosine ứng viên. Full greedy ordering rồi lấy K. Tái sử dụng selections/metrics F5 đã kiểm chứng tại K10/20/50 cho cả hai cohort; không dựng lại BM25 index hay tính lại PACE. Chưa có adapter live PACE chuẩn hóa telemetry trong API; khả dụng ở Dashboard bằng aggregate F6. Khác PACE gốc: BM25 thay SPLADE, không soft-anchor relevance refinement hoặc pressure-adaptive budgeting; không gọi là tái lập paper.
- **SAGE-adapted: IMPLEMENTED_PARTIALLY; BLOCKED_BY_RESOURCES cho F6.** [select_budget](../../../src/baselines/sage_slo.py:46), `select_sage_slo`:51, `model_logits`:69; [build_model/main](../../../experiments/run_sage_slo.py:20). Có RandomForest budget-classification trên features retrieval, temperature/budget-bias rồi lấy Prefix; không phải chỉ tên trong tài liệu. `results/phase2/09_sage_slo/sage_slo_sanity.json` ghi sanity trên 162 VALIDATION, T=1, lambda0 cho mean K10; không phải operating point matched-budget cuối cùng. Thiếu mô hình SLO đã được chấp nhận/đủ provenance tương thích F6, latency estimator/deadline action model, queue/resource telemetry và giao thức hiệu chỉnh. Không load model pickle, không train, không bịa SAGE bằng threshold, không tạo metric F6 giả. Fixed-K SAGE chỉ trùng Prefix, không thêm baseline độc lập. Trạng thái unavailable được đưa vào registry/Dashboard kèm lý do.
- **Anchor: adapted deterministic selector của dự án, không có claim novelty.** [canonical order](../../../improvement/pooladapt_router/src/strategies.py:26), nhánh Anchor:44. Ép các source-leading BM25/Dense anchors (dedup, sort RRF/ID); `score=.5*minmax(RRF)+.5*mean(clip(cosine_to_anchors,0,1))`; anchors trước, phần còn lại giảm score rồi RRF/ID. Chọn prefix K của một ordering duy nhất nên nested. Không có cập nhật coverage/diversity theo S, không học trọng số, không chọn ablation Dense-only hậu nghiệm. Adapter dùng đúng canonical implementation và float64 re-L2+cosine NxN như F5; chưa tối ưu sang Nx2. Missing source rank dùng fallback RRF đầu tiên đúng F5; không coi đó là anchor thực sự bị tìm lại ngoài pool.
- **Coverage** trong Router là weighted facility-location greedy, khác static Anchor và lexical PACE-EF; không cần thêm lại vào 2×2 chính F6. **S0/S1** giữ fixed Prefix/Full; **S3** giữ luồng cũ, UNKNOWN có thể dùng hết cap; **S2/S4** vẫn disabled. **AUTO_STABILITY** là controller chính tái dùng; **AUTO Pool-aware** là comparator lịch sử (overlap TRAIN threshold .17647058823529413, một/hai stable transitions), không đổi thành chính sách mới.
- Attribution: Retrieval-Router cung cấp bối cảnh nghiên cứu multi-arm/offline quality-cost learning cho các phase Router cũ; không có Qwen/LoRA/training Router trong F6. PACE cung cấp evidence-frontloading/coverage framing; SAGE cung cấp feature-conditioned budget/SLO framing cho baseline cũ. PoolAdapt gốc: module selector trước CE và kiến trúc RAG phân tầng; Improvement3: state machine, ledger/cache/evidence/API. F6 đóng góp tích hợp có kiểm soát, adapter canonical, sequential revelation và đánh giá 2×2; không phải thuật toán Anchor mới, không phải LLM planning. Xem audit F5 [anchor_mechanism_audit.md](../../../improvement/pooladapt_router/docs/anchor_mechanism_audit.md) để đối chiếu paper và giới hạn nguồn.

## Tài nguyên tái dùng và provenance

SciFact: pool100×162, 16.200 CE mappings; corpus embeddings 5.183×384. FiQA: pool100×500 từ ZIP F5, 50.000 CE scores; corpus embeddings 57.638×384; 500 query embeddings có sẵn được kiểm tra nhưng selector không cần đọc semantic query vector. FiQA TRAIN5500/550000 chỉ là inventory nguồn có sẵn, không cần nạp vào F6. F5 frozen IDs, ZIP checksum/CRC, checkpoint read-only, manifests, corpus/order/model/preprocessing, finite/unit vectors và alignment CE đều được kiểm lại. Không trộn cache hai dataset, không giả định CPU/GPU bitwise-equivalent; SciFact CE historical observed digest không phải checksum gốc được ký. CE raw logits/tie-order theo F5; nDCG dùng linear gain. Full100 là reference, không phải quality oracle.

SciFact AUTO dùng overlap nguồn lịch sử. 500/500 pool FiQA chứa đủ source Top20 BM25 và Dense nên overlap Top20 chính xác có thể khôi phục; không dùng retained-overlap xấp xỉ thay full-source overlap. Full source Top100 lists không được export nên không tái xác minh raw retrieval. Model/preprocessing/provenance chi tiết ở manifest F5 được tham chiếu/hash trong manifest F6; không xem telemetry GPU từng batch là đã đo. SciFact VALIDATION đã có lịch sử exposure; FiQA DEV được dùng ở F5, nên F6 cả hai đều exploratory.

## Luồng quyết định và tính đúng kỹ thuật

Một lần retrieve pool → kiểm tra ranks/IDs/schema → tính Anchor ordering một lần từ corpus vectors có sẵn → chọn 10 ID chưa score → charge budget và lookup đúng score đã chọn → cập nhật ranking → gọi **cùng** `AutoStoppingPolicy(stability_only=True)` → dừng sau một Top10 transition không đổi hoặc đúng boundary/cap. Minimum stop do stability là depth20, initial/block10, không thêm threshold. Trước khi chọn, `HistoricalScores.SelectedOnly.get` cấm đọc score tương lai; preview chỉ trả số attempt=0 vì đã xác minh coverage cache. Không có qrels/CE score trong selector; evaluator qrels chỉ nhận ranking kết quả. Những ID đã score không bị dispatch lần nữa. `query_results.npz` giữ selected indices, round ends, stable counts, stop reasons, ranking indices, logical/unique/physical/cache-hit ledgers và semantic trace digest.

UNKNOWN vẫn dẫn tới abstention và không gọi generator. Ranking stability không phải factual sufficiency. Tất cả backend trials tại benchmark đều abstain đúng thiết kế; chất lượng ở đây là retrieval ranking, không phải chất lượng answer. HMAC/request IDs khiến trace digest không tái lập bitwise; selections, round boundaries, reasons và metrics phải tái lập. Phiên bản code thực thi trước bổ sung trace identity/report metadata được giữ trong `provenance_sources.zip:executed_f6/`, cùng checksum. Metadata cuối sửa source commit/selector identity cho API mới; không đổi selector, controller, outcomes hoặc ngưỡng.

## Kết quả số theo dataset

`logical_pairs` là mean công việc logic; physical attempts=0 trong replay. `early_stop_rate` chỉ tính stable **trước cap**; `stability_stop_rate` gồm stable ngay tại cap. `budget_exhaustion_rate` là depth==cap, khác stop-reason budget vì controller kiểm tra stability trước budget. PACE là F5 cache-reference, không chạy lại engine và không có abstention/round telemetry mới.

### SCIFACT VALIDATION (162)

| method | ndcg_at_10 | recall_at_10 | mrr_at_10 | logical_pairs | rounds | early_stop_rate | budget_exhaustion_rate | pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prefix_10 | 0.736721 | 0.859568 | 0.699973 | 10.000000 | 1.000000 | N/A | N/A | False |
| prefix_20 | 0.754349 | 0.881173 | 0.719444 | 20.000000 | 1.000000 | N/A | N/A | True |
| prefix_50 | 0.741529 | 0.865741 | 0.708049 | 50.000000 | 1.000000 | N/A | N/A | False |
| anchor_10 | 0.746526 | 0.861111 | 0.714830 | 10.000000 | 1.000000 | N/A | N/A | False |
| anchor_20 | 0.748523 | 0.868827 | 0.715415 | 20.000000 | 1.000000 | N/A | N/A | False |
| anchor_50 | 0.744757 | 0.865741 | 0.712311 | 50.000000 | 1.000000 | N/A | N/A | False |
| prefix_agentic_20 | 0.754349 | 0.881173 | 0.719444 | 20.000000 | 2.000000 | 0.000000 | 1.000000 | True |
| prefix_agentic_50 | 0.742281 | 0.865741 | 0.708255 | 42.469136 | 4.246914 | 0.487654 | 0.512346 | False |
| prefix_agentic_100 | 0.741681 | 0.865741 | 0.707594 | 47.222222 | 4.722222 | 1.000000 | 0.000000 | False |
| anchor_agentic_20 | 0.748523 | 0.868827 | 0.715415 | 20.000000 | 2.000000 | 0.000000 | 1.000000 | False |
| anchor_agentic_50 | 0.746250 | 0.865741 | 0.713546 | 41.728395 | 4.172840 | 0.543210 | 0.456790 | False |
| anchor_agentic_100 | 0.745190 | 0.865741 | 0.712260 | 47.345679 | 4.734568 | 0.981481 | 0.018519 | False |
| auto_pool_20 | 0.754349 | 0.881173 | 0.719444 | 20.000000 | 2.000000 | 0.000000 | 1.000000 | True |
| auto_pool_50 | 0.741597 | 0.865741 | 0.708049 | 43.950617 | 4.395062 | 0.376543 | 0.623457 | False |
| auto_pool_100 | 0.740655 | 0.865741 | 0.707045 | 56.543210 | 5.654321 | 0.932099 | 0.067901 | False |
| pace_10 | 0.751299 | 0.873457 | 0.714847 | 10.000000 | N/A | N/A | N/A | True |
| pace_20 | 0.751318 | 0.875000 | 0.717473 | 20.000000 | N/A | N/A | N/A | False |
| pace_50 | 0.741529 | 0.865741 | 0.708049 | 50.000000 | N/A | N/A | N/A | False |
| skip | 0.731676 | 0.859568 | 0.693509 | 0.000000 | N/A | N/A | N/A | True |
| full_100 | 0.739559 | 0.865741 | 0.705796 | 100.000000 | 1.000000 | N/A | N/A | False |

### FIQA DEV (500)

| method | ndcg_at_10 | recall_at_10 | mrr_at_10 | logical_pairs | rounds | early_stop_rate | budget_exhaustion_rate | pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prefix_10 | 0.358612 | 0.406037 | 0.444094 | 10.000000 | 1.000000 | N/A | N/A | False |
| prefix_20 | 0.381730 | 0.456475 | 0.453817 | 20.000000 | 1.000000 | N/A | N/A | False |
| prefix_50 | 0.380018 | 0.463366 | 0.451992 | 50.000000 | 1.000000 | N/A | N/A | False |
| anchor_10 | 0.385578 | 0.446583 | 0.466933 | 10.000000 | 1.000000 | N/A | N/A | True |
| anchor_20 | 0.391185 | 0.469642 | 0.463583 | 20.000000 | 1.000000 | N/A | N/A | True |
| anchor_50 | 0.383180 | 0.465911 | 0.453825 | 50.000000 | 1.000000 | N/A | N/A | False |
| prefix_agentic_20 | 0.381730 | 0.456475 | 0.453817 | 20.000000 | 2.000000 | 0.000000 | 1.000000 | False |
| prefix_agentic_50 | 0.380324 | 0.459922 | 0.453542 | 45.180000 | 4.518000 | 0.368000 | 0.632000 | False |
| prefix_agentic_100 | 0.381403 | 0.461274 | 0.453120 | 51.500000 | 5.150000 | 0.988000 | 0.012000 | False |
| anchor_agentic_20 | 0.391185 | 0.469642 | 0.463583 | 20.000000 | 2.000000 | 0.000000 | 1.000000 | True |
| anchor_agentic_50 | 0.383948 | 0.464678 | 0.454239 | 44.980000 | 4.498000 | 0.380000 | 0.620000 | False |
| anchor_agentic_100 | 0.382276 | 0.461878 | 0.452327 | 51.860000 | 5.186000 | 0.990000 | 0.010000 | False |
| auto_pool_20 | 0.381730 | 0.456475 | 0.453817 | 20.000000 | 2.000000 | 0.000000 | 1.000000 | False |
| auto_pool_50 | 0.380866 | 0.464366 | 0.452431 | 48.400000 | 4.840000 | 0.124000 | 0.876000 | False |
| auto_pool_100 | 0.379449 | 0.461074 | 0.450248 | 69.800000 | 6.980000 | 0.808000 | 0.192000 | False |
| pace_10 | 0.357325 | 0.405593 | 0.446213 | 10.000000 | N/A | N/A | N/A | False |
| pace_20 | 0.380947 | 0.456720 | 0.453451 | 20.000000 | N/A | N/A | N/A | False |
| pace_50 | 0.380018 | 0.463366 | 0.451992 | 50.000000 | N/A | N/A | N/A | False |
| skip | 0.336696 | 0.406037 | 0.409712 | 0.000000 | N/A | N/A | N/A | True |
| full_100 | 0.373388 | 0.447222 | 0.446437 | 100.000000 | 1.000000 | N/A | N/A | False |

## Kiểm định paired và ý nghĩa thực tiễn

| dataset | contrast | left | right | difference | ci95_low | ci95_high | holm_p | wins | ties | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | A_equal_fixed_K | anchor_10 | prefix_10 | 0.009805 | -0.007834 | 0.030012 | 1.000000 | 9.000000 | 145.000000 | 8.000000 |
| scifact | A_equal_fixed_K | anchor_20 | prefix_20 | -0.005826 | -0.015940 | 0.000823 | 1.000000 | 5.000000 | 152.000000 | 5.000000 |
| scifact | A_equal_fixed_K | anchor_50 | prefix_50 | 0.003228 | 0.000000 | 0.008875 | 1.000000 | 3.000000 | 159.000000 | 0.000000 |
| scifact | B_equal_maximum_cap | anchor_agentic_20 | prefix_agentic_20 | -0.005826 | -0.015940 | 0.000823 | 1.000000 | 5.000000 | 152.000000 | 5.000000 |
| scifact | B_equal_maximum_cap | anchor_agentic_50 | prefix_agentic_50 | 0.003968 | 0.000074 | 0.009927 | 1.000000 | 4.000000 | 157.000000 | 1.000000 |
| scifact | B_equal_maximum_cap | anchor_agentic_100 | prefix_agentic_100 | 0.003509 | -0.000178 | 0.009365 | 1.000000 | 3.000000 | 157.000000 | 2.000000 |
| fiqa | A_equal_fixed_K | anchor_10 | prefix_10 | 0.026966 | 0.016571 | 0.038087 | 0.001200 | 66.000000 | 398.000000 | 36.000000 |
| fiqa | A_equal_fixed_K | anchor_20 | prefix_20 | 0.009455 | 0.002892 | 0.016560 | 0.059394 | 54.000000 | 405.000000 | 41.000000 |
| fiqa | A_equal_fixed_K | anchor_50 | prefix_50 | 0.003161 | -0.001768 | 0.009141 | 1.000000 | 31.000000 | 446.000000 | 23.000000 |
| fiqa | B_equal_maximum_cap | anchor_agentic_20 | prefix_agentic_20 | 0.009455 | 0.002892 | 0.016560 | 0.059394 | 54.000000 | 405.000000 | 41.000000 |
| fiqa | B_equal_maximum_cap | anchor_agentic_50 | prefix_agentic_50 | 0.003624 | -0.002029 | 0.009992 | 1.000000 | 42.000000 | 431.000000 | 27.000000 |
| fiqa | B_equal_maximum_cap | anchor_agentic_100 | prefix_agentic_100 | 0.000872 | -0.003803 | 0.005654 | 1.000000 | 35.000000 | 435.000000 | 30.000000 |

Secondary equal-cap và tương tác (không phải matched realized work):

| dataset | contrast | left | right | difference | ci95_low | ci95_high | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | adaptive_minus_fixed_equal_cap | anchor_agentic_20 | anchor_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| scifact | adaptive_minus_fixed_equal_cap | prefix_agentic_20 | prefix_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| scifact | selection_budget_interaction | anchor_agentic_20 | prefix_agentic_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| scifact | adaptive_minus_fixed_equal_cap | anchor_agentic_50 | anchor_50 | 0.001493 | 0.000000 | 0.003671 | 1.000000 |
| scifact | adaptive_minus_fixed_equal_cap | prefix_agentic_50 | prefix_50 | 0.000752 | 0.000000 | 0.001982 | 1.000000 |
| scifact | selection_budget_interaction | anchor_agentic_50 | prefix_agentic_50 | 0.000741 | -0.000203 | 0.002425 | 1.000000 |
| scifact | adaptive_minus_fixed_equal_cap | anchor_agentic_100 | full_100 | 0.005631 | 0.001249 | 0.011796 | 0.497550 |
| scifact | adaptive_minus_fixed_equal_cap | prefix_agentic_100 | full_100 | 0.002122 | 0.000377 | 0.004454 | 0.497550 |
| scifact | selection_budget_interaction | anchor_agentic_100 | prefix_agentic_100 | 0.003509 | -0.000178 | 0.009365 | 1.000000 |
| fiqa | adaptive_minus_fixed_equal_cap | anchor_agentic_20 | anchor_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| fiqa | adaptive_minus_fixed_equal_cap | prefix_agentic_20 | prefix_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| fiqa | selection_budget_interaction | anchor_agentic_20 | prefix_agentic_20 | 0.000000 | 0.000000 | 0.000000 | 1.000000 |
| fiqa | adaptive_minus_fixed_equal_cap | anchor_agentic_50 | anchor_50 | 0.000769 | -0.001990 | 0.003309 | 1.000000 |
| fiqa | adaptive_minus_fixed_equal_cap | prefix_agentic_50 | prefix_50 | 0.000306 | -0.002307 | 0.002798 | 1.000000 |
| fiqa | selection_budget_interaction | anchor_agentic_50 | prefix_agentic_50 | 0.000463 | -0.003115 | 0.004027 | 1.000000 |
| fiqa | adaptive_minus_fixed_equal_cap | anchor_agentic_100 | full_100 | 0.008888 | 0.004783 | 0.013139 | 0.001800 |
| fiqa | adaptive_minus_fixed_equal_cap | prefix_agentic_100 | full_100 | 0.008015 | 0.002759 | 0.013336 | 0.054395 |
| fiqa | selection_budget_interaction | anchor_agentic_100 | prefix_agentic_100 | 0.000872 | -0.003803 | 0.005654 | 1.000000 |

## Công việc, overhead, reliability và failure cases

| dataset | method | logical_pairs | selection_mean_ms | selection_p50_ms | selection_p95_ms | policy_mean_ms | policy_p50_ms | policy_p95_ms | timing_scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | prefix_20 | 20.000000 | 6.839506 | 0.000000 | 16.000000 | 0.098765 | 0.000000 | 0.000000 | F6_CPU_cache_replay |
| scifact | anchor_20 | 20.000000 | 11.308642 | 15.000000 | 32.000000 | 0.191358 | 0.000000 | 0.000000 | F6_CPU_cache_replay |
| scifact | prefix_agentic_100 | 47.222222 | 21.956790 | 16.000000 | 47.950000 | 1.839506 | 0.000000 | 16.000000 | F6_CPU_cache_replay |
| scifact | anchor_agentic_100 | 47.345679 | 27.685185 | 30.000000 | 63.950000 | 3.462963 | 0.000000 | 16.000000 | F6_CPU_cache_replay |
| scifact | pace_20 | 20.000000 | 109.302319 | 98.369467 | 202.442573 | N/A | N/A | N/A | historical_F5_CPU |
| fiqa | prefix_20 | 20.000000 | 6.228000 | 0.000000 | 16.000000 | 0.060000 | 0.000000 | 0.000000 | F6_CPU_cache_replay |
| fiqa | anchor_20 | 20.000000 | 10.324000 | 15.000000 | 31.000000 | 0.282000 | 0.000000 | 0.000000 | F6_CPU_cache_replay |
| fiqa | prefix_agentic_100 | 51.500000 | 24.864000 | 16.000000 | 62.000000 | 2.386000 | 0.000000 | 16.000000 | F6_CPU_cache_replay |
| fiqa | anchor_agentic_100 | 51.860000 | 29.038000 | 31.000000 | 63.000000 | 3.378000 | 0.000000 | 16.000000 | F6_CPU_cache_replay |
| fiqa | pace_20 | 20.000000 | 116.671230 | 97.239467 | 225.328923 | N/A | N/A | N/A | historical_F5_CPU |

CPU selector/policy wall time dùng một BLAS thread; không phải GPU/online/E2E latency. PACE timing giữ nhãn historical_F5_CPU và khác thời điểm/method; không dùng để suy ra speedup production. CE-attempts/successful physical pairs mới bằng0, cache hits bằng logical pairs ở các method dùng CE. GPU latency và actual money: NOT_MEASURED. Không đủ dữ liệu kết luận overhead tương xứng với CE tiết kiệm; không suy ra USD từ pair reduction. Không có lỗi budget/selection/trace/missing-ranking/duplicate-dispatch trên cohort hoàn chỉnh. Edge cases thất bại có kiểm soát được test riêng; không được tính là lỗi benchmark.

**Giới hạn timer quan trọng:** engine hiện hữu dùng `time.monotonic/GetTickCount64`, resolution 15.625 ms trên máy này. Vì vậy P50/mean có lượng tử hóa và số0 không có nghĩa là không tốn thời gian. Replay theo thứ tự cố định có thể chịu cold pages/import và hiệu ứng thứ tự ở nhánh Anchor10 đầu tiên; các thành phần này chưa được tách hoặc cân bằng. Ví dụ mean selection FiQA Anchor10 153.788 ms và Anchor20 10.324 ms không phải bằng chứng K10 chậm hơn K20 về thuật toán. Các timing F6 chỉ là wall time thăm dò; không dùng xếp hạng kernel hoặc đặt SLO. F5 PACE dùng counter độ phân giải cao ở thời điểm khác. Cần profile prewarmed/counterbalanced với perf_counter trong giao thức engineering riêng; không đổi hay chạy lại outcome F6 để có số đẹp hơn.

**Boundary API:** replay F6 dùng10 rounds/24 actions để hỗ trợ cap100; server defaults hiện hữu vẫn5 rounds/20 actions. API có thể dừng vì round/action limit trước cap100 nếu owner chưa cấu hình controller limits phù hợp. Không tự nâng server caps, không coi limit client là quyền vượt giới hạn server.

| dataset | query_id | anchor_depth | prefix_depth | ndcg_delta |
| --- | --- | --- | --- | --- |
| scifact | 1364 | 80 | 70 | -0.017868 |
| scifact | 89 | 40 | 30 | -0.010956 |
| scifact | 40 | 40 | 40 | 0.000000 |
| fiqa | 9752 | 60 | 30 | -0.375949 |
| fiqa | 9408 | 60 | 50 | -0.289065 |
| fiqa | 3171 | 50 | 40 | -0.289065 |

Các ca delta âm chỉ minh họa thất bại, không dùng tìm rule hay gán nguyên nhân. Khác selection và realized budget cùng thay đổi; cần ablation/thiết kế mới để kết luận cơ chế nhân quả.

## Quyết định độc lập và giới hạn

- scifact: B equal-cap đạt quy tắc hỗ trợ thăm dò tại không operating point nào. Static dominance của adaptive: `{"prefix_agentic_20": [], "prefix_agentic_50": ["prefix_20", "anchor_10", "anchor_20", "pace_10", "pace_20"], "prefix_agentic_100": ["prefix_20", "anchor_10", "anchor_20", "pace_10", "pace_20"], "anchor_agentic_20": ["prefix_20", "pace_10", "pace_20"], "anchor_agentic_50": ["prefix_20", "anchor_10", "anchor_20", "pace_10", "pace_20"], "anchor_agentic_100": ["prefix_20", "anchor_10", "anchor_20", "pace_10", "pace_20"]}`. Đây là dominance theo point estimates, không phải kiểm định stochastic dominance.
- fiqa: B equal-cap đạt quy tắc hỗ trợ thăm dò tại không operating point nào. Static dominance của adaptive: `{"prefix_agentic_20": ["anchor_10", "anchor_20"], "prefix_agentic_50": ["prefix_20", "anchor_10", "anchor_20", "pace_20"], "prefix_agentic_100": ["prefix_20", "anchor_10", "anchor_20", "anchor_50"], "anchor_agentic_20": [], "anchor_agentic_50": ["anchor_10", "anchor_20"], "anchor_agentic_100": ["anchor_10", "anchor_20", "anchor_50"]}`. Đây là dominance theo point estimates, không phải kiểm định stochastic dominance.

- Correctness Anchor: SUPPORTED_FOR_CONTROLLED_INTEGRATION nếu toàn bộ parity/ledger/trace/tests trong manifest PASS. Value FiQA/SciFact vẫn dataset-dependent; không nâng thành ưu thế phổ quát hoặc claim novelty.
- Adaptive budgeting: EXPERIMENTAL_ONLY. B kiểm tra Anchor trong cùng controller/cap; không tự chứng minh controller tốt hơn Fixed Anchor. Tương tác và secondary phải đọc cùng realized cost. Không có quality-preservation criterion được biện minh, nên không tuyên bố giảm work mà bảo toàn quality.
- Combination: matched-depth one-shot bằng incremental là consistency identity; không phải lợi ích chất lượng bổ sung của “agentic”. Point-dominated operating points ghi DOMINATED_BY_STATIC_BASELINE ở phần dominance; không ép kết luận dương.
- PACE: ready làm adapted research baseline qua cache đã kiểm chứng; live API chưa được validate. SAGE: unavailable có lý do, không fabricated metrics.
- Dashboard: sẵn dữ liệu aggregate local đã sanitize, gắn cohort/split/exploratory; chưa deploy hoặc tái thiết kế thị giác. Live inference/deployment: NOT_VALIDATED. Giữ mặc định hiện hữu (engine S0, API S3, UI AUTO); không đưa Anchor/PoolAdapt Agentic thành default. S2/S4 không mở lại.

## Cleanup, kiểm chứng và tái lập

Phạm vi sửa/xóa chỉ `improvement/improvement_3/` và `results/improvement_3/`. Dọn đúng2252 tệp content/index npm-cache cũ (761.616.498 byte); không xóa node_modules, browsers, venv, model weights, corpus/embedding/CE cache, Kaggle archives, approval/provider ledgers hay lịch sử kết quả. Npm logs giữ lại; đường dẫn cache trong launcher vẫn hợp lệ vì npm tự tạo cache rỗng. Có1046 nhóm trùng exact trong source/metadata được inventory nhưng phần lớn là dependency/hardlinks; không coi chúng là rác. Không dedup dữ liệu opaque/TEST. Giữ2550 hard-link entries đã kiểm tra, không đếm chúng thành disk saving giả.

Consolidate `ReplayRetriever` sang `adapters/retrieval.CachedPoolRetriever`; alias import cũ giữ tương thích, bản untracked trước sửa được lưu recoverable kèm hash. Không xóa protocol/reports29docs lịch sử vì giữ unique evidence/hash references. README là entry point cập nhật; ba module mới gồm evaluator, maintenance utility và cohesive tests. Inventory trước/sau, từng đường dẫn đã xóa/hash/lý do, source hashes, versions, commands và checksum outputs trong manifest/archive; không tạo nhiều cleanup reports.

Backend regression sau cleanup:419 PASS. Frontend/TypeScript/lint/packaging/startup verification cuối được ghi trong manifest (không thay số test lịch sử). Network guard chặn transport trong backend tests; synthetic fixtures không phải dữ liệu TEST thật. Modal allowlist113 files được copy tạm và import trong thư mục cách ly thành công; không import/deploy app Modal hoặc gọi cloud. PowerShell startup scripts parse không lỗi; không chạy launcher vì launcher sẽ load/encode model, ngoài quyền F6. Cả cache/model directories lẫn F5/AG5.5 evidence được giữ; việc invalidating source hash do refactor được công khai và có bản code cũ trong archive, không viết lại immutable manifests.

Reproduce offline trong workspace cách ly có input đúng hash và thư mục F6 chỉ chứa config đóng băng: `.f4-env/Scripts/python.exe -B -m improvement.improvement_3.evaluation.f6 --temp <temporary-outside-repo>`. Lệnh từ chối ghi đè outcome đã tồn tại. Report/derived-rate consolidation: gọi `final_report(Path(<temp>))` sau replay, giữ `executed_source_hashes.json` ở temp. Sources đã thực thi nằm trong archive để kiểm tra version; source hiện tại giữ nguyên phép chọn/dừng và bổ sung metadata. Fold/model-training parameters: N/A, không có fit; seed dùng cho statistics. Model revisions/preprocessing/input hashes tham chiếu receipt F5, config Anchor và controller. CPU timing/HMAC không phải đại lượng bitwise reproducible.

## Đề nghị F7 và workload còn lại

F7 có thể cải thiện visual Dashboard, cách giải thích selection vs budget, cohort filters và unavailable states dựa trên dữ liệu aggregate đã chuẩn bị. Không lấy exploratory DEV/VALIDATION làm independent confirmation. Trước live/deploy cần kiểm tra riêng model-resident preprocessing, source package identity, request/cache isolation, cold/warm retrieval/selection/CE/trace latency, physical attempted/successful pairs, rollback và SLO. Smoke kỹ thuật tối thiểu đề xuất (chưa thực hiện/chưa phê duyệt): một fictional query mỗi corpus, query embedding tối đa2 và CE union tối đa200 nếu cần Full100 cho cả hai; reuse scores cho các chiến lược, provider0. Số này chỉ smoke chức năng, không đủ ước lượng P95 hay chứng minh quality/latency/SLO. Robustness/latency evaluation cần protocol/quota riêng. F6 không cần Kaggle mới, không mở TEST hoặc tự chạy GPU/Modal.

<!-- F6_FINAL_VERIFICATION -->

## Kiểm chứng cuối và quy mô sau cleanup

| Phạm vi | Files trước | Files sau | Byte trước | Byte sau |
| --- | --- | --- | --- | --- |
| improvement/improvement_3 | 38080 | 38083 | 871783957 | 871891372 |
| results/improvement_3 | 6660 | 4419 | 6545302374 | 5785940623 |

Authored Python138→141; xóa2252 cache tải npm cũ (761616498 byte), cùng11 cache transform Vitest chỉ do lần chạy này tạo (295736 byte). Giữ dependencies/weights/cache khoa học và toàn bộ kết quả lịch sử. Đã so7282 query-method metric vectors với F5; max error=0; Anchor parity1986 selections; matched-work10592 checks. Backend419 PASS, frontend35 PASS; TypeScript/lint PASS; isolated packaged imports113files PASS; Dashboard API và Zod cùng40entries PASS.

Nguồn thực tế trong working tree: [FrozenAnchorSelector](../../../improvement/improvement_3/adapters/selector.py:36), [AutoStoppingPolicy](../../../improvement/improvement_3/agent/auto.py:44), [AgentEngine.run](../../../improvement/improvement_3/agent/orchestrator.py:67), [BudgetManager.admit_pairs](../../../improvement/improvement_3/agent/budget.py:45), [CrossEncoderAdapter.score](../../../improvement/improvement_3/adapters/reranker.py:63), [QueryService.strategies](../../../improvement/improvement_3/api/service.py:220). AG5.5 code đã có ở [final_protocol.configuration/arms](../../../improvement/improvement_3/evaluation/final_protocol.py:19), [final_launch.prepare](../../../improvement/improvement_3/evaluation/final_launch.py:16) và configs/ag5_5_execution.json; các source này tồn tại untracked tại workspace, không suy ra tính mới nhất từ HEAD. Hai branch tham chiếu có cùng tracked HEAD; không switch/merge/copy worktree.

Ba hình đã kiểm tra trực quan: [quality–cost](figures/quality_cost.png), [controlled2×2](figures/controlled_2x2.png), [stopping](figures/stopping.png).14 tệp mới vĩnh viễn gồm11 outputs nghiên cứu và3 module source/test; byte tổng và checksums chính xác trong manifest. Ngoại lệ duy nhất: một ZIP provenance nhỏ giữ source cũ/source đã thực thi/inventory/test evidence, không chứa bản sao model hoặc scientific cache.
