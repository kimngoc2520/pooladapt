# Seminar research handoff / Bàn giao nghiên cứu Seminar

**Edition navigation / Điều hướng phiên bản:** The English and Vietnamese final reports each contain eight sections. References below use those sections. Hai báo cáo cuối đều có tám phần; tham chiếu bên dưới dùng cấu trúc hiện tại.

This is a ready-to-adapt bilingual evidence package, not a new experiment. All outcomes refer to preserved TRAIN evidence unless explicitly identified as development metadata. Roundings are for display; exact CSV/JSON values govern decisions.

## A. Placement / Vị trí trong báo cáo

| Seminar section / Nội dung | Current report section / Phần hiện tại | Use / Mục đích |
| --- | --- | --- |
| Motivation / Động cơ | 1 | Research motivation and questions |
| Method / Phương pháp | 2 | Utility formulation, features and selection |
| Setup / Thiết lập | 3 | Data, six configurations, folds and metrics |
| Feasibility / Khả thi | 4 | Label sparsity and oracle gate |
| Results / Kết quả | 5 | Ranking, weighted comparisons, statistics and costs |
| Discussion / Thảo luận | 6 | Failure cases and limitations |
| Contributions / Đóng góp | 7 | Method, implementation and empirical evidence |
| Conclusion / Kết luận | 8 | Closure and intended Improvement 3 relationship |

Both reports use the same eight-section structure. Retain all scope qualifiers when adapting prose. Hai báo cáo dùng cùng tám phần; giữ các giới hạn phạm vi khi trích dùng.

## B. Ready-to-adapt academic prose / Đoạn học thuật song ngữ

### Motivation / Động lực

**English.** Large hybrid candidate pools impose Cross-Encoder inference costs. PoolAdapt investigates whether candidate and pool descriptors can select a fixed-size reranking subset while preserving ranking quality. Earlier Improvement2A and2B outcomes motivate a bounded diagnostic learning study, rather than establishing that all adaptive selection is ineffective. The present evidence concerns SciFact development TRAIN only; it does not establish generalization.

**Tiếng Việt.** Tập ứng viên lớn từ truy hồi lai làm tăng chi phí Cross-Encoder. PoolAdapt khảo sát việc dùng đặc trưng ứng viên và toàn tập để chọn tập con có kích thước cố định, đồng thời bảo toàn chất lượng xếp hạng. Kết quả Improvement2A và2B thúc đẩy nghiên cứu học có giới hạn; chúng không phủ định mọi cách chọn thích ứng. Bằng chứng hiện tại chỉ thuộc TRAIN phát triển của SciFact, chưa chứng minh khái quát hóa.

Evidence claims: C01,C31.

### Problem / Bài toán

**English.** The controlled problem fixes N=100 and K=20, protects RRF ranks1–19, and permits at most one replacement of C20 from ranks21–100. The learned selector must use only allowed retrieval-derived features. This restriction makes subset size and logical Cross-Encoder cost comparable with Fixed Prefix20, while isolating a small candidate-selection decision.

**Tiếng Việt.** Bài toán kiểm soát cố định N=100, K=20, bảo vệ hạng RRF1–19 và chỉ cho phép tối đa một thay thế C20 bằng ứng viên hạng21–100. Bộ chọn chỉ sử dụng đặc trưng xuất phát từ truy hồi được cho phép. Thiết kế giữ số cặp Cross-Encoder bằng Prefix20 và cô lập một quyết định chọn ứng viên nhỏ.

Evidence claims: C03,C12.

### Method / Phương pháp

**English.** The regressor estimates the signed change in cached-reranking nDCG@10 caused by each independent single swap. Candidate-only descriptors are compared with an expanded feature set containing pool and pool-relative descriptors. Selection takes the maximum predicted utility, breaks ties by original RRF rank, and swaps only when the prediction is strictly positive. Relevance judgments, true utility and CE scores are unavailable to the selector.

**Tiếng Việt.** Mô hình hồi quy ước lượng thay đổi nDCG@10 có dấu khi rerank từ cache sau từng swap độc lập. Đặc trưng chỉ ứng viên được so sánh với tập bổ sung đặc trưng toàn pool và tương đối với pool. Chọn utility dự đoán lớn nhất, phá hòa bằng hạng RRF gốc và chỉ swap khi dự đoán lớn hơn 0. Bộ chọn không dùng qrels, utility thật hoặc điểm CE.

Evidence claims: C03,C12,C13.

### Label construction / Xây dựng nhãn

**English.** The TRAIN design creates80 signed swap labels for each of647 queries, totaling51,760 samples. Of these,965 are positive,576 negative and50,219 numerically zero under tolerance1e−12. Known-positive-only judgments leave unjudged candidates distinct from confirmed negatives. Consequently, a positive swap label may reflect changed ordering of other relevant documents rather than relevance of the inserted document.

**Tiếng Việt.** TRAIN tạo80 nhãn swap có dấu cho mỗi truy vấn trong647 truy vấn, tổng51.760 mẫu:965 dương,576 âm và50.219 bằng 0 theo ngưỡng1e−12. Dữ liệu chỉ có phán xét dương nên ứng viên chưa được phán xét khác với âm đã xác nhận. Vì vậy nhãn swap dương có thể do thứ tự tài liệu liên quan khác thay đổi, không chứng minh tài liệu được thêm là liên quan.

Evidence claims: C02,C03,C05,C11.

### Models / Mô hình

**English.** The bounded pilot includes rank-only LightGBM M0, Ridge M1, candidate-only LightGBM M2 and candidate-plus-pool LightGBM M3. One later exploratory follow-up trains W-M2 and W-M3 using fixed weights1 for zero utility and5 for either nonzero sign. Features, five query-grouped folds, preprocessing, hyperparameters, seeds and the strict-positive single-swap policy remain fixed. The weighting intervention does not remove or duplicate samples.

**Tiếng Việt.** Thí điểm gồm M0 LightGBM chỉ hạng, M1 Ridge, M2 LightGBM chỉ ứng viên và M3 LightGBM ứng viên cộng pool. Một theo dõi thăm dò sau đó huấn luyện W-M2 và W-M3 với trọng số1 cho utility bằng0 và5 cho cả hai dấu khác0. Giữ nguyên đặc trưng, năm fold nhóm theo truy vấn, tiền xử lý, siêu tham số, seed và quy tắc một swap dự đoán dương; không loại hoặc nhân mẫu.

Evidence claims: C13,C14,C15,C16,C21.

### Experimental design / Thiết kế thực nghiệm

**English.** OOF predictions cover the same647 TRAIN queries. Inference is separated from cached offline evaluation. Registered standard comparisons are M3 versus Prefix20 and M3 versus M2; weighted comparisons are W-M3 versus Prefix20, M3 and W-M2. Paired query-level bootstrap intervals use10,000 resamples; saved sign-flip p-values receive Holm correction within the two separate registered families. The practical baseline threshold is0.005 nDCG@10.

**Tiếng Việt.** Dự đoán OOF bao phủ cùng647 truy vấn TRAIN. Suy luận chọn tách khỏi đánh giá offline từ cache. So sánh chuẩn đăng ký M3 với Prefix20 và M2; so sánh có trọng số đăng ký W-M3 với Prefix20, M3 và W-M2. Khoảng bootstrap ghép cặp theo truy vấn dùng10.000 lần; p-value hoán dấu đã lưu được hiệu chỉnh Holm riêng trong hai họ đăng ký. Ngưỡng thực tiễn so với baseline là0,005 nDCG@10.

Evidence claims: C17,C18,C22,C23,C24.

### Findings / Kết quả

**English.** Prefix20 reaches0.701892 nDCG@10 and the oracle reaches0.721181. This establishes TRAIN headroom under the cached proxy, but does not establish learnability. M3 reaches0.704309 and W-M3 reaches0.704989. Their respective baseline gains0.002416 and0.003097 remain statistically inconclusive and below the practical point threshold. Neither M3–M2 nor W-M3–W-M2 establishes a pool-aware advantage.

**Tiếng Việt.** Prefix20 đạt nDCG@10 bằng0,701892, oracle đạt0,721181. Điều này cho thấy dư địa trên TRAIN theo proxy cache nhưng không chứng minh khả năng học. M3 đạt0,704309, W-M3 đạt0,704989; mức tăng so với baseline lần lượt0,002416 và0,003097 chưa kết luận thống kê và dưới ngưỡng thực tiễn theo ước lượng điểm. Cả M3–M2 và W-M3–W-M2 chưa chứng minh lợi ích pool-aware.

Evidence claims: C06,C17,C18,C22,C24.

### Contributions / Đóng góp

**English.** The defensible contributions are a controlled pool-aware utility-learning formulation, an auditable signed-label and grouped-OOF implementation, and a bounded negative or inconclusive empirical finding. The failure analysis documents sparse utility signals, selection of mostly neutral swaps, and the limits of simple nonzero weighting. These contributions do not require a claim of an accepted selector or a state-of-the-art improvement.

**Tiếng Việt.** Đóng góp có thể bảo vệ gồm cách đặt bài toán học utility pool-aware có kiểm soát, cài đặt nhãn có dấu và OOF theo nhóm có thể kiểm toán, cùng phát hiện thực nghiệm âm hoặc chưa kết luận trong phạm vi giới hạn. Phân tích thất bại ghi nhận tín hiệu utility thưa, nhiều swap trung tính và giới hạn của trọng số đơn giản cho nhãn khác0. Không cần tuyên bố bộ chọn được chấp nhận hoặc cải thiện tiên tiến nhất.

Evidence claims: C05,C19,C25,C26,C27,C28.

### Limitations / Hạn chế

**English.** The analysis uses one dataset and TRAIN OOF evidence under incomplete judgments and cached CE reranking. Cache provenance is OBSERVED_ONLY, and historical activation, embedding revision and baseline lineage are incomplete. OOF intervals are conditional on saved predictions and do not incorporate model-refit uncertainty. The weighted follow-up was designed after seeing standard results, so all its findings are exploratory. No independent VALIDATION, TEST or cross-domain learned-selector result exists in this study.

**Tiếng Việt.** Phân tích dùng một bộ dữ liệu và bằng chứng OOF TRAIN, qrels chưa đầy đủ và rerank CE từ cache. Provenance cache ở mức OBSERVED_ONLY; thông tin activation, phiên bản embedding và nguồn baseline lịch sử chưa hoàn chỉnh. Khoảng OOF điều kiện theo dự đoán đã lưu, không gồm bất định khi huấn luyện lại. Theo dõi trọng số được thiết kế sau khi xem kết quả chuẩn nên mọi kết quả của nó mang tính thăm dò. Nghiên cứu này không có đánh giá bộ chọn độc lập trên VALIDATION, TEST hoặc miền khác.

Evidence claims: C33,C34.

### Conclusion / Kết luận

**English.** Improvement2C closes with inconclusive findings and no accepted learned selector. The fixed weighted follow-up does not supply sufficient evidence to advance utility learning. S0 static Prefix, S1 static Full and S3 agentic incremental remain possible under the intended separate plan without an accepted learned selector; S2 and S4 remain unavailable. This is a documented intended handoff, not verification of another worktree, and AG5.2 integration is not authorized.

**Tiếng Việt.** Improvement2C đóng với kết quả chưa kết luận và không có bộ chọn học được chấp nhận. Theo dõi trọng số cố định chưa cung cấp đủ bằng chứng để tiến bước. Theo kế hoạch riêng, S0 Prefix tĩnh, S1 Full tĩnh và S3 agentic tăng dần không cần bộ chọn học được chấp nhận; S2 và S4 chưa khả dụng. Đây là bàn giao dự kiến, không xác minh worktree khác; không cho phép tích hợp AG5.2.

Evidence claims: C35,C36.

## C. Notation and equation inventory / Ký hiệu và phương trình

| Symbol | Definition | Unit / constraint |
| --- | --- | --- |
| q | Query | TRAIN647 |
| C_i | Candidate at original RRF rank i | i=1..100 |
| P_q | Fixed Prefix candidates C1..C20 | K20 |
| S_q(c) | C1..C19 plus candidate c | One independent swap |
| CE | Cached Cross-Encoder score | Offline label/evaluation only |
| u(q,c) | nDCG@10(S_q(c)) minus nDCG@10(P_q) | Signed nDCG units |
| x(q,c) | Allowed candidate/pool feature vector | 1/8/23 base columns |
| hat u | OOF predicted utility | Strict >0 swap threshold |
| epsilon | Numerical label zero tolerance | 1e−12; not selector threshold |
| w | Training objective sample weight | 1zero;5positive/negative |
| Delta | Paired mean quality difference | 647 matched queries |
| tau | Practical baseline gain threshold | 0.005nDCG |
| B | Query bootstrap resamples | 10000 |

Equations E01–E14 are retained in Sections 2, 3 and 5 of both current reports. The feature dictionary and implementation source provide detailed feature and algorithm definitions.

**E01 — RRF fusion.**

**E02 — Actual linear-gain nDCG.**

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

**E13 — Ranking/selection diagnostics.** For known-positive set R_q (all qrel keys in these positive-only files):

**E14 — Paired inference.** For query-level differences $\Delta_q=Q_q(A)-Q_q(B)$, resample n=647 query indices with replacement and calculate $\bar\Delta_b^*=n^{-1}\sum_{j=1}^n\Delta_{I_{b,j}}$ for b=1,…,10000. CI is the linearly interpolated2.5th and97.5th empirical percentiles. Resample whole queries, never80 correlated candidate rows independently.

## D. Table inventory / Danh mục bảng

| ID | Title / meaning | Source | Columns | Population / K | Units | Placement | Interpretation limits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D01 | Population and qrels | results/improvement_2C/2c_0/artifact_verification.json | 809,647,162;875/80025 | Development metadata; N100 | queries/pairs | Data | Do not compare809mean with647OOF |
| D02 | Labels by sign | results/improvement_2C/2c_1/utility_label_validation.json | positive/negative/zero | TRAIN51760 | labels/% | Method | Unjudged is not negative |
| D03 | Oracle feasibility | results/improvement_2C/2c_2/feasibility_decision.json | baseline/oracle/gain/CI | TRAIN647;K20 | nDCG | Setup | Oracle is unattainable selector |
| D04 | Feature dictionary | improvement/improvement_2C/docs/final/feature_dictionary.md | 23names/formula/missing/membership | TRAIN eligible candidates;N100 | mixed | Method | No CE/qrel input |
| D05 | Model design | improvement/improvement_2C/docs/final/experiment_matrix.md | features/preprocessing/weights/folds | M0–M3,W-M2,W-M3 | columns/trees | Setup | Six configurations only |
| D06 | Five-fold assignments | results/improvement_2C/2c_3/fold_assignments.csv | query/fold | TRAIN647 | IDs | Setup | Grouped by query |
| D07 | Full ranking metrics | results/improvement_2C/2c_5/consolidated_results.csv | nDCG/recall/MRR/cost | TRAIN647;K20 orFull100 | quality/CEpairs | Results | Full unmatched |
| D08 | Standard primary comparisons | results/improvement_2C/2c_5/statistical_comparisons.csv | delta/CI/p/Holm/outcomes | 2registered;647 | nDCG/p | Results | Family size2 |
| D09 | Weighted primary comparisons | results/improvement_2C/2c_5/statistical_comparisons.csv | delta/CI/p/Holm/outcomes | 3registered;647 | nDCG/p | Results | Family size3;exploratory |
| D10 | Swap effectiveness | improvement/improvement_2C/docs/final/improvement_2c_final_report_en.md | swap/useful/harm/neutral/abstain | 647;selected-swap denominator | counts/% | Results | Selection precision not relevance precision |
| D11 | Prediction diagnostics | improvement/improvement_2C/docs/final/improvement_2c_final_report_en.md | MAE/zeroMAE/quantiles/sign | TRAIN51760OOF | utility | Discussion | Zero dominance hides sparse signals |
| D12 | Weighted transitions | results/improvement_2C/2c_4b/failure_analysis.csv | added/ceased/changed/same | WM3versusM3;647 | queries | Discussion | Net35is not68added |
| D13 | Representative failures | results/improvement_2C/2c_4/failure_analysis.csv | query/outcome/choice/utility | 3documentedTRAINcases | IDs/nDCG | Discussion | Illustration, not causal annotation |
| D14 | Representative weighted changes | results/improvement_2C/2c_4b/failure_analysis.csv | query/transition/change | 3documentedTRAINcases | IDs/nDCG | Discussion | Not manually judged |
| D15 | Supervision/top10 audit | results/improvement_2C/2c_1/train/top10_supervision_audit.csv | judgment/coverage/positions | TRAIN51760labels | counts | Threats | Known-positive coverage only |
| D16 | Resource summary | improvement/improvement_2C/docs/final/improvement_2c_final_report_en.md | wall/CPU/RSS | Historical stage bounds | s/MiB | Cost | Timing windows differ |
| D17 | Selector overhead | improvement/improvement_2C/docs/final/improvement_2c_final_report_en.md | mean/p50/p95/combined | Saved CPU measurements | ms/query | Cost | Not controlled cross-run speed comparison |
| D18 | Saved models | results/improvement_2C/2c_5/model_file_inventory.csv | path/phase/bytes/trees/hash | 55files;30foldmodels | files/bytes | Reproducibility | 25boosters plus30JSON |
| D19 | Historical tests | improvement/improvement_2C/docs/final/improvement_2c_final_report_en.md | 8early/9standard/7weighted | Historical execution records | tests | Reproducibility | Not rerun2c5 |
| D20 | Artifact inventory | results/improvement_2C/2c_5/artifact_inventory.csv | path/hash/verification/retention | 162historical local files | bytes/SHA256 | Appendix | 4validationmetadataonly |
| D21 | Claims matrix | results/improvement_2C/2c_5/claims_evidence_matrix.csv | claim/evidence/scope/limit | 43claims | trace links | Appendix | No unsupported generalized claims |
| D22 | Closure status | results/improvement_2C/2c_5/final_decision.json | technical/research/advancement/handoff | 2Cscope | status | Conclusion | Completed≠accepted |

## E. Existing figure inventory / Danh mục hình đã có

| Figure | Source | Axes and units | Caption / placement | Limit |
| --- | --- | --- | --- | --- |
| F01 | results/improvement_2C/2c_4/quality_cost.png | Logical CE pairs/query vsTRAINnDCG@10 | Standard quality–cost comparison; Results/Cost | Cached proxy;Full100unmatched; no live CE timing |
| F02 | results/improvement_2C/2c_4b/quality_cost.png | Logical CE pairs/query vsTRAINnDCG@10 | Fixed weighted follow-up quality–cost; Weighted Results | Exploratory;no accepted pool advantage;figure remains in ignored results |

Use the existing images without regenerating data or error bars. Captions must identify TRAIN647, N100, K20 except Full100 and cached offline evaluation. Dùng hình đã lưu, giữ chú thích phạm vi và không suy diễn thành kết quả held-out.

## F. Mandatory full claims-to-evidence matrix / Ma trận đầy đủ

# Claims-to-evidence matrix / Ma trận luận điểm–bằng chứng

Repository-relative paths use WORKTREE; SHARED_ROOT identifies the original read-only artifact root. CSV header is line1. Display rounding never changes saved decisions. Claims C35–C37 are documentary closure/authorization, not new empirical hypotheses.

| ID | RQ | Claim | Numerical evidence | Exact artifact path | Row/key/symbol | Scope | Verification | Appropriate conclusion | Avoid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C01 | RQ1 | Development and split scope | 809=647+162; N100;80,900 pairs | results/improvement_2C/2c_0/artifact_verification.json | queries,split_queries,pairs | Development metadata | VERIFIED_SAVED_TRAIN_OR_METADATA | TRAIN-only pilots; VALIDATION counts only | 809-query quality is matched to647-query models |
| C02 | RQ1 | Positive-only pool judgments | 875 RELEVANT;80,025 UNJUDGED;0 explicit NON_RELEVANT | results/improvement_2C/2c_0/artifact_verification.json | relevant_pairs,unjudged_pairs,explicit_non_relevant_pairs | Development metadata | VERIFIED_SAVED_TRAIN_OR_METADATA | Proxy supervision under incomplete judgments | UNJUDGED is confirmed irrelevant |
| C03 | RQ1 | Label counts verified | 64,720 total;51,760 TRAIN;12,960 VALIDATION metadata | results/improvement_2C/2c_1/utility_label_validation.json | total_labels;splits.TRAIN.labels;splits.VALIDATION.labels | Split metadata + TRAIN audit | VERIFIED_SAVED_TRAIN_OR_METADATA | 80 labels/query; VALIDATION kept isolated | VALIDATION outcome statistics were inspected |
| C04 | RQ4 | Population-specific baselines | Development0.7123967538743238; TRAIN0.7018923994571848 | results/improvement_2C/2c_0/artifact_verification.json; results/improvement_2C/2c_2/feasibility_decision.json | baseline_mean_ndcg_at_10;fixed_prefix_20_ndcg_at_10 | Separate809/647 populations | VERIFIED_SAVED_TRAIN_OR_METADATA | Use TRAIN baseline for all pilot contrasts | Cross-population subtraction is model gain |
| C05 | RQ1 | Sparse TRAIN labels | 965 positive;576 negative;50,219 zero;97.022797527% zero | results/improvement_2C/2c_2/utility_distribution.csv | group_type=all,group=TRAIN | 51,760 TRAIN candidates | VERIFIED_SAVED_TRAIN_OR_METADATA | Zeros dominate diagnostic loss and labels | Zero means semantic irrelevance |
| C06 | RQ2 | Oracle headroom exists | gain=0.01928845615352714;CI=[0.012195211986694092, 0.02699398341426738] | results/improvement_2C/2c_2/feasibility_decision.json | mean_oracle_gain,paired_bootstrap_ci95 | TRAIN647 restricted single swap | VERIFIED_SAVED_TRAIN_OR_METADATA | Outcome-aware reference supports bounded pilot | Deployable model can attain oracle |
| C07 | RQ2 | Query support is limited | 37 positive opportunities;63 harm;1 both;548 all-zero;610 without improvement | results/improvement_2C/2c_2/oracle_headroom.csv | positive_candidates,negative_candidates; aggregate counts | TRAIN647 | VERIFIED_SAVED_TRAIN_OR_METADATA | Useful actions concentrated in few queries | 51,760 independent positive-opportunity trials |
| C08 | RQ1 | Feasibility gate was prospective | δ=.005;minimum support33;lowerCI>.005;37>=33 | improvement/improvement_2C/configs/2c_config.yaml; results/improvement_2C/2c_0/protocol_freeze.json | delta_min,minimum_positive_queries;frozen_at_utc | 2C.0–2C.2 | VERIFIED_SAVED_TRAIN_OR_METADATA | GO_FOR_BOUNDED_TRAINING_PILOT retained | GO establishes learnability or deployment |
| C09 | RQ1 | TRAIN qrels/pool coverage | 730 known-positive pairs;694 in pool;29 queries no known positive in pool | results/improvement_2C/2c_1/train/top10_supervision_audit.csv; results/improvement_2C/2c_2/supervision_summary.json | one row/query:known_positives_in_qrels,known_positives_in_pool;queries_zero_known_positive_in_pool | TRAIN647 | VERIFIED_SAVED_TRAIN_OR_METADATA | Pool misses some known relevance | No positive in pool means no relevant corpus evidence |
| C10 | RQ1 | Affected ranking coverage is low | 47,680/517,600 baseline slots;47,528/517,600 swapped;604/37,768 membership changes | results/improvement_2C/2c_2/supervision_analysis.csv | group=all | Repeated TRAIN query-swap instances | VERIFIED_SAVED_TRAIN_OR_METADATA | Judgment incompleteness limits utility interpretation | Counts are unique corpus documents |
| C11 | RQ1 | Unjudged insertions can have positive utility | 937/965 positive labels insert UNJUDGED;64 known-positive insertion candidates | results/improvement_2C/2c_2/utility_distribution.csv | group_type=candidate_judgment | TRAIN eligible insertion pairs | VERIFIED_SAVED_TRAIN_OR_METADATA | Utility differs from candidate relevance | Positive utility proves inserted document relevant |
| C12 | RQ3 | Feature dimensions and missingness | M0=1→1;M1/M3=23→46;M2=8→16;displacements44,859 missing | results/improvement_2C/2c_3/feature_schema_leakage_audit.json; improvement/improvement_2C/scripts/pilot_core.py | fields;model_raw_schemas;FoldPreprocessor | TRAIN features | VERIFIED_SAVED_TRAIN_OR_METADATA | Audited pre-CE allowlists and fold-local handling | All source ranks are observed |
| C13 | RQ3 | Grouped OOF implementation | 647 queries;fold sizes130/130/129/129/129;one OOF/candidate/model | results/improvement_2C/2c_3/fold_assignments.csv; results/improvement_2C/2c_3/fold_leakage_audit.json | query_id,fold;eligible_candidates | TRAIN647 | VERIFIED_SAVED_TRAIN_OR_METADATA | No direct query overlap in fit/held-out sets | OOF predictions are independent across overlapping folds |
| C14 | RQ3/RQ4 | M0 fixed reference | nDCG=0.700679788416272;Recall=0.8242143225141679;MRR=0.6670181055420623 | results/improvement_2C/2c_4/matched_budget_comparison.csv | method=M0 | TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | Descriptive fixed reference; M1 not promoted post hoc | Point ranking establishes statistical superiority |
| C15 | RQ3/RQ4 | M1 fixed reference | nDCG=0.7051750422583039;Recall=0.8315558990211231;MRR=0.6714169181325287 | results/improvement_2C/2c_4/matched_budget_comparison.csv | method=M1 | TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | Descriptive fixed reference; M1 not promoted post hoc | Point ranking establishes statistical superiority |
| C16 | RQ3/RQ4 | M2 fixed reference | nDCG=0.702610017039628;Recall=0.8276919113858835;MRR=0.6686967935035941 | results/improvement_2C/2c_4/matched_budget_comparison.csv | method=M2 | TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | Descriptive fixed reference; M1 not promoted post hoc | Point ranking establishes statistical superiority |
| C17 | RQ4 | M3 versus FixedPrefix20 | mean=0.0024161996703841782;CI=[-0.0027597548304973715,0.007950509500031596];Holm=0.7671232876712328 | results/improvement_2C/2c_4/primary_comparisons.csv | method_a=M3,method_b=FixedPrefix20 | 2C.4 TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | INCONCLUSIVE_EVIDENCE; benefit unsupported | Positive point estimate proves superiority |
| C18 | RQ5 | M3 versus M2 | mean=0.001698582087941064;CI=[-0.0033103456814310927,0.007050237295487151];Holm=0.7671232876712328 | results/improvement_2C/2c_4/primary_comparisons.csv | method_a=M3,method_b=M2 | 2C.4 TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | INCONCLUSIVE_EVIDENCE; benefit unsupported | Positive point estimate proves superiority |
| C19 | RQ4 | M3 swap behavior | 475 swaps;13 useful;12 harmful;450 neutral;172 abstain;precision2.736842% | results/improvement_2C/2c_4/per_query_evaluation.csv | method=M3;swapped,delta_ndcg_vs_prefix20 | TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | High neutral-action rate and low positive precision | Unchanged622 means622 abstentions |
| C20 | RQ3 | Zero predictor is a diagnostic comparator | Always-zero MAE0.005541055948589235;all learned overall MAE worse | results/improvement_2C/2c_4/utility_prediction_diagnostics.csv; results/improvement_2C/2c_4b/prediction_diagnostics.csv | all-target group:mae,zero_predictor_mae | TRAIN51,760 | VERIFIED_SAVED_TRAIN_OR_METADATA | Regression error alone does not establish selection | Low MAE guarantees useful actions |
| C21 | RQ6 | Only objective weighting changed | zero1;positive5;negative5;10 new folds;unchanged preprocessing | improvement/improvement_2C/scripts/weighted_pilot.py; results/improvement_2C/2c_4b/training_integrity.json | sample_weights,weighted_fit,train_weighted;folds | W-M2/W-M3 TRAIN | VERIFIED_SAVED_TRAIN_OR_METADATA | Controlled one-weight follow-up | Hyperparameters or labels were optimized |
| C22 | RQ4 | W-M3 versus FixedPrefix20 | mean=0.0030966794265537482;CI=[-0.0024542177608522686,0.009065633935845044];Holm=0.6087391260873912 | results/improvement_2C/2c_4b/statistical_comparisons.csv | method_a=W-M3,method_b=FixedPrefix20 | 2C.4B TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | INCONCLUSIVE_EVIDENCE; benefit unsupported | Positive point estimate proves superiority |
| C23 | RQ6 | W-M3 versus M3 | mean=0.0006804797561695697;CI=[-0.0028610667841824085,0.004505001624770388];Holm=0.7317268273172682 | results/improvement_2C/2c_4b/statistical_comparisons.csv | method_a=W-M3,method_b=M3 | 2C.4B TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | INCONCLUSIVE_EVIDENCE; benefit unsupported | Positive point estimate proves superiority |
| C24 | RQ5 | W-M3 versus W-M2 | mean=0.0029318928040823603;CI=[-0.0009917930960221851,0.00752848485888959];Holm=0.5696430356964304 | results/improvement_2C/2c_4b/statistical_comparisons.csv | method_a=W-M3,method_b=W-M2 | 2C.4B TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | INCONCLUSIVE_EVIDENCE; benefit unsupported | Positive point estimate proves superiority |
| C25 | RQ6 | Weighted actions mostly neutral | 510 swaps;15 useful;12 harmful;483 neutral;precision2.941176% | results/improvement_2C/2c_4b/model_comparison.csv | method=W-M3 | TRAIN647,K20 | VERIFIED_SAVED_TRAIN_OR_METADATA | No sufficient weighting-quality evidence | Weighting reliably improves useful identification |
| C26 | RQ6 | Net swap change is not added-query count | +35 net=68 added−33 ceased;114 changed candidate;432 same | results/improvement_2C/2c_4b/swap_transition_analysis.csv | model=W-M3;transition rows | Paired TRAIN query masks | VERIFIED_SAVED_TRAIN_OR_METADATA | 67/68 added swaps are metric-neutral | Exactly35 queries newly swapped |
| C27 | RQ3/RQ6 | Technical tests recorded | 8 early;9 standard;7 weighted;not rerun2C.5 | results/improvement_2C/2c_2/final_validation.json; results/improvement_2C/2c_3/focused_test_results.json; results/improvement_2C/2c_4b/focused_tests.json | focused_tests;tests_run;tests | Historical technical records | VERIFIED_SAVED_TRAIN_OR_METADATA | Technical completion is separate from research acceptance | Passing unit tests validates the research hypothesis |
| C28 | RQ3 | Saved fold models actually exist | 55 files:25 boosters×80 trees and30 JSONs;30 fitted fold models total | results/improvement_2C/2c_5/model_file_inventory.csv | phase,model,format,trees,sha256 | Six config ×five folds | VERIFIED_SAVED_TRAIN_OR_METADATA | Experimental fold artifacts retained | Final accepted deployment model exists |
| C29 | Efficiency | Early measured resources | CPU24.25s;maximum sampled stage RSS170.0625MiB | results/improvement_2C/2c_2/runtime.json | sum cpu_seconds;max peak_sampled_rss_bytes | Final recorded2C.0–2C.2 executions | VERIFIED_SAVED_TRAIN_OR_METADATA | Phase-scoped compute timing | Total project effort or live CE latency |
| C30 | Efficiency | Standard/weighted timings are scoped | Standard CPU27.828125+15.625s;weighted29.1875s;weighted peak208.17MiB | results/improvement_2C/2c_4/runtime_memory.json; results/improvement_2C/2c_4b/runtime_memory.json | training/evaluation/resources | Recorded runs | VERIFIED_SAVED_TRAIN_OR_METADATA | Actual measured scoped CPU/RSS | Controlled cross-run hardware speed comparison |
| C31 | Efficiency | Full Rerank unmatched reference | Full100 nDCG0.6980072495859766 versus Prefix20 at20 pairs | results/improvement_2C/2c_4/matched_budget_comparison.csv | method=FullRerank100;logical_ce_pairs_per_query | TRAIN647 | VERIFIED_SAVED_TRAIN_OR_METADATA | Point estimate/cost reference only | All full reranking is inferior or5× slower |
| C32 | RQ4 | Uniform random is an expectation | Expected useful12.0625;harm7.2;neutral627.7375;query mean signs37/62/548 | improvement/improvement_2C/scripts/evaluate_pilot.py; results/improvement_2C/2c_2/utility_distribution.csv | random_quality,positive_fraction;TRAIN counts /80 | Uniform80 actions/query | VERIFIED_SAVED_TRAIN_OR_METADATA | Do not mix expectation counts with realized swaps | Random37 improved queries equals37 useful selections |
| C33 | Reproducibility | Cache provenance remains limited | OBSERVED_ONLY;revision233902d25c440f23af6f7d6e94d2946bac0bee0a | results/improvement_2C/2c_0/artifact_verification.json | cache_provenance_status,model_provenance | Offline CE supervision | VERIFIED_SAVED_TRAIN_OR_METADATA | Fingerprint/parity consistency with caveats | Hash equality certifies complete independent lineage |
| C34 | Governance | Held-out policy evaluation absent | VALIDATION/TEST/cross-domain NOT_EXECUTED | results/improvement_2C/2c_4/pilot_decision.json; results/improvement_2C/2c_4b/final_decision.json | validation_evaluated;scope restrictions | Learned selectors only | VERIFIED_SAVED_TRAIN_OR_METADATA | No independent generalization claim | Separate validation label existence is a validation model result |
| C35 | Closure | No accepted deployment selector | NOT_ACCEPTED;UNAVAILABLE;CLOSED_WITH_INCONCLUSIVE_FINDINGS | results/improvement_2C/2c_5/final_decision.json | advancement_decision,final_deployment_selector,research_closure | Documentary conclusion from preserved decisions | VERIFIED_SAVED_TRAIN_OR_METADATA | Close this bounded research scope | All future utility-learning approaches are impossible |
| C36 | Handoff | S2/S4 unavailable;AG5.2 deferred | S0/S1/S3 can proceed under intended plan;AG5.2 NOT_AUTHORIZED | improvement/improvement_2C/docs/final/final_research_decision.md | Intended handoff section | Owner-defined documentation only | VERIFIED_SAVED_TRAIN_OR_METADATA | No Improvement3 implementation accessed/certified | Other worktree strategy implementation was verified |
| C37 | Reproducibility | README change is explicit | Pre2C.5 README archived;old manifests unchanged | improvement/improvement_2C/docs/final/historical_readme_pre_2c5.md; results/improvement_2C/2c_5/integrity_verification.json | authorized README exception | Documentation navigation only | VERIFIED_SAVED_TRAIN_OR_METADATA | Preserve scientific evidence and disclose guard implications | Historical guards can be blindly rerun after README changes |
| C38 | Discussion | Traceable M3 improved | TRAIN query18;utility=0.2890648263178879 | results/improvement_2C/2c_4/failure_analysis.csv | CSV line45;model/query keys | Illustrative TRAIN case | VERIFIED_SAVED_TRAIN_OR_METADATA | Case illustration with exact source; not population proof | Manual relevance or causal explanation was verified |
| C39 | Discussion | Traceable M3 harmed | TRAIN query199;utility=-0.6309297535714575 | results/improvement_2C/2c_4/failure_analysis.csv | CSV line353;model/query keys | Illustrative TRAIN case | VERIFIED_SAVED_TRAIN_OR_METADATA | Case illustration with exact source; not population proof | Manual relevance or causal explanation was verified |
| C40 | Discussion | Traceable M3 missed opportunity | TRAIN query186;utility=0.0 | results/improvement_2C/2c_4/failure_analysis.csv | CSV line333;model/query keys | Illustrative TRAIN case | VERIFIED_SAVED_TRAIN_OR_METADATA | Case illustration with exact source; not population proof | Manual relevance or causal explanation was verified |
| C41 | Discussion | Traceable W-M3 added neutral swap | TRAIN query14;utility=0.0 | results/improvement_2C/2c_4b/failure_analysis.csv | CSV line17;model/query keys | Illustrative TRAIN case | VERIFIED_SAVED_TRAIN_OR_METADATA | Case illustration with exact source; not population proof | Manual relevance or causal explanation was verified |
| C42 | Discussion | Traceable W-M3 improved vs M3 | TRAIN query186;utility=0.6309297535714575 | results/improvement_2C/2c_4b/failure_analysis.csv | CSV line167;model/query keys | Illustrative TRAIN case | VERIFIED_SAVED_TRAIN_OR_METADATA | Case illustration with exact source; not population proof | Manual relevance or causal explanation was verified |
| C43 | Discussion | Traceable W-M3 harmed vs M3 | TRAIN query178;utility=0.0 | results/improvement_2C/2c_4b/failure_analysis.csv | CSV line161;model/query keys | Illustrative TRAIN case | VERIFIED_SAVED_TRAIN_OR_METADATA | Case illustration with exact source; not population proof | Manual relevance or causal explanation was verified |

## G. Defense questions and answers / Câu hỏi bảo vệ

### 1. Why utility learning rather than direct relevance learning? / Vì sao học utility thay vì mức liên quan trực tiếp?

**English.** Utility targets the marginal subset decision and cached ranking outcome. It can be positive for an unjudged insertion; it is not a relevance classifier.

**Tiếng Việt.** Utility nhắm tới quyết định tập con và kết quả xếp hạng biên; chèn ứng viên chưa phán xét vẫn có thể dương, nên không phải bộ phân loại liên quan.

Evidence: C03,C11.

### 2. Why single swap? / Vì sao chỉ một swap?

**English.** It isolates a bounded decision at fixed cost and protects ranks1–19. It does not optimize all size20 subsets.

**Tiếng Việt.** Để cô lập quyết định có giới hạn, cố định chi phí và bảo vệ hạng1–19; không tối ưu mọi tập con20 phần tử.

Evidence: C03.

### 3. Does oracle improvement prove learnability? / Oracle cải thiện có chứng minh học được?

**English.** No. Oracle uses true offline outcomes; its headroom justified a bounded pilot only.

**Tiếng Việt.** Không. Oracle dùng kết quả offline thật; dư địa của nó chỉ cho phép thí điểm có giới hạn.

Evidence: C06,C08.

### 4. What is the supervision risk? / Rủi ro giám sát là gì?

**English.** Known-positive-only qrels leave80,025 development pool pairs unjudged; unjudged is not confirmed negative.

**Tiếng Việt.** Qrels chỉ có dương đã biết, để80.025 cặp pool phát triển chưa phán xét; chưa phán xét không phải âm xác nhận.

Evidence: C02.

### 5. How is leakage avoided? / Tránh rò rỉ thế nào?

**English.** Features use retrieval observations; query-grouped folds fit preprocessing on training folds. CE, qrels and true utility are confined to label/evaluation roles.

**Tiếng Việt.** Đặc trưng dùng quan sát truy hồi; fold nhóm truy vấn và tiền xử lý fit trên fold huấn luyện. CE, qrels, utility thật chỉ thuộc nhãn và đánh giá.

Evidence: C12,C13.

### 6. Why not claim pool-aware benefit? / Vì sao chưa tuyên bố lợi ích pool-aware?

**English.** Both registered M3–M2 and W-M3–W-M2 intervals include zero and Holm evidence is nonsignificant.

**Tiếng Việt.** Khoảng M3–M2 và W-M3–W-M2 đều chứa0, bằng chứng Holm không có ý nghĩa.

Evidence: C18,C24.

### 7. Why not promote M1, the best point model? / Vì sao không chọn M1 có điểm cao nhất?

**English.** M1 was not the registered promotion candidate; choosing it after inspecting outcomes would change the decision rule.

**Tiếng Việt.** M1 không phải ứng viên tiến bước đăng ký; chọn sau khi xem kết quả sẽ đổi quy tắc quyết định.

Evidence: C15.

### 8. Did weighting work? / Trọng số có hiệu quả không?

**English.** W-M3 adds0.000680 versus M3 with CI crossing zero. Net35 extra swaps comprise33 neutral and2 positive; sufficient evidence is absent.

**Tiếng Việt.** W-M3 tăng0,000680 so với M3 nhưng CI chứa0. Tăng ròng35 swap gồm33 trung tính và2 dương; chưa đủ bằng chứng.

Evidence: C23,C26.

### 9. Why not tune weights or threshold? / Vì sao không chỉnh trọng số hoặc ngưỡng?

**English.** The follow-up fixed1/5 weights and strict positive threshold before fitting; post-result tuning was prohibited.

**Tiếng Việt.** Theo dõi đóng băng trọng số1/5 và ngưỡng dương trước fit; cấm chỉnh sau kết quả.

Evidence: C21.

### 10. What does random mean? / Random được hiểu ra sao?

**English.** Reported random is the exact uniform expectation over80 single swaps, not a fresh sampled trial. Expected-query outcome counts differ from expected realized event counts.

**Tiếng Việt.** Random là kỳ vọng đều chính xác trên80 swap, không phải lượt lấy mẫu mới. Số truy vấn theo dấu kỳ vọng khác số sự kiện kỳ vọng thực hiện.

Evidence: C32.

### 11. Why can Full100 be worse? / Vì sao Full100 có thể thấp hơn?

**English.** The cached ranking is nonmonotonic under extra candidates; Full100 is an unmatched100-pair reference, not evidence that all larger reranking pools are harmful.

**Tiếng Việt.** Xếp hạng cache không đơn điệu khi thêm ứng viên; Full100 là tham chiếu100 cặp không khớp chi phí, không chứng minh pool lớn luôn gây hại.

Evidence: C31.

### 12. Do confidence intervals imply independent folds? / Khoảng tin cậy có giả định fold độc lập không?

**English.** Resampling is paired by query on saved OOF outcomes; folds share training data. No refit uncertainty is estimated.

**Tiếng Việt.** Lấy mẫu ghép cặp theo truy vấn trên OOF đã lưu; các fold dùng chung dữ liệu huấn luyện. Không ước lượng bất định refit.

Evidence: C13,C17.

### 13. Is cache provenance fully established? / Provenance cache đã đầy đủ chưa?

**English.** No: OBSERVED_ONLY. Hash and parity checks do not reconstruct independent CE generation lineage.

**Tiếng Việt.** Chưa: OBSERVED_ONLY. Hash và parity không tái dựng đầy đủ nguồn sinh CE độc lập.

Evidence: C33.

### 14. Can the result generalize? / Kết quả khái quát được không?

**English.** No independent held-out or cross-domain selector result was executed. The weighted study is additionally post-observation exploratory.

**Tiếng Việt.** Chưa đánh giá bộ chọn độc lập trên held-out hoặc miền khác; theo dõi trọng số còn là thăm dò sau quan sát.

Evidence: C34.

### 15. What is completed and what advances? / Đã hoàn thành gì và có tiến bước không?

**English.** Technical work is complete; research evidence is inconclusive; no selector advances. Intended S0/S1/S3 can proceed separately, S2/S4 unavailable and AG5.2 not authorized.

**Tiếng Việt.** Hoàn thành kỹ thuật; bằng chứng chưa kết luận; không bộ chọn nào tiến bước. Dự kiến S0/S1/S3 có thể làm riêng, S2/S4 chưa khả dụng, không cho phép AG5.2.

Evidence: C35,C36.
