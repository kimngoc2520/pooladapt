"""Build paired concise reports from saved documentation; never execute an experiment."""
from __future__ import annotations
from closure_support import *
import closure_reports as old
import hashlib,re
ARCHIVE=BASE/'docs/archive'
SECTIONS=[]
def add(en: str,vi: str,e: str,v: str,shared: str='') -> None:
    """Store equivalent narrative and identical saved tables/equations."""
    SECTIONS.append((en,vi,e.strip(),v.strip(),shared.strip()))
def digest(b: bytes) -> str:
    """Fingerprint original archival bytes."""
    return hashlib.sha256(b).hexdigest()

add('Research Motivation','Động cơ nghiên cứu',r'''
PoolAdapt investigates selective Cross-Encoder (CE) reranking when hybrid retrieval supplies a large candidate pool. Improvement 2C fixes K=20 within N=100 and asks whether retrieval-derived features improve which candidates are reranked. The router orchestrates the system; PoolAdapt makes the subset decision. This study concerns subset composition, not adaptive budget allocation or end-to-end agentic RAG performance.

Improvement 2A did not accept its proposed allocation controller; Improvement 2B retained none of nine registered heuristic comparisons. These outcomes motivate bounded utility learning, not a universal rejection of adaptive selection. The questions are whether useful single swaps exist, whether pre-CE features identify them, whether pool context adds value beyond candidate features, and whether fixed nonzero-label weighting helps.

An oracle observes offline outcomes; a deployable selector sees only allowed features. Oracle headroom therefore licenses a bounded pilot, not a successful-selector claim. The standard pilot and one weighted follow-up are complete. This editorial revision adds no experiments or statistical tests. The decision remains **CLOSED_WITH_INCONCLUSIVE_FINDINGS; NOT_ACCEPTED; final learned selector UNAVAILABLE**.
''',r'''
PoolAdapt nghiên cứu chọn ứng viên để rerank bằng Cross-Encoder (CE) khi truy hồi lai tạo pool lớn. Improvement 2C cố định K=20 trong N=100 và kiểm tra liệu đặc trưng từ truy hồi có cải thiện thành phần tập được rerank hay không. Router điều phối hệ thống; PoolAdapt quyết định tập con. Nghiên cứu xét thành phần tập con, không xét phân bổ ngân sách thích ứng hoặc hiệu quả RAG agentic đầu cuối.

Improvement 2A không chấp nhận controller phân bổ đề xuất; Improvement 2B không giữ so sánh nào trong chín so sánh heuristic đăng ký. Các kết quả thúc đẩy học utility có giới hạn, không bác bỏ mọi lựa chọn thích ứng. Câu hỏi gồm: có swap hữu ích hay không, đặc trưng trước CE nhận diện được chúng hay không, ngữ cảnh pool có giá trị vượt đặc trưng ứng viên hay không, và trọng số cố định cho nhãn khác 0 có ích hay không.

Oracle biết kết quả offline; bộ chọn triển khai chỉ thấy đặc trưng cho phép. Headroom oracle chỉ cho phép pilot có giới hạn, không chứng minh bộ chọn thành công. Pilot chuẩn và một theo dõi trọng số đã hoàn tất. Bản biên tập không thêm thực nghiệm hoặc kiểm định; quyết định vẫn là **CLOSED_WITH_INCONCLUSIVE_FINDINGS; NOT_ACCEPTED; bộ chọn học cuối UNAVAILABLE**.
''')
math_method=re.sub(r'^\s*### [^\n]+\n','',old.math_method.split('### Algorithm 1')[0])
add('Proposed Methodology','Phương pháp đề xuất',r'''
The pipeline reuses BM25 Top-100 and Dense Top-100 lists, fuses them with RRF(k=60), constructs signed utility labels offline, predicts from pre-CE features, selects twenty documents, and evaluates cached CE ordering. Ranks 1–19 are protected. Each candidate at original ranks 21–100 independently replaces original C20; no swap uses another swap's output. The target is the nDCG@10 change versus Prefix-20, neither inserted-document relevance nor imitation of Full-CE preferences.

Selection takes the highest of 80 predictions, breaks ties toward smaller original RRF rank, and swaps only if the prediction is strictly greater than zero; otherwise it retains Prefix-20. CE scores, qrels, true utility and IDs as predictors are excluded. CE/qrels appear only in offline label construction and evaluation. Label sign tolerance is 1e−12; the selection threshold remains exactly zero.

The schema comprises eight candidate descriptors, eight pool descriptors and seven pool-relative descriptors, all available before CE. Candidate features summarize ranks, scores and displacement; pool features summarize agreement, separation, entropy, Gini, redundancy and concentration; relative features include local margins, z scores and percentiles. The [feature dictionary](feature_dictionary.md) supplies exact formulas, missingness, source symbols and model membership. Rank correlation uses paired ranks from the original retrieval lists, not only retained-pool documents.

E01–E12 retain the implemented objectives. CE ordering is descending score, ascending original RRF rank, then ascending string document ID. nDCG uses **linear gain and all known query qrels for IDCG**, including positives outside the pool. The full four algorithms remain in Chapter 4 of the [archived comprehensive report](../archive/improvement_2c_comprehensive_report_en.md).
''',r'''
Quy trình tái sử dụng BM25 Top-100 và Dense Top-100, hợp nhất bằng RRF(k=60), tạo nhãn utility có dấu offline, dự đoán từ đặc trưng trước CE, chọn hai mươi tài liệu rồi đánh giá thứ tự CE cache. Bảo vệ hạng 1–19. Mỗi ứng viên hạng gốc 21–100 thay độc lập C20 gốc; không dùng kết quả swap khác. Mục tiêu là chênh lệch nDCG@10 so Prefix-20, không phải liên quan của tài liệu chèn hoặc bắt chước ưu tiên Full-CE.

Chọn dự đoán lớn nhất trong 80 dự đoán, phá hòa bằng hạng RRF gốc nhỏ hơn, chỉ swap khi dự đoán lớn hơn 0; nếu không giữ Prefix-20. Không dùng điểm CE, qrels, utility thật hoặc ID làm đặc trưng. CE/qrels chỉ thuộc sinh nhãn và đánh giá offline. Dung sai dấu nhãn là 1e−12; ngưỡng chọn vẫn đúng 0.

Schema gồm tám đặc trưng ứng viên, tám toàn pool và bảy tương đối, tất cả có trước CE. Nhóm ứng viên tóm tắt hạng, điểm và độ dịch hạng; nhóm pool tóm tắt đồng thuận, tách biệt, entropy, Gini, trùng lặp và tập trung; nhóm tương đối gồm margin cục bộ, z-score và phân vị. [Từ điển đặc trưng](feature_dictionary.md) ghi công thức chính xác, mức thiếu, mã nguồn và mô hình sử dụng. Tương quan hạng dùng các hạng đủ hai nguồn trong danh sách truy hồi gốc, không chỉ tài liệu giữ lại trong pool.

E01–E12 giữ mục tiêu đã triển khai. Thứ tự CE theo điểm giảm dần, hạng RRF gốc tăng dần, rồi ID chuỗi tăng dần. nDCG dùng **gain tuyến tính và mọi qrels đã biết của truy vấn cho IDCG**, gồm dương ngoài pool. Bốn thuật toán đầy đủ ở Chương 4 của [bản toàn diện lưu trữ](../archive/improvement_2c_comprehensive_report_vi.md). Ký hiệu và phương trình dưới giống bản tiếng Anh.
''',math_method)
add('Experimental Setup','Thiết lập thực nghiệm',r'''
SciFact development artifacts contain 809 queries, historically split into 647 TRAIN and 162 isolated validation queries. All learned-selector evidence here is five-fold OOF on the same 647 TRAIN queries. The development pool has 80,900 pairs: 875 known RELEVANT, 80,025 UNJUDGED and no explicit negatives. Population metadata are not held-out model outcomes; this revision accesses no validation/TEST contents.

TRAIN has 730 known-positive qrel pairs, 694 in the pool, and 29 queries with no known positive in their pool. Each TRAIN query supplies 80 targets: 51,760 samples. Training-fold median imputation uses zero for all-missing columns. All models except M0 append missingness flags. Ridge additionally uses training-fold population mean/SD scaling; trees remain unscaled. Weighted models reuse exactly the original unweighted preprocessing states.

All six fixed configurations appear below. Numeric-sorted query IDs are shuffled with Python random.Random(20261205), then assigned shuffled index modulo five. Held-out fold sizes are 130,130,129,129,129; training sizes are 517 or 518 queries. Each candidate receives one OOF prediction per configuration. Every sample is retained; there is no resampling, tuning, early stopping or final all-TRAIN fit.

LightGBM 4.6.0 uses CPU regression GBDT, 80 trees, 15 leaves, depth 4, learning rate 0.05, min_child_samples 80, reg_lambda 1, max_bin 63, subsample and colsample_bytree 1, n_jobs 2, random_state 20261205, deterministic=True, force_col_wise=True, verbosity −1. Ridge uses alpha=1, solver=svd, fit_intercept=True, copy_X=True, max_iter=None, tol=1e−4, positive=False, random_state=None. W-M2/W-M3 change only objective weights: numerical zero 1, either nonzero sign 5. Targets, folds, features and policy are unchanged.

The 30 fold fits are saved in 55 files: 25 tree boosters and 30 preprocessing/model JSONs, including five Ridge states. These are research artifacts, not a deployment checkpoint. Recorded versions: Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.9.1. The CE cache identifies cross-encoder/ms-marco-MiniLM-L-6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a; provenance remains OBSERVED_ONLY. CE activation and original baseline lineage are incomplete. Dense retrieval used normalized all-MiniLM-L6-v2 embeddings with an unpinned historical revision. No retrieval, embedding or CE inference was regenerated.

Quality means weight queries equally. E13 defines denominators: positive precision is useful swaps/swaps; harm and mean realized utility use all queries; unchanged quality includes neutral swaps and abstentions; MAE uses candidate targets. Full-100 is not cost-matched; oracle is not deployable. Random Single-swap is the exact uniform expectation over 80 actions, not one sampled draw. Details remain in the [experiment matrix](experiment_matrix.md), [artifact inventory](artifact_inventory.md) and [reproduction guide](reproduction_guide.md).
''',r'''
Artifact phát triển SciFact có 809 truy vấn, chia lịch sử thành 647 TRAIN và 162 validation cô lập. Bằng chứng bộ chọn học chỉ là OOF năm fold trên cùng 647 truy vấn TRAIN. Pool phát triển có 80.900 cặp: 875 RELEVANT đã biết, 80.025 UNJUDGED, không có âm tường minh. Metadata population không phải kết quả mô hình held-out; bản biên tập không truy cập nội dung validation/TEST.

TRAIN có 730 cặp qrel dương đã biết, 694 trong pool, và 29 truy vấn không có dương đã biết trong pool. Mỗi truy vấn có 80 mục tiêu: 51.760 mẫu. Điền trung vị fold huấn luyện dùng 0 cho cột toàn thiếu. Mọi mô hình trừ M0 thêm cờ thiếu. Ridge còn chuẩn hóa theo mean/SD tổng thể của fold huấn luyện; cây không chuẩn hóa. Weighted tái sử dụng đúng trạng thái tiền xử lý không trọng số gốc.

Bảng dưới giữ sáu cấu hình cố định. ID truy vấn sắp theo số, xáo bằng Python random.Random(20261205), rồi lấy chỉ số sau xáo modulo năm. Fold ngoài có 130,130,129,129,129 truy vấn; phần huấn luyện có 517 hoặc 518. Mỗi ứng viên nhận một dự đoán OOF cho mỗi cấu hình. Giữ mọi mẫu; không lấy mẫu lại, tìm tham số, early stopping hoặc fit cuối toàn TRAIN.

LightGBM 4.6.0 dùng GBDT hồi quy CPU, 80 cây, 15 lá, sâu 4, learning rate 0,05, min_child_samples 80, reg_lambda 1, max_bin 63, subsample và colsample_bytree 1, n_jobs 2, random_state 20261205, deterministic=True, force_col_wise=True, verbosity −1. Ridge dùng alpha=1, solver=svd, fit_intercept=True, copy_X=True, max_iter=None, tol=1e−4, positive=False, random_state=None. W-M2/W-M3 chỉ đổi trọng số mục tiêu: nhãn 0 nhận 1, cả hai dấu khác 0 nhận 5. Mục tiêu, fold, đặc trưng, chính sách giữ nguyên.

30 lần fit được lưu trong 55 tệp: 25 booster cây và 30 JSON tiền xử lý/mô hình, gồm năm trạng thái Ridge. Đây là artifact nghiên cứu, không phải checkpoint triển khai. Phiên bản: Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1 và scikit-learn 1.9.1. Cache CE ghi cross-encoder/ms-marco-MiniLM-L-6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a; provenance vẫn OBSERVED_ONLY. Activation CE và nguồn baseline gốc chưa hoàn chỉnh. Dense dùng embedding all-MiniLM-L6-v2 chuẩn hóa, revision lịch sử chưa ghim. Không sinh lại truy hồi, embedding hoặc suy luận CE.

Mean chất lượng cho mọi truy vấn trọng số bằng nhau. E13 định nghĩa mẫu số: precision dương là swap hữu ích/số swap; harm và utility trung bình dùng mọi truy vấn; không đổi gồm swap trung tính và từ chối; MAE dùng mục tiêu ứng viên. Full-100 không cùng chi phí; oracle không triển khai được. Random Single-swap là kỳ vọng đều chính xác trên 80 hành động, không phải một lần lấy mẫu. Chi tiết ở [ma trận thực nghiệm](experiment_matrix.md), [danh mục artifact](artifact_inventory.md), [hướng dẫn tái lập](reproduction_guide.md).
''',old.dataset_table+'\n\n'+training_table()+'\n\n'+old.metric_formulas)
add('Feasibility Analysis','Phân tích khả thi',r'''
There are 965 positive, 576 negative and 50,219 numerical-zero targets (97.0228%). Only 37 queries admit a positive swap; 63 admit a harmful swap, one admits both, and 548 have only zero targets. No positive improvement exists on 610 queries under the tested action space. These constrain opportunity, not complete relevance.

Feasibility Prefix-20 nDCG@10 is 0.7018923994571848; restricted oracle reaches 0.721180855610712. Mean headroom 0.01928845615352714 has 95% paired-bootstrap CI [0.012195211986694092, 0.02699398341426738]. The frozen gate required lower CI>0.005 and at least max(33,ceil(0.05n)) opportunity queries. Its 37 queries exceed the minimum 33. GO authorized only the bounded learning pilot. Baseline differences around 1e−16 between phases reflect floating-point order, not quality changes.

Judgment coverage limits the proxy. Repeated baseline Top-10 slots contain 47,680 judged/517,600; swapped slots contain 47,528 judged. Changed membership has 604 judged/37,768, and changed positions 1,630 judged/95,728. All 1,541 nonzero labels involve known-positive position changes; 937 of 965 positive swaps insert UNJUDGED documents. Positive utility can therefore result from removing a distractor and changing other positions, without proving that the inserted document is relevant. UNJUDGED is not confirmed negative.
''',r'''
Có 965 mục tiêu dương, 576 âm, 50.219 bằng 0 về số học (97,0228%). Chỉ 37 truy vấn có swap dương; 63 có swap hại, một truy vấn có cả hai, 548 chỉ có mục tiêu 0. Không có cải thiện dương trên 610 truy vấn trong không gian hành động đã thử. Đây là giới hạn cơ hội, không mô tả liên quan đầy đủ.

nDCG@10 Prefix-20 trong khả thi bằng 0,7018923994571848; oracle giới hạn đạt 0,721180855610712. Headroom trung bình 0,01928845615352714 có CI bootstrap cặp đôi 95% [0,012195211986694092; 0,02699398341426738]. Gate yêu cầu cận dưới>0,005 và ít nhất max(33,ceil(0,05n)) truy vấn có cơ hội. 37 truy vấn vượt tối thiểu 33. GO chỉ cho phép pilot học có giới hạn. Sai khác baseline khoảng 1e−16 giữa pha là do thứ tự số thực, không phải đổi chất lượng.

Độ phủ phán xét giới hạn proxy. Các vị trí Top-10 baseline lặp lại có 47.680 được phán xét/517.600; sau swap có 47.528 được phán xét. Thành viên đổi có 604 được phán xét/37.768; vị trí đổi có 1.630 được phán xét/95.728. Cả 1.541 nhãn khác 0 có đổi vị trí dương đã biết; 937 trong 965 swap dương chèn UNJUDGED. Utility dương có thể do bỏ distractor và đổi vị trí khác, không chứng minh tài liệu chèn liên quan. UNJUDGED không phải âm đã xác nhận.
''',distribution_table()+'\n\n'+old.quantiles)
add('Experimental Results and Statistical Analysis','Kết quả thực nghiệm và phân tích thống kê',r'''
**Ranking and selection.** The tables retain all six trained configurations and principal references on the same 647 queries. M3 reaches nDCG@10 0.704309 versus Prefix-20 0.701892. Its 475 swaps yield 13 improved and 12 harmed queries, 450 neutral swaps and 172 abstentions: 622 unchanged-quality queries. M2 swaps 640 times with 16 useful and 13 harmful actions. M1 has the highest learned-policy point estimate, but was not the registered promotion candidate and is not promoted post hoc. Full-100 uses five times the logical pairs and has lower observed quality; this is not a universal finding about large pools.

**Registered inference.** The standard family contains M3−Prefix and M3−M2. The later weighted family contains W-M3−Prefix, W-M3−M3 and W-M3−W-M2. E14 specifies 10,000 paired query bootstrap resamples, marginal 95% percentile intervals, two-sided sign-flip p-values and Holm correction within each family. Standard/weighted evaluation uses NumPy SeedSequence(20261205).spawn(2): child 0 for bootstrap indices, child 1 for 10,000 sign flips, shared within an evaluation. Feasibility uses Python random.Random(20261205). Sign-flip comparison uses tolerance 1e−15 and +1 correction. These saved results are reused, not recalculated.

Baseline categories remain: meaningful improvement requires Holm p<0.05 and lower CI>0.005; practically small improvement requires p<0.05, lower CI>0 and point<0.005; positive but uncertain practical magnitude requires p<0.05, lower CI>0, point≥0.005 and lower CI≤0.005; degradation requires p<0.05 and upper CI<0; otherwise inconclusive. Standard advancement additionally requires positive significant M3−M2; weighted advancement also requires positive significant W-M3−M3 and W-M3−W-M2. Unrounded values govern decisions. Families are not merged into five tests; CIs are not simultaneous Holm-adjusted intervals.

All registered intervals include zero. M3's baseline gain 0.002416 is below the practical point threshold, Holm p=0.767123. W-M3's gain 0.003097 is also below it, Holm p=0.608739. These are inconclusive findings, not confirmed practically small improvements, equivalence, or proof that useful gains are impossible. Pool ablations M3−M2=0.001699 and W-M3−W-M2=0.002932 are unsupported. Each tests joint addition of eight pool and seven relative features, not individual-feature causality.

**Random and oracle.** Uniform random expected nDCG is 0.700867 with positive precision 1.864374%; query-mask-matched controls are descriptive. Random expected-policy query signs 37/62/548 differ from expected realized positive/negative/neutral counts 12.0625/7.2/627.7375 (=label counts/80). The historical weighted neutral field 548 denotes the former, not realized neutral swaps; it is clarified without editing the artifact. Oracle-gap ratios are ratios of mean gains, not fractions of correctly identified queries.

**Fixed weighting.** Weight masses are 50,219 zero, 4,825 positive and 2,880 negative, totaling 57,924; weighting does not change zero-label frequency. W-M2 falls slightly below M2; W-M3 gains only 0.000680 over M3, Holm p=0.731727. W-M3 swaps 510 times: 15 useful, 12 harmful and 483 neutral. The net 35 extra swaps comprise net 33 neutral and two useful actions; positive precision changes from 2.736842% to 2.941176%. This does not establish improved identification.

The masks are not nested: W-M3 adds 68 swaps (67 neutral, one useful), ceases 33 (32 neutral, one previous harm), changes candidates on 114 still-swapped queries (three better, three worse), and retains 432 decisions. The transition table includes both weighted models. Since the 1/5/5 follow-up was designed after observing the standard pilot, its findings are exploratory. No alternative weights or thresholds were searched afterward.

**Prediction and cost.** Every trained model's overall MAE is worse than the always-zero predictor (0.005541055948589235). Always-zero abstains everywhere and reproduces Prefix-20. Signed-group errors, prediction mean/dispersion and candidate-positive rates expose errors hidden by zero dominance. Standard RMSE is saved; weighted RMSE was not recorded and is not regenerated. All learned selectors use 20 CE pairs: 80% logical pair reduction and factor-five compression versus Full-100, not measured latency speedups.

Selector times measure transform→predict→argmax after warm-up, excluding retrieval and I/O. Combined times add full-schema construction even for smaller models. W-M3's high mean/P95 relative to median is not a controlled weighting effect. Early CPU totals 24.25 s, with maximum sampled phase RSS 170.0625 MiB. RSS is sampled, not an exact high-water mark. Weighted timing stops before figure/report rendering; initial and late imports have different timing boundaries. No new CE timing exists. The [existing figure inventory](seminar_report_handoff.md) describes both quality–cost figures; source-only readers retain all numerical tables without them.
''',r'''
**Xếp hạng và lựa chọn.** Các bảng giữ sáu cấu hình huấn luyện và tham chiếu chính trên cùng 647 truy vấn. M3 đạt nDCG@10 0,704309 so Prefix-20 0,701892. 475 swap tạo 13 truy vấn cải thiện, 12 hại, 450 swap trung tính và 172 lần từ chối: 622 truy vấn không đổi chất lượng. M2 swap 640 lần với 16 hữu ích, 13 hại. M1 có ước lượng điểm cao nhất trong chính sách học nhưng không phải ứng viên tiến bước đăng ký nên không chọn sau kết quả. Full-100 dùng số cặp logic gấp năm, chất lượng quan sát thấp hơn; không suy ra pool lớn luôn kém.

**Suy luận đăng ký.** Họ chuẩn gồm M3−Prefix và M3−M2. Họ weighted sau đó gồm W-M3−Prefix, W-M3−M3 và W-M3−W-M2. E14 mô tả 10.000 bootstrap cặp đôi theo truy vấn, CI phân vị biên 95%, p-value hoán dấu hai phía và Holm riêng từng họ. Đánh giá chuẩn/weighted dùng NumPy SeedSequence(20261205).spawn(2): con 0 cho chỉ số bootstrap, con 1 cho 10.000 hoán dấu, dùng chung trong mỗi đánh giá. Khả thi dùng Python random.Random(20261205). So sánh hoán dấu dùng dung sai 1e−15 và hiệu chỉnh +1. Chỉ tái sử dụng kết quả lưu, không tính lại.

Phân loại baseline giữ nguyên: cải thiện có ý nghĩa cần p Holm<0,05, cận dưới CI>0,005; cải thiện nhỏ thực tiễn cần p<0,05, cận dưới>0, điểm<0,005; dương chưa chắc độ lớn thực tiễn cần p<0,05, cận dưới>0, điểm≥0,005, cận dưới≤0,005; suy giảm cần p<0,05, cận trên<0; còn lại chưa kết luận. Tiến bước chuẩn còn cần M3−M2 dương có ý nghĩa; weighted còn cần W-M3−M3, W-M3−W-M2 dương có ý nghĩa. Dùng số chưa làm tròn. Không gộp họ thành năm kiểm định; CI không phải khoảng đồng thời hiệu chỉnh Holm.

Mọi khoảng đăng ký chứa 0. Gain M3 so baseline 0,002416 dưới ngưỡng điểm thực tiễn, p Holm=0,767123; W-M3 tăng 0,003097 cũng dưới ngưỡng, p Holm=0,608739. Đây là chưa kết luận, không phải cải thiện nhỏ đã xác nhận, tương đương hoặc chứng minh lợi ích hữu ích bất khả thi. Ablation M3−M2=0,001699 và W-M3−W-M2=0,002932 chưa được hỗ trợ. Mỗi so sánh kiểm tra thêm chung tám đặc trưng pool và bảy tương đối, không xác lập nhân quả từng đặc trưng.

**Random và oracle.** Random đều có nDCG kỳ vọng 0,700867, precision dương 1,864374%; control cùng mask chỉ là mô tả. Dấu truy vấn chính sách kỳ vọng 37/62/548 khác số swap dương/âm/trung tính thực hiện kỳ vọng 12,0625/7,2/627,7375 (=số nhãn/80). Trường neutral 548 lịch sử weighted thuộc cách thứ nhất, không phải swap trung tính thực hiện; chỉ giải thích, không sửa artifact. Tỷ lệ oracle-gap là tỷ lệ mean gain, không phải tỷ lệ truy vấn nhận diện đúng.

**Trọng số cố định.** Khối lượng trọng số là 50.219 cho 0, 4.825 dương, 2.880 âm, tổng 57.924; trọng số không đổi tần suất nhãn 0. W-M2 giảm nhẹ so M2; W-M3 chỉ tăng 0,000680 so M3, p Holm=0,731727. W-M3 swap 510 lần: 15 hữu ích, 12 hại, 483 trung tính. Tăng ròng 35 swap gồm tăng ròng 33 trung tính, hai hữu ích; precision dương từ 2,736842% lên 2,941176%. Chưa chứng minh nhận diện tốt hơn.

Mask không lồng nhau: W-M3 thêm 68 swap (67 trung tính, một hữu ích), dừng 33 (32 trung tính, một hại cũ), đổi ứng viên trên 114 truy vấn vẫn swap (ba tốt hơn, ba tệ hơn), giữ 432 quyết định. Bảng chuyển trạng thái giữ cả hai mô hình weighted. Theo dõi 1/5/5 được thiết kế sau khi xem pilot chuẩn nên kết quả là thăm dò. Không tìm trọng số hoặc ngưỡng khác sau đó.

**Dự đoán và chi phí.** MAE tổng thể mọi mô hình kém hơn dự đoán luôn 0 (0,005541055948589235). Luôn 0 từ chối mọi swap, tái hiện Prefix-20. Sai số theo dấu, mean/độ phân tán dự đoán và tỷ lệ dự đoán ứng viên dương thể hiện lỗi bị che bởi nhãn 0. Có RMSE chuẩn đã lưu; weighted chưa ghi nên không sinh lại. Mọi bộ chọn học dùng 20 cặp CE: giảm 80% cặp logic, nén năm lần so Full-100, không phải tăng tốc độ trễ đã đo.

Đo selector gồm transform→predict→argmax sau warm-up, loại truy hồi và I/O. Thời gian tổng cộng dựng toàn schema cả với mô hình nhỏ. Mean/P95 W-M3 cao hơn median không phải tác động trọng số đã kiểm soát. CPU sớm tổng 24,25 s, RSS lấy mẫu cực đại giữa pha 170,0625 MiB. RSS là lấy mẫu, không phải high-water mark chính xác. Timer weighted dừng trước dựng hình/báo cáo; import ban đầu và muộn có biên đo khác nhau. Không có phép đo CE mới. [Danh mục hình](seminar_report_handoff.md) mô tả hai hình chất lượng–chi phí; người đọc chỉ nguồn vẫn có mọi bảng số.
''')
add('Discussion and Limitations','Thảo luận và hạn chế',r'''
The central finding is the gap between oracle actions and reliable selection: useful labels are rare, learned models swap frequently, and most actions are metric-neutral. Squared-error learning with abundant zeros and maximizing 80 imperfect predictions plausibly contribute. The schema omits an explicit full C20 feature vector and live CE behavior. These are hypotheses, not demonstrated causes; no alternative objective, threshold or context was tested.

The cases below illustrate both directions. M3 query 18 improves with an UNJUDGED insertion; query 199 removes a known relevant C20 and loses all baseline nDCG. Query 186 is missed by M3 but recovered by W-M3, whereas query 178 loses a formerly useful action; query 14 adds a neutral weighted swap. Cases use the smallest numeric query ID per fixed category for documentation, not tuning. No semantic causal explanation or manual relevance annotation was added.

Whole-query folds, fold-local preprocessing and frozen OOF decisions reduce direct leakage. However, overlapping training folds make inference conditional on fitted models; bootstrap excludes refit uncertainty, and sign-flip inference requires exchangeability/symmetry. Holm applies only to registered primary families, not all secondary analyses. Only 37 queries support positive opportunity; weighting follows observed standard results.

Incomplete positive-only qrels and cached CE limit construct validity. Neutral metrics can hide unjudged relevance changes; positive utility need not identify relevant insertions. Hashes and baseline parity establish consistency, not independent full lineage: cache provenance is OBSERVED_ONLY. Historical embedding revision, CE activation and baseline versions remain incomplete. One dataset, one K, one CE cache and TRAIN OOF do not establish independent validation, TEST, cross-domain or live agentic performance.

These findings do not establish that all weighting or pool-aware learning is ineffective. They establish insufficient evidence for the tested bounded setup. Action context, decision-aligned losses and calibrated abstention are future proposals requiring separate prospective protocols and new authorized evidence. No further search is part of this closure. Exact claims and reproducibility limits remain in the [evidence matrix](claims_evidence_matrix.md), [inventory](artifact_inventory.md) and [reproduction guide](reproduction_guide.md).
''',r'''
Phát hiện trung tâm là khoảng cách giữa hành động oracle và lựa chọn đáng tin cậy: nhãn hữu ích hiếm, mô hình swap thường xuyên, phần lớn trung tính theo metric. Học bình phương sai số với nhiều nhãn 0 và lấy max của 80 dự đoán không hoàn hảo có thể góp phần. Schema thiếu vector đầy đủ tường minh C20 và hành vi CE trực tiếp. Đây là giả thuyết, không phải nguyên nhân chứng minh; chưa thử mục tiêu, ngưỡng hoặc ngữ cảnh khác.

Các ca dưới minh họa cả hai chiều. M3 truy vấn 18 cải thiện khi chèn UNJUDGED; truy vấn 199 bỏ C20 dương đã biết, mất toàn nDCG baseline. Truy vấn 186 bị M3 bỏ lỡ nhưng W-M3 phục hồi, còn truy vấn 178 mất hành động hữu ích cũ; truy vấn 14 thêm swap weighted trung tính. Chọn ID số nhỏ nhất mỗi nhóm cố định để minh họa, không chỉnh mô hình. Không thêm giải thích nhân quả ngữ nghĩa hoặc phán xét liên quan thủ công.

Fold nguyên truy vấn, tiền xử lý trong fold và quyết định OOF đóng băng giảm rò rỉ trực tiếp. Tuy nhiên tập huấn luyện chồng lấn làm suy luận điều kiện theo mô hình; bootstrap không gồm bất định refit, hoán dấu cần trao đổi/đối xứng. Holm chỉ cho các họ chính đăng ký, không mọi phân tích phụ. Chỉ 37 truy vấn có cơ hội dương; thiết kế trọng số đến sau kết quả chuẩn.

Qrels chỉ dương chưa đầy đủ và CE cache giới hạn giá trị cấu trúc. Metric trung tính có thể che thay đổi liên quan chưa phán xét; utility dương không nhất thiết nhận diện chèn liên quan. Hash và parity chỉ cho nhất quán, không đầy đủ nguồn độc lập: provenance cache là OBSERVED_ONLY. Revision embedding, activation CE và phiên bản baseline chưa hoàn chỉnh. Một bộ dữ liệu, một K, một cache CE và OOF TRAIN không chứng minh hiệu quả validation độc lập, TEST, miền khác hoặc agentic trực tiếp.

Không suy ra mọi weighting hoặc học pool-aware vô hiệu; chỉ chưa đủ bằng chứng trong thiết lập đã thử. Ngữ cảnh hành động, loss gắn quyết định và từ chối hiệu chuẩn là đề xuất sau cần protocol tiền cứu riêng, bằng chứng mới được cho phép. Không tìm tiếp trong phạm vi này. [Ma trận bằng chứng](claims_evidence_matrix.md), [danh mục](artifact_inventory.md), [hướng dẫn tái lập](reproduction_guide.md) giữ luận điểm và giới hạn chính xác.
''',cases_table())
add('Research Contributions','Đóng góp nghiên cứu',r'''
The methodological contribution is controlled policy-dependent signed utility: replacing original C20 separates relevance from marginal subset value, while the restricted oracle separates attainable headroom from feature-based learnability. Candidate/pool/relative schemas make pool awareness an explicit fixed-budget ablation.

Implementation contributions are deterministic labels and integrity checks, six query-grouped OOF configurations, fold-local preprocessing, strict single-swap selection, objective weighting and saved fold states. Historical test records report 8 early, 9 standard and 7 weighted tests; none was rerun for this revision. Exact summaries, cases, model metadata and bilingual documentation form a traceable research package.

The empirical contribution is bounded negative/inconclusive evidence: sparse supervision and substantial oracle headroom coexist with unsupported learned improvement; fixed weighting mainly adds neutral actions. This narrows defensible claims and supplies reusable diagnostics. It is not a state-of-the-art, global novelty, causal feature-importance or accepted-deployment claim. Technical completion does not require declaring a successful selector.
''',r'''
Đóng góp phương pháp là utility có dấu phụ thuộc chính sách được kiểm soát: thay C20 gốc tách liên quan khỏi giá trị biên tập con, oracle giới hạn tách headroom hành động khỏi khả năng học bằng đặc trưng. Schema ứng viên/pool/tương đối biến pool-aware thành ablation tường minh cùng ngân sách.

Đóng góp cài đặt gồm nhãn xác định và kiểm tra toàn vẹn, sáu cấu hình OOF theo nhóm truy vấn, tiền xử lý trong fold, một swap chặt chẽ, trọng số mục tiêu và trạng thái fold đã lưu. Hồ sơ lịch sử ghi 8 kiểm thử sớm, 9 chuẩn, 7 weighted; bản biên tập không chạy lại. Tóm tắt chính xác, ca minh họa, metadata mô hình và tài liệu song ngữ tạo gói nghiên cứu truy vết.

Đóng góp thực nghiệm là bằng chứng âm/chưa kết luận có giới hạn: giám sát thưa, headroom oracle đáng kể cùng tồn tại với chưa chứng minh cải thiện học; trọng số cố định chủ yếu thêm hành động trung tính. Kết quả giới hạn đúng tuyên bố, cung cấp chẩn đoán tái sử dụng. Không tuyên bố tiên tiến nhất, mới toàn lĩnh vực, nhân quả feature importance hoặc triển khai được chấp nhận. Hoàn thành kỹ thuật không đòi hỏi bộ chọn thành công.
''')
add('Conclusion and Relationship to Improvement 3','Kết luận và quan hệ với Improvement 3',r'''
Improvement 2C is **CLOSED_WITH_INCONCLUSIVE_FINDINGS**. Labels, feasibility and both bounded pilots are complete; no learned selector is accepted for advancement/deployment. Oracle gain 0.019288 establishes restricted TRAIN headroom, but M3/W-M3 baseline gains 0.002416/0.003097 fail the practical/statistical rules. All five registered intervals include zero; neither pool ablation supports benefit. The fixed weighting experiment supplies insufficient evidence to advance utility learning, not permission to tune another weight after observing outcomes.

The intended separate-system handoff allows S0 static Prefix, S1 static Full and S3 agentic incremental without an accepted learned selector. S2 static learned and S4 agentic learned remain unavailable. AG5.2 is deferred and NOT_AUTHORIZED. This is an intended relationship, not verification of Improvement 3; its worktree was not accessed or modified. Independent learned-selector VALIDATION, TEST and cross-domain evaluation remain NOT_EXECUTED.

The [closure JSON](research_closure.json) and [final decision](final_research_decision.md) are unchanged. Use the [Seminar handoff](seminar_report_handoff.md), [exact ranking results](verified_results.csv) and [registered comparisons](registered_comparisons.csv). Both original 20-chapter reports remain byte-for-byte in the [documentation archive](../archive/README.md), including detailed algorithms, feature appendices and saved parameters. This is the primary reading edition; raw experimental artifacts remain separate reproducibility dependencies, not Git-retained data.
''',r'''
Improvement 2C ở trạng thái **CLOSED_WITH_INCONCLUSIVE_FINDINGS**. Nhãn, khả thi và hai pilot đã hoàn thành; không chấp nhận bộ chọn học để tiến bước/triển khai. Gain oracle 0,019288 cho headroom TRAIN giới hạn, nhưng gain M3/W-M3 so baseline 0,002416/0,003097 không đạt quy tắc thực tiễn/thống kê. Cả năm khoảng đăng ký chứa 0; không ablation pool nào hỗ trợ lợi ích. Trọng số cố định chưa đủ bằng chứng để tiến bước học utility, không cho phép chỉnh trọng số sau khi xem kết quả.

Bàn giao hệ thống riêng dự kiến cho S0 Prefix tĩnh, S1 Full tĩnh, S3 agentic tăng dần tiếp tục mà không cần bộ chọn học được chấp nhận. S2 học tĩnh, S4 agentic học chưa khả dụng. AG5.2 hoãn và NOT_AUTHORIZED. Đây là quan hệ dự kiến, không xác minh Improvement 3; không truy cập hoặc sửa worktree đó. Đánh giá bộ chọn độc lập trên VALIDATION, TEST và miền khác vẫn NOT_EXECUTED.

[JSON đóng nghiên cứu](research_closure.json), [quyết định cuối](final_research_decision.md) giữ nguyên. Dùng [bàn giao Seminar](seminar_report_handoff.md), [kết quả chính xác](verified_results.csv), [so sánh đăng ký](registered_comparisons.csv). Hai báo cáo 20 chương gốc giữ nguyên từng byte trong [kho tài liệu](../archive/README.md), gồm thuật toán chi tiết, phụ lục đặc trưng và tham số đã lưu. Đây là bản đọc chính; artifact thực nghiệm thô vẫn là phụ thuộc tái lập riêng, không thành dữ liệu lưu Git.
''')
TABLES=[('Ranking quality / Chất lượng',quality_table()),('Swaps and realized utility / Swap và utility',swap_table()),('Registered paired comparisons / So sánh đăng ký',stats_table()),('Query-mask-matched random / Random cùng mask',old.random_controls),('Oracle gap / Khoảng cách oracle',old.oracle_gaps),('Prediction diagnostics / Chẩn đoán dự đoán',prediction_table()),('Saved standard RMSE / RMSE chuẩn',old.rmse),('Weighted transitions / Chuyển trạng thái weighted',old.transitions),('Selector overhead / Chi phí chọn',overhead_table()),('Pipeline resources / Tài nguyên pipeline',resources_table())]

def main() -> None:
    """Preserve original bytes and update only authorized documentation."""
    assert len(SECTIONS)==8
    ARCHIVE.mkdir(exist_ok=True)
    archives={};before={};after={}
    for lang in ('en','vi'):
        current=F/f'improvement_2c_final_report_{lang}.md'
        archived=ARCHIVE/f'improvement_2c_comprehensive_report_{lang}.md'
        if not archived.exists():
            raw=current.read_bytes()
            assert len(re.findall(r'^## (?:Chapter|Ch\u01b0\u01a1ng) \d+',raw.decode('utf-8'),re.M))==20
            archived.write_bytes(raw)
            assert archived.read_bytes()==raw
        raw=archived.read_bytes();before[lang]=len(raw.decode('utf-8').split())
        archives[lang]={'path':archived.relative_to(ROOT).as_posix(),'sha256':digest(raw),'bytes':len(raw),'words':before[lang]}
    for lang in ('en','vi'):
        vi=lang=='vi'
        title='# PoolAdapt — Improvement 2C: '+('Báo cáo nghiên cứu cuối cùng' if vi else 'Final Research Report')
        intro=('Bản đọc cô đọng, 14-12-2026. Phạm vi: bằng chứng TRAIN lưu từ 2C.0–2C.4B; không thực nghiệm mới. Hai ngôn ngữ dùng cùng phương trình và bảng số. Bảng làm tròn để đọc; CSV giữ độ chính xác gốc. Mục tiêu khoảng 8–12 trang tương đương; phân trang tùy định dạng xuất.' if vi else 'Condensed reading edition, 14 December 2026. Scope: preserved TRAIN evidence from 2C.0–2C.4B; no new experiments. Both languages share equations and numerical tables. Tables use display rounding; CSVs preserve source precision. Target: approximately 8–12 pages equivalent; pagination depends on export formatting.')
        parts=[title,intro,'\n'.join(f'{i}. [{s[1] if vi else s[0]}](#section-{i})' for i,s in enumerate(SECTIONS,1))]
        for i,(en,vn,e,v,shared) in enumerate(SECTIONS,1):
            parts.extend([f'<a id="section-{i}"></a>',f'## {i}. '+(vn if vi else en),v if vi else e])
            if shared:parts.append(shared)
            if i==5:
                parts.append(old.statistics_math)
                for caption,numeric in TABLES:parts.extend(['**'+caption+'**',numeric])
        output='\n\n'.join(parts).strip()+'\n'
        (F/f'improvement_2c_final_report_{lang}.md').write_text(output,encoding='utf-8')
        after[lang]=len(output.split())
        assert len(re.findall(r'^## \d+\.',output,re.M))==8
        assert all(f'E{i:02}' in output for i in range(1,15))
        assert all(n in output for n in ('M0','M1','M2','M3','W-M2','W-M3','CLOSED_WITH_INCONCLUSIVE_FINDINGS','0.005'))
        assert all(numeric in output for _,numeric in TABLES)
    text='''# Comprehensive documentation archive

The two original 20-chapter reports are preserved byte-for-byte from the completed 2C.5 documentation snapshot. They are historical reference editions; the current primary reports have eight sections.

- [Original English comprehensive report](improvement_2c_comprehensive_report_en.md)
- [Báo cáo tiếng Việt toàn diện gốc](improvement_2c_comprehensive_report_vi.md)
- [Current concise English report](../final/improvement_2c_final_report_en.md)
- [Báo cáo tiếng Việt cô đọng hiện tại](../final/improvement_2c_final_report_vi.md)

Archival bytes were not rewritten to change their original relative links. Experiment links retain the same directory depth; sibling documentation links in the archived text originally resolved under docs/final. Use the current [feature dictionary](../final/feature_dictionary.md), [experiment matrix](../final/experiment_matrix.md), [claims matrix](../final/claims_evidence_matrix.md), [inventory](../final/artifact_inventory.md), [reproduction guide](../final/reproduction_guide.md), [Seminar handoff](../final/seminar_report_handoff.md) and [decision](../final/final_research_decision.md) when following those historical references.

The full saved parameter footer is Appendix B and the four algorithms are in Chapter 4 of these archived editions. Experimental results, protocols, model artifacts and decisions were not modified. Old 2C.5 manifests remain historical snapshots; current reports/navigation intentionally differ from their recorded documentation hashes. Do not rerun historical closure builders over the concise editions. The [revision record](../final/report_refactor_summary.json) records archive checksums and word counts.
'''
    (ARCHIVE/'README.md').write_text(text,encoding='utf-8')
    p=BASE/'README.md';text=p.read_text(encoding='utf-8-sig')
    text=text.replace('Complete English report — 20 chapters','Concise English report — 8 sections').replace('Báo cáo tiếng Việt đầy đủ — 20 chương','Báo cáo tiếng Việt cô đọng — 8 phần')
    nav='- [Original comprehensive reports — documentation archive](docs/archive/README.md)'
    if nav not in text:text=text.replace('## Research interpretation',nav+'\n\n## Research interpretation')
    p.write_text(text,encoding='utf-8')
    p=F/'seminar_report_handoff.md';text=p.read_text(encoding='utf-8-sig')
    text=text.replace('Full-report chapters','Archived comprehensive chapters')
    text=text.replace('Both full reports carry the same20chapters and appendices.','The archived comprehensive reports carry the same 20 chapters and appendices; current primary reports have eight sections.')
    text=text.replace('The authoritative complete equations E01–E14 and four algorithm listings are in Chapter4 of both full reports; label/feature details are expanded in Chapters5 and7. Equation names below preserve that inventory.','Equations E01–E14 remain in Sections 2, 3 and 5 of the concise reports. Four full algorithms remain in Chapter 4 of the archived comprehensive reports; chapter references below refer to that archive.')
    note='**Edition navigation / Điều hướng phiên bản:** Current final reports have eight sections. Chapter-number references below refer to the [archived comprehensive editions](../archive/README.md). Hai báo cáo hiện tại có tám phần; số chương bên dưới trỏ tới bản toàn diện lưu trữ.'
    if note not in text:text=text.replace('\n\nThis is a ready-to-adapt','\n\n'+note+'\n\nThis is a ready-to-adapt',1)
    p.write_text(text,encoding='utf-8')
    p=F/'experiment_matrix.md';text=p.read_text(encoding='utf-8-sig').replace('AppendixB of both final reports','Appendix B of the [archived comprehensive reports](../archive/README.md)');p.write_text(text,encoding='utf-8')
    p=F/'reproduction_guide.md';text=p.read_text(encoding='utf-8-sig')
    note='**Report edition update:** Current eight-section reading reports are built by `scripts/condense_final_reports.py` using the preserved documentary evidence bundle and existing tables. The older `closure_reports.py`, `closure_handoff.py` and `closure_finalize.py` commands below describe the historical 20-chapter closure; do not rerun them to overwrite or validate the concise edition. That edition is archived unchanged. For an authorized reading-edition update run `python -B improvement/improvement_2C/scripts/condense_final_reports.py` with the existing report interpreter. Its checks do not evaluate models.\n\n'
    if note not in text:text=text.replace('\n\nThis guide','\n\n'+note+'This guide',1)
    p.write_text(text,encoding='utf-8')
    revision=F/'report_refactor_summary.json'
    candidates=sorted(p.relative_to(ROOT).as_posix() for p in BASE.rglob('*') if p.is_file() and '__pycache__' not in str(p))
    if revision.relative_to(ROOT).as_posix() not in candidates:candidates.append(revision.relative_to(ROOT).as_posix());candidates.sort()
    (F/'git_retention_staging_paths.txt').write_text('\n'.join(candidates)+'\n',encoding='utf-8')
    p=F/'final_git_retention_audit.md';text=p.read_text(encoding='utf-8')
    marker='> **Superseded staging-count note:**'
    if marker not in text:text=text.replace('\n\nWorkspace:',f'\n\n{marker} The later owner-requested report refactor retains concise reports and archived originals. The current allowlist contains {len(candidates)} files, superseding this historical audit\'s 46-file count. See the [revision record](report_refactor_summary.json) and [archive](../archive/README.md). Experimental exclusions are unchanged.\n\nWorkspace:',1)
    p.write_text(text,encoding='utf-8')
    record={'task':'Documentation-only eight-section refactor','date':'2026-12-14','word_count_method':'Whitespace-separated UTF-8 units, including tables/math/TOC/markup; Vietnamese is not linguistically word-segmented','before_words':before,'after_words':after,'reduction_percent':{k:round(100*(1-after[k]/before[k]),2) for k in before},'archives':archives,'sections':[{'en':s[0],'vi':s[1]} for s in SECTIONS],'identical_numeric_tables_per_language':len(TABLES),'equations_preserved':'E01–E14 plus sign-flip and Holm formulas','decision':'CLOSED_WITH_INCONCLUSIVE_FINDINGS / NOT_ACCEPTED / UNAVAILABLE','staging_allowlist_files':len(candidates),'historical_results_modified':False,'new_experiments':False,'VALIDATION_or_TEST_accessed':False,'Improvement3_accessed_or_modified':False,'commit_push_or_stage':False,'historical_manifest_note':'Old 2C.5 documentation hashes refer to originals now archived. Historical result manifests are unchanged.'}
    live=[(F/f'improvement_2c_final_report_{lang}.md').read_text(encoding='utf-8') for lang in ('en','vi')]
    paired_tables=[re.findall(r'(?:^\|.*\n)+',text,re.M) for text in live]
    assert paired_tables[0]==paired_tables[1]
    historical=json.loads((D/'manifest.json').read_text(encoding='utf-8'))
    for lang,meta in archives.items():
        original_path=(F/f'improvement_2c_final_report_{lang}.md').relative_to(ROOT).as_posix()
        expected=next(row['sha256'] for row in historical['outputs'] if row['path']==original_path)
        assert meta['sha256']==expected
    record['verification']={'all_tables_identical_between_languages':len(paired_tables[0]),'sections_each':8,'equations_each':14,'archives_match_original_2c5_manifest':True,'saved_comparison_tables_reused_without_statistical_recomputation':True}
    revision.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for meta in archives.values():assert digest((ROOT/meta['path']).read_bytes())==meta['sha256']
    broken=[]
    for p in [F/f'improvement_2c_final_report_{x}.md' for x in ('en','vi')]+[BASE/'README.md',ARCHIVE/'README.md']:
        for url in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if url.startswith(('https:','http:','#')):continue
            target=url.split('#')[0].strip('<>')
            if target and not (p.parent/target).exists():broken.append((p.name,target))
    assert not broken,broken
    print(json.dumps(record,ensure_ascii=True))

if __name__=='__main__':main()
