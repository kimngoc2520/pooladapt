# Complete feature dictionary / Từ điển đặc trưng

Exact23 raw fields; model dimensions1/46/16/46. Missingness denominator51,760 eligible TRAIN candidates. Inputs are logged before CE; source generator commit is unavailable, as recorded.

## English

### F01 — `bm25_rank`

| Field / Trường | Value / Giá trị |
| --- | --- |
| Group / Nhóm | candidate |
| Definition / Định nghĩa | r_B(q,d) |
| Input source / Nguồn | candidate_features.csv |
| Value type / Kiểu | ordinal → float64 |
| Normalization / Chuẩn hóa | none |
| Missing eligible TRAIN rows / Số thiếu | 22460/51760 (43.3926%) |
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Lexical retriever order |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Lexical match strength |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Semantic retriever order |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Semantic match strength |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Rank-only reference and candidate position |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Evidence from both retrieval orders |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Magnitude of sparse/dense disagreement |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Direction of source disagreement |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Pool head separation |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Sparse/dense agreement |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Global source-rank agreement |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Score dispersion |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Score concentration inequality |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Lexical redundancy of top candidates |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Top-heavy fusion score distribution |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Pool-average disagreement |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Local position separation |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Relative score extremeness |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Comparable within-pool score position |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Relative score extremeness |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Comparable within-pool score position |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Relative score extremeness |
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
| Missing-value handling / Xử lý thiếu | Keep NaN until training-fold median imputation; all-missing train column uses 0. Append one missingness indicator per column except M0. |
| Motivation / Động cơ | Comparable within-pool score position |
| Available before CE / Có trước CE | Yes / Có; no CE/qrels input |
| Models / Mô hình | M1, M3, W-M3 |
| Source symbol / Mã | improvement/improvement_2C/scripts/pilot_core.py::query_features |

## Tiếng Việt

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
