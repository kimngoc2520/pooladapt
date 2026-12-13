# PoolAdapt 2B Supervision Protocol — Bước 1 (v2.2-draft-r2)

**Trạng thái:** `B1_PENDING_FREEZE_AUDIT`
**Phiên bản:** `2.2-draft-r2`
**Phạm vi:** Protocol cho Candidate Selector Improvement 2B trên SciFact.
**B1 không sinh utility labels và không train model.** Các phase trước đã đọc SciFact TEST qrels; vì vậy TEST không được mô tả là chưa từng mở/untouched. Trong 2B, TEST qrels và TEST CE cache bị khóa hoàn toàn cho selector cho đến TEST gate.

## 1. Quyết định

### 1.1 Kế thừa từ Owner decisions của v2.2

| Hạng mục | Quyết định |
|---|---|
| Model snapshots | Dùng model snapshots đã giải nén tại `results/cross_domain/fiqa_transfer/fiqa_models/` làm pinned reproduction snapshots; đây là thư mục model weights/tokenizer, không phải FiQA embeddings/cache. Historical SciFact linkage vẫn `UNVERIFIED` với Dense và `PARTIALLY_VERIFIED` với CE. |
| Tie-break | Input `(rrf_rank ASC, doc_id ASC)`; final `(ce_score DESC, rrf_rank ASC, doc_id ASC)`. |
| Utility | `observed_qrels_utility`, không gọi là ground-truth utility. |
| Sampling | B ∈ {10,20,30,50}; M=32; seed 42; uniform without replacement. |
| Selector | Một ranking cố định/query, cắt Top-B; không budget input, không model riêng theo B. |
| Ridge | Median imputation + StandardScaler; GroupKFold 5 folds; alpha grid 9 log-spaced values từ 1e-4 đến 1e4. |
| Noise gate (ngưỡng tỷ lệ) | Gate 1 ≥5%, Gate 2 ≥50%; `SE/abs(mean)` report-only. |

### 1.2 Sửa đổi so với v2.2 — chờ Research Owner / giảng viên duyệt

| Hạng mục | Đề xuất |
|---|---|
| Evaluation | K=20 là primary endpoint; primary contrast PoolAdapt vs Fixed Prefix-20; paired bootstrap 10,000 lần và paired sign-flip permutation, α=0.05. Holm chỉ áp dụng cho primary hypothesis đã đăng ký (một contrast); K=10/30/50 là sensitivity, không thay thế primary. |
| Alpha selection | TRAIN CV nDCG@10 tại K=20; hòa thì chọn alpha lớn hơn. |
| Split-half | Pearson theo từng query, coverage ≥50% eligible TRAIN queries, ε=1e-12; τ=0.50 vẫn `PENDING_OWNER_CONFIRMATION`. |

## 2. Split và leakage boundary

- SciFact TRAIN: 647 query IDs; VALIDATION: 162; overlap = 0.
- TEST: 300 IDs còn lại theo audit `queries.jsonl`. Các phase trước đã đọc `qrels/test.tsv`; mức độ sử dụng cụ thể phải đối chiếu execution logs. Không gọi SciFact TEST là untouched/never-opened.
- TEST CE-cache access history hiện chưa được xác minh đầy đủ; không ghi `false` như một sự kiện lịch sử đã chứng minh.
- Đối với protocol 2B, quyền truy cập mới bị khóa: selector, feature/threshold selection, alpha selection, checkpoint selection và utility generation không được dùng TEST qrels hoặc TEST CE cache. Full Reranker TEST results không được cung cấp cho selector.
- B2 chỉ dùng TRAIN IDs và TRAIN qrels. CV group theo `query_id`.
- Trong 2B, VALIDATION chỉ được dùng sau khi pipeline và protocol được freeze. Validation đã được dùng trong CS1/CS-D và K=20 được chọn sau khi xem dữ liệu này. **Kết quả Validation tại K=20 là exploratory**, không phải xác nhận độc lập.
- Nếu VALIDATION gate fail, không chạy TEST.
- TEST chỉ chạy đúng một lần sau khi freeze selector, feature schema, ranking rule, config và split manifests. Không tuning sau TEST.

## 3. Pinned model snapshots và provenance

| Thành phần | Model | Revision | `model.safetensors` SHA-256 |
|---|---|---|---|
| Dense | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae` |

Source bundle ZIP SHA-256 (archive provenance): `9f53167d69bf9e897ff36d7d8335d9ef75b6a6ce2f4e66ac8b282d787709b174`. Model directory hiện dùng sau giải nén: `results/cross_domain/fiqa_transfer/fiqa_models/`. Trước freeze phải xác minh hashes của các file trong thư mục so với model manifest; ZIP hash không thay thế file-level verification.

**Scope clarification:** tên thư mục `fiqa_transfer` chỉ mô tả nơi lưu model bundle trong repo. Các model snapshots này được dùng làm pinned reproduction inputs cho SciFact 2B; không lấy FiQA embeddings, FiQA candidate pools, FiQA qrels hoặc FiQA cache làm input cho SciFact. Metadata Dense cache FiQA được kiểm tra riêng không chứng minh hay phủ định readiness của SciFact artifacts.
Các snapshot được chấp nhận làm pinned snapshots cho reproduction run; điều này **không** chứng minh byte-identical với historical SciFact Phase 2 weights. Historical Dense linkage `UNVERIFIED`; historical CE cache `PARTIALLY_VERIFIED`/`OBSERVED_ONLY`.

**Quy tắc hash CE cache lịch sử:** `17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37` là hash của bản CRLF. Cùng nội dung với line ending LF có hash `283484f13efe716115bba98c686140a51458066f6362a29bb6a82c94327b52f6`. Kiểm tra hash phải chuẩn hóa sang CRLF trước khi so.

**B2 luôn dùng artifacts được tạo mới bằng pinned snapshots**; historical Dense features và CE cache không được tái sử dụng, kể cả khi parity đạt. Historical artifacts chỉ là đối tượng đối chiếu. Parity chỉ mô tả historical-vs-reproduction equivalence, không quyết định việc reuse.

- **Cross-Encoder:** trên mọi candidate pair TRAIN+VALIDATION, `max_abs_delta_score ≤ 1e-4`; Top-10 theo final ranking phải giống hệt ở từng query.
- **Dense + retrieval fusion:** candidate document IDs và `rrf_rank` của pool 100 trùng khớp 100% theo từng query; `max_abs_delta_dense_score ≤ 1e-5`.
- PASS: `BEHAVIORALLY_EQUIVALENT`; FAIL: `PARITY_FAIL`. Trong cả hai trường hợp B2 vẫn dùng artifacts reproduction mới. Historical artifacts được giữ nguyên.
- Parity scope TRAIN+VALIDATION (80,900 pairs nếu đủ 809 queries × 100); không mở TEST qrels/cache.

**BM25/retrieval manifest bắt buộc:** BM25 implementation/version; `k1`, `b`, `epsilon` và tham số khác; tokenizer/analyzer, regex, lowercase, stopword/stemming policy; corpus/index fingerprint; BM25 và Dense retrieval depth trước RRF; RRF `k=60`; tie-break khi retriever scores/ranks hòa. Ghi Dense retrieval implementation/version và search parameters. Runtime manifest phải bao gồm các thông tin này cùng model/library versions, tokenizer revision, dtype, device, batch size, max length, preprocessing và artifact hashes.

## 4. Candidate order và final ranking

- `doc_id` chuẩn hóa thành string; tie-break lexicographic ascending.
- Input order: `(rrf_rank ASC, doc_id ASC)`.
- Mỗi query phải có đúng 100 candidate IDs duy nhất. Duplicate ID là lỗi và phải fail-fast; không deduplicate âm thầm.
- Selector tạo một ranking cố định trên 100 candidates. Với budget B, rerank đúng B candidates đầu ranking đó.
- Final order: `(ce_score DESC, rrf_rank ASC, doc_id ASC)`.
- Lấy Top-10 từ B candidates đã rerank; không append `100-B` candidates chưa rerank.
- CE tie-break không phụ thuộc thứ tự selector trả về.

### 4.1 Selector prediction tie-break

Nếu hai candidates có cùng predicted score, sắp xếp theo `(pred DESC, rrf_rank ASC, doc_id ASC)`. `doc_id` là string, lexicographic ascending. Quy tắc này áp dụng trước khi cắt Top-B. Config định nghĩa duy nhất tại `candidate_ranking.prediction_tie_break`; feature schema chỉ tham chiếu.

## 5. Utility definition

Nhãn: **`observed_qrels_utility`** — utility quan sát theo official qrels hiện có, không phải ground-truth utility.

Với query q, pool P gồm 100 candidates, candidate mục tiêu i, budget B và sample m:

1. Lấy context S gồm B−1 candidates uniform without replacement từ `P \\ {i}`.
2. Lấy replacement r uniform từ `P \\ (S ∪ {i})`.
3. Hai counterfactual sets `S ∪ {i}` và `S ∪ {r}` đều có đúng B unique candidates.
4. Áp dụng final ranking rule tại Mục 4, rồi tính:

\[
d_m = nDCG@10(S^{(m)}\cup\{i\}) -
      nDCG@10(S^{(m)}\cup\{r^{(m)}\})
\]

\[
\hat y_{q,i,B} = \frac{1}{M}\sum_{m=1}^{M}d_m,\qquad
SE_{q,i,B} = \frac{s(d_1,\ldots,d_M)}{\sqrt M}
\]

M=32; RNG `numpy.random.SeedSequence(42)` với stream deterministic theo `(query_id, doc_id, B)`. Sampling không hoàn lại bảo đảm không duplicate trong mỗi context/counterfactual set.

**Unjudged convention:** nDCG được tính theo quy ước `gain = 0` cho cặp không có judgment. Đây là quy ước tính toán, không phải khẳng định cặp đó non-relevant.

**IDCG denominator (quy tắc dùng chung):** `IDCG@10` được tính từ toàn bộ positive judgments của query trong official qrels tương ứng, không chỉ positives xuất hiện trong candidate pool. Positives bị retrieval bỏ sót vẫn nằm trong ideal denominator. Nếu `IDCG@10 = 0`, quy ước `nDCG@10 = 0`; giữ query trong end-to-end evaluation và báo cáo số query có IDCG bằng 0.

29 TRAIN queries không có positive trong pool N=100: utility của counterfactual trong pool bằng 0 theo observed qrels. Loại chúng khỏi utility fitting/noise-gate denominator, nhưng giữ mọi query trong end-to-end VALIDATION/TEST và báo cáo subset có ít nhất một in-pool positive.

**Scalar target cho ranking cố định:** với mỗi `(q,i)`, lấy trung bình không trọng số của bốn utility theo budget:
\[
\hat y_{q,i}=\frac{1}{4}\sum_{B\in\{10,20,30,50\}}\hat y_{q,i,B}
\]
Không dùng trọng số `1/SE²`, không chuẩn hóa theo budget và không thêm budget interaction. Lưu cả bốn utility/SE theo budget để audit; chỉ scalar mean được dùng làm target huấn luyện.

## 6. Label validity và bias

TRAIN audit: 64,700 candidate pairs; 694 judged positive (1.0726%); 0 judged negatives; 64,006 unjudged (98.9274%); 29 queries không có in-pool positive.

`judged-only` là `NOT_FEASIBLE`: qrels chỉ có positive judgments, không có judged negatives và coverage quá thưa để tạo context/replacement cho các budget.

**Systematic bias risk:** relevant-but-unjudged candidates có thể nhận utility âm khi thay thế một judged positive, chỉ vì qrels không ghi nhận chúng. Selector có thể học tránh false-negative tiềm ẩn. Đây là giới hạn của supervision.

**Context-distribution mismatch:** utility labels được ước lượng trên context uniform ngẫu nhiên, trong khi triển khai dùng Top-B do selector lựa chọn. Hai phân phối context khác nhau; vì vậy utility này không phải ước lượng không chệch cho marginal contribution trong context triển khai. Đây là giới hạn ngoại suy cần thảo luận cùng kết quả VALIDATION.

CS2.5 pilot annotations không được dùng làm qrels, utility labels, training labels hoặc validation labels. `NOINFO` không chuyển thành negative.

## 7. Noise gate, training và validation

### 7.1 Noise gate — trước training

**Eligible queries** là TRAIN queries có ít nhất một positive judgment trong candidate pool N=100. Cả ba gates tính trên scalar target `y_hat[q,i]` mà Ridge học: trung bình không trọng số qua bốn budgets. Mẫu số: `N_eligible_queries × 100` scalar candidate targets; gate 2 dùng `N_eligible_queries`. 29 query không eligible bị loại khỏi utility fitting/noise-gate denominator nhưng vẫn ở end-to-end evaluation.

Ba kiểm tra:
1. Fraction scalar candidate targets khác 0 ≥0.05.
2. Fraction eligible queries có ít nhất một scalar candidate target khác 0 ≥0.50.
3. **Split-half reliability:** với từng query eligible, chia 32 contexts của mỗi `(candidate, B)` thành hai nửa deterministic 16+16; tính hai half-means cho từng budget, sau đó lấy mean không trọng số qua bốn budgets để tạo hai scalar vectors `y_half1[q, :]` và `y_half2[q, :]` trên candidates. Chỉ giữ candidate nếu ít nhất một trong hai scalar half-target có `abs(value) > ε`. Tính Pearson correlation **riêng trong từng query** trên các candidate hợp lệ; query không hợp lệ nếu variance của một trong hai vector bằng 0. Gate 3 yêu cầu coverage (số eligible TRAIN queries có correlation hợp lệ / tổng eligible TRAIN queries) ≥0.50 và mean Pearson correlation qua các query hợp lệ ≥ `τ`. Không gộp candidate rows giữa các query.

Dùng `ε=1e-12` để xác định non-zero. `τ` là `PENDING_OWNER_CONFIRMATION`; đề xuất tham khảo `0.50` (Spearman–Brown reliability ≈0.67), chưa được phê duyệt. Owner phải chốt trước khi sinh labels. Nếu coverage không đủ hoặc mean correlation không xác định, gate 3 FAIL. `SE / abs(mean)` vẫn được lưu để mô tả nhưng không dùng làm gate độc lập.

Cả ba kiểm tra phải đạt. Nếu fail: `NOISE_GATE_FAIL`; không train Ridge, không điều chỉnh threshold sau khi thấy kết quả, không mở rộng model family.

### 7.2 Ridge

- Một shared ranking model; không đưa B hoặc `B/100` vào feature vector.
- Chỉ dùng pre-Cross-Encoder features; cấm qrels, CE score, M*, oracle outcomes, teacher Top-10, CS2.5 annotations và post-rerank metrics.
- Preprocessing: `SimpleImputer(strategy="median")` + `StandardScaler()`, fit bên trong từng TRAIN CV fold.
- `GroupKFold(n_splits=5)`, group=`query_id`.
- Alpha grid: 9 giá trị log-spaced từ `1e-4` đến `1e4`.
- Chọn alpha bằng TRAIN grouped CV tại **K=20** (primary endpoint). Với mỗi alpha/fold, train trên 4 folds, dự đoán ranking của held-out fold, lấy Top-20 theo predicted ranking, rồi tính nDCG@10 cho từng eligible held-out query bằng TRAIN qrels và CE scores từ reproduction artifacts đã được xác minh. CV score là mean không trọng số trên các eligible query-level nDCG@10 observations; không gộp candidate rows thành observations độc lập.
- Preprocessing chỉ fit trên training folds. Ghi fold assignments, alpha scores và CV artifacts trước khi mở VALIDATION. Nếu alpha scores hòa theo tolerance/precision rule đã freeze, chọn **alpha lớn hơn** (regularization mạnh hơn). MSE chỉ là diagnostic, không dùng chọn alpha.
- Scalar target huấn luyện là mean không trọng số qua bốn budgets theo Mục 5.

### 7.3 Baselines và metrics

Primary comparison tại **K=20**: PoolAdapt-20 vs Fixed Prefix-20 (matched budget). Random-20 (seeds `{0,1,2,3,4}`) là baseline phụ; Full Reranking K=100 là descriptive reference, không phải quality ceiling và không thuộc primary hypothesis family.

Sensitivity analysis tại K ∈ {10,30,50}: báo cáo PoolAdapt vs Fixed Prefix-K và Random-K với cùng số candidate rerank; trình bày effect size/CI mô tả, không dùng các budget này để thay thế primary contrast hoặc tuyên bố success nếu K=20 không đạt.

Metrics: nDCG@10 primary; Recall@10, MRR@10 secondary; reranked pairs/query, compression ratio, P50/P95 latency, selector latency, selected candidates' RRF-rank distribution và overlap với Fixed Prefix-B.

Compression ratio ở cùng B giống nhau theo định nghĩa, không thể dùng như lợi thế riêng. Latency phải cùng hardware, có warm-up, tách cold/warm cache và ghi cache policy.

### 7.4 Statistical tests

- Primary K=20: paired query bootstrap 10,000 resamples, seed 42; 95% percentile CI cho PoolAdapt-20 − Fixed Prefix-20.
- Primary K=20: paired two-sided sign-flip permutation test trên per-query nDCG@10 differences; α=0.05. Chỉ có một primary contrast đã đăng ký nên Holm correction không làm thay đổi p-value; không áp dụng Holm family bốn budgets.
- K=10/30/50: bootstrap CI/effect sizes báo cáo như sensitivity; không thực hiện các kiểm định này như primary hypotheses và không dùng p-values để chọn budget thắng.
- Random-K là baseline phụ; Full Reranking là descriptive reference; cả hai ngoài primary hypothesis.
- Báo cáo MDE tại K=20 bằng normal approximation:
\[ MDE_{20}=(z_{1-\alpha/2}+z_{1-\beta})\frac{SD(\Delta_{q,20})}{\sqrt n},\quad \alpha=0.05,\quad 1-\beta=0.80. \]
`SD(Δ[q,20])` là sample SD của paired per-query differences trên VALIDATION; `n` là số VALIDATION queries có paired difference hợp lệ. Đây là **sensitivity analysis**, không phải observed power và không phải success gate.
- Zero-positive queries vẫn nằm trong mọi end-to-end comparisons; báo cáo thêm subset analysis.

### 7.5 Validation success gate

Primary success chỉ được đánh giá tại K=20: yêu cầu `ΔnDCG@10 (PoolAdapt-20 − Fixed Prefix-20) > 0` và paired two-sided sign-flip permutation `p < 0.05`. K=10/30/50 không thể thay thế primary endpoint. Nếu K=20 không đạt, dừng và không chạy TEST; không chọn budget sensitivity có kết quả tốt nhất để đổi kết luận.

Validation đã được dùng trong CS1/CS-D và K=20 được chọn sau khi xem dữ liệu này. **Kết quả Validation tại K=20 là exploratory**, không phải xác nhận độc lập.

### 7.6 TEST gate

Chỉ sau khi VALIDATION gate đạt và artifacts đã freeze: chạy TEST đúng một lần với frozen selector/features/models/ranking/config. Không cho selector nhìn Full Reranker TEST results để tune. Nếu power không đủ hoặc CI rộng, kết luận chưa đủ bằng chứng; không gọi đó là tương đương hay kém hơn.

## 8. Freeze checklist

Trước `B1_FROZEN` phải hoàn tất:
- [ ] Protocol/config đồng bộ; không còn proposed/pending cho thiết kế.
- [ ] Scalar target mean không trọng số qua bốn training-utility budgets được đồng bộ trong protocol/config; phân biệt rõ với primary evaluation K=20.
- [ ] Owner chốt τ trước khi sinh utility labels.
- [ ] Unit tests: prediction tie-break; duplicate candidate ID fail-fast; deterministic RNG; per-query split-half Pearson/coverage aggregation; epsilon handling; feature columns không chứa mục thuộc `forbidden` list.
- [ ] IDCG denominator = toàn bộ positive judgments trong official query qrels; `IDCG@10=0` → `nDCG@10=0`.
- [ ] Freeze feature schema/order/preprocessing; ghi whitelist tường minh và test whitelist đối chiếu `forbidden` list.
- [ ] Regenerate Dense/retrieval artifacts và CE scores bằng pinned snapshots; parity chỉ mô tả historical-vs-reproduction equivalence; runtime manifest bao gồm BM25/retrieval.
- [ ] Lưu TRAIN/VALIDATION/TEST query-ID manifests và SHA-256. TEST IDs có thể được manifest hóa; không truy cập TEST qrels/CE cache trong giai đoạn selector development.
- [ ] Decision record, protocol, config, model manifest và split manifests được freeze bằng git tag/commit.
- [ ] Re-audit TEST isolation.

Cho đến khi checklist hoàn tất: `B1_PENDING_FREEZE_AUDIT`; B2 utility generation và training chưa được phép.


## 9. Các mục vẫn pending — không được hiểu là đã freeze

- `τ=0.50`: `PENDING_OWNER_CONFIRMATION`; chỉ là đề xuất, chưa được freeze.
- Feature schema whitelist, công thức/nguồn `local_rrf_margin`, `rank_displacement`, normalization `bm25_score`/`dense_score`: chờ source-code audit.
- BM25/retrieval implementation parameters và index fingerprint: chờ source/artifact audit.
- Runtime metadata, artifact hashes, split-manifest hashes và Git tag/commit: chỉ điền sau khi artifacts thực tế được kiểm tra.


## 10. Change note — scope correction and decision alignment

- Thay đổi so với v2.2 (chờ duyệt): split-half Pearson tính theo từng query thay vì gộp candidate; thêm coverage ≥50% và ε=1e-12; K=20 thay Holm 4 budget; alpha chọn tại K=20, hòa lấy alpha lớn hơn.
- Validation đã được dùng trong CS1/CS-D và K=20 được chọn sau khi xem dữ liệu này. **Kết quả Validation tại K=20 là exploratory**, không phải xác nhận độc lập.

- Tài liệu này chỉ đặc tả chuẩn bị B1/B2 trên **SciFact**. FiQA không phải dataset đầu vào của lần chạy này.
- Dense metadata cache FiQA được xem trong trao đổi trước là artifact FiQA-specific và ở trạng thái `INCOMPLETE`; trạng thái đó không được dùng làm bằng chứng về SciFact readiness.
- Model snapshots được lưu trong thư mục `fiqa_transfer/fiqa_models/` là model files dùng làm pinned reproduction inputs; cần kiểm tra file-level hashes trong manifest. Không dùng FiQA embeddings/cache/qrels.
- SciFact TEST qrels đã được đọc trong các phase trước; lịch sử sử dụng chi tiết cần execution-log audit. Protocol 2B khóa mọi truy cập mới của selector vào TEST qrels/CE cache.
- Evaluation/alpha selection đã được đồng bộ theo D04/D06 proposal: K=20 primary, K=10/30/50 sensitivity; Ridge alpha chọn bằng TRAIN CV nDCG@10 tại K=20, tie chọn alpha lớn hơn.
- Approval và freeze chưa hoàn tất; không sinh labels/train cho đến khi blocking items và Research Owner approvals được giải quyết.
