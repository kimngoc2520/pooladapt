# PoolAdapt — Improvement 2C: Comprehensive Final Research Report

Closure date:14 December2026 (Asia/Saigon). Coverage2C.0–2C.4B;2C.5 consolidates evidence only. No new experiments. Status:CLOSED_WITH_INCONCLUSIVE_FINDINGS / NOT_ACCEPTED. Numbers concern TRAIN unless marked Development or isolated VALIDATION metadata. Display tables round for readability; source CSVs and verified_results.csv/registered_comparisons.csv retain machine precision.

1. [Introduction and research motivation](#chapter-1)
2. [Research questions and frozen hypotheses](#chapter-2)
3. [Dataset and experimental resources](#chapter-3)
4. [Proposed methodology and mathematical formulation](#chapter-4)
5. [Utility labeling and supervision](#chapter-5)
6. [Feasibility analysis and oracle headroom](#chapter-6)
7. [Feature engineering and leakage prevention](#chapter-7)
8. [Model training, implementation and serialized artifacts](#chapter-8)
9. [Evaluation protocol and denominator definitions](#chapter-9)
10. [Standard utility learning results](#chapter-10)
11. [Weighted utility learning](#chapter-11)
12. [Statistical analysis and exact acceptance rules](#chapter-12)
13. [Candidate-pool-aware ablation](#chapter-13)
14. [Failure analysis and research discussion](#chapter-14)
15. [Quality–cost trade-off and computational evidence](#chapter-15)
16. [Research contributions and retained scientific value](#chapter-16)
17. [Relationship to Improvement 3 and intended handoff](#chapter-17)
18. [Limitations and threats to validity](#chapter-18)
19. [Future research directions — not executed](#chapter-19)
20. [Final conclusion and research closure](#chapter-20)

<a id="chapter-1"></a>

## Chapter 1 — Introduction and research motivation

PoolAdapt studies selective Cross-Encoder (CE) reranking when hybrid retrieval produces a large candidate pool. A router can orchestrate retrieval, selection, reranking and generation, but the candidate-selection decision belongs to the PoolAdapt module. A BM25 Top-100 list and a Dense Top-100 list are fused to a pool of N=100. Reranking every query-document pair exposes the system to a larger inference workload than selecting a smaller subset. Improvement 2C investigates subset composition at a fixed logical budget K=20; it does not run an end-to-end agentic RAG deployment or establish latency savings.

The chronological motivation matters. Improvement 2A investigated adaptive allocation of K. Its closure reports the current controller below its matched-cost requirement and does not accept H4 as a replacement; its primary H4-minus-current estimate +0.000373 has CI [−0.002346,+0.003268]. That is a result about a particular allocation investigation, not a universal rejection of adaptive allocation. Improvement 2B closed its registered candidate-level heuristic investigation: none of nine comparisons met all retention criteria, and no learned selector was validated. Its supervision caveats included positive-only qrels and an OBSERVED_ONLY CE cache. Neither historical decision is overwritten by 2C.

2C is a new exploratory extension: instead of copying the CE teacher's preferred documents or predicting relevance directly, construct an offline target describing the change in nDCG@10 caused by a specific candidate replacement. First ask whether useful swaps exist; then ask whether pre-CE features can identify them on held-out queries. The distinction between utility and selection capability is central: an oracle can observe the evaluation outcome, whereas the deployable selector cannot. A fixed-prefix baseline simply selects original RRF ranks1–20. Budget allocation changes how many pairs to score; the tested selection method changes exactly one member while retaining twenty pairs.

This document consolidates 2C.0–2C.4B and closes the bounded research scope. It is the primary Seminar-writing reference, not an authorization for more experiments. Numerical evidence comes from saved artifacts; external literature is background only. The tested configurations provide no accepted deployment selector.



**Evidence / Bằng chứng:** [improvement/improvement_2/docs/improvement_2a_final_decision.md](../../../../improvement/improvement_2/docs/improvement_2a_final_decision.md); [improvement/improvement_2b/supervision_decision.md](../../../../improvement/improvement_2b/supervision_decision.md); [improvement/improvement_2C/docs/2c_research_protocol.md](../../../../improvement/improvement_2C/docs/2c_research_protocol.md).


<a id="chapter-2"></a>

## Chapter 2 — Research questions and frozen hypotheses

The protocols do not label their questions as a numbered H1–H6 hypothesis system. RQ labels in the table are editorial identifiers for the actual questions and decision rules, not newly registered tests. In 2C.2, the operational feasibility hypothesis is that restricted oracle headroom is practically meaningful and supported by enough queries. The proposed threshold δ_min=0.005 and at least max(33,ceil(0.05n)) positive-opportunity queries were frozen before computing utilities. GO requires the lower95% CI above the threshold; an upper bound below the threshold means insufficient headroom; other cases require review.

Before standard training, the amendment fixed M3 as the candidate of interest. The primary nDCG comparisons were M3−Prefix20 and M3−M2. A meaningful baseline gain requires Holm p<0.05 and lower CI>0.005; advancement also requires positive pool contribution with Holm p<0.05 and lower CI>0. No alternative model could rescue this registered candidate after results. M0/M1/M2 remain fixed references and ablations.

After the inconclusive standard pilot, 2C.4B introduced the separate follow-up hypothesis that objective weights1/5/5 could improve selection of non-zero utility. It fixed two models and exactly three primaries: W-M3−Prefix20, W-M3−M3 and W-M3−W-M2. All three required conditions must hold for recommending advancement. This chronological registration prevents presenting the follow-up as independent confirmation. All TRAIN CV findings remain exploratory because K=20, prior feasibility evidence and the weighting hypothesis already drew on Development observations.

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

## Chapter 3 — Dataset and experimental resources

SciFact was designed for scientific claim verification against research abstracts; its original task distinguishes supporting/refuting evidence and rationales. This study uses the existing BEIR retrieval adaptation and positive retrieval qrels, not a new support/refute classifier. The [SciFact paper](https://aclanthology.org/2020.emnlp-main.609/) and [provider dataset metadata](https://huggingface.co/datasets/allenai/scifact) describe the public background; the public corpus has5,183 abstracts, which was not recounted from raw corpus files here. The experimental query counts below are locally verified and must not be confused with public task split counts.

The repository's Development partition consists of809 original-train queries, historically divided80/20 into647 TRAIN and162 VALIDATION using split seed42. Learned and weighted experiments evaluate only TRAIN. VALIDATION labels exist separately but are documented from metadata without opening them. The historical 2B work had already inspected Development, so VALIDATION cannot be advertised as pristine confirmation. Frozen TEST is never opened; its exclusion is based on the locked membership/provenance records rather than rereading test IDs.

BM25 uses lowercased regex word tokens, title plus text, BM25Okapi and score-descending/string-ID tie ordering. Current installed defaults are k1=1.5,b=0.75,epsilon=0.25; the original artifact-generation package revision is not fully logged. Dense retrieval uses all-MiniLM-L6-v2, normalized vectors and dot-product cosine scores; its model revision is not pinned in these artifacts. Both return100 before RRF(k=60) truncates the union to100. The CE cache records ms-marco-MiniLM-L-6-v2 with model/tokenizer revision233902d25c440f23af6f7d6e94d2946bac0bee0a, CPU,batch32. Activation was recorded unavailable and max_length null/default. Baseline model revision was historically unpinned. The cache rename from cs1_stage1_ce_scores.csv is documented, not a newly generated cache.

RELEVANT means positive qrel; NON_RELEVANT requires an explicit non-positive judgment; UNJUDGED means absent qrel. The saved Development pool contains875 relevant,80,025 unjudged and zero explicit non-relevant pairs. Zero metric gain for an unjudged document is an evaluation convention, not verified non-relevance. The complete Development Prefix20 mean is0.7123967538743238; the TRAIN-only mean is0.7018923994571848 in feasibility, with a ~2e-16 arithmetic difference in the saved standard aggregate. Never use the former as the matched baseline for the latter population, and do not derive a VALIDATION score from these aggregates.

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

## Chapter 4 — Proposed methodology and mathematical formulation

The implemented chain has eight stages: (1) historical hybrid retrieval; (2) original RRF pool construction; (3) offline utility labeling; (4) candidate/pool/relative feature extraction; (5) fold-trained utility prediction; (6) max-prediction single-swap selection or abstention; (7) cached replay of CE ordering for the selected twenty; (8) existing ranking metrics. Only stages3–8 were developed or reused for2C; expensive retrieval/CE artifacts were not regenerated. The formulas and algorithms below specify the actual implementation, not a multi-swap or adaptive-K extension.

Relevance prediction asks whether a document is relevant. Teacher imitation asks whether a document matches the teacher's preferences, for example Full-CE Top10. Utility prediction estimates a policy-dependent metric change after replacing C20. Candidate selection converts predictions into an action under a budget. Budget allocation chooses the size of the selected set and is constant here. These targets are not interchangeable: an unjudged inserted document can have positive proxy utility by changing the positions of known relevant documents after removing a different document.

The cache reconstruction assumes a fixed pointwise score per query-document pair, with no score normalization. Historical cache validation examined alignment/stability and baseline parity;2C.5 neither reruns CE nor proves behavior on future live hardware. Offline qrels are available for target construction/evaluation; they are absent from model predictors and the selection function. The pseudocode deliberately separates selection from evaluator-only CE/qrels access.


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

## Chapter 5 — Utility labeling and supervision

The narrow target was chosen to produce deterministic offline supervision with the available CE cache and fixed budget. Removing only original C20 protects the first nineteen prefix documents and limits the experiment to a precisely auditable replacement policy. It is a research restriction, not evidence that C20 is generally the best document to remove. Every original rank21–100 candidate is tried independently, giving80 targets/query. Starting each swap from the preceding swap would change the target and violate the protocol; the implementation rebuilds the subset and verifies the source pool is unchanged.

Original Prefix20 is scored first and its per-query output is checked against the saved baseline before any label is produced. CE reconstruction sorts by score descending, original RRF rank ascending and document-ID string ascending, takes Top10 only, and uses unmodified linear-gain nDCG. Missing CE scores, nonfinite values, duplicate IDs, incorrect ranks and mappings are errors. Utility is swapped_nDCG−baseline_nDCG. Sign uses ±1e-12; raw signed numeric values are retained even when classified numerical zero. CSV is the existing supported storage format, with split-separated labels, supervision audits, manifests and validation JSONs.

An illustrative **actual TRAIN case**, query18/candidate3899896 at original RRF rank38, removes original C20 document6078882. Baseline0 becomes0.2890648263178879, so signed utility is+0.2890648263178879. Both inserted and removed documents are UNJUDGED. This is a metric change under known qrels, not a new relevance annotation for3899896. Its exact saved row appears in the traceable cases table in Chapter14.

Positive targets indicate improved observed nDCG; negative targets indicate harm; zero means no change within the sign tolerance, not necessarily unchanged document order, unchanged semantics, or actual irrelevance. Multiple individually positive swaps need not combine additively: selected-set interactions change CE Top10 positions and the removed-document context. No multiple-swap target or model was implemented.

Training requires features and signed labels for TRAIN only. Offline evaluation additionally has qrels, CE and oracle outcomes. At inference the model receives pre-CE numeric features; the policy receives predictions plus alignment IDs/original ranks. The table lists supervision/trace fields that must remain outside predictors. Development total64,720 labels consists of51,760 TRAIN and12,960 isolated VALIDATION labels; no separate VALIDATION utility statistics are presented here.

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

## Chapter 6 — Feasibility analysis and oracle headroom

TRAIN contains965 positive,576 negative and50,219 numerical-zero labels:1.864374%,1.112828% and97.022798%. The overall mean signed utility is−0.0010251809519160186; a uniformly random replacement therefore has negative expected gain. The median is0, and even the95th percentile is0. The rank-band tables show opportunities distributed across the allowed tail rather than a registered tuned cutoff. The saved per-query oracle table identifies37 queries with at least one useful candidate,63 with a harmful candidate,1 with both,548 with all-zero targets, and610 with no observed improvement.

The Prefix20 TRAIN mean0.7018923994571848 rises to the restricted oracle0.721180855610712. Mean oracle gain0.01928845615352714 has paired95% CI[0.012195211986694092,0.02699398341426738]. Both the lower bound>0.005 and support37≥33 satisfy the frozen feasibility rule, yielding GO_FOR_BOUNDED_TRAINING_PILOT. That screen was a new proposed research convention, not an earlier approved acceptance threshold or proof of statistical power.

Existence of useful candidates means some actions improve the recorded metric. Oracle headroom measures what an outcome-aware single-swap reference can achieve. Available supervision consists of incomplete-qrel proxy labels. Learnability additionally requires pre-CE features to predict useful actions on unseen queries. Deployable performance additionally requires the fixed policy to use those predictions effectively and to meet acceptance criteria. Only the first three were established at this stage; GO did not establish the latter two or authorize deployment.

Coverage is sparse. Only64/51,760 insertion candidates have known positive qrels;51,696 are UNJUDGED.937/965 positive labels insert UNJUDGED candidates. All1,541 nonzero swaps change at least one known-positive position; one zero swap also changes known-positive positions without changing the metric. Repeated baseline Top10 judged-slot coverage is47,680/517,600≈9.21%, and swapped coverage47,528/517,600≈9.18%. Changed-membership coverage604/37,768 and changed-position coverage1,630/95,728 concern repeated swap instances, not unique corpus documents. TRAIN has no query without a known-positive qrel, but29 queries have no known positive inside their pool. These facts constrain the supervision interpretation.

Preliminary feature diagnostics were fixed descriptive summaries only. RRF rank means for positive/negative/zero targets are60.801/56.335/60.542. Pool diagnostics compare37 opportunity queries with610 others. No model, threshold, correlation search or independence assumption was justified by these descriptive associations.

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

## Chapter 7 — Feature engineering and leakage prevention

The complete raw schema has23 features:8 candidate-level,8 pool-level and7 relative-to-pool. M0 uses only original RRF rank; M2/W-M2 use the8 candidate fields; M1/M3/W-M3 use all23. The compact dictionary below gives exact formulas and observed missingness, and AppendixA reproduces the full per-feature dictionary with source/type/normalization/missing handling/motivation/pre-CE availability/model membership/code location. The standalone feature_dictionary.md contains both language versions and is retained independently of experimental outputs.

Source scores/ranks and absolute displacement come from saved candidate_features.csv; pool quantities come from saved pool_features.csv. Signed displacement and within-query z scores/percentiles are deterministic pilot_core.query_features transformations. All pool-relative score moments use available values within the original100 candidates, not other queries or CE scores. Percentiles use midpoint ties; constant available-score variance gives z=0; missing source score remains missing. The pool rank correlation instead originates from paired source ranks in the union of the two original retrieval lists; do not confuse that generator scope with the later100-candidate z-score scope.

Missing source membership is substantial: BM25 rank/score22,460/51,760; Dense22,399/51,760; each displacement44,859/51,760. Original rank100 local margin is absent for647 candidates. Blanks become NaN until fold-local median imputation; an entirely missing training column uses0. One flag per raw column is appended except M0, giving transformed dimensions1/46/16/46 for M0/M1/M2/M3. Tree models do not standardize; Ridge population-standardizes the imputed matrix including flags. This is a custom FoldPreprocessor, not an executed sklearn StandardScaler object, although the configured operation is equivalent population centering/scaling.

A pool-level value is constant across the80 actions for a given query. In an additive linear model, its direct contribution shifts all action predictions equally and can affect swap versus abstain, but cancels in within-query argmax. Relative features can introduce query-specific candidate scaling; tree splits can represent candidate–pool interactions. Those are representational possibilities, not evidence that useful interactions were learned. Incremental pool benefit is tested by M3−M2 and W-M3−W-M2.

Leakage controls exclude CE scores/ranks, qrels, judgments, true utility, oracle outcomes, baseline quality and query/document identifiers from predictors. IDs are used only for joins, grouping and returning a selected document. Entire queries stay in one fold; imputation/scaling is fit on training-fold candidates only. Raw schemas are explicit allowlists; feature construction precedes target loading. No label-derived feature selection or threshold tuning was implemented.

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

## Chapter 8 — Model training, implementation and serialized artifacts

All six configurations estimate the same signed utility target and use exactly the same query folds. M0 is a rank-only LightGBM regressor—not Ridge—because the frozen amendment resolved the original rank-only wording by requiring identical tree settings for M0/M2/M3. M1 is Ridge with all features, providing a fixed linear reference. M2 is candidate-only LightGBM; M3 adds pool and relative features. W-M2/W-M3 change only training objective weights. These are two algorithm families and six configurations, not six distinct algorithms. Their purpose is a bounded CPU-friendly comparison of rank information, linear prediction, nonlinear feature use and weighting; no claim of optimal hyperparameters is made.

Queries are numeric-sorted, shuffled by Python random.Random(20261205), and assigned shuffled index modulo5. Two held-out folds have130 queries/10,400 candidates and three have129/10,320; training sizes are517 queries/41,360 candidates or518/41,440. Every query contributes80 equally represented candidates. The original Development80/20 split seed42 is separate from this CV seed. Exactly one OOF prediction is produced per eligible candidate per configuration; the four standard configurations fit20 fold models, the weighted pair10 more. No early stopping, weight search, resampling, dropping zero labels or final all-TRAIN fit occurs.

LightGBM is deterministic CPU GBDT with L2 regression,80 trees,15 leaves,depth4,learning-rate0.05,minimum leaf80,L2 leaf regularization1,max_bin63 and2 threads. The explicit settings are below. AppendixB lists every parameter saved in an actual M3 booster footer, including inactive defaults: e.g. GPU/DART/quantile fields in that footer do not mean GPU, DART or quantile training occurred. Child seeds such as bagging3708, feature_fraction5356 and data_random6016 are library-derived from the recorded root. All25 saved boosters contain80 trees. Ridge uses the listed complete constructor values; SVD solves its regularized linear system, with no sample weights.

The custom preprocessing was fit inside each training fold. Weighted models retain exactly the old unweighted preprocessing states and pass1/5/5 only to LightGBM.fit(sample_weight=...). A zero target dominates both label frequency and the unweighted squared loss. Reweighting alters residual/curvature contributions and native regularization balance but not the labels or the zero-threshold policy. The always-zero diagnostic has MAE0.005541055948589235; with strict prediction>0 it abstains on all queries and reproduces Prefix20, so low MAE is not selection success.

Serialized files actually exist: M0/M2/M3 and W-M2/W-M3 each have5 booster text files plus5 preprocessing JSONs; M1 has5 JSON files containing coefficients, intercept and preprocessing. Total55 files contain25 tree models and5 Ridge fold models. They are experimental fold artifacts, not an accepted deployment checkpoint. Exact paths, byte sizes, checksums and tree counts are in model_file_inventory.csv. Reported fit times sum the saved per-fold fit+preprocessing intervals and exclude other stages; they are not controlled hardware benchmarks.

Recorded environment: CPython3.11.15, NumPy2.4.6,SciPy1.17.1,scikit-learn1.9.1,LightGBM4.6.0,matplotlib3.11.2. The working report interpreter is shared read-only; the project launcher was historically broken. LightGBM was installed in the isolated .pilot-deps with earlier owner approval;2C.4B and2C.5 install nothing. OpenMP/BLAS limits and LightGBM training use2 CPU threads. A sampled-memory monitor uses existing psutil.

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

## Chapter 9 — Evaluation protocol and denominator definitions

Standard and weighted quality are evaluated on saved TRAIN OOF choices, not on in-sample predictions. All80 actions for a held-out query are predicted by a model fitted without that query. The frozen policy is applied without CE/qrels/target access; only after the candidate ID or abstention is recorded does evaluation reconstruct the selected20 using cached raw CE scores. Standard code rechecks all51,760 utility combinations against labels; weighted code checks the chosen candidate's target and baseline parity.2C.5 audits saved outputs only and performs no inference or new metric experiment.

References are Prefix20, exact uniform RandomSingleSwap, rank-only M0, fixed Ridge M1, candidate-only M2, pool-aware M3, two weighted models, restricted OracleSingleSwap and FullRerank100. The last costs100, so it is not budget-matched. The oracle uses outcomes and is not deployable. RandomSingleSwap is not one seed-dependent realized draw: the evaluator averages all80 swaps for each query, obtaining its exact uniform expected metrics and expected useful-selection probability. Query improvement/harm counts for this expected policy need not equal expected counts of useful/harmful realized swaps. Descriptive random controls additionally preserve each learned model's swap-query mask and average uniformly over candidates on those queries.

The distinction matters numerically: uniform expected useful/negative/zero selection counts are965/80=12.0625,576/80=7.2 and50,219/80=627.7375. The saved Random row's37/62/548 describes signs of per-query expected quality changes. The historical weighted summary's neutral-swap field548 is therefore not a realized neutral-swap count; it is retained with this clarification, not silently repaired.

Overhead is per held-out query: transform→predict→argmax, warmed on a training query. Full23-feature construction is timed separately, then added for combined overhead, even for M0/M2; this overstates their minimal required construction. Disk I/O/retrieval are outside selector timing. Pipeline CPU/wall and sampled RSS have phase-specific boundaries. Equal20 logical pairs does not imply equal live CE latency, equal selection overhead or equal system latency. No new CE inference was performed.


**E13 — Ranking/selection diagnostics.** For known-positive set R_q (all qrel keys in these positive-only files):
$$Recall@10(q)=|T_q\cap R_q|/|R_q|,\quad MRR@10(q)=1/\min\{j\le10:T_{q,j}\in R_q\},$$
with0 when the required relevant set/hit is absent. Let a_q=1 when the policy swaps, Δ_q its nDCG difference vs Prefix20, τ=10^−12:
$$SwapRate=\frac{\sum_q a_q}{n},\quad Precision_+=\frac{\sum_q a_q\mathbf1(\Delta_q>\tau)}{\sum_q a_q},\quad HarmRate=\frac{\sum_q\mathbf1(\Delta_q<-\tau)}{n}.$$
Precision is undefined with no swaps. Conditional harmful-swap fraction uses denominator Σa_q instead; it must be labeled separately. Improved/harmed/unchanged use Δ>τ, Δ<−τ and abs(Δ)≤τ. Unchanged quality includes both abstention and neutral swaps.
$$\overline u_{query}=\frac1n\sum_q\Delta_q,\quad \overline u_{swap}=\frac{\sum_q\Delta_q}{\sum_q a_q},\quad MAE=\frac1m\sum_{i=1}^m|\hat u_i-u_i|,\quad RMSE=\sqrt{\frac1m\sum_i(\hat u_i-u_i)^2}.$$
Here n=647 queries and m=51,760 eligible candidate targets. MRR uses the first known-positive position. Mean nDCG/Recall/MRR average queries equally; each query also contributes80 targets. Logical rerank ratio and compression definitions are E12.


**Evidence / Bằng chứng:** [improvement/improvement_2C/scripts/evaluate_pilot.py](../../../../improvement/improvement_2C/scripts/evaluate_pilot.py); [improvement/improvement_2C/scripts/weighted_pilot.py](../../../../improvement/improvement_2C/scripts/weighted_pilot.py); [src/evaluation/retrieval_metrics.py](../../../../src/evaluation/retrieval_metrics.py); [results/improvement_2C/2c_4/final_execution_notes.md](../../../../results/improvement_2C/2c_4/final_execution_notes.md); [results/improvement_2C/2c_4b/final_audit_notes.md](../../../../results/improvement_2C/2c_4b/final_audit_notes.md).


<a id="chapter-10"></a>

## Chapter 10 — Standard utility learning results

The complete quality table below includes every standard learned configuration and principal reference; weighted rows are included for durable cross-phase context and interpreted separately in Chapter11. All rows concern the same647 TRAIN queries. M0 gives nDCG0.700680, M1 0.705175, M2 0.702610 and M3 0.704309, against Prefix20 0.701892. FullRerank100 has0.698007 at five times the logical pair cost. This observation does not establish universal superiority of prefix reranking or a live latency advantage.

The registered candidate M3 has mean gain+0.0024161996703841782, CI[−0.0027597548304973715,+0.007950509500031596] and Holm p0.7671232876712328. Its positive point estimate is below0.005 and its interval contains both harm and meaningful benefit. The result is therefore inconclusive, not confirmed practically small positive improvement and not a proof of no effect. M3−M2 is also inconclusive. M1 has the largest learned-policy quality point estimate, but was not the prespecified candidate and was not promoted post hoc.

M3 swaps475 times, improves13 queries, harms12 and makes450 neutral swaps; it abstains172 times. Thus unchanged quality622 includes450 neutral swaps and172 abstentions. Positive precision13/475=2.736842%, while harm over all queries is12/647. M3 misses24 of37 positive-opportunity queries. Candidate-only M2 swaps640 times with16 useful,13 harmful and611 neutral choices. These figures demonstrate frequent metric-neutral actions and rare useful selection. They do not reveal the complete relevance of the unjudged documents.

Exact uniform RandomSingleSwap has mean nDCG0.700867 and expected positive precision1.864374%. M3's matched-query-mask random reference gives0.700444; those descriptive comparisons are not a substitute for the registered primary tests. Fixed-budget oracle0.721181 is still far above learned means. The ratio-of-mean-gains table below is descriptive and may be negative; it is not a proportion of queries correctly identified and is not deployable headroom recovery guaranteed by features.

All four standard models have overall MAE worse than the always-zero diagnostic0.005541. Signed-group errors and prediction dispersion below expose errors masked by abundant zeros. Saved RMSE is reported where present; weighted RMSE was not recorded in the weighted diagnostic CSV and is not regenerated here. Saved per-query and failure tables support the cases in Chapter14. Runtime/overhead measurements are reported with scope in Chapter15. The frozen standard research decision remains INCONCLUSIVE_EVIDENCE, without a pool-aware benefit claim.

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

## Chapter 11 — Weighted utility learning

The follow-up was designed after the standard pilot, with a fixed hypothesis that non-zero residuals might deserve more training-objective influence. E10 gives the exact objective. Both positive and negative labels receive5, numerical zeros1; all targets and samples remain. No oversampling, undersampling, target clipping, alternate weights or threshold search occurs. Globally this yields effective weight mass50,219 for zeros,4,825 for positives and2,880 for negatives, total57,924; this descriptive arithmetic does not change the97.02% zero-label count. Only W-M2 and W-M3 were trained, five folds each, with the same features/preprocessing/hyperparameters/seeds/policy as their originals. Preprocessing state equality was explicitly checked.

W-M2 nDCG0.702057 is below its original M2 point0.702610. W-M3 reaches0.7049890788837386; its gain vs Prefix20 is+0.0030966794265537482, CI[−0.0024542177608522686,+0.009065633935845044], Holm p0.6087391260873912. Versus original M3 the gain is only+0.0006804797561695697, CI[−0.0028610667841824085,+0.004505001624770388], Holm p0.7317268273172682. The weighted pool ablation is also unsupported. None passes its frozen acceptance condition.

W-M3 swaps510 times versus475, useful choices15 versus13, harms12 versus12 and neutral swaps483 versus450. Precision rises from2.736842% to2.941176%, but this descriptive increase does not establish better identification. Crucially510−475=35 is a **net aggregate count difference**, not35 newly swapped queries. The saved transition table shows68 added swaps,33 ceased swaps,114 changed-candidate decisions on still-swapped queries and432 unchanged decisions. Of68 added swaps,67 are metric-neutral and1 improves; of33 ceased swaps,32 are neutral and1 removes an earlier harm. Among changed candidates,3 improve and3 harm relative to original M3. These transitions reconcile the net counts without treating distinct query masks as nested.

Thus the tested weighting primarily adds metric-neutral actions while showing an uncertain small gain; it does not establish a reliable weighting or pool-aware benefit. It is inappropriate to call every added swap useless in true relevance, because judgments are incomplete, or to generalize one1/5/5 experiment to all weighted methods. The final weighted decision is INCONCLUSIVE_EVIDENCE and INSUFFICIENT_EVIDENCE_TO_ADVANCE. No different weight or candidate was tried afterward.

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

## Chapter 12 — Statistical analysis and exact acceptance rules

Feasibility and model evaluation both use paired query bootstrap with10,000 resamples and95% percentile intervals, but not the same RNG implementation. Feasibility uses Python random.Random(20261205) on numeric query order and its saved oracle-gain vector. Standard and weighted evaluation use NumPy SeedSequence(20261205).spawn(2), first child for shared bootstrap query indices and second for shared sign-flip arrays. The same index/sign draws are shared across comparisons and metrics within an evaluation. Existing CIs and p-values below are copied, not recalculated in2C.5.

The five registered comparisons retain their original two-versus-three families. Holm controls each declared primary p-value family, not secondary metrics or all research phases jointly. Confidence intervals are marginal95% intervals and were not transformed into simultaneous Holm-adjusted intervals. The practical threshold0.005 is a new proposed screening/acceptance convention frozen prospectively within each2C stage, not a threshold imported from an approved historical experiment.

Exact baseline categories are: meaningful positive if Holm p<.05 and CI lower>.005; positive but practically small if Holm p<.05, lower>0 and point<.005; positive with uncertain practical magnitude if p<.05, lower>0, point≥.005 and lower≤.005; negative/degradation if p<.05 and upper<0; otherwise inconclusive. Standard advancement additionally requires positive significant M3−M2. Weighted advancement additionally requires positive significant W-M3−M3 and W-M3−W-M2. All strict inequalities are applied on unrounded source values. No candidate satisfied these rules.

A positive point estimate alone establishes neither statistical nor practical superiority. A CI containing0 includes no improvement and harm; a CI also spanning0.005 leaves meaningful benefit possible, so it is neither established success nor evidence that meaningful gains are impossible. Absence of evidence is different from evidence of no effect; no equivalence test was registered. The preserved feasibility CI supports oracle headroom, not learned policy performance. No new statistical tests are introduced by this closure.

Query grouping prevents direct same-query leakage but does not make OOF fits independent: training sets overlap, predictions condition on fitted models, and the bootstrap does not retrain them. Only37 positive-opportunity queries support this sparse setting. Prior Development inspection, selection of K and post-standard weighting further limit statistical conclusion validity. Accordingly these are exploratory within-scope diagnostics, not confirmatory generalization estimates.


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

## Chapter 13 — Candidate-pool-aware ablation

The ablation asks whether pool context adds measurable value beyond candidate-level ranks/scores at the same K, same folds, same loss family and same LightGBM hyperparameters. Standard M2 has8 raw candidate features and M3 has those plus8 pool and7 relative fields. The weighted pair repeats this comparison under identical1/5/5 weighting. Thus each pair isolates the joint addition of pool-level and relative features; it does not separately isolate the two added groups or any individual feature.

M3−M2 is+0.001698582087941064, CI[−0.0033103456814310927,+0.007050237295487151], Holm p0.7671232876712328. W-M3−W-M2 is+0.0029318928040823603, CI[−0.0009917930960221851,+0.00752848485888959], Holm p0.5696430356964304. Both point estimates are positive and both CIs contain zero. Incremental pool-aware benefit is therefore unsupported in the tested configurations. The evidence does not show the features are universally useless or that a different model could not exploit them.

M0 controls retrieval rank information alone, yielding0.700680 nDCG; M2 adds candidate information and yields0.702610. Those point comparisons are descriptive references, not new registered superiority tests. M1 and M3 share the full schema but differ in algorithm; their ordering cannot be attributed to pool awareness. No individual feature-removal study, interactions probe, feature-importance causality analysis or new significance family was implemented. The report retains that boundary instead of calling the whole23-feature design a successful core contribution.

| Family | Comparison | Mean Δ nDCG | 95% CI | Raw p | Holm p | Improved / harmed / same |
| --- | --- | --- | --- | --- | --- | --- |
| 2C.4 | M3 − FixedPrefix20 | 0.002416200 | [-0.002759755, 0.007950510] | 0.383562 | 0.767123 | 13/12/622 |
| 2C.4 | M3 − M2 | 0.001698582 | [-0.003310346, 0.007050237] | 0.545345 | 0.767123 | 10/12/625 |
| 2C.4B | W-M3 − FixedPrefix20 | 0.003096679 | [-0.002454218, 0.009065634] | 0.304370 | 0.608739 | 15/12/620 |
| 2C.4B | W-M3 − M3 | 0.000680480 | [-0.002861067, 0.004505002] | 0.731727 | 0.731727 | 5/3/639 |
| 2C.4B | W-M3 − W-M2 | 0.002931893 | [-0.000991793, 0.007528485] | 0.189881 | 0.569643 | 10/9/628 |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_4/feature_ablation_results.csv](../../../../results/improvement_2C/2c_4/feature_ablation_results.csv); [results/improvement_2C/2c_4/primary_comparisons.csv](../../../../results/improvement_2C/2c_4/primary_comparisons.csv); [results/improvement_2C/2c_4b/statistical_comparisons.csv](../../../../results/improvement_2C/2c_4b/statistical_comparisons.csv); [improvement/improvement_2C/scripts/pilot_core.py](../../../../improvement/improvement_2C/scripts/pilot_core.py).


<a id="chapter-14"></a>

## Chapter 14 — Failure analysis and research discussion

Demonstrated findings are sparse useful labels, only37 opportunity queries, high swap rates, low positive precision and many metric-neutral actions. M3 improves13 and harms12 queries while450 selected swaps have zero observed gain. Weighted M3 improves15 and harms12, with483 neutral swaps. These are measured behavior under incomplete qrels. The oracle can choose by outcome and abstain on610 queries; the learned max-positive-prediction policy swaps on many more queries, including548 all-zero-target query environments.

Plausible explanations must be distinguished from demonstrated causes. Squared-error regression is dominated by zero labels; taking the maximum among80 predictions can turn small positive errors into frequent swaps; candidate/pool signals may not encode the needed counterfactual; fixed zero abstention was not calibrated. The action target depends on the removed C20 and existing selected-set ordering, while the schema does not explicitly provide a full C20 feature vector or CE behavior. These are code-grounded hypotheses, not causal conclusions. No alternative objective, abstention threshold or richer context was tested to establish their effects.

The following cases are actual TRAIN rows, selected for documentation by the smallest numeric query ID within fixed outcome categories, not selected to tune the models. Query18 shows a useful M3 insertion of an UNJUDGED document, illustrating that utility is not inserted-document relevance. Query199 shows a false-positive predicted utility: original C20 is known RELEVANT, and nDCG falls0.630929754→0. Query186 is missed by M3 but recovered by W-M3 through a changed candidate; the same table also shows query178 losing an original useful action. These paired examples prevent interpreting one recovered case as reliable general improvement. Query14 illustrates a newly added weighted neutral swap. IDs are trace pointers only; no claim text, manual relevance labeling or semantic causal explanation was reconstructed.

Zero-positive-in-pool queries29 and the very low judgment coverage impose a construct limit: a neutral proxy outcome can conceal changes to unjudged relevance. Conversely, oracle gains may reflect removal of distractors under the metric rather than insertion of a confirmed relevant document. OBSERVED_ONLY CE provenance and the absence of live inference/independent evaluation remain additional limitations. Closure preserves the uncertainty and stops post-hoc searching on the same evidence.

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

## Chapter 15 — Quality–cost trade-off and computational evidence

All learned and single-swap references use20 logical CE pairs/query, rerank ratio20% and pair-count reduction80% relative to Full100. Their quality differences therefore occur at a fixed logical budget. FullRerank is an unmatched100-pair reference; its saved TRAIN nDCG0.698007 is below Prefix200.701892. Prefix20 has point-estimate dominance on this pair-count/mean-quality projection, but no new Pareto optimization, formal dominance test or live latency comparison was performed. The oracle remains a non-deployable upper reference restricted to this policy.

The original figure includes Full100 and marginal paired quality-difference CIs. The weighted figure is a fixed-cost comparison, not a trade-off sweep: all points lie at20. The source tables, populations, axes and units are identified in the figure inventory. Existing verified figures are linked in place rather than duplicating large assets under tracked source documentation. Forest intervals are marginal, while Holm inference concerns the registered comparisons.

The resource table verifies early pipeline CPU24.25s across2C.0–2C.2, with maximum sampled stage RSS170.0625MiB—not the sum of RSS. Standard training/evaluation have separate phase timers; weighted computation uses one timer before figure/report rendering. Memory is sampled every10ms, not an exact OS high-water mark. Initial package imports, later imports inside timed functions, rendering and disk I/O have different inclusion boundaries documented in the original notes. The cumulative figures must not be presented as total project effort.

Selector-only P50/P95 are per-query wall-clock measurements. Weighted W-M3 has a much larger recorded mean/P95 than median; no controlled benchmark isolated weighting as its cause, and host scheduling/load may matter. Full-schema construction is added for every model, overstating minimal rank-only/candidate-only construction. Cached evaluation time, selector latency, model-training CPU and actual CE inference are distinct quantities. No new CE timing exists, so neither20 logical pairs nor cache replay justifies a measured CE-latency speedup claim.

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

## Chapter 16 — Research contributions and retained scientific value

The methodological contribution is an auditable policy-dependent supervision formulation: signed nDCG change for replacing original C20 while preserving nineteen selected documents. Its restricted oracle separates the existence of actions from the information available to a selector. Candidate/pool/relative feature design makes pool-awareness a concrete, testable ablation rather than attributing system orchestration to a selection algorithm.

Implementation contributions include the reusable label pipeline and integrity records, explicit inference-feature allowlists, fold-local preprocessing, grouped OOF utility regressors, a deterministic max-positive single-swap policy, controlled sample weighting and paired statistical infrastructure. These artifacts are real and retained even though research advancement failed. Verification establishes the registered target table and alignment, not complete relevance truth or independently certified CE supervision.

Empirical contributions quantify sparse proxy supervision and oracle headroom, compare learned selectors at matched logical cost, evaluate additional pool information, and test one prospective weighted follow-up without searching for favorable weights. The scientific result is a demonstrated separation between available oracle opportunities and **unproven reliable selection capability**. It supports closure of these tested candidates, not a theorem that utility learning is impossible. No state-of-the-art superiority, cross-domain result, accepted deployment model or global novelty claim is made.

| Category / Nhóm | Completed contribution / Đóng góp | Evidence boundary / Giới hạn |
| --- | --- | --- |
| Methodological | Signed original-C20 single-swap utility; outcome-aware oracle; pre-CE candidate/pool design | New exploratory formulation within project, no global novelty claim |
| Implementation | Deterministic labeling/audits; six fixed configs; query-grouped OOF; strict policy; weighted objective | Saved reproducible research code/fold models, not accepted deployment |
| Empirical | Sparse supervision quantified; oracle headroom; matched-budget model and pool ablations; fixed1/5/5 follow-up | SciFact TRAIN only, positive-only qrels, one budget/CE model |
| Scientific | Utility existence ≠ demonstrated selection; oracle ≠ learnability; weighting and pool benefit unsupported | Inconclusive finite evidence, not universal impossibility |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_2/feasibility_decision.json](../../../../results/improvement_2C/2c_2/feasibility_decision.json); [results/improvement_2C/2c_4/pilot_decision.json](../../../../results/improvement_2C/2c_4/pilot_decision.json); [results/improvement_2C/2c_4b/final_decision.json](../../../../results/improvement_2C/2c_4b/final_decision.json); [results/improvement_2C/2c_5/integrity_verification.json](../../../../results/improvement_2C/2c_5/integrity_verification.json).


<a id="chapter-17"></a>

## Chapter 17 — Relationship to Improvement 3 and intended handoff

Improvement 2C produces experimental fold models and a selector policy interface, but no trained configuration meets the registered advancement criteria. A serialized booster or a callable choose_candidate function is not an accepted, independently evaluated deployment model. There is no final full-TRAIN checkpoint or learned-policy VALIDATION/TEST result to hand to a deployment owner.

The table records the research owner's intended strategy handoff. It is documentation only: Improvement3's worktree, implementation, strategies and current test state were not accessed or modified. “Can proceed” means no dependency on an accepted2C learned selector, not a certification that the other worktree is implemented or tested. S2/S4 remain unavailable; AG5.2 Learned Selector Integration remains deferred and NOT_AUTHORIZED in this closure.

Retaining a future selector interface is compatible with research closure. Integrating an experimental fold model would be a separate action with different evidential status; deploying an accepted model would additionally require a frozen fitted policy, independently authorized evaluation and appropriate system validation. None of those integration or deployment steps is completed here. Existing static and incremental-prefix research can continue without implying that PoolAdapt's learned-selection claim has been established.

| Strategy | Intended system handoff / Bàn giao dự kiến | 2C dependency |
| --- | --- | --- |
| S0 — Static Fixed Prefix | Can proceed / Có thể tiếp tục | No learned selector required |
| S1 — Static Full Rerank | Can proceed / Có thể tiếp tục | No learned selector required |
| S2 — Static Learned Selector | Unavailable / Chưa khả dụng | No accepted selector |
| S3 — Agentic Incremental Prefix | Can proceed / Có thể tiếp tục | Does not require this unaccepted model |
| S4 — Agentic Learned Selector | Unavailable / Chưa khả dụng | No accepted selector |

**Evidence / Bằng chứng:** [results/improvement_2C/2c_4/pilot_decision.json](../../../../results/improvement_2C/2c_4/pilot_decision.json); [results/improvement_2C/2c_4b/final_decision.json](../../../../results/improvement_2C/2c_4b/final_decision.json); [improvement/improvement_2C/scripts/pilot_core.py](../../../../improvement/improvement_2C/scripts/pilot_core.py).


<a id="chapter-18"></a>

## Chapter 18 — Limitations and threats to validity

Internal validity is strengthened by explicit IDs/ranks, duplicate rejection, exact logical budget, split-separated labels, one OOF prediction per candidate, fold-local preprocessing and hash-traced source/config/output files. The bounded2C.5 audit rechecks eligible saved TRAIN evidence without rerunning experiments. However, the cache's historical score-generation lineage, original baseline revision, activation/truncation settings and feature-generator commit are incompletely recorded. Matching observed hashes and baseline parity do not transform OBSERVED_ONLY into independent verified ground truth.

Construct validity is limited because the target is change in known-qrel nDCG for a single fixed action family. UNJUDGED means unknown, not false; low Top10 coverage can make a metric-neutral swap semantically important or a measured gain incomplete. Replacing only C20 protects others but excludes many potentially useful subsets and harmful interactions of multiple swaps. The target is not direct relevance, teacher imitation, answer correctness or end-to-end user utility.

Statistical conclusion validity is constrained by sparse query support, reused Development observations, fixed but limited model configurations, overlapping training folds and bootstrap conditioning on already fitted OOF models. Candidate observations are correlated within queries; no candidate-independent uncertainty is claimed. Separate registered Holm families do not correct every exploratory analysis or hypothesis formed across the research history. The absence of significant improvement does not prove equivalence, incapability of all feature sets, or failure of every weighting scheme.

External validity is limited to647 SciFact TRAIN queries, an existing N100 pool, K20 and one cached CE model. The shared corpus means the query-level holdout is not an unseen-document guarantee. No learned-policy independent VALIDATION, TEST, cross-domain, multiple-budget or live-inference result exists. VALIDATION had historical exposure even though2C.5 does not inspect its contents. Hardware-load and timing boundaries limit comparisons of overhead across runs. No new CE inference, live latency or accepted model integration can be inferred from the cache replay.

The README navigation update requested for2C.5 is separately authorized and archived. Historical manifests are not rewritten to hide the resulting live-README fingerprint difference. Reproduction must respect that archive and the original no-repeat guards rather than silently modifying code or deleting old evidence. Validation labels are metadata-only in this audit; their current content hashes are not independently re-read. These are explicit reproducibility qualifications, not repaired historical results.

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

## Chapter 19 — Future research directions — not executed

The following directions are proposals, not completed experiments or authorization to continue. A two-stage or hurdle model could first estimate whether an action has nonzero/positive utility, then model signed magnitude; a zero-inflated formulation might represent the large point mass explicitly. Their usefulness must be evaluated by held-out query actions rather than aggregate regression loss. The current data do not establish that any proposed model will succeed.

Cost-sensitive losses or Learning to Rank could align training more closely with choosing one useful candidate and avoiding harm. An improved abstention policy might use training-only calibration or nested CV, but tuning a threshold on these existing OOF outcomes would reuse the evidence and cannot be presented as independent validation. Additional pre-CE features could describe the removed document and candidate–prefix relationship; any proposal needs a precise availability/lineage contract and fixed ablation.

Better relevance coverage and independent datasets would help distinguish proxy nDCG effects from true relevance and test external validity. Multiple swaps and adaptive budgets require new counterfactual targets because individual utilities are not additive and the original C20 restriction no longer defines the action. Agentic integration should follow, rather than substitute for, research acceptance and independently authorized evaluation. No such extension, dataset access, threshold search, labeling campaign or integration is executed in2C.5.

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

## Chapter 20 — Final conclusion and research closure

Improvement2C investigated whether candidate-pool-aware utility prediction can select a better20-document CE subset from an existing100-document hybrid pool using one protected-prefix swap. It successfully implemented and technically verified deterministic signed utility labels, a restricted oracle screen, pre-CE feature contracts, four standard and two weighted grouped-CV configurations, label-free selection, cached evaluation and reproducibility records. The available outcome is a completed research implementation, not an accepted improvement in deployable selection.

Useful single-swap opportunities exist: TRAIN oracle gain+0.019288 with CI[+0.012195,+0.026994] justified a bounded pilot. They are sparse:37/647 queries and97.02% zero candidate utilities. M3's gain+0.002416 and W-M3's gain+0.003097 against Prefix20 both have CIs containing zero and Holm p-values well above0.05. The weighted gain versus M3 is only+0.000680 with inconclusive evidence. Neither standard nor weighted pool-aware ablation supports incremental benefit. Frequent neutral swaps and low useful-selection precision remain observed limitations.

Accordingly no candidate is accepted for advancement; no final deployment selector, independent learned-policy VALIDATION/TEST result or AG5.2 integration is available. Further tuning is stopped because the bounded registered scope is complete and searching on these same observations would change its evidential meaning. Closure is scope- and evidence-based, not proof that every future utility-learning method fails.

For the Seminar Report, retain the utility formulation and reusable pipeline, the oracle-versus-learnability distinction, the sparse-supervision characterization, matched-budget/ablation evidence, the controlled weighted follow-up and all negative/inconclusive findings. Cite exact population, metric, confidence family and provenance status. This consolidated documentation is self-contained for method/decision explanation and cross-linked to inventories, claims and reproduction instructions; the archived historical reports/manifests remain authoritative for what was executed. STOP after2C.5.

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


## Appendix A — Complete per-feature dictionary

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

## Appendix B — Complete serialized LightGBM parameter record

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

## Appendix C — Evidence navigation and reproduction

[Seminar handoff](seminar_report_handoff.md) · [Feature dictionary](feature_dictionary.md) · [Experiment matrix](experiment_matrix.md) · [Artifact inventory](artifact_inventory.md) · [Claims→evidence](claims_evidence_matrix.md) · [Reproduction guide](reproduction_guide.md) · [Final decision](final_research_decision.md).

The prior README is archived as historical_readme_pre_2c5.md. Historical guards hash that README and therefore cannot be blindly rerun in place after the authorized navigation update; no manifest was edited to bypass them. Reproduction instructions describe actual historical entry points but were not rerun in2C.5 and require the recorded environment/path layout and appropriate authorization. VALIDATION label contents and frozen TEST remain unopened.
