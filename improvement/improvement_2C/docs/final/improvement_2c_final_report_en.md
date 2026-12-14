# PoolAdapt — Improvement 2C: Final Research Report

Condensed reading edition, 14 December 2026. Scope: preserved TRAIN evidence from 2C.0–2C.4B; no new experiments. Both languages share equations and numerical tables. Tables use display rounding; CSVs preserve source precision. Target: approximately 8–12 pages equivalent; pagination depends on export formatting.

1. [Research Motivation](#section-1)
2. [Proposed Methodology](#section-2)
3. [Experimental Setup](#section-3)
4. [Feasibility Analysis](#section-4)
5. [Experimental Results and Statistical Analysis](#section-5)
6. [Discussion and Limitations](#section-6)
7. [Research Contributions](#section-7)
8. [Conclusion and Relationship to Improvement 3](#section-8)

<a id="section-1"></a>

## 1. Research Motivation

PoolAdapt investigates selective Cross-Encoder (CE) reranking when hybrid retrieval supplies a large candidate pool. Improvement 2C fixes K=20 within N=100 and asks whether retrieval-derived features improve which candidates are reranked. The router orchestrates the system; PoolAdapt makes the subset decision. This study concerns subset composition, not adaptive budget allocation or end-to-end agentic RAG performance.

Improvement 2A did not accept its proposed allocation controller; Improvement 2B retained none of nine registered heuristic comparisons. These outcomes motivate bounded utility learning, not a universal rejection of adaptive selection. The questions are whether useful single swaps exist, whether pre-CE features identify them, whether pool context adds value beyond candidate features, and whether fixed nonzero-label weighting helps.

An oracle observes offline outcomes; a deployable selector sees only allowed features. Oracle headroom therefore licenses a bounded pilot, not a successful-selector claim. The standard pilot and one weighted follow-up are complete. This editorial revision adds no experiments or statistical tests. The decision remains **CLOSED_WITH_INCONCLUSIVE_FINDINGS; NOT_ACCEPTED; final learned selector UNAVAILABLE**.

<a id="section-2"></a>

## 2. Proposed Methodology

The pipeline reuses BM25 Top-100 and Dense Top-100 lists, fuses them with RRF(k=60), constructs signed utility labels offline, predicts from pre-CE features, selects twenty documents, and evaluates cached CE ordering. Ranks 1–19 are protected. Each candidate at original ranks 21–100 independently replaces original C20; no swap uses another swap's output. The target is the nDCG@10 change versus Prefix-20, neither inserted-document relevance nor imitation of Full-CE preferences.

Selection takes the highest of 80 predictions, breaks ties toward smaller original RRF rank, and swaps only if the prediction is strictly greater than zero; otherwise it retains Prefix-20. CE scores, qrels, true utility and IDs as predictors are excluded. CE/qrels appear only in offline label construction and evaluation. Label sign tolerance is 1e−12; the selection threshold remains exactly zero.

The schema comprises eight candidate descriptors, eight pool descriptors and seven pool-relative descriptors, all available before CE. Candidate features summarize ranks, scores and displacement; pool features summarize agreement, separation, entropy, Gini, redundancy and concentration; relative features include local margins, z scores and percentiles. The [feature dictionary](feature_dictionary.md) supplies exact formulas, missingness, source symbols and model membership. Rank correlation uses paired ranks from the original retrieval lists, not only retained-pool documents.

E01–E12 retain the implemented objectives. CE ordering is descending score, ascending original RRF rank, then ascending string document ID. nDCG uses **linear gain and all known query qrels for IDCG**, including positives outside the pool. Implementation details remain in the [labeling code](../../scripts/build_utility_labels.py), [selection code](../../scripts/pilot_core.py) and [reproduction guide](reproduction_guide.md).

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

## 3. Experimental Setup

SciFact development artifacts contain 809 queries, historically split into 647 TRAIN and 162 isolated validation queries. All learned-selector evidence here is five-fold OOF on the same 647 TRAIN queries. The development pool has 80,900 pairs: 875 known RELEVANT, 80,025 UNJUDGED and no explicit negatives. Population metadata are not held-out model outcomes; this revision accesses no validation/TEST contents.

TRAIN has 730 known-positive qrel pairs, 694 in the pool, and 29 queries with no known positive in their pool. Each TRAIN query supplies 80 targets: 51,760 samples. Training-fold median imputation uses zero for all-missing columns. All models except M0 append missingness flags. Ridge additionally uses training-fold population mean/SD scaling; trees remain unscaled. Weighted models reuse exactly the original unweighted preprocessing states.

All six fixed configurations appear below. Numeric-sorted query IDs are shuffled with Python random.Random(20261205), then assigned shuffled index modulo five. Held-out fold sizes are 130,130,129,129,129; training sizes are 517 or 518 queries. Each candidate receives one OOF prediction per configuration. Every sample is retained; there is no resampling, tuning, early stopping or final all-TRAIN fit.

LightGBM 4.6.0 uses CPU regression GBDT, 80 trees, 15 leaves, depth 4, learning rate 0.05, min_child_samples 80, reg_lambda 1, max_bin 63, subsample and colsample_bytree 1, n_jobs 2, random_state 20261205, deterministic=True, force_col_wise=True, verbosity −1. Ridge uses alpha=1, solver=svd, fit_intercept=True, copy_X=True, max_iter=None, tol=1e−4, positive=False, random_state=None. W-M2/W-M3 change only objective weights: numerical zero 1, either nonzero sign 5. Targets, folds, features and policy are unchanged.

The 30 fold fits are saved in 55 files: 25 tree boosters and 30 preprocessing/model JSONs, including five Ridge states. These are research artifacts, not a deployment checkpoint. Recorded versions: Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.9.1. The CE cache identifies cross-encoder/ms-marco-MiniLM-L-6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a; provenance remains OBSERVED_ONLY. CE activation and original baseline lineage are incomplete. Dense retrieval used normalized all-MiniLM-L6-v2 embeddings with an unpinned historical revision. No retrieval, embedding or CE inference was regenerated.

Quality means weight queries equally. E13 defines denominators: positive precision is useful swaps/swaps; harm and mean realized utility use all queries; unchanged quality includes neutral swaps and abstentions; MAE uses candidate targets. Full-100 is not cost-matched; oracle is not deployable. Random Single-swap is the exact uniform expectation over 80 actions, not one sampled draw. Details remain in the [experiment matrix](experiment_matrix.md), [artifact inventory](artifact_inventory.md) and [reproduction guide](reproduction_guide.md).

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

## 4. Feasibility Analysis

There are 965 positive, 576 negative and 50,219 numerical-zero targets (97.0228%). Only 37 queries admit a positive swap; 63 admit a harmful swap, one admits both, and 548 have only zero targets. No positive improvement exists on 610 queries under the tested action space. These constrain opportunity, not complete relevance.

Feasibility Prefix-20 nDCG@10 is 0.7018923994571848; restricted oracle reaches 0.721180855610712. Mean headroom 0.01928845615352714 has 95% paired-bootstrap CI [0.012195211986694092, 0.02699398341426738]. The frozen gate required lower CI>0.005 and at least max(33,ceil(0.05n)) opportunity queries. Its 37 queries exceed the minimum 33. GO authorized only the bounded learning pilot. Baseline differences around 1e−16 between phases reflect floating-point order, not quality changes.

Judgment coverage limits the proxy. Repeated baseline Top-10 slots contain 47,680 judged/517,600; swapped slots contain 47,528 judged. Changed membership has 604 judged/37,768, and changed positions 1,630 judged/95,728. All 1,541 nonzero labels involve known-positive position changes; 937 of 965 positive swaps insert UNJUDGED documents. Positive utility can therefore result from removing a distractor and changing other positions, without proving that the inserted document is relevant. UNJUDGED is not confirmed negative.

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

## 5. Experimental Results and Statistical Analysis

**Ranking and selection.** The tables retain all six trained configurations and principal references on the same 647 queries. M3 reaches nDCG@10 0.704309 versus Prefix-20 0.701892. Its 475 swaps yield 13 improved and 12 harmed queries, 450 neutral swaps and 172 abstentions: 622 unchanged-quality queries. M2 swaps 640 times with 16 useful and 13 harmful actions. M1 has the highest learned-policy point estimate, but was not the registered promotion candidate and is not promoted post hoc. Full-100 uses five times the logical pairs and has lower observed quality; this is not a universal finding about large pools.

**Registered inference.** The standard family contains M3−Prefix and M3−M2. The later weighted family contains W-M3−Prefix, W-M3−M3 and W-M3−W-M2. E14 specifies 10,000 paired query bootstrap resamples, marginal 95% percentile intervals, two-sided sign-flip p-values and Holm correction within each family. Standard/weighted evaluation uses NumPy SeedSequence(20261205).spawn(2): child 0 for bootstrap indices, child 1 for 10,000 sign flips, shared within an evaluation. Feasibility uses Python random.Random(20261205). Sign-flip comparison uses tolerance 1e−15 and +1 correction. These saved results are reused, not recalculated.

Baseline categories remain: meaningful improvement requires Holm p<0.05 and lower CI>0.005; practically small improvement requires p<0.05, lower CI>0 and point<0.005; positive but uncertain practical magnitude requires p<0.05, lower CI>0, point≥0.005 and lower CI≤0.005; degradation requires p<0.05 and upper CI<0; otherwise inconclusive. Standard advancement additionally requires positive significant M3−M2; weighted advancement also requires positive significant W-M3−M3 and W-M3−W-M2. Unrounded values govern decisions. Families are not merged into five tests; CIs are not simultaneous Holm-adjusted intervals.

All registered intervals include zero. M3's baseline gain 0.002416 is below the practical point threshold, Holm p=0.767123. W-M3's gain 0.003097 is also below it, Holm p=0.608739. These are inconclusive findings, not confirmed practically small improvements, equivalence, or proof that useful gains are impossible. Pool ablations M3−M2=0.001699 and W-M3−W-M2=0.002932 are unsupported. Each tests joint addition of eight pool and seven relative features, not individual-feature causality.

**Random and oracle.** Uniform random expected nDCG is 0.700867 with positive precision 1.864374%; query-mask-matched controls are descriptive. Random expected-policy query signs 37/62/548 differ from expected realized positive/negative/neutral counts 12.0625/7.2/627.7375 (=label counts/80). The historical weighted neutral field 548 denotes the former, not realized neutral swaps; it is clarified without editing the artifact. Oracle-gap ratios are ratios of mean gains, not fractions of correctly identified queries.

**Fixed weighting.** Weight masses are 50,219 zero, 4,825 positive and 2,880 negative, totaling 57,924; weighting does not change zero-label frequency. W-M2 falls slightly below M2; W-M3 gains only 0.000680 over M3, Holm p=0.731727. W-M3 swaps 510 times: 15 useful, 12 harmful and 483 neutral. The net 35 extra swaps comprise net 33 neutral and two useful actions; positive precision changes from 2.736842% to 2.941176%. This does not establish improved identification.

The masks are not nested: W-M3 adds 68 swaps (67 neutral, one useful), ceases 33 (32 neutral, one previous harm), changes candidates on 114 still-swapped queries (three better, three worse), and retains 432 decisions. The transition table includes both weighted models. Since the 1/5/5 follow-up was designed after observing the standard pilot, its findings are exploratory. No alternative weights or thresholds were searched afterward.

**Prediction and cost.** Every trained model's overall MAE is worse than the always-zero predictor (0.005541055948589235). Always-zero abstains everywhere and reproduces Prefix-20. Signed-group errors, prediction mean/dispersion and candidate-positive rates expose errors hidden by zero dominance. Standard RMSE is saved; weighted RMSE was not recorded and is not regenerated. All learned selectors use 20 CE pairs: 80% logical pair reduction and factor-five compression versus Full-100, not measured latency speedups.

Selector times measure transform→predict→argmax after warm-up, excluding retrieval and I/O. Combined times add full-schema construction even for smaller models. W-M3's high mean/P95 relative to median is not a controlled weighting effect. Early CPU totals 24.25 s, with maximum sampled phase RSS 170.0625 MiB. RSS is sampled, not an exact high-water mark. Weighted timing stops before figure/report rendering; initial and late imports have different timing boundaries. No new CE timing exists. The [existing figure inventory](seminar_report_handoff.md) describes both quality–cost figures; source-only readers retain all numerical tables without them.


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

## 6. Discussion and Limitations

The central finding is the gap between oracle actions and reliable selection: useful labels are rare, learned models swap frequently, and most actions are metric-neutral. Squared-error learning with abundant zeros and maximizing 80 imperfect predictions plausibly contribute. The schema omits an explicit full C20 feature vector and live CE behavior. These are hypotheses, not demonstrated causes; no alternative objective, threshold or context was tested.

The cases below illustrate both directions. M3 query 18 improves with an UNJUDGED insertion; query 199 removes a known relevant C20 and loses all baseline nDCG. Query 186 is missed by M3 but recovered by W-M3, whereas query 178 loses a formerly useful action; query 14 adds a neutral weighted swap. Cases use the smallest numeric query ID per fixed category for documentation, not tuning. No semantic causal explanation or manual relevance annotation was added.

Whole-query folds, fold-local preprocessing and frozen OOF decisions reduce direct leakage. However, overlapping training folds make inference conditional on fitted models; bootstrap excludes refit uncertainty, and sign-flip inference requires exchangeability/symmetry. Holm applies only to registered primary families, not all secondary analyses. Only 37 queries support positive opportunity; weighting follows observed standard results.

Incomplete positive-only qrels and cached CE limit construct validity. Neutral metrics can hide unjudged relevance changes; positive utility need not identify relevant insertions. Hashes and baseline parity establish consistency, not independent full lineage: cache provenance is OBSERVED_ONLY. Historical embedding revision, CE activation and baseline versions remain incomplete. One dataset, one K, one CE cache and TRAIN OOF do not establish independent validation, TEST, cross-domain or live agentic performance.

These findings do not establish that all weighting or pool-aware learning is ineffective. They establish insufficient evidence for the tested bounded setup. Action context, decision-aligned losses and calibrated abstention are future proposals requiring separate prospective protocols and new authorized evidence. No further search is part of this closure. Exact claims and reproducibility limits remain in the [evidence matrix](claims_evidence_matrix.md), [inventory](artifact_inventory.md) and [reproduction guide](reproduction_guide.md).

| Case | TRAIN query | Candidate / RRF rank | Baseline → swapped | Utility | Source CSV line |
| --- | --- | --- | --- | --- | --- |
| M3 improved | 18 | 3899896 / 38 | 0.000000 → 0.289065 | 0.289064826 | results/improvement_2C/2c_4/failure_analysis.csv:45 |
| M3 harmed | 199 | 6251620 / 28 | 0.630930 → 0.000000 | -0.630929754 | results/improvement_2C/2c_4/failure_analysis.csv:353 |
| M3 missed opportunity | 186 | 5850219 / 23 | 0.000000 → 0.000000 | 0.000000000 | results/improvement_2C/2c_4/failure_analysis.csv:333 |
| W-M3 added neutral swap | 14 | 3986403 / 70 | 0.386853 → 0.386853 | 0.000000000 | results/improvement_2C/2c_4b/failure_analysis.csv:17 |
| W-M3 improved vs M3 | 186 | 16855829 / 22 | 0.000000 → 0.630930 | 0.630929754 | results/improvement_2C/2c_4b/failure_analysis.csv:167 |
| W-M3 harmed vs M3 | 178 | 13831558 / 21 | 0.775739 → 0.775739 | 0.000000000 | results/improvement_2C/2c_4b/failure_analysis.csv:161 |

<a id="section-7"></a>

## 7. Research Contributions

The methodological contribution is controlled policy-dependent signed utility: replacing original C20 separates relevance from marginal subset value, while the restricted oracle separates attainable headroom from feature-based learnability. Candidate/pool/relative schemas make pool awareness an explicit fixed-budget ablation.

Implementation contributions are deterministic labels and integrity checks, six query-grouped OOF configurations, fold-local preprocessing, strict single-swap selection, objective weighting and saved fold states. Historical test records report 8 early, 9 standard and 7 weighted tests; none was rerun for this revision. Exact summaries, cases, model metadata and bilingual documentation form a traceable research package.

The empirical contribution is bounded negative/inconclusive evidence: sparse supervision and substantial oracle headroom coexist with unsupported learned improvement; fixed weighting mainly adds neutral actions. This narrows defensible claims and supplies reusable diagnostics. It is not a state-of-the-art, global novelty, causal feature-importance or accepted-deployment claim. Technical completion does not require declaring a successful selector.

<a id="section-8"></a>

## 8. Conclusion and Relationship to Improvement 3

Improvement 2C is **CLOSED_WITH_INCONCLUSIVE_FINDINGS**. Labels, feasibility and both bounded pilots are complete; no learned selector is accepted for advancement/deployment. Oracle gain 0.019288 establishes restricted TRAIN headroom, but M3/W-M3 baseline gains 0.002416/0.003097 fail the practical/statistical rules. All five registered intervals include zero; neither pool ablation supports benefit. The fixed weighting experiment supplies insufficient evidence to advance utility learning, not permission to tune another weight after observing outcomes.

The intended separate-system handoff allows S0 static Prefix, S1 static Full and S3 agentic incremental without an accepted learned selector. S2 static learned and S4 agentic learned remain unavailable. AG5.2 is deferred and NOT_AUTHORIZED. This is an intended relationship, not verification of Improvement 3; its worktree was not accessed or modified. Independent learned-selector VALIDATION, TEST and cross-domain evaluation remain NOT_EXECUTED.

The [closure JSON](research_closure.json) and [final decision](final_research_decision.md) are unchanged. Use the [Seminar handoff](seminar_report_handoff.md), [exact ranking results](verified_results.csv) and [registered comparisons](registered_comparisons.csv). This is the primary reading edition; raw experimental artifacts remain separate reproducibility dependencies, not Git-retained data.
