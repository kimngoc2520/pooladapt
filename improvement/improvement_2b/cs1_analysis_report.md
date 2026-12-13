# PoolAdapt CS1 Steps 1–2 Exploratory Report (Development Only)

## Scope, Technical Status, and Research Acceptance
- **Scope**: Exploratory development-only analysis (`TRAIN=647`, `VALIDATION=162`, total `809` queries; `80,900` candidate pairs) computed from the existing pointwise Cross-Encoder cache (`cs1_cross_encoder_cache_scores.csv`). No Cross-Encoder inference, no model loading, no training, no TEST split access, and no CS1 go/no-go decision.
- **Technical Status**: All Step 0 integrity, hash, parity, canonical nDCG@10, DP brute-force verification, metric convention, and real-data invariant checks **PASSED**.
- **Research Acceptance**: **Group review pending** (technical pass does not imply research acceptance).

## Definitions
- **Pool & Prefix**: For each query, $S_{100}$ is the RRF candidate pool ($N=100$), $S_K$ is the RRF prefix-$K$, $T_K$ is the Cross-Encoder top-10 of $S_K$ (tie-break: `ce_score` descending, `rrf_rank` ascending, `doc_id` ascending), and $T_{100}$ is the teacher (Full Rerank) top-10.
- **Relevance Promotion (Table A)**: Using development qrels (`919` total positive pairs across `809` queries; `875` positive pairs present in the $N=100$ pools), `outside` is positives in $S_K \setminus T_{10}$, `promoted` is `outside` $\cap T_K$, `lost` is $(rel \cap T_{10}) \setminus T_K$, `retained` is $(rel \cap T_{10}) \cap T_K$, and `net = promoted - lost`. Promotion/loss rates report explicit denominators: `outside`, `919` (all development positives), and `875` (in-pool positives).
- **Teacher Recall (Table B)**: $|S_K \cap T_{100}| / 10$ averaged over the `809` development queries.
- **Oracle-Qrels(K)**: **Non-deployable UPPER BOUND** that uses development qrels to choose a size-$K$ subset maximizing **nDCG@10** under CE ordering (`oracle_dcg` exact DP). Because it uses qrels and removes distractors, it is NOT deployable, is NOT an estimate of what any selector can achieve, and may exceed Full Rerank. Reported `Oracle-Qrels` `Recall@10` and `MRR@10` in `cs1_oracle_headroom.csv` / `cs1_oracle_by_query.csv` are evaluated on **one reconstructed nDCG-optimal solution** (`oracle_dp_with_topn`), **not** from separate oracles maximizing Recall@10 or MRR@10 individually; **multiple tied nDCG-optimal solutions may exist** (for example, among equal-gain or zero-gain fillers within the DP window $M = N - K + 10$).
- **Oracle-Teacher(K)**: Ceiling of the teacher-imitation objective; equals Full Rerank for every $K \ge 10$ (any size-$K$ subset containing $T_{100}$ achieves Full Rerank top-10). Do not interpret as a deployable selector result.
- **Candidate Characteristics Group `other_outside_prefix10`**: Defined as **all non-relevant candidates in the full $N=100$ pool with RRF rank > 10** (`{d in S_100 : rrf_rank(d) > 10} \ rel`), rather than only the candidates newly added to $S_K \setminus S_{10}$ at a specific $K$ (which is why its count $n = 72,681$ is identical for $K \in \{20, 30, 100\}$).

## Step 0 Verification Summary
- **candidate_features.csv**: SHA-256 matched `raw` against `cs1_cross_encoder_cache_metadata.json` (`bab7bc8bafb5c60857cde13ee096ef76537694259f2f0eff14a93aa8e9404b0f`).
- **cs1_cross_encoder_cache_scores.csv**: `NO RECORDED REFERENCE HASH` (checkpoint `manifest.json` has no per-chunk hashes/counts). Observed SHA-256 (not verified against a reference): raw `17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37`, LF-normalized `283484f13efe716115bba98c686140a51458066f6362a29bb6a82c94327b52f6`.
- **Canonical table (`query_level_table.csv`)**: LF-normalized SHA-256 matched `645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f` (`raw=a8f482350d3c9764df14ab84fd765c247105cd3e8af41a25f31db1f4eaf50e99`).
- **Parity**: 809/809 exact top-10 set+order match for `fixed_prefix_{10,20,30,50,100}` and `full_rerank`; canonical per-query nDCG@10 diffs $\le 10^{-9}$ and means match within $10^{-6}$.
- **Boundary gap (rank 10 vs rank 11)**: min `0.000558138`, `< 1e-4`: `0`, `< 1e-3`: `4`, top-11 exact ties: `0`.
- **DP verification & metric convention**: `n=3` (`200` pools) and `n=4` (`50` pools), `0` disagreements (`tol=1e-12`); metric convention check `PASSED`; real-data invariants `PASSED`.

## Step 1 (A): Relevance-Label Promotion Analysis (Exploratory)
| K | Outside | Promoted | Lost | Retained | Net | Non-rel Entering | Non-rel Displaced | Net (>0 / =0 / <0) | Promoted/Outside | Promoted/919 | Promoted/875 | Mean nDCG@10 | Mean Recall@10 | Mean MRR@10 | Stage 0.5 Match |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|
| 10 | 0 | 0 | 0 | 746 | 0 | 0 | 0 | 0/809/0 | 0.0000 | 0.0000 | 0.0000 | 0.705268 | 0.819448 | 0.674023 | N/A (K=10) |
| 20 | 62 | 43 | 27 | 719 | 16 | 2578 | 2594 | 43/740/26 | 0.6935 | 0.0468 | 0.0491 | 0.712397 | 0.837474 | 0.678179 | True |
| 30 | 83 | 51 | 33 | 713 | 18 | 3176 | 3194 | 50/727/32 | 0.6145 | 0.0555 | 0.0583 | 0.711331 | 0.839534 | 0.676724 | True |
| 50 | 112 | 56 | 41 | 705 | 15 | 3651 | 3666 | 54/715/40 | 0.5000 | 0.0609 | 0.0640 | 0.709589 | 0.833457 | 0.676864 | True |
| 100 | 129 | 53 | 43 | 703 | 10 | 3921 | 3931 | 52/715/42 | 0.4109 | 0.0577 | 0.0606 | 0.706328 | 0.828719 | 0.674391 | True |

## Step 1 (B): Teacher-Label Recall of Prefix-K (Exploratory)
| Method | K | Teacher Recall (|S_K ∩ T_100| / 10) | Teacher Hits (/10) | Draw Std | Draws |
|:---|---:|---:|---:|---:|---:|
| RRF | 10 | 0.508776 | 5.0878 | 0.000000 | 1 |
| RRF | 20 | 0.683684 | 6.8368 | 0.000000 | 1 |
| RRF | 30 | 0.776761 | 7.7676 | 0.000000 | 1 |
| RRF | 50 | 0.891224 | 8.9122 | 0.000000 | 1 |
| RRF | 100 | 1.000000 | 10.0000 | 0.000000 | 1 |
| BM25 | 10 | 0.481335 | 4.8133 | 0.000000 | 1 |
| BM25 | 20 | 0.640297 | 6.4030 | 0.000000 | 1 |
| BM25 | 30 | 0.722744 | 7.2274 | 0.000000 | 1 |
| BM25 | 50 | 0.817676 | 8.1768 | 0.000000 | 1 |
| BM25 | 100 | 1.000000 | 10.0000 | 0.000000 | 1 |
| Dense | 10 | 0.395550 | 3.9555 | 0.000000 | 1 |
| Dense | 20 | 0.538319 | 5.3832 | 0.000000 | 1 |
| Dense | 30 | 0.614833 | 6.1483 | 0.000000 | 1 |
| Dense | 50 | 0.712114 | 7.1211 | 0.000000 | 1 |
| Dense | 100 | 1.000000 | 10.0000 | 0.000000 | 1 |
| Random | 10 | 0.099921 | 0.9992 | 0.003077 | 200 |
| Random | 20 | 0.200271 | 2.0027 | 0.003834 | 200 |
| Random | 30 | 0.299472 | 2.9947 | 0.004838 | 200 |
| Random | 50 | 0.500238 | 5.0024 | 0.005435 | 200 |
| Random | 100 | 1.000000 | 10.0000 | 0.000000 | 200 |

## Step 1: Candidate Characteristics (Descriptive Only, No Hypothesis Tests)
Full descriptive statistics (`n`, `n_non_missing`, `median`, `q1`, `q3`, `iqr`, `missing_share`) for `relevant_promoted`, `relevant_displaced`, and `other_outside_prefix10` (all non-relevant pool candidates with RRF rank > 10, across the full $N=100$ pool) at $K \in \{20, 30, 100\}$ across `rrf_rank`, `bm25_rank`, `dense_rank`, `ce_rank` are recorded in `cs1_candidate_characteristics.csv`.

## Step 2: Oracle Headroom & Preliminary MDE (Exploratory)
Note: `Oracle-Qrels` optimizes nDCG@10; its Recall@10 and MRR@10 columns in the accompanying CSVs reflect one reconstructed nDCG-optimal subset (multiple tied nDCG-optimal subsets may exist).

| K | RRF nDCG@10 | BM25 nDCG@10 | Dense nDCG@10 | Random nDCG@10 | Oracle-Qrels nDCG@10 | Oracle-Teacher / Full nDCG@10 | Oracle-Qrels - RRF (95% CI) | Oracle-Teacher - RRF (95% CI) | Oracle-Qrels - Full (95% CI) | Pos Queries (OQ-RRF) |
|---:|---:|---:|---:|---:|---:|---:|:---|:---|:---|---:|
| 10 | 0.705268 | 0.687440 | 0.694396 | 0.089662 | 0.953310 | 0.706328 | +0.248042 [+0.223526, +0.272214] | +0.001060 [-0.010281, +0.012620] | +0.246982 [+0.222481, +0.271316] | 319 |
| 20 | 0.712397 | 0.691092 | 0.700897 | 0.169323 | 0.948660 | 0.706328 | +0.236264 [+0.212912, +0.260088] | -0.006069 [-0.013104, +0.001110] | +0.242333 [+0.218355, +0.266323] | 318 |
| 30 | 0.711331 | 0.691622 | 0.700347 | 0.242219 | 0.942575 | 0.706328 | +0.231244 [+0.208333, +0.254634] | -0.005003 [-0.010363, +0.000666] | +0.236247 [+0.212804, +0.260012] | 316 |
| 50 | 0.709589 | 0.691809 | 0.704818 | 0.385363 | 0.935168 | 0.706328 | +0.225579 [+0.202574, +0.248696] | -0.003261 [-0.005451, -0.001257] | +0.228840 [+0.205774, +0.252419] | 314 |
| 100 | 0.706328 | 0.706328 | 0.706328 | 0.706328 | 0.706328 | 0.706328 | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] | 0 |

### Preliminary MDE Ratios (Preliminary, NOT Official, NOT a Threshold)
Note: Differences with all per-query values within `1e-12` (including `K=100` `OracleQrels-RRF` where `Oracle-Qrels(100) == Full == RRF(100)`) are normalized to `0.0` with `Headroom / MDE Ratio = N/A`.

| K | Comparison | Mean Diff | SD (ddof=1) | Preliminary MDE | Headroom / MDE Ratio |
|---:|:---|---:|---:|---:|---:|
| 10 | OracleQrels-RRF | +0.248042 | 0.354458 | 0.034914 | 7.1045 |
| 10 | Full-RRF | +0.001060 | 0.163147 | 0.016070 | 0.0660 |
| 10 | RRF-RRF10 | +0.000000 | 0.000000 | 0.000000 | N/A |
| 20 | OracleQrels-RRF | +0.236264 | 0.339251 | 0.033416 | 7.0704 |
| 20 | Full-RRF | -0.006069 | 0.103292 | 0.010174 | -0.5965 |
| 20 | RRF-RRF10 | +0.007129 | 0.132233 | 0.013025 | 0.5474 |
| 30 | OracleQrels-RRF | +0.231244 | 0.333513 | 0.032851 | 7.0393 |
| 30 | Full-RRF | -0.005003 | 0.078491 | 0.007731 | -0.6471 |
| 30 | RRF-RRF10 | +0.006064 | 0.148444 | 0.014622 | 0.4147 |
| 50 | OracleQrels-RRF | +0.225579 | 0.328584 | 0.032365 | 6.9698 |
| 50 | Full-RRF | -0.003261 | 0.030264 | 0.002981 | -1.0940 |
| 50 | RRF-RRF10 | +0.004322 | 0.163513 | 0.016106 | 0.2683 |
| 100 | OracleQrels-RRF | +0.000000 | 0.000000 | 0.000000 | N/A |
| 100 | Full-RRF | +0.000000 | 0.000000 | 0.000000 | N/A |
| 100 | RRF-RRF10 | +0.001060 | 0.163147 | 0.016070 | 0.0660 |

## Limitations
- SciFact development splits only (`TRAIN=647`, `VALIDATION=162`); findings may not generalize to other datasets or TEST.
- Single Cross-Encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- Pointwise CE score cache was built on CPU (`batch_size=32`).
- Device and batch size of the saved Full Rerank run (`results/phase2/development_reranking/`) are not recorded in existing saved reranking artifacts.
- Hugging Face model revision is not pinned by the baseline reranker code.
- SciFact qrels are positive-only (unjudged candidates are treated as non-relevant / gain 0).

## Proposed Decision Rule (PROPOSED, to be confirmed by the group, evaluated by the group and not by this script)
PROPOSED, to be confirmed by the group, evaluated by the group and not by this script: "If the teacher-consistent headroom at K=10 (Oracle-Teacher(10) - RRF prefix-10) is smaller than the preliminary MDE at K=10, the primary endpoint for CS2/CS3 moves to K=20 (pre-registered) or the study reports a diagnosed negative result. At K>=20 teacher imitation cannot exceed Full, which is below RRF prefix-20, so relevance supervision from Development qrels is required there (qrels as training labels only, never as features)."
