# PoolAdapt CS4-N: No-Training Controlled Evaluation Report (Development Only)

## Status
- **Technical status**: `PASSED` (all Step 0 integrity, parity, canonical nDCG, bootstrap equivalence, and schema preflight checks passed).
- **Research acceptance**: `PENDING GROUP REVIEW` (exploratory Development-only evaluation; does not establish learned Selector effectiveness).

## Definitions & Methods
- **Population**: SciFact Development (`N=809` queries: `TRAIN=647`, `VALIDATION=162`; `80,900` pairs; `919` positive qrels pairs).
- **Tie-break & Ordering**: Queries sorted strictly by ascending `int(query_id)`. Within any selected subset, CE rerank order is `ce_score` descending, `rrf_rank` ascending, `doc_id` ascending (matching `src/reranking/cross_encoder.py`'s stable Timsort over RRF-ordered candidates; `0` top-11 exact ties observed across `809` queries).
- **Metrics**: `ndcg_at_k`, `recall_at_k`, `mrr_at_k` (`@10`) imported read-only from `src/evaluation/retrieval_metrics.py`.
- **Random Baseline**: `200` deterministic draws per query and `K` (`seed = 42 + rep`, `rep = 0..199`, identical draws across all 3 metrics); per-query mean over `200` draws used for paired comparisons.
- **Bootstrap**: `10,000` paired resamples, percentile 95% CI, fresh `random.Random(42)` per population size (`n=809` and `n=774`), validated against pure-Python reference (`max_abs_diff <= 1e-12`). Exploratory CIs; no causal claims.

## Input Integrity & Step 0 Validation
- `candidate_features.csv`: matched `raw` against `cs1_cross_encoder_cache_metadata.json` (`bab7bc8bafb5c60857cde13ee096ef76537694259f2f0eff14a93aa8e9404b0f`).
- `cs1_cross_encoder_cache_scores.csv`: **Observed, not verified against a reference** (raw `17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37`, LF `283484f13efe716115bba98c686140a51458066f6362a29bb6a82c94327b52f6`).
- `results/baseline_verification/query_level_table.csv`: LF-normalized SHA-256 matched `645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f` (raw `a8f482350d3c9764df14ab84fd765c247105cd3e8af41a25f31db1f4eaf50e99`).
- **Parity**: `809/809` exact set+order match for `fixed_prefix_{10,20,30,50,100}` and `full_rerank`; canonical `nDCG@10` max per-query diff `2.220e-16` (`<= 1e-9`), means match within `1e-6`.
- **Bootstrap equivalence**: `all_development` (`n=809`) max diff `3.469e-18`; `positive_in_pool` (`n=774`) max diff `6.939e-18`.

## Step 1: Zero-Positive Accounting
- `ALL_DEVELOPMENT (N=809)`: `0` with no qrels at all; **`35`** with no positive in pool (`774` with >=1 positive in pool); prefix misses: K=10 `136`, K=20 `86`, K=30 `71`, K=50 `50`.
- `TRAIN (N=647)`: **`29`** with no positive in pool (`618` with >=1); `VALIDATION (N=162)`: **`6`** (`156` with >=1). **Exact agreement with owner cross-check (774 / 35 / 29 TRAIN).**

## Step 2: Matched-Budget Baseline Matrix (`N=809` All & `N=774` Pos-in-Pool)
| K | Policy | All-809 nDCG@10 | All-809 Recall@10 | All-809 MRR@10 | PosPool-774 nDCG@10 | PosPool-774 Recall@10 | PosPool-774 MRR@10 | Note |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 10 | RRF | 0.705268 | 0.819448 | 0.674023 | 0.737159 | 0.856503 | 0.704502 | informative |
| 10 | BM25 | 0.687440 | 0.783663 | 0.663075 | 0.718526 | 0.819100 | 0.693059 | informative |
| 10 | Dense | 0.694396 | 0.785558 | 0.671781 | 0.725796 | 0.821081 | 0.702159 | informative |
| 10 | Random | 0.089662 | 0.095680 | 0.094196 | 0.093717 | 0.100006 | 0.098455 | informative |
| 20 | RRF | 0.712397 | 0.837474 | 0.678179 | 0.744611 | 0.875345 | 0.708846 | informative |
| 20 | BM25 | 0.691092 | 0.794417 | 0.664116 | 0.722343 | 0.830340 | 0.694147 | informative |
| 20 | Dense | 0.700897 | 0.812752 | 0.670979 | 0.732591 | 0.849505 | 0.701320 | informative |
| 20 | Random | 0.169323 | 0.186263 | 0.173995 | 0.176980 | 0.194685 | 0.181863 | informative |
| 30 | RRF | 0.711331 | 0.839534 | 0.676724 | 0.743497 | 0.877498 | 0.707325 | informative |
| 30 | BM25 | 0.691622 | 0.797404 | 0.663798 | 0.722897 | 0.833463 | 0.693815 | informative |
| 30 | Dense | 0.700347 | 0.815637 | 0.669503 | 0.732016 | 0.852519 | 0.699778 | informative |
| 30 | Random | 0.242219 | 0.269326 | 0.245374 | 0.253172 | 0.281504 | 0.256469 | informative |
| 50 | RRF | 0.709589 | 0.833457 | 0.676864 | 0.741676 | 0.871146 | 0.707471 | informative |
| 50 | BM25 | 0.691809 | 0.800185 | 0.662701 | 0.723092 | 0.836370 | 0.692668 | informative |
| 50 | Dense | 0.704818 | 0.821199 | 0.673875 | 0.736690 | 0.858333 | 0.704347 | informative |
| 50 | Random | 0.385363 | 0.437201 | 0.381422 | 0.402789 | 0.456971 | 0.398670 | informative |
| 100 | Full_Rerank | 0.706328 | 0.828719 | 0.674391 | 0.738268 | 0.866193 | 0.704887 | Full Rerank reference (K=100) |
| 100 | BM25 | 0.706328 | 0.828719 | 0.674391 | 0.738268 | 0.866193 | 0.704887 | identical by construction to Full Rerank (RRF K=100) |
| 100 | Dense | 0.706328 | 0.828719 | 0.674391 | 0.738268 | 0.866193 | 0.704887 | identical by construction to Full Rerank (RRF K=100) |
| 100 | Random | 0.706328 | 0.828719 | 0.674391 | 0.738268 | 0.866193 | 0.704887 | identical by construction to Full Rerank (RRF K=100) |

## Step 3: Paired Comparisons (`nDCG@10`; Full CSV covers all 3 metrics)
| Group | Comparison | Metric | All-809 Est [95% CI] | All-809 Nonzero | PosPool-774 Est [95% CI] | PosPool-774 Nonzero |
|:---|:---|:---|:---|---:|:---|---:|
| policy_vs_rrf | BM25_minus_RRF_K10 | ndcg10 | -0.017828 [-0.030185, -0.005985] | 139 | -0.018634 [-0.031995, -0.005995] | 139 |
| policy_vs_rrf | Dense_minus_RRF_K10 | ndcg10 | -0.010872 [-0.026477, +0.003936] | 172 | -0.011363 [-0.027375, +0.004722] | 172 |
| policy_vs_rrf | Random_minus_RRF_K10 | ndcg10 | -0.615605 [-0.641206, -0.590898] | 774 | -0.643443 [-0.668207, -0.618959] | 774 |
| policy_vs_rrf | BM25_minus_RRF_K20 | ndcg10 | -0.021304 [-0.030419, -0.012258] | 116 | -0.022268 [-0.031808, -0.013079] | 116 |
| policy_vs_rrf | Dense_minus_RRF_K20 | ndcg10 | -0.011500 [-0.024937, +0.001414] | 138 | -0.012020 [-0.025792, +0.001805] | 138 |
| policy_vs_rrf | Random_minus_RRF_K20 | ndcg10 | -0.543074 [-0.565673, -0.520592] | 763 | -0.567631 [-0.589476, -0.545434] | 763 |
| policy_vs_rrf | BM25_minus_RRF_K30 | ndcg10 | -0.019709 [-0.028635, -0.011275] | 97 | -0.020600 [-0.029740, -0.011861] | 97 |
| policy_vs_rrf | Dense_minus_RRF_K30 | ndcg10 | -0.010984 [-0.022623, +0.000133] | 115 | -0.011481 [-0.023492, +0.000152] | 115 |
| policy_vs_rrf | Random_minus_RRF_K30 | ndcg10 | -0.469112 [-0.489443, -0.449060] | 759 | -0.490326 [-0.509844, -0.470540] | 759 |
| policy_vs_rrf | BM25_minus_RRF_K50 | ndcg10 | -0.017780 [-0.026896, -0.009314] | 72 | -0.018584 [-0.027958, -0.009818] | 72 |
| policy_vs_rrf | Dense_minus_RRF_K50 | ndcg10 | -0.004771 [-0.013919, +0.003706] | 89 | -0.004987 [-0.014409, +0.004076] | 89 |
| policy_vs_rrf | Random_minus_RRF_K50 | ndcg10 | -0.324226 [-0.339342, -0.309495] | 736 | -0.338888 [-0.353427, -0.324320] | 736 |
| policy_vs_rrf | BM25_minus_RRF_K100 | ndcg10 | 0.000000 (identical by construction, comparison not informative) | 0 | 0.000000 (identical by construction, comparison not informative) | 0 |
| policy_vs_rrf | Dense_minus_RRF_K100 | ndcg10 | 0.000000 (identical by construction, comparison not informative) | 0 | 0.000000 (identical by construction, comparison not informative) | 0 |
| policy_vs_rrf | Random_minus_RRF_K100 | ndcg10 | 0.000000 (identical by construction, comparison not informative) | 0 | 0.000000 (identical by construction, comparison not informative) | 0 |
| prefix_vs_prefix10 | RRF_K20_minus_RRF_K10 | ndcg10 | +0.007129 [-0.001970, +0.016579] | 127 | +0.007452 [-0.001948, +0.017025] | 127 |
| prefix_vs_prefix10 | RRF_K30_minus_RRF_K10 | ndcg10 | +0.006064 [-0.004339, +0.016471] | 148 | +0.006338 [-0.004192, +0.017065] | 148 |
| prefix_vs_prefix10 | RRF_K50_minus_RRF_K10 | ndcg10 | +0.004322 [-0.006999, +0.015732] | 159 | +0.004517 [-0.007011, +0.016481] | 159 |
| prefix_vs_prefix10 | RRF_K100_minus_RRF_K10 | ndcg10 | +0.001060 [-0.010281, +0.012620] | 159 | +0.001108 [-0.010340, +0.012938] | 159 |
| prefix_vs_full | RRF_K10_minus_Full | ndcg10 | -0.001060 [-0.012623, +0.010278] | 159 | -0.001108 [-0.012956, +0.010335] | 159 |
| prefix_vs_full | RRF_K20_minus_Full | ndcg10 | +0.006069 [-0.001124, +0.013095] | 102 | +0.006343 [-0.001413, +0.013563] | 102 |
| prefix_vs_full | RRF_K30_minus_Full | ndcg10 | +0.005003 [-0.000667, +0.010358] | 72 | +0.005229 [-0.000648, +0.010742] | 72 |
| prefix_vs_full | RRF_K50_minus_Full | ndcg10 | +0.003261 [+0.001257, +0.005449] | 34 | +0.003409 [+0.001339, +0.005662] | 34 |

## Step 4: Preliminary MDE (`nDCG@10`; Informative Comparisons Only)
**PRELIMINARY — NOT OFFICIAL, NOT A THRESHOLD, NOT A GO/NO-GO RULE.** Not a complete power analysis; `K=100` structurally identical comparisons are excluded.

| Comparison | Metric | All-809 SD | All-809 Prelim. MDE | PosPool-774 SD | PosPool-774 Prelim. MDE |
|:---|:---|---:|---:|---:|---:|
| BM25_minus_RRF_K10 | ndcg10 | 0.176425 | 0.017378 | 0.180333 | 0.018160 |
| Dense_minus_RRF_K10 | ndcg10 | 0.219328 | 0.021603 | 0.224226 | 0.022580 |
| Random_minus_RRF_K10 | ndcg10 | 0.367073 | 0.036156 | 0.350583 | 0.035304 |
| BM25_minus_RRF_K20 | ndcg10 | 0.128855 | 0.012692 | 0.131659 | 0.013258 |
| Dense_minus_RRF_K20 | ndcg10 | 0.191156 | 0.018829 | 0.195420 | 0.019679 |
| Random_minus_RRF_K20 | ndcg10 | 0.327957 | 0.032303 | 0.313796 | 0.031600 |
| BM25_minus_RRF_K30 | ndcg10 | 0.125790 | 0.012390 | 0.128535 | 0.012944 |
| Dense_minus_RRF_K30 | ndcg10 | 0.164456 | 0.016199 | 0.168121 | 0.016930 |
| Random_minus_RRF_K30 | ndcg10 | 0.290597 | 0.028623 | 0.279026 | 0.028098 |
| BM25_minus_RRF_K50 | ndcg10 | 0.126572 | 0.012467 | 0.129348 | 0.013025 |
| Dense_minus_RRF_K50 | ndcg10 | 0.127072 | 0.012516 | 0.129913 | 0.013082 |
| Random_minus_RRF_K50 | ndcg10 | 0.214746 | 0.021152 | 0.207916 | 0.020937 |
| RRF_K20_minus_RRF_K10 | ndcg10 | 0.132233 | 0.013025 | 0.135185 | 0.013613 |
| RRF_K30_minus_RRF_K10 | ndcg10 | 0.148444 | 0.014622 | 0.151762 | 0.015283 |
| RRF_K50_minus_RRF_K10 | ndcg10 | 0.163513 | 0.016106 | 0.167171 | 0.016834 |
| RRF_K100_minus_RRF_K10 | ndcg10 | 0.163147 | 0.016070 | 0.166800 | 0.016797 |
| RRF_K10_minus_Full | ndcg10 | 0.163147 | 0.016070 | 0.166800 | 0.016797 |
| RRF_K20_minus_Full | ndcg10 | 0.103292 | 0.010174 | 0.105597 | 0.010634 |
| RRF_K30_minus_Full | ndcg10 | 0.078491 | 0.007731 | 0.080241 | 0.008080 |
| RRF_K50_minus_Full | ndcg10 | 0.030264 | 0.002981 | 0.030933 | 0.003115 |

## Step 5: Rank-Gap Heuristic
`NOT DEFINED - skipped` (repository Markdown docs mention `rank-gap` / `rank_gap` only as a candidate/pool feature, with no written selection-policy definition).

## Step 6: Reranking Cost & Historical Latency (`N=809`)
*Note: Compression ratio alone is not evidence of effectiveness. Historical rerank-stage latency only; hardware unverified; not comparable with CPU CE-cache run; reported per K, not per selection method.*

| K | Saved Key | Pairs/Q | Compression | Mean Lat (s) | P50 Lat (s) | P95 Lat (s) | Audit |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 10 | fixed_prefix_10 | 10 | 0.90 | 0.0563 | 0.0592 | 0.0621 | fixed_prefix_100 latency = INVALID (copy of K=50) |
| 20 | fixed_prefix_20 | 20 | 0.80 | 0.1141 | 0.1173 | 0.1227 | fixed_prefix_100 latency = INVALID (copy of K=50) |
| 30 | fixed_prefix_30 | 30 | 0.70 | 0.1775 | 0.1803 | 0.1900 | fixed_prefix_100 latency = INVALID (copy of K=50) |
| 50 | fixed_prefix_50 | 50 | 0.50 | 0.2599 | 0.2582 | 0.2972 | fixed_prefix_100 latency = INVALID (copy of K=50) |
| 100 | full_rerank | 100 | 0.00 | 0.5073 | 0.5007 | 0.6030 | fixed_prefix_100 latency = INVALID (copy of K=50) |

## Step 7: Failure-Case Analysis (`K=20`: `RRF Prefix-20` vs `Full Rerank`, `N=809`)
- Counts on `nDCG@10`: Full Rerank better = `19`, Equal = `707`, RRF Prefix-20 better = `83` (details and relevant-doc RRF/CE ranks in `cs4n_failure_cases.csv`).
- **Oracle Headroom Context**: From `cs1_oracle_headroom.csv` (`K=20`, `N=809`): `RRF nDCG@10 = 0.712397`, `Full nDCG@10 = 0.706328`, `Oracle-Qrels(20) nDCG@10 = 0.948660` (non-deployable upper bound using qrels), `Oracle-Qrels(20) - RRF(20) = +0.236264` (`318/809` positive queries).

## Limitations
1. SciFact only (Development split `N=809`).
2. Single Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
3. Qrels are positive-only (`919` positive pairs, `0` explicit negatives).
4. `UNJUDGED` candidates are treated as non-relevant by the existing metric implementation; this is an evaluation limitation, not a verified negative label.
5. `35` queries (`29` TRAIN, `6` VAL) have no positive inside the 100-candidate pool.
6. `VALIDATION` (`162` queries) was already inspected in CS1 and used in proposing `K=20`; it is not an untouched holdout.
7. `TEST` was not accessed.
8. Latency measurements are historical (`results/phase2/development_reranking/`) and hardware is not verified; `fixed_prefix_100` latency is invalid (copy of `K=50`).
9. CE cache hash (`cs1_cross_encoder_cache_scores.csv`) is observed, not verified against a reference.
10. All results are exploratory and pending group review.

## Mode A Provenance Record
```json
{
  "head_before": "13b8af728abf85fb9c4bfce9eb72d2cff9d4218b",
  "pre_existing_worktree_changes": [
    "?? improvement/improvement_2b/"
  ],
  "git_dirty_before": true,
  "mode_a_command": "improvement/improvement_2b/cs4n_analysis.py",
  "mode_a_timestamp_utc": "2026-12-09T07:55:34.068712+00:00",
  "input_hashes": {
    "candidate_features_raw": "bab7bc8bafb5c60857cde13ee096ef76537694259f2f0eff14a93aa8e9404b0f",
    "candidate_features_lf": "ad95504553098f5db357606c39bbfcaa2b95ae6063986015bc5d2b8718ef10cc",
    "candidate_features_match": "raw",
    "ce_scores_raw_observed_not_verified": "17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37",
    "ce_scores_lf_observed_not_verified": "283484f13efe716115bba98c686140a51458066f6362a29bb6a82c94327b52f6",
    "canonical_table_raw": "a8f482350d3c9764df14ab84fd765c247105cd3e8af41a25f31db1f4eaf50e99",
    "canonical_table_lf": "645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f"
  }
}
```
