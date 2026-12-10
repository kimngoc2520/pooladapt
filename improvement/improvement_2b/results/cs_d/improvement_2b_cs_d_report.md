# PoolAdapt Improvement 2B — CS-D v4 Diagnostic Study Report

## 1. Status & Governance
- **Execution Status:** `COMPLETED_WITH_DEVIATIONS` (pre-execution RNG clarification addendum approved by owner on `2026-12-09`; zero change to hypotheses, features, windows, rules, statistical families, or decision criteria).
- **Scope:** SciFact Development only (`ALL=809`, `TRAIN=647`, `VALIDATION=162`, `80,900` pairs). `TEST` (`300` queries) strictly locked and untouched. No CE inference, no model loading, no model training.
- **Research Interpretation:** Diagnostic study only; does not establish learned selector effectiveness or external generalization (`VALIDATION` was used in CS1 and `K=20` selection).

## 2. Protocol, Addendum & Input Provenance
- **Frozen Protocol:** `CS-D v4` (`cs_d_protocol.md`, formerly `cs_d_protocol_v4_frozen.md`, SHA-256 `9bfa8f7032280fdc54335560529ed24cfc4f6da725748267c6ce016df7c02d97`).
- **RNG Addendum:** `cs_d_rng_addendum.md` (SHA-256 `e3d51a97346c748e5f84bb89443bc59fe40de787d2da4c376122be6ece1d6960`, `APPROVED_BY_OWNER` on `2026-12-09`; `candidate_id == doc_id` string-preserved; `proc=3` descriptive CI enabled).
- **Candidate Features:** `candidate_features.csv` (SHA-256 `bab7bc8bafb5c60857cde13ee096ef76537694259f2f0eff14a93aa8e9404b0f`, verified raw match). **`local_rrf_margin`:** verified against `experiments/run_candidate_logging.py:50` (`rrf_score[i] - rrf_score[i+1]`, `80,091` non-terminal / `809` terminal blank, `max_abs_err=9.888e-17`). Provenance caveat: generating script commit/hash not recorded in `metadata.json`.
- **CE Cache:** `cs1_cross_encoder_cache_scores.csv` (`OBSERVED_ONLY`: raw `17537af31c665e7b97f270c1eb2ed73416a5fa7933c38e9aa30d4e103bedbb37`, LF `283484f13efe716115bba98c686140a51458066f6362a29bb6a82c94327b52f6`).

## 3. Level 1 — Enrichment (`W50` Primary Bins: `11-20`, `21-30`, `31-50`)
*(Interpretation: incremental discrimination of `L1` CE-promoted candidates beyond coarse RRF-rank bin stratification; L1 is Cross-Encoder behavior, not relevance ground truth.)*

| Feature | Window | Eligible Q | Eligible Pairs | Macro AUC(f) | Macro AUC(-rrf_rank) | Mean ΔAUC | 95% CI | Raw p | Holm p | Status |
|:---|:---|---:|---:|---:|---:|---:|:---|---:|---:|:---|
| abs_disp | W50 | 633 | 11258 | 0.547827 | 0.590801 | -0.042974 | [-0.071917, -0.014078] | 0.0035 | 0.0035 | SIGNIFICANT_NEGATIVE |
| signed_disp | W50 | 633 | 11258 | 0.440662 | 0.590801 | -0.150139 | [-0.179288, -0.121004] | 9.999e-05 | 0.0003 | SIGNIFICANT_NEGATIVE |
| rrf_margin | W50 | 804 | 33416 | 0.517079 | 0.566796 | -0.049717 | [-0.066597, -0.033344] | 9.999e-05 | 0.0003 | SIGNIFICANT_NEGATIVE |

### L2 Conditional Qrels-Positive Diagnostic (Descriptive Only)
| Bin / Window | Qrels Positives | Unique Queries | CE-Promoted (L1=1) | Promotion Rate |
|:---|---:|---:|---:|---:|
| 11-20 | 62 | 62 | 34 | 0.5484 |
| 21-30 | 21 | 20 | 7 | 0.3333 |
| 31-50 | 29 | 27 | 11 | 0.3793 |
| 51-100 | 17 | 17 | 1 | 0.0588 |
| W50_all | 112 | 106 | 52 | 0.4643 |
| W100_all | 129 | 122 | 53 | 0.4109 |

## 4. Level 2 — Matched-Budget Rule Comparison (`W50` Primary, `ALL=809`)
*(Registered primary family: 9 tests `R1..R3 x T={15,20,30}` vs Fixed Prefix-T, Holm-adjusted across all 9 tests; `proc=3` Rule-vs-Random CI is descriptive only with no p-value or Holm adjustment.)*

| Rule | T | Mean nDCG@10 | Mean Recall@10 | Pairs/Q | Fallback Rate | Degenerate | Δ vs Fixed [95% CI] | Raw p | Holm p | Δ vs Random [95% Desc CI] | MDE | Decision |
|:---|---:|---:|---:|---:|---:|:---:|:---|---:|---:|:---|---:|:---|
| R1 | 15 | 0.707230 | 0.826246 | 15.0 | 0.0942 | False | -0.004911 [-0.011494, +0.001098] | 0.1258 | 0.6737 | +0.003094 [-0.001520, +0.007941] | 0.008979 | REJECTED |
| R1 | 20 | 0.708589 | 0.830367 | 20.0 | 0.1556 | False | -0.003808 [-0.010383, +0.001862] | 0.2152 | 0.6737 | +0.004811 [-0.000804, +0.010693] | 0.008629 | REJECTED |
| R1 | 30 | 0.708605 | 0.833869 | 30.0 | 0.2908 | False | -0.002726 [-0.008062, +0.001617] | 0.2764 | 0.6737 | +0.003993 [-0.001580, +0.009273] | 0.006865 | REJECTED |
| R2 | 15 | 0.708748 | 0.824392 | 15.0 | 0.0942 | False | -0.003393 [-0.008574, +0.001404] | 0.1859 | 0.6737 | +0.004612 [-0.000781, +0.010517] | 0.007153 | REJECTED |
| R2 | 20 | 0.708907 | 0.824701 | 20.0 | 0.1556 | False | -0.003489 [-0.007947, +0.000669] | 0.1123 | 0.6737 | +0.005129 [-0.000762, +0.011238] | 0.006170 | REJECTED |
| R2 | 30 | 0.707021 | 0.829852 | 30.0 | 0.2908 | False | -0.004310 [-0.008150, -0.001006] | 0.0138 | 0.1242 | +0.002409 [-0.002158, +0.007125] | 0.005075 | REJECTED |
| R3 | 15 | 0.707009 | 0.821714 | 15.0 | 0.0942 | False | -0.005132 [-0.010836, +0.000158] | 0.06319 | 0.5055 | +0.002873 [-0.002250, +0.008431] | 0.007778 | REJECTED |
| R3 | 20 | 0.708130 | 0.828101 | 20.0 | 0.1556 | False | -0.004266 [-0.009203, +0.000166] | 0.07619 | 0.5333 | +0.004352 [-0.001673, +0.010668] | 0.006658 | REJECTED |
| R3 | 30 | 0.709091 | 0.833972 | 30.0 | 0.2908 | False | -0.002240 [-0.005622, +0.000607] | 0.1606 | 0.6737 | +0.004479 [-0.000093, +0.009132] | 0.004417 | REJECTED |
| R4 (Fixed) | 10 | 0.705268 | 0.819448 | 10.0 | 0.0000 | False | +0.000000 | — | — | — | — | CONTROL_R4 |
| R4 (Fixed) | 15 | 0.712141 | 0.834693 | 15.0 | 0.0000 | False | +0.000000 | — | — | — | — | CONTROL_R4 |
| R4 (Fixed) | 20 | 0.712397 | 0.837474 | 20.0 | 0.0000 | False | +0.000000 | — | — | — | — | CONTROL_R4 |
| R4 (Fixed) | 30 | 0.711331 | 0.839534 | 30.0 | 0.0000 | False | +0.000000 | — | — | — | — | CONTROL_R4 |

### Random-T Baseline Summary (`ALL=809`, Seeds `0..4`, Seed SD Separate from Query Variability)
| Window | T | All-809 Random Mean nDCG@10 | Cross-Seed SD (seeds 0–4) | All-809 Random Mean Recall@10 |
|:---|---:|---:|---:|---:|
| W50 | 10 | 0.705268 | 0.000000 | 0.819448 |
| W50 | 15 | 0.704136 | 0.001557 | 0.818562 |
| W50 | 20 | 0.703778 | 0.001738 | 0.816667 |
| W50 | 30 | 0.704612 | 0.002518 | 0.819468 |
| W100 | 10 | 0.705268 | 0.000000 | 0.819448 |
| W100 | 15 | 0.703084 | 0.000935 | 0.815760 |
| W100 | 20 | 0.700976 | 0.001261 | 0.811145 |
| W100 | 30 | 0.701337 | 0.001906 | 0.810816 |

## 5. Failure Cases & Registered Decision Conclusion
**Registered Conclusion:** Within SciFact Development, the registered sparse–dense features and candidate-level rules did not identify candidates that outperform Fixed Prefix under the same reranking budget.

- `R1` (`W50`, `T=20`) worst 5 queries vs Fixed Prefix-20: `q=607` (-1.0000), `q=1047` (-1.0000), `q=1127` (-1.0000), `q=199` (-0.6309), `q=455` (-0.6309)
- `R2` (`W50`, `T=20`) worst 5 queries vs Fixed Prefix-20: `q=199` (-0.6309), `q=1161` (-0.5000), `q=376` (-0.4307), `q=545` (-0.4307), `q=894` (-0.4307)
- `R3` (`W50`, `T=20`) worst 5 queries vs Fixed Prefix-20: `q=1127` (-1.0000), `q=199` (-0.6309), `q=762` (-0.6309), `q=1161` (-0.5000), `q=545` (-0.4307)

## 6. Limitations
- SciFact Development only (`809` queries; `35` zero-positive pools: `29` TRAIN, `6` VALIDATION); `TEST=300` untouched.
- Single Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`); CE cache hash `OBSERVED_ONLY`.
- Qrels are positive-only; `UNJUDGED` candidates are never treated as verified negatives.
- `L1` measures CE teacher promotion, not ground-truth relevance; `W50` and `VALIDATION` were previously inspected in CS1.
- Coarse RRF bin stratification retains residual within-bin rank confounding; `MDE` (`2.8 * SD / sqrt(n)`) is a preliminary heuristic, not formal power analysis.
- Reranked pairs/query is a cost proxy, not measured end-to-end latency.
