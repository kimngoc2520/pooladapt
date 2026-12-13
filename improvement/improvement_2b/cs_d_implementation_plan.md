# PoolAdapt 2B — CS-D v4 Implementation Plan (Preparation Only)

**Status:** Implementation Plan Ready — **NOT EXECUTED** (Do not implement or run CS-D in this task)  
**Frozen Protocol:** [cs_d_protocol.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs_d_protocol.md) (`CS-D v4`)  
**Frozen Manifest:** [cs_d_protocol_manifest.json](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs_d_protocol_manifest.json)

---

## 1. Minimal Implementation Structure

Keep all new CS-D implementation and outputs strictly under `improvement/improvement_2b/` without creating unnecessary modules or duplicating existing project utilities:

- **Single execution script (future implementation step):** `improvement/improvement_2b/cs_d_analysis.py`
  - Supports `--mode analyze` (runs validation + Levels 1–2 and writes outputs atomically/exclusively) and `--mode finalize --exit-code <code>` (or combined manifest finalization preserving real exit code).
  - Reuses read-only:
    - `src/evaluation/retrieval_metrics.py` (`ndcg_at_k`, `recall_at_k`)
    - `src/analysis/correlation.py` (`holm_adjust`)
- **Output directory:** `improvement/improvement_2b/results/cs_d/` (created only at execution time; exclusive creation per file).
- **Protected / untouched paths:** `src/`, `improvement/improvement_2/`, `data/` (TEST locked), `results/`, `improvement/improvement_2b/PoolAdapt_CS_D.md`, CS1 outputs, and CS4-N outputs.

---

## 2. Input / Output Contracts

### 2.1 Read-Only Inputs (SciFact Development Only)
1. **Protocol & Metadata:**
   - `improvement/improvement_2b/cs_d_protocol.md` (hash-verified against `cs_d_protocol_manifest.json`)
   - `improvement/improvement_2b/cs1_cross_encoder_cache_metadata.json`
2. **Pre-Reranking Pool & Features (`80,900` rows):**
   - `results/phase2/01_candidate_logging/candidate_features.csv` (SHA-256 `bab7bc8bafb5c60857cde13ee096ef76537694259f2f0eff14a93aa8e9404b0f`)
3. **Pointwise CE Cache (`80,900` rows, `OBSERVED_ONLY`):**
   - `improvement/improvement_2b/cs1_cross_encoder_cache_scores.csv`
4. **Locked Development Splits & Qrels (`647` TRAIN + `162` VALIDATION = `809`):**
   - `data/scifact/splits/train_query_ids.txt`, `data/scifact/splits/validation_query_ids.txt`
   - `data/scifact/qrels/train_split.tsv`, `data/scifact/qrels/validation.tsv`
5. **Parity & Canonical Verification Inputs:**
   - `results/phase2/development_reranking/{train,validation}/reranking_results.json`
   - `results/baseline_verification/query_level_table.csv` (LF-normalized SHA-256 `645b7b37a65aa073e324c624bb0f201b46695a0d5199a85bcc670724bc517b9f`)

### 2.2 Required Outputs under `improvement/improvement_2b/results/cs_d/`
Matching Section 11 of `cs_d_protocol.md` verbatim:
1. `preflight_fallback.csv` — `(window, rule, budget_T, fallback_count, total_additional_slots, overall_fallback_rate, mean_query_fallback_rate, queries_with_fallback, degenerate_flag)`
2. `enrichment_stratified.csv` — minimum columns: `feature, window, eligible_query_count, eligible_pair_count, auc_strat_feature_macro, auc_strat_rrf_reference_macro, mean_delta_auc, ci95_lower, ci95_upper, raw_p, holm_p, status`
3. `enrichment_descriptive.csv` — unstratified W50/W100 AUCs (`rrf_rank`, `bm25_rank`, `dense_rank`, `abs_disp`, `signed_disp`, `rrf_margin`), per-bin stratified AUCs (`11-20`, `21-30`, `31-50`, `51-100`), paired `-rrf_rank` reference per feature
4. `rule_comparison.csv` — primary `W50` across `ALL`, `TRAIN`, `VALIDATION`; minimum columns: `split, window, rule, budget_T, mean_ndcg10, mean_recall10, mean_reranked_pairs, fallback_count, overall_fallback_rate, mean_query_fallback_rate, degenerate_flag, delta_vs_fixed_prefix, ci95_lower, ci95_upper, raw_p, holm_p, delta_vs_random, mde_preliminary, decision_status`
5. `rule_comparison_w100_exploratory.csv` — same schema for exploratory `W100` (separate Holm family, never enters decision criteria)
6. `per_query_deltas.csv` — integer-ordered per-query `nDCG@10` / `Recall@10` / fallback / delta records across `(window, rule, T)` plus per-seed Random values & 5-seed mean/SD
7. `l2_positive_diagnostic.csv` — descriptive L2 promotion rate among qrels-positives outside Prefix-10 by RRF bin (`11-20`, `21-30`, `31-50`, `51-100`; no UNJUDGED-as-negative)
8. `cs_d_summary.json` — protocol version/hash, split/eligible counts, feature contract, rule/window definitions, `SeedSequence` metadata, Holm families, MDE values, criterion PASS/FAIL/NOT_EVALUABLE breakdown, final conclusion
9. `manifest.json` — protocol hash, freeze date/owner, `head_before`, `git_dirty_before`/`git_dirty_after`, input/output SHA-256s (`ce_scores` as `OBSERVED_ONLY`), CLI command, Python/package versions, seeds, TEST lock declaration, real exit code, `deviations: "none"`
10. `improvement_2b_cs_d_report.md` — concise complete diagnostic report including `local_rrf_margin` provenance caveat and limitations (§10)

---

## 3. Data Validation & Step 0 Hard Gate

Before computing any enrichment or rule results (halt and write nothing on any failure):
1. Verify frozen protocol hash matches `cs_d_protocol_manifest.json` and `candidate_features.csv` matches `bab7bc8b...4b0f`.
2. Verify `PYTHONDONTWRITEBYTECODE=1`, verify `improvement/improvement_2b/results/cs_d/` does not contain pre-existing outputs, and verify no code path touches TEST files.
3. Verify `80,900` rows, `809` unique queries (`647` TRAIN, `162` VALIDATION), `100` candidates/query (`rrf_rank = 1..100`), `0` duplicate pairs, `0` non-finite CE/RRF values, exact pair match between `candidate_features.csv` and `cs1_cross_encoder_cache_scores.csv`, and `919` positive qrels pairs across `809` queries.
4. Verify `809/809` exact top-10 parity with `fixed_prefix_{10,20,30,50,100}` and `full_rerank`, and canonical `nDCG@10` parity (`<= 1e-9` per query; `<= 1e-6` mean).
5. Enforce canonical integer query sorting (`sorted(queries, key=int)`), overriding CE cache's string order (`0, 10, 1000, ...`).

---

## 4. Deterministic Selection, Fallback & Random Sampling

1. **Features & Sentinel Rule:**
   - Missing retriever ranks use storage sentinel `101` + boolean flags `missing_bm25` / `missing_dense`.
   - `abs_disp` and `signed_disp = bm25_rank - dense_rank` are computed **only** when `not missing_bm25 and not missing_dense` (never from sentinel `101`).
   - `rrf_margin = local_rrf_margin` is read verbatim from `candidate_features.csv` (undefined at `rrf_rank == 100`).
2. **Eligibility & Tie-Breaking:**
   - Window `W50`: `11 <= rrf_rank <= 50`; `W100`: `11 <= rrf_rank <= 100`.
   - For R1 (`+signed_disp`), R2 (`-signed_disp`), R3 (`abs_disp`): score only both-present candidates in window, sort descending by `(score, -rrf_rank)` and ascending by `doc_id` (i.e., `key=lambda c: (-rule_score(c), c.rrf_rank, c.doc_id)`), take up to `m = T - 10`.
   - If fewer than `m` eligible candidates exist in window, fill remaining slots from unselected candidates in the same window sorted by `(rrf_rank asc, doc_id asc)` and log fallback slot & query flags.
   - R4 (`-rrf_rank`): verify exact match to `Fixed Prefix-T` in `W50` for all `T in {10, 15, 20, 30}` across `809/809` queries.
3. **Random-T Fixture & Reproducibility:**
   - Before main run, test deterministic sampling on a small in-memory fixture: confirm `m` items sampled without replacement (`np.random.default_rng(seed)`), zero intersection with `Prefix-10`, stable candidate sort by `doc_id` lexicographically before sampling, and exact `(query_id, T, seed)` determinism across `seed in {0, 1, 2, 3, 4}`.
4. **Subset Reranking:**
   - Combine `Prefix-10` + selected `m` candidates (`len(S) == T` verified for every query), rank `S` using cached `ce_score` desc, `rrf_rank` asc, `doc_id` asc, and take top-10 for `ndcg_at_k` / `recall_at_k`.

---

## 5. Statistical Evaluation Steps

1. **Preflight Fallback Gate (Pool-only, before reading CE/qrels outcomes):**
   - Compute `overall_fallback_rate` and `mean_query_fallback_rate` for each `(window, rule, T)` and write `preflight_fallback.csv`; mark `DEGENERATE` if `overall_fallback_rate > 0.30` on `ALL`.
2. **RNG Stream Allocation:**
   - Instantiate root `numpy.random.SeedSequence(20261205)` once and spawn deterministic child streams for: (a) Level 1 bootstrap, (b) Level 1 sign-flip permutation, (c) Level 2 W50 bootstrap, (d) Level 2 W50 permutation, (e) Level 2 W100 exploratory bootstrap/permutation.
3. **Level 1 Enrichment:**
   - Compute `L1` strictly from `Full Rerank (100)` top-10 for `rrf_rank >= 11`.
   - For each `f in (abs_disp, signed_disp, rrf_margin)` in `W50` primary bins (`11-20`, `21-30`, `31-50`), build identical valid `(pos, neg)` pairs for `f` and `-rrf_rank`, compute `ΔAUC_f(q)` per eligible query, macro-average, run `10,000` paired query bootstrap resamples (CI 95%) and `10,000` two-sided sign-flip permutations (`raw_p`), then apply Holm across the 3 primary features (`holm_p < 0.05`).
   - Run descriptive `L2` and unstratified/per-bin AUCs into `enrichment_descriptive.csv` and `l2_positive_diagnostic.csv`.
4. **Level 2 Rule Comparison:**
   - Compute paired per-query `ΔnDCG@10` against matched `Fixed Prefix-T` (`T in {15, 20, 30}`) on `ALL` (`809`), `TRAIN` (`647`), and `VALIDATION` (`162`), plus descriptive `Δ` vs 5-seed `Random-T` mean.
   - Run `10,000` paired bootstrap CI and `10,000` two-sided sign-flip permutation `raw_p`; apply Holm across the 9 primary `(R1..R3 x T=15,20,30)` comparisons in `W50` on `ALL` (separate Holm across 9 comparisons in `W100`).
   - Compute preliminary MDE `2.8 * SD(Δq, ddof=1) / sqrt(n)` and evaluate the 4 pre-registered decision criteria strictly without post-hoc adjustments.

---

## 6. Reproducibility & Verification Checklist
- All CSV tables validated in memory (identical key sets across rows) before exclusive `'x'` writes.
- Zero `TEST` file reads, zero CE inference, zero model training, zero edits to `src/`, `improvement/improvement_2/`, CS1, or CS4-N artifacts.
- `manifest.json` captures `git rev-parse HEAD`, `git status --short` before/after, SHA-256 of protocol + inputs + script + outputs, real process exit code, and explicit `OBSERVED_ONLY` / provenance-caveat notes.
