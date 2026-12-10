# PoolAdapt CS2.2 — Cross-Dataset Evaluation & Adaptation Protocol

**Status:** Specification (CS2.2) — Protocol Definition Only (No runs, no tuning, no TEST access)  
**Scope:** SciFact, FiQA, HotpotQA, and future BEIR datasets.

---

## 1. Purpose and Separation Principle

Evaluating candidate-level selective reranking across datasets requires strictly separating **within-dataset generalization**, **zero-shot cross-dataset transfer**, and **cross-dataset adaptation**. Conflating these regimes invalidates cross-domain claims.

> **Binding Rule:** **FiQA and HotpotQA must never influence SciFact model selection, feature selection, hyperparameter tuning, or calibration in zero-shot experiments.**

---

## 2. Three Distinct Experimental Regimes

| Dimension | Experiment 1: Within-Dataset Generalization | Experiment 2: Zero-Shot Cross-Dataset Transfer | Experiment 3: Cross-Dataset Adaptation |
|:---|:---|:---|:---|
| **Research Question** | Does the selector generalize to unseen queries from the **same** dataset distribution? | Does a selector frozen on Source $D_S$ (e.g., SciFact) generalize to an unseen Target $D_T$ (FiQA / HotpotQA) **without** seeing $D_T$ data or labels? | How much does controlled adaptation on $D_T$'s development split change quality–cost trade-off relative to zero-shot transfer? |
| **Source training / tuning data** | $D_S$ `TRAIN` only (via query-level GroupKFold). | $D_S$ `TRAIN` + $D_S$ `VALIDATION` (frozen prior to touching $D_T$). | $D_S$ pre-trained/initialized + $D_T$ `TRAIN` (locked split, isolated from $D_T$ `VAL`/`TEST`). |
| **Model freezing** | Frozen after $D_S$ `TRAIN` CV; evaluated once on $D_S$ `VALIDATION` (and later $D_S$ `TEST` after protocol freeze). | **100% Frozen** (model weights, selector policy, $\lambda$/threshold, feature list) before any $D_T$ evaluation. | Adaptation protocol (which layers/parameters/thresholds update) must be pre-registered before touching $D_T$. |
| **Target-dataset ($D_T$) label restrictions** | N/A (same dataset). | **Zero access** to $D_T$ labels (`qrels` or teacher CE scores) for training, calibration, feature selection, early stopping, or threshold tuning. $D_T$ qrels used **solely** for final metric computation. | Target `TRAIN` labels allowed **only** according to the registered adaptation mode (unsupervised feature alignment uses zero $D_T$ labels; supervised fine-tuning uses $D_T$ `TRAIN` canonical labels only). $D_T$ `VALIDATION`/`TEST` labels remain strictly evaluation-only. |
| **Preprocessing constraints** | Scalers/imputers fit **only** on $D_S$ `TRAIN` fold; within-pool features computed per single query pool. | Global scalers/imputers remain **frozen from $D_S$**; only per-pool normalization (`within-pool z-score / relative rank`) is computed independently on each $D_T$ query's $N=100$ pool. | If $D_T$ global scalers/imputers are refit, fit **only** on $D_T$ `TRAIN` (never on $D_T$ `VAL`/`TEST`); within-pool normalization remains strictly per-query. |
| **Feedback loop prohibition** | $D_S$ `TEST` never used for model/feature choice. | **Zero feedback** from $D_T$ results back into $D_S$ model selection, feature pruning, or hyperparameter sweeps. | $D_T$ `TEST` never used for adaptation, early stopping, or budget calibration. |

---

## 3. Dataset Onboarding Prerequisites for FiQA and HotpotQA

Before executing Experiment 2 (Zero-Shot) or Experiment 3 (Adaptation) on FiQA or HotpotQA:
1. **Retrieval & Pool Logging**: Construct deterministic $N=100$ hybrid pools (`BM25` + `Dense` + `RRF k=60`) using the same retrieval backbone (`all-MiniLM-L6-v2` + BM25) and record SHA-256 manifests.
2. **Split Isolation**: Establish non-overlapping query-level `TRAIN` / `VALIDATION` / `TEST` splits (`split_metadata.json` with `overlap_count == 0` and `test_overlap_count == 0`). Note: BEIR FiQA has `train` (5,500 Q), `dev` (500 Q), `test`; BEIR HotpotQA has `train` (85,000 Q), `dev` (5,447 Q), `test`. Any sub-splitting of `train` into `TRAIN`/`VALIDATION` must be query-level and deterministic.
3. **Adapter Execution**: Run the Dataset Adapter to emit canonical records (`RELEVANT`, `NON_RELEVANT`, `UNJUDGED`, `UNKNOWN`) and verify zero schema errors, coverage counts, and zero-positive pool counts.
4. **Feature Contract Verification**: Confirm identical pre-reranking feature definitions and missingness encoding; verify no prohibited post-reranking columns exist.

---

## 4. Common Evaluation Requirements (Across All Three Experiments)

Every experiment must report, on the exact locked evaluation split without post-hoc selection:
1. **Quality metrics** (via read-only `src/evaluation/retrieval_metrics.py`): `nDCG@10` (primary), `Recall@10`, `MRR@10`.
2. **Efficiency metrics**: Mean reranked pairs/query ($K$), compression ratio ($K / 100$), P50/P95 latency (when runtime benchmarking is enabled), and selected $K$ distribution.
3. **Mandatory baselines**:
   - `RRF Prefix-K` (matched $K \in \{10, 20, 30, 50\}$)
   - `Full Rerank` ($K=100$)
   - `Random Prefix-K` (seeded draws)
   - `Cost-matched null` (permuted/unconditioned budget baseline)
   - `Oracle-Qrels(K)` (reported strictly as **non-deployable upper bound**, never as a deployable competitor)
4. **Statistical reporting**: Paired per-query differences vs. cost-matched `RRF Prefix-K` and `Fixed-10` with paired bootstrap 95% CIs (`10,000` resamples, fixed seed) and preliminary MDE context (never treated as a post-hoc stop/go rule).
5. **Agentic orchestration check**: Confirm the Agentic Router (`src/agent/`) performs orchestration only and introduces zero independent candidate selection logic.
