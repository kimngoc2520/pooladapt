# PoolAdapt CS2.4 — Protocol Decision Matrix (SciFact Development)

**Status:** **DRAFT FOR RESEARCH-OWNER REVIEW — NOT FROZEN / NOT APPROVED**  
**Scope:** Improvement 2B (`improvement/improvement_2b/`), SciFact Development (`TRAIN=647`, `VALIDATION=162`, `N=809` queries; `80,900` candidate pairs).  
**Authority:** Prepared for research-owner review (user and ChatGPT). This document records verified evidence and candidate proposals only; **no decision is approved or frozen here**.

**Epistemic Tags Used Across CS2.4 Documents:**
- `[VE]` **Verified Evidence** — directly observed in cited repository artifacts/outputs.
- `[INF]` **Inference** — logical deduction from verified evidence.
- `[UA]` **Unverified Assumption** — hypothesis or condition not yet empirically verified.
- `[PROPOSAL]` **Proposed Research-Owner Decision** — draft option submitted for group review.
- `[BLOCK]` **Unresolved / Blocked** — prerequisite decision or evidence missing prior to CS2 training.

---

## 1. Decision A — Candidate Budget $K$ (SciFact Development)

### 1.1 Candidate Budget $K$ vs. Evaluation Cutoff `@10`
- `[VE]` **Candidate Budget $K$**: Number of candidates selected from the $N=100$ RRF pool ($|S|=K$, here RRF prefix-$K$ in CS1) and passed to the Cross-Encoder reranker (`src/reranking/`). $K$ directly determines Cross-Encoder inference cost (`K` scored pairs/query; compression ratio $K/100$). *(Source: `AGENTS.md`; `improvement/improvement_2b/cs1_analysis_report.md`)*
- `[VE]` **Evaluation Cutoff `@10`**: Fixed downstream ranking depth (`k=10` in `src/evaluation/retrieval_metrics.py`) at which `nDCG@10` (primary), `Recall@10`, and `MRR@10` are computed on the reranked subset $S$ (sorted by `ce_score` desc, `rrf_rank` asc, `doc_id` asc). Changing $K$ changes *which* candidates are exposed to the Cross-Encoder; `@10` remains fixed. *(Source: `src/evaluation/retrieval_metrics.py`; `improvement/improvement_2b/cs1_analysis.py`)*

### 1.2 CS1 Verified Evidence Table Across $K \in \{10, 20, 30, 50, 100\}$

All metrics below are `[VE]` from `improvement/improvement_2b/cs1_promotion_summary.csv`, `improvement/improvement_2b/cs1_oracle_headroom.csv`, `improvement/improvement_2b/cs1_preliminary_mde.csv`, and `improvement/improvement_2b/cs1_analysis_report.md` (`N=809` queries, `10,000` paired bootstrap resamples, `seed=42`).

| Budget $K$ | Role in CS2 Proposal | RRF `nDCG@10` | RRF `Recall@10` | RRF `MRR@10` | Cost (Pairs/Q & Ratio) | Teacher Headroom (`Oracle-Teacher(K) - RRF(K)`) `[95% CI]` | `Oracle-Qrels(K)` `nDCG@10` *(Non-deployable Upper Bound)* | `Oracle-Qrels(K) - RRF(K)` `[95% CI]` & Ratio to MDE | Prelim. MDE (`Full-RRF` / `RRF-RRF10` / `OQ-RRF`) | Key CS1 / Methodological Limitations |
|---:|:---|---:|---:|---:|:---|:---|:---:|:---|:---|:---|
| **10** | Sensitivity budget (Baseline RRF-10) | `0.705268` | `0.819448` | `0.674023` | `10` pairs/Q (`0.10x`, `-90%` vs Full) | `+0.001060` `[-0.010281, +0.012620]` (`52` pos Q) | `0.953310` | `+0.248042` `[+0.223526, +0.272214]` (`7.1045x`) | `0.016070` (`0.0660x`) / `N/A` / `0.034914` | Only reorders top-10 RRF (same candidate set as RRF-10); `Oracle-Teacher` headroom (`+0.00106`) is `0.066x` MDE (underpowered vs preliminary MDE); captures `5.0878/10` teacher top-10. |
| **20** | **`[PROPOSAL]` Primary Pilot Budget** *(not universal optimum)* | `0.712397` *(highest RRF)* | `0.837474` | `0.678179` *(highest RRF)* | `20` pairs/Q (`0.20x`, `-80%` vs Full) | `-0.006069` `[-0.013104, +0.001110]` (`19` pos Q) | `0.948660` | `+0.236264` `[+0.212912, +0.260088]` (`7.0704x`) | `0.010174` (`-0.5965x`) / `0.013025` (`0.5474x`) / `0.033416` | `Oracle-Teacher(20)` (`Full=0.706328`) is **below** `RRF(20)` (`0.712397`), so teacher imitation cannot beat `RRF(20)`; `RRF(20) - RRF(10) = +0.007129` (`0.5474x` MDE); net `+16` promoted positives (`43` promoted, `27` lost). |
| **30** | Sensitivity budget | `0.711331` | `0.839534` *(highest RRF)* | `0.676724` | `30` pairs/Q (`0.30x`, `-70%` vs Full) | `-0.005003` `[-0.010363, +0.000666]` (`12` pos Q) | `0.942575` | `+0.231244` `[+0.208333, +0.254634]` (`7.0393x`) | `0.007731` (`-0.6471x`) / `0.014622` (`0.4147x`) / `0.032851` | `+50%` higher CE cost than $K=20$ with slightly lower RRF `nDCG@10` (`-0.001066` vs $K=20$); teacher imitation still strictly below `RRF(30)`; net `+18` promoted (`51` promoted, `33` lost). |
| **50** | Sensitivity budget | `0.709589` | `0.833457` | `0.676864` | `50` pairs/Q (`0.50x`, `-50%` vs Full) | `-0.003261` `[-0.005451, -0.001257]` (`1` pos Q) | `0.935168` | `+0.225579` `[+0.202574, +0.248696]` (`6.9698x`) | `0.002981` (`-1.0940x`) / `0.016106` (`0.2683x`) / `0.032365` | `2.5x` cost of $K=20$ with worse RRF `nDCG@10` (`-0.002808` vs $K=20$); `Full - RRF(50)` CI is strictly negative; `41` lost positives partially offset `56` promoted (`net +15`). |
| **100** | Full Rerank Reference | `0.706328` | `0.828719` | `0.674391` | `100` pairs/Q (`1.00x`, baseline max cost) | `0.0` (`N/A`) | `0.706328` | `0.0` (`N/A`) | `N/A` / `0.016070` (`0.0660x`) / `N/A` | Reranking all 100 introduces `3,921` non-relevant distractors into top-10 displacement dynamics (`net +10`: `53` promoted, `43` lost), lowering `nDCG@10` below `RRF(20)`. |

### 1.3 Preliminary MDE & Headroom Interpretation
- `[VE]` `Oracle-Teacher(K) == Full Rerank` (`0.706328` `nDCG@10`) for every $K \ge 10$ because any size-$K$ subset containing $T_{100}$ produces the Full Rerank top-10. *(Source: `improvement/improvement_2b/cs1_analysis_report.md`)*
- `[VE]` Preliminary MDE values in `cs1_preliminary_mde.csv` use $(z_{0.975} + z_{0.80}) \cdot \text{SD}_{\text{diff}} / \sqrt{809}$ and are explicitly marked **preliminary, NOT official, NOT a stop/go threshold**. *(Source: `improvement/improvement_2b/cs1_analysis_report.md`)*
- `[INF]` At $K=20$, `RRF(20)` achieves the highest fixed-prefix `nDCG@10` (`0.712397`) at 20% of Full Rerank cost, while `Oracle-Qrels(20) - RRF(20)` shows large theoretical distractor-removal headroom (`+0.236264`, `7.07x` MDE). However, `[UA]` how much of `Oracle-Qrels(20)` headroom is realistically reachable by an inference-time selector *without* qrels access is unknown (and `Oracle-Qrels` is non-deployable).
- `[PROPOSAL]` **Decision A Proposal for Research-Owner Sign-off**: Set **`K=20` as the proposed primary pilot budget** for CS2 candidate-level selection on SciFact (not an automatically approved universal optimum), retain **`K in {10, 30, 50}` as sensitivity budgets**, and keep **`K=100` as Full Rerank reference**. Under `K=20`, teacher imitation is insufficient, motivating relevance-supervised options in Decision B.

---

## 2. Cross-Cutting Protocol Decision Summary (Decisions A–E)

| Decision | Scope | Current Status | Proposed Default / Options for Review | Detail Document |
|:---|:---|:---|:---|:---|
| **Decision A** | Candidate Budget $K$ | `[PROPOSAL]` | Primary pilot `K=20`; sensitivity `K={10,30,50}`; ref `K=100`; eval cutoff fixed at `@10`. | This file (§1) |
| **Decision B** | Supervision Objective | `[BLOCK]` | Compare 6 options (Pointwise, Pairwise, Listwise, PU, Teacher Imitation, No-training fallback). Owner must select & justify `UNJUDGED` assumptions. | `cs2_4_supervision_decision_analysis.md` |
| **Decision C** | `80,025` `UNJUDGED` & `29/6` Zero-Pos Pools | `[BLOCK]` | Explicit options for `UNJUDGED` handling + zero-positive `TRAIN=29` / `VAL=6` queries across objectives. | `cs2_4_supervision_decision_analysis.md` |
| **Decision D** | Inference-Time Feature Contract | `[PROPOSAL]` | 5-group pre-rerank schema addressing missingness, collinearity (`agreement+disagreement=1`), constant `query/pool` features, and leakage blacklist. | `cs2_4_feature_contract_proposal.md` |
| **Decision E** | Evaluation & Leakage Protocol | `[PROPOSAL]` | `TRAIN=647` GroupKFold (`5` folds), `TRAIN`-only fitting, `VAL=162` held-out model check, `TEST=300` locked, matched-budget baselines & bootstrap CI. | `cs2_4_evaluation_protocol.md` |
| **Open Gate** | Sign-off Checklist | `[BLOCK]` | Concrete questions requiring explicit user + ChatGPT approval before CS2 training begins. | `cs2_4_open_decisions.md` |
