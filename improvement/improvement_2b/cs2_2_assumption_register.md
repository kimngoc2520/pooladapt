# PoolAdapt CS2.2 — Assumption, Risk & Unresolved-Question Register

**Status:** Specification Register (CS2.2) — Separates Verified Evidence from Unverified Assumptions  
**Scope:** SciFact, FiQA, HotpotQA, and Improvement 2B CS2+ design.

---

## 1. Verified Evidence Baseline (Do Not Conflate with Assumptions)

| ID | Verified Fact | Source Artifact |
|:---|:---|:---|
| **E1** | SciFact dev splits have `809` unique queries (`TRAIN=647`, `VALIDATION=162`, `overlap=0`, `test_overlap=0`) and `80,900` unique `(query_id, doc_id)` pairs ($N=100$). | [split_metadata.json](file:///d:/Seminar%20KHDL/pooladapt/data/scifact/splits/split_metadata.json), [cs1_cross_encoder_cache_validation.json](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_cross_encoder_cache_validation.json) |
| **E2** | SciFact CE cache achieves `809/809` exact top-10 set+order parity with `full_rerank` and `fixed_prefix_{10,20,30,50,100}`, and canonical per-query nDCG@10 parity within `1e-9`. | [cs1_analysis_parity_checks.json](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_analysis_parity_checks.json) |
| **E3** | SciFact dev qrels are positive-only (`919` total pairs, `score=1`); `875` are in-pool (`694` TRAIN, `181` VAL); `80,025` pool pairs have no qrels record; `35` queries (`29` TRAIN, `6` VAL) have 0 in-pool positives. | CS1/CS2.1 Audit, [cs1_promotion_summary.csv](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_promotion_summary.csv) |
| **E4** | SciFact `Oracle-Teacher(K) - RRF prefix-K` is `+0.001060` at $K=10$ ($0.066\times$ MDE `0.016070`) and negative (`-0.006069`, `-0.005003`, `-0.003261`) for $K \in \{20, 30, 50\}$. | [cs1_oracle_headroom.csv](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_oracle_headroom.csv), [cs1_preliminary_mde.csv](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_preliminary_mde.csv) |
| **E5** | SciFact `candidate_features.csv` has structural missingness (`bm25_*` 35.85%, `dense_*` 35.63%, `rank_displacement` 71.48%, `local_rrf_margin` 1.00% at rank 100); `query_features.csv` `entity_count` is 100% blank; `pool_features.csv` `sparse_dense_agreement + disagreement == 1.0`. | CS2.1 Read-only Audit |
| **E6** | Non-TEST qrels for FiQA (`train.tsv`: 5,500 Q / 14,166 rows; `dev.tsv`: 500 Q / 1,238 rows) and HotpotQA (`train.tsv`: 85,000 Q / 170,000 rows; `dev.tsv`: 5,447 Q / 10,894 rows) contain only `score='1'` entries. | Read-only inspection of `data/{fiqa,hotpotqa}/qrels/{train,dev}.tsv` |
| **E7** | Established 2A schema amendment (`CT2_Experiment_Protocol.md`) uses 12 query/pool features (dropping `entity_count` and `sparse_dense_agreement`) and keeps historical 13-feature checkpoint separate. | [CT2_Experiment_Protocol.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2/audit/CT2_Experiment_Protocol.md) |

---

## 2. Unverified Assumptions & Risk Register

| ID | Assumption Statement | Status | Risk if Violated | Required Mitigation / Verification |
|:---|:---|:---|:---|:---|
| **A1** | On positive-only BEIR datasets (SciFact, FiQA, HotpotQA), `UNJUDGED` candidates in $S_{100} \setminus \text{qrels}$ are predominantly `NON_RELEVANT`, or any false negatives are sparse enough not to invert relative candidate ordering. | **UNVERIFIED** | Treating `UNJUDGED` as negative penalizes true relevant docs missing from sparse qrels (especially dense-only candidates); biases probability calibration. | Never relabel `UNJUDGED` as `NON_RELEVANT` in canonical store; evaluate sensitivity and explicitly approve `UNJUDGED` handling per objective in CS2.3. |
| **A2** | Labeling propensity for PU learning (if PU is ever considered) satisfies SCAR or an identifiable rank-based propensity model. | **UNVERIFIED** (likely violated due to retrieval rank bias) | Standard nnPU under violated SCAR or misspecified $\pi_P$ produces worse ranking than calibrated supervised ranking. | Do **not** assume PU is approved; require propensity diagnostics and prior sensitivity checks before any PU experiment. |
| **A3** | Pre-reranking candidate features (`bm25_*`, `dense_*`, `rrf_*`) + pool context generalize zero-shot from SciFact to FiQA and HotpotQA via within-pool normalization. | **UNVERIFIED** | Domain shifts in BM25 IDF scale, dense cosine calibration, and multi-hop evidence density (HotpotQA always has 2 hops) may degrade zero-shot ranking. | Enforce strict Experiment 2 zero-shot isolation; include within-pool normalized features; compare against target `RRF Prefix-K`. |
| **A4** | FiQA and HotpotQA $N=100$ candidate pools preserve sufficient positive recall and non-negative headroom over `RRF Prefix-K` to justify selective reranking. | **UNVERIFIED** (pools & CE cache not yet built for FiQA/HotpotQA) | If $N=100$ pools miss most positives or Full Rerank underperforms RRF Prefix-K (as on SciFact $K \ge 20$), cross-dataset transfer targets collapse. | Run CS1-style pool recall & headroom audit on FiQA/HotpotQA dev splits prior to CS2 training on those datasets. |
| **A5** | HotpotQA multi-hop queries (2 supporting passages per query in `train`/`dev`) satisfy standard additive `nDCG@10` utility assumptions. | **UNVERIFIED** | Finding 1 of 2 passages scores positive on `nDCG@10` / `Recall@10` even when 2-hop reasoning requires both passages. | Document multi-hop semantics explicitly in HotpotQA adapter; do not conflate passage-level `nDCG@10` with multi-hop answer sufficiency. |
| **A6** | Omitting the 29/647 SciFact TRAIN queries with zero in-pool positives from pairwise/listwise loss does not bias the learned scorer's budget/threshold behavior on zero-positive queries at inference time. | **UNVERIFIED** | Scorer predictions on un-rerankable queries could shift Top-K selection or calibration if thresholded globally. | Include all 647 TRAIN queries (and all 162 VAL queries) in end-to-end `nDCG@10` evaluation; keep selector output rank-relative within pool. |
| **A7** | Saved `cs1_cross_encoder_cache_scores.csv` (CPU `batch_size=32`) has identical top-10 ranking behavior to `full_rerank` despite missing device/batch-size metadata on the original saved Full Rerank artifact and unpinned HF model revision in baseline code. | **PARTIALLY VERIFIED** (`809/809` parity & `2.62e-6` batch delta verified on SciFact dev; original device unrecorded) | Hardware/revision drift on future runs (FiQA/HotpotQA) could flip near-tie boundary pairs (`<1e-3`). | Pin `model_revision` and log device/batch/dtype in all future CE cache metadata. |

---

## 3. Unresolved Questions Requiring Research-Owner / Group Approval

Before transitioning from **CS2.2 (Specification)** to **CS2.3 (Protocol Freeze / Implementation)**, the group must resolve and approve:

1. **Primary Endpoint Budget ($K$)**: Confirm whether the CS2/CS3 primary endpoint remains $K=10$ or moves to $K=20$ (per the PROPOSED rule in [cs1_analysis_report.md](file:///d:/Seminar%20KHDL/pooladapt/improvement/improvement_2b/cs1_analysis_report.md), given `Oracle-Teacher(10) - RRF(10) = +0.001060 < MDE 0.016070`).
2. **Approved Training Objective for SciFact CS2**: Choose among feasible Label A (`qrels`) objectives (e.g., Pairwise vs. Listwise vs. Pointwise vs. PU) with explicit justification for how the `80,025` `UNJUDGED` pairs and `29` zero-positive TRAIN queries are handled.
3. **Feature Set Freeze**: Approve the exact candidate + within-pool normalized + query/pool interaction feature list (dropping `entity_count` and collinear `sparse_dense_agreement` where applicable) while preserving 2A's 12-feature checkpoint untouched.
4. **Cross-Dataset Scope & Sequencing**: Confirm whether FiQA and HotpotQA pool construction + CS1-style headroom audits precede CS2 cross-dataset transfer runs, and confirm exact `TRAIN`/`VALIDATION` split construction rules on FiQA and HotpotQA `train.tsv`/`dev.tsv`.
5. **Evaluation & Calibration Freeze**: Confirm paired bootstrap parameters (`10,000` resamples, `seed=42`), primary/secondary metrics (`nDCG@10`, `Recall@10`, `MRR@10`), and cost-matched null / fixed-prefix baseline rules.
