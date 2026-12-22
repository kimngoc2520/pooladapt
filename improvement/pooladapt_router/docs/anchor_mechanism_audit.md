# F5.0 — Anchor: actual mechanism, attribution and limits

Audit date: 2026-12-21. Working-tree source, including untracked research files, is authoritative. Branch `experiment/pool-aware-reranking-router`, HEAD `7deff1dcde824d64b8ced8a5c5c4ebca280246bd`. No implementation predating F5 was modified. The F5 protocol and exact selector hashes are in [f5_validation_protocol.md](f5_validation_protocol.md) and [manifest.json](../../../results/pooladapt_router/fiqa/f5/manifest.json). This audit does not establish authorship or paper-wide novelty from code differences.

## Finding

The current Anchor is **a materially different deterministic selector, with a documented PACE-inspired context**. It is not a reproduction of PACE or functionally equivalent to the project's lexical PACE-EF baseline. Its fixed, forced source-leading seeds and static additive scoring differ from both lexical marginal coverage and the semantic Coverage action. The label `PROJECT_SPECIFIC_MODIFICATION` means an identified local design choice, not a claim of invention across the literature.

The project-specific combination can be studied as a candidate method or strong deterministic baseline. Establishing a new algorithm would require a broader literature review and independent empirical evidence. Neither code inspection nor the exploratory TRAIN gains establishes that claim.

## Exact implementation and execution lineage

- [strategies.py:26](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/strategies.py:26>) `order`, lines26–67: actual R1 policy; Anchor branch44–56, Coverage57–67; action registration20–23; `select`70–73.
- [cache_adapter.py:39](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/cache_adapter.py:39>) `Candidate`,39–45: immutable retrieval-only schema; `validate_pool`61–72; `embeddings`120–149 verifies imported corpus vectors. No CE or qrel field exists in Candidate.
- [run_r1.py:22](<D:/NAM 4/pooladapt/improvement/pooladapt_router/scripts/run_r1.py:22>) `main`,22–184 is the actual R1 execution entry point; it prepares cached cosine before strategy execution. Source-symbol spans and hashes are consolidated into the F5 manifest.
- [frozen_core.py:58](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/frozen_core.py:58>) `order`,58–99 and `select`,103–106: exact AST-extracted R1 policy for FiQA. [package.py:26](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/package.py:26>) `generate_core` records the source spans and their hashes. F5 synthetic regression compares both policies on identical inputs.
- [engine.py:14](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/engine.py:14>) `pre_ce`,14–29: vector lookup, float64 re-normalization, cosine, orders, fixed budgets; `replay`,32–46: CE lookup only after selection; `run`,49–164: historical execution/checkpoint orchestration.
- Existing [R1 manifest](../../../results/pooladapt_router/r1/manifest.json) records `COMPLETED_R1`; existing [F2/F3 manifest](../../../results/pooladapt_router/fiqa/f2_f3/manifest.json) records `COMPLETE`, TRAIN-only import and original download hashes. These establish saved execution evidence, not new GPU execution in F5. Existing R2 and F4/F4DE trained routers were inspected as historical context; F5 does not retrain or reopen them.
- [PACE-EF:60](<D:/NAM 4/pooladapt/src/baselines/pace_ef.py:60>) `evidence_frontload`,60–94; marginal calculation48–57; min-max normalization26–32; [phase2_inputs.py:49](<D:/NAM 4/pooladapt/src/evaluation/phase2_inputs.py:49>) `pace_order`,49–64 supplies exact lexical factors.
- [SAGE adaptation:46](<D:/NAM 4/pooladapt/src/baselines/sage_slo.py:46>) `select_budget`,46–48 and `select_sage_slo`,51–55 choose a budget then an RRF prefix. Fixed-K SAGE duplicates Prefix; it is not an additional candidate-selection method.
- [original PoolAdapt:45](<D:/NAM 4/pooladapt/src/pooladapt/selector.py:45>) `PoolAdaptSelector`,45–59 and `select_rrf_prefix`,62–68 implement learned budget selection plus prefix selection. This is distinct from the later deterministic Anchor action.

## Anchor mathematics and all operational details

Input: a validated pool \(C=(d_1,\ldots,d_N)\), ordered by decreasing RRF score then document ID, with source ranks, scores and cached corpus vectors. Here \(N=100\), embedding dimension384. RRF uses \(s_i=\sum_{r\in\{BM25,Dense\}:r_i\ne\varnothing}(60+r_i)^{-1}\). Only retained pool candidates can become anchors.

Re-normalize cached unit vectors in float64: \(u_i=e_i/\max(\|e_i\|_2,10^{-12})\). Let

\[
h_{ij}=\operatorname{clip}(u_i^Tu_j,0,1),\qquad
\rho_i=\frac{s_i-\min_j s_j}{\max_j s_j-\min_j s_j+10^{-8}}.
\]

For each source choose its available minimum source rank, breaking ties by RRF rank then ID. If no source rank is available, use the first RRF candidate. Deduplicate the two choices and sort anchors by original RRF rank/ID. Thus \(1\leq |A|\leq2\), not always exactly two.

\[
a_i=|A|^{-1}\sum_{j\in A}h_{ij},\qquad f_i=0.5\rho_i+0.5a_i.
\]

The output ordering is **forced anchors first**, followed by all other candidates sorted by \((-f_i,\mathrm{RRF\ rank}_i,\mathrm{ID}_i)\). No tolerance is applied to Anchor score ties. `select(order,K)` returns the first K unique IDs; it rejects noninteger/negative/oversized budgets or duplicate orderings. It does not optimize K. At K10/20, retain the one or two anchors, then the highest-scored remaining9/8 or19/18 documents. Anchors' output order does not affect final CE ranking; forced membership does.

There is no separate sparse–dense agreement bonus, learned representation, query encoder call, diversity penalty, selected-set coverage update, reward target or training step inside Anchor. The similarity is attractive toward fixed seeds, not a redundancy penalty. Query dependence is indirect through retrieval ranks, pool membership and RRF scores. The dense corpus vectors are learned externally by MiniLM; the selector does not learn them. A change to the pool can change anchors, normalization and every candidate's score.

Neither CE values nor qrels enter `order`. Corpus vectors are precomputed from title+space+text; their resource contract, order and SHA must match. Query embeddings are required for producing a new dense retrieval pool, but are not inputs to Anchor once the pool exists. CE is run or looked up only on selected candidates, then sorting uses decreasing CE score, original RRF rank and ID. Unselected documents are not appended. Skip returns the original RRF ranking without CE.

Current implementation computes a complete \(N\times N\) matrix shared with Coverage: time \(O(N^2d+N|A|+N\log N)\), space \(O(Nd+N^2)\). Once the matrix exists, Anchor itself uses \(O(N|A|+N\log N)\). Computing only \(N\times|A|\) similarities could reduce cost, but is an unimplemented future optimization, not F5's frozen implementation. No N-scaling experiment establishes behavior beyond100 candidates.

```text
validate retrieval-only pool and finite similarity matrix
A = deduplicated best available BM25 and Dense candidates
sort A by original RRF rank, then ID
rho = minmax(RRF, epsilon=1e-8)
score[i] = 0.5*rho[i] + 0.5*mean(clip(cosine(i,a),0,1) for a in A)
order = A + sort(C\A, descending score, ascending RRF rank, ascending ID)
return first K IDs from order
```

Synthetic illustration only, N5/K3 (not an experimental configuration): candidates A,B,C,D,E have BM25 ranks2,3,4,1,missing and Dense ranks2,3,4,missing,1. RRF order is A,B,C,D,E. Use unit vectors at angles180°,45°,90°,0°,90°, respectively. D and E are forced anchors; their mean nonnegative similarities for A,B,C are0,0.7071,0.5. Normalized RRF is approximately1,0.9677,0.9365,0,0. Scores for A,B,C are approximately0.5000,0.8374,0.7183; selected IDs are D,E,B. Prefix3 selects A,B,C. Forced seeds can displace high-RRF candidates even when their own scores are low. This proves a functional difference on a synthetic input, not a quality advantage.

Short local source excerpts:

```python
# strategies.py:44-56
if policy=='anchor':
    anchors=[]
    for field in ('bm25_rank','dense_rank'):
        available=[i for i,c in enumerate(pool) if getattr(c,field) is not None]
        i=min(available,key=lambda i:(getattr(pool[i],field),pool[i].rrf_rank,ids[i])) if available else 0
        if i not in anchors:
            anchors.append(i)
    anchors.sort(key=lambda i:(pool[i].rrf_rank,ids[i]))
    score=.5*rho+.5*sim[:,anchors].mean(axis=1)
    rest=sorted((i for i in range(len(pool)) if i not in anchors),key=lambda i:(-score[i],pool[i].rrf_rank,ids[i]))
    return [ids[i] for i in anchors+rest]
```

## PACE reference: verified paper; code not located

Weibin Cai and Reza Zafarani, **Less can be More: Relieving RAG Bottlenecks via Evidence Frontloading and Pressure-Adaptive Budgeting**, arXiv:2608.25115v1,25 August2026. Verified preprint; the HTML's2018 Woodstock/XXXXXXX fields are template placeholders, not verified publication metadata. No author implementation was located through paper links/public searches; reference-code paths, functions, commits and behavioral parity are **UNVERIFIED**. [Primary paper, §3.1–3.2](https://arxiv.org/html/2608.25115v1).

Paper equations1–9:

\[
F_{PACE}(S)=\sum_vq(v)\max_{i\in S}[\sqrt{\tilde\rho_i}d_i(v)],\quad
\Delta_i=\sum_vq(v)\max(\sqrt{\tilde\rho_i}d_i(v)-m_S(v),0),\quad i^*=\arg\max\Delta_i.
\]
\[
z_i=(\rho_i-\operatorname{median}\rho)/(\operatorname{MAD}\rho+10^{-12}),\quad
w_i=\operatorname{softmax}(z)_i,\quad
a_j=\frac{\sum_{i\ne j}w_i\operatorname{sim}(d_i,d_j)}{\sum_{i\ne j}w_i},\quad
\tilde\rho_j=1-(1-\operatorname{norm}\rho_j)(1-\operatorname{norm}a_j).
\]

Soft anchors cover all candidates, exclude self and refine relevance before marginal coverage. Experiments use nonnegative SPLADE-v3 representations. Pressure budgeting uses reranker/LLM queue state (§3.2); none of the three local fixed-budget selectors implements it. The coverage approximation guarantee is not a guarantee about Anchor's quality. [Equations and assumptions](https://arxiv.org/html/2608.25115v1#S3.SS1).

## Project objectives and mathematical relationships

Project lexical PACE-EF:

\[
F_{lex}(S)=\sum_{t\in tokens(q)}IDF(t)\max_{i\in S}\rho_i b_i(t),\qquad
b_i(t)=\frac{tf_i(t)(k_1+1)}{tf_i(t)+k_1(1-b+b|d_i|/avgdl)}.
\]

`pace_order` uses unique query tokens, rank_bm25 defaults k1=1.5/b=.75, title+space+text, IDF's negative-value floor, min-max RRF epsilon1e-8, and full greedy ordering. This substitutes BM25 dimensions and rho for the reference's representations and sqrt-refined relevance, and omits soft anchors and pressure adaptation. **ADAPTED_FROM_PACE**, not a direct reproduction. The abstract maximum-over-dimensions form matches only after redefining dimensions and coefficients; this is not functional equivalence on the original inputs.

Project Coverage:

\[
F_{cov}(S)=\sum_{j\in C}\frac{s_j}{\sum_\ell s_\ell}\max_{i\in S}(\rho_i h_{ij}),\quad
\Delta_i=\sum_j\frac{s_j}{\sum_\ell s_\ell}\max(\rho_i h_{ij}-m_j,0).
\]

Greedy selection updates maxima after each choice, with gain tolerance1e-12 and original RRF/ID ties. It orders the first min(50,N) greedily and appends the rest in RRF order, sufficient for K≤50. **MATHEMATICALLY_EQUIVALENT** to weighted facility-location on this fixed nonnegative similarity matrix; **ADAPTED_FROM_PACE** in local documented framing of marginal coverage, not equivalent to the original PACE pipeline. Current cost \(O(N^2d+KN^2)\), space \(O(Nd+N^2)\). PACE-EF's naïve full ordering costs \(O(N^2|tokens(q)|)\) after lexical preparation; this implementation does not truncate it at K.

Anchor optimizes static scores after forced seeds; neither term depends on the growing selected set. Coverage and lexical PACE-EF have diminishing-return updates. None is a mere rename of either other. See the20-row [mechanism_comparison.csv](../../../results/pooladapt_router/fiqa/f5/mechanism_comparison.csv) for the four-way comparison, classifications and evidence.

## SAGE and prior-work boundary

Muhammad Faizan Raza, Shuo (Luna) Yang and Satish Mahadevan Srinivasan, **SAGE: SLO-Aware Adaptive Retrieval for Production RAG Systems**, arXiv:2608.08237v1,8 August2026; accepted IEEE CoDIT2026,169–175, DOI10.1109/CoDIT70676.2026.11631166. It learns budget choice from retrieval features and an SLO/quality oracle. Its paper specifies RandomForest in §IV-B but Adam/hidden-size tuning in §V-E; absent verified author code, these inconsistent implementation details remain unresolved. It is not the source of the exact forced-anchor scoring formula. [Primary paper](https://arxiv.org/html/2608.08237v1), [bibliographic record](https://arxiv.org/abs/2608.08237).

Pseudo-relevance feedback predates this project: Wang, Macdonald, Tonellotto and Ounis, ICTIR2021, use initial retrieved documents to obtain feedback embeddings and expand queries. Anchor likewise uses initially retrieved documents as relevance proxies but keeps the query and pool fixed. That overlap prevents a broad claim to inventing document-based feedback. [Primary source](https://arxiv.org/abs/2106.11251).

Submodular document selection also predates PoolAdapt; Lin and Bilmes, ACL2011, study that framework for summarization. We do not claim the generic maximum-coverage/facility-location machinery as new. [Primary proceedings record](https://aclanthology.org/P11-1052/). The review is targeted, not an exhaustive priority search; exact-combination novelty remains **UNVERIFIED**.

## Attribution and research-title claims

- **Retrieval-Router:** historical multi-arm policy/budget supervision and soft reward-distribution inspiration, established by the prior [source audit](retrieval_router_source_audit.md) at commit6fca6dd498161d0a49820b1b0b45060b1e976306. It does not establish the provenance of Anchor's two-source candidate-scoring formula. F5 executes no learned routing.
- **PACE:** evidence-frontloading motivation and coverage framing. The local lexical adaptation and semantic Coverage are identified modifications. Soft-anchor name alone does not make hard forced anchors a reproduction.
- **SAGE:** feature-conditioned budget/oracle framing for the older adaptation; no fixed-anchor mechanism attributable from inspected sources.
- **Original PoolAdapt:** system separation, pool features, budget policy, evaluation and retrieval/reranker plumbing. The earlier `select_rrf_prefix` does not implement the later Anchor action.
- **PoolAdapt Router local design choices:** source-best retained anchors, deduplication, forced membership, equal anchor averaging, half-RRF/half-cosine ordering, semantic candidate facets and policy×K action registration. These are demonstrable source-level engineering choices; authorial origin outside inspected records is not proven. F5 contributes a frozen audit, leakage controls, reproducible cache replay and controlled ablation, rather than another learned router.
- **Proposed only:** efficient anchor-only similarities, adaptive K paired with Anchor, robust seed design, scaling to pools>N100, production agentic use and actual end-to-end savings. None is implemented or validated by F5.

Candidate-pool-aware and selective reranking are supported by code; fixed K enforces a logical CE budget. N100 is the evaluated pool size, not evidence of arbitrary large-pool scalability. Adaptive budget control belongs to separate historical learned modules. [HybridRAGWorkflow:13](<D:/NAM 4/pooladapt/src/agent/workflow.py:13>) provides dependency-injected orchestration, but deterministic Anchor alone provides no planning, agent autonomy, query rewriting or new agentic result. F5 does not wire it into Studio/production.

Recommended seminar claim: “PoolAdapt khảo sát và hiện thực hóa lựa chọn tập con dựa trên cấu trúc candidate pool trong Hybrid RAG; đánh giá Anchor xác định theo nguồn truy hồi cùng các baseline và ablation dưới cùng ngân sách CE. Các thành phần chuẩn và ý tưởng kế thừa được ghi nguồn; hiệu quả khái quát và tính mới thuật toán chưa được xác lập.”

Chapter4 should separate the inherited pipeline and coverage motivation from the exact local selector, fixed budget, frozen protocol and engineering provenance. Chapter5 should separate exploratory TRAIN findings, previously exposed SciFact VALIDATION, new FiQA DEV pending, uncertainty, failures and deployment limitations. Do not rename a baseline to imply a new algorithm or turn nonsignificance into quality preservation.
