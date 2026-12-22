# PoolAdapt Router versus RetrievalRouter: source-code audit

Audit date: 2026-12-21 (Asia/Saigon). Scope: read-only implementation audit with four explicitly requested documentation outputs. No training, model inference, model loading, dependency installation, configuration change, DEV/TEST data access, commit or push occurred. Python was used only for stdlib source parsing, hashing and audit document generation. Existing TRAIN execution receipts/aggregate CSVs/model metadata were read; no qrels, query datasets, model binaries or prediction matrices were opened by this audit.

Local branch: `experiment/pool-aware-reranking-router`. Local HEAD: `7deff1dcde824d64b8ced8a5c5c4ebca280246bd`. **The R1/R2/FiQA research tree is currently untracked.** Its actual working-tree bytes, not HEAD contents, were audited; `source_evidence.json` records per-file SHA256, symbols and tracking state. Existing unrelated changes are preserved.

Reference: [emrekuruu/retrieval-router at immutable commit 6fca6dd498161d0a49820b1b0b45060b1e976306](https://github.com/emrekuruu/retrieval-router/tree/6fca6dd498161d0a49820b1b0b45060b1e976306). All seven requested source files were accessible, plus trainer, baseline objective, HF model wrapper, collection/curation code and MIT license. All14 retrieved text snapshots have their Git blob SHA verified; contents/hashes are retained in `source_evidence.json`. No upstream dataset/checkpoint was downloaded or executed. The UTF-8 connector normalized one comment character in config; a second base64 retrieval established exact original bytes and identical line positions/formulas.

## Verdict and attribution boundary

**Best description: option 2 — an adaptation of Retrieval-Router's routing and learning mechanisms.** More precisely: an independently specified lightweight feature-based Router architecture that adapts multi-arm offline supervision and soft reward-distribution learning to post-retrieval policy×budget selection. Option3 describes its architecture only; it understates the identifiable objective-level adaptation if used as the sole description. Option1 (faithful reproduction) is unsupported: different actions, input representation, neural backbone, reward/cost semantics, masking, optimization and evaluation protocol.

This is source/mechanism comparison, not proof of historical copying, authorial intent, paper-wide novelty or a replication of original results. Generic softmax, CE, argmax, Ridge, MLP, facility location and cross-validation are established tools. DIRECTLY_IMPLEMENTED denotes an exact local mechanism/constant, not a claim of copied code. Mathematical equivalence is conditional, never whole-system equivalence. INDEPENDENT_POOLADAPT_EXTENSION means absent from this pinned reference, not novel across the literature.

Historical local documentation is retained unchanged. `docs/retrieval_router_adaptation.md:5` explicitly said the upstream objective source was unavailable at R1; `docs/r2_model_design.md:9` already disclaimed architectural reproduction. This audit resolves the upstream-code uncertainty at the pinned commit; it does not retroactively turn the original protocol into a reproduction.

## Critical mathematical differences

Let Q(q,a) be observed quality, t(q,a) observed arm latency, K(a) logical reranked pairs. The inspected main upstream trainer uses:

`c_RR(q,a)=t(q,a)/(sum_b t(q,b)+1e-9)`

`r_RR(q,a)=(1-lambda_RR)*Q(q,a)+lambda_RR*(1-c_RR(q,a))`

`p_RR(q,a)=softmax_a(r_RR(q,a)/0.1)`

`m(q)=1[max_a r_RR(q,a)>0]`

`L_RR=sum_q m(q)*CE(p_RR(q),softmax(z(q)))/max(sum_q m(q),1)`

PoolAdapt uses:

`c_PA(a)=K(a)/100; r_PA(q,a)=Q(q,a)-lambda_PA*c_PA(a)`

`A_B={a:K(a)<=B} intersect policy-family`

`p_PA(q,a)=softmax over A_B of r_PA(q,a)/0.1; p=0 outside A_B`

`L_PA=mean over ALL eligible queries of CE(p_PA(q),masked_softmax(z(q)))`

The original normalizes **latency across arms**, not the completed reward vector. The main `calculate_rewards` explicitly retains raw rewards. Softmax then makes a probability target. PA likewise keeps signed raw rewards. These are three distinct operations; none is interchangeable with min-max RRF normalization in candidate selection.

For `lambda_RR<1`, dropping the action-independent constant gives an argmax-equivalent slope `lambda_RR/(1-lambda_RR)` against normalized latency. It does **not** recover PA's K/100 cost. Positive reward scaling leaves argmax invariant but changes softmax targets at fixed T; to preserve targets when dividing r by `(1-lambda_RR)`, divide T by the same factor. No such cost/temperature transformation was executed locally.

The upstream loss comment says “all-zero vectors,” but executable mask is **max(reward)>0**: every all-nonpositive vector is excluded, while equal-positive vectors remain. PA retains all eligible queries, including zeros/negatives. This difference is explicit in local R1 protocol (`discard_nonpositive=false`), not evidence of a missing feasibility check. PA's action mask is a separate extension.

Softmax is invariant to adding a query-constant offset to all rewards. Therefore the upstream comment about preserving absolute stakes does not itself make this unweighted soft CE loss reward-magnitude-weighted; reward gaps,temperature and the sample mask determine the relevant effects.

The separate published-HF wrapper `train/hf_model/modeling_retrievalrouter.py:42-46` has a different optional label-loss: labels/sum, then loss weighted by max label. The inspected actual trainer uses `ObjectiveTrainer.compute_loss` → `RetrievalRouterObjective.loss` → `retrievalrouter_loss`, **not that wrapper loss**. Inference calls wrapper without labels. Claims about original training must follow this active call chain, not a similarly named export helper.

## Campaign execution evidence

- R1: offline action registry/selectors/replay/reward/soft targets/Oracles executed;647 TRAIN queries,6470 action outcomes. No learned Router fit. `r1/baseline_parity.json`:2588 exact comparisons,zero quality discrepancy; historical CE provenance OBSERVED_ONLY.
- R2:95 trained research folds,19 complete OOF configurations;6 LightGBM blocker rows. Source exists for LightGBM but R2 execution is IMPLEMENTED_BUT_NOT_EXECUTED. MLP/Ridge fit and reload evidenced by CSV and artifact receipts.
- FiQA F1: packaging/frozen-source preparation; validation PASS with0 neural calls at that stage. Pure AST source slices link R1/Phase2 formulas to `fiqa/frozen_core.py`.
- FiQA F2/F3: imported saved execution records + independent verification:5500 TRAIN queries,55000 action outcomes,60500 metric rankings reconstructed,max error2.22e-16. Semantic query encoding here belongs to dense retrieval; no learned Router trained in this phase. GPU run is supported by preserved execution records,not independently observed during audit.
- FiQA F4:1151 SUCCESS trials,9932 estimator fits including inner/per-output fits. All11 listed model variants have actual main/a10/fold0 metadata inspected. Existing artifact audit records2475000 routing decisions,450 configurations and0 budget violations. All full-size models remain research-only; no F5.

Saved receipts are evidence of prior execution, not a new execution test. This audit checks their current hashes and binds inspected source to frozen source hashes; it does not rerun their large metric/serialization checks. Detailed artifact hashes,source bindings and model metadata are in JSON.

## Mechanism map (20 required items)

Each item records exact pinned upstream lines, actual local working-tree lines, mathematical behavior, short executable excerpts, execution phase and operational limitations. Multiple classifications are used only for explicit submechanisms in `specific_investigations`; the CSV has one primary classification per required mechanism.
### 01. Multi-arm strategy registration

**CONCEPTUALLY_ADAPTED**

Original: A_RR={MM-Rerank,MM-Dense,Text-Rerank,Text-Dense,BM25}; two late-interaction pipelines reference-only.

PoolAdapt: A_PA={Skip} union {Prefix,Anchor,Coverage} x {10,20,50}; Full100 reference-only.

Original source:

- [arms.py:15](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/arms.py#L15-L30) — `ARM_NAMES / NON_ARM_PIPELINES`, lines 15–30.

```python
ARM_NAMES = [
```

Actual local source:

- [improvement/pooladapt_router/src/strategies.py:12](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/strategies.py:12>) — `Action / ACTIONS / FULL`, lines 12–23.

```python
ACTIONS = (Action('A0','skip',0),) + tuple(
```

- [improvement/pooladapt_router/fiqa/frozen_core.py:47](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/frozen_core.py:47>) — `ACTIONS / FULL`, lines 47–54.

```python
# improvement/pooladapt_router/src/strategies.py
ACTIONS = (Action('A0','skip',0),) + tuple(
    Action(f'A{1+3*p+i}',policy,k)
```

Differences: Stable index registry reused as a design pattern; actual arms and decision stage differ. No registration of original retrieval pipelines.

Documented rationale: r1_protocol.yaml fixes the10-action contract after a common N=100 hybrid pool.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F1:package.py generate_core/build freezes pure source spans and source hashes; packaging_validation.json PASS with0 neural calls; preparation alone is not execution. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Offline supervision,training,evaluation; not production registration.

Limitations: DIRECTLY_IMPLEMENTED would mean the generic registry construct,not literal five-arm reproduction. This classification does not assert copied code.

### 02. Offline strategy evaluation

**CONCEPTUALLY_ADAPTED**

Original: Per-query pipeline metric/latency columns assembled from saved collection outputs; configured training input is updated_dataset.xlsx.

PoolAdapt: Q_qa=nDCG@10(sort_CE(S_a(q))); Skip returns RRF; evaluate Recall@10/MRR@10 too; reuse cached100 pointwise CE scores/query.

Original source:

- [dataset_curation/main.py:12](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/dataset_curation/main.py#L12-L49) — `load_queries / load_latencies / process_task_pipeline`, lines 12–49.

```python
def load_queries(task, pipeline, query_column):
    with open(f"qrels/{task}/{pipeline}/per_query/{query_column}.json_metrics_per_query_top5.json", "r") as f:
        data = json.load(f)
```

- [train/prepare_data.py:72](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/prepare_data.py#L72-L104) — `calculate_rewards`, lines 72–104.

```python
df["optimal_arm"] = df[REWARD_COLS].idxmax(axis=1).map(arm_index)
```

Actual local source:

- [improvement/pooladapt_router/src/replay.py:10](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/replay.py:10>) — `reconstruct / evaluate`, lines 10–24.

```python
def reconstruct(pool: list[Candidate], selected: list[str], ce: dict[str,float]) -> list[str]:
    """Rerank only selected IDs; Skip returns original RRF; no suffix appended."""
    if not selected:
```

- [improvement/pooladapt_router/scripts/run_r1.py:124](<D:/NAM 4/pooladapt/improvement/pooladapt_router/scripts/run_r1.py:124>) — `main replay loop`, lines 124–140.

```python
    io.write_csv(out/'selected_candidate_ids.csv',stored)
    print('Selection complete; now opening historical CE and TRAIN qrels',flush=True)
    ce=cache_adapter.load_ce(train,pools); qrels=cache_adapter.load_qrels(train)
```

- [improvement/pooladapt_router/fiqa/engine.py:32](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/engine.py:32>) — `replay`, lines 32–46.

```python
def replay(pool: list[dict],selection: dict,scores: list[float],qrels: dict[str,float]) -> dict:
    """Look up cached CE only after all selectors have produced unique IDs."""
    from . import frozen_core as frozen
```

- [improvement/pooladapt_router/fiqa/f2_f3.py:109](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f2_f3.py:109>) — `verify_saved`, lines 109–180.

```python
def verify_saved() -> dict:
    """Stream all queries, independently reconstruct rankings and all three metrics."""
    config=read(F1/'final_upload_v1/execution_config.json'); ids=read(IMPORTED/'analysis/query_order.json')
```

Differences: RR curation script shown builds four pipeline columns and train/dataset.xlsx,not the configured final five-arm updated_dataset.xlsx. Exact final curation lineage is UNVERIFIED. PA evaluates selected subsets of a fixed pool,not alternative retrieval stacks.

Documented rationale: R1 design preserves cached scores; all selections formed before labels/scores are opened; F1 frozen source reused in FiQA.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F1:package.py generate_core/build freezes pure source spans and source hashes; packaging_validation.json PASS with0 neural calls; preparation alone is not execution. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit.

Use: Supervision/evaluation only; no upstream datasets or models executed here.

Limitations: Cached pointwise CE replay is not fresh inference or real full-pipeline timing; SciFact CE identity remains OBSERVED_ONLY.

### 03. Quality-cost reward calculation

**CONCEPTUALLY_ADAPTED**

Original: r_RR=(1-lambda_RR)*Q + lambda_RR*(1-t_qa/(sum_b t_qb+1e-9)).

PoolAdapt: r_PA=Q-lambda_PA*K_a/100; F4A uses lambda=0 because costs equal.

Original source:

- [train/prepare_data.py:72](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/prepare_data.py#L72-L104) — `calculate_rewards`, lines 72–104.

```python
rewards = (1 - LAMBDA) * ndcg_values + LAMBDA * (1 - normalized_latency)
```

Actual local source:

- [improvement/pooladapt_router/src/rewards.py:7](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/rewards.py:7>) — `reward`, lines 7–12.

```python
return quality-penalty*costs
```

- [improvement/pooladapt_router/fiqa/frozen_core.py:249](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/frozen_core.py:249>) — `reward`, lines 249–254.

```python
def reward(quality: np.ndarray, costs: np.ndarray, penalty: float) -> np.ndarray:
    """Return Q-lambda*C; signed nonpositive rewards remain valid."""
    require(quality.ndim==2 and costs.shape==(quality.shape[1],) and np.isfinite(quality).all()
```

- [improvement/pooladapt_router/fiqa/f4_train.py:74](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_train.py:74>) — `fit_trial reward targets`, lines 74–78.

```python
            if 'mlp' in kind:
                assignment=grouped_assignment([d['groups'][i] for i in tr],3,seed)
                reward=q[tr][:,acts]-case['penalty']*COSTS[acts]/100
```

Differences: Different quality weights,units,cost variability and penalty interpretation. Original measured-latency reward is NOT_IMPLEMENTED in PA Router.

Documented rationale: R1 user/protocol explicitly requests Q-lambda*K/100,retaining signed rewards; frozen F4 reuses it.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Targets for MLP; evaluation of all families; regression decision subtracts penalty once.

Limitations: For lambda_RR<1,argmax is equivalent to Q-[lambda_RR/(1-lambda_RR)]*t/sum(t) after dropping a row-constant. This is NOT equivalence to K/100. Same soft targets additionally require temperature rescaling.

### 04. Cost normalization

**CONCEPTUALLY_ADAPTED**

Original: c_qa=t_qa/(sum_b t_qb+1e-9); per-query relative cost across routed arms.

PoolAdapt: c_a=K_a/100, fixed for every query; raw K remains separate for masks/reporting.

Original source:

- [train/prepare_data.py:82](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/prepare_data.py#L82-L87) — `calculate_rewards latency normalization`, lines 82–87.

```python
    # Per-row normalize latency (This keeps latency relative to the query)
    latency_sum = latency_values.sum(axis=1, keepdims=True)
    normalized_latency = latency_values / (latency_sum + 1e-9)
```

Actual local source:

- [improvement/pooladapt_router/src/feasibility.py:12](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/feasibility.py:12>) — `analyze cost vector`, lines 12–17.

```python
def analyze(train: list[str], quality: np.ndarray, config: dict[str,Any], selections: dict[str,dict[str,list[str]]]) -> dict[str,Any]:
    """Write raw matrices, masked rewards, Oracles, bootstrap and decision."""
    n=len(train); costs=np.array([a.k/100 for a in ACTIONS]); arange=np.arange(n)
```

- [improvement/pooladapt_router/src/features.py:16](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/features.py:16>) — `COSTS / load_targets`, lines 16–17.

```python
SCHEMAS={'QUERY':Q,'POOL':P1+P2+P3,'FULL':Q+P1+P2+P3,'FULL_NO_DIVERSITY':Q+P1+P2}
COSTS=np.array([0,10,20,50,10,20,50,10,20,50],dtype=float)
```

- [improvement/pooladapt_router/fiqa/evaluation.py:13](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/evaluation.py:13>) — `analyze`, lines 13–15.

```python
    actions=(*f.ACTIONS,f.FULL); n=len(ids); costs=np.array([a.k/100 for a in f.ACTIONS])
    quality=np.empty((n,10)); features=np.empty((n,16)); full=np.empty(n)
    overlap=np.zeros((10,10)); identical_selections=np.zeros((10,10)); pair_counts=dict(attempted=0,successful=0,failed=0)
```

Differences: PA does not divide by sum of arm costs or use per-query measured latency. Neither current main training objective normalizes the completed reward vector across arms.

Documented rationale: Full100 is the logical CE cost reference. PACE RRF min-max normalization is a separate operation,not reward normalization.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Training targets,decisions,evaluation.

Limitations: Not a calibrated latency or financial-cost model; Full100 being reference-only does not change denominator100.

### 05. Lambda configuration

**CONCEPTUALLY_ADAPTED**

Original: lambda_RR from environment,default0.1; fixed per prepared target/trained objective.

PoolAdapt: lambda_PA in {0,.01,.025,.05,.10}; primary joint cap50,lambda=.05; fixed-budget0.

Original source:

- [train/config.py:11](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/config.py#L11-L17) — `LAMBDA / LAMBDA_TAG`, lines 11–17.

```python
LAMBDA = float(os.getenv("LAMBDA", "0.1"))
```

Actual local source:

- [improvement/pooladapt_router/configs/r1_protocol.yaml:17](<D:/NAM 4/pooladapt/improvement/pooladapt_router/configs/r1_protocol.yaml:17>) — `lambda_grid / reward`, lines 17–24.

```python
  "lambda_grid": [0,0.01,0.025,0.05,0.10],
  "quality": "project linear-gain nDCG@10; known TRAIN qrels only; unjudged treated0, not asserted nonrelevant",
  "other_metrics": ["Recall@10","MRR@10","logical CE pairs","K/100","1-K/100"],
```

- [improvement/pooladapt_router/fiqa/package.py:61](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/package.py:61>) — `build config`, lines 61–69.

```python
        internal_batch_queries=50,query_batch_size=32,ce_batch_size=8,checkpoint_every_batches=5,session_seconds=39600,export_reserve_seconds=900,
        disk_reserve_bytes=3*1024**3,estimated_bm25_bytes=793977859,max_new_query_embeddings=5500,max_new_ce_pairs=550000,document_encoder_calls=0,
        lambda_grid=[0,.01,.025,.05,.10],budget_caps=[10,20,50],soft_target_temperature=.1,bootstrap=dict(seed=5401,resamples=10000,chunk=250),
```

- [improvement/pooladapt_router/fiqa/f4_common.py:42](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_common.py:42>) — `CASES / protocol`, lines 42–48.

```python
CASES={
 'a10':dict(phase='f4a',family='selection',cap=10,penalty=0.,actions=[1,4,7],anchor=4),
 'a20':dict(phase='f4a',family='selection',cap=20,penalty=0.,actions=[2,5,8],anchor=5),
```

Differences: RR lambda is convex weight; PA lambda is cost slope. Ridge/LGB quality model supports decision-time grid; PA MLP only its matching trained operating point.

Documented rationale: Frozen R1/R2/F4 protocols preserve primary operating condition and prohibit retrospective lambda selection.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F1:package.py generate_core/build freezes pure source spans and source hashes; packaging_validation.json PASS with0 neural calls; preparation alone is not execution. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Protocol/training/OOF sensitivity; no production configuration changed.

Limitations: The SAGE budget-bias lambda and this reward lambda are distinct. Hard-mask cap and lambda are separate constraints.

### 06. Soft-label construction

**MATHEMATICALLY_EQUIVALENT**

Original: p*_qa=exp(r_qa/T)/sum_b exp(r_qb/T),before the original per-query loss mask.

PoolAdapt: p*_qa=1[a feasible]*exp((r_qa-max_feasible r)/T)/sum_feasible exp((r_qb-max_feasible r)/T).

Original source:

- [train/objectives/retrievalrouter.py:19](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/objectives/retrievalrouter.py#L19-L27) — `retrievalrouter_loss`, lines 19–27.

```python
target_distribution = F.softmax(labels / TEMPERATURE, dim=-1)
```

Actual local source:

- [improvement/pooladapt_router/src/rewards.py:15](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/rewards.py:15>) — `soft_targets`, lines 15–21.

```python
logits=np.where(mask[None,:],values/temperature,-np.inf)
```

- [improvement/pooladapt_router/src/soft_router.py:9](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:9>) — `masked_distribution / _targets`, lines 9–12.

```python
def masked_distribution(rewards: np.ndarray,mask: np.ndarray,temperature: float = .1) -> np.ndarray:
    """Stable masked soft targets, including signed and equal-reward cases."""
    from .rewards import soft_targets
```

- [improvement/pooladapt_router/fiqa/evaluation.py:43](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/evaluation.py:43>) — `analyze target export`, lines 43–53.

```python
        same.append(dict(k=k,oracle=float(quality[np.arange(n),ix].mean()),best_static=f.ACTIONS[static].id,static_quality=float(quality[:,static].mean()),headroom=float(quality[np.arange(n),ix].mean()-quality[:,static].mean())))
    for penalty in config['lambda_grid']:
        values=f.reward(quality,costs,penalty); np.save(out/f'reward_lambda_{penalty:g}.npy',values,allow_pickle=False)
```

Differences: Same softmax transformation for identical rewards,T and all arms feasible; actual reward values and feasible action sets differ. All eligible PA queries retained.

Documented rationale: Stable masked targets documented in R1; R2 uses genuine soft supervision and F4 reuses implementation.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F1:package.py generate_core/build freezes pure source spans and source hashes; packaging_validation.json PASS with0 neural calls; preparation alone is not execution. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: R1/F2 target export; M4 training in R2/F4. Not used as regression quality predictions.

Limitations: Conditional mathematical equivalence only; not equality of actual targets or full training objectives; not evidence of literal source copying.

### 07. Temperature scaling

**DIRECTLY_IMPLEMENTED**

Original: T=.1 in reward-target softmax.

PoolAdapt: T=.1 in reward-target softmax,called through masked_distribution; no target-temperature sweep.

Original source:

- [train/config.py:16](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/config.py#L16-L17) — `TEMPERATURE`, lines 16–17.

```python
TEMPERATURE = 0.1
```

Actual local source:

- [improvement/pooladapt_router/src/rewards.py:15](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/rewards.py:15>) — `soft_targets default`, lines 15–21.

```python
def soft_targets(values: np.ndarray, mask: np.ndarray, temperature: float = .1) -> np.ndarray:
```

- [improvement/pooladapt_router/src/soft_router.py:33](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:33>) — `_targets`, lines 33–39.

```python
    def _targets(self,rewards: np.ndarray,mask: np.ndarray) -> np.ndarray:
        values=masked_distribution(rewards,mask)
        if self.hard_labels:
```

- [improvement/pooladapt_router/fiqa/f4_common.py:122](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_common.py:122>) — `protocol`, lines 122–124.

```python
temperature=.1
```

Differences: Same numerical target temperature,independently written local code. Not semantic calibration and not inference logit temperature.

Documented rationale: R1 and R2 frozen T=.1; F4 exact reuse. Upstream source was not individually verified during R1; this audit now confirms the matching constant.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Training targets and diagnostics; not a production probability calibration.

Limitations: Different reward scale changes effective sharpness despite identical T. DIRECTLY_IMPLEMENTED here denotes the numeric mechanism,not code provenance.

### 08. Soft cross-entropy loss

**MATHEMATICALLY_EQUIVALENT**

Original: L=sum_q m_q[-sum_a p*_qa log softmax(z_q)_a]/max(sum_q m_q,1), m_q=1[max_a r_qa>0].

PoolAdapt: L=mean_q[-sum_a p*_qa log softmax(z_q masked infeasible=-1e9)_a].

Original source:

- [train/objectives/retrievalrouter.py:19](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/objectives/retrievalrouter.py#L19-L27) — `retrievalrouter_loss`, lines 19–27.

```python
per_sample = -(target_distribution * log_probs).sum(dim=-1)
```

Actual local source:

- [improvement/pooladapt_router/src/soft_router.py:15](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:15>) — `soft_cross_entropy`, lines 15–19.

```python
return -(targets*torch.log_softmax(masked,dim=1)).sum(dim=1).mean()
```

- [improvement/pooladapt_router/src/soft_router.py:41](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:41>) — `SoftRouter.fit`, lines 41–65.

```python
if stale>=20: break
```

Differences: Per-retained-sample CE/KL gradient is equivalent on same feasible support. Original query/sample mask is absent; action masking is added.

Documented rationale: R1 discard_nonpositive=false and R2/F4 preserve all eligible training queries. Source comments explicitly avoid zero-times-infinity.

Execution evidence: R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: M4 and one-hot M5 training/inner stopping; not Ridge/LGB.

Limitations: Full losses differ whenever original m=0 or feasible arms differ. CE=KL+target entropy for fixed targets; not numerically identical KL value.

### 09. Hard-label classification

**CONCEPTUALLY_ADAPTED**

Original: RR baseline labels cheapest measured-mean-latency arm satisfying MRR>=1/T_rank; if none,cheapest. Standard class-index cross_entropy.

PoolAdapt: y*=argmax_feasible r,exact ties lower K then numeric action ID; one-hot targets fed to same CE as soft MLP.

Original source:

- [train/objectives/baseline.py:103](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/objectives/baseline.py#L103-L128) — `add_baseline_label`, lines 103–128.

```python
label[hopeless] = order[0]
```

- [train/objectives/baseline.py:146](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/objectives/baseline.py#L146-L153) — `hard_ce_loss`, lines 146–153.

```python
return F.cross_entropy(logits, labels)
```

Actual local source:

- [improvement/pooladapt_router/src/soft_router.py:33](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:33>) — `SoftRouter._targets`, lines 33–39.

```python
chosen=np.argmax(np.where(mask,rewards,-np.inf),axis=1)
```

- [improvement/pooladapt_router/fiqa/f4_common.py:108](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_common.py:108>) — `score_layout`, lines 108–113.

```python
def score_layout(case: dict,spec: dict) -> tuple[list[int],np.ndarray,str]:
    """Sort hard-label columns by cost/action and distinguish logits from quality."""
    acts=list(range(10)) if 'mlp' in spec['kind'] and case['phase']=='f4b' else case['actions']
```

Differences: One-hot CE equals class-index CE algebraically,but label rule is different. PA hard MLP is NOT the original Arabzadeh baseline reproduction.

Documented rationale: R2/F4 define matched-capacity hard-vs-soft supervision ablation,not cheapest-success target.

Execution evidence: R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: M5 training and OOF evaluation.

Limitations: First-index/tie rule can concentrate labels on Prefix or Skip. No controlled relabeling experiment establishes that it caused collapse.

### 10. Neural Router architecture

**CONCEPTUALLY_ADAPTED**

Original: z=W*Dropout(meanpool_attention(Qwen3_LoRA(tokenize(q)))); Qwen/Qwen3-0.6B-Base; LoRA r16,alpha32,dropout.05.

PoolAdapt: MLP z=Linear16->A(ReLU(Linear32->16(Dropout.1(ReLU(Linear_d->32(x)))))); also Ridge and per-action shallow LGB regressors.

Original source:

- [train/model.py:5](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/model.py#L5-L29) — `build_model / QwenForSoftClassification`, lines 5–29.

```python
base = get_peft_model(base, LoraConfig(
```

- [train/model.py:53](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/model.py#L53-L66) — `QwenForSoftClassification.forward`, lines 53–66.

```python
logits = self.classifier(self.dropout(pooled))
```

- [train/config.py:42](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/config.py#L42-L58) — `MODEL_NAME / LoRA`, lines 42–58.

```python
# Model Configuration
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
MAX_LENGTH = 128
```

Actual local source:

- [improvement/pooladapt_router/src/soft_router.py:27](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:27>) — `SoftRouter._network`, lines 27–31.

```python
return torch.nn.Sequential(torch.nn.Linear(dimensions,32),torch.nn.ReLU(),torch.nn.Dropout(.1),
```

- [improvement/pooladapt_router/src/router_models.py:26](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/router_models.py:26>) — `QualityRegressor`, lines 26–46.

```python
class QualityRegressor:
    """Multi-output Ridge or explicitly optional per-output LightGBM."""
    def __init__(self,alpha: float = 1.,family: str = 'ridge',seed: int = 5401) -> None:
```

Differences: No Qwen,LoRA,tokenizer,attention pooling or pretrained semantic encoder in Router. 32/16 architecture is local R2 design,not original RetrievalRouter architecture.

Documented rationale: r2_model_design.md states own frozen small-data design and not architectural reproduction; F4 CPU/RAM constraints reuse it.

Execution evidence: R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Research MLP fits and checkpoint prediction; no production Router.

Limitations: Qwen and LoRA individually NOT_IMPLEMENTED in audited Router. Whether backbone capacity improves PA is UNVERIFIED without matched experiment.

### 11. Query representation

**CONCEPTUALLY_ADAPTED**

Original: Input query text -> tokenizer(max_length128) -> trainable LoRA semantic hidden states -> padding-aware mean pool.

PoolAdapt: Router input query_length,num_numeric_tokens,avg_idf,max_idf; FULL adds12 pool features. No query embedding fed to Router.

Original source:

- [train/train.py:62](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/train.py#L62-L96) — `create_datasets`, lines 62–96.

```python
"text": df["query"].tolist(),
```

- [train/model.py:53](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/model.py#L53-L66) — `forward`, lines 53–66.

```python
pooled = torch.sum(hidden_states * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
```

- [train/config.py:43](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/config.py#L43-L44) — `MODEL_NAME / MAX_LENGTH`, lines 43–44.

```python
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
MAX_LENGTH = 128
```

Actual local source:

- [improvement/pooladapt_router/src/features.py:11](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/features.py:11>) — `Q / SCHEMAS`, lines 11–16.

```python

Q=['query_length','num_numeric_tokens','avg_idf','max_idf']
P1=['top20_overlap','rank_correlation_union','sparse_dense_disagreement','dual_retriever_fraction']
```

- [improvement/pooladapt_router/fiqa/frozen_core.py:188](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/frozen_core.py:188>) — `frozen_features`, lines 188–211.

```python
def frozen_features(query: str, pool: Sequence[Mapping[str, Any]],
                    sparse: Sequence[Mapping[str, Any]], dense: Sequence[Mapping[str, Any]],
                    corpus: Mapping[str, Mapping[str, Any]], bm25: BM25Retriever) -> dict[str, float]:
```

- [improvement/pooladapt_router/fiqa/gpu.py:74](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/gpu.py:74>) — `Backend.encode_queries`, lines 74–80.

```python
vectors=np.asarray(self.dense_model.encode(texts,batch_size=self.config['query_batch_size'],convert_to_numpy=True,
```

Differences: Dense query encoding DOES exist in FiQA retrieval backend via all-MiniLM-L6-v2,384D; it supplies retrieval,not a learned semantic Router representation. Cached document semantics inform selection/overlap indirectly.

Documented rationale: R2 schema is explicitly16 numeric pre-CE features. F4 reuses verified compact matrices; retrieval embedding resources are separate.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F1:package.py generate_core/build freezes pure source spans and source hashes; packaging_validation.json PASS with0 neural calls; preparation alone is not execution. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Query statistics in training/evaluation; MiniLM encoding historical retrieval preparation only.

Limitations: Do not say project lacks query text encoding altogether. What is absent is direct semantic query representation/fine-tuning for this Router.

### 12. Candidate-pool feature extraction

**INDEPENDENT_POOLADAPT_EXTENSION**

Original: No candidate-pool predictor in inspected query-text-only Router.

PoolAdapt: x=[4 query scalars; overlap,rank correlation,disagreement,dual-rank fraction; RRF margin,entropy,Gini,concentration; redundancy,3 selector-set Jaccards].

Original source:

- [train/train.py:68](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/train.py#L68-L85) — `create_datasets query-only inputs`, lines 68–85.

```python
    def df_to_dataset(df):
        ds = Dataset.from_dict({
            "text": df["query"].tolist(),
```

Actual local source:

- [src/evaluation/phase2_inputs.py:23](<D:/NAM 4/pooladapt/src/evaluation/phase2_inputs.py:23>) — `frozen_features`, lines 23–46.

```python
def frozen_features(query: str, pool: Sequence[Mapping[str, Any]],
                    sparse: Sequence[Mapping[str, Any]], dense: Sequence[Mapping[str, Any]],
                    corpus: Mapping[str, Mapping[str, Any]], bm25: BM25Retriever) -> dict[str, float]:
```

- [improvement/pooladapt_router/src/features.py:11](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/features.py:11>) — `feature schemas / load_features`, lines 11–16.

```python

Q=['query_length','num_numeric_tokens','avg_idf','max_idf']
P1=['top20_overlap','rank_correlation_union','sparse_dense_disagreement','dual_retriever_fraction']
```

- [improvement/pooladapt_router/src/features.py:38](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/features.py:38>) — `load_features`, lines 38–77.

```python
def load_features(ids: list[str]) -> tuple[np.ndarray,list[dict[str,Any]],dict[str,Any]]:
    """Derive four structural features from saved retrieval/selection IDs only."""
    started=time.perf_counter(); keep=set(ids)
```

- [improvement/pooladapt_router/fiqa/engine.py:14](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/engine.py:14>) — `pre_ce`, lines 14–29.

```python
orders={name:frozen.order(candidates,name,sim) for name in ('skip','prefix','anchor','coverage','full')}
```

Differences: Pool features are local extension relative to reference; none accepts CE/qrels as predictors. Some statistics derive from retrieval/doc embeddings,not solely text.

Documented rationale: R1 research design and R2 feature contract; F1 copies pure AST spans of historical features,adds4 structural scalars.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F1:package.py generate_core/build freezes pure source spans and source hashes; packaging_validation.json PASS with0 neural calls; preparation alone is not execution. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Pre-CE feature assembly; fold-only imputation/scaling; offline Router training/evaluation.

Limitations: Extension means absent from this RR source,not globally novel. Overlap features require executing selector orders before routing; online cost not fully measured.

### 13. Action masking and hard budget constraints

**INDEPENDENT_POOLADAPT_EXTENSION**

Original: All5 arms eligible; no K<=B action feasibility mask in inspected RR train/inference. m_q=max(r)>0 masks samples,not arms.

PoolAdapt: A_B={a:K_a<=B} intersect policy-family; mask before target normalization,mask logits in CE,restrict argmax. B in{10,20,50}.

Original source:

- [train/objectives/retrievalrouter.py:19](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/objectives/retrievalrouter.py#L19-L27) — `retrievalrouter_loss sample mask`, lines 19–27.

```python
mask = (labels.max(dim=-1)[0] > 0).float()
```

- [train/inference.py:169](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/inference.py#L169-L175) — `run_inference / argmax`, lines 169–175.

```python
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs["logits"].cpu())

```

Actual local source:

- [improvement/pooladapt_router/src/router_models.py:49](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/router_models.py:49>) — `decisions`, lines 49–58.

```python
feasible=[j for j,a in enumerate(action_indices) if costs[a]<=cap]
```

- [improvement/pooladapt_router/src/rewards.py:15](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/rewards.py:15>) — `soft_targets`, lines 15–21.

```python
logits=np.where(mask[None,:],values/temperature,-np.inf)
```

- [improvement/pooladapt_router/fiqa/f4_common.py:108](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_common.py:108>) — `score_layout / route`, lines 108–119.

```python
def score_layout(case: dict,spec: dict) -> tuple[list[int],np.ndarray,str]:
    """Sort hard-label columns by cost/action and distinguish logits from quality."""
    acts=list(range(10)) if 'mlp' in spec['kind'] and case['phase']=='f4b' else case['actions']
```

Differences: PA explicitly adds hard per-query logical caps and matched policy-family masks; does not implement original sample mask.

Documented rationale: R1 independent hard feasibility requirement; F4 budget-only models use10 MLP outputs with family mask.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Targets,loss,decision,evaluation; not live agent caps for F4 Router.

Limitations: Original target masking NOT_IMPLEMENTED; broader multi-round AgentEngine budget manager is a different mechanism.

### 14. Argmax strategy selection

**MATHEMATICALLY_EQUIVALENT**

Original: a*=argmax_a softmax(z)_a = argmax_a z_a; tie uses ARM_NAMES column order.

PoolAdapt: Regression:a*=argmax_A_B(Qhat-lambda*K/100). MLP:a*=argmax_A_B z,without second penalty. Ties cost then numeric action ID.

Original source:

- [train/inference.py:224](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/inference.py#L224-L229) — `evaluate_model predicted_label`, lines 224–229.

```python
        # Predicted vs True logic
        results_df["predicted_label"] = np.argmax(pred_probs, axis=1)
        results_df["predicted_pipeline"] = [ARM_NAMES[i] for i in results_df["predicted_label"]]
```

- [train/hf_model/modeling_retrievalrouter.py:48](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/hf_model/modeling_retrievalrouter.py#L48-L55) — `RetrievalRouterModel.predict`, lines 48–55.

```python
preds = probs.argmax(dim=-1)
```

Actual local source:

- [improvement/pooladapt_router/src/router_models.py:49](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/router_models.py:49>) — `decisions`, lines 49–58.

```python
feasible=[j for j,a in enumerate(action_indices) if costs[a]<=cap]
```

- [improvement/pooladapt_router/fiqa/f4_common.py:116](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_common.py:116>) — `route`, lines 116–119.

```python
def route(pred: np.ndarray,acts: list[int],case: dict,kind: str,cap: int | None=None,penalty: float | None=None) -> np.ndarray:
    """Use the historical decision implementation with an explicit family mask."""
    keep=[j for j,a in enumerate(acts) if a in case['actions']]
```

Differences: Monotone softmax/argmax identity retained; feasibility and tie ordering differ. Regression scores predict quality; MLP logits do not.

Documented rationale: R2/F4 frozen score_kind prevents double subtraction and mislabeling probabilities as nDCG.

Execution evidence: R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: OOF evaluation and research checkpoint predict+route primitives.

Limitations: Not calibrated quality; equality of argmax transform does not imply same decisions across different models/targets.

### 15. Single-pass routing

**CONCEPTUALLY_ADAPTED**

Original: One model forward returns all arm logits per query; choose one pipeline; policy overhead added once in metric aggregation.

PoolAdapt: One vector scoring/decision stage after pool features; MLP/Ridge score all outputs; LGB executes one estimator per output. Offline replay selects one action per operating condition.

Original source:

- [train/inference.py:163](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/inference.py#L163-L175) — `run_inference`, lines 163–175.

```python
outputs = model(input_ids=input_ids, attention_mask=attention_mask)
```

- [evaluation/overall_metrics.py:40](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/evaluation/overall_metrics.py#L40-L59) — `routed_metrics`, lines 40–59.

```python
gathered["latency"] = gathered["latency"] + POLICY_LATENCY_SECONDS
```

Actual local source:

- [improvement/pooladapt_router/src/soft_router.py:67](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:67>) — `SoftRouter.predict`, lines 67–72.

```python
return self.network(torch.tensor(self.preprocessor.transform(x),dtype=torch.float32)).numpy().astype(float)
```

- [improvement/pooladapt_router/src/router_models.py:43](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/router_models.py:43>) — `QualityRegressor.predict`, lines 43–46.

```python
    def predict(self,x: np.ndarray) -> np.ndarray:
        """Predict action qualities from features only; no outcomes are accepted."""
        z=self.preprocessor.transform(x)
```

- [improvement/pooladapt_router/fiqa/f4_train.py:83](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_train.py:83>) — `fit_trial prediction timing`, lines 83–90.

```python
                fit_calls=selection_calls+(len(model.model) if isinstance(model.model,list) else 1)
            fit_seconds=time.perf_counter()-start
            predict_start=time.perf_counter();pred=predict_model(model,x[ho],gain) if len(held) else np.empty((0,len(acts)));predict_seconds=time.perf_counter()-predict_start
```

- [improvement/pooladapt_router/fiqa/f4_analysis.py:88](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_analysis.py:88>) — `analyze routing`, lines 88–104.

```python
            pred=np.load(OUT/case['phase']/'predictions'/f'{case_id}_{model_id}.npy',allow_pickle=False);acts,mask,kind=score_layout(case,spec);require(pred.shape==(n,len(acts)) and np.isfinite(pred).all(),'Complete OOF predictions')
            if not reuse_exports:
                for i,query_id in enumerate(d['ids']):streams[case['phase']][1].writerow(dict(query_id=query_id,fold=int(d['outer'][i]),case=case_id,model=model_id,score_kind=kind,**{f'A{a}':float(pred[i,j]) for j,a in enumerate(acts)}))
```

Differences: One decision does not mean one retrieval-free pipeline pass or one estimator call for LGB. Feature computation may run three deterministic selectors first.

Documented rationale: R1/R2 design describes future single-strategy choice; executed F4 is OOF decision replay,not live request dispatch.

Execution evidence: R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations. No production execution evidence for the R1-R4 learned action Router; no model was executed by this audit.

Use: Offline model prediction/evaluation; live F4 route-to-reranker integration NOT_IMPLEMENTED.

Limitations: No evidence of full online single-pass service; agentic retry loop elsewhere is not the learned F4 Router.

### 16. Training,cross-validation and early stopping

**CONCEPTUALLY_ADAPTED**

Original: Seed42 per-dataset80/10/10 split; default2 epochs; epoch save/eval,best checkpoint by predicted_ndcg key,which receives reward matrix for RetrievalRouter; no grouped nestedCV/patience callback in inspected trainer.

PoolAdapt: 5 grouped outer folds,3 inner folds; Ridge alpha grid; MLP inner CE patience20,max160,then reinitialize/refit all outer train for selected epoch; F4 normalized-text grouping; common-heldout nested-size curves.

Original source:

- [train/prepare_data.py:8](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/prepare_data.py#L8-L69) — `load_and_split_data`, lines 8–69.

```python
def load_and_split_data():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_excel(DATA_PATH).dropna()
```

- [train/train.py:211](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/train.py#L211-L253) — `main TrainingArguments`, lines 211–253.

```python
load_best_model_at_end=True,
```

- [train/objectives/retrievalrouter.py:44](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/objectives/retrievalrouter.py#L44-L46) — `eval_matrix`, lines 44–46.

```python
    def eval_matrix(self, df) -> np.ndarray:
        # Best epoch = highest reward-of-chosen-arm, i.e. the quantity we actually optimise.
        return df[REWARD_COLS].to_numpy()
```

Actual local source:

- [improvement/pooladapt_router/src/training.py:29](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/training.py:29>) — `grouped_assignment / select_alpha`, lines 29–65.

```python
def grouped_assignment(ids: list[str],n_folds: int,seed: int) -> np.ndarray:
    """Assign repeated identities consistently; no outcomes or features used."""
    unique=sorted(set(ids),key=lambda q:int(q) if q.isnumeric() else q)
```

- [improvement/pooladapt_router/src/soft_router.py:41](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:41>) — `SoftRouter.fit`, lines 41–65.

```python
if stale>=20: break
```

- [improvement/pooladapt_router/fiqa/f4_train.py:41](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_train.py:41>) — `select_alpha / fit_trial`, lines 41–103.

```python
def select_alpha(x: np.ndarray,q: np.ndarray,groups: list[str],case: dict,acts: list[int],seed: int) -> tuple[float,list[dict],int]:
    """Three-fold grouped inner CV; choose routed objective with frozen alpha ties."""
    assignment=grouped_assignment(groups,3,seed);rows=[]
```

- [improvement/pooladapt_router/fiqa/f4_common.py:87](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_common.py:87>) — `load_data grouping / nested_indices`, lines 87–105.

```python
groups=[hashlib.sha256(' '.join(r['query'].lower().split()).encode()).hexdigest() for r in texts]
```

Differences: Training budget,optimizer,selection metric and evaluation protocol differ. Cross-validation,fold-only preprocessing and paired learning curves are independent local extensions.

Documented rationale: R2/F4 protocols explicitly TRAIN-only and CPU bounded. Actual R2 query_id grouping does not establish absence of duplicate texts; F4 hashes normalized TRAIN text.

Execution evidence: R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Research training/model selection/evaluation only.

Limitations: TRAIN OOF exploratory,not independent validation; no new training during audit. MLP selects by inner CE,not routed reward as upstream best-epoch metric.

### 17. Oracle construction

**CONCEPTUALLY_ADAPTED**

Original: a_oracle=argmax r_qa; mean max objective; regret=mean(max objective)-mean(objective chosen). train metric name ndcg may actually represent reward.

PoolAdapt: Argmax observed Q at fixed K or observed Q-lambda*K/100 under cap/family. Explicit lower-cost ties; raw Q,reward,cost separated; local fractional matched-cost upper bound in R1.

Original source:

- [train/prepare_data.py:99](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/prepare_data.py#L99-L104) — `calculate_rewards optimal_arm`, lines 99–104.

```python
    # Analysis columns
    arm_index = {col: i for i, col in enumerate(REWARD_COLS)}
    df["optimal_reward"] = df[REWARD_COLS].max(axis=1)
```

- [train/inference.py:120](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/inference.py#L120-L131) — `compute_metrics`, lines 120–131.

```python
    predicted_ndcg = np.mean([true_ndcgs[i, pred_labels[i]] for i in range(len(pred_labels))])
    oracle_ndcg = np.mean(np.max(true_ndcgs, axis=1))
    regret = oracle_ndcg - predicted_ndcg
```

Actual local source:

- [improvement/pooladapt_router/src/oracle.py:10](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/oracle.py:10>) — `winners / matched_cost`, lines 10–29.

```python
return np.asarray(order)[np.argmax(values[:,order],axis=1)]
```

- [improvement/pooladapt_router/src/feasibility.py:26](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/feasibility.py:26>) — `analyze`, lines 26–36.

```python
        for i,q in enumerate(train):
            for j,a in enumerate(ACTIONS):
                reward_rows.append(dict(query_id=q,action_id=a.id,penalty=penalty,quality=float(quality[i,j]),cost=float(costs[j]),reward=float(r[i,j])))
```

- [improvement/pooladapt_router/fiqa/f4_analysis.py:21](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_analysis.py:21>) — `summarize / Oracle`, lines 21–25.

```python
def summarize(d: dict,chosen: np.ndarray | None,case: dict,cap: int,penalty: float,method: str,weights: np.ndarray | None=None,score_margin: np.ndarray | None=None) -> tuple[dict,dict]:
    """Aggregate cached metrics; outcomes never participate in learned decisions."""
    n=len(d['ids']);ix=np.arange(n);eligible=[a for a in case['actions'] if COSTS[a]<=cap];q=d['q'];m=d['metrics']
```

Differences: PA adds same-budget,policy-family and logical-cost-constrained upper bounds; Oracle never a model input or deployable policy.

Documented rationale: R1 decomposition measures available headroom before training; R2/F4 distinguish raw quality and reward.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. F2/F3:completeness_report.json PASS,5500 TRAIN queries,55000 action outcomes,60500 reconstructed metric rankings,max error2.22e-16; saved execution provenance,not a new GPU observation in this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Supervision diagnostics/evaluation and hard target creation; no production Oracle.

Limitations: Generic Oracle is not novel; source audit does not imply learnability or attainable performance. LP is fractional/non-deployable.

### 18. Router overhead and latency accounting

**CONCEPTUALLY_ADAPTED**

Original: Reported routed latency=t_selected+.015 seconds; constant is described as measured in source; percentile aggregation includes that additive overhead.

PoolAdapt: R1 selector/similarity CPU timings; R2/F4 batch-amortized fitted preprocessing+model.predict elapsed/held_count; logical cost K reported independently.

Original source:

- [arms.py:66](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/arms.py#L66-L68) — `POLICY_LATENCY_SECONDS`, lines 66–68.

```python
# Measured query-policy inference overhead, added once to every deployable
# adaptive method after it selects a retrieval arm.
POLICY_LATENCY_SECONDS = 0.015
```

- [evaluation/overall_metrics.py:50](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/evaluation/overall_metrics.py#L50-L59) — `routed_metrics`, lines 50–59.

```python
gathered["latency"] = gathered["latency"] + POLICY_LATENCY_SECONDS
```

Actual local source:

- [improvement/pooladapt_router/scripts/run_r1.py:104](<D:/NAM 4/pooladapt/improvement/pooladapt_router/scripts/run_r1.py:104>) — `main selection timing`, lines 104–119.

```python
    for qi,q in enumerate(train):
        pool=pools[q]; t=time.perf_counter()
        v=np.asarray(vectors[[mapping[c.doc_id] for c in pool]],dtype=np.float64)
```

- [improvement/pooladapt_router/src/training.py:103](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/training.py:103>) — `train_campaign timing`, lines 103–133.

```python
                            hyper.extend(dict(phase=phase,family=family,model=model_id,fold=fold,**r,epoch='',inner_train_loss='',inner_stop_loss='') for r in search)
                        model=QualityRegressor(alpha or 1.,'lightgbm' if kind=='lightgbm' else 'ridge',seed).fit(features[tr],target_vector(quality[tr],actions,gain))
                    fit_seconds=time.perf_counter()-start
```

- [improvement/pooladapt_router/fiqa/f4_train.py:83](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_train.py:83>) — `fit_trial predict timer`, lines 83–96.

```python
                fit_calls=selection_calls+(len(model.model) if isinstance(model.model,list) else 1)
            fit_seconds=time.perf_counter()-start
            predict_start=time.perf_counter();pred=predict_model(model,x[ho],gain) if len(held) else np.empty((0,len(acts)));predict_seconds=time.perf_counter()-predict_start
```

- [improvement/pooladapt_router/fiqa/f4_report.py:150](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_report.py:150>) — `report latency export`, lines 150–156.

```python
    trials=read(OUT/'models/model_inventory.json')['trials'];latency=[]
    for case in CASES:
        for model in MODEL_SPECS:
```

Differences: PA measures local offline predictor overhead but no full online feature+selection+dispatch+CE latency. Reward does not use measured timing or add Router overhead.

Documented rationale: Source/export scope labels explicitly exclude cache assembly/CE and per-query tail latency; F4 avoids presenting replay as real CE speed.

Execution evidence: R1:647 TRAIN queries,6470 action outcomes; baseline_parity.json=PASSED,2588 exact reference comparisons; no learned router training. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Offline measurement/reporting only; source RR15ms claim not independently benchmarked.

Limitations: F4 FULL Ridge K10 saved amortized0.000974ms/query is a batch average,not request latency/SLO. No full feature cost or calibrated latency-aware reward evidence.

### 19. Actual integration into agentic pipeline

**NOT_IMPLEMENTED**

Original: Inspected RR inference outputs pipeline names/probabilities and offline gathered metrics; end-to-end agentic dispatch is not established by these files.

PoolAdapt: Generic retrieve->characterize->select->rerank->generate callback workflow exists. Studio defaults FixedBudgetController+FixedPrefixSelector; frozen adapters accept improvement_2 FrozenArtifact kinds.

Original source:

- [train/inference.py:135](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/inference.py#L135-L175) — `run_inference / evaluate_model`, lines 135–175.

```python
outputs = model(input_ids=input_ids, attention_mask=attention_mask)
```

- [evaluation/overall_metrics.py:40](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/evaluation/overall_metrics.py#L40-L59) — `routed_metrics`, lines 40–59.

```python
gathered["latency"] = gathered["latency"] + POLICY_LATENCY_SECONDS
```

Actual local source:

- [src/agent/router.py:9](<D:/NAM 4/pooladapt/src/agent/router.py:9>) — `AgenticRouter.run`, lines 9–16.

```python
class AgenticRouter:
    """Routes a query through one fixed workflow; it does not transform queries."""

```

- [src/agent/workflow.py:32](<D:/NAM 4/pooladapt/src/agent/workflow.py:32>) — `HybridRAGWorkflow.run`, lines 32–40.

```python
    def run(self, state: PipelineState) -> PipelineState:
        state.retrieved_candidates = list(self.retrieve(state.query))
        state.candidate_features = list(self.characterize(state.retrieved_candidates))
```

- [improvement/improvement_3/agent/orchestrator.py:28](<D:/NAM 4/pooladapt/improvement/improvement_3/agent/orchestrator.py:28>) — `AgentEngine.__init__ defaults`, lines 28–45.

```python
self.selector = selector or FixedPrefixSelector()
```

- [improvement/improvement_3/adapters/controller.py:28](<D:/NAM 4/pooladapt/improvement/improvement_3/adapters/controller.py:28>) — `FrozenBudgetController`, lines 28–39.

```python
if not isinstance(artifact, FrozenArtifact) or artifact.metadata["kind"] != "adaptive_controller":
```

- [improvement/improvement_3/adapters/selector.py:36](<D:/NAM 4/pooladapt/improvement/improvement_3/adapters/selector.py:36>) — `LearnedCandidateSelector`, lines 36–55.

```python
if not isinstance(artifact, FrozenArtifact) or artifact.metadata['kind'] != 'candidate_scorer':
```

Differences: No import/call/config path binding R1/R2/F4 SoftRouter/QualityRegressor or10-action policy to src/agent or improvement_3 runtime found. Existing old-schema seams are not integration of this Router.

Documented rationale: R2 operational_changes=false; F4 explicitly prohibits Studio/API integration and writes research_only metadata.

Execution evidence: No production execution evidence for the R1-R4 learned action Router; no model was executed by this audit. R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations.

Use: Existing independent agent orchestration implemented; learned R1-R4 Router production inference absent.

Limitations: Static code search and inspected constructors establish no observed connection within audited Python/runtime scope,not a proof about external deployments. Old FrozenArtifact adapter execution is UNVERIFIED in this audit.

### 20. Production inference readiness

**NOT_IMPLEMENTED**

Original: Published-checkpoint load/tokenize/predict interface; source availability does not prove production readiness or deployment.

PoolAdapt: Trusted local research model serialization+reload parity; exact-size647/1500/3000/5500 checkpoints; research_only=true,validation_status=NOT_VALIDATED,deployable=false.

Original source:

- [train/inference.py:28](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/inference.py#L28-L53) — `load_model`, lines 28–53.

```python
model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device)
```

- [train/hf_model/modeling_retrievalrouter.py:48](https://github.com/emrekuruu/retrieval-router/blob/6fca6dd498161d0a49820b1b0b45060b1e976306/train/hf_model/modeling_retrievalrouter.py#L48-L55) — `predict`, lines 48–55.

```python
preds = probs.argmax(dim=-1)
```

Actual local source:

- [improvement/pooladapt_router/src/soft_router.py:74](<D:/NAM 4/pooladapt/improvement/pooladapt_router/src/soft_router.py:74>) — `save / load`, lines 74–92.

```python
model.network.load_state_dict(torch.load(str(path)+'.pt',map_location='cpu',weights_only=True)); model.network.eval()
```

- [improvement/pooladapt_router/fiqa/f4_train.py:91](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_train.py:91>) — `fit_trial metadata / exact bundles`, lines 91–99.

```python
research_only=True,validation_status='NOT_VALIDATED',deployable=False
```

- [improvement/pooladapt_router/fiqa/f4_train.py:147](<D:/NAM 4/pooladapt/improvement/pooladapt_router/fiqa/f4_train.py:147>) — `train exact-size preparation`, lines 147–169.

```python
                            trials.append(trial)
                        assemble_oof(trials,n,OUT/'f4c/predictions'/f'{case_id}_{model_id}_seed{seed}_n{size}.npy')
                write_json(OUT/'shared/training_progress.json',dict(stage='curve',case=case_id,model=model_id,completed_trial_count=len(all_trials),elapsed_seconds=time.perf_counter()-started))
```

Differences: Offline prediction capability exists and executed; qualified production validation,registration/runtime adapter and full-latency evidence absent.

Documented rationale: F4 no model met frozen advancement criteria; no F5 or production activation authorized/executed.

Execution evidence: R2:training_summary.csv has95 TRAINED_RESEARCH_ONLY fold rows and6 BLOCKED_DEPENDENCY_LIGHTGBM rows; artifact_checks.json records19 OOF settings,647 queries/setting,95 reload-parity checkpoints. F4:1151 SUCCESS trial rows,9932 estimator fit calls; artifact_verification.json PASS for2475000 routing rows,450 configurations,1151 model cohorts,zero budget violations. No production execution evidence for the R1-R4 learned action Router; no model was executed by this audit.

Use: Research-only loads/OOF prediction; future-evaluation preparation only.

Limitations: Prepared checkpoints are not validated deployment artifacts. Production readiness cannot be inferred from a successful load or low batch prediction time.

## Targeted adoption findings

| Mechanism | Finding |
| --- | --- |
| Qwen3-0.6B-Base and LoRA | NOT_IMPLEMENTED in R1–F4 Router. Original LoRA r16/alpha32/dropout.05 versus local numeric MLP32/16. |
| Query text encoding | Original Router tokenizes query text; PA Router uses four scalar query statistics. MiniLM query encoding was executed for FiQA dense retrieval, not fed into Router. |
| Learned semantic representations | No learned token-semantic Router representation. The MLP learns numeric hidden features; cached pretrained document embeddings inform selectors and pool overlaps indirectly. |
| Reward normalization across arms | No completed-reward normalization in either main training objective. Original has per-row latency normalization; export HF helper has a distinct optional loss. |
| Softmax reward targets / soft CE / T=.1 | Adopted mathematical submechanisms, with local action masking, different rewards and retained sample population. |
| Original target mask | NOT_IMPLEMENTED: original max(reward)>0 sample inclusion differs from local mask over feasible actions. |
| Actual latency-aware reward | NOT_IMPLEMENTED: K/100 is a logical cost proxy. |
| Router inference overhead | Measured offline, batch-amortized fitted preprocessing+prediction. Full online feature/selector/dispatch/CE overhead unmeasured. |

## Integration and readiness: three layers that must not be conflated

1. `src/agent/router.py:9-16` is a fixed orchestration wrapper; `src/agent/workflow.py:32-40` runs dependency-injected stages. Their existence does not select policy×K from F4.
2. Original PoolAdapt `src/pooladapt/selector.py:45-68` predicts among five budgets `(10,20,30,50,100)` from13 features and returns RRF prefix. This is different from R1–F4's16-feature10-action Router. Studio default `AgentEngine.__init__:41-42` uses fixed budget/fixed prefix. Optional adapters reference improvement_2 `FrozenArtifact` controller/candidate-scorer contracts; no F4 adapter path found. Their source existence is not evidence they were activated.
3. R2/F4 `SoftRouter.load`, regression checkpoints and saved decision functions implement real research prediction capability. F4 metadata says research_only=true,validation_status=NOT_VALIDATED,deployable=false;180 exact-size bundles are prepared,not DEV-evaluated. No model met frozen advancement criteria. There is no source/evidence basis to call these production-ready or integrated into Studio.

Bounded negative searches over non-test Python files in `improvement/pooladapt_router`, `src/agent` and `improvement/improvement_3` are recorded with patterns/files/matches in JSON. Search absence is limited to this local audited scope; no statement about external deployments. The agentic loop in improvement_3 may reretrieve/rerank repeatedly under its own controls; it is not the single-pass F4 learned Router.

## Could omitted mechanisms plausibly explain collapse?

These are hypotheses, **not causal findings**. Existing comparisons did not isolate Qwen/LoRA,semantic features,sample mask,reward normalization or stopping objective under matched local conditions. No such experiments were run by this audit.

- **Representation/capacity limitation:** four query scalars and aggregate pool features can miss intent/topic/answerability signals available to a pretrained token encoder. This is plausible for poor action-ranking prediction, but Qwen/LoRA may also overfit the small/noisy target dataset and add substantial overhead. Existing F4 nonlinear models failing to beat Ridge do not test the original backbone.
- **Weak/diluted supervision:** equal-quality queries provide uniform soft targets; near-ties at T=.1 give weak preferences. Keeping all-zero vectors differs from upstream. Conversely, upstream mask keeps equal-positive vectors,so it is not an informative-query filter. Only controlled training-mask/temperature ablations could test effects; evaluation must still retain all queries. No claim that dropping nonpositive rows improves PA.
- **Hard-label tie effects:** local deterministic reward winners favor low K then ID,including Skip for zero-quality budget ties and Prefix for same-K ties. F4 hard MLP selects Prefix100% at fixed K and Skip100% in joint; this is consistent with concentrated supervision but does not establish cause. Soft MLP does better yet still concentrates on Skip89.71% in joint.
- **Objective and operating-point mismatch:** PA optimizes logical CE reward rather than measured latency. Different reward gaps,scales,T and stopping on inner CE can change learned decisions. Original best-epoch selection uses routed reward under a misleading `predicted_ndcg` metric name. This is a plausible methodological difference,not evidence that latency targets would fix collapse.
- **Information available versus recoverable:** FiQA all-action informative fraction58.87% is not the fraction on which same-budget useful switches can be predicted from pre-CE features. Full Ridge K10 selects Anchor95.53% and has deltaAnchor−.000430 despite positive Oracle headroom. Concentration on a strong Anchor can be sensible; diversity alone is not an objective.
- **Sample size:** within-FiQA common-heldout Full Ridge647→4400 gives K10 delta−.000307(CI−.000910,.000274;Holm p=.938906) but joint reward+.004258(CI.002535,.006013;Holm p=.000800). This supports further budget-allocation study,not proof that size explains cross-domain differences or closes Anchor-budget gap.
- **Unaccounted feature cost:** selector-Jaccard features require all selector orders. Even if prediction is cheap,unmeasured feature/selection overhead can reduce operational utility. This limits speed/readiness claims; it is not a demonstrated cause of statistical selection collapse.

Evidence boundaries: F4A LIMITED_LEARNABILITY; F4B INCONCLUSIVE; F4C SUPPORTS_FURTHER_SIZE_INVESTIGATION. No learned model has independent DEV/TEST validation here. Independent validation remains future work and was not started.

## Attribution without novelty inflation

| Source | Supported attribution in this workspace | What cannot be attributed/claimed |
| --- | --- | --- |
| RetrievalRouter | Named inspiration for offline multi-arm routing,query-conditional strategy choice,quality/cost supervision,softmax reward-vector targets,soft CE at T=.1; pinned original additionally has Qwen/LoRA/query semantic encoding and measured-latency reward. | PA is not a Qwen/LoRA replication; different local rewards/masks/MLP must not be described as the original architecture. Softmax/CE/argmax are standard,not proprietary/new mathematical inventions. Historical code copying is not established by mechanism similarity. |
| PACE | Local adapted PACE-EF implements weighted per-term maximum evidence coverage and greedy marginal frontloading,with BM25 lexical statistics and RRF normalization. R1 explicitly reuses its normalize_rrf_scores and maximum-coverage pattern with semantic pool-document dimensions. | Local file explicitly omits SPLADE-v3,pressure budgeting,soft anchors. R1 Anchor is not PACE soft anchors; semantic facility location is an adaptation of a standard structure,not a validated new theorem. Exact original PACE code/paper parity was not audited. |
| SAGE | Local SAGE-inspired budget classifier/calibration shape: logits/T + lambda*g(K),g=negative standardized budget; RRF-prefix selection. Original PoolAdapt budget selector uses this same form. | This does not establish SAGE's complete SLO controller,online latency guarantees or full paper reproduction. R1–F4 reward slope is a different lambda from SAGE logit bias. No literal reuse of sage_slo.py in R2/F4 training; conceptual budget-control relation only. Original external SAGE implementation not audited. |
| Original PoolAdapt implementation | Fixed hybrid BM25+dense RRF pool,N100;existing pre-CE query/pool features;five-budget classifier and prefix selection;checkpoint/schema controls and agent callback architecture. | Existing `select_rrf_prefix` is prefix-only,not R1 policy×budget Router. Names/research goals alone do not show candidate-level learned selection or production deployment. |
| PoolAdapt Router R1–F4 extensions | Frozen Skip/Prefix/Anchor/Coverage×K action design;source-best dual anchors;semantic pool-coverage adaptation;16-feature schema;hard caps plus signed Q−lambda*K/100;Ridge/LGB/MLP comparisons;relative-gain control;grouped OOF+inner tuning;Anchor-budget controls;paired size curves;research-only exact-size checkpoints;provenance/import verification. | These are implemented local extensions relative to the inspected reference,not supported worldwide novelty claims. Frozen Anchor/coverage formulas are local design choices; their empirical benefit and learned selection value must be judged separately. Negative/inconclusive results remain. |

Primary attribution anchors: `src/baselines/pace_ef.py:1-5,26-94`; `src/baselines/sage_slo.py:1-7,19-55`; `src/pooladapt/selector.py:9-68`; `improvement/pooladapt_router/docs/router_research_design.md:3-9`; `improvement/pooladapt_router/docs/r2_model_design.md:3-9`; actual functions in the20 mechanism sections. PACE/SAGE attribution is bounded to local explicit source/docs; this is not an external priority search or patent/novelty opinion.

## Audit artifacts and verification limits

- `mechanism_mapping.csv`:20 required mechanisms,one primary classification each; references,line spans,formulas,excerpts,differences,rationale,execution scope and limitations.
- `source_evidence.json`:original immutable-source snapshots and MIT license;Git blob/SHA256 verification;local source/symbol/tracking inventory;frozen-source bindings;hashed existing execution artifacts;targeted submechanism classifications;bounded negative searches;preservation verification.
- `retrieval_router_comparison_vi.md`:Vietnamese comparison and practical conclusions.

All code excerpts are short and retained with exact source provenance. RetrievalRouter source is MIT licensed: Copyright(c)2026 Emre Kuru,Mehmet Onur Keskin,Reza Farahbakhsh,and Noel Crespi; full license is included with the source snapshots in JSON. No original implementation/configuration was edited. Existing test pass counts describe prior campaigns,not tests executed in this audit. No production or model-inference readiness test was run. Static source equality and saved receipts support provenance,not independent observation of historical GPU execution.
