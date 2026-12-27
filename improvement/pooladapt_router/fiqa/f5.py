"""Frozen F5 deterministic selectors and cache-only validation; no model APIs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .common import atomic, csv_rows, csv_write, identity, read, require, sha
from .cohort import extract_queries
from ..src.cache_adapter import Candidate
from ..src.strategies import order, select
from src.baselines.pace_ef import normalize_rrf_scores
from src.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k, mrr_at_k

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/pooladapt_router/fiqa/f5'
DOC = ROOT / 'improvement/pooladapt_router/docs/f5_validation_protocol.md'
ABLATIONS = ('no_similarity', 'no_rrf', 'no_forced_anchors', 'bm25_only', 'dense_only', 'rrf_two')
SEEDS = (5401, 5402, 5403, 5404, 5405)


def anchor_indices(pool: list[Candidate]) -> list[int]:
    """Identify the frozen deduplicated source-leading anchors."""
    result = []
    for field in ('bm25_rank', 'dense_rank'):
        available = [i for i, c in enumerate(pool) if getattr(c, field) is not None]
        i = min(available, key=lambda i: (getattr(pool[i], field), pool[i].rrf_rank, pool[i].doc_id)) if available else 0
        if i not in result:
            result.append(i)
    return sorted(result, key=lambda i: (pool[i].rrf_rank, pool[i].doc_id))


def ablate(pool: list[Candidate], sim: np.ndarray, variant: str) -> list[str]:
    """Change one declared component; preserve the other frozen rules."""
    require(variant in ABLATIONS, 'Unknown ablation')
    # Reuse the original validator, including strict pre-CE Candidate schema.
    order(pool, 'anchor', sim)
    anchors = anchor_indices(pool)
    if variant in ('bm25_only', 'dense_only'):
        field = 'bm25_rank' if variant == 'bm25_only' else 'dense_rank'
        available = [i for i, c in enumerate(pool) if getattr(c, field) is not None]
        anchors = [min(available, key=lambda i: (getattr(pool[i], field), pool[i].rrf_rank, pool[i].doc_id)) if available else 0]
    if variant == 'rrf_two':
        anchors = list(range(min(2, len(pool))))
    rho = np.asarray(normalize_rrf_scores([c.rrf_score for c in pool]))
    similarity = np.clip(sim, 0, 1)[:, anchors].mean(axis=1)
    score = .5 * rho + .5 * similarity
    if variant == 'no_similarity':
        score = .5 * rho
    if variant == 'no_rrf':
        score = .5 * similarity
    forced = [] if variant == 'no_forced_anchors' else anchors
    rest = sorted((i for i in range(len(pool)) if i not in forced), key=lambda i: (-score[i], pool[i].rrf_rank, pool[i].doc_id))
    return [pool[i].doc_id for i in forced + rest]


def selections(pool: list[Candidate], sim: np.ndarray, pace: list[str] | None = None,
               query_id: str = '') -> dict[str, list[list[str]]]:
    """Accept retrieval-only fields; Random seeds aggregate within each query."""
    ids = order(pool, 'prefix')
    result = {'skip': [ids], 'full_100': [ids]}
    for policy in ('prefix', 'anchor', 'coverage'):
        ranked = order(pool, policy, sim)
        for k in (10, 20, 50):
            result[f'{policy}_{k}'] = [select(ranked, k)]
    for k in (10, 20, 50):
        # Query ID participates in a stable seed without Python's process hash.
        result[f'random_{k}'] = [np.random.default_rng(int(identity([seed, query_id])[:16], 16)).permutation(ids).tolist()[:k] for seed in SEEDS]
        if pace is not None:
            require(len(pace) == len(ids) and set(pace) == set(ids), 'PACE candidate alignment')
            result[f'pace_{k}'] = [pace[:k]]
    for variant in ABLATIONS:
        ranked = ablate(pool, sim, variant)
        for k in (10, 20, 50):
            result[f'{variant}_{k}'] = [ranked[:k]]
    return result


def reconstruct(pool_ids: list[str], selected: list[str], scores: dict[str, float]) -> list[str]:
    """Read CE only after selection; stable CE/RRF/ID tie breaking."""
    require(len(selected) == len(set(selected)) and set(selected) <= set(pool_ids), 'Invalid selected IDs')
    ranks = {d: i for i, d in enumerate(pool_ids)}
    require(all(d in scores and np.isfinite(scores[d]) for d in selected), 'Missing/nonfinite selected CE score')
    return sorted(selected, key=lambda d: (-scores[d], ranks[d], d))


def metrics(ranked: list[str], qrels: dict[str, float]) -> np.ndarray:
    """Use the existing linear-gain nDCG and positive-judgment metrics."""
    positive = {d for d, grade in qrels.items() if grade > 0}
    return np.array([ndcg_at_k(ranked, qrels), recall_at_k(ranked, positive), mrr_at_k(ranked, positive)])


def check_freeze() -> dict:
    """Fail closed before replay if any frozen selector or protocol changed."""
    m = read(OUT / 'manifest.json')
    require(identity(m['protocol']) == m['protocol_sha256'], 'Protocol identity changed')
    require(sha(DOC) == m['protocol_document_sha256'], 'Protocol document changed')
    for name, digest in m['protocol']['source_hashes'].items():
        require(sha(ROOT / name) == digest, 'Frozen source changed: ' + name)
    return m


def freeze(cohorts: dict, baseline: dict) -> dict:
    """Record the immutable protocol before reading held-out outcomes."""
    require(not (OUT / 'manifest.json').exists(), 'Preserve existing F5 freeze')
    sources = ['improvement/pooladapt_router/fiqa/f5.py', 'improvement/pooladapt_router/src/strategies.py',
               'improvement/pooladapt_router/src/cache_adapter.py', 'src/baselines/pace_ef.py',
               'src/evaluation/phase2_inputs.py', 'src/evaluation/retrieval_metrics.py',
               'improvement/pooladapt_router/fiqa/frozen_core.py', 'improvement/pooladapt_router/fiqa/f2_f3.py',
               'improvement/pooladapt_router/src/router_statistics.py']
    protocol = dict(version='F5-v1', cohorts=cohorts, pool=dict(n=100, source_top_n=100, rrf_k=60),
        budgets=[10, 20, 50], selectors='Existing exact Anchor/Coverage/PACE-EF; no fitting or validation tuning',
        ablations=list(ABLATIONS), random_seeds=list(SEEDS), random_seed_rule='SHA256 canonical [seed,query_id] first64bits; numpy PCG64',
        primary=['C1 fiqa anchor_10-prefix_10', 'C2 fiqa anchor_20-prefix_20', 'C3 scifact anchor_10-prefix_10', 'C4 scifact anchor_20-prefix_20'],
        statistics=dict(bootstrap=10000, sign_randomization=10000, seed=5401, ci='paired percentile95', p='two-sided,+1',
            primary_family_size=4, secondary_families=['PACE:6', 'Coverage:6', 'Random:6', 'Ablations:36'],
            alpha=.05, practical_delta=.005, missing='Do not impute outcomes; reserve missing p=1 for conservative partial-family Holm only'),
        full_comparison='Descriptive only; no justified noninferiority margin; nonsignificance does not establish preservation',
        timing='single CPU thread; one warmup then three sequential repeats/query; cached vector lookup, NxN clipped dot, policy ordering separately and sum; full ordering reused over K; warm-cache process RSS; no CE/GPU or E2E inference claim',
        ties='CE descending, original RRF rank, ID; Anchor exact scores; Coverage/PACE tolerance1e-12; wins/losses tolerance1e-12',
        missingness='Complete100 scores/pool/query and verified contract needed for quality; incomplete pairs never inferred or silently dropped',
        evaluation='Cache only locally; select before CE lookup/qrels; selected-K-only ranking; Skip original RRF; average random seeds within query',
        cohorts_history=dict(scifact='Previously used for AUTO/PoolAdapt/SAGE validation calibration; supplementary, not independent',
            fiqa='No DEV use identified in audited F1-F4 sources/manifests; repository-wide historical absence cannot be proven'),
        source_hashes={p: sha(ROOT/p) for p in sources})
    text = '# F5 validation protocol — frozen before outcome inspection\n\n'
    text += 'This protocol does not reopen learned routing. SciFact VALIDATION is supplementary because of prior AUTO calibration. FiQA DEV is the intended new held-out cohort; unknown historical uses remain a limitation. No TEST access.\n\n'
    text += 'Protocol identity: `' + identity(protocol) + '`.\n\n```json\n' + json.dumps(protocol, ensure_ascii=False, indent=2) + '\n```\n\n'
    text += ('Ablations: no_similarity removes only its score term but retains forced source anchors; no_rrf removes only retrieval-score contribution; no_forced_anchors retains the same score and anchors; bm25_only/dense_only restrict the anchor set; rrf_two replaces source anchors by the first two RRF candidates. No nonexistent agreement/diversity/coverage component is ablated. Removed terms retain their original coefficient: positive rescaling cannot change ranking. All variants use the same pool, scores, K and CE convention.\n\n'
             'PACE uses the existing BM25 lexical adaptation, including rho instead of paper sqrt(rho), with no SPLADE or soft anchors. SAGE chooses K then RRF Prefix; at fixed K it duplicates Prefix and is excluded. Random uses five frozen permutations. Secondary families cover both datasets and all three budgets; ablations have 2×6×3 contrasts. Missing members remain reserved, never treated as completed evidence. Primary endpoint nDCG@10; Recall/MRR descriptive. Wins are query-level. No model selection or parameters change after freeze.\n\n'
             'Stopping: complete feasible local work, prepare only missing-resource Kaggle continuation, recommend E_PENDING_VALIDATION_RESOURCES if either dataset lacks complete quality evaluation. No F6, integration, training, local neural inference, upload or cloud execution.\n')
    DOC.parent.mkdir(parents=True, exist_ok=True)
    require(not DOC.exists(), 'Do not overwrite previous protocol')
    DOC.write_text(text, encoding='utf-8')
    m = dict(phase='F5', status='FROZEN_BEFORE_OUTCOMES', frozen_utc=datetime.now(timezone.utc).isoformat(),
             protocol=protocol, protocol_sha256=identity(protocol), protocol_document_sha256=sha(DOC),
             baseline=dict(branch=baseline['branch'], head=baseline['head']), resources=[],
             local_new_ce_pairs=0, local_new_embeddings=0, training_calls=0, uploads=0, cloud_executions=0)
    atomic(OUT / 'manifest.json', m)
    return m


def main() -> None:
    """Only freeze/check and cache reconstruction commands are locally exposed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['freeze', 'check'])
    p.add_argument('--temp', type=Path)
    args = p.parse_args()
    if args.command == 'freeze':
        require(args.temp is not None, 'Baseline directory required')
        m = freeze(read(args.temp / 'cohorts_metadata.json'), json.loads((args.temp / 'baseline.json').read_text(encoding='utf-8')))
    else:
        m = check_freeze()
    print(json.dumps(dict(status=m['status'], protocol_sha256=m['protocol_sha256']), ensure_ascii=False))


if __name__ == '__main__':
    main()
