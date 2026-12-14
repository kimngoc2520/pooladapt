"""Shared strict Development-only I/O, existing ranking/metric reuse and telemetry."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'improvement/improvement_2C'
OUT = ROOT / 'results/improvement_2C'
sys.path.insert(0, str(ROOT))
from improvement.improvement_2b import cs1_analysis as historical
from src.evaluation import retrieval_metrics as metrics
for module in (historical, metrics):
    if not Path(module.__file__).resolve().is_relative_to(ROOT):
        raise RuntimeError(f'Project import escaped 2C worktree: {module.__file__}')
CONFIG_PATH = BASE / 'configs/2c_config.yaml'
CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
SHARED = Path(CONFIG['shared_root'])
TOL = CONFIG['zero_tolerance']


def require(condition: bool, message: str) -> None:
    """Raise a fail-closed integrity error, including with optimized Python."""
    if not condition:
        raise ValueError(message)


def read_csv(path: Path, delimiter: str = ',') -> list[dict[str, str]]:
    """Read one explicitly selected artifact; never discover TEST inputs."""
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a deterministic nonempty CSV in the 2C result directory only."""
    require(path.resolve().is_relative_to(OUT), 'Output outside 2C results')
    require(bool(rows), f'Empty output: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    """Write strict JSON, rejecting NaN and infinity."""
    require(path.resolve().is_relative_to(OUT), 'Output outside 2C results')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def fingerprint(path: Path) -> dict[str, Any]:
    """Record raw and LF-normalized SHA-256 without changing the source."""
    data = path.read_bytes()
    return {'path': str(path), 'bytes': len(data), 'raw_sha256': hashlib.sha256(data).hexdigest(),
            'lf_normalized_sha256': hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()}


def signed(value: float) -> str:
    """Classify signed utility using the frozen numerical tolerance."""
    return 'positive' if value > TOL else 'negative' if value < -TOL else 'zero'


def judgment(doc: str, qrels: dict[str, float]) -> str:
    """Keep unjudged documents distinct from explicit non-relevance."""
    return 'UNJUDGED' if doc not in qrels else 'RELEVANT' if qrels[doc] > 0 else 'NON_RELEVANT'


def validate_pool(pool: list[dict[str, Any]]) -> None:
    """Reject invalid rank/ID mappings and missing or nonfinite scores."""
    require(len(pool) == 100, 'Expected 100 candidates')
    require(len({r['doc_id'] for r in pool}) == 100, 'Duplicate candidate IDs')
    require([int(r['rrf_rank']) for r in pool] == list(range(1,101)), 'Invalid candidate rank mapping')
    for r in pool:
        require(bool(r['doc_id']), 'Empty candidate ID')
        require(math.isfinite(float(r['ce_score'])), 'Nonfinite CE score')


def swapped_subset(pool: list[dict[str, Any]], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Build each independent size-20 swap from the original prefix."""
    rank = int(candidate['rrf_rank'])
    require(21 <= rank <= 100 and candidate == pool[rank-1], 'Invalid insertion mapping')
    subset = pool[:19] + [candidate]
    require(len(subset) == 20 and len({r['doc_id'] for r in subset}) == 20, 'Budget or ID violation')
    return subset


def top10(subset: list[dict[str, Any]]) -> list[str]:
    """Use existing CE sorting and tie-breaking for an arbitrary subset."""
    return [r['doc_id'] for r in historical.ce_sort_pool(subset)[:10]]


def utility_rows(q: str, split: str, pool: list[dict[str, Any]], qrels: dict[str,float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct offline labels plus separate top-10 supervision audits."""
    validate_pool(pool)
    original_ids = tuple(r['doc_id'] for r in pool)
    baseline_ids = [r['doc_id'] for r in historical.ce_top10(pool,20)]
    baseline = metrics.ndcg_at_k(baseline_ids,qrels,k=10)
    removed = pool[19]['doc_id']
    labels, audits = [], []
    for candidate in pool[20:]:
        ids = top10(swapped_subset(pool,candidate))
        value = metrics.ndcg_at_k(ids,qrels,k=10)
        delta = value-baseline
        affected = set(ids) ^ set(baseline_ids)
        changed_positions = {d for d in set(ids)|set(baseline_ids)
                             if (ids.index(d) if d in ids else -1) != (baseline_ids.index(d) if d in baseline_ids else -1)}
        relevant = {d for d,v in qrels.items() if v>0}
        labels.append(dict(query_id=q, split=split, candidate_id=candidate['doc_id'], removed_candidate_id=removed,
            original_rrf_rank=int(candidate['rrf_rank']), budget_k=20, baseline_ndcg_at_10=baseline,
            swapped_ndcg_at_10=value, utility=delta, utility_sign=signed(delta),
            candidate_judgment_status=judgment(candidate['doc_id'],qrels), removed_candidate_judgment_status=judgment(removed,qrels)))
        audits.append(dict(query_id=q, candidate_id=candidate['doc_id'], utility_sign=signed(delta),
            known_positives_in_qrels=len(relevant), known_positives_in_pool=len(relevant & set(original_ids)),
            baseline_top10_judged=sum(d in qrels for d in baseline_ids), swapped_top10_judged=sum(d in qrels for d in ids),
            membership_changed_count=len(affected), affected_membership_judged=sum(d in qrels for d in affected),
            position_changed_count=len(changed_positions), affected_positions_judged=sum(d in qrels for d in changed_positions),
            relevant_entering=len((set(ids)-set(baseline_ids)) & relevant),
            relevant_leaving=len((set(baseline_ids)-set(ids)) & relevant),
            relevant_position_changes=len(changed_positions & relevant)))
    require(tuple(r['doc_id'] for r in pool) == original_ids, 'Sequential swap contamination')
    return labels, audits


def quantile(values: list[float], p: float) -> float:
    """Linear interpolated empirical percentile, shared by summaries and CI."""
    x=sorted(values)
    require(bool(x), 'Empty quantile')
    index=(len(x)-1)*p
    lower=math.floor(index)
    return x[lower]+(x[math.ceil(index)]-x[lower])*(index-lower)


def summary(values: list[float]) -> dict[str, Any]:
    """Return frozen descriptive moments and quantiles without model fitting."""
    return dict(count=len(values),mean=statistics.mean(values),median=statistics.median(values),
        std_population=statistics.pstdev(values), minimum=min(values),q01=quantile(values,.01),
        q05=quantile(values,.05),q25=quantile(values,.25),q75=quantile(values,.75),
        q95=quantile(values,.95),q99=quantile(values,.99),maximum=max(values))


class Telemetry:
    """Measure process CPU/wall time and sample peak RSS at 10 ms intervals."""
    def __init__(self) -> None:
        self.wall=time.perf_counter()
        self.cpu=time.process_time()
        self.peak=0
        self.stop=threading.Event()
        try:
            import psutil
            self.process=psutil.Process()
            self.thread=threading.Thread(target=self._sample,daemon=True)
            self.thread.start()
        except ImportError:
            self.process=None

    def _sample(self) -> None:
        while not self.stop.is_set():
            self.peak=max(self.peak,self.process.memory_info().rss)
            self.stop.wait(.01)

    def finish(self) -> dict[str, Any]:
        """Stop monitoring and report sampled RSS, not exact OS high-water mark."""
        self.stop.set()
        if self.process is not None:
            self.thread.join()
        return {'wall_seconds':time.perf_counter()-self.wall,'cpu_seconds':time.process_time()-self.cpu,
                'peak_sampled_rss_bytes':self.peak or None,'rss_sampling_interval_seconds':.01,
                'python_executable':sys.executable,'project_metric_source':metrics.__file__,
                'ranking_source':historical.__file__}


def stage_manifest(stage: str, telemetry: Telemetry, inputs: list[Path]) -> None:
    """Record exact stage code/config/input/output fingerprints and resources."""
    directory=OUT/stage
    write_json(directory/'manifest.json',{'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'resources':telemetry.finish(),'config':fingerprint(CONFIG_PATH),
        'protocol':fingerprint(BASE/'docs/2c_research_protocol.md'),
        'source':{str(p.relative_to(BASE)):fingerprint(p) for p in sorted(list((BASE/'scripts').glob('*.py'))+list((BASE/'tests').glob('*.py'))+[BASE/'README.md'])},
        'inputs':[fingerprint(p) for p in inputs],
        'outputs':[fingerprint(p) for p in sorted(directory.rglob('*')) if p.is_file() and p.name!='manifest.json']})
