"""Read-only approved aggregate catalog. Empty until owner review supplies data."""
from __future__ import annotations

from typing import Any

CATALOG: tuple[dict[str, Any], ...] = ()


def pareto(points: list[dict[str, float]]) -> list[bool]:
    """Maximize quality and minimize cost; preserve identical nondominated ties."""
    import math
    if any(not math.isfinite(p[key]) or p[key] < 0 for p in points for key in ('cost', 'quality')):
        raise ValueError('Invalid operating point')
    return [not any(q['cost'] <= p['cost'] and q['quality'] >= p['quality']
                    and (q['cost'] < p['cost'] or q['quality'] > p['quality'])
                    for q in points) for p in points]


def f6_catalog() -> list[dict[str, Any]]:
    """Load only checksum-verified sanitized, explicitly exploratory F6 data.

    A deployment without local F6 artifacts exposes an empty catalog; no compute.
    """
    import hashlib
    import json
    from pathlib import Path
    folder=Path(__file__).resolve().parents[3]/'results/improvement_3/f6'
    manifest=folder/'manifest.json';payload=folder/'dashboard_aggregates.json'
    if not manifest.is_file() or not payload.is_file():return []
    try:
        if manifest.stat().st_size>8*1024*1024 or payload.stat().st_size>1024*1024:return []
        meta=json.loads(manifest.read_text(encoding='utf-8'))
        if meta.get('status')!='COMPLETE':return []
        expected=meta['outputs']['results/improvement_3/f6/dashboard_aggregates.json']['sha256']
        raw=payload.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:return []
        rows=json.loads(raw)
        required={'id','dataset','split','sample_count','method','quality','cost','provenance'}
        if not isinstance(rows,list) or len(rows)>100:return []
        forbidden=('query','qrel','text','credential','secret','document')
        def sanitized(value):
            if isinstance(value,dict):return all(not any(t in key.lower() for t in forbidden) and sanitized(v) for key,v in value.items())
            if isinstance(value,list):return all(sanitized(v) for v in value)
            return True
        if not sanitized(rows):return []
        if any(not required<=row.keys() or row['split'] not in ('DEV','VALIDATION') or row['provenance']['approval_status']!='exploratory_authorized' for row in rows):return []
        # Decorate a copy in memory; frozen aggregate files and method IDs remain unchanged.
        for row in rows:
            if row['method'].startswith('pace_'):
                row['display_name'] = 'PACE-adapted (PACE-EF)'
                row['strategy_id'] = 'PACE_EF'
        return rows
    except (OSError,ValueError,KeyError,TypeError):return []
