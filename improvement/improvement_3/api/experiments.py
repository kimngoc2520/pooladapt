"""Read-only approved aggregate catalog. Empty until owner review supplies data."""
from __future__ import annotations

from typing import Any

CATALOG: tuple[dict[str, Any], ...] = ()


def research_snapshot(store: Any = None) -> dict[str, Any]:
    """Read the small new campaign snapshot without changing frozen F5/F6 evidence."""
    import json
    import os
    from pathlib import Path
    try:
        if store is not None and hasattr(store,'research'):
            value = store.research()
        else:
            path = Path(__file__).resolve().parents[3]/'results/improvement_3/f76.json'
            value = json.loads(path.read_text(encoding='utf-8')) if path.stat().st_size<512*1024 else {}
        research = value.get('research',{})
        if research.get('source_revision') != os.environ.get('POOLADAPT_SOURCE_SHA256'):
            if not os.environ.get('POOLADAPT_SOURCE_SHA256'):
                return {'calibration':{'status':'Incompatible Runtime','datasets':{}}} if research else {}
            # This endpoint is a historical research catalog, never execution
            # authorization. Keep immutable measurements and their original pins;
            # explicitly decline to certify a different deployed runtime.
            if research:
                research = dict(research, calibration=dict(research['calibration'],
                    runtime_compatibility='Historical calibration only. Current source differs; no current-runtime SLO certification or recalibration.',
                    current_source_revision=os.environ.get('POOLADAPT_SOURCE_SHA256')))
        return research
    except (OSError,ValueError,TypeError):
        return {}


def sage_calibration() -> dict[str, Any]:
    """Read compact physical evidence only; never launch a cloud request or model."""
    import json
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    current = research_snapshot()
    if current.get('calibration'):
        return current['calibration']
    path = Path('/runtime/f75_profile.json') if os.environ.get('MODAL_TASK_ID') else root/'results/improvement_3/f75/profile.json'
    try:
        if path.stat().st_size > 256*1024:
            raise ValueError('PROFILE_TOO_LARGE')
        value = json.loads(path.read_text(encoding='utf-8'))
        if value['schema_version'] != 'f75-pilot-v1':
            raise ValueError('PROFILE_SCHEMA')
        expected = os.environ.get('POOLADAPT_SOURCE_SHA256')
        if expected and value['source_revision'] != expected:
            return {'status': 'Incompatible Runtime', 'datasets': {}}
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return {'status': 'Pending Calibration', 'datasets': {}}


def statistical_evidence() -> list[dict[str, Any]]:
    """Read only allowlisted, hash-verified aggregate CSVs; never open query data."""
    import csv
    import hashlib
    import io
    import json
    import math
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    records: list[dict[str, Any]] = []
    sources = (
        ('F6', 'results/improvement_3/f6', 'statistical_results.csv'),
        ('F5', 'results/pooladapt_router/fiqa/f5/final', 'statistical_results.csv'),
        ('F5 ablation', 'results/pooladapt_router/fiqa/f5/final', 'ablation_diagnostics.csv'),
    )
    for protocol, folder, name in sources:
        try:
            manifest_path = root / folder / 'manifest.json'
            path = root / folder / name
            if manifest_path.stat().st_size > 1024 * 1024 or path.stat().st_size > 512 * 1024:
                continue
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if manifest.get('status') != 'COMPLETE':
                continue
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != manifest['outputs'][f'{folder}/{name}']['sha256']:
                continue
            for row in csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))):
                if row.get('dataset') not in ('scifact', 'fiqa'):
                    continue
                if protocol == 'F5 ablation' and row.get('kind') != 'PRESPECIFIED_ABLATION':
                    continue
                numbers = {key: float(row[key]) for key in ('n', 'difference', 'ci95_low', 'ci95_high', 'holm_p', 'family_size')}
                if not all(math.isfinite(v) for v in numbers.values()):
                    continue
                records.append({**numbers, 'protocol': protocol, 'dataset': row['dataset'],
                    'split': 'DEV' if row['dataset'] == 'fiqa' else 'VALIDATION',
                    'family': row['family'], 'method': row.get('left', row.get('method', '')),
                    'baseline': row.get('right', row.get('baseline', '')), 'metric': row['metric'],
                    'artifact_id': f'{folder}/{name}', 'sha256': hashlib.sha256(payload).hexdigest()})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return records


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
