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
