"""Paired conditional OOF inference; four prespecified Holm comparisons."""
from __future__ import annotations
from typing import Any
import numpy as np
from .io import require


def holm(pvalues: list[float]) -> list[float]:
    """Return monotone Holm family-wise adjusted p-values in original order."""
    order=np.argsort(pvalues,kind='stable'); result=np.empty(len(pvalues)); previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,(len(pvalues)-rank)*pvalues[i]); result[i]=min(1.,previous)
    return result.tolist()


def paired_statistics(comparisons: list[dict[str,Any]],seed: int = 5401,draws: int = 10000) -> list[dict[str,Any]]:
    """Bootstrap saved query differences and paired sign-randomization tests."""
    values=np.column_stack([r['difference'] for r in comparisons]); n,m=values.shape
    require(np.isfinite(values).all(),'Nonfinite comparison')
    rng=np.random.default_rng(seed); boot=np.empty((draws,m)); exceed=np.zeros(m,dtype=int)
    observed=values.mean(axis=0)
    for start in range(0,draws,250):
        k=min(250,draws-start); ix=rng.integers(0,n,size=(k,n)); counts=np.zeros((k,n))
        for i in range(k): counts[i]=np.bincount(ix[i],minlength=n)/n
        boot[start:start+k]=counts@values
    # Separate deterministic stream prevents changing bootstrap count from changing tests.
    rng=np.random.default_rng(seed)
    for start in range(0,draws,250):
        k=min(250,draws-start); signs=rng.choice(np.array([-1.,1.]),size=(k,n))
        null=signs@values/n
        exceed+=np.sum(abs(null)>=abs(observed)-1e-15,axis=0)
    ci=np.quantile(boot,[.025,.975],axis=0)
    result=[]
    for j,r in enumerate(comparisons):
        result.append(dict(comparison=r['id'],phase=r['phase'],metric=r['metric'],method=r['method'],baseline=r['baseline'],
            primary=r.get('primary',False),difference=float(observed[j]),ci95_low=float(ci[0,j]),ci95_high=float(ci[1,j]),
            raw_p=float((exceed[j]+1)/(draws+1)),holm_p='',bootstrap_draws=draws,randomization_draws=draws,seed=seed,
            positive_point=bool(observed[j]>0),ci_excludes_zero=bool(ci[0,j]>0 or ci[1,j]<0),
            reaches_quality_delta=bool(observed[j]>=.005) if r['metric']=='ndcg_at_10' else '',
            ci_supports_quality_delta=bool(ci[0,j]>.005) if r['metric']=='ndcg_at_10' else '',
            limitation='conditional on saved OOF fits; overlapping fold training; exploratory'))
    primary=[i for i,r in enumerate(result) if r['primary']]
    require(len(primary)==4,'Exactly four primary comparisons required')
    adjusted=holm([result[i]['raw_p'] for i in primary])
    for i,p in zip(primary,adjusted): result[i]['holm_p']=p
    return result


def recovery(router: float,baseline: float,oracle: float) -> float | None:
    """Preserve negative recovery; undefined if there is no positive headroom."""
    return (router-baseline)/(oracle-baseline) if oracle-baseline>1e-12 else None


def cost_mixture(cost: float,knots: list[float] | None = None) -> tuple[float,float,float]:
    """Adjacent fixed costs; weights use realized mean cost, never query outcomes."""
    knots=knots or [0,10,20,50]
    require(np.isfinite(cost) and knots[0]-1e-12<=cost<=knots[-1]+1e-12,'Cost outside mixture domain')
    for left,right in zip(knots,knots[1:]):
        if cost<=right+1e-12:
            return left,right,(cost-left)/(right-left)
    return knots[-1],knots[-1],0.
