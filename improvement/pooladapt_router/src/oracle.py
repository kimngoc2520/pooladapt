"""Observed-outcome upper bounds, paired bootstrap and shared-cost LP bounds."""
from __future__ import annotations
from typing import Any
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from .io import require


def winners(values: np.ndarray, costs: np.ndarray, feasible: np.ndarray) -> np.ndarray:
    """Exact ties favor lower logical cost then numeric stable action order."""
    require(values.ndim==2 and costs.shape==feasible.shape==(values.shape[1],)
            and feasible.dtype==bool and feasible.any() and np.isfinite(values).all(), 'Invalid Oracle inputs')
    order=sorted(np.flatnonzero(feasible),key=lambda i:(costs[i],i))
    return np.asarray(order)[np.argmax(values[:,order],axis=1)]


def matched_cost(quality: np.ndarray, costs: np.ndarray, feasible: np.ndarray, ceiling: float) -> dict[str,float]:
    """Fractional per-query action mixtures under a common mean CE cost ceiling."""
    ix=np.flatnonzero(feasible); q=quality[:,ix]; n,m=q.shape
    # Sparse query sum constraints avoid a dense 647 x6470 array.
    equal=csr_matrix((np.ones(n*m),(np.repeat(np.arange(n),m),np.arange(n*m))),shape=(n,n*m))
    cost=np.tile(costs[ix],n)
    fit=linprog(-q.ravel()/n,A_ub=csr_matrix(cost[None,:]/n),b_ub=[ceiling],
                A_eq=equal,b_eq=np.ones(n),bounds=(0,1),method='highs',options={'dual_feasibility_tolerance':1e-9})
    require(fit.success, 'Matched-cost LP failed: '+fit.message)
    require(float(cost@fit.x/n)<=ceiling+1e-7,'LP exceeds cost ceiling')
    return dict(quality=float(-fit.fun),mean_pairs=float(cost@fit.x/n*100),
                fractional_variables=int(np.sum((fit.x>1e-7)&(fit.x<1-1e-7))))


def bootstrap(quality: np.ndarray, costs: np.ndarray, config: dict[str,Any]) -> list[dict[str,Any]]:
    """10,000 paired query resamples; best-static choice is recomputed each time."""
    n=quality.shape[0]; rng=np.random.default_rng(config['bootstrap']['seed'])
    descriptions=[]; specifications=[]
    for k in (10,20,50):
        ix=np.array([1,4,7])+(0 if k==10 else 1 if k==20 else 2)
        q=quality[:,ix]; descriptions.append(('same_budget',k,'',float(q.max(axis=1).mean()-q.mean(axis=0).max())))
        specifications.append(('same',q,None,None))
    for cap in config['budget_caps']:
        for penalty in config['lambda_grid']:
            r=quality-penalty*costs; feasible=costs*100<=cap
            win=winners(r,costs,feasible); observed=r[np.arange(n),win]
            prefix=feasible & (np.arange(len(costs))<4); bw=winners(r,costs,prefix)
            descriptions.append(('oracle_minus_refitted_static_reward',cap,penalty,float(observed.mean()-r[:,feasible].mean(axis=0).max())))
            specifications.append(('same',r[:,feasible],observed,None))
            descriptions.append(('joint_minus_budget_reward',cap,penalty,float(np.mean(observed-r[np.arange(n),bw]))))
            specifications.append(('paired',observed-r[np.arange(n),bw],None,None))
            # Cost/quality differences at fixed cap are explicitly unmatched-cost diagnostics.
            descriptions.append(('joint_minus_budget_quality_unmatched',cap,penalty,float(np.mean(quality[np.arange(n),win]-quality[np.arange(n),bw]))))
            specifications.append(('paired',quality[np.arange(n),win]-quality[np.arange(n),bw],None,None))
    b=config['bootstrap']['resamples']; samples=np.empty((b,len(specifications)))
    for start in range(0,b,250):
        count=min(250,b-start)
        counts=np.zeros((count,n),dtype=float)
        draws=rng.integers(0,n,size=(count,n))
        for i in range(count):
            counts[i]=np.bincount(draws[i],minlength=n)/n
        for j,(kind,values,oracle,_) in enumerate(specifications):
            if kind=='paired':
                samples[start:start+count,j]=counts@values
            else:
                means=counts@values
                best=values.max(axis=1) if oracle is None else oracle
                samples[start:start+count,j]=counts@best-means.max(axis=1)
    intervals=np.quantile(samples,[.025,.975],axis=0)
    return [dict(comparison=name,budget=cap,penalty=penalty,point=point,
                 ci95_low=float(intervals[0,j]),ci95_high=float(intervals[1,j]),
                 resamples=b,seed=config['bootstrap']['seed'],unit='paired TRAIN query',
                 static_refit=name in {'same_budget','oracle_minus_refitted_static_reward'})
            for j,(name,cap,penalty,point) in enumerate(descriptions)]
