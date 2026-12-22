"""Feature-only lightweight regressors and deterministic routing decisions."""
from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.linear_model import Ridge
from .io import require


class FoldPreprocessor:
    """Median imputation and standardization learned from training rows only."""
    def fit(self,x: np.ndarray) -> 'FoldPreprocessor':
        require(x.ndim==2 and len(x)>0 and not np.isinf(x).any(),'Preprocessing schema')
        self.median_=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T])
        clean=np.where(np.isnan(x),self.median_,x)
        self.mean_=clean.mean(axis=0); self.scale_=clean.std(axis=0)
        self.scale_[self.scale_==0]=1
        self.n_samples_seen_=len(x)
        return self

    def transform(self,x: np.ndarray) -> np.ndarray:
        """Apply a fitted state without updating any learned statistics."""
        require(x.ndim==2 and x.shape[1]==len(self.median_) and not np.isinf(x).any(),'Transform schema')
        return (np.where(np.isnan(x),self.median_,x)-self.mean_)/self.scale_


class QualityRegressor:
    """Multi-output Ridge or explicitly optional per-output LightGBM."""
    def __init__(self,alpha: float = 1.,family: str = 'ridge',seed: int = 5401) -> None:
        self.alpha=alpha; self.family=family; self.seed=seed

    def fit(self,x: np.ndarray,y: np.ndarray) -> 'QualityRegressor':
        """Fit preprocessing and every target using only supplied training rows."""
        self.preprocessor=FoldPreprocessor().fit(x); z=self.preprocessor.transform(x)
        if self.family=='ridge':
            self.model=Ridge(alpha=self.alpha,solver='svd').fit(z,y)
        else:
            from lightgbm import LGBMRegressor
            self.model=[LGBMRegressor(n_estimators=80,max_depth=2,num_leaves=4,min_child_samples=30,
                learning_rate=.04,reg_lambda=2.,reg_alpha=.1,n_jobs=1,random_state=self.seed,
                deterministic=True,force_col_wise=True,verbosity=-1).fit(z,y[:,j]) for j in range(y.shape[1])]
        return self

    def predict(self,x: np.ndarray) -> np.ndarray:
        """Predict action qualities from features only; no outcomes are accepted."""
        z=self.preprocessor.transform(x)
        return self.model.predict(z) if self.family=='ridge' else np.column_stack([m.predict(z) for m in self.model])


def decisions(scores: np.ndarray,action_indices: list[int],costs: np.ndarray,cap: int,penalty: float,
              score_kind: str = 'quality') -> np.ndarray:
    """Mask costs; quality predictions get one penalty, logits do not get a second."""
    require(scores.ndim==2 and scores.shape[1]==len(action_indices) and np.isfinite(scores).all(),'Decision schema')
    require(score_kind in {'quality','relative_gain','routing_logit'},'Unknown score semantics')
    values=scores-penalty*costs[np.array(action_indices)]/100 if score_kind=='quality' else scores
    feasible=[j for j,a in enumerate(action_indices) if costs[a]<=cap]
    require(bool(feasible),'Empty budget mask')
    ordered=sorted(feasible,key=lambda j:(costs[action_indices[j]],action_indices[j]))
    return np.asarray(action_indices)[np.array(ordered)[np.argmax(values[:,ordered],axis=1)]]
