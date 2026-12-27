"""Independent raw quality, logical cost, reward and masked soft-target helpers."""
from __future__ import annotations
import numpy as np
from .io import require


def reward(quality: np.ndarray, costs: np.ndarray, penalty: float) -> np.ndarray:
    """Return Q-lambda*C; signed nonpositive rewards remain valid."""
    require(quality.ndim==2 and costs.shape==(quality.shape[1],) and np.isfinite(quality).all()
            and np.isfinite(costs).all() and np.all((costs>=0)&(costs<=1))
            and np.isfinite(penalty) and penalty>=0, 'Invalid reward inputs')
    return quality-penalty*costs


def soft_targets(values: np.ndarray, mask: np.ndarray, temperature: float = .1) -> np.ndarray:
    """Stable row-wise softmax with infeasible actions assigned exactly zero."""
    require(values.ndim==2 and mask.shape==(values.shape[1],) and mask.dtype==bool and mask.any()
            and np.isfinite(values).all() and np.isfinite(temperature) and temperature>0, 'Invalid softmax inputs')
    logits=np.where(mask[None,:],values/temperature,-np.inf)
    weights=np.exp(logits-logits.max(axis=1,keepdims=True))
    return weights/weights.sum(axis=1,keepdims=True)
