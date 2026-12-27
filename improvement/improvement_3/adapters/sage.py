"""Opt-in SAGE-adapted SLO gate; no artifact loading, training or live enablement.

The learned preference comes from the historical baseline. Feasibility masking
and zero-CE abstention are engineering adaptations, not original-paper claims.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence, Any

import numpy as np
from src.baselines.sage_slo import BUDGET_GRID, calibrated_logits, select_sage_slo


@dataclass(frozen=True)
class LatencyProfile:
    """Physical warm-model, cold-CE-cache estimates for one exact environment.

    Identity must pin hardware, models/revisions, preprocessing, batch size,
    concurrency, dataset and source revision. The caller supplies the expected
    identity from its verified runtime, never from this profile itself.
    """
    identity: Mapping[str, str]
    ce_p95_ms: Mapping[int, float]
    samples: Mapping[int, int]
    provenance: str
    synthetic: bool = False
    timing_kind: str = 'physical_warm_model_cold_ce_cache'

    def compatible(self, expected: Mapping[str, str], fixture: bool) -> bool:
        """Reject replay, mixed environments and incomplete/nonfinite profiles."""
        required = {'hardware', 'model_revision', 'preprocessing', 'batch_size',
                    'concurrency', 'dataset', 'source_revision', 'platform',
                    'runtime', 'precision', 'model_id'}
        return (required <= self.identity.keys() and dict(self.identity) == dict(expected)
                and all(isinstance(v, str) and bool(v) for v in self.identity.values())
                and bool(self.provenance) and (fixture or not self.synthetic)
                and self.timing_kind == 'physical_warm_model_cold_ce_cache'
                and set(self.ce_p95_ms) == set(BUDGET_GRID)
                and set(self.samples) == set(BUDGET_GRID)
                and all(type(k) is int for k in self.ce_p95_ms)
                and all(type(v) in (int, float) and math.isfinite(v) and v > 0
                        for v in self.ce_p95_ms.values())
                and all(type(v) is int and v >= 20 for v in self.samples.values())
                and all(self.ce_p95_ms[a] <= self.ce_p95_ms[b]
                        for a, b in zip(BUDGET_GRID, BUDGET_GRID[1:])))


@dataclass(frozen=True)
class SLOConfig:
    """Explicit service SLO and post-CE reserve; neither has a live default."""
    slo_ms: float
    reserve_ms: float
    temperature: float = 1.0
    budget_bias_lambda: float = 0.0

    def __post_init__(self) -> None:
        if (any(type(v) not in (int, float) or not math.isfinite(v)
                for v in (self.slo_ms, self.reserve_ms, self.temperature, self.budget_bias_lambda))
                or self.slo_ms <= 0 or self.reserve_ms < 0 or self.temperature <= 0):
            raise ValueError('INVALID_SLO_CONFIGURATION')


@dataclass(frozen=True)
class SageDecision:
    """Sanitized decision trace. Budget zero means abstain without CE dispatch."""
    budget: int
    reason: str
    remaining_ms: float | None
    feasible_budgets: tuple[int, ...] = ()
    profile_provenance: str | None = None


class SageSLOAdapter:
    """Executable dependency-injected adapter, unavailable in the live registry.

    Call decide immediately before dispatch with monotonic elapsed/deadline
    telemetry including queue time. The existing ledger must check the deadline
    again and charge attempts before CE; estimates never guarantee cancellation.
    """
    def __init__(self, config: SLOConfig, profile: LatencyProfile | None,
                 expected_identity: Mapping[str, str], *, fixture_mode: bool = False) -> None:
        self.config, self.profile = config, profile
        self.expected_identity = dict(expected_identity)
        self.fixture_mode = fixture_mode

    def decide(self, logits: Sequence[float] | None, *, elapsed_ms: float | None,
               deadline_remaining_ms: float | None, logical_remaining: int,
               attempts_remaining: int, pool_size: int) -> SageDecision:
        """Maximize calibrated preference over feasible K; ties favor smaller K."""
        telemetry = (elapsed_ms, deadline_remaining_ms)
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in telemetry):
            return SageDecision(0, 'INVALID_OR_MISSING_TELEMETRY', None)
        remaining = min(self.config.slo_ms - elapsed_ms, deadline_remaining_ms)
        if remaining <= 0:
            return SageDecision(0, 'DEADLINE_EXCEEDED', max(0., remaining))
        if any(type(v) is not int or v < 0 for v in (logical_remaining, attempts_remaining, pool_size)):
            return SageDecision(0, 'INVALID_BUDGET_TELEMETRY', remaining)
        if self.profile is None:
            return SageDecision(0, 'LATENCY_PROFILE_MISSING', remaining)
        if not self.profile.compatible(self.expected_identity, self.fixture_mode):
            return SageDecision(0, 'LATENCY_PROFILE_INCOMPATIBLE', remaining)
        if logits is None:
            return SageDecision(0, 'POLICY_UNAVAILABLE', remaining)
        try:
            scores = calibrated_logits(logits, self.config.temperature, self.config.budget_bias_lambda)
        except (TypeError, ValueError, OverflowError):
            return SageDecision(0, 'INVALID_POLICY_OUTPUT', remaining)
        if not np.isfinite(scores).all():
            return SageDecision(0, 'INVALID_POLICY_OUTPUT', remaining)
        feasible = tuple(k for k in BUDGET_GRID
                         if k <= min(logical_remaining, attempts_remaining, pool_size)
                         and self.profile.ce_p95_ms[k] + self.config.reserve_ms <= remaining)
        if not feasible:
            return SageDecision(0, 'NO_FEASIBLE_BUDGET', remaining, (), self.profile.provenance)
        k = max(feasible, key=lambda k: (scores[BUDGET_GRID.index(k)], -k))
        preferred = BUDGET_GRID[int(np.argmax(scores))]
        return SageDecision(k, 'POLICY_FEASIBLE' if k == preferred else 'POLICY_FEASIBILITY_MASKED',
                            remaining, feasible, self.profile.provenance)

    @staticmethod
    def select(pool: Sequence[dict[str, Any]], decision: SageDecision) -> list[dict[str, Any]]:
        """Reuse frozen RRF-prefix behavior; reject short, duplicate or unsorted pools."""
        if decision.budget == 0:
            return []
        if (decision.budget not in BUDGET_GRID or decision.budget > len(pool)
                or len({row['id'] for row in pool}) != len(pool)
                or [row['rank'] for row in pool] != list(range(1, len(pool) + 1))):
            raise ValueError('INVALID_SAGE_POOL')
        return select_sage_slo(pool, decision.budget)

    def record(self, decision: SageDecision, *, ce_allowance: int,
               observed_ms: float | None = None, actual_pairs: int | None = None) -> dict[str, Any]:
        """Record a decision separately from optional physical validation outcomes.

        Missing observations remain null. A zero-CE fallback is not counted as
        successful neural SLO attainment. Timing replay callers must leave the
        physical fields absent rather than substitute predicted durations.
        """
        if (type(ce_allowance) is not int or ce_allowance < 0
                or observed_ms is not None and (type(observed_ms) not in (int,float)
                    or not math.isfinite(observed_ms) or observed_ms < 0)
                or actual_pairs is not None and (type(actual_pairs) is not int or actual_pairs < 0)):
            raise ValueError('INVALID_SAGE_OBSERVATION')
        predicted = self.profile.ce_p95_ms.get(decision.budget) if self.profile and decision.budget else None
        return dict(selected_k=decision.budget, predicted_latency_ms=predicted,
            observed_latency_ms=observed_ms, remaining_ms=decision.remaining_ms,
            reserve_ms=self.config.reserve_ms, ce_allowance=ce_allowance,
            decision_reason=decision.reason, fallback_reason=decision.reason if decision.budget == 0 else None,
            slo_violation=(observed_ms+self.config.reserve_ms > decision.remaining_ms
                if observed_ms is not None and decision.remaining_ms is not None and decision.budget else None),
            budget_violation=actual_pairs > ce_allowance if actual_pairs is not None else None)
