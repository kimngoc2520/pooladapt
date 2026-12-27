"""Atomic conservative request ledger with monotonic cooperative deadlines."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from .fallback import EngineError
from .state import EngineConfig


class BudgetManager:
    """Own all counters; dispatch is charged before an uncancellable model call."""

    def __init__(self, config: EngineConfig, clock: Callable[[], float] = time.perf_counter) -> None:
        self.config, self.clock = config, clock
        self.started = clock()
        self.deadline = self.started + config.duration_ms / 1000
        self.logical = self.attempts = self.successful = self.uncertain = self.cache_hits = 0
        self.iterations = self.actions = 0
        self.unique: set[str] = set()
        self._lock = threading.RLock()

    def remaining_seconds(self) -> float:
        """A cooperative deadline never implies cancellation of in-flight work."""
        return max(0.0, self.deadline - self.clock())

    def check_deadline(self) -> None:
        if self.clock() >= self.deadline:
            raise EngineError("DEADLINE_EXCEEDED")

    def begin_action(self, *, retrieval: bool = False) -> None:
        """Reject an action/iteration before invoking any component."""
        with self._lock:
            self.check_deadline()
            if self.actions >= self.config.policy_actions:
                raise EngineError("ACTION_LIMIT")
            if retrieval and self.iterations >= self.config.retrieval_iterations:
                raise EngineError("ITERATION_LIMIT")
            self.actions += 1
            if retrieval:
                self.iterations += 1

    def admit_pairs(self, keys: Sequence[str], missing: int) -> None:
        """Atomically charge full logical K, unique keys, hits and attempted misses."""
        with self._lock:
            self.check_deadline()
            if len(keys) != len(set(keys)) or not 0 <= missing <= len(keys):
                raise EngineError("INVALID_SELECTION")
            if self.logical + len(keys) > self.config.logical_ce_pairs:
                raise EngineError("LOGICAL_BUDGET_EXHAUSTED")
            if self.attempts + missing > self.config.ce_attempt_pairs:
                raise EngineError("CE_BUDGET_EXHAUSTED")
            self.logical += len(keys)
            self.attempts += missing
            self.unique.update(keys)
            self.cache_hits += len(keys) - missing

    def finish_pairs(self, count: int, *, success: bool) -> None:
        """Never refund failed or uncertain dispatched work."""
        with self._lock:
            if success:
                self.successful += count
            else:
                self.uncertain += count

    def snapshot(self) -> dict[str, Any]:
        """Produce the unchanged AG1 budget schema; extended counters stay in state."""
        with self._lock:
            return {"logical_limit": self.config.logical_ce_pairs, "logical_spent": self.logical,
                    "logical_reserved": 0, "logical_remaining": self.config.logical_ce_pairs - self.logical,
                    "ce_attempt_limit": self.config.ce_attempt_pairs, "ce_attempts_dispatched": self.attempts,
                    "ce_attempts_reserved": 0, "ce_attempts_remaining": self.config.ce_attempt_pairs - self.attempts,
                    "unique_pairs": len(self.unique), "successful_pairs": self.successful, "uncertain_pairs": self.uncertain,
                    "retrieval_iterations": self.iterations, "retrieval_iteration_limit": self.config.retrieval_iterations,
                    "policy_actions": self.actions, "llm_calls": 0, "llm_tokens_reserved": 0,
                    "remaining_duration_ms": self.remaining_seconds() * 1000}
