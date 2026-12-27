"""Server-owned, preinitialized corpus resources; no client-selected filesystem paths."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
from pathlib import Path
import threading

from ..agent.evidence import ObservableEvidenceEvaluator
from ..adapters.generator import AnswerGenerator


@dataclass
class CorpusResources:
    """Factory-owned live resources reused across requests, never rebuilt by /query.

    Hydrate dense vectors from a verified cache before registration. No generic
    loader is provided that might silently re-embed a corpus on a cache miss.
    The process-wide admission limit is one, protecting dense/CE shared models.
    """
    retriever: Any
    reranker: Any
    evaluator: Any = field(default_factory=ObservableEvidenceEvaluator)
    models: dict[str, Any] | None = None
    generator: AnswerGenerator | None = None
    record_kind: str = 'measured'
    reformulations: Any = None
    compute_rates: Any = None


@dataclass(frozen=True)
class ServiceLimits:
    """Local engineering caps; no tuned research thresholds or hard cancellation."""
    fixed_k: int = 10
    logical_ce_pairs: int = 100
    ce_attempt_pairs: int = 100
    retrieval_iterations: int = 2
    selection_rounds: int = 5
    duration_ms: int = 30000
    policy_actions: int = 20
    full_fallback_enabled: bool = False
    external_generation_authorized: bool = False

    def __post_init__(self) -> None:
        from ..agent.state import EngineConfig
        EngineConfig(fixed_k=self.fixed_k, logical_ce_pairs=self.logical_ce_pairs, ce_attempt_pairs=self.ce_attempt_pairs,
                     retrieval_iterations=self.retrieval_iterations, selection_rounds=self.selection_rounds,
                     duration_ms=self.duration_ms, policy_actions=self.policy_actions)


@dataclass
class ResourceRegistry:
    """Explicit owner-injected registry; empty is healthy but not query-ready."""
    corpora: dict[str, CorpusResources] = field(default_factory=dict)
    registrations: dict[str, Any] = field(default_factory=dict)
    admission: Any = field(default_factory=lambda: threading.BoundedSemaphore(1),repr=False)

    @property
    def shared_roots(self) -> tuple[Path, ...]:
        """Source roots protected from owned runtime storage writes."""
        return tuple(root for factory in self.registrations.values() for root in factory.spec.shared_roots)

    def register(self, corpus_id: str, factory: Any) -> None:
        """Declare a lazy owner factory; registration never initializes it."""
        if corpus_id in self.registrations or corpus_id in self.corpora or corpus_id != factory.spec.dataset:
            raise ValueError('DUPLICATE_OR_FOREIGN_CORPUS_REGISTRATION')
        self.registrations[corpus_id] = factory

    def resource_readiness(self) -> dict[str, Any]:
        """Distinguish declarations, initialized objects and operational admission."""
        result = {name:factory.readiness() for name,factory in self.registrations.items()}
        for name in self.corpora:
            result.setdefault(name,{'registered':True,'initialized':True,'operational':True,
                'state':'operational','reason_codes':[],'supported_strategies':['S0','S1','S3'],
                'unavailable_strategies':['S2','S4']})
        return result

    def initialize(self, corpus_id: str) -> CorpusResources:
        """Explicit owner-only startup work sharing the service admission slot."""
        if not self.admission.acquire(blocking=False):
            raise ValueError('ADMISSION_LIMIT')
        try:
            return self.registrations[corpus_id].initialize()
        finally:
            self.admission.release()

    def activate(self, corpus_id: str, probe: Callable[[CorpusResources], bool]) -> bool:
        """Admit only after an explicit authorized owner operational check.

        No HTTP route calls this method. A real probe belongs to AG5.3B;
        AG5.3A exercises this transition with authored fixtures only.
        """
        if not self.admission.acquire(blocking=False):
            raise ValueError('ADMISSION_LIMIT')
        try:
            factory = self.registrations[corpus_id]
            if factory.resource is None:
                raise ValueError('RESOURCE_NOT_INITIALIZED')
            if factory.state == 'operational':
                return True
            try:
                accepted = probe(factory.resource) is True
            except Exception:
                accepted = False
            if not accepted:
                factory.reason = 'OPERATIONAL_PROBE_FAILED'
                return False
            factory.state = 'operational';factory.reason = None
            self.corpora[corpus_id] = factory.resource
            return True
        finally:
            self.admission.release()

    def close(self) -> None:
        """Release this registry's references at controlled application shutdown."""
        self.corpora.clear()
        for factory in self.registrations.values():
            factory.resource = None
            factory.state = 'closed'
        self.registrations.clear()
