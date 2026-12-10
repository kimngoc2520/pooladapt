"""Server-owned, preinitialized corpus resources; no client-selected filesystem paths."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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

    def close(self) -> None:
        """Release this registry's references at controlled application shutdown."""
        self.corpora.clear()
