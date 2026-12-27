"""Request-local state; raw query/passages remain outside persisted traces."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .actions import BUDGET_GRID, Phase
from .fallback import EngineError


def digest(value: Any) -> str:
    """Hash exact JSON identities; do not normalize query whitespace."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class EngineConfig:
    """Explicit engineering settings, not tuned performance thresholds."""
    fixed_k: int = 20
    logical_ce_pairs: int = 100
    ce_attempt_pairs: int = 100
    retrieval_iterations: int = 2
    policy_actions: int = 12
    duration_ms: float = 30000
    context_top_k: int = 10
    retry_enabled: bool = False
    skip_enabled: bool = False
    deadline_mode: str = "cooperative"
    incremental_enabled: bool = False
    selection_rounds: int = 5
    full_fallback_enabled: bool = False

    def __post_init__(self) -> None:
        if self.fixed_k not in BUDGET_GRID or isinstance(self.fixed_k, bool):
            raise ValueError("Unsupported fixed K")
        for name in ("logical_ce_pairs", "ce_attempt_pairs", "retrieval_iterations", "policy_actions", "context_top_k", "selection_rounds"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid {name}")
        if self.retrieval_iterations < 1 or self.policy_actions < 1 or self.context_top_k < 1:
            raise ValueError("Iteration/action/context limits must be positive")
        if self.selection_rounds < 1:
            raise ValueError("Selection rounds must be positive")
        if not math.isfinite(self.duration_ms) or self.duration_ms <= 0:
            raise ValueError("Invalid duration")
        if self.deadline_mode != "cooperative":
            raise EngineError("RESOURCE_UNAVAILABLE")  # No hard-cancellation claim.

    @classmethod
    def from_ag1(cls, path: Path, *, allow_cooperative_deadlines: bool = False) -> EngineConfig:
        """Read the preserved design only with explicit cooperative-mode consent."""
        import yaml
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        limits = config["limits"]
        if limits["require_deadline_capable_worker"] and not allow_cooperative_deadlines:
            raise EngineError("RESOURCE_UNAVAILABLE")
        if config["strategy"]["adaptive_controller_enabled"] or config["strategy"]["learned_selector_enabled"]:
            raise EngineError("SELECTOR_UNAVAILABLE")
        return cls(fixed_k=config["strategy"]["fixed_k"], logical_ce_pairs=limits["logical_ce_pairs"],
                   ce_attempt_pairs=limits["ce_attempt_pairs"], retrieval_iterations=limits["retrieval_iterations_including_initial"],
                   policy_actions=limits["policy_actions"], duration_ms=limits["request_duration_ms_including_queue"],
                   context_top_k=config["retrieval"]["context_top_k"], retry_enabled=config["retrieval"]["retry_enabled"],
                   skip_enabled=config["evidence"]["skip_rerank_enabled"])


@dataclass(frozen=True)
class QueryContext:
    request_id: str
    original_query: str
    active_query: str


@dataclass
class FeatureBundle:
    query_pool: dict[str, float | None] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    query_pool_schema: str | None = None
    candidate_schema: str = "candidate-eight-v1"
    degraded: bool = False


@dataclass
class RetrievalResult:
    pool: list[dict[str, Any]]
    features: FeatureBundle


@dataclass(frozen=True)
class EvidenceAssessment:
    status: str = "NOT_ASSESSED"
    reason: str = "EVIDENCE_UNKNOWN"
    document_ids: tuple[str, ...] = ()
    assessor_version: str | None = None
    signals: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    context: QueryContext
    phase: Phase = Phase.NEW
    pool: list[dict[str, Any]] = field(default_factory=list)
    features: FeatureBundle = field(default_factory=FeatureBundle)
    ranking: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    evidence: EvidenceAssessment = field(default_factory=EvidenceAssessment)
    history: list[tuple[str, str]] = field(default_factory=list)
    seen_queries: set[str] = field(default_factory=set)
    seen_pools: set[str] = field(default_factory=set)
    reranked: bool = False
    skipped: bool = False
    reranked_pair_keys: set[str] = field(default_factory=set)
    termination_reason: str | None = None
    stage_latencies: dict[str, float] = field(default_factory=dict)
    selection_rounds: int = 0
    selection_history: list[dict[str, Any]] = field(default_factory=list)
    auto_decisions: list[dict[str, Any]] = field(default_factory=list)
    selection_order: tuple[str, ...] = ()



@dataclass
class AgentResult:
    """An evidence-only completion is explicitly not a generated answer."""
    status: str
    reason: str
    evidence: list[dict[str, Any]]
    trace: dict[str, Any]
    answer: str | None = None
    generation_status: str = "unavailable_ag2"
    usage: dict[str, Any] = field(default_factory=dict)
    assessment: EvidenceAssessment = field(default_factory=EvidenceAssessment)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    selection_history: list[dict[str, Any]] = field(default_factory=list)
    inspection: dict[str, Any] | None = None
    candidate_previews: list[dict[str, Any]] = field(default_factory=list)
