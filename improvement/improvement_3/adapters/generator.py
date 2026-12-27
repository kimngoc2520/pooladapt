"""Shared provider-independent generation contract; AG3 providers are opt-in."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..agent.fallback import EngineError
from ..agent.state import QueryContext


@dataclass(frozen=True)
class GenerationResult:
    answer: str | None
    citation_document_ids: tuple[str, ...]
    model_id: str
    input_tokens: int | None
    output_tokens: int | None
    provider: str | None = None
    latency_ms: float | None = None
    status: str = 'answered'
    error_code: str | None = None
    dispatched: bool = False
    accounting: dict[str, Any] | None = None
    citation_spans: tuple[dict[str, Any], ...] = ()


class AnswerGenerator(Protocol):
    def generate(self, context: QueryContext, evidence: list[dict[str, Any]], allowance: object) -> GenerationResult:
        """Generate from supplied evidence within an explicit remaining allowance."""


class UnavailableAnswerGenerator:
    """Explicit inactive capability; never a fabricated answer."""
    def generate(self, context: QueryContext, evidence: list[dict[str, Any]], allowance: object) -> GenerationResult:
        raise EngineError("PROVIDER_FAILED")
