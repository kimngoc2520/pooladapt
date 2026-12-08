"""Generation seam only. AG2 never calls external LLMs or invents answers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..agent.fallback import EngineError
from ..agent.state import QueryContext


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    citation_document_ids: tuple[str, ...]
    model_id: str
    input_tokens: int | None
    output_tokens: int | None


class AnswerGenerator(Protocol):
    def generate(self, context: QueryContext, evidence: list[dict[str, Any]], allowance: object) -> GenerationResult:
        """Future provider-independent implementation, outside AG2."""


class UnavailableAnswerGenerator:
    """Explicit inactive capability; never a fabricated answer."""
    def generate(self, context: QueryContext, evidence: list[dict[str, Any]], allowance: object) -> GenerationResult:
        raise EngineError("PROVIDER_FAILED")
