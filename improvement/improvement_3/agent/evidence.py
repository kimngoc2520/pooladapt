"""Provisional observable evidence gates, never correctness probabilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from src.retrieval.bm25 import tokenize
from .state import EvidenceAssessment, FeatureBundle, QueryContext


class EvidenceEvaluator(Protocol):
    def assess(self, context: QueryContext, ranking: list[dict[str, Any]], features: FeatureBundle) -> EvidenceAssessment:
        """Use only observable request evidence; no qrels or oracle labels."""


@dataclass(frozen=True)
class ObservableEvidenceEvaluator:
    """A provisional lexical-coverage gate, not calibrated answer verification.

    Default threshold=None intentionally returns UNKNOWN until explicitly opted
    into provisional rules. No threshold is tuned on corpus/benchmark outcomes.
    """
    minimum_coverage: float | None = None
    minimum_documents: int = 1
    top_k: int = 10

    def __post_init__(self) -> None:
        if self.minimum_coverage is not None and not 0 < self.minimum_coverage <= 1:
            raise ValueError("Coverage must be in (0,1]")
        if self.minimum_documents < 1 or self.top_k < 1:
            raise ValueError("Positive evidence limits required")

    def assess(self, context: QueryContext, ranking: list[dict[str, Any]], features: FeatureBundle) -> EvidenceAssessment:
        usable = [x for x in ranking[:self.top_k] if isinstance(x.get('text'), str) and x['text'].strip()]
        if len(usable) < self.minimum_documents:
            return EvidenceAssessment('INSUFFICIENT', 'EVIDENCE_INSUFFICIENT', assessor_version='observable-coverage-provisional-v1')
        if self.minimum_coverage is None:
            return EvidenceAssessment('UNKNOWN', 'EVIDENCE_UNKNOWN', assessor_version='unapproved-no-threshold-v1')
        tokens = set(tokenize(context.original_query))
        covered = set().union(*(set(tokenize(x['text'])) for x in usable))
        enough = bool(tokens) and len(tokens & covered) / len(tokens) >= self.minimum_coverage
        return EvidenceAssessment('SUFFICIENT' if enough else 'INSUFFICIENT',
                                  'EVIDENCE_SUFFICIENT' if enough else 'EVIDENCE_INSUFFICIENT',
                                  tuple(x['id'] for x in usable) if enough else (), 'observable-coverage-provisional-v1')
