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


@dataclass(frozen=True)
class LiveEvidenceEvaluator:
    """Experimental exact lexical coverage on bounded, actually CE-scored evidence.

    Requires every original query token in the union of at most three source
    prefixes (1200 characters each). This conservative necessary condition is
    not semantic entailment, factual verification or a benchmark quality claim.
    Activation requires a separate explicit live approval; frozen gates stay intact.
    """
    def assess(self, context: QueryContext, ranking: list[dict[str, Any]], features: FeatureBundle) -> EvidenceAssessment:
        """Require complete token coverage within bounded scored source prefixes."""
        import math
        usable = [dict(row, text=row['text'][:1200]) for row in ranking[:10]
                  if type(row.get('id')) is str and row['id'] and type(row.get('text')) is str
                  and row['text'].strip() and type(row.get('reranker_score')) in (int, float)
                  and math.isfinite(row['reranker_score'])][:3]
        assessment = ObservableEvidenceEvaluator(minimum_coverage=1.0, minimum_documents=1, top_k=3).assess(context, usable, features)
        return EvidenceAssessment(assessment.status, assessment.reason, assessment.document_ids, 'live-exact-coverage-v1')


@dataclass(frozen=True)
class LiveHybridEvidenceEvaluator:
    """Experimental relevance admission, NOT a sufficient-answer verdict.

    CE Identity logits >=0 require corroborating raw cosine >=.25 or content
    coverage >=.25. These fixed engineering floors reject obvious irrelevance;
    they are not calibrated correctness probabilities. No pool normalization,
    new inference, labels or future/unselected CE scores are used. The bounded
    generator must still assess answerability and may abstain.
    """
    @staticmethod
    def tokens(text: str) -> set[str]:
        """Normalize Unicode/punctuation; retain entities, numbers and negation."""
        import re
        import unicodedata
        stop = {'a','an','the','is','are','was','were','be','been','being','do','does',
                'did','how','what','which','who','when','where','why','can','could',
                'would','should','will','of','in','on','at','to','for','and','or',
                'with','from','by','as','it','its','this','that','these','those',
                'explain','please'}
        return set(re.findall(r"[^\W_]+(?:[.]\d+)?", unicodedata.normalize('NFKC',text).casefold()))-stop

    def assess(self, context: QueryContext, ranking: list[dict[str, Any]], features: FeatureBundle) -> EvidenceAssessment:
        """Admit relevant CE-scored prefixes, leaving sufficiency explicitly UNKNOWN."""
        import math
        import re
        def finite(value: Any) -> bool:
            return type(value) in (int,float) and math.isfinite(value)
        query = self.tokens(context.original_query)
        numbers = set(re.findall(r'\b\d+(?:[.]\d+)?\b',context.original_query))
        observed=[]; eligible=[]
        for row in ranking[:10]:
            if not (type(row.get('id')) is str and row['id'] and type(row.get('text')) is str
                    and row['text'].strip() and finite(row.get('reranker_score'))):
                continue
            text=row['text'][:1200]; terms=self.tokens(text)
            coverage=len(query & terms)/len(query) if query else 0.0
            dense=row.get('dense_score')
            observed.append((row['reranker_score'],dense if finite(dense) else None,coverage))
            if (query and row['reranker_score']>=0 and (finite(dense) and .25<=dense<=1.00001 or coverage>=.25)
                    and numbers <= set(re.findall(r'\b\d+(?:[.]\d+)?\b',text))):
                eligible.append(row['id'])
        selected=tuple(eligible[:3])
        signals={'generation_eligible':bool(selected),'supporting_documents':len(selected),
                 'max_ce_logit':max((x[0] for x in observed),default=None),
                 'max_dense_cosine':max((x[1] for x in observed if x[1] is not None),default=None),
                 'lexical_coverage':max((x[2] for x in observed),default=0.0),
                 'evidence_reason':'RELEVANT_REQUIRES_ANSWERABILITY' if selected else 'NO_CORROBORATED_RELEVANCE',
                 'ce_score_semantics':'identity_raw_logit_not_probability'}
        return EvidenceAssessment('UNKNOWN' if selected else 'INSUFFICIENT',
            'EVIDENCE_UNKNOWN' if selected else 'EVIDENCE_INSUFFICIENT',selected,'live-hybrid-evidence-v2',signals)
