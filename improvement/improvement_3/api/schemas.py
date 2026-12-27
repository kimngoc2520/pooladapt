"""Strict AG3 wire contracts; clients may reduce but never escalate server caps."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class RequestLimits(StrictModel):
    logical_ce_pairs: int = Field(default=100, ge=0, le=1000)
    ce_attempt_pairs: int = Field(default=100, ge=0, le=1000)
    retrieval_iterations: int = Field(default=2, ge=1, le=10)
    selection_rounds: int = Field(default=5, ge=1, le=20)
    duration_ms: int = Field(default=30000, ge=1, le=120000)


class QueryRequest(StrictModel):
    query: str = Field(min_length=1, max_length=4096)
    corpus_id: str = Field(default='local', min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    strategy_id: Literal['S0', 'S1', 'S2', 'S3', 'S4', 'AUTO', 'AUTO_STABILITY', 'ANCHOR', 'PREFIX_AGENTIC', 'POOLADAPT_AGENTIC'] = 'S3'
    fixed_k: Literal[10, 20, 50] | None = None
    limits: RequestLimits = Field(default_factory=RequestLimits)
    generation_mode: Literal['evidence_only', 'answer'] = 'evidence_only'
    allow_fallback: bool = False
    client_request_id: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')

    @model_validator(mode='after')
    def fixed_budget_scope(self):
        if self.fixed_k is not None and self.strategy_id not in ('S0','ANCHOR'):
            raise ValueError('fixed_k applies only to fixed Prefix or Anchor')
        return self

    @field_validator('query')
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('Blank query')
        return value


class QueryResponse(StrictModel):
    request_id: str
    trace_id: str | None
    status: Literal['evidence_only', 'answered', 'abstained', 'failed', 'timed_out']
    answer: str | None
    citations: list[str]
    evidence: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    selection_rounds: list[dict[str, Any]]
    requested_strategy_id: str
    effective_strategy_id: str | None
    actions: list[dict[str, Any]]
    usage: dict[str, Any]
    latency_ms: dict[str, float | None]
    evidence_assessment: dict[str, Any]
    termination_reason: str
    fallback_used: bool
    generation: dict[str, Any]
    models: dict[str, Any]
    config_sha256: str
    record_kind: str
    auto_decisions: list[dict[str, Any]] = Field(default_factory=list)
    compute_accounting: dict[str, Any] = Field(default_factory=dict)
    candidate_previews: list[dict[str, Any]] = Field(default_factory=list)
