"""Versioned evaluator records; private text is excluded from persisted rows."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Trial(BaseModel):
    """One assigned trial, including failed/rejected and unmatched replays."""
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    schema_version: Literal['ag5.4-trial-v1'] = 'ag5.4-trial-v1'
    query_id: str
    dataset: Literal['scifact', 'fiqa', 'synthetic']
    split: Literal['synthetic', 'development', 'TEST']
    arm: str = Field(pattern=r'^(S[03]-(20|50|100)|S1-100|S0-replay-(20|50|100))$')
    cache: Literal['cold', 'warm']
    cap: int = Field(ge=0, le=100)
    status: str
    reason: str
    ranking: list[str] = Field(default_factory=list, max_length=100)
    usage: dict[str, int | float] | None = None
    latency_ms: dict[str, float | None] = Field(default_factory=dict)
    engine_elapsed_ms: float | None = Field(default=None, ge=0)
    seed_usage: dict[str, int | float | dict] | None = None
    trace_complete: bool = False
    trace_sha256: str | None = None
    trace_budget: dict[str, int | float] | None = None
    generation_calls: Literal[0] = 0
    matched: bool | None = None

    @model_validator(mode='after')
    def unique_ranking(self) -> 'Trial':
        if self.cap != int(self.arm.rsplit('-',1)[1]):
            raise ValueError('ARM_CAP_MISMATCH')
        if len(self.ranking) != len(set(self.ranking)):
            raise ValueError('DUPLICATE_RANKING_IDS')
        return self
