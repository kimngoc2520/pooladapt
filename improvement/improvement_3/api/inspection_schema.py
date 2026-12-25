"""Strict privacy boundary for the additive AG4 sidecar, never raw text."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..monitoring.inspection import FEATURES


class Closed(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class Candidate(Closed):
    document_id: str = Field(pattern=r'^[a-f0-9]{64}$')
    original_rrf_rank: int = Field(ge=1, le=100)
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None
    bm25_score: float | None
    dense_score: float | None
    in_bm25: bool | None
    in_dense: bool | None
    features: dict[str, float | None]
    selector_score: float | None = None
    selector_identity: Literal['f5-anchor-equal-weight-forced-v1'] | None = None
    anchor_similarity: float | None = Field(default=None, ge=0, le=1)
    mandatory_anchor: bool | None = None

    @field_validator('features')
    @classmethod
    def feature_names(cls, value: dict[str, float | None]) -> dict[str, float | None]:
        if set(value) != set(FEATURES):
            raise ValueError('Unknown feature schema')
        return value


class Ranking(Closed):
    document_id: str = Field(pattern=r'^[a-f0-9]{64}$')
    final_rank: int = Field(ge=1, le=100)
    ce_score: float | None
    score_status: Literal['available', 'unavailable', 'unselected']
    cache_status: Literal['hit', 'miss', 'unknown', 'not_applicable']


class Round(Closed):
    round: int = Field(ge=1, le=20)
    event_sequence: int = Field(ge=0, le=255)
    action: Literal['PREFIX_RERANK', 'SELECTIVE_RERANK', 'FULL_RERANK']
    reason: str = Field(pattern=r'^[A-Z_]+$')
    selected_document_ids: list[str] = Field(max_length=100)
    budget_before: dict[str, float | int]
    budget_after: dict[str, float | int]
    ranking: list[Ranking] = Field(max_length=100)


class Pool(Closed):
    pool_id: str = Field(pattern=r'^[a-f0-9]{64}$')
    query_reference: str = Field(pattern=r'^[a-f0-9]{64}$')
    score_context_id: str = Field(pattern=r'^[a-f0-9]{64}$')
    retrieval_iteration: int = Field(ge=1, le=10)
    candidate_schema_id: Literal['candidate-eight-v1']
    query_pool_schema_id: Literal['ct2.4-p2-a1-v1'] | None
    query_pool_features: dict[str, float | None]
    degraded: bool
    candidates: list[Candidate] = Field(max_length=100)
    rounds: list[Round] = Field(max_length=20)

    @field_validator('query_pool_features')
    @classmethod
    def query_names(cls, value: dict[str, float | None]) -> dict[str, float | None]:
        if value:
            import json
            from pathlib import Path
            schema = Path(__file__).resolve().parents[2] / 'improvement_2/configs/query_level_schema.yaml'
            names = json.loads(schema.read_text(encoding='utf-8'))['feature_columns']
            if not set(value) <= set(names):
                raise ValueError('Unknown query feature')
        return value


def validate_inspection(value: dict) -> dict:
    """Whitelist every candidate/round field; check joins and ledger snapshots."""
    from ..monitoring.trace import _shape, trace_schema
    # Header identities already passed trace validation; copy exact trace model
    # schema below rather than allowing arbitrary model metadata in sidecars.
    allowed = {'schema_version', 'request_id', 'record_kind', 'models', 'config_sha256',
               'corpus_sha256', 'ranking_rule_id', 'id_encoding', 'availability_reasons', 'pools'}
    if set(value) != allowed or value['schema_version'] != 'ag4-inspection-v1' or len(value['pools']) > 10:
        raise ValueError('Invalid inspection')
    if (not re.fullmatch('[a-f0-9]{32}', value['request_id']) or value['record_kind'] not in ('measured', 'mock', 'illustrative')
            or value['id_encoding'] != 'hmac_sha256' or value['ranking_rule_id'] != 'compatible_ce_tier_then_original_rrf_v1'
            or any(not re.fullmatch('[a-f0-9]{64}', value[key]) for key in ('config_sha256', 'corpus_sha256'))
            or any(not re.fullmatch('[A-Z_]+', code) for code in value['availability_reasons'])):
        raise ValueError('Invalid inspection header')
    root = trace_schema('ag3-trace-v1')
    _shape(value['models'], root['properties']['models'], root)
    for raw in value['pools']:
        pool = Pool.model_validate(raw)
        ids = [c.document_id for c in pool.candidates]
        if len(set(ids)) != len(ids) or [c.original_rrf_rank for c in pool.candidates] != list(range(1, len(ids)+1)):
            raise ValueError('Invalid candidate order')
        for round_ in pool.rounds:
            if not set(round_.selected_document_ids) <= set(ids):
                raise ValueError('Foreign selected ID')
            for budget in (round_.budget_before, round_.budget_after):
                _shape(budget, root['$defs']['budget'], root)
            if round_.ranking and (set(x.document_id for x in round_.ranking) != set(ids)
                                  or [x.final_rank for x in round_.ranking] != list(range(1, len(ids)+1))):
                raise ValueError('Invalid ranking')
    return value
