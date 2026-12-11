"""Five AG3 endpoints; no UI, benchmark runner or generation authorization route."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Query
from datetime import datetime, timezone

from .schemas import QueryRequest, QueryResponse
from ..monitoring.metrics import aggregate

router = APIRouter()


@router.post('/query', response_model=QueryResponse)
def query(body: QueryRequest, request: Request):
    response = request.app.state.service.execute(body)
    if response.status in ('failed', 'timed_out'):
        from fastapi.responses import JSONResponse
        return JSONResponse(response.model_dump(), status_code=504 if response.status == 'timed_out' else 503)
    return response


@router.get('/trace/{request_id}')
def trace(request_id: str, request: Request):
    try:
        return request.app.state.service.store.get(request_id, request_id)
    except KeyError:
        raise HTTPException(404, detail='TRACE_NOT_FOUND') from None
    except Exception:
        raise HTTPException(503, detail='TRACE_UNAVAILABLE') from None


@router.get('/metrics')
def metrics(request: Request, strategy_id: Literal['S0', 'S1', 'S2', 'S3', 'S4'] | None = None,
            record_kind: Literal['measured', 'mock', 'illustrative'] = 'measured'):
    service = request.app.state.service
    result = aggregate(service.store.observations(), strategy=strategy_id, record_kind=record_kind)
    with service.lock:
        result['admission_and_validation_rejections'] = dict(service.rejections)
    result['extensions'] = service.store.operational(strategy_id, record_kind)
    return result


@router.get('/strategies')
def strategies(request: Request):
    return request.app.state.service.strategies()


@router.get('/health')
def health(request: Request):
    service = request.app.state.service
    return {'liveness': True, 'readiness': bool(service.registry.corpora), 'registered_corpora': sorted(service.registry.corpora),
            'worker_status': 'single-process single-flight; cooperative deadlines; no hard cancellation',
            'dependency_status': 'API imports available', 'resource_identity_status': 'owner-registered preloaded resources',
            'reason_codes': [] if service.registry.corpora else ['CORPUS_UNAVAILABLE'],
            'corpus_capabilities': {key: {'generation_ready': service.limits.external_generation_authorized and value.generator is not None,
                                          'retry_ready': value.reformulations is not None, 'reason_codes': []}
                                    for key, value in service.registry.corpora.items()}}


@router.get('/inspection/{request_id}')
def inspection(request_id: str, request: Request):
    """Read sanitized snapshots; never cause retrieval or inference."""
    try:
        return request.app.state.service.store.inspection(request_id)
    except KeyError:
        raise HTTPException(404, detail='TRACE_NOT_FOUND') from None
    except Exception:
        raise HTTPException(503, detail='INSPECTION_UNAVAILABLE') from None


@router.get('/requests')
def requests(request: Request, limit: int = Query(25, ge=1, le=100), cursor: str | None = Query(None, max_length=64),
             strategy_id: Literal['S0','S1','S2','S3','S4'] | None = None,
             status: Literal['evidence_only','answered','abstained','failed','timed_out'] | None = None,
             from_time: datetime | None = None, to_time: datetime | None = None,
             request_id: str | None = Query(None, pattern=r'^[a-f0-9]{32}$'), budget: int | None = Query(None, ge=0, le=1000)):
    """Local-only bounded history; opaque IDs are not authentication."""
    def utc(value: datetime | None) -> str | None:
        if value is None:
            return None
        return value.replace(tzinfo=value.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat()
    try:
        return request.app.state.service.store.history(limit=limit, cursor=cursor, strategy_id=strategy_id,
                status=status, from_time=utc(from_time), to_time=utc(to_time), request_id=request_id, budget=budget)
    except ValueError:
        raise HTTPException(422, detail='INVALID_CURSOR') from None


@router.get('/experiments')
def experiments():
    from .experiments import CATALOG
    return {'schema_version': 'ag4-experiments-v1', 'items': list(CATALOG),
            'availability_reasons': ['NO_APPROVED_AGGREGATES'] if not CATALOG else []}


@router.get('/experiments/{experiment_id}')
def experiment(experiment_id: str):
    from .experiments import CATALOG
    for entry in CATALOG:
        if entry['id'] == experiment_id:
            return entry
    raise HTTPException(404, detail='EXPERIMENT_NOT_AVAILABLE')
