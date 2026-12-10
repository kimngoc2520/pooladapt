"""Five AG3 endpoints; no UI, benchmark runner or generation authorization route."""
from typing import Literal

from fastapi import APIRouter, HTTPException, Request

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
            'reason_codes': [] if service.registry.corpora else ['CORPUS_UNAVAILABLE']}
