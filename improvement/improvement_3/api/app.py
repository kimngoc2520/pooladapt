"""Localhost development application factory; importing never loads research data."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .dependencies import ResourceRegistry, ServiceLimits
from .routes import router
from .service import QueryService, ServiceError
from ..monitoring.storage import SQLiteTraceStore


def create_app(resource_factory: Callable[[], ResourceRegistry] | None = None, *,
               storage_path: Path = Path('results/improvement_3/ag3/service/traces.sqlite3'),
               limits: ServiceLimits | None = None, shared_roots: tuple[Path, ...] = (),
               store_factory: Callable[[], SQLiteTraceStore] | None = None,
               allowed_hosts: tuple[str, ...] = ('localhost', '127.0.0.1', '[::1]', 'testserver')) -> FastAPI:
    """Load injected resources once at lifespan entry; reject absent resources.

    Default factory is empty rather than an implicit synthetic or benchmark corpus.
    This app has NO multi-user authentication. Run one worker on localhost only.
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = resource_factory() if resource_factory else ResourceRegistry()
        try:
            store = store_factory() if store_factory else SQLiteTraceStore(storage_path, shared_roots=(*shared_roots,*registry.shared_roots))
            app.state.service = QueryService(registry, store, limits)
            yield
        finally:
            registry.close()

    app = FastAPI(title='PoolAdapt AG3 local backend', version='ag3-working-tree', lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.middleware('http')
    async def local_boundary(request: Request, call_next):
        # Avoid accidentally exposing private evidence through browser cross-origin
        # requests. This is an additional local boundary, not authentication.
        if request.headers.get('origin'):
            return JSONResponse({'detail': 'CROSS_ORIGIN_DISABLED'}, status_code=403)
        if request.method == 'POST':
            chunks, size = [], 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > 32768:
                    return JSONResponse({'detail': 'REQUEST_TOO_LARGE'}, status_code=413)
                chunks.append(chunk)
            request._body = b''.join(chunks)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        # FastAPI's default includes raw invalid inputs; omit those entirely.
        return JSONResponse({'detail': 'INVALID_REQUEST', 'fields': [list(item['loc']) for item in error.errors()]}, status_code=422)

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError):
        import secrets
        return JSONResponse({'request_id': secrets.token_hex(16), 'trace_id': None,
                             'status': 'error', 'detail': error.code}, status_code=error.status)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception):
        return JSONResponse({'status': 'error', 'detail': 'RESOURCE_UNAVAILABLE'}, status_code=503)

    app.include_router(router)
    return app
