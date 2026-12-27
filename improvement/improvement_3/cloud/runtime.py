"""One cloud owner, one active corpus, immutable inputs and committed runtime data."""
from __future__ import annotations

from contextlib import asynccontextmanager
import gc
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any, Callable

from ..api.dependencies import ResourceRegistry, ServiceLimits
from ..api.research_resources import ResearchSpec, scifact_factory, fiqa_factory
from .gpu import SharedModels

DEMO_QUERIES = {'scifact': 'How do immune cells respond to a viral infection?',
                'fiqa': 'How do bond prices respond when interest rates rise?'}


def cloud_specs(root: Path) -> dict[str, ResearchSpec]:
    """Use only the checksum-verified portable owner declaration."""
    from .transfer import verify
    from ..api.research_resources import file_hash
    expected = os.environ.get('POOLADAPT_RESOURCE_MANIFEST_SHA256')
    if not expected or file_hash(root/'transfer_manifest.json') != expected:
        raise ValueError('TRANSFER_MANIFEST_IDENTITY_MISMATCH')
    verify(root)
    config = json.loads((root/'registration.json').read_text())
    if config['workspace'] != str(root):
        raise ValueError('CLOUD_WORKSPACE_MISMATCH')
    result = {}
    for row in config['corpora']:
        row = dict(row)
        for key in ('workspace', 'corpus_path', 'dense_cache'):
            row[key] = Path(row[key])
        row['model_roots'] = tuple(Path(p) for p in row['model_roots'])
        spec = ResearchSpec(**row)
        result[spec.dataset] = spec
    if set(result) != {'scifact', 'fiqa'}:
        raise ValueError('CLOUD_CORPORA_MISMATCH')
    return result


class CloudOwner:
    """Sequential corpus ownership; no shared experimental score caches."""

    def __init__(self, specs: dict[str, ResearchSpec], runtime: Path, commit: Callable[[], None]) -> None:
        self.specs, self.runtime = specs, runtime
        self.commit_stats = {'calls': 0, 'failed': 0, 'latency_ms': 0.0}
        def timed_commit() -> None:
            """Measure durable Volume boundaries without changing failure semantics."""
            before = time.perf_counter_ns()
            try:
                commit()
            except BaseException:
                self.commit_stats['failed'] += 1
                raise
            finally:
                self.commit_stats['calls'] += 1
                self.commit_stats['latency_ms'] += (time.perf_counter_ns()-before)/1_000_000
        self.commit = timed_commit
        self.registry = ResourceRegistry()
        self.models = SharedModels()
        self.measurements: dict[str, Any] = {}
        self.active: str | None = None
        self.started = time.perf_counter()
        self.owner_id = uuid.uuid4().hex
        self.container_id = os.environ.get('MODAL_TASK_ID', 'local')
        self.live_budget: Any = None
        self.live_approval: dict[str, Any] | None = None
        self.validation_budget: Any = None
        self.normal_cold_reserved = False
        self.campaign_lease = False
        self.operational_store: Any = None
        for name, spec in specs.items():
            self.registry.register(name, (scifact_factory if name == 'scifact' else fiqa_factory)(spec))

    def persist(self, name: str, value: Any, *, flush: bool = True) -> None:
        """Bound metadata, atomically publish, then commit the runtime Volume."""
        if self.operational_store is not None:
            # Readiness/cache diagnostics are owner-local, not recovery authority.
            # Authoritative request reservations and terminal state live in Neon.
            self.measurements['runtime_'+name] = {'updated_at': time.time()}
            return
        data = json.dumps(value, indent=2, allow_nan=False)
        if len(data.encode()) > 8*1024*1024:
            raise ValueError('RUNTIME_METADATA_LIMIT')
        target = self.runtime/(name+'.json'); tmp = target.with_suffix('.tmp')
        with tmp.open('w') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, target)
        if flush:
            self.commit()

    def initialize(self, dataset: str, *, lifecycle: bool = False) -> dict[str, Any]:
        """Initialize through the existing >=3 GiB gated BM25 owner procedure."""
        from ..resources.bm25_owner import prepare_owner
        import psutil
        if dataset not in self.specs:
            raise ValueError('UNKNOWN_RESEARCH_CORPUS')
        if self.active == dataset:
            return self.registry.resource_readiness()
        initialization_started = time.perf_counter()
        if not lifecycle and dataset == 'fiqa' and not self.measurements.get('scifact', {}).get('operational'):
            raise ValueError('SCIFACT_VALIDATION_REQUIRED_FIRST')
        if psutil.virtual_memory().available < 3*1024**3:
            raise ValueError('BM25_DEFERRED_AVAILABLE_RAM')
        if self.active is not None:
            previous = self.registry.registrations[self.active]
            resource = self.registry.corpora.pop(self.active, None)
            if previous.resource is not None:
                vectors = previous.resource.retriever.dense._document_embeddings
                if hasattr(vectors, '_mmap'):
                    vectors._mmap.close()
            previous.resource = None; previous.bm25 = None
            previous.state = 'registered'; previous.reason = 'EVICTED_SEQUENTIAL_OWNER'
            del resource
            gc.collect()
            self.active = None
        before = time.perf_counter()
        from src.retrieval.bm25 import BM25Retriever
        construction = {}
        def timed_builder(corpus: Any) -> Any:
            started = time.perf_counter()
            value = BM25Retriever(corpus)
            construction['bm25_seconds'] = time.perf_counter()-started
            return value
        owner = prepare_owner(self.specs[dataset], approved=True, builder=timed_builder)
        bm25_seconds = time.perf_counter()-before
        factory = owner.registrations.pop(dataset)
        factory.model_loader = self.models.loader
        self.registry.registrations[dataset] = factory
        before_hydrate = time.perf_counter()
        self.registry.initialize(dataset)
        if self.live_budget is not None and self.models.models is not None:
            self.models.models[1].before_dispatch = lambda count: self.live_budget.reserve('ce_pairs', count)
            self.models.models[1].profile_stages = getattr(self,'diagnostic_stages',False)
        self.active = dataset
        self.measurements[dataset] = {'initialization_seconds': time.perf_counter()-initialization_started,
            'corpus_and_bm25_seconds': bm25_seconds,
            'bm25_construction_seconds': construction['bm25_seconds'],
            'corpus_loading_and_owner_seconds': bm25_seconds-construction['bm25_seconds'],
            'verification_hydration_model_seconds': time.perf_counter()-before_hydrate,
            'model_loading_seconds': self.models.loading_seconds,
            'operational': False, 'memory': self.memory()}
        self.persist('readiness', self.evidence())
        return self.registry.resource_readiness()

    def ready(self, dataset: str) -> dict[str, Any]:
        """Explicit cold-owner admission, not a replay of the AG5.3B audit.

        Either corpus may be selected after deployment qualification. Fresh
        compatibility, memory, retrieval and CE checks still apply on every
        owner/corpus initialization. Failed probes are sticky for this owner.
        The outer HTTP gate serializes this with queries and corpus eviction.
        """
        from ..agent.state import QueryContext, EngineConfig
        from ..agent.budget import BudgetManager
        if dataset not in self.specs:
            raise ValueError('UNKNOWN_RESEARCH_CORPUS')
        if self.registry.registrations[dataset].state == 'operational':
            return self.registry.resource_readiness()
        prior = self.registry.registrations[dataset]
        evicted = prior.state == 'registered' and prior.reason == 'EVICTED_SEQUENTIAL_OWNER'
        if self.measurements.get(dataset, {}).get('lifecycle_probe_attempted') and not evicted:
            raise ValueError('LIFECYCLE_PROBE_ALREADY_ATTEMPTED')
        self.initialize(dataset, lifecycle=True)
        factory = self.registry.registrations[dataset]
        self.measurements[dataset]['lifecycle_probe_attempted'] = True
        self.persist('readiness', self.evidence())
        started = time.perf_counter()
        try:
            context = QueryContext('lifecycle-'+dataset, DEMO_QUERIES[dataset], DEMO_QUERIES[dataset])
            result = factory.resource.retriever.retrieve(context)
            ids = [row['id'] for row in result.pool]
            if len(ids) != 100 or len(set(ids)) != 100:
                raise ValueError('LIFECYCLE_POOL_INVALID')
            budget = BudgetManager(EngineConfig(logical_ce_pairs=10, ce_attempt_pairs=10, duration_ms=120000))
            scores = factory.resource.reranker.score(context, ids[:10], result.pool, budget)
            if set(scores) != set(ids[:10]) or budget.logical != 10:
                raise ValueError('LIFECYCLE_CE_INVALID')
            factory.state = 'operational'; factory.reason = None
            self.registry.corpora[dataset] = factory.resource
            self.configure_live(factory.resource)
            self.measurements[dataset].update(operational=True,
                lifecycle_probe_seconds=time.perf_counter()-started,
                lifecycle_probe_logical_pairs=budget.logical,
                lifecycle_probe_attempted_pairs=budget.attempts)
        except Exception:
            self.registry.corpora.pop(dataset, None)
            factory.state = 'unavailable'; factory.reason = 'LIFECYCLE_PROBE_FAILED'
            self.persist('readiness', self.evidence())
            raise
        self.persist('readiness', self.evidence())
        return self.registry.resource_readiness()

    def configure_live(self, resource: Any) -> None:
        """Bind the approved live gate and the existing Groq adapter, never historical ledgers."""
        if self.live_budget is None or self.live_approval is None:
            return
        resource.execution_regime = 'modal_gpu_live'
        from ..monitoring.compute_cost import ComputeRates
        resource.compute_rates = ComputeRates('modal-public-2026-12-27-us-east-1.75x', 'T4 FP32; 2 CPU; 8 GiB; us-east',
            0.000150*1.75, 2*0.0000131*1.75, 8*0.00000222*1.75)
        resource.initialization_ms = self.measurements[self.active]['initialization_seconds']*1000
        if self.live_approval['evidence_policy'] in ('live-exact-coverage-v1','live-hybrid-evidence-v2'):
            from ..agent.evidence import LiveEvidenceEvaluator, LiveHybridEvidenceEvaluator
            from ..adapters.groq import GroqConfig, create_groq_generator
            hybrid = self.live_approval['evidence_policy'] == 'live-hybrid-evidence-v2'
            if hybrid:
                ce = resource.reranker.reranker._model.model
                if (resource.reranker.identity['model_id'] != 'cross-encoder/ms-marco-MiniLM-L-6-v2'
                        or type(ce.activation_fn).__name__ != 'Identity' or ce.num_labels != 1):
                    raise ValueError('LIVE_EVIDENCE_CE_LOGIT_SEMANTICS_REQUIRED')
            resource.evaluator = LiveHybridEvidenceEvaluator() if hybrid else LiveEvidenceEvaluator()
            resource.generator = create_groq_generator(
                config=GroqConfig(enabled=True, limits_acknowledged=True, authorization_id='f7_4_live', require_quotes=True, assess_answerability=hybrid,quote_choice_mode=hybrid,extractive_only=hybrid),
                reserve=self.reserve_generation)

    def reserve_generation(self, amount: str) -> None:
        """Bind every provider attempt to the current serialized request allowance."""
        from .preflight import UserBudget
        from ..monitoring.postgres import RequestReservation
        if isinstance(self.live_budget, (UserBudget, RequestReservation)):
            self.live_budget.reserve_estimate(generation_usd=amount)
        self.live_budget.reserve('generation')

    def memory(self) -> dict[str, Any]:
        import resource
        import psutil
        import torch
        return {'host_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                'host_current_rss_bytes': psutil.Process().memory_info().rss,
                'host_available_bytes': psutil.virtual_memory().available,
                'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved()}

    def validate(self, dataset: str, service: Any) -> dict[str, Any]:
        """Real demo queries only, bounded uncached/cache/budget and strategy probes."""
        from ..api.schemas import QueryRequest
        from ..agent.state import QueryContext, EngineConfig
        from ..agent.budget import BudgetManager
        from ..agent.fallback import EngineError
        if self.active != dataset:
            raise ValueError('RESOURCE_NOT_INITIALIZED')
        if self.measurements[dataset].get('validation_attempted'):
            raise ValueError('VALIDATION_ALREADY_ATTEMPTED_NO_AUTOMATIC_RETRY')
        self.measurements[dataset]['validation_attempted'] = True
        self.persist('readiness', self.evidence())
        factory = self.registry.registrations[dataset]
        resource = factory.resource
        query = DEMO_QUERIES[dataset]
        started = time.perf_counter()
        retrieval_started = time.perf_counter()
        context = QueryContext('demo-'+dataset, query, query)
        result = resource.retriever.retrieve(context)
        retrieval_ms = (time.perf_counter()-retrieval_started)*1000
        assert len(result.pool) == 100 and len({r['id'] for r in result.pool}) == 100
        # Incremental dispatch on disjoint prefixes, then a cache-only repeat.
        budget = BudgetManager(EngineConfig(logical_ce_pairs=40, ce_attempt_pairs=20, duration_ms=120000))
        ids = [r['id'] for r in result.pool]
        resource.reranker.score(context, ids[:10], result.pool, budget)
        resource.reranker.score(context, ids[10:20], result.pool, budget)
        resource.reranker.score(context, ids[:20], result.pool, budget)
        assert budget.attempts == budget.successful == 20 and budget.cache_hits == 20
        try:
            resource.reranker.score(context, ids[20:21], result.pool, budget)
            raise AssertionError('BUDGET_NOT_ENFORCED')
        except EngineError as e:
            assert str(e) in ('LOGICAL_BUDGET_EXHAUSTED', 'CE_BUDGET_EXHAUSTED')
        # Temporary activation is rolled back if any API/trace/GPU check fails.
        self.registry.corpora[dataset] = resource
        responses = []
        try:
            for strategy in ('S0', 'S1', 'S3'):
                response = service.execute(QueryRequest(query=query, corpus_id=dataset, strategy_id=strategy,
                    limits={'logical_ce_pairs': 100, 'ce_attempt_pairs': 100, 'duration_ms': 120000}))
                assert response.status in ('evidence_only', 'abstained')
                assert response.effective_strategy_id == strategy
                assert response.usage['ce_attempts_dispatched'] <= 100
                trace = service.store.get(response.request_id, response.request_id)
                assert trace['engine_trace']['trace_complete'] is True
                assert trace['engine_trace']['final_budget']['ce_attempts_dispatched'] == response.usage['ce_attempts_dispatched']
                responses.append({'request_id': response.request_id, 'strategy': strategy,
                                  'status': response.status, 'usage': response.usage, 'latency_ms': response.latency_ms})
            encoder, ce = self.models.models
            assert any(e['successful'] for e in encoder.events)
            assert any(e['successful'] for e in ce.events)
            factory.state = 'operational'; factory.reason = None
            self.measurements[dataset].update(operational=True, retrieval_ms=retrieval_ms,
                validation_seconds=time.perf_counter()-started, memory=self.memory(), responses=responses,
                incremental_cache_probe={'physical_pairs': 20, 'cache_hits': 20, 'logical_pairs': 40, 'budget_rejection': True})
            self.persist('readiness', self.evidence())
            return self.evidence()
        except Exception:
            self.registry.corpora.pop(dataset, None)
            factory.state = 'initialized'; factory.reason = 'OPERATIONAL_PROBE_FAILED'
            self.persist('readiness', self.evidence())
            raise

    def evidence(self) -> dict[str, Any]:
        """Expose numerical operational evidence, never query or corpus content."""
        import torch
        return {'owner_id': self.owner_id, 'container_id': self.container_id,
                'source_sha256': os.environ.get('POOLADAPT_SOURCE_SHA256'),
                'volume_commits': dict(self.commit_stats),
                'resource_readiness': self.registry.resource_readiness(), 'measurements': self.measurements,
                'gpu': {'available': torch.cuda.is_available(), 'device': torch.cuda.get_device_name(0),
                        'model_devices': [m.device for m in self.models.models] if self.models.models else [],
                        'inference_totals': {m.kind: dict(m.totals) for m in self.models.models} if self.models.models else {},
                        'events': [dict(e) for m in self.models.models for e in m.events] if self.models.models else [],
                        'reservation_events': list(self.models.models[1].reservation_events) if self.models.models else []},
                'cold_owner_seconds': time.perf_counter()-self.started,
                'cpu_gpu_parity': 'NOT_VERIFIED', 'external_generation': bool(self.live_approval and self.live_approval['evidence_policy'] == 'live-exact-coverage-v1')}


def create_cloud_app(resources: Path, runtime: Path, commit: Callable[[], None], *, require_neon: bool = False) -> Any:
    """Mount existing API with proxy-auth upstream and a single persistent writer."""
    if require_neon and not os.environ.get('POOLADAPT_DATABASE_URL'):
        raise ValueError('AUTHORITATIVE_DATABASE_CONFIGURATION_REQUIRED')
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse
    from ..api.app import create_app
    import anyio
    owner = CloudOwner(cloud_specs(resources), runtime, commit)
    commit = owner.commit
    runtime.mkdir(parents=True, exist_ok=True)
    app = create_app(lambda: owner.registry, storage_path=runtime/'traces.sqlite3',
                     store_factory=(lambda: owner.operational_store) if os.environ.get('POOLADAPT_DATABASE_URL') else None,
                     limits=ServiceLimits(duration_ms=120000, selection_rounds=10, policy_actions=24,
                                          external_generation_authorized=True), shared_roots=(resources,),
                     allowed_hosts=('*.modal.run', 'testserver', 'localhost'))
    original = app.router.lifespan_context
    @asynccontextmanager
    async def lifespan(application: Any):
        import fcntl
        with (runtime/'owner.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.environ.get('POOLADAPT_DATABASE_URL'):
                from ..monitoring.postgres import Postgres, PostgresTraceStore
                database = Postgres()
                await anyio.to_thread.run_sync(database.verify)
                owner.operational_store = PostgresTraceStore(database)
            async with original(application):
                application.state.cloud_owner = owner
                from .preflight import live_approval, LiveBudget
                owner.live_approval = live_approval()
                if owner.live_approval is not None and owner.operational_store is None:
                    owner.live_budget = LiveBudget(runtime/'traces.sqlite3', owner.live_approval, commit)
                    owner.validation_budget = owner.live_budget
                print(json.dumps({'event': 'owner_started', 'owner_id': owner.owner_id,
                    'container_id': owner.container_id, 'source_sha256': os.environ.get('POOLADAPT_SOURCE_SHA256')}), flush=True)
                yield
            if owner.operational_store is None:
                await anyio.to_thread.run_sync(commit)
    app.router.lifespan_context = lifespan
    gate = anyio.Lock()
    @app.middleware('http')
    async def persistence_boundary(request: Any, call_next: Any) -> Any:
        from ..monitoring.postgres import request_principal
        import re
        principal = request.headers.get('x-pooladapt-principal', 'pooladapt-owner')
        if not re.fullmatch(r'(pooladapt-owner|user_[a-f0-9]{64})', principal):
            return JSONResponse({'detail':'INVALID_TRUSTED_PRINCIPAL'},status_code=403)
        if principal != 'pooladapt-owner' and (request.url.path.startswith('/cloud/') or request.url.path == '/metrics'):
            return JSONResponse({'detail':'OWNER_ONLY'},status_code=403)
        token = request_principal.set(principal)
        try:
            return await owned_boundary(request,call_next)
        finally:
            request_principal.reset(token)

    async def owned_boundary(request: Any, call_next: Any) -> Any:
        boundary_started = time.perf_counter_ns()
        commit_before = dict(owner.commit_stats)
        try:
            gate.acquire_nowait()
        except anyio.WouldBlock:
            return JSONResponse({'detail': 'ADMISSION_LIMIT'}, status_code=503)
        try:
            if owner.operational_store is not None:
                return await neon_boundary(owner, request, call_next)
            if request.method == 'POST':
                if request.url.path not in ('/query', '/cloud/ready/scifact', '/cloud/ready/fiqa', '/cloud/calibrate'):
                    return JSONResponse({'detail': 'LIVE_OPERATION_NOT_APPROVED'}, status_code=403)
                try:
                    if os.environ.get('POOLADAPT_NORMAL_OPERATION') == '1' and owner.live_approval:
                        if request.headers.get('x-pooladapt-validation') == '1':
                            owner.live_budget = owner.validation_budget
                        else:
                            from .preflight import UserBudget, user_limits
                            owner.live_budget = UserBudget(runtime/'traces.sqlite3', commit, user_limits())
                except ValueError:
                    return JSONResponse({'detail': 'USER_SPENDING_ALLOWANCE_EXHAUSTED'}, status_code=409)
                if owner.live_budget is None:
                    return JSONResponse({'detail': 'LIVE_APPROVAL_REQUIRED'}, status_code=403)
                if request.url.path == '/cloud/calibrate':
                    if (request.headers.get('x-pooladapt-validation') != '1'
                            or getattr(owner.live_budget, 'approval', {}).get('campaign_kind') != 'f75'):
                        return JSONResponse({'detail': 'F75_CAMPAIGN_REQUIRED'}, status_code=403)
                    # The controlled endpoint owns its durable trial accounting.
                    from .performance import calibrate
                    try:
                        raw = await request.body()
                        if len(raw) > 32768:
                            return JSONResponse({'detail': 'REQUEST_TOO_LARGE'}, status_code=413)
                        payload = json.loads(raw)
                        return JSONResponse(await anyio.to_thread.run_sync(lambda: calibrate(owner, payload)))
                    except (ValueError, KeyError, TypeError):
                        return JSONResponse({'detail': 'F75_CALIBRATION_REJECTED'}, status_code=409)
                dataset = request.url.path.rsplit('/', 1)[-1]
                parsed = None
                try:
                    if request.url.path == '/query':
                        from ..api.schemas import QueryRequest
                        data = bytearray()
                        async for chunk in request.stream():
                            data.extend(chunk)
                            if len(data) > 32768:
                                return JSONResponse({'detail': 'REQUEST_TOO_LARGE'}, status_code=413)
                        request._body = bytes(data)
                        parsed = QueryRequest.model_validate_json(request._body)
                        if not parsed.client_request_id:
                            return JSONResponse({'detail': 'LIVE_DISPATCH_ID_REQUIRED'}, status_code=422)
                        dataset = parsed.corpus_id
                    if dataset not in owner.specs:
                        return JSONResponse({'detail': 'CORPUS_UNAVAILABLE'}, status_code=409)
                    needs_initialization = dataset not in owner.registry.corpora
                    if parsed is not None and needs_initialization and request.headers.get('x-pooladapt-initialize') != '1':
                        return JSONResponse({'detail': 'CLOUD_INITIALIZATION_NOT_AUTHORIZED'}, status_code=403)
                    from .preflight import UserBudget
                    if isinstance(owner.live_budget, UserBudget):
                        await anyio.to_thread.run_sync(lambda: owner.live_budget.admit(
                            dispatch_id=parsed.client_request_id if parsed else None,
                            initialize=needs_initialization, cold=not owner.normal_cold_reserved))
                        owner.normal_cold_reserved = True
                    else:
                        if getattr(owner.live_budget, 'approval', {}).get('campaign_kind') == 'f75':
                            from .performance import lease
                            await anyio.to_thread.run_sync(lambda: lease(owner))
                            if parsed is not None and parsed.generation_mode != 'evidence_only':
                                return JSONResponse({'detail': 'F75_GENERATION_FORBIDDEN'}, status_code=403)
                        if parsed is not None:
                            await anyio.to_thread.run_sync(lambda: owner.live_budget.reserve('queries', dispatch_id=parsed.client_request_id))
                        if needs_initialization:
                            await anyio.to_thread.run_sync(lambda: owner.live_budget.reserve('initializations'))
                except ValueError as exc:
                    code = str(exc) if str(exc) in ('DUPLICATE_DISPATCH', 'USER_SPENDING_ALLOWANCE_EXHAUSTED') else 'LIVE_ALLOWANCE_OR_REQUEST_REJECTED'
                    return JSONResponse({'detail': code}, status_code=409)
                if sum(p.stat().st_size for p in runtime.rglob('*') if p.is_file()) > 256*1024**2:
                    return JSONResponse({'detail': 'RUNTIME_STORAGE_LIMIT'}, status_code=507)
                if any(len(r.reranker._owned) >= 10000 for r in owner.registry.corpora.values()):
                    return JSONResponse({'detail': 'RUNTIME_CACHE_LIMIT'}, status_code=507)
                # Durable pre-dispatch ledger survives uncertain/terminated calls.
                ledger = runtime/'dispatch.jsonl'
                dispatch_id = uuid.uuid4().hex
                with ledger.open('a') as f:
                    f.write(json.dumps({'dispatch_id': dispatch_id, 'time': time.time(), 'state': 'attempt_started', 'path': request.url.path,
                        'owner_id': owner.owner_id, 'container_id': owner.container_id, 'dataset': dataset,
                        'client_request_id': parsed.client_request_id if parsed else None,
                        'initialization_required': needs_initialization})+'\n')
                    f.flush(); os.fsync(f.fileno())
                await anyio.to_thread.run_sync(commit)
            initialization_ms = 0.0
            initialization_error = None
            if request.method == 'POST' and parsed is not None:
                if needs_initialization:
                    started = time.perf_counter()
                    try:
                        await anyio.to_thread.run_sync(lambda: owner.ready(dataset))
                    except Exception as exc:
                        known = {'BM25_DEFERRED_AVAILABLE_RAM', 'LIFECYCLE_PROBE_ALREADY_ATTEMPTED',
                            'LIFECYCLE_POOL_INVALID', 'LIFECYCLE_CE_INVALID', 'LIVE_ALLOWANCE_EXHAUSTED', 'LIVE_APPROVAL_EXPIRED'}
                        initialization_error = str(exc) if str(exc) in known else 'CLOUD_INITIALIZATION_UNAVAILABLE'
                        print(json.dumps({'event': 'initialization_failed', 'owner_id': owner.owner_id,
                            'dataset': dataset, 'exception_type': type(exc).__name__}), flush=True)
                    initialization_ms = (time.perf_counter()-started)*1000
                    with (runtime/'dispatch.jsonl').open('a') as f:
                        f.write(json.dumps({'dispatch_id': dispatch_id, 'time': time.time(),
                            'state': 'initialization_failed' if initialization_error else 'initialization_completed',
                            'owner_id': owner.owner_id, 'dataset': dataset, 'initialization_ms': initialization_ms})+'\n')
                        f.flush(); os.fsync(f.fileno())
                    await anyio.to_thread.run_sync(commit)
                if not initialization_error:
                    owner.registry.corpora[dataset].initialization_ms = initialization_ms
            response = (JSONResponse({'detail': initialization_error}, status_code=503)
                        if initialization_error else await call_next(request))
            response.headers['X-PoolAdapt-Owner'] = owner.owner_id
            response.headers['X-PoolAdapt-Initialization-Ms'] = str(round(initialization_ms, 3))
            if request.method == 'POST':
                with (runtime/'dispatch.jsonl').open('a') as f:
                    f.write(json.dumps({'dispatch_id': dispatch_id, 'time': time.time(), 'state': 'attempt_completed',
                                        'path': request.url.path, 'http_status': response.status_code, 'owner_id': owner.owner_id})+'\n')
                    f.flush(); os.fsync(f.fileno())
                await anyio.to_thread.run_sync(lambda: owner.persist('cache_metadata', {'entries': {k: len(v.reranker._owned) for k,v in owner.registry.corpora.items()},
                    'namespaces': {k: v.reranker.namespace_id for k,v in owner.registry.corpora.items()},
                    'scores_persisted': False}, flush=False))
                if owner.models.models is not None:
                    await anyio.to_thread.run_sync(lambda: owner.persist('gpu_execution', owner.evidence()['gpu'], flush=False))
                await anyio.to_thread.run_sync(commit)
            response.headers['Server-Timing'] = ', '.join((
                f'owner;dur={(time.perf_counter_ns()-boundary_started)/1_000_000:.3f}',
                f'volume_commit;dur={owner.commit_stats["latency_ms"]-commit_before["latency_ms"]:.3f}',
                f'initialization;dur={initialization_ms:.3f}'))
            return response
        finally:
            gate.release()
    @app.post('/cloud/initialize/{dataset}')
    def initialize(dataset: str) -> Any:
        try:
            return owner.initialize(dataset)
        except Exception:
            raise HTTPException(503, detail='CLOUD_INITIALIZATION_UNAVAILABLE') from None
    @app.post('/cloud/validate/{dataset}')
    def validate(dataset: str) -> Any:
        try:
            return owner.validate(dataset, app.state.service)
        except Exception:
            raise HTTPException(503, detail='CLOUD_VALIDATION_FAILED') from None
    @app.post('/cloud/ready/{dataset}')
    def ready(dataset: str) -> Any:
        try:
            return owner.ready(dataset)
        except Exception:
            raise HTTPException(503, detail='CLOUD_INITIALIZATION_UNAVAILABLE') from None
    @app.get('/cloud/evidence')
    def evidence() -> Any:
        return owner.evidence()
    @app.get('/cloud/snapshot')
    def snapshot(request_id: str | None = None) -> Any:
        """One serialized metadata read after explicit work; never runs inference."""
        from fastapi import Request
        from ..api import routes
        # Reuse handlers with explicit values, avoiding FastAPI Query defaults.
        local = Request({'type': 'http', 'app': app, 'headers': []})
        rows = {'health': routes.health(local), 'strategies': routes.strategies(local),
                'experiments': routes.experiments(local),
                'requests?limit=100': routes.requests(local, limit=100, cursor=None,
                    strategy_id=None, status=None, from_time=None, to_time=None, request_id=None, budget=None)}
        for kind in ('mock', 'measured', 'illustrative'):
            rows['metrics?record_kind='+kind] = routes.metrics(local, strategy_id=None, record_kind=kind)
        rows['metrics'] = rows['metrics?record_kind=measured']
        if request_id is not None:
            import re
            if not re.fullmatch('[a-f0-9]{32}', request_id):
                raise HTTPException(422, detail='INVALID_REQUEST')
            for name, handler in (('trace', routes.trace), ('inspection', routes.inspection)):
                try:
                    rows[name+'/'+request_id] = handler(request_id, local)
                except HTTPException:
                    pass  # Missing secondary details do not hide a completed query.
        return {'schema_version': 'f75-snapshot-v1', 'snapshots': rows}
    return app


async def neon_boundary(owner: CloudOwner, request: Any, call_next: Any) -> Any:
    """Request-level authoritative admission and terminal persistence, no Volume I/O."""
    import anyio
    import math
    from datetime import datetime, timezone
    from fastapi.responses import JSONResponse
    from ..api.schemas import QueryRequest
    from ..monitoring.postgres import DatabaseUnavailable, RequestReservation, request_fingerprint
    from .preflight import user_limits, RATE_PER_SECOND, validation_limits
    store = owner.operational_store
    started = time.perf_counter_ns()
    before = {k: dict(v) for k,v in store.database.stats.items()}
    if request.method != 'POST':
        return await call_next(request)
    if request.url.path == '/cloud/calibrate':
        return await neon_calibration(owner,request)
    if request.url.path != '/query':
        return JSONResponse({'detail':'USE_RUN_QUERY; CALIBRATION_DISABLED'}, status_code=403)
    try:
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > 32768:
                return JSONResponse({'detail':'REQUEST_TOO_LARGE'}, status_code=413)
        request._body = bytes(data)
        parsed = QueryRequest.model_validate_json(request._body)
        if not parsed.client_request_id or parsed.corpus_id not in owner.specs:
            raise ValueError('INVALID_REQUEST')
        if parsed.strategy_id not in ('S0','S1','ANCHOR','POOLADAPT_AGENTIC','PREFIX_AGENTIC','S3','AUTO','AUTO_STABILITY'):
            raise ValueError('SELECTOR_UNAVAILABLE')
        # Validate all maxima before reserving or running the lifecycle probe.
        from ..api.dependencies import ServiceLimits
        server = ServiceLimits(duration_ms=120000,selection_rounds=10,policy_actions=24)
        limits = parsed.limits.model_copy(update={k:getattr(server,k) for k in type(parsed.limits).model_fields if k not in parsed.limits.model_fields_set})
        if any(getattr(limits,k)>getattr(server,k) for k in type(limits).model_fields) or parsed.allow_fallback:
            raise ValueError('SERVER_LIMIT_EXCEEDED')
        initialize = parsed.corpus_id not in owner.registry.corpora
        if initialize and request.headers.get('x-pooladapt-initialize') != '1':
            return JSONResponse({'detail':'CLOUD_INITIALIZATION_NOT_AUTHORIZED'},status_code=403)
        maximum = limits.ce_attempt_pairs+(10 if initialize else 0)
        cold = not owner.normal_cold_reserved
        seconds = 180+(240 if cold else 0)
        config = user_limits()
        day = 'user-'+datetime.now(timezone.utc).date().isoformat()
        daily = {**config,'estimated_microusd':round(config['estimated_usd']*1e6)}
        daily.pop('estimated_usd')
        charges = {'queries':1,'ce_pairs':maximum,'initializations':int(initialize),
                   'estimated_microusd':math.ceil(seconds*RATE_PER_SECOND*1e6)}
        scopes = {day:(charges,daily)}
        if store.principal != 'pooladapt-owner':
            scopes['user-'+store.principal+'-'+datetime.now(timezone.utc).date().isoformat()] = (
                charges, {**daily,'queries':min(20,daily['queries']),'generation':min(3,daily['generation'])})
        scopes['rate-'+store.principal+'-'+str(int(time.time()//60))] = ({'queries':1},{'queries':3})
        if request.headers.get('x-pooladapt-validation') == '1':
            approval = owner.live_approval
            if (not approval or approval.get('campaign_kind') not in ('f75d','f76','f77')
                    or time.time()>datetime.fromisoformat(approval['expires_at']).timestamp()
                    or (approval.get('campaign_kind') == 'f75d' and parsed.generation_mode != 'evidence_only')):
                return JSONResponse({'detail':'F75D_SCOPE_REQUIRED'},status_code=403)
            # Campaign allowance is isolated from normal website usage, as in v10.
            campaign_charges = {'queries':1+int(initialize),'ce_pairs':maximum,'initializations':int(initialize),'gpu_seconds':seconds}
            if approval.get('campaign_kind') in ('f76','f77'):
                # A bounded owner lease already includes these dispatches,
                # initialization, request deadline, startup and idle margins.
                if getattr(owner,'f76_lease_started',None) and time.monotonic()-owner.f76_lease_started<=480:
                    campaign_charges['gpu_seconds']=0
                    seconds=0
                campaign_charges['estimated_microusd'] = math.ceil(seconds*RATE_PER_SECOND*1e6)
            scopes = {approval['authorization_id']:(campaign_charges,validation_limits(approval))}
        admitted = await anyio.to_thread.run_sync(lambda: store.admit(identity=parsed.client_request_id,
            owner=owner.owner_id,dataset=parsed.corpus_id,strategy=parsed.strategy_id,maximum=maximum,
            scopes=scopes,fingerprint=request_fingerprint(request._body)))
        if isinstance(admitted,dict):
            return JSONResponse(admitted,headers={'X-PoolAdapt-Recovered':'1'})
        reservation: RequestReservation = admitted
        owner.live_budget = reservation
        owner.diagnostic_stages = request.headers.get('x-pooladapt-validation') == '1'
        owner.normal_cold_reserved = True
        initialization_ms = 0.0
        if owner.models.models:
            owner.models.models[1].before_dispatch = reservation.dispatch
            owner.models.models[1].profile_stages = owner.diagnostic_stages
        gpu_before = dict(owner.models.models[1].totals) if owner.models.models else {'batches':0}
        try:
            if initialize:
                init_started = time.perf_counter_ns()
                await anyio.to_thread.run_sync(lambda: owner.ready(parsed.corpus_id))
                initialization_ms = (time.perf_counter_ns()-init_started)/1e6
            owner.registry.corpora[parsed.corpus_id].initialization_ms = initialization_ms
            # Do not route through a streaming middleware response: terminal commit
            # must finish before any successful inference result can be delivered.
            response = await anyio.to_thread.run_sync(lambda: request.app.state.service.execute(parsed))
            result = response.model_dump()
            await anyio.to_thread.run_sync(lambda: store.finalize(reservation,result))
        except BaseException:
            # Cancellation must not undo an authoritative reservation. A lost commit
            # acknowledgement is reconciled by ID, never by rerunning inference.
            reservation.closed = True
            raise
        elapsed = (time.perf_counter_ns()-started)/1e6
        spans = {k:{'count':int(v['count']-before.get(k,{}).get('count',0)),
                    'ms':v['ms']-before.get(k,{}).get('ms',0)} for k,v in store.database.stats.items()}
        timing = ', '.join([f'owner;dur={elapsed:.3f}',f'initialization;dur={initialization_ms:.3f}',
            'volume_commit;dur=0',*[f'postgres_{k};dur={v["ms"]:.3f}' for k,v in spans.items()]])
        print(json.dumps({'event':'f75d_request','owner_id':owner.owner_id,'client_request_id':parsed.client_request_id,
            'physical_ce_reserved':maximum,'physical_ce_attempted':reservation.physical,
            'volume_commits':0,'database':spans,'elapsed_ms':elapsed,
            'gpu_events':list(owner.models.models[1].events)[-int(owner.models.models[1].totals['batches']-gpu_before['batches']):]
                if owner.models.models and owner.models.models[1].totals['batches']>gpu_before['batches'] else []}),flush=True)
        return JSONResponse(result,status_code=504 if result['status']=='timed_out' else 503 if result['status']=='failed' else 200,
            headers={'Server-Timing':timing,'X-PoolAdapt-Owner':owner.owner_id,
                     'X-PoolAdapt-Initialization-Ms':str(round(initialization_ms,3))})
    except (ValueError, DatabaseUnavailable) as exc:
        known = {'ACCOUNTING_CUTOVER_REQUIRED','IDEMPOTENCY_PAYLOAD_MISMATCH','EXECUTION_OUTCOME_UNKNOWN',
                 'DUPLICATE_DISPATCH','USER_SPENDING_ALLOWANCE_EXHAUSTED','SERVER_LIMIT_EXCEEDED',
                 'SELECTOR_UNAVAILABLE','INVALID_REQUEST','REQUEST_CE_ALLOWANCE_EXHAUSTED'}
        code = str(exc) if str(exc) in known else 'AUTHORITATIVE_DATABASE_UNAVAILABLE'
        return JSONResponse({'detail':code},status_code=503 if isinstance(exc,DatabaseUnavailable) else 409)
    except Exception:
        return JSONResponse({'detail':'EXECUTION_OUTCOME_UNKNOWN; DO_NOT_REPLAY'},status_code=503)
    finally:
        owner.live_budget = None
        owner.diagnostic_stages = False
        if owner.models.models:
            owner.models.models[1].profile_stages = False


async def neon_calibration(owner: CloudOwner, request: Any) -> Any:
    """One frozen five-K group, precharged before GPU; two Neon transactions."""
    import anyio, hashlib, math
    from datetime import datetime, timezone
    from fastapi.responses import JSONResponse
    from ..monitoring.postgres import request_fingerprint
    from .preflight import validation_limits, RATE_PER_SECOND
    approval = owner.live_approval
    if (request.headers.get('x-pooladapt-validation') != '1' or not approval
            or approval.get('campaign_kind') != 'f76'
            or time.time() > datetime.fromisoformat(approval['expires_at']).timestamp()):
        return JSONResponse({'detail':'F76_SCOPE_REQUIRED'},status_code=403)
    try:
        raw = await request.body()
        if len(raw)>32768: raise ValueError('INPUT_TOO_LARGE')
        payload = json.loads(raw)
        dataset,index = payload['dataset'],payload['index']
        if (set(payload) != {'dataset','index','query','runtime_sha256'} or dataset not in ('scifact','fiqa')
                or type(index) is not int or not -1<=index<25 or type(payload['query']) is not str
                or payload['runtime_sha256'] != os.environ['POOLADAPT_SOURCE_SHA256']
                or hashlib.sha256(payload['query'].encode()).hexdigest() != approval['calibration_inputs'][dataset][max(0,index)]):
            raise ValueError('FROZEN_INPUT_REQUIRED')
        first = not getattr(owner,'f76_lease_started',None)
        if not first and time.monotonic()-owner.f76_lease_started>480:
            raise ValueError('CALIBRATION_LEASE_EXPIRED')
        identity = hashlib.sha256((approval['authorization_id']+payload['runtime_sha256']+dataset+str(index)).encode()).hexdigest()[:32]
        initialize = dataset not in owner.registry.corpora
        charges = {'queries':5+int(initialize),'ce_pairs':210+10*int(initialize),'initializations':int(initialize),
                   'gpu_seconds':900 if first else 0,'estimated_microusd':math.ceil(900*RATE_PER_SECOND*1e6) if first else 0}
        store = owner.operational_store
        reserved = await anyio.to_thread.run_sync(lambda:store.admit(identity=identity,owner=owner.owner_id,
            dataset=dataset,strategy='SAGE_CALIBRATION',maximum=charges['ce_pairs'],
            scopes={approval['authorization_id']:(charges,validation_limits(approval))},fingerprint=request_fingerprint(raw)))
        if isinstance(reserved,dict):return JSONResponse(reserved)
        if first:owner.f76_lease_started=time.monotonic()
        owner.live_budget=reserved
        if owner.models.models:owner.models.models[1].before_dispatch=reserved.dispatch
        from .performance import calibrate
        result=await anyio.to_thread.run_sync(lambda:calibrate(owner,payload))
        # Include the corpus admission probe in physical accounting, outside stage timing.
        result['physical_pairs']=reserved.physical
        store.pending={'calibration':result['rows']}
        await anyio.to_thread.run_sync(lambda:store.finalize(reserved,result))
        return JSONResponse(result)
    except Exception:
        return JSONResponse({'detail':'CALIBRATION_REJECTED_OR_UNKNOWN; DO_NOT_REPLAY'},status_code=409)
    finally:
        owner.live_budget=None
        if owner.models.models:owner.models.models[1].profile_stages=False


def create_history_app() -> Any:
    """Reuse API read contracts behind Modal proxy auth without allocating a GPU."""
    from ..api.app import create_app
    from ..monitoring.postgres import Postgres, PostgresTraceStore
    from fastapi.responses import JSONResponse
    database = Postgres()
    def factory() -> Any:
        database.verify()
        return PostgresTraceStore(database)
    app = create_app(store_factory=factory,allowed_hosts=('*.modal.run','testserver','localhost'))
    @app.middleware('http')
    async def readonly(request: Any, call_next: Any) -> Any:
        from ..monitoring.postgres import request_principal
        import re
        if request.method != 'GET':
            return JSONResponse({'detail':'READ_ONLY'},status_code=405)
        principal = request.headers.get('x-pooladapt-principal','pooladapt-owner')
        if not re.fullmatch(r'(pooladapt-owner|user_[a-f0-9]{64})',principal):
            return JSONResponse({'detail':'INVALID_TRUSTED_PRINCIPAL'},status_code=403)
        if principal != 'pooladapt-owner' and (request.url.path.startswith('/cloud/') or request.url.path == '/metrics'):
            return JSONResponse({'detail':'OWNER_ONLY'},status_code=403)
        token = request_principal.set(principal)
        try:
            return await call_next(request)
        finally:
            request_principal.reset(token)
    @app.get('/execution/{client_id}')
    def recover(client_id: str) -> Any:
        """Read a completed result or an explicit unknown state, without dispatch."""
        try:
            detail = app.state.service.store._details(client_id,client=True)
            return detail.get('response') or {'detail':'EXECUTION_OUTCOME_UNKNOWN'}
        except KeyError:
            return JSONResponse({'detail':'EXECUTION_NOT_FOUND'},status_code=404)
    @app.get('/cloud/storage')
    def storage_identity() -> Any:
        return {'source_sha256':os.environ.get('POOLADAPT_SOURCE_SHA256'),
                'backend':'neon','principal':'pooladapt-owner','gpu':False}
    return app
