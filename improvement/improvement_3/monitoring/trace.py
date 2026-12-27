"""Privacy-filtered AG1-compatible traces; owned storage only, no API/auth layer."""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
import secrets
import threading
from pathlib import Path
from typing import Any

from ..agent.actions import RANKING_RULE
from ..agent.fallback import EngineError

SCHEMA_PATH = Path(__file__).resolve().parents[1] / 'schemas/execution_trace.schema.json'


def trace_schema(version: str = 'ag1-trace-v1') -> dict[str, Any]:
    """Resolve the additive AG3 vocabulary without changing the AG1 artifact."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
    if version in ('ag3-trace-v1','ag5.4b-trace-v1'):
        extra = json.loads(SCHEMA_PATH.with_name('ag3_trace_extension.json').read_text(encoding='utf-8'))
        schema['properties']['schema_version']['const'] = extra['schema_version']
        schema['$defs']['reason']['enum'].extend(extra['additional_reason_codes'])
        for key in ('requested_strategy_id', 'effective_strategy_id'):
            schema['properties'][key]['enum'].extend(['ANCHOR', 'PREFIX_AGENTIC', 'POOLADAPT_AGENTIC'])
        # FULL fallback records newly selected remainder size (e.g. 90), not
        # the already-scored prefix plus remainder as a fictitious new 100 pairs.
        schema['$defs']['event']['properties']['requested_k'] = {'type': ['integer', 'null'], 'minimum': 1, 'maximum': 100}
        if version=='ag5.4b-trace-v1':
            extension=json.loads(SCHEMA_PATH.with_name('ag5_4b_trace_extension.json').read_text())
            schema['properties']['schema_version']['const']=version
            schema['properties']['requested_strategy_id']['enum'].extend(['AUTO','AUTO_STABILITY'])
            schema['properties']['effective_strategy_id']['enum'].extend(['AUTO','AUTO_STABILITY'])
            schema['$defs']['reason']['enum'].extend(extension['reason_codes'])
            schema['required'].append('auto_decisions')
            schema['properties']['auto_decisions']=copy.deepcopy(extension['auto_decisions'])
            schema['properties']['auto_decisions']['items']['properties']['mode']['enum'].extend(['PREFIX_AGENTIC', 'POOLADAPT_AGENTIC'])
    elif version != 'ag1-trace-v1':
        raise ValueError('Unknown trace version')
    return schema


def _shape(value: Any, rule: dict[str, Any], root: dict[str, Any]) -> None:
    """Check the finite AG1 schema vocabulary, not a general JSON Schema engine."""
    if '$ref' in rule:
        node = root
        for part in rule['$ref'][2:].split('/'):
            node = node[part.replace('~1', '/').replace('~0', '~')]
        _shape(value, node, root)
    types = {'object': lambda x: isinstance(x, dict), 'array': lambda x: isinstance(x, list),
             'string': lambda x: isinstance(x, str), 'integer': lambda x: type(x) is int,
             'number': lambda x: type(x) in (int, float), 'boolean': lambda x: type(x) is bool,
             'null': lambda x: x is None}
    if 'type' in rule:
        names = rule['type'] if isinstance(rule['type'], list) else [rule['type']]
        if not any(types[x](value) for x in names):
            raise ValueError('Trace type mismatch')
    if 'enum' in rule and value not in rule['enum']:
        raise ValueError('Trace enum mismatch')
    if 'const' in rule and value != rule['const']:
        raise ValueError('Trace const mismatch')
    if isinstance(value, dict):
        if not set(rule.get('required', [])) <= value.keys():
            raise ValueError('Trace required field missing')
        props = rule.get('properties', {})
        if rule.get('additionalProperties') is False and not value.keys() <= props.keys():
            raise ValueError('Unknown trace field')
        for name in value.keys() & props.keys():
            _shape(value[name], props[name], root)
    if isinstance(value, list):
        if len(value) < rule.get('minItems', 0) or len(value) > rule.get('maxItems', float('inf')):
            raise ValueError('Trace array bound')
        if rule.get('uniqueItems') and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            raise ValueError('Duplicate trace item')
        if 'items' in rule:
            for item in value:
                _shape(item, rule['items'], root)
    if isinstance(value, str):
        if len(value) < rule.get('minLength', 0) or len(value) > rule.get('maxLength', float('inf')):
            raise ValueError('Trace string bound')
        if 'pattern' in rule and not re.search(rule['pattern'], value):
            raise ValueError('Trace pattern mismatch')
    if type(value) in (int, float) and value < rule.get('minimum', float('-inf')):
        raise ValueError('Negative trace counter')
    if type(value) in (int, float) and value > rule.get('maximum', float('inf')):
        raise ValueError('Trace bound exceeded')
    for child in rule.get('allOf', []):
        _shape(value, child, root)
    if 'anyOf' in rule:
        for child in rule['anyOf']:
            try:
                _shape(value, child, root)
                break
            except ValueError:
                pass
        else:
            raise ValueError('Trace union mismatch')
    if 'if' in rule:
        try:
            _shape(value, rule['if'], root)
            matches = True
        except ValueError:
            matches = False
        _shape(value, rule.get('then' if matches else 'else', {}), root)


def validate_trace(trace: dict[str, Any]) -> str:
    """Validate available schema structure plus ledger/sequence/privacy semantics."""
    json.dumps(trace, allow_nan=False)
    schema = trace_schema(trace.get('schema_version', ''))
    _shape(trace, schema, schema)
    method = 'AG1 schema-vocabulary structural checks (jsonschema unavailable)'
    try:
        import jsonschema
    except ImportError:
        pass
    else:
        jsonschema.Draft202012Validator(schema).validate(trace)
        method = 'jsonschema Draft202012Validator plus semantic checks'
    previous = None
    for i, event in enumerate(trace['events']):
        if event['sequence'] != i or (previous is not None and event['state_before'] != previous):
            raise ValueError('Noncontiguous trace')
        previous = event['state_after']
        if not set(event['selected_document_ids']) <= set(event['pool_document_ids']):
            raise ValueError('Foreign selection in trace')
        for snap in (event['budget_before'], event['budget_after']):
            if (snap['logical_spent'] + snap['logical_remaining'] != snap['logical_limit']
                    or snap['ce_attempts_dispatched'] + snap['ce_attempts_remaining'] != snap['ce_attempt_limit']
                    or snap['successful_pairs'] + snap['uncertain_pairs'] > snap['ce_attempts_dispatched']):
                raise ValueError('Budget inconsistency')
        if trace['id_encoding'] == 'hmac_sha256':
            for ref in [event['query_reference'], *event['pool_document_ids'], *event['selected_document_ids']]:
                if not re.fullmatch('[a-f0-9]{64}', ref):
                    raise ValueError('Unpseudonymized ID')
    if previous is not None and trace['state'] != previous:
        raise ValueError('Terminal state mismatch')
    if trace.get('schema_version')=='ag5.4b-trace-v1':
        pool_ids={ref for event in trace['events'] for ref in event['pool_document_ids']}
        prior_top=None;prior_round=0;stable=0;identities=set()
        for decision in trace['auto_decisions']:
            round_=decision['completed_rounds'];top=decision['top10_ids']
            if (decision['mode']!=trace['requested_strategy_id'] or not set(top)<=pool_ids
                or round_ not in (prior_round,prior_round+1)
                or decision['reranking_depth']!=round_*10
                or decision['budget_before']['logical_spent']!=round_*10):
                raise ValueError('AUTO decision/ledger mismatch')
            if round_>prior_round:
                stable=stable+1 if prior_top is not None and top==prior_top else 0
                prior_top=top
            if decision['observed_stable_transitions']!=stable:
                raise ValueError('AUTO stability mismatch')
            identities.add(decision['policy_sha256']);prior_round=round_
        if len(identities)>1:raise ValueError('AUTO policy changed within request')
    final = trace['final_budget']
    if final['unique_pairs'] > final['logical_spent']:
        raise ValueError('Unique/logical mismatch')
    if trace['outcome'] != 'running' and final['successful_pairs'] + final['uncertain_pairs'] != final['ce_attempts_dispatched']:
        raise ValueError('Unreconciled dispatched work')
    if trace['events'] and any(final[key] != trace['events'][-1]['budget_after'][key]
                               for key in final if key != 'remaining_duration_ms'):
        raise ValueError('Final ledger mismatch')
    return method


class MemoryTraceStore:
    """Append with sequence/idempotency checks; access identity is not API auth."""
    def __init__(self) -> None:
        self.events: dict[str, list[dict[str, Any]]] = {}
        self.completed: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()

    def append(self, request_id: str, expected_sequence: int, event: dict[str, Any]) -> None:
        with self.lock:
            rows = self.events.setdefault(request_id, [])
            if expected_sequence < len(rows) and rows[expected_sequence] == event:
                return
            if expected_sequence != len(rows) or event['sequence'] != expected_sequence:
                raise EngineError('TRACE_WRITE_FAILED')
            rows.append(copy.deepcopy(event))

    def save(self, trace: dict[str, Any]) -> None:
        validate_trace(trace)
        with self.lock:
            self.completed[trace['request_id']] = copy.deepcopy(trace)

    def get(self, request_id: str, access_request_id: str) -> dict[str, Any]:
        if request_id != access_request_id:
            raise PermissionError('Trace identity mismatch')
        with self.lock:
            return copy.deepcopy(self.completed[request_id])


class JsonlTraceStore(MemoryTraceStore):
    """Store new request-owned traces exclusively; never modify shared caches."""
    def __init__(self, directory: Path, shared_roots: tuple[Path, ...] = ()) -> None:
        super().__init__()
        self.directory = directory.resolve()
        if any(self.directory == p.resolve() or p.resolve() in self.directory.parents for p in shared_roots):
            raise ValueError('Trace storage overlaps shared resources')
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, trace: dict[str, Any]) -> None:
        validate_trace(trace)
        if not re.fullmatch('[a-f0-9]{32}', trace['request_id']):
            raise EngineError('TRACE_WRITE_FAILED')
        path = self.directory / (trace['request_id'] + '.jsonl')
        try:
            with path.open('x', encoding='utf-8') as handle:
                for event in trace['events']:
                    handle.write(json.dumps({'kind': 'event', 'event': event}, allow_nan=False) + '\n')
                handle.write(json.dumps({'kind': 'trace', 'trace': trace}, allow_nan=False) + '\n')
                handle.flush()
        except OSError as error:
            raise EngineError('TRACE_WRITE_FAILED') from error
        super().save(trace)

    def get(self, request_id: str, access_request_id: str) -> dict[str, Any]:
        """Reload a complete owned trace; identity matching is not service auth."""
        if request_id != access_request_id:
            raise PermissionError('Trace identity mismatch')
        if not re.fullmatch('[a-f0-9]{32}', request_id):
            raise EngineError('TRACE_WRITE_FAILED')
        if request_id in self.completed:
            return super().get(request_id, access_request_id)
        try:
            lines = (self.directory/(request_id+'.jsonl')).read_text(encoding='utf-8').splitlines()
            last = json.loads(lines[-1])
            if last['kind'] != 'trace' or last['trace']['request_id'] != request_id:
                raise ValueError('Incomplete persisted trace')
            validate_trace(last['trace'])
            return last['trace']
        except (OSError, ValueError, IndexError, KeyError) as error:
            raise EngineError('TRACE_WRITE_FAILED') from error


class TraceSession:
    """Build traces with HMAC IDs and whitelisted fields, never exception strings."""
    def __init__(self, state: Any, budget: Any, store: MemoryTraceStore, kind: str,
                 key: bytes, config_hash: str, models: dict[str, Any], corpus_hash: str, strategy: str) -> None:
        self.state, self.budget, self.store, self.kind = state, budget, store, kind
        self.key, self.events = key, []
        self.config_hash, self.models, self.corpus_hash, self.strategy = config_hash, models, corpus_hash, strategy

    def ref(self, text: str) -> str:
        return hmac.new(self.key, text.encode(), hashlib.sha256).hexdigest()

    def metric(self, value: float | None, unit: str, source: str) -> dict[str, Any]:
        return {'value': value, 'status': 'unavailable' if value is None else self.kind, 'unit': unit, 'source': source}

    def emit(self, before: str, action: str | None, reason: str, budget_before: dict[str, Any],
             *, selected: list[str] | None = None, k: int | None = None, elapsed: float | None = None,
             terminal: bool = False, error: bool = False, phase: str | None = None) -> None:
        state = self.state
        ids = [x['id'] for x in state.pool]
        evidence = state.evidence
        event = {'event_id': secrets.token_hex(16), 'sequence': len(self.events),
                 'elapsed_ms': max(0, (self.budget.clock() - self.budget.started) * 1000),
                 'phase': phase or ('terminal' if terminal else ('failed' if error else 'completed')),
                 'state_before': before, 'state_after': state.phase.value, 'action': action,
                 'reason_codes': [reason], 'pool_id': self.ref(json.dumps(ids)) if ids else None,
                 'pool_document_ids': [self.ref(x) for x in ids],
                 'feature_schema_ids': {'query_pool': state.features.query_pool_schema, 'candidate': state.features.candidate_schema},
                 'query_reference': self.ref(state.context.active_query),
                 'selected_document_ids': [self.ref(x) for x in (selected or [])], 'requested_k': k,
                 'ranking_rule_id': RANKING_RULE, 'budget_before': budget_before, 'budget_after': self.budget.snapshot(),
                 'stage_latency': self.metric(None if elapsed is None else elapsed * 1000, 'ms',
                                             'not collected for this transition' if elapsed is None else 'synchronous stage wall time; cooperative deadlines'),
                 'evidence': {'status': evidence.status, 'assessor_version': evidence.assessor_version,
                              'reason_codes': [evidence.reason], 'document_ids': [self.ref(x) for x in evidence.document_ids],
                              'indicator_provenance': 'not_assessed' if evidence.status == 'NOT_ASSESSED' else ('mock' if self.kind == 'mock' else 'observable_heuristic_not_probability')},
                 'error': {'safe_code': reason, 'stage': action or 'internal', 'retryable': False} if error else None}
        self.events.append(event)

    def finish(self, outcome: str) -> dict[str, Any]:
        state = self.state
        total = max(0, (self.budget.clock() - self.budget.started) * 1000)
        unavailable = lambda unit: self.metric(None, unit, 'not collected / no LLM provider in AG2')
        trace = {'schema_version': 'ag3-trace-v1', 'request_id': state.context.request_id, 'record_kind': self.kind,
                 'id_encoding': 'hmac_sha256', 'source_commit': '13a24d1be0d1d13fec65e1c373a8b9c5be225871',
                 'config_sha256': self.config_hash, 'corpus_sha256': self.corpus_hash,
                 'requested_strategy_id': self.strategy, 'effective_strategy_id': None if self.strategy in ('S2', 'S4') else self.strategy,
                 'models': self.models, 'state': state.phase.value, 'outcome': outcome,
                 'termination_reason': state.termination_reason, 'ranking_rule_id': RANKING_RULE,
                 'events': self.events, 'final_budget': self.budget.snapshot(), 'citation_document_ids': [],
                 'fallback_used': outcome != 'completed', 'trace_complete': True,
                 'metrics': {'end_to_end_ms': self.metric(total, 'ms', 'request through trace assembly, excludes final persistence'),
                             'queue_ms': unavailable('ms'),
                             'selector_ms': self.metric(state.stage_latencies.get('selector', 0) * 1000, 'ms', 'selector wall time'),
                             'orchestration_ms': self.metric(max(0, total - sum(state.stage_latencies.values()) * 1000), 'ms', 'derived residual wall time'),
                             'ce_ms': self.metric(state.stage_latencies.get('reranker', 0) * 1000, 'ms', 'CE adapter wall time including cache/lock'),
                             'llm_input_tokens': unavailable('tokens'), 'llm_output_tokens': unavailable('tokens'), 'monetary_cost': unavailable('currency_units')}}
        if self.strategy in ('AUTO','AUTO_STABILITY','PREFIX_AGENTIC','POOLADAPT_AGENTIC'):
            trace['schema_version']='ag5.4b-trace-v1'
            trace['auto_decisions']=[{**decision,'top10_ids':[self.ref(x) for x in decision['top10_ids']]}
                                      for decision in state.auto_decisions]
        if self.strategy in ('ANCHOR', 'PREFIX_AGENTIC', 'POOLADAPT_AGENTIC'):
            trace['source_commit'] = '7deff1dcde824d64b8ced8a5c5c4ebca280246bd'
        validate_trace(trace)
        try:
            for event in self.events:
                self.store.append(trace['request_id'], event['sequence'], event)
            self.store.save(trace)
        except Exception:
            # The terminal event is still provisional; no successful response was published.
            trace.update(state='FAILED', outcome='failed', termination_reason='TRACE_WRITE_FAILED', trace_complete=False, fallback_used=True)
            self.events[-1].update(state_after='FAILED', reason_codes=['TRACE_WRITE_FAILED'],
                                   error={'safe_code': 'TRACE_WRITE_FAILED', 'stage': 'trace', 'retryable': False})
            state.termination_reason = 'TRACE_WRITE_FAILED'
            validate_trace(trace)
        return trace
