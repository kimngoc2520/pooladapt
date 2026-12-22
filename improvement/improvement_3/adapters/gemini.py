"""Opt-in Gemini Developer REST transport; no tools, retries or model substitution."""
from __future__ import annotations

import json
import hashlib
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator

import httpx

from .generation_contract import VerifiedPricing
from .generation_provider import ConfigurableAnswerGenerator, GenerationConfig

MODEL = 'gemini-3.6-flash'
BASE = 'https://generativelanguage.googleapis.com/v1beta/models/' + MODEL
KEY_ENV = 'POOLADAPT_GEMINI_API_KEY'
PRICING_URL = 'https://aistudio.google.com/docs/pricing#gemini-3.6-flash'
PRICING_PATH = Path(__file__).resolve().parents[1]/'configs/gemini_3_6_pricing_2026_12.json'


def pricing_metadata() -> tuple[bytes, dict[str, Any]]:
    """Load only the active model's dated tariff; never reuse a previous model's rates."""
    raw = PRICING_PATH.read_bytes()
    rates = json.loads(raw)
    if (rates['model'] != MODEL or rates['provider'] != 'google-gemini-developer-api'
            or rates['tier'] != 'standard' or rates['currency'] != 'USD'
            or not date.fromisoformat(rates['reviewed_date']) <= date.today() <= date.fromisoformat(rates['valid_through'])):
        raise ValueError('Active Gemini pricing identity/date mismatch')
    return raw, rates


def generation_reservation(input_tokens: int = 3000, output_tokens: int = 1024) -> str:
    """Calculate the local generation reservation; count-call charges stay unknown."""
    _, rates = pricing_metadata()
    return format((Decimal(input_tokens)*Decimal(rates['input_per_million'])+
                   Decimal(output_tokens)*Decimal(rates['output_per_million_including_thinking']))/
                  Decimal(1_000_000), 'f')


@dataclass(frozen=True)
class GeminiConfig:
    """Owner smoke configuration, disabled until explicitly enabled/acknowledged.

    These enforce local dispatch/reservation bounds, not a Google billing ceiling.
    Reviewed docs do not guarantee counting schema overhead or all thinking caps.
    """
    enabled: bool = False
    limits_acknowledged: bool = False
    timeout_seconds: float = 120.0
    max_input_tokens: int = 3000
    max_output_tokens: int = 1024
    ledger_path: Path = Path('results/improvement_3/ag5/ag5_1b/gemini_3_6_recovery_1/smoke_ledger.json')

    def __post_init__(self) -> None:
        if (type(self.enabled) is not bool or type(self.limits_acknowledged) is not bool
                or type(self.max_input_tokens) is not int or not 1 <= self.max_input_tokens <= 3000
                or type(self.max_output_tokens) is not int or not 1 <= self.max_output_tokens <= 1024
                or type(self.timeout_seconds) not in (int, float) or not 0 < self.timeout_seconds <= 120):
            raise ValueError('Invalid Gemini smoke limits')


class SmokeLedger:
    """Durable fail-closed call counts/reservations; counts failures before I/O."""
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        """Create an unused allowance or validate an existing one without resetting it."""
        with self._locked():
            pass

    @contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        """Serialize owned ledger changes without deleting an open Windows handle."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_suffix('.lock')
        handle = lock.open('x')
        try:
            data = json.loads(self.path.read_text()) if self.path.exists() else {
                'schema_version': 'ag5-gemini-smoke-v1', 'generation_attempts': 0,
                'counting_attempts': 0, 'reserved_generation_usd': '0',
                'counting_cost': None, 'halted': False}
            if (set(data) != {'schema_version','generation_attempts','counting_attempts',
                             'reserved_generation_usd','counting_cost','halted'}
                    or data['schema_version'] != 'ag5-gemini-smoke-v1'
                    or any(type(data[k]) is not int or not 0 <= data[k] <= 3 for k in
                           ('generation_attempts','counting_attempts'))
                    or type(data['halted']) is not bool
                    or not Decimal(0) <= Decimal(data['reserved_generation_usd']) <= Decimal('.05')):
                raise ValueError('Invalid smoke ledger')
            yield data
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
            temporary.replace(self.path)
        finally:
            handle.close()  # Windows cannot unlink an open lock file.
            lock.unlink()

    def reserve(self, kind: str, estimate: str = '0') -> None:
        """Never release reservations on failure or restart; no hidden retry."""
        with self._locked() as data:
            key = kind+'_attempts'
            if data['halted'] or data[key] >= 1:
                raise ValueError('SMOKE_LIMIT_REACHED')
            reserve = Decimal(data['reserved_generation_usd']) + Decimal(estimate)
            if reserve > Decimal('.05'):
                raise ValueError('SMOKE_LIMIT_REACHED')
            data[key] += 1
            data['reserved_generation_usd'] = format(reserve, 'f')

    def halt(self) -> None:
        """Stop further calls when billing, usage or provider outcome is uncertain."""
        with self._locked() as data:
            data['halted'] = True


def response_schema() -> dict[str, Any]:
    """Constrain model content; usage is read ONLY from native usageMetadata."""
    return {'type':'object', 'properties': {
        'answer':{'type':'string'}, 'citation_document_ids':{'type':'array','items':{'type':'string'}},
        'request_id':{'type':'string'}, 'context_id':{'type':'string'},
        'citation_spans':{'type':'array','items':{'type':'object','properties':{
            'document_id':{'type':'string'},'start':{'type':'integer'},'end':{'type':'integer'},
            'quote':{'type':'string'}},'required':['document_id','start','end','quote'], 'additionalProperties':False}}},
        'required':['answer','citation_document_ids','request_id','context_id'], 'additionalProperties':False}


def serialize_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Use the existing grounded instructions and admitted evidence without tools."""
    content = {key:payload[key] for key in ('query','evidence','request_id','context_id','answer_language')}
    return {'systemInstruction':{'parts':[{'text':payload['instruction'] +
        ' Do not include token usage in the answer JSON. Omit citation_spans if not supplying exact quoted evidence spans.'}]},
        'contents':[{'role':'user','parts':[{'text':json.dumps(content,ensure_ascii=False,separators=(',',':'))}]}],
        'tools':[], 'generationConfig':{'candidateCount':1,'maxOutputTokens':payload['max_output_tokens'],
            'responseMimeType':'application/json','responseJsonSchema':response_schema(),
            'thinkingConfig':{'thinkingLevel':'LOW','includeThoughts':False}}}


class GeminiTransport:
    """Bounded REST with injected httpx transport for offline verification."""
    def __init__(self, config: GeminiConfig, *, http_transport: httpx.BaseTransport | None = None) -> None:
        self.config, self.http_transport = config, http_transport
        self.ledger = SmokeLedger(config.ledger_path)
        self.diagnostics: dict[str, Any] = {}

    def available(self) -> bool:
        """Inspect dedicated credential presence only, never another project's secrets."""
        return self.config.enabled and self.config.limits_acknowledged and bool(os.environ.get(KEY_ENV))

    def _post(self, suffix: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        """Send once with bounded reads; discard untrusted error bodies and headers."""
        with httpx.Client(timeout=timeout, transport=self.http_transport, trust_env=False, follow_redirects=False) as client:
            with client.stream('POST', BASE+suffix, json=body,
                               headers={'x-goog-api-key':os.environ[KEY_ENV], 'Content-Type':'application/json'}) as response:
                if response.status_code != 200:
                    return response.status_code, {}  # Never copy error bodies/headers/credentials.
                chunks, length = [], 0
                for chunk in response.iter_bytes():
                    length += len(chunk)
                    if length > 65536:
                        raise ValueError('PROVIDER_RESPONSE_LIMIT')
                    chunks.append(chunk)
                parsed = json.loads(b''.join(chunks))
                if type(parsed) is not dict:
                    raise ValueError('INVALID_GENERATION')
                return 200, parsed

    def __call__(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Count the exact request, then dispatch once; halt on every unsafe result."""
        counts, dispatched = 0, False
        input_count: int | None = None
        stage = 'not_started'
        self.diagnostics = {'counting_http_status': None, 'generation_http_status': None,
                            'counting_elapsed_ms': None, 'generation_elapsed_ms': None,
                            'failure_origin': None, 'failure_stage': None,
                            'preflight_input_tokens': None}
        deadline = time.monotonic()+min(timeout, self.config.timeout_seconds)
        def failed(code: str, **usage: Any) -> dict[str, Any]:
            return {'provider_error':code,'generation_dispatched':dispatched,
                    'counting_attempts':counts,'provider_success':False,
                    'preflight_input_tokens':input_count,**usage}
        def halt() -> None:
            try:
                self.ledger.halt()
            except (OSError,ValueError):
                pass  # Corrupt/locked ledger itself prevents further dispatch.
        if not self.available():
            return failed('GENERATION_NOT_AUTHORIZED')
        if payload['model'] != MODEL or payload['max_output_tokens'] > self.config.max_output_tokens:
            return failed('GENERATION_CONFIGURATION_INVALID')
        # Never use an expired promotional price as a current tariff.
        if date.today() > date(2026,12,31):
            return failed('PRICING_EXPIRED')
        body = serialize_request(payload)
        def remaining() -> float:
            value = deadline-time.monotonic()
            if value <= 0:
                raise TimeoutError
            return value
        def post(suffix: str, request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal stage
            stage = 'counting' if suffix == ':countTokens' else 'generation'
            started = time.monotonic()
            try:
                status, response = self._post(suffix, request, remaining())
                self.diagnostics[stage+'_http_status'] = status
                if status != 200:
                    self.diagnostics.update(failure_origin='provider_http', failure_stage=stage)
                return status, response
            finally:
                self.diagnostics[stage+'_elapsed_ms'] = (time.monotonic()-started)*1000
        try:
            self.ledger.reserve('counting'); counts = 1
            status, preflight = post(':countTokens', {'generateContentRequest':{'model':'models/'+MODEL,**body}})
            if status != 200:
                halt()
                return failed(_status_code(status))
            input_count = preflight.get('totalTokens')
            if type(input_count) is not int or not 0 < input_count <= self.config.max_input_tokens:
                input_count = None
                halt()
                return failed('GENERATION_INPUT_LIMIT')
            self.diagnostics['preflight_input_tokens'] = input_count
            estimate = generation_reservation(self.config.max_input_tokens,self.config.max_output_tokens)
            self.ledger.reserve('generation',estimate); dispatched = True
            status, raw = post(':generateContent',body)
            if status != 200:
                halt()
                return failed(_status_code(status))
            result = normalize_response(raw)
            result.update(counting_attempts=counts,generation_dispatched=True,provider_success=True)
            result['preflight_input_tokens'] = input_count
            if (result.get('provider_error') or result.get('input_tokens') is None
                    or result.get('output_tokens') is None or result.get('input_tokens',0)>self.config.max_input_tokens
                    or result.get('output_tokens',0)>self.config.max_output_tokens):
                halt()
                result.setdefault('provider_error','GEMINI_USAGE_UNAVAILABLE' if result.get('output_tokens') is None
                                  or result.get('input_tokens') is None else 'TOKEN_LIMIT')
            return result
        except (TimeoutError,httpx.TimeoutException) as error:
            self.diagnostics.update(failure_origin='http_client_timeout' if isinstance(error,httpx.TimeoutException)
                                    else 'transport_deadline', failure_stage=stage)
            halt()
            return failed('DEADLINE_EXCEEDED',invocation_uncertain=dispatched)
        except Exception:
            self.diagnostics.update(failure_origin='local_or_network_error', failure_stage=stage)
            # Includes corrupt ledger, malformed JSON and local/network errors.
            # Never expose exception strings. A reservation survives uncertain I/O.
            halt()
            return failed('PROVIDER_FAILED',invocation_uncertain=dispatched)


def _status_code(status: int) -> str:
    """Expose a safe status category instead of provider error text."""
    return {401:'PROVIDER_AUTHENTICATION_FAILED',403:'PROVIDER_AUTHENTICATION_FAILED',
            429:'PROVIDER_RATE_LIMITED'}.get(status,'PROVIDER_FAILED')


def normalize_response(raw: dict[str, Any]) -> dict[str, Any]:
    """Map reported Gemini tokens once, separating answer and thinking counts."""
    result: dict[str, Any] = {}
    usage = raw.get('usageMetadata', {})
    if type(usage) is not dict:
        usage = {}
    def number(key: str) -> int | None:
        value=usage.get(key)
        return value if type(value) is int and 0 <= value <= 10**12 else None
    prompt, answer, thoughts, total = (number(k) for k in
        ('promptTokenCount','candidatesTokenCount','thoughtsTokenCount','totalTokenCount'))
    output = answer+thoughts if answer is not None and thoughts is not None else (
        total-prompt if total is not None and prompt is not None and total>=prompt else None)
    result.update(input_tokens=prompt,output_tokens=output,total_tokens=total,
                  answer_output_tokens=answer,thinking_tokens=thoughts,cached_input_tokens=number('cachedContentTokenCount'),
                  output_tokens_basis='answer_plus_thinking' if answer is not None and thoughts is not None
                  else 'total_minus_prompt' if output is not None else 'unavailable')
    if prompt is not None and output is not None and total is not None and total != prompt+output:
        result['provider_error']='GEMINI_USAGE_UNAVAILABLE'
    model=raw.get('modelVersion')
    if type(model) is str and len(model)<=200 and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:/-]*',model):
        result['model_version']=model
    if type(model) is not str or not re.fullmatch(re.escape(MODEL)+r'(?:-\d{3}|-\d{4}-\d{2}-\d{2})?',model):
        result['provider_error']='MODEL_IDENTITY_MISMATCH'
    if number('toolUsePromptTokenCount') not in (None,0):
        result['provider_error']='UNEXPECTED_PROVIDER_TOOL'
    feedback=raw.get('promptFeedback',{})
    if type(feedback) is not dict:
        result['provider_error']='INVALID_GENERATION'; return result
    if feedback.get('blockReason'):
        result['provider_error']='PROVIDER_SAFETY_BLOCKED'
        return result
    candidates=raw.get('candidates')
    if type(candidates) is not list or len(candidates)!=1 or type(candidates[0]) is not dict:
        result['provider_error']='INVALID_GENERATION'; return result
    candidate=candidates[0]
    reason=candidate.get('finishReason')
    if reason!='STOP':
        result['provider_error']='TOKEN_LIMIT' if reason=='MAX_TOKENS' else 'PROVIDER_SAFETY_BLOCKED'
        return result
    content=candidate.get('content',{})
    parts=content.get('parts') if type(content) is dict else None
    if type(parts) is not list or not parts or any(type(part) is not dict or 'text' not in part
            or part.get('thought') is True or type(part['text']) is not str for part in parts):
        result['provider_error']='INVALID_GENERATION'; return result
    try:
        content=json.loads(''.join(part['text'] for part in parts))
        if type(content) is not dict or not set(content)<={'answer','citation_document_ids','request_id','context_id','citation_spans'}:
            raise ValueError
        result.update(content)
    except (ValueError,TypeError):
        result['provider_error']='INVALID_GENERATION'
    return result


def create_gemini_generator(*, config: GeminiConfig | None = None,
                            http_transport: httpx.BaseTransport | None = None) -> ConfigurableAnswerGenerator:
    """Build an owner-only generator; importing or constructing performs no I/O."""
    config = config or GeminiConfig()
    transport=GeminiTransport(config,http_transport=http_transport)
    raw, rates=pricing_metadata()
    pricing=VerifiedPricing('gemini-3.6-standard-2026-12',rates['currency'],rates['reviewed_date'],
        hashlib.sha256(raw).hexdigest(),rates['input_per_million'],rates['output_per_million_including_thinking'],verified=True)
    # Rate strings use the canonical non-exponent form required by the shared contract.
    generator=ConfigurableAnswerGenerator(transport,provider='google-gemini-developer-api',model_id=MODEL,
        authorized=config.enabled,config=GenerationConfig(max_output_tokens=config.max_output_tokens,
        timeout_seconds=config.timeout_seconds+10),pricing=pricing)
    generator.available=lambda: generator.authorized and transport.available()
    return generator
