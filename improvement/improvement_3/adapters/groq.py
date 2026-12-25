"""Explicitly enabled Groq Chat Completions transport; one request and no fallback."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import httpx

from .generation_contract import OFFSET_SPAN_INSTRUCTION, VerifiedPricing, validate_citations
from .generation_provider import ConfigurableAnswerGenerator, GenerationConfig

MODEL = 'openai/gpt-oss-20b'
ENDPOINT = 'https://api.groq.com/openai/v1/chat/completions'
KEY_ENV = 'POOLADAPT_GROQ_API_KEY'
PRICING_PATH = Path(__file__).resolve().parents[1]/'configs/groq_pricing_2026_12.json'
DEFAULT_LEDGER = Path('results/improvement_3/ag5/ag5_1b/groq_1/smoke_ledger.json')


def pricing() -> VerifiedPricing:
    """Bind a dated uncached estimate to the exact provider, model and service tier."""
    raw = PRICING_PATH.read_bytes();rates = json.loads(raw)
    if (rates['provider'] != 'groq' or rates['model'] != MODEL or rates['service_tier'] != 'on_demand'
            or rates['currency'] != 'USD' or not date.fromisoformat(rates['reviewed_date']) <= date.today()
            <= date.fromisoformat(rates['review_valid_through'])):
        raise ValueError('Groq tariff identity/date mismatch')
    return VerifiedPricing('groq-gpt-oss-20b-on-demand-2026-12','USD',rates['reviewed_date'],
                           hashlib.sha256(raw).hexdigest(),rates['input_per_million'],rates['output_per_million'],verified=True)


def response_schema() -> dict[str, Any]:
    """Request exact quotes only; backend resolves offsets, and [] omits spans."""
    fields = {'answer':{'type':'string'},'citation_document_ids':{'type':'array','items':{'type':'string'}},
              'request_id':{'type':'string'},'context_id':{'type':'string'},
              'citation_spans':{'type':'array','items':{'type':'object','properties':{
                  'document_id':{'type':'string'},'quote':{'type':'string'}},
                  'required':['document_id','quote'],'additionalProperties':False}}}
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}


def serialize_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep untrusted evidence in user data and request strict, grounded JSON only."""
    content = {key:payload[key] for key in ('query','evidence','request_id','context_id','answer_language')}
    instruction = payload['instruction'].replace(OFFSET_SPAN_INSTRUCTION,
        'Optional citation_spans contain only document_id and quote. Copy each nonempty quote '
        'verbatim from that cited document in the supplied evidence, without normalization. '
        'Choose a quote occurring exactly once in that document. Do not calculate or return '
        'character offsets; the backend resolves them. Use citation_spans=[] to omit optional spans. ')
    return {'model':MODEL,'messages':[
        {'role':'system','content':instruction+' Return JSON only. Do not include usage estimates. '
         'Use citation_spans=[] when not supplying exact quoted evidence spans.'},
        {'role':'user','content':json.dumps(content,ensure_ascii=False,separators=(',',':'))}],
        'response_format':{'type':'json_schema','json_schema':{'name':'grounded_answer','strict':True,'schema':response_schema()}},
        'reasoning_effort':'low','include_reasoning':False,'max_completion_tokens':payload['max_output_tokens'],
        'n':1,'stream':False,'service_tier':'on_demand','tools':[],'tool_choice':'none'}


@dataclass(frozen=True)
class GroqConfig:
    """Local smoke controls; planning tokens are not a counted preflight or hard bill."""
    enabled: bool = False
    limits_acknowledged: bool = False
    timeout_seconds: float = 120.0
    max_output_tokens: int = 1024
    max_request_bytes: int = 12000
    planning_input_tokens: int = 3000
    ledger_path: Path = DEFAULT_LEDGER
    authorization_id: str = 'groq_1'
    citation_diagnostics: bool = False
    require_quotes: bool = False

    def __post_init__(self) -> None:
        if (type(self.enabled) is not bool or type(self.limits_acknowledged) is not bool
                or type(self.timeout_seconds) not in (int,float) or not math.isfinite(self.timeout_seconds)
                or not 0 < self.timeout_seconds <= 120
                or type(self.max_output_tokens) is not int or not 1 <= self.max_output_tokens <= 1024
                or type(self.max_request_bytes) is not int or not 1 <= self.max_request_bytes <= 12000
                or type(self.planning_input_tokens) is not int or not 1 <= self.planning_input_tokens <= 3000
                or self.authorization_id not in {'groq_1','groq_citation_recovery_1','f7_4_live'}
                or type(self.citation_diagnostics) is not bool
                or type(self.require_quotes) is not bool
                or (self.citation_diagnostics and self.authorization_id != 'groq_citation_recovery_1')):
            raise ValueError('Invalid Groq smoke configuration')


class GroqLedger:
    """Reserve exactly one attempt before I/O; failures and restarts consume it."""
    def __init__(self, path: Path, authorization_id: str = 'groq_1') -> None:
        self.path, self.authorization_id = path, authorization_id

    def reserve(self, amount: str) -> None:
        """Exclusive creation provides a fail-closed allowance without old-ledger reuse."""
        if not Decimal('0') <= Decimal(amount) <= Decimal('0.05'):
            raise ValueError('Local reservation exceeds approved spending constraint')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('x',encoding='utf-8') as handle:
            json.dump({'authorization':self.authorization_id,'generation_attempts':1,'counting_attempts':0,
                       'reserved_generation_usd':amount,'further_dispatch_allowed':False},handle,indent=2)


def resolve_quote_spans(content: dict[str, Any], payload: dict[str, Any],
                        diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve unique literal quotes in exact request text; never repair or guess.

    Offsets use Python code points and an exclusive end. Even overlapping second
    occurrences are ambiguous. Diagnostics contain bounded enums/counts only.
    """
    details = diagnostics if diagnostics is not None else {}
    details.update(status='checking',span_count=0)
    try:
        validate_citations({k:v for k,v in content.items() if k != 'citation_spans'},
                           payload,require_context_echo=True)
        spans = content.get('citation_spans',[])
        if type(spans) is not list or len(spans) > 100:
            details['reason'] = 'span_shape'
            raise ValueError('INVALID_CITATION_SPAN')
        details['span_count'] = len(spans)
        documents = {row['id']:row['text'] for row in payload['evidence']}
        resolved = []
        for index,span in enumerate(spans):
            details['span_index'] = index
            if type(span) is not dict or set(span) != {'document_id','quote'}:
                details['reason'] = 'span_shape'
                raise ValueError('INVALID_CITATION_SPAN')
            doc,quote = span['document_id'],span['quote']
            if type(doc) is not str or doc not in content['citation_document_ids']:
                details['reason'] = 'uncited_document'
                raise ValueError('INVALID_CITATION_SPAN')
            if type(quote) is not str or not quote:
                details['reason'] = 'empty_or_invalid_quote'
                raise ValueError('INVALID_CITATION_SPAN')
            text = documents[doc]
            start = text.find(quote)
            matches = 0 if start < 0 else 2 if text.find(quote,start+1) >= 0 else 1
            details['match_count_capped'] = matches
            if matches != 1:
                details['reason'] = 'quote_missing' if matches == 0 else 'quote_ambiguous'
                raise ValueError('INVALID_CITATION_SPAN')
            resolved.append({'document_id':doc,'start':start,'end':start+len(quote),'quote':quote})
        result = {k:v for k,v in content.items() if k != 'citation_spans'}
        if resolved:
            result['citation_spans'] = resolved
        validate_citations(result,payload,require_context_echo=True)
        details['status'] = 'resolved' if resolved else 'omitted'
        return result
    except ValueError as error:
        details.update(status='rejected',error_code=str(error))
        raise


def normalize_response(raw: dict[str, Any], payload: dict[str, Any],
                       diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize native completion totals once, before output/citation validation."""
    usage = raw.get('usage',{});usage = usage if type(usage) is dict else {}
    def number(value: Any) -> int | None:
        return value if type(value) is int and 0 <= value <= 10**12 else None
    prompt,completion,total = (number(usage.get(key)) for key in ('prompt_tokens','completion_tokens','total_tokens'))
    details = usage.get('completion_tokens_details',{})
    thoughts = number(details.get('reasoning_tokens')) if type(details) is dict else None
    cached = usage.get('prompt_tokens_details',{})
    result = {'input_tokens':prompt,'output_tokens':completion,'total_tokens':total,
              'thinking_tokens':thoughts,'answer_output_tokens':completion-thoughts if completion is not None
              and thoughts is not None and thoughts <= completion else None,
              'cached_input_tokens':number(cached.get('cached_tokens')) if type(cached) is dict else None,
              'output_tokens_basis':'provider_completion','provider_success':True}
    if (any(v is None for v in (prompt,completion,total)) or total != prompt+completion
            or (thoughts is not None and completion is not None and thoughts > completion)):
        result['provider_error'] = 'INVALID_GENERATION'
        # Inconsistent reasoning metadata must not create a monetary claim.
        if thoughts is not None and completion is not None and thoughts > completion:
            result['output_tokens'] = None
    if raw.get('model') != MODEL:
        result['provider_error'] = 'MODEL_IDENTITY_MISMATCH'
        result['pricing_applicable'] = False
    else:
        result['model_version'] = MODEL
    if raw.get('executed_tools'):
        result['provider_error'] = 'UNEXPECTED_PROVIDER_TOOL'
    choices = raw.get('choices')
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        result['provider_error'] = 'INVALID_GENERATION';return result
    choice = choices[0];message = choice.get('message',{})
    if type(message) is not dict:
        result['provider_error'] = 'INVALID_GENERATION';return result
    if message.get('tool_calls') or message.get('function_call'):
        result['provider_error'] = 'UNEXPECTED_PROVIDER_TOOL';return result
    if message.get('refusal'):
        result['provider_error'] = 'PROVIDER_SAFETY_BLOCKED';return result
    if choice.get('finish_reason') != 'stop':
        result['provider_error'] = 'TOKEN_LIMIT' if choice.get('finish_reason') == 'length' else 'PROVIDER_SAFETY_BLOCKED'
        return result
    try:
        content = json.loads(message['content'])
        if type(content) is not dict or set(content) != set(response_schema()['properties']):
            raise ValueError
        if type(content['citation_spans']) is not list:
            raise ValueError
        try:
            result.update(resolve_quote_spans(content,payload,diagnostics))
        except ValueError as error:
            # Native usage is already recorded; citation rejection is not a lost response.
            result['provider_error'] = str(error)
    except (ValueError,TypeError,KeyError):
        result['provider_error'] = 'INVALID_GENERATION'
    return result


class GroqTransport:
    """Direct REST seam with injectable offline HTTP, no retries or substitutions."""
    def __init__(self, config: GroqConfig, http_transport: httpx.BaseTransport | None = None,
                 reserve: Callable[[str], None] | None = None) -> None:
        self.config,self.http_transport = config,http_transport
        if config.authorization_id == 'f7_4_live' and reserve is None:
            raise ValueError('LIVE_DURABLE_ALLOWANCE_REQUIRED')
        self.reserve = reserve
        self.ledger = GroqLedger(config.ledger_path,config.authorization_id)
        self.diagnostics: dict[str, Any] = {}

    def available(self) -> bool:
        """Check only dedicated credential presence and explicit owner switches."""
        return self.config.enabled and self.config.limits_acknowledged and bool(os.environ.get(KEY_ENV,'').strip())

    def __call__(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Bound local bytes/output/calls; report unknown remote outcomes honestly."""
        dispatched = False
        def failed(code: str, uncertain: bool = False) -> dict[str, Any]:
            return {'provider_error':code,'provider_success':False,'generation_dispatched':dispatched,
                    'invocation_uncertain':uncertain,'counting_attempts':0}
        self.diagnostics = {'http_status':None,'failure_origin':None,'counting_attempts':0}
        if not self.available():
            return failed('GENERATION_NOT_AUTHORIZED')
        if payload.get('model') != MODEL or payload['max_output_tokens'] > self.config.max_output_tokens:
            return failed('GENERATION_CONFIGURATION_INVALID')
        body = serialize_request(payload)
        if self.config.require_quotes:
            body['messages'][0]['content'] += ' Every cited document must have an exact unique supporting quote in citation_spans. Empty citation_spans cannot support an answer.'
        encoded = json.dumps(body,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        if len(encoded) > self.config.max_request_bytes:
            return failed('GENERATION_INPUT_LIMIT')
        try:
            tariff = pricing()
            (self.reserve or self.ledger.reserve)(tariff.amount(self.config.planning_input_tokens,self.config.max_output_tokens))
            dispatched = True
            started = time.monotonic();deadline = started+min(timeout,self.config.timeout_seconds)
            with httpx.Client(timeout=min(timeout,self.config.timeout_seconds),transport=self.http_transport,
                              follow_redirects=False,trust_env=False) as client:
                with client.stream('POST',ENDPOINT,content=encoded,headers={
                        'Authorization':'Bearer '+os.environ[KEY_ENV],'Content-Type':'application/json'}) as response:
                    self.diagnostics['http_status'] = response.status_code
                    if response.status_code != 200:
                        self.diagnostics['failure_origin'] = 'provider_http'
                        return failed({401:'PROVIDER_AUTHENTICATION_FAILED',403:'PROVIDER_AUTHENTICATION_FAILED',
                                       429:'PROVIDER_RATE_LIMITED'}.get(response.status_code,'PROVIDER_FAILED'))
                    chunks: list[bytes] = [];length = 0
                    for chunk in response.iter_bytes():
                        length += len(chunk)
                        if length > 65536:
                            raise ValueError('Response limit')
                        chunks.append(chunk)
                    raw = json.loads(b''.join(chunks))
                    if type(raw) is not dict:
                        raise ValueError('Invalid response')
                    citation_details: dict[str, Any] | None = {} if self.config.citation_diagnostics else None
                    result = normalize_response(raw,payload,citation_details)
                    if self.config.require_quotes and not result.get('provider_error'):
                        spans = result.get('citation_spans', [])
                        if not spans or {row['document_id'] for row in spans} != set(result.get('citation_document_ids', [])):
                            result['provider_error'] = 'INVALID_CITATION_SPAN'
                    if citation_details is not None:
                        self.diagnostics['citation_resolution'] = citation_details
                    result.update(generation_dispatched=True,counting_attempts=0)
                    if time.monotonic() >= deadline:
                        result['provider_error'] = 'DEADLINE_EXCEEDED'
                    if ((result.get('input_tokens') or 0) > self.config.planning_input_tokens
                            or (result.get('output_tokens') or 0) > self.config.max_output_tokens):
                        result['provider_error'] = 'TOKEN_LIMIT'
                    return result
        except FileExistsError:
            return failed('GENERATION_NOT_AUTHORIZED')
        except (TimeoutError,httpx.TimeoutException):
            self.diagnostics['failure_origin'] = 'http_client_timeout'
            return failed('DEADLINE_EXCEEDED',dispatched)
        except Exception:
            self.diagnostics['failure_origin'] = 'local_or_network_error'
            return failed('PROVIDER_FAILED',dispatched)


def create_groq_generator(*, config: GroqConfig | None = None,
                          http_transport: httpx.BaseTransport | None = None,
                          reserve: Callable[[str], None] | None = None) -> ConfigurableAnswerGenerator:
    """Use the existing grounded/cited generator and numerical accounting contract."""
    config = config or GroqConfig()
    transport = GroqTransport(config,http_transport,reserve)
    generator = ConfigurableAnswerGenerator(transport,provider='groq',model_id=MODEL,authorized=config.enabled,
        config=GenerationConfig(max_output_tokens=config.max_output_tokens,timeout_seconds=config.timeout_seconds+10),
        pricing=pricing())
    generator.available = lambda: generator.authorized and transport.available()
    if config.authorization_id == 'f7_4_live':
        generator.config = GenerationConfig(max_output_tokens=config.max_output_tokens, timeout_seconds=config.timeout_seconds,
                                            max_evidence_documents=3, max_input_characters=6000)
        generator.bounded_live_evidence = True
    return generator
