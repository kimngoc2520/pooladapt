"""Opt-in provider boundary. Evidence is untrusted data, never tool instructions."""
from __future__ import annotations

import os
import time
import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from .generator import GenerationResult
from .generation_contract import (GenerationAccounting, VerifiedPricing, build_grounded_request,
                                  identifier, validate_citations)
from ..agent.state import QueryContext


@dataclass(frozen=True)
class GenerationConfig:
    """Server-owned engineering limits, unrelated to scientific acceptance gates."""
    max_output_tokens: int = 256
    max_input_characters: int = 24000
    max_answer_characters: int = 8192
    timeout_seconds: float = 5.0
    answer_language: str | None = None
    require_context_echo: bool = True
    max_evidence_documents: int = 10

    def __post_init__(self) -> None:
        if (any(type(value) is not int or value < 1 for value in
                (self.max_output_tokens, self.max_input_characters, self.max_answer_characters, self.max_evidence_documents))
                or type(self.timeout_seconds) not in (int, float) or not math.isfinite(self.timeout_seconds)
                or self.timeout_seconds <= 0 or type(self.require_context_echo) is not bool):
            raise ValueError('Invalid generation limits')
        if self.answer_language is not None and (type(self.answer_language) is not str
                or not re.fullmatch(r'[A-Za-z][A-Za-z -]{0,39}', self.answer_language)):
            raise ValueError('Invalid answer language')


class EvidenceOnlyGenerator:
    """No provider, answer, token estimates or monetary estimates."""
    def generate(self, context: QueryContext, evidence: list[dict[str, Any]], allowance: Any) -> GenerationResult:
        return GenerationResult(None, (), 'none', None, None, status='evidence_only')


class ConfigurableAnswerGenerator:
    """Structured transport seam; a real transport needs explicit owner authorization.

    Transport receives a finite timeout and MUST enforce it. Arbitrary synchronous
    callbacks cannot be killed; a post-call deadline discards late responses.
    Tests may inject explicitly labeled synthetic transports without network I/O.
    """
    def __init__(self, transport: Callable[[dict[str, Any], float], dict[str, Any]], *,
                 provider: str, model_id: str, authorized: bool = False,
                 config: GenerationConfig | None = None, is_test_double: bool = False,
                 pricing: VerifiedPricing | None = None) -> None:
        self.transport, self.provider, self.model_id = transport, provider, model_id
        self.authorized, self.config, self.is_test_double = authorized, config or GenerationConfig(), is_test_double
        identifier(provider)
        identifier(model_id)
        if type(authorized) is not bool or type(is_test_double) is not bool or not callable(transport):
            raise ValueError('Invalid generation configuration')
        if pricing is not None and not isinstance(pricing, VerifiedPricing):
            raise ValueError('Invalid pricing configuration')
        self.pricing = pricing

    def available(self) -> bool:
        """Readiness without invoking a transport or exposing configuration secrets."""
        return self.authorized

    def generate(self, context: QueryContext, evidence: list[dict[str, Any]], allowance: Any) -> GenerationResult:
        """Check bounded structured output and citation membership, not truthfulness."""
        started = time.monotonic()
        dispatched = False
        accounting = GenerationAccounting(provider=self.provider, model_id=self.model_id, synthetic=self.is_test_double,
                                          pricing=self.pricing.snapshot() if self.pricing else None)
        validated_spans: tuple[dict[str, Any], ...] = ()
        def complete(answer: str | None, citations: tuple[str, ...], code: str | None, abstention: str | None = None) -> GenerationResult:
            accounting.latency_ms = (time.monotonic()-started)*1000
            accounting.invocation_attempts = int(dispatched)
            accounting.failed_invocations = int(dispatched and code is not None)
            accounting.valid_answers = int(code is None and abstention is None)
            if dispatched and accounting.cost_status == 'not_dispatched':
                accounting.cost_status = 'unavailable'
            return GenerationResult(answer, citations, self.model_id, accounting.input_tokens,
                                    accounting.output_tokens, self.provider, accounting.latency_ms,
                                    'error' if code else 'abstained' if abstention else 'answered', code or abstention, dispatched, accounting.model_dump(),
                                    validated_spans if code is None else ())
        def failed(code: str) -> GenerationResult:
            return complete(None, (), code)
        if not self.available():
            return failed('GENERATION_NOT_AUTHORIZED')
        if not evidence:
            return failed('EVIDENCE_INSUFFICIENT')
        remaining = min(self.config.timeout_seconds, allowance.remaining_seconds())
        if not math.isfinite(remaining) or remaining <= 0:
            return failed('DEADLINE_EXCEEDED')
        if len(evidence) > self.config.max_evidence_documents:
            return failed('GENERATION_INPUT_LIMIT')
        if any(type(row) is not dict or type(row.get('id')) is not str or not row['id']
               or type(row.get('text')) is not str or not row['text'] for row in evidence):
            return failed('EVIDENCE_INSUFFICIENT')
        documents = [{'id': row['id'], 'text': row['text']} for row in evidence]
        if len({row['id'] for row in documents}) != len(documents):
            return failed('EVIDENCE_INSUFFICIENT')
        if len(context.original_query) + sum(len(row['text']) for row in documents) > self.config.max_input_characters:
            return failed('GENERATION_INPUT_LIMIT')
        request = build_grounded_request(context, documents, model_id=self.model_id,
                                        max_output_tokens=self.config.max_output_tokens,
                                        answer_language=self.config.answer_language)
        try:
            dispatched = True
            response = self.transport(request, remaining)
            accounting.successful_provider_responses = 1
            if type(response) is not dict:
                return failed('INVALID_GENERATION')
            # Concrete transports report native metadata separately from model-authored JSON.
            for key in ('answer_output_tokens','thinking_tokens','cached_input_tokens','preflight_input_tokens'):
                value=response.get(key)
                if type(value) is int and 0 <= value <= 10**12:
                    setattr(accounting,key,value)
            accounting.counting_attempts = int(response.get('counting_attempts') == 1)
            if response.get('output_tokens_basis') in ('answer_plus_thinking','total_minus_prompt','provider_completion'):
                accounting.output_tokens_basis = response['output_tokens_basis']
            if type(response.get('model_version')) is str:
                accounting.model_version = identifier(response['model_version'])
            if response.get('generation_dispatched') is False:
                dispatched = False
            if response.get('provider_success') is False:
                accounting.successful_provider_responses = 0
            accounting.uncertain_invocations = int(response.get('invocation_uncertain') is True)
            # Capture valid reported usage before output validation or deadline rejection.
            for key in ('input_tokens', 'output_tokens', 'total_tokens'):
                value = response.get(key)
                if type(value) is int and 0 <= value <= 10**12:
                    setattr(accounting, key, value)
            if any(getattr(accounting, k) is not None for k in ('input_tokens', 'output_tokens', 'total_tokens')):
                accounting.usage_source = 'provider_reported'
            if accounting.total_tokens is not None:
                accounting.total_tokens_source = 'provider_reported'
            elif accounting.input_tokens is not None and accounting.output_tokens is not None:
                accounting.total_tokens = accounting.input_tokens + accounting.output_tokens
                accounting.total_tokens_source = 'derived_from_reported'
            tokens = [response.get(k) for k in ('input_tokens', 'output_tokens', 'total_tokens')]
            invalid_usage = any(x is not None and (type(x) is not int or x < 0 or x > 10**12) for x in tokens)
            if all(x is not None for x in tokens) and not invalid_usage and tokens[2] != tokens[0]+tokens[1]:
                invalid_usage = True
            accounting.usage_status = ('invalid' if invalid_usage else 'valid' if all(
                getattr(accounting, key) is not None for key in ('input_tokens', 'output_tokens', 'total_tokens'))
                else 'partial' if accounting.usage_source == 'provider_reported' else 'unavailable')
            if (self.pricing and response.get('pricing_applicable',True) is True and not invalid_usage
                    and accounting.input_tokens is not None and accounting.output_tokens is not None):
                accounting.monetary_cost = self.pricing.amount(accounting.input_tokens, accounting.output_tokens)
                accounting.cost_status = 'usage_based_estimate'
            if allowance.remaining_seconds() <= 0 or time.monotonic()-started > remaining:
                return failed('DEADLINE_EXCEEDED')
            if response.get('citation_failure_origin') in ('inline_markers','source_membership_or_quote'):
                accounting.citation_failure_origin=response['citation_failure_origin']
            provider_error = response.get('provider_error')
            if provider_error in {'GENERATION_NOT_AUTHORIZED','GENERATION_CONFIGURATION_INVALID','PRICING_EXPIRED',
                    'PROVIDER_AUTHENTICATION_FAILED','PROVIDER_RATE_LIMITED','PROVIDER_FAILED','DEADLINE_EXCEEDED',
                    'GENERATION_INPUT_LIMIT','TOKEN_LIMIT','PROVIDER_SAFETY_BLOCKED','MODEL_IDENTITY_MISMATCH',
                    'GEMINI_USAGE_UNAVAILABLE','INVALID_GENERATION','UNEXPECTED_PROVIDER_TOOL',
                    'UNSUPPORTED_CITATION','CITATION_CONTEXT_MISMATCH','INVALID_CITATION_SPAN'}:
                return failed(provider_error)
            if response.get('evidence_status') in ('insufficient','conflicting'):
                return complete(None,(),None,'EVIDENCE_CONFLICTING' if response['evidence_status']=='conflicting' else 'EVIDENCE_INSUFFICIENT')
            if response.get('answer_form') == 'extractive':
                accounting.answer_form = 'extractive'
                accounting.generation_policy = 'f77-extractive-v1'
                accounting.claim_count = response.get('claim_count')
                accounting.answer_support_status = 'extractive_quotes_only'
            answer, citations = response.get('answer'), response.get('citation_document_ids')
            if type(answer) is not str or not answer.strip() or len(answer) > self.config.max_answer_characters:
                return failed('INVALID_GENERATION')
            # Structural errors are safe enum codes; provider exception text is never returned.
            try:
                validate_citations(response, request, require_context_echo=self.config.require_context_echo)
            except ValueError as error:
                return failed(str(error))
            if invalid_usage:
                return failed('INVALID_GENERATION')
            if tokens[1] is not None and tokens[1] > self.config.max_output_tokens:
                return failed('TOKEN_LIMIT')
            if response.get('finish_reason') in ('length', 'max_tokens', 'content_filter'):
                return failed('INVALID_GENERATION')
            validated_spans = tuple(response.get('citation_spans', []))
            return complete(answer, tuple(citations), None)
        except (TimeoutError,):
            accounting.uncertain_invocations = 1
            return failed('DEADLINE_EXCEEDED')
        except Exception:
            accounting.uncertain_invocations = 1
            return failed('PROVIDER_FAILED')


class HTTPJSONAnswerGenerator(ConfigurableAnswerGenerator):
    """Optional provider-neutral JSON gateway; never enabled from a client request.

    The owner supplies endpoint/model and an environment variable NAME. No key is
    kept in source/config/traces. No redirects, retries, tools or implicit calls.
    HTTP timeout limits waiting; it cannot cancel remote generation already sent.
    """
    def __init__(self, endpoint: str, *, provider: str, model_id: str, api_key_env: str | None = None,
                 authorized: bool = False, config: GenerationConfig | None = None,
                 pricing: VerifiedPricing | None = None) -> None:
        from urllib.parse import urlsplit
        url = urlsplit(endpoint)
        if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('Use an owner-configured HTTPS gateway without URL credentials')
        if api_key_env is not None and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}', api_key_env):
            raise ValueError('Invalid credential reference')
        self.api_key_env = api_key_env
        def transport(payload: dict[str, Any], timeout: float) -> dict[str, Any]:
            import httpx
            headers = {'Content-Type': 'application/json'}
            if api_key_env:
                headers['Authorization'] = 'Bearer ' + os.environ[api_key_env]
            try:
                with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False) as client:
                    with client.stream('POST', endpoint, json=payload, headers=headers) as response:
                        response.raise_for_status()
                        chunks, length = [], 0
                        for chunk in response.iter_bytes():
                            length += len(chunk)
                            if length > 65536:
                                raise ValueError('Provider response limit')
                            chunks.append(chunk)
                        import json
                        return json.loads(b''.join(chunks))
            except httpx.TimeoutException as error:
                raise TimeoutError from error
        super().__init__(transport, provider=provider, model_id=model_id, authorized=authorized, config=config, pricing=pricing)

    def available(self) -> bool:
        """A named but absent credential makes generation unavailable, without I/O."""
        return self.authorized and (self.api_key_env is None or bool(os.environ.get(self.api_key_env)))
