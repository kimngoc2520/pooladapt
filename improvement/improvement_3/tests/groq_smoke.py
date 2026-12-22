"""Prepare exact fictional Groq scope offline; one live request needs fresh approval."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..adapters.groq import ENDPOINT,KEY_ENV,MODEL,GroqConfig,create_groq_generator,pricing,serialize_request
from ..adapters.generation_contract import build_grounded_request
from ..agent.state import QueryContext

OUT = Path('results/improvement_3/ag5/ag5_1b/groq_1')
QUESTION = 'According to these fictional garden notes, what do amber flowers need?'


def document(index: int) -> dict[str,str]:
    """Use only the same previously approved handcrafted fictional garden notes."""
    return {'id':f'AG3-HANDCRAFT-{index:03}',
            'text':f'Garden note {index}: amber flowers need water and sunlight. Handcrafted fictional fixture.'}


def comparable(body: dict[str,Any]) -> dict[str,Any]:
    """Normalize ephemeral correlations without changing content, schema or instructions."""
    body = json.loads(json.dumps(body))
    content = json.loads(body['messages'][1]['content'])
    content.update(request_id='<runtime-32-hex-request-id>',context_id='<runtime-64-hex-context-id>')
    body['messages'][1]['content'] = json.dumps(content,ensure_ascii=False,separators=(',',':'))
    return body


def prepare(*, authorization_id: str = 'groq_1', citation_diagnostics: bool = False) -> dict[str,Any]:
    """Freeze one bounded completion request; no secret lookup or provider calls."""
    request = build_grounded_request(QueryContext('0'*32,QUESTION,QUESTION),[document(i) for i in range(10)],
                                     model_id=MODEL,max_output_tokens=1024,answer_language=None)
    return {'status':'AWAITING_EXPLICIT_GROQ_SMOKE_APPROVAL','authorization_id':authorization_id,
            'provider':'groq','model':MODEL,'endpoint':ENDPOINT,'body':comparable(serialize_request(request)),
            'max_generation_attempts':1,'counting_calls':0,'discovery_calls':0,'automatic_retries':False,
            'model_or_provider_substitution':False,'tools_or_search':False,'billing_plan_changes':False,
            'max_request_utf8_bytes':12000,'planning_input_tokens':3000,'requested_completion_tokens':1024,
            'timeouts':{'transport_seconds':120,'generator_seconds':130,'api_engine_ms':180000},
            'citation_policy':'Optional document_id/quote pairs; unique literal match resolved by backend; no model offsets',
            'citation_diagnostics':{'enabled':citation_diagnostics,'synthetic_only':True,
                'allowed_fields':['status','span_count','span_index','match_count_capped','reason','error_code'],
                'raw_text_ids_quotes_offsets_credentials':False},
            'pricing':pricing().snapshot(),'planned_reservation_usd':pricing().amount(3000,1024),
            'requested_spending_constraint_usd':'0.05',
            'limits_caveat':'One local dispatch and request-byte/output bounds, not a provider billing cap. '
                'No counted preflight: 3000 is a planning estimate; over-limit reported usage is rejected after the fact. '
                'Reasoning is included in native completion totals, never added twice. Errors/timeouts may incur charges. '
                'Full uncached estimate may exceed discounted billing; missing usage/cost stays unknown.',
            'provenance':'Existing synthetic retrieval/CE fixtures with the same fictional garden query and evidence; '
                'only future Groq generation would be real. No benchmark/private text or scientific CE measurement.'}


def execute(digest: str, *, out: Path | None = None, authorization_id: str = 'groq_1',
            citation_diagnostics: bool = False) -> int:
    """Run controls and exactly one explicitly approved answer via existing API flow."""
    from fastapi.testclient import TestClient
    from improvement.improvement_2.cross_domain.scripts.run_cross_domain import candidate_features
    from ..api.dependencies import ServiceLimits
    from ..api.schemas import QueryResponse
    from .fixtures import SyntheticRetriever
    from .test_api import app_for,resources
    from .test_incremental import AfterPairs

    out = OUT if out is None else out
    def scope() -> dict[str,Any]:
        return prepare(authorization_id=authorization_id,citation_diagnostics=citation_diagnostics)
    path = out/'approval_request.json'
    if digest != hashlib.sha256(path.read_bytes()).hexdigest() or json.loads(path.read_text()) != scope():
        raise ValueError('Exact new Groq approval required')
    if (out/'smoke_ledger.json').exists() or (out/'real_provider_smoke.json').exists():
        raise ValueError('Groq allowance already reserved or result exists; never reset or retry')
    if not (os.environ.get('POOLADAPT_GROQ_ENABLED') == '1'
            and os.environ.get('POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED') == '1' and os.environ.get(KEY_ENV)):
        raise ValueError('Owner enablement, acknowledgement and dedicated Groq credential required')
    class GardenFixture(SyntheticRetriever):
        def retrieve(self, context):
            result = super().retrieve(context)
            for i,row in enumerate(result.pool):
                row.update(document(i),title='Invented garden notes')
            result.features.candidates = candidate_features(context.request_id,result.pool)
            return result
    generator = create_groq_generator(config=GroqConfig(enabled=True,limits_acknowledged=True,
                                                        ledger_path=out/'smoke_ledger.json',
                                                        authorization_id=authorization_id,
                                                        citation_diagnostics=citation_diagnostics))
    transport = generator.transport
    def gated(payload,timeout):
        if comparable(serialize_request(payload)) != scope()['body']:
            raise ValueError('Unapproved provider payload')
        return transport(payload,timeout)
    generator.transport = gated
    resource = resources(retriever=GardenFixture(),evaluator=AfterPairs(20),generator=generator)
    with TestClient(app_for(out/'owned_smoke',resource,ServiceLimits(duration_ms=180000,
                                                                  external_generation_authorized=True))) as client:
        evidence = client.post('/query',json={'query':QUESTION,'generation_mode':'evidence_only'}).json()
        abstained = client.post('/query',json={'query':QUESTION,'generation_mode':'answer',
            'limits':{'logical_ce_pairs':0,'ce_attempt_pairs':0}}).json()
        assert evidence['usage']['llm_calls'] == abstained['usage']['llm_calls'] == 0
        assert evidence['status'] == 'evidence_only' and abstained['status'] == 'abstained'
        response = client.post('/query',json={'query':QUESTION,'generation_mode':'answer'})
        answer = response.json();QueryResponse.model_validate(answer)
        artifact = {'http_status':response.status_code,'answer':answer,'evidence_only':evidence,'abstained':abstained,
                    'scope':scope()['provenance'],'approval_sha256':digest,'transport_diagnostics':transport.diagnostics,
                    'ledger':json.loads((out/'smoke_ledger.json').read_text()) if (out/'smoke_ledger.json').exists() else None,
                    'trace':client.get('/trace/'+answer['request_id']).json()}
        with (out/'real_provider_smoke.json').open('x',encoding='utf-8') as handle:
            json.dump(artifact,handle,indent=2)
        assert answer['usage']['logical_spent'] == answer['usage']['cache_hits'] == 20
        assert answer['usage']['ce_attempts_dispatched'] == 0
        return 0 if answer['status'] == 'answered' else 1


def main() -> int:
    """Default preparation is offline; no Groq ledger exists until approved dispatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--approved-scope-sha256')
    args = parser.parse_args()
    if args.execute:
        if not args.approved_scope_sha256:
            parser.error('Fresh explicit Groq approval is required')
        return execute(args.approved_scope_sha256)
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'approval_request.json';prepared = json.dumps(prepare(),indent=2)+'\n'
    if path.exists() and path.read_text() != prepared:
        raise ValueError('Existing scope differs; never silently overwrite it')
    path.write_text(prepared,encoding='utf-8')
    print('Prepared Groq approval offline; no external calls or dispatch ledger created.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
