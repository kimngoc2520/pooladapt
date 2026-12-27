"""Prepare reviewable fictional payloads; execute only after explicit approval.

The API path uses existing synthetic retrieval/CE fixtures with the AG4 invented
garden corpus text. Only generation is real in execute mode. No embeddings,
research inputs, model downloads or new retrieval policy are involved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ..adapters.gemini import BASE, KEY_ENV, MODEL, GeminiConfig, create_gemini_generator, serialize_request, generation_reservation
from ..adapters.generation_contract import build_grounded_request
from ..agent.state import QueryContext

OUT = Path('results/improvement_3/ag5/ag5_1b/gemini_3_6_recovery_1')
QUESTION = 'According to these fictional garden notes, what do amber flowers need?'


def garden_document(index: int) -> dict[str, str]:
    """Reuse the authorized AG4 handcrafted passage template exactly."""
    return {'id':f'AG3-HANDCRAFT-{index:03}',
            'text':f'Garden note {index}: amber flowers need water and sunlight. Handcrafted fictional fixture.'}


def comparable_body(body: dict[str, Any]) -> dict[str, Any]:
    """Only ephemeral request/context correlation fields may vary from approval."""
    body=json.loads(json.dumps(body))
    content=json.loads(body['contents'][0]['parts'][0]['text'])
    content['request_id']='<runtime-32-hex-request-id>'
    content['context_id']='<runtime-64-hex-context-id>'
    body['contents'][0]['parts'][0]['text']=json.dumps(content,ensure_ascii=False,separators=(',',':'))
    return body


def prepare() -> dict[str, Any]:
    """Prepare an exact synthetic content/schema scope without any provider I/O."""
    payload=build_grounded_request(QueryContext('0'*32,QUESTION,QUESTION),[garden_document(i) for i in range(10)],
        model_id=MODEL,max_output_tokens=1024,answer_language=None)
    body=comparable_body(serialize_request(payload))
    return {'status':'AWAITING_EXPLICIT_EXTERNAL_CALL_APPROVAL', 'model':MODEL,
        'generation_endpoint':BASE+':generateContent','counting_endpoint':BASE+':countTokens',
        'generation_body':body,'counting_body':{'generateContentRequest':{'model':'models/'+MODEL,**body}},
        'variable_fields':'Only request_id/context_id correlation values vary at runtime; content/instructions/schema stay identical.',
        'scope':{'generation_attempts_max':1,'counting_calls_max':1,'model_discovery_calls':0,
            'planned_generation_attempts':1,'input_tokens_max':3000,'requested_output_tokens_max_including_thinking':1024,
            'estimated_generation_usd_per_attempt':generation_reservation(),'estimated_generation_usd_max':generation_reservation(),
            'requested_total_usd_limit':'0.05','counting_price':'unavailable','automatic_retries':False,
            'tools':False,'google_search':False},
        'limits_caveat':'Local dispatch/reservation ceilings are enforced. Published sources reviewed do not prove schema-count coverage, a hard all-billable-thinking cap, token-count pricing or a provider-enforced USD ceiling.',
        'provenance':'Existing synthetic retrieval/CE fixtures with AG4 invented garden passages; only LLM generation will be real. No embeddings or scientific-model evaluation.',
        'data_handling':'Only the displayed fictional question/evidence and instructions/schema go to Google. Free-tier content may improve products; paid-tier terms differ. No private/benchmark data or credentials in payloads.'}


def execute(*, config: GeminiConfig | None = None, output_dir: Path | None = None,
            approved_scope: dict[str, Any] | None = None, duration_ms: int = 120000) -> int:
    """Execute one approved answer through the existing FastAPI service, no retry."""
    import os
    from fastapi.testclient import TestClient
    from improvement.improvement_2.cross_domain.scripts.run_cross_domain import candidate_features
    from ..api.dependencies import ServiceLimits
    from ..api.schemas import QueryResponse
    from .fixtures import SyntheticRetriever
    from .test_api import app_for, resources
    from .test_incremental import AfterPairs

    output = output_dir or OUT
    approved_path=output/'approval_request.json'
    approved=json.loads(approved_path.read_text())
    if approved!=(approved_scope if approved_scope is not None else prepare()):
        raise ValueError('Approval payload changed; prepare and request approval again')
    if not (os.environ.get('POOLADAPT_GEMINI_ENABLED')=='1'
            and os.environ.get('POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED')=='1' and os.environ.get(KEY_ENV)):
        raise ValueError('Owner enablement, limits acknowledgement and dedicated credential required')
    class GardenFixture(SyntheticRetriever):
        def retrieve(self, context):
            result=super().retrieve(context)
            for i,row in enumerate(result.pool):
                row.update(garden_document(i),title='Invented garden notes')
            result.features.candidates=candidate_features(context.request_id,result.pool)
            return result

    generator=create_gemini_generator(config=config or GeminiConfig(enabled=True,limits_acknowledged=True))
    if config is not None:
        from dataclasses import replace
        generator.config = replace(generator.config, timeout_seconds=config.timeout_seconds+10)
    transport=generator.transport
    def gated(payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        if comparable_body(serialize_request(payload))!=approved['generation_body']:
            raise ValueError('Unapproved payload; no provider call permitted')
        return transport(payload,timeout)
    generator.transport=gated
    resource=resources(retriever=GardenFixture(),evaluator=AfterPairs(20),generator=generator)
    # Mock/illustrative RAG population; provider accounting separately marks real output.
    with TestClient(app_for(output/'owned_smoke',resource,ServiceLimits(duration_ms=duration_ms,
            external_generation_authorized=True))) as client:
        evidence_only=client.post('/query',json={'query':QUESTION,'generation_mode':'evidence_only'}).json()
        abstained=client.post('/query',json={'query':QUESTION,'generation_mode':'answer',
            'limits':{'logical_ce_pairs':0,'ce_attempt_pairs':0}}).json()
        assert evidence_only['status']=='evidence_only' and abstained['status']=='abstained'
        assert evidence_only['usage']['llm_calls']==abstained['usage']['llm_calls']==0
        response=client.post('/query',json={'query':QUESTION,'generation_mode':'answer'})
        answer=response.json();QueryResponse.model_validate(answer)
        artifact={'scope':approved['provenance'],'http_status':response.status_code,'answer':answer,
            'approval_sha256':hashlib.sha256(approved_path.read_bytes()).hexdigest(),
            'evidence_only':evidence_only,'abstained':abstained,
            'ledger':json.loads((output/'smoke_ledger.json').read_text()),
            'transport_diagnostics':getattr(transport, 'diagnostics', {}),
            'trace':client.get('/trace/'+answer['request_id']).json(),
            'semantics':'Citation validation is structural, not proof of semantic faithfulness.'}
        (output/'real_provider_smoke.json').write_text(json.dumps(artifact,indent=2)+'\n',encoding='utf-8')
        assert answer['usage']['logical_spent']==20 and answer['usage']['ce_attempts_dispatched']==0
        assert answer['usage']['cache_hits']==20  # Reuse from the local evidence-only control.
        return 0 if answer['status']=='answered' and answer['generation']['accounting']['model_version'] else 1


def main() -> int:
    """Default prepare mode is offline; execute additionally requires owner flags."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--approved',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not args.execute:
        path=OUT/'approval_request.json'
        path.write_text(json.dumps(prepare(),indent=2)+'\n',encoding='utf-8')
        print('Prepared offline approval payload; no external calls.')
        return 0
    if not args.approved:
        parser.error('Explicit consolidated approval is required before --execute --approved')
    return execute()


if __name__=='__main__':
    raise SystemExit(main())
