"""AUTO synthetic regression fixtures; no model inference or benchmark access."""
from __future__ import annotations
import copy
import json
import pytest
from fastapi.testclient import TestClient
from ..agent.auto import load_policy,jaccard_from_overlap
from ..agent.orchestrator import AgentEngine
from ..agent.state import EngineConfig
from ..monitoring.trace import validate_trace
from ..api.schemas import QueryResponse
from .fixtures import SyntheticRetriever,SyntheticCE,adapter
from .test_api import app_for,resources,post,generator


class Pool(SyntheticRetriever):
    def __init__(self,overlap=.6,**kwargs):super().__init__(**kwargs);self.overlap=overlap
    def retrieve(self,context):
        result=super().retrieve(context)
        if self.overlap is not None:
            result.features.query_pool={'top20_overlap':self.overlap}
            result.features.query_pool_schema='ct2.4-p2-a1-v1'
            result.features.degraded=self.n!=100
        return result


def run(mode='AUTO',overlap=.6,model=None,**limits):
    e=AgentEngine(Pool(overlap),adapter(model),record_kind='mock',capture_inspection=True,
        config=EngineConfig(fixed_k=20,selection_rounds=10,policy_actions=24,**limits))
    return e.run('alpha fictional AUTO request',mode)


@pytest.mark.parametrize('mode,overlap,depth',[('AUTO',.6,20),('AUTO',0.,30),('AUTO_STABILITY',0.,20),('AUTO',None,100)])
def test_real_feature_influence_and_distinct_policy(mode,overlap,depth):
    result=run(mode,overlap)
    assert result.usage['logical_spent']==depth
    assert result.usage['ce_attempts_dispatched']==depth
    assert result.status=='abstained' and result.assessment.status=='UNKNOWN' and result.answer is None
    assert result.trace['requested_strategy_id']==mode and result.trace['effective_strategy_id']==mode
    assert result.trace['schema_version']=='ag5.4b-trace-v1'
    assert result.trace['trace_complete'] and validate_trace(result.trace)
    assert result.trace['auto_decisions'][-1]['reranking_depth']==depth
    assert result.evidence and len(result.candidates)==100
    assert 'fictional AUTO request' not in json.dumps(result.trace)
    rounds=[r['document_ids'] for r in result.selection_history]
    assert len(set(sum(rounds,[])))==depth and all(len(ids)==10 for ids in rounds)


@pytest.mark.parametrize('cap',[0,5,10,20,50,100])
def test_budget_safety(cap):
    result=run(logical_ce_pairs=cap,ce_attempt_pairs=cap)
    assert result.usage['logical_spent']<=cap and result.usage['ce_attempts_dispatched']<=cap
    if cap<10:assert result.usage['ce_attempts_dispatched']==0
    assert result.trace['trace_complete']


def test_unknown_invalid_features_and_failure_never_supply_stability():
    for raw in (1.2,float('nan'),.333,None):
        result=run(overlap=raw,logical_ce_pairs=50)
        assert result.usage['logical_spent']==50
        assert result.trace['auto_decisions'][-1]['required_stable_transitions'] is None
    result=run(model=SyntheticCE(fail=True))
    assert result.usage['uncertain_pairs']==10
    assert len(result.selection_history)==1
    assert result.trace['auto_decisions'][0]['observed_stable_transitions']==0


def test_cache_reuse_and_zero_attempt_allowance():
    cache=adapter();retriever=Pool()
    config=EngineConfig(fixed_k=10,selection_rounds=10,policy_actions=24)
    first=AgentEngine(retriever,cache,record_kind='mock',config=config).run('alpha','AUTO')
    config=EngineConfig(fixed_k=10,selection_rounds=10,policy_actions=24,ce_attempt_pairs=0)
    second=AgentEngine(retriever,cache,record_kind='mock',config=config).run('alpha','AUTO')
    assert first.usage['ce_attempts_dispatched']==20
    assert second.usage['logical_spent']==20 and second.usage['cache_hits']==20
    assert second.usage['ce_attempts_dispatched']==0


def test_ranking_changes_reset_stability():
    class Changing(SyntheticCE):
        def predict(self,pairs):
            self.calls.append(pairs)
            return [100 if len(self.calls)==2 else 0]*len(pairs)
    result=run(overlap=0.,model=Changing(),logical_ce_pairs=50)
    history=result.trace['auto_decisions']
    assert history[2]['observed_stable_transitions']==0
    assert result.usage['logical_spent']==40
    assert history[-1]['observed_stable_transitions']==2


def test_short_pool_and_round_limits():
    for n in (0,5,15):
        result=AgentEngine(Pool(n=n),adapter(),record_kind='mock').run('alpha','AUTO')
        assert result.usage['logical_spent']<=(10 if n>=10 else 0)
        assert result.trace['trace_complete']
    result=AgentEngine(Pool(),adapter(),record_kind='mock',
        config=EngineConfig(selection_rounds=1)).run('alpha','AUTO')
    assert result.usage['logical_spent']==10 and result.reason=='SELECTION_ROUND_LIMIT'


def test_api_trace_sqlite_generation_preservation(tmp_path):
    resource=resources(retriever=Pool(),generator=generator())
    with TestClient(app_for(tmp_path,resource)) as client:
        response=post(client,strategy_id='AUTO')
        assert response.status_code==200,response.text
        data=response.json();QueryResponse.model_validate(data)
        assert data['status']=='abstained' and data['usage']['llm_calls']==0
        trace=client.get('/trace/'+data['request_id']).json()['engine_trace']
        assert trace['auto_decisions']==data['auto_decisions']
        assert trace['final_budget']['logical_spent']==data['usage']['logical_spent']==20
        assert client.get('/inspection/'+data['request_id']).status_code==200
        item=client.get('/requests?strategy_id=AUTO').json()['items'][0]
        assert item['request_id']==data['request_id']
        assert item['auto_policy_sha256']==trace['auto_decisions'][0]['policy_sha256']
        assert client.get('/metrics?strategy_id=AUTO&record_kind=mock').status_code==200


def test_jaccard_definition_and_threshold_identity():
    assert jaccard_from_overlap(.3)==pytest.approx(6/34)
    assert jaccard_from_overlap(.333) is None
    assert load_policy()['validation_outcomes_used'] is False


def test_deadline_does_not_publish_late_round_or_stability():
    from .fixtures import FakeClock
    clock=FakeClock();ce=SyntheticCE(clock=clock,duration=.05)
    result=AgentEngine(Pool(),adapter(ce),record_kind='mock',clock=clock,
        config=EngineConfig(duration_ms=10)).run('alpha','AUTO')
    assert result.reason=='DEADLINE_EXCEEDED' and result.status=='timed_out'
    assert result.usage['ce_attempts_dispatched']==10 and result.usage['successful_pairs']==10
    assert len(result.trace['auto_decisions'])==1
    assert result.trace['auto_decisions'][0]['observed_stable_transitions']==0


def test_deterministic_decision_sequence_and_closed_trace():
    a=run(overlap=0.);b=run(overlap=0.)
    fields=('action','reason_codes','required_stable_transitions','observed_stable_transitions','reranking_depth')
    assert [[d[f] for f in fields] for d in a.trace['auto_decisions']]==[[d[f] for f in fields] for d in b.trace['auto_decisions']]
    bad=copy.deepcopy(a.trace);bad['auto_decisions'][0]['top10_ids']=['foreign-plaintext']
    with pytest.raises(ValueError):validate_trace(bad)


def test_invalid_feature_api_remains_traceable_and_disables_early_stop(tmp_path):
    with TestClient(app_for(tmp_path,resources(retriever=Pool(float('nan'))))) as client:
        response=post(client,strategy_id='AUTO',limits={'logical_ce_pairs':20,'ce_attempt_pairs':20})
        assert response.status_code==200,response.text
        data=response.json()
        assert data['usage']['logical_spent']==20 and data['status']=='abstained'
        assert data['auto_decisions'][-1]['required_stable_transitions'] is None
        inspection=client.get('/inspection/'+data['request_id']).json()
        assert inspection['pools'][0]['query_pool_features']['top20_overlap'] is None


def test_versioned_compute_estimate_is_not_actual_billing():
    from ..monitoring.compute_cost import ComputeRates,estimate_compute
    rates=ComputeRates('fictional-fixture-v1','synthetic-allocation',.001,.002,.003)
    result=estimate_compute(1000,rates)
    assert result['estimated_usd']==pytest.approx(.006)
    assert result['actual_billed_usd'] is None and result['rate_version']=='fictional-fixture-v1'
    assert estimate_compute(1000,None)['estimated_usd'] is None


def test_owner_injected_rates_are_reflected_in_api_only_as_estimate(tmp_path):
    from ..monitoring.compute_cost import ComputeRates
    rates=ComputeRates('fictional-fixture-v1','synthetic-allocation',.001,.002,.003)
    with TestClient(app_for(tmp_path,resources(retriever=Pool(),compute_rates=rates))) as client:
        data=post(client,strategy_id='AUTO').json()
        assert data['compute_accounting']['status']=='estimated'
        assert data['compute_accounting']['rate_version']=='fictional-fixture-v1'
        assert data['compute_accounting']['actual_billed_usd'] is None


def test_unknown_evidence_blocks_even_an_authorized_mock_generator(tmp_path):
    from ..agent.evidence import ObservableEvidenceEvaluator
    from ..api.dependencies import ServiceLimits
    calls=[]
    resource=resources(retriever=Pool(),evaluator=ObservableEvidenceEvaluator(),
        generator=generator(lambda *args: calls.append(args)))
    with TestClient(app_for(tmp_path,resource,ServiceLimits(external_generation_authorized=True))) as client:
        response=post(client,strategy_id='AUTO',generation_mode='answer')
        assert response.status_code==200,response.text
        data=response.json()
        assert data['status']=='abstained' and data['evidence_assessment']['status']=='UNKNOWN'
        assert data['usage']['llm_calls']==0 and not calls
