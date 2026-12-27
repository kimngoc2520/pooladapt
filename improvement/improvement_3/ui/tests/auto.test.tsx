import {it,expect,afterEach} from 'vitest';
import {render,screen,cleanup} from '@testing-library/react';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {execution,trace,queryRequest} from '@/lib/api/schemas';
import {AutoDecisions,InferenceCost} from '@/components/auto-decisions';
import {executionRequest} from '@/lib/api/execution-request';
const folder=path.resolve(import.meta.dirname,'../../../../results/improvement_3/ag5/ag5_4b');
afterEach(cleanup);
it('accepts a genuine synthetic AUTO service response and new trace version',()=>{
  const response=execution.parse(JSON.parse(readFileSync(path.join(folder,'synthetic_auto_response.json'),'utf8')));
  const recorded=trace.parse(JSON.parse(readFileSync(path.join(folder,'synthetic_auto_trace.json'),'utf8')));
  expect(response.requested_strategy_id).toBe('AUTO');expect(response.effective_strategy_id).toBe('AUTO');
  expect(recorded.engine_trace.schema_version).toBe('ag5.4b-trace-v1');
  expect(response.auto_decisions).toEqual(recorded.engine_trace.auto_decisions);
  expect(response.status).toBe('abstained');expect(response.usage.llm_calls).toBe(0);
});
it('renders actual decisions, feature values and costs without correctness or billing claims',()=>{
  const response=execution.parse(JSON.parse(readFileSync(path.join(folder,'synthetic_auto_response.json'),'utf8')));
  render(<><AutoDecisions decisions={response.auto_decisions}/><InferenceCost result={response}/></>);
  expect(screen.getByText('Experimental AUTO decisions')).toBeTruthy();
  expect(screen.getAllByText(/AUTO_STABLE_RANKING/).length).toBeGreaterThan(0);
  expect(screen.getByText('actual billed cost')).toBeTruthy();
  expect(screen.getByText(/UNKNOWN evidence does not authorize/)).toBeTruthy();
  expect(screen.queryByText('Correct answer')).toBeNull();
});
it('AUTO request requires a query and budgets, without a fixed K or baseline choice',()=>{
  const request={query:'fictional question',corpus_id:'scifact',strategy_id:'AUTO',
    limits:{logical_ce_pairs:50,ce_attempt_pairs:50,retrieval_iterations:1,selection_rounds:5,duration_ms:30000},
    generation_mode:'evidence_only',allow_fallback:false};
  expect(queryRequest.safeParse(request).success).toBe(true);
  expect(queryRequest.safeParse({...request,fixed_k:20}).success).toBe(false);
});
it('builds AUTO from only corpus, query and maximum budget with server caps',()=>{
  const form=new FormData();form.set('query','authored demonstration');form.set('corpus_id','scifact');form.set('logical','50');
  const caps={fixed_k:10,logical_ce_pairs:100,ce_attempt_pairs:30,selection_rounds:5,retrieval_iterations:2,
    duration_ms:120000,policy_actions:20,full_fallback_enabled:false,external_generation_authorized:false};
  const request=queryRequest.parse(executionRequest(form,'AUTO',caps));
  expect(request.limits.ce_attempt_pairs).toBe(30);expect(request.limits.logical_ce_pairs).toBe(50);
  expect(request.generation_mode).toBe('evidence_only');expect(request.allow_fallback).toBe(false);
  expect(request.limits.retrieval_iterations).toBe(1);expect(request.limits.selection_rounds).toBe(5);
});
