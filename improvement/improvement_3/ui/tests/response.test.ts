import { afterEach,it,expect,vi } from 'vitest';
import { readApi } from '@/lib/api/client';
import { execution } from '@/lib/api/schemas';
// Deliberately synthetic wire fixture, used by tests only. Never application data.
const fixture={request_id:'a'.repeat(32),trace_id:'a'.repeat(32),status:'evidence_only',answer:null,citations:[],evidence:[],candidates:[],selection_rounds:[],
  requested_strategy_id:'S3',effective_strategy_id:'S3',actions:[],
  usage:{logical_limit:100,logical_spent:20,logical_remaining:80,ce_attempt_limit:100,ce_attempts_dispatched:0,ce_attempts_remaining:100,
    unique_pairs:20,successful_pairs:0,uncertain_pairs:0,retrieval_iterations:1,policy_actions:3,remaining_duration_ms:100,
    cache_hits:20,selection_rounds:2,input_tokens:null,output_tokens:null,monetary_cost:null},
  latency_ms:{retrieval:null,selector:0,reranker:0,generation:null,end_to_end:1},
  evidence_assessment:{status:'SUFFICIENT',reason:'EVIDENCE_SUFFICIENT',assessor_version:'TEST_ONLY',document_ids:[]},
  termination_reason:'EVIDENCE_SUFFICIENT',fallback_used:false,generation:{status:'evidence_only',provider:null,model_id:null,input_tokens:null,output_tokens:null,error_code:null},
  models:{},config_sha256:'b'.repeat(64),record_kind:'mock'};
afterEach(()=>vi.unstubAllGlobals());
it('parses evidence-only, answered, abstained, failed and timed-out contracts without inventing data',()=>{
  expect(execution.parse(fixture).answer).toBeNull();
  for(const status of ['answered','abstained','failed','timed_out'])expect(execution.parse({...fixture,status,answer:status==='answered'?'TEST ONLY answer':null}).status).toBe(status);
  expect(execution.parse(fixture).latency_ms.retrieval).toBeNull();expect(execution.parse(fixture).latency_ms.selector).toBe(0);
});
it('preserves an inspectable failed execution body even on HTTP 503',async()=>{
  const fetch=vi.fn().mockResolvedValue(new Response(JSON.stringify({...fixture,status:'failed',termination_reason:'RERANK_FAILED'}),{status:503}));vi.stubGlobal('fetch',fetch);
  const data=await readApi('query',execution,{method:'POST'});expect(data.status).toBe('failed');expect(data.trace_id).toBe(fixture.trace_id);expect(fetch).toHaveBeenCalledTimes(1);
});
it('never retries an inference request or exposes arbitrary server error strings',async()=>{
  const fetch=vi.fn().mockResolvedValue(new Response(JSON.stringify({detail:'secret stack / raw prompt'}),{status:503}));vi.stubGlobal('fetch',fetch);
  await expect(readApi('query',execution,{method:'POST'})).rejects.toThrow('REQUEST_FAILED');expect(fetch).toHaveBeenCalledTimes(1);
});
it('rejects malformed successful responses rather than showing fabricated metrics',async()=>{
  vi.stubGlobal('fetch',vi.fn().mockResolvedValue(new Response('{}',{status:200})));
  await expect(readApi('query',execution)).rejects.toThrow('SCHEMA_INCOMPATIBLE');
});
