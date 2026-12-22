import * as React from 'react';
import { existsSync,readFileSync } from 'node:fs';
import path from 'node:path';
import { cleanup,render,screen,fireEvent } from '@testing-library/react';
import { afterEach,expect,it,vi } from 'vitest';
import Playground from '@/features/playground/page';
import { execution,trace } from '@/lib/api/schemas';

// This optional local inspection consumes an already-saved fictional result.
// It never invokes the runner, provider or backend and skips when absent.
const state=vi.hoisted(()=>({result:null as unknown,active:''}));
vi.mock('next/navigation',()=>({useRouter:()=>({}),useSearchParams:()=>new URLSearchParams()}));
vi.mock('@tanstack/react-query',()=>({useQueryClient:()=>({getQueryData:()=>state.result})}));
vi.mock('@/components/providers',()=>({useSession:()=>({active:state.active,setActive:vi.fn(),running:false,setRunning:vi.fn()})}));
vi.mock('@/lib/api/client',()=>({
  readApi:vi.fn(()=>{throw new Error('OFFLINE_SAVED_RESULT_ONLY');}),
  useRead:(endpoint:string)=>({data:endpoint.startsWith('trace/')?null:endpoint==='health'?{
    readiness:true,registered_corpora:['local'],corpus_capabilities:{local:{generation_ready:true}}}:{
    server_limits:{fixed_k:10,logical_ce_pairs:100,ce_attempt_pairs:100,retrieval_iterations:2,selection_rounds:5,duration_ms:180000},
    entries:[{id:'S3',active:true,unavailable_reasons:[]}]},isError:false})
}));

const saved=path.resolve(process.cwd(),'../../../results/improvement_3/ag5/ag5_1b/groq_citation_recovery_1/real_provider_smoke.json');
afterEach(()=>{cleanup();vi.unstubAllGlobals();});
it.skipIf(!existsSync(saved))('parses and renders the actual saved Groq recovery without API calls',()=>{
  vi.stubGlobal('fetch',vi.fn(()=>{throw new Error('OFFLINE_SAVED_RESULT_ONLY');}));
  const artifact=JSON.parse(readFileSync(saved,'utf8'));
  for(const key of ['answer','evidence_only','abstained'])execution.parse(artifact[key]);
  trace.parse(artifact.trace);
  state.result=execution.parse(artifact.answer);state.active=artifact.answer.request_id;
  expect(artifact.answer.status).toBe('answered');
  render(<Playground/>);fireEvent.change(screen.getByRole('combobox',{name:'Strategy'}),{target:{value:'S3'}});
  for(const text of [artifact.answer.answer,'Citation IDs: AG3-HANDCRAFT-000',
    'openai/gpt-oss-20b','0.00020545 USD','usage_based_estimate',
    'Logical CE pairs','Actual CE attempts','generation latency ms']){
    expect(screen.getByText(text)).toBeTruthy();
  }
  for(const value of ['821','183','54','1,004','1,656','1,859 ms'])expect(screen.getAllByText(value).length).toBeGreaterThan(0);
  expect(fetch).not.toHaveBeenCalled();
});
