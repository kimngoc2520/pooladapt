import * as React from 'react';
import { render,screen,cleanup,fireEvent } from '@testing-library/react';
import { afterEach,it,expect,vi } from 'vitest';
import Playground from '@/features/playground/page';
import { execution } from '@/lib/api/schemas';

const state=vi.hoisted(()=>({result:null as unknown,ready:true}));
vi.mock('next/navigation',()=>({useRouter:()=>({}),useSearchParams:()=>new URLSearchParams()}));
vi.mock('@tanstack/react-query',()=>({useQueryClient:()=>({getQueryData:()=>state.result})}));
vi.mock('@/components/providers',()=>({useSession:()=>({active:'a'.repeat(32),setActive:vi.fn(),running:false,setRunning:vi.fn()})}));
vi.mock('@/lib/api/client',()=>({readApi:vi.fn(),useRead:(path:string)=>({data:path.startsWith('trace/')?null:path==='health'?{
  readiness:true,registered_corpora:['local'],corpus_capabilities:{local:{generation_ready:state.ready}}}:{
  server_limits:{fixed_k:10,logical_ce_pairs:100,ce_attempt_pairs:100,retrieval_iterations:2,selection_rounds:5,duration_ms:30000},
  entries:[{id:'S3',active:true,unavailable_reasons:[]}]},isError:false})}));

const fixture={request_id:'a'.repeat(32),trace_id:'a'.repeat(32),status:'answered',answer:'SYNTHETIC MOCK answer',
  citations:['fictional-note'],evidence:[{id:'fictional-note',text:'Invented garden evidence'}],candidates:[],selection_rounds:[],
  requested_strategy_id:'S3',effective_strategy_id:'S3',actions:[],record_kind:'mock',models:{},config_sha256:'b'.repeat(64),
  usage:{logical_limit:100,logical_spent:20,logical_remaining:80,ce_attempt_limit:100,ce_attempts_dispatched:20,ce_attempts_remaining:80,
    unique_pairs:20,successful_pairs:20,uncertain_pairs:0,retrieval_iterations:1,policy_actions:3,remaining_duration_ms:100,
    cache_hits:0,selection_rounds:2,input_tokens:100,output_tokens:50,monetary_cost:null},
  latency_ms:{retrieval:1,selector:0,reranker:2,generation:125,end_to_end:130},
  evidence_assessment:{status:'SUFFICIENT',reason:'EVIDENCE_SUFFICIENT',assessor_version:'FIXTURE',document_ids:[]},
  termination_reason:'ANSWER_COMPLETE',fallback_used:false,generation:{status:'answered',provider:'google-gemini-developer-api',
    model_id:'gemini-3.6-flash',input_tokens:100,output_tokens:50,error_code:null,accounting:{input_tokens:100,output_tokens:50,
      total_tokens:150,thinking_tokens:20,answer_output_tokens:30,model_version:'gemini-3.6-flash',monetary_cost:'0.0002625',
      cost_status:'usage_based_estimate',pricing:{currency:'USD'},synthetic:true}}};

afterEach(cleanup);
it('renders answer, citations, generation usage/cost/latency and existing CE metrics',()=>{
  state.result=execution.parse(fixture);state.ready=true;render(<Playground/>);fireEvent.change(screen.getByRole('combobox',{name:'Strategy'}),{target:{value:'S3'}});
  for(const text of ['SYNTHETIC MOCK answer','Citation IDs: fictional-note','0.0002625 USD',
      'output tokens including thinking','thinking tokens','generation latency ms','Logical CE pairs','Actual CE attempts']){
    expect(screen.getByText(text)).toBeTruthy();
  }
  expect(screen.getByText('gemini-3.6-flash')).toBeTruthy();
  expect((screen.getByRole('option',{name:'Answer · requires authorized provider'}) as HTMLOptionElement).disabled).toBe(false);
});
it('disables the answer option without provider readiness and preserves evidence-only',()=>{
  state.result=execution.parse({...fixture,status:'evidence_only',answer:null,citations:[],
    generation:{status:'evidence_only',provider:null,model_id:null,input_tokens:null,output_tokens:null,error_code:null}});
  state.ready=false;render(<Playground/>);fireEvent.change(screen.getByRole('combobox',{name:'Strategy'}),{target:{value:'S3'}});
  expect((screen.getByRole('option',{name:'Answer · requires authorized provider'}) as HTMLOptionElement).disabled).toBe(true);
  expect(screen.queryByText('SYNTHETIC MOCK answer')).toBeNull();
  expect(screen.getByText(/Evidence-only completion/)).toBeTruthy();
});
it('keeps old AG4 responses without accounting compatible',()=>{
  const {accounting,...legacy}=fixture.generation;
  void accounting;
  expect(execution.parse({...fixture,generation:legacy}).generation.accounting).toBeUndefined();
});
