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
  termination_reason:'ANSWER_COMPLETE',fallback_used:false,generation:{status:'answered',provider:'groq',
    model_id:'openai/gpt-oss-20b',input_tokens:100,output_tokens:50,error_code:null,accounting:{input_tokens:100,output_tokens:50,
      total_tokens:150,thinking_tokens:20,answer_output_tokens:30,model_version:'openai/gpt-oss-20b',monetary_cost:'0.000035',
      cost_status:'usage_based_estimate',pricing:{currency:'USD'},synthetic:true}}};

afterEach(cleanup);
it('renders answer, citations, generation usage/cost/latency and existing CE metrics',()=>{
  state.result=execution.parse(fixture);state.ready=true;render(<Playground/>);
  for(const text of ['SYNTHETIC MOCK answer','Citation IDs: fictional-note','0.000035 USD',
      'output tokens including thinking','thinking tokens','generation latency ms','Logical CE pairs','Actual CE attempts']){
    expect(screen.getByText(text)).toBeTruthy();
  }
  expect(screen.getByText('openai/gpt-oss-20b')).toBeTruthy();
  expect(screen.queryByRole('option',{name:'Answer · requires authorized provider'})).toBeNull();
});
it('does not offer generation in this review and preserves evidence-only',()=>{
  state.result=execution.parse({...fixture,status:'evidence_only',answer:null,citations:[],
    generation:{status:'evidence_only',provider:null,model_id:null,input_tokens:null,output_tokens:null,error_code:null}});
  state.ready=false;render(<Playground/>);
  expect(screen.queryByRole('option',{name:'Answer · requires authorized provider'})).toBeNull();
  expect(screen.queryByText('SYNTHETIC MOCK answer')).toBeNull();
  expect(screen.getByText(/Evidence-only completion/)).toBeTruthy();
});
it('keeps old AG4 responses without accounting compatible',()=>{
  const {accounting,...legacy}=fixture.generation;
  void accounting;
  expect(execution.parse({...fixture,generation:legacy}).generation.accounting).toBeUndefined();
});

it('renders validated quotes with a request-bound Candidate Inspector link',()=>{
 state.result=execution.parse({...fixture,candidate_previews:[{document_id:'hmac-note',source_id:'fictional-note',title:'Garden note',text:'Amber flowers need water.'}],
  generation:{...fixture.generation,citation_validation:'validated_exact_quotes',citation_spans:[{document_id:'fictional-note',quote:'Amber flowers',start:0,end:13}]}});
 render(<Playground/>);
 const source=screen.getByRole('link',{name:'Garden note'});
 expect(source.getAttribute('href')).toBe('/inspector?request_id='+'a'.repeat(32)+'&document=hmac-note');
 expect(screen.getByText('Amber flowers')).toBeTruthy();
 expect(screen.getByText(/Exact citations do not prove semantic faithfulness/)).toBeTruthy();
 expect((screen.getByRole('checkbox',{name:'Generate Answer'}) as HTMLInputElement).checked).toBe(false);
});

it('opens actual highlighted evidence when a numbered citation is clicked',()=>{
 state.result=execution.parse({...fixture,answer:'Amber flowers need water [1].',
  candidate_previews:[{document_id:'hmac-note',source_id:'fictional-note',title:'Garden note',text:'Amber flowers need water.'}],
  evidence_assessment:{...fixture.evidence_assessment,status:'UNKNOWN',assessor_version:'live-hybrid-evidence-v2',signals:{generation_eligible:true,lexical_coverage:.4}},
  generation:{...fixture.generation,citation_validation:'validated_exact_quotes',citation_spans:[{document_id:'fictional-note',quote:'Amber flowers',start:0,end:13}]}});
 render(<Playground/>);
 fireEvent.click(screen.getByRole('link',{name:/^\[1\]$/}));
 const mark=screen.getByText('Amber flowers',{selector:'mark'});
 expect(mark.closest('details')?.open).toBe(true);
 expect(screen.getByText('live-hybrid-evidence-v2')).toBeTruthy();
 expect(screen.getByLabelText('Recorded execution stages')).toBeTruthy();
});

it('labels conservative excerpts separately from generated answers',()=>{
 state.result=execution.parse({...fixture,generation:{...fixture.generation,accounting:{...fixture.generation.accounting,answer_form:'extractive',claim_count:1,answer_support_status:'extractive_quotes_only'}}});
 render(<Playground/>);
 expect(screen.getByRole('heading',{name:'Extractive evidence'})).toBeTruthy();
 expect(screen.queryByRole('heading',{name:'Generated answer'})).toBeNull();
 expect(screen.getByText(/No generated explanation is displayed/)).toBeTruthy();
});
