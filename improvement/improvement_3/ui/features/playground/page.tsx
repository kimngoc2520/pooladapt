'use client';
import { useRef,useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Play,ArrowRight } from 'lucide-react';
import { useRead,readApi } from '@/lib/api/client';
import { health,strategies,execution,queryRequest,type Execution } from '@/lib/api/schemas';
import { PageHeading,Panel,Badge,Failure,MetricCard,RequestLinks,DefinitionList } from '@/components/shared';
import { Button } from '@/components/ui/button';
import { useSession } from '@/components/providers';
import { value } from '@/lib/display';
import {AutoDecisions,InferenceCost,RecordedActions} from '@/components/auto-decisions';
import {executionRequest} from '@/lib/api/execution-request';
export default function Playground(){
  const h=useRead('health',health,true);const s=useRead('strategies',strategies,true);const query=useQueryClient();const {active,setActive,running:pending,setRunning:setPending}=useSession();
  const result=active?query.getQueryData<Execution>(['execution',active])??null:null;
  const [error,setError]=useState<Error|null>(null);const lock=useRef(false);
  const [corpus,setCorpus]=useState('');const [strategy,setStrategy]=useState('AUTO');const caps=s.data?.server_limits;const selectedCorpus=corpus||(h.data?.registered_corpora.find(id=>h.data?.resource_readiness?.[id]?.operational)??h.data?.registered_corpora[0])||'';
  async function submit(event:React.FormEvent<HTMLFormElement>){event.preventDefault();if(lock.current||pending||!caps)return;const form=new FormData(event.currentTarget);
    const body=executionRequest(form,strategy,caps);
    const validated=queryRequest.safeParse(body);if(!validated.success){setError(new Error('INVALID_REQUEST: check query and budget fields'));return;}
    lock.current=true;setPending(true);setError(null);setActive(null);
    try{const data=await readApi('query',execution,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(validated.data)});
      query.setQueryData(['execution',data.request_id],data);setActive(data.request_id);
      const cached=query.getQueryCache().findAll({queryKey:['execution']});cached.slice(0,Math.max(0,cached.length-10)).forEach(item=>query.removeQueries({queryKey:item.queryKey,exact:true}));
      await query.invalidateQueries({predicate:item=>item.queryKey[0]==='api'&&(/^(metrics|requests)/.test(String(item.queryKey[1])))});
    }catch(reason){setError(reason instanceof Error?reason:new Error('EXECUTION_OUTCOME_UNKNOWN'));}finally{lock.current=false;setPending(false);}
  }
  return <><PageHeading eyebrow="EXECUTE & OBSERVE" title="Playground" description="Run a bounded retrieval execution. Inspect every selected candidate and the decisions behind it."/>
    {h.isError?<Failure error={h.error} retry={()=>h.refetch()}/>:null}{s.isError?<Failure error={s.error} retry={()=>s.refetch()}/>:null}
    <Panel title="Configure execution" description="The backend owns resource readiness, policy and cumulative budget enforcement.">
      <form onSubmit={submit} aria-label="Query execution"><label className="field">Research query<textarea name="query" required maxLength={4096} rows={4} placeholder="Ask a question about your registered corpus…"/></label>
        <div className="form-grid"><label className="field">Corpus<select name="corpus_id" value={selectedCorpus} onChange={e=>setCorpus(e.target.value)} disabled={!h.data?.registered_corpora.length}>{!h.data?.registered_corpora.length?<option value="">No registered corpus</option>:h.data.registered_corpora.map(id=><option key={id}>{id}</option>)}</select></label>
          <label className="field">Strategy<select name="strategy_id" value={strategy} onChange={e=>setStrategy(e.target.value)}>{!s.data?.entries.some(item=>item.id==='AUTO')?<option value="AUTO" disabled>AUTO ? Experimental ? backend unavailable</option>:null}{s.data?.entries.map(item=><option key={item.id} value={item.id} disabled={!item.active}>{item.id} · {item.id==='S0'?'Static prefix':item.id==='S1'?'Full reranking':item.id==='S3'?'Historical S3':item.id==='ANCHOR'?'Anchor Selection (Experimental)':item.id==='PREFIX_AGENTIC'?'Prefix Agentic (Stability-only)':item.id==='POOLADAPT_AGENTIC'?'PoolAdapt Agentic (Experimental)':item.id==='AUTO'?'AUTO ? Experimental':item.id==='AUTO_STABILITY'?'AUTO Stability-only ? Experimental':`Unavailable: ${item.unavailable_reasons.join(', ')}`}</option>)}</select></label>
          <label className="field">Maximum logical CE pairs<input key={`logical-${caps?.logical_ce_pairs}`} name="logical" type="number" min={0} max={Math.min(1000,caps?.logical_ce_pairs??0)} defaultValue={caps?.logical_ce_pairs??0} required/></label></div>
        {(strategy.startsWith('AUTO')||strategy==='PREFIX_AGENTIC'||strategy==='POOLADAPT_AGENTIC')?<p className="footer-note">Experimental AUTO: enter a corpus, query and maximum inference budget. Server policy controls 10-document blocks and stopping. Evidence only; no LLM calls. Service round limits may stop before the pair budget.</p>:<details><summary>Advanced execution settings</summary><div className="form-grid">
          <label className="field">Maximum new CE attempts<input key={`attempt-${caps?.ce_attempt_pairs}`} name="attempts" type="number" min={0} max={Math.min(1000,caps?.ce_attempt_pairs??0)} defaultValue={caps?.ce_attempt_pairs??0} required/></label>
          <label className="field">Selection rounds (cumulative)<input key={`round-${caps?.selection_rounds}`} name="rounds" type="number" min={1} max={Math.min(20,caps?.selection_rounds??1)} defaultValue={caps?.selection_rounds??1} required/></label>
          <label className="field">Retrieval rounds (includes initial)<input key={`retrieval-${caps?.retrieval_iterations}`} name="retrieval" type="number" min={1} max={Math.min(10,caps?.retrieval_iterations??1)} defaultValue={caps?.retrieval_iterations??1} required/></label>
          <label className="field">Cooperative duration (ms)<input key={`duration-${caps?.duration_ms}`} name="duration" type="number" min={1} max={Math.min(120000,caps?.duration_ms??30000)} defaultValue={Math.min(120000,caps?.duration_ms??30000)} required/></label>
          {(strategy==='ANCHOR'||strategy==='S0')?<label className="field">Fixed K<select name="fixed_k" defaultValue="10">{[10,20,50].map(k=><option key={k}>{k}</option>)}</select></label>:null}
          <label className="field">Initial block size (server policy)<input readOnly value={(strategy.startsWith('AUTO')||strategy==='PREFIX_AGENTIC'||strategy==='POOLADAPT_AGENTIC')?10:caps?.fixed_k??''}/></label>
          <label className="field">Generation mode<select name="generation_mode" defaultValue="evidence_only"><option value="evidence_only">Evidence only · no LLM</option><option value="answer" disabled={!h.data?.corpus_capabilities?.[selectedCorpus]?.generation_ready}>Answer · requires authorized provider</option></select></label>
        </div><label className="field" style={{display:'flex',alignItems:'center'}}><input type="checkbox" name="fallback" disabled={(strategy.startsWith('AUTO')||strategy==='PREFIX_AGENTIC'||strategy==='POOLADAPT_AGENTIC')||!caps?.full_fallback_enabled}/>Permit full fallback within remaining budgets</label>
        <p className="footer-note">Retrieval retries require owner-registered reformulations. S1 requires 100 candidates and sufficient cumulative budgets. S2/S4 require genuine learned-selector artifacts.</p></details>}
        <div className="actions"><Button disabled={pending||!(h.data?.resource_readiness?.[selectedCorpus]?.operational??h.data?.readiness)||!caps||!s.data?.entries.some(e=>e.id===strategy&&e.active)} type="submit"><Play size={14}/>{pending?'Executing…':'Run execution'}<ArrowRight size={14}/></Button><span className="footer-note">One POST · No automatic retries</span></div>
      </form>
    </Panel>
    {pending?<div className="notice" role="status">Retrieval, candidate selection and reranking are running. Leaving this page does not cancel backend compute. Do not resubmit after a transport timeout until the execution outcome is known.</div>:null}
    {error?<Failure error={error}/>:null}
    {result?<><AutoDecisions decisions={result.auto_decisions}/><InferenceCost result={result}/>{result.trace_id?<RecordedActions requestId={result.request_id}/>:null}</>:null}
    {result?<Panel title="Execution result" description="Actual service response · Raw content is transient and is not recovered from logs."><div className="result-status"><Badge tone={['failed','timed_out'].includes(result.status)?'error':result.status==='abstained'?'warning':'success'}>{result.status}</Badge><code>{result.request_id}</code></div>
      <div className="metrics-grid"><MetricCard label="Logical CE pairs" number={result.usage.logical_spent} detail={`${result.usage.logical_remaining} remaining`}/><MetricCard label="Actual CE attempts" number={result.usage.ce_attempts_dispatched} detail={`${result.usage.successful_pairs} successful · ${result.usage.uncertain_pairs} uncertain`}/><MetricCard label="Cache hits / rounds" number={`${result.usage.cache_hits} / ${result.usage.selection_rounds}`} detail="Compatible score reuse / selection rounds"/><MetricCard label="Service latency" number={`${value(result.latency_ms.end_to_end)} ms`} detail="Excludes final metadata commit and transport"/></div>
      <DefinitionList items={{termination_reason:result.termination_reason,evidence_status:result.evidence_assessment.status,evidence_gate:result.evidence_assessment.assessor_version,generation:result.generation.status,requested_strategy:result.requested_strategy_id,effective_strategy:result.effective_strategy_id}}/>
      <DefinitionList items={{generation_model:result.generation.accounting?.model_version??result.generation.model_id,
        generation_latency_ms:result.latency_ms.generation,input_tokens:result.generation.input_tokens,
        output_tokens_including_thinking:result.generation.output_tokens,thinking_tokens:result.generation.accounting?.thinking_tokens,
        total_tokens:result.generation.accounting?.total_tokens,
        estimated_cost:result.generation.accounting?.monetary_cost!=null?`${result.generation.accounting.monetary_cost} ${result.generation.accounting.pricing?.currency??''}`:'Unavailable',
        cost_status:result.generation.accounting?.cost_status,
        generation_provenance:result.generation.accounting?.synthetic?'Synthetic fixture':result.generation.provider}}/>
      {result.status==='answered'&&result.answer?<div className="evidence-card"><h3>Generated answer</h3><p>{result.answer}</p><p>Citation IDs: {result.citations.join(', ')||'None'}</p></div>:null}
      {result.status==='evidence_only'?<div className="notice">Evidence-only completion. No LLM answer was generated. Evidence heuristics are not calibrated probabilities of correctness.</div>:null}
      {result.evidence.map(row=><article className="evidence-card" key={row.id}><Badge>{row.id}</Badge><h3>{row.title??'Retrieved evidence'}</h3><p>{row.text??'Passage text unavailable'}</p></article>)}
      {result.trace_id?<RequestLinks id={result.request_id}/>:null}
    </Panel>:null}
  </>;
}
