"use client";
import { useRef,useState,useSyncExternalStore } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Play } from 'lucide-react';
import { useRead,readApi } from '@/lib/api/client';
import { health,strategies,execution,queryRequest,type Execution } from '@/lib/api/schemas';
import { PageHeading,Panel,Badge,Failure,MetricCard,RequestLinks,DefinitionList,Loading } from '@/components/shared';
import { Button } from '@/components/ui/button';
import { useSession } from '@/components/providers';
import { value,percent,ratio } from '@/lib/display';
import { strategyName,primaryStrategies,strategyColor,explainReason } from '@/lib/research';
import { InferenceCost } from '@/components/auto-decisions';
import Link from 'next/link';
import { CorpusLifecycle } from '@/components/corpus-lifecycle';
import { executionRequest } from '@/lib/api/execution-request';
const descriptions:Record<string,string>={S0:'Rerank the first K documents from the fused ranking.',S1:'Rerank the entire candidate pool.',ANCHOR:'Select with retrieval anchors, fusion scores and semantic similarity before reranking.',POOLADAPT_AGENTIC:'Follow Anchor ordering incrementally; stop using ranking stability and remaining budget.'};
const subscribeToHydration=()=>()=>{};
export default function Playground(){
  // The shell can populate the shared query cache before this Suspense boundary
  // hydrates. Start the interactive workspace only after its server snapshot.
  const mounted=useSyncExternalStore(subscribeToHydration,()=>true,()=>false);
  return mounted?<Workspace/>:<Loading/>;
}
function Workspace(){
  const h=useRead('health',health,true),s=useRead('strategies',strategies,true),cache=useQueryClient();
  const {active,setActive,running:pending,setRunning:setPending}=useSession();
  const result=active?cache.getQueryData<Execution>(['execution',active])??null:null;
  const [error,setError]=useState<Error|null>(null),[corpus,setCorpus]=useState(''),[strategy,setStrategy]=useState('AUTO'),[allowance,setAllowance]=useState(100),[generate,setGenerate]=useState(false);
  const lock=useRef(false),formRef=useRef<HTMLFormElement>(null);const caps=s.data?.server_limits;
  const selectedCorpus=corpus||(h.data?.registered_corpora.find(id=>h.data?.resource_readiness?.[id]?.operational)??h.data?.registered_corpora[0])||'';
  const entry=s.data?.entries.find(r=>r.id===strategy),isFixed=strategy==='S0'||strategy==='ANCHOR',isFull=strategy==='S1';
  const primary=primaryStrategies.some(id=>id===strategy);const budgets=(entry?.supported_budgets??[]).filter(k=>k<=(caps?.logical_ce_pairs??0)&&k<=(caps?.ce_attempt_pairs??0));
  const validBudget=primary?budgets.includes(allowance):allowance>0&&allowance<=(caps?.logical_ce_pairs??0);
  const ready=Boolean(entry?.active&&validBudget&&(h.data?.resource_readiness?.[selectedCorpus]?.operational??h.data?.readiness)&&(!(strategy==='ANCHOR'||strategy==='POOLADAPT_AGENTIC')||h.data?.corpus_capabilities?.[selectedCorpus]?.anchor_ready));
  const demo=h.data?.corpus_capabilities?.[selectedCorpus]?.record_kind==='mock';
  function choose(id:string){const row=s.data?.entries.find(r=>r.id===id);setStrategy(id);const supported=(row?.supported_budgets??[]).filter(k=>k<=(caps?.logical_ce_pairs??0)&&k<=(caps?.ce_attempt_pairs??0));setAllowance(supported.includes(20)?20:supported[0]??0);setError(null);}
  async function submit(event:React.FormEvent<HTMLFormElement>){
    event.preventDefault();if(lock.current||pending||!caps||!ready)return;
    const form=new FormData(event.currentTarget),body=executionRequest(form,strategy,caps);const parsed=queryRequest.safeParse({...body,client_request_id:crypto.randomUUID().replaceAll('-','')});
    if(!parsed.success){setError(new Error('INVALID_REQUEST: check query and budget fields'));return;}
    lock.current=true;setPending(true);setError(null);
    const browserStarted=performance.now();
    try{const data=await readApi('query',execution,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(parsed.data)});
      cache.setQueryData(['execution',data.request_id],data);cache.setQueryData(['execution-meta',data.request_id],{corpus:selectedCorpus,browser_ms:performance.now()-browserStarted});setActive(data.request_id);
      const saved=cache.getQueryCache().findAll({queryKey:['execution']});saved.slice(0,Math.max(0,saved.length-10)).forEach(item=>cache.removeQueries({queryKey:item.queryKey,exact:true}));
      await cache.invalidateQueries({predicate:item=>item.queryKey[0]==='api'&&/^(metrics|requests)/.test(String(item.queryKey[1]))});
    }catch(reason){setError(reason instanceof Error?reason:new Error('EXECUTION_OUTCOME_UNKNOWN'));}finally{lock.current=false;setPending(false);}
  }
  return <><PageHeading eyebrow="QUERY · SELECT · RERANK · INSPECT" title="Playground" description="Choose a selection method and an explicit inference allowance. Only Run Query dispatches a request."/>
    {h.isError?<Failure error={h.error} retry={()=>h.refetch()}/>:null}{s.isError?<Failure error={s.error} retry={()=>s.refetch()}/>:null}
    {!s.isPending&&s.data&&!s.data.surfaces?<div className="error" role="alert">Backend compatibility issue: current strategy capability metadata is missing. Update the connected backend; no method is substituted.</div>:null}
    {h.data?.execution_environment==='modal_gpu'?<><Badge>Modal GPU ? readiness snapshot</Badge><CorpusLifecycle authorized={h.data.cloud_initialization_authorized}/></>:null}
    <Panel title="Query workspace" description={demo?'Demo · existing arithmetic fixtures through the real FastAPI workflow. No neural inference, benchmark evaluation or provider calls.':'Connected backend resources · no cloud initialization is triggered here.'}>
      <form ref={formRef} onSubmit={submit} aria-label="Query execution">
        <label className="field">Query<textarea name="query" required maxLength={4096} rows={3} placeholder="Ask a question about the selected dataset…"/></label>
        <div className="controls query-controls"><label className="field">Dataset<select name="corpus_id" value={selectedCorpus} onChange={e=>setCorpus(e.target.value)}><option value="" disabled>Select a dataset</option>{[...new Set([...(h.data?.registered_corpora??[]),...(h.data?.registered_corpora.includes('local')?[]:['demo']),'scifact','fiqa'])].map(id=><option key={id} value={id}>{id==='demo'||id==='local'?'Demo':id==='fiqa'?'FiQA':id==='scifact'?'SciFact':id}{!h.data?.registered_corpora.includes(id)?' · unavailable':''}</option>)}</select></label><Badge tone={demo?'warning':'neutral'}>{demo?'Demo fixtures':'Owner-managed resources'}</Badge>{demo?<Button variant="ghost" type="button" onClick={()=>{const el=formRef.current?.elements.namedItem('query') as HTMLTextAreaElement|null;if(el)el.value='How do retrieval anchors guide candidate selection?';}}>Use authored sample</Button>:null}</div>
        <div className="strategy-cards" role="group" aria-label="Primary strategies">{primaryStrategies.map(id=>{const row=s.data?.entries.find(r=>r.id===id);return <button type="button" key={id} className={`strategy-card ${strategy===id?'is-active':''}`} aria-pressed={strategy===id} onClick={()=>choose(id)} style={{borderTopColor:strategyColor(id)}}><div><strong>{row?.display_name??strategyName(id)}</strong><Badge tone={row?.active?'blue':'neutral'}>{row?.active?(row.experimental?'Experimental':'Available'):'Unavailable'}</Badge></div><p>{descriptions[id]}</p><small>{row?.budget_mechanism??'Compatible backend required'}</small>{!row?.active?<small>{row?.unavailable_reason??'Resource or capability unavailable'}</small>:null}</button>;})}</div>
        <details className="secondary-section"><summary>Research History{!primary?` · current default: ${strategyName(strategy)}`:''}</summary><p>Historical identities remain distinct from the primary methods.</p><div className="actions">{['S3','AUTO','AUTO_STABILITY'].map(id=><Button key={id} type="button" variant={strategy===id?'default':'outline'} onClick={()=>{setStrategy(id);setAllowance(Math.min(100,caps?.logical_ce_pairs??0));}} disabled={!s.data?.entries.some(r=>r.id===id&&r.active)}>{strategyName(id)}</Button>)}</div></details>
        {!primary?<p className="footer-note">Current preserved default: {strategyName(strategy)}. Select a primary card to change the method.</p>:null}
        <div className="controls"><label className="field">{isFixed?'Fixed CE pairs (K)':isFull?'Full pool requirement':'Maximum CE pairs (cap)'}{primary?<select name="budget" value={allowance} onChange={e=>setAllowance(Number(e.target.value))} disabled={isFull}>{!budgets.length?<option value={0}>No compatible budget</option>:budgets.map(k=><option key={k} value={k}>{isFull?'Full pool · ':isFixed?'K = ':'Cap = '}{k}</option>)}</select>:<input name="budget" type="number" value={allowance} min={1} max={caps?.logical_ce_pairs??0} onChange={e=>setAllowance(Number(e.target.value))}/>}</label><p className="footer-note">A CE pair is one query–document scoring operation. {isFixed?'K is fixed.':isFull?'The entire authorized pool is required.':'A cap is a maximum; realized work may be smaller. Server round limits can stop work before the cap.'}</p></div>
        {['logical','attempts','rounds','retrieval','duration','generation_mode',...(isFixed?['fixed_k']:[])].map(name=><input key={name} type="hidden" name={name} value={name==='logical'||name==='attempts'||name==='fixed_k'?allowance:name==='rounds'?caps?.selection_rounds??1:name==='retrieval'?1:name==='duration'?caps?.duration_ms??30000:generate&&primary&&h.data?.corpus_capabilities?.[selectedCorpus]?.generation_ready?'answer':'evidence_only'}/>)}
        <label className="field"><span><input type="checkbox" aria-label="Generate Answer" checked={generate} disabled={!primary||!h.data?.corpus_capabilities?.[selectedCorpus]?.generation_ready} onChange={e=>setGenerate(e.target.checked)}/> Generate Answer</span><small>Opt-in: sends your query and at most three selected passages (1,200 characters each) to Groq. Generation requires eligible evidence. Exact citations do not prove semantic faithfulness.</small></label>
        {!ready&&!h.isPending?<p className="notice">{!h.data?.registered_corpora.includes(selectedCorpus)?'This dataset is not registered. An owner must provision compatible resources; no initialization is performed here.':!validBudget?'This budget is not supported by the connected backend.':!entry?.active?'The selected method requires compatible registered resources.':'The selected corpus lacks compatible Anchor vectors or is not operational.'}</p>:null}
        <div className="actions"><Button disabled={pending||!ready||!s.data?.surfaces} type="submit"><Play size={14}/>{pending?'Executing request…':'Run Query'}</Button><Button type="button" variant="outline" disabled={pending} onClick={()=>{formRef.current?.reset();setError(null);setActive(null);}}>Reset</Button><span className="footer-note">Evidence only · no automatic retries or provider activation</span></div>
      </form>
    </Panel>
    {pending?<div className="notice" role="status">A request is in flight. Completed results are preserved. Navigation does not cancel backend work; do not resubmit after an unknown transport outcome.</div>:null}{error?<Failure error={error}/>:null}
    {result?<><Panel title="Execution result" description={`${result.record_kind==='mock'?'Demo · arithmetic fixture results':'Recorded service response'} · ${strategyName(result.requested_strategy_id)}`}><div className="result-status"><Badge tone={result.status==='abstained'?'warning':result.status==='failed'||result.status==='timed_out'?'error':'success'}>{result.status.replaceAll('_',' ')}</Badge><code>{result.request_id}</code></div>
      <div className="metrics-grid"><MetricCard label="Candidate pool" number={result.candidates.length}/><MetricCard label="Selected documents" number={new Set(result.selection_rounds.flatMap(r=>r.document_ids)).size}/><MetricCard label="Logical CE pairs" number={`${result.usage.logical_spent} / ${result.usage.logical_limit}`}/><MetricCard label="Selection rounds" number={result.usage.selection_rounds}/><MetricCard label="Actual CE attempts" number={result.usage.ce_attempts_dispatched}/><MetricCard label="Cache hits" number={result.usage.cache_hits}/><MetricCard label="Service latency" number={`${value(result.latency_ms.end_to_end)} ms`} detail="Excludes transport"/><MetricCard label="Remaining CE budget" number={result.usage.logical_remaining}/></div>
      <label className="budget-meter">Budget utilization <strong>{percent(ratio(result.usage.logical_spent,result.usage.logical_limit))}</strong><progress max={result.usage.logical_limit||1} value={result.usage.logical_spent}/></label>
      <p className="notice" title={result.termination_reason}>{explainReason(result.termination_reason)} {result.evidence_assessment.status==='UNKNOWN'?'Evidence sufficiency is unknown; no answer is authorized.':''}</p>
      <DefinitionList items={{dataset:cache.getQueryData<{corpus:string}>(['execution-meta',result.request_id])?.corpus??'Not recorded in transient session',requested_method:strategyName(result.requested_strategy_id),effective_method:result.effective_strategy_id?strategyName(result.effective_strategy_id):null,evidence:result.evidence_assessment.status,generation:result.generation.status,cache_hits:result.usage.cache_hits,service_latency_ms:result.latency_ms.end_to_end,browser_request_ms:cache.getQueryData<{browser_ms:number}>(['execution-meta',result.request_id])?.browser_ms,initialization_ms:result.latency_ms.initialization,query_embedding_ms:result.latency_ms.query_embedding,policy_ms:result.latency_ms.policy,citation_validation:result.generation.citation_validation}}/>
      <details open={result.status==='answered'}><summary>Generation usage and provenance</summary><DefinitionList items={{generation_model:result.generation.accounting?.model_version??result.generation.model_id,provider:result.generation.provider,
        generation_latency_ms:result.latency_ms.generation,input_tokens:result.generation.input_tokens,
        output_tokens_including_thinking:result.generation.output_tokens,thinking_tokens:result.generation.accounting?.thinking_tokens,total_tokens:result.generation.accounting?.total_tokens,
        estimated_cost:result.generation.accounting?.monetary_cost!=null?`${result.generation.accounting.monetary_cost} ${result.generation.accounting.pricing?.currency??''}`:'Unavailable',cost_status:result.generation.accounting?.cost_status,actual_billed_amount:'Unknown'}}/><p className="footer-note">Thinking/reasoning tokens are a subset of output tokens, not an additional charge category.</p></details>
      {result.status==='answered'&&result.answer?<article className="evidence-card"><h3>Grounded answer</h3><p>{result.answer}</p><p>Citation IDs: {result.citations.join(', ')}</p>{result.generation.citation_spans.map((span,i)=>{const preview=result.candidate_previews.find(p=>p.source_id===span.document_id);return <details key={i}><summary><Link href={`/inspector?request_id=${result.request_id}&document=${preview?.document_id??''}`}>{preview?.title||span.document_id}</Link></summary><blockquote>{span.quote}</blockquote><small>Validated exact quote ? offsets {span.start}?{span.end}</small></details>;})}</article>:<p className="footer-note">{result.status==='evidence_only'?'Evidence-only completion. No generated answer.':result.generation.error_code?explainReason(result.generation.error_code):'No generated answer. Generation may be disabled, unavailable, or blocked by the evidence gate.'}</p>}
      {result.evidence.map(row=><article className="evidence-card" key={row.id}><h3>{row.title??'Supporting evidence'}</h3><p>{row.text??'Authorized preview unavailable'}</p><code>{row.id}</code></article>)}
      <details><summary>Ranked documents</summary><div className="table-scroll"><table><thead><tr><th>Final position</th><th>Document</th><th>CE score</th></tr></thead><tbody>{result.candidates.map((r,i)=><tr key={r.id}><td>{i+1}</td><td><code>{r.id}</code></td><td>{value(r.reranker_score,5)}</td></tr>)}</tbody></table></div></details><RequestLinks id={result.request_id}/>
    </Panel><InferenceCost result={result}/></>:null}
  </>;
}
