'use client';
import {z} from 'zod';
import {autoDecision,trace,type Execution} from '@/lib/api/schemas';
import {useRead} from '@/lib/api/client';
import {Panel,DefinitionList,Badge} from '@/components/shared';
import {strategyName} from '@/lib/research';

export function AutoDecisions({decisions}:{decisions:z.infer<typeof autoDecision>[]}){
  if(!decisions.length)return null;
  const last=decisions[decisions.length-1];
  return <details className="secondary-section"><summary>Recorded stopping signals &amp; policy details</summary><Panel title={last.mode==='POOLADAPT_AGENTIC'||last.mode==='PREFIX_AGENTIC'?'Adaptive stopping decisions':'Experimental AUTO decisions'} description="Observe → Decide → Act → Observe. Recorded proposals; actual admissions and outcomes are in Agent Trace. No correctness prediction.">
    <Badge>{strategyName(last.mode)} · Experimental</Badge>
    <DefinitionList items={{policy:last.policy_version,policy_identity:last.policy_sha256,top20_jaccard:last.top20_jaccard,
      threshold:last.threshold,source_overlap_fraction:last.source_top20_overlap,reranking_depth:last.reranking_depth,
      required_stable_transitions:last.required_stable_transitions,observed_stable_transitions:last.observed_stable_transitions,
      stopping_reason:last.stop_reason}}/>
    <div className="table-scroll"><table><thead><tr><th>Completed rounds</th><th>Decision</th><th>Reasons</th><th>Stable / required</th><th>Proposed logical cost / cache misses</th><th>Remaining budget</th><th>Ordered Top-10</th></tr></thead>
      <tbody>{decisions.map((d,index)=><tr key={index}><td>{d.completed_rounds}</td><td>{d.action}</td><td>{d.reason_codes.join(', ')}</td><td>{d.observed_stable_transitions} / {d.required_stable_transitions??'Disabled'}</td><td>{d.logical_action_cost} / {d.expected_new_attempts??'Unknown'}</td><td>{d.budget_before.logical_remaining}</td><td><details><summary>Recorded IDs</summary>{d.top10_ids.map(id=><p key={id}><code>{id}</code></p>)}</details></td></tr>)}</tbody></table></div>
    <p>Ranking stability stops retrieval only. UNKNOWN evidence does not authorize an answer or external LLM call.</p>
    {last.mode==='POOLADAPT_AGENTIC'||last.mode==='PREFIX_AGENTIC'?<p className="footer-note">Stability-only decisions do not use the historical pool-overlap threshold; its retained value is provenance only.</p>:null}
  </Panel></details>;
}

export function RecordedAutoDecisions({requestId}:{requestId:string}){
  const result=useRead(`trace/${requestId}`,trace);
  return result.data?<AutoDecisions decisions={result.data.engine_trace.auto_decisions}/>:null;
}

export function RecordedActions({requestId}:{requestId:string}){
  const result=useRead(`trace/${requestId}`,trace);
  if(!result.data)return null;
  return <Panel title="Actual execution actions" description="Persisted admissions, dispatches and outcomes. No continuous polling.">
    <div className="table-scroll"><table><thead><tr><th>Action</th><th>Phase</th><th>Reasons</th><th>Elapsed ms</th><th>Logical spent</th></tr></thead>
      <tbody>{result.data.engine_trace.events.filter(event=>event.action).map(event=><tr key={event.event_id}>
        <td>{event.action}</td><td>{event.phase}</td><td>{event.reason_codes.join(', ')}</td><td>{event.elapsed_ms}</td><td>{event.budget_after.logical_spent}</td>
      </tr>)}</tbody></table></div>
  </Panel>;
}

export function InferenceCost({result}:{result:Execution}){
  const full=result.candidates.length===100?100:null;
  return <Panel id="cost" title="Inference accounting" description={result.record_kind==='mock'?'Demo arithmetic fixture calls; no neural inference was performed. Logical pair reduction is separate from money.':'Logical pair reduction is separate from monetary savings.'}>
    <DefinitionList items={{maximum_logical_pairs:result.usage.logical_limit,logical_pairs:result.usage.logical_spent,
      unique_pairs:result.usage.unique_pairs,actual_dispatched_pairs:result.usage.ce_attempts_dispatched,successful_pairs:result.usage.successful_pairs,
      uncertain_pairs:result.usage.uncertain_pairs,cache_hits:result.usage.cache_hits,remaining_logical:result.usage.logical_remaining,
      remaining_attempts:result.usage.ce_attempts_remaining,reranking_ratio:full?result.usage.logical_spent/full:null,
      cache_reuse_fraction:result.usage.logical_spent?result.usage.cache_hits/result.usage.logical_spent:null,
      logical_pair_reduction:full?1-result.usage.logical_spent/full:null,
      service_latency_ms:result.latency_ms.end_to_end,reranking_latency_ms:result.latency_ms.reranker,
      retrieval_latency_ms:result.latency_ms.retrieval,input_tokens:result.generation.input_tokens,output_tokens:result.generation.output_tokens,
      estimated_llm_cost:result.generation.accounting?.monetary_cost,
      estimated_total_inference_usd:result.compute_accounting?.estimated_usd!=null&&(result.generation.accounting?.monetary_cost!=null||result.generation.status==='not_requested')?result.compute_accounting.estimated_usd+Number(result.generation.accounting?.monetary_cost??0):null,
      estimated_gpu_cpu_ram_cost:result.compute_accounting?.estimated_usd??'Unavailable: no owner-verified allocation/rates',
      compute_rate_version:result.compute_accounting?.rate_version,compute_estimate_scope:result.compute_accounting?.scope,
      estimated_gpu_usd:result.compute_accounting?.components_usd?.gpu,estimated_cpu_usd:result.compute_accounting?.components_usd?.cpu,
      estimated_ram_usd:result.compute_accounting?.components_usd?.ram,
      actual_billed_cost:'Unavailable'}}/>
    <DefinitionList items={Object.fromEntries(Object.entries(result.latency_ms).map(([stage,ms])=>[`${stage}_stage_ms`,ms]))}/>
    <p>Costs shown are estimates from measured time or provider usage, not actual billed charges. Missing prices remain unavailable. Initialization and idle time are outside per-request service estimates.</p>
  </Panel>;
}
