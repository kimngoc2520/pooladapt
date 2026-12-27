import type { Benchmark,Candidate,Trace } from './api/schemas';

/** Display identities only. Execution capability always comes from /strategies. */
export const primaryStrategies=['S0','S1','ANCHOR','POOLADAPT_AGENTIC'] as const;
export const researchStrategies=['S0','S1','PACE_EF','SAGE_ADAPTED','ANCHOR','PREFIX_AGENTIC','POOLADAPT_AGENTIC'] as const;
const labels:Record<string,string>={S0:'Fixed Prefix-K',S1:'Full Reranking',ANCHOR:'Anchor Selection',POOLADAPT_AGENTIC:'PoolAdapt Agentic',PREFIX_AGENTIC:'Prefix Agentic',PACE_EF:'PACE-adapted (PACE-EF)',SAGE_ADAPTED:'SAGE-adapted',S2:'Historical learned selector (disabled)',S3:'Historical incremental Prefix',S4:'Historical learned agent (disabled)',AUTO:'Historical Pool-aware AUTO',AUTO_STABILITY:'Historical Stability-only AUTO'};
export const strategyName=(id:string)=>labels[id]??id;
export function methodStrategy(method:string){
  if(method.startsWith('anchor_agentic_'))return 'POOLADAPT_AGENTIC';
  if(method.startsWith('prefix_agentic_'))return 'PREFIX_AGENTIC';
  if(method.startsWith('anchor_'))return 'ANCHOR';
  if(method.startsWith('prefix_'))return 'S0';
  if(method.startsWith('pace_'))return 'PACE_EF';
  if(method.startsWith('sage_'))return 'SAGE_ADAPTED';
  if(method.startsWith('full_'))return 'S1';
  if(method.startsWith('auto_pool_'))return 'AUTO';
  return method;
}
export const methodName=(method:string)=>`${strategyName(methodStrategy(method))}${/_(\d+)$/.test(method)?` / ${method.match(/_(\d+)$/)?.[1]}`:''}`;
export const strategyColors:Record<string,string>={S0:'#60a5fa',S1:'#94a3b8',ANCHOR:'#2dd4bf',POOLADAPT_AGENTIC:'#a78bfa',PREFIX_AGENTIC:'#fbbf24',PACE_EF:'#fb923c',SAGE_ADAPTED:'#fb7185'};
export const strategyColor=(id:string)=>strategyColors[id]??'#94a3b8';

/** Strict observed dominance within one comparable displayed population. Ties survive. */
export function frontier(rows:Benchmark[],metric:string){
  if(new Set(rows.map(r=>[r.dataset,r.split,r.comparison_cohort_id,r.hardware,r.execution_regime,JSON.stringify(r.models)].join('|'))).size>1)return new Set<string>();
  const points=rows.filter(r=>r.quality[metric]!=null&&r.cost.logical_pairs!=null);
  return new Set(points.filter(p=>!points.some(q=>q.cost.logical_pairs!<=p.cost.logical_pairs!&&q.quality[metric]!>=p.quality[metric]!&&(q.cost.logical_pairs!<p.cost.logical_pairs!||q.quality[metric]!>p.quality[metric]!))).map(r=>r.id));
}
/** Repeated methods share a cohort. F5/F6 overlapping cohorts are never added. */
export function cohortCount(rows:Benchmark[]){
  const cohorts=new Map<string,number>();
  rows.forEach(r=>cohorts.set(`${r.dataset}|${r.split}|${r.comparison_cohort_id}`,Math.max(cohorts.get(`${r.dataset}|${r.split}|${r.comparison_cohort_id}`)??0,r.sample_count)));
  return [...cohorts.values()].reduce((a,b)=>a+b,0);
}
export function anchorIdentity(candidate:Candidate){
  return candidate.bm25_rank===1&&candidate.dense_rank===1?'Shared anchor':candidate.bm25_rank===1?'BM25 anchor':candidate.dense_rank===1?'Dense anchor':null;
}
const reasons:Record<string,string>={PREFIX_SELECTED:'Selected the next candidates from the configured ordering.',ABSTAIN_NO_SUPPORT:'No supported answer was established; abstain.',RANKING_STABLE:'Top-10 ranking remained stable; stop reranking.',BUDGET_EXHAUSTED:'The allowed pair budget was reached.',AUTO_STABLE:'The configured ranking stability condition was met.',AUTO_BUDGET_EXHAUSTED:'No further block fits the remaining budget.',EVIDENCE_UNKNOWN:'Evidence sufficiency is unknown; generation is not authorized.',EVIDENCE_INSUFFICIENT:'The evidence gate found insufficient support.',EVIDENCE_SUFFICIENT:'The evidence gate admitted this evidence.',DEADLINE_EXCEEDED:'The cooperative request deadline was reached.',SELECTOR_UNAVAILABLE:'Compatible selection resources are unavailable.',AUTO_CONTINUE:'Continue with another permitted block of candidates.'};
export function explainReason(code:string){return reasons[code]??code.toLowerCase().replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());}
/** No invented stages: each item corresponds to an actual persisted event. */
export function eventLabel(event:Trace['engine_trace']['events'][number]){
  if(event.phase==='terminal')return event.state_after.toLowerCase().replaceAll('_',' ');
  if(event.action?.includes('RETRIEV'))return 'Hybrid retrieval / RRF pool';
  if(event.selected_document_ids.length&&event.phase==='admitted')return 'Candidate selection';
  if(event.action?.includes('RERANK'))return 'Cross-Encoder reranking';
  if(event.action?.includes('GENERATE'))return 'Generation admission';
  return event.action?.toLowerCase().replaceAll('_',' ')??'Evidence / policy assessment';
}
