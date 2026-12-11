import type { Candidate,Ranking,Trace } from './api/schemas';
export function value(x:number|null|undefined,digits=2){return x==null?'N/A':new Intl.NumberFormat('en',{maximumFractionDigits:digits}).format(x);}
export function percent(x:number|null|undefined){return x==null?'N/A':`${value(x*100,1)}%`;}
export function ratio(n:number,d:number){return d>0?n/d:null;}
export function movement(candidates:Candidate[],ranking:Ranking[]){const byId=new Map(ranking.map(r=>[r.document_id,r]));return candidates.map(c=>({id:c.document_id,initial:c.original_rrf_rank,final:byId.get(c.document_id)?.final_rank??null}));}
export function histogram(values:(number|null|undefined)[],bins=8){const finite=values.filter((v):v is number=>v!=null&&Number.isFinite(v));
  if(!finite.length)return [];const min=Math.min(...finite),max=Math.max(...finite);if(min===max)return [{name:value(min,4),count:finite.length}];
  const width=(max-min)/bins;const result=Array.from({length:bins},(_,i)=>({name:value(min+i*width,4),count:0}));finite.forEach(v=>result[Math.min(bins-1,Math.floor((v-min)/width))].count++);return result;}
export function timeline(trace:Trace){return trace.engine_trace.events.map(e=>({name:`${e.sequence}`,elapsed_ms:e.elapsed_ms,
  logical:e.budget_after.logical_spent,attempts:e.budget_after.ce_attempts_dispatched,
  cache_hits:e.budget_after.logical_spent-e.budget_after.ce_attempts_dispatched,limit:e.budget_after.logical_limit}));}
