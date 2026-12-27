import {z} from 'zod';
import {strategies} from './schemas';

/** AUTO exposes one inference allowance; all other limits remain server-owned. */
export function executionRequest(form:FormData,strategy:string,caps:z.infer<typeof strategies>['server_limits']){
  const auto=strategy.startsWith('AUTO')||strategy==='PREFIX_AGENTIC'||strategy==='POOLADAPT_AGENTIC';
  const logical=Number(form.get('logical'));
  return {query:String(form.get('query')),corpus_id:String(form.get('corpus_id')),strategy_id:strategy,
    ...((strategy==='ANCHOR'||strategy==='S0')?{fixed_k:Number(form.get('fixed_k')??10)}:{}),
    limits:{logical_ce_pairs:logical,
      ce_attempt_pairs:auto?Math.min(logical,caps.ce_attempt_pairs):Number(form.get('attempts')),
      selection_rounds:auto?caps.selection_rounds:Number(form.get('rounds')),
      retrieval_iterations:auto?1:Number(form.get('retrieval')),
      duration_ms:auto?Math.min(120000,caps.duration_ms):Number(form.get('duration'))},
    generation_mode:auto&&strategy!=='POOLADAPT_AGENTIC'?'evidence_only':String(form.get('generation_mode')),
    allow_fallback:!auto&&form.get('fallback')==='on'};
}
