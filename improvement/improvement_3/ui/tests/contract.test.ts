import { describe,it,expect } from 'vitest';
import { queryRequest,execution,health,inspection } from '@/lib/api/schemas';
import { allowedRoute,allowedParams,localOriginAllowed } from '@/lib/server/policy';
import { histogram,ratio,movement } from '@/lib/display';
const body={query:'permitted synthetic question',corpus_id:'local',strategy_id:'S3',limits:{logical_ce_pairs:20,ce_attempt_pairs:20,retrieval_iterations:2,selection_rounds:5,duration_ms:30000},generation_mode:'evidence_only',allow_fallback:false};
describe('strict inference contract',()=>{
  it('accepts supported requests and rejects blank query, budget escalation types and extras',()=>{
    expect(queryRequest.safeParse(body).success).toBe(true);
    for(const invalid of [{...body,query:' '},{...body,limits:{...body.limits,logical_ce_pairs:'20'}},{...body,query:'x'.repeat(4097)},{...body,extra:true},{...body,limits:{...body.limits,logical_ce_pairs:-1}}])expect(queryRequest.safeParse(invalid).success).toBe(false);
  });
  it('does not accept malformed execution or unknown snapshot versions',()=>{expect(execution.safeParse({status:'answered',answer:'invented'}).success).toBe(false);expect(inspection.safeParse({schema_version:'unknown',pools:[]}).success).toBe(false);});
  it('preserves empty resource registration and unavailable old snapshots',()=>{expect(health.parse({liveness:true,readiness:false,registered_corpora:[],reason_codes:['CORPUS_UNAVAILABLE'],worker_status:'local',dependency_status:'available',resource_identity_status:'registered'}).readiness).toBe(false);expect(inspection.parse({schema_version:'ag4-inspection-v1',request_id:'a'.repeat(32),pools:[],availability_reasons:['SNAPSHOT_NOT_RECORDED_OR_EXPIRED']}).pools).toEqual([]);});
});
describe('proxy route boundary',()=>{
  it('uses the inbound local origin tuple despite Next localhost normalization',()=>{expect(localOriginAllowed('http://127.0.0.1:3000','127.0.0.1:3000','http:')).toBe(true);expect(localOriginAllowed('http://localhost:3000','localhost:3000','http:')).toBe(true);expect(localOriginAllowed('https://evil.invalid','127.0.0.1:3000','http:')).toBe(false);expect(localOriginAllowed(null,'evil.invalid','http:')).toBe(false);expect(localOriginAllowed('http://127.0.0.1:3001','127.0.0.1:3000','http:')).toBe(false);});
  it('allowlists methods and exact routes',()=>{expect(allowedRoute('query','POST')).toBe(true);expect(allowedRoute('query','GET')).toBe(false);for(const path of ['http://evil.test','../query','trace/../health','trace/'+ 'x'.repeat(32),'models/weights'])expect(allowedRoute(path,'GET')).toBe(false);expect(allowedRoute('inspection/'+ 'a'.repeat(32),'GET')).toBe(true);});
  it('rejects unknown or duplicate query parameters',()=>{expect(allowedParams('metrics',new URLSearchParams('record_kind=mock'))).toBe(true);expect(allowedParams('metrics',new URLSearchParams('url=secret'))).toBe(false);expect(allowedParams('metrics',new URLSearchParams('record_kind=mock&record_kind=measured'))).toBe(false);});
});
describe('honest display calculations',()=>{
  it('never imputes null scores or a zero-denominator ratio',()=>{expect(ratio(0,0)).toBeNull();expect(histogram([null,undefined])).toEqual([]);expect(histogram([0,0,null])).toEqual([{name:'0',count:2}]);expect(histogram([-2,0,4]).reduce((n,b)=>n+b.count,0)).toBe(3);});
  it('uses final backend ordinal rank rather than mixing score domains',()=>{const c={document_id:'one',original_rrf_rank:10};const r={document_id:'one',final_rank:2};expect(movement([c as Parameters<typeof movement>[0][number]],[r as Parameters<typeof movement>[1][number]])).toEqual([{id:'one',initial:10,final:2}]);});
});

// F6 adds explicit opt-in identifiers while preserving AUTO/default contracts.
describe('controlled F6 strategy contracts',()=>{
  it('allows fixed budgets only on fixed selectors and keeps new agentic IDs explicit',()=>{
    for(const strategy_id of ['ANCHOR','PREFIX_AGENTIC','POOLADAPT_AGENTIC'])expect(queryRequest.safeParse({...body,strategy_id}).success).toBe(true);
    expect(queryRequest.safeParse({...body,strategy_id:'ANCHOR',fixed_k:20}).success).toBe(true);
    expect(queryRequest.safeParse({...body,strategy_id:'S0',fixed_k:50}).success).toBe(true);
    for(const strategy_id of ['AUTO','S3','POOLADAPT_AGENTIC'])expect(queryRequest.safeParse({...body,strategy_id,fixed_k:20}).success).toBe(false);
  });
});

// Research display derives from verified records; fixtures are never benchmark results.
import {frontier,cohortCount,anchorIdentity,methodStrategy,strategyName} from '@/lib/research';
import {benchmark,strategies as registrySchema} from '@/lib/api/schemas';
import {readFileSync} from 'node:fs';
import path from 'node:path';
const aggregates=JSON.parse(readFileSync(path.resolve(import.meta.dirname,'../../../../results/improvement_3/f6/dashboard_aggregates.json'),'utf8')).map((r:unknown)=>benchmark.parse(r));
describe('current research and strategy presentation',()=>{
  it('keeps all 40 verified aggregates, unique cohorts and exact observed frontier',()=>{
    expect(aggregates).toHaveLength(40);expect(cohortCount(aggregates)).toBe(662);
    const rows=aggregates.filter((r:typeof aggregates[number])=>r.dataset==='fiqa');
    const names=rows.filter((r:typeof aggregates[number])=>frontier(rows,'nDCG@10').has(r.id)).map((r:typeof aggregates[number])=>r.method);
    expect(names.sort()).toEqual(['skip','anchor_10','anchor_20','anchor_agentic_20'].sort());
    expect(frontier(aggregates,'nDCG@10').size).toBe(0);
    const r=rows[0];expect(frontier([r,{...r,id:'tied'}],'nDCG@10').size).toBe(2);
  });
  it('does not relabel historical AUTO or S3 as current agentic methods',()=>{
    expect(methodStrategy('auto_pool_20')).toBe('AUTO');expect(methodStrategy('anchor_agentic_20')).toBe('POOLADAPT_AGENTIC');
    expect(strategyName('S3')).toContain('Historical');expect(strategyName('AUTO')).not.toBe(strategyName('POOLADAPT_AGENTIC'));
  });
  it('marks only recorded source-leading anchors',()=>{
    expect(anchorIdentity({bm25_rank:1,dense_rank:1} as Parameters<typeof anchorIdentity>[0])).toBe('Shared anchor');
    expect(anchorIdentity({bm25_rank:null,dense_rank:null} as Parameters<typeof anchorIdentity>[0])).toBeNull();
  });
  it('retains current backend metadata and rejects unavailable method execution IDs',()=>{
    const parsed=registrySchema.parse({schema_version:'ag3-strategies-v1',server_limits:{fixed_k:10,logical_ce_pairs:100,ce_attempt_pairs:100,retrieval_iterations:2,selection_rounds:5,duration_ms:30000,policy_actions:20,full_fallback_enabled:false,external_generation_authorized:false},surfaces:{playground:['S0','S1','ANCHOR','POOLADAPT_AGENTIC'],research_dashboard:[]},entries:[{id:'ANCHOR',active:true,budget_mode:'fixed',selector_id:'anchor',experimental:true,conditions:[],unavailable_reasons:[],display_name:'Anchor Selection',supported_budgets:[10,20,50]}]});
    expect(parsed.entries[0].supported_budgets).toEqual([10,20,50]);
    expect(queryRequest.safeParse({...body,strategy_id:'SAGE_ADAPTED'}).success).toBe(false);
    expect(queryRequest.safeParse({...body,strategy_id:'PACE_EF'}).success).toBe(false);
  });
});
