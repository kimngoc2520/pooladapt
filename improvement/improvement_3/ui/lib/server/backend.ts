import 'server-only';
import { NextRequest,NextResponse } from 'next/server';
import { allowedRoute,allowedParams,localOriginAllowed } from './policy';
import { queryRequest,execution } from '../api/schemas';
import { backendTarget } from './target';
import {identity,accessDenied,sameOrigin} from './auth';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {resolve} from 'node:path';
import {stat} from 'node:fs/promises';
import {experiments} from '../api/schemas';
let catalogCache:{stamp:number;value:Promise<string|null>}|undefined;
async function localCatalog():Promise<string|null>{
  // Reuse the existing hash-verifying Python catalog; never contact Modal.
  const root=resolve(process.cwd(),'../../..');
  const stamp=await stat(resolve(root,'results/improvement_3/f75/profile.json')).then(s=>s.mtimeMs).catch(()=>0);
  if(catalogCache?.stamp===stamp)return catalogCache.value;
  const value=promisify(execFile)(resolve(root,'.f4-env/Scripts/python.exe'),['-B','-c',
    "import json,os; from improvement.improvement_3.cloud.modal_app import SOURCE_SHA256; os.environ['POOLADAPT_SOURCE_SHA256']=SOURCE_SHA256; from improvement.improvement_3.api.experiments import f6_catalog,statistical_evidence,sage_calibration,research_snapshot; print(json.dumps(dict(schema_version='ag4-experiments-v1',items=f6_catalog()+research_snapshot().get('items',[]),statistics=statistical_evidence(),sage_calibration=sage_calibration(),availability_reasons=[])))"],
    {cwd:root,timeout:15000,maxBuffer:1024*1024,windowsHide:true}).then(({stdout})=>JSON.stringify(experiments.parse(JSON.parse(stdout)))).catch(()=>null);
  catalogCache={stamp,value};return value;
}
const fail=(code:string,status:number)=>NextResponse.json({detail:code},{status,headers:{'Cache-Control':'no-store'}});
async function bounded(stream:ReadableStream<Uint8Array>|null,limit:number):Promise<string>{
  if(!stream)return '';
  const reader=stream.getReader();let size=0;const chunks:Uint8Array[]=[];
  try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>limit)throw new Error('SIZE');chunks.push(value);}}
  finally{reader.releaseLock();}
  return Buffer.concat(chunks).toString('utf8');
}
// Process-local snapshots: navigation never wakes a GPU container. They are not readiness probes.
type Snapshot={body:string;status:number;at:number};
const state=globalThis as typeof globalThis & {pooladaptSnapshots?:Map<string,Snapshot>;pooladaptBusy?:boolean};
const snapshots=state.pooladaptSnapshots??=new Map<string,Snapshot>();
function remember(key:string,body:string,status:number){
  snapshots.set(key,{body,status,at:Date.now()});
  while(snapshots.size>40||[...snapshots.values()].reduce((n,v)=>n+Buffer.byteLength(v.body),0)>16*1024*1024)snapshots.delete(snapshots.keys().next().value!);
}
function initialHealth(){return {liveness:true,readiness:false,registered_corpora:['scifact','fiqa'],reason_codes:['OWNER_CHECK_ON_RUN'],
  corpus_capabilities:Object.fromEntries(['scifact','fiqa'].map(id=>[id,{generation_ready:true,anchor_ready:true,retry_ready:false,record_kind:'measured',reason_codes:['CHECKED_WITHIN_RUN_QUERY']}])),worker_status:'not_checked',dependency_status:'not_checked',resource_identity_status:'not_checked',
  resource_readiness:Object.fromEntries(['scifact','fiqa'].map(id=>[id,{registered:true,initialized:false,operational:false,state:'not_checked',reason_codes:['OWNER_CHECK_ON_RUN']}]))};}
// Deployment-qualified capabilities, not a claim that a container is resident.
function initialStrategies(){
  const definitions=[['S0','Fixed Prefix-K',[10,20,50]],['S1','Full Reranking',[100]],['ANCHOR','Anchor Selection',[10,20,50]],['POOLADAPT_AGENTIC','PoolAdapt Agentic',[20,50,100]]] as const;
  return {schema_version:'ag3-strategies-v1',server_limits:{fixed_k:10,logical_ce_pairs:100,ce_attempt_pairs:100,retrieval_iterations:2,selection_rounds:10,duration_ms:120000,policy_actions:24,full_fallback_enabled:false,external_generation_authorized:false},
    surfaces:{playground:definitions.map(d=>d[0]),research_dashboard:definitions.map(d=>d[0])},research_baselines:[],
    entries:definitions.map(([id,display_name,supported_budgets])=>({id,display_name,supported_budgets,active:false,experimental:id==='ANCHOR'||id==='POOLADAPT_AGENTIC',budget_mode:id==='POOLADAPT_AGENTIC'?'autonomous_stopping':'fixed',selector_id:id==='S1'?'full':id==='S0'?'prefix':'f5_anchor',unavailable_reasons:['OWNER_CHECK_ON_RUN'],conditions:['Compatibility and resource ownership are verified within the explicit Run Query request.']}))};
}
export async function proxy(request:NextRequest,path:string){
  const proxyStarted=performance.now();
  if(!allowedRoute(path,request.method)||!allowedParams(path,request.nextUrl.searchParams))return fail('ROUTE_NOT_ALLOWED',400);
  if(path.startsWith('cloud/ready/')&&process.env.POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED!=='1')return fail('CLOUD_INITIALIZATION_NOT_AUTHORIZED',403);
  const user=identity(request);
  const publicRead=request.method==='GET'&&['health','strategies','experiments'].includes(path);
  if(!user&&!publicRead)return accessDenied();
  if(user&&!user.owner&&(path==='metrics'||path.startsWith('cloud/')))return fail('OWNER_ONLY',403);
  let target:ReturnType<typeof backendTarget>;
  try{target=backendTarget(process.env);}catch{return fail('BACKEND_CONFIGURATION_INVALID',503);}
  const {base,headers,cloud}=target;
  if(user)headers['X-PoolAdapt-Principal']=user.principal;
  if(cloud&&process.env.POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED==='1')headers['X-PoolAdapt-Initialize']='1';
  if(cloud&&user?.owner&&process.env.POOLADAPT_AUTOMATED_VALIDATION==='1')headers['X-PoolAdapt-Validation']='1';
  const key=base.origin+'/'+path+request.nextUrl.search+(user&&!user.owner?'#'+user.principal:'');
  const neon=cloud&&process.env.POOLADAPT_NEON_HISTORY==='1';
  if(user&&!user.owner&&!neon)return fail('MULTI_USER_NEON_REQUIRED',503);
  if(neon&&request.method==='GET'&&(path==='requests'||path==='metrics'||(path==='experiments'&&process.env.VERCEL)||/^(trace|inspection|execution)\//.test(path))){
    // Fixed, server-owned CPU endpoint in the same Modal app. No GPU activation,
    // browser credentials, laptop database or process-local history dependency.
    const historyBase=new URL('https://mth1805--pooladapt-api-history.us-east.modal.run');
    const url=new URL('/'+path,historyBase);url.search=request.nextUrl.search;
    try{
      const response=await fetch(url,{headers,cache:'no-store',redirect:'error',signal:AbortSignal.timeout(30000)});
      const text=await bounded(response.body,6*1024*1024);JSON.parse(text);
      return new NextResponse(text,{status:response.status,headers:{'Content-Type':'application/json','Cache-Control':'no-store'}});
    }catch{return fail('HISTORY_DATABASE_UNAVAILABLE',503);}
  }
  if(cloud&&request.method==='GET'){
    const saved=snapshots.get(key);
    if(path==='experiments'){
      const catalog=await localCatalog();
      if(catalog)return new NextResponse(catalog,{headers:{'Content-Type':'application/json','Cache-Control':'no-store'}});
    }
    if(path==='health'){
      const payload=saved&&Date.now()-saved.at<45000?JSON.parse(saved.body):initialHealth();
      return NextResponse.json({...payload,execution_environment:'modal_gpu',snapshot_only:true,
        cloud_initialization_authorized:process.env.POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED==='1'},{headers:{'Cache-Control':'no-store'}});
    }
    if(path==='strategies'&&(!saved||Date.now()-saved.at>=1800000))return NextResponse.json(initialStrategies(),{headers:{'Cache-Control':'no-store'}});
    if(path==='requests'&&!saved){
      const history=snapshots.get(base.origin+'/requests?limit=100');
      if(history&&Date.now()-history.at<1800000){
        const payload=JSON.parse(history.body),params=request.nextUrl.searchParams;
        // Filtering a bounded local snapshot must never masquerade as full retained history.
        if(params.has('cursor'))return fail('SNAPSHOT_PAGE_UNAVAILABLE',409);
        if(!Array.isArray(payload.items))return fail('SNAPSHOT_INCOMPATIBLE',502);
        const rows=payload.items.filter((row:Record<string,string|number|null>)=>
          (!params.has('strategy_id')||row.requested_strategy_id===params.get('strategy_id'))&&
          (!params.has('request_id')||row.request_id===params.get('request_id'))&&
          (!params.has('status')||row.status===params.get('status'))&&
          (!params.has('budget')||row.logical_limit===Number(params.get('budget')))&&
          (!params.has('from_time')||(typeof row.created_at==='string'&&row.created_at>=params.get('from_time')!))&&
          (!params.has('to_time')||(typeof row.created_at==='string'&&row.created_at<=params.get('to_time')!)));
        const limit=Number(params.get('limit')??25);if(!Number.isInteger(limit)||limit<1||limit>100)return fail('INVALID_REQUEST',422);
        return NextResponse.json({...payload,items:rows.slice(0,limit),next_cursor:null,coverage:'Local snapshot of at most the latest 100 retained requests; captured after explicit cloud action. No cloud read.'});
      }
    }
    if(!saved||Date.now()-saved.at>1800000)return fail('EXPLICIT_CLOUD_ACTION_REQUIRED',409);
    return new NextResponse(saved.body,{status:saved.status,headers:{'Content-Type':'application/json','Cache-Control':'no-store'}});
  }
  let body:string|undefined;
  if(request.method==='POST'){
    const origin=request.headers.get('origin');
    // Next normalizes 127.0.0.1 to localhost in nextUrl. Compare against the
    // validated inbound Host to preserve the browser's actual same-origin tuple.
    if(!sameOrigin(request)||(!process.env.VERCEL&&!localOriginAllowed(origin,request.headers.get('host'),request.nextUrl.protocol)))return fail('ORIGIN_NOT_ALLOWED',403);
    if(!request.headers.get('content-type')?.startsWith('application/json'))return fail('JSON_REQUIRED',415);
    try{body=await bounded(request.body,32768);}catch{return fail('REQUEST_TOO_LARGE',413);}
    try{const parsed=JSON.parse(body);if(path==='query')queryRequest.parse(parsed);
      else if(!cloud||!parsed||typeof parsed!=='object'||Array.isArray(parsed)||Object.keys(parsed).length!==0)throw new Error('LIFECYCLE_BODY');
    }catch{return fail('INVALID_REQUEST',422);}
  }
  if(cloud&&state.pooladaptBusy)return fail('CLOUD_REQUEST_IN_FLIGHT',409);
  if(cloud)state.pooladaptBusy=true;
  try{
    const url=new URL('/'+path,base);url.search=request.nextUrl.search;
    const timeout=Number(process.env.POOLADAPT_PROXY_TIMEOUT_MS??125000);
    if(!Number.isInteger(timeout)||timeout<1000||timeout>180000)return fail('BACKEND_CONFIGURATION_INVALID',503);
    const upstreamStarted=performance.now();
    const response=await fetch(url,{method:request.method,headers,body,cache:'no-store',redirect:'error',
      signal:AbortSignal.timeout(request.method==='POST'||cloud?timeout:15000)});
    const result=await bounded(response.body,6*1024*1024);
    const parsedResult=JSON.parse(result);
    const upstreamMs=performance.now()-upstreamStarted;
    const metadataStarted=performance.now();
    if(cloud&&!neon){
      snapshots.delete(base.origin+'/health');
      // Only this explicit POST permits a bounded metadata snapshot. GET navigation is local.
      if(response.ok||(parsedResult.trace_id===parsedResult.request_id&&/^[a-f0-9]{32}$/.test(parsedResult.request_id)&&['failed','timed_out'].includes(parsedResult.status))){
        const paths=['health','strategies','experiments','metrics','requests?limit=100','metrics?record_kind=mock','metrics?record_kind=measured','metrics?record_kind=illustrative'];
        if(path==='query'&&/^[a-f0-9]{32}$/.test(parsedResult.request_id))paths.push(`trace/${parsedResult.request_id}`,`inspection/${parsedResult.request_id}`);
        let bundled=false;
        try{
          const snapshotUrl=new URL('/cloud/snapshot',base);
          if(path==='query'&&/^[a-f0-9]{32}$/.test(parsedResult.request_id))snapshotUrl.searchParams.set('request_id',parsedResult.request_id);
          const r=await fetch(snapshotUrl,{headers,cache:'no-store',redirect:'error',signal:AbortSignal.timeout(15000)});
          if(r.ok){
            const bundle=JSON.parse(await bounded(r.body,6*1024*1024));
            if(bundle.schema_version==='f75-snapshot-v1'&&bundle.snapshots&&typeof bundle.snapshots==='object'){
              for(const snapshotPath of paths)if(Object.hasOwn(bundle.snapshots,snapshotPath))remember(base.origin+'/'+snapshotPath,JSON.stringify(bundle.snapshots[snapshotPath]),200);
              bundled=true;
            }
          }
        }catch{/* Old deployments retain bounded, sequential metadata fallback. */}
        for(const snapshotPath of bundled?[]:paths){
          try{const r=await fetch(new URL('/'+snapshotPath,base),{headers,cache:'no-store',redirect:'error',signal:AbortSignal.timeout(15000)});
            const text=await bounded(r.body,6*1024*1024);JSON.parse(text);if(r.ok)remember(base.origin+'/'+snapshotPath,text,r.status);
          }catch{/* Metadata failure never retries or repeats inference. */}
        }
      }
    }
    return new NextResponse(result,{status:response.status,headers:{'Content-Type':'application/json','Cache-Control':'no-store',
      'Server-Timing':[response.headers.get('Server-Timing'),`upstream;dur=${upstreamMs.toFixed(3)}`,`metadata;dur=${(performance.now()-metadataStarted).toFixed(3)}`,`proxy;dur=${(performance.now()-proxyStarted).toFixed(3)}`].filter(Boolean).join(', '),
      ...(response.headers.get('X-PoolAdapt-Owner')?{'X-PoolAdapt-Owner':response.headers.get('X-PoolAdapt-Owner')!}:{}),
      ...(response.headers.get('X-PoolAdapt-Initialization-Ms')?{'X-PoolAdapt-Initialization-Ms':response.headers.get('X-PoolAdapt-Initialization-Ms')!}:{})}});
  }catch{
    if(neon&&path==='query'&&body){
      // A read-only reconciliation may recover a lost HTTP response. Never
      // repeat the POST, allocate a GPU or treat an unknown reservation as free.
      const id=JSON.parse(body).client_request_id;
      if(typeof id==='string'&&/^[a-f0-9]{32}$/.test(id))try{
        const recovered=await fetch(new URL('/execution/'+id,'https://mth1805--pooladapt-api-history.us-east.modal.run'),
          {headers,cache:'no-store',redirect:'error',signal:AbortSignal.timeout(30000)});
        const text=await bounded(recovered.body,6*1024*1024);
        if(recovered.ok&&execution.safeParse(JSON.parse(text)).success)return new NextResponse(text,
          {headers:{'Content-Type':'application/json','Cache-Control':'no-store','X-PoolAdapt-Recovered':'1'}});
      }catch{/* Outcome remains unknown; inference is never replayed. */}
    }
    return fail(request.method==='POST'?'EXECUTION_OUTCOME_UNKNOWN':'BACKEND_UNAVAILABLE',502);
  }
  finally{if(cloud)state.pooladaptBusy=false;}
}
