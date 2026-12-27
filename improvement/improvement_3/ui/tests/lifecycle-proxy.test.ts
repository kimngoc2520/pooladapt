import {it,expect,vi,afterEach} from 'vitest';
vi.mock('server-only',()=>({}));
import {NextRequest} from 'next/server';
import {proxy} from '@/lib/server/backend';
import {identity,sameOrigin} from '@/lib/server/auth';
afterEach(()=>{(globalThis as typeof globalThis & {pooladaptSnapshots?:Map<string,unknown>}).pooladaptSnapshots?.clear();vi.unstubAllGlobals();vi.unstubAllEnvs();});
function setup(){
  vi.stubEnv('POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED','1');
  vi.stubEnv('POOLADAPT_BACKEND_MODE','modal');vi.stubEnv('POOLADAPT_BACKEND_URL','https://mth1805--pooladapt-api-backend.us-east.modal.run/');
  vi.stubEnv('POOLADAPT_MODAL_KEY','synthetic-key');vi.stubEnv('POOLADAPT_MODAL_SECRET','synthetic-secret');
  const fetcher=vi.fn().mockImplementation(async()=>new Response(JSON.stringify({scifact:{operational:true,state:'operational'}})));
  vi.stubGlobal('fetch',fetcher);return fetcher;
}

it('requires invitation credentials remotely and never trusts a browser ownership header',async()=>{
 const fetcher=setup();vi.stubEnv('VERCEL','1');vi.stubEnv('POOLADAPT_APP_ORIGIN','https://studio.example');
 vi.stubEnv('POOLADAPT_NEON_HISTORY','1');
 const url='https://studio.example/api/pooladapt/requests';
 expect((await proxy(new NextRequest(url),'requests')).status).toBe(401);
 expect(fetcher).not.toHaveBeenCalled();
 const password='synthetic-long-password-for-test-12345';
 vi.stubEnv('POOLADAPT_USERS_JSON',JSON.stringify({alice:{password,role:'user'},bob:{password,role:'user'}}));
 const incoming=(name:string)=>new NextRequest(url,{headers:{authorization:'Basic '+Buffer.from(name+':'+password).toString('base64'),'X-PoolAdapt-Principal':'pooladapt-owner'}});
 const alice=identity(incoming('alice')),bob=identity(incoming('bob'));
 expect(alice?.principal).not.toBe(bob?.principal);expect(alice?.owner).toBe(false);
 expect((await proxy(incoming('alice'),'requests')).status).toBe(200);
 expect(fetcher.mock.calls[0][1].headers['X-PoolAdapt-Principal']).toBe(alice?.principal);
 expect((await proxy(incoming('alice'),'metrics')).status).toBe(403);
});
function request(body:string,origin='http://127.0.0.1:3103'){
  return new NextRequest('http://127.0.0.1:3103/api/pooladapt/cloud/ready/scifact',
    {method:'POST',headers:{host:'127.0.0.1:3103',origin,'content-type':'application/json'},body});
}
it('sends only an explicit empty-body action with server credentials',async()=>{
  const fetcher=setup();const result=await proxy(request('{}'),'cloud/ready/scifact');
  expect(result.status).toBe(200);expect(fetcher).toHaveBeenCalledTimes(10);
  expect(fetcher.mock.calls[0][0].toString()).toBe('https://mth1805--pooladapt-api-backend.us-east.modal.run/cloud/ready/scifact');
  expect(fetcher.mock.calls[0][1].headers['Modal-Secret']).toBe('synthetic-secret');
  expect(await result.text()).not.toContain('synthetic-secret');
});
it('uses one metadata bundle and exposes separate upstream and metadata timers',async()=>{
 const fetcher=setup();
 fetcher.mockImplementation(async(url)=>new Response(JSON.stringify(url.toString().includes('/cloud/snapshot')?
   {schema_version:'f75-snapshot-v1',snapshots:{health:{liveness:true,readiness:true},strategies:{entries:[]}}}:
   {scifact:{operational:true,state:'operational'}})));
 const result=await proxy(request('{}'),'cloud/ready/scifact');
 expect(fetcher).toHaveBeenCalledTimes(2);
 expect(result.headers.get('Server-Timing')).toMatch(/upstream;dur=.*metadata;dur=.*proxy;dur=/);
 const before=fetcher.mock.calls.length;
 expect((await proxy(new NextRequest('http://localhost:3103/api/pooladapt/health'),'health')).status).toBe(200);
 expect(fetcher).toHaveBeenCalledTimes(before);
});
it('rejects malformed lifecycle bodies, origins and local targets before fetch',async()=>{
  const fetcher=setup();
  for(const body of ['1','"text"','[]','null','{"query":"not allowed"}'])expect((await proxy(request(body),'cloud/ready/scifact')).status).toBe(422);
  expect((await proxy(request('{}','https://evil.invalid'),'cloud/ready/scifact')).status).toBe(403);
  vi.stubEnv('POOLADAPT_BACKEND_MODE','local');vi.stubEnv('POOLADAPT_BACKEND_URL','http://127.0.0.1:8000');
  expect((await proxy(request('{}'),'cloud/ready/scifact')).status).toBe(422);
  expect(fetcher).not.toHaveBeenCalled();
});

it('blocks an unapproved initialization before any backend request',async()=>{
  const fetcher=setup();vi.stubEnv('POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED','');
  expect((await proxy(request('{}'),'cloud/ready/scifact')).status).toBe(403);
  expect(fetcher).not.toHaveBeenCalled();
});

it('never contacts Modal on GET navigation, refresh, or uninitialized health',async()=>{
 const fetcher=setup();
 for(const path of ['health','strategies','metrics','requests','experiments','inspection/'+'a'.repeat(32)]){
   const result=await proxy(new NextRequest('http://localhost:3103/api/pooladapt/'+path),path);
   expect([200,409]).toContain(result.status);
 }
 expect(fetcher).not.toHaveBeenCalled();
},20000);

it('captures inspection and trace after a typed provider failure without repeating the POST',async()=>{
 const fetcher=setup(),id='a'.repeat(32);
 fetcher.mockImplementationOnce(async()=>new Response(JSON.stringify({request_id:id,trace_id:id,status:'failed'}),{status:503}));
 const body={query:'Authored synthetic request',corpus_id:'scifact',strategy_id:'S0',fixed_k:10,
  limits:{logical_ce_pairs:10,ce_attempt_pairs:10,retrieval_iterations:1,selection_rounds:1,duration_ms:30000},generation_mode:'answer',allow_fallback:false};
 const incoming=new NextRequest('http://127.0.0.1:3103/api/pooladapt/query',{method:'POST',headers:{host:'127.0.0.1:3103',origin:'http://127.0.0.1:3103','content-type':'application/json','X-PoolAdapt-Validation':'1'},body:JSON.stringify(body)});
 expect((await proxy(incoming,'query')).status).toBe(503);
 expect(fetcher.mock.calls.filter(call=>call[1]?.method==='POST')).toHaveLength(1);
 expect(fetcher.mock.calls[0][1].headers['X-PoolAdapt-Validation']).toBeUndefined();
 expect(fetcher.mock.calls.some(call=>call[0].toString().endsWith('/trace/'+id))).toBe(true);
 const before=fetcher.mock.calls.length;
 expect((await proxy(new NextRequest('http://localhost:3103/api/pooladapt/trace/'+id),'trace/'+id)).status).toBe(200);
 expect(fetcher).toHaveBeenCalledTimes(before);
});

it('declares cold-run capabilities locally and only the server grants automatic initialization',async()=>{
 const fetcher=setup();
 const result=await proxy(new NextRequest('http://localhost:3103/api/pooladapt/strategies'),'strategies');
 const catalog=await result.json();
 expect(catalog.entries.find((r:{id:string})=>r.id==='POOLADAPT_AGENTIC').supported_budgets).toContain(50);
 expect(catalog.entries.every((r:{active:boolean})=>!r.active)).toBe(true);
 expect(fetcher).not.toHaveBeenCalled();
 await proxy(request('{}'),'cloud/ready/scifact');
 expect(fetcher.mock.calls[0][1].headers['X-PoolAdapt-Initialize']).toBe('1');
});
it('preserves an explicit spending rejection instead of reporting an uncertain outcome',async()=>{
 const fetcher=setup();fetcher.mockResolvedValueOnce(new Response(JSON.stringify({detail:'USER_SPENDING_ALLOWANCE_EXHAUSTED'}),{status:409}));
 const result=await proxy(request('{}'),'cloud/ready/scifact');
 expect(result.status).toBe(409);expect(await result.json()).toEqual({detail:'USER_SPENDING_ALLOWANCE_EXHAUSTED'});
 expect(fetcher).toHaveBeenCalledTimes(1);
});

it('reads durable history from the fixed CPU endpoint after proxy restart',async()=>{
 const fetcher=setup();vi.stubEnv('POOLADAPT_NEON_HISTORY','1');
 (globalThis as typeof globalThis & {pooladaptSnapshots?:Map<string,unknown>}).pooladaptSnapshots?.clear();
 fetcher.mockResolvedValue(new Response(JSON.stringify({schema_version:'ag4-requests-v1',items:[],next_cursor:null,coverage:'Neon'})));
 const response=await proxy(new NextRequest('http://localhost:3103/api/pooladapt/requests?limit=25'),'requests');
 expect(response.status).toBe(200);expect(fetcher).toHaveBeenCalledTimes(1);
 expect(fetcher.mock.calls[0][0].hostname).toBe('mth1805--pooladapt-api-history.us-east.modal.run');
 expect(fetcher.mock.calls[0][1].headers['Modal-Secret']).toBe('synthetic-secret');
 expect(await response.text()).not.toContain('synthetic-secret');
 fetcher.mockResolvedValueOnce(new Response(JSON.stringify({items:[]})));
 const catalog=await proxy(new NextRequest('http://localhost:3103/api/pooladapt/experiments'),'experiments');
 expect(catalog.status).toBe(200);expect(fetcher).toHaveBeenCalledTimes(2);
 expect(fetcher.mock.calls[1][0].hostname).toBe('mth1805--pooladapt-api-history.us-east.modal.run');
});
it('fails closed if Neon history is unavailable without falling back to the GPU',async()=>{
 const fetcher=setup();vi.stubEnv('POOLADAPT_NEON_HISTORY','1');fetcher.mockRejectedValue(new Error('private connection detail'));
 const result=await proxy(new NextRequest('http://localhost:3103/api/pooladapt/metrics'),'metrics');
 expect(result.status).toBe(503);expect(await result.json()).toEqual({detail:'HISTORY_DATABASE_UNAVAILABLE'});
 expect(fetcher).toHaveBeenCalledTimes(1);
});
it('never replays inference when response delivery fails; only reconciles by ID on CPU',async()=>{
 const fetcher=setup();vi.stubEnv('POOLADAPT_NEON_HISTORY','1');
 fetcher.mockRejectedValueOnce(new Error('connection lost')).mockResolvedValueOnce(new Response(JSON.stringify({detail:'EXECUTION_OUTCOME_UNKNOWN'})));
 const body={query:'Synthetic authored diagnostic',corpus_id:'scifact',strategy_id:'S0',fixed_k:10,client_request_id:'c'.repeat(32),
   limits:{logical_ce_pairs:10,ce_attempt_pairs:10,retrieval_iterations:1,selection_rounds:1,duration_ms:30000},generation_mode:'evidence_only',allow_fallback:false};
 const incoming=new NextRequest('http://127.0.0.1:3103/api/pooladapt/query',{method:'POST',headers:{host:'127.0.0.1:3103',origin:'http://127.0.0.1:3103','content-type':'application/json'},body:JSON.stringify(body)});
 const result=await proxy(incoming,'query');
 expect(result.status).toBe(502);expect(fetcher).toHaveBeenCalledTimes(2);
 expect(fetcher.mock.calls.filter(([,options])=>options.method==='POST')).toHaveLength(1);
 expect(fetcher.mock.calls[1][0].pathname).toBe('/execution/'+'c'.repeat(32));
 expect(fetcher.mock.calls[1][0].hostname).toContain('pooladapt-api-history');
});

it('fails closed for production credentials, origins and owner-only administration',async()=>{
 const fetcher=setup();vi.stubEnv('VERCEL','1');vi.stubEnv('POOLADAPT_APP_ORIGIN','https://studio.example');
 const password='synthetic-long-password-for-test-12345';
 vi.stubEnv('POOLADAPT_USERS_JSON',JSON.stringify({owner:{password,role:'owner'},alice:{password,role:'user'}}));
 const auth=(name:string,pass=password)=>'Basic '+Buffer.from(name+':'+pass).toString('base64');
 expect(identity(new NextRequest('https://evil.example/playground',{headers:{authorization:auth('owner')}}))).toBeNull();
 expect(identity(new NextRequest('http://studio.example/playground',{headers:{authorization:auth('owner')}}))).toBeNull();
 expect(identity(new NextRequest('https://studio.example/playground',{headers:{authorization:auth('owner','wrong')}}))).toBeNull();
 expect(sameOrigin(new NextRequest('https://studio.example/api/pooladapt/query',{headers:{origin:'https://evil.example'}}))).toBe(false);
 expect(sameOrigin(new NextRequest('https://studio.example/api/pooladapt/query',{headers:{origin:'https://studio.example'}}))).toBe(true);
 const incoming=new NextRequest('https://studio.example/api/pooladapt/cloud/calibrate',{method:'POST',headers:{authorization:auth('alice'),'X-PoolAdapt-Principal':'pooladapt-owner'}});
 expect((await proxy(incoming,'cloud/calibrate')).status).not.toBe(200);
 expect(fetcher).not.toHaveBeenCalled();
});
