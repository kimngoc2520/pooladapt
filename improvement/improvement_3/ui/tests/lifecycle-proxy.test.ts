import {it,expect,vi,afterEach} from 'vitest';
vi.mock('server-only',()=>({}));
import {NextRequest} from 'next/server';
import {proxy} from '@/lib/server/backend';
afterEach(()=>{(globalThis as typeof globalThis & {pooladaptSnapshots?:Map<string,unknown>}).pooladaptSnapshots?.clear();vi.unstubAllGlobals();vi.unstubAllEnvs();});
function setup(){
  vi.stubEnv('POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED','1');
  vi.stubEnv('POOLADAPT_BACKEND_MODE','modal');vi.stubEnv('POOLADAPT_BACKEND_URL','https://mth1805--pooladapt-api-backend.us-east.modal.run/');
  vi.stubEnv('POOLADAPT_MODAL_KEY','synthetic-key');vi.stubEnv('POOLADAPT_MODAL_SECRET','synthetic-secret');
  const fetcher=vi.fn().mockImplementation(async()=>new Response(JSON.stringify({scifact:{operational:true,state:'operational'}})));
  vi.stubGlobal('fetch',fetcher);return fetcher;
}
function request(body:string,origin='http://127.0.0.1:3103'){
  return new NextRequest('http://127.0.0.1:3103/api/pooladapt/cloud/ready/scifact',
    {method:'POST',headers:{host:'127.0.0.1:3103',origin,'content-type':'application/json'},body});
}
it('sends only an explicit empty-body action with server credentials',async()=>{
  const fetcher=setup();const result=await proxy(request('{}'),'cloud/ready/scifact');
  expect(result.status).toBe(200);expect(fetcher).toHaveBeenCalledTimes(9);
  expect(fetcher.mock.calls[0][0].toString()).toBe('https://mth1805--pooladapt-api-backend.us-east.modal.run/cloud/ready/scifact');
  expect(fetcher.mock.calls[0][1].headers['Modal-Secret']).toBe('synthetic-secret');
  expect(await result.text()).not.toContain('synthetic-secret');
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
});
