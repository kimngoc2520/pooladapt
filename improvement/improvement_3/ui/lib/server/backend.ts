import 'server-only';
import { NextRequest,NextResponse } from 'next/server';
import { allowedRoute,allowedParams,localOriginAllowed } from './policy';
import { queryRequest } from '../api/schemas';
import { backendTarget } from './target';
const fail=(code:string,status:number)=>NextResponse.json({detail:code},{status,headers:{'Cache-Control':'no-store'}});
async function bounded(stream:ReadableStream<Uint8Array>|null,limit:number):Promise<string>{
  if(!stream)return '';
  const reader=stream.getReader();let size=0;const chunks:Uint8Array[]=[];
  try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>limit)throw new Error('SIZE');chunks.push(value);}}
  finally{reader.releaseLock();}
  return Buffer.concat(chunks).toString('utf8');
}
export async function proxy(request:NextRequest,path:string){
  if(!allowedRoute(path,request.method)||!allowedParams(path,request.nextUrl.searchParams))return fail('ROUTE_NOT_ALLOWED',400);
  if(path.startsWith('cloud/ready/')&&process.env.POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED!=='1')return fail('CLOUD_INITIALIZATION_NOT_AUTHORIZED',403);
  const host=request.nextUrl.hostname;
  if(!['localhost','127.0.0.1','[::1]'].includes(host))return fail('LOCAL_APPLICATION_ONLY',403);
  let target:ReturnType<typeof backendTarget>;
  try{target=backendTarget(process.env);}catch{return fail('BACKEND_CONFIGURATION_INVALID',503);}
  const {base,headers,cloud}=target;
  let body:string|undefined;
  if(request.method==='POST'){
    const origin=request.headers.get('origin');
    // Next normalizes 127.0.0.1 to localhost in nextUrl. Compare against the
    // validated inbound Host to preserve the browser's actual same-origin tuple.
    if(!localOriginAllowed(origin,request.headers.get('host'),request.nextUrl.protocol))return fail('ORIGIN_NOT_ALLOWED',403);
    if(!request.headers.get('content-type')?.startsWith('application/json'))return fail('JSON_REQUIRED',415);
    try{body=await bounded(request.body,32768);}catch{return fail('REQUEST_TOO_LARGE',413);}
    try{const parsed=JSON.parse(body);if(path==='query')queryRequest.parse(parsed);
      else if(!cloud||!parsed||typeof parsed!=='object'||Array.isArray(parsed)||Object.keys(parsed).length!==0)throw new Error('LIFECYCLE_BODY');
    }catch{return fail('INVALID_REQUEST',422);}
  }
  try{
    const url=new URL('/'+path,base);url.search=request.nextUrl.search;
    const timeout=Number(process.env.POOLADAPT_PROXY_TIMEOUT_MS??125000);
    if(!Number.isInteger(timeout)||timeout<1000||timeout>180000)return fail('BACKEND_CONFIGURATION_INVALID',503);
    const response=await fetch(url,{method:request.method,headers,body,cache:'no-store',redirect:'error',
      signal:AbortSignal.timeout(request.method==='POST'||cloud?timeout:15000)});
    const result=await bounded(response.body,6*1024*1024);
    JSON.parse(result);
    return new NextResponse(result,{status:response.status,headers:{'Content-Type':'application/json','Cache-Control':'no-store'}});
  }catch{return fail(request.method==='POST'?'EXECUTION_OUTCOME_UNKNOWN':'BACKEND_UNAVAILABLE',502);}
}
