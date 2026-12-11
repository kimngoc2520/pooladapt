'use client';
import { useQuery } from '@tanstack/react-query';
import { z } from 'zod';
export class ApiFailure extends Error { constructor(public code:string,public status:number){super(code);} }
export async function readApi<T>(path:string,schema:z.ZodType<T>,init?:RequestInit):Promise<T>{
  let response:Response;
  try { response=await fetch(`/api/pooladapt/${path}`,{...init,cache:'no-store'}); }
  catch {throw new ApiFailure('CONNECTION_UNAVAILABLE',0);}
  const body:unknown=await response.json().catch(()=>null);
  const parsed=schema.safeParse(body);
  // Failed/timed-out execution responses still contain valuable durable identity.
  if(parsed.success)return parsed.data;
  if(!response.ok){const safe=z.object({detail:z.string().regex(/^[A-Z_]+$/)}).safeParse(body);
    throw new ApiFailure(safe.success?safe.data.detail:'REQUEST_FAILED',response.status);}
  throw new ApiFailure('SCHEMA_INCOMPATIBLE',response.status);
}
export function useRead<T>(path:string,schema:z.ZodType<T>,poll=false,enabled=true){
  return useQuery({queryKey:['api',path],queryFn:()=>readApi(path,schema),enabled,
    staleTime:poll?25000:Infinity,refetchInterval:poll?30000:false,refetchIntervalInBackground:false,
    refetchOnWindowFocus:false,retry:(attempt,error)=>attempt<1 && error instanceof ApiFailure && [0,503].includes(error.status)});
}
