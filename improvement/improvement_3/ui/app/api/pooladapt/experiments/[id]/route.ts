import { NextRequest } from 'next/server';
import { proxy } from '@/lib/server/backend';
export const dynamic='force-dynamic';
export async function GET(request:NextRequest,{params}:{params:Promise<{id:string}>}){const {id}=await params;return proxy(request,'experiments/'+id);}
