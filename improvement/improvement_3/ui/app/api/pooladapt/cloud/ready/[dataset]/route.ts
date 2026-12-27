import {NextRequest} from 'next/server';
import {proxy} from '@/lib/server/backend';
export async function POST(request:NextRequest,context:{params:Promise<{dataset:string}>}){
  const {dataset}=await context.params;
  return proxy(request,`cloud/ready/${dataset}`);
}
