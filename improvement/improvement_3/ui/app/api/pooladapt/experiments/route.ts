import { NextRequest } from 'next/server';
import { proxy } from '@/lib/server/backend';
export const dynamic='force-dynamic';
export function GET(request:NextRequest){return proxy(request,'experiments');}
