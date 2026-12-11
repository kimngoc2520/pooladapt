import { NextRequest } from 'next/server';
import { proxy } from '@/lib/server/backend';
export const dynamic='force-dynamic';
export function POST(request:NextRequest){return proxy(request,'query');}
