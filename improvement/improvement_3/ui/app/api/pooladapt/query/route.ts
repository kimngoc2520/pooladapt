import { NextRequest } from 'next/server';
import { proxy } from '@/lib/server/backend';
export const dynamic='force-dynamic';
export const runtime='nodejs';
export const maxDuration=300;
export function POST(request:NextRequest){return proxy(request,'query');}
