import { Suspense } from 'react';
import View from '@/features/overview/page';
export const dynamic='force-dynamic';
export default function Page(){return <Suspense fallback={<p>Loading view…</p>}><View lifecycleAuthorized={process.env.POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED==='1'}/></Suspense>;}
