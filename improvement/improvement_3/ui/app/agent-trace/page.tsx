import { Suspense } from 'react';
import View from '@/features/trace/page';
export default function Page(){return <Suspense fallback={<p>Loading view…</p>}><View/></Suspense>;}
