import { Suspense } from 'react';
import View from '@/features/inspector/page';
export default function Page(){return <Suspense fallback={<p>Loading view…</p>}><View/></Suspense>;}
