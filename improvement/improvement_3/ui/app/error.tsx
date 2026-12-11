'use client';
export default function ErrorPage({reset}:{reset:()=>void}){return <div role="alert"><h1>View unavailable</h1><p>A safe rendering boundary stopped this view. No inference was retried.</p><button onClick={reset}>Reload view</button></div>;}
