'use client';
import {useState} from 'react';
import {useQueryClient} from '@tanstack/react-query';
import {z} from 'zod';
import {readApi} from '@/lib/api/client';
import {Button} from '@/components/ui/button';
const readiness=z.record(z.string(),z.object({operational:z.boolean(),state:z.string()}));
export function CorpusLifecycle({authorized=false}:{authorized?:boolean}){
  const cache=useQueryClient();
  const [dataset,setDataset]=useState('scifact');
  const [state,setState]=useState<'idle'|'initializing'|'ready'|'unavailable'>('idle');
  async function initialize(){
    setState('initializing');
    try{
      const result=await readApi(`cloud/ready/${dataset}`,readiness,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
      setState(result[dataset]?.operational?'ready':'unavailable');
      await Promise.all(['health','strategies'].map(path=>cache.invalidateQueries({queryKey:['api',path]})));
    }catch{setState('unavailable');}
  }
  return <div className="notice">
    <label>Cloud corpus to initialize or switch to <select aria-label="Cloud corpus" value={dataset} disabled={state==='initializing'} onChange={e=>{setDataset(e.target.value);setState('idle');}}><option value="scifact">SciFact</option><option value="fiqa">FiQA</option></select></label>
    <Button type="button" disabled={!authorized||state==='initializing'} onClick={()=>void initialize()}>Initialize selected cloud corpus</Button>
    {!authorized?<p>Cloud initialization disabled pending deployment and compute authorization.</p>:null}
    <p role="status">{state==='initializing'?'Initializing and checking readiness. Do not resubmit; the other corpus may be evicted.':state==='ready'?'Ready at completion. Refresh readiness after idle time; cloud resources may scale to zero.':state==='unavailable'?'Unavailable or outcome unknown. Refresh readiness once before considering another explicit action. No automatic retry was made.':'Explicit owner action: may incur cloud compute. Only one corpus is resident. No background polling.'}</p>
  </div>;
}
