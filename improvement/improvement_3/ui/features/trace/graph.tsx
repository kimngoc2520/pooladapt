'use client';
import { ReactFlow,Background,Controls,MarkerType } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import type { Trace } from '@/lib/api/schemas';
import { useMemo } from 'react';
export default function EventGraph({trace,onSelect}:{trace:Trace;onSelect:(sequence:number)=>void}){
  const events=trace.engine_trace.events;
  const nodes=useMemo(()=>events.map((e,i)=>({id:e.event_id,position:{x:(i%3)*270,y:Math.floor(i/3)*125},
    data:{label:`${e.sequence}. ${e.action??(e.phase==='terminal'?e.state_after:'Evidence assessment')}\n${e.phase} · ${e.state_after}\n${e.reason_codes.join(', ')}`},
    style:{borderColor:e.phase==='terminal'?'#60a5fa':e.error?'#fb7185':undefined,whiteSpace:'pre-line' as const},draggable:false})),[events]);
  const edges=useMemo(()=>events.slice(1).map((e,i)=>({id:`edge-${i}`,source:events[i].event_id,target:e.event_id,
    markerEnd:{type:MarkerType.ArrowClosed,color:'#64748b'},style:{stroke:'#64748b'},animated:false})),[events]);
  return <div className="graph"><ReactFlow nodes={nodes} edges={edges} onNodeClick={(_,node)=>onSelect(events.findIndex(e=>e.event_id===node.id))} fitView minZoom={.2} maxZoom={2} nodesConnectable={false} colorMode="dark" aria-label="Recorded execution event graph"><Background color="#334155"/><Controls showInteractive={false}/></ReactFlow></div>;
}
