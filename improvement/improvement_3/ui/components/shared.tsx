'use client';
import Link from 'next/link';
import { useRouter,useSearchParams } from 'next/navigation';
import { AlertCircle,ArrowUpRight,Database,LoaderCircle } from 'lucide-react';
import type { ReactNode } from 'react';
import { useEffect } from 'react';
import { useSession } from './providers';
import { Button } from './ui/button';
import { value } from '@/lib/display';
export function PageHeading({eyebrow,title,description,action}:{eyebrow:string;title:string;description:string;action?:ReactNode}){return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>;}
export function Panel({title,description,children,className='',id}:{title:string;description?:string;children:ReactNode;className?:string;id?:string}){return <section className={`panel ${className}`} id={id}><div className="panel-heading"><div><h2>{title}</h2>{description?<p>{description}</p>:null}</div></div>{children}</section>;}
export function Badge({children,tone='neutral'}:{children:ReactNode;tone?:string}){return <span className={`badge ${tone}`}>{children}</span>;}
export function Empty({title='No observations yet',children}:{title?:string;children?:ReactNode}){return <div className="empty"><Database size={26}/><h3>{title}</h3><p>{children??'Run a query in Playground to record an execution.'}</p></div>;}
export function Loading(){return <div className="loading" role="status"><LoaderCircle size={20}/>Loading recorded data…</div>;}
export function Failure({error,retry}:{error:Error;retry?:()=>void}){return <div className="error" role="alert"><AlertCircle size={20}/><div><strong>{error.message}</strong><p>Check backend readiness and the recorded request identity.</p>{retry?<Button variant="outline" size="sm" onClick={retry}>Retry GET</Button>:null}</div></div>;}
export function MetricCard({label,number,detail}:{label:string;number:ReactNode;detail?:string}){return <div className="metric-card"><span title={detail}>{label}</span><strong>{number}</strong><small>{detail}</small></div>;}
export function RequestLinks({id}:{id:string}){return <div className="actions"><Link className="text-link" href={`/inspector?request_id=${id}`}>Inspect candidates <ArrowUpRight size={14}/></Link><Link className="text-link" href={`/agent-trace?request_id=${id}`}>View agent trace <ArrowUpRight size={14}/></Link><Link className="text-link" href={`/logs?request_id=${id}#cost`}>View cost breakdown <ArrowUpRight size={14}/></Link></div>;}
export function RequestScope({children}:{children:(id:string)=>ReactNode}){const params=useSearchParams();const router=useRouter();const {active,setActive}=useSession();const id=params.get('request_id')??active??'';
  useEffect(()=>{if(/^[a-f0-9]{32}$/.test(id)&&id!==active)setActive(id);},[id,active,setActive]);
  return <><form className="request-bar" onSubmit={e=>{e.preventDefault();const data=new FormData(e.currentTarget);setActive(String(data.get('request_id')));router.replace(`?request_id=${String(data.get('request_id'))}`);}}><label htmlFor="request_id">Request identity</label><input key={id} id="request_id" name="request_id" defaultValue={id} required pattern="[a-f0-9]{32}" placeholder="32-character request ID" maxLength={32}/><Button variant="outline" size="sm">Load saved request</Button><Badge>GET only · No inference</Badge></form>{/^[a-f0-9]{32}$/.test(id)?children(id):<Empty title="Choose an execution">Open a request from Playground or Monitoring, or enter its ID above.</Empty>}</>;}
export function DefinitionList({items}:{items:Record<string,string|number|null|undefined>}){return <dl className="definition-list">{Object.entries(items).map(([key,v])=><div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{typeof v==='number'?value(v,5):v??'N/A'}</dd></div>)}</dl>;}
