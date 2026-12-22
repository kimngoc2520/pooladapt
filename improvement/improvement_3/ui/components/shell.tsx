'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useState } from 'react';
import { Activity,FlaskConical,Grid3X3,Layers,Menu,Network,Play,ScrollText,Sun,Moon } from 'lucide-react';
import { useRead } from '@/lib/api/client';
import { health } from '@/lib/api/schemas';
import { ClearSession,useSession } from './providers';
const links=[['/','Overview',Layers],['/playground','Playground',Play],['/inspector','Candidate Inspector',Grid3X3],['/agent-trace','Agent Trace',Network],['/experiments','Experiments',FlaskConical],['/logs','Execution Logs',ScrollText]] as const;
export function Shell({children}:{children:React.ReactNode}){
  const path=usePathname();const [collapsed,setCollapsed]=useState(false);const [light,setLight]=useState(false);
  const h=useRead('health',health,true);const {active}=useSession();
  return <div className={`studio ${collapsed?'collapsed':''}`} data-theme={light?'light':'dark'}>
    <aside className="sidebar"><Link href="/" className="brand" aria-label="PoolAdapt Studio home"><span className="brand-mark"><Layers size={22}/></span><span className="brand-name">PoolAdapt<span>STUDIO / RESEARCH CONSOLE</span></span></Link>
      <div className="sidebar-caption">WORKSPACE</div><nav aria-label="Main navigation">{links.map(([href,label,Icon])=><Link key={href} href={active&&['/inspector','/agent-trace'].includes(href)?`${href}?request_id=${active}`:href} aria-current={path===href?'page':undefined} className={path===href?'active':''} title={label}><Icon size={19}/><span>{label}</span>{path===href?<i/>:null}</Link>)}</nav>
      <div className="sidebar-note"><span className="dot"/> LOCAL DEVELOPMENT<p>Candidate-level selective reranking.<br/>Transparent by design.</p><small>AG4 · Evidence-first execution</small></div>
    </aside>
    <div className="main"><header className="global-header"><div className="header-left"><button className="icon-button" aria-label="Toggle sidebar" aria-expanded={!collapsed} onClick={()=>setCollapsed(!collapsed)}><Menu size={19}/></button><span className="breadcrumb">Workspace <span>/</span> <b>{links.find(([href])=>href===path)?.[1]??'Research console'}</b></span></div>
      <div className="header-right"><span className={`readiness ${h.data?.readiness?'ready':''}`} role="status"><Activity size={14}/>{h.isError?'Backend unavailable':h.isPending?'Connecting':h.data?.readiness?'Backend ready':'No operational corpus'}</span><button className="icon-button" aria-label="Toggle color theme" onClick={()=>setLight(!light)}>{light?<Moon size={18}/>:<Sun size={18}/>}</button></div></header>
      <main id="main-content" className="content">{children}</main><footer><span>PoolAdapt Studio · Local research environment</span><ClearSession/></footer>
    </div>
  </div>;
}
