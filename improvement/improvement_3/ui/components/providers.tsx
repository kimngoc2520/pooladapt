'use client';
import { QueryClient,QueryClientProvider,useQueryClient } from '@tanstack/react-query';
import { createContext,useContext,useEffect,useState,type ReactNode } from 'react';
const Session=createContext<{active:string|null;setActive:(id:string|null)=>void;running:boolean;setRunning:(busy:boolean)=>void}>({active:null,setActive:()=>{},running:false,setRunning:()=>{}});
export function useSession(){return useContext(Session);}
export function ClearSession(){const query=useQueryClient();const {setActive}=useSession();return <button className="text-button" onClick={()=>{query.removeQueries({queryKey:['execution']});setActive(null);}}>Clear transient results</button>;}
export function Providers({children}:{children:ReactNode}){
  const [query]=useState(()=>new QueryClient({defaultOptions:{queries:{gcTime:30*60*1000,refetchOnWindowFocus:false},mutations:{retry:false}}}));
  const [active,setActive]=useState<string|null>(null);
  const [running,setRunning]=useState(false);
  useEffect(()=>{const timer=setInterval(()=>{const expired=query.getQueryCache().findAll({queryKey:['execution']}).filter(item=>Date.now()-item.state.dataUpdatedAt>30*60*1000);expired.forEach(item=>query.removeQueries({queryKey:item.queryKey,exact:true}));setActive(id=>expired.some(item=>item.queryKey[1]===id)?null:id);},60000);return()=>clearInterval(timer);},[query]);
  return <QueryClientProvider client={query}><Session.Provider value={{active,setActive,running,setRunning}}>{children}</Session.Provider></QueryClientProvider>;
}
