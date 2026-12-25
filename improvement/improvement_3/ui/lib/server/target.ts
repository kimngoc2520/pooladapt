/** Server-owned destinations only. Browser input can never choose an upstream. */
export function backendTarget(env:Record<string,string|undefined>):{base:URL;headers:Record<string,string>;cloud:boolean}{
  const base=new URL(env.POOLADAPT_BACKEND_URL??'http://127.0.0.1:8000');
  const cloud=env.POOLADAPT_BACKEND_MODE==='modal';
  if(base.username||base.password||base.search||base.hash||base.pathname!=='/')throw new Error('BACKEND_CONFIGURATION_INVALID');
  const headers:Record<string,string>={'Content-Type':'application/json'};
  if(cloud){
    if(base.protocol!=='https:'||base.hostname!=='mth1805--pooladapt-api-backend.us-east.modal.run'||base.port||!env.POOLADAPT_MODAL_KEY||!env.POOLADAPT_MODAL_SECRET)throw new Error('BACKEND_CONFIGURATION_INVALID');
    headers['Modal-Key']=env.POOLADAPT_MODAL_KEY;headers['Modal-Secret']=env.POOLADAPT_MODAL_SECRET;
  }else{
    if(!['http:','https:'].includes(base.protocol)||!['localhost','127.0.0.1','[::1]'].includes(base.hostname))throw new Error('BACKEND_CONFIGURATION_INVALID');
    if(env.POOLADAPT_BACKEND_TOKEN)headers.Authorization=`Bearer ${env.POOLADAPT_BACKEND_TOKEN}`;
  }
  return {base,headers,cloud};
}
