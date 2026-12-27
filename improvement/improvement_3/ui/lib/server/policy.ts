export function allowedRoute(path:string,method:string):boolean {
  if(method==='POST')return path==='query'||/^cloud\/ready\/(scifact|fiqa)$/.test(path);
  return method==='GET' && (/^(health|strategies|metrics|requests|experiments)$/.test(path)
    || /^(trace|inspection|execution)\/[a-f0-9]{32}$/.test(path)
    || /^experiments\/[A-Za-z0-9_-]{1,64}$/.test(path));
}
const keys:Record<string,string[]>={metrics:['strategy_id','record_kind'],requests:['limit','cursor','strategy_id','status','from_time','to_time','request_id','budget']};
export function allowedParams(path:string,params:URLSearchParams):boolean {
  return [...params].every(([key,value])=>(keys[path]??[]).includes(key)&&value.length<=128&&params.getAll(key).length===1);
}
export function localOriginAllowed(origin:string|null,host:string|null,protocol:string):boolean {
  if(!host)return false;
  try{const target=new URL(`${protocol}//${host}`);return ['localhost','127.0.0.1','[::1]'].includes(target.hostname)
    && ['http:','https:'].includes(protocol) && (origin===null||origin===target.origin);}catch{return false;}
}
