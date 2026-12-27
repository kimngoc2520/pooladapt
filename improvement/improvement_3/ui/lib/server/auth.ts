import {createHash,timingSafeEqual} from 'node:crypto';
import {NextRequest,NextResponse} from 'next/server';

/** Small invitation-only demo access gate. No browser supplied ownership IDs. */
export function identity(request:NextRequest):{principal:string;owner:boolean}|null {
  const local=!process.env.VERCEL&&['localhost','127.0.0.1','[::1]'].includes(request.nextUrl.hostname);
  if(!process.env.POOLADAPT_USERS_JSON)return local?{principal:'pooladapt-owner',owner:true}:null;
  try{
    if(!local&&(!process.env.POOLADAPT_APP_ORIGIN||request.nextUrl.origin!==process.env.POOLADAPT_APP_ORIGIN||request.nextUrl.protocol!=='https:'))return null;
    const header=request.headers.get('authorization')??'';
    if(!header.startsWith('Basic ')||header.length>2048)return null;
    const decoded=Buffer.from(header.slice(6),'base64').toString('utf8'),colon=decoded.indexOf(':');
    if(colon<1)return null;
    const username=decoded.slice(0,colon),password=decoded.slice(colon+1);
    const users=JSON.parse(process.env.POOLADAPT_USERS_JSON);
    if(!Object.hasOwn(users,username))return null;
    const user=users[username];
    if(typeof user.password!=='string'||user.password.length<32||!['owner','user'].includes(user.role))return null;
    const digest=(s:string)=>createHash('sha256').update(s).digest();
    if(!timingSafeEqual(digest(password),digest(user.password)))return null;
    return {principal:user.role==='owner'?'pooladapt-owner':`user_${digest(username).toString('hex')}`,owner:user.role==='owner'};
  }catch{return null;}
}

export function accessDenied(){return NextResponse.json({detail:'SIGN_IN_REQUIRED'},
  {status:401,headers:{'WWW-Authenticate':'Basic realm="PoolAdapt invitation", charset="UTF-8"','Cache-Control':'no-store'}});}

export function sameOrigin(request:NextRequest):boolean {
  const origin=request.headers.get('origin');
  const local=!process.env.VERCEL&&['localhost','127.0.0.1','[::1]'].includes(request.nextUrl.hostname);
  if(local){try{return origin===null||new URL(origin).host===request.headers.get('host');}catch{return false;}}
  return Boolean(process.env.POOLADAPT_APP_ORIGIN&&origin===process.env.POOLADAPT_APP_ORIGIN&&request.nextUrl.origin===origin);
}
