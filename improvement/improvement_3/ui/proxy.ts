import {NextRequest,NextResponse} from 'next/server';
import {identity,accessDenied} from './lib/server/auth';

export function proxy(request:NextRequest){
  const user=identity(request);
  if(!user)return accessDenied();
  if(request.nextUrl.pathname==='/logs'&&!user.owner)return NextResponse.json({detail:'OWNER_ONLY'},{status:403});
  return NextResponse.next();
}
export const config={matcher:['/playground','/inspector','/agent-trace','/logs']};
