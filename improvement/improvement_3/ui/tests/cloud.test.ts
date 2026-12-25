import {it,expect} from 'vitest';
import {backendTarget} from '@/lib/server/target';
const env={POOLADAPT_BACKEND_MODE:'modal',POOLADAPT_BACKEND_URL:'https://mth1805--pooladapt-api-backend.us-east.modal.run',POOLADAPT_MODAL_KEY:'fixture-key',POOLADAPT_MODAL_SECRET:'fixture-secret'};
it('requires server-side Modal credentials and a fixed HTTPS destination',()=>{
  expect(backendTarget(env).headers['Modal-Key']).toBe('fixture-key');
  for(const url of ['http://example.modal.run','https://evil.invalid','https://example.modal.run.evil.invalid','https://user:pass@example.modal.run','https://example.modal.run/query','https://example.modal.run?url=evil'])expect(()=>backendTarget({...env,POOLADAPT_BACKEND_URL:url})).toThrow();
  expect(()=>backendTarget({...env,POOLADAPT_MODAL_SECRET:''})).toThrow();
});
it('keeps local mode separate and does not attach Modal credentials',()=>{
  const local=backendTarget({...env,POOLADAPT_BACKEND_MODE:'local',POOLADAPT_BACKEND_URL:'http://127.0.0.1:8000'});
  expect(local.headers['Modal-Key']).toBeUndefined();expect(local.cloud).toBe(false);
  expect(()=>backendTarget({...env,POOLADAPT_BACKEND_MODE:'local'})).toThrow();
});
