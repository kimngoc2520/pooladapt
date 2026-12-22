import {it,expect,vi,afterEach} from 'vitest';
import {render,screen,fireEvent,waitFor,cleanup} from '@testing-library/react';
import {QueryClient,QueryClientProvider} from '@tanstack/react-query';
import {CorpusLifecycle} from '@/components/corpus-lifecycle';
import {allowedRoute,allowedParams,localOriginAllowed} from '@/lib/server/policy';
afterEach(()=>{cleanup();vi.unstubAllGlobals();});
it('allows only the two explicit initialization actions through the existing origin gate',()=>{
  expect(allowedRoute('cloud/ready/scifact','POST')).toBe(true);
  expect(allowedRoute('cloud/ready/fiqa','POST')).toBe(true);
  for(const path of ['cloud/validate/fiqa','cloud/ready/other','cloud/ready/../fiqa'])expect(allowedRoute(path,'POST')).toBe(false);
  expect(allowedRoute('cloud/ready/fiqa','GET')).toBe(false);
  expect(allowedParams('cloud/ready/fiqa',new URLSearchParams('url=evil'))).toBe(false);
  expect(localOriginAllowed('https://evil.invalid','127.0.0.1:3103','http:')).toBe(false);
});
it('does not dispatch until clicked, shows initializing then ready without polling',async()=>{
  let complete!:(value:Response)=>void;
  const fetcher=vi.fn(()=>new Promise<Response>(resolve=>{complete=resolve;}));vi.stubGlobal('fetch',fetcher);
  render(<QueryClientProvider client={new QueryClient()}><CorpusLifecycle authorized/></QueryClientProvider>);
  expect(fetcher).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button'));
  expect(screen.getByRole('status').textContent).toContain('Initializing');
  expect((screen.getByRole('button') as HTMLButtonElement).disabled).toBe(true);
  complete(new Response(JSON.stringify({scifact:{operational:true,state:'operational'}})));
  await waitFor(()=>expect(screen.getByRole('status').textContent).toContain('Ready at completion'));
  expect(fetcher).toHaveBeenCalledTimes(1);
});
it('shows unknown failure without retrying',async()=>{
  const fetcher=vi.fn().mockRejectedValue(new Error('offline'));vi.stubGlobal('fetch',fetcher);
  render(<QueryClientProvider client={new QueryClient()}><CorpusLifecycle authorized/></QueryClientProvider>);
  fireEvent.click(screen.getByRole('button'));
  await waitFor(()=>expect(screen.getByRole('status').textContent).toContain('Unavailable or outcome unknown'));
  expect(fetcher).toHaveBeenCalledTimes(1);
});

it('disables billable initialization by default',()=>{
  const fetcher=vi.fn();vi.stubGlobal('fetch',fetcher);
  render(<QueryClientProvider client={new QueryClient()}><CorpusLifecycle/></QueryClientProvider>);
  expect((screen.getByRole('button') as HTMLButtonElement).disabled).toBe(true);
  expect(fetcher).not.toHaveBeenCalled();
});
