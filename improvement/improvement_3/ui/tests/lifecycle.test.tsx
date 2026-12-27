import {it,expect,vi,afterEach} from 'vitest';
import {render,screen,cleanup} from '@testing-library/react';
import {CorpusLifecycle} from '@/components/corpus-lifecycle';
import {allowedRoute} from '@/lib/server/policy';

afterEach(()=>{cleanup();vi.unstubAllGlobals();});
it('keeps lifecycle information passive with a single Dataset control in Playground',()=>{
 const fetcher=vi.fn();vi.stubGlobal('fetch',fetcher);
 const {rerender}=render(<CorpusLifecycle authorized dataset="scifact"/>);
 expect(screen.getByRole('status').textContent).toContain('Run Query initializes');
 expect(screen.queryByRole('combobox')).toBeNull();expect(screen.queryByRole('button')).toBeNull();
 rerender(<CorpusLifecycle authorized dataset="fiqa" pending/>);
 expect(screen.getByRole('status').textContent).toContain('same resource owner');
 expect(screen.getByRole('status').textContent).toContain('fiqa');
 expect(fetcher).not.toHaveBeenCalled();
});
it('shows missing authorization and retains the restricted lifecycle route allowlist',()=>{
 render(<CorpusLifecycle/>);expect(screen.getByRole('status').textContent).toContain('disabled');
 expect(allowedRoute('cloud/ready/fiqa','POST')).toBe(true);
 expect(allowedRoute('cloud/ready/other','POST')).toBe(false);
 expect(allowedRoute('cloud/validate/fiqa','POST')).toBe(false);
});
