import * as React from 'react';
import { render,screen,cleanup } from '@testing-library/react';
import { afterEach,it,expect,vi } from 'vitest';
import { Empty,MetricCard } from '@/components/shared';
import { BenchmarkVisualization } from '@/features/experiments/page';
vi.mock('next/dynamic',()=>({default:()=>()=>null}));
afterEach(cleanup);
it('shows five distinct honest research-unavailable components',()=>{for(let index=0;index<5;index++){render(<BenchmarkVisualization records={[]} index={index} metric="nDCG@10" cost="logical_pairs"/>);}expect(screen.getAllByText('Verified research artifacts pending')).toHaveLength(5);expect(screen.queryByText('0.95')).toBeNull();});
it('keeps N/A and zero distinct in cards',()=>{render(<><MetricCard label="Missing" number="N/A"/><MetricCard label="Measured" number={0}/><Empty title="No saved data"/></>);expect(screen.getByText('N/A')).toBeTruthy();expect(screen.getByText('0')).toBeTruthy();expect(screen.getByText('No saved data')).toBeTruthy();});
