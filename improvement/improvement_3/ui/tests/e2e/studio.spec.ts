import { test,expect } from '@playwright/test';
import { mkdir,writeFile } from 'node:fs/promises';
import path from 'node:path';
const out=path.resolve('../../../results/improvement_3/ag4');
test('real local execution → persisted inspection → recorded trace → all six pages',async({page,request})=>{
  await mkdir(path.join(out,'screenshots'),{recursive:true});
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));
  const postRequests:string[]=[];page.on('request',r=>{if(r.method()==='POST'&&r.url().endsWith('/api/pooladapt/query'))postRequests.push(r.url());});
  const query='amber flowers water sunlight';
  await page.goto('/playground');
  await expect(page.getByText('Backend ready',{exact:true})).toBeVisible({timeout:120000});
  await page.getByRole('textbox',{name:'Research query'}).fill(query);
  await expect(page.getByRole('combobox',{name:'Strategy',exact:true})).toHaveValue('S3');
  const responsePromise=page.waitForResponse(r=>r.url().endsWith('/api/pooladapt/query')&&r.request().method()==='POST');
  await page.getByRole('button',{name:'Run execution'}).click();
  const response=await responsePromise;expect(response.status()).toBe(200);const first=await response.json();
  expect(first.status).toBe('evidence_only');expect(first.answer).toBeNull();expect(first.usage.selection_rounds).toBe(2);
  expect(first.usage.logical_spent).toBe(20);expect(first.usage.ce_attempts_dispatched).toBe(20);
  await expect(page.getByText('Execution result',{exact:true})).toBeVisible();
  await page.screenshot({path:path.join(out,'screenshots/playground.png'),fullPage:true});
  await page.getByRole('link',{name:'Inspect candidates'}).click();
  await expect(page.getByRole('group',{name:'Candidate pool grid'}).getByRole('button')).toHaveCount(100);
  await page.getByRole('group',{name:'Candidate pool grid'}).getByRole('button').nth(14).click();
  await expect(page.getByText('Candidate details',{exact:true})).toBeVisible();
  const saved=await request.get(`/api/pooladapt/inspection/${first.request_id}`);const snapshot=await saved.json();
  expect(snapshot.pools[0].rounds).toHaveLength(2);expect(snapshot.pools[0].candidates).toHaveLength(100);
  await page.getByLabel('Selection snapshot').selectOption('0');
  await expect(page.getByText(/round 1$/)).toBeVisible();
  await page.getByLabel('Selection snapshot').selectOption('-1');
  await page.screenshot({path:path.join(out,'screenshots/inspector.png'),fullPage:true});
  await page.getByRole('link',{name:'Agent Trace',exact:true}).click();
  await expect(page.locator('.react-flow__node')).toHaveCount((await (await request.get(`/api/pooladapt/trace/${first.request_id}`)).json()).engine_trace.events.length);
  await page.locator('.react-flow__node').first().click();
  await page.screenshot({path:path.join(out,'screenshots/agent-trace.png'),fullPage:true});
  expect(postRequests).toHaveLength(1);
  const actualTrace=await (await request.get(`/api/pooladapt/trace/${first.request_id}`)).json();
  expect(actualTrace.engine_trace.final_budget.logical_spent).toBe(first.usage.logical_spent);
  // Deliberate additional functional cases use the SAME Next proxy and live API.
  const run=async(strategy_id:string,limits:Record<string,number>={},allow_fallback=false)=>{
    const r=await request.post('/api/pooladapt/query',{data:{query,corpus_id:'local',strategy_id,
      limits:{logical_ce_pairs:100,ce_attempt_pairs:100,retrieval_iterations:2,selection_rounds:5,duration_ms:120000,...limits},generation_mode:'evidence_only',allow_fallback}});
    expect(r.status()).toBe(200);return r.json();};
  const warm=await run('S3');expect(warm.usage.cache_hits).toBe(20);expect(warm.usage.ce_attempts_dispatched).toBe(0);
  const prefix=await run('S0');expect(prefix.usage.logical_spent).toBe(10);expect(prefix.usage.selection_rounds).toBe(1);
  const limited=await run('S3',{logical_ce_pairs:10,ce_attempt_pairs:10});expect(limited.status).toBe('abstained');expect(limited.usage.logical_spent).toBe(10);
  const fallback=await run('S3',{},true);expect(fallback.fallback_used).toBe(true);expect(fallback.usage.logical_spent).toBe(100);expect(fallback.selection_rounds.map((r:{document_ids:string[]})=>r.document_ids.length)).toEqual([10,90]);
  await page.getByRole('link',{name:'Overview',exact:true}).click();await expect(page.getByText('Recorded executions',{exact:true})).toBeVisible();
  await page.screenshot({path:path.join(out,'screenshots/overview.png'),fullPage:true});
  await page.getByRole('link',{name:'Experiments',exact:true}).click();await expect(page.getByText('Verified research artifacts pending')).toHaveCount(5);
  await page.screenshot({path:path.join(out,'screenshots/experiments.png'),fullPage:true});
  await page.getByRole('tab',{name:'Live System Metrics'}).click();await expect(page.getByText('Recorded executions',{exact:true})).toBeVisible();
  await page.getByRole('link',{name:'Execution Logs',exact:true}).click();await expect(page.getByText(first.request_id,{exact:true})).toBeVisible();
  await page.screenshot({path:path.join(out,'screenshots/logs.png'),fullPage:true});
  await page.setViewportSize({width:375,height:812});await page.goto(`/inspector?request_id=${warm.request_id}`);
  await expect(page.getByRole('group',{name:'Candidate pool grid'}).getByRole('button')).toHaveCount(100);
  await page.screenshot({path:path.join(out,'screenshots/inspector-mobile.png'),fullPage:true});
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>window.innerWidth);expect(overflow).toBe(false);
  expect(errors).toEqual([]);
  const totals=await (await request.get('/api/pooladapt/metrics')).json();expect(totals.population.n).toBe(5);
  await writeFile(path.join(out,'end_to_end_smoke.json'),JSON.stringify({status:'PASS',scope:'Browser → Next proxy → real offline models → owned SQLite → saved views',
    fictional_fixture:true,benchmark_evaluation:false,external_llm_called:false,
    scenarios:[prefix,first,limited,warm,fallback].map((r,i)=>({scenario:['S0 prefix','S3 multi-round','budget-limited','warm reuse','full fallback'][i],
      request_id:r.request_id,status:r.status,usage:{logical_spent:r.usage.logical_spent,actual_attempts:r.usage.ce_attempts_dispatched,cache_hits:r.usage.cache_hits,rounds:r.usage.selection_rounds},termination_reason:r.termination_reason})),
    navigation_post_count:postRequests.length,page_errors:errors,recorded_executions:totals.population.n,
    model_identities:first.models},null,2));
});
test('proxy refuses arbitrary paths, invalid inputs and unavailable learned strategies',async({request})=>{
  expect((await request.get('/api/pooladapt/metrics?url=http://example.com')).status()).toBe(400);
  expect((await request.post('/api/pooladapt/query',{data:{query:' ',corpus_id:'local'}})).status()).toBe(422);
  const r=await request.post('/api/pooladapt/query',{data:{query:'permitted fixture',corpus_id:'local',strategy_id:'S2',limits:{logical_ce_pairs:20,ce_attempt_pairs:20,retrieval_iterations:1,selection_rounds:1,duration_ms:30000},generation_mode:'evidence_only',allow_fallback:false}});
  expect(r.status()).toBe(409);expect((await r.json()).detail).toBe('SELECTOR_UNAVAILABLE');
});
