import {test,expect} from '@playwright/test';
import {mkdtemp,rm,readFile} from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
expect.configure({timeout:20000});

test('current six-page Studio, fixture-only execution, research provenance and zero navigation inference',async({page,request})=>{
  test.setTimeout(360000);
  const temp=await mkdtemp(path.join(os.tmpdir(),'pooladapt-browser-review-'));
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
  let posts=0;page.on('request',r=>{if(r.method()==='POST'&&r.url().endsWith('/query'))posts++;});
  try{
    const h=await (await request.get('/api/pooladapt/health')).json();
    expect(h.corpus_capabilities.demo.record_kind).toBe('mock');
    const catalog=await (await request.get('/api/pooladapt/experiments')).json();
    const canonical=JSON.parse(await readFile(path.resolve('../../../results/improvement_3/f6/dashboard_aggregates.json'),'utf8'));
    expect(catalog.items.map((r:{id:string;quality:unknown})=>({id:r.id,quality:r.quality}))).toEqual(canonical.map((r:{id:string;quality:unknown})=>({id:r.id,quality:r.quality})));
    expect(catalog.items).toHaveLength(40);expect(catalog.statistics.length).toBeGreaterThan(0);
    await page.goto('/playground');
    await expect(page.locator('.strategy-card')).toHaveCount(4);
    let last='';
    for(const [index,id,budget] of [[0,'S0','20'],[1,'S1','100'],[2,'ANCHOR','20'],[3,'POOLADAPT_AGENTIC','50']] as const){
      await page.locator('.strategy-card').nth(index).click();
      await page.getByRole('textbox',{name:'Query',exact:true}).fill('How do retrieval anchors guide candidate selection?');
      if(id!=='S1')await page.locator('select[name=budget]').selectOption(budget);
      else await expect(page.locator('select[name=budget]')).toBeDisabled();
      await expect(page.getByRole('button',{name:'Run Query',exact:true})).toBeEnabled();
      const wait=page.waitForResponse(r=>r.url().endsWith('/api/pooladapt/query')&&r.request().method()==='POST');
      // Two synchronous submissions must admit one request through the root lock.
      await page.getByRole('form',{name:'Query execution'}).evaluate((form:HTMLFormElement)=>{form.requestSubmit();form.requestSubmit();});
      const response=await (await wait).json();last=response.request_id;
      expect(response.requested_strategy_id).toBe(id);expect(response.record_kind).toBe('mock');
      expect(response.usage.logical_spent).toBeLessThanOrEqual(Number(budget));
      expect(response.usage.llm_calls).toBe(0);expect(response.answer).toBeNull();
      await expect(page.getByRole('heading',{name:'Execution result'})).toBeVisible();
      await expect(page.getByRole('button',{name:'Run Query',exact:true})).toBeEnabled();
      expect(posts).toBe(index+1);
    }
    const savedPosts=posts;
    await page.getByRole('link',{name:'Inspect candidates',exact:false}).first().click();
    await expect(page.getByRole('group',{name:'Candidate pool grid'}).getByRole('button')).toHaveCount(100);
    const snapshot=await (await request.get(`/api/pooladapt/inspection/${last}`)).json();
    const pool=snapshot.pools[0],round=pool.rounds.at(-1);
    expect(await page.locator('.anchor-marker').count()).toBe(pool.candidates.filter((c:{bm25_rank:number|null;dense_rank:number|null})=>c.bm25_rank===1||c.dense_rank===1).length);
    expect(await page.locator('.top-marker').count()).toBe(round.ranking.filter((r:{final_rank:number})=>r.final_rank<=10).length);
    expect(round.ranking.filter((r:{score_status:string;ce_score:number|null})=>r.score_status==='unselected').every((r:{ce_score:number|null})=>r.ce_score===null)).toBe(true);
    const cells=page.getByRole('group',{name:'Candidate pool grid'}).getByRole('button');
    await cells.first().focus();await page.keyboard.press('ArrowRight');await page.keyboard.press('Enter');await expect(cells.nth(1)).toHaveAttribute('aria-pressed','true');
    await page.getByRole('combobox',{name:'Grid selection filter'}).selectOption('anchors');
    await page.getByRole('combobox',{name:'Grid selection filter'}).selectOption('all');
    await page.getByRole('link',{name:'Agent Trace',exact:true}).click();
    await expect(page).toHaveURL(new RegExp(last));
    await expect(page.getByRole('heading',{name:'Decision timeline'})).toBeVisible();
    const recorded=await (await request.get(`/api/pooladapt/trace/${last}`)).json();
    expect(await page.locator('.decision-timeline li').count()).toBe(recorded.engine_trace.events.length);
    await page.getByRole('link',{name:'Research Dashboard',exact:true}).click();
    await expect(page.locator('.method-chip')).toHaveCount(7);
    await expect(page.getByText('Pending Calibration',{exact:true}).first()).toBeVisible();
    await expect(page.getByRole('heading',{name:'Strategy comparison'})).toBeVisible();
    await expect(page.getByText('0.391185',{exact:true}).first()).toBeVisible();
    await page.getByRole('combobox',{name:'Statistical protocol'}).selectOption('F5');
    await expect(page.getByText('Holm4 for primary contrasts',{exact:true})).toBeVisible();
    await page.getByRole('combobox',{name:'Statistical protocol'}).selectOption('F6');
    await expect(page.getByText('Holm12',{exact:true})).toBeVisible();
    const routes=['/','/playground',`/inspector?request_id=${last}`,`/agent-trace?request_id=${last}`,'/experiments',`/logs?request_id=${last}`];
    for(const width of [1920,1440,1366,390]){
      await page.setViewportSize({width,height:width===1920?1080:width===1440?900:width===1366?768:844});
      for(const [i,route] of routes.entries()){
        await page.goto(route);await expect(page.locator('h1')).toBeVisible();
        if(route.startsWith('/inspector'))await expect(page.locator('.candidate-cell')).toHaveCount(100);
        if(route==='/experiments')await expect(page.getByRole('heading',{name:'Strategy comparison'})).toBeVisible();
        if(route==='/'||route.startsWith('/inspector')||route.startsWith('/agent-trace')||route==='/experiments')await expect(page.locator('.chart svg').first()).toBeVisible();
        expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
        if(width===1440||width===390)await page.screenshot({path:path.join(temp,`${width}-${i}.png`),fullPage:true});
      }
    }
    await page.getByRole('button',{name:'Toggle color theme'}).click();await expect(page.locator('.studio')).toHaveAttribute('data-theme','light');
    await page.screenshot({path:path.join(temp,'light.png'),fullPage:true});
    await page.getByRole('button',{name:'Toggle sidebar'}).click();await expect(page.locator('.studio')).toHaveClass(/collapsed/);
    expect(posts).toBe(savedPosts);expect(errors).toEqual([]);
    // A missing backend never becomes an invented successful response.
    await page.route('**/api/pooladapt/strategies',r=>r.fulfill({status:502,contentType:'application/json',body:JSON.stringify({detail:'BACKEND_UNAVAILABLE'})}));
    await page.reload();await page.goto('/playground');await expect(page.getByRole('button',{name:'Run Query',exact:true})).toBeDisabled();
  }finally{await rm(temp,{recursive:true,force:true});}
});
