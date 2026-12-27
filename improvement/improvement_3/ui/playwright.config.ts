import { defineConfig } from '@playwright/test';
export default defineConfig({testDir:'./tests/e2e',timeout:180000,workers:1,fullyParallel:false,
  use:{baseURL:'http://127.0.0.1:3000',channel:process.env.PLAYWRIGHT_CHANNEL,headless:true,viewport:{width:1440,height:1000},trace:'off',video:'off'},
  reporter:[['list'],['junit',{outputFile:process.env.AG4_BROWSER_REPORT??'../../../results/improvement_3/ag4/browser_tests.xml'}]],
  outputDir:'../../../results/improvement_3/ag4/browser-artifacts'});
