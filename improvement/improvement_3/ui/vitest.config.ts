import { defineConfig } from 'vitest/config';
import path from 'node:path';
// Historical verification evidence must never be overwritten by routine tests.
const reportPath = process.env.POOLADAPT_TEST_REPORT_PATH;
export default defineConfig({resolve:{alias:{'@':path.resolve(import.meta.dirname,'.')}},test:{environment:'jsdom',include:['tests/**/*.test.{ts,tsx}'],reporters:reportPath?['default','junit']:['default'],outputFile:reportPath?{junit:reportPath}:undefined}});
