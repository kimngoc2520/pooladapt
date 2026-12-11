import { defineConfig } from 'vitest/config';
import path from 'node:path';
export default defineConfig({resolve:{alias:{'@':path.resolve(import.meta.dirname,'.')}},test:{environment:'jsdom',include:['tests/**/*.test.{ts,tsx}'],reporters:['default','junit'],outputFile:{junit:'../../../results/improvement_3/ag4/frontend_tests.xml'}}});
