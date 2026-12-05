import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e', testMatch: 'navigation.spec.ts', workers: 1,
  use: { baseURL: 'http://127.0.0.1:5176', channel: 'msedge', headless: true },
  webServer: { command: 'npm run dev -- --host 127.0.0.1 --port 5176', url: 'http://127.0.0.1:5176',
    reuseExistingServer: false, env: { VITE_API_URL: '/api', VITE_GOOGLE_MAPS_API_KEY: '' } },
});
