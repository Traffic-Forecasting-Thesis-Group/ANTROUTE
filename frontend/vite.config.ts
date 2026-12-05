import { fileURLToPath, URL } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { readFileSync } from 'node:fs';

const proxy = { '/api': { target: process.env.ANTROUTE_API_TARGET || 'http://127.0.0.1:8000', changeOrigin: true, rewrite: (path: string) => path.replace(/^\/api/, '') } };
const https = process.env.ANTROUTE_HTTPS_CERT && process.env.ANTROUTE_HTTPS_KEY
  ? { cert: readFileSync(process.env.ANTROUTE_HTTPS_CERT), key: readFileSync(process.env.ANTROUTE_HTTPS_KEY) } : undefined;

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    proxy,
    https,
    port: 5173,
    strictPort: true,
  },
  preview: { proxy, https },
});
