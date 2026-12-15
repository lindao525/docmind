import { fileURLToPath, URL } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const ownedPath = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));

export default defineConfig({
  plugins: [react()],
  cacheDir: ownedPath('../data/lesson27/vite-cache'),
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    allowedHosts: ['127.0.0.1'],
    headers: {
      'X-Content-Type-Options': 'nosniff',
      'Referrer-Policy': 'no-referrer',
      'Cache-Control': 'no-store',
    },
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:18000',
        changeOrigin: false,
        proxyTimeout: 210_000,
        timeout: 210_000,
      },
    },
  },
  build: {
    outDir: ownedPath('../data/lesson27/frontend-dist'),
    emptyOutDir: true,
    sourcemap: false,
  },
});
