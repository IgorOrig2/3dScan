import { defineConfig } from 'vite';
import { fileURLToPath, URL } from 'node:url';

export default defineConfig({
  resolve: {
    alias: {
      '@core': fileURLToPath(new URL('./src/core', import.meta.url)),
      '@render': fileURLToPath(new URL('./src/render', import.meta.url)),
      '@ui': fileURLToPath(new URL('./src/ui', import.meta.url)),
    },
  },
  preview: {
    host: '0.0.0.0',
    port: 4173,
    allowedHosts: true,
    proxy: { '/daemon': { target: 'http://127.0.0.1:8765', changeOrigin: true, ws: true, rewrite: (p) => p.replace(/^\/daemon/, '') } },
  },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 2000,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
        },
      },
    },
  },
  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: false,
    // The preview is served through a per-session proxy host, so the allow-list
    // cannot be known at build time. This is a local-only dev tool.
    allowedHosts: true,
    cors: true,
    // The Python capture daemon lives on localhost:8765. The browser must never
    // call 127.0.0.1 directly (it is not the sandbox), so the dev server proxies it.
    proxy: {
      '/daemon': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true,
        ws: true,
        rewrite: (p) => p.replace(/^\/daemon/, ''),
      },
    },
  },
});
