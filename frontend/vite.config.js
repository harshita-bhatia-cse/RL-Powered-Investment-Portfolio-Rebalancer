import { defineConfig } from 'vite';
import { resolve } from 'node:path';

export default defineConfig({
  define: {
    'process.env.NODE_ENV': JSON.stringify('production'),
  },
  server: { proxy: {
    '/api': 'http://127.0.0.1:8501',
    '/portfolio': 'http://127.0.0.1:8501',
    '/static': 'http://127.0.0.1:8501',
    '/dashboard-page': { target: 'http://127.0.0.1:8501', rewrite: () => '/' },
  } },
  build: {
    outDir: resolve(import.meta.dirname, '../src/web/static/react'),
    emptyOutDir: false,
    lib: {
      entry: resolve(import.meta.dirname, 'src/navigation.jsx'),
      name: 'DashboardNavigation',
      formats: ['iife'],
      fileName: () => 'navigation.js',
    },
  },
});
