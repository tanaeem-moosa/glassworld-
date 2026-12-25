import { defineConfig } from 'vite';

export default defineConfig({
  base: '/glassworld-/',
  build: {
    target: 'esnext',
  },
  esbuild: {
    target: 'esnext',
  },
});
