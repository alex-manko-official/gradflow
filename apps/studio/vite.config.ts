import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    fs: {
      // allow importing the monorepo @gradflow/core sources and CSV data
      allow: ['..', '../..'],
    },
  },
  optimizeDeps: {
    include: [
      'blockly',
      '@tensorflow/tfjs',
      '@tensorflow/tfjs-core',
      '@tensorflow/tfjs-layers',
    ],
  },
  resolve: {
    // one copy of tfjs and blockly across the monorepo
    dedupe: ['@tensorflow/tfjs', '@tensorflow/tfjs-core', '@tensorflow/tfjs-layers', 'blockly', 'react', 'react-dom'],
  },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 2500,
  },
});
