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
      'lucide-react',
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
    rollupOptions: {
      output: {
        // Cache the editor and ML runtime across changes to studio code.
        manualChunks(id) {
          if (id.includes('/node_modules/blockly/')) return 'blockly';
          if (id.includes('/node_modules/@tensorflow/')) return 'tensorflow';
        },
      },
    },
    chunkSizeWarningLimit: 2500,
  },
});
