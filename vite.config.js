import { defineConfig } from 'vite';
import { viteStaticCopy } from 'vite-plugin-static-copy';

export default defineConfig({
  plugins: [
    viteStaticCopy({
      targets: [
        {
          src: 'node_modules/onnxruntime-web/dist/ort-wasm-*.{wasm,mjs}',
          dest: 'ort'
        },
        {
          src: 'node_modules/@mediapipe/tasks-vision/wasm/*',
          dest: 'mediapipe-wasm'
        }
      ]
    })
  ],
  optimizeDeps: {
    // Prevents Vite pre-bundling from breaking ORT dynamic .mjs / .wasm imports
    exclude: ['onnxruntime-web']
  },
  server: {
    host: true,
    port: 5173
  },
  build: {
    target: 'esnext',
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 2000
  }
});