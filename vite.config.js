import { readFileSync } from 'node:fs';
import { defineConfig } from 'vite';
import { viteStaticCopy } from 'vite-plugin-static-copy';

const ortPkg = JSON.parse(
  readFileSync(new URL('./node_modules/onnxruntime-web/package.json', import.meta.url), 'utf-8')
);

function stripOversizedOrtWasm() {
  return {
    name: 'strip-oversized-ort-wasm',
    generateBundle(_options, bundle) {
      for (const fileName of Object.keys(bundle)) {
        if (fileName.includes('ort-wasm') && fileName.endsWith('.wasm')) {
          delete bundle[fileName];
        }
      }
    }
  };
}

export default defineConfig({
  define: {
    __ORT_VERSION__: JSON.stringify(ortPkg.version)
  },
  plugins: [
    viteStaticCopy({
      targets: [
        {
          src: 'node_modules/@mediapipe/tasks-vision/wasm/*',
          dest: 'mediapipe-wasm'
        }
      ]
    }),
    stripOversizedOrtWasm()
  ],
  optimizeDeps: {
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