/**
 * Lumina Studio AI Pipeline
 * Orchestrates WebGPU / WASM inference for:
 *  1. Memory-safe overlapping tiled Real-ESRGAN x4v3 super-resolution
 *  2. MediaPipe affine-aligned GFPGAN v1.4 facial restoration
 *  3. MediaPipe Selfie Segmenter foreground mask for Portrait Mode bokeh
 */

import * as ort from 'onnxruntime-web';
import { getModelBuffer } from './modelStore.js';
import {
  detectFaces,
  extractAlignedFace512,
  segmentPortraitForeground
} from './faceAlign.js';

const ortVersion = typeof __ORT_VERSION__ !== 'undefined' ? __ORT_VERSION__ : '1.31.1';
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ortVersion}/dist/`;
ort.env.wasm.simd = true;
if (!window.crossOriginIsolated) {
  ort.env.wasm.numThreads = 1;
}

const sessionCache = new Map();
let forceWasmFallback = false;
let detectedBackend = null;

export function formatPipelineError(err) {
  if (!err) return 'Unknown AI runtime error';
  if (typeof err === 'string') return err;
  if (typeof err === 'number') return `WebGPU/WASM error code ${err}`;
  if (err instanceof Event) return 'Failed to load AI runtime asset (network or WASM error)';
  if (err.message) return err.message;
  try {
    return JSON.stringify(err);
  } catch {
    return String(err);
  }
}

/**
 * Checks whether WebGPU is genuinely available with an active GPU adapter.
 */
export async function detectComputeCapabilities() {
  if (detectedBackend) return detectedBackend;

  let hasWebGPU = false;
  if ('gpu' in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      hasWebGPU = Boolean(adapter);
    } catch {
      hasWebGPU = false;
    }
  }

  const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  detectedBackend = {
    webgpu: hasWebGPU,
    label: hasWebGPU
      ? (isMobile ? 'GPU' : 'WebGPU Ready')
      : (isMobile ? 'WASM' : 'WASM Engine')
  };
  return detectedBackend;
}

async function createSessionForProvider(modelBytes, provider) {
  return ort.InferenceSession.create(modelBytes, {
    executionProviders: [provider],
    graphOptimizationLevel: 'all'
  });
}

async function releaseSession(modelId) {
  const existing = sessionCache.get(modelId);
  if (existing) {
    try {
      await existing.session.release?.();
    } catch {}
    sessionCache.delete(modelId);
  }
}

async function getSessionEntry(modelId, onStatus, signal, forceWasm = false) {
  const cached = sessionCache.get(modelId);
  if (cached && (!forceWasm || cached.provider === 'wasm')) {
    return cached;
  }

  if (cached && forceWasm && cached.provider !== 'wasm') {
    await releaseSession(modelId);
  }

  const modelLabel = modelId === 'esrgan' ? 'Real-ESRGAN 4×' : 'GFPGAN Face AI';

  onStatus?.({
    title: `Loading ${modelLabel}…`,
    detail: 'Reading local IndexedDB model cache',
    pct: 4
  });

  const modelBytes = await getModelBuffer(
    modelId,
    ({ pct, fromCache }) => {
      if (!fromCache) {
        onStatus?.({
          title: `Downloading ${modelLabel}…`,
          detail: 'One-time download — cached in chunks for offline use',
          pct: Math.max(5, Math.min(94, pct))
        });
      }
    },
    signal
  );

  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');

  const caps = await detectComputeCapabilities();
  const tryWebGPU = caps.webgpu && !forceWasm && !forceWasmFallback;

  let session = null;
  let activeProvider = 'wasm';

  if (tryWebGPU) {
    onStatus?.({
      title: `Initializing ${modelLabel}…`,
      detail: 'Compiling WebGPU compute shaders',
      pct: 96
    });
    try {
      session = await createSessionForProvider(modelBytes, 'webgpu');
      activeProvider = 'webgpu';
    } catch (err) {
      console.warn(`[aiPipeline] WebGPU init failed for ${modelId}, switching to WASM:`, err);
      forceWasmFallback = true;
    }
  }

  if (!session) {
    onStatus?.({
      title: `Initializing ${modelLabel}…`,
      detail: 'Preparing WASM neural engine',
      pct: 96
    });
    session = await createSessionForProvider(modelBytes, 'wasm');
    activeProvider = 'wasm';
  }

  const entry = { session, provider: activeProvider };
  sessionCache.set(modelId, entry);
  return entry;
}

/**
 * Runs a session safely: if WebGPU throws mid-inference (e.g. iOS WebKit shader/memory quirk),
 * transparently rebuilds on WASM and retries once.
 */
async function runInferenceSafe(modelId, feeds, onStatus, signal) {
  let entry = await getSessionEntry(modelId, onStatus, signal, false);
  try {
    return await entry.session.run(feeds);
  } catch (err) {
    if (entry.provider === 'webgpu') {
      console.warn(`[aiPipeline] WebGPU runtime error on ${modelId}, retrying on WASM:`, err);
      forceWasmFallback = true;
      await releaseSession(modelId);
      entry = await getSessionEntry(modelId, onStatus, signal, true);
      return await entry.session.run(feeds);
    }
    throw err;
  }
}

function canvasToTensor(canvas, normalizeMode = '01') {
  const { width, height } = canvas;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const { data } = ctx.getImageData(0, 0, width, height);
  const pixelCount = width * height;
  const floatData = new Float32Array(3 * pixelCount);

  if (normalizeMode === '-11') {
    for (let i = 0; i < pixelCount; i++) {
      const p = i * 4;
      floatData[i] = (data[p] / 127.5) - 1.0;
      floatData[pixelCount + i] = (data[p + 1] / 127.5) - 1.0;
      floatData[2 * pixelCount + i] = (data[p + 2] / 127.5) - 1.0;
    }
  } else {
    for (let i = 0; i < pixelCount; i++) {
      const p = i * 4;
      floatData[i] = data[p] / 255.0;
      floatData[pixelCount + i] = data[p + 1] / 255.0;
      floatData[2 * pixelCount + i] = data[p + 2] / 255.0;
    }
  }

  return new ort.Tensor('float32', floatData, [1, 3, height, width]);
}

function tensorToCanvas(tensor, normalizeMode = '01') {
  const [, , height, width] = tensor.dims;
  const src = tensor.data;
  const pixelCount = width * height;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const imgData = ctx.createImageData(width, height);
  const dst = imgData.data;

  if (normalizeMode === '-11') {
    for (let i = 0; i < pixelCount; i++) {
      const p = i * 4;
      const r = (src[i] * 0.5 + 0.5) * 255.0;
      const g = (src[pixelCount + i] * 0.5 + 0.5) * 255.0;
      const b = (src[2 * pixelCount + i] * 0.5 + 0.5) * 255.0;
      dst[p] = r < 0 ? 0 : r > 255 ? 255 : r;
      dst[p + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
      dst[p + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      dst[p + 3] = 255;
    }
  } else {
    for (let i = 0; i < pixelCount; i++) {
      const p = i * 4;
      const r = src[i] * 255.0;
      const g = src[pixelCount + i] * 255.0;
      const b = src[2 * pixelCount + i] * 255.0;
      dst[p] = r < 0 ? 0 : r > 255 ? 255 : r;
      dst[p + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
      dst[p + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      dst[p + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return canvas;
}

/**
 * Computes Safari/WebGPU memory-safe working input dimensions.
 */
function computeSafeInputCanvas(sourceImage, targetScale) {
  const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  const maxOutputEdge = isMobile ? 2560 : 4096;
  const maxOutputPixels = isMobile ? 6_500_000 : 16_000_000;

  const origW = sourceImage.naturalWidth || sourceImage.width;
  const origH = sourceImage.naturalHeight || sourceImage.height;

  const maxInputEdgeFor4x = Math.floor(maxOutputEdge / 4);
  let workW = origW;
  let workH = origH;

  const longest = Math.max(workW, workH);
  if (longest > maxInputEdgeFor4x) {
    const ratio = maxInputEdgeFor4x / longest;
    workW = Math.max(32, Math.round(workW * ratio));
    workH = Math.max(32, Math.round(workH * ratio));
  }

  const outPixels4x = workW * 4 * workH * 4;
  if (outPixels4x > maxOutputPixels) {
    const ratio = Math.sqrt(maxOutputPixels / outPixels4x);
    workW = Math.max(32, Math.floor(workW * ratio));
    workH = Math.max(32, Math.floor(workH * ratio));
  }

  const workCanvas = document.createElement('canvas');
  workCanvas.width = workW;
  workCanvas.height = workH;
  const ctx = workCanvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(sourceImage, 0, 0, workW, workH);

  let outW = Math.round(origW * targetScale);
  let outH = Math.round(origH * targetScale);
  const outLong = Math.max(outW, outH);
  if (outLong > maxOutputEdge) {
    const r = maxOutputEdge / outLong;
    outW = Math.round(outW * r);
    outH = Math.round(outH * r);
  }
  if (outW * outH > maxOutputPixels) {
    const r = Math.sqrt(maxOutputPixels / (outW * outH));
    outW = Math.floor(outW * r);
    outH = Math.floor(outH * r);
  }

  return { workCanvas, outW, outH };
}

/**
 * Runs overlapping tiled Real-ESRGAN x4v3 with smooth linear seam blending.
 */
async function runTiledEsrgan4x(inputCanvas, onTileProgress, onStatus, signal) {
  const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  const tileSize = isMobile ? 192 : 256;
  const overlap = 16;
  const step = tileSize - overlap * 2;
  const scale = 4;

  const inW = inputCanvas.width;
  const inH = inputCanvas.height;
  const outW = inW * scale;
  const outH = inH * scale;

  const xs = [];
  for (let x = 0; x < inW; x += step) {
    xs.push(Math.min(x, Math.max(0, inW - tileSize)));
    if (x + tileSize >= inW) break;
  }
  const ys = [];
  for (let y = 0; y < inH; y += step) {
    ys.push(Math.min(y, Math.max(0, inH - tileSize)));
    if (y + tileSize >= inH) break;
  }

  const accumRGB = new Float32Array(outW * outH * 3);
  const accumWeight = new Float32Array(outW * outH);

  const initialEntry = await getSessionEntry('esrgan', onStatus, signal, false);
  const inputName = initialEntry.session.inputNames[0];
  const outputName = initialEntry.session.outputNames[0];
  const totalTiles = xs.length * ys.length;
  let doneTiles = 0;

  const tileCanvas = document.createElement('canvas');
  const tileCtx = tileCanvas.getContext('2d', { willReadFrequently: true });

  for (const ty of ys) {
    for (const tx of xs) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');

      const tw = Math.min(tileSize, inW - tx);
      const th = Math.min(tileSize, inH - ty);

      tileCanvas.width = tw;
      tileCanvas.height = th;
      tileCtx.clearRect(0, 0, tw, th);
      tileCtx.drawImage(inputCanvas, tx, ty, tw, th, 0, 0, tw, th);

      const inputTensor = canvasToTensor(tileCanvas, '01');
      let results;
      try {
        results = await runInferenceSafe('esrgan', { [inputName]: inputTensor }, onStatus, signal);
      } finally {
        inputTensor.dispose?.();
      }

      const outTensor = results[outputName];
      const outData = outTensor.data;
      const outTileW = tw * scale;
      const outTileH = th * scale;
      const outPlane = outTileW * outTileH;
      const outX0 = tx * scale;
      const outY0 = ty * scale;
      const featherOut = overlap * scale;

      for (let py = 0; py < outTileH; py++) {
        let wy = 1.0;
        if (ty > 0 && py < featherOut) wy = Math.min(wy, (py + 1) / featherOut);
        if (ty + th < inH && py >= outTileH - featherOut) {
          wy = Math.min(wy, (outTileH - py) / featherOut);
        }

        const gy = outY0 + py;
        const rowOffset = gy * outW;

        for (let px = 0; px < outTileW; px++) {
          let wx = 1.0;
          if (tx > 0 && px < featherOut) wx = Math.min(wx, (px + 1) / featherOut);
          if (tx + tw < inW && px >= outTileW - featherOut) {
            wx = Math.min(wx, (outTileW - px) / featherOut);
          }

          const w = wx * wy;
          const srcIdx = py * outTileW + px;
          const dstPixel = rowOffset + outX0 + px;
          const dstIdx = dstPixel * 3;

          accumRGB[dstIdx] += outData[srcIdx] * w;
          accumRGB[dstIdx + 1] += outData[outPlane + srcIdx] * w;
          accumRGB[dstIdx + 2] += outData[2 * outPlane + srcIdx] * w;
          accumWeight[dstPixel] += w;
        }
      }

      outTensor.dispose?.();
      doneTiles++;
      onTileProgress?.(doneTiles, totalTiles);

      await new Promise((r) => setTimeout(r, 0));
    }
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const outCtx = outCanvas.getContext('2d');
  const imgData = outCtx.createImageData(outW, outH);
  const dst = imgData.data;

  const totalPixels = outW * outH;
  for (let i = 0; i < totalPixels; i++) {
    const w = accumWeight[i] || 1;
    const s = i * 3;
    const d = i * 4;
    const r = (accumRGB[s] / w) * 255.0;
    const g = (accumRGB[s + 1] / w) * 255.0;
    const b = (accumRGB[s + 2] / w) * 255.0;

    dst[d] = r < 0 ? 0 : r > 255 ? 255 : r;
    dst[d + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
    dst[d + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
    dst[d + 3] = 255;
  }

  outCtx.putImageData(imgData, 0, 0);
  return outCanvas;
}

async function runGfpganFace(faceCanvas512, onStatus, signal) {
  const entry = await getSessionEntry('gfpgan', onStatus, signal, false);
  const inputName = entry.session.inputNames[0];
  const outputName = entry.session.outputNames[0];

  const inputTensor = canvasToTensor(faceCanvas512, '-11');
  let results;
  try {
    results = await runInferenceSafe('gfpgan', { [inputName]: inputTensor }, onStatus, signal);
  } finally {
    inputTensor.dispose?.();
  }

  const outTensor = results[outputName];
  const restoredCanvas = tensorToCanvas(outTensor, '-11');
  outTensor.dispose?.();
  return restoredCanvas;
}

/**
 * Full Restoration Pipeline
 */
export async function runAiRestoration({
  sourceImage,
  scale = 4,
  enableFaceAI = true,
  onProgress,
  signal
}) {
  const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  const { workCanvas, outW, outH } = computeSafeInputCanvas(sourceImage, scale);

  onProgress?.({
    title: 'Analyzing photo…',
    detail: 'Detecting faces and portrait subject depth',
    pct: 6
  });

  // Run portrait segmentation (for Portrait Bokeh) + face landmark detection
  const [portraitMaskCanvas, detections] = await Promise.all([
    segmentPortraitForeground(workCanvas),
    enableFaceAI ? detectFaces(workCanvas) : Promise.resolve([])
  ]);

  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');

  onProgress?.({
    title: 'Upscaling & Denoising…',
    detail: 'Running Real-ESRGAN 4× neural tiles',
    pct: 15
  });

  const raw4xCanvas = await runTiledEsrgan4x(
    workCanvas,
    (done, total) => {
      const span = enableFaceAI && detections.length > 0 ? 45 : 80;
      const pct = 15 + Math.round((done / total) * span);
      onProgress?.({
        title: `Upscaling Details (${done}/${total} tiles)…`,
        detail: 'Reconstructing sharp edges and removing compression noise',
        pct
      });
    },
    onProgress,
    signal
  );

  const upscaledBaseCanvas = document.createElement('canvas');
  upscaledBaseCanvas.width = outW;
  upscaledBaseCanvas.height = outH;
  const baseCtx = upscaledBaseCanvas.getContext('2d');
  baseCtx.imageSmoothingEnabled = true;
  baseCtx.imageSmoothingQuality = 'high';
  baseCtx.drawImage(raw4xCanvas, 0, 0, outW, outH);

  // Free ESRGAN session on mobile before loading GFPGAN to stay comfortably inside iOS tab RAM
  if (isMobile && enableFaceAI && detections.length > 0) {
    await releaseSession('esrgan');
  }

  const restoredFaces = [];
  if (enableFaceAI && detections.length > 0) {
    const scaleX = outW / workCanvas.width;
    const scaleY = outH / workCanvas.height;
    const avgScale = (scaleX + scaleY) * 0.5;
    const targetFaces = detections.slice(0, 8);

    // Pre-initialize GFPGAN once with clear progress
    await getSessionEntry(
      'gfpgan',
      (prog) => {
        onProgress?.({
          ...prog,
          pct: 60 + Math.round((prog.pct / 100) * 18)
        });
      },
      signal,
      false
    );

    for (let i = 0; i < targetFaces.length; i++) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');

      onProgress?.({
        title: `Enhancing Face ${i + 1} of ${targetFaces.length}…`,
        detail: 'Restoring eyes, hair strands, and natural facial structure',
        pct: 78 + Math.round(((i + 0.5) / targetFaces.length) * 18)
      });

      const det = targetFaces[i];
      const { faceCanvas, transform } = extractAlignedFace512(workCanvas, det);
      const restored512Canvas = await runGfpganFace(faceCanvas, onProgress, signal);

      const scaledTransform = {
        a: transform.a / avgScale,
        b: transform.b / avgScale,
        tx: transform.tx,
        ty: transform.ty
      };

      restoredFaces.push({
        restored512Canvas,
        transform: scaledTransform
      });
    }

    if (isMobile) {
      await releaseSession('gfpgan');
    }
  }

  onProgress?.({
    title: 'Finishing Studio Grade…',
    detail: 'Applying depth bokeh, skin balance, and micro-contrast',
    pct: 98
  });

  return {
    upscaledBaseCanvas,
    restoredFaces,
    portraitMaskCanvas,
    faceCount: restoredFaces.length,
    width: outW,
    height: outH
  };
}