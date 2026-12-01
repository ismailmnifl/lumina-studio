/**
 * Non-Destructive Studio Finishing & Export Engine
 * Renders real-time Face Identity Blend, Clarity/Micro-Contrast, Natural Skin Grain,
 * Exposure, Contrast, Vibrance, and Warmth without re-running AI inference.
 */

import { blendRestoredFaceBack } from './faceAlign.js';

export const DEFAULT_ADJUSTMENTS = {
  faceBlend: 78,
  clarity: 35,
  grain: 18,
  exposure: 0,
  contrast: 10,
  vibrance: 12,
  warmth: 4
};

export const PRESET_CONFIGS = {
  auto: {
    enableFaceAI: true,
    adjustments: {
      faceBlend: 78,
      clarity: 35,
      grain: 18,
      exposure: 2,
      contrast: 10,
      vibrance: 12,
      warmth: 4
    }
  },
  portrait: {
    enableFaceAI: true,
    adjustments: {
      faceBlend: 68,
      clarity: 28,
      grain: 24,
      exposure: 4,
      contrast: 8,
      vibrance: 8,
      warmth: 6
    }
  },
  rescue: {
    enableFaceAI: true,
    adjustments: {
      faceBlend: 92,
      clarity: 48,
      grain: 20,
      exposure: 6,
      contrast: 18,
      vibrance: 14,
      warmth: 2
    }
  },
  upscale: {
    enableFaceAI: false,
    adjustments: {
      faceBlend: 0,
      clarity: 40,
      grain: 6,
      exposure: 0,
      contrast: 8,
      vibrance: 10,
      warmth: 0
    }
  }
};

/**
 * Deterministic fast hash noise for organic photographic grain (zero shimmer across frames)
 */
function fastHashNoise(x, y) {
  let n = (x * 374761393 + y * 668265263) ^ 0x5bf03635;
  n = (n ^ (n >> 13)) * 1274126177;
  return ((n ^ (n >> 16)) >>> 0) / 4294967295 - 0.5;
}

/**
 * Builds an un-graded composite at target resolution (upscaled base + feathered faces)
 */
function buildCompositeCanvas(aiResult, faceBlendPct, maxEdge = Infinity) {
  const { upscaledBaseCanvas, restoredFaces, width, height } = aiResult;

  let targetW = width;
  let targetH = height;
  let downRatio = 1;

  if (Math.max(width, height) > maxEdge) {
    downRatio = maxEdge / Math.max(width, height);
    targetW = Math.max(1, Math.round(width * downRatio));
    targetH = Math.max(1, Math.round(height * downRatio));
  }

  const canvas = document.createElement('canvas');
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(upscaledBaseCanvas, 0, 0, targetW, targetH);

  const blend = Math.max(0, Math.min(1, faceBlendPct / 100));
  if (blend > 0 && restoredFaces?.length > 0) {
    for (const face of restoredFaces) {
      const scaledTransform = downRatio === 1
        ? face.transform
        : {
            a: face.transform.a / downRatio,
            b: face.transform.b / downRatio,
            tx: face.transform.tx,
            ty: face.transform.ty
          };
      blendRestoredFaceBack(canvas, face.restored512Canvas, scaledTransform, blend);
    }
  }

  return canvas;
}

/**
 * Applies pixel-accurate Clarity (luminance unsharp micro-contrast),
 * Tone/Color grading, and Organic Film Grain onto `targetCanvas`.
 */
export function renderStudioGrade(aiResult, targetCanvas, params, { maxEdge = Infinity } = {}) {
  const composite = buildCompositeCanvas(aiResult, params.faceBlend, maxEdge);
  const w = composite.width;
  const h = composite.height;

  const ctx = composite.getContext('2d', { willReadFrequently: true });
  const imgData = ctx.getImageData(0, 0, w, h);
  const data = imgData.data;
  const totalPixels = w * h;

  // Luminance buffer for edge-aware Clarity (local micro-contrast without color halos)
  const clarityAmt = (params.clarity || 0) / 100 * 0.85;
  let lum = null;
  let blurLum = null;

  if (clarityAmt > 0.01) {
    lum = new Float32Array(totalPixels);
    for (let i = 0; i < totalPixels; i++) {
      const p = i * 4;
      lum[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }

    // Fast separable 5-tap box blur for local luminance halo base
    const tmp = new Float32Array(totalPixels);
    blurLum = new Float32Array(totalPixels);

    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const x0 = x > 1 ? x - 2 : 0;
        const x1 = x > 0 ? x - 1 : 0;
        const x3 = x + 1 < w ? x + 1 : w - 1;
        const x4 = x + 2 < w ? x + 2 : w - 1;
        tmp[row + x] = (lum[row + x0] + lum[row + x1] + lum[row + x] + lum[row + x3] + lum[row + x4]) * 0.2;
      }
    }

    for (let y = 0; y < h; y++) {
      const y0 = (y > 1 ? y - 2 : 0) * w;
      const y1 = (y > 0 ? y - 1 : 0) * w;
      const y2 = y * w;
      const y3 = (y + 1 < h ? y + 1 : h - 1) * w;
      const y4 = (y + 2 < h ? y + 2 : h - 1) * w;
      for (let x = 0; x < w; x++) {
        blurLum[y2 + x] = (tmp[y0 + x] + tmp[y1 + x] + tmp[y2 + x] + tmp[y3 + x] + tmp[y4 + x]) * 0.2;
      }
    }
  }

  const expMul = Math.pow(2, (params.exposure || 0) / 50 * 0.65);
  const contrastFactor = 1 + (params.contrast || 0) / 100 * 0.9;
  const vibranceAmt = (params.vibrance || 0) / 100 * 0.85;
  const warmthShift = (params.warmth || 0) * 0.45;
  const grainAmp = (params.grain || 0) / 100 * 14.0;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const p = i * 4;

      let r = data[p];
      let g = data[p + 1];
      let b = data[p + 2];

      // 1. Luminance-only Clarity boost
      if (lum && blurLum) {
        const diff = lum[i] - blurLum[i];
        // Softly compress extreme edge diffs to prevent ringing
        const boost = diff * clarityAmt;
        r += boost;
        g += boost;
        b += boost;
      }

      // 2. Exposure & Warmth
      r = r * expMul + warmthShift;
      g = g * expMul;
      b = b * expMul - warmthShift;

      // 3. Smooth Midtone Contrast
      r = (r - 127.5) * contrastFactor + 127.5;
      g = (g - 127.5) * contrastFactor + 127.5;
      b = (b - 127.5) * contrastFactor + 127.5;

      // 4. Smart Vibrance (boosts muted colors more than already saturated skin tones)
      if (Math.abs(vibranceAmt) > 0.005) {
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        const avg = (r + g + b) / 3;
        const sat = (maxC - minC) / 255;
        const amt = vibranceAmt * (1 - Math.min(1, sat));
        r += (r - avg) * amt;
        g += (g - avg) * amt;
        b += (b - avg) * amt;
      }

      // 5. Organic Natural Skin Grain (stronger in midtones, gentle in shadows/highlights)
      if (grainAmp > 0.05) {
        const lumaNorm = Math.max(0, Math.min(1, (r + g + b) / 765));
        const midtoneWeight = 4 * lumaNorm * (1 - lumaNorm);
        const n = fastHashNoise(x, y) * grainAmp * (0.35 + 0.65 * midtoneWeight);
        r += n;
        g += n;
        b += n;
      }

      data[p] = r < 0 ? 0 : r > 255 ? 255 : r;
      data[p + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
      data[p + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
    }
  }

  ctx.putImageData(imgData, 0, 0);

  targetCanvas.width = w;
  targetCanvas.height = h;
  const tCtx = targetCanvas.getContext('2d');
  tCtx.drawImage(composite, 0, 0);
}

/**
 * Exports full-resolution result using native Share Sheet on mobile (to save directly
 * into iPhone Photos) or file download on desktop.
 */
export async function exportStudioImage(aiResult, params, mimeType = 'image/jpeg') {
  const exportCanvas = document.createElement('canvas');
  renderStudioGrade(aiResult, exportCanvas, params, { maxEdge: Infinity });

  const ext = mimeType === 'image/png' ? 'png' : mimeType === 'image/webp' ? 'webp' : 'jpg';
  const quality = mimeType === 'image/png' ? undefined : 0.95;
  const filename = `lumina-enhanced-${Date.now()}.${ext}`;

  const blob = await new Promise((resolve) =>
    exportCanvas.toBlob((b) => resolve(b), mimeType, quality)
  );

  if (!blob) throw new Error('Failed to encode image for export.');

  // On iOS Safari / mobile devices, navigator.share lets you tap "Save Image" straight to Photos
  const isTouchDevice = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
  if (isTouchDevice && navigator.share && navigator.canShare) {
    const file = new File([blob], filename, { type: mimeType });
    if (navigator.canShare({ files: [file] })) {
      try {
        await navigator.share({
          files: [file],
          title: 'Lumina Studio Enhanced Photo'
        });
        return 'shared';
      } catch (err) {
        if (err?.name === 'AbortError') return 'cancelled';
      }
    }
  }

  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  return 'downloaded';
}