/**
 * Non-Destructive Studio Finishing & Export Engine
 * Real-time Face Identity Blend, Portrait Depth Bokeh, Skin Tone Balance,
 * Clarity/Micro-Contrast, Natural Skin Grain, Tone/Color, and Selective Color Pop Mixer.
 */

import { blendRestoredFaceBack } from './faceAlign.js';

export const DEFAULT_ADJUSTMENTS = {
  faceBlend: 78,
  portraitBlur: 0,
  skinTone: 0,
  clarity: 35,
  grain: 18,
  exposure: 0,
  contrast: 10,
  vibrance: 12,
  warmth: 4,
  popReds: 0,
  popOranges: 0,
  popYellows: 0,
  popGreens: 0,
  popBlues: 0
};

export const PRESET_CONFIGS = {
  auto: {
    enableFaceAI: true,
    adjustments: {
      ...DEFAULT_ADJUSTMENTS,
      faceBlend: 78,
      portraitBlur: 0,
      skinTone: 0,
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
      ...DEFAULT_ADJUSTMENTS,
      faceBlend: 74,
      portraitBlur: 52,
      skinTone: 6,
      clarity: 28,
      grain: 20,
      exposure: 4,
      contrast: 8,
      vibrance: 10,
      warmth: 5
    }
  },
  rescue: {
    enableFaceAI: true,
    adjustments: {
      ...DEFAULT_ADJUSTMENTS,
      faceBlend: 92,
      portraitBlur: 0,
      skinTone: 2,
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
      ...DEFAULT_ADJUSTMENTS,
      faceBlend: 0,
      portraitBlur: 0,
      skinTone: 0,
      clarity: 40,
      grain: 6,
      exposure: 0,
      contrast: 8,
      vibrance: 10,
      warmth: 0
    }
  }
};

function fastHashNoise(x, y) {
  let n = (x * 374761393 + y * 668265263) ^ 0x5bf03635;
  n = (n ^ (n >> 13)) * 1274126177;
  return ((n ^ (n >> 16)) >>> 0) / 4294967295 - 0.5;
}

/**
 * Multi-pass bilinear pyramid blur (works identically across iOS Safari & Desktop
 * with zero ctx.filter glitches, producing creamy DSLR-style lens bokeh).
 */
function createBlurredBackground(sourceCanvas, blurStrengthPct) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const factor = Math.max(2, Math.round(2 + (blurStrengthPct / 100) * 16));

  const sw = Math.max(16, Math.round(w / factor));
  const sh = Math.max(16, Math.round(h / factor));
  const mw = Math.max(24, Math.round(w / Math.max(2, factor * 0.55)));
  const mh = Math.max(24, Math.round(h / Math.max(2, factor * 0.55)));

  const pass1 = document.createElement('canvas');
  pass1.width = mw;
  pass1.height = mh;
  const p1 = pass1.getContext('2d');
  p1.imageSmoothingEnabled = true;
  p1.imageSmoothingQuality = 'high';
  p1.drawImage(sourceCanvas, 0, 0, mw, mh);

  const pass2 = document.createElement('canvas');
  pass2.width = sw;
  pass2.height = sh;
  const p2 = pass2.getContext('2d');
  p2.imageSmoothingEnabled = true;
  p2.imageSmoothingQuality = 'high';
  p2.drawImage(pass1, 0, 0, sw, sh);

  // Ping-pong once at small scale for smoother bokeh rolloff
  p1.clearRect(0, 0, mw, mh);
  p1.drawImage(pass2, 0, 0, mw, mh);

  const out = document.createElement('canvas');
  out.width = w;
  out.height = h;
  const oCtx = out.getContext('2d');
  oCtx.imageSmoothingEnabled = true;
  oCtx.imageSmoothingQuality = 'high';
  oCtx.drawImage(pass1, 0, 0, w, h);

  return out;
}

/**
 * Builds composite at target resolution:
 * 4x Upscaled Base + Feathered GFPGAN Faces + Optional Portrait Depth Bokeh
 */
function buildCompositeCanvas(aiResult, params, maxEdge = Infinity) {
  const { upscaledBaseCanvas, restoredFaces, portraitMaskCanvas, width, height } = aiResult;

  let targetW = width;
  let targetH = height;
  let downRatio = 1;

  if (Math.max(width, height) > maxEdge) {
    downRatio = maxEdge / Math.max(width, height);
    targetW = Math.max(1, Math.round(width * downRatio));
    targetH = Math.max(1, Math.round(height * downRatio));
  }

  const sharpCanvas = document.createElement('canvas');
  sharpCanvas.width = targetW;
  sharpCanvas.height = targetH;
  const sCtx = sharpCanvas.getContext('2d', { willReadFrequently: true });
  sCtx.imageSmoothingEnabled = true;
  sCtx.imageSmoothingQuality = 'high';
  sCtx.drawImage(upscaledBaseCanvas, 0, 0, targetW, targetH);

  const blend = Math.max(0, Math.min(1, (params.faceBlend || 0) / 100));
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
      blendRestoredFaceBack(sharpCanvas, face.restored512Canvas, scaledTransform, blend);
    }
  }

  const blurPct = params.portraitBlur || 0;
  if (blurPct > 1 && portraitMaskCanvas) {
    const blurredBg = createBlurredBackground(sharpCanvas, blurPct);

    // Cut out sharp foreground subject using MediaPipe confidence mask
    const fgCanvas = document.createElement('canvas');
    fgCanvas.width = targetW;
    fgCanvas.height = targetH;
    const fgCtx = fgCanvas.getContext('2d');
    fgCtx.imageSmoothingEnabled = true;
    fgCtx.imageSmoothingQuality = 'high';
    fgCtx.drawImage(sharpCanvas, 0, 0);
    fgCtx.globalCompositeOperation = 'destination-in';
    fgCtx.drawImage(portraitMaskCanvas, 0, 0, targetW, targetH);

    const bCtx = blurredBg.getContext('2d', { willReadFrequently: true });
    bCtx.drawImage(fgCanvas, 0, 0);
    return blurredBg;
  }

  return sharpCanvas;
}

/**
 * Smooth cosine hue-band weight in [0, 1] around `centerDeg` with `halfWidthDeg`.
 */
function hueWeight(hueDeg, centerDeg, halfWidthDeg) {
  let diff = Math.abs(hueDeg - centerDeg);
  if (diff > 180) diff = 360 - diff;
  if (diff >= halfWidthDeg) return 0;
  return 0.5 * (1 + Math.cos((Math.PI * diff) / halfWidthDeg));
}

/**
 * Computes hue in degrees [0, 360) and saturation [0, 1] from RGB [0..255].
 */
function rgbToHueSat(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  if (d < 0.0001) return { hue: 0, sat: 0 };

  const sat = max === 0 ? 0 : d / max;
  let hue = 0;
  if (max === rn) {
    hue = ((gn - bn) / d) % 6;
  } else if (max === gn) {
    hue = (bn - rn) / d + 2;
  } else {
    hue = (rn - gn) / d + 4;
  }
  hue *= 60;
  if (hue < 0) hue += 360;
  return { hue, sat };
}

/**
 * Applies pixel-accurate Clarity, Skin Tone Balance, Exposure, Contrast,
 * Vibrance, Warmth, Selective Color Pop Mixer, and Natural Skin Grain.
 */
export function renderStudioGrade(aiResult, targetCanvas, params, { maxEdge = Infinity } = {}) {
  const composite = buildCompositeCanvas(aiResult, params, maxEdge);
  const w = composite.width;
  const h = composite.height;

  const ctx = composite.getContext('2d', { willReadFrequently: true });
  const imgData = ctx.getImageData(0, 0, w, h);
  const data = imgData.data;
  const totalPixels = w * h;

  const clarityAmt = ((params.clarity || 0) / 100) * 0.85;
  let lum = null;
  let blurLum = null;

  if (clarityAmt > 0.01) {
    lum = new Float32Array(totalPixels);
    for (let i = 0; i < totalPixels; i++) {
      const p = i * 4;
      lum[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }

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

  const expMul = Math.pow(2, ((params.exposure || 0) / 50) * 0.65);
  const contrastFactor = 1 + ((params.contrast || 0) / 100) * 0.9;
  const vibranceAmt = ((params.vibrance || 0) / 100) * 0.85;
  const warmthShift = (params.warmth || 0) * 0.45;
  const skinShift = (params.skinTone || 0) * 0.55;
  const grainAmp = ((params.grain || 0) / 100) * 14.0;

  const popR = (params.popReds || 0) / 100;
  const popO = (params.popOranges || 0) / 100;
  const popY = (params.popYellows || 0) / 100;
  const popG = (params.popGreens || 0) / 100;
  const popB = (params.popBlues || 0) / 100;
  const hasSelectiveColor =
    Math.abs(popR) > 0.005 ||
    Math.abs(popO) > 0.005 ||
    Math.abs(popY) > 0.005 ||
    Math.abs(popG) > 0.005 ||
    Math.abs(popB) > 0.005;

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
        const boost = (lum[i] - blurLum[i]) * clarityAmt;
        r += boost;
        g += boost;
        b += boost;
      }

      // 2. Skin-Selective Tone Balance (YCbCr soft skin confidence across all skin tones)
      if (Math.abs(skinShift) > 0.2) {
        const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        const dCb = (cb - 104) / 22;
        const dCr = (cr - 152) / 20;
        const dist2 = dCb * dCb + dCr * dCr;
        if (dist2 < 2.8) {
          const skinWeight = Math.exp(-dist2 * 1.15);
          r += skinShift * skinWeight;
          g += skinShift * 0.35 * skinWeight;
          b -= skinShift * 0.55 * skinWeight;
        }
      }

      // 3. Exposure & Global Warmth
      r = r * expMul + warmthShift;
      g = g * expMul;
      b = b * expMul - warmthShift;

      // 4. Smooth Midtone Contrast
      r = (r - 127.5) * contrastFactor + 127.5;
      g = (g - 127.5) * contrastFactor + 127.5;
      b = (b - 127.5) * contrastFactor + 127.5;

      // 5. Smart Vibrance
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

      // 6. Selective Color Pop Mixer (Reds, Oranges, Yellows, Greens, Blues)
      if (hasSelectiveColor) {
        const { hue, sat } = rgbToHueSat(
          r < 0 ? 0 : r > 255 ? 255 : r,
          g < 0 ? 0 : g > 255 ? 255 : g,
          b < 0 ? 0 : b > 255 ? 255 : b
        );
        if (sat > 0.06) {
          const satGate = Math.min(1, sat * 3.0);
          let popBoost = 0;
          if (popR !== 0) popBoost += popR * hueWeight(hue, 0, 26);
          if (popO !== 0) popBoost += popO * hueWeight(hue, 28, 22);
          if (popY !== 0) popBoost += popY * hueWeight(hue, 56, 24);
          if (popG !== 0) popBoost += popG * hueWeight(hue, 120, 48);
          if (popB !== 0) popBoost += popB * hueWeight(hue, 215, 48);

          if (Math.abs(popBoost) > 0.004) {
            const avg = (r + g + b) / 3;
            const satDelta = popBoost * 1.15 * satGate;
            r += (r - avg) * satDelta;
            g += (g - avg) * satDelta;
            b += (b - avg) * satDelta;
            // Subtle luminance lift when popping colors for rich HDR clarity
            const lumaLift = popBoost * 9.0 * satGate;
            r += lumaLift;
            g += lumaLift;
            b += lumaLift;
          }
        }
      }

      // 7. Organic Natural Skin Grain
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
 * Exports full-resolution result using native Share Sheet on mobile or download on desktop.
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