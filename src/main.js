/**
 * Lumina Studio — Application Controller
 */

import {
  createIcons,
  Sparkles,
  Image as ImageIcon,
  ImagePlus,
  Cpu,
  Sun,
  Moon,
  Download,
  WandSparkles,
  Upload,
  FlaskConical,
  ShieldCheck,
  ScanFace,
  Maximize2,
  ChevronsLeftRight,
  Eye,
  ZoomOut,
  ZoomIn,
  Columns2,
  SlidersHorizontal,
  SunMedium,
  Palette,
  ChevronDown,
  Share,
  X,
  Trash2,
  CloudDownload
} from 'lucide';

import {
  clearAllModels,
  formatBytes,
  getModelStatus,
  preloadAllModels
} from './engine/modelStore.js';
import {
  detectComputeCapabilities,
  formatPipelineError,
  runAiRestoration
} from './engine/aiPipeline.js';
import {
  DEFAULT_ADJUSTMENTS,
  PRESET_CONFIGS,
  exportStudioImage,
  renderStudioGrade
} from './engine/postProcess.js';
import { createComparator } from './ui/comparator.js';

createIcons({
  icons: {
    Sparkles,
    Image: ImageIcon,
    ImagePlus,
    Cpu,
    Sun,
    Moon,
    Download,
    WandSparkles,
    Upload,
    FlaskConical,
    ShieldCheck,
    ScanFace,
    Maximize2,
    ChevronsLeftRight,
    Eye,
    ZoomOut,
    ZoomIn,
    Columns2,
    SlidersHorizontal,
    SunMedium,
    Palette,
    ChevronDown,
    Share,
    X,
    Trash2,
    CloudDownload
  }
});

if ('serviceWorker' in navigator && import.meta.env.PROD) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch((err) => {
      console.warn('[PWA] Service Worker registration skipped:', err);
    });
  });
}

// ==========================================================================
// DOM References
// ==========================================================================
const $ = (id) => document.getElementById(id);

const els = {
  hwBadge: $('hwBadge'),
  hwBadgeText: $('hwBadgeText'),
  imageInfoPill: $('imageInfoPill'),
  imageInfoText: $('imageInfoText'),
  btnNewPhoto: $('btnNewPhoto'),
  btnModelCache: $('btnModelCache'),
  cacheStatusDot: $('cacheStatusDot'),
  btnTheme: $('btnTheme'),
  btnExportHeader: $('btnExportHeader'),

  dropZone: $('dropZone'),
  fileInput: $('fileInput'),
  emptyState: $('emptyState'),
  btnUploadPrimary: $('btnUploadPrimary'),
  btnDemoPhoto: $('btnDemoPhoto'),

  comparatorContainer: $('comparatorContainer'),
  compareStage: $('compareStage'),
  canvasTransformLayer: $('canvasTransformLayer'),
  canvasOriginal: $('canvasOriginal'),
  canvasEnhanced: $('canvasEnhanced'),
  splitLine: $('splitLine'),
  badgeAfterText: $('badgeAfterText'),
  btnHoldOriginal: $('btnHoldOriginal'),
  btnZoomOut: $('btnZoomOut'),
  btnZoomIn: $('btnZoomIn'),
  btnZoomReset: $('btnZoomReset'),
  btnToggleSplit: $('btnToggleSplit'),

  processingOverlay: $('processingOverlay'),
  processTitle: $('processTitle'),
  processDetail: $('processDetail'),
  processBar: $('processBar'),
  processPct: $('processPct'),
  btnCancelProcess: $('btnCancelProcess'),

  presetGroup: $('presetGroup'),
  scaleGroup: $('scaleGroup'),
  activeScaleBadge: $('activeScaleBadge'),
  btnEnhance: $('btnEnhance'),
  btnEnhanceText: $('btnEnhanceText'),
  btnResetAdjustments: $('btnResetAdjustments'),

  btnMoreColors: $('btnMoreColors'),
  moreColorsDrawer: $('moreColorsDrawer'),

  exportFormat: $('exportFormat'),
  btnExportInspector: $('btnExportInspector'),

  modelsModal: $('modelsModal'),
  btnCloseModels: $('btnCloseModels'),
  modelList: $('modelList'),
  btnClearModels: $('btnClearModels'),
  btnDownloadModels: $('btnDownloadModels'),
  toastContainer: $('toastContainer')
};

const fmtSigned = (v) => (v > 0 ? `+${v}` : `${v}`);
const fmtPct = (v) => `${v}%`;

const sliderMap = {
  faceBlend: { input: $('sliderFaceBlend'), label: $('valFaceBlend'), fmt: fmtPct },
  portraitBlur: { input: $('sliderPortraitBlur'), label: $('valPortraitBlur'), fmt: fmtPct },
  skinTone: { input: $('sliderSkinTone'), label: $('valSkinTone'), fmt: fmtSigned },
  clarity: { input: $('sliderClarity'), label: $('valClarity'), fmt: fmtPct },
  grain: { input: $('sliderGrain'), label: $('valGrain'), fmt: fmtPct },
  exposure: { input: $('sliderExposure'), label: $('valExposure'), fmt: fmtSigned },
  contrast: { input: $('sliderContrast'), label: $('valContrast'), fmt: fmtSigned },
  vibrance: { input: $('sliderVibrance'), label: $('valVibrance'), fmt: fmtSigned },
  warmth: { input: $('sliderWarmth'), label: $('valWarmth'), fmt: fmtSigned },
  popReds: { input: $('sliderPopReds'), label: $('valPopReds'), fmt: fmtSigned },
  popOranges: { input: $('sliderPopOranges'), label: $('valPopOranges'), fmt: fmtSigned },
  popYellows: { input: $('sliderPopYellows'), label: $('valPopYellows'), fmt: fmtSigned },
  popGreens: { input: $('sliderPopGreens'), label: $('valPopGreens'), fmt: fmtSigned },
  popBlues: { input: $('sliderPopBlues'), label: $('valPopBlues'), fmt: fmtSigned }
};

// ==========================================================================
// Application State
// ==========================================================================
const appState = {
  sourceImage: null,
  aiResult: null,
  preset: 'auto',
  scale: 4,
  isProcessing: false,
  abortController: null,
  adjustments: { ...DEFAULT_ADJUSTMENTS }
};

const comparator = createComparator({
  stageEl: els.compareStage,
  transformLayerEl: els.canvasTransformLayer,
  canvasOriginal: els.canvasOriginal,
  canvasEnhanced: els.canvasEnhanced,
  splitLineEl: els.splitLine,
  badgeAfterEl: els.badgeAfterText,
  zoomReadoutEl: els.btnZoomReset,
  btnHoldOriginal: els.btnHoldOriginal,
  btnZoomIn: els.btnZoomIn,
  btnZoomOut: els.btnZoomOut,
  btnZoomReset: els.btnZoomReset,
  btnToggleSplit: els.btnToggleSplit
});

// ==========================================================================
// Helpers & Toasts
// ==========================================================================
function showToast(message, durationMs = 3000) {
  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.textContent = message;
  els.toastContainer.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transition = 'opacity 200ms ease';
    setTimeout(() => toast.remove(), 220);
  }, durationMs);
}

function updateProcessingUI({ title, detail, pct }) {
  if (title) els.processTitle.textContent = title;
  if (detail) els.processDetail.textContent = detail;
  if (typeof pct === 'number') {
    const safePct = Math.max(0, Math.min(100, pct));
    els.processBar.style.width = `${safePct}%`;
    els.processPct.textContent = `${safePct}%`;
  }
}

function syncSlidersFromState() {
  for (const [key, cfg] of Object.entries(sliderMap)) {
    const val = appState.adjustments[key] ?? 0;
    cfg.input.value = val;
    cfg.label.textContent = cfg.fmt(val);
  }
}

function updateImageInfoPill() {
  if (!appState.sourceImage) {
    els.imageInfoPill.classList.add('hidden');
    return;
  }
  const ow = appState.sourceImage.naturalWidth || appState.sourceImage.width;
  const oh = appState.sourceImage.naturalHeight || appState.sourceImage.height;

  if (appState.aiResult) {
    const rw = appState.aiResult.width;
    const rh = appState.aiResult.height;
    const faces = appState.aiResult.faceCount;
    const faceText = faces > 0 ? ` • ${faces} ${faces === 1 ? 'face' : 'faces'}` : '';
    els.imageInfoText.textContent = `${ow}×${oh} → ${rw}×${rh}${faceText}`;
  } else {
    els.imageInfoText.textContent = `${ow}×${oh} • Ready`;
  }
  els.imageInfoPill.classList.remove('hidden');
}

// ==========================================================================
// Theme Switcher (Dark / Light)
// ==========================================================================
els.btnTheme.addEventListener('click', () => {
  const current = document.documentElement.getAttribute('data-theme') || 'dark';
  const next = current === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('lumina-theme', next);
  const meta = document.getElementById('metaThemeColor');
  if (meta) meta.setAttribute('content', next === 'dark' ? '#09090b' : '#f4f6fa');
});

// ==========================================================================
// Collapsible More Color Pop Mixer
// ==========================================================================
els.btnMoreColors.addEventListener('click', () => {
  const isOpen = els.btnMoreColors.getAttribute('aria-expanded') === 'true';
  els.btnMoreColors.setAttribute('aria-expanded', String(!isOpen));
  els.moreColorsDrawer.classList.toggle('hidden', isOpen);
});

// ==========================================================================
// Hardware & Offline Model Cache Status
// ==========================================================================
async function initHardwareBadge() {
  const caps = await detectComputeCapabilities();
  els.hwBadgeText.textContent = caps.label;
  if (caps.webgpu) {
    els.hwBadge.classList.add('ready');
  }
}

async function refreshModelModal() {
  const statuses = await getModelStatus();
  const allCached = statuses.every((m) => m.cached);
  const anyCached = statuses.some((m) => m.cached);

  els.cacheStatusDot.classList.toggle('visible', true);
  els.cacheStatusDot.classList.toggle('cached', allCached);

  els.modelList.innerHTML = statuses
    .map(
      (m) => `
      <div class="model-item">
        <div>
          <div class="model-item-title">${m.name}</div>
          <div class="model-item-meta">${m.subtitle}</div>
        </div>
        <span class="model-status-pill ${m.cached ? 'cached' : ''}">
          ${m.cached ? `Cached (${formatBytes(m.bytes)})` : 'Not Cached'}
        </span>
      </div>
    `
    )
    .join('');

  els.btnDownloadModels.disabled = allCached;
  els.btnDownloadModels.style.opacity = allCached ? '0.5' : '1';
  els.btnClearModels.disabled = !anyCached;
}

els.btnModelCache.addEventListener('click', async () => {
  await refreshModelModal();
  els.modelsModal.classList.remove('hidden');
});

els.btnCloseModels.addEventListener('click', () => {
  els.modelsModal.classList.add('hidden');
});

els.modelsModal.addEventListener('click', (e) => {
  if (e.target === els.modelsModal) els.modelsModal.classList.add('hidden');
});

els.btnDownloadModels.addEventListener('click', async () => {
  els.modelsModal.classList.add('hidden');
  els.processingOverlay.classList.remove('hidden');
  appState.abortController = new AbortController();

  try {
    await preloadAllModels(
      ({ modelId, index, count, pct, fromCache }) => {
        if (fromCache) return;
        const name = modelId === 'esrgan' ? 'Real-ESRGAN 4×' : 'GFPGAN v1.4';
        updateProcessingUI({
          title: `Downloading ${name} (${index + 1}/${count})…`,
          detail: 'Caching in 16 MB chunks for iPhone offline use',
          pct
        });
      },
      appState.abortController.signal
    );
    showToast('All AI models cached for offline use!');
  } catch (err) {
    if (err?.name !== 'AbortError') {
      showToast(`Download error: ${formatPipelineError(err)}`, 4200);
    }
  } finally {
    appState.abortController = null;
    els.processingOverlay.classList.add('hidden');
    await refreshModelModal();
  }
});

els.btnClearModels.addEventListener('click', async () => {
  await clearAllModels();
  await refreshModelModal();
  showToast('Cached AI models cleared.');
});

// ==========================================================================
// Image Loading & Sample Portrait
// ==========================================================================
function setLoadedImage(img) {
  appState.sourceImage = img;
  appState.aiResult = null;

  els.emptyState.classList.add('hidden');
  els.comparatorContainer.classList.remove('hidden');
  els.btnNewPhoto.hidden = false;
  els.btnEnhance.disabled = false;
  els.btnEnhanceText.textContent = 'Enhance Photo';
  els.btnExportHeader.classList.add('hidden');
  els.btnExportInspector.disabled = true;

  comparator.loadOriginalImage(img);
  updateImageInfoPill();
}

function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    showToast('Please select a valid image file.');
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    setLoadedImage(img);
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    showToast('Could not decode this image format.');
  };
  img.src = url;
}

els.btnUploadPrimary.addEventListener('click', () => els.fileInput.click());
els.btnNewPhoto.addEventListener('click', () => els.fileInput.click());
els.fileInput.addEventListener('change', (e) => {
  if (e.target.files?.[0]) {
    loadFile(e.target.files[0]);
    e.target.value = '';
  }
});

['dragenter', 'dragover'].forEach((evt) => {
  els.dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropZone.classList.add('drag-over');
  });
});

['dragleave', 'drop'].forEach((evt) => {
  els.dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropZone.classList.remove('drag-over');
  });
});

els.dropZone.addEventListener('drop', (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) loadFile(file);
});

els.btnDemoPhoto.addEventListener('click', () => {
  showToast('Loading sample portrait…', 1800);
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => setLoadedImage(img);
  img.onerror = () => {
    const c = document.createElement('canvas');
    c.width = 480;
    c.height = 480;
    const ctx = c.getContext('2d');
    const g = ctx.createLinearGradient(0, 0, 480, 480);
    g.addColorStop(0, '#312e81');
    g.addColorStop(1, '#0f172a');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 480, 480);
    ctx.fillStyle = '#e2c4a8';
    ctx.beginPath();
    ctx.arc(240, 220, 95, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#1e293b';
    ctx.beginPath();
    ctx.arc(205, 205, 10, 0, Math.PI * 2);
    ctx.arc(275, 205, 10, 0, Math.PI * 2);
    ctx.fill();
    const fallback = new Image();
    fallback.onload = () => setLoadedImage(fallback);
    fallback.src = c.toDataURL('image/png');
  };
  img.src = 'https://raw.githubusercontent.com/TencentARC/GFPGAN/master/inputs/whole_imgs/10045.png';
});

// ==========================================================================
// Presets, Scale & Live Non-Destructive Finishing
// ==========================================================================
let liveRenderRaf = null;
let fullRenderTimer = null;

function renderLivePreview(isDragging = false) {
  if (!appState.aiResult) return;

  if (liveRenderRaf) cancelAnimationFrame(liveRenderRaf);
  liveRenderRaf = requestAnimationFrame(() => {
    const maxEdge = isDragging ? 1100 : Infinity;
    renderStudioGrade(appState.aiResult, els.canvasEnhanced, appState.adjustments, { maxEdge });
  });

  if (isDragging) {
    clearTimeout(fullRenderTimer);
    fullRenderTimer = setTimeout(() => {
      renderStudioGrade(appState.aiResult, els.canvasEnhanced, appState.adjustments, { maxEdge: Infinity });
    }, 180);
  }
}

els.presetGroup.addEventListener('click', (e) => {
  const card = e.target.closest('.preset-card');
  if (!card) return;
  const presetKey = card.dataset.preset;
  if (!PRESET_CONFIGS[presetKey]) return;

  appState.preset = presetKey;
  els.presetGroup.querySelectorAll('.preset-card').forEach((c) => c.classList.remove('active'));
  card.classList.add('active');

  appState.adjustments = { ...PRESET_CONFIGS[presetKey].adjustments };
  syncSlidersFromState();
  renderLivePreview(false);
});

els.scaleGroup.addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  appState.scale = Number(btn.dataset.scale) || 4;
  els.scaleGroup.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
  btn.classList.add('active');
  els.activeScaleBadge.textContent = appState.scale === 4 ? '4× Ultra' : '2× Fast';
});

for (const [key, cfg] of Object.entries(sliderMap)) {
  cfg.input.addEventListener('input', () => {
    const val = Number(cfg.input.value);
    appState.adjustments[key] = val;
    cfg.label.textContent = cfg.fmt(val);
    renderLivePreview(true);
  });

  cfg.input.addEventListener('change', () => {
    renderLivePreview(false);
  });
}

els.btnResetAdjustments.addEventListener('click', () => {
  const presetAdj = PRESET_CONFIGS[appState.preset]?.adjustments || DEFAULT_ADJUSTMENTS;
  appState.adjustments = { ...presetAdj };
  syncSlidersFromState();
  renderLivePreview(false);
});

// ==========================================================================
// AI Enhancement Execution
// ==========================================================================
els.btnEnhance.addEventListener('click', async () => {
  if (!appState.sourceImage || appState.isProcessing) return;

  appState.isProcessing = true;
  appState.abortController = new AbortController();
  els.btnEnhance.disabled = true;
  els.processingOverlay.classList.remove('hidden');
  updateProcessingUI({
    title: 'Preparing AI Engine…',
    detail: 'Starting local GPU pipeline',
    pct: 2
  });

  const enableFaceAI = PRESET_CONFIGS[appState.preset]?.enableFaceAI ?? true;

  try {
    const result = await runAiRestoration({
      sourceImage: appState.sourceImage,
      scale: appState.scale,
      enableFaceAI,
      onProgress: updateProcessingUI,
      signal: appState.abortController.signal
    });

    appState.aiResult = result;

    renderStudioGrade(result, els.canvasEnhanced, appState.adjustments, { maxEdge: Infinity });
    comparator.setHasEnhanced(true, true);

    els.btnEnhanceText.textContent = 'Re-Enhance Photo';
    els.btnExportHeader.classList.remove('hidden');
    els.btnExportInspector.disabled = false;
    updateImageInfoPill();
    await refreshModelModal();

    const faceNote =
      result.faceCount > 0
        ? `Restored ${result.faceCount} ${result.faceCount === 1 ? 'face' : 'faces'} at ${result.width}×${result.height}`
        : `Enhanced to ${result.width}×${result.height}`;
    showToast(faceNote);
  } catch (err) {
    if (err?.name === 'AbortError') {
      showToast('Enhancement cancelled.');
    } else {
      console.error('[Lumina AI Error]', err);
      showToast(`AI error: ${formatPipelineError(err)}`, 4800);
    }
  } finally {
    appState.isProcessing = false;
    appState.abortController = null;
    els.processingOverlay.classList.add('hidden');
    els.btnEnhance.disabled = !appState.sourceImage;
  }
});

els.btnCancelProcess.addEventListener('click', () => {
  appState.abortController?.abort();
});

// ==========================================================================
// Export / iOS Share Sheet
// ==========================================================================
async function handleExport() {
  if (!appState.aiResult) return;
  const format = els.exportFormat.value || 'image/jpeg';

  els.btnExportInspector.disabled = true;
  els.btnExportHeader.disabled = true;
  try {
    const outcome = await exportStudioImage(appState.aiResult, appState.adjustments, format);
    if (outcome === 'downloaded') showToast('Saved full-resolution photo!');
    if (outcome === 'shared') showToast('Photo shared / saved!');
  } catch (err) {
    showToast(`Export failed: ${formatPipelineError(err)}`);
  } finally {
    els.btnExportInspector.disabled = false;
    els.btnExportHeader.disabled = false;
  }
}

els.btnExportHeader.addEventListener('click', handleExport);
els.btnExportInspector.addEventListener('click', handleExport);

// Boot
syncSlidersFromState();
initHardwareBadge();
refreshModelModal();