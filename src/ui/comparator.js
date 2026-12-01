/**
 * Interactive 60fps Before/After Split Comparator + Zoom & Pan Controller
 * Supports mouse drag, touch drag, pinch-to-zoom, wheel zoom, hold-to-peek, and keyboard arrows.
 */

export function createComparator(els) {
  const {
    stageEl,
    transformLayerEl,
    canvasOriginal,
    canvasEnhanced,
    splitLineEl,
    badgeAfterEl,
    zoomReadoutEl,
    btnHoldOriginal,
    btnZoomIn,
    btnZoomOut,
    btnZoomReset,
    btnToggleSplit
  } = els;

  const state = {
    splitPct: 50,
    splitEnabled: true,
    hasEnhanced: false,
    holdingOriginal: false,
    zoom: 1,
    panX: 0,
    panY: 0,
    pointers: new Map(),
    dragMode: null, // 'split' | 'pan' | 'pinch'
    lastPanX: 0,
    lastPanY: 0,
    lastPinchDist: 0
  };

  function applyTransform() {
    transformLayerEl.style.transform = `translate3d(${state.panX}px, ${state.panY}px, 0) scale(${state.zoom})`;
    if (zoomReadoutEl) {
      zoomReadoutEl.textContent = `${Math.round(state.zoom * 100)}%`;
    }
  }

  function clampPan() {
    if (state.zoom <= 1) {
      state.panX = 0;
      state.panY = 0;
      return;
    }
    const rect = stageEl.getBoundingClientRect();
    const maxX = ((state.zoom - 1) * rect.width) * 0.55;
    const maxY = ((state.zoom - 1) * rect.height) * 0.55;
    state.panX = Math.max(-maxX, Math.min(maxX, state.panX));
    state.panY = Math.max(-maxY, Math.min(maxY, state.panY));
  }

  function applySplitVisual() {
    if (!state.hasEnhanced) {
      canvasEnhanced.style.clipPath = 'inset(0 0 0 100%)';
      splitLineEl.classList.add('hidden');
      if (badgeAfterEl) badgeAfterEl.textContent = 'READY';
      return;
    }

    if (state.holdingOriginal) {
      canvasEnhanced.style.clipPath = 'inset(0 0 0 100%)';
      splitLineEl.classList.add('hidden');
      if (badgeAfterEl) badgeAfterEl.textContent = 'ORIGINAL';
      return;
    }

    if (!state.splitEnabled) {
      canvasEnhanced.style.clipPath = 'inset(0 0 0 0%)';
      splitLineEl.classList.add('hidden');
      if (badgeAfterEl) badgeAfterEl.textContent = 'ENHANCED';
      return;
    }

    splitLineEl.classList.remove('hidden');
    if (badgeAfterEl) badgeAfterEl.textContent = 'ENHANCED';
    const pct = Math.max(0, Math.min(100, state.splitPct));
    canvasEnhanced.style.clipPath = `inset(0 0 0 ${pct}%)`;
    splitLineEl.style.left = `${pct}%`;
    splitLineEl.setAttribute('aria-valuenow', String(Math.round(pct)));
  }

  function setSplit(pct) {
    state.splitPct = Math.max(0, Math.min(100, pct));
    applySplitVisual();
  }

  function updateSplitFromClientX(clientX) {
    const rect = stageEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(pct);
  }

  function setZoom(nextZoom) {
    state.zoom = Math.max(1, Math.min(5, nextZoom));
    clampPan();
    applyTransform();
  }

  function resetView() {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    applyTransform();
  }

  function loadOriginalImage(img) {
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;

    canvasOriginal.width = w;
    canvasOriginal.height = h;
    const oCtx = canvasOriginal.getContext('2d');
    oCtx.clearRect(0, 0, w, h);
    oCtx.drawImage(img, 0, 0, w, h);

    canvasEnhanced.width = w;
    canvasEnhanced.height = h;
    const eCtx = canvasEnhanced.getContext('2d');
    eCtx.clearRect(0, 0, w, h);
    eCtx.drawImage(img, 0, 0, w, h);

    state.hasEnhanced = false;
    state.holdingOriginal = false;
    state.splitPct = 50;
    resetView();
    applySplitVisual();
  }

  function setHasEnhanced(flag, animateReveal = false) {
    state.hasEnhanced = Boolean(flag);
    state.splitEnabled = true;
    btnToggleSplit?.classList.toggle('active', true);

    if (flag && animateReveal) {
      // Smooth sweep from 88% -> 50% on AI completion
      let start = null;
      const from = 88;
      const to = 50;
      const duration = 420;
      const tick = (ts) => {
        if (!start) start = ts;
        const p = Math.min(1, (ts - start) / duration);
        const eased = 1 - Math.pow(1 - p, 3);
        setSplit(from + (to - from) * eased);
        if (p < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    } else {
      applySplitVisual();
    }
  }

  // Pointer & Multi-Touch Gestures
  stageEl.addEventListener('pointerdown', (e) => {
    stageEl.setPointerCapture(e.pointerId);
    state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (state.pointers.size === 2) {
      state.dragMode = 'pinch';
      const pts = [...state.pointers.values()];
      state.lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      state.lastPanX = (pts[0].x + pts[1].x) * 0.5;
      state.lastPanY = (pts[0].y + pts[1].y) * 0.5;
      return;
    }

    const rect = stageEl.getBoundingClientRect();
    const splitScreenX = rect.left + (state.splitPct / 100) * rect.width;
    const nearSplit = Math.abs(e.clientX - splitScreenX) < 28;

    if (state.hasEnhanced && state.splitEnabled && (state.zoom <= 1.05 || nearSplit)) {
      state.dragMode = 'split';
      updateSplitFromClientX(e.clientX);
    } else if (state.zoom > 1) {
      state.dragMode = 'pan';
      state.lastPanX = e.clientX;
      state.lastPanY = e.clientY;
      stageEl.style.cursor = 'grabbing';
    }
  });

  stageEl.addEventListener('pointermove', (e) => {
    if (!state.pointers.has(e.pointerId)) return;
    state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (state.dragMode === 'pinch' && state.pointers.size === 2) {
      const pts = [...state.pointers.values()];
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const midX = (pts[0].x + pts[1].x) * 0.5;
      const midY = (pts[0].y + pts[1].y) * 0.5;

      if (state.lastPinchDist > 0) {
        const factor = dist / state.lastPinchDist;
        state.zoom = Math.max(1, Math.min(5, state.zoom * factor));
      }
      state.panX += midX - state.lastPanX;
      state.panY += midY - state.lastPanY;
      state.lastPinchDist = dist;
      state.lastPanX = midX;
      state.lastPanY = midY;

      clampPan();
      applyTransform();
      return;
    }

    if (state.dragMode === 'split') {
      updateSplitFromClientX(e.clientX);
    } else if (state.dragMode === 'pan') {
      state.panX += e.clientX - state.lastPanX;
      state.panY += e.clientY - state.lastPanY;
      state.lastPanX = e.clientX;
      state.lastPanY = e.clientY;
      clampPan();
      applyTransform();
    }
  });

  function releasePointer(e) {
    state.pointers.delete(e.pointerId);
    if (state.pointers.size < 2 && state.dragMode === 'pinch') {
      state.dragMode = null;
    }
    if (state.pointers.size === 0) {
      state.dragMode = null;
      stageEl.style.cursor = state.zoom > 1 ? 'grab' : 'ew-resize';
    }
  }

  stageEl.addEventListener('pointerup', releasePointer);
  stageEl.addEventListener('pointercancel', releasePointer);

  // Wheel Zoom
  stageEl.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 1.12 : 0.89;
      setZoom(state.zoom * delta);
    },
    { passive: false }
  );

  // Double-click quick zoom toggle
  stageEl.addEventListener('dblclick', () => {
    if (state.zoom > 1.1) {
      resetView();
    } else {
      setZoom(2.25);
    }
  });

  // Keyboard accessibility on split handle
  splitLineEl.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') setSplit(state.splitPct - 3);
    if (e.key === 'ArrowRight') setSplit(state.splitPct + 3);
  });

  // Hold-to-Peek Original button
  if (btnHoldOriginal) {
    const startHold = (e) => {
      e.preventDefault();
      if (!state.hasEnhanced) return;
      state.holdingOriginal = true;
      btnHoldOriginal.classList.add('active');
      applySplitVisual();
    };
    const endHold = () => {
      if (!state.holdingOriginal) return;
      state.holdingOriginal = false;
      btnHoldOriginal.classList.remove('active');
      applySplitVisual();
    };
    btnHoldOriginal.addEventListener('pointerdown', startHold);
    btnHoldOriginal.addEventListener('pointerup', endHold);
    btnHoldOriginal.addEventListener('pointerleave', endHold);
    btnHoldOriginal.addEventListener('pointercancel', endHold);
  }

  // Toolbar Zoom & Split buttons
  btnZoomIn?.addEventListener('click', () => setZoom(state.zoom + 0.4));
  btnZoomOut?.addEventListener('click', () => setZoom(state.zoom - 0.4));
  btnZoomReset?.addEventListener('click', resetView);
  btnToggleSplit?.addEventListener('click', () => {
    if (!state.hasEnhanced) return;
    state.splitEnabled = !state.splitEnabled;
    btnToggleSplit.classList.toggle('active', state.splitEnabled);
    applySplitVisual();
  });

  return {
    loadOriginalImage,
    setHasEnhanced,
    setSplit,
    resetView
  };
}