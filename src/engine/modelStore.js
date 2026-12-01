/**
 * IndexedDB AI Model Store
 * Streams open-source ONNX weights from Hugging Face with progress tracking
 * and caches them permanently on-device for zero-cost offline inference.
 */

const DB_NAME = 'lumina-models-db';
const DB_VERSION = 1;
const STORE_NAME = 'models';

export const MODEL_CATALOG = {
  esrgan: {
    id: 'esrgan',
    name: 'Real-ESRGAN x4v3',
    subtitle: '4× Super-Resolution & Denoising (~4.9 MB)',
    url: 'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx',
    approxBytes: 4.9 * 1024 * 1024
  },
  gfpgan: {
    id: 'gfpgan',
    name: 'GFPGAN v1.4',
    subtitle: '512×512 Portrait & Facial Restoration (~332 MB)',
    url: 'https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx',
    approxBytes: 332 * 1024 * 1024
  }
};

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function readFromDB(id) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const req = store.get(id);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

async function writeToDB(record) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    const req = store.put(record);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

export async function clearAllModels() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    const req = store.clear();
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

export async function getModelStatus() {
  const entries = Object.values(MODEL_CATALOG);
  const results = [];

  for (const model of entries) {
    try {
      const rec = await readFromDB(model.id);
      results.push({
        ...model,
        cached: Boolean(rec && rec.buffer && rec.bytes > 0),
        bytes: rec?.bytes || 0,
        updatedAt: rec?.updatedAt || null
      });
    } catch {
      results.push({
        ...model,
        cached: false,
        bytes: 0,
        updatedAt: null
      });
    }
  }

  return results;
}

export function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return '0 MB';
  const mb = bytes / (1024 * 1024);
  if (mb >= 100) return `${mb.toFixed(0)} MB`;
  return `${mb.toFixed(1)} MB`;
}

async function fetchWithProgress(url, approxBytes, onProgress, signal) {
  const response = await fetch(url, { mode: 'cors', signal });
  if (!response.ok) {
    throw new Error(`Failed to download AI model (HTTP ${response.status})`);
  }

  const headerLen = Number(response.headers.get('content-length') || 0);
  const total = headerLen > 0 ? headerLen : approxBytes;

  if (!response.body) {
    const buf = new Uint8Array(await response.arrayBuffer());
    onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, pct: 100 });
    return buf;
  }

  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 0;
    onProgress?.({ loaded, total, pct });
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  onProgress?.({ loaded, total: loaded, pct: 100 });
  return merged;
}

/**
 * Retrieves an ONNX model Uint8Array from IndexedDB, or downloads and caches it.
 */
export async function getModelBuffer(modelId, onProgress, signal) {
  const model = MODEL_CATALOG[modelId];
  if (!model) throw new Error(`Unknown model id: ${modelId}`);

  const cached = await readFromDB(model.id);
  if (cached?.buffer && cached.buffer.byteLength > 0) {
    onProgress?.({ loaded: cached.bytes, total: cached.bytes, pct: 100, fromCache: true });
    return cached.buffer instanceof Uint8Array
      ? cached.buffer
      : new Uint8Array(cached.buffer);
  }

  const buffer = await fetchWithProgress(model.url, model.approxBytes, onProgress, signal);

  try {
    await writeToDB({
      id: model.id,
      bytes: buffer.byteLength,
      updatedAt: Date.now(),
      buffer
    });
  } catch (err) {
    // Still return the downloaded buffer even if storage quota prevents caching
    console.warn(`[modelStore] Could not persist ${model.id} to IndexedDB:`, err);
  }

  return buffer;
}

export async function preloadAllModels(onModelProgress, signal) {
  const ids = Object.keys(MODEL_CATALOG);
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    await getModelBuffer(
      id,
      (prog) => onModelProgress?.({ modelId: id, index: i, count: ids.length, ...prog }),
      signal
    );
  }
}