/**
 * Chunked IndexedDB AI Model Store
 * Streams open-source ONNX weights from Hugging Face with progress tracking
 * and stores them in 16 MB chunks so iOS Safari/WebKit caches large models reliably.
 */

const DB_NAME = 'lumina-models-db';
const DB_VERSION = 2;
const META_STORE = 'models';
const CHUNK_STORE = 'chunks';
const CHUNK_SIZE = 16 * 1024 * 1024; // 16 MB per IndexedDB record (iOS WebKit safe)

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
    name: 'GFPGAN v1.4 (Web Optimized)',
    subtitle: '512×512 Portrait & Facial Restoration (~170 MB)',
    url: 'https://huggingface.co/hussain5049/omebly-tools-models/resolve/main/gfpgan-v1.4-w16-v1.onnx',
    approxBytes: 170 * 1024 * 1024
  }
};

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(META_STORE)) {
        db.createObjectStore(META_STORE, { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains(CHUNK_STORE)) {
        db.createObjectStore(CHUNK_STORE, { keyPath: 'key' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function getMeta(id) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(META_STORE, 'readonly');
    const req = tx.objectStore(META_STORE).get(id);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

async function readChunkedModel(id, expectedUrl) {
  const meta = await getMeta(id);
  if (!meta || !meta.chunkCount || meta.url !== expectedUrl) {
    return null;
  }

  const db = await openDB();
  const chunks = [];
  let totalRead = 0;

  for (let i = 0; i < meta.chunkCount; i++) {
    const chunkRec = await new Promise((resolve, reject) => {
      const tx = db.transaction(CHUNK_STORE, 'readonly');
      const req = tx.objectStore(CHUNK_STORE).get(`${id}:${i}`);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });

    if (!chunkRec?.data) return null;
    const arr = chunkRec.data instanceof Uint8Array
      ? chunkRec.data
      : new Uint8Array(chunkRec.data);
    chunks.push(arr);
    totalRead += arr.byteLength;
  }

  if (totalRead !== meta.bytes) return null;

  const merged = new Uint8Array(totalRead);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return merged;
}

async function writeChunkedModel(id, url, buffer) {
  try {
    await navigator.storage?.persist?.();
  } catch {}

  const db = await openDB();
  const totalBytes = buffer.byteLength;
  const chunkCount = Math.ceil(totalBytes / CHUNK_SIZE);

  // Store each chunk in its own short transaction so iOS WebKit never hits per-tx memory caps
  for (let i = 0; i < chunkCount; i++) {
    const start = i * CHUNK_SIZE;
    const end = Math.min(totalBytes, start + CHUNK_SIZE);
    const slice = buffer.slice(start, end);

    await new Promise((resolve, reject) => {
      const tx = db.transaction(CHUNK_STORE, 'readwrite');
      tx.objectStore(CHUNK_STORE).put({
        key: `${id}:${i}`,
        data: slice
      });
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error || new Error('Chunk write aborted'));
    });
  }

  await new Promise((resolve, reject) => {
    const tx = db.transaction(META_STORE, 'readwrite');
    tx.objectStore(META_STORE).put({
      id,
      url,
      bytes: totalBytes,
      chunkCount,
      updatedAt: Date.now()
    });
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error || new Error('Meta write aborted'));
  });
}

export async function clearAllModels() {
  const db = await openDB();
  await new Promise((resolve, reject) => {
    const tx = db.transaction([META_STORE, CHUNK_STORE], 'readwrite');
    tx.objectStore(META_STORE).clear();
    tx.objectStore(CHUNK_STORE).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function getModelStatus() {
  const entries = Object.values(MODEL_CATALOG);
  const results = [];

  for (const model of entries) {
    try {
      const meta = await getMeta(model.id);
      const valid = Boolean(meta && meta.bytes > 0 && meta.chunkCount > 0 && meta.url === model.url);
      results.push({
        ...model,
        cached: valid,
        bytes: valid ? meta.bytes : 0,
        updatedAt: valid ? meta.updatedAt : null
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
 * Retrieves an ONNX model Uint8Array from chunked IndexedDB, or downloads & caches it.
 */
export async function getModelBuffer(modelId, onProgress, signal) {
  const model = MODEL_CATALOG[modelId];
  if (!model) throw new Error(`Unknown model id: ${modelId}`);

  try {
    const cachedBuffer = await readChunkedModel(model.id, model.url);
    if (cachedBuffer && cachedBuffer.byteLength > 0) {
      onProgress?.({
        loaded: cachedBuffer.byteLength,
        total: cachedBuffer.byteLength,
        pct: 100,
        fromCache: true
      });
      return cachedBuffer;
    }
  } catch (err) {
    console.warn(`[modelStore] Cache read skipped for ${model.id}:`, err);
  }

  const buffer = await fetchWithProgress(model.url, model.approxBytes, onProgress, signal);

  try {
    await writeChunkedModel(model.id, model.url, buffer);
  } catch (err) {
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