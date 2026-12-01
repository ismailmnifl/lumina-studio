/**
 * Face Detection & 512x512 FFHQ Affine Alignment
 * Uses MediaPipe BlazeFace keypoints to precisely align faces for GFPGAN v1.4,
 * then blends restored faces back seamlessly with a feathered elliptical mask.
 */

import { FaceDetector, FilesetResolver } from '@mediapipe/tasks-vision';

const BLAZEFACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite';

// Standard 512x512 FFHQ facial landmark template used by GFPGAN v1.4
const FFHQ_512_TEMPLATE = [
  [192.98138, 239.94708], // Viewer's left eye
  [318.90277, 240.19360], // Viewer's right eye
  [256.63416, 314.01935], // Nose tip
  [256.20000, 371.28000]  // Mouth center
];

let detectorInstance = null;
let detectorLoadingPromise = null;

async function getFaceDetector() {
  if (detectorInstance) return detectorInstance;
  if (detectorLoadingPromise) return detectorLoadingPromise;

  detectorLoadingPromise = (async () => {
    let vision;
    try {
      vision = await FilesetResolver.forVisionTasks('/mediapipe-wasm');
    } catch {
      vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm'
      );
    }

    try {
      detectorInstance = await FaceDetector.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: BLAZEFACE_MODEL_URL,
          delegate: 'GPU'
        },
        runningMode: 'IMAGE',
        minDetectionConfidence: 0.45,
        minSuppressionThreshold: 0.3
      });
    } catch {
      detectorInstance = await FaceDetector.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: BLAZEFACE_MODEL_URL,
          delegate: 'CPU'
        },
        runningMode: 'IMAGE',
        minDetectionConfidence: 0.45,
        minSuppressionThreshold: 0.3
      });
    }

    return detectorInstance;
  })();

  return detectorLoadingPromise;
}

/**
 * Detects faces on an HTMLCanvasElement / HTMLImageElement.
 * Returns normalized + pixel coordinates with oriented eye landmarks.
 */
export async function detectFaces(imageSource) {
  const detector = await getFaceDetector();
  const width = imageSource.width || imageSource.naturalWidth;
  const height = imageSource.height || imageSource.naturalHeight;

  const result = detector.detect(imageSource);
  const detections = result?.detections || [];

  return detections
    .map((det) => {
      const box = det.boundingBox;
      const kps = (det.keypoints || []).map((kp) => ({
        x: kp.x * width,
        y: kp.y * height
      }));

      // Keypoints 0 & 1 are the two eyes; orient consistently relative to upright face vector
      let eyeLeft = kps[0];
      let eyeRight = kps[1];
      const nose = kps[2];
      const mouth = kps[3];

      if (eyeLeft && eyeRight && mouth) {
        // Cross product of (eyeRight - eyeLeft) x (mouth - eyeMid) should be > 0 in canvas coords
        const midX = (eyeLeft.x + eyeRight.x) * 0.5;
        const midY = (eyeLeft.y + eyeRight.y) * 0.5;
        const dx = eyeRight.x - eyeLeft.x;
        const dy = eyeRight.y - eyeLeft.y;
        const mx = mouth.x - midX;
        const my = mouth.y - midY;
        const cross = dx * my - dy * mx;
        if (cross < 0) {
          [eyeLeft, eyeRight] = [eyeRight, eyeLeft];
        }
      } else if (eyeLeft && eyeRight && eyeLeft.x > eyeRight.x) {
        [eyeLeft, eyeRight] = [eyeRight, eyeLeft];
      }

      return {
        score: det.categories?.[0]?.score || 0.5,
        box: {
          x: box.originX,
          y: box.originY,
          width: box.width,
          height: box.height
        },
        landmarks: eyeLeft && eyeRight && nose && mouth
          ? [
              [eyeLeft.x, eyeLeft.y],
              [eyeRight.x, eyeRight.y],
              [nose.x, nose.y],
              [mouth.x, mouth.y]
            ]
          : null
      };
    })
    .filter((d) => d.box.width >= 20 && d.box.height >= 20)
    .sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height);
}

/**
 * Computes least-squares 2D Similarity Transform (no shear):
 * [X]   [ a  -b  tx ] [x]
 * [Y] = [ b   a  ty ] [y]
 */
function computeSimilarityTransform(srcPts, dstPts) {
  const n = srcPts.length;
  let meanSrcX = 0;
  let meanSrcY = 0;
  let meanDstX = 0;
  let meanDstY = 0;

  for (let i = 0; i < n; i++) {
    meanSrcX += srcPts[i][0];
    meanSrcY += srcPts[i][1];
    meanDstX += dstPts[i][0];
    meanDstY += dstPts[i][1];
  }
  meanSrcX /= n;
  meanSrcY /= n;
  meanDstX /= n;
  meanDstY /= n;

  let varSrc = 0;
  let covA = 0;
  let covB = 0;

  for (let i = 0; i < n; i++) {
    const sx = srcPts[i][0] - meanSrcX;
    const sy = srcPts[i][1] - meanSrcY;
    const dx = dstPts[i][0] - meanDstX;
    const dy = dstPts[i][1] - meanDstY;

    varSrc += sx * sx + sy * sy;
    covA += sx * dx + sy * dy;
    covB += sx * dy - sy * dx;
  }

  const denom = varSrc || 1e-6;
  const a = covA / denom;
  const b = covB / denom;
  const tx = meanDstX - (a * meanSrcX - b * meanSrcY);
  const ty = meanDstY - (b * meanSrcX + a * meanSrcY);

  return { a, b, tx, ty };
}

/**
 * Fallback transform if only bounding box is available
 */
function computeBoxTransform(box) {
  const pad = 0.35;
  const cx = box.x + box.width * 0.5;
  const cy = box.y + box.height * 0.45;
  const size = Math.max(box.width, box.height) * (1 + pad * 2);
  const scale = 512 / size;
  return {
    a: scale,
    b: 0,
    tx: 256 - cx * scale,
    ty: 256 - cy * scale
  };
}

/**
 * Extracts a 512x512 FFHQ-aligned face canvas from sourceCanvas.
 * Returns { faceCanvas, transform } where transform maps source -> 512.
 */
export function extractAlignedFace512(sourceCanvas, detection) {
  const transform = detection.landmarks
    ? computeSimilarityTransform(detection.landmarks, FFHQ_512_TEMPLATE)
    : computeBoxTransform(detection.box);

  const faceCanvas = document.createElement('canvas');
  faceCanvas.width = 512;
  faceCanvas.height = 512;
  const ctx = faceCanvas.getContext('2d');

  // Mirror edge pixels cleanly by drawing a blurred/clamped base first if face nears image border
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.setTransform(transform.a, transform.b, -transform.b, transform.a, transform.tx, transform.ty);
  ctx.drawImage(sourceCanvas, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  return { faceCanvas, transform };
}

/**
 * Creates a cached soft-feathered elliptical mask in 512x512 space
 * so restored faces blend invisibly without hard box borders.
 */
let cachedFeatherMask = null;
function getFeatherMask512() {
  if (cachedFeatherMask) return cachedFeatherMask;

  const mask = document.createElement('canvas');
  mask.width = 512;
  mask.height = 512;
  const ctx = mask.getContext('2d');
  const img = ctx.createImageData(512, 512);
  const data = img.data;

  // Elliptical mask centered slightly lower on face oval (y=266, rx=196, ry=220)
  const cx = 256;
  const cy = 264;
  const rx = 198;
  const ry = 224;

  for (let y = 0; y < 512; y++) {
    for (let x = 0; x < 512; x++) {
      const nx = (x - cx) / rx;
      const ny = (y - cy) / ry;
      const r = Math.sqrt(nx * nx + ny * ny);

      let alpha = 0;
      if (r <= 0.62) {
        alpha = 1;
      } else if (r < 0.96) {
        const t = (r - 0.62) / (0.96 - 0.62);
        alpha = 0.5 * (1 + Math.cos(Math.PI * t));
      }

      const idx = (y * 512 + x) * 4;
      data[idx] = 255;
      data[idx + 1] = 255;
      data[idx + 2] = 255;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  cachedFeatherMask = mask;
  return mask;
}

/**
 * Inverse-warps the restored 512x512 face back onto targetCanvas with radial feathering.
 */
export function blendRestoredFaceBack(targetCanvas, restored512Canvas, transform, blendStrength = 1.0) {
  if (blendStrength <= 0) return;

  // Apply radial feather mask onto a temporary 512x512 composite canvas
  const feathered = document.createElement('canvas');
  feathered.width = 512;
  feathered.height = 512;
  const fCtx = feathered.getContext('2d');
  fCtx.drawImage(restored512Canvas, 0, 0);
  fCtx.globalCompositeOperation = 'destination-in';
  fCtx.drawImage(getFeatherMask512(), 0, 0);
  fCtx.globalCompositeOperation = 'source-over';

  // Invert similarity matrix M -> M^-1
  const { a, b, tx, ty } = transform;
  const denom = a * a + b * b || 1e-6;
  const invA = a / denom;
  const invB = -b / denom;
  const invTx = -(invA * tx - invB * ty);
  const invTy = -(invB * tx + invA * ty);

  const tCtx = targetCanvas.getContext('2d');
  tCtx.save();
  tCtx.imageSmoothingEnabled = true;
  tCtx.imageSmoothingQuality = 'high';
  tCtx.globalAlpha = Math.max(0, Math.min(1, blendStrength));
  tCtx.setTransform(invA, invB, -invB, invA, invTx, invTy);
  tCtx.drawImage(feathered, 0, 0);
  tCtx.restore();
}