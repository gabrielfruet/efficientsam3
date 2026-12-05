// EfficientSAM3 click path in the browser: load the two ONNX graphs, preprocess, encode, decode.
// Runs in worker.js. The pure helpers at the bottom also load in Node for unit tests,
// which is why onnxruntime-web is imported lazily instead of at the top.

export const SIZE = 1008;   // model input; the positional encoding is baked in for it
export const LOW_RES = 288; // decoder mask logits are SIZE / 3.5
export const MAX_SIDE = 4096; // longest side we work at; see openBitmap

export const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
// Relative to this file, so the app page, the worker and the test harness all find the same files.
export const MODEL_BASE = new URL("./models/", import.meta.url).href;
const CACHE_NAME = "esam3-v1"; // bump when the model files change

const FILES = ["image_encoder.onnx", "click_decoder.onnx"];

/**
 * "webgpu" when the browser has an adapter, else "wasm". Both run the fp32 files: an fp16 encoder
 * would halve the download, but it missed the parity bar (mask IoU 0.95 on one test case).
 */
export async function pickBackend({ gpu = globalThis.navigator?.gpu, forced = null } = {}) {
  const adapter = forced === "wasm" || !gpu ? null : await gpu.requestAdapter().catch(() => null);
  return adapter ? "webgpu" : "wasm";
}

/**
 * Download both graphs (in parallel with onnxruntime itself) and build their sessions on `backend`.
 * If WebGPU can't build them (a missing op, device limits), build them on WASM from the same bytes.
 */
export async function loadModel(backend, ort = null) {
  const cache = await openCache();
  const [lib, ...bytes] = await Promise.all([ort ?? import(ORT_URL), ...FILES.map((f) => fetchCached(MODEL_BASE + f, cache))]);
  try {
    const sessions = await createSessions(lib, backend, bytes);
    if (backend === "webgpu") await warmUp(sessions);
    return sessions;
  } catch (e) {
    if (backend !== "webgpu") throw e;
    console.warn("WebGPU sessions failed, falling back to WASM:", e);
    return createSessions(lib, "wasm", bytes);
  }
}

// WebGPU compiles shaders and allocates buffers on the first run, so device limits can pass session
// creation and only fail here. Running once at load lets that fall back to WASM too.
async function warmUp(sessions) {
  try {
    const features = await encodeImage(sessions, new Float32Array(3 * SIZE * SIZE));
    await decodeClick(sessions, features, { points: [{ x: 0, y: 0, label: 1 }], box: null }, SIZE, SIZE, null);
  } catch (e) {
    await Promise.all([sessions.encoder.release(), sessions.decoder.release()]);
    throw e;
  }
}

// One at a time: the WebGPU EP refuses to create two sessions concurrently.
async function createSessions(ort, backend, [encoderBytes, decoderBytes]) {
  const options = { executionProviders: [backend] };
  const encoder = await ort.InferenceSession.create(encoderBytes, options);
  try {
    return { ort, backend, encoder, decoder: await ort.InferenceSession.create(decoderBytes, options) };
  } catch (e) {
    await encoder.release(); // free its GPU memory before the WASM attempt
    throw e;
  }
}

/** Bytes of `url`, through the Cache API when there is one, so the ~130 MB download happens once per browser. */
export async function fetchCached(url, cache = null) {
  const hit = await cache?.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  await cache?.put(url, res.clone()).catch(() => {}); // storage full: just download again next time
  return new Uint8Array(await res.arrayBuffer());
}

/** This version's cache, after dropping older ones. Null where there's no Cache API (private windows, plain http). */
async function openCache() {
  try {
    for (const key of await caches.keys()) if (key.startsWith("esam3-") && key !== CACHE_NAME) await caches.delete(key);
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

/**
 * Decode an image file, shrunk so its longest side is at most MAX_SIDE. A 48 MP phone photo would need
 * ~200 MB per mask overlay, and iOS Safari can't draw canvases over ~16.7 MP. The page and the worker
 * both open the file this way, so their sizes agree.
 */
export async function openBitmap(blob) {
  const full = await createImageBitmap(blob);
  const scale = MAX_SIDE / Math.max(full.width, full.height);
  if (scale >= 1) return full;
  const resizeWidth = Math.round(full.width * scale), resizeHeight = Math.round(full.height * scale);
  const small = await createImageBitmap(full, { resizeWidth, resizeHeight, resizeQuality: "high" });
  full.close();
  return small;
}

/** Stretch to 1008x1008 (no aspect ratio kept, like Sam3Processor), CHW, (x/255 - 0.5) / 0.5. */
export function toPixelValues(bitmap) {
  const { width, height } = bitmap;
  const ctx = new OffscreenCanvas(width, height).getContext("2d");
  ctx.drawImage(bitmap, 0, 0);
  // Resize ourselves: the canvas's resampler differs from torchvision's enough to fail parity.
  const rgb = resizeRGB(ctx.getImageData(0, 0, width, height).data, width, height, SIZE, SIZE);
  const plane = SIZE * SIZE, out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out[c * plane + i] = rgb[i * 3 + c] / 127.5 - 1;
  }
  return out;
}

/**
 * Antialiased bilinear resize of RGBA pixels to RGB, the same filter as torchvision's
 * v2.Resize(antialias=True) and PIL: a triangle kernel widened by the scale when shrinking.
 * Horizontal pass, then vertical, rounding to uint8 in between like the uint8 kernels do.
 */
export function resizeRGB(rgba, width, height, outW, outH) {
  const xw = taps(width, outW), yw = taps(height, outH);
  const mid = new Uint8ClampedArray(outW * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < outW; x++) {
      const { start, weights } = xw[x];
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = 0; k < weights.length; k++) v += weights[k] * rgba[(y * width + start + k) * 4 + c];
        mid[(y * outW + x) * 3 + c] = Math.round(v);
      }
    }
  }
  const out = new Uint8ClampedArray(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    const { start, weights } = yw[y];
    for (let x = 0; x < outW; x++) {
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = 0; k < weights.length; k++) v += weights[k] * mid[((start + k) * outW + x) * 3 + c];
        out[(y * outW + x) * 3 + c] = Math.round(v);
      }
    }
  }
  return out;
}

// Normalized triangle-filter weights for each output index along one axis.
function taps(inSize, outSize) {
  const scale = inSize / outSize, support = Math.max(scale, 1), inv = 1 / Math.max(scale, 1);
  return Array.from({ length: outSize }, (_, i) => {
    const center = scale * (i + 0.5);
    const start = Math.max(Math.trunc(center - support + 0.5), 0);
    const end = Math.min(Math.trunc(center + support + 0.5), inSize);
    const weights = Array.from({ length: end - start }, (_, k) => Math.max(0, 1 - Math.abs((start + k - center + 0.5) * inv)));
    const total = weights.reduce((a, b) => a + b, 0);
    return { start, weights: weights.map((w) => w / total) };
  });
}

/** Run the image encoder once per image. The features stay wherever ORT put them. */
export async function encodeImage({ ort, encoder }, pixelValues) {
  const out = await encoder.run({ pixel_values: new ort.Tensor("float32", pixelValues, [1, 3, SIZE, SIZE]) });
  return { imageEmbed: out.image_embed, highRes0: out.high_res_feats_0, highRes1: out.high_res_feats_1 };
}

/**
 * Decode one prompt into 3 candidate masks.
 * @param {Float32Array|null} maskInput previous best candidate's logits (288*288), to refine it
 * @returns {Promise<{lowRes: Float32Array, ious: Float32Array}>} lowRes holds 3 maps of 288*288
 */
export async function decodeClick({ ort, decoder }, features, prompt, width, height, maskInput) {
  const { coords, labels, n } = toDecoderInputs(prompt, width, height);
  if (n === 0) throw new Error("decodeClick needs at least one point or a box");
  const f32 = (data, dims) => new ort.Tensor("float32", data, dims);
  const out = await decoder.run({
    image_embed: features.imageEmbed,
    high_res_feats_0: features.highRes0,
    high_res_feats_1: features.highRes1,
    point_coords: f32(coords, [1, n, 2]),
    point_labels: f32(labels, [1, n]),
    mask_input: f32(maskInput ?? new Float32Array(LOW_RES * LOW_RES), [1, 1, LOW_RES, LOW_RES]),
    has_mask_input: f32(new Float32Array([maskInput ? 1 : 0]), [1]),
  });
  return { lowRes: out.low_res_masks.data, ious: out.iou_predictions.data };
}

/** Index of the candidate with the highest predicted IoU. */
export const bestCandidate = (ious) => ious.indexOf(Math.max(...ious));

/** One candidate's 288*288 logits out of the decoder's 3. */
export const candidate = (lowRes, k) => lowRes.subarray(k * LOW_RES * LOW_RES, (k + 1) * LOW_RES * LOW_RES);

/**
 * Prompt for one decode, in original-image pixels.
 * @typedef {{ points: {x: number, y: number, label: 0|1}[], box: {x0: number, y0: number, x1: number, y1: number} | null }} Prompt
 */

/** Box corners first (labels 2 and 3), then points, all scaled to the 1008x1008 input. */
export function toDecoderInputs(prompt, width, height) {
  const xy = [], labels = [];
  const { box } = prompt;
  if (box) {
    xy.push([Math.min(box.x0, box.x1), Math.min(box.y0, box.y1)], [Math.max(box.x0, box.x1), Math.max(box.y0, box.y1)]);
    labels.push(2, 3);
  }
  for (const p of prompt.points) { xy.push([p.x, p.y]); labels.push(p.label); }
  const sx = SIZE / width, sy = SIZE / height;
  return {
    coords: Float32Array.from(xy.flatMap(([x, y]) => [x * sx, y * sy])),
    labels: Float32Array.from(labels),
    n: labels.length,
  };
}

/**
 * Bilinear upsample of one square logit map to width x height, then threshold at 0.
 * Matches torch F.interpolate(mode="bilinear", align_corners=False).
 * @returns {Uint8Array} 1 where the mask is on, row-major
 */
export function upsampleMask(logits, width, height, src = LOW_RES) {
  const xs = axis(width, src), ys = axis(height, src);
  const out = new Uint8Array(width * height);
  for (let j = 0; j < height; j++) {
    const { i0: y0, i1: y1, t: ty } = ys[j];
    const r0 = y0 * src, r1 = y1 * src;
    for (let i = 0; i < width; i++) {
      const { i0: x0, i1: x1, t: tx } = xs[i];
      const top = logits[r0 + x0] + (logits[r0 + x1] - logits[r0 + x0]) * tx;
      const bottom = logits[r1 + x0] + (logits[r1 + x1] - logits[r1 + x0]) * tx;
      out[j * width + i] = top + (bottom - top) * ty > 0 ? 1 : 0;
    }
  }
  return out;
}

// Source sample positions for each output index: (i + 0.5) * src / size - 0.5, clamped to the edges.
function axis(size, src) {
  const scale = src / size;
  return Array.from({ length: size }, (_, i) => {
    const s = Math.max((i + 0.5) * scale - 0.5, 0);
    const i0 = Math.min(Math.floor(s), src - 1);
    return { i0, i1: Math.min(i0 + 1, src - 1), t: s - i0 };
  });
}
