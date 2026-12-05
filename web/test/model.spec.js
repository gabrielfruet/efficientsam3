// Pure functions from model.js, run in Node: no browser, no model.
import { test, expect } from "@playwright/test";
import { fetchCached, loadModel, pickBackend, resizeRGB, toDecoderInputs, upsampleMask } from "../model.js";

const close = (got, want) => want.forEach((w, i) => expect(got[i]).toBeCloseTo(w, 3));

test("toDecoderInputs puts box corners first, labels 2 and 3", () => {
  const { coords, labels, n } = toDecoderInputs(
    { points: [{ x: 500, y: 250, label: 1 }], box: { x0: 10, y0: 20, x1: 110, y1: 220 } }, 1000, 500);
  expect(n).toBe(3);
  close(coords, [10.08, 40.32, 110.88, 443.52, 504, 504]);
  expect([...labels]).toEqual([2, 3, 1]);
});

test("toDecoderInputs normalizes a reversed box", () => {
  const { coords } = toDecoderInputs({ points: [], box: { x0: 110, y0: 220, x1: 10, y1: 20 } }, 1000, 500);
  close(coords, [10.08, 40.32, 110.88, 443.52]);
});

test("toDecoderInputs maps the far edge inside 1008", () => {
  const { coords } = toDecoderInputs({ points: [{ x: 1279, y: 856, label: 1 }], box: null }, 1280, 857);
  expect(coords[0]).toBeLessThan(1008);
  expect(coords[1]).toBeLessThan(1008);
});

test("upsampleMask matches align_corners=False on a known 2x2 pattern", () => {
  // torch: F.interpolate([[-1, 2], [3, -4]], (3, 5), mode="bilinear", align_corners=False)
  //   [[-1, -0.7, 0.5, 1.7, 2], [1, 0.8, 0, -0.8, -1], [3, 2.3, -0.5, -3.3, -4]]  then > 0
  const mask = upsampleMask(new Float32Array([-1, 2, 3, -4]), 5, 3, 2);
  expect([...mask]).toEqual([0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0]);
});

// torchvision v2.Resize (antialias) on a seeded 3x5x7 uint8 image, HWC flattened.
const SRC = [172, 197, 53, 47, 254, 133, 117, 79, 38, 192, 175, 232, 67, 192, 244, 251, 82, 17, 195, 99, 79, 103, 216, 132, 9, 177, 105, 211, 243, 42, 21, 29, 186, 242, 147, 31, 36, 147, 120, 87, 142, 1, 70, 167, 65, 216, 32, 231, 88, 193, 169, 140, 9, 57, 58, 185, 35, 193, 127, 102, 230, 32, 119, 39, 31, 11, 87, 202, 174, 174, 244, 82, 88, 151, 91, 81, 163, 128, 165, 254, 142, 25, 203, 99, 77, 114, 53, 72, 183, 140, 9, 28, 121, 148, 34, 170, 115, 128, 84, 208, 128, 203, 243, 164, 68];
const DOWN_3x4 = [95, 210, 99, 121, 153, 104, 139, 143, 151, 153, 117, 57, 104, 131, 123, 127, 145, 127, 113, 134, 78, 150, 126, 98, 69, 128, 90, 92, 125, 124, 125, 135, 127, 165, 180, 124];
const UP_9x11_ROW0 = [172, 197, 53, 115, 223, 89, 53, 238, 124, 98, 127, 64, 144, 114, 109, 192, 175, 232, 112, 186, 240, 117, 162, 182, 234, 92, 38, 220, 91, 51, 195, 99, 79];
const toRGBA = (rgb) => Uint8ClampedArray.from({ length: (rgb.length / 3) * 4 }, (_, i) => (i % 4 === 3 ? 255 : rgb[(i >> 2) * 3 + (i % 4)]));
const maxDiff = (a, b) => Math.max(...b.map((v, i) => Math.abs(a[i] - v)));

test("resizeRGB matches torchvision antialiased downscale", () => {
  expect(maxDiff(resizeRGB(toRGBA(SRC), 7, 5, 4, 3), DOWN_3x4)).toBeLessThanOrEqual(1);
});

test("resizeRGB matches torchvision upscale", () => {
  expect(maxDiff(resizeRGB(toRGBA(SRC), 7, 5, 11, 9).subarray(0, 33), UP_9x11_ROW0)).toBeLessThanOrEqual(1);
});

const fakeGpu = { requestAdapter: async () => ({}) };

test("pickBackend uses webgpu when there's an adapter", async () => {
  expect(await pickBackend({ gpu: fakeGpu })).toBe("webgpu");
});

test("pickBackend falls back to wasm without an adapter", async () => {
  expect(await pickBackend({ gpu: { requestAdapter: async () => null } })).toBe("wasm");
  expect(await pickBackend({ gpu: undefined })).toBe("wasm");
});

test("pickBackend honours forced wasm", async () => {
  expect(await pickBackend({ gpu: fakeGpu, forced: "wasm" })).toBe("wasm");
});

/** Stand-in for fetch that answers every URL with one byte and counts the calls. */
function stubFetch() {
  const real = globalThis.fetch, calls = [];
  globalThis.fetch = async (url) => { calls.push(url); return new Response(new Uint8Array([7])); };
  return { calls, restore: () => { globalThis.fetch = real; } };
}

/**
 * Stand-in for onnxruntime-web. `fails(backend, n)` says whether building the n-th session on a backend
 * fails; `runFails(backend)` whether running one does.
 */
function fakeOrt(fails, runFails = () => false) {
  const made = [], released = [];
  const ort = {
    Tensor: class {},
    InferenceSession: { create: async (bytes, { executionProviders: [backend] }) => {
      const n = made.filter((m) => m === backend).length;
      made.push(backend);
      if (fails(backend, n)) throw new Error(`${backend} op not supported`);
      return {
        run: async () => { if (runFails(backend)) throw new Error(`${backend} buffer too large`); return {}; },
        release: async () => released.push(`${backend} ${n}`),
      };
    } },
  };
  return { ort, made, released };
}

test("fetchCached works without the Cache API", async () => {
  // Node has no `caches`, like a Firefox private window or a plain-http host.
  const net = stubFetch();
  try {
    expect([...(await fetchCached("http://x/model.onnx"))]).toEqual([7]);
  } finally {
    net.restore();
  }
});

test("loadModel falls back to wasm and downloads each graph once", async () => {
  const net = stubFetch(), { ort, made } = fakeOrt((backend) => backend === "webgpu");
  try {
    expect((await loadModel("webgpu", ort)).backend).toBe("wasm");
    expect(made).toEqual(["webgpu", "wasm", "wasm"]);
    expect(net.calls.length).toBe(2);
  } finally {
    net.restore();
  }
});

test("loadModel releases a half-built webgpu encoder before falling back", async () => {
  const net = stubFetch(), { ort, released } = fakeOrt((backend, n) => backend === "webgpu" && n === 1);
  try {
    expect((await loadModel("webgpu", ort)).backend).toBe("wasm");
    expect(released).toEqual(["webgpu 0"]);
  } finally {
    net.restore();
  }
});

test("loadModel passes a wasm failure through", async () => {
  const net = stubFetch(), { ort } = fakeOrt(() => true);
  try {
    await expect(loadModel("wasm", ort)).rejects.toThrow("wasm op not supported");
  } finally {
    net.restore();
  }
});

test("loadModel falls back to wasm when the first webgpu run fails", async () => {
  // WebGPU allocates buffers on the first run, so device limits can pass session creation.
  const net = stubFetch(), { ort, released } = fakeOrt(() => false, (backend) => backend === "webgpu");
  try {
    expect((await loadModel("webgpu", ort)).backend).toBe("wasm");
    expect(released.sort()).toEqual(["webgpu 0", "webgpu 1"]);
  } finally {
    net.restore();
  }
});
