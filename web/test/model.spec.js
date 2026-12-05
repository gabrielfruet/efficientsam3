// Pure functions from model.js, run in Node: no browser, no model.
import { test, expect } from "@playwright/test";
import { fetchCached, loadSessions, loadWithFallback, pickBackend, resizeRGB, toDecoderInputs, upsampleMask } from "../model.js";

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

const fakeGpu = (features) => ({ requestAdapter: async () => ({ features: new Set(features) }) });

// The fp16 encoder missed the browser parity bar (IoU 0.95 on one case), so it never ships.
test("pickBackend keeps the fp32 encoder even with shader-f16", async () => {
  expect(await pickBackend({ gpu: fakeGpu(["shader-f16"]) })).toEqual(
    { backend: "webgpu", encoderFile: "image_encoder.onnx", decoderFile: "click_decoder.onnx" });
});

test("pickBackend uses fp32 on WebGPU without shader-f16", async () => {
  expect((await pickBackend({ gpu: fakeGpu([]) })).encoderFile).toBe("image_encoder.onnx");
});

test("pickBackend falls back to wasm without an adapter", async () => {
  const choice = await pickBackend({ gpu: { requestAdapter: async () => null } });
  expect(choice).toEqual({ backend: "wasm", encoderFile: "image_encoder.onnx", decoderFile: "click_decoder.onnx" });
  expect((await pickBackend({ gpu: undefined })).backend).toBe("wasm");
});

test("pickBackend honours forced wasm", async () => {
  expect((await pickBackend({ gpu: fakeGpu(["shader-f16"]), forced: "wasm" })).backend).toBe("wasm");
});

test("loadWithFallback retries on wasm when webgpu sessions fail", async () => {
  const tried = [];
  const load = async (c) => {
    tried.push(c.backend);
    if (c.backend === "webgpu") throw new Error("op not supported");
    return { backend: c.backend };
  };
  const sessions = await loadWithFallback({ backend: "webgpu", encoderFile: "e", decoderFile: "d" }, load);
  expect(tried).toEqual(["webgpu", "wasm"]);
  expect(sessions.backend).toBe("wasm");
});

test("loadWithFallback passes a wasm failure through", async () => {
  const load = async () => { throw new Error("404"); };
  await expect(loadWithFallback({ backend: "wasm" }, load)).rejects.toThrow("404");
});

/** Stand-in for fetch: every URL answers with the given bytes. */
function stubFetch(bytes) {
  const real = globalThis.fetch;
  globalThis.fetch = async () => new Response(new Uint8Array(bytes));
  return () => { globalThis.fetch = real; };
}

test("fetchCached works without the Cache API", async () => {
  // Node has no `caches`, like a Firefox private window or a plain-http host.
  const restore = stubFetch([1, 2, 3]);
  try {
    expect([...new Uint8Array(await fetchCached("http://x/model.onnx"))]).toEqual([1, 2, 3]);
  } finally {
    restore();
  }
});

test("loadSessions releases the encoder when the decoder fails", async () => {
  const restore = stubFetch([0]);
  const released = [];
  let calls = 0;
  const ort = { InferenceSession: { create: async () => {
    if (calls++) throw new Error("decoder op not supported"); // the encoder builds, the decoder doesn't
    return { release: async () => released.push("encoder") };
  } } };
  try {
    await expect(loadSessions({ backend: "webgpu", encoderFile: "e", decoderFile: "d" }, ort)).rejects.toThrow("not supported");
    expect(released).toEqual(["encoder"]);
  } finally {
    restore();
  }
});
