// Browser vs Python ONNX on the fixtures from make_web_fixtures.py (WASM backend).
import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.goto("/test/harness.html");
  await page.waitForFunction(() => window.harnessReady);
});

for (const name of ["bicycles_0.jpg", "portrait_fruit.png"]) {
  test(`pixel values match Python: ${name}`, async ({ page }) => {
    const { mean, max } = await page.evaluate(async (name) => {
      const js = model.toPixelValues(await loadBitmap(imageUrl(name)));
      const py = await loadBin(`fixtures/${name}.pixel_values.bin`);
      let sum = 0, max = 0;
      for (let i = 0; i < py.length; i++) { const d = Math.abs(js[i] - py[i]); sum += d; max = Math.max(max, d); }
      return { mean: sum / py.length, max };
    }, name);
    console.log(`${name}: mean |js - py| ${mean.toExponential(2)}, max ${max.toFixed(3)}`);
    expect(mean).toBeLessThanOrEqual(1e-2);
  });
}

// Runs every fixture case; `pixels` picks Python's pixel values (decoder check) or JS preprocessing (end to end).
async function runCases(page, pixels, forced = "wasm") {
  return page.evaluate(async ([pixels, forced]) => {
    const cases = await (await fetch("fixtures/cases.json")).json();
    const sessions = await model.loadModel(await model.pickBackend({ forced }));
    const plane = model.LOW_RES * model.LOW_RES, results = [];
    let feats = null, current = null;
    for (const c of cases) {
      if (c.image !== current) {
        current = c.image;
        const pv = pixels === "python" ? await loadBin(`fixtures/${c.image}.pixel_values.bin`)
                                       : model.toPixelValues(await loadBitmap(imageUrl(c.image)));
        feats = await model.encodeImage(sessions, pv);
      }
      let maskInput = null;
      if (c.first) {
        const f = await model.decodeClick(sessions, feats, { points: c.first, box: null }, c.width, c.height, null);
        maskInput = model.candidate(f.lowRes, model.bestCandidate(f.ious));
      }
      const box = c.box && { x0: c.box[0], y0: c.box[1], x1: c.box[2], y1: c.box[3] };
      const js = await model.decodeClick(sessions, feats, { points: c.points, box }, c.width, c.height, maskInput);
      const py = await loadBin(`fixtures/${c.key}.low_res.bin`);
      const best = model.bestCandidate(c.ious);
      const full = (low) => model.upsampleMask(model.candidate(low, best), c.width, c.height);
      results.push({
        key: c.key,
        lowResIous: [0, 1, 2].map((k) => iou(model.candidate(js.lowRes, k), py.subarray(k * plane, (k + 1) * plane))),
        iouPredDiff: Math.max(...[0, 1, 2].map((k) => Math.abs(js.ious[k] - c.ious[k]))),
        shownMaskIou: iou(full(js.lowRes), full(py)),
        backend: sessions.backend,
      });
    }
    return results;
  }, [pixels, forced]);
}

test("decoder matches Python ONNX @wasm", async ({ page }) => {
  const results = await runCases(page, "python");
  expect(results.length).toBe(15);
  for (const r of results) {
    console.log(r.key, r.lowResIous.map((x) => x.toFixed(4)).join(" "), r.iouPredDiff.toExponential(1));
    for (const x of r.lowResIous) expect(x, r.key).toBeGreaterThanOrEqual(0.97);
    expect(r.iouPredDiff, r.key).toBeLessThanOrEqual(1e-2);
  }
});

function expectShownMasks(results) {
  for (const r of results) {
    console.log(r.key, "shown mask IoU", r.shownMaskIou.toFixed(4));
    expect(r.shownMaskIou, r.key).toBeGreaterThanOrEqual(0.97);
  }
}

test("end to end matches Python ONNX @wasm", async ({ page }) => {
  expectShownMasks(await runCases(page, "js"));
});

test("end to end matches Python ONNX on webgpu @webgpu", async ({ page }) => {
  const results = await runCases(page, "js", null);
  expect(results[0].backend).toBe("webgpu");
  expectShownMasks(results);
});

test("openBitmap shrinks huge images so the longest side is MAX_SIDE @wasm", async ({ page }) => {
  const sizes = await page.evaluate(async () => {
    const blob = (w, h) => {
      const c = new OffscreenCanvas(w, h);
      c.getContext("2d");
      return c.convertToBlob({ type: "image/png" });
    };
    const big = await model.openBitmap(await blob(model.MAX_SIDE * 2, 100));
    const small = await model.openBitmap(await blob(640, 480));
    return [big.width, big.height, small.width, small.height];
  });
  expect(sizes).toEqual([4096, 50, 640, 480]);
});
