// The page itself, on WASM. bicycles_0.jpg is 1280x857; the van is around (841, 96).
import { test, expect } from "@playwright/test";

async function openSample(page, name = "bicycles_0.jpg") {
  await page.click(`[data-sample="${name}"]`);
  await page.waitForFunction(() => document.body.dataset.state === "ready", null, { timeout: 120_000 });
}

/** Client coords of an image pixel, given the canvas's displayed size. */
async function clientPoint(page, x, y) {
  return page.evaluate(([x, y]) => {
    const c = document.querySelector("#view"), r = c.getBoundingClientRect();
    return { x: r.left + (x * r.width) / c.width, y: r.top + (y * r.height) / c.height };
  }, [x, y]);
}

async function clickImage(page, x, y, options) {
  const p = await clientPoint(page, x, y);
  await page.mouse.click(p.x, p.y, options);
}

/** 0-based index of the candidate on screen, from "Mask 2/3 ...". */
const shownIndex = async (page) => Number((await page.textContent("#mask-info")).match(/Mask (\d)\/3/)[1]) - 1;

async function maskPixels(page) {
  await page.waitForFunction(() => document.body.dataset.decoding === "false");
  const text = await page.textContent("#mask-info");
  return Number((text.match(/([\d,]+) px/) ?? [0, "0"])[1].replaceAll(",", ""));
}

const lastDecode = (page) => page.evaluate(() => window.__lastDecode);

test.beforeEach(async ({ page }) => {
  await page.goto("/?backend=wasm");
});

test("sample click shows a mask", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  expect(await maskPixels(page)).toBeGreaterThan(1000);
  await expect(page.locator("#status")).toContainText("wasm");
});

test("click maps display coords to image coords", async ({ page }) => {
  await page.setViewportSize({ width: 600, height: 800 });
  await openSample(page);
  const { rect, natural } = await page.evaluate(() => {
    const c = document.querySelector("#view"), r = c.getBoundingClientRect();
    return { rect: { left: r.left, top: r.top, width: r.width, height: r.height }, natural: { w: c.width, h: c.height } };
  });
  expect(rect.width).toBeLessThan(natural.w); // really scaled down by CSS
  const cx = rect.left + rect.width * 0.657, cy = rect.top + rect.height * 0.112;
  await page.mouse.click(cx, cy);
  const sent = (await lastDecode(page)).prompt.points.at(-1);
  expect(Math.abs(sent.x - (cx - rect.left) * (natural.w / rect.width))).toBeLessThanOrEqual(1);
  expect(Math.abs(sent.y - (cy - rect.top) * (natural.h / rect.height))).toBeLessThanOrEqual(1);
});

test("right click adds a negative point", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await clickImage(page, 1200, 150, { button: "right" });
  const { points } = (await lastDecode(page)).prompt;
  expect(points.map((p) => p.label)).toEqual([1, 0]);
});

test("drag draws a box prompt", async ({ page }) => {
  await openSample(page);
  const from = await clientPoint(page, 1066, 195), to = await clientPoint(page, 747, 14); // up-left
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 5 });
  await page.mouse.up();
  const { box, points } = (await lastDecode(page)).prompt;
  expect(points).toEqual([]);
  expect(box.x0).toBeLessThan(box.x1);
  expect(box.y0).toBeLessThan(box.y1);
  expect(await maskPixels(page)).toBeGreaterThan(1000);
});

test("next mask cycles three candidates", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await maskPixels(page);
  const seen = [];
  for (let i = 0; i < 3; i++) {
    await page.click("#next");
    seen.push(await shownIndex(page));
  }
  expect(new Set(seen).size).toBe(3);
});

test("clear removes prompts and mask", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await maskPixels(page);
  await page.click("#clear");
  expect(await maskPixels(page)).toBe(0);
  await expect(page.locator("#download")).toBeDisabled();
});

test("download gives a PNG of natural size", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await maskPixels(page);
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("#download")]);
  const chunks = [];
  for await (const c of await download.createReadStream()) chunks.push(c);
  const png = Buffer.concat(chunks);
  expect(png.subarray(1, 4).toString()).toBe("PNG");
  expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1280, 857]);
});

test("click after image switch uses the new image", async ({ page }) => {
  await page.click('[data-sample="bicycles_0.jpg"]');
  await openSample(page, "market_0.jpg"); // 1024x768, picked before bicycles finished encoding
  expect(await page.evaluate(() => document.querySelector("#view").width)).toBe(1024);
  await clickImage(page, 512, 384);
  expect(await maskPixels(page)).toBeGreaterThan(0);
  const sent = await lastDecode(page);
  expect(sent.width).toBe(1024);
  expect(String(sent.id)).toBe(await page.evaluate(() => document.body.dataset.imageId));
});

test("clear during a decode drops the late mask", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await page.evaluate(() => document.querySelector("#clear").click()); // before the reply lands
  await page.waitForTimeout(1500);
  expect(await page.textContent("#mask-info")).toBe("");
  await expect(page.locator("#download")).toBeDisabled();
});

test("a model load failure is shown, not swallowed", async ({ page }) => {
  await page.route("**/models/click_decoder.onnx", (route) => route.fulfill({ status: 404 }));
  await page.goto("/?backend=wasm");
  await expect(page.locator("#status")).toContainText("Error", { timeout: 30_000 });
});

test("picking images quickly shows the last one picked", async ({ page }) => {
  await page.waitForFunction(() => document.body.dataset.state !== "loading", null, { timeout: 120_000 });
  // bicycles arrives late, after market, which the user picked last
  await page.route("**/samples/bicycles_0.jpg", async (route) => {
    await new Promise((r) => setTimeout(r, 1500));
    await route.continue();
  });
  await page.click('[data-sample="bicycles_0.jpg"]');
  await page.click('[data-sample="market_0.jpg"]');
  await page.waitForTimeout(2000);
  await page.waitForFunction(() => document.body.dataset.state === "ready");
  expect(await page.evaluate(() => document.querySelector("#view").width)).toBe(1024);
  await clickImage(page, 512, 384);
  expect(await maskPixels(page)).toBeGreaterThan(0);
});

test("clicks while a new image encodes are ignored", async ({ page }) => {
  await openSample(page);
  await page.click('[data-sample="market_0.jpg"]');
  expect(await page.evaluate(() => document.body.dataset.state)).not.toBe("ready");
  await clickImage(page, 100, 100);
  expect(await page.evaluate(() => window.__lastDecode)).toBeUndefined();
});

test("refining starts from the mask on screen", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await maskPixels(page);
  await page.click("#next");
  const shown = await shownIndex(page);
  const expected = await page.evaluate((k) => Array.from(window.__lastReply.lowRes.subarray(k * 288 * 288, k * 288 * 288 + 50)), shown);
  await clickImage(page, 1000, 150);
  const sent = await page.evaluate(() => Array.from(window.__lastDecode.maskInput.subarray(0, 50)));
  expect(sent).toEqual(expected);
});

test("file picker stays available after an image opens", async ({ page }) => {
  await openSample(page);
  await expect(page.locator("aside .upload")).toBeVisible();
});

test("an unreadable file shows an error", async ({ page }) => {
  await page.setInputFiles("#file", { name: "photo.heic", mimeType: "image/heic", buffer: Buffer.from("not an image") });
  await expect(page.locator("#status")).toContainText("Error", { timeout: 30_000 });
});

test("an unreadable file after a mask turns the mask buttons off", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await maskPixels(page);
  await page.setInputFiles("#file", { name: "photo.heic", mimeType: "image/heic", buffer: Buffer.from("not an image") });
  await expect(page.locator("#status")).toContainText("Error", { timeout: 30_000 });
  for (const id of ["#next", "#download", "#clear"]) await expect(page.locator(id)).toBeDisabled();
});

test("the upload button opens the picker from the keyboard", async ({ page }) => {
  await page.focus("aside .upload");
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), page.keyboard.press("Enter")]);
  expect(chooser).toBeTruthy();
});

test("a cancelled drag adds no prompt", async ({ page }) => {
  await openSample(page);
  const from = await clientPoint(page, 1066, 195), to = await clientPoint(page, 747, 14);
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 5 });
  await page.dispatchEvent("#view", "pointercancel");
  await page.mouse.up();
  expect(await lastDecode(page)).toBeUndefined();
});

test("ctrl-click adds a negative point, like right-click on a Mac", async ({ page }) => {
  await openSample(page);
  await clickImage(page, 841, 96);
  await page.keyboard.down("Control");
  await clickImage(page, 1200, 150);
  await page.keyboard.up("Control");
  expect((await lastDecode(page)).prompt.points.map((p) => p.label)).toEqual([1, 0]);
});

test("a worker that fails to start is shown, not stuck loading", async ({ page }) => {
  await page.route("**/worker.js", (route) => route.fulfill({ status: 404 }));
  await page.goto("/?backend=wasm");
  await expect(page.locator("#status")).toContainText("Error", { timeout: 30_000 });
});

test("a box dragged past the edge stays inside the image", async ({ page }) => {
  await openSample(page);
  const from = await clientPoint(page, 1000, 700), past = await clientPoint(page, 1400, 950);
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(past.x, past.y, { steps: 5 });
  await page.mouse.up();
  const { box } = (await lastDecode(page)).prompt;
  expect([box.x1, box.y1]).toEqual([1280, 857]);
});

test("uploading a file clears the sample highlight", async ({ page }) => {
  await openSample(page);
  await page.setInputFiles("#file", "samples/market_0.jpg");
  await expect(page.locator("#samples button.active")).toHaveCount(0);
});
