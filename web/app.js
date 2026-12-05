// Page logic: pick an image, turn clicks and drags into prompts, draw the mask the worker returns.
import { bestCandidate, candidate, openBitmap, upsampleMask } from "./model.js";

const SAMPLES = ["bicycles_0.jpg", "birds_wire_0.jpg", "cat_sofa_5.jpg", "construction_0.jpg", "dog_beach_2.jpg",
  "fruit_0.jpg", "kitchen_2.jpg", "market_0.jpg", "parking_2.jpg", "plants_5.jpg"];
const DRAG_PX = 5; // pointer travel (CSS px) that turns a click into a box
const BLUE = 0x80eb6325, WHITE = 0xffffffff; // RGBA bytes read as one little-endian uint32: 0xAABBGGRR
const $ = (sel) => document.querySelector(sel);
const view = $("#view"), ctx = view.getContext("2d");

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const state = { modelReady: false, imageId: 0, encodedId: 0, bitmap: null, points: [], box: null,
  candidates: null, shown: 0, mask: null, overlay: null, drag: null, request: 0 };
const times = { backend: "", load: 0, encode: 0, decode: 0, error: "", loadError: "" };

worker.onmessage = ({ data: msg }) => {
  if (msg.type === "error" && msg.id === undefined) {
    times.loadError = msg.message; // the model didn't load: nothing will work, so it stays on screen
  } else if (msg.type === "ready") {
    state.modelReady = true;
    Object.assign(times, { backend: msg.backend, load: msg.ms });
  } else if (msg.id !== state.imageId || (msg.seq !== undefined && msg.seq !== state.request)) {
    return; // reply for an image the user left, or for prompts since changed or cleared
  } else if (msg.type === "encoded") {
    times.encode = msg.ms;
    state.encodedId = msg.id;
  } else if (msg.type === "decoded") {
    times.decode = msg.ms;
    window.__lastReply = msg; // test hook: what the worker answered
    state.candidates = { lowRes: msg.lowRes, ious: msg.ious };
    showCandidate(bestCandidate(msg.ious));
  } else if (msg.type === "error") {
    times.error = msg.message;
    if (msg.seq === undefined) showImage(null); // the encode failed: no clicks can work, so offer the drop zone again
  }
  if (msg.type === "decoded" || msg.type === "stale" || msg.type === "error") document.body.dataset.decoding = "false";
  render();
};
worker.onerror = (e) => {
  times.loadError = `the worker didn't start (${e.message || "see the console"})`;
  render();
};
worker.postMessage({ type: "load", forced: new URLSearchParams(location.search).get("backend") });

/** What the page can do right now: loading, idle (no image), encoding, or ready for clicks. */
function phase() {
  if (!state.modelReady) return "loading";
  if (!state.bitmap) return "idle";
  return state.encodedId === state.imageId ? "ready" : "encoding";
}

/** Mirror the phase on <body data-state> (for CSS and tests) and update the status line. */
function render() {
  const s = (document.body.dataset.state = phase());
  const error = times.loadError || times.error;
  if (error) return ($("#status").textContent = `Error: ${error}`);
  if (s === "loading") return ($("#status").textContent = "Loading model…");
  const parts = [times.backend, `model ${(times.load / 1000).toFixed(1)} s`];
  if (times.encode) parts.push(`encode ${times.encode} ms`);
  if (times.decode) parts.push(`decode ${times.decode} ms`);
  if (s === "encoding") parts.push("encoding…");
  $("#status").textContent = parts.join(" · ");
}

/** @param {Blob | Promise<Blob>} source */
async function openImage(source) {
  // Take the id before any await, so the image picked last wins however the loads finish.
  const id = ++state.imageId;
  document.body.dataset.imageId = id;
  times.error = "";
  render();
  let blob, bitmap;
  try {
    blob = await source;
    bitmap = await openBitmap(blob);
  } catch (e) {
    if (id !== state.imageId) return;
    times.error = `can't open this image (${e.message})`;
    return showImage(null);
  }
  if (id !== state.imageId) return bitmap.close();
  showImage(bitmap);
  worker.postMessage({ type: "encode", id, blob }); // the worker decodes its own copy
}

/** Put a new image on screen, or the drop zone back with null, and forget the old prompts. */
function showImage(bitmap) {
  state.bitmap?.close();
  state.bitmap = bitmap;
  $("#stage").classList.toggle("empty", !bitmap);
  if (bitmap) {
    view.width = bitmap.width;
    view.height = bitmap.height;
    $("#stage").scrollIntoView({ block: "nearest" }); // on narrow screens the samples sit below it
  }
  clearPrompts();
  render();
}

function clearPrompts() {
  state.request += 1; // any decode still in flight is now outdated
  Object.assign(state, { points: [], box: null, candidates: null, mask: null, overlay: null, drag: null });
  document.body.dataset.decoding = "false";
  $("#mask-info").textContent = "";
  for (const id of ["#next", "#clear", "#download"]) $(id).disabled = true;
  draw();
}

function decode() {
  const { bitmap, candidates } = state;
  times.error = "";
  state.request += 1;
  const msg = {
    type: "decode", id: state.imageId, seq: state.request, prompt: { points: state.points, box: state.box },
    width: bitmap.width, height: bitmap.height,
    // Refine the mask on screen. slice() so only that candidate is sent, not all three.
    maskInput: candidates && candidate(candidates.lowRes, state.shown).slice(),
  };
  window.__lastDecode = msg; // test hook: what the page asked the worker for
  document.body.dataset.decoding = "true";
  worker.postMessage(msg);
  $("#clear").disabled = false;
}

function showCandidate(k) {
  const { lowRes, ious } = state.candidates, { width, height } = state.bitmap;
  state.shown = k;
  state.mask = upsampleMask(candidate(lowRes, k), width, height);
  state.overlay = toCanvas(paint(state.mask, BLUE)); // built once here, not on every redraw
  let count = 0;
  for (const on of state.mask) count += on;
  $("#mask-info").textContent = `Mask ${k + 1}/3 · predicted IoU ${ious[k].toFixed(2)} · ${count.toLocaleString("en-US")} px`;
  $("#next").disabled = $("#download").disabled = false;
  draw();
}

/** Pixels of `color` wherever the mask is on, transparent elsewhere. */
function paint(mask, color) {
  const img = new ImageData(state.bitmap.width, state.bitmap.height), px = new Uint32Array(img.data.buffer);
  for (let i = 0; i < mask.length; i++) if (mask[i]) px[i] = color;
  return img;
}

function toCanvas(img) {
  const c = new OffscreenCanvas(img.width, img.height);
  c.getContext("2d").putImageData(img, 0, 0);
  return c;
}

function draw() {
  if (!state.bitmap) return;
  ctx.drawImage(state.bitmap, 0, 0);
  if (state.overlay) ctx.drawImage(state.overlay, 0, 0);
  const r = Math.max(4, state.bitmap.width / 200);
  const box = state.drag?.box ?? state.box;
  if (box) {
    ctx.lineWidth = r / 2;
    ctx.strokeStyle = "#facc15";
    ctx.strokeRect(box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0);
  }
  for (const p of state.points) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
    ctx.fillStyle = p.label ? "#22c55e" : "#ef4444";
    ctx.fill();
    ctx.lineWidth = r / 3;
    ctx.strokeStyle = "white";
    ctx.stroke();
  }
}

/** Pointer position in image pixels, kept inside the image (a captured drag can leave the canvas). */
function toImage(e) {
  const r = view.getBoundingClientRect(), clamp = (v, max) => Math.min(Math.max(v, 0), max);
  return {
    x: clamp(((e.clientX - r.left) * view.width) / r.width, view.width),
    y: clamp(((e.clientY - r.top) * view.height) / r.height, view.height),
  };
}

view.addEventListener("contextmenu", (e) => e.preventDefault());
view.addEventListener("pointerdown", (e) => {
  if (document.body.dataset.state !== "ready") return; // features not ready for this image yet
  view.setPointerCapture(e.pointerId);
  // Right-click removes; so do shift-click and ctrl-click, which is how a Mac without a right button right-clicks.
  const negative = e.button === 2 || e.shiftKey || e.ctrlKey;
  state.drag = { start: toImage(e), client: [e.clientX, e.clientY], negative, box: null };
});
view.addEventListener("pointermove", (e) => {
  const d = state.drag;
  if (!d || Math.hypot(e.clientX - d.client[0], e.clientY - d.client[1]) < DRAG_PX) return;
  const p = toImage(e);
  d.box = { x0: Math.min(d.start.x, p.x), y0: Math.min(d.start.y, p.y), x1: Math.max(d.start.x, p.x), y1: Math.max(d.start.y, p.y) };
  draw();
});
view.addEventListener("pointercancel", () => {
  state.drag = null; // the browser took the pointer (a system gesture): drop the half-drawn box
  draw();
});
view.addEventListener("pointerup", () => {
  const d = state.drag;
  if (!d) return;
  state.drag = null;
  if (d.box) state.box = d.box;
  else state.points = [...state.points, { x: Math.round(d.start.x), y: Math.round(d.start.y), label: d.negative ? 0 : 1 }];
  draw();
  decode();
});

$("#next").onclick = () => showCandidate((state.shown + 1) % 3);
$("#clear").onclick = clearPrompts;
$("#download").onclick = async () => {
  const blob = await toCanvas(paint(state.mask, WHITE)).convertToBlob({ type: "image/png" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "mask.png" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000); // revoking right away can cancel it in Safari and Firefox
};

for (const b of document.querySelectorAll(".upload")) b.onclick = () => $("#file").click();
const highlightSample = (button) =>
  document.querySelectorAll("#samples button").forEach((b) => b.classList.toggle("active", b === button));

/** Open a file from the picker or a drop; no sample is highlighted then. */
function openFile(file) {
  highlightSample(null);
  openImage(file);
}

$("#file").onchange = (e) => {
  const [file] = e.target.files;
  e.target.value = ""; // so picking the same file again still fires change
  if (file) openFile(file);
};
const stage = $("#stage");
stage.ondragover = (e) => { e.preventDefault(); stage.classList.add("over"); };
stage.ondragleave = () => stage.classList.remove("over");
stage.ondrop = (e) => {
  e.preventDefault();
  stage.classList.remove("over");
  if (e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0]);
};

for (const name of SAMPLES) {
  const b = Object.assign(document.createElement("button"), { title: name });
  b.dataset.sample = name;
  b.append(Object.assign(document.createElement("img"), { src: `samples/${name}`, alt: name, loading: "lazy" }));
  b.onclick = () => {
    highlightSample(b);
    openImage(fetch(`samples/${name}`).then((r) => r.blob()));
  };
  $("#samples").append(b);
}
