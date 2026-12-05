// Page logic: pick an image, turn clicks and drags into prompts, draw the mask the worker returns.
import { bestCandidate, candidate, upsampleMask } from "./model.js";

const SAMPLES = ["bicycles_0.jpg", "birds_wire_0.jpg", "cat_sofa_5.jpg", "construction_0.jpg", "dog_beach_2.jpg",
  "fruit_0.jpg", "kitchen_2.jpg", "market_0.jpg", "parking_2.jpg", "plants_5.jpg"];
const DRAG_PX = 5; // pointer travel (CSS px) that turns a click into a box
const $ = (sel) => document.querySelector(sel);
const view = $("#view"), ctx = view.getContext("2d");

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const state = { imageId: 0, bitmap: null, width: 0, height: 0, points: [], box: null, maskInput: null,
  candidates: null, shown: 0, mask: null, overlay: null, drag: null, request: 0 };
const times = { backend: "", load: 0, encode: 0, decode: 0, error: "" };

worker.onmessage = ({ data: msg }) => {
  if (msg.type === "error" && msg.id === undefined) {
    times.error = msg.message; // model load failed: nothing will work, say so
  } else if (msg.type === "ready") {
    Object.assign(times, { backend: msg.backend, load: msg.ms });
    setState(state.bitmap ? "encoding" : "idle");
  } else if (msg.id !== state.imageId || (msg.seq !== undefined && msg.seq !== state.request)) {
    return; // reply for an image the user left, or for prompts since changed or cleared
  } else if (msg.type === "encoded") {
    times.encode = msg.ms;
    setState("ready");
  } else if (msg.type === "decoded") {
    times.decode = msg.ms;
    window.__lastReply = msg; // test hook: what the worker answered
    state.candidates = { lowRes: msg.lowRes, ious: msg.ious };
    showCandidate(bestCandidate(msg.ious));
  } else if (msg.type === "error") {
    times.error = msg.message;
  }
  if (msg.type === "decoded" || msg.type === "stale" || msg.type === "error") document.body.dataset.decoding = "false";
  renderStatus();
};
worker.postMessage({ type: "load", forced: new URLSearchParams(location.search).get("backend") });

function setState(s) {
  document.body.dataset.state = s;
  renderStatus();
}

function renderStatus() {
  const s = document.body.dataset.state;
  if (times.error) return ($("#status").textContent = `Error: ${times.error}`);
  if (s === "loading") return;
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
  if (document.body.dataset.state !== "loading") setState("encoding");
  let bitmap;
  try {
    bitmap = await createImageBitmap(await source);
  } catch (e) {
    if (id !== state.imageId) return;
    times.error = `can't open this image (${e.message})`;
    showImage(null);
    if (document.body.dataset.state !== "loading") setState("idle");
    return;
  }
  if (id !== state.imageId) return bitmap.close();
  showImage(bitmap);
  // The worker gets its own copy: the page keeps `bitmap` for drawing.
  const copy = await createImageBitmap(bitmap);
  if (id !== state.imageId) return copy.close();
  worker.postMessage({ type: "encode", id, bitmap: copy }, [copy]);
}

/** Put a new image on screen, or the drop zone back with null, and forget the old prompts. */
function showImage(bitmap) {
  state.bitmap?.close();
  Object.assign(state, { bitmap, width: bitmap?.width ?? 0, height: bitmap?.height ?? 0 });
  $("#stage").classList.toggle("empty", !bitmap);
  if (bitmap) {
    view.width = bitmap.width;
    view.height = bitmap.height;
    $("#stage").scrollIntoView({ block: "nearest" }); // on narrow screens the samples sit below it
  }
  clearPrompts();
}

function clearPrompts() {
  state.request += 1; // any decode still in flight is now outdated
  Object.assign(state, { points: [], box: null, maskInput: null, candidates: null, mask: null, overlay: null });
  document.body.dataset.decoding = "false";
  $("#mask-info").textContent = "";
  for (const id of ["#next", "#clear", "#download"]) $(id).disabled = true;
  draw();
}

function decode() {
  const prompt = { points: state.points, box: state.box };
  times.error = "";
  state.request += 1;
  const msg = { type: "decode", id: state.imageId, seq: state.request, prompt, width: state.width, height: state.height, maskInput: state.maskInput };
  window.__lastDecode = msg; // test hook: what the page asked the worker for
  document.body.dataset.decoding = "true";
  worker.postMessage(msg);
  $("#clear").disabled = false;
}

function showCandidate(k) {
  state.shown = k;
  const { lowRes, ious } = state.candidates;
  state.maskInput = candidate(lowRes, k); // the next prompt refines the mask the user is looking at
  const bits = upsampleMask(candidate(lowRes, k), state.width, state.height);
  // White for the PNG download, half-transparent blue for the overlay. Built once here, not on every redraw.
  const white = new ImageData(state.width, state.height), blue = new ImageData(state.width, state.height);
  let count = 0;
  for (let i = 0; i < bits.length; i++) {
    if (!bits[i]) continue;
    white.data.set([255, 255, 255, 255], i * 4);
    blue.data.set([37, 99, 235, 128], i * 4);
    count++;
  }
  state.mask = toCanvas(white);
  state.overlay = toCanvas(blue);
  $("#mask-info").textContent = `Mask ${k + 1}/3 · predicted IoU ${ious[k].toFixed(2)} · ${count.toLocaleString("en-US")} px`;
  $("#next").disabled = $("#download").disabled = false;
  draw();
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
  const r = Math.max(4, state.width / 200);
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

/** Pointer position in natural-image pixels; the canvas is scaled by CSS. */
function toImage(e) {
  const r = view.getBoundingClientRect();
  return { x: ((e.clientX - r.left) * view.width) / r.width, y: ((e.clientY - r.top) * view.height) / r.height };
}

view.addEventListener("contextmenu", (e) => e.preventDefault());
view.addEventListener("pointerdown", (e) => {
  if (document.body.dataset.state !== "ready") return; // features not ready for this image yet
  view.setPointerCapture(e.pointerId);
  state.drag = { start: toImage(e), client: [e.clientX, e.clientY], negative: e.button === 2 || e.shiftKey, box: null };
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
  const blob = await state.mask.convertToBlob({ type: "image/png" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "mask.png" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000); // revoking right away can cancel it in Safari and Firefox
};

for (const b of document.querySelectorAll(".upload")) b.onclick = () => $("#file").click();
$("#file").onchange = (e) => e.target.files[0] && openImage(e.target.files[0]);
const stage = $("#stage");
stage.ondragover = (e) => { e.preventDefault(); stage.classList.add("over"); };
stage.ondragleave = () => stage.classList.remove("over");
stage.ondrop = (e) => {
  e.preventDefault();
  stage.classList.remove("over");
  if (e.dataTransfer.files[0]) openImage(e.dataTransfer.files[0]);
};

for (const name of SAMPLES) {
  const b = Object.assign(document.createElement("button"), { title: name });
  b.dataset.sample = name;
  b.append(Object.assign(document.createElement("img"), { src: `samples/${name}`, alt: name, loading: "lazy" }));
  b.onclick = () => {
    document.querySelectorAll("#samples button").forEach((x) => x.classList.toggle("active", x === b));
    openImage(fetch(`samples/${name}`).then((r) => r.blob()));
  };
  $("#samples").append(b);
}
