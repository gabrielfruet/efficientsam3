// Runs both ONNX graphs off the main thread and keeps the current image's features here,
// so they never cross to the page. Messages are handled one at a time, in order.
import { decodeClick, encodeImage, loadModel, openBitmap, pickBackend, toPixelValues } from "./model.js";

let sessions = null, current = null, queue = Promise.resolve();
const latest = { encode: null, decode: null }; // newest request of each kind; older queued ones get skipped

self.onmessage = ({ data }) => {
  latest[data.type] = data.seq ?? data.id;
  queue = queue.then(() => handle(data));
};

async function handle(msg) {
  const t0 = performance.now(), ms = () => Math.round(performance.now() - t0);
  try {
    if (msg.type === "load") {
      sessions = await loadModel(await pickBackend({ forced: msg.forced }));
      self.postMessage({ type: "ready", backend: sessions.backend, ms: ms() });
    } else if (msg.type === "encode") {
      if (msg.id !== latest.encode) return; // the page already picked a newer image
      current = null; // if this encode fails, decodes must not use the last image's features
      const bitmap = await openBitmap(msg.blob);
      const pixels = toPixelValues(bitmap);
      bitmap.close();
      current = { id: msg.id, features: await encodeImage(sessions, pixels) };
      self.postMessage({ type: "encoded", id: msg.id, ms: ms() });
    } else if (msg.type === "decode") {
      if (msg.seq !== latest.decode) return; // the user clicked again since: only the newest prompt matters
      // Never decode against another image's features.
      if (current?.id !== msg.id) return self.postMessage({ type: "stale", id: msg.id, seq: msg.seq });
      const out = await decodeClick(sessions, current.features, msg.prompt, msg.width, msg.height, msg.maskInput);
      const lowRes = out.lowRes.slice(), ious = out.ious.slice(); // own buffers, safe to transfer
      self.postMessage({ type: "decoded", id: msg.id, seq: msg.seq, lowRes, ious, ms: ms() }, [lowRes.buffer, ious.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, seq: msg.seq, message: String(e?.message ?? e) });
  }
}
