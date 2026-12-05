// Runs both ONNX graphs off the main thread and keeps the current image's features here,
// so they never cross to the page. Messages are handled one at a time, in order.
import { decodeClick, encodeImage, loadWithFallback, pickBackend, toPixelValues } from "./model.js";

let sessions = null, features = null, imageId = null, queue = Promise.resolve();

self.onmessage = ({ data }) => { queue = queue.then(() => handle(data)); };

async function handle(msg) {
  const t0 = performance.now(), ms = () => Math.round(performance.now() - t0);
  try {
    if (msg.type === "load") {
      sessions = await loadWithFallback(await pickBackend({ forced: msg.forced }));
      self.postMessage({ type: "ready", backend: sessions.backend, ms: ms() });
    } else if (msg.type === "encode") {
      imageId = msg.id;
      features = null; // if this encode fails, decodes must not fall back to the last image
      const pixels = toPixelValues(msg.bitmap);
      msg.bitmap.close(); // before encoding, so a failed encode doesn't keep it
      features = await encodeImage(sessions, pixels);
      self.postMessage({ type: "encoded", id: msg.id, ms: ms() });
    } else if (msg.type === "decode") {
      // Never decode against another image's features.
      if (msg.id !== imageId || !features) return self.postMessage({ type: "stale", id: msg.id, seq: msg.seq });
      const out = await decodeClick(sessions, features, msg.prompt, msg.width, msg.height, msg.maskInput);
      const lowRes = out.lowRes.slice(), ious = out.ious.slice(); // own buffers, safe to transfer
      self.postMessage({ type: "decoded", id: msg.id, seq: msg.seq, lowRes, ious, ms: ms() }, [lowRes.buffer, ious.buffer]);
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, seq: msg.seq, message: String(e?.message ?? e) });
  }
}
