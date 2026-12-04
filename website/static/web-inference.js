// In-browser prediction for the static version of Gela (no server): ONNX Runtime Web runs model/gela.onnx.
// Gives the same answer shape as the server's /api/predict, so app.js can use either.

const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/";
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const VIEW = 448;

let sessionPromise = null;
let ready = false;
export const isReady = () => ready;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(Object.assign(new Error("network"), { code: "network" }));
    document.head.append(s);
  });
}

function session() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      if (!window.ort) await loadScript(ORT_BASE + "ort.wasm.min.js");
      window.ort.env.wasm.wasmPaths = ORT_BASE;
      window.ort.env.wasm.numThreads = 1;      // works without special server headers
      const s = await window.ort.InferenceSession.create("model/gela.onnx", { executionProviders: ["wasm"] });
      ready = true;
      return s;
    })();
    sessionPromise.catch(() => { sessionPromise = null; });
  }
  return sessionPromise;
}
export const warmUp = () => session().catch(() => {});

async function decode(file) {
  try {
    return await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw Object.assign(new Error("not_an_image"), { code: "not_an_image" });
  }
}

// Same crop as the model's preprocessing: resize the short side to 256, centre-crop 224.
function cropBox(w, h) {
  const side = Math.round((Math.min(w, h) * 224) / 256);
  return [Math.floor((w - side) / 2), Math.floor((h - side) / 2), side];
}

function draw(bitmap, [x, y, side], size) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = "high";
  g.drawImage(bitmap, x, y, side, side, 0, 0, size, size);
  return c;
}

function toTensor(canvas) {
  const { data } = canvas.getContext("2d").getImageData(0, 0, 224, 224);
  const n = 224 * 224;
  const f = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let ch = 0; ch < 3; ch++) f[ch * n + i] = (data[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  }
  return new window.ort.Tensor("float32", f, [1, 3, 224, 224]);
}

// Dark purple -> red -> orange -> yellow, the same colours as the Python Grad-CAM.
const ANCHORS = [[0, 0, 0, 0.02], [0.25, 0.34, 0.06, 0.43], [0.5, 0.73, 0.21, 0.33], [0.75, 0.98, 0.55, 0.04], [1, 0.99, 0.99, 0.64]];
function colour(v) {
  for (let i = 1; i < ANCHORS.length; i++) {
    const a = ANCHORS[i - 1], b = ANCHORS[i];
    if (v <= b[0]) {
      const t = (v - a[0]) / (b[0] - a[0]);
      return [a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]), a[3] + t * (b[3] - a[3])];
    }
  }
  return ANCHORS[ANCHORS.length - 1].slice(1);
}

function heatmap(photo, cam) {        // cam: 49 values (7 x 7)
  let lo = Infinity, hi = -Infinity;
  for (const v of cam) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const norm = Array.from(cam, (v) => (v - lo) / (hi - lo + 1e-8));
  const at = (r, c) => norm[Math.min(6, Math.max(0, r)) * 7 + Math.min(6, Math.max(0, c))];

  const out = document.createElement("canvas");
  out.width = out.height = VIEW;
  const g = out.getContext("2d");
  g.drawImage(photo, 0, 0);
  const img = g.getImageData(0, 0, VIEW, VIEW);
  const px = img.data;
  for (let y = 0; y < VIEW; y++) {
    const sy = ((y + 0.5) * 7) / VIEW - 0.5, y0 = Math.floor(sy), fy = sy - y0;   // bilinear, align_corners=False
    for (let x = 0; x < VIEW; x++) {
      const sx = ((x + 0.5) * 7) / VIEW - 0.5, x0 = Math.floor(sx), fx = sx - x0;
      const v = (at(y0, x0) * (1 - fx) + at(y0, x0 + 1) * fx) * (1 - fy) + (at(y0 + 1, x0) * (1 - fx) + at(y0 + 1, x0 + 1) * fx) * fy;
      const a = 0.6 * Math.pow(Math.max(0, v), 1.5);
      const [r, gg, b] = colour(v);
      const i = (y * VIEW + x) * 4;
      px[i] = px[i] * (1 - a) + r * 255 * a;
      px[i + 1] = px[i + 1] * (1 - a) + gg * 255 * a;
      px[i + 2] = px[i + 2] * (1 - a) + b * 255 * a;
    }
  }
  g.putImageData(img, 0, 0);
  return out;
}

export async function predictInBrowser(file, info) {
  const bitmap = await decode(file);
  if (Math.min(bitmap.width, bitmap.height) < 32) throw Object.assign(new Error("too_small"), { code: "too_small" });
  const box = cropBox(bitmap.width, bitmap.height);
  const view = draw(bitmap, box, VIEW);
  const s = await session();
  const out = await s.run({ image: toTensor(draw(bitmap, box, 224)) });
  const probs = out.probs.data, cams = out.cams.data;

  const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, 5);
  const best = order[0];
  return {
    class_name: info.classes[best],
    probability: probs[best],
    confident: probs[best] >= info.threshold,
    threshold: info.threshold,
    top: order.map((i) => ({ class_name: info.classes[i], probability: probs[i] })),
    photo: view.toDataURL("image/jpeg", 0.9),
    heatmap: heatmap(view, cams.subarray(best * 49, best * 49 + 49)).toDataURL("image/jpeg", 0.9),
  };
}
