import { LANGS, UI, CROPS, CLASS_MAP, CONDITIONS } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const MAX_BYTES = 12 * 1024 * 1024;
// Static version (docs/, no server): the model runs in the browser with ONNX Runtime Web.
const STATIC = Boolean(window.GELA_STATIC);
const exampleUrl = (name) => `${STATIC ? "" : "/"}examples/${encodeURIComponent(name)}`;
let web = null;   // web-inference.js, loaded on first use

let lang = pickLanguage();
let info = null;       // from /api/info
let last = null;       // last prediction, re-rendered when the language changes

// ------------------------------------------------------------------ language
function pickLanguage() {
  try {
    const saved = localStorage.getItem("gela-lang");
    if (saved && LANGS[saved]) return saved;
  } catch { /* storage may be blocked */ }
  const nav = (navigator.language || "en").toLowerCase();
  if (nav.startsWith("ckb") || nav.startsWith("ku")) return "ku";
  if (nav.startsWith("ar")) return "ar";
  return "en";
}

const t = (key, vars = {}) =>
  (UI[lang][key] ?? UI.en[key] ?? key).replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "");

function num(value, opts = {}) {
  // Kurdish and Arabic text uses Eastern Arabic digits (٣٨), so numbers filled in by code match it.
  const locale = lang === "ku" ? "ckb" : lang;
  const digits = lang === "en" ? {} : { numberingSystem: "arab" };
  try { return new Intl.NumberFormat(locale, { ...opts, ...digits }).format(value); }
  catch { return new Intl.NumberFormat("en", opts).format(value); }
}
const pct = (p, digits = 0) => num(p, { style: "percent", maximumFractionDigits: digits, minimumFractionDigits: digits });

function applyLanguage() {
  const root = document.documentElement;
  root.lang = lang === "ku" ? "ckb" : lang;
  root.dir = LANGS[lang].dir;
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-aria]").forEach((el) => el.setAttribute("aria-label", t(el.dataset.i18nAria)));
  document.querySelectorAll(".langs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  document.title = `Gela, ${t("tagline").toLowerCase()}`;
  renderFacts();
  if (last) renderResult(last);
  if (!$("error").hidden) showError($("error").dataset.key);
  updateSlider();
}

document.querySelectorAll(".langs button").forEach((b) =>
  b.addEventListener("click", () => {
    lang = b.dataset.lang;
    try { localStorage.setItem("gela-lang", lang); } catch { /* ignore */ }
    applyLanguage();
  }));

// ------------------------------------------------------------------ names
function names(className) {
  const [crop, cond] = CLASS_MAP[className] ?? [null, null];
  const condText = CONDITIONS[cond]?.[lang] ?? CONDITIONS[cond]?.en;
  return {
    crop: crop ? CROPS[crop][lang] : "",
    cond: condText?.name ?? className,
    about: condText?.about ?? "",
    advice: condText?.advice ?? "",
    healthy: cond === "healthy",
  };
}

// ------------------------------------------------------------------ facts
function renderFacts() {
  if (info?.accuracy) {
    $("factAcc").textContent = pct(info.accuracy, 1);
    $("factAccText").textContent = t("factAccuracy", { n: num(info.num_test_images) });
  } else {
    $("factAccText").textContent = "";
  }
  document.querySelectorAll(".facts dt:not(#factAcc)").forEach((dt) => { dt.textContent = num(Number(dt.dataset.n)); });
  const crops = Object.values(CROPS).map((c) => c[lang]);
  $("crops").replaceChildren(...crops.map((c) => Object.assign(document.createElement("li"), { textContent: c })));
}
// remember the plain numbers before they get localised
document.querySelectorAll(".facts dt:not(#factAcc)").forEach((dt) => { dt.dataset.n = dt.textContent; });

async function loadInfo() {
  try {
    const r = await fetch(STATIC ? "info.json" : "/api/info");
    info = await r.json();
  } catch { return; }
  $("privacy").hidden = !STATIC;
  renderFacts();
  const row = $("samplesRow");
  row.replaceChildren(...info.examples.map((name) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    b.setAttribute("aria-label", name.replace(/\.jpg$/i, "").replace(/_+/g, " "));
    const img = document.createElement("img");
    img.src = exampleUrl(name);
    img.alt = "";
    img.loading = "lazy";
    b.append(img);
    b.addEventListener("click", () => useExample(name));
    return b;
  }));
  $("samples").hidden = info.examples.length === 0;
}

// ------------------------------------------------------------------ input
const drop = $("drop");
$("file").addEventListener("change", (e) => takeFile(e.target.files[0], e.target));
$("camera").addEventListener("change", (e) => takeFile(e.target.files[0], e.target));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
drop.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items ?? [])].find((i) => i.type.startsWith("image/"));
  if (item) takeFile(item.getAsFile());
});

function takeFile(file, input) {
  if (input) input.value = "";          // so choosing the same file again still triggers
  if (!file) return;
  if (file.size > MAX_BYTES) return showError("errTooLarge");
  check(file);
}

async function useExample(name) {
  try {
    const blob = await (await fetch(exampleUrl(name))).blob();
    check(blob);
  } catch { showError("errNetwork"); }
}

// ------------------------------------------------------------------ predict
function showError(key) {
  const el = $("error");
  el.textContent = t(key);
  el.dataset.key = key;
  el.hidden = false;
}

async function check(file) {
  $("error").hidden = true;
  const result = $("result");
  result.hidden = false;
  result.classList.add("is-loading");
  $("loading").hidden = false;
  $("heat").removeAttribute("src");
  const preview = URL.createObjectURL(file);
  $("photo").src = preview;
  result.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });

  if (STATIC) return checkInBrowser(file, preview);

  const form = new FormData();
  form.append("image", file, file.name || "photo.jpg");
  let res;
  try {
    res = await fetch("/api/predict", { method: "POST", body: form });
  } catch {
    return failed("errNetwork");
  }
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail;
    return failed({ too_large: "errTooLarge", not_an_image: "errNotImage", too_small: "errTooSmall" }[detail] ?? "errGeneric");
  }
  showResult(await res.json(), preview);
}

function showResult(r, preview) {
  last = r;
  URL.revokeObjectURL(preview);
  renderResult(last);
  $("result").classList.remove("is-loading");
  $("loading").hidden = true;
  $("slider").value = 50;
  updateSlider();
}

async function checkInBrowser(file, preview) {
  const label = $("loading").querySelector("[data-i18n]");
  try {
    web ??= await import("./web-inference.js");
    label.textContent = t(web.isReady() ? "checking" : "loadingModel");
    const r = await web.predictInBrowser(file, info);
    label.textContent = t("checking");
    showResult(r, preview);
  } catch (e) {
    label.textContent = t("checking");
    const key = { not_an_image: "errNotImage", too_small: "errTooSmall", network: "errModel" }[e.code] ?? "errModel";
    failed(key);
  }
}

function failed(key) {
  $("result").hidden = true;
  $("result").classList.remove("is-loading");
  last = null;
  showError(key);
  $("check").scrollIntoView({ block: "start" });
}

function renderResult(r) {
  const n = names(r.class_name);
  const kind = !r.confident ? "warn" : n.healthy ? "ok" : "bad";
  $("photo").src = r.photo;
  $("heat").src = r.heatmap;
  $("photo").alt = `${n.crop}: ${n.cond}`;

  const status = $("status");
  status.className = `status status--${kind}`;
  status.textContent = t({ ok: "statusHealthy", bad: "statusDisease", warn: "statusUnsure" }[kind]);
  $("verdict").className = `verdict card is-${kind}`;

  // not sure: swap the answer for the retake card, and keep the guess small
  const unsure = kind === "warn";
  $("verdict").hidden = unsure;
  $("unsure").hidden = !unsure;
  $("info").hidden = unsure;
  $("again").hidden = unsure;   // the retake card already offers that
  $("guess").textContent = `${t("bestGuess")}: ${n.crop}${lang === "en" ? "," : "،"} ${n.cond} (${pct(r.probability)})`;

  $("crop").textContent = n.crop;
  $("cond").textContent = n.cond;
  $("pct").textContent = pct(r.probability);
  $("fill").style.width = `${(r.probability * 100).toFixed(1)}%`;
  $("meter").setAttribute("role", "img");
  $("meter").setAttribute("aria-label", `${t("confidence")}: ${pct(r.probability)}`);

  $("about").textContent = n.about;
  $("advice").textContent = n.advice;

  $("othersList").replaceChildren(...r.top.slice(1).map((o) => {
    const on = names(o.class_name);
    const li = document.createElement("li");
    const label = Object.assign(document.createElement("span"), { textContent: `${on.crop}: ${on.cond}` });
    const p = Object.assign(document.createElement("span"), { className: "pct", textContent: pct(o.probability, o.probability < 0.01 ? 1 : 0) });
    const bar = Object.assign(document.createElement("span"), { className: "bar" });
    const fill = document.createElement("i");
    fill.style.width = `${Math.max(o.probability * 100, 0.5)}%`;
    bar.append(fill);
    li.append(label, p, bar);
    return li;
  }));

}

// ------------------------------------------------------------------ heatmap slider
function updateSlider() {
  const v = Number($("slider").value);              // % of the photo that shows the heatmap
  const rtl = document.documentElement.dir === "rtl";
  $("heat").style.clipPath = rtl ? `inset(0 0 0 ${100 - v}%)` : `inset(0 ${100 - v}% 0 0)`;
  $("divider").style.insetInlineStart = `${v}%`;
  $("slider").setAttribute("aria-valuetext", `${v}%`);
}
$("slider").addEventListener("input", updateSlider);

// drag directly on the photo as well
const frame = $("frame");
function dragTo(e) {
  const box = frame.getBoundingClientRect();
  const x = (e.clientX - box.left) / box.width;
  const v = document.documentElement.dir === "rtl" ? 1 - x : x;
  $("slider").value = Math.round(Math.min(1, Math.max(0, v)) * 100);
  updateSlider();
}
frame.addEventListener("pointerdown", (e) => {
  if ($("result").classList.contains("is-loading")) return;
  frame.setPointerCapture(e.pointerId);
  dragTo(e);
  const move = (ev) => dragTo(ev);
  frame.addEventListener("pointermove", move);
  frame.addEventListener("pointerup", () => frame.removeEventListener("pointermove", move), { once: true });
});
frame.style.touchAction = "pan-y";

$("retake").addEventListener("click", () => $("file").click());

$("again").addEventListener("click", () => {
  $("result").hidden = true;
  last = null;
  $("check").scrollIntoView({ behavior: "smooth", block: "start" });
  $("file").closest("label").focus?.();
});

applyLanguage();
loadInfo();
