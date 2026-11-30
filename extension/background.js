const api = typeof browser !== "undefined" ? browser : chrome;
const SERVER_BASE = "http://127.0.0.1:8765";

const DEFAULT_SETTINGS = {
  enabledSites: {},
  autoEnableAll: true,
  sourceLang: "auto",
  readingMode: "auto",
  fontScale: 1.0,
  showOriginalOnHover: true
};

async function getSettings() {
  const res = await api.storage.local.get("umt_settings");
  return { ...DEFAULT_SETTINGS, ...(res.umt_settings || {}) };
}

async function saveSettings(patch) {
  const current = await getSettings();
  const next = { ...current, ...patch };
  await api.storage.local.set({ umt_settings: next });
  return next;
}

async function fetchImageBytes(url, referrer) {
  const opts = {
    method: "GET",
    credentials: "include"
  };
  if (referrer) {
    opts.referrer = referrer;
  }
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    throw new Error(`Image fetch failed: HTTP ${resp.status}`);
  }
  const buf = await resp.arrayBuffer();
  const contentType = resp.headers.get("content-type") || "image/png";
  return { bytes: new Uint8Array(buf), contentType };
}

function base64ToUint8Array(dataUrlOrB64) {
  const idx = dataUrlOrB64.indexOf(",");
  const b64 = idx >= 0 ? dataUrlOrB64.slice(idx + 1) : dataUrlOrB64;
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

async function postTranslateImage(bytes, meta) {
  const form = new FormData();
  const blob = new Blob([bytes], { type: meta.contentType || "image/png" });
  form.append("image", blob, "page.png");
  form.append("source_lang", meta.sourceLang || "auto");
  form.append("reading_mode", meta.readingMode || "auto");
  form.append("page_url", meta.pageUrl || "");

  const resp = await fetch(`${SERVER_BASE}/v1/translate-page`, {
    method: "POST",
    body: form
  });
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`Server error ${resp.status}: ${txt}`);
  }
  return resp.json();
}

let cachedFontBundle = null;

async function getFontBundle() {
  if (cachedFontBundle) return cachedFontBundle;
  const specs = [
    { family: "UMT Comic Neue", weight: "400", path: "fonts/ComicNeue-Regular.woff2" },
    { family: "UMT Comic Neue", weight: "700", path: "fonts/ComicNeue-Bold.woff2" },
    { family: "UMT Patrick Hand", weight: "400", path: "fonts/AnimeAce-Fallback-PatrickHand.woff2" },
    { family: "UMT Bangers", weight: "400", path: "fonts/Bangers-Regular.woff2" }
  ];
  const out = [];
  for (const s of specs) {
    try {
      const resp = await fetch(api.runtime.getURL(s.path));
      const buf = new Uint8Array(await resp.arrayBuffer());
      let bin = "";
      for (let i = 0; i < buf.length; i += 0x8000) {
        bin += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
      }
      out.push({ family: s.family, weight: s.weight, b64: btoa(bin) });
    } catch (_) {}
  }
  cachedFontBundle = out;
  return out;
}

async function handleRuntimeMessage(msg, sender) {
  try {
    if (msg.type === "GET_FONT_BUNDLE") {
      return { ok: true, fonts: await getFontBundle() };
    }
    if (msg.type === "GET_SETTINGS") {
      return { ok: true, settings: await getSettings() };
    }
    if (msg.type === "SAVE_SETTINGS") {
      const next = await saveSettings(msg.patch || {});
      return { ok: true, settings: next };
    }
    if (msg.type === "HEALTH") {
      const resp = await fetch(`${SERVER_BASE}/health`);
      const data = await resp.json();
      return { ok: true, health: data };
    }
    if (msg.type === "SET_SERVER_CONFIG") {
      const resp = await fetch(`${SERVER_BASE}/v1/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(msg.config || {})
      });
      return { ok: resp.ok, data: await resp.json().catch(() => ({})) };
    }
    if (msg.type === "TRANSLATE_IMAGE_URL") {
      const { bytes, contentType } = await fetchImageBytes(msg.imageUrl, msg.pageUrl);
      const result = await postTranslateImage(bytes, {
        contentType,
        sourceLang: msg.sourceLang,
        readingMode: msg.readingMode,
        pageUrl: msg.pageUrl
      });
      return { ok: true, result };
    }
    if (msg.type === "TRANSLATE_IMAGE_DATA") {
      const bytes = base64ToUint8Array(msg.dataUrl);
      const result = await postTranslateImage(bytes, {
        contentType: "image/png",
        sourceLang: msg.sourceLang,
        readingMode: msg.readingMode,
        pageUrl: msg.pageUrl
      });
      return { ok: true, result };
    }
    if (msg.type === "CAPTURE_VISIBLE_TAB") {
      const windowId = sender.tab ? sender.tab.windowId : undefined;
      const dataUrl = await api.tabs.captureVisibleTab(windowId, { format: "png" });
      return { ok: true, dataUrl };
    }
    return { ok: false, error: "Unknown message type" };
  } catch (err) {
    return { ok: false, error: err && err.message ? err.message : String(err) };
  }
}

if (typeof browser !== "undefined" && typeof browser.runtime?.onMessage?.addListener === "function") {
  browser.runtime.onMessage.addListener((msg, sender) => handleRuntimeMessage(msg, sender));
} else {
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    handleRuntimeMessage(msg, sender).then(sendResponse);
    return true;
  });
}
