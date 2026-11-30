const hasBrowserNamespace = typeof browser !== "undefined" && typeof browser.runtime?.sendMessage === "function";
const api = hasBrowserNamespace ? browser : chrome;

function send(msg) {
  if (hasBrowserNamespace) {
    return browser.runtime.sendMessage(msg).then(
      (resp) => resp || { ok: false },
      () => ({ ok: false })
    );
  }
  return new Promise((resolve) => {
    try {
      chrome.runtime.sendMessage(msg, (resp) => {
        if (chrome.runtime.lastError) {
          resolve({ ok: false });
        } else {
          resolve(resp || { ok: false });
        }
      });
    } catch (_) {
      resolve({ ok: false });
    }
  });
}

async function getActiveTab() {
  const tabs = await api.tabs.query({ active: true, currentWindow: true });
  return tabs[0];
}

async function init() {
  const tab = await getActiveTab();
  const host = tab && tab.url ? new URL(tab.url).hostname : "local";

  const [{ settings }, healthResp] = await Promise.all([
    send({ type: "GET_SETTINGS" }),
    send({ type: "HEALTH" })
  ]);

  const badge = document.getElementById("statusBadge");
  const meta = document.getElementById("serverMeta");

  if (healthResp.ok && healthResp.health) {
    const h = healthResp.health;
    badge.textContent = "Online";
    badge.className = "badge ok";
    meta.textContent = `Model: ${h.active_model} | VRAM: ${h.vram_used_mb} MB | Avg: ${h.avg_latency_ms} ms/page`;
  } else {
    badge.textContent = "Offline";
    badge.className = "badge err";
    meta.textContent = "Start Universal Manga Translator.exe to translate.";
  }

  const siteEnabled = document.getElementById("siteEnabled");
  const sourceLang = document.getElementById("sourceLang");
  const readingMode = document.getElementById("readingMode");
  const fontScale = document.getElementById("fontScale");
  const fontScaleVal = document.getElementById("fontScaleVal");

  if (settings) {
    const enabled = Object.prototype.hasOwnProperty.call(settings.enabledSites || {}, host)
      ? settings.enabledSites[host]
      : settings.autoEnableAll !== false;
    siteEnabled.checked = Boolean(enabled);
    sourceLang.value = settings.sourceLang || "auto";
    readingMode.value = settings.readingMode || "auto";
    fontScale.value = settings.fontScale || 1.0;
    fontScaleVal.textContent = `${Number(fontScale.value).toFixed(2)}x`;
  }

  async function pushUpdate(patch) {
    const res = await send({ type: "SAVE_SETTINGS", patch });
    if (tab && tab.id && res.settings) {
      api.tabs.sendMessage(tab.id, { type: "SETTINGS_UPDATED", settings: res.settings }).catch(() => {});
    }
  }

  siteEnabled.addEventListener("change", async () => {
    const cur = (await send({ type: "GET_SETTINGS" })).settings || {};
    const enabledSites = { ...(cur.enabledSites || {}), [host]: siteEnabled.checked };
    await pushUpdate({ enabledSites });
  });

  sourceLang.addEventListener("change", () => pushUpdate({ sourceLang: sourceLang.value }));
  readingMode.addEventListener("change", () => pushUpdate({ readingMode: readingMode.value }));
  fontScale.addEventListener("input", () => {
    fontScaleVal.textContent = `${Number(fontScale.value).toFixed(2)}x`;
  });
  fontScale.addEventListener("change", () => pushUpdate({ fontScale: Number(fontScale.value) }));

  document.getElementById("retranslateBtn").addEventListener("click", () => {
    if (tab && tab.id) {
      api.tabs.sendMessage(tab.id, { type: "RETRANSLATE_PAGE" }).catch(() => {});
    }
  });

  document.getElementById("toggleOverlayBtn").addEventListener("click", () => {
    if (tab && tab.id) {
      api.tabs.sendMessage(tab.id, { type: "TOGGLE_OVERLAY" }).catch(() => {});
    }
  });
}

init();
