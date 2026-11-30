(() => {
  if (window.__UMT_LOADED__) return;
  window.__UMT_LOADED__ = true;

  const hasBrowserNamespace = typeof browser !== "undefined" && typeof browser.runtime?.sendMessage === "function";
  const api = hasBrowserNamespace ? browser : chrome;
  const MIN_WIDTH = 220;
  const MIN_HEIGHT = 220;

  let settings = {
    enabledSites: {},
    autoEnableAll: true,
    sourceLang: "auto",
    readingMode: "auto",
    fontScale: 1.0,
    showOriginalOnHover: true
  };

  let overlaysVisible = true;
  let serverMasterEnabled = true;
  const host = location.hostname || "local";
  const targetState = new WeakMap();
  const activeTargets = new Set();
  const pendingQueue = [];
  let inFlight = 0;
  const MAX_IN_FLIGHT = 1;
  let isScrolling = false;
  let scrollSettleTimer = null;
  let statusPill = null;

  let fontsInjected = false;
  async function injectMangaFonts() {
    if (fontsInjected) return;
    fontsInjected = true;
    try {
      const resp = await sendMsg({ type: "GET_FONT_BUNDLE" });
      if (resp && resp.ok && Array.isArray(resp.fonts) && resp.fonts.length > 0) {
        let styleCss = "";
        let loadedFaces = 0;
        await Promise.all(
          resp.fonts.map(async (f) => {
            const dataUrl = `data:font/woff2;base64,${f.b64}`;
            styleCss += `@font-face { font-family: "${f.family}"; src: url("${dataUrl}") format("woff2"); font-weight: ${f.weight || "400"}; font-style: normal; font-display: swap; }\n`;
            try {
              // Data-URL source avoids Firefox XrayWrapper ArrayBuffer rejection across content-script boundary.
              const face = new FontFace(f.family, `url("${dataUrl}")`, {
                weight: f.weight || "400",
                style: "normal"
              });
              const loaded = await face.load();
              document.fonts.add(loaded);
              loadedFaces++;
            } catch (_) {}
          })
        );
        if (loadedFaces === 0 && styleCss && !document.getElementById("umt-font-faces")) {
          const st = document.createElement("style");
          st.id = "umt-font-faces";
          st.textContent = styleCss;
          (document.head || document.documentElement).appendChild(st);
        }
        document.querySelectorAll(".umt-bubble").forEach((bEl) => fitTextInBubble(bEl));
        return;
      }
    } catch (_) {}

    if (document.getElementById("umt-font-faces")) return;
    try {
      const style = document.createElement("style");
      style.id = "umt-font-faces";
      style.textContent = `
        @font-face {
          font-family: "UMT Comic Neue";
          src: url("${api.runtime.getURL("fonts/ComicNeue-Bold.woff2")}") format("woff2");
          font-weight: 700;
          font-style: normal;
          font-display: swap;
        }
      `;
      (document.head || document.documentElement).appendChild(style);
    } catch (_) {}
  }

  function isTranslatorActive() {
    if (!serverMasterEnabled) return false;
    if (Object.prototype.hasOwnProperty.call(settings.enabledSites, host)) {
      return Boolean(settings.enabledSites[host]);
    }
    return Boolean(settings.autoEnableAll);
  }

  function updateStatusPill(text, autoHideMs = 0) {
    if (!statusPill) {
      statusPill = document.createElement("div");
      statusPill.className = "umt-status-pill";
      statusPill.title = "Universal Manga Translator (Alt+Shift+T or Alt+Q to toggle)";
      statusPill.addEventListener("click", () => {
        overlaysVisible = !overlaysVisible;
        syncVisibility();
      });
      document.documentElement.appendChild(statusPill);
    }
    statusPill.textContent = text;
    statusPill.style.display = "block";
    if (autoHideMs > 0) {
      clearTimeout(statusPill._hideTimer);
      statusPill._hideTimer = setTimeout(() => {
        if (statusPill) statusPill.style.display = "none";
      }, autoHideMs);
    }
  }

  function sendMsg(payload) {
    if (hasBrowserNamespace) {
      return browser.runtime.sendMessage(payload).then(
        (resp) => resp || { ok: false, error: "No response" },
        (err) => ({ ok: false, error: err && err.message ? err.message : String(err) })
      );
    }
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage(payload, (resp) => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message });
          } else {
            resolve(resp || { ok: false, error: "No response" });
          }
        });
      } catch (err) {
        resolve({ ok: false, error: err && err.message ? err.message : String(err) });
      }
    });
  }

  function getElementImageSource(el) {
    if (el.tagName === "IMG") {
      if (!el.complete || el.naturalWidth < MIN_WIDTH || el.naturalHeight < MIN_HEIGHT) {
        return null;
      }
      const src = el.currentSrc || el.src;
      if (!src) return null;
      return { kind: "img", src, width: el.naturalWidth, height: el.naturalHeight };
    }
    if (el.tagName === "CANVAS") {
      if (el.width < MIN_WIDTH || el.height < MIN_HEIGHT) return null;
      return { kind: "canvas", width: el.width, height: el.height };
    }
    const bg = getComputedStyle(el).backgroundImage;
    if (bg && bg.startsWith("url(")) {
      const m = bg.match(/^url\(["']?(.*?)["']?\)$/);
      if (m && m[1] && !m[1].startsWith("data:image/svg")) {
        const rect = el.getBoundingClientRect();
        if (rect.width >= MIN_WIDTH && rect.height >= MIN_HEIGHT) {
          return { kind: "bg", src: m[1], width: rect.width, height: rect.height };
        }
      }
    }
    return null;
  }

  function attachOverlayToElementParent(el, overlay) {
    const rawParent = el.parentElement;
    const anchorTarget = rawParent && rawParent.tagName === "PICTURE" ? rawParent : el;
    const parent = anchorTarget.parentElement;
    const elStyle = getComputedStyle(el);
    if (parent && parent !== document.documentElement && elStyle.position !== "fixed") {
      const pStyle = getComputedStyle(parent);
      if (pStyle.position === "static") {
        parent.style.position = "relative";
      }
      if (overlay.parentElement !== parent) {
        anchorTarget.insertAdjacentElement("afterend", overlay);
      }
      return "parent";
    }
    if (overlay.parentElement !== document.body) {
      document.body.appendChild(overlay);
    }
    return "body";
  }

  function createOrUpdateOverlay(el, result) {
    let st = targetState.get(el);
    if (!st) {
      st = { status: "done", overlay: null, bubbles: [], anchorMode: "parent" };
      targetState.set(el, st);
    }
    st.bubbles = result.bubbles || [];

    if (!st.overlay) {
      const overlay = document.createElement("div");
      overlay.className = "umt-overlay-root";
      overlay.setAttribute("data-darkreader-ignore", "");
      st.anchorMode = attachOverlayToElementParent(el, overlay);
      st.overlay = overlay;
      activeTargets.add(el);

      const ro = new ResizeObserver(() => {
        if (st.roRaf) return;
        st.roRaf = requestAnimationFrame(() => {
          st.roRaf = 0;
          positionOverlay(el, st);
        });
      });
      ro.observe(el);
      if (el.parentElement) ro.observe(el.parentElement);
      st.resizeObserver = ro;
    } else {
      st.anchorMode = attachOverlayToElementParent(el, st.overlay);
    }

    st.fittedForRender = false;
    renderBubbles(el, st);
    positionOverlay(el, st);
    syncVisibility();
  }

  function positionOverlay(el, st) {
    if (!st || !st.overlay) return;
    if (!document.body.contains(el)) {
      st.overlay.remove();
      st.resizeObserver?.disconnect();
      activeTargets.delete(el);
      return;
    }

    const w = el.offsetWidth;
    const h = el.offsetHeight;
    if (w < 40 || h < 40) {
      st.overlay.style.display = "none";
      return;
    }

    st.overlay.style.display = overlaysVisible && isTranslatorActive() ? "block" : "none";

    let targetW = w;
    let targetH = h;
    if (st.anchorMode === "parent" && st.overlay.parentElement === el.parentElement && el.offsetParent === el.parentElement) {
      const l = el.offsetLeft;
      const t = el.offsetTop;
      if (st.lastPosMode !== "parent" || st.lastLeft !== l || st.lastTop !== t || st.lastW !== w || st.lastH !== h) {
        st.overlay.style.position = "absolute";
        st.overlay.style.left = `${l}px`;
        st.overlay.style.top = `${t}px`;
        st.overlay.style.width = `${w}px`;
        st.overlay.style.height = `${h}px`;
        st.lastPosMode = "parent";
        st.lastLeft = l;
        st.lastTop = t;
        st.lastW = w;
        st.lastH = h;
      }
    } else {
      const rect = el.getBoundingClientRect();
      const scrollX = window.scrollX || document.documentElement.scrollLeft || 0;
      const scrollY = window.scrollY || document.documentElement.scrollTop || 0;
      const posMode = getComputedStyle(el).position === "fixed" ? "fixed" : "absolute";
      const l = rect.left + (posMode === "fixed" ? 0 : scrollX);
      const t = rect.top + (posMode === "fixed" ? 0 : scrollY);
      targetW = rect.width;
      targetH = rect.height;
      if (st.lastPosMode !== posMode || st.lastLeft !== l || st.lastTop !== t || st.lastW !== targetW || st.lastH !== targetH) {
        st.overlay.style.position = posMode;
        st.overlay.style.left = `${l}px`;
        st.overlay.style.top = `${t}px`;
        st.overlay.style.width = `${targetW}px`;
        st.overlay.style.height = `${targetH}px`;
        st.lastPosMode = posMode;
        st.lastLeft = l;
        st.lastTop = t;
        st.lastW = targetW;
        st.lastH = targetH;
      }
    }

    if (!st.fittedForRender || st.fittedW !== targetW || st.fittedH !== targetH) {
      const bubbleEls = st.overlay.querySelectorAll(".umt-bubble");
      bubbleEls.forEach((bEl) => fitTextInBubble(bEl));
      st.fittedForRender = true;
      st.fittedW = targetW;
      st.fittedH = targetH;
    }
  }

  function fitTextInBubble(bubbleEl) {
    const textEl = bubbleEl.querySelector(".umt-bubble-text");
    if (!textEl) return;
    const isOval = !bubbleEl.classList.contains("umt-bubble-sfx") && !bubbleEl.classList.contains("umt-bubble-dark-sfx");
    const bh = Math.floor((isOval ? bubbleEl.clientHeight * 0.84 : bubbleEl.clientHeight) - 8);
    if (bubbleEl.clientWidth <= 14 || bh <= 8) return;

    const scale = Number(settings.fontScale || 1.0);
    let lo = 7;
    let hi = Math.max(12, Math.min(28, Math.floor(Math.min(bubbleEl.clientWidth, bh) * 0.36 * scale)));
    let best = lo;

    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      textEl.style.fontSize = `${mid}px`;
      if (textEl.scrollHeight <= bh && textEl.scrollWidth <= textEl.clientWidth + 1) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    textEl.style.fontSize = `${best}px`;
    paintBubbleCanvas(bubbleEl, textEl, best);
  }

  function wrapCanvasText(ctx, text, maxWidth) {
    const words = text.split(/\s+/).filter(Boolean);
    if (words.length === 0) return [];
    const lines = [];
    let cur = words[0];
    for (let i = 1; i < words.length; i++) {
      const next = `${cur} ${words[i]}`;
      if (ctx.measureText(next).width <= maxWidth) {
        cur = next;
      } else {
        lines.push(cur);
        cur = words[i];
      }
    }
    lines.push(cur);
    return lines;
  }

  function paintBubbleCanvas(bubbleEl, textEl, fontSizePx) {
    const canvas = bubbleEl.querySelector(".umt-bubble-canvas");
    if (!canvas) return;
    const bw = bubbleEl.clientWidth;
    const bh = bubbleEl.clientHeight;
    if (bw <= 4 || bh <= 4) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    canvas.width = Math.max(1, Math.round(bw * dpr));
    canvas.height = Math.max(1, Math.round(bh * dpr));
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, bw, bh);

    const cs = getComputedStyle(textEl);
    const isSfx = bubbleEl.classList.contains("umt-bubble-sfx") || bubbleEl.classList.contains("umt-bubble-dark-sfx");
    const isDark = bubbleEl.dataset.darkBg === "1";
    const fillInk = bubbleEl.dataset.inkColor || (isDark ? "#f8fafc" : "#111115");

    const origText = textEl.textContent || "";
    const rawText = origText.toUpperCase();
    const tn = textEl.firstChild;
    const lines = [];
    if (tn && tn.nodeType === 3 && origText.length > 0) {
      const range = document.createRange();
      const boxRect = bubbleEl.getBoundingClientRect();
      const maxIdx = Math.min(origText.length, tn.length || 0);
      let curLine = null;
      for (let i = 0; i < maxIdx; i++) {
        try {
          range.setStart(tn, i);
          range.setEnd(tn, i + 1);
          const rects = range.getClientRects();
          if (!rects || rects.length === 0) continue;
          const r = rects[0];
          if (r.width === 0 && r.height === 0) continue;
          const ch = origText[i].toUpperCase();
          if (!curLine || Math.abs(r.top - curLine.top) > fontSizePx * 0.45) {
            curLine = { top: r.top, bottom: r.bottom, left: r.left, right: r.right, chars: [ch] };
            lines.push(curLine);
          } else {
            curLine.bottom = Math.max(curLine.bottom, r.bottom);
            curLine.right = Math.max(curLine.right, r.right);
            curLine.left = Math.min(curLine.left, r.left);
            curLine.chars.push(ch);
          }
        } catch (_) {
          break;
        }
      }
      if (lines.length > 0) {
        ctx.font = `${cs.fontWeight || "700"} ${fontSizePx}px ${cs.fontFamily}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        let drewAny = false;
        for (const ln of lines) {
          const str = ln.chars.join("").trim();
          if (!str) continue;
          drewAny = true;
          const cx = ((ln.left + ln.right) * 0.5) - boxRect.left;
          const cy = ((ln.top + ln.bottom) * 0.5) - boxRect.top;
          if (isSfx) {
            ctx.lineJoin = "round";
            ctx.lineWidth = 3.2;
            ctx.strokeStyle = isDark ? "rgba(12, 10, 18, 0.96)" : "rgba(255, 255, 255, 0.96)";
            ctx.strokeText(str, cx, cy);
          } else {
            ctx.shadowColor = isDark ? "rgba(0, 0, 0, 0.85)" : "rgba(255, 255, 255, 0.88)";
            ctx.shadowBlur = 2;
          }
          ctx.fillStyle = fillInk;
          ctx.fillText(str, cx, cy);
        }
        if (drewAny) return;
      }
    }

    ctx.font = `${cs.fontWeight || "700"} ${fontSizePx}px ${cs.fontFamily}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const wrapped = wrapCanvasText(ctx, rawText, Math.max(24, bw - 12));
    const lineH = Math.max(10, fontSizePx * 1.12);
    const startY = bh * 0.5 - ((wrapped.length - 1) * lineH) * 0.5;
    for (let i = 0; i < wrapped.length; i++) {
      const y = startY + i * lineH;
      if (isSfx) {
        ctx.lineJoin = "round";
        ctx.lineWidth = 3.2;
        ctx.strokeStyle = isDark ? "rgba(12, 10, 18, 0.96)" : "rgba(255, 255, 255, 0.96)";
        ctx.strokeText(wrapped[i], bw * 0.5, y, Math.max(10, bw - 8));
      } else {
        ctx.shadowColor = isDark ? "rgba(0, 0, 0, 0.85)" : "rgba(255, 255, 255, 0.88)";
        ctx.shadowBlur = 2;
      }
      ctx.fillStyle = fillInk;
      ctx.fillText(wrapped[i], bw * 0.5, y, Math.max(10, bw - 8));
    }
  }

  function renderBubbles(el, st) {
    const overlay = st.overlay;
    overlay.innerHTML = "";
    const bubbles = st.bubbles || [];
    for (const b of bubbles) {
      if (!b.translated_text || !b.translated_text.trim()) continue;
      const box = document.createElement("div");
      box.className = "umt-bubble";
      box.dataset.darkBg = b.is_dark_bg ? "1" : "0";
      box.dataset.inkColor = b.text_color || "#111115";
      if (b.is_sfx) {
        box.classList.add(b.is_dark_bg ? "umt-bubble-dark-sfx" : "umt-bubble-sfx");
      }

      box.style.left = `${b.x * 100}%`;
      box.style.top = `${b.y * 100}%`;
      box.style.width = `${b.w * 100}%`;
      box.style.height = `${b.h * 100}%`;

      if (b.patch_data_url) {
        box.style.backgroundColor = "transparent";
        box.style.borderRadius = "0";
        box.style.padding = "2px 6px";
        const patch = document.createElement("img");
        patch.className = "umt-bubble-patch";
        patch.src = b.patch_data_url;
        patch.alt = "";
        box.appendChild(patch);
      } else if (!b.is_sfx) {
        box.style.backgroundColor = b.bg_color || "#ffffff";
        box.style.borderRadius = "14px";
        box.style.padding = "5px 10px";
      }

      const canvas = document.createElement("canvas");
      canvas.className = "umt-bubble-canvas";
      canvas.setAttribute("data-darkreader-ignore", "");
      box.appendChild(canvas);

      const span = document.createElement("div");
      span.className = "umt-bubble-text";
      span.style.color = b.text_color || "#111115";
      span.textContent = b.translated_text;
      box.appendChild(span);

      if (settings.showOriginalOnHover && b.original_text) {
        const tip = document.createElement("div");
        tip.className = "umt-orig-tip";
        tip.textContent = b.original_text;
        box.appendChild(tip);
      }

      overlay.appendChild(box);
    }
  }

  function syncVisibility() {
    const show = overlaysVisible && isTranslatorActive();
    for (const el of activeTargets) {
      const st = targetState.get(el);
      if (st && st.overlay) {
        st.overlay.classList.toggle("umt-hidden", !show);
        if (show) {
          st.fittedForRender = false;
          positionOverlay(el, st);
        }
      }
    }
    document.querySelectorAll(".umt-overlay-root").forEach((ov) => {
      ov.classList.toggle("umt-hidden", !show);
    });
  }

  async function captureElementFallback(el) {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const cap = await sendMsg({ type: "CAPTURE_VISIBLE_TAB" });
    if (!cap.ok || !cap.dataUrl) return null;

    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const dpr = window.devicePixelRatio || 1;
        const sx = Math.max(0, Math.round(rect.left * dpr));
        const sy = Math.max(0, Math.round(rect.top * dpr));
        const sw = Math.min(img.width - sx, Math.round(rect.width * dpr));
        const sh = Math.min(img.height - sy, Math.round(rect.height * dpr));
        if (sw <= 10 || sh <= 10) {
          resolve(null);
          return;
        }
        const c = document.createElement("canvas");
        c.width = sw;
        c.height = sh;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
        resolve(c.toDataURL("image/png"));
      };
      img.onerror = () => resolve(null);
      img.src = cap.dataUrl;
    });
  }

  async function translateElement(el) {
    if (!isTranslatorActive()) return;
    const info = getElementImageSource(el);
    if (!info) return;

    const st = targetState.get(el) || {};
    const sig = `${info.kind}:${info.src || ""}:${info.width}x${info.height}:${settings.sourceLang}:${settings.readingMode}`;
    if (st.sig === sig && (st.status === "done" || st.status === "loading")) {
      return;
    }
    targetState.set(el, { ...st, sig, status: "loading" });

    updateStatusPill("UMT: Translating...");
    let resp = null;

    try {
      if (info.kind === "canvas") {
        let dataUrl = null;
        try {
          dataUrl = el.toDataURL("image/png");
        } catch (_) {
          dataUrl = await captureElementFallback(el);
        }
        if (dataUrl) {
          resp = await sendMsg({
            type: "TRANSLATE_IMAGE_DATA",
            dataUrl,
            sourceLang: settings.sourceLang,
            readingMode: settings.readingMode,
            pageUrl: location.href
          });
        }
      } else if (info.src.startsWith("data:") || info.src.startsWith("blob:")) {
        const c = document.createElement("canvas");
        c.width = el.naturalWidth || info.width;
        c.height = el.naturalHeight || info.height;
        const ctx = c.getContext("2d");
        ctx.drawImage(el, 0, 0);
        const dataUrl = c.toDataURL("image/png");
        resp = await sendMsg({
          type: "TRANSLATE_IMAGE_DATA",
          dataUrl,
          sourceLang: settings.sourceLang,
          readingMode: settings.readingMode,
          pageUrl: location.href
        });
      } else {
        resp = await sendMsg({
          type: "TRANSLATE_IMAGE_URL",
          imageUrl: info.src,
          sourceLang: settings.sourceLang,
          readingMode: settings.readingMode,
          pageUrl: location.href
        });
      }

      if (resp && resp.ok && resp.result) {
        const current = targetState.get(el) || {};
        targetState.set(el, { ...current, sig, status: "done" });
        createOrUpdateOverlay(el, resp.result);
        const count = (resp.result.bubbles || []).length;
        const ms = resp.result.elapsed_ms || 0;
        updateStatusPill(`UMT: ${count} bubbles (${ms} ms)`, 2400);
      } else {
        targetState.set(el, { sig, status: "error" });
        updateStatusPill(`UMT: ${resp && resp.error ? resp.error : "Server offline"}`, 3200);
      }
    } catch (err) {
      targetState.set(el, { sig, status: "error" });
      updateStatusPill(`UMT error: ${err.message}`, 3200);
    }
  }

  function enqueue(el) {
    if (!isTranslatorActive()) return;
    if (!pendingQueue.includes(el)) {
      pendingQueue.push(el);
    }
    pumpQueue();
  }

  function pumpQueue() {
    if (isScrolling) return;
    while (inFlight < MAX_IN_FLIGHT && pendingQueue.length > 0) {
      const el = pendingQueue.shift();
      if (!el || !document.body.contains(el)) continue;
      inFlight++;
      translateElement(el).finally(() => {
        inFlight--;
        pumpQueue();
      });
    }
  }

  const io = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          enqueue(entry.target);
        }
      }
    },
    { rootMargin: "320px 0px" }
  );

  function observeCandidate(el) {
    if (!el || el.nodeType !== 1) return;
    if (
      (el.classList && (el.classList.contains("umt-bubble-patch") || el.classList.contains("umt-bubble-canvas") || el.classList.contains("umt-overlay-root"))) ||
      (el.closest && el.closest(".umt-overlay-root"))
    ) {
      return;
    }
    if (el.tagName === "IMG") {
      if (el.complete && el.naturalWidth >= MIN_WIDTH && el.naturalHeight >= MIN_HEIGHT) {
        io.observe(el);
      } else {
        el.addEventListener(
          "load",
          () => {
            if (el.naturalWidth >= MIN_WIDTH && el.naturalHeight >= MIN_HEIGHT) {
              io.observe(el);
            }
          },
          { once: true }
        );
      }
    } else if (el.tagName === "CANVAS") {
      io.observe(el);
    } else if (el.tagName === "DIV" || el.tagName === "SECTION") {
      const bg = getComputedStyle(el).backgroundImage;
      if (bg && bg.startsWith("url(")) {
        io.observe(el);
      }
    }
  }

  function scanDocument() {
    document.querySelectorAll("img, canvas").forEach(observeCandidate);
  }

  const mo = new MutationObserver((mutations) => {
    for (const m of mutations) {
      if (m.type === "childList") {
        for (const node of m.addedNodes) {
          if (node.nodeType !== 1) continue;
          observeCandidate(node);
          node.querySelectorAll?.("img, canvas").forEach(observeCandidate);
        }
      } else if (m.type === "attributes" && (m.target.tagName === "IMG" || m.target.tagName === "CANVAS")) {
        observeCandidate(m.target);
      }
    }
  });

  let scrollRaf = 0;
  window.addEventListener("scroll", () => {
    isScrolling = true;
    clearTimeout(scrollSettleTimer);
    scrollSettleTimer = setTimeout(() => {
      isScrolling = false;
      pumpQueue();
    }, 90);

    if (scrollRaf) return;
    scrollRaf = requestAnimationFrame(() => {
      scrollRaf = 0;
      for (const el of activeTargets) {
        const st = targetState.get(el);
        if (st && st.anchorMode !== "parent") {
          positionOverlay(el, st);
        }
      }
    });
  }, { passive: true });

  window.addEventListener("resize", () => {
    for (const el of activeTargets) {
      positionOverlay(el, targetState.get(el));
    }
  }, { passive: true });

  // Safe shortcuts that never conflict with Firefox Alt+T Tools menu: Alt+Shift+T or Alt+Q
  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if ((e.altKey && e.shiftKey && k === "t") || (e.altKey && !e.shiftKey && k === "q")) {
      e.preventDefault();
      overlaysVisible = !overlaysVisible;
      syncVisibility();
      updateStatusPill(overlaysVisible ? "UMT: Translation ON" : "UMT: Raw View (OFF)", 1800);
    } else if (e.altKey && e.shiftKey && k === "r") {
      e.preventDefault();
      document.querySelectorAll("img, canvas").forEach((el) => {
        targetState.delete(el);
        enqueue(el);
      });
    }
  });

  api.runtime.onMessage.addListener((msg) => {
    if (msg.type === "SETTINGS_UPDATED" && msg.settings) {
      settings = { ...settings, ...msg.settings };
      syncVisibility();
      if (isTranslatorActive()) {
        scanDocument();
      }
    } else if (msg.type === "RETRANSLATE_PAGE") {
      document.querySelectorAll("img, canvas").forEach((el) => {
        targetState.delete(el);
        enqueue(el);
      });
    } else if (msg.type === "TOGGLE_OVERLAY") {
      overlaysVisible = !overlaysVisible;
      syncVisibility();
      updateStatusPill(overlaysVisible ? "UMT: Translation ON" : "UMT: Raw View (OFF)", 1800);
    }
  });

  let serverWasOnline = false;
  async function syncServerMasterToggle() {
    const h = await sendMsg({ type: "HEALTH" });
    if (h && h.ok && h.health) {
      const cameBackOnline = !serverWasOnline;
      serverWasOnline = true;
      const next = Boolean(h.health.translator_enabled !== false);
      if (next !== serverMasterEnabled) {
        serverMasterEnabled = next;
        syncVisibility();
        if (serverMasterEnabled) {
          scanDocument();
        }
        updateStatusPill(serverMasterEnabled ? "UMT: Enabled from App" : "UMT: Paused from App", 2000);
      } else if (cameBackOnline && isTranslatorActive()) {
        document.querySelectorAll("img, canvas").forEach((el) => {
          const st = targetState.get(el);
          if (st && st.status === "error") {
            targetState.delete(el);
          }
        });
        scanDocument();
      }
    } else {
      serverWasOnline = false;
    }
  }

  async function init() {
    await injectMangaFonts();
    const res = await sendMsg({ type: "GET_SETTINGS" });
    if (res && res.ok && res.settings) {
      settings = { ...settings, ...res.settings };
    }
    await syncServerMasterToggle();
    scanDocument();
    mo.observe(document.documentElement, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["src", "data-src", "style"]
    });
    setInterval(syncServerMasterToggle, 1000);
  }

  init();
})();
