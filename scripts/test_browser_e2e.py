import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import requests
import websockets

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
EXT_DIR = ROOT / "extension_dist" / "chromium"
OUT_SHOTS = ROOT / "tests" / "screenshots"
OUT_SHOTS.mkdir(parents=True, exist_ok=True)


def find_edge():
    for p in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]:
        if Path(p).exists():
            return p
    return None


class QuietHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FIXTURES), **kwargs)

    def log_message(self, format, *args):
        pass


async def cdp_call(ws, msg_id, method, params=None):
    await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    while True:
        raw = await ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            if "error" in data:
                raise RuntimeError(f"CDP error {method}: {data['error']}")
            return data.get("result", {})


async def run_cdp_checks(cdp_port: int, page_url: str):
    # Wait for Edge CDP /json/version (browser target) and /json (page target)
    browser_ws = None
    target_ws = None
    for _ in range(40):
        try:
            ver = requests.get(f"http://127.0.0.1:{cdp_port}/json/version", timeout=1).json()
            browser_ws = ver.get("webSocketDebuggerUrl")
            targets = requests.get(f"http://127.0.0.1:{cdp_port}/json", timeout=1).json()
            for t in targets:
                if t.get("type") == "page" and "reader.html" in t.get("url", ""):
                    target_ws = t["webSocketDebuggerUrl"]
                    break
            if browser_ws and target_ws:
                break
        except Exception:
            pass
        await asyncio.sleep(0.3)

    if not browser_ws or not target_ws:
        raise RuntimeError("Could not attach to Edge CDP targets")

    # Load unpacked extension via Chrome DevTools Protocol (Edge/Chrome 137+)
    async with websockets.connect(browser_ws, max_size=10 * 1024 * 1024) as bws:
        ext_res = await cdp_call(bws, 1, "Extensions.loadUnpacked", {"path": str(EXT_DIR)})
        print("Loaded unpacked extension via CDP:", ext_res, flush=True)

    async with websockets.connect(target_ws, max_size=20 * 1024 * 1024) as ws:
        msg_id = 1
        # Reload page so content script injects into reader.html
        msg_id += 1
        await cdp_call(ws, msg_id, "Page.reload", {"ignoreCache": True})
        await asyncio.sleep(1.5)

        async def eval_js(expr):
            nonlocal msg_id
            msg_id += 1
            res = await cdp_call(ws, msg_id, "Runtime.evaluate", {"expression": expr, "returnByValue": True})
            return res.get("result", {}).get("value")

        async def screenshot(name):
            nonlocal msg_id
            msg_id += 1
            res = await cdp_call(ws, msg_id, "Page.captureScreenshot", {"format": "png"})
            out_path = OUT_SHOTS / name
            out_path.write_bytes(base64.b64decode(res["data"]))
            print("Saved screenshot:", out_path)

        # Wait for initial visible page(s) to finish translating
        for _ in range(90):
            cnt = await eval_js("document.querySelectorAll('.umt-bubble-text').length")
            pill = await eval_js("document.querySelector('.umt-status-pill')?.textContent || ''")
            if cnt and int(cnt) >= 3 and "Translating" not in pill:
                print(f"Initial visible bubbles: {cnt} | pill: {pill}", flush=True)
                break
            await asyncio.sleep(0.5)

        await asyncio.sleep(0.6)
        await screenshot("01_manga_jp.png")

        # Scroll down to Korean manhwa strip, Chinese manhua, and Small-Text panels
        for scroll_y, min_total, shot_name in [
            (1550, 6, "02_manhwa_ko.png"),
            (3600, 9, "03_manhua_zh.png"),
            (5400, 12, "04_small_text.png"),
            (6300, 15, "05_bubble_match.png"),
            (7350, 22, "06_multilingual_eval.png"),
        ]:
            await eval_js(f"window.scrollTo(0, {scroll_y})")
            for _ in range(60):
                cnt = await eval_js("document.querySelectorAll('.umt-bubble-text').length")
                pill = await eval_js("document.querySelector('.umt-status-pill')?.textContent || ''")
                if cnt and int(cnt) >= min_total and "Translating" not in pill:
                    break
                await asyncio.sleep(0.5)
            await asyncio.sleep(0.5)
            await screenshot(shot_name)

        # Verify rapid scroll-lock alignment: every .umt-overlay-root rect must match its previousSibling img rect within <= 2.0px
        for fast_y in [350, 1900, 4100, 5200, 0]:
            await eval_js(f"window.scrollTo(0, {fast_y})")
            await asyncio.sleep(0.08)
            drift_json = await eval_js(
                """JSON.stringify(Array.from(document.querySelectorAll('.umt-overlay-root')).map(ov => {
                    const img = ov.previousElementSibling;
                    if (!img || img.tagName !== 'IMG') return { ok: false, reason: 'missing sibling img' };
                    const ir = img.getBoundingClientRect();
                    const or = ov.getBoundingClientRect();
                    return {
                        id: img.id,
                        dx: Math.abs(ir.left - or.left),
                        dy: Math.abs(ir.top - or.top),
                        dw: Math.abs(ir.width - or.width),
                        dh: Math.abs(ir.height - or.height)
                    };
                }))"""
            )
            drifts = json.loads(drift_json or "[]")
            for d in drifts:
                if not d.get("id") or max(d["dx"], d["dy"], d["dw"], d["dh"]) > 2.0:
                    raise RuntimeError(f"Scroll-lock drift exceeded 2px at y={fast_y}: {d}")
        print("Scroll-lock alignment verified across fast scrolls (max drift <= 2.0px).", flush=True)

        # Verify manga lettering font loaded
        font_info = await eval_js(
            """JSON.stringify({
                comicNeueLoaded: document.fonts.check("700 16px 'UMT Comic Neue'"),
                comicNeueRegular: document.fonts.check("400 16px 'UMT Comic Neue'"),
                patrickHandLoaded: document.fonts.check("16px 'UMT Patrick Hand'"),
                loadedCount: Array.from(document.fonts).filter(f => f.status === 'loaded' && f.family.includes('UMT')).length,
                bubbleFont: getComputedStyle(document.querySelector('.umt-bubble-text')).fontFamily
            })"""
        )
        print("Browser font check:", font_info, flush=True)

        # Verify Dark Reader / Force-Dark CSS immunity: inject aggressive site CSS fading all div text to light grey,
        # and confirm `.umt-bubble-canvas` still has crisp solid dark ink pixels (`< 55`) untouched!
        darkreader_check = await eval_js(
            """(() => {
                const st = document.createElement('style');
                st.textContent = 'div, span { color: #d8d8dc !important; }';
                document.head.appendChild(st);
                const cv = document.querySelector('.umt-bubble[data-dark-bg="0"] .umt-bubble-canvas');
                if (!cv) return { ok: false, reason: 'no light bubble canvas' };
                const ctx = cv.getContext('2d');
                const imgData = ctx.getImageData(0, 0, cv.width, cv.height).data;
                let minLum = 255;
                let opaqueInk = 0;
                for (let i = 0; i < imgData.length; i += 4) {
                    if (imgData[i + 3] > 180) {
                        const l = Math.min(imgData[i], imgData[i + 1], imgData[i + 2]);
                        if (l < minLum) minLum = l;
                        if (l < 55) opaqueInk++;
                    }
                }
                st.remove();
                return { ok: opaqueInk > 20 && minLum < 45, minLum, opaqueInk };
            })()"""
        )
        print("Dark-mode immunity check:", darkreader_check, flush=True)
        if not darkreader_check or not darkreader_check.get("ok"):
            raise RuntimeError(f"Dark-mode immunity check failed: {darkreader_check}")

        # Verify Master ON/OFF toggle sync (/v1/toggle -> extension polling)
        r_off = requests.post("http://127.0.0.1:8765/v1/toggle", json={"enabled": False}, timeout=2)
        r_off.raise_for_status()
        hidden_ok = False
        for _ in range(25):
            await asyncio.sleep(0.3)
            all_hidden = await eval_js(
                "Array.from(document.querySelectorAll('.umt-overlay-root')).every(o => o.classList.contains('umt-hidden'))"
            )
            if all_hidden:
                hidden_ok = True
                break
        if not hidden_ok:
            raise RuntimeError("Master toggle OFF did not hide browser overlays cleanly")
        r_on = requests.post("http://127.0.0.1:8765/v1/toggle", json={"enabled": True}, timeout=2)
        r_on.raise_for_status()
        shown_ok = False
        for _ in range(25):
            await asyncio.sleep(0.3)
            all_shown = await eval_js(
                "Array.from(document.querySelectorAll('.umt-overlay-root')).every(o => !o.classList.contains('umt-hidden'))"
            )
            if all_shown:
                shown_ok = True
                break
        if not shown_ok:
            raise RuntimeError("Master toggle ON did not restore browser overlays cleanly")
        print("Master ON/OFF sync (/v1/toggle) verified cleanly.", flush=True)

        # Scroll back to top briefly to ensure 01_manga_jp is also captured if it finished concurrently
        await eval_js("window.scrollTo(0, 0)")
        await asyncio.sleep(0.4)
        await screenshot("01_manga_jp.png")

        bubbles_json = await eval_js(
            """JSON.stringify(Array.from(document.querySelectorAll('.umt-bubble')).map(b => ({
                text: b.querySelector('.umt-bubble-text')?.textContent || '',
                orig: b.querySelector('.umt-orig-tip')?.textContent || '',
                rect: b.getBoundingClientRect().toJSON()
            })))"""
        )
        bubbles = json.loads(bubbles_json or "[]")
        print(f"Total rendered browser bubbles: {len(bubbles)}")
        for i, b in enumerate(bubbles):
            print(f"  [{i+1}] orig={b['orig']!r} -> en={b['text']!r}")
        return bubbles


def main():
    edge = find_edge()
    if not edge:
        raise RuntimeError("Microsoft Edge not found")

    exe = ROOT / "target" / "release" / "universal-manga-translator.exe"
    if not exe.exists():
        raise RuntimeError(f"Missing release binary: {exe}")

    # Extract extension
    subprocess.run([str(exe), "--extract-extension"], check=True)

    # Start local static HTTP server for reader.html + raw images
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    http_port = httpd.server_address[1]
    t_http = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_http.start()
    reader_url = f"http://127.0.0.1:{http_port}/reader.html"

    # Start translation server headless (write logs to file so stdout pipe never blocks)
    srv_log_path = OUT_SHOTS / "server.log"
    srv_log_f = open(srv_log_path, "w", encoding="utf-8")
    srv_proc = subprocess.Popen([str(exe), "--headless"], stdout=srv_log_f, stderr=subprocess.STDOUT)
    edge_proc = None
    try:
        ready = False
        for _ in range(120):
            try:
                r = requests.get("http://127.0.0.1:8765/health", timeout=1)
                if r.ok:
                    print("Server health:", r.json(), flush=True)
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("Translation server did not become ready in time")

        requests.post("http://127.0.0.1:8765/v1/toggle", json={"enabled": True}, timeout=2).raise_for_status()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_prof:
            cdp_port = 9229
            edge_proc = subprocess.Popen(
                [
                    edge,
                    "--enable-unsafe-extension-debugging",
                    f"--user-data-dir={tmp_prof}",
                    f"--remote-debugging-port={cdp_port}",
                    "--window-size=1100,900",
                    "--no-first-run",
                    "--no-default-browser-check",
                    reader_url,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            bubbles = asyncio.run(run_cdp_checks(cdp_port, reader_url))

            # Check GPU VRAM during active inference
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            print("GPU memory (used, total MiB):", smi, flush=True)
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            print("GPU compute apps:\n" + apps, flush=True)

            if len(bubbles) < 12:
                raise RuntimeError(f"Expected >= 12 translated bubbles in browser, got {len(bubbles)}")
    finally:
        if edge_proc:
            edge_proc.terminate()
            try:
                edge_proc.wait(timeout=5)
            except Exception:
                edge_proc.kill()
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=5)
        except Exception:
            srv_proc.kill()
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        srv_log_f.close()
        httpd.shutdown()


if __name__ == "__main__":
    main()
