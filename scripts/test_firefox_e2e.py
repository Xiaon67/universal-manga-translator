import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
EXT_DIR = ROOT / "extension_dist" / "firefox"
OUT_SHOTS = ROOT / "tests" / "screenshots"
OUT_SHOTS.mkdir(parents=True, exist_ok=True)


def find_firefox():
    for p in [
        r"C:\Program Files\Mozilla Firefox\firefox.exe",
        r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
    ]:
        if Path(p).exists():
            return p
    return shutil.which("firefox")


class QuietHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FIXTURES), **kwargs)

    def log_message(self, format, *args):
        pass


class MarionetteClient:
    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=15)
        self.msg_id = 0
        self.greeting = self._recv()

    def _recv(self):
        hdr = bytearray()
        while True:
            b = self.sock.recv(1)
            if not b:
                raise RuntimeError("Marionette socket closed while reading length")
            if b == b":":
                break
            hdr.extend(b)
        length = int(hdr.decode("ascii"))
        buf = bytearray()
        while len(buf) < length:
            chunk = self.sock.recv(length - len(buf))
            if not chunk:
                raise RuntimeError("Marionette socket closed mid-packet")
            buf.extend(chunk)
        return json.loads(buf.decode("utf-8"))

    def cmd(self, name: str, params: dict | None = None):
        self.msg_id += 1
        payload = json.dumps([0, self.msg_id, name, params or {}]).encode("utf-8")
        frame = f"{len(payload)}:".encode("ascii") + payload
        self.sock.sendall(frame)
        while True:
            pkt = self._recv()
            if isinstance(pkt, list) and len(pkt) >= 4 and pkt[0] == 1 and pkt[1] == self.msg_id:
                err, res = pkt[2], pkt[3]
                if err is not None:
                    raise RuntimeError(f"Marionette {name} failed: {err}")
                return res

    def eval_js(self, script: str):
        res = self.cmd("WebDriver:ExecuteScript", {"script": script, "args": []})
        return res.get("value") if isinstance(res, dict) else res

    def close(self):
        try:
            self.cmd("WebDriver:DeleteSession", {})
        except Exception:
            pass
        self.sock.close()


def main():
    firefox = find_firefox()
    if not firefox:
        print("Firefox executable not found; failing.", file=sys.stderr)
        sys.exit(1)

    exe = ROOT / "target" / "release" / "universal-manga-translator.exe"
    if not exe.exists():
        raise FileNotFoundError(f"Missing release binary: {exe}")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    page_url = f"http://127.0.0.1:{port}/reader.html"

    # Extract latest Firefox extension assets before booting
    subprocess.run([str(exe), "--extract-extension"], check=True)

    srv = subprocess.Popen(
        [str(exe), "--headless"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    ff_proc = None
    tmp_profile = tempfile.mkdtemp(prefix="umt_ff_e2e_")
    marionette_port = 2829

    try:
        # Write isolated profile prefs so Marionette uses port 2829 cleanly without touching user Firefox
        Path(tmp_profile, "prefs.js").write_text(
            f'user_pref("marionette.port", {marionette_port});\n'
            'user_pref("browser.shell.checkDefaultBrowser", false);\n'
            'user_pref("browser.startup.homepage_override.mstone", "ignore");\n'
            'user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);\n',
            encoding="utf-8",
        )

        # Wait for backend server health
        for _ in range(90):
            if srv.poll() is not None:
                out = srv.stdout.read() if srv.stdout else ""
                raise RuntimeError(f"UMT server exited prematurely:\n{out}")
            try:
                r = requests.get("http://127.0.0.1:8765/health", timeout=1)
                if r.status_code == 200 and r.json().get("ok"):
                    print("Backend healthy:", r.json(), flush=True)
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("UMT server did not become healthy in time")

        ff_proc = subprocess.Popen(
            [
                firefox,
                "-marionette",
                "-no-remote",
                "-profile",
                tmp_profile,
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        client = None
        for _ in range(60):
            try:
                client = MarionetteClient("127.0.0.1", marionette_port)
                break
            except Exception:
                time.sleep(0.3)
        if not client:
            raise RuntimeError(f"Firefox Marionette port {marionette_port} did not open")

        try:
            client.cmd("WebDriver:NewSession", {"capabilities": {"moz:firefoxOptions": {}}})
            addon_res = client.cmd("Addon:Install", {"path": str(EXT_DIR), "temporary": True})
            print("Firefox installed temporary addon:", addon_res, flush=True)

            client.cmd("WebDriver:Navigate", {"url": page_url})
            time.sleep(1.5)

            # Wait for initial JP visible page bubbles to translate
            for _ in range(90):
                st = client.eval_js(
                    """return {
                        cnt: document.querySelectorAll('.umt-bubble-text').length,
                        pill: document.querySelector('.umt-status-pill')?.textContent || '',
                        hasLoadedFlag: Boolean(window.__UMT_LOADED__)
                    };"""
                )
                if st and st.get("cnt", 0) >= 3 and "Translating" not in (st.get("pill") or ""):
                    print("Firefox initial JP bubbles:", st, flush=True)
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("Firefox never rendered initial manga bubbles!")

            time.sleep(0.6)
            shot1 = client.cmd("WebDriver:TakeScreenshot", {"full": False})
            (OUT_SHOTS / "firefox_01_manga_jp.png").write_bytes(base64.b64decode(shot1["value"]))

            # Scroll through KO, ZH, Small-Text, Dark/Light & Mixed Multilingual pages
            for scroll_y, min_total, shot_name in [
                (1550, 6, "firefox_02_manhwa_ko.png"),
                (3600, 9, "firefox_03_manhua_zh.png"),
                (5400, 12, "firefox_04_small_text.png"),
                (6300, 15, "firefox_05_bubble_match.png"),
                (7350, 22, "firefox_06_multilingual_eval.png"),
            ]:
                client.eval_js(f"window.scrollTo(0, {scroll_y}); return true;")
                for _ in range(60):
                    st = client.eval_js(
                        """return {
                            cnt: document.querySelectorAll('.umt-bubble-text').length,
                            pill: document.querySelector('.umt-status-pill')?.textContent || ''
                        };"""
                    )
                    if st and st.get("cnt", 0) >= min_total and "Translating" not in (st.get("pill") or ""):
                        break
                    time.sleep(0.5)
                time.sleep(0.5)
                shot = client.cmd("WebDriver:TakeScreenshot", {"full": False})
                (OUT_SHOTS / shot_name).write_bytes(base64.b64decode(shot["value"]))

            # Check font loading, canvas non-empty Ink across ALL bubbles, DarkReader CSS immunity, and scroll lock
            audit = client.eval_js(
                """
                const st = document.createElement('style');
                st.textContent = 'div, span { color: #d8d8dc !important; }';
                document.head.appendChild(st);
                const bubbles = Array.from(document.querySelectorAll('.umt-bubble'));
                let emptyCanvases = 0;
                for (const b of bubbles) {
                    const cv = b.querySelector('.umt-bubble-canvas');
                    if (!cv || cv.width <= 0 || cv.height <= 0) {
                        emptyCanvases++;
                    }
                }
                const lightCv = document.querySelector('.umt-bubble[data-dark-bg="0"] .umt-bubble-canvas');
                let minLum = 255, opaqueInk = 0;
                if (lightCv) {
                    const d = lightCv.getContext('2d').getImageData(0, 0, lightCv.width, lightCv.height).data;
                    for (let i = 0; i < d.length; i += 4) {
                        if (d[i + 3] > 180) {
                            const l = Math.min(d[i], d[i + 1], d[i + 2]);
                            if (l < minLum) minLum = l;
                            if (l < 55) opaqueInk++;
                        }
                    }
                }
                st.remove();
                const drifts = Array.from(document.querySelectorAll('.umt-overlay-root')).map(ov => {
                    const img = ov.previousElementSibling;
                    if (!img || img.tagName !== 'IMG') return 999;
                    const ir = img.getBoundingClientRect();
                    const or = ov.getBoundingClientRect();
                    return Math.max(
                        Math.abs(ir.left - or.left),
                        Math.abs(ir.top - or.top),
                        Math.abs(ir.width - or.width),
                        Math.abs(ir.height - or.height)
                    );
                });
                return {
                    totalBubbles: bubbles.length,
                    emptyCanvases,
                    darkModeMinLum: minLum,
                    darkModeOpaqueInk: opaqueInk,
                    comicNeueLoaded: document.fonts.check("700 16px 'UMT Comic Neue'"),
                    patrickHandLoaded: document.fonts.check("16px 'UMT Patrick Hand'"),
                    fontStyleTagLen: (document.getElementById('umt-font-faces')?.textContent || '').length,
                    fontsList: Array.from(document.fonts).map(f => `${f.family}:${f.weight}:${f.status}`),
                    bubbleFont: getComputedStyle(document.querySelector('.umt-bubble-text') || document.body).fontFamily,
                    maxDriftPx: drifts.length ? Math.max(...drifts) : 0
                };
                """
            )
            print("Firefox audit:", audit, flush=True)
            if audit["totalBubbles"] < 22:
                raise RuntimeError(f"Expected >= 22 bubbles in Firefox, got {audit['totalBubbles']}")
            if audit["emptyCanvases"] > 0:
                raise RuntimeError(f"Firefox had {audit['emptyCanvases']} empty canvases!")
            if audit["darkModeOpaqueInk"] <= 20 or audit["darkModeMinLum"] >= 45:
                raise RuntimeError(f"Firefox DarkReader immunity check failed: {audit}")
            if not audit["comicNeueLoaded"]:
                raise RuntimeError(f"Firefox UMT Comic Neue font failed to load: {audit}")
            if audit["maxDriftPx"] > 2.0:
                raise RuntimeError(f"Firefox scroll-lock drift exceeded 2.0px: {audit['maxDriftPx']}")

            # Verify Master Toggle OFF/ON in Firefox
            requests.post("http://127.0.0.1:8765/v1/toggle", json={"enabled": False}, timeout=2).raise_for_status()
            for _ in range(25):
                time.sleep(0.3)
                hidden = client.eval_js("return Array.from(document.querySelectorAll('.umt-overlay-root')).every(o => o.classList.contains('umt-hidden'));")
                if hidden:
                    break
            else:
                raise RuntimeError("Firefox master toggle OFF did not hide overlays")

            requests.post("http://127.0.0.1:8765/v1/toggle", json={"enabled": True}, timeout=2).raise_for_status()
            for _ in range(25):
                time.sleep(0.3)
                shown = client.eval_js("return Array.from(document.querySelectorAll('.umt-overlay-root')).every(o => !o.classList.contains('umt-hidden'));")
                if shown:
                    break
            else:
                raise RuntimeError("Firefox master toggle ON did not restore overlays")

            print("ALL FIREFOX E2E CHECKS PASSED!", flush=True)
        finally:
            client.close()
    finally:
        if ff_proc and ff_proc.poll() is None:
            ff_proc.terminate()
            try:
                ff_proc.wait(timeout=5)
            except Exception:
                ff_proc.kill()
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=6)
            except Exception:
                srv.kill()
        httpd.shutdown()
        shutil.rmtree(tmp_profile, ignore_errors=True)


if __name__ == "__main__":
    main()
