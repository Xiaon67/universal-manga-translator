import base64
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import requests

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
SHOTS = ROOT / "tests" / "screenshots" / "chapters"
SHOTS.mkdir(parents=True, exist_ok=True)
EXT_FF = ROOT / "extension_dist" / "firefox"

FOREIGN_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u3131-\u318e\u1100-\u11ff]")


def build_synthetic_title_page(out_path: Path) -> Path:
    im = Image.new("RGB", (625, 922), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f_credit = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 22)
    f_title = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 86)
    f_ep = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 26)
    for idx, ch in enumerate(["글", "그", "림", "자", "중"]):
        d.text((352, 42 + idx * 34), ch, fill=(32, 32, 36), font=f_credit)
    for idx, (cx, cy, ch) in enumerate([(180, 35, "지"), (155, 190, "우"), (255, 315, "의"), (170, 470, "주"), (260, 625, "인")]):
        d.text((cx, cy), ch, fill=(28, 28, 34), font=f_title)
    d.text((232, 868), "-1화-", fill=(30, 30, 34), font=f_ep)
    im.save(out_path)
    return out_path


def build_synthetic_glow_page(out_path: Path) -> Path:
    im = Image.new("RGB", (875, 717), (58, 58, 62))
    px = im.load()
    for y in range(717):
        v = min(230, 36 + int(y * 0.28))
        for x in range(875):
            px[x, y] = (v, v, v + 2)
    d = ImageDraw.Draw(im)
    d.line([(50, 420), (820, 290)], fill=(120, 120, 125), width=4)
    d.line([(200, 180), (480, 680)], fill=(120, 120, 125), width=4)
    glow = Image.new("RGBA", (875, 717), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    f_ko = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 44)
    gd.multiline_text((285, 250), "그런 날들 중\n하나일 테지...", fill=(255, 255, 255, 235), font=f_ko, align="center", stroke_width=8, stroke_fill=(255, 255, 255, 220))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=9))
    im = Image.alpha_composite(im.convert("RGBA"), glow).convert("RGB")
    td = ImageDraw.Draw(im)
    td.multiline_text((285, 250), "그런 날들 중\n하나일 테지...", fill=(10, 10, 12), font=f_ko, align="center")
    im.save(out_path)
    return out_path


def build_synthetic_fig8_page(out_path: Path) -> Path:
    im = Image.new("RGB", (780, 720), (24, 24, 30))
    d = ImageDraw.Draw(im)
    d.ellipse([210, 60, 460, 280], fill=(255, 255, 255), outline=(14, 14, 18), width=3)
    d.ellipse([330, 235, 595, 455], fill=(255, 255, 255), outline=(14, 14, 18), width=3)
    d.ellipse([395, 425, 650, 665], fill=(255, 255, 255), outline=(14, 14, 18), width=3)
    f_ko = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 22)
    d.multiline_text((255, 130), "그래서 이\n모양이지만.", fill=(12, 12, 16), font=f_ko, align="center")
    d.multiline_text((365, 310), "스스로도 진짜\n이해가 안 되는데", fill=(12, 12, 16), font=f_ko, align="center")
    d.multiline_text((440, 505), "생각보다\n잘 고쳐지지도\n않아...ㅋㅋ", fill=(12, 12, 16), font=f_ko, align="center")
    im.save(out_path)
    return out_path


def resolve_input_page(env_key: str, builder_fn, out_path: Path) -> Path:
    override = os.environ.get(env_key, "").strip()
    if override and Path(override).exists():
        shutil.copy2(override, out_path)
        return out_path
    return builder_fn(out_path)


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
        super().__init__(*args, directory=str(ROOT), **kwargs)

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
        self.sock.sendall(f"{len(payload)}:".encode("ascii") + payload)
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


def build_product_chapter_page() -> Path:
    im = Image.new("RGB", (820, 620), (240, 240, 244))
    d = ImageDraw.Draw(im)
    d.ellipse([90, 60, 730, 310], fill=(255, 255, 255), outline=(15, 15, 18), width=3)
    d.ellipse([140, 360, 680, 560], fill=(255, 255, 255), outline=(15, 15, 18), width=3)
    f_ko = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 28)
    d.multiline_text((195, 145), "X체인지 제품 한 팩만\n주시겠어요?", fill=(14, 14, 18), font=f_ko, align="center")
    d.multiline_text((230, 425), "네, 바로 포장해 드릴게요!", fill=(14, 14, 18), font=f_ko, align="center")
    out = FIXTURES / "ch1_store_loanword.png"
    im.save(out)
    return out


def prepare_chapter_html(ch_dir: Path) -> tuple[dict[str, tuple[str, list[str]]], Path, Path]:
    title_page = resolve_input_page("UMT_RAW_TITLE", build_synthetic_title_page, ch_dir / "ch1_title.png")
    glow_page = resolve_input_page("UMT_RAW_GLOW", build_synthetic_glow_page, ch_dir / "ch1_glow.png")
    shutil.copy2(build_product_chapter_page(), ch_dir / "ch1_store.png")
    resolve_input_page("UMT_RAW_FIG8", build_synthetic_fig8_page, ch_dir / "ch2_fig8.png")
    shutil.copy2(FIXTURES / "white_box_on_dark.png", ch_dir / "ch2_darkboxes.png")
    shutil.copy2(FIXTURES / "manhwa_ko.png", ch_dir / "ch2_dialogue.png")
    shutil.copy2(FIXTURES / "manga_jp.png", ch_dir / "ch3_manga_jp.png")
    shutil.copy2(FIXTURES / "small_text.png", ch_dir / "ch3_small.png")
    shutil.copy2(FIXTURES / "manhua_zh.png", ch_dir / "ch4_manhua_zh.png")
    shutil.copy2(FIXTURES / "multilingual_eval.png", ch_dir / "ch5_mixed.png")

    chapters = {
        "chapter1": (
            "Chapter 1: Vertical Title, Glow Narration & Loanword Storefront",
            [
                f'<img id="p1" src="{title_page.name}">',
                f'<img id="p2" src="{glow_page.name}">',
                '<img id="p3" src="ch1_store.png">',
            ],
        ),
        "chapter2": (
            "Chapter 2: Korean Manhwa Drama, Figure-8 & White Narration",
            [
                '<img id="p1" src="ch2_fig8.png">',
                '<img id="p2" src="ch2_darkboxes.png">',
                '<img id="p3" src="ch2_dialogue.png">',
            ],
        ),
        "chapter3": (
            "Chapter 3: Japanese Manga RTL, Vertical & Small Print",
            [
                '<img id="p1" src="ch3_manga_jp.png">',
                '<img id="p2" src="ch3_small.png">',
            ],
        ),
        "chapter4": (
            "Chapter 4: Chinese Manhua Action & Glow Floating Speech",
            [
                '<img id="p1" src="ch4_manhua_zh.png">',
                f'<img id="p2" src="{glow_page.name}">',
            ],
        ),
        "chapter5": (
            "Chapter 5: Multilingual Mixed + <picture> + Dark Mode",
            [
                '<picture><img id="p1" src="ch5_mixed.png"></picture>',
            ],
        ),
    }

    for cid, (title, tags) in chapters.items():
        html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ background: #14161e; color: #eee; margin: 0; padding: 24px 0; font-family: sans-serif; display: flex; flex-direction: column; align-items: center; gap: 28px; }}
  img {{ display: block; max-width: 920px; width: auto; height: auto; box-shadow: 0 12px 30px rgba(0,0,0,.5); }}
</style>
</head>
<body>
  <h2>{title}</h2>
  {"".join(tags)}
</body>
</html>"""
        (ch_dir / f"{cid}.html").write_text(html, encoding="utf-8")

    return chapters, title_page, glow_page


def check_foreign_leak(text: str) -> list[str]:
    return FOREIGN_RE.findall(text or "")


def main():
    firefox = find_firefox()
    if not firefox:
        raise RuntimeError("Firefox not found")

    ch_dir = FIXTURES / "chapters_5"
    ch_dir.mkdir(parents=True, exist_ok=True)
    chapters, title_page, glow_page = prepare_chapter_html(ch_dir)

    exe = ROOT / "target" / "release" / "universal-manga-translator.exe"
    subprocess.run([str(exe), "--extract-extension"], check=True)

    # First verify glow patch cleanup in API response explicitly
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    srv_log = (ROOT / "tests" / "screenshots" / "chapters" / "server.log").open("w", encoding="utf-8")
    srv = subprocess.Popen(
        [str(exe), "--headless"],
        cwd=str(ROOT),
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    ff_proc = None
    tmp_profile = tempfile.mkdtemp(prefix="umt_5ch_ff_")
    mport = 2831

    try:
        Path(tmp_profile, "prefs.js").write_text(
            f'user_pref("marionette.port", {mport});\n'
            'user_pref("browser.shell.checkDefaultBrowser", false);\n'
            'user_pref("browser.startup.homepage_override.mstone", "ignore");\n',
            encoding="utf-8",
        )

        for _ in range(90):
            try:
                if requests.get("http://127.0.0.1:8765/health", timeout=1).json().get("ok"):
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Backend did not start")

        # Direct API audit on glow panel (must have patch_data_url erasing Korean strokes!)
        with open(glow_page, "rb") as f:
            glow_res = requests.post(
                "http://127.0.0.1:8765/v1/translate-page",
                files={"image": (glow_page.name, f, "image/png")},
                data={"source_lang": "auto", "reading_mode": "manhwa"},
                timeout=30,
            ).json()
        print("\n[API Audit] Glow panel:", json.dumps(glow_res["bubbles"][0] | {"patch_data_url": f"len={len(glow_res['bubbles'][0].get('patch_data_url') or '')}"}, ensure_ascii=False))
        if not glow_res["bubbles"] or not glow_res["bubbles"][0].get("patch_data_url"):
            raise RuntimeError("Glow panel must generate selective stroke erase patch_data_url!")

        # Direct API audit on vertical title page
        with open(title_page, "rb") as f:
            title_res = requests.post(
                "http://127.0.0.1:8765/v1/translate-page",
                files={"image": (title_page.name, f, "image/png")},
                data={"source_lang": "auto", "reading_mode": "manhwa"},
                timeout=30,
            ).json()
        print("\n[API Audit] Title page bubbles:")
        for b in title_res["bubbles"]:
            print(f"  ({b['x']:.2f},{b['y']:.2f},{b['w']:.2f},{b['h']:.2f}) [{b['detected_script']}] {b['original_text']!r} -> {b['translated_text']!r}")
            leaks = check_foreign_leak(b["translated_text"])
            if leaks:
                raise RuntimeError(f"Foreign script leaked in title translation: {b['translated_text']!r} ({leaks})")

        ff_proc = subprocess.Popen(
            [firefox, "-marionette", "-no-remote", "-profile", tmp_profile, "about:blank"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        client = None
        for _ in range(60):
            try:
                client = MarionetteClient("127.0.0.1", mport)
                break
            except Exception:
                time.sleep(0.3)
        if not client:
            raise RuntimeError("Firefox Marionette failed to open")

        try:
            client.cmd("WebDriver:NewSession", {"capabilities": {"moz:firefoxOptions": {}}})
            time.sleep(0.8)
            raw_h = client.cmd("WebDriver:GetWindowHandles", {})
            handles = (raw_h.get("value") if isinstance(raw_h, dict) else raw_h) or []
            if handles:
                client.cmd("WebDriver:SwitchToWindow", {"handle": handles[0]})
            client.cmd("Addon:Install", {"path": str(EXT_FF), "temporary": True})

            summary = {}
            for cid, (title, tags) in chapters.items():
                url = f"http://127.0.0.1:{port}/tests/fixtures/chapters_5/{cid}.html"
                client.cmd("WebDriver:Navigate", {"url": url})
                time.sleep(1.2)

                # Scroll stepwise across every image in chapter to ensure all pages trigger IntersectionObserver
                doc_h = client.eval_js("return document.body.scrollHeight;") or 2000
                for sy in range(0, int(doc_h) + 1, 600):
                    client.eval_js(f"window.scrollTo(0, {sy}); return true;")
                    time.sleep(0.45)
                client.eval_js("window.scrollTo(0, 0); return true;")

                # Wait until all images have finished translating (`pill` not "Translating") and min bubbles rendered
                for _ in range(90):
                    st = client.eval_js(
                        """return {
                            overlays: document.querySelectorAll('.umt-overlay-root').length,
                            bubbles: Array.from(document.querySelectorAll('.umt-bubble-text')).map(e => e.textContent),
                            emptyCanvases: Array.from(document.querySelectorAll('.umt-bubble-canvas')).filter(c => c.width <= 0 || c.height <= 0).length,
                            pill: document.querySelector('.umt-status-pill')?.textContent || ''
                        };"""
                    )
                    if st and st["overlays"] >= len(tags) and "Translating" not in st["pill"]:
                        break
                    time.sleep(0.5)
                else:
                    raise RuntimeError(f"{cid} timed out waiting for translations: {st}")

                if st["emptyCanvases"] > 0:
                    raise RuntimeError(f"{cid} had {st['emptyCanvases']} empty canvases")

                for txt in st["bubbles"]:
                    leaks = check_foreign_leak(txt)
                    if leaks:
                        raise RuntimeError(f"{cid} leaked foreign chars {leaks} in bubble: {txt!r}")

                # Scroll-lock alignment check across chapter
                drifts = client.eval_js(
                    """return Array.from(document.querySelectorAll('.umt-overlay-root')).map(ov => {
                        let target = ov.previousElementSibling;
                        if (target && target.tagName === 'PICTURE') target = target.querySelector('img');
                        if (!target) return 999;
                        const ir = target.getBoundingClientRect();
                        const or = ov.getBoundingClientRect();
                        return Math.max(Math.abs(ir.left-or.left), Math.abs(ir.top-or.top), Math.abs(ir.width-or.width), Math.abs(ir.height-or.height));
                    });"""
                )
                if max(drifts or [0]) > 2.0:
                    raise RuntimeError(f"{cid} overlay drift > 2px: {drifts}")

                # Save screenshots at y=0 and lower page positions so we visually inspect every chapter
                shot_top = client.cmd("WebDriver:TakeScreenshot", {"full": False})
                (SHOTS / f"{cid}_top.png").write_bytes(base64.b64decode(shot_top["value"]))
                if doc_h > 1000:
                    client.eval_js("window.scrollTo(0, 920); return true;")
                    time.sleep(0.35)
                    shot_mid = client.cmd("WebDriver:TakeScreenshot", {"full": False})
                    (SHOTS / f"{cid}_mid.png").write_bytes(base64.b64decode(shot_mid["value"]))

                summary[cid] = st["bubbles"]
                print(f"\n=== {title} ({len(st['bubbles'])} bubbles) ===", flush=True)
                for idx, btxt in enumerate(st["bubbles"], 1):
                    print(f"  [{idx}] {btxt}", flush=True)

            print("\nALL 5 CHAPTERS PASSED ZERO-LEAK & ALIGNMENT VERIFICATION!", flush=True)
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
        srv_log.close()
        shutil.rmtree(tmp_profile, ignore_errors=True)


if __name__ == "__main__":
    main()
