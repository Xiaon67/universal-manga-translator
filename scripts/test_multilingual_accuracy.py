import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import requests

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
SHOTS = ROOT / "tests" / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)


def build_multilingual_panel():
    """Creates a clean multi-language fixture (Japanese, Korean, Chinese, Spanish, French) plus watermark & tiny bubble."""
    im = Image.new("RGB", (960, 1280), (16, 18, 26))
    d = ImageDraw.Draw(im)

    # 1. White narration squares on dark (Korean)
    d.rectangle([60, 50, 420, 290], fill=(255, 255, 255), outline=(10, 10, 12), width=3)
    d.rectangle([280, 230, 680, 480], fill=(255, 255, 255), outline=(10, 10, 12), width=3)

    # 2. Tiny 1-word bubble in spacious white circle (Korean "정말?")
    d.ellipse([700, 60, 910, 250], fill=(255, 255, 255), outline=(10, 10, 12), width=3)

    # 3. Vertical Japanese bubble
    d.ellipse([690, 310, 910, 680], fill=(255, 255, 255), outline=(10, 10, 12), width=3)

    # 4. Chinese bubble
    d.ellipse([60, 540, 460, 740], fill=(255, 255, 255), outline=(10, 10, 12), width=3)

    # 5. Spanish bubble (top/bottom panel)
    d.ellipse([70, 810, 460, 1010], fill=(255, 255, 255), outline=(10, 10, 12), width=3)

    # 6. French bubble
    d.ellipse([510, 810, 900, 1010], fill=(255, 255, 255), outline=(10, 10, 12), width=3)

    # 7. Dark bubble (English/Korean 18+/mature-tone test phrase or idiomatic speech)
    d.ellipse([180, 1060, 780, 1220], fill=(15, 16, 22), outline=(240, 242, 248), width=3)

    # 8. Colorful site watermark badge in bottom-right corner (should be suppressed!)
    d.rectangle([790, 1185, 945, 1255], fill=(92, 46, 38), outline=(220, 180, 90), width=2)

    f_ko = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 24)
    f_ja = ImageFont.truetype(r"C:\Windows\Fonts\msgothic.ttc", 24)
    f_zh = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 24)
    f_lat = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 22)
    f_wm = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 15)

    d.multiline_text((115, 115), "가족 안에서도\n우선순위가\n없었어.", fill=(14, 14, 18), font=f_ko, align="center")
    d.multiline_text((345, 300), "어릴 때 엄마를\n일찍 잃었거든.", fill=(14, 14, 18), font=f_ko, align="center")
    d.text((775, 142), "정말?", fill=(14, 14, 18), font=f_ko)

    # Vertical Japanese columns right-to-left
    col1 = "本当に大丈夫"
    col2 = "なのかな…"
    for idx, ch in enumerate(col1):
        d.text((815, 370 + idx * 32), ch, fill=(14, 14, 18), font=f_ja)
    for idx, ch in enumerate(col2):
        d.text((760, 390 + idx * 32), ch, fill=(14, 14, 18), font=f_ja)

    d.multiline_text((120, 600), "这里的秘密不能被\n任何人发现！", fill=(14, 14, 18), font=f_zh, align="center")
    d.multiline_text((115, 875), "¡No podemos rendirnos\nahora mismo!", fill=(14, 14, 18), font=f_lat, align="center")
    d.multiline_text((555, 875), "C'est vraiment trop\ndangereux ici...", fill=(14, 14, 18), font=f_lat, align="center")
    d.multiline_text((255, 1118), "지금 당장 멈추지 않으면 큰일 나!", fill=(246, 248, 252), font=f_ko, align="center")
    d.text((800, 1210), "NewtoAddress.com", fill=(250, 230, 190), font=f_wm)

    out_path = FIXTURES / "multilingual_eval.png"
    im.save(out_path)
    return out_path


def box_containment(a, b):
    ix1 = max(a["x"], b["x"])
    iy1 = max(a["y"], b["y"])
    ix2 = min(a["x"] + a["w"], b["x"] + b["w"])
    iy2 = min(a["y"] + a["h"], b["y"] + b["h"])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max(1e-6, a["w"] * a["h"])
    ab = max(1e-6, b["w"] * b["h"])
    return inter / min(aa, ab)


def check_page(name, img_path, source_lang="auto", mode="auto"):
    with open(img_path, "rb") as f:
        r = requests.post(
            "http://127.0.0.1:8765/v1/translate-page",
            files={"image": (img_path.name, f, "image/png")},
            data={"source_lang": source_lang, "reading_mode": mode},
            timeout=30,
        )
    r.raise_for_status()
    data = r.json()
    bubbles = data["bubbles"]
    print(f"\n=== {name} ({img_path.name}) -> {len(bubbles)} bubbles in {data['elapsed_ms']}ms ===", flush=True)
    for i, b in enumerate(bubbles):
        print(
            f"  [{i+1}] ({b['x']:.2f},{b['y']:.2f},{b['w']:.2f},{b['h']:.2f}) "
            f"dark={b['is_dark_bg']} script={b['detected_script']} "
            f"orig={b['original_text']!r} -> en={b['translated_text']!r}",
            flush=True,
        )

    # Check 1: Zero overlapping / duplicate bubbles rendered on top of each other
    for i in range(len(bubbles)):
        for j in range(i + 1, len(bubbles)):
            c = box_containment(bubbles[i], bubbles[j])
            if c >= 0.30:
                raise AssertionError(f"Duplicate/overlapping bubbles on {name}: #{i+1} & #{j+1} containment={c:.2f}")

    # Check 2: Zero untranslated Hangul/Kana/Hanzi left inside English outputs
    cjk_re = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u3130-\u318f]")
    for i, b in enumerate(bubbles):
        if cjk_re.search(b["translated_text"]):
            raise AssertionError(f"Residual CJK/Hangul left in bubble #{i+1} on {name}: {b['translated_text']!r}")
        if not b.get("patch_data_url"):
            raise AssertionError(f"Expected transparent-outside text-erasing patch on {name} bubble #{i+1}")

    return data


def main():
    exe = ROOT / "target" / "release" / "universal-manga-translator.exe"
    if not exe.exists():
        raise RuntimeError(f"Missing binary: {exe}")

    eval_img = build_multilingual_panel()
    log_f = open(SHOTS / "eval_server.log", "w", encoding="utf-8")
    srv = subprocess.Popen([str(exe), "--headless"], stdout=log_f, stderr=subprocess.STDOUT)
    try:
        for _ in range(90):
            try:
                if requests.get("http://127.0.0.1:8765/health", timeout=1).ok:
                    break
            except Exception:
                pass
            time.sleep(0.4)
        requests.post("http://127.0.0.1:8765/v1/toggle", json={"enabled": True}, timeout=2).raise_for_status()

        # 1. Multilingual Accuracy Check (KO, JA, ZH, ES, FR + Dark + Watermark exclusion)
        multi = check_page("Multilingual Eval", eval_img, "auto", "manga")
        all_en = " | ".join(b["translated_text"].lower() for b in multi["bubbles"])
        for kw_group in [
            ("mother", "mom"),
            ("really",),
            ("okay", "alright", "fine"),
            ("secret",),
            ("give up", "surrender"),
            ("dangerous",),
            ("stop",),
        ]:
            if not any(kw in all_en for kw in kw_group):
                raise AssertionError(f"Missing expected semantic translation keyword group {kw_group} in: {all_en}")
        if any("newto" in b["translated_text"].lower() for b in multi["bubbles"]):
            raise AssertionError("Site watermark NewtoAddress.com leaked into translated bubbles!")
        if len(multi["bubbles"]) != 8:
            print(f"Warning: expected 8 speech bubbles on multilingual_eval.png, got {len(multi['bubbles'])}")

        # 2. Optional extra local figure-8 page (pass via UMT_EXTRA_IMAGE env var)
        extra_env = os.environ.get("UMT_EXTRA_IMAGE", "").strip()
        if extra_env:
            user_raw = Path(extra_env)
            if user_raw.exists():
                u = check_page("Extra Figure-8", user_raw, "auto", "manhwa")
                assert len(u["bubbles"]) >= 2, f"Expected >= 2 separated bubbles, got {len(u['bubbles'])}"

        # 3. Small text JA / KO / ZH
        small = check_page("Small Text", FIXTURES / "small_text.png", "auto", "manga")
        assert len(small["bubbles"]) == 4, f"Expected 4 small text bubbles, got {len(small['bubbles'])}"

        # 4. White boxes on dark panel + black oval
        wb = check_page("White Box On Dark", FIXTURES / "white_box_on_dark.png", "auto", "manhwa")
        assert len(wb["bubbles"]) == 3, f"Expected 3 bubbles, got {len(wb['bubbles'])}"
        assert sum(1 for b in wb["bubbles"] if b["is_dark_bg"]) == 1, "Expected exactly 1 dark oval and 2 light white boxes"

        print("\nALL MULTILINGUAL ACCURACY & CLEANLINESS CHECKS PASSED!", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log_f.close()


if __name__ == "__main__":
    main()
