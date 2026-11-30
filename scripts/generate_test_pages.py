from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)

JP_FONT = r"C:\Windows\Fonts\YuGothB.ttc"
KO_FONT = r"C:\Windows\Fonts\malgunbd.ttf"
ZH_FONT = r"C:\Windows\Fonts\msyhbd.ttc"


def draw_bubble(draw, bbox, text_lines, font, bg=(255, 255, 255), fg=(15, 15, 20), outline=(20, 20, 25), vertical=False):
    x1, y1, x2, y2 = bbox
    draw.ellipse([x1, y1, x2, y2], fill=bg, outline=outline, width=4)
    if vertical:
        # Center vertical columns right-to-left inside the ellipse
        num_cols = len(text_lines)
        col_step = int(font.size * 1.35)
        total_w = (num_cols - 1) * col_step + font.size
        start_x = x1 + ((x2 - x1) + total_w) // 2 - font.size
        col_x = start_x
        for col in text_lines:
            col_h = len(col) * int(font.size * 1.15)
            cy = y1 + max(28, ((y2 - y1) - col_h) // 2)
            for ch in col:
                draw.text((col_x, cy), ch, font=font, fill=fg)
                cy += int(font.size * 1.15)
            col_x -= col_step
    else:
        total_h = len(text_lines) * int(font.size * 1.35)
        cy = y1 + ((y2 - y1) - total_h) // 2
        for line in text_lines:
            bbox_t = draw.textbbox((0, 0), line, font=font)
            tw = bbox_t[2] - bbox_t[0]
            cx = x1 + ((x2 - x1) - tw) // 2
            draw.text((cx, cy), line, font=font, fill=fg)
            cy += int(font.size * 1.35)


def make_manga_jp():
    img = Image.new("RGB", (900, 1280), (242, 242, 245))
    d = ImageDraw.Draw(img)
    # Manga panels
    d.rectangle([30, 30, 870, 610], fill=(225, 228, 236), outline=(20, 20, 25), width=5)
    d.rectangle([30, 640, 870, 1240], fill=(35, 38, 48), outline=(20, 20, 25), width=5)
    f_jp = ImageFont.truetype(JP_FONT, 28)

    # Vertical Japanese speech bubbles (RTL)
    draw_bubble(d, (520, 55, 835, 420), ["お前まさか", "本気で言ってるのか"], f_jp, vertical=True)
    draw_bubble(d, (75, 220, 415, 575), ["ああ、俺はもう", "後戻りできない"], f_jp, vertical=True)
    # Mature/18+ dramatic horizontal line in dark bubble
    draw_bubble(d, (160, 740, 740, 990), ["今夜は絶対に", "逃がさないからな…"], f_jp, bg=(20, 20, 26), fg=(248, 248, 252), outline=(230, 230, 240), vertical=False)
    img.save(OUT / "manga_jp.png")


def make_manhwa_ko():
    # Tall vertical webtoon strip (800 x 2100) to test tiler + Korean OCR
    img = Image.new("RGB", (800, 2100), (250, 250, 252))
    d = ImageDraw.Draw(img)
    d.rectangle([25, 30, 775, 680], fill=(212, 224, 244), outline=(30, 30, 40), width=4)
    d.rectangle([25, 740, 775, 1380], fill=(244, 224, 218), outline=(30, 30, 40), width=4)
    d.rectangle([25, 1440, 775, 2050], fill=(28, 32, 44), outline=(30, 30, 40), width=4)

    f_ko = ImageFont.truetype(KO_FONT, 28)
    draw_bubble(d, (80, 90, 520, 300), ["잠깐만! 거기 멈춰!", "지금 어디 가는 거야?"], f_ko)
    draw_bubble(d, (260, 820, 720, 1040), ["미안하지만", "이건 내 싸움이야."], f_ko)
    draw_bubble(d, (110, 1560, 690, 1810), ["더 이상 참을 수 없어.", "지금 당장 끝내주지!"], f_ko, bg=(255, 255, 255), fg=(15, 15, 20))
    img.save(OUT / "manhwa_ko.png")


def make_manhua_zh():
    img = Image.new("RGB", (900, 1250), (248, 245, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([30, 30, 870, 590], fill=(230, 240, 232), outline=(25, 25, 30), width=4)
    d.rectangle([30, 620, 870, 1210], fill=(242, 232, 244), outline=(25, 25, 30), width=4)

    f_zh = ImageFont.truetype(ZH_FONT, 28)
    draw_bubble(d, (460, 75, 840, 310), ["没想到你竟然", "突破到了这个境界！"], f_zh)
    draw_bubble(d, (70, 310, 440, 530), ["废话少说，", "接招吧！"], f_zh)
    draw_bubble(d, (160, 730, 740, 980), ["今晚谁也别想离开这里！"], f_zh)
    img.save(OUT / "manhua_zh.png")


def make_reader_html():
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Universal Manga Translator - Raw Reader Test</title>
  <style>
    body { margin: 0; background: #14161f; color: #e2e8f0; font-family: system-ui, sans-serif; display: flex; flex-direction: column; align-items: center; gap: 36px; padding: 24px 0 80px; }
    h2 { margin: 8px 0; font-size: 16px; color: #93c5fd; }
    img { max-width: 92vw; height: auto; box-shadow: 0 10px 30px rgba(0,0,0,0.5); display: block; }
  </style>
</head>
<body>
  <h2>1. Raw Japanese Manga (RTL + Vertical + Dark Bubble)</h2>
  <img id="img-jp" src="manga_jp.png" alt="Japanese Manga" />
  <h2>2. Raw Korean Manhwa (Tall Webtoon Strip)</h2>
  <img id="img-ko" src="manhwa_ko.png" alt="Korean Manhwa" />
  <h2>3. Raw Chinese Manhua</h2>
  <img id="img-zh" src="manhua_zh.png" alt="Chinese Manhua" />
</body>
</html>
"""
    (OUT / "reader.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    make_manga_jp()
    make_manhwa_ko()
    make_manhua_zh()
    make_reader_html()
    print("Generated fixtures in", OUT)
