# Universal Manga Translator

An offline, real-time (< 2 GB VRAM) desktop translator and cross-browser WebExtension (**Firefox MV3** & **Chromium MV3**) for raw manga, manhwa, manhua, and comics (**Japanese, Korean, Chinese, Spanish, French → English**), built with **Rust**, **ONNX Runtime (DirectML GPU)**, **llama.cpp (CUDA13)**, and **Rune Material You UI**.

## Features

- **Low-VRAM Offline Inference (< 2.2 GB VRAM)**:
  - **Text & Bubble Detection**: `comic-text-detector.onnx` via DirectML GPU + figure-8 overlapping bubble splitting (`split_figure8_bubbles`) + unboxed vertical title merging.
  - **Multilingual OCR**: `PP-OCRv5` (Chinese/Japanese, Korean, Latin/English), `PP-OCRv3` DBNet small-text detection, and `manga-ocr` INT8 vertical Japanese specialist, with contrast-aware line splitting for glow/gradient captions and vertical Hangul glyph stitching for stacked manhwa credits.
  - **Fast GPU Translation & Standalone Vision**: Managed `llama-server.exe` (`--parallel 3`, `q8_0` KV cache) with curated presets (`HY-MT1.5-1.8B-abliterated`, `HY-MT3-1.8B`, **uncensored `LFM3-Omni-2B-Abliterated` standalone via `--mmproj`**, and optional LM Studio external mode) plus 1-click **Fetch** Hugging Face downloader (auto-converts `/blob/` links, picks best quantization from repo URLs, and auto-discovers/downloads matching `mmproj-*.gguf` projectors).
- **Surgical Text-Only Inpainting**: Preserves original speech bubble shapes, tails, halftone shading, dark-mode bubbles, and glowing floating artwork (`alpha = 0` outside the dilated foreign glyph mask).
- **Dark-Mode Immune HiDPI Browser Overlay**:
  - Renders translated comic typography (`Comic Neue`, `Patrick Hand`, `Bangers`) onto `<canvas>` overlays while preserving selectable text accessibility and zero CSS color overrides from browser dark-mode extensions (e.g. Dark Reader).
  - Parent-anchored scroll locking (`<= 2 px` drift at any scroll speed).
- **1-Click Cross-Browser Extension Injector**: Extracts and installs directly into **Firefox** (via Marionette `Addon:Install`), **Microsoft Edge**, and **Google Chrome**, with a custom install/model storage folder picker and desktop Master ON/OFF switch (`Alt+Shift+T` / `Alt+Q` browser toggle).

## Architecture

- [`src/app.rs`](src/app.rs) & [`src/theme_m3.rs`](src/theme_m3.rs) — Rune GPU-rendered Material You desktop UI, telemetry, model manager, and server lifecycle supervisor (`win_job::JobGuard` guarantees child cleanup).
- [`src/server.rs`](src/server.rs) — Axum HTTP API (`/health`, `/v1/translate-page`, `/v1/config`, `/v1/toggle`) supervising managed `llama-server.exe`.
- [`src/pipeline/`](src/pipeline) — Tiling (`tiler.rs`), bubble detection (`detector.rs`), multilingual OCR (`ocr.rs`), selective stroke erasure (`inpainter.rs`), and batched translation (`translator.rs`).
- [`src/downloader.rs`](src/downloader.rs) & [`src/browser_installer.rs`](src/browser_installer.rs) — On-demand ONNX/GGUF asset downloader and cross-browser extension extractor/injector.
- [`extension/`](extension) — Shared Firefox MV3 (`manifest.firefox.json`) and Chromium MV3 (`manifest.json`) WebExtension source (`content.js`, `background.js`, `popup.js`, `overlay.css`).

## Prerequisites & Building

- **Rust** toolchain (`edition = 2024`, stable MSVC on Windows recommended)
- **Git** with submodules (`anomalyco/rune` UI framework in `vendor/rune`)
- **NVIDIA / DirectML-capable GPU** (4 GB+ VRAM recommended) and/or CPU fallback

```powershell
# Clone repository including the Rune UI submodule
git clone --recursive https://github.com/Xiaon67/universal-manga-translator.git
cd universal-manga-translator

# Build release binary (Windows resource & app icon embedded via build.rs)
cargo build --release
```

## Quick Start

1. Launch the desktop app:
   ```powershell
   .\target\release\universal-manga-translator.exe
   ```
   On first run, select your preferred model/runtime folder and download the ONNX + GGUF models automatically, or use CLI flags:
   ```powershell
   .\target\release\universal-manga-translator.exe --download-default
   .\target\release\universal-manga-translator.exe --extract-extension
   ```
2. Open the **Browser** tab in the desktop UI and click the 1-click injector button for **Firefox**, **Microsoft Edge**, or **Google Chrome** (or load manually from `extension_dist/chromium` or `extension_dist/firefox`).
3. Browse any manga/manhwa/manhua page and toggle translation from the desktop Master switch, toolbar popup, or `Alt+Shift+T` / `Alt+Q`.

### Headless / CLI Mode

```powershell
# Start API server without GUI (listens on http://127.0.0.1:8765)
.\target\release\universal-manga-translator.exe --headless

# Translate a single local page and print JSON
.\target\release\universal-manga-translator.exe --test-image tests\fixtures\manga_jp.png
```

## Testing

```powershell
# Rust unit tests (pipeline tiler, detector sorting, inpainting, OCR filters, Windows Job Object)
cargo test --no-fail-fast

# Regenerate synthetic test manga/manhwa/manhua pages
python scripts\generate_test_pages.py

# Multilingual OCR & translation verification suite
python scripts\test_multilingual_accuracy.py

# Live browser E2E suites (requires release binary & downloaded models)
python scripts\test_firefox_e2e.py
python scripts\test_browser_e2e.py
python scripts\test_5chapters_e2e.py
```

## License

Licensed under the [MIT License](LICENSE). Built with [`anomalyco/rune`](https://github.com/anomalyco/rune) (MIT) and open-source SIL OFL comic fonts (`Comic Neue`, `Patrick Hand`, `Bangers`).
