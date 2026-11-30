pub mod detector;
pub mod inpainter;
pub mod ocr;
pub mod tiler;
pub mod translator;

use anyhow::Result;
use blake3::Hasher;
use lru::LruCache;
use ort::environment::Environment;
use serde::Serialize;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::config::{AppConfig, GpuProfile};
use detector::{ComicTextDetector, sort_reading_order};
use inpainter::analyze_and_clean_bubble;
use ocr::MultilingualOcr;
use tiler::{RawBubbleBox, merge_tile_boxes, slice_tall_image};
use translator::BatchTranslator;

#[derive(Debug, Clone, Serialize)]
pub struct TranslatedBubble {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub original_text: String,
    pub translated_text: String,
    pub detected_script: String,
    pub confidence: f32,
    pub is_sfx: bool,
    pub is_dark_bg: bool,
    pub bg_color: String,
    pub text_color: String,
    pub patch_data_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TranslatePageResponse {
    pub width: u32,
    pub height: u32,
    pub bubbles: Vec<TranslatedBubble>,
    pub elapsed_ms: u64,
    pub cache_hit: bool,
}

pub struct TranslationPipeline {
    detector: ComicTextDetector,
    ocr: MultilingualOcr,
    translator: BatchTranslator,
    cache: Mutex<LruCache<[u8; 32], TranslatePageResponse>>,
}

impl TranslationPipeline {
    pub fn load(cfg: &AppConfig) -> Result<Arc<Self>> {
        let bin_dll = Path::new(&cfg.bin_dir).join("onnxruntime.dll");
        let env: Environment = if bin_dll.exists() {
            ort::init_from(&bin_dll)
                .map_err(|e| anyhow::anyhow!("Failed to load {}: {e}", bin_dll.display()))?
                .with_name("universal-manga-translator")
                .build()?
        } else {
            ort::init().with_name("universal-manga-translator").build()?
        };
        let use_gpu = cfg.gpu_profile == GpuProfile::AllGpuUnder2Gb;
        let models_dir = Path::new(&cfg.models_dir);

        let detector = ComicTextDetector::load(
            &env,
            &models_dir.join("comic-text-detector.onnx"),
            use_gpu,
            0.25,
            0.35,
        )?;
        detector.warmup();
        let ocr = MultilingualOcr::load(&env, models_dir, use_gpu)?;
        let translator = BatchTranslator::new()?;

        Ok(Arc::new(Self {
            detector,
            ocr,
            translator,
            cache: Mutex::new(LruCache::new(NonZeroUsize::new(256).unwrap())),
        }))
    }

    pub async fn translate_image_bytes(
        self: &Arc<Self>,
        cfg: &AppConfig,
        bytes: &[u8],
        source_lang: &str,
        reading_mode: &str,
    ) -> Result<TranslatePageResponse> {
        let t0 = Instant::now();

        let mut hasher = Hasher::new();
        hasher.update(bytes);
        hasher.update(source_lang.as_bytes());
        hasher.update(reading_mode.as_bytes());
        hasher.update(cfg.selected_preset_id.as_bytes());
        hasher.update(cfg.active_gguf_path.as_bytes());
        hasher.update(cfg.active_mmproj_path.as_bytes());
        hasher.update(&[u8::from(cfg.whole_page_vlm_mode)]);
        let cache_key = *hasher.finalize().as_bytes();

        if let Ok(mut guard) = self.cache.lock()
            && let Some(cached) = guard.get(&cache_key)
        {
            let mut hit = cached.clone();
            hit.cache_hit = true;
            hit.elapsed_ms = t0.elapsed().as_millis() as u64;
            return Ok(hit);
        }

        let img = image::load_from_memory(bytes)?;
        let orig_w = img.width().max(1);
        let orig_h = img.height().max(1);

        let effective_mode = if reading_mode == "auto" {
            if orig_h > orig_w * 2 { "manhwa" } else { "manga" }
        } else {
            reading_mode
        };

        // Optional Whole-Page LFM3-Omni Vision Mode (standalone llama-server --mmproj or LM Studio)
        if cfg.whole_page_vlm_mode && translator::vlm_endpoint_and_model(cfg).is_some() {
            let tiles = slice_tall_image(&img, 1400, 220);
            let mut vlm_bubbles = Vec::new();
            let mut any_vlm_ok = false;
            for tile in &tiles {
                let th = tile.image.height() as f32;
                let tw = tile.image.width() as f32;
                match self.translator.vlm_whole_page(cfg, &tile.image).await {
                    Ok(items) => {
                        any_vlm_ok = true;
                        for ([nx1, ny1, nx2, ny2], orig, en) in items {
                            let gx1 = (nx1 * tw).floor() as u32;
                            let gy1 = ((ny1 * th) + tile.y_offset as f32).floor() as u32;
                            let gx2 = ((nx2 * tw).ceil() as u32).clamp(gx1 + 1, orig_w);
                            let gy2 = (((ny2 * th) + tile.y_offset as f32).ceil() as u32).clamp(gy1 + 1, orig_h);
                            let style = analyze_and_clean_bubble(&img, gx1, gy1, gx2, gy2, None, orig_w, false);
                            vlm_bubbles.push(TranslatedBubble {
                                x: gx1 as f32 / orig_w as f32,
                                y: gy1 as f32 / orig_h as f32,
                                w: (gx2 - gx1) as f32 / orig_w as f32,
                                h: (gy2 - gy1) as f32 / orig_h as f32,
                                original_text: orig,
                                translated_text: en,
                                detected_script: "vlm".into(),
                                confidence: 0.95,
                                is_sfx: !style.is_uniform_bubble,
                                is_dark_bg: style.is_dark_bg,
                                bg_color: style.bg_color,
                                text_color: style.text_color,
                                patch_data_url: style.patch_data_url,
                            });
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Whole-page VLM tile failed: {e}");
                    }
                }
            }
            if any_vlm_ok {
                let res = TranslatePageResponse {
                    width: orig_w,
                    height: orig_h,
                    bubbles: vlm_bubbles,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    cache_hit: false,
                };
                if let Ok(mut guard) = self.cache.lock() {
                    guard.put(cache_key, res.clone());
                }
                return Ok(res);
            }
            tracing::warn!("All whole-page VLM tiles failed; falling back to ONNX + OCR pipeline");
        }

        // Offload CPU/DirectML detection, OCR, and pixel inpainting off the async Tokio executor
        // so `/health`, `/v1/toggle`, and UI telemetry never stall during active translation.
        struct PendingBubble {
            x1: u32,
            y1: u32,
            x2: u32,
            y2: u32,
            is_sfx: bool,
            orig_text: String,
            conf: f32,
            script: String,
            style: inpainter::CleanBubbleStyle,
            rescue_crop: Option<image::DynamicImage>,
            rescue_en: Option<String>,
        }

        let pipe = self.clone();
        let src_lang = source_lang.to_string();
        let eff_mode = effective_mode.to_string();
        let vlm_crop_rescue =
            cfg.enable_vlm_crop_rescue && translator::vlm_endpoint_and_model(cfg).is_some();

        let (mut pending, det_ms, ocr_ms) = tokio::task::spawn_blocking(move || -> Result<(Vec<PendingBubble>, u128, u128)> {
            let t_det = Instant::now();
            let tiles = slice_tall_image(&img, 1800, 200);
            let mut all_boxes: Vec<RawBubbleBox> = Vec::new();
            let mut full_mask = vec![0u8; (orig_w * orig_h) as usize];

            for tile in &tiles {
                let det = pipe.detector.detect(&tile.image)?;
                let mut tile_boxes = Vec::new();
                for mut b in det.boxes {
                    b.y1 += tile.y_offset as f32;
                    b.y2 += tile.y_offset as f32;
                    tile_boxes.push(b);
                }
                if let Ok(lines) = pipe.ocr.detect_text_regions(&tile.image) {
                    for (lx1, ly1, lx2, ly2) in lines {
                        let cand = RawBubbleBox {
                            x1: lx1,
                            y1: ly1 + tile.y_offset as f32,
                            x2: lx2,
                            y2: ly2 + tile.y_offset as f32,
                            score: 0.55,
                            is_sfx: false,
                        };
                        let overlaps = tile_boxes.iter().any(|existing| {
                            tiler::box_iou(existing, &cand) > 0.12
                                || tiler::box_containment(existing, &cand) >= 0.30
                        });
                        if !overlaps {
                            tile_boxes.push(cand);
                        }
                    }
                }
                all_boxes.extend(tile_boxes);

                let th = tile.image.height();
                for ty in 0..th {
                    let gy = tile.y_offset + ty;
                    if gy >= orig_h {
                        break;
                    }
                    let src_row = &det.text_mask[(ty * orig_w) as usize..((ty + 1) * orig_w) as usize];
                    let dst_row = &mut full_mask[(gy * orig_w) as usize..((gy + 1) * orig_w) as usize];
                    for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                        *d = (*d).max(s);
                    }
                }
            }

            let merged_boxes = merge_tile_boxes(all_boxes, 0.35);
            let split_boxes = split_figure8_bubbles(&img, merged_boxes, &full_mask, orig_w);
            let mut bubbles = merge_vertical_title_columns(&img, split_boxes, orig_w);
            sort_reading_order(&mut bubbles, &eff_mode);
            let det_ms = t_det.elapsed().as_millis();

            let t_ocr = Instant::now();
            struct CandidateRecord {
                x1: u32,
                y1: u32,
                x2: u32,
                y2: u32,
                raw_is_sfx: bool,
                ocr_res: ocr::OcrOutput,
                style: inpainter::CleanBubbleStyle,
            }

            let mut candidates: Vec<CandidateRecord> = Vec::new();
            for b in bubbles {
                let x1 = (b.x1.floor() as u32).min(orig_w.saturating_sub(1));
                let y1 = (b.y1.floor() as u32).min(orig_h.saturating_sub(1));
                let x2 = (b.x2.ceil() as u32).clamp(x1 + 1, orig_w);
                let y2 = (b.y2.ceil() as u32).clamp(y1 + 1, orig_h);
                let bw = x2 - x1;
                let bh = y2 - y1;
                if bw < 8 || bh < 8 {
                    continue;
                }

                let style = analyze_and_clean_bubble(&img, x1, y1, x2, y2, Some(&full_mask), orig_w, b.is_sfx);
                let crop = img.crop_imm(x1, y1, bw, bh);
                let ocr_res = pipe.ocr.read_bubble(&crop, &src_lang, &eff_mode)?;
                tracing::debug!(
                    "Bubble ({},{})-({},{}) -> script={} conf={:.2} text={:?}",
                    x1, y1, x2, y2, ocr_res.detected_script, ocr_res.confidence, ocr_res.text
                );
                candidates.push(CandidateRecord {
                    x1,
                    y1,
                    x2,
                    y2,
                    raw_is_sfx: b.is_sfx,
                    ocr_res,
                    style,
                });
            }

            // Page-level dominant script consistency pass: if the page clearly uses one CJK/Hangul script
            // (e.g. a Korean manhwa page), re-read any discordant / mixed-script bubble with that script.
            if src_lang == "auto" && candidates.len() >= 2 {
                let mut ko_votes = 0usize;
                let mut ja_votes = 0usize;
                let mut zh_votes = 0usize;
                for c in &candidates {
                    if c.ocr_res.confidence >= 0.65 && ocr::has_meaningful_text(&c.ocr_res.text) && !ocr::looks_like_ascii_gibberish(&c.ocr_res.text) {
                        match c.ocr_res.detected_script.as_str() {
                            "ko" => ko_votes += 1,
                            "ja" => ja_votes += 1,
                            "zh" | "zh_ja" => zh_votes += 1,
                            _ => {}
                        }
                    }
                }
                let dominant = if ko_votes >= 2 && ko_votes > ja_votes && ko_votes >= zh_votes {
                    Some("ko")
                } else if ja_votes >= 2 && ja_votes > ko_votes && ja_votes > zh_votes {
                    Some("ja")
                } else if zh_votes >= 2 && zh_votes > ko_votes && zh_votes > ja_votes {
                    Some("zh")
                } else {
                    None
                };

                if let Some(dom) = dominant {
                    for c in &mut candidates {
                        let low_quality = ocr::looks_like_ascii_gibberish(&c.ocr_res.text)
                            || !ocr::has_meaningful_text(&c.ocr_res.text)
                            || c.ocr_res.confidence < 0.70;
                        if low_quality && c.ocr_res.detected_script != dom {
                            let crop = img.crop_imm(c.x1, c.y1, c.x2 - c.x1, c.y2 - c.y1);
                            if let Ok(reread) = pipe.ocr.read_bubble(&crop, dom, &eff_mode)
                                && !reread.text.trim().is_empty()
                                && ocr::has_meaningful_text(&reread.text)
                                && !ocr::looks_like_ascii_gibberish(&reread.text)
                                && (dom != "ko" || reread.text.chars().any(|ch| ('\u{AC00}'..='\u{D7AF}').contains(&ch)))
                                && reread.confidence >= 0.50
                            {
                                tracing::debug!(
                                    "Page script '{}' rescued ({},{})-({},{}) from ({:.2},{:?}) -> ({:.2},{:?})",
                                    dom, c.x1, c.y1, c.x2, c.y2, c.ocr_res.confidence, c.ocr_res.text, reread.confidence, reread.text
                                );
                                c.ocr_res = reread;
                            }
                        }
                    }
                }
            }

            let mut out = Vec::new();
            for c in candidates {
                let bw = c.x2 - c.x1;
                let bh = c.y2 - c.y1;
                let ocr_res = c.ocr_res;
                let style = c.style;

                let needs_rescue = ocr_res.text.trim().is_empty() || (vlm_crop_rescue && ocr_res.confidence < 0.50);
                if ocr_res.text.trim().is_empty() && !vlm_crop_rescue {
                    continue;
                }
                if !needs_rescue && (!ocr::has_meaningful_text(&ocr_res.text) || ocr::looks_like_ascii_gibberish(&ocr_res.text)) {
                    tracing::debug!("Dropped meaningless/gibberish OCR text: {:?}", ocr_res.text);
                    continue;
                }

                let lower_txt = ocr_res.text.to_lowercase();
                let is_domain_watermark = lower_txt.contains(".com")
                    || lower_txt.contains(".net")
                    || lower_txt.contains(".org")
                    || lower_txt.contains(".io")
                    || ocr_res.text.contains("뉴토끼");
                let in_watermark_edge = c.x2 > (orig_w * 65) / 100
                    || c.x1 < (orig_w * 20) / 100
                    || c.y2 > (orig_h * 84) / 100
                    || c.y1 < (orig_h * 10) / 100;
                if is_domain_watermark && in_watermark_edge {
                    continue;
                }
                let is_tiny_badge = !style.is_uniform_bubble && bw <= 62 && bh <= 62 && ocr_res.text.chars().count() <= 14;
                let non_uniform_min_conf = if in_watermark_edge { 0.78 } else { 0.50 };
                if !style.is_uniform_bubble && (is_tiny_badge || ocr_res.confidence < non_uniform_min_conf) {
                    continue;
                }

                let is_sfx = c.raw_is_sfx && !style.is_uniform_bubble;
                let (ex1, ey1, ex2, ey2) = style.expanded_box;
                let rescue_crop = if needs_rescue && vlm_crop_rescue {
                    Some(img.crop_imm(c.x1, c.y1, bw, bh))
                } else {
                    None
                };

                out.push(PendingBubble {
                    x1: ex1,
                    y1: ey1,
                    x2: ex2,
                    y2: ey2,
                    is_sfx,
                    orig_text: ocr_res.text,
                    conf: ocr_res.confidence,
                    script: ocr_res.detected_script,
                    style,
                    rescue_crop,
                    rescue_en: None,
                });
            }

            // Final post-expand deduplication: if two expanded boxes overlap inside the same bubble,
            // keep only the fuller/higher-confidence bubble so overlapping text ("AnButay...") never renders.
            out.sort_by(|a, b| {
                let score_a = (a.orig_text.chars().count() as f32) * (0.4 + a.conf);
                let score_b = (b.orig_text.chars().count() as f32) * (0.4 + b.conf);
                score_b.total_cmp(&score_a)
            });
            let mut deduped: Vec<PendingBubble> = Vec::with_capacity(out.len());
            for cand in out {
                let rc = RawBubbleBox {
                    x1: cand.x1 as f32,
                    y1: cand.y1 as f32,
                    x2: cand.x2 as f32,
                    y2: cand.y2 as f32,
                    score: cand.conf,
                    is_sfx: cand.is_sfx,
                };
                let dup = deduped.iter().any(|k| {
                    let rk = RawBubbleBox {
                        x1: k.x1 as f32,
                        y1: k.y1 as f32,
                        x2: k.x2 as f32,
                        y2: k.y2 as f32,
                        score: k.conf,
                        is_sfx: k.is_sfx,
                    };
                    let distinct_side_credit = ((k.x2 - k.x1 >= 140 && k.y2 - k.y1 >= 260 && rc.x2 - rc.x1 <= 65.0)
                        || (cand.x2 - cand.x1 >= 140 && cand.y2 - cand.y1 >= 260 && rk.x2 - rk.x1 <= 65.0))
                        && tiler::box_iou(&rk, &rc) < 0.12;
                    !distinct_side_credit
                        && (tiler::box_iou(&rk, &rc) >= 0.25 || tiler::box_containment(&rk, &rc) >= 0.32)
                });
                if !dup {
                    deduped.push(cand);
                }
            }
            if eff_mode == "manga" {
                deduped.sort_by(|a, b| (a.y1 / 60).cmp(&(b.y1 / 60)).then_with(|| b.x2.cmp(&a.x2)));
            } else {
                deduped.sort_by(|a, b| (a.y1 / 48).cmp(&(b.y1 / 48)).then_with(|| a.x1.cmp(&b.x1)));
            }
            let ocr_ms = t_ocr.elapsed().as_millis();
            Ok((deduped, det_ms, ocr_ms))
        })
        .await??;

        if vlm_crop_rescue {
            for p in &mut pending {
                if let Some(crop) = p.rescue_crop.take()
                    && let Ok((orig, en)) = self.translator.vlm_crop_rescue(cfg, &crop).await
                    && !en.is_empty()
                {
                    if !orig.is_empty() {
                        p.orig_text = orig;
                    }
                    p.rescue_en = Some(en);
                }
            }
            pending.retain(|p| !p.orig_text.trim().is_empty() || p.rescue_en.is_some());
        }

        // 3. Single batched translation call across all bubbles on page
        let t_tr = Instant::now();
        let to_translate: Vec<String> = pending
            .iter()
            .filter(|p| p.rescue_en.is_none())
            .map(|p| p.orig_text.clone())
            .collect();

        let translated_list = if to_translate.is_empty() {
            Vec::new()
        } else {
            self.translator.translate_batch(cfg, &to_translate).await?
        };
        let tr_ms = t_tr.elapsed().as_millis();
        tracing::info!(
            "Pipeline timing {}x{}: det={}ms ocr={}ms tr={}ms (bubbles={})",
            orig_w,
            orig_h,
            det_ms,
            ocr_ms,
            tr_ms,
            pending.len()
        );

        let mut tr_iter = translated_list.into_iter();
        let mut out_bubbles = Vec::with_capacity(pending.len());
        for p in pending {
            let en = match p.rescue_en {
                Some(r) => r,
                None => tr_iter.next().unwrap_or_default(),
            };
            if en.trim().is_empty() {
                continue;
            }
            out_bubbles.push(TranslatedBubble {
                x: p.x1 as f32 / orig_w as f32,
                y: p.y1 as f32 / orig_h as f32,
                w: (p.x2 - p.x1) as f32 / orig_w as f32,
                h: (p.y2 - p.y1) as f32 / orig_h as f32,
                original_text: p.orig_text,
                translated_text: en,
                detected_script: p.script,
                confidence: p.conf,
                is_sfx: p.is_sfx,
                is_dark_bg: p.style.is_dark_bg,
                bg_color: p.style.bg_color,
                text_color: p.style.text_color,
                patch_data_url: p.style.patch_data_url,
            });
        }

        let response = TranslatePageResponse {
            width: orig_w,
            height: orig_h,
            bubbles: out_bubbles,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            cache_hit: false,
        };

        if let Ok(mut guard) = self.cache.lock() {
            guard.put(cache_key, response.clone());
        }

        Ok(response)
    }
}

/// Splits merged figure-8 speech bubbles when a bubble outline / empty band separates distinct
/// upper and lower text clusters inside the same bounding box.
fn split_figure8_bubbles(
    img: &image::DynamicImage,
    boxes: Vec<RawBubbleBox>,
    full_mask: &[u8],
    orig_w: u32,
) -> Vec<RawBubbleBox> {
    let rgb = img.to_rgb8();
    let orig_h = rgb.height();
    let mut out = Vec::with_capacity(boxes.len());

    for b in boxes {
        let x1 = (b.x1.floor() as u32).min(orig_w.saturating_sub(1));
        let y1 = (b.y1.floor() as u32).min(orig_h.saturating_sub(1));
        let x2 = (b.x2.ceil() as u32).clamp(x1 + 1, orig_w);
        let y2 = (b.y2.ceil() as u32).clamp(y1 + 1, orig_h);
        let bw = x2 - x1;
        let bh = y2 - y1;

        if bh < 130 || bw < 75 {
            out.push(b);
            continue;
        }

        let mid_start = y1 + (bh * 20) / 100;
        let mid_end = y1 + (bh * 80) / 100;
        // Look for a >=8px vertical gap band in `seg` text density containing a dark bubble-divider curve
        let mut gap_start: Option<u32> = None;
        let mut best_band: Option<(u32, u32, usize)> = None;

        for y in mid_start..mid_end {
            let mut seg_cnt = 0usize;
            for x in x1..x2 {
                let m = full_mask.get((y * orig_w + x) as usize).copied().unwrap_or(0);
                if m > 42 {
                    seg_cnt += 1;
                }
            }
            if seg_cnt <= 2 {
                if gap_start.is_none() {
                    gap_start = Some(y);
                }
            } else if let Some(gs) = gap_start {
                if y - gs >= 8 {
                    let mut dark_in_band = 0usize;
                    for gy in gs..y {
                        for x in x1..x2 {
                            let m = full_mask.get((gy * orig_w + x) as usize).copied().unwrap_or(0);
                            if m <= 42 {
                                let p = rgb.get_pixel(x, gy);
                                let luma = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
                                if luma < 120.0 {
                                    dark_in_band += 1;
                                }
                            }
                        }
                    }
                    if dark_in_band >= (bw as usize * 35) / 100 {
                        let score = dark_in_band;
                        if best_band.map_or(true, |(_, _, prev)| score > prev) {
                            best_band = Some((gs, y, score));
                        }
                    }
                }
                gap_start = None;
            }
        }
        if let Some(gs) = gap_start
            && mid_end - gs >= 8
        {
            let mut dark_in_band = 0usize;
            for gy in gs..mid_end {
                for x in x1..x2 {
                    let m = full_mask.get((gy * orig_w + x) as usize).copied().unwrap_or(0);
                    if m <= 42 {
                        let p = rgb.get_pixel(x, gy);
                        let luma = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
                        if luma < 120.0 {
                            dark_in_band += 1;
                        }
                    }
                }
            }
            if dark_in_band >= (bw as usize * 35) / 100
                && best_band.map_or(true, |(_, _, prev)| dark_in_band > prev)
            {
                best_band = Some((gs, mid_end, dark_in_band));
            }
        }

        let best_split = best_band.map(|(gs, ge, score)| ((gs + ge) / 2, score));

        if let Some((sy, _)) = best_split {
            let mut top_has_seg = false;
            let mut bot_has_seg = false;
            for y in y1..sy.saturating_sub(4) {
                for x in (x1..x2).step_by(2) {
                    if full_mask.get((y * orig_w + x) as usize).copied().unwrap_or(0) > 48 {
                        top_has_seg = true;
                        break;
                    }
                }
                if top_has_seg {
                    break;
                }
            }
            for y in (sy + 4).min(y2)..y2 {
                for x in (x1..x2).step_by(2) {
                    if full_mask.get((y * orig_w + x) as usize).copied().unwrap_or(0) > 48 {
                        bot_has_seg = true;
                        break;
                    }
                }
                if bot_has_seg {
                    break;
                }
            }

            if top_has_seg && bot_has_seg && sy.saturating_sub(y1) >= 24 && y2.saturating_sub(sy) >= 24 {
                let tighten = |bx1: u32, by1: u32, bx2: u32, by2: u32| -> RawBubbleBox {
                    let (mut mx1, mut my1, mut mx2, mut my2) = (bx2, by2, bx1, by1);
                    let mut found = false;
                    for y in by1..by2 {
                        for x in bx1..bx2 {
                            if full_mask.get((y * orig_w + x) as usize).copied().unwrap_or(0) > 40 {
                                mx1 = mx1.min(x);
                                my1 = my1.min(y);
                                mx2 = mx2.max(x + 1);
                                my2 = my2.max(y + 1);
                                found = true;
                            }
                        }
                    }
                    if found && mx2 > mx1 + 8 && my2 > my1 + 8 {
                        RawBubbleBox {
                            x1: mx1.saturating_sub(6) as f32,
                            y1: my1.saturating_sub(4) as f32,
                            x2: (mx2 + 6).min(orig_w) as f32,
                            y2: (my2 + 4).min(orig_h) as f32,
                            ..b
                        }
                    } else {
                        RawBubbleBox {
                            x1: bx1 as f32,
                            y1: by1 as f32,
                            x2: bx2 as f32,
                            y2: by2 as f32,
                            ..b
                        }
                    }
                };
                out.push(tighten(x1, y1, x2, sy.saturating_sub(2)));
                out.push(tighten(x1, (sy + 2).min(y2), x2, y2));
                continue;
            }
        }

        out.push(b);
    }

    out
}

/// Merges vertically stacked large unboxed title glyph clusters (e.g. multi-character webtoon titles
/// split by detectors across `지` / `우의` / `주인`) when they align horizontally on a clean borderless canvas.
fn merge_vertical_title_columns(
    img: &image::DynamicImage,
    mut boxes: Vec<RawBubbleBox>,
    orig_w: u32,
) -> Vec<RawBubbleBox> {
    if boxes.len() < 2 {
        return boxes;
    }
    let rgb = img.to_rgb8();
    let orig_h = rgb.height();
    boxes.sort_by(|a, b| a.y1.total_cmp(&b.y1));

    let mut out: Vec<RawBubbleBox> = Vec::with_capacity(boxes.len());
    for cand in boxes {
        let cw = cand.x2 - cand.x1;
        let ch = cand.y2 - cand.y1;
        let is_big_glyph_block = cw >= 85.0 && ch >= 85.0;
        let mut merged_into = false;

        if is_big_glyph_block {
            for prev in &mut out {
                let pw = prev.x2 - prev.x1;
                let ph = prev.y2 - prev.y1;
                if pw < 85.0 || ph < 85.0 {
                    continue;
                }
                let x_overlap = (prev.x2.min(cand.x2) - prev.x1.max(cand.x1)).max(0.0);
                let min_w = pw.min(cw).max(1.0);
                let v_gap = cand.y1 - prev.y2;
                if v_gap >= -12.0 && v_gap <= 90.0 && (x_overlap / min_w) >= 0.32 {
                    // Verify no continuous dark bubble outline separates `prev` and `cand`
                    let mid_y = ((prev.y2 + cand.y1) * 0.5).round().clamp(0.0, (orig_h.saturating_sub(1)) as f32) as u32;
                    let sx0 = (prev.x1.max(cand.x1) as u32).min(orig_w.saturating_sub(1));
                    let sx1 = (prev.x2.min(cand.x2) as u32).min(orig_w).max(sx0 + 1);
                    let mut dark_divider = 0usize;
                    let scan_w = (sx1 - sx0) as usize;
                    for x in sx0..sx1 {
                        let p = rgb.get_pixel(x, mid_y);
                        let lum = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
                        if lum < 120.0 {
                            dark_divider += 1;
                        }
                    }
                    if dark_divider * 100 < scan_w * 30 {
                        prev.x1 = prev.x1.min(cand.x1);
                        prev.y1 = prev.y1.min(cand.y1);
                        prev.x2 = prev.x2.max(cand.x2);
                        prev.y2 = prev.y2.max(cand.y2);
                        prev.score = prev.score.max(cand.score);
                        prev.is_sfx = prev.is_sfx || cand.is_sfx;
                        merged_into = true;
                        break;
                    }
                }
            }
        }
        if !merged_into {
            out.push(cand);
        }
    }
    out
}
