use anyhow::{Context, Result};
use image::{DynamicImage, imageops::FilterType};
use ndarray::{Array2, Array4};
use ort::{environment::Environment, session::Session, value::TensorRef};
use std::path::Path;
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct OcrOutput {
    pub text: String,
    pub confidence: f32,
    pub detected_script: String,
    #[allow(dead_code)]
    pub is_vertical: bool,
}

#[derive(Debug, Clone)]
struct LineBox {
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
}

struct PpOcrRecognizer {
    session: Mutex<Session>,
    dict: Vec<String>,
}

impl PpOcrRecognizer {
    fn load(env: &Environment, model_path: &Path, dict_path: &Path, _use_gpu: bool) -> Result<Self> {
        // Dynamic-width CTC recognition runs faster on multi-core CPU AVX2 without DirectML per-shape shader recompilation
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(8)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(model_path)
            .with_context(|| format!("Failed to load OCR rec model {}", model_path.display()))?;

        let raw_dict = std::fs::read_to_string(dict_path)
            .with_context(|| format!("Failed to load OCR dict {}", dict_path.display()))?;
        // PaddleOCR CTC index 0 = blank, 1..=N = dict lines, final = space fallback
        let mut dict = Vec::with_capacity(raw_dict.lines().count() + 2);
        dict.push(String::new()); // 0 = CTC blank
        for line in raw_dict.lines() {
            dict.push(line.trim_end_matches(&['\r', '\n'][..]).to_string());
        }
        dict.push(" ".to_string());

        Ok(Self {
            session: Mutex::new(session),
            dict,
        })
    }

    fn recognize_line(&self, crop: &DynamicImage) -> Result<(String, f32)> {
        let orig_rgb = crop.to_rgb8();
        let ow = orig_rgb.width().max(1);
        let oh = orig_rgb.height().max(1);

        // Estimate text polarity from interior pixels rather than just outer corners:
        // dark letters with a white glow on a dark/grey background have high interior p50/p85 and dark strokes,
        // so inverting on dark corners alone destroys black-on-glow text.
        let mut lums = Vec::with_capacity(((ow * oh) / 4).max(16) as usize);
        let x0 = (ow / 10).min(ow.saturating_sub(1));
        let x1 = ((ow * 9) / 10).max(x0 + 1).min(ow);
        let y0 = (oh / 6).min(oh.saturating_sub(1));
        let y1 = ((oh * 5) / 6).max(y0 + 1).min(oh);
        for y in (y0..y1).step_by(2) {
            for x in (x0..x1).step_by(2) {
                let p = orig_rgb.get_pixel(x, y);
                lums.push(0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]));
            }
        }
        let is_white_on_dark = if lums.is_empty() {
            false
        } else {
            lums.sort_by(|a, b| a.total_cmp(b));
            let n = lums.len();
            let p50 = lums[n / 2];
            let p95 = lums[(n * 95) / 100];
            let bright_cnt = lums.iter().filter(|&&l| l > 175.0).count();
            p50 < 95.0 && p95 >= 165.0 && (bright_cnt * 100 / n) < 42
        };

        let c0 = orig_rgb.get_pixel(0, 0);
        let c1 = orig_rgb.get_pixel(ow - 1, oh - 1);
        let corner_avg = (u16::from(c0[0]) + u16::from(c1[0]) + u16::from(c0[1]) + u16::from(c1[1]) + u16::from(c0[2]) + u16::from(c1[2])) / 6;
        let (pad_r, pad_g, pad_b) = if !is_white_on_dark {
            if corner_avg >= 180 {
                (
                    ((u16::from(c0[0]) + u16::from(c1[0])) / 2) as u8,
                    ((u16::from(c0[1]) + u16::from(c1[1])) / 2) as u8,
                    ((u16::from(c0[2]) + u16::from(c1[2])) / 2) as u8,
                )
            } else {
                (238, 238, 238)
            }
        } else {
            (
                ((u16::from(c0[0]) + u16::from(c1[0])) / 2) as u8,
                ((u16::from(c0[1]) + u16::from(c1[1])) / 2) as u8,
                ((u16::from(c0[2]) + u16::from(c1[2])) / 2) as u8,
            )
        };
        let pad = 8u32;
        let pw = ow + pad * 2;
        let ph = oh + pad * 2;
        let mut padded = image::RgbImage::from_pixel(pw, ph, image::Rgb([pad_r, pad_g, pad_b]));
        image::imageops::replace(&mut padded, &orig_rgb, i64::from(pad), i64::from(pad));

        let target_h = 48u32;
        let target_w = (((pw as f32 / ph as f32) * target_h as f32).round() as u32).clamp(16, 1280);
        let aligned_w = target_w.div_ceil(8) * 8;

        let resized = DynamicImage::ImageRgb8(padded)
            .resize_exact(target_w, target_h, FilterType::CatmullRom)
            .to_rgb8();
        // Invert ONLY true white-on-dark bubbles so PP-OCRv5 reads crisp black-on-white
        let pad_val = if !is_white_on_dark {
            [
                (f32::from(pad_r) / 255.0 - 0.5) / 0.5,
                (f32::from(pad_g) / 255.0 - 0.5) / 0.5,
                (f32::from(pad_b) / 255.0 - 0.5) / 0.5,
            ]
        } else {
            [1.0, 1.0, 1.0]
        };
        let mut input = Array4::<f32>::zeros((1, 3, target_h as usize, aligned_w as usize));
        for ch in 0..3 {
            input.slice_mut(ndarray::s![0, ch, .., ..]).fill(pad_val[ch]);
        }
        for y in 0..target_h {
            for x in 0..target_w {
                let p = resized.get_pixel(x, y);
                let (r, g, b) = if !is_white_on_dark {
                    (p[0], p[1], p[2])
                } else {
                    (255 - p[0], 255 - p[1], 255 - p[2])
                };
                input[[0, 0, y as usize, x as usize]] = (f32::from(r) / 255.0 - 0.5) / 0.5;
                input[[0, 1, y as usize, x as usize]] = (f32::from(g) / 255.0 - 0.5) / 0.5;
                input[[0, 2, y as usize, x as usize]] = (f32::from(b) / 255.0 - 0.5) / 0.5;
            }
        }

        let mut sess = self.session.lock().map_err(|_| anyhow::anyhow!("rec mutex poisoned"))?;
        let outputs = sess.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
        let arr = outputs[0].try_extract_array::<f32>()?;
        let shape = arr.shape();
        if shape.len() != 3 {
            return Ok((String::new(), 0.0));
        }
        let steps = shape[1];
        let classes = shape[2];

        let mut text = String::new();
        let mut prev_idx = 0usize;
        let mut conf_sum = 0.0f32;
        let mut char_count = 0usize;

        for t in 0..steps {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for c in 0..classes {
                let v = arr[[0, t, c]];
                if v > best_val {
                    best_val = v;
                    best_idx = c;
                }
            }
            if best_idx != 0 && best_idx != prev_idx {
                if let Some(ch) = self.dict.get(best_idx) {
                    text.push_str(ch);
                }
                conf_sum += best_val.clamp(0.0, 1.0);
                char_count += 1;
            }
            prev_idx = best_idx;
        }

        let avg_conf = if char_count > 0 { conf_sum / char_count as f32 } else { 0.0 };
        Ok((text.trim().to_string(), avg_conf))
    }
}

struct MangaOcrEngine {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    vocab: Vec<String>,
    bos_id: i64,
    eos_id: i64,
}

impl MangaOcrEngine {
    fn try_load(env: &Environment, models_dir: &Path, _use_gpu: bool) -> Option<Self> {
        let enc_path = models_dir.join("manga_ocr_encoder_int8.onnx");
        let dec_path = models_dir.join("manga_ocr_decoder_int8.onnx");
        let vocab_path = models_dir.join("manga_ocr_vocab.txt");
        if !enc_path.exists() || !dec_path.exists() || !vocab_path.exists() {
            return None;
        }

        // Run autoregressive INT8 encoder/decoder on CPU AVX2 to avoid per-token DirectML sync stalls and save ~300 MB VRAM
        let build_sess = |p: &Path| -> Result<Session> {
            let b = Session::builder(env).map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(b.with_intra_threads(6)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .commit_from_file(p)
                .map_err(|e| anyhow::anyhow!("{e}"))?)
        };

        let encoder = build_sess(&enc_path).ok()?;
        let decoder = build_sess(&dec_path).ok()?;
        let vocab_raw = std::fs::read_to_string(&vocab_path).ok()?;
        let vocab: Vec<String> = vocab_raw.lines().map(|s| s.to_string()).collect();

        let bos_id = vocab.iter().position(|t| t == "[CLS]").unwrap_or(2) as i64;
        let eos_id = vocab.iter().position(|t| t == "[SEP]").unwrap_or(3) as i64;

        tracing::info!("Loaded manga-ocr INT8 specialist ({} vocab tokens)", vocab.len());
        Some(Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            vocab,
            bos_id,
            eos_id,
        })
    }

    fn recognize(&self, crop: &DynamicImage) -> Result<(String, f32)> {
        let resized = crop.resize_exact(224, 224, FilterType::Triangle).to_rgb8();
        let mut pixel_values = Array4::<f32>::zeros((1, 3, 224, 224));
        for y in 0..224 {
            for x in 0..224 {
                let p = resized.get_pixel(x, y);
                pixel_values[[0, 0, y as usize, x as usize]] = (f32::from(p[0]) / 255.0 - 0.5) / 0.5;
                pixel_values[[0, 1, y as usize, x as usize]] = (f32::from(p[1]) / 255.0 - 0.5) / 0.5;
                pixel_values[[0, 2, y as usize, x as usize]] = (f32::from(p[2]) / 255.0 - 0.5) / 0.5;
            }
        }

        let enc_hidden: ndarray::ArrayD<f32> = {
            let mut enc = self.encoder.lock().map_err(|_| anyhow::anyhow!("enc mutex poisoned"))?;
            let out = enc.run(ort::inputs![TensorRef::from_array_view(&pixel_values)?])?;
            out[0].try_extract_array::<f32>()?.to_owned()
        };

        let mut token_ids: Vec<i64> = vec![self.bos_id];
        let mut dec = self.decoder.lock().map_err(|_| anyhow::anyhow!("dec mutex poisoned"))?;
        let mut prob_sum = 0.0f32;
        let mut count = 0usize;

        for _ in 0..56 {
            let seq_len = token_ids.len();
            let input_ids = Array2::from_shape_vec((1, seq_len), token_ids.clone())?;
            let outputs = dec.run(ort::inputs![
                "input_ids" => TensorRef::from_array_view(&input_ids)?,
                "encoder_hidden_states" => TensorRef::from_array_view(&enc_hidden)?,
            ])?;
            let logits = outputs[0].try_extract_array::<f32>()?;
            let shape = logits.shape();
            let vocab_n = shape[2];
            let last_t = shape[1] - 1;

            let mut best_id = 0usize;
            let mut best_logit = f32::NEG_INFINITY;
            for v in 0..vocab_n {
                let val = logits[[0, last_t, v]];
                if val > best_logit {
                    best_logit = val;
                    best_id = v;
                }
            }
            if best_id as i64 == self.eos_id || best_id == 0 {
                break;
            }
            // Compute softmax probability of chosen token for confidence score
            let mut exp_sum = 0.0f32;
            for v in 0..vocab_n {
                exp_sum += (logits[[0, last_t, v]] - best_logit).exp();
            }
            prob_sum += 1.0 / exp_sum.max(1.0);
            count += 1;
            token_ids.push(best_id as i64);
        }

        let mut out_text = String::new();
        for &id in token_ids.iter().skip(1) {
            if let Some(tok) = self.vocab.get(id as usize) {
                if tok.starts_with('[') && tok.ends_with(']') {
                    continue;
                }
                if let Some(stripped) = tok.strip_prefix("##") {
                    out_text.push_str(stripped);
                } else {
                    out_text.push_str(tok);
                }
            }
        }
        let conf = if count > 0 { prob_sum / count as f32 } else { 0.0 };
        Ok((out_text.trim().to_string(), conf))
    }
}

pub struct MultilingualOcr {
    det_session: Option<Mutex<Session>>,
    zh_ja_rec: PpOcrRecognizer,
    ko_rec: PpOcrRecognizer,
    en_rec: Option<PpOcrRecognizer>,
    manga_ocr: Option<MangaOcrEngine>,
}

impl MultilingualOcr {
    pub fn load(env: &Environment, models_dir: &Path, _use_gpu: bool) -> Result<Self> {
        // Prefer ultra-fast 2.3MB PP-OCRv3 det model; fallback to v5 if present
        let v3_det = models_dir.join("ppocr_v3_det.onnx");
        let v5_det = models_dir.join("ppocr_v5_det.onnx");
        let det_path = if v3_det.exists() { v3_det } else { v5_det };
        let det_session = if det_path.exists() {
            let b = Session::builder(env).map_err(|e| anyhow::anyhow!("{e}"))?;
            Some(Mutex::new(
                b.with_intra_threads(8)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .commit_from_file(&det_path)
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            ))
        } else {
            None
        };

        let zh_ja_rec = PpOcrRecognizer::load(
            env,
            &models_dir.join("ppocr_v5_zh_rec.onnx"),
            &models_dir.join("ppocr_v5_zh_dict.txt"),
            false,
        )?;
        let ko_rec = PpOcrRecognizer::load(
            env,
            &models_dir.join("ppocr_v5_ko_rec.onnx"),
            &models_dir.join("ppocr_v5_ko_dict.txt"),
            false,
        )?;
        let en_rec = {
            let p = models_dir.join("ppocr_v5_en_rec.onnx");
            let d = models_dir.join("ppocr_v5_en_dict.txt");
            if p.exists() && d.exists() {
                PpOcrRecognizer::load(env, &p, &d, false).ok()
            } else {
                None
            }
        };
        let manga_ocr = MangaOcrEngine::try_load(env, models_dir, false);

        Ok(Self {
            det_session,
            zh_ja_rec,
            ko_rec,
            en_rec,
            manga_ocr,
        })
    }

    pub fn detect_text_regions(&self, img: &DynamicImage) -> Result<Vec<(f32, f32, f32, f32)>> {
        let Some(det_mutex) = &self.det_session else {
            return Ok(Vec::new());
        };
        let ow = img.width().max(1);
        let oh = img.height().max(1);
        let long_side = ow.max(oh);
        // Full/large pages run fast at 768px; small bubble crops (<384px) upscale to ~384px so DBNet cleanly splits stacked lines
        let scale = if long_side < 384 {
            (384.0 / long_side as f32).min(3.0)
        } else {
            (768.0 / long_side as f32).min(1.0)
        };
        let rw = (((ow as f32 * scale) / 32.0).round() as u32 * 32).clamp(64, 768);
        let rh = (((oh as f32 * scale) / 32.0).round() as u32 * 32).clamp(64, 768);

        let resized = img.resize_exact(rw, rh, FilterType::Triangle).to_rgb8();
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let mut input = Array4::<f32>::zeros((1, 3, rh as usize, rw as usize));
        for y in 0..rh {
            for x in 0..rw {
                let p = resized.get_pixel(x, y);
                input[[0, 0, y as usize, x as usize]] = (f32::from(p[0]) / 255.0 - mean[0]) / std[0];
                input[[0, 1, y as usize, x as usize]] = (f32::from(p[1]) / 255.0 - mean[1]) / std[1];
                input[[0, 2, y as usize, x as usize]] = (f32::from(p[2]) / 255.0 - mean[2]) / std[2];
            }
        }

        let mut sess = det_mutex.lock().map_err(|_| anyhow::anyhow!("ppocr det mutex poisoned"))?;
        let outputs = sess.run(ort::inputs![TensorRef::from_array_view(&input)?])?;
        let arr = outputs[0].try_extract_array::<f32>()?;
        let s = arr.shape();
        if s.len() != 4 {
            return Ok(Vec::new());
        }
        let mh = s[2];
        let mw = s[3];
        let mut mask = vec![false; mh * mw];
        for y in 0..mh {
            for x in 0..mw {
                mask[y * mw + x] = arr[[0, 0, y, x]] > 0.3;
            }
        }
        let comps = connected_components(&mask, mw, mh);
        let sx = ow as f32 / mw as f32;
        let sy = oh as f32 / mh as f32;
        Ok(comps
            .into_iter()
            .filter_map(|c| {
                let bw = (c.x2 - c.x1) as f32 * sx;
                let bh = (c.y2 - c.y1) as f32 * sy;
                if bw >= 12.0 && bh >= 10.0 {
                    let padx = (bw * 0.08).clamp(5.0, 12.0);
                    let pady = (bh * 0.16).clamp(5.0, 14.0);
                    Some((
                        (c.x1 as f32 * sx - padx).max(0.0),
                        (c.y1 as f32 * sy - pady).max(0.0),
                        (c.x2 as f32 * sx + padx).min(ow as f32),
                        (c.y2 as f32 * sy + pady).min(oh as f32),
                    ))
                } else {
                    None
                }
            })
            .collect())
    }

    pub fn read_bubble(&self, crop: &DynamicImage, source_lang: &str, reading_mode: &str) -> Result<OcrOutput> {
        let orig_w = crop.width().max(1);
        let orig_h = crop.height().max(1);
        // Upscale tiny crops so small 9-12px manga text becomes crisp 2x resolution for OCR
        let upscaled_storage;
        let proc_crop = if orig_w < 110 || orig_h < 56 {
            upscaled_storage = crop.resize_exact(orig_w * 2, orig_h * 2, FilterType::Triangle);
            &upscaled_storage
        } else {
            crop
        };
        let w = proc_crop.width().max(1);
        let h = proc_crop.height().max(1);
        // Tall narrow crops in manhwa are usually stacked horizontal Korean lines, NOT rotated Japanese columns
        let is_vertical = match source_lang {
            "ja" => h as f32 > w as f32 * 1.25,
            "auto" if reading_mode != "manhwa" => h as f32 > w as f32 * 1.30,
            _ => false,
        };

        // 1. Explicit Japanese mode -> use manga-ocr specialist first
        if source_lang == "ja"
            && let Some(mocr) = &self.manga_ocr
            && let Ok((txt, conf)) = mocr.recognize(proc_crop)
            && !txt.is_empty()
            && conf >= 0.45
        {
            return Ok(OcrOutput {
                text: txt,
                confidence: conf,
                detected_script: "ja".into(),
                is_vertical,
            });
        }

        // 2. Fast zero-cost projection line-splitting for stacked horizontal lines (Korean/Chinese/English),
        // falling back to DBNet only on large multi-region crops
        let proj_lines = if !is_vertical && h > 42 && w > 48 {
            split_horizontal_lines_by_projection(proc_crop)
        } else {
            Vec::new()
        };
        let proj_count = proj_lines.len();
        let line_crops: Vec<DynamicImage> = if proj_count >= 2 {
            proj_lines
        } else {
            let wide_single_line = orig_h < 48 && orig_w > orig_h * 3;
            let lines = if !wide_single_line && (is_vertical || orig_h >= 54) && h > 52 && w > 64 {
                self.detect_text_regions(proc_crop).unwrap_or_default()
            } else {
                Vec::new()
            };
            if lines.is_empty() {
                vec![proc_crop.clone()]
            } else {
                let mut sorted = lines;
                if is_vertical {
                    sorted.sort_by(|a, b| b.2.total_cmp(&a.2));
                } else {
                    // Sort horizontal text top-to-bottom by row band, then strictly left-to-right within each row
                    sorted.sort_by(|a, b| {
                        let acy = (a.1 + a.3) * 0.5;
                        let bcy = (b.1 + b.3) * 0.5;
                        let line_h = ((a.3 - a.1).min(b.3 - b.1)).max(8.0);
                        if (acy - bcy).abs() <= line_h * 0.60 {
                            a.0.total_cmp(&b.0)
                        } else {
                            acy.total_cmp(&bcy)
                        }
                    });
                }
                sorted
                    .into_iter()
                    .map(|(x1, y1, x2, y2)| {
                        let lx = x1.floor() as u32;
                        let ly = y1.floor() as u32;
                        let lw = ((x2 - x1).ceil() as u32).max(1).min(w.saturating_sub(lx));
                        let lh = ((y2 - y1).ceil() as u32).max(1).min(h.saturating_sub(ly));
                        proc_crop.crop_imm(lx, ly, lw, lh)
                    })
                    .collect()
            }
        };

        // 3. Vertical Korean Hangul column recognition (e.g. vertical webtoon titles & credits `글·그림 자중`):
        // stitch stacked Hangul glyphs onto one horizontal strip so PP-OCRv5 sequence attention reads full words.
        if (source_lang == "ko" || source_lang == "auto")
            && orig_h > (orig_w as f32 * 1.40).round() as u32
            && let Some(strip) = stitch_vertical_hangul_into_strip(crop)
            && let Ok((vtxt, vconf)) = self.ko_rec.recognize_line(&strip)
        {
            let hangul_cnt = vtxt.chars().filter(|&c| ('\u{AC00}'..='\u{D7AF}').contains(&c)).count();
            if hangul_cnt >= 2 && vconf >= 0.65 && !looks_like_ascii_gibberish(&vtxt) {
                return Ok(OcrOutput {
                    text: vtxt,
                    confidence: vconf,
                    detected_script: "ko".into(),
                    is_vertical: true,
                });
            }
        }

        // 4. Route to Korean, Chinese/Japanese, or fast Auto-Compare
        match source_lang {
            "ko" => self.run_rec_on_lines(&self.ko_rec, &line_crops, "ko", false),
            "zh" => self.run_rec_on_lines(&self.zh_ja_rec, &line_crops, "zh", is_vertical),
            "ja" => self.run_rec_on_lines(&self.zh_ja_rec, &line_crops, "ja", is_vertical),
            _ => {
                // Fast Korean probe (up to 3 interior lines so noise on line 0 never masks Hangul)
                let probe_n = line_crops.len().min(3);
                if reading_mode == "manhwa" {
                    let ko_probe = self.run_rec_on_lines(&self.ko_rec, &line_crops[..probe_n], "ko", false)?;
                    if contains_hangul(&ko_probe.text) && ko_probe.confidence >= 0.45 {
                        if line_crops.len() > probe_n {
                            return self.run_rec_on_lines(&self.ko_rec, &line_crops, "ko", false);
                        }
                        return Ok(ko_probe);
                    }
                }

                let zh_res = self.run_rec_on_lines(&self.zh_ja_rec, &line_crops, "zh_ja", is_vertical)?;
                let ko_probe = self.run_rec_on_lines(&self.ko_rec, &line_crops[..probe_n], "ko", false)?;
                tracing::debug!(
                    "OCR {}x{} lines={} (proj={}) vert={} | zh=({:.2},{:?}) ko=({:.2},{:?})",
                    w, h, line_crops.len(), proj_count, is_vertical, zh_res.confidence, zh_res.text, ko_probe.confidence, ko_probe.text
                );

                let zh_valid = !zh_res.text.trim().is_empty()
                    && has_meaningful_text(&zh_res.text)
                    && !looks_like_ascii_gibberish(&zh_res.text);
                let mut best = if !is_vertical && zh_valid && zh_res.confidence >= 0.90 {
                    zh_res
                } else {
                    let ko_wins = contains_hangul(&ko_probe.text)
                        && !looks_like_ascii_gibberish(&ko_probe.text)
                        && ko_probe.confidence >= 0.42
                        && (ko_probe.confidence >= zh_res.confidence - 0.18
                            || !zh_valid
                            || (count_kana_letters(&zh_res.text) == 0 && zh_res.confidence < 0.88));
                    if ko_wins {
                        if line_crops.len() > probe_n {
                            self.run_rec_on_lines(&self.ko_rec, &line_crops, "ko", false)?
                        } else {
                            ko_probe
                        }
                    } else if zh_valid {
                        zh_res
                    } else if contains_hangul(&ko_probe.text) && ko_probe.confidence >= 0.35 {
                        if line_crops.len() > probe_n {
                            self.run_rec_on_lines(&self.ko_rec, &line_crops, "ko", false)?
                        } else {
                            ko_probe
                        }
                    } else {
                        zh_res
                    }
                };

                // NEVER allow Japanese manga-ocr to overwrite valid Korean Hangul or Latin bubbles
                let mostly_latin = is_mostly_latin(&best.text);
                let should_try_mocr = best.detected_script != "ko"
                    && !contains_hangul(&best.text)
                    && !mostly_latin
                    && (is_vertical || contains_kana(&best.text) || best.confidence < 0.62 || best.text.trim().is_empty());

                if should_try_mocr
                    && let Some(mocr) = &self.manga_ocr
                    && let Ok((mtxt, mconf)) = mocr.recognize(proc_crop)
                    && !mtxt.is_empty()
                    && !looks_like_ascii_gibberish(&mtxt)
                {
                    let m_kana_cnt = count_kana_letters(&mtxt);
                    let zh_empty_or_weak = best.text.trim().is_empty() || best.confidence < 0.60;
                    if zh_empty_or_weak || (m_kana_cnt >= 2 && mconf >= 0.78) || (is_vertical && m_kana_cnt >= 1 && mconf > best.confidence) {
                        best = OcrOutput {
                            text: mtxt,
                            confidence: mconf,
                            detected_script: "ja".into(),
                            is_vertical,
                        };
                    }
                }

                if (best.confidence < 0.55 || mostly_latin)
                    && !contains_hangul(&best.text)
                    && let Some(en) = &self.en_rec
                    && let Ok(en_res) = self.run_rec_on_lines(en, &line_crops, "latin", false)
                    && en_res.confidence >= 0.72
                    && (mostly_latin || en_res.confidence > best.confidence)
                    && !looks_like_ascii_gibberish(&en_res.text)
                {
                    best = en_res;
                }

                Ok(best)
            }
        }
    }

    fn run_rec_on_lines(
        &self,
        rec: &PpOcrRecognizer,
        line_crops: &[DynamicImage],
        script: &str,
        is_vertical: bool,
    ) -> Result<OcrOutput> {
        let mut texts = Vec::with_capacity(line_crops.len());
        let mut conf_sum = 0.0f32;
        for lc in line_crops {
            // If vertical line is very tall & narrow, slice into vertical character chunks so horizontal PP-OCR reads top-to-bottom cleanly
            if is_vertical && lc.height() > lc.width() * 2 {
                let lw = lc.width().max(1);
                let step = (lw as f32 * 0.92).round() as u32;
                let mut cy = 0u32;
                let mut col_txt = String::new();
                let mut chunk_confs = 0.0f32;
                let mut chunk_n = 0usize;
                while cy < lc.height() {
                    let ch = lw.min(lc.height() - cy).max(1);
                    let cell = lc.crop_imm(0, cy, lw, ch);
                    if let Ok((t, c)) = rec.recognize_line(&cell)
                        && !t.is_empty()
                    {
                        col_txt.push_str(&t);
                        chunk_confs += c;
                        chunk_n += 1;
                    }
                    if cy + ch >= lc.height() {
                        break;
                    }
                    cy += step.max(8);
                }
                if !col_txt.is_empty() {
                    texts.push(col_txt);
                    conf_sum += if chunk_n > 0 { chunk_confs / chunk_n as f32 } else { 0.0 };
                }
            } else if let Ok((t, c)) = rec.recognize_line(lc)
                && !t.is_empty()
            {
                texts.push(t);
                conf_sum += c;
            }
        }
        let n = texts.len().max(1);
        let joined = texts.join(" ");
        let detected_script = if contains_hangul(&joined) {
            "ko".to_string()
        } else if contains_kana(&joined) {
            "ja".to_string()
        } else {
            script.to_string()
        };
        Ok(OcrOutput {
            text: joined,
            confidence: conf_sum / n as f32,
            detected_script,
            is_vertical,
        })
    }
}

fn contains_hangul(s: &str) -> bool {
    s.chars().any(|c| ('\u{AC00}'..='\u{D7AF}').contains(&c) || ('\u{1100}'..='\u{11FF}').contains(&c))
}

fn count_kana_letters(s: &str) -> usize {
    s.chars()
        .filter(|&c| ('\u{3041}'..='\u{3096}').contains(&c) || ('\u{30A1}'..='\u{30FA}').contains(&c))
        .count()
}

fn contains_kana(s: &str) -> bool {
    count_kana_letters(s) > 0
}

fn is_mostly_latin(s: &str) -> bool {
    let mut latin = 0usize;
    let mut non_latin = 0usize;
    for c in s.chars() {
        if c.is_ascii_alphabetic() || ('\u{00C0}'..='\u{017F}').contains(&c) {
            latin += 1;
        } else if ('\u{3040}'..='\u{9FFF}').contains(&c) || ('\u{AC00}'..='\u{D7AF}').contains(&c) {
            non_latin += 1;
        }
    }
    latin >= 4 && latin >= non_latin * 2
}

pub fn looks_like_ascii_gibberish(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.contains("__") {
        return true;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let mut mid_dots = 0usize;
    let mut mixed_alnum_noise = 0usize;
    let mut has_ascii_alpha = false;
    let mut has_cjk_or_hangul = false;
    let mut hangul_syllables = 0usize;
    let mut broken_jamo = 0usize;
    for (i, &c) in chars.iter().enumerate() {
        if c.is_ascii_alphabetic() {
            has_ascii_alpha = true;
        }
        if ('\u{AC00}'..='\u{D7AF}').contains(&c) {
            hangul_syllables += 1;
            has_cjk_or_hangul = true;
        } else if ('\u{3131}'..='\u{318E}').contains(&c) {
            if c != 'ㅋ' && c != 'ㅎ' {
                broken_jamo += 1;
            }
        } else if ('\u{3040}'..='\u{9FFF}').contains(&c) {
            has_cjk_or_hangul = true;
        }
        if c == '.' && i > 0 && i + 1 < chars.len() && chars[i - 1].is_ascii_alphanumeric() && chars[i + 1].is_ascii_alphanumeric() {
            mid_dots += 1;
        }
        if c.is_ascii_digit() && (chars.iter().any(|x| x.is_ascii_alphabetic()) || count_kana_letters(trimmed) > 0) {
            mixed_alnum_noise += 1;
        }
    }
    // Reject obvious OCR soup like "Oku.of.d早みの", "Hold.cdL21444", "o T의", or broken jamo "ㅈ ㅜ" / "ㄹ ㅁ"
    mid_dots >= 1
        || mixed_alnum_noise >= 3
        || broken_jamo >= 1
        || (has_ascii_alpha && has_cjk_or_hangul && chars.len() <= 18 && count_kana_letters(trimmed) >= 1)
        || (has_ascii_alpha && hangul_syllables == 1 && chars.len() <= 8)
}

pub fn has_meaningful_text(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut alpha_or_cjk = 0usize;
    let mut digits = 0usize;
    for c in trimmed.chars() {
        if c.is_ascii_alphabetic()
            || ('\u{00C0}'..='\u{017F}').contains(&c)
            || ('\u{3040}'..='\u{9FFF}').contains(&c)
            || ('\u{AC00}'..='\u{D7AF}').contains(&c)
        {
            alpha_or_cjk += 1;
        } else if c.is_ascii_digit() {
            digits += 1;
        }
    }
    alpha_or_cjk >= 2 || (alpha_or_cjk >= 1 && alpha_or_cjk + digits >= 2)
}

/// Instant pure-CPU contrast-aware projection line splitter for stacked horizontal speech bubbles & glow captions.
fn split_horizontal_lines_by_projection(crop: &DynamicImage) -> Vec<DynamicImage> {
    let rgb = crop.to_rgb8();
    let w = rgb.width();
    let h = rgb.height();
    if w < 16 || h < 20 {
        return Vec::new();
    }

    let x_pad = (w / 10).clamp(3, 12);
    let active_w = w.saturating_sub(2 * x_pad).max(1);
    let mut interior_lums = Vec::with_capacity(((active_w * h) / 4).max(16) as usize);
    for y in (0..h).step_by(2) {
        for x in (x_pad..w.saturating_sub(x_pad)).step_by(2) {
            let p = rgb.get_pixel(x, y);
            interior_lums.push(0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]));
        }
    }
    interior_lums.sort_by(|a, b| a.total_cmp(b));
    let n = interior_lums.len().max(1);
    let p50 = interior_lums[n / 2];
    let p95 = interior_lums[(n * 95) / 100];
    let bright_cnt = interior_lums.iter().filter(|&&l| l > 175.0).count();
    let is_white_on_dark = p50 < 95.0 && p95 >= 165.0 && (bright_cnt * 100 / n) < 42;

    let mut row_has_ink = vec![false; h as usize];
    let mut row_lums = Vec::with_capacity(active_w as usize);
    for y in 0..h {
        row_lums.clear();
        for x in x_pad..w.saturating_sub(x_pad) {
            let p = rgb.get_pixel(x, y);
            row_lums.push(0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]));
        }
        let mut sorted = row_lums.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let row_bg = sorted[(sorted.len() * 85) / 100];
        let mut ink = 0u32;
        for &l in &row_lums {
            let is_stroke = if is_white_on_dark {
                l >= (p50 + 55.0).max(165.0)
            } else {
                // Dark letter strokes contrast sharply against local bright paper/white glow;
                // glow halos themselves stay bright (>105) and never trigger false ink bands.
                l <= 105.0 && (row_bg - l) >= 48.0
            };
            if is_stroke {
                ink += 1;
            }
        }
        row_has_ink[y as usize] = ink >= 2 && (ink * 100 / active_w) < 82;
    }

    let mut spans: Vec<(u32, u32)> = Vec::new();
    let mut start: Option<u32> = None;
    let mut gap = 0u32;
    for y in 0..h {
        if row_has_ink[y as usize] {
            if start.is_none() {
                start = Some(y);
            }
            gap = 0;
        } else if let Some(st) = start {
            gap += 1;
            if gap >= 2 {
                let end = y + 1 - gap;
                if end.saturating_sub(st) >= 8 {
                    spans.push((st, end));
                }
                start = None;
                gap = 0;
            }
        }
    }
    if let Some(st) = start
        && h.saturating_sub(st) >= 8
    {
        spans.push((st, h));
    }

    if spans.len() < 2 || spans.len() > 8 {
        return Vec::new();
    }

    // Prevent large single square Hangul glyphs (like `우`, `주`) from being sliced at their internal vowel gap (`ㅇ` vs `ㅜ`)
    if h >= (w * 9) / 10 && w >= 90 && spans.len() == 2 {
        let gap = spans[1].0.saturating_sub(spans[0].1);
        let max_sh = (spans[0].1 - spans[0].0).max(spans[1].1 - spans[1].0);
        if gap < max_sh / 3 {
            return Vec::new();
        }
    }

    let n_spans = spans.len();
    (0..n_spans)
        .map(|i| {
            let (y0, y1) = spans[i];
            let prev_end = if i > 0 { spans[i - 1].1 } else { 0 };
            let next_start = if i + 1 < n_spans { spans[i + 1].0 } else { h };
            let min_py0 = if i > 0 { u32::midpoint(prev_end, y0) } else { 0 };
            let max_py1 = if i + 1 < n_spans { u32::midpoint(y1, next_start) } else { h };
            let py0 = y0.saturating_sub(6).max(min_py0);
            let py1 = (y1 + 6).min(h).min(max_py1);

            // Trim excessive blank horizontal gutters per line span (prevents CTC phantom chars on short centered lines)
            let mut min_x = w;
            let mut max_x = 0u32;
            for x in x_pad..w.saturating_sub(x_pad) {
                let mut col_lums = Vec::with_capacity((y1 - y0).max(1) as usize);
                for y in y0..y1 {
                    let p = rgb.get_pixel(x, y);
                    col_lums.push(0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]));
                }
                let mut sorted_col = col_lums.clone();
                sorted_col.sort_by(|a, b| a.total_cmp(b));
                let col_bg = sorted_col[(sorted_col.len() * 85) / 100];
                let has_ink = col_lums.iter().any(|&l| {
                    if is_white_on_dark {
                        l >= (p50 + 55.0).max(165.0)
                    } else {
                        l <= 105.0 && (col_bg - l) >= 48.0
                    }
                });
                if has_ink {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x + 1);
                }
            }
            let (px0, px1) = if max_x > min_x && (max_x - min_x) >= 8 {
                (min_x.saturating_sub(10), (max_x + 10).min(w))
            } else {
                (0, w)
            };
            crop.crop_imm(px0, py0, (px1 - px0).max(1), (py1 - py0).max(1))
        })
        .collect()
}

/// Groups 2D stroke components of a vertical Korean column (e.g. side credits or stacked title)
/// into whole square Hangul glyph blocks and stitches them left-to-right onto one horizontal strip
/// so `ppocr_v5_ko_rec` reads complete words without splitting `ㅈ` from `ㅜ` or `리` from `ㅁ`.
fn stitch_vertical_hangul_into_strip(crop: &DynamicImage) -> Option<DynamicImage> {
    let rgb = crop.to_rgb8();
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    if w < 12 || h < 24 {
        return None;
    }

    let mut lums = Vec::with_capacity((w * h) / 4);
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let p = rgb.get_pixel(x as u32, y as u32);
            lums.push(0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]));
        }
    }
    if lums.is_empty() {
        return None;
    }
    lums.sort_by(|a, b| a.total_cmp(b));
    let n = lums.len();
    let p50 = lums[n / 2];
    let p95 = lums[(n * 95) / 100];
    let bright_cnt = lums.iter().filter(|&&l| l > 175.0).count();
    let is_white_on_dark = p50 < 95.0 && p95 >= 165.0 && (bright_cnt * 100 / n) < 42;

    let mut mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = rgb.get_pixel(x as u32, y as u32);
            let l = 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
            mask[y * w + x] = if is_white_on_dark {
                l >= (p50 + 55.0).max(165.0)
            } else {
                l <= (p50 - 45.0).clamp(90.0, 175.0)
            };
        }
    }

    let mut comps: Vec<LineBox> = connected_components(&mask, w, h)
        .into_iter()
        .filter(|b| (b.x2 - b.x1) >= 4 || (b.y2 - b.y1) >= 4)
        .collect();
    if comps.len() < 2 {
        return None;
    }

    // Estimate single character block scale from column width vs big display glyph dimensions
    let char_unit: f32 = if w <= 72 {
        (w as f32 * 0.95).max(18.0)
    } else {
        let mut sizes: Vec<u32> = comps
            .iter()
            .map(|c| (c.x2 - c.x1).max(c.y2 - c.y1))
            .filter(|&s| s >= 20)
            .collect();
        sizes.sort_unstable();
        if sizes.is_empty() {
            (w as f32 * 0.65).clamp(24.0, 160.0)
        } else {
            let q75 = sizes[(sizes.len() * 3) / 4];
            (q75 as f32 * 1.15).max(w as f32 * 0.55).clamp(32.0, 170.0)
        }
    };

    comps.sort_by_key(|c| (c.y1, c.x1));
    let mut glyphs: Vec<LineBox> = Vec::new();
    for c in comps {
        let mut merged = false;
        if let Some(prev) = glyphs.last_mut() {
            let nx1 = prev.x1.min(c.x1);
            let ny1 = prev.y1.min(c.y1);
            let nx2 = prev.x2.max(c.x2);
            let ny2 = prev.y2.max(c.y2);
            let comb_h = (ny2 - ny1) as f32;
            let comb_w = (nx2 - nx1) as f32;
            let v_gap = c.y1.saturating_sub(prev.y2) as f32;
            let y_overlap = prev.y2.min(c.y2).saturating_sub(prev.y1.max(c.y1)) as f32;
            let min_h = (prev.y2 - prev.y1).min(c.y2 - c.y1).max(1) as f32;
            let horiz_gap = c.x1.saturating_sub(prev.x2).max(prev.x1.saturating_sub(c.x2)) as f32;
            let pw = (prev.x2 - prev.x1) as f32;
            let cw_c = (c.x2 - c.x1) as f32;
            let ph_c = (prev.y2 - prev.y1) as f32;
            let ch_c = (c.y2 - c.y1) as f32;
            let has_thin_stroke = pw.min(cw_c) < char_unit * 0.34 || ph_c.min(ch_c) < char_unit * 0.34;
            let same_row_syllable = has_thin_stroke
                && (y_overlap / min_h) >= 0.35
                && horiz_gap <= (char_unit * 0.40).max(16.0)
                && comb_w <= (w as f32).min(char_unit * 1.65);
            let same_vert_syllable = comb_h <= char_unit * 1.28
                && comb_w <= (w as f32).min(char_unit * 1.55)
                && v_gap <= (char_unit * 0.25).max(5.0);
            if same_row_syllable || same_vert_syllable {
                prev.x1 = nx1;
                prev.y1 = ny1;
                prev.x2 = nx2;
                prev.y2 = ny2;
                merged = true;
            }
        }
        if !merged {
            glyphs.push(c);
        }
    }

    let min_dim = (char_unit * 0.25).max(6.0) as u32;
    glyphs.retain(|g| (g.y2 - g.y1) >= min_dim && (g.x2 - g.x1) >= min_dim / 2);
    if glyphs.len() < 2 || glyphs.len() > 20 {
        return None;
    }

    let th = 44u32;
    let gap = 6u32;
    let pad = 8u32;
    let mut scaled: Vec<image::RgbImage> = Vec::with_capacity(glyphs.len());
    let mut total_w = pad * 2;
    for g in &glyphs {
        let gx1 = g.x1.saturating_sub(2);
        let gy1 = g.y1.saturating_sub(2);
        let gx2 = (g.x2 + 2).min(w as u32);
        let gy2 = (g.y2 + 2).min(h as u32);
        let gc = crop.crop_imm(gx1, gy1, (gx2 - gx1).max(1), (gy2 - gy1).max(1));
        let gw = (((gc.width() as f32 * th as f32) / gc.height().max(1) as f32).round() as u32).clamp(10, 64);
        let mut g_rgb = gc.resize_exact(gw, th, FilterType::Triangle).to_rgb8();
        if is_white_on_dark {
            for p in g_rgb.pixels_mut() {
                p[0] = 255 - p[0];
                p[1] = 255 - p[1];
                p[2] = 255 - p[2];
            }
        }
        total_w += gw + gap;
        scaled.push(g_rgb);
    }

    let mut strip = image::RgbImage::from_pixel(total_w, th + pad * 2, image::Rgb([245, 245, 245]));
    let mut cur_x = pad;
    for g in scaled {
        let gw = g.width();
        image::imageops::replace(&mut strip, &g, i64::from(cur_x), i64::from(pad));
        cur_x += gw + gap;
    }
    Some(DynamicImage::ImageRgb8(strip))
}

fn connected_components(mask: &[bool], w: usize, h: usize) -> Vec<LineBox> {
    let mut visited = vec![false; w * h];
    let mut boxes = Vec::new();
    let mut stack = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !mask[idx] || visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((x, y));
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (x, y, x, y);
            while let Some((cx, cy)) = stack.pop() {
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);

                for ny in cy.saturating_sub(1)..=(cy + 1).min(h - 1) {
                    for nx in cx.saturating_sub(1)..=(cx + 1).min(w - 1) {
                        let nidx = ny * w + nx;
                        if mask[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
            boxes.push(LineBox {
                x1: min_x as u32,
                y1: min_y as u32,
                x2: (max_x + 1) as u32,
                y2: (max_y + 1) as u32,
            });
        }
    }
    boxes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_broken_jamo_and_keeps_chapter_markers() {
        assert!(looks_like_ascii_gibberish("o T의"));
        assert!(looks_like_ascii_gibberish("JI'S ㅈ ㅜ"));
        assert!(looks_like_ascii_gibberish("Oku.of.d早みの"));
        assert!(!looks_like_ascii_gibberish("-1화-"));
        assert!(has_meaningful_text("-1화-"));
        assert!(!has_meaningful_text("..."));
    }
}
