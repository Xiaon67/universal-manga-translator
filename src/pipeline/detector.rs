use anyhow::{Context, Result};
use image::{DynamicImage, imageops::FilterType};
use ndarray::Array4;
use ort::{ep, environment::Environment, session::Session, value::TensorRef};
use std::path::Path;
use std::sync::Mutex;

use super::tiler::{RawBubbleBox, merge_tile_boxes};

pub struct DetectorResult {
    pub boxes: Vec<RawBubbleBox>,
    pub text_mask: Vec<u8>, // orig_w * orig_h, 0..255
}

pub struct ComicTextDetector {
    session: Mutex<Session>,
    conf_thresh: f32,
    nms_thresh: f32,
}

impl ComicTextDetector {
    pub fn load(env: &Environment, model_path: &Path, use_gpu: bool, conf_thresh: f32, nms_thresh: f32) -> Result<Self> {
        let mut builder = Session::builder(env).map_err(|e| anyhow::anyhow!("{e}"))?;
        if use_gpu {
            builder = builder
                .with_execution_providers([ep::DirectML::default().build()])
                .unwrap_or_else(|e| e.recover());
        }
        let session = builder
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(model_path)
            .with_context(|| format!("Failed to load comic-text-detector from {}", model_path.display()))?;

        tracing::info!(
            "Loaded comic-text-detector (inputs: {:?}, outputs: {:?})",
            session.inputs().iter().map(|i| i.name()).collect::<Vec<_>>(),
            session.outputs().iter().map(|o| o.name()).collect::<Vec<_>>()
        );

        Ok(Self {
            session: Mutex::new(session),
            conf_thresh,
            nms_thresh,
        })
    }

    pub fn detect(&self, img: &DynamicImage) -> Result<DetectorResult> {
        const INPUT_SIZE: u32 = 1024;
        let orig_w = img.width().max(1);
        let orig_h = img.height().max(1);

        let scale = (INPUT_SIZE as f32 / orig_w as f32).min(INPUT_SIZE as f32 / orig_h as f32);
        let new_w = ((orig_w as f32 * scale).round() as u32).clamp(1, INPUT_SIZE);
        let new_h = ((orig_h as f32 * scale).round() as u32).clamp(1, INPUT_SIZE);

        let resized = img.resize_exact(new_w, new_h, FilterType::Triangle).to_rgb8();

        let mut input = Array4::<f32>::zeros((1, 3, INPUT_SIZE as usize, INPUT_SIZE as usize));
        for y in 0..new_h {
            for x in 0..new_w {
                let p = resized.get_pixel(x, y);
                input[[0, 0, y as usize, x as usize]] = f32::from(p[0]) / 255.0;
                input[[0, 1, y as usize, x as usize]] = f32::from(p[1]) / 255.0;
                input[[0, 2, y as usize, x as usize]] = f32::from(p[2]) / 255.0;
            }
        }

        let mut sess = self.session.lock().map_err(|_| anyhow::anyhow!("detector mutex poisoned"))?;
        let outputs = sess.run(ort::inputs![TensorRef::from_array_view(&input)?])?;

        // Extract `blk` (YOLO detections) and `seg` (text mask) by name or positional fallback
        let blk_val = outputs.get("blk").or_else(|| outputs.get("output0")).unwrap_or(&outputs[0]);
        let blk_arr = blk_val.try_extract_array::<f32>()?;
        let blk_shape = blk_arr.shape();

        let mut raw_boxes: Vec<RawBubbleBox> = Vec::new();
        if blk_shape.len() == 3 && blk_shape[2] >= 6 {
            let n = blk_shape[1];
            let attrs = blk_shape[2];
            for i in 0..n {
                let cx = blk_arr[[0, i, 0]];
                let cy = blk_arr[[0, i, 1]];
                let bw = blk_arr[[0, i, 2]];
                let bh = blk_arr[[0, i, 3]];
                let obj = blk_arr[[0, i, 4]];
                let mut best_cls = 0usize;
                let mut best_cls_p = 1.0f32;
                if attrs > 5 {
                    best_cls_p = 0.0;
                    for c in 5..attrs {
                        let p = blk_arr[[0, i, c]];
                        if p > best_cls_p {
                            best_cls_p = p;
                            best_cls = c - 5;
                        }
                    }
                }
                let conf = obj * best_cls_p;
                if conf < self.conf_thresh || bw <= 2.0 || bh <= 2.0 {
                    continue;
                }
                let x1 = ((cx - bw * 0.5) / scale).clamp(0.0, orig_w as f32);
                let y1 = ((cy - bh * 0.5) / scale).clamp(0.0, orig_h as f32);
                let x2 = ((cx + bw * 0.5) / scale).clamp(0.0, orig_w as f32);
                let y2 = ((cy + bh * 0.5) / scale).clamp(0.0, orig_h as f32);
                if (x2 - x1) >= 6.0 && (y2 - y1) >= 6.0 {
                    raw_boxes.push(RawBubbleBox {
                        x1,
                        y1,
                        x2,
                        y2,
                        score: conf,
                        is_sfx: best_cls == 1,
                    });
                }
            }
        }

        let boxes = merge_tile_boxes(raw_boxes, self.nms_thresh);

        // Extract segmentation mask `seg` ONLY inside detected boxes (+4px pad) for speed
        let mut text_mask = vec![0u8; (orig_w * orig_h) as usize];
        if !boxes.is_empty()
            && let Some(seg_val) = outputs.get("seg").or_else(|| if outputs.len() >= 3 { Some(&outputs[2]) } else { None })
            && let Ok(seg_arr) = seg_val.try_extract_array::<f32>()
        {
            let s_shape = seg_arr.shape();
            if s_shape.len() == 4 {
                let sh = s_shape[2] as f32;
                let sw = s_shape[3] as f32;
                let mask_scale_x = sw / INPUT_SIZE as f32;
                let mask_scale_y = sh / INPUT_SIZE as f32;
                for b in &boxes {
                    let bx1 = (b.x1.floor() as u32).saturating_sub(4);
                    let by1 = (b.y1.floor() as u32).saturating_sub(4);
                    let bx2 = ((b.x2.ceil() as u32) + 4).min(orig_w);
                    let by2 = ((b.y2.ceil() as u32) + 4).min(orig_h);
                    for oy in by1..by2 {
                        let my = ((oy as f32 * scale) * mask_scale_y).floor() as usize;
                        if my >= s_shape[2] {
                            continue;
                        }
                        for ox in bx1..bx2 {
                            let mx = ((ox as f32 * scale) * mask_scale_x).floor() as usize;
                            if mx >= s_shape[3] {
                                continue;
                            }
                            let v = seg_arr[[0, 0, my, mx]];
                            let prob = if !(0.0..=1.0).contains(&v) {
                                1.0 / (1.0 + (-v).exp())
                            } else {
                                v
                            };
                            text_mask[(oy * orig_w + ox) as usize] = (prob.clamp(0.0, 1.0) * 255.0) as u8;
                        }
                    }
                }
            }
        }

        Ok(DetectorResult { boxes, text_mask })
    }

    pub fn warmup(&self) {
        let input = Array4::<f32>::zeros((1, 3, 1024, 1024));
        if let Ok(mut sess) = self.session.lock()
            && let Ok(t) = TensorRef::from_array_view(&input)
        {
            let _ = sess.run(ort::inputs![t]);
        }
    }
}

/// Sort bubbles into natural reading order:
/// - "manga": Right-to-left columns, top-to-bottom within rows
/// - "manhwa": Top-to-bottom, left-to-right
pub fn sort_reading_order(boxes: &mut [RawBubbleBox], mode: &str) {
    if mode == "manga" {
        boxes.sort_by(|a, b| {
            let ay = (a.y1 + a.y2) * 0.5;
            let by = (b.y1 + b.y2) * 0.5;
            let y_band = 140.0;
            let a_row = (ay / y_band).floor() as i32;
            let b_row = (by / y_band).floor() as i32;
            if a_row != b_row {
                a_row.cmp(&b_row)
            } else {
                // Right-to-left within band
                b.x2.total_cmp(&a.x2)
            }
        });
    } else {
        boxes.sort_by(|a, b| {
            let ay = a.y1;
            let by = b.y1;
            if (ay - by).abs() > 45.0 {
                ay.total_cmp(&by)
            } else {
                a.x1.total_cmp(&b.x1)
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_manga_rtl_and_manhwa_top_down() {
        let b_left = RawBubbleBox { x1: 50.0, y1: 100.0, x2: 150.0, y2: 200.0, score: 0.9, is_sfx: false };
        let b_right = RawBubbleBox { x1: 450.0, y1: 110.0, x2: 550.0, y2: 210.0, score: 0.9, is_sfx: false };

        let mut manga = vec![b_left.clone(), b_right.clone()];
        sort_reading_order(&mut manga, "manga");
        assert_eq!(manga[0].x1, 450.0);

        let mut manhwa = vec![b_right, b_left];
        sort_reading_order(&mut manhwa, "manhwa");
        assert_eq!(manhwa[0].x1, 50.0);
    }
}
