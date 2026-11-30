use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{DynamicImage, ImageBuffer, Rgba};
use std::collections::VecDeque;
use std::io::Cursor;

#[derive(Debug, Clone)]
pub struct CleanBubbleStyle {
    pub bg_color: String,
    pub text_color: String,
    pub is_dark_bg: bool,
    pub is_uniform_bubble: bool,
    pub expanded_box: (u32, u32, u32, u32),
    pub patch_data_url: Option<String>,
}

fn color_dist_sq(a: [u8; 3], b: [u8; 3]) -> i32 {
    let dr = i32::from(a[0]) - i32::from(b[0]);
    let dg = i32::from(a[1]) - i32::from(b[1]);
    let db = i32::from(a[2]) - i32::from(b[2]);
    dr * dr + dg * dg + db * db
}

fn luma(rgb: [u8; 3]) -> f32 {
    0.299 * f32::from(rgb[0]) + 0.587 * f32::from(rgb[1]) + 0.114 * f32::from(rgb[2])
}

/// Expands a tight text-block bounding box outward inside a uniform speech bubble/box interior
/// until reaching the contrasting bubble border (keeping a small inner safety margin).
fn expand_uniform_bubble_box(
    rgba: &image::RgbaImage,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    bg: [u8; 3],
) -> (u32, u32, u32, u32) {
    let pw = rgba.width();
    let ph = rgba.height();
    let bw = x2.saturating_sub(x1).max(1);
    let bh = y2.saturating_sub(y1).max(1);
    // Keep already-large unboxed display/title regions compact so they never expand across adjacent columns
    let (max_dx, max_dy) = if bw >= 180 && bh >= 280 {
        (24u32, 24u32)
    } else {
        ((bw * 3).clamp(80, 220), (bh * 2).clamp(64, 150))
    };
    const TOL_SQ: i32 = 28 * 28;

    let scan_ys = [
        y1 + bh / 6,
        y1 + bh / 3,
        y1 + bh / 2,
        y1 + (bh * 2) / 3,
        y1 + (bh * 5) / 6,
    ];

    let mut left_vals = Vec::with_capacity(5);
    let mut right_vals = Vec::with_capacity(5);
    for &sy in &scan_ys {
        if sy >= ph {
            continue;
        }
        let sx_l = x1.saturating_sub(5);
        let mut l = 0u32;
        while l < max_dx && sx_l > l + 2 {
            let p = rgba.get_pixel(sx_l - l - 1, sy);
            if color_dist_sq([p[0], p[1], p[2]], bg) > TOL_SQ {
                break;
            }
            l += 1;
        }
        left_vals.push(l);

        let sx_r = (x2 + 5).min(pw.saturating_sub(1));
        let mut r = 0u32;
        while r < max_dx && sx_r + r + 2 < pw {
            let p = rgba.get_pixel(sx_r + r, sy);
            if color_dist_sq([p[0], p[1], p[2]], bg) > TOL_SQ {
                break;
            }
            r += 1;
        }
        right_vals.push(r);
    }

    let scan_xs = [x1 + bw / 4, x1 + bw / 2, x1 + (bw * 3) / 4];
    let mut up_vals = Vec::with_capacity(3);
    let mut down_vals = Vec::with_capacity(3);
    for &sx in &scan_xs {
        if sx >= pw {
            continue;
        }
        let sy_u = y1.saturating_sub(2);
        let mut u = 0u32;
        while u < max_dy && sy_u > u + 2 {
            let p = rgba.get_pixel(sx, sy_u - u - 1);
            if color_dist_sq([p[0], p[1], p[2]], bg) > TOL_SQ {
                break;
            }
            u += 1;
        }
        up_vals.push(u);

        let sy_d = (y2 + 2).min(ph.saturating_sub(1));
        let mut d = 0u32;
        while d < max_dy && sy_d + d + 2 < ph {
            let p = rgba.get_pixel(sx, sy_d + d);
            if color_dist_sq([p[0], p[1], p[2]], bg) > TOL_SQ {
                break;
            }
            d += 1;
        }
        down_vals.push(d);
    }

    // Use strict minimum clean clearance so expanded text boxes never cross oval curves or figure-8 pinch dividers
    let min_val = |v: Vec<u32>| -> u32 { v.into_iter().min().unwrap_or(0) };

    let left_steps = min_val(left_vals);
    let right_steps = min_val(right_vals);
    let up_steps = min_val(up_vals);
    let down_steps = min_val(down_vals);

    let nx1 = x1.saturating_sub((left_steps * 68) / 100);
    let nx2 = (x2 + (right_steps * 68) / 100).min(pw);
    let ny1 = y1.saturating_sub((up_steps * 55) / 100);
    let ny2 = (y2 + (down_steps * 55) / 100).min(ph);
    (nx1, ny1, nx2.max(nx1 + 1), ny2.max(ny1 + 1))
}

/// Estimates true background color immediately behind the text glyphs without letting
/// outer dark gutters or unmasked dense ink strokes bias the estimate.
fn estimate_text_background(
    rgba: &image::RgbaImage,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    text_mask: Option<&[u8]>,
    page_w: u32,
    page_h: u32,
) -> ([u8; 3], f32, bool) {
    let mut masked_cnt = 0usize;
    let mut clean_inside: Vec<[u8; 3]> = Vec::new();
    let mut ring_samples: Vec<[u8; 3]> = Vec::new();

    // Shrink by 2px inside box if large enough so box borders sitting on `x1/y1/x2/y2` are skipped
    let bw = x2.saturating_sub(x1);
    let bh = y2.saturating_sub(y1);
    let ix0 = if bw > 14 { x1 + 2 } else { x1 };
    let iy0 = if bh > 14 { y1 + 2 } else { y1 };
    let ix1 = if bw > 14 { x2 - 2 } else { x2 };
    let iy1 = if bh > 14 { y2 - 2 } else { y2 };

    for y in iy0..iy1 {
        for x in ix0..ix1 {
            let m = text_mask
                .and_then(|mk| mk.get((y * page_w + x) as usize))
                .copied()
                .unwrap_or(0);
            if m > 36 {
                masked_cnt += 1;
            } else {
                let p = rgba.get_pixel(x, y);
                clean_inside.push([p[0], p[1], p[2]]);
            }
        }
    }

    // 1..4px ring immediately around text box (used when seg mask is sparse, e.g., rescue boxes)
    let rx0 = x1.saturating_sub(4);
    let ry0 = y1.saturating_sub(4);
    let rx1 = (x2 + 4).min(page_w);
    let ry1 = (y2 + 4).min(page_h);
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            if x >= x1 && x < x2 && y >= y1 && y < y2 {
                continue;
            }
            let m = text_mask
                .and_then(|mk| mk.get((y * page_w + x) as usize))
                .copied()
                .unwrap_or(0);
            if m <= 36 {
                let p = rgba.get_pixel(x, y);
                ring_samples.push([p[0], p[1], p[2]]);
            }
        }
    }

    let has_seg = masked_cnt >= 10 && !clean_inside.is_empty();
    if has_seg {
        let (med, ratio) = median_and_inlier_ratio(&clean_inside);
        return (med, ratio, true);
    }

    // Sparse seg fallback: inspect clean perimeter + majority background cluster inside box
    let mut combined = if !clean_inside.is_empty() {
        clean_inside
    } else {
        ring_samples.clone()
    };
    if !ring_samples.is_empty() && combined.len() < 4000 {
        // Weight interior twice vs ring so outside panel gutters cannot invert small boxes inside borders
        let mut weighted = combined.clone();
        weighted.extend_from_slice(&combined);
        weighted.extend_from_slice(&ring_samples);
        combined = weighted;
    }
    let (med, ratio) = dominant_cluster_or_median(&combined);
    (med, ratio, false)
}

/// Identifies all foreground text stroke pixels inside `[ex1..ex2, ey1..ey2]` while strictly
/// protecting outer panel/bubble borders and leaving non-text space untouched.
fn build_erase_mask(
    rgba: &image::RgbaImage,
    ex1: u32,
    ey1: u32,
    ex2: u32,
    ey2: u32,
    raw_x1: u32,
    raw_y1: u32,
    raw_x2: u32,
    raw_y2: u32,
    text_mask: Option<&[u8]>,
    page_w: u32,
    bg_rgb: [u8; 3],
    has_seg: bool,
) -> Vec<bool> {
    let pw = (ex2 - ex1) as usize;
    let ph = (ey2 - ey1) as usize;
    let mut seed = vec![false; pw * ph];

    // Region where foreign text glyphs live (raw text box padded by 6px so descenders/hangul tails never linger, clipped to patch bounds)
    let tx0 = raw_x1.saturating_sub(6).max(ex1);
    let ty0 = raw_y1.saturating_sub(6).max(ey1);
    let tx1 = (raw_x2 + 6).min(ex2);
    let ty1 = (raw_y2 + 6).min(ey2);

    // Candidate pixels strongly contrasting from `bg_rgb` inside the text zone
    let rw = tx1.saturating_sub(tx0) as usize;
    let rh = ty1.saturating_sub(ty0) as usize;
    let mut contrast = vec![false; rw * rh];
    let mut seg_mask_box = vec![false; rw * rh];

    const STROKE_DIST_SQ: i32 = 33 * 33;
    for ry in 0..rh {
        let gy = ty0 + ry as u32;
        for rx in 0..rw {
            let gx = tx0 + rx as u32;
            let idx = ry * rw + rx;
            let seg_v = text_mask
                .and_then(|mk| mk.get((gy * page_w + gx) as usize))
                .copied()
                .unwrap_or(0);
            if seg_v > 28 {
                seg_mask_box[idx] = true;
            }
            let p = rgba.get_pixel(gx, gy);
            if color_dist_sq([p[0], p[1], p[2]], bg_rgb) > STROKE_DIST_SQ {
                contrast[idx] = true;
            }
        }
    }

    // Inspect rim-touching `contrast` components: only treat long frame-spanning components (>=55% edge)
    // as panel/bubble borders; keep small rim-touching glyph fragments so no dot specks remain behind.
    let mut border_connected = vec![false; rw * rh];
    let mut visited_rim = vec![false; rw * rh];
    let mut queue: VecDeque<usize> = VecDeque::new();
    for ry in 0..rh {
        for rx in 0..rw {
            if ry != 0 && ry + 1 != rh && rx != 0 && rx + 1 != rw {
                continue;
            }
            let start = ry * rw + rx;
            if !contrast[start] || seg_mask_box[start] || visited_rim[start] {
                continue;
            }
            visited_rim[start] = true;
            queue.push_back(start);
            let mut comp = Vec::new();
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (rx, ry, rx, ry);
            while let Some(cur) = queue.pop_front() {
                comp.push(cur);
                let cx = cur % rw;
                let cy = cur / rw;
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < rw && (ny as usize) < rh {
                        let nidx = ny as usize * rw + nx as usize;
                        if contrast[nidx] && !seg_mask_box[nidx] && !visited_rim[nidx] {
                            visited_rim[nidx] = true;
                            queue.push_back(nidx);
                        }
                    }
                }
            }
            let span_w = max_x - min_x + 1;
            let span_h = max_y - min_y + 1;
            if span_w * 100 >= rw * 55 || span_h * 100 >= rh * 55 {
                for idx in comp {
                    border_connected[idx] = true;
                }
            }
        }
    }

    // Union: seg pixels + isolated interior high-contrast text strokes
    for ry in 0..rh {
        let py = (ty0 - ey1) as usize + ry;
        for rx in 0..rw {
            let idx = ry * rw + rx;
            let px = (tx0 - ex1) as usize + rx;
            let is_text = seg_mask_box[idx] || (!has_seg && contrast[idx] && !border_connected[idx])
                || (has_seg && contrast[idx] && !border_connected[idx]);
            if is_text {
                seed[py * pw + px] = true;
            }
        }
    }

    // Dilate by up to 3px cleanly into background-toned pixels so anti-aliased glyph halos
    // vanish completely without encroaching on contrasting bubble borders.
    let mut dilated = seed.clone();
    const SAFE_EXPAND_SQ: i32 = 48 * 48;
    for py in 0..ph {
        for px in 0..pw {
            if seed[py * pw + px] {
                continue;
            }
            let gx = ex1 + px as u32;
            let gy = ey1 + py as u32;
            let in_text_box = gx >= raw_x1 && gx < raw_x2 && gy >= raw_y1 && gy < raw_y2;
            let p = rgba.get_pixel(gx, gy);
            let near_bg = color_dist_sq([p[0], p[1], p[2]], bg_rgb) <= SAFE_EXPAND_SQ;
            if !in_text_box && !near_bg {
                continue;
            }

            'outer: for dy in -4i32..=4 {
                for dx in -4i32..=4 {
                    if dx * dx + dy * dy > 17 {
                        continue;
                    }
                    let nx = px as i32 + dx;
                    let ny = py as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < pw && (ny as usize) < ph {
                        if seed[ny as usize * pw + nx as usize] {
                            dilated[py * pw + px] = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
    }

    dilated
}

/// Selective stroke eraser for floating captions / SFX over textured or glowing art (`!is_uniform_bubble`):
/// erases ONLY segmentation-masked glyph strokes and their tight halo so background gradients stay 100% original.
fn build_sfx_stroke_mask(
    rgba: &image::RgbaImage,
    ex1: u32,
    ey1: u32,
    ex2: u32,
    ey2: u32,
    text_mask: &[u8],
    page_w: u32,
) -> Vec<bool> {
    let pw = (ex2 - ex1) as usize;
    let ph = (ey2 - ey1) as usize;
    let mut seed = vec![false; pw * ph];

    for py in 0..ph {
        let gy = ey1 + py as u32;
        for px in 0..pw {
            let gx = ex1 + px as u32;
            let seg_v = text_mask.get((gy * page_w + gx) as usize).copied().unwrap_or(0);
            if seg_v > 14 {
                seed[py * pw + px] = true;
            }
        }
    }

    // Grow by up to 3px into crisp dark/bright glyph edges right next to `seed` (and catch trailing ellipsis dots)
    let mut dilated = seed.clone();
    for py in 0..ph {
        for px in 0..pw {
            if seed[py * pw + px] {
                continue;
            }
            let p = rgba.get_pixel(ex1 + px as u32, ey1 + py as u32);
            let pl = luma([p[0], p[1], p[2]]);
            let mut near_seed = false;
            let mut ring_max = 0.0f32;
            let mut ring_min = 255.0f32;
            for dy in -4i32..=4 {
                for dx in -4i32..=4 {
                    let nx = px as i32 + dx;
                    let ny = py as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < pw && (ny as usize) < ph {
                        let nidx = ny as usize * pw + nx as usize;
                        if dx.abs() <= 3 && dy.abs() <= 3 && seed[nidx] {
                            near_seed = true;
                        }
                        if !seed[nidx] {
                            let np = rgba.get_pixel(ex1 + nx as u32, ey1 + ny as u32);
                            let nl = luma([np[0], np[1], np[2]]);
                            ring_max = ring_max.max(nl);
                            ring_min = ring_min.min(nl);
                        }
                    }
                }
            }
            // Only dilate pixel if touching segmentation stroke AND strongly contrasts (anti-aliased letter rim / dots)
            if near_seed && ((ring_max - pl) >= 34.0 || (pl - ring_min) >= 34.0) {
                dilated[py * pw + px] = true;
            }
        }
    }
    dilated
}

/// Fast, zero-VRAM surgical CPU text-eraser & bubble style analyzer:
/// Preserves 100% of the original bubble/box shape, corners, frame border, texture, and color,
/// erasing ONLY the foreign text strokes and smoothing them cleanly from adjacent background pixels.
pub fn analyze_and_clean_bubble(
    page: &DynamicImage,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    text_mask: Option<&[u8]>,
    page_w: u32,
    is_sfx: bool,
) -> CleanBubbleStyle {
    let page_h = page.height();
    let rgba = page.to_rgba8();

    let (median_rgb, inlier_ratio, has_seg) =
        estimate_text_background(&rgba, x1, y1, x2, y2, text_mask, page_w, page_h);
    let is_dark_bg = luma(median_rgb) < 128.0;
    let is_uniform_bubble = inlier_ratio >= 0.68;
    let bg_color = format!("#{:02x}{:02x}{:02x}", median_rgb[0], median_rgb[1], median_rgb[2]);
    let text_color = if is_dark_bg { "#f8fafc".into() } else { "#111115".into() };

    let effective_sfx = is_sfx && !is_uniform_bubble;
    let expanded_box = if is_uniform_bubble && !effective_sfx {
        expand_uniform_bubble_box(&rgba, x1, y1, x2, y2, median_rgb)
    } else {
        (x1, y1, x2, y2)
    };
    let (ex1, ey1, ex2, ey2) = expanded_box;
    let pw = (ex2 - ex1).max(1);
    let ph = (ey2 - ey1).max(1);

    let patch_data_url = if (!effective_sfx || (has_seg && !is_uniform_bubble)) && pw <= 1400 && ph <= 1400 {
        let erase_mask = if effective_sfx {
            build_sfx_stroke_mask(&rgba, ex1, ey1, ex2, ey2, text_mask.unwrap_or(&[]), page_w)
        } else {
            build_erase_mask(
                &rgba, ex1, ey1, ex2, ey2, x1, y1, x2, y2, text_mask, page_w, median_rgb, has_seg,
            )
        };
        let w = pw as usize;
        let h = ph as usize;
        let any_erased = erase_mask.iter().any(|&m| m);

        if !any_erased {
            None
        } else {
            // Inpaint ONLY erased pixels using iterative neighbor diffusion from surrounding clean bubble pixels
            let mut work = vec![[0u8; 3]; w * h];
            let mut filled = vec![false; w * h];
            for py in 0..h {
                for px in 0..w {
                    let idx = py * w + px;
                    let p = rgba.get_pixel(ex1 + px as u32, ey1 + py as u32);
                    work[idx] = [p[0], p[1], p[2]];
                    if !erase_mask[idx] {
                        filled[idx] = true;
                    }
                }
            }

            for _pass in 0..16 {
                let mut next_work = work.clone();
                let mut next_filled = filled.clone();
                let mut changed = false;

                for py in 0..h {
                    for px in 0..w {
                        let idx = py * w + px;
                        if filled[idx] {
                            continue;
                        }
                        let mut sr = 0u32;
                        let mut sg = 0u32;
                        let mut sb = 0u32;
                        let mut cnt = 0u32;
                        for dy in -1i32..=1 {
                            for dx in -1i32..=1 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let nx = px as i32 + dx;
                                let ny = py as i32 + dy;
                                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                                    let nidx = ny as usize * w + nx as usize;
                                    if filled[nidx] {
                                        sr += u32::from(work[nidx][0]);
                                        sg += u32::from(work[nidx][1]);
                                        sb += u32::from(work[nidx][2]);
                                        cnt += 1;
                                    }
                                }
                            }
                        }
                        if cnt > 0 {
                            next_work[idx] = [(sr / cnt) as u8, (sg / cnt) as u8, (sb / cnt) as u8];
                            next_filled[idx] = true;
                            changed = true;
                        }
                    }
                }
                work = next_work;
                filled = next_filled;
                if !changed {
                    break;
                }
            }

            // Fill any still-enclosed center holes with estimated bubble background color
            for idx in 0..w * h {
                if !filled[idx] {
                    work[idx] = median_rgb;
                }
            }

            // Gentle 1-pass blur strictly inside erased mask so texture joins seamlessly
            let mut smoothed = work.clone();
            for py in 0..h {
                for px in 0..w {
                    let idx = py * w + px;
                    if !erase_mask[idx] {
                        continue;
                    }
                    let mut sr = 0u32;
                    let mut sg = 0u32;
                    let mut sb = 0u32;
                    let mut cnt = 0u32;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let nx = px as i32 + dx;
                            let ny = py as i32 + dy;
                            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                                let c = work[ny as usize * w + nx as usize];
                                sr += u32::from(c[0]);
                                sg += u32::from(c[1]);
                                sb += u32::from(c[2]);
                                cnt += 1;
                            }
                        }
                    }
                    if cnt > 0 {
                        smoothed[idx] = [(sr / cnt) as u8, (sg / cnt) as u8, (sb / cnt) as u8];
                    }
                }
            }

            // Output transparent-outside PNG: non-erased pixels are alpha=0 so the real bubble
            // shape, corners, tail, border, and halftone show through 100% untouched!
            let mut patch: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(pw, ph);
            for py in 0..h {
                for px in 0..w {
                    let idx = py * w + px;
                    if erase_mask[idx] {
                        let c = smoothed[idx];
                        patch.put_pixel(px as u32, py as u32, Rgba([c[0], c[1], c[2], 255]));
                    } else {
                        // 1px soft feather right outside erased pixels
                        let mut touches_mask = false;
                        for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                            let nx = px as i32 + dx;
                            let ny = py as i32 + dy;
                            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                                if erase_mask[ny as usize * w + nx as usize] {
                                    touches_mask = true;
                                    break;
                                }
                            }
                        }
                        if touches_mask {
                            let c = smoothed[idx];
                            patch.put_pixel(px as u32, py as u32, Rgba([c[0], c[1], c[2], 140]));
                        } else {
                            patch.put_pixel(px as u32, py as u32, Rgba([0, 0, 0, 0]));
                        }
                    }
                }
            }

            let mut buf = Cursor::new(Vec::new());
            if DynamicImage::ImageRgba8(patch)
                .write_to(&mut buf, image::ImageFormat::Png)
                .is_ok()
            {
                Some(format!("data:image/png;base64,{}", STANDARD.encode(buf.into_inner())))
            } else {
                None
            }
        }
    } else {
        None
    };

    CleanBubbleStyle {
        bg_color,
        text_color,
        is_dark_bg,
        is_uniform_bubble,
        expanded_box,
        patch_data_url,
    }
}

fn dominant_cluster_or_median(samples: &[[u8; 3]]) -> ([u8; 3], f32) {
    if samples.is_empty() {
        return ([255, 255, 255], 1.0);
    }
    // 16-bin luma histogram picks true background mode even when text ink is heavy (~40-50%)
    let mut bins = [0usize; 16];
    let mut sums = [[0u64; 3]; 16];
    let step = (samples.len() / 512).max(1);
    let mut total = 0usize;
    for s in samples.iter().step_by(step) {
        let bin = ((luma(*s) / 16.0) as usize).min(15);
        bins[bin] += 1;
        sums[bin][0] += u64::from(s[0]);
        sums[bin][1] += u64::from(s[1]);
        sums[bin][2] += u64::from(s[2]);
        total += 1;
    }
    let mut best_bin = 0usize;
    for i in 1..16 {
        if bins[i] > bins[best_bin] {
            best_bin = i;
        }
    }
    if bins[best_bin] == 0 {
        return median_and_inlier_ratio(samples);
    }
    let cnt = bins[best_bin] as u64;
    let avg = [
        (sums[best_bin][0] / cnt) as u8,
        (sums[best_bin][1] / cnt) as u8,
        (sums[best_bin][2] / cnt) as u8,
    ];
    (avg, bins[best_bin] as f32 / total.max(1) as f32)
}

fn median_and_inlier_ratio(samples: &[[u8; 3]]) -> ([u8; 3], f32) {
    if samples.is_empty() {
        return ([255, 255, 255], 1.0);
    }
    let mut rs: Vec<u8> = samples.iter().map(|c| c[0]).collect();
    let mut gs: Vec<u8> = samples.iter().map(|c| c[1]).collect();
    let mut bs: Vec<u8> = samples.iter().map(|c| c[2]).collect();
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = samples.len() / 2;
    let med = [rs[mid], gs[mid], bs[mid]];

    let step = (samples.len() / 96).max(1);
    let mut inliers = 0usize;
    let mut cnt = 0usize;
    for s in samples.iter().step_by(step) {
        if color_dist_sq(*s, med) <= 32 * 32 {
            inliers += 1;
        }
        cnt += 1;
    }
    let ratio = if cnt > 0 { inliers as f32 / cnt as f32 } else { 1.0 };
    (med, ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn detects_white_and_dark_bubbles() {
        let white_img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(100, 100, Rgb([250, 250, 250])));
        let st_white = analyze_and_clean_bubble(&white_img, 10, 10, 90, 90, None, 100, false);
        assert!(!st_white.is_dark_bg);
        assert_eq!(st_white.text_color, "#111115");

        let dark_img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(100, 100, Rgb([20, 22, 28])));
        let st_dark = analyze_and_clean_bubble(&dark_img, 10, 10, 90, 90, None, 100, false);
        assert!(st_dark.is_dark_bg);
        assert_eq!(st_dark.text_color, "#f8fafc");
    }

    #[test]
    fn preserves_white_square_on_dark_panel_and_erases_only_text() {
        // Dark black background (10,10,10) containing a white square box (255,255,255) at 20..180,
        // with black text glyphs inside 50..150, 60..110.
        let mut buf = ImageBuffer::from_pixel(200, 200, Rgb([10, 10, 10]));
        for y in 20..180 {
            for x in 20..180 {
                let border = y == 20 || y == 179 || x == 20 || x == 179;
                buf.put_pixel(x, y, if border { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) });
            }
        }
        // Synthetic black glyphs inside white square
        for y in 65..100 {
            for x in 55..145 {
                if (x % 12) < 4 && (y % 10) < 6 {
                    buf.put_pixel(x, y, Rgb([15, 15, 18]));
                }
            }
        }

        let img = DynamicImage::ImageRgb8(buf);
        let st = analyze_and_clean_bubble(&img, 45, 55, 155, 110, None, 200, false);
        assert!(!st.is_dark_bg, "Expected white box inside dark panel to detect as light bg");
        assert_eq!(st.text_color, "#111115");
        let url = st.patch_data_url.expect("Expected transparent-outside text-erasing PNG patch");
        let b64 = url.strip_prefix("data:image/png;base64,").unwrap();
        let png_bytes = STANDARD.decode(b64).unwrap();
        let decoded = image::load_from_memory(&png_bytes).unwrap().to_rgba8();
        // Outer corner of expanded patch should be transparent (alpha == 0) so original box stays intact
        assert_eq!(decoded.get_pixel(0, 0)[3], 0);
    }
}
