use image::DynamicImage;

#[derive(Debug, Clone)]
pub struct ImageTile {
    pub y_offset: u32,
    pub image: DynamicImage,
}

#[derive(Debug, Clone)]
pub struct RawBubbleBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub is_sfx: bool,
}

/// Slices tall webtoon/manhwa strips into overlapping vertical windows so detectors keep high accuracy.
pub fn slice_tall_image(img: &DynamicImage, max_slice_h: u32, overlap: u32) -> Vec<ImageTile> {
    let w = img.width();
    let h = img.height();
    if h <= max_slice_h {
        return vec![ImageTile {
            y_offset: 0,
            image: img.clone(),
        }];
    }

    let step = max_slice_h.saturating_sub(overlap).max(256);
    let mut tiles = Vec::new();
    let mut y = 0u32;
    while y < h {
        let slice_h = (h - y).min(max_slice_h);
        let cropped = img.crop_imm(0, y, w, slice_h);
        tiles.push(ImageTile {
            y_offset: y,
            image: cropped,
        });
        if y + slice_h >= h {
            break;
        }
        y = y.saturating_add(step);
    }
    tiles
}

pub fn box_iou(a: &RawBubbleBox, b: &RawBubbleBox) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Intersection divided by the smaller box area (`0.0..=1.0`); catches nested sub-lines inside big bubbles.
pub fn box_containment(a: &RawBubbleBox, b: &RawBubbleBox) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let min_area = area_a.min(area_b);
    if min_area <= 0.0 { 0.0 } else { inter / min_area }
}

/// Non-maximum suppression and cross-tile seam box merging.
pub fn merge_tile_boxes(mut boxes: Vec<RawBubbleBox>, iou_thresh: f32) -> Vec<RawBubbleBox> {
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<RawBubbleBox> = Vec::new();

    for cand in boxes {
        let mut merged = false;
        for k in &mut kept {
            let iou = box_iou(k, &cand);
            let contain = box_containment(k, &cand);
            // Also merge vertically adjacent fragments from tile overlap seams
            let x_overlap = (k.x2.min(cand.x2) - k.x1.max(cand.x1)).max(0.0);
            let min_w = (k.x2 - k.x1).min(cand.x2 - cand.x1).max(1.0);
            let horiz_aligned = (x_overlap / min_w) > 0.65;
            let vert_gap = (cand.y1 - k.y2).max(k.y1 - cand.y2);

            if iou >= iou_thresh || contain >= 0.32 || (horiz_aligned && vert_gap < 8.0) {
                k.x1 = k.x1.min(cand.x1);
                k.y1 = k.y1.min(cand.y1);
                k.x2 = k.x2.max(cand.x2);
                k.y2 = k.y2.max(cand.y2);
                k.score = k.score.max(cand.score);
                k.is_sfx = k.is_sfx && cand.is_sfx;
                merged = true;
                break;
            }
        }
        if !merged {
            kept.push(cand);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::DynamicImage;

    #[test]
    fn tall_strip_slices_with_overlap() {
        let img = DynamicImage::new_rgb8(800, 3200);
        let tiles = slice_tall_image(&img, 1280, 220);
        assert!(tiles.len() >= 3);
        assert_eq!(tiles[0].y_offset, 0);
        assert_eq!(tiles[1].y_offset, 1060);
        assert_eq!(tiles.last().unwrap().y_offset + tiles.last().unwrap().image.height(), 3200);
    }

    #[test]
    fn merges_seam_boxes() {
        let a = RawBubbleBox { x1: 100.0, y1: 1200.0, x2: 240.0, y2: 1280.0, score: 0.9, is_sfx: false };
        let b = RawBubbleBox { x1: 105.0, y1: 1230.0, x2: 245.0, y2: 1320.0, score: 0.85, is_sfx: false };
        let merged = merge_tile_boxes(vec![a, b], 0.35);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].y1, 1200.0);
        assert_eq!(merged[0].y2, 1320.0);
    }

    #[test]
    fn dedups_nested_subline_boxes() {
        let outer = RawBubbleBox { x1: 100.0, y1: 100.0, x2: 320.0, y2: 320.0, score: 0.90, is_sfx: false };
        let inner = RawBubbleBox { x1: 130.0, y1: 180.0, x2: 290.0, y2: 215.0, score: 0.55, is_sfx: false };
        let merged = merge_tile_boxes(vec![outer, inner], 0.35);
        assert_eq!(merged.len(), 1, "Nested inner line box must collapse into outer bubble");
    }
}
