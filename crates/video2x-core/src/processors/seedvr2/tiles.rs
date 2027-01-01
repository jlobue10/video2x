//! Overlapping tiles with smooth blending, for running the VAE on frames that
//! are too large for one pass.

/// One tile along an axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// Tiles of `tile` units covering `len` units, neighbours sharing at least
/// `overlap` units. Every tile has the full size (the last one is moved back),
/// so one tile size covers the whole frame.
pub fn spans(len: usize, tile: usize, overlap: usize) -> Vec<Span> {
    if tile == 0 || tile >= len {
        return vec![Span { start: 0, end: len }];
    }
    let stride = tile.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut start = 0;
    loop {
        if start + tile >= len {
            out.push(Span { start: len - tile, end: len });
            break;
        }
        out.push(Span { start, end: start + tile });
        start += stride;
    }
    out
}

/// Like [`spans`], but with the tiles shrunk evenly so they share the work:
/// as few tiles as `max_tile` allows, all the same size (a multiple of
/// `align`), instead of full-size tiles plus a last one that mostly overlaps.
pub fn balanced_spans(len: usize, max_tile: usize, overlap: usize, align: usize) -> Vec<Span> {
    let align = align.max(1);
    if max_tile == 0 || max_tile >= len || max_tile <= overlap {
        return vec![Span { start: 0, end: len }];
    }
    let count = (len - overlap).div_ceil(max_tile - overlap);
    let tile = ((len + (count - 1) * overlap).div_ceil(count).div_ceil(align) * align).min(max_tile).min(len);
    if tile >= len {
        return vec![Span { start: 0, end: len }];
    }
    // Spread the starts evenly; keep them on the alignment grid.
    (0..count)
        .map(|i| {
            let start = if count == 1 { 0 } else { (len - tile) * i / (count - 1) / align * align };
            let start = if i + 1 == count { len - tile } else { start };
            Span { start, end: start + tile }
        })
        .collect()
}

/// Tiles of exactly `tile` units, as few as an overlap of at least `overlap`
/// allows, spread evenly (starts on multiples of `align`). One fixed tile
/// size for every frame size lets a compiled model be reused.
pub fn even_spans(len: usize, tile: usize, overlap: usize, align: usize) -> Vec<Span> {
    let align = align.max(1);
    if tile == 0 || tile >= len || tile <= overlap {
        return vec![Span { start: 0, end: len }];
    }
    let count = (len - overlap).div_ceil(tile - overlap);
    (0..count)
        .map(|i| {
            let start = if i + 1 == count { len - tile } else { (len - tile) * i / (count - 1) / align * align };
            Span { start, end: start + tile }
        })
        .collect()
}

/// Blend weights for each tile of an axis: 1 in the middle, a raised-cosine
/// ramp over the part shared with a neighbour. Frame edges keep full weight.
pub fn weights(spans: &[Span]) -> Vec<Vec<f32>> {
    let ramp = |i: usize, n: usize| 0.5 - 0.5 * (std::f32::consts::PI * (i as f32 + 0.5) / n as f32).cos();
    spans
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let mut w = vec![1f32; s.len()];
            if k > 0 {
                let shared = spans[k - 1].end.saturating_sub(s.start).min(s.len());
                for (i, v) in w.iter_mut().take(shared).enumerate() {
                    *v = ramp(i, shared);
                }
            }
            if k + 1 < spans.len() {
                let shared = s.end.saturating_sub(spans[k + 1].start).min(s.len());
                let n = s.len();
                for i in 0..shared {
                    w[n - 1 - i] = w[n - 1 - i].min(ramp(i, shared));
                }
            }
            w
        })
        .collect()
}

/// Weights for cross-fading the last frames of one clip into the first frames
/// of the next: the share of the *previous* clip for each of `overlap` frames.
pub fn crossfade(overlap: usize) -> Vec<f32> {
    (0..overlap).map(|i| 1.0 - (i as f32 + 1.0) / (overlap as f32 + 1.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_tile_when_it_fits() {
        assert_eq!(spans(40, 64, 8), vec![Span { start: 0, end: 40 }]);
        assert_eq!(spans(64, 64, 8), vec![Span { start: 0, end: 64 }]);
        assert_eq!(spans(40, 0, 8), vec![Span { start: 0, end: 40 }]);
    }

    #[test]
    fn tiles_cover_everything_with_full_size() {
        for &(len, tile, overlap) in &[(100, 64, 8), (240, 64, 8), (135, 64, 8), (65, 64, 8), (500, 96, 16)] {
            let s = spans(len, tile, overlap);
            assert_eq!(s[0].start, 0);
            assert_eq!(s.last().unwrap().end, len);
            assert!(s.iter().all(|t| t.len() == tile), "{s:?}");
            // Consecutive tiles overlap by at least `overlap`.
            assert!(s.windows(2).all(|p| p[0].end >= p[1].start + overlap), "{s:?}");
        }
    }

    #[test]
    fn even_tiles_keep_one_size() {
        // A frame that fits (or no tiling) is one span of its own size.
        assert_eq!(even_spans(100, 128, 16, 2), vec![Span { start: 0, end: 100 }]);
        assert_eq!(even_spans(100, 0, 16, 2), vec![Span { start: 0, end: 100 }]);
        for &(len, tile, overlap, align) in
            &[(240, 32, 4, 2), (135, 32, 4, 1), (34, 32, 4, 2), (1920, 256, 32, 2), (1080, 256, 32, 2), (33, 32, 4, 2)]
        {
            let s = even_spans(len, tile, overlap, align);
            assert_eq!(s[0].start, 0);
            assert_eq!(s.last().unwrap().end, len);
            assert!(s.iter().all(|t| t.len() == tile), "{s:?}");
            assert!(s.windows(2).all(|p| p[0].end >= p[1].start + overlap && p[1].start > p[0].start), "{s:?}");
            // All starts but the last sit on the alignment grid.
            assert!(s[..s.len() - 1].iter().all(|t| t.start % align == 0), "{s:?}");
            // No tile could be saved.
            assert!((s.len() - 1) * (tile - overlap) + overlap < len, "{s:?}");
        }
    }

    #[test]
    fn balanced_tiles_are_equal_and_cover_everything() {
        assert_eq!(balanced_spans(100, 128, 16, 2), vec![Span { start: 0, end: 100 }]);
        assert_eq!(balanced_spans(100, 0, 16, 2), vec![Span { start: 0, end: 100 }]);
        // 136 units with tiles of at most 128: two tiles of 76, not 128 + 128.
        let s = balanced_spans(136, 128, 16, 2);
        assert_eq!(s, vec![Span { start: 0, end: 76 }, Span { start: 60, end: 136 }]);
        for &(len, tile, overlap, align) in
            &[(240, 128, 16, 2), (108, 32, 8, 2), (60, 32, 8, 2), (270, 32, 8, 2), (135, 32, 8, 1), (34, 32, 8, 2)]
        {
            let s = balanced_spans(len, tile, overlap, align);
            assert_eq!(s[0].start, 0, "{s:?}");
            assert_eq!(s.last().unwrap().end, len, "{s:?}");
            let size = s[0].len();
            assert!(size <= tile && s.iter().all(|t| t.len() == size), "{s:?}");
            assert!(s.windows(2).all(|p| p[1].start > p[0].start && p[0].end > p[1].start), "{s:?}");
            if len % align == 0 {
                assert!(s.iter().all(|t| t.start % align == 0 && t.len() % align == 0), "{s:?}");
            }
            // Every position has weight.
            let w = weights(&s);
            let mut total = vec![0f32; len];
            for (span, ws) in s.iter().zip(&w) {
                for (i, v) in ws.iter().enumerate() {
                    total[span.start + i] += v;
                }
            }
            assert!(total.iter().all(|&t| t > 0.3), "{len} {tile}: {total:?}");
        }
    }

    #[test]
    fn weights_sum_to_a_positive_total_and_blend_smoothly() {
        let s = spans(135, 64, 8);
        let w = weights(&s);
        let mut total = vec![0f32; 135];
        for (span, ws) in s.iter().zip(&w) {
            for (i, v) in ws.iter().enumerate() {
                total[span.start + i] += v;
            }
        }
        assert!(total.iter().all(|&t| t > 0.4), "{total:?}");
        // Frame edges are untouched.
        assert_eq!(w[0][0], 1.0);
        assert_eq!(*w.last().unwrap().last().unwrap(), 1.0);
        // Inside a shared strip the two ramps add up to one.
        let shared = s[0].end - s[1].start;
        for i in 0..shared {
            let a = w[0][s[0].len() - shared + i];
            let b = w[1][i];
            assert!((a + b - 1.0).abs() < 1e-5, "{a} + {b}");
        }
    }

    #[test]
    fn crossfade_moves_from_previous_to_next() {
        assert!(crossfade(0).is_empty());
        let w = crossfade(4);
        assert_eq!(w.len(), 4);
        assert!((w[0] - 0.8).abs() < 1e-6 && (w[3] - 0.2).abs() < 1e-6);
        assert!(w.windows(2).all(|p| p[0] > p[1]));
    }
}
