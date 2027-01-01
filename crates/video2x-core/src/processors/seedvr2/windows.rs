//! Attention window tables for the SeedVR2 transformer.
//!
//! The transformer attends inside windows of the token grid, alternating
//! between a regular and a shifted partition. The exported graph takes the
//! partitions as inputs: per window the token indices, a key mask, the inverse
//! permutation and the rotary position tables.
//!
//! This follows `make_720Pwindows_bysize` / `make_shifted_720Pwindows_bysize`
//! of the SeedVR reference implementation (Apache-2.0, ByteDance) as restated
//! in the ONNX export's `pipeline.py` (Apache-2.0).

/// Windows per axis (time, height, width) at the reference size.
const WINDOW: (usize, usize, usize) = (4, 3, 3);
/// Length of the text embedding baked into the graph; it shifts the time
/// positions of the video tokens.
const TXT_LEN: usize = 58;
/// Rotary frequencies per axis.
const FREQS: usize = 21;

/// One window: `[t0, t1) x [h0, h1) x [w0, w1)` in tokens.
pub type Window = (usize, usize, usize, usize, usize, usize);

/// Python's `round()`: halves go to the even neighbour.
fn round_half_even(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// The window partition of a `t x h x w` token grid.
pub fn windows(t: usize, h: usize, w: usize, shifted: bool) -> Vec<Window> {
    let (rt, rh, rw) = WINDOW;
    let scale = ((45.0 * 80.0) / (h as f64 * w as f64)).sqrt();
    let sh = round_half_even(h as f64 * scale) as usize;
    let sw = round_half_even(w as f64 * scale) as usize;
    let wh = ceil_div(sh, rh).max(1);
    let ww = ceil_div(sw, rw).max(1);
    let wt = ceil_div(t.min(30), rt).max(1);
    let mut out = Vec::new();

    if !shifted {
        let (nt, nh, nw) = (ceil_div(t, wt), ceil_div(h, wh), ceil_div(w, ww));
        for iw in 0..nw {
            for ih in 0..nh {
                for it in 0..nt {
                    let win = (
                        it * wt,
                        ((it + 1) * wt).min(t),
                        ih * wh,
                        ((ih + 1) * wh).min(h),
                        iw * ww,
                        ((iw + 1) * ww).min(w),
                    );
                    if win.1 > win.0 && win.3 > win.2 && win.5 > win.4 {
                        out.push(win);
                    }
                }
            }
        }
        return out;
    }

    // Shifted partition: windows start half a window early on every axis that
    // has more than one window.
    let shift = |win: usize, size: usize| if win < size { 0.5 } else { 0.0 };
    let (st, sh_, sw_) = (shift(wt, t), shift(wh, h), shift(ww, w));
    let count = |size: usize, s: f64, win: usize| {
        let n = ((size as f64 - s) / win as f64).ceil() as usize;
        if s > 0.0 {
            n + 1
        } else {
            1
        }
    };
    let (nt, nh, nw) = (count(t, st, wt), count(h, sh_, wh), count(w, sw_, ww));
    let range = |i: usize, s: f64, win: usize, size: usize| {
        // Truncation toward zero, as Python's int().
        let a = (((i as f64 - s) * win as f64) as i64).max(0) as usize;
        let b = ((((i as f64 - s + 1.0) * win as f64) as i64).max(0) as usize).min(size);
        (a, b)
    };
    for iw in 0..nw {
        let (w0, w1) = range(iw, sw_, ww, w);
        if w1 <= w0 {
            continue;
        }
        for ih in 0..nh {
            let (h0, h1) = range(ih, sh_, wh, h);
            if h1 <= h0 {
                continue;
            }
            for it in 0..nt {
                let (t0, t1) = range(it, st, wt, t);
                if t1 <= t0 {
                    continue;
                }
                out.push((t0, t1, h0, h1, w0, w1));
            }
        }
    }
    out
}

/// The graph inputs describing one window partition.
pub struct WindowInputs {
    /// Number of windows.
    pub count: usize,
    /// Tokens in the largest window.
    pub size: usize,
    /// `[count, size]`: token index of every slot (0 for padding).
    pub idx: Vec<i64>,
    /// `[count, size + TXT_LEN]`: 1 for real tokens and the text tokens.
    pub mask: Vec<i32>,
    /// `[t * h * w]`: slot (`window * size + position`) of every token.
    pub inv: Vec<i64>,
    /// `[count, size, 3 * FREQS]` rotary tables.
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl WindowInputs {
    pub const ROTARY_DIM: usize = 3 * FREQS;
    pub const TEXT_LEN: usize = TXT_LEN;
}

/// Build the graph inputs for a `t x h x w` token grid.
pub fn window_inputs(t: usize, h: usize, w: usize, shifted: bool) -> WindowInputs {
    let wins = windows(t, h, w, shifted);
    let count = wins.len();
    let size = wins.iter().map(|&(t0, t1, h0, h1, w0, w1)| (t1 - t0) * (h1 - h0) * (w1 - w0)).max().unwrap_or(0);
    let dim = WindowInputs::ROTARY_DIM;

    let mut idx = vec![0i64; count * size];
    let mut mask = vec![0i32; count * (size + TXT_LEN)];
    let mut inv = vec![0i64; t * h * w];
    // Padding slots sit at position 0 on every axis: cos 1, sin 0.
    let mut cos = vec![1f32; count * size * dim];
    let mut sin = vec![0f32; count * size * dim];

    let freqs: Vec<f32> = (0..FREQS).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / (2 * FREQS) as f32)).collect();

    for (k, &(t0, t1, h0, h1, w0, w1)) in wins.iter().enumerate() {
        let mask_row = &mut mask[k * (size + TXT_LEN)..(k + 1) * (size + TXT_LEN)];
        mask_row[size..].fill(1);
        let mut n = 0usize;
        for tt in t0..t1 {
            for hh in h0..h1 {
                for ww in w0..w1 {
                    let tok = tt * h * w + hh * w + ww;
                    idx[k * size + n] = tok as i64;
                    mask_row[n] = 1;
                    inv[tok] = (k * size + n) as i64;
                    let pos = [(tt - t0 + TXT_LEN) as f32, (hh - h0) as f32, (ww - w0) as f32];
                    let base = (k * size + n) * dim;
                    for (axis, p) in pos.iter().enumerate() {
                        for (f, freq) in freqs.iter().enumerate() {
                            let angle = p * freq;
                            cos[base + axis * FREQS + f] = angle.cos();
                            sin[base + axis * FREQS + f] = angle.sin();
                        }
                    }
                    n += 1;
                }
            }
        }
    }
    WindowInputs { count, size, idx, mask, inv, cos, sin }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_partition(wins: &[Window], t: usize, h: usize, w: usize) -> bool {
        let mut seen = vec![0u8; t * h * w];
        for &(t0, t1, h0, h1, w0, w1) in wins {
            for tt in t0..t1 {
                for hh in h0..h1 {
                    for ww in w0..w1 {
                        seen[tt * h * w + hh * w + ww] += 1;
                    }
                }
            }
        }
        seen.iter().all(|&c| c == 1)
    }

    #[test]
    fn python_rounding() {
        assert_eq!(round_half_even(0.5), 0.0);
        assert_eq!(round_half_even(1.5), 2.0);
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(2.4), 2.0);
        assert_eq!(round_half_even(2.6), 3.0);
    }

    #[test]
    fn reference_size_gives_the_reference_windows() {
        // 45 x 80 tokens is the size the window counts are defined for:
        // 3 x 3 spatial windows of 15 x 27, and 4 windows over time.
        let wins = windows(8, 45, 80, false);
        assert_eq!(wins.len(), 4 * 3 * 3);
        assert_eq!(wins[0], (0, 2, 0, 15, 0, 27));
        // Order: width outermost, then height, then time.
        assert_eq!(wins[1], (2, 4, 0, 15, 0, 27));
        assert_eq!(wins[4], (0, 2, 15, 30, 0, 27));
        assert_eq!(wins[35], (6, 8, 30, 45, 54, 80));
        assert!(is_partition(&wins, 8, 45, 80));
    }

    #[test]
    fn both_partitions_cover_every_token_once() {
        for &(t, h, w) in &[(1, 16, 16), (5, 32, 32), (6, 67, 120), (2, 24, 40), (9, 30, 53), (3, 8, 8)] {
            for shifted in [false, true] {
                let wins = windows(t, h, w, shifted);
                assert!(is_partition(&wins, t, h, w), "t={t} h={h} w={w} shifted={shifted}");
            }
        }
    }

    #[test]
    fn shifted_windows_start_half_a_window_early() {
        let wins = windows(8, 45, 80, true);
        // First window is half size on every axis.
        assert_eq!(wins[0], (0, 1, 0, 7, 0, 13));
        assert!(wins.len() > 36);
        // A single-window axis is not shifted.
        let flat = windows(1, 45, 80, true);
        assert!(flat.iter().all(|w| (w.0, w.1) == (0, 1)));
    }

    #[test]
    fn inputs_are_consistent() {
        let (t, h, w) = (5, 12, 20);
        for shifted in [false, true] {
            let wi = window_inputs(t, h, w, shifted);
            assert_eq!(wi.idx.len(), wi.count * wi.size);
            assert_eq!(wi.mask.len(), wi.count * (wi.size + TXT_LEN));
            assert_eq!(wi.cos.len(), wi.count * wi.size * 63);
            // inv undoes idx.
            for tok in 0..t * h * w {
                let slot = wi.inv[tok] as usize;
                assert_eq!(wi.idx[slot] as usize, tok);
                assert_eq!(wi.mask[(slot / wi.size) * (wi.size + TXT_LEN) + slot % wi.size], 1);
            }
            // Every real slot is marked, plus the text tokens of each window.
            let ones: i32 = wi.mask.iter().sum();
            assert_eq!(ones as usize, t * h * w + wi.count * TXT_LEN);
            // cos^2 + sin^2 = 1 everywhere, including padding.
            assert!(wi.cos.iter().zip(&wi.sin).all(|(c, s)| (c * c + s * s - 1.0).abs() < 1e-5));
        }
        // The first token of a window sits at time position TXT_LEN.
        let wi = window_inputs(t, h, w, false);
        let first = wi.cos[0];
        assert!((first - (TXT_LEN as f32).cos()).abs() < 1e-5);
    }
}
