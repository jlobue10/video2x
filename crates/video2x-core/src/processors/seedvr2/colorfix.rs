//! Wavelet colour correction.
//!
//! A diffusion model re-draws the whole picture, so its overall colour and
//! brightness can drift from the source. The fix keeps the model's fine detail
//! (high frequencies) and takes the low frequencies from the source frame.
//! Same decomposition as the `wavelet_reconstruction` the SeedVR reference
//! uses (an "a trous" wavelet with a 3x3 binomial kernel over five levels).

const LEVELS: u32 = 5;

/// One separable pass of the dilated [1, 2, 1] / 4 kernel, edges repeated.
fn blur(src: &[f32], dst: &mut [f32], tmp: &mut [f32], width: usize, height: usize, radius: usize) {
    // Horizontal.
    for y in 0..height {
        let row = &src[y * width..(y + 1) * width];
        let out = &mut tmp[y * width..(y + 1) * width];
        for x in 0..width {
            let l = row[x.saturating_sub(radius)];
            let r = row[(x + radius).min(width - 1)];
            out[x] = 0.25 * l + 0.5 * row[x] + 0.25 * r;
        }
    }
    // Vertical.
    for y in 0..height {
        let up = y.saturating_sub(radius) * width;
        let down = (y + radius).min(height - 1) * width;
        let mid = y * width;
        for x in 0..width {
            dst[mid + x] = 0.25 * tmp[up + x] + 0.5 * tmp[mid + x] + 0.25 * tmp[down + x];
        }
    }
}

/// The low-frequency part of a plane after `LEVELS` blur levels.
fn low_frequencies(plane: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut current = plane.to_vec();
    let mut next = vec![0f32; plane.len()];
    let mut tmp = vec![0f32; plane.len()];
    for level in 0..LEVELS {
        blur(&current, &mut next, &mut tmp, width, height, 1 << level);
        std::mem::swap(&mut current, &mut next);
    }
    current
}

/// Replace the low frequencies of `content` (model output) by those of `style`
/// (the source frame at the same size). Both are planar with `planes` planes of
/// `width * height` values.
pub fn wavelet_fix(content: &mut [f32], style: &[f32], width: usize, height: usize, planes: usize) {
    let size = width * height;
    debug_assert_eq!(content.len(), size * planes);
    debug_assert_eq!(style.len(), size * planes);
    for p in 0..planes {
        let c = &mut content[p * size..(p + 1) * size];
        let s = &style[p * size..(p + 1) * size];
        let c_low = low_frequencies(c, width, height);
        let s_low = low_frequencies(s, width, height);
        for i in 0..size {
            c[i] = c[i] - c_low[i] + s_low[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_planes_take_the_source_level() {
        let (w, h) = (48, 40);
        let mut content = vec![0.8f32; w * h];
        let style = vec![0.3f32; w * h];
        wavelet_fix(&mut content, &style, w, h, 1);
        assert!(content.iter().all(|v| (v - 0.3).abs() < 1e-5));
    }

    #[test]
    fn detail_survives_and_colour_cast_goes() {
        let (w, h) = (64, 64);
        // Source: flat grey. Model output: the same grey with a +0.2 cast and a
        // fine checkerboard of detail.
        let style = vec![0.5f32; w * h];
        let mut content: Vec<f32> =
            (0..w * h).map(|i| 0.7 + if (i % w + i / w) % 2 == 0 { 0.05 } else { -0.05 }).collect();
        wavelet_fix(&mut content, &style, w, h, 1);
        let mean = content.iter().sum::<f32>() / content.len() as f32;
        assert!((mean - 0.5).abs() < 0.01, "mean {mean}");
        // The checkerboard is still there in the middle of the plane.
        let a = content[32 * w + 32];
        let b = content[32 * w + 33];
        assert!((a - b).abs() > 0.08, "{a} vs {b}");
    }

    #[test]
    fn identical_inputs_are_unchanged() {
        let (w, h) = (32, 24);
        let original: Vec<f32> = (0..w * h * 3).map(|i| ((i * 37) % 101) as f32 / 100.0).collect();
        let mut content = original.clone();
        wavelet_fix(&mut content, &original, w, h, 3);
        assert!(content.iter().zip(&original).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
