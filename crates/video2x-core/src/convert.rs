//! Pixel format conversion between FFmpeg frames and packed BGR images.
//!
//! Unlike a plain `sws_scale` call, the conversions here use the stream's real
//! YUV matrix (BT.601 / BT.709 / BT.2020) and range, so the model sees correct
//! colours and the output is tagged with the matrix that was actually used.

use std::os::raw::c_int;
use std::ptr;

use crate::error::{Error, Result};
use crate::ff::{self, sys, Frame};

// libswscale flag values (stable ABI; spelled out because the enum style of the
// generated bindings differs between FFmpeg versions).
const SWS_BICUBIC: c_int = 4;
const SWS_LANCZOS: c_int = 0x200;
const SWS_FULL_CHR_H_INT: c_int = 0x2000;
const SWS_FULL_CHR_H_INP: c_int = 0x4000;
const SWS_ACCURATE_RND: c_int = 0x40000;

// libswscale colourspace ids for sws_getCoefficients().
const SWS_CS_ITU709: c_int = 1;
const SWS_CS_FCC: c_int = 4;
const SWS_CS_ITU601: c_int = 5;
const SWS_CS_SMPTE240M: c_int = 7;
const SWS_CS_BT2020: c_int = 9;

// AVColorSpace values (stable ABI).
pub const AVCOL_SPC_RGB: c_int = 0;
pub const AVCOL_SPC_BT709: c_int = 1;
pub const AVCOL_SPC_UNSPECIFIED: c_int = 2;
pub const AVCOL_SPC_FCC: c_int = 4;
pub const AVCOL_SPC_BT470BG: c_int = 5;
pub const AVCOL_SPC_SMPTE170M: c_int = 6;
pub const AVCOL_SPC_SMPTE240M: c_int = 7;
pub const AVCOL_SPC_BT2020_NCL: c_int = 9;
pub const AVCOL_SPC_BT2020_CL: c_int = 10;

/// Extra bytes after the pixel data; libswscale's SIMD paths may write a little
/// past the end of the last row.
const PADDING: usize = 64;

/// A packed 8-bit BGR image (3 bytes per pixel, row stride `width * 3`).
pub struct Image {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl Image {
    pub fn new(width: u32, height: u32) -> Self {
        let len = width as usize * height as usize * 3;
        Image { width, height, data: vec![0; len + PADDING] }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn stride(&self) -> usize {
        self.width as usize * 3
    }

    fn len(&self) -> usize {
        self.stride() * self.height as usize
    }

    pub fn pixels(&self) -> &[u8] {
        &self.data[..self.len()]
    }

    pub fn pixels_mut(&mut self) -> &mut [u8] {
        let len = self.len();
        &mut self.data[..len]
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.data.as_mut_ptr()
    }
}

/// The YUV matrix and range a stream uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorInfo {
    /// `AVColorSpace` value to tag the output with (never "unspecified").
    pub colorspace: c_int,
    /// Matching libswscale colourspace id.
    pub sws_cs: c_int,
    /// Full ("JPEG") range instead of limited ("MPEG") range.
    pub full_range: bool,
}

impl ColorInfo {
    /// Resolve a stream's colour matrix. Untagged streams get the matrix players
    /// assume for that resolution: BT.709 for HD, BT.601 for SD.
    pub fn resolve(colorspace_tag: c_int, full_range: bool, width: i32, height: i32) -> Self {
        let (colorspace, sws_cs) = match colorspace_tag {
            AVCOL_SPC_BT709 => (AVCOL_SPC_BT709, SWS_CS_ITU709),
            AVCOL_SPC_FCC => (AVCOL_SPC_FCC, SWS_CS_FCC),
            AVCOL_SPC_BT470BG => (AVCOL_SPC_BT470BG, SWS_CS_ITU601),
            AVCOL_SPC_SMPTE170M => (AVCOL_SPC_SMPTE170M, SWS_CS_ITU601),
            AVCOL_SPC_SMPTE240M => (AVCOL_SPC_SMPTE240M, SWS_CS_SMPTE240M),
            AVCOL_SPC_BT2020_NCL => (AVCOL_SPC_BT2020_NCL, SWS_CS_BT2020),
            AVCOL_SPC_BT2020_CL => (AVCOL_SPC_BT2020_CL, SWS_CS_BT2020),
            // RGB input, unspecified, reserved or exotic matrices.
            _ => {
                if width > 1024 || height > 576 {
                    (AVCOL_SPC_BT709, SWS_CS_ITU709)
                } else if height == 576 {
                    (AVCOL_SPC_BT470BG, SWS_CS_ITU601)
                } else {
                    (AVCOL_SPC_SMPTE170M, SWS_CS_ITU601)
                }
            }
        };
        ColorInfo { colorspace, sws_cs, full_range }
    }
}

struct Sws(*mut sys::SwsContext);

// SAFETY: a SwsContext is only used by the thread that owns its converter.
unsafe impl Send for Sws {}

impl Drop for Sws {
    fn drop(&mut self) {
        // SAFETY: the context came from sws_getContext and is freed once.
        unsafe { sys::sws_freeContext(self.0) }
    }
}

#[allow(clippy::too_many_arguments)]
fn new_sws(
    src_w: i32,
    src_h: i32,
    src_fmt: sys::AVPixelFormat,
    src_full_range: bool,
    dst_w: i32,
    dst_h: i32,
    dst_fmt: sys::AVPixelFormat,
    dst_full_range: bool,
    sws_cs: c_int,
) -> Result<Sws> {
    let scaler = if src_w == dst_w && src_h == dst_h { SWS_BICUBIC } else { SWS_LANCZOS };
    let flags = scaler | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT | SWS_FULL_CHR_H_INP;
    // SAFETY: plain constructor; NULL is handled below.
    let ctx = unsafe {
        sys::sws_getContext(
            src_w,
            src_h,
            src_fmt,
            dst_w,
            dst_h,
            dst_fmt,
            flags,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null(),
        )
    };
    if ctx.is_null() {
        return Err(Error::Processor(format!(
            "Failed to initialize pixel format conversion {} {}x{} -> {} {}x{}",
            ff::pix_fmt_name(src_fmt),
            src_w,
            src_h,
            ff::pix_fmt_name(dst_fmt),
            dst_w,
            dst_h
        )));
    }
    let sws = Sws(ctx);
    // SAFETY: the coefficient table is a static array owned by libswscale.
    unsafe {
        let table = sys::sws_getCoefficients(sws_cs);
        // Fails only for conversions without a YUV side, where it is not needed.
        sys::sws_setColorspaceDetails(
            sws.0,
            table,
            c_int::from(src_full_range),
            table,
            c_int::from(dst_full_range),
            0,
            1 << 16,
            1 << 16,
        );
    }
    Ok(sws)
}

fn is_rgb_format(fmt: sys::AVPixelFormat) -> bool {
    const AV_PIX_FMT_FLAG_RGB: u64 = 1 << 5;
    // SAFETY: the descriptor is a static table entry or NULL.
    unsafe {
        let desc = sys::av_pix_fmt_desc_get(fmt);
        !desc.is_null() && ((*desc).flags as u64 & AV_PIX_FMT_FLAG_RGB) != 0
    }
}

/// Converts decoded frames to packed BGR.
#[derive(Default)]
pub struct ToBgr {
    sws: Option<((i32, i32, c_int), Sws)>,
}

impl ToBgr {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn convert(&mut self, frame: &Frame, color: &ColorInfo) -> Result<Image> {
        let (w, h, fmt) = (frame.width(), frame.height(), frame.format());
        if w <= 0 || h <= 0 {
            return Err(Error::Processor("Decoded frame has invalid dimensions".into()));
        }
        let key = (w, h, fmt);
        if self.sws.as_ref().map(|(k, _)| *k) != Some(key) {
            let src_fmt = ff::pix_fmt_from_int(fmt);
            let src_full = color.full_range || is_rgb_format(src_fmt);
            let sws = new_sws(w, h, src_fmt, src_full, w, h, sys::AVPixelFormat::AV_PIX_FMT_BGR24, true, color.sws_cs)?;
            self.sws = Some((key, sws));
        }
        let sws = &self.sws.as_ref().unwrap().1;

        let mut img = Image::new(w as u32, h as u32);
        let dst_data: [*mut u8; 4] = [img.as_mut_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()];
        let dst_stride: [c_int; 4] = [w * 3, 0, 0, 0];
        // SAFETY: the source planes belong to a valid frame; the destination
        // buffer holds h rows of w * 3 bytes plus padding.
        let rows = unsafe {
            let f = frame.as_ptr();
            sys::sws_scale(
                sws.0,
                (*f).data.as_ptr() as *const *const u8,
                (*f).linesize.as_ptr(),
                0,
                h,
                dst_data.as_ptr(),
                dst_stride.as_ptr(),
            )
        };
        if rows != h {
            return Err(Error::Processor("Failed to convert a decoded frame to BGR".into()));
        }
        Ok(img)
    }
}

/// Converts packed BGR images to frames in the encoder's pixel format and size.
pub struct FromBgr {
    dst_w: i32,
    dst_h: i32,
    dst_fmt: sys::AVPixelFormat,
    color: ColorInfo,
    sws: Option<((u32, u32), Sws)>,
}

impl FromBgr {
    pub fn new(dst_w: i32, dst_h: i32, dst_fmt: sys::AVPixelFormat, color: ColorInfo) -> Self {
        FromBgr { dst_w, dst_h, dst_fmt, color, sws: None }
    }

    pub fn convert(&mut self, img: &Image) -> Result<Frame> {
        let key = (img.width(), img.height());
        if self.sws.as_ref().map(|(k, _)| *k) != Some(key) {
            let dst_full = self.color.full_range || is_rgb_format(self.dst_fmt);
            let sws = new_sws(
                img.width() as i32,
                img.height() as i32,
                sys::AVPixelFormat::AV_PIX_FMT_BGR24,
                true,
                self.dst_w,
                self.dst_h,
                self.dst_fmt,
                dst_full,
                self.color.sws_cs,
            )?;
            self.sws = Some((key, sws));
        }
        let sws = &self.sws.as_ref().unwrap().1;

        let mut frame = Frame::alloc_video(self.dst_fmt, self.dst_w, self.dst_h)?;
        let src_data: [*const u8; 4] = [img.as_ptr(), ptr::null(), ptr::null(), ptr::null()];
        let src_stride: [c_int; 4] = [img.stride() as c_int, 0, 0, 0];
        // SAFETY: the source buffer holds height rows of stride bytes; the
        // destination frame was allocated for dst_w x dst_h in dst_fmt.
        let rows = unsafe {
            let f = frame.as_mut_ptr();
            sys::sws_scale(
                sws.0,
                src_data.as_ptr(),
                src_stride.as_ptr(),
                0,
                img.height() as c_int,
                (*f).data.as_ptr(),
                (*f).linesize.as_ptr(),
            )
        };
        if rows != self.dst_h {
            return Err(Error::Processor("Failed to convert a processed image to the encoder's pixel format".into()));
        }
        Ok(frame)
    }
}

/// Converts frames to another pixel format / size when they do not already match.
pub struct FrameConverter {
    dst_w: i32,
    dst_h: i32,
    dst_fmt: sys::AVPixelFormat,
    color: ColorInfo,
    sws: Option<((i32, i32, c_int), Sws)>,
}

impl FrameConverter {
    pub fn new(dst_w: i32, dst_h: i32, dst_fmt: sys::AVPixelFormat, color: ColorInfo) -> Self {
        FrameConverter { dst_w, dst_h, dst_fmt, color, sws: None }
    }

    pub fn convert(&mut self, frame: Frame) -> Result<Frame> {
        let (w, h, fmt) = (frame.width(), frame.height(), frame.format());
        if w == self.dst_w && h == self.dst_h && fmt == self.dst_fmt as c_int {
            return Ok(frame);
        }
        let key = (w, h, fmt);
        if self.sws.as_ref().map(|(k, _)| *k) != Some(key) {
            let src_fmt = ff::pix_fmt_from_int(fmt);
            let sws = new_sws(
                w,
                h,
                src_fmt,
                self.color.full_range || is_rgb_format(src_fmt),
                self.dst_w,
                self.dst_h,
                self.dst_fmt,
                self.color.full_range || is_rgb_format(self.dst_fmt),
                self.color.sws_cs,
            )?;
            self.sws = Some((key, sws));
        }
        let sws = &self.sws.as_ref().unwrap().1;

        let mut out = Frame::alloc_video(self.dst_fmt, self.dst_w, self.dst_h)?;
        // SAFETY: both frames are valid and sized as described to libswscale.
        let rows = unsafe {
            let src = frame.as_ptr();
            let dst = out.as_mut_ptr();
            sys::sws_scale(
                sws.0,
                (*src).data.as_ptr() as *const *const u8,
                (*src).linesize.as_ptr(),
                0,
                h,
                (*dst).data.as_ptr(),
                (*dst).linesize.as_ptr(),
            )
        };
        if rows != self.dst_h {
            return Err(Error::Processor("Failed to convert a frame to the encoder's pixel format".into()));
        }
        out.set_pts(frame.pts());
        Ok(out)
    }
}

/// Mean absolute difference between two images as a percentage (0 = identical,
/// 100 = opposite). Returns `None` when the sizes differ.
pub fn image_diff_percent(a: &Image, b: &Image) -> Option<f32> {
    if a.width() != b.width() || a.height() != b.height() {
        return None;
    }
    let (pa, pb) = (a.pixels(), b.pixels());
    if pa.is_empty() {
        return Some(0.0);
    }
    let mut total: u64 = 0;
    for (ca, cb) in pa.chunks(1 << 16).zip(pb.chunks(1 << 16)) {
        let sum: u32 = ca.iter().zip(cb).map(|(&x, &y)| u32::from(x.abs_diff(y))).sum();
        total += u64::from(sum);
    }
    Some((total as f64 / (pa.len() as f64 * 255.0) * 100.0) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_untagged_by_resolution() {
        let hd = ColorInfo::resolve(AVCOL_SPC_UNSPECIFIED, false, 1920, 1080);
        assert_eq!((hd.colorspace, hd.sws_cs), (AVCOL_SPC_BT709, SWS_CS_ITU709));
        let ntsc = ColorInfo::resolve(AVCOL_SPC_UNSPECIFIED, false, 720, 480);
        assert_eq!((ntsc.colorspace, ntsc.sws_cs), (AVCOL_SPC_SMPTE170M, SWS_CS_ITU601));
        let pal = ColorInfo::resolve(AVCOL_SPC_UNSPECIFIED, false, 720, 576);
        assert_eq!((pal.colorspace, pal.sws_cs), (AVCOL_SPC_BT470BG, SWS_CS_ITU601));
        // An explicit tag wins over the resolution.
        let tagged = ColorInfo::resolve(AVCOL_SPC_BT709, true, 640, 360);
        assert_eq!((tagged.colorspace, tagged.sws_cs, tagged.full_range), (AVCOL_SPC_BT709, SWS_CS_ITU709, true));
        let sd_tagged_hd = ColorInfo::resolve(AVCOL_SPC_SMPTE170M, false, 1920, 1080);
        assert_eq!(sd_tagged_hd.sws_cs, SWS_CS_ITU601);
        assert_eq!(ColorInfo::resolve(AVCOL_SPC_BT2020_NCL, false, 3840, 2160).sws_cs, SWS_CS_BT2020);
    }

    #[test]
    fn diff_percent() {
        let mut a = Image::new(4, 2);
        let mut b = Image::new(4, 2);
        assert_eq!(image_diff_percent(&a, &b), Some(0.0));
        b.pixels_mut().fill(255);
        assert_eq!(image_diff_percent(&a, &b), Some(100.0));
        a.pixels_mut().fill(255);
        b.pixels_mut()[..12].fill(0);
        let d = image_diff_percent(&a, &b).unwrap();
        assert!((d - 50.0).abs() < 1e-4, "{d}");
        assert_eq!(image_diff_percent(&a, &Image::new(2, 2)), None);
        assert_eq!(a.pixels().len(), 24);
        assert_eq!(a.stride(), 12);
    }

    #[test]
    fn bgr_round_trip_keeps_grey_and_primaries() {
        // BGR -> yuv444p -> BGR with the BT.709 matrix must reproduce the colours.
        let color = ColorInfo::resolve(AVCOL_SPC_BT709, false, 1920, 1080);
        let mut img = Image::new(64, 16);
        for (i, px) in img.pixels_mut().chunks_exact_mut(3).enumerate() {
            let c = match i % 4 {
                0 => [200u8, 30, 30],
                1 => [30, 200, 30],
                2 => [30, 30, 200],
                _ => [128, 128, 128],
            };
            px.copy_from_slice(&c);
        }
        let mut to_yuv = FromBgr::new(64, 16, sys::AVPixelFormat::AV_PIX_FMT_YUV444P, color);
        let frame = to_yuv.convert(&img).unwrap();
        let back = ToBgr::new().convert(&frame, &color).unwrap();
        let max_err = img.pixels().iter().zip(back.pixels()).map(|(&x, &y)| x.abs_diff(y)).max().unwrap();
        assert!(max_err <= 3, "round trip error {max_err}");
    }
}
