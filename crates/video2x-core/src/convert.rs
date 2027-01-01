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

/// Bits per colour sample of an [`Image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Depth {
    /// 8 bits per sample (`bgr24`).
    Eight,
    /// 16 bits per sample in native byte order (`bgr48`). Used for sources
    /// with more than 8 bits so nothing is rounded away before the model.
    Sixteen,
}

impl Depth {
    /// The packed BGR pixel format FFmpeg calls this layout.
    pub fn pix_fmt(self) -> sys::AVPixelFormat {
        match self {
            Depth::Eight => sys::AVPixelFormat::AV_PIX_FMT_BGR24,
            #[cfg(target_endian = "little")]
            Depth::Sixteen => sys::AVPixelFormat::AV_PIX_FMT_BGR48LE,
            #[cfg(target_endian = "big")]
            Depth::Sixteen => sys::AVPixelFormat::AV_PIX_FMT_BGR48BE,
        }
    }

    /// Largest sample value.
    pub fn max_value(self) -> u32 {
        match self {
            Depth::Eight => 255,
            Depth::Sixteen => 65_535,
        }
    }
}

enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// A packed BGR image: three samples per pixel, rows stored top to bottom
/// without padding between them.
pub struct Image {
    width: u32,
    height: u32,
    samples: Samples,
}

impl Image {
    /// A black 8-bit image.
    pub fn new(width: u32, height: u32) -> Self {
        Self::with_depth(width, height, Depth::Eight)
    }

    /// A black image with the given sample depth.
    pub fn with_depth(width: u32, height: u32, depth: Depth) -> Self {
        let len = width as usize * height as usize * 3;
        let samples = match depth {
            Depth::Eight => Samples::U8(vec![0; len + PADDING]),
            Depth::Sixteen => Samples::U16(vec![0; len + PADDING / 2]),
        };
        Image { width, height, samples }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn depth(&self) -> Depth {
        match self.samples {
            Samples::U8(_) => Depth::Eight,
            Samples::U16(_) => Depth::Sixteen,
        }
    }

    /// Samples per row (`width * 3`).
    pub fn row_samples(&self) -> usize {
        self.width as usize * 3
    }

    /// Bytes per row.
    pub fn stride(&self) -> usize {
        match self.samples {
            Samples::U8(_) => self.row_samples(),
            Samples::U16(_) => self.row_samples() * 2,
        }
    }

    fn len(&self) -> usize {
        self.row_samples() * self.height as usize
    }

    /// The samples of an 8-bit image, `None` for a 16-bit one.
    pub fn as_u8(&self) -> Option<&[u8]> {
        match &self.samples {
            Samples::U8(v) => Some(&v[..self.len()]),
            Samples::U16(_) => None,
        }
    }

    /// The samples of a 16-bit image, `None` for an 8-bit one.
    pub fn as_u16(&self) -> Option<&[u16]> {
        match &self.samples {
            Samples::U16(v) => Some(&v[..self.len()]),
            Samples::U8(_) => None,
        }
    }

    pub fn as_u8_mut(&mut self) -> Option<&mut [u8]> {
        let len = self.len();
        match &mut self.samples {
            Samples::U8(v) => Some(&mut v[..len]),
            Samples::U16(_) => None,
        }
    }

    pub fn as_u16_mut(&mut self) -> Option<&mut [u16]> {
        let len = self.len();
        match &mut self.samples {
            Samples::U16(v) => Some(&mut v[..len]),
            Samples::U8(_) => None,
        }
    }

    /// The samples of an 8-bit image.
    ///
    /// # Panics
    /// If the image is 16-bit; check [`Image::depth`] first.
    pub fn pixels(&self) -> &[u8] {
        self.as_u8().expect("8-bit image expected")
    }

    /// Mutable samples of an 8-bit image.
    ///
    /// # Panics
    /// If the image is 16-bit; check [`Image::depth`] first.
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        self.as_u8_mut().expect("8-bit image expected")
    }

    /// Start of the sample buffer, for FFI. The buffer holds `height` rows of
    /// [`Image::stride`] bytes plus some padding.
    pub fn as_ptr(&self) -> *const u8 {
        match &self.samples {
            Samples::U8(v) => v.as_ptr(),
            Samples::U16(v) => v.as_ptr().cast(),
        }
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        match &mut self.samples {
            Samples::U8(v) => v.as_mut_ptr(),
            Samples::U16(v) => v.as_mut_ptr().cast(),
        }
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
    new_sws_with(src_w, src_h, src_fmt, src_full_range, dst_w, dst_h, dst_fmt, dst_full_range, sws_cs, scaler)
}

#[allow(clippy::too_many_arguments)]
fn new_sws_with(
    src_w: i32,
    src_h: i32,
    src_fmt: sys::AVPixelFormat,
    src_full_range: bool,
    dst_w: i32,
    dst_h: i32,
    dst_fmt: sys::AVPixelFormat,
    dst_full_range: bool,
    sws_cs: c_int,
    scaler: c_int,
) -> Result<Sws> {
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
    sws: Option<((i32, i32, c_int, Depth), Sws)>,
}

impl ToBgr {
    pub fn new() -> Self {
        Self::default()
    }

    /// Convert `frame` to a BGR image with `depth` bits per sample.
    pub fn convert(&mut self, frame: &Frame, color: &ColorInfo, depth: Depth) -> Result<Image> {
        let (w, h, fmt) = (frame.width(), frame.height(), frame.format());
        if w <= 0 || h <= 0 {
            return Err(Error::Processor("Decoded frame has invalid dimensions".into()));
        }
        let key = (w, h, fmt, depth);
        if self.sws.as_ref().map(|(k, _)| *k) != Some(key) {
            let src_fmt = ff::pix_fmt_from_int(fmt);
            let src_full = color.full_range || is_rgb_format(src_fmt);
            let sws = new_sws(w, h, src_fmt, src_full, w, h, depth.pix_fmt(), true, color.sws_cs)?;
            self.sws = Some((key, sws));
        }
        let sws = &self.sws.as_ref().unwrap().1;

        let mut img = Image::with_depth(w as u32, h as u32, depth);
        let dst_data: [*mut u8; 4] = [img.as_mut_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()];
        let dst_stride: [c_int; 4] = [img.stride() as c_int, 0, 0, 0];
        // SAFETY: the source planes belong to a valid frame; the destination
        // buffer holds h rows of `stride` bytes plus padding.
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
    sws: Option<((u32, u32, Depth), Sws)>,
}

impl FromBgr {
    pub fn new(dst_w: i32, dst_h: i32, dst_fmt: sys::AVPixelFormat, color: ColorInfo) -> Self {
        FromBgr { dst_w, dst_h, dst_fmt, color, sws: None }
    }

    pub fn convert(&mut self, img: &Image) -> Result<Frame> {
        let key = (img.width(), img.height(), img.depth());
        if self.sws.as_ref().map(|(k, _)| *k) != Some(key) {
            let dst_full = self.color.full_range || is_rgb_format(self.dst_fmt);
            let sws = new_sws(
                img.width() as i32,
                img.height() as i32,
                img.depth().pix_fmt(),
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

/// Resizes BGR images with a bicubic filter (what restoration models expect
/// as their low-quality input).
#[derive(Default)]
pub struct Resizer {
    sws: Option<(ResizeKey, Sws)>,
}

/// Source width, height and depth, and the target size.
type ResizeKey = (u32, u32, Depth, u32, u32);

impl Resizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resize(&mut self, img: &Image, width: u32, height: u32) -> Result<Image> {
        if width == 0 || height == 0 || img.width() == 0 || img.height() == 0 {
            return Err(Error::Processor("Cannot resize an empty image".into()));
        }
        let key = (img.width(), img.height(), img.depth(), width, height);
        if self.sws.as_ref().map(|(k, _)| *k) != Some(key) {
            let fmt = img.depth().pix_fmt();
            let sws = new_sws_with(
                img.width() as i32,
                img.height() as i32,
                fmt,
                true,
                width as i32,
                height as i32,
                fmt,
                true,
                SWS_CS_ITU709,
                SWS_BICUBIC,
            )?;
            self.sws = Some((key, sws));
        }
        let sws = &self.sws.as_ref().unwrap().1;

        let mut out = Image::with_depth(width, height, img.depth());
        let src_data: [*const u8; 4] = [img.as_ptr(), ptr::null(), ptr::null(), ptr::null()];
        let src_stride: [c_int; 4] = [img.stride() as c_int, 0, 0, 0];
        let dst_data: [*mut u8; 4] = [out.as_mut_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()];
        let dst_stride: [c_int; 4] = [out.stride() as c_int, 0, 0, 0];
        // SAFETY: both buffers hold `height` rows of `stride` bytes plus padding.
        let rows = unsafe {
            sys::sws_scale(
                sws.0,
                src_data.as_ptr(),
                src_stride.as_ptr(),
                0,
                img.height() as c_int,
                dst_data.as_ptr(),
                dst_stride.as_ptr(),
            )
        };
        if rows != height as c_int {
            return Err(Error::Processor("Failed to resize an image".into()));
        }
        Ok(out)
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
/// 100 = opposite). Returns `None` when the sizes or sample depths differ.
pub fn image_diff_percent(a: &Image, b: &Image) -> Option<f32> {
    if a.width() != b.width() || a.height() != b.height() || a.depth() != b.depth() {
        return None;
    }
    let max = f64::from(a.depth().max_value());
    let (total, count): (u64, usize) = match (a.as_u8(), b.as_u8(), a.as_u16(), b.as_u16()) {
        (Some(pa), Some(pb), _, _) => {
            let mut total: u64 = 0;
            for (ca, cb) in pa.chunks(1 << 16).zip(pb.chunks(1 << 16)) {
                let sum: u32 = ca.iter().zip(cb).map(|(&x, &y)| u32::from(x.abs_diff(y))).sum();
                total += u64::from(sum);
            }
            (total, pa.len())
        }
        (_, _, Some(pa), Some(pb)) => (pa.iter().zip(pb).map(|(&x, &y)| u64::from(x.abs_diff(y))).sum(), pa.len()),
        _ => return None,
    };
    if count == 0 {
        return Some(0.0);
    }
    Some((total as f64 / (count as f64 * max) * 100.0) as f32)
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
    fn resizer_keeps_flat_colour_and_depth() {
        let mut img = Image::new(16, 12);
        for px in img.pixels_mut().as_chunks_mut::<3>().0.iter_mut() {
            px.copy_from_slice(&[10, 120, 240]);
        }
        let big = Resizer::new().resize(&img, 40, 30).unwrap();
        assert_eq!((big.width(), big.height(), big.depth()), (40, 30, Depth::Eight));
        assert!(big
            .pixels()
            .as_chunks::<3>()
            .0
            .iter()
            .all(|p| p[0].abs_diff(10) <= 1 && p[1].abs_diff(120) <= 1 && p[2].abs_diff(240) <= 1));

        let mut deep = Image::with_depth(8, 8, Depth::Sixteen);
        deep.as_u16_mut().unwrap().fill(40_000);
        let small = Resizer::new().resize(&deep, 4, 4).unwrap();
        assert_eq!(small.depth(), Depth::Sixteen);
        assert!(small.as_u16().unwrap().iter().all(|v| v.abs_diff(40_000) <= 64));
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
        for (i, px) in img.pixels_mut().as_chunks_mut::<3>().0.iter_mut().enumerate() {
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
        let back = ToBgr::new().convert(&frame, &color, Depth::Eight).unwrap();
        let max_err = img.pixels().iter().zip(back.pixels()).map(|(&x, &y)| x.abs_diff(y)).max().unwrap();
        assert!(max_err <= 3, "round trip error {max_err}");
    }

    #[test]
    fn sixteen_bit_images_keep_ten_bit_precision() {
        // A 10-bit grey ramp must survive yuv444p10 -> BGR48 -> yuv444p10 without
        // losing the two low bits an 8-bit image would drop.
        let color = ColorInfo::resolve(AVCOL_SPC_BT709, false, 1920, 1080);
        let fmt = sys::AVPixelFormat::AV_PIX_FMT_YUV444P10LE;
        let (w, h) = (256, 8);
        let mut frame = Frame::alloc_video(fmt, w, h).unwrap();
        // SAFETY: the frame was just allocated with three 16-bit planes of w x h.
        unsafe {
            let f = frame.as_mut_ptr();
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let luma = (*f).data[0].add(y * (*f).linesize[0] as usize).cast::<u16>().add(x);
                    luma.write_unaligned(64 + (x as u16 * 3));
                    for plane in 1..3 {
                        let c = (*f).data[plane].add(y * (*f).linesize[plane] as usize).cast::<u16>().add(x);
                        c.write_unaligned(512);
                    }
                }
            }
        }
        let img = ToBgr::new().convert(&frame, &color, Depth::Sixteen).unwrap();
        assert_eq!(img.depth(), Depth::Sixteen);
        assert_eq!(img.stride(), 256 * 6);
        assert!(img.as_u8().is_none());
        let back = FromBgr::new(w, h, fmt, color).convert(&img).unwrap();
        let mut max_err = 0u16;
        // SAFETY: same layout as above.
        unsafe {
            let f = back.as_ptr();
            for x in 0..w as usize {
                let v = (*f).data[0].cast::<u16>().add(x).read_unaligned();
                max_err = max_err.max(v.abs_diff(64 + (x as u16 * 3)));
            }
        }
        assert!(max_err <= 1, "10-bit round trip error {max_err}");

        let mut a = Image::with_depth(2, 2, Depth::Sixteen);
        let b = Image::with_depth(2, 2, Depth::Sixteen);
        a.as_u16_mut().unwrap().fill(65_535);
        assert_eq!(image_diff_percent(&a, &b), Some(100.0));
        assert_eq!(image_diff_percent(&a, &Image::new(2, 2)), None);
    }
}
