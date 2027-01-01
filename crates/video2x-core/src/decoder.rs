//! Demuxing and video decoding.

use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::path::Path;
use std::ptr;

use crate::convert::ColorInfo;
use crate::error::{Error, Result};
use crate::ff::{self, sys, BufferRef, Frame, Packet, Rational};

const AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX: c_int = 0x01;

/// What is known about the input video stream once it is opened.
#[derive(Debug, Clone, Copy)]
pub struct StreamInfo {
    pub stream_index: usize,
    pub width: i32,
    pub height: i32,
    /// Software pixel format of the decoded frames.
    pub pix_fmt: sys::AVPixelFormat,
    /// Time base of the input video stream (the unit of frame timestamps).
    pub time_base: Rational,
    /// Average frame rate; may be invalid (0/0) for some inputs.
    pub frame_rate: Rational,
    pub sample_aspect_ratio: Rational,
    pub color: ColorInfo,
    pub color_range: sys::AVColorRange,
    pub color_primaries: sys::AVColorPrimaries,
    pub color_trc: sys::AVColorTransferCharacteristic,
    pub chroma_location: sys::AVChromaLocation,
    /// Frame count from the container, or an estimate from duration; 0 if unknown.
    pub total_frames: i64,
}

pub enum Received {
    Frame,
    /// The decoder needs more input.
    Again,
    /// The decoder is fully drained.
    Eof,
}

pub struct Decoder {
    fmt_ctx: *mut sys::AVFormatContext,
    dec_ctx: *mut sys::AVCodecContext,
    info: StreamInfo,
    /// Hardware pixel format chosen for this decoder; read by `get_format`.
    hw_pix_fmt: Box<c_int>,
    sw_frame: Frame,
    last_pts: i64,
    default_duration: i64,
}

// SAFETY: the contexts are owned exclusively by this value and FFmpeg does not
// tie them to the creating thread.
unsafe impl Send for Decoder {}

unsafe extern "C" fn get_hw_format(
    ctx: *mut sys::AVCodecContext,
    mut fmts: *const sys::AVPixelFormat,
) -> sys::AVPixelFormat {
    let wanted = *((*ctx).opaque as *const c_int);
    while *fmts != sys::AVPixelFormat::AV_PIX_FMT_NONE {
        if *fmts as c_int == wanted {
            return *fmts;
        }
        fmts = fmts.add(1);
    }
    log::error!("Failed to get the hardware surface format.");
    sys::AVPixelFormat::AV_PIX_FMT_NONE
}

fn video_frame_rate(fmt_ctx: *mut sys::AVFormatContext, stream: *mut sys::AVStream) -> Rational {
    // SAFETY: both pointers are valid for the duration of the call.
    unsafe {
        let mut r = (*stream).avg_frame_rate;
        if !ff::q_valid(r) {
            r = (*stream).r_frame_rate;
        }
        if !ff::q_valid(r) {
            r = sys::av_guess_frame_rate(fmt_ctx, stream, ptr::null_mut());
        }
        r
    }
}

fn estimate_frame_count(fmt_ctx: *mut sys::AVFormatContext, stream: *mut sys::AVStream, frame_rate: Rational) -> i64 {
    // SAFETY: both pointers are valid for the duration of the call.
    unsafe {
        let nb = (*stream).nb_frames;
        if nb > 0 {
            return nb;
        }
        let mut secs = 0.0;
        if (*fmt_ctx).duration != ff::NOPTS {
            secs = (*fmt_ctx).duration as f64 / f64::from(sys::AV_TIME_BASE);
        } else if (*stream).duration != ff::NOPTS {
            secs = (*stream).duration as f64 * ff::q2d((*stream).time_base);
        }
        let fps = ff::q2d(frame_rate);
        if secs <= 0.0 || fps <= 0.0 {
            return 0;
        }
        (secs * fps).round() as i64
    }
}

impl Decoder {
    pub fn open(path: &Path, hw: Option<(sys::AVHWDeviceType, &BufferRef)>) -> Result<Self> {
        let path_str =
            path.to_str().ok_or_else(|| Error::Config(format!("Input path is not valid UTF-8: {}", path.display())))?;
        let c_path = CString::new(path_str).map_err(|_| Error::Config("Input path contains a NUL byte".into()))?;

        let mut fmt_ctx: *mut sys::AVFormatContext = ptr::null_mut();
        // SAFETY: out pointer and path are valid.
        let ret = unsafe { sys::avformat_open_input(&mut fmt_ctx, c_path.as_ptr(), ptr::null_mut(), ptr::null_mut()) };
        ff::check(ret, &format!("Could not open input file '{path_str}'"))?;

        // From here on `dec` owns the contexts, so early returns clean up.
        let mut dec = Decoder {
            fmt_ctx,
            dec_ctx: ptr::null_mut(),
            info: StreamInfo {
                stream_index: 0,
                width: 0,
                height: 0,
                pix_fmt: sys::AVPixelFormat::AV_PIX_FMT_NONE,
                time_base: ff::q(0, 1),
                frame_rate: ff::q(0, 1),
                sample_aspect_ratio: ff::q(0, 1),
                color: ColorInfo::resolve(crate::convert::AVCOL_SPC_UNSPECIFIED, false, 0, 0),
                color_range: sys::AVColorRange::AVCOL_RANGE_UNSPECIFIED,
                color_primaries: sys::AVColorPrimaries::AVCOL_PRI_UNSPECIFIED,
                color_trc: sys::AVColorTransferCharacteristic::AVCOL_TRC_UNSPECIFIED,
                chroma_location: sys::AVChromaLocation::AVCHROMA_LOC_UNSPECIFIED,
                total_frames: 0,
            },
            hw_pix_fmt: Box::new(sys::AVPixelFormat::AV_PIX_FMT_NONE as c_int),
            sw_frame: Frame::new()?,
            last_pts: ff::NOPTS,
            default_duration: 1,
        };

        // SAFETY: fmt_ctx is a valid, opened input context owned by `dec`; every
        // pointer dereferenced below comes from it or from FFmpeg allocators.
        unsafe {
            ff::check(
                sys::avformat_find_stream_info(fmt_ctx, ptr::null_mut()),
                "Failed to retrieve input stream information",
            )?;

            let mut codec: *const sys::AVCodec = ptr::null();
            let idx = sys::av_find_best_stream(fmt_ctx, sys::AVMediaType::AVMEDIA_TYPE_VIDEO, -1, -1, &mut codec, 0);
            ff::check(idx, "Could not find a video stream in the input file")?;
            let stream = *(*fmt_ctx).streams.add(idx as usize);
            if codec.is_null() {
                return Err(Error::ffmpeg(
                    "Failed to find a decoder for the video stream",
                    sys::AVERROR_DECODER_NOT_FOUND,
                ));
            }

            dec.dec_ctx = sys::avcodec_alloc_context3(codec);
            if dec.dec_ctx.is_null() {
                return Err(Error::Processor("Failed to allocate the decoder context".into()));
            }
            let ctx = dec.dec_ctx;
            ff::check(
                sys::avcodec_parameters_to_context(ctx, (*stream).codecpar),
                "Failed to copy decoder parameters to the decoder context",
            )?;

            let frame_rate = video_frame_rate(fmt_ctx, stream);
            (*ctx).pkt_timebase = (*stream).time_base;
            (*ctx).framerate = frame_rate;
            // Let the decoder use all cores (frame and slice threading).
            (*ctx).thread_count = 0;

            if let Some((hw_type, hw_ctx)) = hw {
                let mut i = 0;
                loop {
                    let config = sys::avcodec_get_hw_config(codec, i);
                    if config.is_null() {
                        return Err(Error::Config(format!(
                            "The decoder for this video does not support the '{}' hardware device type.",
                            std::ffi::CStr::from_ptr(sys::av_hwdevice_get_type_name(hw_type)).to_string_lossy()
                        )));
                    }
                    if ((*config).methods as c_int & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0
                        && (*config).device_type == hw_type
                    {
                        *dec.hw_pix_fmt = (*config).pix_fmt as c_int;
                        break;
                    }
                    i += 1;
                }
                (*ctx).hw_device_ctx = hw_ctx.new_ref();
                (*ctx).opaque = &*dec.hw_pix_fmt as *const c_int as *mut c_void;
                (*ctx).get_format = Some(get_hw_format);
            }

            ff::check(
                sys::avcodec_open2(ctx, codec, ptr::null_mut()),
                &format!("Failed to open the decoder for stream #{idx}"),
            )?;

            let par = (*stream).codecpar;
            let (width, height) = ((*ctx).width, (*ctx).height);
            if width <= 0 || height <= 0 {
                return Err(Error::Processor("The input video has invalid dimensions".into()));
            }
            // With hardware decoding the context reports the hardware format;
            // the stream parameters hold the software one.
            let pix_fmt = if hw.is_some() { ff::pix_fmt_from_int((*par).format) } else { (*ctx).pix_fmt };
            let pix_name = ff::pix_fmt_name(pix_fmt);
            let full_range = (*ctx).color_range == sys::AVColorRange::AVCOL_RANGE_JPEG || pix_name.starts_with("yuvj");
            let time_base = (*stream).time_base;

            dec.info = StreamInfo {
                stream_index: idx as usize,
                width,
                height,
                pix_fmt,
                time_base,
                frame_rate,
                sample_aspect_ratio: (*ctx).sample_aspect_ratio,
                color: ColorInfo::resolve((*ctx).colorspace as c_int, full_range, width, height),
                color_range: (*ctx).color_range,
                color_primaries: (*ctx).color_primaries,
                color_trc: (*ctx).color_trc,
                chroma_location: (*ctx).chroma_sample_location,
                total_frames: estimate_frame_count(fmt_ctx, stream, frame_rate),
            };

            // Duration of one frame in stream time base units, used to repair
            // missing or non-increasing timestamps.
            let fps = ff::q2d(frame_rate);
            let tb = ff::q2d(time_base);
            if fps > 0.0 && tb > 0.0 {
                dec.default_duration = ((1.0 / fps / tb).round() as i64).max(1);
            }
        }
        Ok(dec)
    }

    pub fn info(&self) -> &StreamInfo {
        &self.info
    }

    pub(crate) fn format_ctx(&self) -> *mut sys::AVFormatContext {
        self.fmt_ctx
    }

    /// Read the next packet of any stream. Returns `false` at the end of the input.
    pub fn read_packet(&mut self, packet: &mut Packet) -> Result<bool> {
        packet.unref();
        // SAFETY: both pointers are valid and exclusively borrowed.
        let ret = unsafe { sys::av_read_frame(self.fmt_ctx, packet.as_mut_ptr()) };
        if ret == ff::AVERROR_EOF {
            return Ok(false);
        }
        ff::check(ret, "Error reading packet")?;
        Ok(true)
    }

    /// Feed a video packet to the decoder; `None` starts draining it.
    pub fn send_packet(&mut self, packet: Option<&Packet>) -> Result<()> {
        let p = packet.map_or(ptr::null(), Packet::as_ptr);
        // SAFETY: the context is open; the packet pointer is valid or NULL.
        let ret = unsafe { sys::avcodec_send_packet(self.dec_ctx, p) };
        if ret == ff::AVERROR_EOF {
            // Already draining.
            return Ok(());
        }
        if ret == sys::AVERROR_INVALIDDATA {
            // A damaged packet should not end the whole run.
            log::warn!("Skipping a corrupt video packet");
            return Ok(());
        }
        ff::check(ret, "Error sending packet to decoder")?;
        Ok(())
    }

    /// Receive the next decoded frame in software memory, with a valid,
    /// strictly increasing timestamp in the stream time base.
    pub fn receive_frame(&mut self, frame: &mut Frame) -> Result<Received> {
        frame.unref();
        // SAFETY: the context is open and the frame is exclusively borrowed.
        let ret = unsafe { sys::avcodec_receive_frame(self.dec_ctx, frame.as_mut_ptr()) };
        if ret == ff::AVERROR_EAGAIN {
            return Ok(Received::Again);
        }
        if ret == ff::AVERROR_EOF {
            return Ok(Received::Eof);
        }
        ff::check(ret, "Error decoding video frame")?;

        let hw_fmt = *self.hw_pix_fmt;
        if hw_fmt != sys::AVPixelFormat::AV_PIX_FMT_NONE as c_int && frame.format() == hw_fmt {
            // Download the hardware surface into system memory.
            self.sw_frame.unref();
            // SAFETY: both frames are valid; the destination is empty.
            unsafe {
                ff::check(
                    sys::av_hwframe_transfer_data(self.sw_frame.as_mut_ptr(), frame.as_ptr(), 0),
                    "Error transferring a hardware frame to system memory",
                )?;
                ff::check(
                    sys::av_frame_copy_props(self.sw_frame.as_mut_ptr(), frame.as_ptr()),
                    "Error copying frame properties",
                )?;
            }
            std::mem::swap(frame, &mut self.sw_frame);
            self.sw_frame.unref();
        }

        // SAFETY: the frame is valid.
        let (best, duration) = unsafe {
            let f = frame.as_ptr();
            ((*f).best_effort_timestamp, (*f).duration)
        };
        let step = if duration > 0 { duration } else { self.default_duration };
        let pts = repair_pts(best, self.last_pts, step);
        frame.set_pts(pts);
        self.last_pts = pts;
        Ok(Received::Frame)
    }
}

/// Choose a frame's timestamp: the decoder's when it is usable, otherwise the
/// previous one plus a frame duration.
pub(crate) fn repair_pts(best_effort: i64, last: i64, step: i64) -> i64 {
    if last == ff::NOPTS {
        if best_effort == ff::NOPTS {
            0
        } else {
            best_effort
        }
    } else if best_effort == ff::NOPTS || best_effort <= last {
        last + step.max(1)
    } else {
        best_effort
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: each pointer is either NULL or owned by this value.
        unsafe {
            if !self.dec_ctx.is_null() {
                sys::avcodec_free_context(&mut self.dec_ctx);
            }
            if !self.fmt_ctx.is_null() {
                sys::avformat_close_input(&mut self.fmt_ctx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pts_repair() {
        let n = ff::NOPTS;
        assert_eq!(repair_pts(n, n, 40), 0);
        assert_eq!(repair_pts(1000, n, 40), 1000);
        assert_eq!(repair_pts(1040, 1000, 40), 1040);
        // Missing, repeated and backwards timestamps are replaced.
        assert_eq!(repair_pts(n, 1000, 40), 1040);
        assert_eq!(repair_pts(1000, 1000, 40), 1040);
        assert_eq!(repair_pts(960, 1000, 40), 1040);
        assert_eq!(repair_pts(n, 5, 0), 6);
    }
}
