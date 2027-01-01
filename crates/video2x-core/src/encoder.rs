//! Video encoding and muxing, including pass-through of the other streams.

use std::ffi::{CStr, CString};
use std::os::raw::{c_int, c_void};
use std::path::Path;
use std::ptr;

use crate::config::EncoderConfig;
use crate::convert::{ColorInfo, AVCOL_SPC_RGB};
use crate::decoder::{Decoder, StreamInfo};
use crate::error::{Error, Result};
use crate::ff::{self, sys, BufferRef, Frame, Packet, Rational};

const AV_OPT_SEARCH_CHILDREN: c_int = 1;
const AV_PIX_FMT_FLAG_RGB: u64 = 1 << 5;
const AV_PIX_FMT_FLAG_ALPHA: u64 = 1 << 7;
const FF_COMPLIANCE_NORMAL: c_int = 0;

/// Quality settings applied when the user sets neither a bitrate nor a quality
/// option. The codecs' own defaults (for example CRF 23 for x264) visibly soften
/// freshly upscaled video.
const QUALITY_DEFAULTS: &[(&str, &str, &str)] =
    &[("libx264", "crf", "17"), ("libx265", "crf", "18"), ("libsvtav1", "crf", "24")];
const QUALITY_KEYS: &[&str] = &["crf", "qp", "cq", "cqp", "global_quality", "b", "x264-params", "x265-params"];

pub struct Encoder {
    ofmt_ctx: *mut sys::AVFormatContext,
    enc_ctx: *mut sys::AVCodecContext,
    out_vstream: c_int,
    /// Output stream index for each input stream, when it is copied.
    stream_map: Vec<Option<c_int>>,
    in_time_bases: Vec<Rational>,
    packet: Packet,
    header_written: bool,
    finished: bool,
    /// Decoding timestamp of the last packet copied from an earlier output;
    /// the encoder's first packets must come after it.
    copied_dts: Option<i64>,
}

// SAFETY: the contexts are owned exclusively by this value and FFmpeg does not
// tie them to the creating thread.
unsafe impl Send for Encoder {}

fn pix_fmt_flags(fmt: sys::AVPixelFormat) -> u64 {
    // SAFETY: the descriptor is a static table entry or NULL.
    unsafe {
        let desc = sys::av_pix_fmt_desc_get(fmt);
        if desc.is_null() {
            0
        } else {
            (*desc).flags as u64
        }
    }
}

/// Pick the encoder pixel format closest to `target`, optionally ignoring
/// formats with more than `max_depth` bits per sample.
fn default_pix_fmt(
    codec: *const sys::AVCodec,
    target: sys::AVPixelFormat,
    max_depth: Option<i32>,
) -> Result<sys::AVPixelFormat> {
    let none = sys::AVPixelFormat::AV_PIX_FMT_NONE;
    let mut list: *const c_void = ptr::null();
    // SAFETY: codec is a valid encoder; the out pointers are valid.
    let ret = unsafe {
        sys::avcodec_get_supported_config(
            ptr::null(),
            codec,
            sys::AVCodecConfig::AV_CODEC_CONFIG_PIX_FORMAT,
            0,
            &mut list,
            ptr::null_mut(),
        )
    };
    ff::check(ret, "Failed to get the encoder's supported pixel formats")?;
    if list.is_null() {
        // The encoder accepts anything.
        return Ok(if target == none { sys::AVPixelFormat::AV_PIX_FMT_YUV420P } else { target });
    }

    let has_alpha = c_int::from(target != none && pix_fmt_flags(target) & AV_PIX_FMT_FLAG_ALPHA != 0);
    let mut best = none;
    let mut p = list as *const sys::AVPixelFormat;
    // SAFETY: the list is terminated by AV_PIX_FMT_NONE.
    unsafe {
        while *p != none {
            if max_depth.is_some_and(|m| ff::pix_fmt_depth(*p) > m) {
                p = p.add(1);
                continue;
            }
            if target == none {
                best = *p;
                break;
            }
            if *p == target {
                best = target;
                break;
            }
            best = sys::av_find_best_pix_fmt_of_2(best, *p, target, has_alpha, ptr::null_mut());
            p = p.add(1);
        }
    }
    if best == none {
        return Err(Error::Config("No suitable pixel format found for the encoder".into()));
    }
    if target != none && best != target && max_depth.is_none() {
        log::warn!(
            "The encoder does not support pixel format '{}'; using '{}'",
            ff::pix_fmt_name(target),
            ff::pix_fmt_name(best)
        );
    }
    Ok(best)
}

fn cstring(s: &str, what: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::Config(format!("{what} contains a NUL byte")))
}

impl Encoder {
    /// Create the output file, open the video encoder and map the streams to copy.
    ///
    /// `time_base` is the unit of the timestamps later passed to [`Encoder::write_frame`].
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        path: &Path,
        input: &Decoder,
        info: &StreamInfo,
        cfg: &EncoderConfig,
        width: i32,
        height: i32,
        time_base: Rational,
        frame_rate: Rational,
        hw_ctx: Option<&BufferRef>,
    ) -> Result<Self> {
        let path_str = path
            .to_str()
            .ok_or_else(|| Error::Config(format!("Output path is not valid UTF-8: {}", path.display())))?;
        let c_path = cstring(path_str, "Output path")?;
        let c_codec = cstring(&cfg.codec, "Codec name")?;

        let mut ofmt_ctx: *mut sys::AVFormatContext = ptr::null_mut();
        // SAFETY: out pointer and path are valid.
        let ret =
            unsafe { sys::avformat_alloc_output_context2(&mut ofmt_ctx, ptr::null(), ptr::null(), c_path.as_ptr()) };
        if ret < 0 || ofmt_ctx.is_null() {
            return Err(Error::ffmpeg(
                format!("Could not create the output context for '{path_str}' (unknown container format?)"),
                if ret < 0 { ret } else { sys::AVERROR_UNKNOWN },
            ));
        }

        // From here on `enc` owns the contexts, so early returns clean up.
        let mut enc = Encoder {
            ofmt_ctx,
            enc_ctx: ptr::null_mut(),
            out_vstream: 0,
            stream_map: Vec::new(),
            in_time_bases: Vec::new(),
            packet: Packet::new()?,
            header_written: false,
            finished: false,
            copied_dts: None,
        };

        // SAFETY: all pointers below come from the two format contexts (both
        // alive for this call) or from FFmpeg allocators.
        unsafe {
            let ifmt_ctx = input.format_ctx();
            let codec = sys::avcodec_find_encoder_by_name(c_codec.as_ptr());
            if codec.is_null() {
                return Err(Error::Config(format!("Could not find encoder '{}'", cfg.codec)));
            }

            let out_vstream = sys::avformat_new_stream(ofmt_ctx, ptr::null());
            if out_vstream.is_null() {
                return Err(Error::Processor("Failed to allocate the output video stream".into()));
            }
            enc.out_vstream = (*out_vstream).index;

            enc.enc_ctx = sys::avcodec_alloc_context3(codec);
            if enc.enc_ctx.is_null() {
                return Err(Error::Processor("Failed to allocate the encoder context".into()));
            }
            let ctx = enc.enc_ctx;

            if let Some(hw) = hw_ctx {
                (*ctx).hw_device_ctx = hw.new_ref();
            }

            // Pixel format.
            (*ctx).pix_fmt = match &cfg.pix_fmt {
                Some(name) => {
                    ff::pix_fmt_by_name(name).ok_or_else(|| Error::Config(format!("Invalid pixel format '{name}'.")))?
                }
                None => {
                    // 10-bit H.264 (High 10) is not decodable by most hardware
                    // players, so it is only written on request.
                    let h264 = (*codec).id == sys::AVCodecID::AV_CODEC_ID_H264;
                    let cap = (h264 && ff::pix_fmt_depth(info.pix_fmt) > 8).then_some(8);
                    if cap.is_some() {
                        log::info!(
                            "The input has more than 8 bits per sample; H.264 output stays at 8 bits so it plays \
                             everywhere (use an HEVC or AV1 encoder, or --pix-fmt, to keep the depth)"
                        );
                    }
                    let f = default_pix_fmt(codec, info.pix_fmt, cap)?;
                    log::debug!("Auto-selected pixel format: {}", ff::pix_fmt_name(f));
                    f
                }
            };

            // Colour description. The matrix is the one the conversions use.
            let rgb_output = pix_fmt_flags((*ctx).pix_fmt) & AV_PIX_FMT_FLAG_RGB != 0;
            (*ctx).color_primaries = info.color_primaries;
            (*ctx).color_trc = info.color_trc;
            (*ctx).chroma_sample_location = info.chroma_location;
            (*ctx).color_range = if rgb_output { sys::AVColorRange::AVCOL_RANGE_JPEG } else { info.color_range };
            (*ctx).colorspace = colorspace_from_int(if rgb_output { AVCOL_SPC_RGB } else { info.color.colorspace });

            (*ctx).width = width;
            (*ctx).height = height;
            // Keep the display aspect ratio when the frame shape is unchanged.
            if i64::from(width) * i64::from(info.height) == i64::from(height) * i64::from(info.width) {
                (*ctx).sample_aspect_ratio = info.sample_aspect_ratio;
            }
            (*ctx).time_base = time_base;
            if ff::q_valid(frame_rate) {
                (*ctx).framerate = frame_rate;
            }

            // Rate control, GOP structure and threading. Negative values keep
            // the codec's own defaults.
            (*ctx).bit_rate = cfg.bit_rate;
            if cfg.rc_buffer_size > 0 {
                (*ctx).rc_buffer_size = cfg.rc_buffer_size;
            }
            if cfg.rc_min_rate > 0 {
                (*ctx).rc_min_rate = cfg.rc_min_rate;
            }
            if cfg.rc_max_rate > 0 {
                (*ctx).rc_max_rate = cfg.rc_max_rate;
            }
            if cfg.qmin >= 0 {
                (*ctx).qmin = cfg.qmin;
            }
            if cfg.qmax >= 0 {
                (*ctx).qmax = cfg.qmax;
            }
            if cfg.gop_size >= 0 {
                (*ctx).gop_size = cfg.gop_size;
            }
            if cfg.max_b_frames >= 0 {
                (*ctx).max_b_frames = cfg.max_b_frames;
            }
            if cfg.keyint_min >= 0 {
                (*ctx).keyint_min = cfg.keyint_min;
            }
            if cfg.refs >= 0 {
                (*ctx).refs = cfg.refs;
            }
            (*ctx).thread_count = cfg.thread_count.max(0);
            if cfg.delay > 0 {
                (*ctx).delay = cfg.delay;
            }

            // Extra options, plus a quality default when none was given.
            let mut opts = cfg.extra_opts.clone();
            let user_set_quality = cfg.bit_rate > 0 || opts.iter().any(|(k, _)| QUALITY_KEYS.contains(&k.as_str()));
            if !user_set_quality {
                if let Some((_, k, v)) = QUALITY_DEFAULTS.iter().find(|(c, _, _)| *c == cfg.codec) {
                    log::info!("No quality option given; using {k}={v} for {}", cfg.codec);
                    opts.push(((*k).to_owned(), (*v).to_owned()));
                }
            }
            for (key, value) in &opts {
                log::debug!("Setting encoder option '{key}' to '{value}'");
                let (k, v) = (cstring(key, "Encoder option name")?, cstring(value, "Encoder option value")?);
                let ret = sys::av_opt_set(ctx as *mut c_void, k.as_ptr(), v.as_ptr(), AV_OPT_SEARCH_CHILDREN);
                if ret < 0 {
                    log::warn!("Failed to set encoder option '{key}' to '{value}': {}", ff::err_string(ret));
                }
            }

            if ((*(*ofmt_ctx).oformat).flags & sys::AVFMT_GLOBALHEADER as c_int) != 0 {
                (*ctx).flags |= sys::AV_CODEC_FLAG_GLOBAL_HEADER as c_int;
            }

            ff::check(
                sys::avcodec_open2(ctx, codec, ptr::null_mut()),
                &format!("Cannot open video encoder '{}'", cfg.codec),
            )?;
            ff::check(
                sys::avcodec_parameters_from_context((*out_vstream).codecpar, ctx),
                "Failed to copy encoder parameters to the output video stream",
            )?;
            (*out_vstream).time_base = (*ctx).time_base;
            if ff::q_valid(frame_rate) {
                (*out_vstream).avg_frame_rate = frame_rate;
                (*out_vstream).r_frame_rate = frame_rate;
            }

            // Carry over what describes the video beyond the pixels.
            let in_vstream = *(*ifmt_ctx).streams.add(info.stream_index);
            sys::av_dict_copy(&mut (*out_vstream).metadata, (*in_vstream).metadata, 0);
            (*out_vstream).disposition = (*in_vstream).disposition;
            copy_video_side_data((*in_vstream).codecpar, (*out_vstream).codecpar);
            sys::av_dict_copy(&mut (*ofmt_ctx).metadata, (*ifmt_ctx).metadata, 0);
            copy_chapters(ifmt_ctx, ofmt_ctx);

            // Map the other streams.
            let nb_streams = (*ifmt_ctx).nb_streams as usize;
            let mut stream_map = vec![None; nb_streams];
            enc.in_time_bases = (0..nb_streams).map(|i| (*(*(*ifmt_ctx).streams.add(i))).time_base).collect();
            let oformat = (*ofmt_ctx).oformat;
            let is_matroska = CStr::from_ptr((*oformat).name).to_string_lossy().contains("matroska");

            for (i, mapped) in stream_map.iter_mut().enumerate() {
                if i == info.stream_index {
                    continue;
                }
                let in_stream = *(*ifmt_ctx).streams.add(i);
                let in_par = (*in_stream).codecpar;
                let kind = match (*in_par).codec_type {
                    sys::AVMediaType::AVMEDIA_TYPE_AUDIO if cfg.copy_audio_streams => "audio",
                    sys::AVMediaType::AVMEDIA_TYPE_SUBTITLE if cfg.copy_subtitle_streams => "subtitle",
                    // Attachments are mostly subtitle fonts; only Matroska stores them.
                    sys::AVMediaType::AVMEDIA_TYPE_ATTACHMENT if cfg.copy_subtitle_streams && is_matroska => {
                        "attachment"
                    }
                    _ => continue,
                };
                if kind != "attachment"
                    && sys::avformat_query_codec(oformat, (*in_par).codec_id, FF_COMPLIANCE_NORMAL) == 0
                {
                    log::warn!(
                        "Not copying {kind} stream #{i}: its codec '{}' cannot be stored in this output \
                         container (use .mkv to keep it)",
                        CStr::from_ptr(sys::avcodec_get_name((*in_par).codec_id)).to_string_lossy()
                    );
                    continue;
                }

                let out_stream = sys::avformat_new_stream(ofmt_ctx, ptr::null());
                if out_stream.is_null() {
                    return Err(Error::Processor("Failed to allocate an output stream".into()));
                }
                ff::check(
                    sys::avcodec_parameters_copy((*out_stream).codecpar, in_par),
                    "Failed to copy codec parameters",
                )?;
                (*(*out_stream).codecpar).codec_tag = 0;
                sys::av_dict_copy(&mut (*out_stream).metadata, (*in_stream).metadata, 0);
                (*out_stream).disposition = (*in_stream).disposition;
                (*out_stream).time_base = (*in_stream).time_base;
                log::debug!("Copying {kind} stream: {i} (in) -> {} (out)", (*out_stream).index);
                *mapped = Some((*out_stream).index);
            }
            enc.stream_map = stream_map;

            if is_matroska {
                // Matroska collects packets into clusters and writes a
                // cluster when it is full: by default after five seconds of
                // video, which is minutes of work for a slow model. Shorter
                // clusters put frames on disk sooner, so a run that is cut
                // off loses less.
                let ret = sys::av_opt_set(
                    ofmt_ctx as *mut c_void,
                    c"cluster_time_limit".as_ptr(),
                    c"1000".as_ptr(),
                    AV_OPT_SEARCH_CHILDREN,
                );
                if ret < 0 {
                    log::debug!("Could not shorten the Matroska clusters: {}", ff::err_string(ret));
                }
            }

            if ((*oformat).flags & sys::AVFMT_NOFILE as c_int) == 0 {
                ff::check(
                    sys::avio_open(&mut (*ofmt_ctx).pb, c_path.as_ptr(), sys::AVIO_FLAG_WRITE as c_int),
                    &format!("Could not open output file '{path_str}'"),
                )?;
            }
            ff::check(sys::avformat_write_header(ofmt_ctx, ptr::null_mut()), "Error writing the output file header")?;
            enc.header_written = true;
        }
        Ok(enc)
    }

    /// Pixel format the encoder expects.
    pub fn pix_fmt(&self) -> sys::AVPixelFormat {
        // SAFETY: enc_ctx is valid once `open` returned.
        unsafe { (*self.enc_ctx).pix_fmt }
    }

    /// A hash of what a decoder has to know about the video stream beyond
    /// its packets. Packets of an earlier output can only be carried over
    /// into this one when it is the same as it was then.
    pub fn stream_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut add = |bytes: &[u8]| {
            for &b in bytes {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        // SAFETY: enc_ctx is valid once `open` returned; extradata is either
        // NULL or `extradata_size` bytes long.
        unsafe {
            let ctx = self.enc_ctx;
            for v in [(*ctx).codec_id as i64, (*ctx).width.into(), (*ctx).height.into(), (*ctx).pix_fmt as i64] {
                add(&v.to_le_bytes());
            }
            if !(*ctx).extradata.is_null() && (*ctx).extradata_size > 0 {
                add(std::slice::from_raw_parts((*ctx).extradata, (*ctx).extradata_size as usize));
            }
        }
        hash
    }

    /// Write a video packet taken from an earlier output of the same stream.
    /// `pts` and `dts` are its timestamps in `time_base` units.
    pub fn write_copied_video(&mut self, packet: &mut Packet, time_base: Rational, pts: i64, dts: i64) -> Result<()> {
        // SAFETY: the packet is valid and exclusively borrowed; the output
        // stream index came from this context.
        unsafe {
            let out_stream = *(*self.ofmt_ctx).streams.add(self.out_vstream as usize);
            let p = packet.as_mut_ptr();
            (*p).pts = pts;
            (*p).dts = dts;
            sys::av_packet_rescale_ts(p, time_base, (*out_stream).time_base);
            (*p).stream_index = self.out_vstream;
            (*p).pos = -1;
            self.copied_dts = Some((*p).dts);
            ff::check(sys::av_interleaved_write_frame(self.ofmt_ctx, p), "Error muxing a copied video packet")?;
        }
        Ok(())
    }

    /// Encode one frame. Its `pts` must be in the time base given to `open`.
    pub fn write_frame(&mut self, frame: &mut Frame) -> Result<()> {
        // SAFETY: the frame is valid and exclusively borrowed; enc_ctx is open.
        unsafe {
            let f = frame.as_mut_ptr();
            // Let the encoder decide frame types and durations.
            (*f).pict_type = sys::AVPictureType::AV_PICTURE_TYPE_NONE;
            (*f).duration = 0;
            (*f).colorspace = (*self.enc_ctx).colorspace;
            (*f).color_range = (*self.enc_ctx).color_range;
            ff::check(sys::avcodec_send_frame(self.enc_ctx, f), "Error sending frame to encoder")?;
        }
        self.drain()
    }

    /// Copy a packet of a non-video input stream to the output, if that stream is mapped.
    pub fn write_packet(&mut self, packet: &mut Packet) -> Result<()> {
        let in_idx = packet.stream_index();
        let Some(Some(out_idx)) = self.stream_map.get(in_idx).copied() else {
            return Ok(());
        };
        // SAFETY: the packet is valid; the output stream index came from this context.
        unsafe {
            let out_stream = *(*self.ofmt_ctx).streams.add(out_idx as usize);
            let p = packet.as_mut_ptr();
            sys::av_packet_rescale_ts(p, self.in_time_bases[in_idx], (*out_stream).time_base);
            (*p).stream_index = out_idx;
            (*p).pos = -1;
            ff::check(sys::av_interleaved_write_frame(self.ofmt_ctx, p), "Error muxing audio/subtitle packet")?;
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<()> {
        loop {
            // SAFETY: the contexts and the packet are valid and exclusively owned.
            unsafe {
                let pkt = self.packet.as_mut_ptr();
                let ret = sys::avcodec_receive_packet(self.enc_ctx, pkt);
                if ret == ff::AVERROR_EAGAIN || ret == ff::AVERROR_EOF {
                    return Ok(());
                }
                ff::check(ret, "Error encoding frame")?;
                let out_stream = *(*self.ofmt_ctx).streams.add(self.out_vstream as usize);
                sys::av_packet_rescale_ts(pkt, (*self.enc_ctx).time_base, (*out_stream).time_base);
                (*pkt).stream_index = self.out_vstream;
                // Right after copied packets, keep decoding order intact.
                if let Some(last) = self.copied_dts {
                    if (*pkt).dts != ff::NOPTS && (*pkt).dts <= last {
                        (*pkt).dts = last + 1;
                        self.copied_dts = Some(last + 1);
                    } else {
                        self.copied_dts = None;
                    }
                }
                let ret = sys::av_interleaved_write_frame(self.ofmt_ctx, pkt);
                sys::av_packet_unref(pkt);
                ff::check(ret, "Error muxing video packet")?;
            }
        }
    }

    /// Flush the encoder and finalize the output file.
    pub fn finish(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        // SAFETY: the contexts are valid; a NULL frame starts draining.
        unsafe {
            ff::check(sys::avcodec_send_frame(self.enc_ctx, ptr::null()), "Error flushing encoder")?;
        }
        self.drain()?;
        // SAFETY: the header was written, so the trailer may be written once.
        unsafe {
            ff::check(sys::av_write_trailer(self.ofmt_ctx), "Error writing output file trailer")?;
        }
        Ok(())
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: each pointer is either NULL or owned by this value.
        unsafe {
            if self.header_written && !self.finished {
                // Best effort: leave a readable file behind after an error.
                sys::av_write_trailer(self.ofmt_ctx);
            }
            if !self.enc_ctx.is_null() {
                sys::avcodec_free_context(&mut self.enc_ctx);
            }
            if !self.ofmt_ctx.is_null() {
                if ((*(*self.ofmt_ctx).oformat).flags & sys::AVFMT_NOFILE as c_int) == 0
                    && !(*self.ofmt_ctx).pb.is_null()
                {
                    sys::avio_closep(&mut (*self.ofmt_ctx).pb);
                }
                sys::avformat_free_context(self.ofmt_ctx);
            }
        }
    }
}

fn colorspace_from_int(v: c_int) -> sys::AVColorSpace {
    // SAFETY: only values from `ColorInfo::resolve` or AVCOL_SPC_RGB reach here,
    // all of which are valid `AVColorSpace` discriminants.
    unsafe { std::mem::transmute::<c_int, sys::AVColorSpace>(v) }
}

/// Copy stream-level side data that stays true after scaling (rotation, HDR
/// mastering metadata, stereo / spherical layout).
unsafe fn copy_video_side_data(src: *const sys::AVCodecParameters, dst: *mut sys::AVCodecParameters) {
    use sys::AVPacketSideDataType as T;
    let wanted = [
        T::AV_PKT_DATA_DISPLAYMATRIX,
        T::AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
        T::AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
        T::AV_PKT_DATA_STEREO3D,
        T::AV_PKT_DATA_SPHERICAL,
    ];
    for i in 0..(*src).nb_coded_side_data.max(0) as usize {
        let sd = (*src).coded_side_data.add(i);
        if !wanted.contains(&(*sd).type_) || (*sd).data.is_null() || (*sd).size == 0 {
            continue;
        }
        let already = (0..(*dst).nb_coded_side_data.max(0) as usize)
            .any(|j| (*(*dst).coded_side_data.add(j)).type_ == (*sd).type_);
        if already {
            continue;
        }
        let new_sd = sys::av_packet_side_data_new(
            &mut (*dst).coded_side_data,
            &mut (*dst).nb_coded_side_data,
            (*sd).type_,
            (*sd).size,
            0,
        );
        if !new_sd.is_null() {
            ptr::copy_nonoverlapping((*sd).data, (*new_sd).data, (*sd).size);
        }
    }
}

unsafe fn copy_chapters(ifmt_ctx: *mut sys::AVFormatContext, ofmt_ctx: *mut sys::AVFormatContext) {
    let n = (*ifmt_ctx).nb_chapters as usize;
    if n == 0 {
        return;
    }
    let arr = sys::av_calloc(n, std::mem::size_of::<*mut sys::AVChapter>()) as *mut *mut sys::AVChapter;
    if arr.is_null() {
        return;
    }
    let mut count = 0;
    for i in 0..n {
        let src = *(*ifmt_ctx).chapters.add(i);
        let ch = sys::av_mallocz(std::mem::size_of::<sys::AVChapter>()) as *mut sys::AVChapter;
        if ch.is_null() {
            break;
        }
        (*ch).id = (*src).id;
        (*ch).time_base = (*src).time_base;
        (*ch).start = (*src).start;
        (*ch).end = (*src).end;
        sys::av_dict_copy(&mut (*ch).metadata, (*src).metadata, 0);
        *arr.add(count) = ch;
        count += 1;
    }
    (*ofmt_ctx).chapters = arr;
    (*ofmt_ctx).nb_chapters = count as _;
}

/// The colour description used for conversions into the encoder's format.
pub fn output_color(info: &StreamInfo) -> ColorInfo {
    info.color
}
