//! Continuing an interrupted run from the output file it left behind.
//!
//! While a run is in progress a small marker file sits beside the output. It
//! names the input and the settings, and is removed when the run completes.
//! A later run with the same input and settings can then take the unfinished
//! output over: its video packets are copied into a new file as they are, the
//! input is decoded (not processed) up to that point, and processing goes on
//! from there.
//!
//! The unfinished file itself says how far the earlier run got, so a crash or
//! a power cut is handled like a clean stop, as long as the container can be
//! read afterwards (Matroska can; MP4 only after a clean stop).

use std::ffi::{CStr, CString};
use std::os::raw::c_int;
use std::path::{Path, PathBuf};
use std::ptr;

use crate::config::{EncoderConfig, Processor, ProcessorConfig, SEEDVR2_SCALES};
use crate::encoder::Encoder;
use crate::error::{Error, Result};
use crate::ff::{self, sys, BitstreamFilter, Frame, Packet, Rational};

/// Most frames held in memory while the point to continue from is searched.
/// It bounds the distance between two places where the old file can be cut.
const MAX_CUT_DISTANCE: usize = 256;
/// Most packet data kept for decoding the frames around the join.
const MAX_JOIN_BYTES: usize = 1 << 30;
/// An unreadable unfinished output up to this size is taken to hold nothing
/// yet: a run that is cut off early leaves little more than a file header.
const NOTHING_YET_BYTES: u64 = 4 << 20;

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// The marker file of a run writing `output`.
pub fn marker_path(output: &Path) -> PathBuf {
    with_suffix(output, ".v2x-resume")
}

/// Where the unfinished output is kept while a run continues it.
pub fn part_path(output: &Path) -> PathBuf {
    with_suffix(output, ".v2x-part")
}

fn fnv1a(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

const FNV_START: u64 = 0xcbf2_9ce4_8422_2325;

/// What a run is identified by. Settings that do not change the picture (the
/// GPU, the tile size, where the models run) are left out on purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Identity {
    input_size: u64,
    input_modified: u64,
    settings: u64,
}

impl Identity {
    fn of(input: &Path, proc_cfg: &ProcessorConfig, enc_cfg: &EncoderConfig) -> Result<Self> {
        let meta = std::fs::metadata(input)?;
        let modified =
            meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        Ok(Identity { input_size: meta.len(), input_modified: modified, settings: settings_hash(proc_cfg, enc_cfg) })
    }

    /// Whether `marker`, left by an earlier run, stands for the same input
    /// and the same picture as this one.
    fn continues(&self, marker: &Identity, proc_cfg: &ProcessorConfig, enc_cfg: &EncoderConfig) -> bool {
        (self.input_size, self.input_modified) == (marker.input_size, marker.input_modified)
            && (self.settings == marker.settings || {
                let encoders = same_encoding(enc_cfg);
                same_picture(proc_cfg)
                    .iter()
                    .any(|proc_cfg| encoders.iter().any(|enc_cfg| settings_hash(proc_cfg, enc_cfg) == marker.settings))
            })
    }
}

fn settings_hash(proc_cfg: &ProcessorConfig, enc_cfg: &EncoderConfig) -> u64 {
    let mut hash = FNV_START;
    fnv1a(&mut hash, settings_text(proc_cfg, enc_cfg).as_bytes());
    hash
}

/// The settings that decide the picture, as the text a run is recognised by.
/// A setting added later is only written when it is used, so that runs
/// started before it existed can still be continued.
fn settings_text(proc_cfg: &ProcessorConfig, enc_cfg: &EncoderConfig) -> String {
    let mut text = format!("{:?}|{:?}|{:?}|{:?}", proc_cfg.processor, proc_cfg.width, proc_cfg.height, enc_cfg);
    if let Some(height) = proc_cfg.restore_height {
        text.push_str(&format!("|restore_height={height}"));
    }
    text
}

/// `proc_cfg` and the other settings that give the very same picture, so
/// that a run started with any of them can be continued with it.
///
/// SeedVR2's scaling factor only counts when no output size is given, but it
/// is part of the text above all the same. The window fills it in from its
/// (hidden) factor choice and the command line from `-s`, so without this a
/// run started in one could not be continued in the other.
fn same_picture(proc_cfg: &ProcessorConfig) -> Vec<ProcessorConfig> {
    let mut all = vec![proc_cfg.clone()];
    if let Processor::SeedVr2 { scale: own, .. } = proc_cfg.processor {
        if proc_cfg.width.is_some() || proc_cfg.height.is_some() {
            all.extend(SEEDVR2_SCALES.filter(|&other| other != own).map(|other| {
                let mut cfg = proc_cfg.clone();
                if let Processor::SeedVr2 { scale, .. } = &mut cfg.processor {
                    *scale = other;
                }
                cfg
            }));
        }
    }
    all
}

/// `enc_cfg` and the other settings that encode the very same way. The
/// encoder's delay is only set when it is above zero; the command line
/// leaves it at 0 and the window at -1.
fn same_encoding(enc_cfg: &EncoderConfig) -> Vec<EncoderConfig> {
    let mut all = vec![enc_cfg.clone()];
    if enc_cfg.delay <= 0 {
        all.extend([0, -1].into_iter().filter(|&other| other != enc_cfg.delay).map(|delay| {
            let mut cfg = enc_cfg.clone();
            cfg.delay = delay;
            cfg
        }));
    }
    all
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Marker {
    identity: Identity,
    /// Hash of the video stream's description (see [`Encoder::stream_hash`]).
    stream: u64,
}

impl Marker {
    fn to_text(self, input: &Path) -> String {
        format!(
            "video2x-resume 1\ninput={}\ninput_size={}\ninput_modified={}\nsettings={:016x}\nstream={:016x}\n",
            input.display(),
            self.identity.input_size,
            self.identity.input_modified,
            self.identity.settings,
            self.stream
        )
    }

    fn parse(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next()? != "video2x-resume 1" {
            return None;
        }
        let (mut size, mut modified, mut settings, mut stream) = (None, None, None, None);
        for line in lines {
            let Some((key, value)) = line.split_once('=') else { continue };
            match key {
                "input_size" => size = value.parse().ok(),
                "input_modified" => modified = value.parse().ok(),
                "settings" => settings = u64::from_str_radix(value, 16).ok(),
                "stream" => stream = u64::from_str_radix(value, 16).ok(),
                _ => {}
            }
        }
        Some(Marker {
            identity: Identity { input_size: size?, input_modified: modified?, settings: settings? },
            stream: stream?,
        })
    }

    fn read(output: &Path) -> Option<Self> {
        Marker::parse(&std::fs::read_to_string(marker_path(output)).ok()?)
    }
}

/// Whether a run with these settings can continue what is at `output`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// No interrupted run left anything there.
    Nothing,
    /// An interrupted run of this input with these settings can be continued.
    Ready,
    /// An interrupted run left something, but of another input or with other settings.
    Changed,
}

pub fn status(input: &Path, output: &Path, proc_cfg: &ProcessorConfig, enc_cfg: &EncoderConfig) -> Status {
    let marker = marker_path(output);
    if !marker.is_file() || !(output.is_file() || part_path(output).is_file()) {
        return Status::Nothing;
    }
    match (Marker::read(output), Identity::of(input, proc_cfg, enc_cfg)) {
        (Some(marker), Ok(identity)) if identity.continues(&marker.identity, proc_cfg, enc_cfg) => Status::Ready,
        _ => Status::Changed,
    }
}

/// Note beside `output` that a run is in progress.
pub fn write_marker(
    input: &Path,
    output: &Path,
    proc_cfg: &ProcessorConfig,
    enc_cfg: &EncoderConfig,
    stream: u64,
) -> Result<()> {
    let marker = Marker { identity: Identity::of(input, proc_cfg, enc_cfg)?, stream };
    std::fs::write(marker_path(output), marker.to_text(input))?;
    Ok(())
}

/// The run writing `output` is complete: nothing is left to continue.
pub fn remove_marker(output: &Path) {
    let _ = std::fs::remove_file(marker_path(output));
}

/// Drop what an earlier run set aside; `output` now holds at least as much.
pub fn remove_part(output: &Path) {
    let _ = std::fs::remove_file(part_path(output));
}

/// The places where a stream can be cut, given its packets' timestamps in
/// file (decoding) order: the counts `m` for which the first `m` packets are
/// exactly the first `m` frames shown. B-frames are stored after the later
/// frame they refer to, so not every count qualifies.
fn cut_points(pts: &[i64]) -> Vec<usize> {
    let n = pts.len();
    let mut later_min = vec![i64::MAX; n + 1];
    for i in (0..n).rev() {
        later_min[i] = pts[i].min(later_min[i + 1]);
    }
    let mut cuts = Vec::new();
    let mut earlier_max = i64::MIN;
    for m in 1..=n {
        earlier_max = earlier_max.max(pts[m - 1]);
        if earlier_max < later_min[m] {
            cuts.push(m);
        }
    }
    cuts
}

/// The largest value in the ascending list `cuts` that is at most `limit`; 0 if none.
fn last_cut_within(cuts: &[usize], limit: usize) -> usize {
    match cuts.partition_point(|&c| c <= limit) {
        0 => 0,
        i => cuts[i - 1],
    }
}

/// A media file opened for reading the packets of its video stream.
struct Input {
    ctx: *mut sys::AVFormatContext,
    stream: usize,
    time_base: Rational,
}

impl Input {
    fn open(path: &Path) -> Result<Self> {
        let text =
            path.to_str().ok_or_else(|| Error::Config(format!("The path is not valid UTF-8: {}", path.display())))?;
        let c_path = CString::new(text).map_err(|_| Error::Config("The path contains a NUL byte".into()))?;
        let mut ctx: *mut sys::AVFormatContext = ptr::null_mut();
        // SAFETY: the out pointer and the path are valid.
        let ret = unsafe { sys::avformat_open_input(&mut ctx, c_path.as_ptr(), ptr::null_mut(), ptr::null_mut()) };
        ff::check(ret, &format!("Could not open '{text}'"))?;
        // From here on Drop closes the file.
        let mut input = Input { ctx, stream: 0, time_base: ff::q(0, 1) };
        // SAFETY: ctx is a valid, opened input context owned by `input`.
        unsafe {
            ff::check(sys::avformat_find_stream_info(ctx, ptr::null_mut()), "Failed to read the stream information")?;
            let idx = sys::av_find_best_stream(ctx, sys::AVMediaType::AVMEDIA_TYPE_VIDEO, -1, -1, ptr::null_mut(), 0);
            ff::check(idx, "No video stream found")?;
            input.stream = idx as usize;
            for i in 0..(*ctx).nb_streams as usize {
                let stream = *(*ctx).streams.add(i);
                if i == input.stream {
                    input.time_base = (*stream).time_base;
                } else {
                    (*stream).discard = sys::AVDiscard::AVDISCARD_ALL;
                }
            }
        }
        Ok(input)
    }

    fn params(&self) -> *const sys::AVCodecParameters {
        // SAFETY: the stream index came from this context.
        unsafe { (*(*(*self.ctx).streams.add(self.stream))).codecpar }
    }

    /// The next usable video packet. `false` at the end of the file, and
    /// also where the file turns out to be damaged or cut short.
    fn next(&mut self, packet: &mut Packet) -> bool {
        loop {
            packet.unref();
            // SAFETY: both pointers are valid and exclusively borrowed.
            if unsafe { sys::av_read_frame(self.ctx, packet.as_mut_ptr()) } < 0 {
                return false;
            }
            if packet.stream_index() != self.stream {
                continue;
            }
            return !packet.is_corrupt() && packet.pts() != ff::NOPTS && packet.size() > 0;
        }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        // SAFETY: the context is owned by this value and closed once.
        unsafe { sys::avformat_close_input(&mut self.ctx) }
    }
}

/// What an unfinished output file holds.
#[derive(Debug, Clone)]
pub struct Partial {
    path: PathBuf,
    time_base: (i32, i32),
    /// Timestamps of the usable video packets, in file order.
    pts: Vec<i64>,
    /// The same timestamps in display order.
    sorted: Vec<i64>,
    /// How much decoding timestamps sit before display timestamps.
    dts_shift: i64,
    cuts: Vec<usize>,
}

impl Partial {
    /// Read through `path` and note its video packets.
    pub fn scan(path: &Path) -> Result<Self> {
        let mut input = Input::open(path)?;
        let mut packet = Packet::new()?;
        let mut pts = Vec::new();
        while input.next(&mut packet) {
            pts.push(packet.pts());
        }
        // The last packet may have been cut short by whatever ended the run.
        pts.pop();
        let time_base = (input.time_base.num, input.time_base.den);
        Ok(Partial::from_pts(path.to_path_buf(), time_base, pts))
    }

    fn from_pts(path: PathBuf, time_base: (i32, i32), pts: Vec<i64>) -> Self {
        let mut sorted = pts.clone();
        sorted.sort_unstable();
        let dts_shift = sorted.iter().zip(&pts).map(|(s, p)| s - p).max().unwrap_or(0).max(0);
        let cuts = cut_points(&pts);
        Partial { path, time_base, pts, sorted, dts_shift, cuts }
    }

    /// Number of video frames that may be reusable.
    pub fn frames(&self) -> usize {
        self.cuts.last().copied().unwrap_or(0)
    }

    fn time_base(&self) -> Rational {
        ff::q(self.time_base.0, self.time_base.1)
    }
}

/// An unfinished output set aside for a run that continues it. Unless
/// [`Takeover::keep`] is called, dropping it puts the file back, so a run
/// that fails before it has copied the old frames loses nothing.
pub struct Takeover {
    partial: Partial,
    output: PathBuf,
    stream: u64,
    restore: bool,
}

impl Takeover {
    pub fn partial(&self) -> &Partial {
        &self.partial
    }

    /// The copied packets only decode with the stream description they were
    /// written for; check that the new encoder produces the same one.
    pub fn check_stream(&self, stream: u64) -> Result<()> {
        if stream == self.stream {
            return Ok(());
        }
        Err(Error::Config(format!(
            "The unfinished '{}' cannot be continued: the encoder now describes its video differently than when \
             that file was started (another FFmpeg or encoder version, or another computer). Start over instead.",
            self.output.display()
        )))
    }

    /// The new output now holds the old frames; the old file stays beside it
    /// until the run has closed the new one.
    pub fn keep(&mut self) {
        self.restore = false;
    }
}

impl Drop for Takeover {
    fn drop(&mut self) {
        if self.restore {
            let _ = std::fs::remove_file(&self.output);
            if let Err(e) = std::fs::rename(&self.partial.path, &self.output) {
                log::warn!(
                    "The unfinished output could not be put back; it is kept as '{}' ({e})",
                    self.partial.path.display()
                );
            }
        }
    }
}

/// Set the unfinished output at `output` aside so that a new file can be
/// written there. `None` when there is nothing to continue.
pub fn take_over(
    input: &Path,
    output: &Path,
    proc_cfg: &ProcessorConfig,
    enc_cfg: &EncoderConfig,
) -> Result<Option<Takeover>> {
    match status(input, output, proc_cfg, enc_cfg) {
        Status::Nothing if output.is_file() => {
            // It may well be the finished result of this very job.
            return Err(Error::Config(format!(
                "'{}' exists and was not left by an interrupted run, so there is nothing to continue. Remove it, \
                 or start without resuming to replace it.",
                output.display()
            )));
        }
        Status::Nothing => {
            log::info!("There is no unfinished run to continue; starting from the beginning");
            remove_part(output);
            return Ok(None);
        }
        Status::Changed => {
            return Err(Error::Config(format!(
                "'{}' was left by a run with another input or other settings, so it cannot be continued. Use the \
                 same settings as before, or start over.",
                output.display()
            )));
        }
        Status::Ready => {}
    }
    let Some(marker) = Marker::read(output) else {
        return Err(Error::Config("The resume marker could not be read.".into()));
    };

    // A run that was itself continuing may have left both files. Use the one
    // that holds more.
    let part = part_path(output);
    let scan = |path: &Path| if path.is_file() { Partial::scan(path).ok() } else { None };
    let (from_output, from_part) = (scan(output), scan(&part));
    let partial = match (from_output, from_part) {
        (Some(new), old) if old.as_ref().is_none_or(|old| new.frames() >= old.frames()) => {
            let _ = std::fs::remove_file(&part);
            std::fs::rename(output, &part)?;
            new
        }
        (_, Some(old)) => {
            let _ = std::fs::remove_file(output);
            old
        }
        _ => {
            let size = |path: &Path| std::fs::metadata(path).map_or(0, |m| m.len());
            if size(output).max(size(&part)) <= NOTHING_YET_BYTES {
                log::info!("The unfinished run had not written any video yet; starting from the beginning");
                remove_part(output);
                return Ok(None);
            }
            return Err(Error::Config(format!(
                "The unfinished '{}' cannot be read, so it cannot be continued. (A Matroska file, .mkv, stays \
                 readable when a run is cut off; an MP4 file only after a stop.) Start over instead.",
                output.display()
            )));
        }
    };
    let partial = Partial { path: part, ..partial };
    Ok(Some(Takeover { partial, output: output.to_path_buf(), stream: marker.stream, restore: true }))
}

/// Copies the old file's video into the new one while the input is read
/// again, and finds the frame to continue from.
///
/// The caller reports the timestamp of each output frame the input leads to,
/// in order ([`Replay::expect`]). As long as the old file holds those frames,
/// its packets are copied ([`Replay::advance`]). The first frame it does not
/// hold ends the replay; the frame to continue from is the last place before
/// it where the old stream can be cut.
pub struct Replay<'a> {
    partial: &'a Partial,
    input: Input,
    filter: Option<BitstreamFilter>,
    /// Usable cut points, ascending.
    cuts: Vec<usize>,
    /// Frames of the old output the new processor wants to see again.
    seed: usize,
    /// Output frames confirmed to be in the old file.
    verified: usize,
    /// No more frames can be confirmed.
    done: bool,
    /// Packets copied so far; always a cut point (or 0).
    copied: usize,
    /// Old timestamp minus expected timestamp (constant for a container).
    offset: Option<i64>,
    /// Packets since the last key frame, for decoding the frames at the join.
    join: Vec<Packet>,
    join_bytes: usize,
    packet: Packet,
}

impl<'a> Replay<'a> {
    /// `multiplier` is the frame rate multiplier: with interpolation the old
    /// file can only be cut right after a source frame. `seed` is the number
    /// of old output frames to decode for the processor (see
    /// [`crate::processors::ImageFilter::seed`]).
    pub fn new(partial: &'a Partial, multiplier: usize, seed: usize) -> Result<Self> {
        let input = Input::open(&partial.path)?;
        let mul = multiplier.max(1);
        let mut cuts = Vec::new();
        let mut last = 0;
        for &cut in partial.cuts.iter().filter(|&&c| mul == 1 || c % mul == 1) {
            if cut - last > MAX_CUT_DISTANCE {
                log::warn!("The unfinished output can only be reused up to frame {last}");
                break;
            }
            cuts.push(cut);
            last = cut;
        }
        // SAFETY: the parameters belong to `input`, which outlives the call.
        let filter = unsafe {
            let params = input.params();
            let name: Option<&CStr> = match (*params).codec_id {
                sys::AVCodecID::AV_CODEC_ID_H264 => Some(c"h264_mp4toannexb"),
                sys::AVCodecID::AV_CODEC_ID_HEVC => Some(c"hevc_mp4toannexb"),
                _ => None,
            };
            match name {
                // Containers store these streams length-prefixed, encoders
                // emit start codes; the muxer expects what the encoder emits.
                Some(name) => Some(BitstreamFilter::new(name, params, input.time_base)?),
                None => None,
            }
        };
        let done = cuts.is_empty();
        Ok(Replay {
            partial,
            input,
            filter,
            cuts,
            seed,
            verified: 0,
            done,
            copied: 0,
            offset: None,
            join: Vec::new(),
            join_bytes: 0,
            packet: Packet::new()?,
        })
    }

    /// Whether the replay has found where the old file ends.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The next output frame the input leads to has timestamp `pts` in
    /// `time_base` units.
    pub fn expect(&mut self, pts: i64, time_base: Rational) {
        let limit = self.cuts.last().copied().unwrap_or(0);
        if self.done || self.verified >= limit {
            self.done = true;
            return;
        }
        let expected = ff::rescale_q(pts, time_base, self.partial.time_base());
        let found = self.partial.sorted[self.verified];
        let offset = *self.offset.get_or_insert(found - expected);
        if found - offset == expected {
            self.verified += 1;
            self.done = self.verified >= limit;
        } else {
            self.done = true;
        }
    }

    /// The end of the input: nothing more will be expected.
    pub fn end_of_input(&mut self) {
        self.done = true;
    }

    /// Where the new output can take over, as far as is known now.
    fn target(&self) -> usize {
        let confirmed = last_cut_within(&self.cuts, self.verified);
        if self.seed == 0 {
            confirmed
        } else {
            last_cut_within(&self.cuts, confirmed.saturating_sub(self.seed))
        }
    }

    /// Read the old file's next video packet. The packets since the last
    /// key frame are remembered; `restart_at_key` lets a key frame start
    /// that list over.
    fn read_next(&mut self, restart_at_key: bool) -> Result<()> {
        if !self.input.next(&mut self.packet) {
            return Err(Error::Processor("The unfinished output changed while it was being read".into()));
        }
        if restart_at_key && self.packet.is_key() {
            self.join.clear();
            self.join_bytes = 0;
        }
        if self.seed > 0 && self.join_bytes <= MAX_JOIN_BYTES {
            self.join_bytes += self.packet.size();
            self.join.push(self.packet.try_clone()?);
        }
        Ok(())
    }

    /// Copy the old packets that are now certain to be kept. Returns the
    /// number of output frames the new file holds.
    pub fn advance(&mut self, encoder: &mut Encoder) -> Result<usize> {
        let target = self.target();
        let offset = self.offset.unwrap_or(0);
        while self.copied < target {
            self.read_next(true)?;
            if let Some(filter) = &mut self.filter {
                filter.apply(&mut self.packet)?;
            }
            let pts = self.partial.pts[self.copied] - offset;
            let dts = self.partial.sorted[self.copied] - self.partial.dts_shift - offset;
            encoder.write_copied_video(&mut self.packet, self.partial.time_base(), pts, dts)?;
            self.copied += 1;
        }
        Ok(self.copied)
    }

    /// Finish copying. Returns the number of output frames taken over and,
    /// when a seed was asked for, the old output's next `seed` frames.
    pub fn finish(mut self, encoder: &mut Encoder) -> Result<(usize, Vec<Frame>)> {
        self.done = true;
        let kept = self.advance(encoder)?;
        if self.seed == 0 || kept == 0 {
            return Ok((kept, Vec::new()));
        }
        let wanted = &self.partial.sorted[kept..(kept + self.seed).min(self.partial.sorted.len())];
        let confirmed = last_cut_within(&self.cuts, self.verified);
        for _ in kept..confirmed {
            self.read_next(false)?;
        }
        if self.join_bytes > MAX_JOIN_BYTES {
            log::warn!("The frames at the join are too large to decode; the join may show as a small jump");
            return Ok((kept, Vec::new()));
        }
        let mut frames = decode_packets(self.input.params(), &self.join, wanted)?;
        frames.sort_by_key(Frame::pts);
        if frames.len() != wanted.len() {
            log::warn!("The frames at the join could not be decoded; the join may show as a small jump");
            frames.clear();
        }
        Ok((kept, frames))
    }
}

/// Decode `packets` (which start at a key frame) and return the frames whose
/// timestamps are in `wanted`.
fn decode_packets(params: *const sys::AVCodecParameters, packets: &[Packet], wanted: &[i64]) -> Result<Vec<Frame>> {
    struct Context(*mut sys::AVCodecContext);
    impl Drop for Context {
        fn drop(&mut self) {
            // SAFETY: the context is NULL or owned by this value.
            unsafe { sys::avcodec_free_context(&mut self.0) }
        }
    }

    let mut frames = Vec::new();
    // SAFETY: `params` belongs to an open input; the context is freed by the
    // guard; packets and frames are valid for each call.
    unsafe {
        let codec = sys::avcodec_find_decoder((*params).codec_id);
        if codec.is_null() {
            return Ok(frames);
        }
        let ctx = Context(sys::avcodec_alloc_context3(codec));
        if ctx.0.is_null() {
            return Err(Error::Processor("Failed to allocate a decoder".into()));
        }
        ff::check(sys::avcodec_parameters_to_context(ctx.0, params), "Failed to set up a decoder")?;
        ff::check(sys::avcodec_open2(ctx.0, codec, ptr::null_mut()), "Failed to open a decoder")?;

        let mut frame = Frame::new()?;
        let mut receive = |frames: &mut Vec<Frame>| -> Result<()> {
            loop {
                frame.unref();
                let ret: c_int = sys::avcodec_receive_frame(ctx.0, frame.as_mut_ptr());
                if ret == ff::AVERROR_EAGAIN || ret == ff::AVERROR_EOF {
                    return Ok(());
                }
                ff::check(ret, "Error decoding the unfinished output")?;
                if wanted.contains(&frame.pts()) {
                    frames.push(std::mem::replace(&mut frame, Frame::new()?));
                }
            }
        };
        for packet in packets {
            let ret = sys::avcodec_send_packet(ctx.0, packet.as_ptr());
            if ret < 0 && ret != sys::AVERROR_INVALIDDATA {
                ff::check(ret, "Error decoding the unfinished output")?;
            }
            receive(&mut frames)?;
        }
        sys::avcodec_send_packet(ctx.0, ptr::null());
        receive(&mut frames)?;
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_follow_the_frame_order() {
        // No B-frames: every count is a cut.
        assert_eq!(cut_points(&[0, 1, 2, 3]), vec![1, 2, 3, 4]);
        // I0 P4 B2 B1 B3 P8 B6 B5 B7: only after a whole group.
        assert_eq!(cut_points(&[0, 4, 2, 1, 3, 8, 6, 5, 7]), vec![1, 5, 9]);
        // The same stream cut off inside the second group: the last count
        // looks like a cut from the file alone (nothing follows it).
        assert_eq!(cut_points(&[0, 4, 2, 1, 3, 8, 6]), vec![1, 5, 7]);
        // Leading frames of an open group come after their key frame.
        assert_eq!(cut_points(&[0, 1, 4, 2, 3, 5]), vec![1, 2, 5, 6]);
        assert!(cut_points(&[]).is_empty());
        // A repeated timestamp never sits on both sides of a cut.
        assert_eq!(cut_points(&[0, 1, 1, 2]), vec![1, 3, 4]);
    }

    #[test]
    fn a_setting_added_later_leaves_earlier_runs_continuable() {
        use crate::config::{ColorFix, OnnxRuntimeConfig, Processor};
        let mut proc_cfg = ProcessorConfig {
            processor: Processor::SeedVr2 {
                model: "seedvr2-3b-fp16".into(),
                scale: 2,
                seed: 666,
                clip_frames: 21,
                clip_overlap: 4,
                color_fix: ColorFix::Wavelet,
            },
            width: None,
            height: Some(2160),
            device_index: 0,
            tile_size: None,
            restore_height: None,
            auto_clip: false,
            onnx: OnnxRuntimeConfig::default(),
        };
        let enc_cfg = EncoderConfig::default();
        // What runs were recognised by before the restore height existed.
        let before = format!("{:?}|{:?}|{:?}|{:?}", proc_cfg.processor, proc_cfg.width, proc_cfg.height, enc_cfg);
        assert_eq!(settings_text(&proc_cfg, &enc_cfg), before);
        assert!(before.starts_with("SeedVr2 { model: \"seedvr2-3b-fp16\", scale: 2, seed: 666, clip_frames: 21"));
        // The restore height changes the picture, so it makes another run.
        proc_cfg.restore_height = Some(1080);
        let with_1080 = settings_text(&proc_cfg, &enc_cfg);
        assert_ne!(with_1080, before);
        proc_cfg.restore_height = Some(720);
        assert_ne!(settings_text(&proc_cfg, &enc_cfg), with_1080);
    }

    #[test]
    fn settings_that_are_not_used_do_not_make_another_run() {
        use crate::config::{ColorFix, OnnxRuntimeConfig, Processor};
        let seedvr2 = |scale: u32, height: Option<u32>| ProcessorConfig {
            processor: Processor::SeedVr2 {
                model: "seedvr2-3b-fp16".into(),
                scale,
                seed: 666,
                clip_frames: 21,
                clip_overlap: 4,
                color_fix: ColorFix::Wavelet,
            },
            width: None,
            height,
            device_index: 0,
            tile_size: None,
            restore_height: None,
            auto_clip: true,
            onnx: OnnxRuntimeConfig::default(),
        };
        let enc_cfg = EncoderConfig::default();
        let dir = std::env::temp_dir().join(format!("v2x-resume-factor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (input, output) = (dir.join("in.mkv"), dir.join("out.mkv"));
        std::fs::write(&input, b"input").unwrap();
        std::fs::write(&output, b"unfinished").unwrap();
        let status = |cfg: &ProcessorConfig| status(&input, &output, cfg, &enc_cfg);

        // The window (factor choice left at 2) started it with a height.
        write_marker(&input, &output, &seedvr2(2, Some(2160)), &enc_cfg, 1).unwrap();
        assert_eq!(status(&seedvr2(2, Some(2160))), Status::Ready);
        // `video2x -h 2160` has factor 1, the window may have any other choice.
        assert_eq!(status(&seedvr2(1, Some(2160))), Status::Ready);
        assert_eq!(status(&seedvr2(4, Some(2160))), Status::Ready);
        // Another size is another picture.
        assert_eq!(status(&seedvr2(2, Some(1080))), Status::Changed);
        assert_eq!(status(&seedvr2(2, None)), Status::Changed);
        let mut restored = seedvr2(1, Some(2160));
        restored.restore_height = Some(1080);
        assert_eq!(status(&restored), Status::Changed);
        let mut seeded = seedvr2(1, Some(2160));
        if let Processor::SeedVr2 { seed, .. } = &mut seeded.processor {
            *seed = 7;
        }
        assert_eq!(status(&seeded), Status::Changed);

        // Without a size the factor is the size.
        write_marker(&input, &output, &seedvr2(2, None), &enc_cfg, 1).unwrap();
        assert_eq!(status(&seedvr2(2, None)), Status::Ready);
        assert_eq!(status(&seedvr2(4, None)), Status::Changed);
        assert_eq!(status(&seedvr2(2, Some(2160))), Status::Changed);

        // The window leaves the encoder's delay at -1, the command line at 0:
        // neither sets one. A real delay is another encoding.
        let (window, command_line) = (EncoderConfig::default(), EncoderConfig { delay: 0, ..EncoderConfig::default() });
        assert_eq!(window.delay, -1);
        write_marker(&input, &output, &seedvr2(2, Some(2160)), &window, 1).unwrap();
        assert_eq!(super::status(&input, &output, &seedvr2(1, Some(2160)), &command_line), Status::Ready);
        write_marker(&input, &output, &seedvr2(1, Some(2160)), &command_line, 1).unwrap();
        assert_eq!(super::status(&input, &output, &seedvr2(2, Some(2160)), &window), Status::Ready);
        let delayed = EncoderConfig { delay: 40, ..EncoderConfig::default() };
        assert_eq!(super::status(&input, &output, &seedvr2(1, Some(2160)), &delayed), Status::Changed);
        write_marker(&input, &output, &seedvr2(1, Some(2160)), &delayed, 1).unwrap();
        assert_eq!(super::status(&input, &output, &seedvr2(1, Some(2160)), &delayed), Status::Ready);
        assert_eq!(super::status(&input, &output, &seedvr2(1, Some(2160)), &window), Status::Changed);
        let other_quality = EncoderConfig { extra_opts: vec![("crf".into(), "20".into())], ..EncoderConfig::default() };
        assert_eq!(super::status(&input, &output, &seedvr2(1, Some(2160)), &other_quality), Status::Changed);

        // Another input is never continued.
        write_marker(&input, &output, &seedvr2(2, Some(2160)), &enc_cfg, 1).unwrap();
        std::fs::write(&input, b"another input").unwrap();
        assert_eq!(status(&seedvr2(2, Some(2160))), Status::Changed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn last_cut() {
        assert_eq!(last_cut_within(&[1, 5, 9], 0), 0);
        assert_eq!(last_cut_within(&[1, 5, 9], 4), 1);
        assert_eq!(last_cut_within(&[1, 5, 9], 5), 5);
        assert_eq!(last_cut_within(&[1, 5, 9], 100), 9);
        assert_eq!(last_cut_within(&[], 3), 0);
    }

    #[test]
    fn decoding_timestamps_never_pass_display_timestamps() {
        let p = Partial::from_pts(PathBuf::new(), (1, 1000), vec![0, 160, 80, 40, 120, 320, 240, 200, 280]);
        assert_eq!(p.dts_shift, 80);
        let dts: Vec<i64> = p.sorted.iter().map(|s| s - p.dts_shift).collect();
        assert!(dts.windows(2).all(|w| w[0] < w[1]));
        assert!(dts.iter().zip(&p.pts).all(|(d, p)| d <= p));
        assert_eq!(p.frames(), 9);
    }

    #[test]
    fn marker_round_trip() {
        let marker = Marker {
            identity: Identity { input_size: 123_456_789_012, input_modified: 1_800_000_000, settings: u64::MAX - 5 },
            stream: 0x0123_4567_89ab_cdef,
        };
        let text = marker.to_text(Path::new("some = odd\\name.mkv"));
        assert_eq!(Marker::parse(&text), Some(marker));
        assert_eq!(Marker::parse("video2x-resume 2\n"), None);
        assert_eq!(Marker::parse("video2x-resume 1\ninput_size=1\n"), None);
        assert_eq!(Marker::parse(""), None);
    }

    #[test]
    fn side_files_sit_beside_the_output() {
        assert_eq!(marker_path(Path::new("a/b.mkv")), Path::new("a/b.mkv.v2x-resume"));
        assert_eq!(part_path(Path::new("a/b.mkv")), Path::new("a/b.mkv.v2x-part"));
    }
}
