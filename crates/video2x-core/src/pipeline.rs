//! The processing pipeline: decode -> process -> encode, on three threads.
//!
//! Decoding (with conversion to BGR) and encoding (with conversion from BGR)
//! each run on their own thread, connected by bounded queues, so the GPU is not
//! left idle while the CPU decodes or encodes.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU8, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::config::{EncoderConfig, Processor, ProcessorConfig};
use crate::convert::{image_diff_percent, ColorInfo, Depth, FrameConverter, FromBgr, Image, ToBgr};
use crate::decoder::{Decoder, Received, StreamInfo};
use crate::encoder::Encoder;
use crate::error::{Error, Result};
use crate::ff::{self, Frame, Packet, Rational};
use crate::processors::{self, ProcessorInstance};

/// Frames (or packets) buffered between two pipeline stages.
const QUEUE_DEPTH: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    Idle = 0,
    Running = 1,
    Paused = 2,
    Failed = 3,
    Aborted = 4,
    Completed = 5,
}

/// Shared progress and control handle of a [`VideoProcessor`].
#[derive(Debug, Default)]
pub struct Control {
    state: AtomicU8,
    processed: AtomicI64,
    total: AtomicI64,
}

impl Control {
    pub fn state(&self) -> State {
        match self.state.load(Ordering::SeqCst) {
            1 => State::Running,
            2 => State::Paused,
            3 => State::Failed,
            4 => State::Aborted,
            5 => State::Completed,
            _ => State::Idle,
        }
    }

    fn set(&self, s: State) {
        self.state.store(s as u8, Ordering::SeqCst);
    }

    fn transition(&self, from: State, to: State) -> bool {
        self.state.compare_exchange(from as u8, to as u8, Ordering::SeqCst, Ordering::SeqCst).is_ok()
    }

    /// Pause processing. Returns `false` when it is not running.
    pub fn pause(&self) -> bool {
        self.transition(State::Running, State::Paused)
    }

    /// Resume after a pause. Returns `false` when it is not paused.
    pub fn resume(&self) -> bool {
        self.transition(State::Paused, State::Running)
    }

    /// Stop as soon as possible; what was processed so far is still written out.
    pub fn abort(&self) {
        if !self.transition(State::Running, State::Aborted) {
            self.transition(State::Paused, State::Aborted);
        }
    }

    /// Output frames produced so far.
    pub fn processed_frames(&self) -> i64 {
        self.processed.load(Ordering::Relaxed)
    }

    /// Expected number of output frames; 0 when unknown.
    pub fn total_frames(&self) -> i64 {
        self.total.load(Ordering::Relaxed)
    }
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs().max(1)
}

fn reduced(num: i64, den: i64) -> Option<Rational> {
    let g = gcd(num, den);
    let (n, d) = (num / g, den / g);
    (n > 0 && d > 0 && n <= i64::from(i32::MAX) && d <= i64::from(i32::MAX)).then(|| ff::q(n as i32, d as i32))
}

/// How output timestamps are derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimePlan {
    time_base: (i32, i32),
    mul: i64,
    cfr: bool,
}

impl TimePlan {
    /// `multiplier` is the frame rate multiplier (1 unless interpolating).
    ///
    /// By default source timestamps are kept: the output time base is the input
    /// one divided by the multiplier, so interpolated frames land exactly
    /// between their neighbours, whatever the frame timing. With `force_cfr`
    /// (or when the input time base is unusable) timestamps are the output
    /// frame index at a constant frame rate.
    pub fn new(in_time_base: Rational, frame_rate: Rational, multiplier: u32, force_cfr: bool) -> Result<Self> {
        let mul = i64::from(multiplier.max(1));
        if !force_cfr && ff::q_valid(in_time_base) {
            // Fails only when the finer time base does not fit FFmpeg's 32-bit rationals.
            if let Some(tb) = reduced(i64::from(in_time_base.num), i64::from(in_time_base.den) * mul) {
                return Ok(TimePlan { time_base: (tb.num, tb.den), mul, cfr: false });
            }
        }
        if !ff::q_valid(frame_rate) {
            return Err(Error::Config(
                "Unable to determine the video's frame rate, which constant frame rate output needs.".into(),
            ));
        }
        let tb = reduced(i64::from(frame_rate.den), i64::from(frame_rate.num) * mul)
            .ok_or_else(|| Error::Config("The output frame rate is out of range.".into()))?;
        Ok(TimePlan { time_base: (tb.num, tb.den), mul, cfr: true })
    }

    pub fn time_base(&self) -> Rational {
        ff::q(self.time_base.0, self.time_base.1)
    }

    pub fn is_cfr(&self) -> bool {
        self.cfr
    }

    /// Output timestamp of a source frame.
    pub fn frame_pts(&self, in_pts: i64, out_index: i64) -> i64 {
        if self.cfr {
            out_index
        } else {
            in_pts * self.mul
        }
    }

    /// Output timestamp of the `step`-th frame inserted between two source frames.
    pub fn interp_pts(&self, prev_pts: i64, next_pts: i64, step: i64, out_index: i64) -> i64 {
        if self.cfr {
            out_index
        } else {
            prev_pts * self.mul + (next_pts - prev_pts) * step
        }
    }
}

/// Frame rate after interpolation.
fn multiplied_rate(rate: Rational, multiplier: u32) -> Rational {
    if !ff::q_valid(rate) {
        return rate;
    }
    reduced(i64::from(rate.num) * i64::from(multiplier.max(1)), i64::from(rate.den)).unwrap_or(rate)
}

enum Decoded {
    Image { image: Image, pts: i64 },
    Frame(Frame),
    Packet(Packet),
}

enum ToEncode {
    Image { image: Arc<Image>, pts: i64 },
    Frame { frame: Frame, pts: i64 },
    Packet(Packet),
}

/// Hands results to the encoder thread and keeps the counters.
struct Sink<'a> {
    tx: Option<SyncSender<ToEncode>>,
    control: &'a Control,
    out_index: i64,
}

impl Sink<'_> {
    fn send(&mut self, item: ToEncode) -> Result<()> {
        match &self.tx {
            Some(tx) => tx.send(item).map_err(|_| Error::Processor("The encoder stopped unexpectedly".into())),
            // Benchmark mode: results are discarded.
            None => Ok(()),
        }
    }

    fn counted(&mut self) {
        self.out_index += 1;
        self.control.processed.fetch_add(1, Ordering::Relaxed);
    }

    fn image(&mut self, image: Arc<Image>, pts: i64) -> Result<()> {
        self.send(ToEncode::Image { image, pts })?;
        self.counted();
        Ok(())
    }

    fn frame(&mut self, frame: Frame, pts: i64) -> Result<()> {
        self.send(ToEncode::Frame { frame, pts })?;
        self.counted();
        Ok(())
    }
}

pub struct VideoProcessor {
    proc_cfg: ProcessorConfig,
    enc_cfg: EncoderConfig,
    hwaccel: Option<String>,
    benchmark: bool,
    control: Arc<Control>,
}

impl VideoProcessor {
    /// `hwaccel` is an FFmpeg hardware device type name for decoding (`cuda`,
    /// `d3d11va`, `vaapi`, ...). In benchmark mode nothing is encoded or written.
    pub fn new(proc_cfg: ProcessorConfig, enc_cfg: EncoderConfig, hwaccel: Option<String>, benchmark: bool) -> Self {
        let hwaccel = hwaccel.filter(|h| !h.is_empty() && h != "none");
        VideoProcessor { proc_cfg, enc_cfg, hwaccel, benchmark, control: Arc::new(Control::default()) }
    }

    /// Handle for progress reporting and pause / resume / abort from other threads.
    pub fn control(&self) -> Arc<Control> {
        Arc::clone(&self.control)
    }

    /// Process `input` into `output`. Blocks until done, aborted or failed.
    pub fn process(&self, input: &Path, output: Option<&Path>) -> Result<()> {
        self.control.processed.store(0, Ordering::Relaxed);
        self.control.total.store(0, Ordering::Relaxed);
        self.control.set(State::Running);
        let result = self.run(input, output);
        match &result {
            Ok(()) => {
                // An abort keeps its state; everything else completed.
                let _ = self.control.transition(State::Running, State::Completed)
                    || self.control.transition(State::Paused, State::Completed);
            }
            Err(_) => self.control.set(State::Failed),
        }
        result
    }

    fn run(&self, input: &Path, output: Option<&Path>) -> Result<()> {
        self.proc_cfg.validate()?;
        let output = match (self.benchmark, output) {
            (true, _) => None,
            (false, Some(p)) => Some(p),
            (false, None) => return Err(Error::Config("Output file path is required.".into())),
        };

        let hw = match &self.hwaccel {
            Some(name) => {
                let kind = ff::hw_device_type_by_name(name)
                    .ok_or_else(|| Error::Config(format!("Invalid hardware device type '{name}'.")))?;
                Some((kind, ff::create_hw_device(kind, None)?))
            }
            None => None,
        };

        let decoder = Decoder::open(input, hw.as_ref().map(|(k, d)| (*k, d)))?;
        let info = *decoder.info();
        let mul = self.proc_cfg.processor.frame_multiplier();
        let plan = TimePlan::new(info.time_base, info.frame_rate, mul, self.enc_cfg.recalculate_pts)?;
        if plan.is_cfr() && !self.enc_cfg.recalculate_pts {
            log::warn!("The input time base is unusable; writing constant frame rate timestamps");
        }
        let (mut processor, (out_w, out_h)) = processors::create(&self.proc_cfg, &info)?;
        log::info!(
            "Input: {}x{} {} at {:.3} fps; output: {}x{}",
            info.width,
            info.height,
            ff::pix_fmt_name(info.pix_fmt),
            ff::q2d(info.frame_rate),
            out_w,
            out_h
        );

        let encoder = match output {
            Some(path) => Some(Encoder::open(
                path,
                &decoder,
                &info,
                &self.enc_cfg,
                out_w,
                out_h,
                plan.time_base(),
                multiplied_rate(info.frame_rate, mul),
                hw.as_ref().map(|(_, d)| d),
            )?),
            None => None,
        };

        if info.total_frames > 0 {
            self.control.total.store(info.total_frames * i64::from(mul), Ordering::Relaxed);
        } else {
            log::warn!("Unable to determine the total number of frames");
        }

        // Sources (or requested outputs) with more than 8 bits per sample go
        // through the model as 16-bit images when the processor can take them.
        let src_bits = ff::pix_fmt_depth(info.pix_fmt);
        let out_bits = encoder.as_ref().map_or(src_bits, |e| ff::pix_fmt_depth(e.pix_fmt()));
        let want_images = !matches!(processor, ProcessorInstance::Libplacebo(_));
        let depth = if processor.max_depth() == Depth::Sixteen && src_bits.max(out_bits) > 8 {
            Depth::Sixteen
        } else {
            Depth::Eight
        };
        if want_images && depth == Depth::Eight && src_bits > 8 {
            log::warn!(
                "The input has {src_bits} bits per sample, but the {} processor works on 8-bit images; \
                 the extra precision is lost",
                self.proc_cfg.processor.name()
            );
        }

        // Stage 1: demux + decode (+ BGR conversion for the image processors).
        let copy_packets = encoder.is_some() && (self.enc_cfg.copy_audio_streams || self.enc_cfg.copy_subtitle_streams);
        let (dec_tx, dec_rx) = sync_channel::<Decoded>(QUEUE_DEPTH);
        let dec_control = Arc::clone(&self.control);
        let dec_thread = thread::Builder::new()
            .name("v2x-decode".into())
            .spawn(move || decode_loop(decoder, dec_tx, &dec_control, want_images.then_some(depth), copy_packets))?;

        // Stage 3: conversion to the encoder's format + encode + mux.
        let (enc_tx, enc_thread) = match encoder {
            Some(enc) => {
                let (tx, rx) = sync_channel::<ToEncode>(QUEUE_DEPTH);
                let color = info.color;
                let handle = thread::Builder::new()
                    .name("v2x-encode".into())
                    .spawn(move || encode_loop(enc, rx, out_w, out_h, color))?;
                (Some(tx), Some(handle))
            }
            None => (None, None),
        };

        // Stage 2 runs here.
        let mut sink = Sink { tx: enc_tx, control: &self.control, out_index: 0 };
        let proc_result = self.process_loop(&mut processor, dec_rx, &mut sink, &plan, &info);

        // Closing the queue lets the encoder flush and finalize the file.
        drop(sink);
        let enc_result = enc_thread
            .map(|h| h.join().unwrap_or_else(|_| Err(Error::Processor("The encoder thread panicked".into()))));
        let dec_result =
            dec_thread.join().unwrap_or_else(|_| Err(Error::Processor("The decoder thread panicked".into())));

        // An encoder failure is the root cause of a failed hand-off, so it wins.
        if let Some(Err(e)) = enc_result {
            return Err(e);
        }
        dec_result?;
        proc_result
    }

    fn process_loop(
        &self,
        processor: &mut ProcessorInstance,
        rx: Receiver<Decoded>,
        sink: &mut Sink<'_>,
        plan: &TimePlan,
        info: &StreamInfo,
    ) -> Result<()> {
        let mul = i64::from(self.proc_cfg.processor.frame_multiplier());
        let scene_threshold = match &self.proc_cfg.processor {
            Processor::Rife { scene_threshold, .. } => *scene_threshold,
            _ => 100.0,
        };
        // Timestamps of frames fed to a filter that has not returned them yet.
        let mut pending_pts: VecDeque<i64> = VecDeque::new();
        let mut prev: Option<(Arc<Image>, i64)> = None;

        loop {
            while self.control.state() == State::Paused {
                thread::sleep(Duration::from_millis(50));
            }
            if self.control.state() == State::Aborted {
                break;
            }
            // The decoder closes the queue at the end of the input (or on failure).
            let Ok(item) = rx.recv() else { break };

            match item {
                Decoded::Packet(packet) => sink.send(ToEncode::Packet(packet))?,
                Decoded::Image { image, pts } => match processor {
                    ProcessorInstance::Filter(filter) => {
                        pending_pts.push_back(pts);
                        for out in filter.push(Arc::new(image))? {
                            let in_pts = pending_pts.pop_front().unwrap_or(pts);
                            sink.image(Arc::new(out), plan.frame_pts(in_pts, sink.out_index))?;
                        }
                    }
                    ProcessorInstance::Interpolator(interpolator) => {
                        let image = Arc::new(image);
                        if let Some((prev_image, prev_pts)) = &prev {
                            let scene_change = scene_threshold < 100.0
                                && image_diff_percent(prev_image, &image).is_some_and(|d| d > scene_threshold);
                            if scene_change {
                                log::debug!("Scene change detected before output frame {}", sink.out_index);
                            }
                            for step in 1..mul {
                                let out = if scene_change {
                                    // Do not blend across a cut: hold the previous frame.
                                    Arc::clone(prev_image)
                                } else {
                                    let t = step as f32 / mul as f32;
                                    Arc::new(interpolator.interpolate(prev_image, &image, t)?)
                                };
                                let out_pts = plan.interp_pts(*prev_pts, pts, step, sink.out_index);
                                sink.image(out, out_pts)?;
                                if self.control.state() == State::Aborted {
                                    break;
                                }
                            }
                        }
                        // Source frames take the same BGR path as the generated
                        // ones, so both kinds look identical in the output.
                        sink.image(Arc::clone(&image), plan.frame_pts(pts, sink.out_index))?;
                        prev = Some((image, pts));
                    }
                    ProcessorInstance::Libplacebo(_) => {
                        return Err(Error::Processor("Internal error: image sent to a frame filter".into()))
                    }
                },
                Decoded::Frame(frame) => match processor {
                    ProcessorInstance::Libplacebo(filter) => {
                        let filter_tb = filter.time_base();
                        for out in filter.push(frame)? {
                            let in_pts = ff::rescale_q(out.pts(), filter_tb, info.time_base);
                            sink.frame(out, plan.frame_pts(in_pts, sink.out_index))?;
                        }
                    }
                    _ => return Err(Error::Processor("Internal error: frame sent to an image processor".into())),
                },
            }
        }
        // Stop the decoder promptly if we left the loop early.
        drop(rx);

        // Flush what the processor still holds. After an abort the frame
        // filters are left alone: a clip-based model would spend a long time
        // on frames nobody is waiting for.
        let aborted = self.control.state() == State::Aborted;
        match processor {
            ProcessorInstance::Filter(_) if aborted => {}
            ProcessorInstance::Filter(filter) => {
                for out in filter.flush()? {
                    let in_pts = pending_pts.pop_front().unwrap_or(0);
                    sink.image(Arc::new(out), plan.frame_pts(in_pts, sink.out_index))?;
                }
            }
            ProcessorInstance::Libplacebo(filter) => {
                let filter_tb = filter.time_base();
                for out in filter.flush()? {
                    let in_pts = ff::rescale_q(out.pts(), filter_tb, info.time_base);
                    sink.frame(out, plan.frame_pts(in_pts, sink.out_index))?;
                }
            }
            ProcessorInstance::Interpolator(_) => {}
        }
        Ok(())
    }
}

/// Decode until the decoder needs input (or is drained). Returns `false` when
/// the receiving side is gone and decoding should stop.
fn forward_frames(
    dec: &mut Decoder,
    frame: &mut Frame,
    to_bgr: &mut ToBgr,
    tx: &SyncSender<Decoded>,
    image_depth: Option<Depth>,
    color: &ColorInfo,
) -> Result<bool> {
    loop {
        match dec.receive_frame(frame)? {
            Received::Again | Received::Eof => return Ok(true),
            Received::Frame => {
                let pts = frame.pts();
                let item = match image_depth {
                    Some(depth) => Decoded::Image { image: to_bgr.convert(frame, color, depth)?, pts },
                    None => Decoded::Frame(std::mem::replace(frame, Frame::new()?)),
                };
                if tx.send(item).is_err() {
                    return Ok(false);
                }
            }
        }
    }
}

fn decode_loop(
    mut dec: Decoder,
    tx: SyncSender<Decoded>,
    control: &Control,
    image_depth: Option<Depth>,
    copy_packets: bool,
) -> Result<()> {
    let info = *dec.info();
    let mut packet = Packet::new()?;
    let mut frame = Frame::new()?;
    let mut to_bgr = ToBgr::new();

    loop {
        if control.state() == State::Aborted {
            return Ok(());
        }
        if !dec.read_packet(&mut packet)? {
            break;
        }
        if packet.stream_index() == info.stream_index {
            dec.send_packet(Some(&packet))?;
            if !forward_frames(&mut dec, &mut frame, &mut to_bgr, &tx, image_depth, &info.color)? {
                return Ok(());
            }
        } else if copy_packets {
            let owned = std::mem::replace(&mut packet, Packet::new()?);
            if tx.send(Decoded::Packet(owned)).is_err() {
                return Ok(());
            }
        }
    }

    // End of input: drain the frames the decoder still buffers.
    dec.send_packet(None)?;
    forward_frames(&mut dec, &mut frame, &mut to_bgr, &tx, image_depth, &info.color)?;
    Ok(())
}

fn encode_loop(mut enc: Encoder, rx: Receiver<ToEncode>, out_w: i32, out_h: i32, color: ColorInfo) -> Result<()> {
    let fmt = enc.pix_fmt();
    let mut from_bgr = FromBgr::new(out_w, out_h, fmt, color);
    let mut converter = FrameConverter::new(out_w, out_h, fmt, color);
    for item in rx {
        match item {
            ToEncode::Image { image, pts } => {
                let mut frame = from_bgr.convert(&image)?;
                frame.set_pts(pts);
                enc.write_frame(&mut frame)?;
            }
            ToEncode::Frame { frame, pts } => {
                let mut frame = converter.convert(frame)?;
                frame.set_pts(pts);
                enc.write_frame(&mut frame)?;
            }
            ToEncode::Packet(mut packet) => enc.write_packet(&mut packet)?,
        }
    }
    enc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_source_timestamps() {
        // 1/1000 (Matroska) input, no interpolation.
        let p = TimePlan::new(ff::q(1, 1000), ff::q(24000, 1001), 1, false).unwrap();
        assert!(!p.is_cfr());
        assert_eq!((p.time_base().num, p.time_base().den), (1, 1000));
        assert_eq!(p.frame_pts(42, 7), 42);
    }

    #[test]
    fn interpolated_frames_land_between_neighbours() {
        let p = TimePlan::new(ff::q(1, 1000), ff::q(25, 1), 4, false).unwrap();
        assert_eq!((p.time_base().num, p.time_base().den), (1, 4000));
        // Frames at 40 ms and 80 ms -> 160, 200, 240, 280, 320 in 1/4000 units.
        assert_eq!(p.frame_pts(40, 0), 160);
        assert_eq!(p.interp_pts(40, 80, 1, 0), 200);
        assert_eq!(p.interp_pts(40, 80, 2, 0), 240);
        assert_eq!(p.interp_pts(40, 80, 3, 0), 280);
        assert_eq!(p.frame_pts(80, 0), 320);
        // Uneven (variable frame rate) spacing is kept.
        assert_eq!(p.interp_pts(80, 180, 2, 0), 520);
    }

    #[test]
    fn non_unit_time_base_is_kept_exact() {
        // 1001/30000 (some raw streams): the unit must still divide exactly.
        let p = TimePlan::new(ff::q(1001, 30000), ff::q(30000, 1001), 2, false).unwrap();
        assert!(!p.is_cfr());
        assert_eq!((p.time_base().num, p.time_base().den), (1001, 60000));
    }

    #[test]
    fn constant_frame_rate_mode() {
        let p = TimePlan::new(ff::q(1, 90000), ff::q(30000, 1001), 2, true).unwrap();
        assert!(p.is_cfr());
        assert_eq!((p.time_base().num, p.time_base().den), (1001, 60000));
        assert_eq!(p.frame_pts(123_456, 9), 9);
        assert_eq!(p.interp_pts(1, 2, 1, 10), 10);
        // Without a usable frame rate CFR is impossible.
        assert!(TimePlan::new(ff::q(1, 90000), ff::q(0, 0), 1, true).is_err());
        // An unusable time base falls back to CFR.
        assert!(TimePlan::new(ff::q(0, 1), ff::q(25, 1), 1, false).unwrap().is_cfr());
    }

    #[test]
    fn huge_time_base_falls_back_to_cfr() {
        let p = TimePlan::new(ff::q(1, i32::MAX), ff::q(25, 1), 4, false).unwrap();
        assert!(p.is_cfr());
    }

    #[test]
    fn rate_multiplication() {
        let r = multiplied_rate(ff::q(24000, 1001), 2);
        assert_eq!((r.num, r.den), (48000, 1001));
        let r = multiplied_rate(ff::q(25, 2), 2);
        assert_eq!((r.num, r.den), (25, 1));
        let r = multiplied_rate(ff::q(0, 0), 2);
        assert_eq!((r.num, r.den), (0, 0));
    }

    #[test]
    fn control_transitions() {
        let c = Control::default();
        assert_eq!(c.state(), State::Idle);
        assert!(!c.pause());
        c.set(State::Running);
        assert!(c.pause());
        assert_eq!(c.state(), State::Paused);
        assert!(c.resume());
        c.abort();
        assert_eq!(c.state(), State::Aborted);
        // A finished run is not turned into an aborted one.
        c.set(State::Completed);
        c.abort();
        assert_eq!(c.state(), State::Completed);
    }
}
