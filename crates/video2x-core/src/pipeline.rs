//! The processing pipeline: decode -> process -> encode, on three threads.
//!
//! Decoding (with conversion to BGR) and encoding (with conversion from BGR)
//! each run on their own thread, connected by bounded queues, so the GPU is not
//! left idle while the CPU decodes or encodes.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU8, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use crate::config::{EncoderConfig, Processor, ProcessorConfig};
use crate::convert::{image_diff_percent, ColorInfo, Depth, FrameConverter, FromBgr, Image, ToBgr};
use crate::decoder::{Decoder, Received, StreamInfo};
use crate::encoder::Encoder;
use crate::error::{Error, Result};
use crate::ff::{self, Frame, Packet, Rational};
use crate::processors::{self, ProcessorInstance};
use crate::resume::{self, Replay, Takeover};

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
    resumed: AtomicI64,
    runs_on: Mutex<Option<String>>,
}

impl Control {
    /// What the model of the current run runs on ("CUDA with TensorRT"),
    /// once it is loaded and when the processor says so.
    pub fn runs_on(&self) -> Option<String> {
        self.runs_on.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn set_runs_on(&self, runs_on: Option<String>) {
        *self.runs_on.lock().unwrap_or_else(PoisonError::into_inner) = runs_on;
    }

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

    /// Output frames taken over from an earlier, interrupted run. They are
    /// part of [`Control::processed_frames`] but cost this run no work.
    pub fn resumed_frames(&self) -> i64 {
        self.resumed.load(Ordering::Relaxed)
    }

    fn set_taken_over(&self, frames: usize) {
        self.resumed.store(frames as i64, Ordering::Relaxed);
        self.processed.store(frames as i64, Ordering::Relaxed);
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

/// Where processing starts: at the first frame, or where an earlier run stopped.
#[derive(Default)]
struct Start {
    /// Output frames already in the file.
    out_index: i64,
    /// Decoded input frames from the starting point on, which the replay
    /// has read already.
    frames: Vec<Frame>,
    /// The first of `frames` is the last source frame of the earlier run:
    /// an interpolator needs it as the left neighbour and does not emit it.
    prime_first: bool,
}

pub struct VideoProcessor {
    proc_cfg: ProcessorConfig,
    enc_cfg: EncoderConfig,
    hwaccel: Option<String>,
    benchmark: bool,
    resume: bool,
    control: Arc<Control>,
}

impl VideoProcessor {
    /// `hwaccel` is an FFmpeg hardware device type name for decoding (`cuda`,
    /// `d3d11va`, `vaapi`, ...). In benchmark mode nothing is encoded or written.
    pub fn new(proc_cfg: ProcessorConfig, enc_cfg: EncoderConfig, hwaccel: Option<String>, benchmark: bool) -> Self {
        let hwaccel = hwaccel.filter(|h| !h.is_empty() && h != "none");
        VideoProcessor { proc_cfg, enc_cfg, hwaccel, benchmark, resume: false, control: Arc::new(Control::default()) }
    }

    /// Continue an interrupted run of the same input with the same settings
    /// from the output file it left, instead of starting over. Without such
    /// a file the run starts from the beginning. See [`crate::resume`].
    pub fn with_resume(mut self, resume: bool) -> Self {
        self.resume = resume;
        self
    }

    /// Handle for progress reporting and pause / resume / abort from other threads.
    pub fn control(&self) -> Arc<Control> {
        Arc::clone(&self.control)
    }

    /// Process `input` into `output`. Blocks until done, aborted or failed.
    pub fn process(&self, input: &Path, output: Option<&Path>) -> Result<()> {
        self.control.processed.store(0, Ordering::Relaxed);
        self.control.resumed.store(0, Ordering::Relaxed);
        self.control.total.store(0, Ordering::Relaxed);
        self.control.set_runs_on(None);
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
        self.run_with(input, output, |info| processors::create(&self.proc_cfg, info))
    }

    /// `create` builds the processor for the input and says the output size.
    fn run_with<F>(&self, input: &Path, output: Option<&Path>, create: F) -> Result<()>
    where
        F: FnOnce(&StreamInfo) -> Result<(ProcessorInstance, (i32, i32))>,
    {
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

        let mut decoder = Decoder::open(input, hw.as_ref().map(|(k, d)| (*k, d)))?;
        let info = *decoder.info();
        let mul = self.proc_cfg.processor.frame_multiplier();
        let plan = TimePlan::new(info.time_base, info.frame_rate, mul, self.enc_cfg.recalculate_pts)?;
        if plan.is_cfr() && !self.enc_cfg.recalculate_pts {
            log::warn!("The input time base is unusable; writing constant frame rate timestamps");
        }
        let (mut processor, (out_w, out_h)) = create(&info)?;
        if let ProcessorInstance::Filter(filter) = &mut processor {
            let control = Arc::clone(&self.control);
            filter.set_cancel(Arc::new(move || control.state() == State::Aborted));
            self.control.set_runs_on(filter.runs_on());
        }
        log::info!(
            "Input: {}x{} {} at {:.3} fps; output: {}x{}",
            info.width,
            info.height,
            ff::pix_fmt_name(info.pix_fmt),
            ff::q2d(info.frame_rate),
            out_w,
            out_h
        );

        // Dropped after the encoder (declared before it), so a failure
        // before the old frames are copied puts the unfinished file back.
        let mut takeover: Option<Takeover> = match output {
            Some(path) if self.resume => resume::take_over(input, path, &self.proc_cfg, &self.enc_cfg)?,
            Some(path) => {
                resume::remove_part(path);
                None
            }
            None => None,
        };

        let mut encoder = match output {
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

        if let (Some(path), Some(enc)) = (output, &encoder) {
            if let Some(takeover) = &takeover {
                takeover.check_stream(enc.stream_hash())?;
            }
            resume::write_marker(input, path, &self.proc_cfg, &self.enc_cfg, enc.stream_hash())?;
        }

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

        let copy_packets = encoder.is_some() && (self.enc_cfg.copy_audio_streams || self.enc_cfg.copy_subtitle_streams);
        let image_depth = want_images.then_some(depth);

        // Continuing an earlier run: carry its frames over first.
        let mut start = Start::default();
        if let (Some(taken), Some(enc)) = (&mut takeover, &mut encoder) {
            let seed = match &processor {
                ProcessorInstance::Filter(filter) => filter.seed_frames(),
                _ => 0,
            };
            let replayed =
                self.replay(taken.partial(), &mut decoder, enc, &plan, &info, copy_packets, mul as usize, seed)?;
            let Some((replayed, old_frames)) = replayed else {
                // Stopped while copying: the unfinished file is put back.
                return Ok(());
            };
            taken.keep();
            if let ProcessorInstance::Filter(filter) = &mut processor {
                let mut to_bgr = ToBgr::new();
                let previous: Result<Vec<Image>> =
                    old_frames.iter().map(|frame| to_bgr.convert(frame, &info.color, depth)).collect();
                filter.seed(previous?);
            }
            if replayed.out_index > 0 {
                log::info!("Continuing after frame {} of the earlier run", replayed.out_index);
            } else {
                log::warn!("Nothing of the unfinished output could be reused; starting from the beginning");
            }
            start = replayed;
        }
        let Start { out_index, frames: start_frames, prime_first } = start;

        // Stage 1: demux + decode (+ BGR conversion for the image processors).
        let (dec_tx, dec_rx) = sync_channel::<Decoded>(QUEUE_DEPTH);
        let dec_control = Arc::clone(&self.control);
        let dec_thread = thread::Builder::new()
            .name("v2x-decode".into())
            .spawn(move || decode_loop(decoder, dec_tx, &dec_control, image_depth, copy_packets, start_frames))?;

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
        let mut sink = Sink { tx: enc_tx, control: &self.control, out_index };
        let proc_result = self.process_loop(&mut processor, dec_rx, &mut sink, &plan, &info, prime_first);

        // Closing the queue lets the encoder flush and finalize the file.
        drop(sink);
        let enc_result = enc_thread
            .map(|h| h.join().unwrap_or_else(|_| Err(Error::Processor("The encoder thread panicked".into()))));
        let dec_result =
            dec_thread.join().unwrap_or_else(|_| Err(Error::Processor("The decoder thread panicked".into())));

        if let (Some(path), Some(Ok(()))) = (output, &enc_result) {
            // The new file is closed and holds everything the old one did.
            resume::remove_part(path);
            if dec_result.is_ok() && proc_result.is_ok() && self.control.state() != State::Aborted {
                resume::remove_marker(path);
            }
        }

        // An encoder failure is the root cause of a failed hand-off, so it wins.
        if let Some(Err(e)) = enc_result {
            return Err(e);
        }
        dec_result?;
        proc_result
    }

    /// Read the input again from its start without processing it, and copy
    /// the earlier run's video packets into the new output for as long as
    /// they are the frames the input leads to. Other streams are copied as
    /// usual. `None` when the run was stopped meanwhile.
    #[allow(clippy::too_many_arguments)]
    fn replay(
        &self,
        partial: &resume::Partial,
        decoder: &mut Decoder,
        encoder: &mut Encoder,
        plan: &TimePlan,
        info: &StreamInfo,
        copy_packets: bool,
        mul: usize,
        seed: usize,
    ) -> Result<Option<(Start, Vec<Frame>)>> {
        log::info!("Continuing an unfinished run: carrying over the {} frames it may hold", partial.frames());
        let mul = mul.max(1);
        // The input frame that processing starts with once `kept` output
        // frames are carried over. An interpolator starts one frame early.
        let first_input = |kept: usize| if mul == 1 { kept } else { kept.saturating_sub(1) / mul };

        let mut replay = Replay::new(partial, mul, seed)?;
        let mut packet = Packet::new()?;
        let mut frame = Frame::new()?;
        // Input frames (with their index) that may still have to be processed.
        let mut held: VecDeque<(usize, Frame)> = VecDeque::new();
        let mut inputs = 0usize;
        let mut outputs = 0i64;
        let mut prev_pts = 0i64;
        let time_base = plan.time_base();

        while !replay.is_done() {
            while self.control.state() == State::Paused {
                thread::sleep(Duration::from_millis(50));
            }
            if self.control.state() == State::Aborted {
                return Ok(None);
            }
            if !decoder.read_packet(&mut packet)? {
                decoder.send_packet(None)?;
                replay.end_of_input();
            } else if packet.stream_index() == info.stream_index {
                decoder.send_packet(Some(&packet))?;
            } else {
                if copy_packets {
                    encoder.write_packet(&mut packet)?;
                }
                continue;
            }
            // Everything the decoder has ready is taken, also once the
            // replay is done: those frames are the first to be processed.
            while let Received::Frame = decoder.receive_frame(&mut frame)? {
                let pts = frame.pts();
                if inputs > 0 {
                    for step in 1..mul as i64 {
                        replay.expect(plan.interp_pts(prev_pts, pts, step, outputs), time_base);
                        outputs += 1;
                    }
                }
                replay.expect(plan.frame_pts(pts, outputs), time_base);
                outputs += 1;
                prev_pts = pts;
                held.push_back((inputs, std::mem::replace(&mut frame, Frame::new()?)));
                inputs += 1;
            }
            let kept = replay.advance(encoder)?;
            while held.front().is_some_and(|(index, _)| *index < first_input(kept)) {
                held.pop_front();
            }
            self.control.set_taken_over(kept);
        }

        let (kept, old_frames) = replay.finish(encoder)?;
        while held.front().is_some_and(|(index, _)| *index < first_input(kept)) {
            held.pop_front();
        }
        self.control.set_taken_over(kept);
        let start = Start {
            out_index: kept as i64,
            frames: held.into_iter().map(|(_, frame)| frame).collect(),
            prime_first: mul > 1 && kept > 0,
        };
        Ok(Some((start, old_frames)))
    }

    fn process_loop(
        &self,
        processor: &mut ProcessorInstance,
        rx: Receiver<Decoded>,
        sink: &mut Sink<'_>,
        plan: &TimePlan,
        info: &StreamInfo,
        mut prime_first: bool,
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
                        if prime_first {
                            // A continued run: this frame is already in the output.
                            prime_first = false;
                            prev = Some((image, pts));
                            continue;
                        }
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

/// Hand a decoded frame to the processing stage, as an image when the
/// processor wants one. Returns `false` when the receiving side is gone.
fn forward_frame(
    frame: &mut Frame,
    to_bgr: &mut ToBgr,
    tx: &SyncSender<Decoded>,
    image_depth: Option<Depth>,
    color: &ColorInfo,
) -> Result<bool> {
    let pts = frame.pts();
    let item = match image_depth {
        Some(depth) => Decoded::Image { image: to_bgr.convert(frame, color, depth)?, pts },
        None => Decoded::Frame(std::mem::replace(frame, Frame::new()?)),
    };
    Ok(tx.send(item).is_ok())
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
                if !forward_frame(frame, to_bgr, tx, image_depth, color)? {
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
    already_decoded: Vec<Frame>,
) -> Result<()> {
    let info = *dec.info();
    let mut packet = Packet::new()?;
    let mut frame = Frame::new()?;
    let mut to_bgr = ToBgr::new();

    // Frames a continued run decoded while it looked for its starting point.
    for mut decoded in already_decoded {
        if control.state() == State::Aborted
            || !forward_frame(&mut decoded, &mut to_bgr, &tx, image_depth, &info.color)?
        {
            return Ok(());
        }
    }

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
#[path = "resume_tests.rs"]
mod resume_tests;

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

    #[test]
    fn control_carries_what_the_model_runs_on() {
        let c = Control::default();
        assert_eq!(c.runs_on(), None);
        c.set_runs_on(Some("CUDA with TensorRT".into()));
        assert_eq!(c.runs_on().as_deref(), Some("CUDA with TensorRT"));
        c.set_runs_on(None);
        assert_eq!(c.runs_on(), None);
    }
}
