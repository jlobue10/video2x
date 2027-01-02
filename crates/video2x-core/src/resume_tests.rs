//! End-to-end tests of continuing an interrupted run: a small generated
//! video goes through the real decoder, encoder and muxer, with a stand-in
//! processor that copies frames (no GPU needed).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::*;
use crate::config::OnnxRuntimeConfig;
use crate::processors::{ImageFilter, Interpolator};

const W: usize = 64;
const H: usize = 48;
const FRAMES: usize = 60;

/// Every source frame is one flat grey, so a decoded frame says which it
/// is. Frames near each other differ by at least 15 levels.
fn luma_of(index: usize) -> u8 {
    40 + ((index * 37) % 60) as u8 * 3
}

fn write_y4m(path: &Path, frames: usize) {
    let mut data = format!("YUV4MPEG2 W{W} H{H} F25:1 Ip A1:1 C420jpeg\n").into_bytes();
    for i in 0..frames {
        data.extend_from_slice(b"FRAME\n");
        data.extend(std::iter::repeat_n(luma_of(i), W * H));
        data.extend(std::iter::repeat_n(128u8, W * H / 2));
    }
    std::fs::write(path, data).unwrap();
}

/// Timestamp and mean luma of every frame of a video file, in display order.
fn read_back(path: &Path) -> Vec<(i64, u8)> {
    let mut dec = Decoder::open(path, None).unwrap();
    let stream = dec.info().stream_index;
    let mut packet = Packet::new().unwrap();
    let mut frame = Frame::new().unwrap();
    let mut out = Vec::new();
    let mut take = |dec: &mut Decoder, frame: &mut Frame| {
        while let Received::Frame = dec.receive_frame(frame).unwrap() {
            let (w, h) = (frame.width() as usize, frame.height() as usize);
            let mut sum = 0u64;
            // SAFETY: the frame holds an 8-bit planar picture of w x h.
            unsafe {
                let f = frame.as_ptr();
                for y in 0..h {
                    let row = std::slice::from_raw_parts((*f).data[0].add(y * (*f).linesize[0] as usize), w);
                    sum += row.iter().map(|&v| u64::from(v)).sum::<u64>();
                }
            }
            out.push((frame.pts(), (sum / (w * h) as u64) as u8));
        }
    };
    while dec.read_packet(&mut packet).unwrap() {
        if packet.stream_index() == stream {
            dec.send_packet(Some(&packet)).unwrap();
            take(&mut dec, &mut frame);
        }
    }
    dec.send_packet(None).unwrap();
    take(&mut dec, &mut frame);
    out
}

fn copy_of(image: &Image) -> Image {
    let mut copy = Image::with_depth(image.width(), image.height(), image.depth());
    copy.pixels_mut().copy_from_slice(image.pixels());
    copy
}

fn grey_of(image: &Image) -> u8 {
    let pixels = image.pixels();
    (pixels.iter().map(|&v| u64::from(v)).sum::<u64>() / pixels.len() as u64) as u8
}

/// Copies frames, `batch` at a time like a clip-based model, and stops the
/// run when it has been given `stop_at` frames.
struct CopyFilter {
    control: Arc<Control>,
    stop_at: Option<usize>,
    seen: usize,
    batch: usize,
    held: Vec<Image>,
    seed: usize,
    seeds: Arc<Mutex<Vec<u8>>>,
}

impl ImageFilter for CopyFilter {
    fn push(&mut self, image: Arc<Image>) -> Result<Vec<Image>> {
        self.seen += 1;
        if Some(self.seen) == self.stop_at {
            self.control.abort();
        }
        self.held.push(copy_of(&image));
        Ok(if self.held.len() >= self.batch { std::mem::take(&mut self.held) } else { Vec::new() })
    }

    fn flush(&mut self) -> Result<Vec<Image>> {
        Ok(std::mem::take(&mut self.held))
    }

    fn scale(&self) -> u32 {
        1
    }

    fn seed_frames(&self) -> usize {
        self.seed
    }

    fn seed(&mut self, previous: Vec<Image>) {
        self.seeds.lock().unwrap().extend(previous.iter().map(grey_of));
    }
}

/// Averages its neighbours and stops the run at the `stop_at`-th call.
struct Blend {
    control: Arc<Control>,
    stop_at: Option<usize>,
    calls: usize,
}

impl Interpolator for Blend {
    fn interpolate(&mut self, prev: &Image, next: &Image, _timestep: f32) -> Result<Image> {
        self.calls += 1;
        if Some(self.calls) == self.stop_at {
            self.control.abort();
        }
        let mut out = copy_of(prev);
        for (o, n) in out.pixels_mut().iter_mut().zip(next.pixels()) {
            *o = ((u16::from(*o) + u16::from(*n)) / 2) as u8;
        }
        Ok(out)
    }
}

#[derive(Clone)]
struct Case {
    name: &'static str,
    codec: &'static str,
    extension: &'static str,
    b_frames: i32,
    gop: i32,
    batch: usize,
    seed: usize,
    multiplier: u32,
}

impl Case {
    fn new(name: &'static str, codec: &'static str, extension: &'static str) -> Self {
        Case { name, codec, extension, b_frames: -1, gop: -1, batch: 1, seed: 0, multiplier: 1 }
    }
}

struct Bench {
    case: Case,
    dir: PathBuf,
    input: PathBuf,
    seeds: Arc<Mutex<Vec<u8>>>,
}

struct Ran {
    result: Result<()>,
    state: State,
    resumed: i64,
}

impl Bench {
    fn new(case: &Case) -> Self {
        let dir = std::env::temp_dir().join(format!("v2x-resume-test-{}-{}", std::process::id(), case.name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.y4m");
        write_y4m(&input, FRAMES);
        Bench { case: case.clone(), dir, input, seeds: Arc::default() }
    }

    fn output(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.{}", self.case.extension))
    }

    fn configs(&self) -> (ProcessorConfig, EncoderConfig) {
        let processor = if self.case.multiplier > 1 {
            Processor::Rife {
                model: "rife-v4.6".into(),
                multiplier: self.case.multiplier,
                scene_threshold: 100.0,
                uhd: false,
                tta: false,
                tta_temporal: false,
                threads: 1,
            }
        } else {
            Processor::RealEsrgan { model: "realesr-animevideov3".into(), scale: 2, noise_level: -1, tta: false }
        };
        let proc_cfg = ProcessorConfig {
            processor,
            width: None,
            height: None,
            device_index: 0,
            tile_size: None,
            restore_height: None,
            auto_clip: false,
            onnx: OnnxRuntimeConfig::default(),
        };
        let enc_cfg = EncoderConfig {
            codec: self.case.codec.into(),
            // MPEG-4's default bit rate smears the greys into each other.
            bit_rate: if self.case.codec == "mpeg4" { 2_000_000 } else { 0 },
            max_b_frames: self.case.b_frames,
            gop_size: self.case.gop,
            ..EncoderConfig::default()
        };
        (proc_cfg, enc_cfg)
    }

    /// Run the pipeline into `output`; `stop_at` stops it at that frame.
    fn run(&self, output: &Path, resume: bool, stop_at: Option<usize>) -> Ran {
        let (proc_cfg, enc_cfg) = self.configs();
        let video = VideoProcessor::new(proc_cfg, enc_cfg, None, false).with_resume(resume);
        let control = video.control();
        control.set(State::Running);
        let case = &self.case;
        let seeds = Arc::clone(&self.seeds);
        let make_control = Arc::clone(&control);
        let result = video.run_with(&self.input, Some(output), move |info| {
            let instance = if case.multiplier > 1 {
                ProcessorInstance::Interpolator(Box::new(Blend { control: make_control, stop_at, calls: 0 }))
            } else {
                ProcessorInstance::Filter(Box::new(CopyFilter {
                    control: make_control,
                    stop_at,
                    seen: 0,
                    batch: case.batch,
                    held: Vec::new(),
                    seed: case.seed,
                    seeds,
                }))
            };
            Ok((instance, (info.width, info.height)))
        });
        Ran { result, state: control.state(), resumed: control.resumed_frames() }
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

fn close(a: u8, b: u8) -> bool {
    a.abs_diff(b) <= 6
}

/// The frames of `path` are those of `reference`: same count, same
/// timestamps, same pictures.
fn assert_same(path: &Path, reference: &[(i64, u8)], what: &str) {
    let got = read_back(path);
    assert_eq!(got.len(), reference.len(), "{what}: frame count");
    for (i, (g, r)) in got.iter().zip(reference).enumerate() {
        assert_eq!(g.0, r.0, "{what}: timestamp of frame {i}");
        assert!(close(g.1, r.1), "{what}: frame {i} shows {} instead of {}", g.1, r.1);
    }
}

/// Stop a run, optionally damage what it left, continue it, and compare the
/// result with an uninterrupted run.
fn stop_and_resume(case: &Case, stop_at: usize, cut_off_tail: bool) -> i64 {
    if !ff::encoder_exists(case.codec) {
        eprintln!("skipping {}: no {} encoder in this FFmpeg", case.name, case.codec);
        return -1;
    }
    let bench = Bench::new(case);

    let whole = bench.output("whole");
    let ran = bench.run(&whole, false, None);
    ran.result.unwrap();
    let reference = read_back(&whole);
    let mul = case.multiplier as usize;
    assert_eq!(reference.len(), (FRAMES - 1) * mul + 1, "{}: reference frame count", case.name);
    assert!(reference.windows(2).all(|w| w[0].0 < w[1].0));
    if mul == 1 {
        assert!(reference.iter().enumerate().all(|(i, f)| close(f.1, luma_of(i))), "{}: {reference:?}", case.name);
    }
    // A finished run leaves nothing behind.
    assert!(!resume::marker_path(&whole).exists());

    let output = bench.output("out");
    let ran = bench.run(&output, false, Some(stop_at));
    ran.result.unwrap();
    assert_eq!(ran.state, State::Aborted);
    assert!(resume::marker_path(&output).exists());
    let stopped = read_back(&output).len();
    assert!(stopped > 0 && stopped < reference.len(), "{}: stopped with {stopped} frames", case.name);

    if cut_off_tail {
        // As after a crash: the file just ends, somewhere inside a packet.
        let bytes = std::fs::read(&output).unwrap();
        std::fs::write(&output, &bytes[..bytes.len() * 7 / 10]).unwrap();
    }

    let (proc_cfg, enc_cfg) = bench.configs();
    assert_eq!(resume::status(&bench.input, &output, &proc_cfg, &enc_cfg), resume::Status::Ready);
    let ran = bench.run(&output, true, None);
    ran.result.unwrap();
    assert_eq!(ran.state, State::Running, "{}", case.name);
    assert!(ran.resumed > 0 && ran.resumed as usize <= stopped, "{}: took over {} frames", case.name, ran.resumed);
    assert_same(&output, &reference, case.name);
    assert!(!resume::marker_path(&output).exists());
    assert!(!resume::part_path(&output).exists());
    assert_eq!(resume::status(&bench.input, &output, &proc_cfg, &enc_cfg), resume::Status::Nothing);

    if case.seed > 0 {
        // The filter was shown the old output's frames at the join.
        let seeds = bench.seeds.lock().unwrap().clone();
        let first = ran.resumed as usize;
        // Images are full-range RGB; the file holds limited-range luma.
        let as_rgb = |luma: u8| ((f32::from(luma) - 16.0) * 255.0 / 219.0).round() as u8;
        let expected: Vec<u8> = (first..first + case.seed).map(|i| as_rgb(luma_of(i))).collect();
        assert_eq!(seeds.len(), expected.len(), "{}: {seeds:?}", case.name);
        assert!(seeds.iter().zip(&expected).all(|(a, b)| close(*a, *b)), "{}: {seeds:?} != {expected:?}", case.name);
    }
    ran.resumed
}

#[test]
fn resumes_after_a_stop() {
    // MPEG-4 with B-frames: packets are not in display order.
    let mut mpeg4 = Case::new("mpeg4", "mpeg4", "mkv");
    mpeg4.b_frames = 2;
    mpeg4.gop = 12;
    assert!(stop_and_resume(&mpeg4, 31, false) > 20);

    let plain = Case::new("mpeg4-plain", "mpeg4", "mkv");
    assert!(stop_and_resume(&plain, 31, false) > 20);
}

#[test]
fn resumes_after_a_crash() {
    let mut mpeg4 = Case::new("mpeg4-cut", "mpeg4", "mkv");
    mpeg4.b_frames = 2;
    mpeg4.gop = 12;
    let resumed = stop_and_resume(&mpeg4, 41, true);
    assert!(resumed > 5 && resumed < 41, "took over {resumed} frames");
}

#[test]
fn resumes_h264_and_hevc() {
    // Streams that containers store differently from how encoders emit them.
    stop_and_resume(&Case::new("x264-mkv", "libx264", "mkv"), 31, false);
    stop_and_resume(&Case::new("x264-cut", "libx264", "mkv"), 41, true);
    stop_and_resume(&Case::new("x264-mp4", "libx264", "mp4"), 31, false);
    stop_and_resume(&Case::new("x265-mkv", "libx265", "mkv"), 31, false);
    stop_and_resume(&Case::new("x265-mp4", "libx265", "mp4"), 31, false);
    let mut short_gop = Case::new("x264-gop", "libx264", "mkv");
    short_gop.gop = 8;
    stop_and_resume(&short_gop, 31, false);
}

#[test]
fn resumes_av1() {
    stop_and_resume(&Case::new("svtav1-mkv", "libsvtav1", "mkv"), 31, false);
}

#[test]
fn clip_filters_see_the_old_frames_at_the_join() {
    let mut clips = Case::new("clips", "mpeg4", "mkv");
    clips.b_frames = 2;
    clips.gop = 12;
    clips.batch = 5;
    clips.seed = 3;
    stop_and_resume(&clips, 33, false);
    let mut clips = Case::new("clips-x264", "libx264", "mkv");
    clips.batch = 5;
    clips.seed = 3;
    stop_and_resume(&clips, 33, false);
}

#[test]
fn resumes_interpolation() {
    let mut double = Case::new("double", "mpeg4", "mkv");
    double.multiplier = 2;
    double.b_frames = 2;
    let resumed = stop_and_resume(&double, 25, false);
    // The old file is cut right after a source frame.
    assert_eq!(resumed % 2, 1, "took over {resumed} frames");
    let mut triple = Case::new("triple", "mpeg4", "mkv");
    triple.multiplier = 3;
    let resumed = stop_and_resume(&triple, 31, false);
    assert_eq!(resumed % 3, 1, "took over {resumed} frames");
}

#[test]
fn a_run_can_be_continued_twice() {
    let mut case = Case::new("twice", "mpeg4", "mkv");
    case.b_frames = 2;
    let bench = Bench::new(&case);
    let whole = bench.output("whole");
    bench.run(&whole, false, None).result.unwrap();
    let reference = read_back(&whole);

    let output = bench.output("out");
    bench.run(&output, false, Some(20)).result.unwrap();
    // The stand-in counts frames per run: 15 more after the first stop.
    let second = bench.run(&output, true, Some(15));
    second.result.unwrap();
    assert_eq!(second.state, State::Aborted);
    assert!(second.resumed > 0);
    assert!(!resume::part_path(&output).exists());
    let third = bench.run(&output, true, None);
    third.result.unwrap();
    assert!(third.resumed > second.resumed, "{} then {}", second.resumed, third.resumed);
    assert_same(&output, &reference, "twice");
}

#[test]
fn only_the_same_job_is_continued() {
    let case = Case::new("guard", "mpeg4", "mkv");
    let bench = Bench::new(&case);
    let output = bench.output("out");
    bench.run(&output, false, Some(20)).result.unwrap();
    let stopped = std::fs::read(&output).unwrap();

    // Other settings: refused, and the unfinished file is left alone.
    let mut other = bench.case.clone();
    other.gop = 5;
    let changed = Bench { case: other, dir: bench.dir.clone(), input: bench.input.clone(), seeds: Arc::default() };
    let (proc_cfg, enc_cfg) = changed.configs();
    assert_eq!(resume::status(&bench.input, &output, &proc_cfg, &enc_cfg), resume::Status::Changed);
    let ran = changed.run(&output, true, None);
    assert!(matches!(ran.result, Err(Error::Config(_))));
    assert_eq!(std::fs::read(&output).unwrap(), stopped);
    std::mem::forget(changed);

    // A finished file is not an unfinished run: resuming must not replace it.
    let whole = bench.output("whole");
    bench.run(&whole, false, None).result.unwrap();
    let finished = std::fs::read(&whole).unwrap();
    let ran = bench.run(&whole, true, None);
    assert!(matches!(ran.result, Err(Error::Config(_))));
    assert_eq!(std::fs::read(&whole).unwrap(), finished);

    // Nothing there at all: resuming is a plain run.
    let fresh = bench.output("fresh");
    let ran = bench.run(&fresh, true, None);
    ran.result.unwrap();
    assert_eq!(ran.resumed, 0);
    assert_eq!(read_back(&fresh).len(), FRAMES);
}

#[test]
fn a_stop_while_carrying_over_loses_nothing() {
    let mut case = Case::new("stop-early", "mpeg4", "mkv");
    case.b_frames = 2;
    let bench = Bench::new(&case);
    let output = bench.output("out");
    bench.run(&output, false, Some(30)).result.unwrap();
    let before = std::fs::read(&output).unwrap();

    // The run is stopped before it starts: the replay gives up at once.
    let (proc_cfg, enc_cfg) = bench.configs();
    let video = VideoProcessor::new(proc_cfg, enc_cfg, None, false).with_resume(true);
    let control = video.control();
    control.set(State::Aborted);
    let seeds = Arc::clone(&bench.seeds);
    let make_control = Arc::clone(&control);
    video
        .run_with(&bench.input, Some(&output), move |info| {
            let filter = CopyFilter {
                control: make_control,
                stop_at: None,
                seen: 0,
                batch: 1,
                held: Vec::new(),
                seed: 0,
                seeds,
            };
            Ok((ProcessorInstance::Filter(Box::new(filter)), (info.width, info.height)))
        })
        .unwrap();
    assert_eq!(std::fs::read(&output).unwrap(), before);
    assert!(!resume::part_path(&output).exists());
    assert!(resume::marker_path(&output).exists());
}
