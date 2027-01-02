//! Runs one video through the pipeline on its own thread and reports how far
//! it is.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use video2x_core::{Control, EncoderConfig, ProcessorConfig, State, VideoProcessor};

/// Wall-clock time spent processing, excluding pauses.
struct Stopwatch {
    started: Instant,
    paused_at: Option<Instant>,
    paused_total: Duration,
}

impl Stopwatch {
    fn start() -> Self {
        Stopwatch { started: Instant::now(), paused_at: None, paused_total: Duration::ZERO }
    }

    fn pause(&mut self) {
        if self.paused_at.is_none() {
            self.paused_at = Some(Instant::now());
        }
    }

    fn resume(&mut self) {
        if let Some(at) = self.paused_at.take() {
            self.paused_total += at.elapsed();
        }
    }

    fn elapsed(&self) -> Duration {
        let end = self.paused_at.unwrap_or_else(Instant::now);
        end.duration_since(self.started).saturating_sub(self.paused_total)
    }
}

pub fn hms(total_secs: u64) -> String {
    format!("{:02}:{:02}:{:02}", total_secs / 3600, (total_secs % 3600) / 60, total_secs % 60)
}

/// How far a job is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    pub processed: i64,
    /// How many of those were taken over from an earlier, interrupted run.
    pub resumed: i64,
    /// Expected number of output frames; 0 when unknown.
    pub total: i64,
    pub elapsed: Duration,
}

impl Progress {
    /// Done share from 0 to 1, when the total is known.
    pub fn fraction(&self) -> Option<f32> {
        (self.total > 0).then(|| (self.processed as f32 / self.total as f32).clamp(0.0, 1.0))
    }

    pub fn fps(&self) -> f64 {
        let secs = self.elapsed.as_secs_f64();
        if secs > 0.0 {
            (self.processed - self.resumed).max(0) as f64 / secs
        } else {
            0.0
        }
    }

    /// Estimated time left, once there is something to estimate from.
    pub fn remaining(&self) -> Option<Duration> {
        let fps = self.fps();
        (self.total > 0 && self.processed > self.resumed && fps > 0.0)
            .then(|| Duration::from_secs_f64((self.total - self.processed).max(0) as f64 / fps))
    }

    pub fn text(&self) -> String {
        let mut line = if self.total > 0 {
            format!("Frame {} of {}", self.processed, self.total)
        } else {
            format!("Frame {}", self.processed)
        };
        let fps = self.fps();
        if self.processed > self.resumed {
            line.push_str(&if fps >= 10.0 { format!("  ·  {fps:.0} fps") } else { format!("  ·  {fps:.2} fps") });
        }
        line.push_str(&format!("  ·  {} elapsed", hms(self.elapsed.as_secs())));
        if let Some(left) = self.remaining() {
            line.push_str(&format!("  ·  about {} left", hms(left.as_secs())));
        }
        line
    }
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Done {
        progress: Progress,
        output: PathBuf,
    },
    /// Stopped by the user; the part written so far is a playable file.
    Stopped {
        progress: Progress,
        output: PathBuf,
    },
    Failed(String),
}

pub struct Job {
    control: Arc<Control>,
    handle: JoinHandle<video2x_core::Result<()>>,
    watch: Stopwatch,
    output: PathBuf,
}

impl Job {
    /// Start processing. `wake` is called when the job ends, so the window
    /// can redraw.
    pub fn start(
        input: &Path,
        output: &Path,
        processor: ProcessorConfig,
        encoder: EncoderConfig,
        resume: bool,
        wake: impl Fn() + Send + 'static,
    ) -> Job {
        let video = VideoProcessor::new(processor, encoder, Some("none".into()), false).with_resume(resume);
        let control = video.control();
        let (input, out) = (input.to_path_buf(), output.to_path_buf());
        let handle = thread::spawn(move || {
            let result = video.process(&input, Some(&out));
            wake();
            result
        });
        Job { control, handle, watch: Stopwatch::start(), output: output.to_path_buf() }
    }

    pub fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    pub fn is_paused(&self) -> bool {
        self.control.state() == State::Paused
    }

    pub fn is_stopping(&self) -> bool {
        self.control.state() == State::Aborted
    }

    pub fn toggle_pause(&mut self) {
        if self.is_paused() {
            if self.control.resume() {
                self.watch.resume();
            }
        } else if self.control.pause() {
            self.watch.pause();
        }
    }

    /// Ask the job to stop after the frames in flight; the output stays playable.
    pub fn stop(&mut self) {
        self.control.abort();
    }

    /// What the model runs on, once it is loaded and when there is a choice.
    pub fn runs_on(&self) -> Option<String> {
        self.control.runs_on()
    }

    pub fn progress(&self) -> Progress {
        Progress {
            processed: self.control.processed_frames(),
            resumed: self.control.resumed_frames(),
            total: self.control.total_frames(),
            elapsed: self.watch.elapsed(),
        }
    }

    /// Wait for the job's thread and say how it went.
    pub fn finish(self) -> Outcome {
        let progress = self.progress();
        let stopped = self.is_stopping();
        match self.handle.join() {
            Err(_) => Outcome::Failed("The processing thread stopped unexpectedly.".into()),
            Ok(Err(e)) => Outcome::Failed(e.to_string()),
            Ok(Ok(())) if stopped => Outcome::Stopped { progress, output: self.output },
            Ok(Ok(())) => Outcome::Done { progress, output: self.output },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_numbers() {
        let p = Progress { processed: 60, resumed: 0, total: 240, elapsed: Duration::from_secs(30) };
        assert_eq!(p.fraction(), Some(0.25));
        assert_eq!(p.fps(), 2.0);
        assert_eq!(p.remaining(), Some(Duration::from_secs(90)));
        assert_eq!(p.text(), "Frame 60 of 240  ·  2.00 fps  ·  00:00:30 elapsed  ·  about 00:01:30 left");

        // Nothing done yet, total unknown: no guesses.
        let p = Progress { processed: 0, resumed: 0, total: 0, elapsed: Duration::from_secs(5) };
        assert_eq!(p.fraction(), None);
        assert_eq!(p.remaining(), None);
        assert_eq!(p.text(), "Frame 0  ·  00:00:05 elapsed");

        // More frames than announced (estimates can be low): never above 100%.
        let p = Progress { processed: 250, resumed: 0, total: 240, elapsed: Duration::from_secs(10) };
        assert_eq!(p.fraction(), Some(1.0));
        assert_eq!(p.remaining(), Some(Duration::ZERO));

        // A continued run: the frames taken over count as done, not as speed.
        let p = Progress { processed: 180, resumed: 120, total: 240, elapsed: Duration::from_secs(30) };
        assert_eq!(p.fraction(), Some(0.75));
        assert_eq!(p.fps(), 2.0);
        assert_eq!(p.remaining(), Some(Duration::from_secs(30)));
        let p = Progress { processed: 120, resumed: 120, total: 240, elapsed: Duration::from_secs(30) };
        assert_eq!(p.remaining(), None);
        assert_eq!(p.text(), "Frame 120 of 240  ·  00:00:30 elapsed");
        assert_eq!(hms(3725), "01:02:05");
    }
}
