//! Downloads what a mode needs on its own thread and reports how far it is.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use video2x_core::download::{self, Component, Progress, Step};

use crate::worker::hms;

/// A size as people read it.
pub fn gigabytes(bytes: u64) -> String {
    if bytes >= 100_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{:.0} MB", (bytes as f64 / 1e6).max(1.0))
    }
}

/// How a download ended.
#[derive(Debug, Clone, PartialEq)]
pub enum End {
    Done,
    /// Stopped by the user; what arrived is kept and continued next time.
    Stopped,
    Failed(String),
}

/// The newest progress report and the byte count of the first one, which
/// the speed is measured from.
type Shared = Arc<Mutex<Option<(Progress, u64)>>>;

pub struct Fetch {
    handle: JoinHandle<Result<download::Outcome, String>>,
    cancel: Arc<AtomicBool>,
    shared: Shared,
    started: Instant,
    /// Where the files go.
    pub root: PathBuf,
}

impl Fetch {
    /// Start downloading what is missing of `components`. `wake` is called
    /// when it ends, so the window can redraw.
    pub fn start(components: Vec<Component>, wake: impl Fn() + Send + 'static) -> Fetch {
        let root = download::install_root();
        let cancel = Arc::new(AtomicBool::new(false));
        let shared: Shared = Arc::new(Mutex::new(None));
        let handle = {
            let (root, cancel, shared) = (root.clone(), Arc::clone(&cancel), Arc::clone(&shared));
            thread::spawn(move || {
                let mut progress = |p: Progress| {
                    let mut slot = shared.lock().unwrap_or_else(|e| e.into_inner());
                    let first = slot.map_or(p.done, |(_, first)| first);
                    *slot = Some((p, first));
                };
                let result = download::install(&components, &root, &mut progress, &|| cancel.load(Ordering::SeqCst));
                wake();
                result.map_err(|e| e.to_string())
            })
        };
        Fetch { handle, cancel, shared, started: Instant::now(), root }
    }

    pub fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    /// Ask the download to stop; what arrived so far is kept.
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn is_stopping(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Done share from 0 to 1 and a line of text, once there is a report.
    pub fn view(&self) -> Option<(f32, String)> {
        let (progress, first) = (*self.shared.lock().unwrap_or_else(|e| e.into_inner()))?;
        let fraction = (progress.done as f64 / progress.total.max(1) as f64).clamp(0.0, 1.0) as f32;
        Some((fraction, progress_text(&progress, first, self.started.elapsed())))
    }

    /// Wait for the download's thread and say how it went.
    pub fn finish(self) -> End {
        match self.handle.join() {
            Err(_) => End::Failed("The download thread stopped unexpectedly.".into()),
            Ok(Err(e)) => End::Failed(e),
            Ok(Ok(download::Outcome::Cancelled)) => End::Stopped,
            Ok(Ok(download::Outcome::Done)) => End::Done,
        }
    }
}

/// One line about a download in progress. `first` is the byte count when it
/// started (above zero when an earlier download is being continued).
fn progress_text(p: &Progress, first: u64, elapsed: Duration) -> String {
    let what = match p.step {
        Step::Downloading => "Downloading",
        Step::Checking => "Checking",
        Step::Unpacking => "Unpacking",
    };
    let mut line = format!("{what} {}  ·  {:.1} of {:.1} GB", p.name, p.done as f64 / 1e9, p.total as f64 / 1e9);
    let secs = elapsed.as_secs_f64();
    let fetched = p.done.saturating_sub(first);
    if secs >= 2.0 && fetched > 0 {
        let rate = fetched as f64 / secs;
        line.push_str(&format!("  ·  {:.1} MB/s", rate / 1e6));
        let left = p.total.saturating_sub(p.done);
        if left > 0 {
            line.push_str(&format!("  ·  about {} left", hms((left as f64 / rate).ceil() as u64)));
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_lines() {
        let mut p =
            Progress { name: "dit.onnx.data", step: Step::Downloading, done: 2_000_000_000, total: 8_000_000_000 };
        // Just started: no speed to speak of yet.
        assert_eq!(
            progress_text(&p, 2_000_000_000, Duration::from_secs(1)),
            "Downloading dit.onnx.data  ·  2.0 of 8.0 GB"
        );
        // A continued download: only what arrived this time counts as speed.
        p.done = 3_000_000_000;
        assert_eq!(
            progress_text(&p, 2_000_000_000, Duration::from_secs(20)),
            "Downloading dit.onnx.data  ·  3.0 of 8.0 GB  ·  50.0 MB/s  ·  about 00:01:40 left"
        );
        p.step = Step::Checking;
        p.done = p.total;
        assert_eq!(
            progress_text(&p, 2_000_000_000, Duration::from_secs(60)),
            "Checking dit.onnx.data  ·  8.0 of 8.0 GB  ·  100.0 MB/s"
        );
        assert_eq!(gigabytes(9_806_000_000), "9.8 GB");
        assert_eq!(gigabytes(1_879_160_299), "1.9 GB");
        assert_eq!(gigabytes(11_535), "1 MB");
    }
}
