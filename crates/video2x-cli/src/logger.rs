//! Console logger that cooperates with the single-line progress display.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use log::{Level, LevelFilter, Log, Metadata, Record};

use crate::args::LogLevel;

/// Set while the cursor sits at the end of a progress line, so the next log
/// line starts on a fresh row.
static NEEDS_NEWLINE: AtomicBool = AtomicBool::new(false);

pub fn set_needs_newline(v: bool) {
    NEEDS_NEWLINE.store(v, Ordering::Relaxed);
}

/// Finish a pending progress line, if any.
pub fn finish_line() {
    if NEEDS_NEWLINE.swap(false, Ordering::Relaxed) {
        println!();
    }
}

struct ConsoleLogger {
    color: bool,
}

impl Log for ConsoleLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        finish_line();
        let (name, code) = match record.level() {
            Level::Error => ("error", "31"),
            Level::Warn => ("warning", "33"),
            Level::Info => ("info", "32"),
            Level::Debug => ("debug", "36"),
            Level::Trace => ("trace", "90"),
        };
        let mut err = std::io::stderr().lock();
        let _ = if self.color {
            writeln!(err, "[\x1b[{code}m{name}\x1b[0m] {}", record.args())
        } else {
            writeln!(err, "[{name}] {}", record.args())
        };
    }

    fn flush(&self) {
        let _ = std::io::stderr().flush();
    }
}

/// Install the logger and set FFmpeg's own verbosity to match.
pub fn init(level: LogLevel) {
    let (filter, ffmpeg_level) = match level {
        LogLevel::Trace => (LevelFilter::Trace, 48),
        LogLevel::Debug => (LevelFilter::Debug, 32),
        // FFmpeg's "info" output (encoder statistics) would scribble over the
        // progress line, so it is only shown from debug upwards.
        LogLevel::Info => (LevelFilter::Info, 24),
        LogLevel::Warn => (LevelFilter::Warn, 24),
        LogLevel::Error => (LevelFilter::Error, 16),
        LogLevel::Critical => (LevelFilter::Error, 8),
        LogLevel::None => (LevelFilter::Off, -8),
    };
    let logger = ConsoleLogger { color: std::io::stderr().is_terminal() };
    if log::set_boxed_logger(Box::new(logger)).is_ok() {
        log::set_max_level(filter);
    }
    video2x_core::ff::set_ffmpeg_log_level(ffmpeg_level);
}
