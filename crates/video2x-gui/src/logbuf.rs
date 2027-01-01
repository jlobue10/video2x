//! Collects the library's log messages so the window can show them.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use log::{Level, LevelFilter, Log, Metadata, Record};

/// Lines kept; older ones are dropped.
const CAPACITY: usize = 2000;

struct Buffer {
    lines: Mutex<VecDeque<(Level, String)>>,
    /// Called after each new line, so the window redraws.
    wake: OnceLock<Box<dyn Fn() + Send + Sync>>,
}

static BUFFER: Buffer = Buffer { lines: Mutex::new(VecDeque::new()), wake: OnceLock::new() };

impl Log for Buffer {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        // Keep the program's own messages; the GUI toolkit logs under its own targets.
        if !record.target().starts_with("video2x") {
            return;
        }
        let text = record.args().to_string();
        eprintln!("[{}] {text}", record.level().as_str().to_lowercase());
        let mut lines = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        if lines.len() == CAPACITY {
            lines.pop_front();
        }
        lines.push_back((record.level(), text));
        drop(lines);
        if let Some(wake) = self.wake.get() {
            wake();
        }
    }

    fn flush(&self) {}
}

/// Install the collector as the process's logger.
pub fn install() {
    if log::set_logger(&BUFFER).is_ok() {
        log::set_max_level(LevelFilter::Debug);
    }
}

/// Have `wake` called after each new line.
pub fn on_new_line(wake: impl Fn() + Send + Sync + 'static) {
    let _ = BUFFER.wake.set(Box::new(wake));
}

/// Run `f` over the collected lines, oldest first.
pub fn with_lines<R>(f: impl FnOnce(&VecDeque<(Level, String)>) -> R) -> R {
    f(&BUFFER.lines.lock().unwrap_or_else(|e| e.into_inner()))
}

pub fn clear() {
    BUFFER.lines.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// All lines as text, for the clipboard.
pub fn as_text() -> String {
    with_lines(|lines| {
        lines
            .iter()
            .map(|(level, text)| format!("[{}] {text}", level.as_str().to_lowercase()))
            .collect::<Vec<_>>()
            .join("\n")
    })
}
