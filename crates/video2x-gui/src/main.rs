//! Video2X desktop program: a window over the same library the command line
//! program uses.

// No console window beside the program on Windows.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod fetch;
mod job;
mod logbuf;
mod worker;

use std::path::PathBuf;
use std::time::Duration;

use eframe::egui;

/// What the command line asks for.
#[derive(Debug, Default, PartialEq)]
pub struct Launch {
    /// A video to load at start ("Open with").
    pub input: Option<PathBuf>,
    /// Start processing at once with the default choices.
    pub start: bool,
    /// Save a picture of the window to this file, then close.
    pub screenshot: Option<PathBuf>,
    /// How long to wait before the picture is taken.
    pub screenshot_after: Duration,
}

const USAGE: &str = "Usage: video2x-gui [video] [--start] [--screenshot <file.png> [--screenshot-after <seconds>]]";

impl Launch {
    fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Launch, String> {
        let mut launch = Launch { screenshot_after: Duration::from_secs(1), ..Launch::default() };
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            match arg.to_str() {
                Some("--start") => launch.start = true,
                Some("--screenshot") => {
                    launch.screenshot = Some(PathBuf::from(args.next().ok_or("--screenshot needs a file name")?));
                }
                Some("--screenshot-after") => {
                    let secs = args.next().and_then(|v| v.to_str().and_then(|v| v.parse::<f64>().ok()));
                    let secs = secs.filter(|s| s.is_finite() && (0.0..=86_400.0).contains(s));
                    launch.screenshot_after =
                        Duration::from_secs_f64(secs.ok_or("--screenshot-after needs a number of seconds")?);
                }
                Some(flag) if flag.starts_with("--") => return Err(format!("Unknown option {flag}")),
                _ if launch.input.is_none() => launch.input = Some(PathBuf::from(arg)),
                _ => return Err("Only one video can be given".into()),
            }
        }
        Ok(launch)
    }
}

fn main() -> eframe::Result {
    logbuf::install();
    // FFmpeg writes to the console, which the window does not have: warnings only (AV_LOG_WARNING).
    video2x_core::ff::set_ffmpeg_log_level(24);
    log::info!("Video2X version {}", video2x_core::VERSION);

    let launch = match Launch::parse(std::env::args_os().skip(1)) {
        Ok(launch) => launch,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };

    let mut viewport = egui::ViewportBuilder::default()
        .with_title(format!("Video2X {}", video2x_core::VERSION))
        .with_inner_size([780.0, 560.0])
        .with_min_inner_size([640.0, 420.0])
        .with_drag_and_drop(true);
    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../../../packaging/appimage/video2x.png")) {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };

    let result = eframe::run_native("Video2X", options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, launch)))));
    // Every processor is gone by now; release the GPU instance before exit.
    video2x_core::processors::shutdown();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Launch, String> {
        Launch::parse(args.iter().map(std::ffi::OsString::from))
    }

    #[test]
    fn command_line() {
        assert_eq!(parse(&[]).unwrap(), Launch { screenshot_after: Duration::from_secs(1), ..Launch::default() });
        let l = parse(&["clip one.mkv", "--start", "--screenshot", "w.png", "--screenshot-after", "2.5"]).unwrap();
        assert_eq!(l.input, Some(PathBuf::from("clip one.mkv")));
        assert!(l.start);
        assert_eq!(l.screenshot, Some(PathBuf::from("w.png")));
        assert_eq!(l.screenshot_after, Duration::from_millis(2500));
        assert!(parse(&["a.mkv", "b.mkv"]).is_err());
        assert!(parse(&["--nope"]).is_err());
        assert!(parse(&["--screenshot"]).is_err());
        assert!(parse(&["--screenshot-after", "soon"]).is_err());
        assert!(parse(&["--screenshot-after", "-1"]).is_err());
    }
}
