mod args;
mod logger;
mod term;

use std::io::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use video2x_core::{ff, processors, State, VideoProcessor};

use args::{Cli, LogLevel, ProcessorArg};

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

fn hms(total_secs: u64) -> String {
    format!("{:02}:{:02}:{:02}", total_secs / 3600, (total_secs % 3600) / 60, total_secs % 60)
}

/// One-line progress text.
/// `resumed` of the `processed` frames were taken over from an earlier run
/// and say nothing about the speed of this one.
fn progress_line(processed: i64, resumed: i64, total: i64, elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64();
    let fps = if secs > 0.0 { (processed - resumed).max(0) as f64 / secs } else { 0.0 };
    let mut line = if total > 0 {
        let pct = (processed as f64 * 100.0 / total as f64).min(100.0);
        format!("frame={processed}/{total} ({pct:.2}%)")
    } else {
        format!("frame={processed}")
    };
    line.push_str(&format!("; fps={fps:.2}; elapsed={}", hms(elapsed.as_secs())));
    if total > 0 && fps > 0.0 {
        let remaining = ((total - processed).max(0) as f64 / fps).round() as u64;
        line.push_str(&format!("; remaining={}", hms(remaining)));
    }
    line
}

/// `--download`: fetch and install the chosen parts.
#[cfg(feature = "download")]
fn download(what: &[args::DownloadArg], show_progress: bool) -> u8 {
    use args::DownloadArg;
    use video2x_core::download::{self, Outcome, Step};

    let mut components = Vec::new();
    let mut add = |c: download::Component| {
        if !components.contains(&c) {
            components.push(c);
        }
    };
    for arg in what {
        match arg {
            DownloadArg::Seedvr2 => {
                add(download::RUNTIME);
                add(download::SEEDVR2);
            }
            DownloadArg::Onnx => add(download::RUNTIME),
            DownloadArg::Tensorrt => {
                add(download::RUNTIME);
                add(download::TENSORRT);
            }
        }
    }
    let root = download::install_root();
    let size = download::missing_size(&components, &root);
    if size == 0 {
        log::info!("Everything asked for is installed already.");
        return 0;
    }
    log::info!("Downloading {:.1} GB into '{}'", size as f64 / 1e9, root.display());
    log::info!("The CUDA, cuDNN and TensorRT libraries come from NVIDIA under NVIDIA's licence terms.");

    // First Ctrl+C stops and keeps what was downloaded; the second one exits.
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = Arc::clone(&stop);
        let _ = ctrlc::set_handler(move || {
            if stop.swap(true, Ordering::SeqCst) {
                term::hard_exit(130);
            }
        });
    }

    let started = Instant::now();
    let mut shown = Instant::now() - Duration::from_secs(1);
    let mut first: Option<u64> = None;
    let mut progress = |p: download::Progress| {
        let base = *first.get_or_insert(p.done);
        if !show_progress || shown.elapsed() < Duration::from_millis(200) {
            return;
        }
        shown = Instant::now();
        let secs = started.elapsed().as_secs_f64();
        let rate = if secs > 1.0 { (p.done - base) as f64 / secs } else { 0.0 };
        let mut line = format!(
            "{}: {:.0} of {:.0} MB ({:.1}%)",
            match p.step {
                Step::Downloading => "downloading",
                Step::Checking => "checking",
                Step::Unpacking => "unpacking",
            },
            p.done as f64 / 1e6,
            p.total as f64 / 1e6,
            p.done as f64 * 100.0 / p.total.max(1) as f64
        );
        if rate > 0.0 {
            line.push_str(&format!(
                "; {:.1} MB/s; remaining={}",
                rate / 1e6,
                hms(((p.total - p.done) as f64 / rate) as u64)
            ));
        }
        print!("\r\x1b[K{line}");
        let _ = std::io::stdout().flush();
        logger::set_needs_newline(true);
    };
    let result = download::install(&components, &root, &mut progress, &|| stop.load(Ordering::SeqCst));
    logger::finish_line();
    match result {
        Ok(Outcome::Done) => {
            log::info!("Installed in {}.", hms(started.elapsed().as_secs()));
            0
        }
        Ok(Outcome::Cancelled) => {
            log::warn!("Stopped. What was downloaded is kept; the same command continues it.");
            2
        }
        Err(e) => {
            log::error!("{e}");
            1
        }
    }
}

#[cfg(not(feature = "download"))]
fn download(_what: &[args::DownloadArg], _show_progress: bool) -> u8 {
    log::error!("This build cannot download (the 'download' feature is disabled). See docs/models.md.");
    1
}

fn list_devices() -> u8 {
    match processors::list_devices() {
        Ok(devices) if devices.is_empty() => {
            log::error!("No Vulkan devices found.");
            1
        }
        Ok(devices) => {
            for d in devices {
                println!("{}. {}", d.index, d.name);
                println!("\tType: {}", d.kind.label());
                println!("\tVulkan API Version: {}.{}.{}", d.api_version.0, d.api_version.1, d.api_version.2);
                println!("\tDriver Version: {}.{}.{}", d.driver_version.0, d.driver_version.1, d.driver_version.2);
                println!("\tDevice ID: {:#x}", d.device_id);
            }
            0
        }
        Err(e) => {
            log::error!("{e}");
            1
        }
    }
}

/// Check the selected Vulkan device and report which one is used.
fn check_device(index: u32) -> bool {
    let devices = match processors::list_devices() {
        Ok(d) => d,
        // No inference backend in this build; libplacebo picks its own device.
        Err(_) => return true,
    };
    match devices.iter().find(|d| d.index == index) {
        Some(d) => {
            log::info!("Using Vulkan device: {} ({:#x})", d.name, d.device_id);
            if d.kind == processors::DeviceKind::Cpu {
                log::warn!("The selected Vulkan device is a CPU device.");
            }
            true
        }
        None => {
            log::error!(
                "Invalid Vulkan device ID {index} specified; {} device(s) available (see --list-devices).",
                devices.len()
            );
            false
        }
    }
}

fn run() -> u8 {
    term::init_console();
    let cli = Cli::parse();
    logger::init(cli.log_level);

    if cli.list_devices {
        return list_devices();
    }

    log::info!("Video2X version {}", video2x_core::VERSION);

    if !cli.download.is_empty() {
        return download(&cli.download, !cli.no_progress);
    }

    let (proc_cfg, enc_cfg) = match (cli.processor_config(), cli.encoder_config()) {
        (Ok(p), Ok(e)) => (p, e),
        (Err(e), _) | (_, Err(e)) => {
            log::error!("{e}");
            return 1;
        }
    };
    if !ff::encoder_exists(&enc_cfg.codec) {
        log::error!("Invalid encoder '{}'.", enc_cfg.codec);
        return 1;
    }
    if let Some(name) = &enc_cfg.pix_fmt {
        if ff::pix_fmt_by_name(name).is_none() {
            log::error!("Invalid pixel format '{name}'.");
            return 1;
        }
    }
    if cli.hwaccel != "none" && ff::hw_device_type_by_name(&cli.hwaccel).is_none() {
        log::error!("Invalid hardware device type '{}'.", cli.hwaccel);
        return 1;
    }

    // clap guarantees these are present unless --list-devices was given.
    let Some(input) = cli.input.clone() else {
        log::error!("Input file path is required.");
        return 1;
    };
    let output = cli.output.clone();
    log::info!("Processing file: {}", input.display());

    // Only the ncnn models pick their GPU by Vulkan device index.
    let uses_vulkan_index =
        matches!(cli.processor, Some(ProcessorArg::Realesrgan | ProcessorArg::Realcugan | ProcessorArg::Rife));
    if uses_vulkan_index && !check_device(cli.device) {
        return 1;
    }

    if let (false, Some(out)) = (cli.resume || cli.benchmark, &output) {
        if video2x_core::resume::status(&input, out, &proc_cfg, &enc_cfg) == video2x_core::resume::Status::Ready {
            log::warn!(
                "'{}' is an unfinished run of this command and is being replaced; --resume would have continued it.",
                out.display()
            );
        }
    }
    let processor =
        VideoProcessor::new(proc_cfg, enc_cfg, Some(cli.hwaccel.clone()), cli.benchmark).with_resume(cli.resume);
    let control = processor.control();

    // First Ctrl+C stops gracefully (the output stays playable), the second one exits.
    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let control = Arc::clone(&control);
        let interrupted = Arc::clone(&interrupted);
        let _ = ctrlc::set_handler(move || {
            if interrupted.swap(true, Ordering::SeqCst) {
                // Second interrupt: leave now. A normal exit would run the GPU
                // libraries' destructors under the still-running workers.
                term::hard_exit(130);
            }
            control.abort();
        });
    }

    let worker = {
        let input = input.clone();
        let output = output.clone();
        thread::spawn(move || processor.process(&input, output.as_deref()))
    };
    log::info!("Press [space] to pause/resume, [q] to abort.");

    let mut watch = Stopwatch::start();
    let mut keys = term::KeyReader::new();
    let mut abort_announced = false;

    while !worker.is_finished() {
        match keys.poll() {
            Some(b' ') | Some(b'\n') | Some(b'\r') => {
                if control.state() == State::Paused {
                    if control.resume() {
                        watch.resume();
                        print!("\r\x1b[KProcessing resumed.");
                        logger::set_needs_newline(true);
                    }
                } else if control.pause() {
                    watch.pause();
                    print!("\r\x1b[KProcessing paused; press [space] to resume, [q] to abort.");
                    logger::set_needs_newline(true);
                }
                let _ = std::io::stdout().flush();
            }
            Some(b'q') | Some(b'Q') => control.abort(),
            _ => {}
        }

        if control.state() == State::Aborted && !abort_announced {
            abort_announced = true;
            log::warn!("Aborting gracefully; press Ctrl+C to terminate forcefully.");
        }

        if !cli.no_progress && control.state() == State::Running {
            let (processed, total) = (control.processed_frames(), control.total_frames());
            if processed > 0 || total > 0 {
                print!("\r\x1b[K{}", progress_line(processed, control.resumed_frames(), total, watch.elapsed()));
                let _ = std::io::stdout().flush();
                logger::set_needs_newline(true);
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
    drop(keys);
    let elapsed = watch.elapsed();
    logger::finish_line();

    let result =
        worker.join().unwrap_or_else(|_| Err(video2x_core::Error::Processor("The processing thread panicked".into())));

    if let Err(e) = result {
        log::error!("{e}");
        log::error!("Video processing failed");
        return 1;
    }
    if control.state() == State::Aborted {
        log::warn!("Video processing aborted");
        return 2;
    }
    log::info!("Video processed successfully");

    if cli.log_level <= LogLevel::Info {
        let resumed = control.resumed_frames();
        let processed = control.processed_frames() - resumed;
        let secs = elapsed.as_secs_f64();
        println!("====== Video2X {} summary ======", if cli.benchmark { "Benchmark" } else { "Processing" });
        println!("Video file processed: {}", input.display());
        println!("Total frames processed: {processed}");
        if resumed > 0 {
            println!("Frames taken over from the earlier run: {resumed}");
        }
        println!("Total time taken: {}", hms(elapsed.as_secs()));
        println!("Average processing speed: {:.2} FPS", if secs > 0.0 { processed as f64 / secs } else { 0.0 });
        if let (false, Some(out)) = (cli.benchmark, &output) {
            println!("Output written to: {}", out.display());
        }
    }
    0
}

fn main() -> ExitCode {
    let code = run();
    // Every processor is gone by now; release the GPU instance before exit.
    processors::shutdown();
    term::restore_console();
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_formatting() {
        assert_eq!(hms(0), "00:00:00");
        assert_eq!(hms(3661), "01:01:01");
        assert_eq!(hms(360_000), "100:00:00");
    }

    #[test]
    fn progress_text() {
        assert_eq!(
            progress_line(50, 0, 200, Duration::from_secs(10)),
            "frame=50/200 (25.00%); fps=5.00; elapsed=00:00:10; remaining=00:00:30"
        );
        // Frames taken over from an earlier run do not count towards the speed.
        assert_eq!(
            progress_line(150, 100, 200, Duration::from_secs(10)),
            "frame=150/200 (75.00%); fps=5.00; elapsed=00:00:10; remaining=00:00:10"
        );
        assert_eq!(
            progress_line(100, 100, 200, Duration::from_secs(10)),
            "frame=100/200 (50.00%); fps=0.00; elapsed=00:00:10"
        );
        // No total, and no time elapsed yet: nothing divides by zero.
        assert_eq!(progress_line(0, 0, 0, Duration::ZERO), "frame=0; fps=0.00; elapsed=00:00:00");
        assert_eq!(progress_line(5, 0, 10, Duration::ZERO), "frame=5/10 (50.00%); fps=0.00; elapsed=00:00:00");
        // More frames than estimated never shows over 100% or a negative time.
        assert_eq!(
            progress_line(210, 0, 200, Duration::from_secs(10)),
            "frame=210/200 (100.00%); fps=21.00; elapsed=00:00:10; remaining=00:00:00"
        );
    }
}
