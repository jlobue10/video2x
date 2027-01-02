//! The window.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui;
use video2x_core::decoder::Decoder;
use video2x_core::download::Component;
use video2x_core::resume::{self, Status};
use video2x_core::{ff, processors};

use crate::fetch::{gigabytes, End, Fetch};
use crate::job::{self, Codec, Mode, Settings, SizeMode, SourceInfo, HEIGHT_PRESETS};
use crate::logbuf;
use crate::worker::{hms, Job, Outcome};
use crate::Launch;

const VIDEO_EXTENSIONS: &[&str] =
    &["mp4", "mkv", "mov", "avi", "webm", "m4v", "ts", "m2ts", "mpg", "mpeg", "wmv", "flv", "vob", "ogv"];

pub struct App {
    settings: Settings,
    /// The output name follows the input and the choices until the user edits it.
    output_follows: bool,
    source: Option<SourceInfo>,
    source_error: Option<String>,
    /// GPUs as (index, name); empty when none could be listed.
    devices: Vec<(u32, String)>,
    /// Encoders this build's FFmpeg has.
    codecs: Vec<Codec>,
    job: Option<Job>,
    /// TensorRT was installed when the job started.
    tensorrt_installed: bool,
    outcome: Option<Outcome>,
    /// A problem with the choices, shown beside the Start button.
    problem: Option<String>,
    /// Set after Start was pressed for an output that already exists.
    overwrite_pending: Option<PathBuf>,
    /// What was found there when the question was put: an unfinished run of
    /// the same job (which can be continued), one of another job, or neither.
    found: Status,
    /// The window was asked to close while a job runs.
    closing: bool,
    show_log: bool,
    /// A download in progress.
    fetch: Option<Fetch>,
    /// Why the last download failed, until another one is started.
    fetch_error: Option<String>,
    /// What the chosen mode still needs, looked up now and then.
    ready: Option<(Mode, u32, Instant, Readiness)>,
    /// Start as soon as the window is up (--start).
    start_pending: bool,
    /// Save a picture of the window and close (--screenshot).
    screenshot: Option<Screenshot>,
}

struct Screenshot {
    path: PathBuf,
    due: Instant,
    requested: bool,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, launch: Launch) -> Self {
        let ctx = cc.egui_ctx.clone();
        logbuf::on_new_line(move || ctx.request_repaint());

        let devices = processors::list_devices()
            .map(|list| list.into_iter().map(|d| (d.index, d.name)).collect())
            .unwrap_or_default();
        let codecs: Vec<Codec> = Codec::ALL.into_iter().filter(|c| ff::encoder_exists(c.name())).collect();

        let mut settings = Settings::default();
        if !codecs.contains(&settings.codec) {
            if let Some(first) = codecs.first() {
                settings.codec = *first;
                settings.quality = first.default_quality();
            }
        }
        // Start on the fast general mode when SeedVR2's downloads are not there.
        if readiness(Mode::SeedVr2, settings.device).needs.is_some() {
            settings.mode = Mode::RealEsrganGeneral;
        }
        settings.normalize();

        let mut app = App {
            settings,
            output_follows: true,
            source: None,
            source_error: None,
            devices,
            codecs,
            job: None,
            tensorrt_installed: false,
            outcome: None,
            problem: None,
            overwrite_pending: None,
            found: Status::Nothing,
            closing: false,
            show_log: false,
            fetch: None,
            fetch_error: None,
            ready: None,
            start_pending: launch.start,
            screenshot: launch.screenshot.map(|path| Screenshot {
                path,
                due: Instant::now() + launch.screenshot_after,
                requested: false,
            }),
        };
        if let Some(path) = launch.input {
            app.set_input(&path);
        }
        app
    }

    fn running(&self) -> bool {
        self.job.is_some()
    }

    fn set_input(&mut self, path: &Path) {
        self.settings.input = path.to_string_lossy().into_owned();
        self.input_changed();
    }

    /// Read the new input's properties and refresh what depends on them.
    fn input_changed(&mut self) {
        self.source = None;
        self.source_error = None;
        self.overwrite_pending = None;
        let path = PathBuf::from(self.settings.input.trim());
        if path.is_file() {
            match probe(&path) {
                Ok(info) => self.source = Some(info),
                Err(e) => self.source_error = Some(e),
            }
        } else if !self.settings.input.trim().is_empty() {
            self.source_error = Some("This file does not exist.".into());
        }
        self.refresh_output();
    }

    fn refresh_output(&mut self) {
        self.overwrite_pending = None;
        if self.output_follows && !self.settings.input.trim().is_empty() {
            let suggested = job::suggested_output(Path::new(self.settings.input.trim()), &self.settings);
            self.settings.output = suggested.to_string_lossy().into_owned();
        }
    }

    /// Start the job. When the output exists already, the first call only
    /// asks; the second one goes ahead, continuing the unfinished run that
    /// is there if `resume` is set.
    fn start(&mut self, ctx: &egui::Context, resume: bool) {
        self.problem = None;
        self.outcome = None;
        let prepared = self.settings.paths().and_then(|paths| {
            let processor = self.settings.processor_config(self.source.as_ref())?;
            if self.settings.mode.needs_onnx_runtime() {
                if self.fetch.is_some() {
                    return Err("A download is running. Wait for it to finish, or stop it.".into());
                }
                if let Some(needs) = self.readiness().needs {
                    return Err(needs.text);
                }
            }
            Ok((paths, processor))
        });
        let ((input, output), processor) = match prepared {
            Ok(p) => p,
            Err(e) => {
                self.problem = Some(e);
                return;
            }
        };
        let encoder = self.settings.encoder_config();
        let found = resume::status(&input, &output, &processor, &encoder);
        let answered = (self.overwrite_pending.as_deref() == Some(output.as_path())).then_some(self.found);
        if must_ask(output.exists(), found, answered) {
            self.overwrite_pending = Some(output);
            self.found = found;
            return;
        }
        self.overwrite_pending = None;
        let resume = resume && found == Status::Ready;

        if let Ok(line) = self.settings.command_line(self.source.as_ref()) {
            log::info!("{line}");
        }
        let ctx = ctx.clone();
        self.tensorrt_installed = tensorrt_installed();
        self.job = Some(Job::start(&input, &output, processor, encoder, resume, move || ctx.request_repaint()));
    }

    /// What the chosen mode still needs. Looking it up reads folders and asks
    /// the GPU driver, so the answer is kept for a few seconds.
    fn readiness(&mut self) -> Readiness {
        let (mode, device) = (self.settings.mode, self.settings.device);
        let fresh = |(m, d, at, _): &(Mode, u32, Instant, Readiness)| {
            *m == mode && *d == device && at.elapsed() < Duration::from_secs(3)
        };
        if !self.ready.as_ref().is_some_and(fresh) {
            self.ready = Some((mode, device, Instant::now(), readiness(mode, device)));
        }
        self.ready.as_ref().map(|(.., r)| r.clone()).unwrap_or_default()
    }

    fn start_fetch(&mut self, ctx: &egui::Context, components: Vec<Component>) {
        self.fetch_error = None;
        self.problem = None;
        let ctx = ctx.clone();
        let fetch = Fetch::start(components, move || ctx.request_repaint());
        log::info!("Downloading into {}", fetch.root.display());
        self.fetch = Some(fetch);
    }

    /// The output size the current choices give, when it can be told in advance.
    fn output_size(&self) -> Option<(i32, i32)> {
        let source = self.source.as_ref()?;
        let cfg = self.settings.processor_config(Some(source)).ok()?;
        let scale = match &cfg.processor {
            video2x_core::Processor::RealEsrgan { scale, .. }
            | video2x_core::Processor::RealCugan { scale, .. }
            | video2x_core::Processor::SeedVr2 { scale, .. } => Some(*scale),
            video2x_core::Processor::Rife { .. } => Some(1),
            // An ONNX model's factor is only known once it is loaded.
            video2x_core::Processor::Onnx { .. } | video2x_core::Processor::Libplacebo { .. } => None,
        };
        processors::output_dimensions(&cfg, source.width as i32, source.height as i32, scale).ok()
    }
}

impl App {
    /// --screenshot: ask for a picture of the window when it is due, save it
    /// when it arrives, then close.
    fn take_screenshot(&mut self, ctx: &egui::Context) {
        let Some(shot) = &mut self.screenshot else { return };
        let image = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(image) = image {
            let [w, h] = image.size;
            let saved =
                image::save_buffer(&shot.path, image.as_raw(), w as u32, h as u32, image::ExtendedColorType::Rgba8);
            if let Err(e) = saved {
                eprintln!("Could not save {}: {e}", shot.path.display());
            }
            self.screenshot = None;
            if let Some(fetch) = &self.fetch {
                fetch.stop();
            }
            if let Some(job) = &mut self.job {
                job.stop();
            }
            if self.job.is_some() || self.fetch.is_some() {
                self.closing = true;
            } else {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            return;
        }
        if !shot.requested && Instant::now() >= shot.due {
            shot.requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        }
        ctx.request_repaint_after(Duration::from_millis(50));
    }
}

/// Open the file far enough to read the video stream's properties.
fn probe(path: &Path) -> Result<SourceInfo, String> {
    let decoder = Decoder::open(path, None).map_err(|e| e.to_string())?;
    let info = decoder.info();
    let fps =
        if info.frame_rate.den != 0 { f64::from(info.frame_rate.num) / f64::from(info.frame_rate.den) } else { 0.0 };
    Ok(SourceInfo {
        width: info.width.max(0) as u32,
        height: info.height.max(0) as u32,
        fps,
        frames: info.total_frames,
        bits: ff::pix_fmt_depth(info.pix_fmt).max(8) as u32,
    })
}

/// Something a mode lacks, and the download that brings it.
#[derive(Debug, Clone, PartialEq, Default)]
struct Needs {
    components: Vec<Component>,
    /// Bytes to download; zero when no download brings what is missing.
    size: u64,
    /// An earlier download of it did not get to its end.
    started: bool,
    text: String,
    /// Where the download is saved.
    root: PathBuf,
}

impl Needs {
    fn button(&self) -> String {
        let verb = if self.started { "Continue the download" } else { "Download" };
        format!("{verb} ({})", gigabytes(self.size))
    }
}

/// What a mode that runs through ONNX Runtime still lacks.
#[derive(Debug, Clone, PartialEq, Default)]
struct Readiness {
    /// What the mode cannot run without.
    needs: Option<Needs>,
    /// TensorRT, when the mode runs and this GPU would gain from it.
    tensorrt: Option<Needs>,
    /// Which path a run started now takes, when the mode has more than one.
    path: Option<PathNote>,
}

/// A sentence about the path a run takes; `warn` when it is not the fast one.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
struct PathNote {
    text: String,
    warn: bool,
}

/// What a SeedVR2 run started now would get, given the free video memory in
/// bytes (`None` when the driver gave no answer) and whether TensorRT is
/// installed. `None` when there is nothing worth saying.
#[cfg(feature = "onnx")]
fn seedvr2_note(free: Option<u64>, tensorrt: bool) -> Option<PathNote> {
    use processors::seedvr2::{CUDA_MEMORY, TENSORRT_MEMORY};
    const CLOSE: &str = "Closing other programs that use the GPU frees memory.";
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let warn = |text: String| Some(PathNote { text, warn: true });
    match free {
        Some(free) if free < CUDA_MEMORY => warn(format!(
            "Only {:.1} GB of video memory is free now, and SeedVR2 needs about {:.0} GB: a run started now would be \
             very slow or fail. {CLOSE}",
            gib(free),
            gib(CUDA_MEMORY)
        )),
        Some(free) if tensorrt && free < TENSORRT_MEMORY => warn(format!(
            "NVIDIA TensorRT is installed, but it needs {:.0} GB of free video memory and {:.1} GB is free now. A \
             run started now takes the slower path. {CLOSE}",
            gib(TENSORRT_MEMORY),
            gib(free)
        )),
        Some(_) if tensorrt => Some(PathNote {
            text: "NVIDIA TensorRT is installed and is used by itself: runs take the faster path.".to_owned(),
            warn: false,
        }),
        None if tensorrt => warn(
            "NVIDIA TensorRT is installed, but the free video memory of this GPU could not be read, so runs take \
             the slower path."
                .to_owned(),
        ),
        _ => None,
    }
}

/// Whether the TensorRT libraries are where ONNX Runtime finds them.
fn tensorrt_installed() -> bool {
    #[cfg(feature = "onnx")]
    {
        processors::onnx::tensorrt_available(&video2x_core::config::OnnxRuntimeConfig::default())
    }
    #[cfg(not(feature = "onnx"))]
    {
        false
    }
}

/// The line below the progress bar that says what the running model uses.
fn runs_on_line(runs_on: &str, tensorrt_installed: bool) -> String {
    if runs_on.contains("TensorRT") {
        format!("Running on {runs_on}: the faster path.")
    } else if tensorrt_installed {
        format!("Running on {runs_on} without TensorRT: the slower path. The log says why.")
    } else {
        format!("Running on {runs_on}.")
    }
}

/// Whether Start has to ask before it writes to the output. `answered` is
/// what the question that is on screen for this output was about: an answer
/// only counts for that, since choices changed in the meantime can turn
/// "continue it" into "replace it".
fn must_ask(exists: bool, found: Status, answered: Option<Status>) -> bool {
    (exists || found != Status::Nothing) && answered != Some(found)
}

/// What is asked before a file that exists is written to.
fn overwrite_question(path: &Path, found: Status) -> String {
    let path = path.display();
    match found {
        Status::Ready => format!(
            "{path} is an unfinished run with these settings. Resume continues it where it stopped; Start over \
             replaces it."
        ),
        Status::Changed => format!(
            "{path} is an unfinished run that was started with other choices or another input. Overwrite replaces \
             it and the work in it is lost. To continue it, press Cancel and set the choices it was started with."
        ),
        Status::Nothing => format!("{path} already exists. Press Overwrite to replace it."),
    }
}

/// The sentence that says what has to be downloaded.
#[cfg(feature = "onnx")]
fn needs_text(titles: &[&str], size: u64, started: bool) -> String {
    let what = titles.join(" and ");
    if size == 0 {
        // Parts are missing that the download does not replace one by one.
        return format!(
            "Files of {what} are missing. docs/models.md lists what belongs in the 'onnxruntime' and 'models' folders."
        );
    }
    if started {
        format!("The download of {what} is not finished: {} to go.", gigabytes(size))
    } else {
        format!("This needs a one-time download of {}: {what}.", gigabytes(size))
    }
}

#[cfg(feature = "onnx")]
fn readiness(mode: Mode, device: u32) -> Readiness {
    use processors::{onnx, seedvr2};
    use video2x_core::download;

    if !mode.needs_onnx_runtime() {
        return Readiness::default();
    }
    let root = download::install_root();
    let mut components = Vec::new();
    if !onnx::runtime_found() || download::is_unfinished(&download::RUNTIME, &root) {
        components.push(download::RUNTIME);
    }
    if mode == Mode::SeedVr2 {
        let complete = seedvr2::locate_model(video2x_core::config::SEEDVR2_DEFAULT_MODEL)
            .is_ok_and(|dir| seedvr2::MODEL_FILES.iter().all(|name| dir.join(name).is_file()));
        if !complete {
            components.push(download::SEEDVR2);
        }
    }
    if !components.is_empty() {
        let titles: Vec<&str> = components.iter().map(|c| c.title).collect();
        let size = download::missing_size(&components, &root);
        let started = components.iter().any(|c| download::is_unfinished(c, &root));
        let text = needs_text(&titles, size, started);
        return Readiness { needs: Some(Needs { components, size, started, text, root }), ..Readiness::default() };
    }

    // TensorRT is worth offering for SeedVR2 on a GPU with the memory for it,
    // when the runtime is where downloads go (its libraries must sit beside it).
    // Once it is there, say whether a run would use it: that depends on the
    // video memory other programs leave free.
    let mut ready = Readiness::default();
    let installed = tensorrt_installed();
    if mode == Mode::SeedVr2 {
        let free = processors::gpumem::nvidia_memory(device).map(|memory| memory.free);
        ready.path = seedvr2_note(free, installed);
    }
    if mode == Mode::SeedVr2 && !installed {
        let beside_runtime = onnx::locate_runtime(None)
            .ok()
            .and_then(|library| {
                Some(library.parent()?.canonicalize().ok()? == root.join("onnxruntime").canonicalize().ok()?)
            })
            .unwrap_or(false);
        let size = download::missing_size(&[download::TENSORRT], &root);
        let started = download::is_unfinished(&download::TENSORRT, &root);
        if beside_runtime && size > 0 && (started || seedvr2::tensorrt_fits(device)) {
            let text = if started {
                format!("The download of NVIDIA TensorRT is not finished: {} to go.", gigabytes(size))
            } else {
                format!(
                    "Optional: NVIDIA TensorRT makes SeedVR2 nearly twice as fast on this GPU. It is a {} download, \
                     and the first run after it spends a few minutes preparing.",
                    gigabytes(size)
                )
            };
            ready.tensorrt = Some(Needs { components: vec![download::TENSORRT], size, started, text, root });
        }
    }
    ready
}

#[cfg(not(feature = "onnx"))]
fn readiness(mode: Mode, _device: u32) -> Readiness {
    if !mode.needs_onnx_runtime() {
        return Readiness::default();
    }
    let text = "This build does not include the ONNX processors.".to_owned();
    Readiness { needs: Some(Needs { text, ..Needs::default() }), ..Readiness::default() }
}

fn reveal(path: &Path) {
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg("/select,").arg(path).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Some(dir) = path.parent() {
        let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Files dropped on the window.
        if !self.running() {
            let dropped: Option<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone()));
            if let Some(path) = dropped {
                self.set_input(&path);
            }
        }

        if std::mem::take(&mut self.start_pending) {
            self.start(ctx, false);
        }
        self.take_screenshot(ctx);

        // Closing while a job or a download runs: stop it first, close when
        // it has ended. A stopped download keeps what has arrived.
        if ctx.input(|i| i.viewport().close_requested()) && (self.job.is_some() || self.fetch.is_some()) {
            if self.closing {
                // Asked a second time: leave now.
                video2x_core::exit::terminate(2);
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.closing = true;
            if let Some(job) = &mut self.job {
                job.stop();
            }
            if let Some(fetch) = &self.fetch {
                fetch.stop();
            }
        }

        if self.fetch.as_ref().is_some_and(Fetch::is_finished) {
            match self.fetch.take().map(Fetch::finish) {
                Some(End::Done) => log::info!("The download is installed."),
                Some(End::Stopped) => log::warn!("The download was stopped. It continues from here next time."),
                Some(End::Failed(e)) => {
                    log::error!("{e}");
                    self.fetch_error = Some(e);
                }
                None => {}
            }
            self.ready = None;
            self.problem = None;
        }

        if self.job.as_ref().is_some_and(Job::is_finished) {
            let outcome = self.job.take().map(Job::finish);
            match &outcome {
                Some(Outcome::Done { output, .. }) => log::info!("Done: {}", output.display()),
                Some(Outcome::Stopped { .. }) => log::warn!("Stopped by the user."),
                Some(Outcome::Failed(e)) => log::error!("{e}"),
                None => {}
            }
            self.outcome = outcome;
        }
        if self.closing && self.job.is_none() && self.fetch.is_none() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.running() || self.fetch.is_some() {
            ctx.request_repaint_after(Duration::from_millis(200));
        }

        egui::TopBottomPanel::bottom("log").resizable(true).show_animated(ctx, self.show_log, |ui| self.log_panel(ui));
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.main_panel(ui, ctx));
        });
    }
}

impl App {
    fn main_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let running = self.running();
        ui.add_enabled_ui(!running, |ui| {
            egui::Grid::new("form").num_columns(2).spacing([12.0, 10.0]).min_col_width(90.0).show(ui, |ui| {
                self.files_rows(ui);
                self.mode_rows(ui);
                self.size_row(ui);
                self.restore_rows(ui);
                self.encoder_row(ui);
                self.device_row(ui);
            });
        });

        ui.add_space(14.0);
        self.controls(ui, ctx);
        ui.add_space(8.0);
        self.download_progress(ui);
        self.status(ui);
    }

    /// Below the mode's description: what it still needs, with the button
    /// that downloads it.
    fn download_offer(&mut self, ui: &mut egui::Ui) {
        // While a job runs its own model fills the video memory, so what is
        // free says nothing; the line below the progress bar tells the path.
        if !self.settings.mode.needs_onnx_runtime() || self.fetch.is_some() || self.job.is_some() {
            return;
        }
        let ready = self.readiness();
        if let Some(note) = &ready.path {
            if note.warn {
                ui.colored_label(ui.visuals().warn_fg_color, &note.text);
            } else {
                ui.weak(&note.text);
            }
        }
        let required = ready.needs.is_some();
        let Some(needs) = ready.needs.or(ready.tensorrt) else { return };
        if required {
            ui.colored_label(ui.visuals().warn_fg_color, &needs.text);
        } else {
            ui.weak(&needs.text);
        }
        if let Some(error) = &self.fetch_error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
        if needs.size > 0 {
            if ui.button(needs.button()).clicked() {
                self.start_fetch(ui.ctx(), needs.components.clone());
            }
            ui.weak(format!(
                "It is saved in {}. The CUDA, cuDNN and TensorRT libraries come from NVIDIA under NVIDIA's licence terms.",
                needs.root.display()
            ));
        }
    }

    /// A running download: how far it is, and the button that stops it.
    fn download_progress(&mut self, ui: &mut egui::Ui) {
        let Some(fetch) = &self.fetch else { return };
        let (fraction, text) = fetch.view().unwrap_or((0.0, "Connecting…".to_owned()));
        ui.horizontal(|ui| {
            let stopping = fetch.is_stopping();
            let label = if stopping { "Stopping…" } else { "Stop download" };
            if ui.add_enabled(!stopping, egui::Button::new(label)).clicked() {
                fetch.stop();
            }
            ui.add(egui::ProgressBar::new(fraction).show_percentage().desired_height(22.0));
        });
        ui.label(text);
        ui.add_space(8.0);
    }

    fn files_rows(&mut self, ui: &mut egui::Ui) {
        ui.label("Input");
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 90.0).max(120.0);
            let edit = egui::TextEdit::singleline(&mut self.settings.input)
                .hint_text("Choose a video, or drop one on this window")
                .desired_width(width);
            if ui.add(edit).changed() {
                self.input_changed();
            }
            if ui.button("Browse…").clicked() {
                if let Some(path) = rfd::FileDialog::new().add_filter("Video", VIDEO_EXTENSIONS).pick_file() {
                    self.set_input(&path);
                }
            }
        });
        ui.end_row();

        ui.label("");
        match (&self.source, &self.source_error) {
            (Some(s), _) => {
                let mut text = format!("{} × {}", s.width, s.height);
                if s.fps > 0.0 {
                    text.push_str(&format!("  ·  {:.3} fps", s.fps).replace(".000", ""));
                }
                if s.frames > 0 && s.fps > 0.0 {
                    text.push_str(&format!("  ·  {}", hms((s.frames as f64 / s.fps).round() as u64)));
                }
                if s.bits > 8 {
                    text.push_str(&format!("  ·  {}-bit", s.bits));
                }
                ui.weak(text);
            }
            (None, Some(e)) => {
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            (None, None) => {
                ui.weak("No video chosen yet.");
            }
        }
        ui.end_row();

        ui.label("Save as");
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 90.0).max(120.0);
            let edit = egui::TextEdit::singleline(&mut self.settings.output).desired_width(width);
            if ui.add(edit).changed() {
                self.output_follows = self.settings.output.trim().is_empty();
                self.overwrite_pending = None;
            }
            if ui.button("Browse…").clicked() {
                let current = PathBuf::from(self.settings.output.trim());
                let mut dialog =
                    rfd::FileDialog::new().add_filter("Matroska video", &["mkv"]).add_filter("MP4 video", &["mp4"]);
                if let Some(name) = current.file_name() {
                    dialog = dialog.set_file_name(name.to_string_lossy());
                }
                if let Some(dir) = current.parent().filter(|d| d.is_dir()) {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(path) = dialog.save_file() {
                    self.settings.output = path.to_string_lossy().into_owned();
                    self.output_follows = false;
                    self.overwrite_pending = None;
                }
            }
        });
        ui.end_row();
    }

    fn mode_rows(&mut self, ui: &mut egui::Ui) {
        ui.label("What to do");
        let before = self.settings.mode;
        egui::ComboBox::from_id_salt("mode").width(420.0).selected_text(self.settings.mode.label()).show_ui(ui, |ui| {
            for mode in Mode::ALL {
                ui.selectable_value(&mut self.settings.mode, mode, mode.label());
            }
        });
        if self.settings.mode != before {
            self.settings.normalize();
            self.refresh_output();
            self.problem = None;
        }
        ui.end_row();

        ui.label("");
        ui.vertical(|ui| {
            ui.set_max_width(520.0);
            ui.weak(self.settings.mode.hint());
            self.download_offer(ui);
        });
        ui.end_row();

        if self.settings.mode == Mode::Onnx {
            ui.label("Model");
            ui.horizontal(|ui| {
                let width = (ui.available_width() - 90.0).max(120.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.onnx_model)
                        .hint_text("An .onnx file")
                        .desired_width(width),
                );
                if ui.button("Browse…").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("ONNX model", &["onnx"]).pick_file() {
                        self.settings.onnx_model = path.to_string_lossy().into_owned();
                    }
                }
            });
            ui.end_row();
        }
    }

    fn size_row(&mut self, ui: &mut egui::Ui) {
        let before = (self.settings.size_mode, self.settings.factor, self.settings.height, self.settings.multiplier);
        if self.settings.mode.is_interpolation() {
            ui.label("Frame rate");
            ui.horizontal(|ui| {
                for m in [2u32, 3, 4] {
                    ui.selectable_value(&mut self.settings.multiplier, m, format!("{m}×"));
                }
                if let Some(s) = self.source.filter(|s| s.fps > 0.0) {
                    ui.weak(format!("{:.2} to {:.2} fps", s.fps, s.fps * f64::from(self.settings.multiplier)));
                }
            });
        } else {
            ui.label("Size");
            ui.horizontal(|ui| {
                ui.radio_value(&mut self.settings.size_mode, SizeMode::Height, "Height");
                ui.add_enabled_ui(self.settings.size_mode == SizeMode::Height, |ui| {
                    egui::ComboBox::from_id_salt("height")
                        .width(70.0)
                        .selected_text(format!("{}p", self.settings.height))
                        .show_ui(ui, |ui| {
                            for h in HEIGHT_PRESETS {
                                ui.selectable_value(&mut self.settings.height, h, format!("{h}p"));
                            }
                        });
                    ui.add(egui::DragValue::new(&mut self.settings.height).range(64..=8640).suffix(" px"));
                });
                ui.add_space(12.0);
                let factors = self.settings.mode.factors();
                let by_model = factors.is_empty();
                ui.radio_value(
                    &mut self.settings.size_mode,
                    SizeMode::Factor,
                    if by_model { "As the model gives it" } else { "Scale" },
                );
                ui.add_enabled_ui(self.settings.size_mode == SizeMode::Factor, |ui| {
                    for f in factors {
                        ui.selectable_value(&mut self.settings.factor, *f, format!("{f}×"));
                    }
                });
                if let Some((w, h)) = self.output_size() {
                    ui.add_space(12.0);
                    ui.weak(format!("Output {w} × {h}"));
                }
            });
        }
        ui.end_row();
        if before != (self.settings.size_mode, self.settings.factor, self.settings.height, self.settings.multiplier) {
            self.refresh_output();
        }
    }

    /// SeedVR2: the size the model works at. Its time follows that size, so
    /// a large output is reached much sooner by restoring smaller and
    /// enlarging the result.
    fn restore_rows(&mut self, ui: &mut egui::Ui) {
        if self.settings.mode != Mode::SeedVr2 {
            return;
        }
        ui.label("Restore");
        let before = self.settings.restore_height;
        egui::ComboBox::from_id_salt("restore")
            .width(420.0)
            .selected_text(job::restore_label(self.settings.restore_height))
            .show_ui(ui, |ui| {
                for choice in job::RESTORE_CHOICES {
                    ui.selectable_value(&mut self.settings.restore_height, choice, job::restore_label(choice));
                }
            });
        if self.settings.restore_height != before {
            // Another picture: an answer to "overwrite or resume?" no longer holds.
            self.overwrite_pending = None;
        }
        ui.end_row();

        let note =
            self.output_size().and_then(|(w, h)| job::restore_note(w as u32, h as u32, self.settings.restore_height));
        if let Some(note) = note {
            ui.label("");
            ui.weak(note);
            ui.end_row();
        }
    }

    fn encoder_row(&mut self, ui: &mut egui::Ui) {
        ui.label("Encoder");
        ui.horizontal(|ui| {
            let before = self.settings.codec;
            egui::ComboBox::from_id_salt("codec").width(230.0).selected_text(self.settings.codec.label()).show_ui(ui, |ui| {
                for codec in &self.codecs {
                    ui.selectable_value(&mut self.settings.codec, *codec, codec.label());
                }
            });
            if self.settings.codec != before {
                self.settings.quality = self.settings.codec.default_quality();
                self.settings.normalize();
            }
            ui.add_space(12.0);
            ui.label("Quality");
            ui.add(egui::DragValue::new(&mut self.settings.quality).range(0..=self.settings.codec.max_quality()))
                .on_hover_text("Lower is better and bigger. 17 to 18 is visually lossless for most material.");
            ui.add_space(12.0);
            ui.add_enabled(self.settings.codec.supports_ten_bit(), egui::Checkbox::new(&mut self.settings.ten_bit, "10-bit"))
                .on_hover_text("Smoother gradients. Sources that already have more than 8 bits keep them with HEVC and AV1 either way.");
        });
        ui.end_row();
    }

    fn device_row(&mut self, ui: &mut egui::Ui) {
        if self.devices.len() < 2 {
            return;
        }
        ui.label("GPU");
        let current = self
            .devices
            .iter()
            .find(|(i, _)| *i == self.settings.device)
            .map(|(i, name)| format!("{i}: {name}"))
            .unwrap_or_else(|| self.settings.device.to_string());
        egui::ComboBox::from_id_salt("device").width(420.0).selected_text(current).show_ui(ui, |ui| {
            for (index, name) in &self.devices {
                ui.selectable_value(&mut self.settings.device, *index, format!("{index}: {name}"));
            }
        });
        ui.end_row();
    }

    fn controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            let big = egui::vec2(110.0, 32.0);
            if let Some(job) = &mut self.job {
                let stopping = job.is_stopping();
                let pause = if job.is_paused() { "Resume" } else { "Pause" };
                if ui.add_enabled(!stopping, egui::Button::new(pause).min_size(big)).clicked() {
                    job.toggle_pause();
                }
                let stop = if stopping { "Stopping…" } else { "Stop" };
                if ui.add_enabled(!stopping, egui::Button::new(stop).min_size(big)).clicked() {
                    job.stop();
                }
            } else {
                let asking = self.overwrite_pending.is_some();
                let resumable = asking && self.found == Status::Ready;
                let label = match (asking, resumable) {
                    (false, _) => "Start",
                    (true, true) => "Resume",
                    (true, false) => "Overwrite",
                };
                if ui.add(egui::Button::new(egui::RichText::new(label).strong()).min_size(big)).clicked() {
                    self.start(ctx, resumable);
                }
                if resumable && ui.add(egui::Button::new("Start over").min_size(big)).clicked() {
                    self.start(ctx, false);
                }
                if asking && ui.add(egui::Button::new("Cancel").min_size(big)).clicked() {
                    self.overwrite_pending = None;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut self.show_log, "Log");
            });
        });
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        if let Some(job) = &self.job {
            let progress = job.progress();
            let bar = match progress.fraction() {
                Some(f) => egui::ProgressBar::new(f).show_percentage(),
                None => egui::ProgressBar::new(0.0).animate(true),
            };
            ui.add(bar.desired_height(22.0));
            let mut text = progress.text();
            if job.is_stopping() {
                text = format!("Stopping after the frames in progress…  {text}");
            } else if job.is_paused() {
                text = format!("Paused.  {text}");
            } else if progress.processed == 0 {
                text = format!("Loading the model…  {}", hms(progress.elapsed.as_secs()));
            } else if progress.processed == progress.resumed {
                text = format!("Picking up the earlier run…  {text}");
            }
            ui.label(text);
            if let Some(runs_on) = job.runs_on() {
                ui.weak(runs_on_line(&runs_on, self.tensorrt_installed));
            }
            return;
        }
        if let Some(path) = &self.overwrite_pending {
            let text = overwrite_question(path, self.found);
            ui.colored_label(ui.visuals().warn_fg_color, text);
            return;
        }
        if let Some(problem) = &self.problem {
            ui.colored_label(ui.visuals().error_fg_color, problem);
            return;
        }
        match self.outcome.clone() {
            Some(Outcome::Done { progress, output }) => {
                ui.add(egui::ProgressBar::new(1.0).show_percentage().desired_height(22.0));
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Done: {} frames in {} ({:.2} fps).",
                        progress.processed,
                        hms(progress.elapsed.as_secs()),
                        progress.fps()
                    ));
                    if ui.button("Show in folder").clicked() {
                        reveal(&output);
                    }
                });
                ui.weak(output.display().to_string());
            }
            Some(Outcome::Stopped { progress, output }) => {
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Stopped after {} frames. The part that was written plays normally.",
                        progress.processed
                    ));
                    if ui.button("Show in folder").clicked() {
                        reveal(&output);
                    }
                });
            }
            Some(Outcome::Failed(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, format!("Failed: {error}"));
                if !self.show_log && ui.link("Show the log").clicked() {
                    self.show_log = true;
                }
            }
            None => {}
        }
    }

    fn log_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Log");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Clear").clicked() {
                    logbuf::clear();
                }
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(logbuf::as_text());
                }
            });
        });
        ui.separator();
        egui::ScrollArea::vertical().auto_shrink([false, false]).min_scrolled_height(140.0).stick_to_bottom(true).show(
            ui,
            |ui| {
                logbuf::with_lines(|lines| {
                    for (level, text) in lines {
                        let color = match level {
                            log::Level::Error => ui.visuals().error_fg_color,
                            log::Level::Warn => ui.visuals().warn_fg_color,
                            log::Level::Info => ui.visuals().text_color(),
                            _ => ui.visuals().weak_text_color(),
                        };
                        ui.label(egui::RichText::new(text).monospace().color(color));
                    }
                });
            },
        );
    }
}

#[cfg(all(test, feature = "onnx"))]
mod tests {
    use super::*;
    use video2x_core::download;

    #[test]
    fn what_a_mode_needs_is_put_in_words() {
        let titles = [download::RUNTIME.title, download::SEEDVR2.title];
        assert_eq!(
            needs_text(&titles, 9_806_000_000, false),
            "This needs a one-time download of 9.8 GB: ONNX Runtime with the NVIDIA CUDA libraries and the SeedVR2 \
             model."
        );
        assert_eq!(
            needs_text(&titles[1..], 6_690_503_344, true),
            "The download of the SeedVR2 model is not finished: 6.7 GB to go."
        );
        assert!(needs_text(&titles[..1], 0, false).starts_with("Files of ONNX Runtime"));

        let needs = Needs { size: 1_879_160_299, ..Needs::default() };
        assert_eq!(needs.button(), "Download (1.9 GB)");
        assert_eq!(Needs { started: true, ..needs }.button(), "Continue the download (1.9 GB)");
        // The modes that do not use ONNX Runtime need nothing.
        assert_eq!(readiness(Mode::Rife, 0), Readiness::default());
    }

    #[test]
    fn an_unfinished_run_of_another_job_is_not_called_just_a_file() {
        let path = Path::new("clip_seedvr2_2160p.mkv");
        assert!(overwrite_question(path, Status::Ready).contains("Resume continues it"));
        let changed = overwrite_question(path, Status::Changed);
        assert!(changed.contains("unfinished run") && changed.contains("is lost") && changed.contains("Cancel"));
        assert_eq!(
            overwrite_question(path, Status::Nothing),
            "clip_seedvr2_2160p.mkv already exists. Press Overwrite to replace it."
        );
    }

    #[test]
    fn an_answer_counts_only_for_the_question_that_was_shown() {
        // Nothing there: start at once.
        assert!(!must_ask(false, Status::Nothing, None));
        // A file, or what an interrupted run left (perhaps only its set-aside part): ask first.
        assert!(must_ask(true, Status::Nothing, None));
        assert!(must_ask(false, Status::Ready, None));
        assert!(must_ask(true, Status::Changed, None));
        // Answered: go ahead.
        assert!(!must_ask(true, Status::Ready, Some(Status::Ready)));
        assert!(!must_ask(true, Status::Nothing, Some(Status::Nothing)));
        // "Resume" was offered, then a choice was changed: pressing the
        // button again must not replace the unfinished file unasked.
        assert!(must_ask(true, Status::Changed, Some(Status::Ready)));
        assert!(must_ask(true, Status::Ready, Some(Status::Changed)));
    }

    #[test]
    fn the_path_a_run_takes_is_put_in_words() {
        // Enough free video memory: TensorRT is used, nothing to warn about.
        let note = seedvr2_note(Some(27 << 30), true).unwrap();
        assert!(!note.warn);
        assert_eq!(note.text, "NVIDIA TensorRT is installed and is used by itself: runs take the faster path.");
        assert!(!seedvr2_note(Some(19 << 30), true).unwrap().warn);

        // Other programs hold too much for TensorRT: say how much is free.
        let note = seedvr2_note(Some((18 << 30) + (1 << 29)), true).unwrap();
        assert!(note.warn);
        assert!(note.text.contains("needs 19 GB of free video memory and 18.5 GB is free now"), "{}", note.text);
        assert!(seedvr2_note(None, true).unwrap().warn);

        // Too little for the model at all, with or without TensorRT.
        for tensorrt in [true, false] {
            let note = seedvr2_note(Some((3 << 30) + (1 << 27)), tensorrt).unwrap();
            assert!(note.warn);
            assert!(note.text.starts_with("Only 3.1 GB of video memory is free now, and SeedVR2 needs about 17 GB"));
        }

        // Without TensorRT and with enough memory there is nothing to say.
        assert_eq!(seedvr2_note(Some(19 << 30), false), None);
        assert_eq!(seedvr2_note(None, false), None);

        assert_eq!(runs_on_line("CUDA with TensorRT", true), "Running on CUDA with TensorRT: the faster path.");
        assert_eq!(runs_on_line("CUDA", true), "Running on CUDA without TensorRT: the slower path. The log says why.");
        assert_eq!(runs_on_line("CUDA", false), "Running on CUDA.");
    }
}
