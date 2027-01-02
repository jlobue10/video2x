//! What the window's controls mean: the choices a user makes and the
//! processing and encoding configuration they stand for. No UI code here.

use std::path::{Path, PathBuf};

use video2x_core::config::{
    seedvr2_restore_size, ColorFix, OnnxRuntimeConfig, SEEDVR2_DEFAULT_CLIP, SEEDVR2_DEFAULT_MODEL,
    SEEDVR2_DEFAULT_OVERLAP,
};
use video2x_core::{EncoderConfig, Processor, ProcessorConfig};

/// What to do with the video, in the user's terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    SeedVr2,
    RealEsrganGeneral,
    RealEsrganAnime,
    RealCugan,
    Anime4k,
    Rife,
    Onnx,
}

impl Mode {
    pub const ALL: [Mode; 7] = [
        Mode::SeedVr2,
        Mode::RealEsrganGeneral,
        Mode::RealEsrganAnime,
        Mode::RealCugan,
        Mode::Anime4k,
        Mode::Rife,
        Mode::Onnx,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Mode::SeedVr2 => "Real-world footage, best quality (SeedVR2)",
            Mode::RealEsrganGeneral => "Real-world footage, fast (Real-ESRGAN)",
            Mode::RealEsrganAnime => "Animation (Real-ESRGAN)",
            Mode::RealCugan => "Animation (Real-CUGAN)",
            Mode::Anime4k => "Animation, real time (Anime4K)",
            Mode::Rife => "Smoother motion: more frames per second (RIFE)",
            Mode::Onnx => "Custom ONNX model",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Mode::SeedVr2 => {
                "Rebuilds believable detail in faces, skin and texture. Slow: well under one frame per second, \
                 and it needs an NVIDIA GPU with about 20 GB of free video memory."
            }
            Mode::RealEsrganGeneral => "Sharp and fast, but faces and skin can look smooth and waxy.",
            Mode::RealEsrganAnime => "Fast, clean lines for animation.",
            Mode::RealCugan => "Careful restoration for animation; slower than Real-ESRGAN.",
            Mode::Anime4k => "A shader, not a neural network: the fastest choice for animation.",
            Mode::Rife => "Creates new frames between the existing ones. The picture size stays the same.",
            Mode::Onnx => "Any single-image upscaling model in ONNX format. Needs ONNX Runtime.",
        }
    }

    /// Short name used in suggested output file names.
    pub fn tag(self) -> &'static str {
        match self {
            Mode::SeedVr2 => "seedvr2",
            Mode::RealEsrganGeneral | Mode::RealEsrganAnime => "realesrgan",
            Mode::RealCugan => "realcugan",
            Mode::Anime4k => "anime4k",
            Mode::Rife => "rife",
            Mode::Onnx => "onnx",
        }
    }

    /// The scale factors offered in the window for this mode.
    pub fn factors(self) -> &'static [u32] {
        match self {
            Mode::SeedVr2 | Mode::Anime4k => &[1, 2, 3, 4],
            Mode::RealEsrganGeneral => &[4],
            Mode::RealEsrganAnime | Mode::RealCugan => &[2, 3, 4],
            // Interpolation keeps the size; an ONNX model has its own factor.
            Mode::Rife | Mode::Onnx => &[],
        }
    }

    pub fn is_interpolation(self) -> bool {
        self == Mode::Rife
    }

    /// True for the modes that run through ONNX Runtime.
    pub fn needs_onnx_runtime(self) -> bool {
        matches!(self, Mode::SeedVr2 | Mode::Onnx)
    }
}

/// How the output size is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeMode {
    /// A multiple of the source size.
    Factor,
    /// A fixed height; the width keeps the source's shape.
    Height,
}

pub const HEIGHT_PRESETS: [u32; 5] = [720, 1080, 1440, 2160, 4320];

/// The heights SeedVR2 can be told to restore at before the picture is
/// enlarged to the output size; `None` restores at the output size.
pub const RESTORE_CHOICES: [Option<u32>; 3] = [None, Some(1080), Some(720)];

pub fn restore_label(choice: Option<u32>) -> String {
    match choice {
        None => "At the output size (slowest, most detail)".to_owned(),
        Some(h) => format!("At {h}p, then enlarged (faster)"),
    }
}

/// What a restore height does for an output of `out_w` x `out_h`, in words.
pub fn restore_note(out_w: u32, out_h: u32, choice: Option<u32>) -> Option<String> {
    choice?;
    let (w, h) = seedvr2_restore_size(out_w, out_h, choice);
    if (w, h) == (out_w, out_h) {
        return Some("The output is not taller than that, so it is restored at its own size.".to_owned());
    }
    let gain = (f64::from(out_w) * f64::from(out_h)) / (f64::from(w) * f64::from(h));
    Some(format!("SeedVR2 works at {w} × {h}, then the picture is enlarged: about {gain:.1} times as fast."))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
    Av1,
    H264Nvenc,
    HevcNvenc,
}

impl Codec {
    pub const ALL: [Codec; 5] = [Codec::H264, Codec::Hevc, Codec::Av1, Codec::H264Nvenc, Codec::HevcNvenc];

    /// FFmpeg encoder name.
    pub fn name(self) -> &'static str {
        match self {
            Codec::H264 => "libx264",
            Codec::Hevc => "libx265",
            Codec::Av1 => "libsvtav1",
            Codec::H264Nvenc => "h264_nvenc",
            Codec::HevcNvenc => "hevc_nvenc",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Codec::H264 => "H.264 (plays everywhere)",
            Codec::Hevc => "HEVC / H.265 (smaller files)",
            Codec::Av1 => "AV1 (smallest files, slow)",
            Codec::H264Nvenc => "H.264, NVIDIA encoder (fast)",
            Codec::HevcNvenc => "HEVC, NVIDIA encoder (fast)",
        }
    }

    /// Quality value used when the user has not chosen one. Lower is better.
    pub fn default_quality(self) -> u32 {
        match self {
            Codec::H264 => 17,
            Codec::Hevc | Codec::H264Nvenc | Codec::HevcNvenc => 18,
            Codec::Av1 => 24,
        }
    }

    /// Highest (worst) quality value the encoder takes.
    pub fn max_quality(self) -> u32 {
        match self {
            Codec::Av1 => 63,
            _ => 51,
        }
    }

    pub fn supports_ten_bit(self) -> bool {
        matches!(self, Codec::Hevc | Codec::Av1 | Codec::HevcNvenc)
    }

    fn ten_bit_format(self) -> &'static str {
        match self {
            Codec::HevcNvenc => "p010le",
            _ => "yuv420p10le",
        }
    }

    /// Encoder options for a quality value.
    fn quality_options(self, quality: u32) -> Vec<(String, String)> {
        let q = quality.min(self.max_quality()).to_string();
        let pairs: Vec<(&str, String)> = match self {
            Codec::H264 | Codec::Hevc | Codec::Av1 => vec![("crf", q)],
            Codec::H264Nvenc | Codec::HevcNvenc => {
                vec![("preset", "p7".into()), ("rc", "constqp".into()), ("qp", q)]
            }
        };
        pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
    }
}

/// What is known about the chosen input file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceInfo {
    pub width: u32,
    pub height: u32,
    /// Frames per second; 0 when unknown.
    pub fps: f64,
    /// Frame count; 0 when unknown.
    pub frames: i64,
    /// Bits per sample of the decoded picture.
    pub bits: u32,
}

/// Everything the window lets the user choose.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub input: String,
    pub output: String,
    pub mode: Mode,
    pub size_mode: SizeMode,
    pub factor: u32,
    pub height: u32,
    pub multiplier: u32,
    pub onnx_model: String,
    /// SeedVR2: the height it restores at before the picture is enlarged.
    pub restore_height: Option<u32>,
    pub codec: Codec,
    pub quality: u32,
    pub ten_bit: bool,
    pub device: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            input: String::new(),
            output: String::new(),
            mode: Mode::SeedVr2,
            size_mode: SizeMode::Height,
            factor: 2,
            height: 1080,
            multiplier: 2,
            onnx_model: String::new(),
            restore_height: None,
            codec: Codec::H264,
            quality: Codec::H264.default_quality(),
            ten_bit: false,
            device: 0,
        }
    }
}

/// The smallest of `allowed` that reaches `target` from `source`, or the
/// largest when none does.
pub fn pick_factor(source: u32, target: u32, allowed: &[u32]) -> u32 {
    let mut sorted = allowed.to_vec();
    sorted.sort_unstable();
    sorted
        .iter()
        .copied()
        .find(|f| u64::from(source) * u64::from(*f) >= u64::from(target))
        .or(sorted.last().copied())
        .unwrap_or(1)
}

impl Settings {
    /// Bring the choices in line after the mode changed.
    pub fn normalize(&mut self) {
        let factors = self.mode.factors();
        if factors.is_empty() {
            // ONNX models bring their own factor: "factor" there means "as the model gives it".
        } else if !factors.contains(&self.factor) {
            self.factor = if factors.contains(&2) { 2 } else { factors[0] };
        }
        if !self.codec.supports_ten_bit() {
            self.ten_bit = false;
        }
        self.quality = self.quality.min(self.codec.max_quality());
        self.height = self.height.clamp(64, 8640);
        self.multiplier = self.multiplier.clamp(2, 8);
    }

    /// The processing configuration these choices stand for. `source` is
    /// needed where the model's factor depends on the size of the input.
    pub fn processor_config(&self, source: Option<&SourceInfo>) -> Result<ProcessorConfig, String> {
        let height = (self.size_mode == SizeMode::Height).then_some(self.height);
        // For models with fixed factors and a wanted height: the smallest
        // factor that reaches it; the pipeline resizes the rest of the way.
        let factor_for = |allowed: &[u32]| match (height, source) {
            (Some(h), Some(s)) => pick_factor(s.height, h, allowed),
            (Some(_), None) => allowed.iter().copied().max().unwrap_or(1),
            (None, _) => self.factor,
        };
        let mut width = None;
        let mut out_height = height;

        let processor = match self.mode {
            Mode::SeedVr2 => Processor::SeedVr2 {
                model: SEEDVR2_DEFAULT_MODEL.into(),
                scale: self.factor.max(1),
                seed: 666,
                clip_frames: SEEDVR2_DEFAULT_CLIP,
                clip_overlap: SEEDVR2_DEFAULT_OVERLAP,
                color_fix: ColorFix::Wavelet,
            },
            Mode::RealEsrganGeneral => {
                Processor::RealEsrgan { model: "realesrgan-plus".into(), scale: 4, noise_level: -1, tta: false }
            }
            Mode::RealEsrganAnime => Processor::RealEsrgan {
                model: "realesr-animevideov3".into(),
                scale: factor_for(Mode::RealEsrganAnime.factors()),
                noise_level: -1,
                tta: false,
            },
            Mode::RealCugan => Processor::RealCugan {
                model: "models-se".into(),
                scale: factor_for(Mode::RealCugan.factors()),
                noise_level: -1,
                threads: 1,
                syncgap: 3,
                tta: false,
            },
            Mode::Anime4k => {
                if height.is_none() {
                    // The shader pipeline works at a fixed output size.
                    let s = source.ok_or("Choose an input video first.")?;
                    width = Some(s.width * self.factor);
                    out_height = Some(s.height * self.factor);
                }
                Processor::Libplacebo { shader: "anime4k-v4-a".into() }
            }
            Mode::Rife => {
                out_height = None;
                Processor::Rife {
                    model: "rife-v4.26".into(),
                    multiplier: self.multiplier,
                    scene_threshold: 100.0,
                    uhd: false,
                    tta: false,
                    tta_temporal: false,
                    threads: 1,
                }
            }
            Mode::Onnx => {
                if self.onnx_model.trim().is_empty() {
                    return Err("Choose an ONNX model file.".into());
                }
                Processor::Onnx { model: self.onnx_model.trim().to_owned(), scale: None }
            }
        };

        let config = ProcessorConfig {
            processor,
            width,
            height: out_height,
            device_index: self.device,
            tile_size: None,
            restore_height: if self.mode == Mode::SeedVr2 { self.restore_height } else { None },
            auto_clip: self.mode == Mode::SeedVr2,
            onnx: OnnxRuntimeConfig::default(),
        };
        config.validate().map_err(|e| e.to_string())?;
        Ok(config)
    }

    pub fn encoder_config(&self) -> EncoderConfig {
        EncoderConfig {
            codec: self.codec.name().into(),
            pix_fmt: (self.ten_bit && self.codec.supports_ten_bit()).then(|| self.codec.ten_bit_format().to_owned()),
            extra_opts: self.codec.quality_options(self.quality),
            ..EncoderConfig::default()
        }
    }

    /// Check the file choices. Returns the input and output paths.
    pub fn paths(&self) -> Result<(PathBuf, PathBuf), String> {
        let input = PathBuf::from(self.input.trim());
        let output = PathBuf::from(self.output.trim());
        if self.input.trim().is_empty() {
            return Err("Choose an input video.".into());
        }
        if !input.is_file() {
            return Err(format!("The input file does not exist: {}", input.display()));
        }
        if self.output.trim().is_empty() {
            return Err("Choose where to save the result.".into());
        }
        if same_file(&input, &output) {
            return Err("The output must be a different file from the input.".into());
        }
        if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
            if !dir.is_dir() {
                return Err(format!("The output folder does not exist: {}", dir.display()));
            }
        }
        Ok((input, output))
    }

    /// The command line that does the same thing, for the log.
    pub fn command_line(&self, source: Option<&SourceInfo>) -> Result<String, String> {
        let cfg = self.processor_config(source)?;
        let mut args: Vec<String> = vec!["video2x".into(), "-i".into(), quote(self.input.trim())];
        args.extend(["-o".into(), quote(self.output.trim()), "-p".into(), cfg.processor.name().into()]);
        match &cfg.processor {
            Processor::SeedVr2 { scale, .. } => {
                if cfg.height.is_none() {
                    args.extend(["-s".into(), scale.to_string()]);
                }
                if let Some(h) = cfg.restore_height {
                    args.extend(["--seedvr2-restore-height".into(), h.to_string()]);
                }
            }
            Processor::RealEsrgan { model, scale, .. } => {
                args.extend(["-s".into(), scale.to_string(), "--realesrgan-model".into(), model.clone()]);
            }
            Processor::RealCugan { model, scale, .. } => {
                args.extend(["-s".into(), scale.to_string(), "--realcugan-model".into(), model.clone()]);
            }
            Processor::Libplacebo { shader } => args.extend(["--libplacebo-shader".into(), shader.clone()]),
            Processor::Rife { model, multiplier, .. } => {
                args.extend(["-m".into(), multiplier.to_string(), "--rife-model".into(), model.clone()]);
            }
            Processor::Onnx { model, .. } => args.extend(["--onnx-model".into(), quote(model)]),
        }
        if let Some(w) = cfg.width {
            args.extend(["-w".into(), w.to_string()]);
        }
        if let Some(h) = cfg.height {
            args.extend(["-h".into(), h.to_string()]);
        }
        if cfg.device_index != 0 {
            args.extend(["-d".into(), cfg.device_index.to_string()]);
        }
        let enc = self.encoder_config();
        args.extend(["-c".into(), enc.codec.clone()]);
        if let Some(fmt) = &enc.pix_fmt {
            args.extend(["--pix-fmt".into(), fmt.clone()]);
        }
        for (k, v) in &enc.extra_opts {
            args.extend(["-e".into(), format!("{k}={v}")]);
        }
        Ok(args.join(" "))
    }
}

fn quote(s: &str) -> String {
    if s.contains([' ', '(', ')', '&']) {
        format!("\"{s}\"")
    } else {
        s.to_owned()
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        // The output usually does not exist yet; compare as written.
        _ => a == b,
    }
}

/// A name for the result beside the input: `<name>_<what>.mkv`. MKV because it
/// holds every audio and subtitle format the input may have.
pub fn suggested_output(input: &Path, settings: &Settings) -> PathBuf {
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
    let what = match settings.mode {
        Mode::Rife => format!("{}_{}x", settings.mode.tag(), settings.multiplier),
        _ if settings.size_mode == SizeMode::Height => format!("{}_{}p", settings.mode.tag(), settings.height),
        Mode::Onnx => settings.mode.tag().to_owned(),
        _ => format!("{}_{}x", settings.mode.tag(), settings.factor),
    };
    input.with_file_name(format!("{stem}_{what}.mkv"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SD: SourceInfo = SourceInfo { width: 854, height: 480, fps: 24.0, frames: 240, bits: 8 };

    fn settings(mode: Mode) -> Settings {
        let mut s = Settings { mode, input: "in.mp4".into(), output: "out.mkv".into(), ..Settings::default() };
        s.normalize();
        s
    }

    #[test]
    fn factor_reaches_the_wanted_height() {
        assert_eq!(pick_factor(480, 1080, &[2, 3, 4]), 3);
        assert_eq!(pick_factor(480, 960, &[2, 3, 4]), 2);
        assert_eq!(pick_factor(1080, 1080, &[2, 3, 4]), 2);
        assert_eq!(pick_factor(240, 2160, &[2, 3, 4]), 4, "nothing reaches it: the largest");
        assert_eq!(pick_factor(480, 1080, &[4]), 4);
        assert_eq!(pick_factor(480, 1080, &[]), 1);
    }

    #[test]
    fn every_mode_gives_a_valid_configuration() {
        for mode in Mode::ALL {
            for size_mode in [SizeMode::Height, SizeMode::Factor] {
                let mut s = settings(mode);
                s.size_mode = size_mode;
                s.onnx_model = "model.onnx".into();
                let cfg = s.processor_config(Some(&SD)).unwrap_or_else(|e| panic!("{mode:?} {size_mode:?}: {e}"));
                assert!(s.command_line(Some(&SD)).unwrap().contains(cfg.processor.name()));
                let without = s.processor_config(None);
                assert_eq!(
                    without.is_err(),
                    mode == Mode::Anime4k && size_mode == SizeMode::Factor,
                    "{mode:?} {size_mode:?} without a source: {without:?}"
                );
            }
        }
    }

    #[test]
    fn sizes_follow_the_choices() {
        // SeedVR2 to a height: the height alone; the width follows the source.
        let cfg = settings(Mode::SeedVr2).processor_config(Some(&SD)).unwrap();
        assert_eq!((cfg.width, cfg.height), (None, Some(1080)));

        // Anime model to 1080p from 480p: 3x, then resized to the height.
        let cfg = settings(Mode::RealEsrganAnime).processor_config(Some(&SD)).unwrap();
        assert!(matches!(cfg.processor, Processor::RealEsrgan { scale: 3, .. }));
        assert_eq!(cfg.height, Some(1080));

        // By factor: no final resize.
        let mut s = settings(Mode::RealCugan);
        s.size_mode = SizeMode::Factor;
        s.factor = 4;
        let cfg = s.processor_config(Some(&SD)).unwrap();
        assert!(matches!(cfg.processor, Processor::RealCugan { scale: 4, .. }));
        assert_eq!((cfg.width, cfg.height), (None, None));

        // The shader needs a size, so a factor is turned into one.
        let mut s = settings(Mode::Anime4k);
        s.size_mode = SizeMode::Factor;
        s.factor = 2;
        let cfg = s.processor_config(Some(&SD)).unwrap();
        assert_eq!((cfg.width, cfg.height), (Some(1708), Some(960)));

        // Interpolation never resizes.
        let cfg = settings(Mode::Rife).processor_config(Some(&SD)).unwrap();
        assert_eq!((cfg.width, cfg.height), (None, None));

        // The general Real-ESRGAN model only has 4x.
        let mut s = settings(Mode::RealEsrganGeneral);
        assert_eq!(s.factor, 4);
        s.size_mode = SizeMode::Factor;
        assert!(matches!(s.processor_config(None).unwrap().processor, Processor::RealEsrgan { scale: 4, .. }));
    }

    #[test]
    fn the_restore_height_goes_to_seedvr2_only() {
        let mut s = settings(Mode::SeedVr2);
        s.input = "in.mp4".into();
        s.height = 2160;
        assert_eq!(s.processor_config(Some(&SD)).unwrap().restore_height, None);
        assert!(!s.command_line(Some(&SD)).unwrap().contains("restore"));
        s.restore_height = Some(1080);
        assert_eq!(s.processor_config(Some(&SD)).unwrap().restore_height, Some(1080));
        assert!(s.command_line(Some(&SD)).unwrap().contains("-p seedvr2 --seedvr2-restore-height 1080 -h 2160"));
        // The choice stays when another mode is looked at, without reaching it.
        s.mode = Mode::RealEsrganGeneral;
        s.normalize();
        assert_eq!(s.processor_config(Some(&SD)).unwrap().restore_height, None);
        assert!(!s.command_line(Some(&SD)).unwrap().contains("restore"));
    }

    #[test]
    fn seedvr2_may_choose_its_clip_length() {
        let mut s = settings(Mode::SeedVr2);
        s.input = "in.mp4".into();
        s.height = 1080;
        // The window has no clip length to set, and neither has its command line.
        assert!(s.processor_config(Some(&SD)).unwrap().auto_clip);
        assert!(!s.command_line(Some(&SD)).unwrap().contains("seedvr2-clip"));
        s.mode = Mode::RealEsrganGeneral;
        s.normalize();
        assert!(!s.processor_config(Some(&SD)).unwrap().auto_clip);
    }

    #[test]
    fn what_a_restore_height_does_is_put_in_words() {
        assert_eq!(restore_note(2880, 2160, None), None);
        assert_eq!(
            restore_note(2880, 2160, Some(1080)).unwrap(),
            "SeedVR2 works at 1440 × 1080, then the picture is enlarged: about 4.0 times as fast."
        );
        assert_eq!(
            restore_note(3840, 2160, Some(720)).unwrap(),
            "SeedVR2 works at 1280 × 720, then the picture is enlarged: about 9.0 times as fast."
        );
        assert!(restore_note(1440, 1080, Some(1080)).unwrap().contains("restored at its own size"));
        assert_eq!(restore_label(None), "At the output size (slowest, most detail)");
        assert_eq!(restore_label(Some(720)), "At 720p, then enlarged (faster)");
    }

    #[test]
    fn onnx_needs_a_model() {
        let mut s = settings(Mode::Onnx);
        assert!(s.processor_config(Some(&SD)).is_err());
        s.onnx_model = " C:/models/x.onnx ".into();
        let cfg = s.processor_config(Some(&SD)).unwrap();
        assert!(matches!(cfg.processor, Processor::Onnx { ref model, scale: None } if model == "C:/models/x.onnx"));
    }

    #[test]
    fn encoder_choices() {
        let mut s = settings(Mode::SeedVr2);
        let enc = s.encoder_config();
        assert_eq!(enc.codec, "libx264");
        assert_eq!(enc.extra_opts, vec![("crf".to_owned(), "17".to_owned())]);
        assert_eq!(enc.pix_fmt, None);

        // Ten bits only where the codec has it.
        s.ten_bit = true;
        assert_eq!(s.encoder_config().pix_fmt, None);
        s.codec = Codec::HevcNvenc;
        s.quality = 20;
        let enc = s.encoder_config();
        assert_eq!(enc.pix_fmt.as_deref(), Some("p010le"));
        assert!(enc.extra_opts.contains(&("qp".to_owned(), "20".to_owned())));
        assert!(enc.extra_opts.contains(&("rc".to_owned(), "constqp".to_owned())));

        // Switching to a codec without ten bits clears the choice.
        s.codec = Codec::H264;
        s.quality = 60;
        s.normalize();
        assert!(!s.ten_bit);
        assert_eq!(s.quality, 51);
    }

    #[test]
    fn output_names() {
        let input = Path::new("clips").join("holiday 2004.avi");
        let mut s = settings(Mode::SeedVr2);
        assert_eq!(suggested_output(&input, &s), Path::new("clips").join("holiday 2004_seedvr2_1080p.mkv"));
        s.size_mode = SizeMode::Factor;
        assert_eq!(suggested_output(&input, &s), Path::new("clips").join("holiday 2004_seedvr2_2x.mkv"));
        let s = settings(Mode::Rife);
        assert_eq!(suggested_output(&input, &s), Path::new("clips").join("holiday 2004_rife_2x.mkv"));
        // Never the input itself.
        let s = settings(Mode::Onnx);
        assert_ne!(suggested_output(Path::new("a_onnx_1080p.mkv"), &s), Path::new("a_onnx_1080p.mkv"));
    }

    #[test]
    fn command_line_matches_the_choices() {
        let mut s = settings(Mode::RealEsrganAnime);
        s.input = "my clip.mp4".into();
        s.device = 1;
        let line = s.command_line(Some(&SD)).unwrap();
        assert_eq!(
            line,
            "video2x -i \"my clip.mp4\" -o out.mkv -p realesrgan -s 3 --realesrgan-model realesr-animevideov3 \
             -h 1080 -d 1 -c libx264 -e crf=17"
        );
    }

    #[test]
    fn file_checks() {
        let s = settings(Mode::Rife);
        assert!(s.paths().unwrap_err().contains("does not exist"));
        let mut s = settings(Mode::Rife);
        s.input.clear();
        assert!(s.paths().unwrap_err().contains("input"));
        // A real file as input, itself as output.
        let me = std::env::current_exe().unwrap();
        let mut s = settings(Mode::Rife);
        s.input = me.to_string_lossy().into_owned();
        s.output = s.input.clone();
        assert!(s.paths().unwrap_err().contains("different file"));
        s.output = me.with_file_name("result.mkv").to_string_lossy().into_owned();
        assert!(s.paths().is_ok());
        s.output = me.with_file_name("no such folder").join("result.mkv").to_string_lossy().into_owned();
        assert!(s.paths().unwrap_err().contains("folder"));
    }
}
