//! Processing and encoding configuration, plus the pure rules that map a
//! configuration to model files and tile sizes.

use std::path::PathBuf;

use crate::error::{Error, Result};

pub const REALESRGAN_MODELS: &[&str] =
    &["realesr-animevideov3", "realesrgan-plus-anime", "realesrgan-plus", "realesr-generalv3"];
pub const REALCUGAN_MODELS: &[&str] = &["models-nose", "models-pro", "models-se"];
pub const RIFE_MODELS: &[&str] = &[
    "rife",
    "rife-HD",
    "rife-UHD",
    "rife-anime",
    "rife-v2",
    "rife-v2.3",
    "rife-v2.4",
    "rife-v3.0",
    "rife-v3.1",
    "rife-v4",
    "rife-v4.6",
    "rife-v4.25",
    "rife-v4.25-lite",
    "rife-v4.26",
];
pub const ANIME4K_SHADERS: &[&str] = &[
    "anime4k-v4-a",
    "anime4k-v4-a+a",
    "anime4k-v4-b",
    "anime4k-v4-b+b",
    "anime4k-v4-c",
    "anime4k-v4-c+a",
    "anime4k-v4.1-gan",
];

/// Where ONNX models run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnnxProvider {
    /// The fastest provider the installed ONNX Runtime offers: CUDA, then
    /// DirectML, then the CPU.
    #[default]
    Auto,
    /// NVIDIA TensorRT (builds and caches an engine on first use).
    TensorRt,
    /// NVIDIA CUDA.
    Cuda,
    /// DirectML (any DirectX 12 GPU on Windows).
    DirectMl,
    Cpu,
}

impl OnnxProvider {
    pub fn name(self) -> &'static str {
        match self {
            OnnxProvider::Auto => "auto",
            OnnxProvider::TensorRt => "tensorrt",
            OnnxProvider::Cuda => "cuda",
            OnnxProvider::DirectMl => "directml",
            OnnxProvider::Cpu => "cpu",
        }
    }
}

/// ONNX Runtime settings shared by the ONNX-based processors.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OnnxRuntimeConfig {
    /// The ONNX Runtime shared library, or the folder that holds it. `None`
    /// looks in `VIDEO2X_ONNXRUNTIME` and the `onnxruntime` resource folder.
    pub library: Option<PathBuf>,
    pub provider: OnnxProvider,
}

/// How SeedVR2 output colours are matched to the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorFix {
    /// Keep the model's detail and take the low frequencies (overall colour
    /// and brightness) from the source.
    #[default]
    Wavelet,
    /// Use the model's colours as they are.
    None,
}

/// Default clip length for SeedVR2 (frames; must be 4n + 1).
pub const SEEDVR2_DEFAULT_CLIP: u32 = 21;
/// Default number of frames shared by consecutive SeedVR2 clips.
pub const SEEDVR2_DEFAULT_OVERLAP: u32 = 4;
/// Folder name of the default SeedVR2 model under `models/`.
pub const SEEDVR2_DEFAULT_MODEL: &str = "seedvr2-3b-fp16";
/// The scaling factors SeedVR2 takes. The factor only counts when no output
/// size is given.
pub const SEEDVR2_SCALES: std::ops::RangeInclusive<u32> = 1..=8;

/// Which processor to run and its settings.
#[derive(Debug, Clone, PartialEq)]
pub enum Processor {
    /// GLSL shader (Anime4K by default) through FFmpeg's libplacebo filter.
    Libplacebo {
        shader: String,
    },
    RealEsrgan {
        model: String,
        scale: u32,
        noise_level: i32,
        tta: bool,
    },
    RealCugan {
        model: String,
        scale: u32,
        noise_level: i32,
        threads: u32,
        syncgap: u32,
        tta: bool,
    },
    /// Frame interpolation.
    Rife {
        model: String,
        multiplier: u32,
        /// Percent frame difference above which a scene change is assumed (100 disables).
        scene_threshold: f32,
        uhd: bool,
        tta: bool,
        tta_temporal: bool,
        threads: u32,
    },
    /// A single-image upscaling / restoration model in ONNX format.
    Onnx {
        /// Path to the `.onnx` file, or a name looked up as `models/onnx/<name>.onnx`.
        model: String,
        /// The model's scale factor; `None` measures it.
        scale: Option<u32>,
    },
    /// SeedVR2 one-step diffusion video restoration (ONNX graphs).
    SeedVr2 {
        /// Folder with the model's ONNX graphs, or a name under `models/`.
        model: String,
        /// Scale factor used when no output size is given.
        scale: u32,
        seed: u64,
        /// Frames restored together (4n + 1). Longer clips are steadier over
        /// time and need more memory.
        clip_frames: u32,
        /// Frames shared and cross-faded between consecutive clips.
        clip_overlap: u32,
        color_fix: ColorFix,
    },
}

impl Processor {
    pub fn name(&self) -> &'static str {
        match self {
            Processor::Libplacebo { .. } => "libplacebo",
            Processor::RealEsrgan { .. } => "realesrgan",
            Processor::RealCugan { .. } => "realcugan",
            Processor::Rife { .. } => "rife",
            Processor::Onnx { .. } => "onnx",
            Processor::SeedVr2 { .. } => "seedvr2",
        }
    }

    /// Frame rate multiplier (1 for everything but interpolation).
    pub fn frame_multiplier(&self) -> u32 {
        match self {
            Processor::Rife { multiplier, .. } => *multiplier,
            _ => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProcessorConfig {
    pub processor: Processor,
    /// Output width. libplacebo needs a width or a height; for the AI upscalers
    /// it is an optional final resize. When only one of the two is given, the
    /// other follows the shape of the source.
    pub width: Option<u32>,
    /// Output height; see `width`.
    pub height: Option<u32>,
    /// Vulkan device (GPU) index.
    pub device_index: u32,
    /// Tile size override; `None` picks one (from free VRAM where it can be read).
    pub tile_size: Option<u32>,
    /// SeedVR2 only: the model restores at no more than this height, and a
    /// larger output is reached by enlarging its result. `None` restores at
    /// the output size. The time a run takes follows the restored area.
    pub restore_height: Option<u32>,
    /// SeedVR2 only: the clip length in the processor is the default and not
    /// the user's choice, so longer clips are taken where the video memory
    /// allows them. (Longer clips spend less on the frames neighbours share.)
    pub auto_clip: bool,
    /// ONNX Runtime settings (ONNX and SeedVR2 processors).
    pub onnx: OnnxRuntimeConfig,
}

/// The smallest height SeedVR2 restores at.
pub const SEEDVR2_MIN_SIDE: u32 = 64;

/// The size SeedVR2 restores at for an output of `out_w` x `out_h`: the
/// output size, or the same shape at `restore_height` when the output is
/// taller than that. Sides are even.
pub fn seedvr2_restore_size(out_w: u32, out_h: u32, restore_height: Option<u32>) -> (u32, u32) {
    let Some(cap) = restore_height else { return (out_w, out_h) };
    let height = (cap.max(SEEDVR2_MIN_SIDE) / 2) * 2;
    if out_h <= height || out_h == 0 {
        return (out_w, out_h);
    }
    let exact = u64::from(out_w) * u64::from(height) * 2 / u64::from(out_h);
    let width = (((exact + 2) / 4) * 2).max(u64::from(SEEDVR2_MIN_SIDE)) as u32;
    (width.min(out_w), height)
}

impl ProcessorConfig {
    /// Check everything that can be checked without touching files or the GPU.
    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(Error::Config(msg));
        if self.width == Some(0) || self.height == Some(0) {
            return bad("Output width and height must be at least 1.".into());
        }
        if let Some(t) = self.tile_size {
            if t != 0 && t < 32 {
                return bad("Tile size must be 0 (no tiling) or at least 32.".into());
            }
        }
        if let Some(h) = self.restore_height {
            if !matches!(self.processor, Processor::SeedVr2 { .. }) {
                return bad("A restore height can only be set for SeedVR2.".into());
            }
            if h < SEEDVR2_MIN_SIDE {
                return bad(format!("The SeedVR2 restore height must be at least {SEEDVR2_MIN_SIDE}."));
            }
        }
        match &self.processor {
            Processor::Libplacebo { shader } => {
                if shader.is_empty() {
                    return bad("Shader name/path must be set for libplacebo.".into());
                }
                if self.width.is_none() && self.height.is_none() {
                    return bad("An output width or height must be set for libplacebo.".into());
                }
            }
            Processor::RealEsrgan { model, scale, noise_level, .. } => {
                if !REALESRGAN_MODELS.contains(&model.as_str()) {
                    return bad(format!(
                        "Unknown Real-ESRGAN model '{model}'; must be one of: {}",
                        REALESRGAN_MODELS.join(", ")
                    ));
                }
                if !(2..=4).contains(scale) {
                    return bad("Scaling factor must be set to 2, 3, or 4 for Real-ESRGAN.".into());
                }
                if model != "realesr-animevideov3" && *scale != 4 {
                    return bad(format!("Real-ESRGAN model '{model}' only supports a scaling factor of 4."));
                }
                if !(-1..=1).contains(noise_level) {
                    return bad("Noise level must be 0 or 1 for Real-ESRGAN.".into());
                }
            }
            Processor::RealCugan { model, scale, noise_level, threads, syncgap, .. } => {
                if !REALCUGAN_MODELS.contains(&model.as_str()) {
                    return bad(format!(
                        "Unknown Real-CUGAN model '{model}'; must be one of: {}",
                        REALCUGAN_MODELS.join(", ")
                    ));
                }
                if !(2..=4).contains(scale) {
                    return bad("Scaling factor must be set to 2, 3, or 4 for Real-CUGAN.".into());
                }
                if !(-1..=3).contains(noise_level) {
                    return bad("Noise level must be set to -1, 0, 1, 2, or 3 for Real-CUGAN.".into());
                }
                if *threads < 1 {
                    return bad("Number of threads must be at least 1 for Real-CUGAN.".into());
                }
                if *syncgap > 3 {
                    return bad("Sync gap mode must be set to 0, 1, 2, or 3 for Real-CUGAN.".into());
                }
            }
            Processor::Rife { model, multiplier, scene_threshold, threads, .. } => {
                if !RIFE_MODELS.contains(&model.as_str()) {
                    return bad(format!("Unknown RIFE model '{model}'; must be one of: {}", RIFE_MODELS.join(", ")));
                }
                if *multiplier < 2 {
                    return bad("Frame rate multiplier must be set to at least 2 for RIFE.".into());
                }
                if !(0.0..=100.0).contains(scene_threshold) {
                    return bad("Scene detection threshold must be between 0 and 100.".into());
                }
                if *threads < 1 {
                    return bad("Number of threads must be at least 1 for RIFE.".into());
                }
                if self.width.is_some() || self.height.is_some() {
                    return bad("Output width and height are not supported for RIFE.".into());
                }
            }
            Processor::Onnx { model, scale } => {
                if model.is_empty() {
                    return bad("An ONNX model file must be given.".into());
                }
                if scale.is_some_and(|s| !(1..=16).contains(&s)) {
                    return bad("Scaling factor must be between 1 and 16 for ONNX models.".into());
                }
            }
            Processor::SeedVr2 { model, scale, clip_frames, clip_overlap, .. } => {
                if model.is_empty() {
                    return bad("A SeedVR2 model folder must be given.".into());
                }
                if !SEEDVR2_SCALES.contains(scale) {
                    return bad("Scaling factor must be between 1 and 8 for SeedVR2.".into());
                }
                if *clip_frames < 5 || (*clip_frames - 1) % 4 != 0 {
                    return bad("The SeedVR2 clip length must be 5, 9, 13, 17, 21, ... frames (4n + 1).".into());
                }
                if *clip_overlap * 2 > *clip_frames {
                    return bad("The SeedVR2 clip overlap must be at most half the clip length.".into());
                }
            }
        }
        Ok(())
    }
}

/// Encoder settings. Negative / zero defaults mean "leave the codec default".
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub codec: String,
    /// Replace source timestamps by `frame index / frame rate` (constant frame rate).
    /// Off by default: source timestamps are kept, which preserves variable frame
    /// rate timing and audio sync.
    pub recalculate_pts: bool,
    pub copy_audio_streams: bool,
    pub copy_subtitle_streams: bool,
    /// Pixel format name; `None` selects the closest one the encoder supports.
    pub pix_fmt: Option<String>,
    pub bit_rate: i64,
    pub rc_buffer_size: i32,
    pub rc_min_rate: i64,
    pub rc_max_rate: i64,
    pub qmin: i32,
    pub qmax: i32,
    pub gop_size: i32,
    pub max_b_frames: i32,
    pub keyint_min: i32,
    pub refs: i32,
    pub thread_count: i32,
    pub delay: i32,
    /// Extra `AVOption`s (for example `crf=17`, `preset=slow`).
    pub extra_opts: Vec<(String, String)>,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        EncoderConfig {
            codec: "libx264".into(),
            recalculate_pts: false,
            copy_audio_streams: true,
            copy_subtitle_streams: true,
            pix_fmt: None,
            bit_rate: 0,
            rc_buffer_size: 0,
            rc_min_rate: 0,
            rc_max_rate: 0,
            qmin: -1,
            qmax: -1,
            gop_size: -1,
            max_b_frames: -1,
            keyint_min: -1,
            refs: -1,
            thread_count: 0,
            delay: -1,
            extra_opts: Vec::new(),
        }
    }
}

/// Parse `key=value` into an option pair.
pub fn parse_key_value(s: &str) -> Result<(String, String)> {
    match s.split_once('=') {
        Some((k, v)) if !k.is_empty() => Ok((k.to_owned(), v.to_owned())),
        _ => Err(Error::Config(format!("Invalid extra AVOption format: {s} (expected key=value)"))),
    }
}

/// Relative paths (under the data directory) of a Real-ESRGAN model's param and bin files.
pub fn realesrgan_model_files(model: &str, scale: u32, noise_level: i32) -> (PathBuf, PathBuf) {
    let mut base = model.to_owned();
    if model == "realesr-generalv3" && noise_level > 0 {
        base.push_str("-wdn");
    }
    let dir = PathBuf::from("models").join("realesrgan");
    (dir.join(format!("{base}-x{scale}.param")), dir.join(format!("{base}-x{scale}.bin")))
}

/// Relative paths of a Real-CUGAN model's param and bin files.
pub fn realcugan_model_files(model: &str, scale: u32, noise_level: i32) -> (PathBuf, PathBuf) {
    let variant = match noise_level {
        -1 => "conservative".to_owned(),
        0 => "no-denoise".to_owned(),
        n => format!("denoise{n}x"),
    };
    let dir = PathBuf::from("models").join("realcugan").join(model);
    (dir.join(format!("up{scale}x-{variant}.param")), dir.join(format!("up{scale}x-{variant}.bin")))
}

/// RIFE network generation flags and input padding for a model name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RifeModelParams {
    pub v2: bool,
    pub v4: bool,
    pub padding: u32,
}

pub fn rife_model_params(model: &str) -> Result<RifeModelParams> {
    let mut p = RifeModelParams { v2: false, v4: false, padding: 32 };
    if model.contains("rife-v2") || model.contains("rife-v3") {
        p.v2 = true;
    } else if model.contains("rife-v4") {
        p.v4 = true;
        if model.contains("rife-v4.25-lite") {
            p.padding = 128;
        } else if model.contains("rife-v4.25") || model.contains("rife-v4.26") {
            p.padding = 64;
        }
    } else if !model.contains("rife") {
        return Err(Error::Config(format!("Failed to infer the RIFE model generation from the model name '{model}'")));
    }
    Ok(p)
}

/// Real-ESRGAN tile size for the available device memory (MiB).
pub fn realesrgan_tile_size(heap_budget_mb: u32) -> u32 {
    match heap_budget_mb {
        b if b > 1900 => 200,
        b if b > 550 => 100,
        b if b > 190 => 64,
        _ => 32,
    }
}

/// Real-CUGAN tile size for a scale and the available device memory (MiB).
pub fn realcugan_tile_size(scale: u32, heap_budget_mb: u32) -> u32 {
    let steps: [u32; 4] = match scale {
        2 => [1300, 800, 400, 200],
        3 => [3300, 1900, 950, 320],
        _ => [1690, 980, 530, 240],
    };
    let b = heap_budget_mb;
    if b > steps[0] {
        400
    } else if b > steps[1] {
        300
    } else if b > steps[2] {
        200
    } else if b > steps[3] {
        100
    } else {
        32
    }
}

/// Real-CUGAN input padding for a scale.
pub fn realcugan_prepadding(scale: u32) -> u32 {
    match scale {
        2 => 18,
        3 => 14,
        4 => 19,
        _ => 10,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(processor: Processor) -> ProcessorConfig {
        ProcessorConfig {
            processor,
            width: None,
            height: None,
            device_index: 0,
            tile_size: None,
            restore_height: None,
            auto_clip: false,
            onnx: Default::default(),
        }
    }

    fn seedvr2() -> Processor {
        Processor::SeedVr2 {
            model: SEEDVR2_DEFAULT_MODEL.into(),
            scale: 1,
            seed: 666,
            clip_frames: SEEDVR2_DEFAULT_CLIP,
            clip_overlap: SEEDVR2_DEFAULT_OVERLAP,
            color_fix: ColorFix::Wavelet,
        }
    }

    #[test]
    fn seedvr2_restores_at_the_output_size_or_the_given_height() {
        // No height given, or an output that is not taller: the output size.
        assert_eq!(seedvr2_restore_size(2880, 2160, None), (2880, 2160));
        assert_eq!(seedvr2_restore_size(1440, 1080, Some(1080)), (1440, 1080));
        assert_eq!(seedvr2_restore_size(960, 720, Some(1080)), (960, 720));
        // A taller output keeps its shape at the given height, with even sides.
        assert_eq!(seedvr2_restore_size(2880, 2160, Some(1080)), (1440, 1080));
        assert_eq!(seedvr2_restore_size(3840, 2160, Some(1080)), (1920, 1080));
        assert_eq!(seedvr2_restore_size(3840, 2160, Some(720)), (1280, 720));
        assert_eq!(seedvr2_restore_size(3840, 1606, Some(1081)), (2582, 1080));
        // A very tall, narrow output does not go under the smallest side.
        assert_eq!(seedvr2_restore_size(100, 4000, Some(64)), (64, 64));
    }

    #[test]
    fn a_restore_height_is_for_seedvr2_only() {
        let mut c = cfg(seedvr2());
        c.height = Some(2160);
        c.restore_height = Some(1080);
        assert!(c.validate().is_ok());
        c.restore_height = Some(32);
        assert!(c.validate().is_err());
        let mut c =
            cfg(Processor::RealEsrgan { model: "realesrgan-plus".into(), scale: 4, noise_level: -1, tta: false });
        assert!(c.validate().is_ok());
        c.restore_height = Some(1080);
        assert!(c.validate().is_err());
    }

    #[test]
    fn realesrgan_file_names() {
        let (p, b) = realesrgan_model_files("realesr-animevideov3", 2, -1);
        assert_eq!(p, PathBuf::from("models/realesrgan/realesr-animevideov3-x2.param"));
        assert_eq!(b, PathBuf::from("models/realesrgan/realesr-animevideov3-x2.bin"));
        let (p, _) = realesrgan_model_files("realesr-generalv3", 4, 1);
        assert_eq!(p, PathBuf::from("models/realesrgan/realesr-generalv3-wdn-x4.param"));
        let (p, _) = realesrgan_model_files("realesr-generalv3", 4, 0);
        assert_eq!(p, PathBuf::from("models/realesrgan/realesr-generalv3-x4.param"));
    }

    #[test]
    fn realcugan_file_names() {
        let (p, _) = realcugan_model_files("models-se", 2, -1);
        assert_eq!(p, PathBuf::from("models/realcugan/models-se/up2x-conservative.param"));
        let (p, _) = realcugan_model_files("models-se", 3, 0);
        assert_eq!(p, PathBuf::from("models/realcugan/models-se/up3x-no-denoise.param"));
        let (_, b) = realcugan_model_files("models-pro", 2, 3);
        assert_eq!(b, PathBuf::from("models/realcugan/models-pro/up2x-denoise3x.bin"));
    }

    #[test]
    fn rife_generations() {
        assert_eq!(rife_model_params("rife-HD").unwrap(), RifeModelParams { v2: false, v4: false, padding: 32 });
        assert_eq!(rife_model_params("rife-v2.4").unwrap(), RifeModelParams { v2: true, v4: false, padding: 32 });
        assert_eq!(rife_model_params("rife-v3.1").unwrap(), RifeModelParams { v2: true, v4: false, padding: 32 });
        assert_eq!(rife_model_params("rife-v4.6").unwrap(), RifeModelParams { v2: false, v4: true, padding: 32 });
        assert_eq!(rife_model_params("rife-v4.25").unwrap().padding, 64);
        assert_eq!(rife_model_params("rife-v4.25-lite").unwrap().padding, 128);
        assert_eq!(rife_model_params("rife-v4.26").unwrap().padding, 64);
        assert!(rife_model_params("dain").is_err());
    }

    #[test]
    fn tile_sizes() {
        assert_eq!(realesrgan_tile_size(32000), 200);
        assert_eq!(realesrgan_tile_size(1900), 100);
        assert_eq!(realesrgan_tile_size(551), 100);
        assert_eq!(realesrgan_tile_size(191), 64);
        assert_eq!(realesrgan_tile_size(0), 32);
        assert_eq!(realcugan_tile_size(2, 1301), 400);
        assert_eq!(realcugan_tile_size(2, 1300), 300);
        assert_eq!(realcugan_tile_size(3, 3000), 300);
        assert_eq!(realcugan_tile_size(4, 250), 100);
        assert_eq!(realcugan_tile_size(4, 100), 32);
        assert_eq!(realcugan_prepadding(2), 18);
        assert_eq!(realcugan_prepadding(3), 14);
        assert_eq!(realcugan_prepadding(4), 19);
    }

    #[test]
    fn validation() {
        let esr =
            |model: &str, scale| Processor::RealEsrgan { model: model.into(), scale, noise_level: -1, tta: false };
        assert!(cfg(esr("realesr-animevideov3", 2)).validate().is_ok());
        assert!(cfg(esr("realesr-animevideov3", 5)).validate().is_err());
        assert!(cfg(esr("realesrgan-plus", 2)).validate().is_err());
        assert!(cfg(esr("realesrgan-plus", 4)).validate().is_ok());
        assert!(cfg(esr("nope", 4)).validate().is_err());

        let lp = Processor::Libplacebo { shader: "anime4k-v4-a".into() };
        assert!(cfg(lp.clone()).validate().is_err());
        let mut c = cfg(lp);
        c.width = Some(3840);
        assert!(c.validate().is_ok(), "the height follows the source");
        c.height = Some(2160);
        assert!(c.validate().is_ok());
        c.height = Some(0);
        assert!(c.validate().is_err());

        let rife = Processor::Rife {
            model: "rife-v4.26".into(),
            multiplier: 2,
            scene_threshold: 100.0,
            uhd: false,
            tta: false,
            tta_temporal: false,
            threads: 1,
        };
        assert!(cfg(rife.clone()).validate().is_ok());
        assert_eq!(rife.frame_multiplier(), 2);
        let mut c = cfg(rife);
        c.tile_size = Some(8);
        assert!(c.validate().is_err());
    }

    #[test]
    fn key_value() {
        assert_eq!(parse_key_value("crf=17").unwrap(), ("crf".into(), "17".into()));
        assert_eq!(parse_key_value("x264-params=a=1:b=2").unwrap(), ("x264-params".into(), "a=1:b=2".into()));
        assert!(parse_key_value("crf").is_err());
        assert!(parse_key_value("=1").is_err());
    }
}
