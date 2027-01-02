//! Command line definition and its translation into library configuration.

use std::path::PathBuf;

use clap::{ArgAction, Parser, ValueEnum};
use video2x_core::config::{
    self, ColorFix, EncoderConfig, OnnxProvider, OnnxRuntimeConfig, Processor, ProcessorConfig,
};
use video2x_core::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProcessorArg {
    Libplacebo,
    Realesrgan,
    Realcugan,
    Rife,
    /// Any single-image upscaling model in ONNX format
    Onnx,
    /// SeedVR2 diffusion video restoration (best on real-world footage; slow)
    Seedvr2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OnnxProviderArg {
    Auto,
    Tensorrt,
    Cuda,
    Directml,
    Cpu,
}

/// What `--download` can fetch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DownloadArg {
    /// Everything the seedvr2 processor needs: ONNX Runtime, the NVIDIA CUDA libraries and the model (9.8 GB)
    Seedvr2,
    /// ONNX Runtime and the NVIDIA CUDA libraries, for the onnx processor (2.1 GB)
    Onnx,
    /// NVIDIA TensorRT, which makes seedvr2 nearly twice as fast (1.9 GB)
    Tensorrt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColorFixArg {
    Wavelet,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
    Critical,
    None,
}

const EXAMPLES: &str = "\
Examples:
  Upscale an anime video to 4K using libplacebo:
    video2x -i input.mp4 -o output.mp4 -w 3840 -h 2160 \\
      -p libplacebo --libplacebo-shader anime4k-v4-a+a

  Upscale a film by 4x using Real-ESRGAN with custom encoder options:
    video2x -i input.mkv -o output.mkv -s 4 \\
      -p realesrgan --realesrgan-model realesrgan-plus \\
      -c libx264rgb -e crf=17 -e preset=veryslow -e tune=film

  Frame-interpolate a video using RIFE to 4x the original frame rate:
    video2x -i input.mp4 -o output.mp4 -m 4 -p rife --rife-model rife-v4.6

  Restore and upscale real-world footage to 1080p with SeedVR2:
    video2x --download seedvr2          (once; add tensorrt for more speed)
    video2x -i input.mp4 -o output.mkv -p seedvr2 -w 1920 -h 1080

  Continue a run that was stopped or cut off:
    video2x -i input.mp4 -o output.mkv -p seedvr2 -w 1920 -h 1080 --resume

  Upscale with any ONNX super-resolution model:
    video2x -i input.mp4 -o output.mkv -p onnx --onnx-model model.onnx";

/// Machine learning video upscaling and frame interpolation.
#[derive(Debug, Parser)]
#[command(
    name = "video2x",
    version,
    disable_help_flag = true,
    disable_version_flag = true,
    after_help = EXAMPLES
)]
pub struct Cli {
    /// Display this help page
    #[arg(long, action = ArgAction::Help)]
    help: Option<bool>,

    /// Print program version and exit
    #[arg(short = 'V', long, action = ArgAction::Version)]
    version: Option<bool>,

    /// Set verbosity level
    #[arg(long, value_enum, default_value = "info")]
    pub log_level: LogLevel,

    /// Do not display the progress bar
    #[arg(long)]
    pub no_progress: bool,

    /// List the available Vulkan devices (GPUs)
    #[arg(short = 'l', long)]
    pub list_devices: bool,

    /// Download what the ONNX processors need and the package does not include, then exit
    #[arg(long, value_enum, value_name = "WHAT", num_args = 1.., value_delimiter = ',')]
    pub download: Vec<DownloadArg>,

    /// Input video file path
    #[arg(short = 'i', long, required_unless_present_any = ["list_devices", "download"])]
    pub input: Option<PathBuf>,

    /// Output video file path
    #[arg(short = 'o', long, required_unless_present_any = ["list_devices", "benchmark", "download"])]
    pub output: Option<PathBuf>,

    /// Processor to use
    #[arg(short = 'p', long, value_enum, required_unless_present_any = ["list_devices", "download"])]
    pub processor: Option<ProcessorArg>,

    /// Hardware acceleration method (decoding)
    #[arg(short = 'a', long, default_value = "none")]
    pub hwaccel: String,

    /// Vulkan device index (GPU ID)
    #[arg(short = 'd', long, default_value_t = 0)]
    pub device: u32,

    /// Discard processed frames and calculate average FPS; useful for detecting encoder bottlenecks
    #[arg(short = 'b', long)]
    pub benchmark: bool,

    /// Continue an interrupted run of the same command from the output it left, instead of starting over
    #[arg(long, conflicts_with = "benchmark")]
    pub resume: bool,

    // ---- encoder ----
    /// Output codec
    #[arg(short = 'c', long, default_value = "libx264", help_heading = "Encoder options")]
    pub codec: String,

    /// Replace source timestamps by a constant frame rate (by default the
    /// source timing is kept, which preserves variable frame rate and A/V sync)
    #[arg(long, help_heading = "Encoder options")]
    pub recalculate_pts: bool,

    /// Accepted for compatibility; keeping source timestamps is the default
    #[arg(long, hide = true)]
    pub no_recalculate_pts: bool,

    /// Do not copy audio streams
    #[arg(long, help_heading = "Encoder options")]
    pub no_copy_audio_streams: bool,

    /// Do not copy subtitle streams
    #[arg(long, help_heading = "Encoder options")]
    pub no_copy_subtitle_streams: bool,

    /// Output pixel format
    #[arg(long, help_heading = "Encoder options")]
    pub pix_fmt: Option<String>,

    /// Bitrate in bits per second
    #[arg(long, default_value_t = 0, help_heading = "Encoder options")]
    pub bit_rate: i64,

    /// Rate control buffer size in bits
    #[arg(long, default_value_t = 0, help_heading = "Encoder options")]
    pub rc_buffer_size: i32,

    /// Minimum rate control
    #[arg(long, default_value_t = 0, help_heading = "Encoder options")]
    pub rc_min_rate: i64,

    /// Maximum rate control
    #[arg(long, default_value_t = 0, help_heading = "Encoder options")]
    pub rc_max_rate: i64,

    /// Minimum quantizer
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "Encoder options")]
    pub qmin: i32,

    /// Maximum quantizer
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "Encoder options")]
    pub qmax: i32,

    /// Group of pictures structure size
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "Encoder options")]
    pub gop_size: i32,

    /// Maximum number of B-frames
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "Encoder options")]
    pub max_b_frames: i32,

    /// Minimum interval between keyframes
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "Encoder options")]
    pub keyint_min: i32,

    /// Number of reference frames
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "Encoder options")]
    pub refs: i32,

    /// Number of threads for encoding (0 = automatic)
    #[arg(long, default_value_t = 0, help_heading = "Encoder options")]
    pub thread_count: i32,

    /// Delay in milliseconds for encoder
    #[arg(long, default_value_t = 0, help_heading = "Encoder options")]
    pub delay: i32,

    /// Additional AVOption(s) for the encoder (format: -e key=value)
    #[arg(short = 'e', long = "extra-encoder-option", value_name = "KEY=VALUE", num_args = 1.., action = ArgAction::Append, help_heading = "Encoder options")]
    pub extra_encoder_option: Vec<String>,

    // ---- upscaling ----
    /// Output width (with only one of -w and -h, the other keeps the source's shape)
    #[arg(short = 'w', long, value_parser = clap::value_parser!(u32).range(1..), help_heading = "Upscaling options")]
    pub width: Option<u32>,

    /// Output height
    #[arg(short = 'h', long, value_parser = clap::value_parser!(u32).range(1..), help_heading = "Upscaling options")]
    pub height: Option<u32>,

    /// Scaling factor
    #[arg(short = 's', long, value_parser = clap::value_parser!(u32).range(1..), help_heading = "Upscaling options")]
    pub scaling_factor: Option<u32>,

    /// Noise level
    #[arg(short = 'n', long, default_value_t = -1, allow_negative_numbers = true, value_parser = clap::value_parser!(i32).range(-1..), help_heading = "Upscaling options")]
    pub noise_level: i32,

    /// Tile size in pixels for the AI upscalers (0 = no tiling; default: chosen per model)
    #[arg(long, help_heading = "Upscaling options")]
    pub tile_size: Option<u32>,

    /// Test-time augmentation: 8x slower, slightly better quality
    #[arg(long, help_heading = "Upscaling options")]
    pub tta: bool,

    // ---- interpolation ----
    /// Frame rate multiplier
    #[arg(short = 'm', long, value_parser = clap::value_parser!(u32).range(2..), help_heading = "Frame interpolation options")]
    pub frame_rate_mul: Option<u32>,

    /// Scene detection threshold (20 means 20% diff between frames is a scene change)
    #[arg(short = 't', long, default_value_t = 100.0, help_heading = "Frame interpolation options")]
    pub scene_thresh: f32,

    // ---- libplacebo ----
    /// Name/path of the GLSL shader file to use (built-in: anime4k-v4-a, anime4k-v4-a+a, anime4k-v4-b,
    /// anime4k-v4-b+b, anime4k-v4-c, anime4k-v4-c+a, anime4k-v4.1-gan)
    #[arg(long, default_value = "anime4k-v4-a", help_heading = "libplacebo options")]
    pub libplacebo_shader: String,

    // ---- Real-ESRGAN ----
    /// Name of the Real-ESRGAN model to use (realesr-animevideov3, realesrgan-plus-anime,
    /// realesrgan-plus, realesr-generalv3)
    #[arg(long, default_value = "realesr-animevideov3", help_heading = "Real-ESRGAN options")]
    pub realesrgan_model: String,

    // ---- Real-CUGAN ----
    /// Name of the Real-CUGAN model to use (models-nose, models-pro, models-se)
    #[arg(long, default_value = "models-se", help_heading = "Real-CUGAN options")]
    pub realcugan_model: String,

    /// Number of threads to use for Real-CUGAN
    #[arg(long, default_value_t = 1, help_heading = "Real-CUGAN options")]
    pub realcugan_threads: u32,

    /// Sync gap mode; 0: no sync, 1: accurate sync, 2: rough sync, 3: very rough sync
    #[arg(long, default_value_t = 3, help_heading = "Real-CUGAN options")]
    pub realcugan_syncgap: u32,

    // ---- RIFE ----
    /// Name of the RIFE model to use (rife, rife-HD, rife-UHD, rife-anime, rife-v2, rife-v2.3,
    /// rife-v2.4, rife-v3.0, rife-v3.1, rife-v4, rife-v4.6, rife-v4.25, rife-v4.25-lite, rife-v4.26)
    #[arg(long, default_value = "rife-v4.26", help_heading = "RIFE options")]
    pub rife_model: String,

    /// Enable Ultra HD mode
    #[arg(long, help_heading = "RIFE options")]
    pub rife_uhd: bool,

    /// Number of CPU threads RIFE uses beside the GPU
    #[arg(long, default_value_t = 1, help_heading = "RIFE options")]
    pub rife_threads: u32,

    // ---- ONNX Runtime ----
    /// ONNX model file (or a name under models/onnx) for the onnx processor
    #[arg(long, value_name = "FILE", help_heading = "ONNX options")]
    pub onnx_model: Option<String>,

    /// Where ONNX and SeedVR2 models run (auto picks CUDA, then DirectML, then the CPU)
    #[arg(long, value_enum, default_value = "auto", help_heading = "ONNX options")]
    pub onnx_provider: OnnxProviderArg,

    /// Folder with the ONNX Runtime library (default: VIDEO2X_ONNXRUNTIME, then an 'onnxruntime'
    /// folder next to the program)
    #[arg(long, value_name = "DIR", help_heading = "ONNX options")]
    pub onnxruntime: Option<PathBuf>,

    // ---- SeedVR2 ----
    /// Folder with the SeedVR2 ONNX graphs (or a name under models/)
    #[arg(long, default_value = config::SEEDVR2_DEFAULT_MODEL, value_name = "DIR", help_heading = "SeedVR2 options")]
    pub seedvr2_model: String,

    /// Frames restored together (4n + 1); longer clips are steadier and need more GPU memory
    /// [default: 21, or 33 where the video memory allows it]
    #[arg(long, value_name = "FRAMES", help_heading = "SeedVR2 options")]
    pub seedvr2_clip: Option<u32>,

    /// Frames shared and cross-faded between consecutive clips
    #[arg(long, default_value_t = config::SEEDVR2_DEFAULT_OVERLAP, help_heading = "SeedVR2 options")]
    pub seedvr2_overlap: u32,

    /// Seed for the noise the model starts from (same seed = same result)
    #[arg(long, default_value_t = 666, help_heading = "SeedVR2 options")]
    pub seedvr2_seed: u64,

    /// How output colours are matched to the source
    #[arg(long, value_enum, default_value = "wavelet", help_heading = "SeedVR2 options")]
    pub seedvr2_color_fix: ColorFixArg,

    /// Restore at no more than this height and enlarge the result to the output size. The time
    /// follows the restored area: -h 2160 with 1080 here is about four times as fast
    #[arg(long, value_name = "PIXELS", help_heading = "SeedVR2 options")]
    pub seedvr2_restore_height: Option<u32>,
}

impl Cli {
    /// Build and validate the processor configuration.
    pub fn processor_config(&self) -> Result<ProcessorConfig> {
        let kind = self.processor.ok_or_else(|| Error::Config("Processor type is required.".into()))?;
        let scale = || {
            self.scaling_factor
                .ok_or_else(|| Error::Config("A scaling factor (-s) must be set for this processor.".into()))
        };
        let processor = match kind {
            ProcessorArg::Libplacebo => {
                let shader = &self.libplacebo_shader;
                if !config::ANIME4K_SHADERS.contains(&shader.as_str()) && !std::path::Path::new(shader).is_file() {
                    return Err(Error::Config(format!(
                        "libplacebo-shader must be one of: {}, or a valid file path",
                        config::ANIME4K_SHADERS.join(", ")
                    )));
                }
                Processor::Libplacebo { shader: shader.clone() }
            }
            ProcessorArg::Realesrgan => Processor::RealEsrgan {
                model: self.realesrgan_model.clone(),
                scale: scale()?,
                noise_level: self.noise_level,
                tta: self.tta,
            },
            ProcessorArg::Realcugan => Processor::RealCugan {
                model: self.realcugan_model.clone(),
                scale: scale()?,
                noise_level: self.noise_level,
                threads: self.realcugan_threads,
                syncgap: self.realcugan_syncgap,
                tta: self.tta,
            },
            ProcessorArg::Rife => Processor::Rife {
                model: self.rife_model.clone(),
                multiplier: self
                    .frame_rate_mul
                    .ok_or_else(|| Error::Config("Frame rate multiplier must be set to at least 2 for RIFE.".into()))?,
                scene_threshold: self.scene_thresh,
                uhd: self.rife_uhd,
                tta: self.tta,
                tta_temporal: false,
                threads: self.rife_threads,
            },
            ProcessorArg::Onnx => Processor::Onnx {
                model: self
                    .onnx_model
                    .clone()
                    .ok_or_else(|| Error::Config("An ONNX model file (--onnx-model) is required.".into()))?,
                scale: self.scaling_factor,
            },
            ProcessorArg::Seedvr2 => {
                if self.width.is_none() && self.height.is_none() && self.scaling_factor.is_none() {
                    return Err(Error::Config(
                        "SeedVR2 needs an output size (-w and/or -h) or a scaling factor (-s).".into(),
                    ));
                }
                Processor::SeedVr2 {
                    model: self.seedvr2_model.clone(),
                    scale: self.scaling_factor.unwrap_or(1),
                    seed: self.seedvr2_seed,
                    clip_frames: self.seedvr2_clip.unwrap_or(config::SEEDVR2_DEFAULT_CLIP),
                    clip_overlap: self.seedvr2_overlap,
                    color_fix: match self.seedvr2_color_fix {
                        ColorFixArg::Wavelet => ColorFix::Wavelet,
                        ColorFixArg::None => ColorFix::None,
                    },
                }
            }
        };
        let cfg = ProcessorConfig {
            processor,
            width: self.width,
            height: self.height,
            device_index: self.device,
            tile_size: self.tile_size,
            restore_height: self.seedvr2_restore_height,
            auto_clip: self.processor == Some(ProcessorArg::Seedvr2) && self.seedvr2_clip.is_none(),
            onnx: OnnxRuntimeConfig {
                library: self.onnxruntime.clone(),
                provider: match self.onnx_provider {
                    OnnxProviderArg::Auto => OnnxProvider::Auto,
                    OnnxProviderArg::Tensorrt => OnnxProvider::TensorRt,
                    OnnxProviderArg::Cuda => OnnxProvider::Cuda,
                    OnnxProviderArg::Directml => OnnxProvider::DirectMl,
                    OnnxProviderArg::Cpu => OnnxProvider::Cpu,
                },
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Build the encoder configuration.
    pub fn encoder_config(&self) -> Result<EncoderConfig> {
        let extra_opts =
            self.extra_encoder_option.iter().map(|s| config::parse_key_value(s)).collect::<Result<Vec<_>>>()?;
        Ok(EncoderConfig {
            codec: self.codec.clone(),
            recalculate_pts: self.recalculate_pts,
            copy_audio_streams: !self.no_copy_audio_streams,
            copy_subtitle_streams: !self.no_copy_subtitle_streams,
            pix_fmt: self.pix_fmt.clone().filter(|s| !s.is_empty()),
            bit_rate: self.bit_rate,
            rc_buffer_size: self.rc_buffer_size,
            rc_min_rate: self.rc_min_rate,
            rc_max_rate: self.rc_max_rate,
            qmin: self.qmin,
            qmax: self.qmax,
            gop_size: self.gop_size,
            max_b_frames: self.max_b_frames,
            keyint_min: self.keyint_min,
            refs: self.refs,
            thread_count: self.thread_count,
            delay: self.delay,
            extra_opts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> std::result::Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("video2x").chain(args.iter().copied()))
    }

    #[test]
    fn upstream_examples_parse() {
        let cli = parse(&[
            "-i",
            "input.mp4",
            "-o",
            "output.mp4",
            "-w",
            "3840",
            "-h",
            "2160",
            "-p",
            "libplacebo",
            "--libplacebo-shader",
            "anime4k-v4-a+a",
        ])
        .unwrap();
        let cfg = cli.processor_config().unwrap();
        assert_eq!((cfg.width, cfg.height), (Some(3840), Some(2160)));
        assert_eq!(cfg.processor, Processor::Libplacebo { shader: "anime4k-v4-a+a".into() });

        let cli = parse(&[
            "-i",
            "input.mkv",
            "-o",
            "output.mkv",
            "-s",
            "4",
            "-p",
            "realesrgan",
            "--realesrgan-model",
            "realesrgan-plus",
            "-c",
            "libx264rgb",
            "-e",
            "crf=17",
            "-e",
            "preset=veryslow",
            "-e",
            "tune=film",
        ])
        .unwrap();
        let enc = cli.encoder_config().unwrap();
        assert_eq!(enc.codec, "libx264rgb");
        assert_eq!(enc.extra_opts.len(), 3);
        assert_eq!(enc.extra_opts[0], ("crf".into(), "17".into()));
        assert!(matches!(cli.processor_config().unwrap().processor, Processor::RealEsrgan { scale: 4, .. }));

        let cli = parse(&["-i", "input.mp4", "-o", "output.mp4", "-m", "4", "-p", "rife", "--rife-model", "rife-v4.6"])
            .unwrap();
        assert_eq!(cli.processor_config().unwrap().processor.frame_multiplier(), 4);
    }

    #[test]
    fn several_options_after_one_flag() {
        let cli =
            parse(&["-i", "a.mkv", "-o", "b.mkv", "-p", "rife", "-m", "2", "-e", "crf=17", "preset=slow"]).unwrap();
        assert_eq!(cli.encoder_config().unwrap().extra_opts.len(), 2);
    }

    #[test]
    fn required_arguments() {
        assert!(parse(&[]).is_err());
        assert!(parse(&["-l"]).is_ok());
        assert!(parse(&["-i", "a.mp4", "-p", "rife", "-m", "2"]).is_err(), "output is required");
        assert!(parse(&["-i", "a.mp4", "-p", "rife", "-m", "2", "-b"]).is_ok(), "not in benchmark mode");
        assert!(parse(&["-i", "a.mp4", "-o", "b.mp4"]).is_err(), "processor is required");
    }

    #[test]
    fn invalid_values_are_rejected() {
        assert!(parse(&["-i", "a", "-o", "b", "-p", "realesrgan", "-s", "0"]).is_err());
        // A factor of 1 is only meaningful for restoration models.
        assert!(parse(&["-i", "a", "-o", "b", "-p", "realesrgan", "-s", "1"]).unwrap().processor_config().is_err());
        assert!(parse(&["-i", "a", "-o", "b", "-p", "rife", "-m", "1"]).is_err());
        assert!(parse(&["-i", "a", "-o", "b", "-p", "nope"]).is_err());
        let cli = parse(&["-i", "a", "-o", "b", "-p", "realesrgan"]).unwrap();
        assert!(cli.processor_config().is_err(), "scaling factor missing");
        let cli = parse(&["-i", "a", "-o", "b", "-p", "realcugan", "-s", "2", "-n", "5"]).unwrap();
        assert!(cli.processor_config().is_err());
        let cli = parse(&["-i", "a", "-o", "b", "-p", "rife", "-m", "2", "-e", "bad"]).unwrap();
        assert!(cli.encoder_config().is_err());
    }

    #[test]
    fn seedvr2_restore_height() {
        let base = ["-i", "a", "-o", "b", "-p", "seedvr2", "-h", "2160"];
        let cfg = parse(&base).unwrap().processor_config().unwrap();
        assert_eq!((cfg.height, cfg.restore_height), (Some(2160), None));
        let with = |more: &[&str]| parse(&[&base[..], more].concat()).unwrap().processor_config();
        assert_eq!(with(&["--seedvr2-restore-height", "1080"]).unwrap().restore_height, Some(1080));
        assert!(with(&["--seedvr2-restore-height", "32"]).is_err(), "too small");
        // A clip length that is not given may be chosen by the processor.
        assert!(with(&[]).unwrap().auto_clip);
        let fixed = with(&["--seedvr2-clip", "21"]).unwrap();
        assert!(!fixed.auto_clip);
        assert!(matches!(fixed.processor, Processor::SeedVr2 { clip_frames: 21, .. }));
        // Only SeedVR2 restores at a size of its own.
        let other = parse(&["-i", "a", "-o", "b", "-p", "realesrgan", "-s", "4", "--seedvr2-restore-height", "1080"]);
        assert!(other.unwrap().processor_config().is_err());
    }

    #[test]
    fn negative_noise_level() {
        let cli = parse(&["-i", "a", "-o", "b", "-p", "realcugan", "-s", "2", "-n", "-1"]).unwrap();
        assert_eq!(cli.noise_level, -1);
    }

    #[test]
    fn cli_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
