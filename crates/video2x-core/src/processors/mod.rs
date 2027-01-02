//! Processors: the models and filters that turn input frames into output frames.
//!
//! The image interfaces are streaming on purpose: a filter may return zero, one
//! or many images per input and gets a `flush` at the end. Single-frame models
//! return exactly one image per push; clip-based models (temporal / diffusion
//! video restoration) can buffer a window of frames and emit it in one go.

use std::sync::Arc;

use crate::config::{Processor, ProcessorConfig};
use crate::convert::{Depth, Image};
use crate::decoder::StreamInfo;
use crate::error::{Error, Result};

#[cfg(feature = "onnx")]
pub mod gpumem;
pub mod libplacebo;
#[cfg(feature = "ncnn")]
pub mod ncnn;
#[cfg(feature = "onnx")]
pub mod onnx;
#[cfg(feature = "onnx")]
pub mod seedvr2;

/// Asked by a processor during long work: `true` means the run was stopped
/// and the result is no longer wanted.
pub type Cancel = Arc<dyn Fn() -> bool + Send + Sync>;

/// A spatial filter over BGR images (upscaling, restoration, denoising).
pub trait ImageFilter {
    /// Feed one image; returns the images that are ready, in display order.
    fn push(&mut self, image: Arc<Image>) -> Result<Vec<Image>>;

    /// Return everything still buffered. Called once after the last `push`.
    fn flush(&mut self) -> Result<Vec<Image>> {
        Ok(Vec::new())
    }

    /// Integer scale factor applied to both dimensions.
    fn scale(&self) -> u32;

    /// The deepest sample format the filter accepts. The pipeline only hands
    /// over 16-bit images when this returns [`Depth::Sixteen`].
    fn max_depth(&self) -> Depth {
        Depth::Eight
    }

    /// What the model runs on, in words for the user ("CUDA with TensorRT"),
    /// when the filter has a choice that is worth telling.
    fn runs_on(&self) -> Option<String> {
        None
    }

    /// Let the filter give up work in progress when the run is stopped. A
    /// `push` that was given up returns no images.
    fn set_cancel(&mut self, _cancel: Cancel) {}

    /// How many frames of an interrupted run's output the filter wants to
    /// see when that run is continued. Filters whose frames depend on their
    /// neighbours use them to join the new frames to the old ones.
    fn seed_frames(&self) -> usize {
        0
    }

    /// Called before the first `push` of a continued run with the earlier
    /// output's frames for the first `previous.len()` images that will be
    /// pushed. The filter still returns its own frames for those.
    fn seed(&mut self, _previous: Vec<Image>) {}
}

/// Synthesizes frames between two consecutive frames.
pub trait Interpolator {
    /// Produce the frame at `timestep` (0 < timestep < 1) between `prev` and `next`.
    fn interpolate(&mut self, prev: &Image, next: &Image, timestep: f32) -> Result<Image>;
}

/// An instantiated processor.
pub enum ProcessorInstance {
    Filter(Box<dyn ImageFilter>),
    Interpolator(Box<dyn Interpolator>),
    /// Works on FFmpeg frames directly (GPU shader pipeline).
    Libplacebo(libplacebo::LibplaceboFilter),
}

impl ProcessorInstance {
    /// The deepest BGR sample format this processor accepts.
    pub fn max_depth(&self) -> Depth {
        match self {
            ProcessorInstance::Filter(f) => f.max_depth(),
            ProcessorInstance::Interpolator(_) => Depth::Eight,
            // Works on the decoder's frames directly, at their own depth.
            ProcessorInstance::Libplacebo(_) => Depth::Sixteen,
        }
    }
}

/// A Vulkan device as seen by the inference backend.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: u32,
    pub name: String,
    pub kind: DeviceKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: (u32, u32, u32),
    pub driver_version: (u32, u32, u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Unknown,
}

impl DeviceKind {
    pub fn label(self) -> &'static str {
        match self {
            DeviceKind::Discrete => "Discrete GPU",
            DeviceKind::Integrated => "Integrated GPU",
            DeviceKind::Virtual => "Virtual GPU",
            DeviceKind::Cpu => "CPU",
            DeviceKind::Unknown => "Unknown",
        }
    }
}

/// List the Vulkan devices usable for inference.
pub fn list_devices() -> Result<Vec<DeviceInfo>> {
    #[cfg(feature = "ncnn")]
    {
        Ok(ncnn::list_devices())
    }
    #[cfg(not(feature = "ncnn"))]
    {
        Err(Error::Config("This build has no Vulkan inference backend (the 'ncnn' feature is disabled).".into()))
    }
}

/// Release global GPU resources. Call once before the process exits, after all
/// processing has finished.
pub fn shutdown() {
    #[cfg(feature = "ncnn")]
    ncnn::shutdown();
}

/// Output dimensions for a configuration and input size. `scale` is the
/// processor's own factor, used when no explicit size was requested.
pub fn output_dimensions(
    cfg: &ProcessorConfig,
    in_width: i32,
    in_height: i32,
    scale: Option<u32>,
) -> Result<(i32, i32)> {
    // The missing side of a one-sided size keeps the shape of the source,
    // rounded to an even number (most pixel formats need that).
    let follow = |given: u32, source_given: i32, source_other: i32| -> i64 {
        let exact = i64::from(given) * i64::from(source_other) * 2 / i64::from(source_given.max(1));
        (((exact + 2) / 4) * 2).max(2)
    };
    let (w, h) = match (cfg.width, cfg.height, scale) {
        (Some(w), Some(h), _) => (i64::from(w), i64::from(h)),
        (Some(w), None, _) => (i64::from(w), follow(w, in_width, in_height)),
        (None, Some(h), _) => (follow(h, in_height, in_width), i64::from(h)),
        (None, None, Some(s)) => (i64::from(in_width) * i64::from(s), i64::from(in_height) * i64::from(s)),
        _ => return Err(Error::Config(format!("An output size must be set for {}.", cfg.processor.name()))),
    };
    if w <= 0 || h <= 0 || w > 65_535 || h > 65_535 {
        return Err(Error::Config(format!("Invalid output dimensions {w}x{h}")));
    }
    Ok((w as i32, h as i32))
}

/// Build the processor for a configuration. Also returns the output size.
pub fn create(cfg: &ProcessorConfig, info: &StreamInfo) -> Result<(ProcessorInstance, (i32, i32))> {
    cfg.validate()?;
    match &cfg.processor {
        Processor::Libplacebo { shader } => {
            let (w, h) = output_dimensions(cfg, info.width, info.height, None)?;
            let filter = libplacebo::LibplaceboFilter::new(info, w, h, cfg.device_index, shader)?;
            Ok((ProcessorInstance::Libplacebo(filter), (w, h)))
        }
        #[cfg(feature = "ncnn")]
        Processor::RealEsrgan { .. } | Processor::RealCugan { .. } | Processor::Rife { .. } => {
            let scale = match &cfg.processor {
                Processor::RealEsrgan { scale, .. } | Processor::RealCugan { scale, .. } => *scale,
                _ => 1,
            };
            let dims = output_dimensions(cfg, info.width, info.height, Some(scale))?;
            Ok((ncnn::create(cfg)?, dims))
        }
        #[cfg(feature = "onnx")]
        Processor::Onnx { .. } => {
            let filter = onnx::create(cfg)?;
            let dims = output_dimensions(cfg, info.width, info.height, Some(filter.scale()))?;
            Ok((ProcessorInstance::Filter(Box::new(filter)), dims))
        }
        #[cfg(feature = "onnx")]
        Processor::SeedVr2 { scale, .. } => {
            let (w, h) = output_dimensions(cfg, info.width, info.height, Some(*scale))?;
            let filter = seedvr2::SeedVr2::new(cfg, w as usize, h as usize)?;
            Ok((ProcessorInstance::Filter(Box::new(filter)), (w, h)))
        }
        #[allow(unreachable_patterns)]
        other => Err(Error::Config(format!(
            "The '{}' processor is not included in this build (feature '{}' is disabled).",
            other.name(),
            match other {
                Processor::Onnx { .. } | Processor::SeedVr2 { .. } => "onnx",
                _ => "ncnn",
            }
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions() {
        let mut cfg = ProcessorConfig {
            processor: Processor::RealEsrgan {
                model: "realesr-animevideov3".into(),
                scale: 2,
                noise_level: -1,
                tta: false,
            },
            width: None,
            height: None,
            device_index: 0,
            tile_size: None,
            restore_height: None,
            auto_clip: false,
            onnx: Default::default(),
        };
        assert_eq!(output_dimensions(&cfg, 1920, 1080, Some(2)).unwrap(), (3840, 2160));
        cfg.width = Some(2560);
        cfg.height = Some(1440);
        assert_eq!(output_dimensions(&cfg, 1920, 1080, Some(2)).unwrap(), (2560, 1440));
        assert_eq!(output_dimensions(&cfg, 1920, 1080, None).unwrap(), (2560, 1440));
        cfg.width = None;
        cfg.height = None;
        assert!(output_dimensions(&cfg, 40_000, 1080, Some(2)).is_err());
        // Without a model scale an explicit size is required.
        assert!(output_dimensions(&cfg, 1920, 1080, None).is_err());
        // One side is enough; the other keeps the source's shape, as an even number.
        cfg.height = Some(1080);
        assert_eq!(output_dimensions(&cfg, 854, 480, None).unwrap(), (1922, 1080));
        assert_eq!(output_dimensions(&cfg, 640, 480, Some(4)).unwrap(), (1440, 1080));
        cfg.height = None;
        cfg.width = Some(1920);
        assert_eq!(output_dimensions(&cfg, 1280, 720, None).unwrap(), (1920, 1080));
        assert_eq!(output_dimensions(&cfg, 720, 576, None).unwrap(), (1920, 1536));
        cfg.width = Some(1);
        assert_eq!(output_dimensions(&cfg, 1920, 1080, None).unwrap(), (1, 2));
    }
}
