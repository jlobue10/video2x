//! Processors: the models and filters that turn input frames into output frames.
//!
//! The image interfaces are streaming on purpose: a filter may return zero, one
//! or many images per input and gets a `flush` at the end. Single-frame models
//! return exactly one image per push; clip-based models (temporal / diffusion
//! video restoration) can buffer a window of frames and emit it in one go.

use std::sync::Arc;

use crate::config::{Processor, ProcessorConfig};
use crate::convert::Image;
use crate::decoder::StreamInfo;
use crate::error::{Error, Result};

pub mod libplacebo;
#[cfg(feature = "ncnn")]
pub mod ncnn;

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

/// Output dimensions for a configuration and input size.
pub fn output_dimensions(cfg: &ProcessorConfig, in_width: i32, in_height: i32) -> Result<(i32, i32)> {
    let (w, h) = match (cfg.width, cfg.height) {
        (Some(w), Some(h)) => (i64::from(w), i64::from(h)),
        _ => {
            let s = match &cfg.processor {
                Processor::RealEsrgan { scale, .. } | Processor::RealCugan { scale, .. } => i64::from(*scale),
                Processor::Rife { .. } => 1,
                Processor::Libplacebo { .. } => {
                    return Err(Error::Config("Output width and height must be set for libplacebo.".into()))
                }
            };
            (i64::from(in_width) * s, i64::from(in_height) * s)
        }
    };
    if w <= 0 || h <= 0 || w > 65_535 || h > 65_535 {
        return Err(Error::Config(format!("Invalid output dimensions {w}x{h}")));
    }
    Ok((w as i32, h as i32))
}

/// Build the processor for a configuration.
pub fn create(cfg: &ProcessorConfig, info: &StreamInfo, out_width: i32, out_height: i32) -> Result<ProcessorInstance> {
    cfg.validate()?;
    match &cfg.processor {
        Processor::Libplacebo { shader } => Ok(ProcessorInstance::Libplacebo(libplacebo::LibplaceboFilter::new(
            info,
            out_width,
            out_height,
            cfg.device_index,
            shader,
        )?)),
        #[cfg(feature = "ncnn")]
        Processor::RealEsrgan { .. } | Processor::RealCugan { .. } | Processor::Rife { .. } => ncnn::create(cfg),
        #[cfg(not(feature = "ncnn"))]
        other => Err(Error::Config(format!(
            "The '{}' processor needs the 'ncnn' feature, which this build does not include.",
            other.name()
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
        };
        assert_eq!(output_dimensions(&cfg, 1920, 1080).unwrap(), (3840, 2160));
        cfg.width = Some(2560);
        cfg.height = Some(1440);
        assert_eq!(output_dimensions(&cfg, 1920, 1080).unwrap(), (2560, 1440));
        cfg.width = None;
        cfg.height = None;
        assert!(output_dimensions(&cfg, 40_000, 1080).is_err());
        cfg.processor = Processor::Libplacebo { shader: "anime4k-v4-a".into() };
        assert!(output_dimensions(&cfg, 1920, 1080).is_err());
    }
}
