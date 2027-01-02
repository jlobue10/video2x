//! Video2X processing library.
//!
//! A video is decoded with FFmpeg, run through a processor (an upscaling model,
//! a frame interpolation model or a GLSL shader pipeline) and encoded again,
//! keeping audio, subtitles, chapters and metadata.

pub mod config;
pub mod convert;
pub mod decoder;
#[cfg(feature = "download")]
pub mod download;
pub mod encoder;
pub mod error;
pub mod exit;
pub mod ff;
pub mod pipeline;
pub mod processors;
pub mod resources;
pub mod resume;

pub use config::{EncoderConfig, Processor, ProcessorConfig};
pub use error::{Error, Result};
pub use pipeline::{Control, State, VideoProcessor};

/// Version of this library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
