use std::os::raw::c_int;

/// Errors produced by the processing library.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An FFmpeg call failed.
    #[error("{context}: {message}")]
    Ffmpeg { context: String, code: c_int, message: String },
    /// The configuration is invalid or incomplete.
    #[error("{0}")]
    Config(String),
    /// A model, shader or other resource could not be found or loaded.
    #[error("{0}")]
    Resource(String),
    /// The processor (model inference or filter) failed.
    #[error("{0}")]
    Processor(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl Error {
    pub fn ffmpeg(context: impl Into<String>, code: c_int) -> Self {
        Error::Ffmpeg { context: context.into(), code, message: crate::ff::err_string(code) }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
