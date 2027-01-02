//! ONNX Runtime backend: runtime loading, execution provider selection and a
//! tiled single-image upscaler for models in ONNX format.
//!
//! ONNX Runtime is not linked at build time. Its shared library is loaded the
//! first time an ONNX model is used, from the folder given in the configuration,
//! the `VIDEO2X_ONNXRUNTIME` environment variable, or an `onnxruntime` folder
//! in one of the resource directories.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider as _};
use ort::logging::LogLevel;
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};

use super::ImageFilter;
use crate::config::{OnnxProvider, OnnxRuntimeConfig, Processor, ProcessorConfig};
use crate::convert::{Depth, Image};
use crate::error::{Error, Result};
use crate::resources::find_resource;

/// File name of the ONNX Runtime shared library on this platform.
pub const RUNTIME_LIBRARY: &str = if cfg!(windows) {
    "onnxruntime.dll"
} else if cfg!(target_os = "macos") {
    "libonnxruntime.dylib"
} else {
    "libonnxruntime.so"
};

/// Context (in input pixels) added around every tile and cut off afterwards,
/// so tile borders do not show.
const TILE_PAD: usize = 16;
/// Tile sides are rounded up to a multiple of this; window-based models
/// (SwinIR, HAT, DAT, ...) need it.
const TILE_ALIGN: usize = 16;
/// Default tile size for models with a free input size.
const DEFAULT_TILE: usize = 512;

pub(crate) fn ort_err(context: &str, e: impl std::fmt::Display) -> Error {
    Error::Processor(format!("{context}: {e}"))
}

/// Resolve the ONNX Runtime library from an explicit file / folder, the
/// environment or the resource folders.
pub fn locate_runtime(explicit: Option<&Path>) -> Result<PathBuf> {
    let from_path = |p: &Path| -> Option<PathBuf> {
        if p.is_dir() {
            let f = p.join(RUNTIME_LIBRARY);
            f.is_file().then_some(f)
        } else {
            p.is_file().then(|| p.to_path_buf())
        }
    };
    if let Some(p) = explicit {
        return from_path(p).ok_or_else(|| {
            Error::Resource(format!("ONNX Runtime library not found at '{}' (expected {RUNTIME_LIBRARY})", p.display()))
        });
    }
    if let Some(p) = std::env::var_os("VIDEO2X_ONNXRUNTIME").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(p);
        return from_path(&p).ok_or_else(|| {
            Error::Resource(format!(
                "VIDEO2X_ONNXRUNTIME points to '{}', which holds no {RUNTIME_LIBRARY}",
                p.display()
            ))
        });
    }
    if let Some(p) = find_resource(&Path::new("onnxruntime").join(RUNTIME_LIBRARY)) {
        return Ok(p);
    }
    // On Unix the system loader may know the library. On Windows a bare name
    // would pick up the old copy in System32, which cannot run these models.
    if cfg!(unix) {
        return Ok(PathBuf::from(RUNTIME_LIBRARY));
    }
    Err(Error::Resource(format!(
        "ONNX Runtime was not found. Put {RUNTIME_LIBRARY} (with its provider libraries) in an 'onnxruntime' folder \
         next to the program, or set VIDEO2X_ONNXRUNTIME or --onnxruntime to its folder."
    )))
}

/// Whether ONNX Runtime is there to be loaded: as a file where
/// [`locate_runtime`] looks, or (Unix) in one of the folders the system's
/// loader searches.
pub fn runtime_found() -> bool {
    let Ok(library) = locate_runtime(None) else { return false };
    if library.is_file() {
        return true;
    }
    // A bare name left to the loader.
    let from_env = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
    let usual = ["/usr/lib", "/usr/lib64", "/usr/local/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"];
    std::env::split_paths(&from_env)
        .chain(usual.iter().map(PathBuf::from))
        .any(|dir| !dir.as_os_str().is_empty() && dir.join(&library).is_file())
}

#[cfg(windows)]
fn add_dll_directory(dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: the string is NUL-terminated. This adds the runtime's folder to
    // the DLL search path, so the provider libraries find CUDA / cuDNN there.
    unsafe {
        SetDllDirectoryW(wide.as_ptr());
    }
}

/// The process-wide ONNX Runtime environment (created on first use).
pub fn environment(cfg: &OnnxRuntimeConfig) -> Result<&'static Environment> {
    static ENV: Mutex<Option<&'static Environment>> = Mutex::new(None);
    let mut slot = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = *slot {
        return Ok(env);
    }
    let library = locate_runtime(cfg.library.as_deref())?;
    log::debug!("Loading ONNX Runtime from {}", library.display());
    #[cfg(windows)]
    if let Some(dir) = library.parent().filter(|d| !d.as_os_str().is_empty()) {
        add_dll_directory(dir);
    }
    let builder = ort::init_from(&library)
        .map_err(|e| Error::Resource(format!("Failed to load ONNX Runtime from '{}': {e}", library.display())))?;
    let env = builder.with_name("video2x").build().map_err(|e| ort_err("Failed to start ONNX Runtime", e))?;
    // Diagnostics: VIDEO2X_ORT_LOG=warning|info|verbose shows ONNX Runtime's
    // own messages (TensorRT's included).
    env.set_log_level(match std::env::var("VIDEO2X_ORT_LOG").as_deref() {
        Ok("verbose") => LogLevel::Verbose,
        Ok("info") => LogLevel::Info,
        Ok("warning") => LogLevel::Warning,
        _ => LogLevel::Error,
    });
    let env: &'static Environment = Box::leak(Box::new(env));
    *slot = Some(env);
    Ok(env)
}

/// The provider a session actually runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveProvider {
    TensorRt,
    Cuda,
    DirectMl,
    Cpu,
}

impl ActiveProvider {
    pub fn label(self) -> &'static str {
        match self {
            ActiveProvider::TensorRt => "TensorRT",
            ActiveProvider::Cuda => "CUDA",
            ActiveProvider::DirectMl => "DirectML",
            ActiveProvider::Cpu => "CPU",
        }
    }

    /// Memory description for keeping tensors on the provider's device.
    pub fn device_memory(self, device: u32) -> Result<MemoryInfo<'static>> {
        let (dev, id) = match self {
            ActiveProvider::TensorRt | ActiveProvider::Cuda => (AllocationDevice::CUDA, device as i32),
            // DirectML tensors are fetched through the CPU.
            ActiveProvider::DirectMl | ActiveProvider::Cpu => (AllocationDevice::CPU, 0),
        };
        MemoryInfo::new(dev, id, AllocatorType::Device, MemoryType::Default)
            .map_err(|e| ort_err("Failed to describe device memory", e))
    }
}

/// Per-session tuning.
#[derive(Debug, Clone, Default)]
pub struct SessionTuning {
    /// Let cuDNN try every convolution algorithm (slow start, faster and often
    /// leaner afterwards). Worth it for 3D convolutions.
    pub exhaustive_conv_search: bool,
    /// Give memory back to the device after each run instead of keeping the
    /// arena at its peak size (for models sharing one GPU).
    pub lean_memory: bool,
    /// Named (symbolic) dimensions of the model to set to constants, so shape
    /// computations fold away.
    pub fixed_dims: Vec<(String, i64)>,
    /// Where TensorRT keeps its compiled engines (default: a `tensorrt-cache`
    /// folder beside the model).
    pub engine_cache: Option<PathBuf>,
}

/// Whether the TensorRT libraries sit beside ONNX Runtime, so its TensorRT
/// provider works without further setup.
pub fn tensorrt_available(rt: &OnnxRuntimeConfig) -> bool {
    let Ok(library) = locate_runtime(rt.library.as_deref()) else { return false };
    let Some(dir) = library.parent() else { return false };
    let (provider, tensorrt) = if cfg!(windows) {
        ("onnxruntime_providers_tensorrt.dll", "nvinfer_10.dll")
    } else {
        ("libonnxruntime_providers_tensorrt.so", "libnvinfer.so.10")
    };
    dir.join(provider).is_file() && dir.join(tensorrt).is_file()
}

fn cache_dir(model: &Path) -> PathBuf {
    model.parent().map_or_else(|| PathBuf::from("."), Path::to_path_buf).join("tensorrt-cache")
}

fn register_provider(
    builder: &mut SessionBuilder,
    provider: ActiveProvider,
    device: u32,
    model: &Path,
    tuning: &SessionTuning,
) -> std::result::Result<(), String> {
    let device_id = device as i32;
    let result = match provider {
        ActiveProvider::TensorRt => {
            let dir = tuning.engine_cache.clone().unwrap_or_else(|| cache_dir(model));
            let _ = std::fs::create_dir_all(&dir);
            ep::TensorRT::default()
                .with_device_id(device_id)
                .with_fp16(true)
                .with_engine_cache(true)
                .with_engine_cache_path(dir.to_string_lossy())
                .with_timing_cache(true)
                .with_timing_cache_path(dir.to_string_lossy())
                .register(builder)
        }
        ActiveProvider::Cuda => {
            let search = match std::env::var("VIDEO2X_ORT_CONV_SEARCH").as_deref() {
                Ok("exhaustive") => ep::cuda::ConvAlgorithmSearch::Exhaustive,
                Ok("heuristic") => ep::cuda::ConvAlgorithmSearch::Heuristic,
                Ok("default") => ep::cuda::ConvAlgorithmSearch::Default,
                _ if tuning.exhaustive_conv_search => ep::cuda::ConvAlgorithmSearch::Exhaustive,
                _ => ep::cuda::ConvAlgorithmSearch::Heuristic,
            };
            let mut cuda = ep::CUDA::default()
                .with_device_id(device_id)
                .with_conv_algorithm_search(search)
                .with_conv_max_workspace(!tuning.lean_memory);
            if tuning.lean_memory {
                cuda = cuda.with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested);
            }
            cuda.register(builder)
        }
        ActiveProvider::DirectMl => ep::DirectML::default().with_device_id(device_id).register(builder),
        ActiveProvider::Cpu => Ok(()),
    };
    result.map_err(|e| e.to_string())
}

/// `y = Identity(x)` for one float, as an ONNX model (IR version 8, opset 13).
const IDENTITY_MODEL: [u8; 66] = [
    0x08, 0x08, 0x3a, 0x3a, 0x0a, 0x10, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x08, 0x49, 0x64, 0x65, 0x6e, 0x74,
    0x69, 0x74, 0x79, 0x12, 0x04, 0x70, 0x6f, 0x6f, 0x6c, 0x5a, 0x0f, 0x0a, 0x01, 0x78, 0x12, 0x0a, 0x0a, 0x08, 0x08,
    0x01, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x01, 0x62, 0x0f, 0x0a, 0x01, 0x79, 0x12, 0x0a, 0x0a, 0x08, 0x08, 0x01, 0x12,
    0x04, 0x0a, 0x02, 0x08, 0x01, 0x42, 0x02, 0x10, 0x0d,
];

/// Open a CUDA session that computes nothing (`y = x` for one float). ONNX
/// Runtime has device memory pools only as part of a session, and a pool
/// gives unused memory back only at the end of a run of its session. This
/// session is such a pool for tensors that several graphs share: a run of it
/// costs one copied number and returns what was freed to the GPU.
pub fn open_pool_session(rt: &OnnxRuntimeConfig, device: u32) -> Result<Session> {
    let env = environment(rt)?;
    let configure = |e| ort_err("Failed to configure the ONNX Runtime session", e);
    let mut builder = Session::builder(env)
        .map_err(|e| ort_err("Failed to create an ONNX Runtime session", e))?
        .with_memory_pattern(false)
        .map_err(configure)?;
    let tuning = SessionTuning { lean_memory: true, ..SessionTuning::default() };
    register_provider(&mut builder, ActiveProvider::Cuda, device, Path::new(""), &tuning)
        .map_err(|e| Error::Processor(format!("Failed to open a CUDA memory pool: {e}")))?;
    builder.commit_from_memory(&IDENTITY_MODEL).map_err(|e| ort_err("Failed to open a CUDA memory pool", e))
}

/// Open a model on the requested provider (or the best available one).
pub fn open_session(
    rt: &OnnxRuntimeConfig,
    device: u32,
    model: &Path,
    tuning: &SessionTuning,
) -> Result<(Session, ActiveProvider)> {
    let env = environment(rt)?;
    let candidates: &[ActiveProvider] = match rt.provider {
        OnnxProvider::Auto => &[ActiveProvider::Cuda, ActiveProvider::DirectMl, ActiveProvider::Cpu],
        OnnxProvider::TensorRt => &[ActiveProvider::TensorRt],
        OnnxProvider::Cuda => &[ActiveProvider::Cuda],
        OnnxProvider::DirectMl => &[ActiveProvider::DirectMl],
        OnnxProvider::Cpu => &[ActiveProvider::Cpu],
    };

    let mut failures = Vec::new();
    for &provider in candidates {
        let mut builder = Session::builder(env)
            .map_err(|e| ort_err("Failed to create an ONNX Runtime session", e))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| ort_err("Failed to configure the ONNX Runtime session", e))?;
        if tuning.lean_memory || provider == ActiveProvider::DirectMl {
            // DirectML requires memory patterns off; the lean mode wants it too.
            builder = builder
                .with_memory_pattern(false)
                .map_err(|e| ort_err("Failed to configure the ONNX Runtime session", e))?;
        }
        for (name, size) in &tuning.fixed_dims {
            builder = builder
                .with_dimension_override(name, *size)
                .map_err(|e| ort_err("Failed to configure the ONNX Runtime session", e))?;
        }
        if provider == ActiveProvider::DirectMl {
            builder = builder
                .with_parallel_execution(false)
                .map_err(|e| ort_err("Failed to configure the ONNX Runtime session", e))?;
        }
        // Diagnostics: VIDEO2X_ORT_PROFILE=<file prefix> writes ONNX Runtime's
        // per-node timing profile.
        if let Some(prefix) = std::env::var_os("VIDEO2X_ORT_PROFILE").filter(|v| !v.is_empty()) {
            builder = builder
                .with_profiling(PathBuf::from(prefix))
                .map_err(|e| ort_err("Failed to configure the ONNX Runtime session", e))?;
        }
        if let Err(e) = register_provider(&mut builder, provider, device, model, tuning) {
            failures.push(format!("{}: {e}", provider.label()));
            continue;
        }
        // TensorRT runs what it cannot take on CUDA.
        if provider == ActiveProvider::TensorRt {
            let _ = register_provider(&mut builder, ActiveProvider::Cuda, device, model, tuning);
        }
        match builder.commit_from_file(model) {
            Ok(session) => {
                if provider == ActiveProvider::Cpu && rt.provider == OnnxProvider::Auto {
                    log::warn!(
                        "No GPU provider is available in this ONNX Runtime ({}); running on the CPU, which is slow",
                        failures.join("; ")
                    );
                }
                return Ok((session, provider));
            }
            Err(e) => failures.push(format!("{}: {e}", provider.label())),
        }
    }
    Err(Error::Processor(format!("Failed to load ONNX model '{}': {}", model.display(), failures.join("; "))))
}

/// Write a copy of `model` to `out` in which the named dimensions in `fixed`
/// are constants and everything that follows from them (shape arithmetic,
/// branches on sizes) is folded away. TensorRT needs such a graph when the
/// original computes its shapes at run time.
pub fn write_static_model(rt: &OnnxRuntimeConfig, model: &Path, out: &Path, fixed: &[(String, i64)]) -> Result<()> {
    let env = environment(rt)?;
    let cfg_err = |e: ort::Error| ort_err("Failed to prepare a fixed-size copy of the model", e);
    let step = |src: &Path, dst: &Path, fixed: &[(String, i64)]| -> Result<u64> {
        let mut builder = Session::builder(env)
            .map_err(cfg_err)?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(|e| cfg_err(e.into()))?
            .with_optimized_model_path(dst)
            .map_err(|e| cfg_err(e.into()))?;
        for (name, size) in fixed {
            builder = builder.with_dimension_override(name, *size).map_err(|e| cfg_err(e.into()))?;
        }
        builder.commit_from_file(src).map_err(cfg_err)?;
        Ok(std::fs::metadata(dst)?.len())
    };
    // One pass folds what is known so far, which makes more known: repeat
    // until nothing changes.
    let tmp = |i: usize| out.with_extension(format!("pass{i}.tmp"));
    let mut size = step(model, &tmp(0), fixed)?;
    let mut last = 0;
    for i in 1..8 {
        let next = step(&tmp(i - 1), &tmp(i), &[])?;
        let _ = std::fs::remove_file(tmp(i - 1));
        last = i;
        if next == size {
            break;
        }
        size = next;
    }
    std::fs::rename(tmp(last), out)?;
    Ok(())
}

/// Resolve a model given as a path or as a name under `models/onnx`.
pub fn locate_model(model: &str) -> Result<PathBuf> {
    let direct = Path::new(model);
    if direct.is_file() {
        return Ok(direct.to_path_buf());
    }
    let mut rel = Path::new("models").join("onnx").join(model);
    if rel.extension().is_none() {
        rel.set_extension("onnx");
    }
    find_resource(&rel).ok_or_else(|| {
        Error::Resource(format!("ONNX model not found: '{model}' (not a file, and no {} either)", rel.display()))
    })
}

/// Round `v` up to a multiple of `m`.
pub(crate) fn round_up(v: usize, m: usize) -> usize {
    v.div_ceil(m) * m
}

/// The tiles covering `len` pixels with cores of `tile` pixels: `(start, end)`.
pub(crate) fn tile_spans(len: usize, tile: usize) -> Vec<(usize, usize)> {
    if tile == 0 || tile >= len {
        return vec![(0, len)];
    }
    (0..len).step_by(tile).map(|s| (s, (s + tile).min(len))).collect()
}

/// Copy a window of a BGR image into a planar RGB float buffer in [0, 1].
/// The window may reach outside the image; edge pixels are repeated there.
pub(crate) fn window_to_rgb_planes(image: &Image, x0: i64, y0: i64, w: usize, h: usize) -> Vec<f32> {
    let (iw, ih) = (image.width() as i64, image.height() as i64);
    let row = image.row_samples();
    let mut out = vec![0f32; 3 * w * h];
    let plane = w * h;
    let xs: Vec<usize> = (0..w as i64).map(|x| (x0 + x).clamp(0, iw - 1) as usize * 3).collect();
    for y in 0..h {
        let sy = (y0 + y as i64).clamp(0, ih - 1) as usize;
        let base = y * w;
        if let Some(px) = image.as_u8() {
            let line = &px[sy * row..(sy + 1) * row];
            for (x, &sx) in xs.iter().enumerate() {
                out[base + x] = f32::from(line[sx + 2]) / 255.0;
                out[plane + base + x] = f32::from(line[sx + 1]) / 255.0;
                out[2 * plane + base + x] = f32::from(line[sx]) / 255.0;
            }
        } else if let Some(px) = image.as_u16() {
            let line = &px[sy * row..(sy + 1) * row];
            for (x, &sx) in xs.iter().enumerate() {
                out[base + x] = f32::from(line[sx + 2]) / 65_535.0;
                out[plane + base + x] = f32::from(line[sx + 1]) / 65_535.0;
                out[2 * plane + base + x] = f32::from(line[sx]) / 65_535.0;
            }
        }
    }
    out
}

/// Write a region of planar RGB floats in [0, 1] into a BGR image.
///
/// `planes` holds three `src_w * src_h` planes; the `w * h` region starting at
/// `(src_x, src_y)` goes to `(dst_x, dst_y)` in `image`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rgb_planes_to_image(
    planes: &[f32],
    src_w: usize,
    src_h: usize,
    src_x: usize,
    src_y: usize,
    w: usize,
    h: usize,
    image: &mut Image,
    dst_x: usize,
    dst_y: usize,
) {
    let plane = src_w * src_h;
    let row = image.row_samples();
    let (r, g, b) = (&planes[..plane], &planes[plane..2 * plane], &planes[2 * plane..3 * plane]);
    for y in 0..h {
        let s = (src_y + y) * src_w + src_x;
        let d = (dst_y + y) * row + dst_x * 3;
        if let Some(px) = image.as_u8_mut() {
            let line = &mut px[d..d + w * 3];
            for x in 0..w {
                line[x * 3] = (b[s + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                line[x * 3 + 1] = (g[s + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                line[x * 3 + 2] = (r[s + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        } else if let Some(px) = image.as_u16_mut() {
            let line = &mut px[d..d + w * 3];
            for x in 0..w {
                line[x * 3] = (b[s + x].clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16;
                line[x * 3 + 1] = (g[s + x].clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16;
                line[x * 3 + 2] = (r[s + x].clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16;
            }
        }
    }
}

/// A single-image upscaling / restoration model (`[1, 3, H, W]` RGB in [0, 1]
/// in, `[1, 3, H * s, W * s]` out), run tile by tile.
pub struct OnnxUpscaler {
    session: Session,
    input: String,
    output: String,
    /// The model takes and returns half-precision floats.
    half: bool,
    /// Fixed input height and width, for models exported with a static shape.
    fixed: Option<(usize, usize)>,
    scale: u32,
    /// Core tile size in input pixels (0 = whole frame).
    tile: usize,
}

impl OnnxUpscaler {
    pub fn new(cfg: &ProcessorConfig, model: &str, expected_scale: Option<u32>) -> Result<Self> {
        let path = locate_model(model)?;
        let (session, provider) = open_session(&cfg.onnx, cfg.device_index, &path, &SessionTuning::default())?;

        let bad_model = |what: &str| Error::Processor(format!("Unsupported ONNX model '{}': {what}", path.display()));
        let input = session.inputs().first().ok_or_else(|| bad_model("it has no inputs"))?;
        let output = session.outputs().first().ok_or_else(|| bad_model("it has no outputs"))?;
        if session.inputs().len() != 1 {
            return Err(bad_model("it has more than one input (only single-image models are supported)"));
        }
        let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
            return Err(bad_model("its input is not a tensor"));
        };
        let half = match ty {
            TensorElementType::Float32 => false,
            TensorElementType::Float16 => true,
            other => return Err(bad_model(&format!("its input type is {other:?}, not float"))),
        };
        if shape.len() != 4 || (shape[1] != 3 && shape[1] > 0) {
            return Err(bad_model(&format!("its input shape is {shape:?}, expected [N, 3, H, W]")));
        }
        let fixed = (shape[2] > 0 && shape[3] > 0).then(|| (shape[2] as usize, shape[3] as usize));
        if let Some((h, w)) = fixed {
            if h <= 2 * TILE_PAD || w <= 2 * TILE_PAD {
                return Err(bad_model(&format!("its fixed input size {w}x{h} is too small to tile")));
            }
        }
        let (input, output) = (input.name().to_owned(), output.name().to_owned());

        let tile = match (fixed, cfg.tile_size) {
            (Some(_), _) => 0,
            (None, Some(t)) => t as usize,
            (None, None) => DEFAULT_TILE,
        };
        let mut this = OnnxUpscaler { session, input, output, half, fixed, scale: 1, tile };

        // Measure the scale factor with one small tile.
        let (ph, pw) = fixed.unwrap_or((64, 64));
        let (oh, ow, _) = this.run(vec![0.5; 3 * ph * pw], ph, pw)?;
        if oh % ph != 0 || ow % pw != 0 || oh / ph != ow / pw || oh < ph {
            return Err(bad_model(&format!(
                "a {pw}x{ph} input gave a {ow}x{oh} output, which is not an integer scale"
            )));
        }
        this.scale = (oh / ph) as u32;
        if let Some(expected) = expected_scale {
            if expected != this.scale {
                return Err(Error::Config(format!(
                    "The ONNX model scales by {}, but a scaling factor of {expected} was requested.",
                    this.scale
                )));
            }
        }
        log::info!(
            "ONNX model: {} ({}x, {}{}) on {}",
            path.file_name().unwrap_or_default().to_string_lossy(),
            this.scale,
            if half { "half precision" } else { "single precision" },
            match fixed {
                Some((h, w)) => format!(", fixed {w}x{h} input"),
                None => String::new(),
            },
            provider.label()
        );
        Ok(this)
    }

    /// Run one `[1, 3, h, w]` tile; returns the output height, width and planes.
    fn run(&mut self, planes: Vec<f32>, h: usize, w: usize) -> Result<(usize, usize, Vec<f32>)> {
        let shape = [1usize, 3, h, w];
        let err = |e: ort::Error| ort_err("ONNX inference failed", e);
        let outputs = if self.half {
            let data: Vec<half::f16> = planes.iter().map(|&v| half::f16::from_f32(v)).collect();
            let tensor = Tensor::from_array((shape, data)).map_err(err)?;
            self.session.run(ort::inputs![self.input.as_str() => tensor]).map_err(err)?
        } else {
            let tensor = Tensor::from_array((shape, planes)).map_err(err)?;
            self.session.run(ort::inputs![self.input.as_str() => tensor]).map_err(err)?
        };
        let value = outputs
            .get(self.output.as_str())
            .ok_or_else(|| Error::Processor("The ONNX model returned no output".into()))?;
        let (dims, data): (Vec<i64>, Vec<f32>) = if self.half {
            let (s, d) = value.try_extract_tensor::<half::f16>().map_err(err)?;
            (s.to_vec(), d.iter().map(|v| v.to_f32()).collect())
        } else {
            let (s, d) = value.try_extract_tensor::<f32>().map_err(err)?;
            (s.to_vec(), d.to_vec())
        };
        if dims.len() != 4 || dims[0] != 1 || dims[1] != 3 || dims[2] <= 0 || dims[3] <= 0 {
            return Err(Error::Processor(format!("Unexpected ONNX output shape {dims:?}, expected [1, 3, H, W]")));
        }
        Ok((dims[2] as usize, dims[3] as usize, data))
    }
}

impl ImageFilter for OnnxUpscaler {
    fn push(&mut self, image: Arc<Image>) -> Result<Vec<Image>> {
        let (w, h) = (image.width() as usize, image.height() as usize);
        if w == 0 || h == 0 {
            return Err(Error::Processor("Empty image".into()));
        }
        let s = self.scale as usize;
        let mut out = Image::with_depth((w * s) as u32, (h * s) as u32, image.depth());

        let (core_w, core_h) = match self.fixed {
            Some((fh, fw)) => (fw - 2 * TILE_PAD, fh - 2 * TILE_PAD),
            None => (self.tile, self.tile),
        };
        for (y0, y1) in tile_spans(h, core_h) {
            for (x0, x1) in tile_spans(w, core_w) {
                // The model sees the tile plus some context on every side.
                let (tw, th) = match self.fixed {
                    Some((fh, fw)) => (fw, fh),
                    None => {
                        (round_up(x1 - x0 + 2 * TILE_PAD, TILE_ALIGN), round_up(y1 - y0 + 2 * TILE_PAD, TILE_ALIGN))
                    }
                };
                let planes =
                    window_to_rgb_planes(&image, x0 as i64 - TILE_PAD as i64, y0 as i64 - TILE_PAD as i64, tw, th);
                let (oh, ow, result) = self.run(planes, th, tw)?;
                if oh != th * s || ow != tw * s {
                    return Err(Error::Processor(format!(
                        "The ONNX model returned {ow}x{oh} for a {tw}x{th} tile (expected {}x{})",
                        tw * s,
                        th * s
                    )));
                }
                rgb_planes_to_image(
                    &result,
                    ow,
                    oh,
                    TILE_PAD * s,
                    TILE_PAD * s,
                    (x1 - x0) * s,
                    (y1 - y0) * s,
                    &mut out,
                    x0 * s,
                    y0 * s,
                );
            }
        }
        Ok(vec![out])
    }

    fn scale(&self) -> u32 {
        self.scale
    }

    fn max_depth(&self) -> Depth {
        Depth::Sixteen
    }
}

/// Build the ONNX image upscaler for a configuration.
pub fn create(cfg: &ProcessorConfig) -> Result<OnnxUpscaler> {
    match &cfg.processor {
        Processor::Onnx { model, scale } => OnnxUpscaler::new(cfg, model, *scale),
        other => Err(Error::Config(format!("Internal error: '{}' is not an ONNX image model", other.name()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_frame_once() {
        assert_eq!(tile_spans(100, 0), vec![(0, 100)]);
        assert_eq!(tile_spans(100, 200), vec![(0, 100)]);
        assert_eq!(tile_spans(100, 40), vec![(0, 40), (40, 80), (80, 100)]);
        assert_eq!(round_up(33, 16), 48);
        assert_eq!(round_up(32, 16), 32);
    }

    #[test]
    fn planes_round_trip_and_repeat_edges() {
        let mut img = Image::new(3, 2);
        // BGR pixels with distinct values.
        for (i, v) in img.pixels_mut().iter_mut().enumerate() {
            *v = (i * 10) as u8;
        }
        // A window one pixel larger than the image on every side.
        let planes = window_to_rgb_planes(&img, -1, -1, 5, 4);
        // Top-left corner repeats pixel (0, 0): B=0, G=10, R=20.
        assert!((planes[0] - 20.0 / 255.0).abs() < 1e-6);
        assert!((planes[20] - 10.0 / 255.0).abs() < 1e-6);
        assert!((planes[40] - 0.0).abs() < 1e-6);
        // Bottom-right corner repeats pixel (2, 1): B=150, G=160, R=170.
        assert!((planes[19] - 170.0 / 255.0).abs() < 1e-6);

        // Writing the inner region back reproduces the image.
        let mut back = Image::new(3, 2);
        rgb_planes_to_image(&planes, 5, 4, 1, 1, 3, 2, &mut back, 0, 0);
        assert_eq!(back.pixels(), img.pixels());

        // 16-bit images use the full range.
        let mut deep = Image::with_depth(1, 1, Depth::Sixteen);
        deep.as_u16_mut().unwrap().copy_from_slice(&[65_535, 32_768, 0]);
        let p = window_to_rgb_planes(&deep, 0, 0, 1, 1);
        assert_eq!(p[2], 1.0);
        let mut deep_back = Image::with_depth(1, 1, Depth::Sixteen);
        rgb_planes_to_image(&p, 1, 1, 0, 0, 1, 1, &mut deep_back, 0, 0);
        assert_eq!(deep_back.as_u16().unwrap(), &[65_535, 32_768, 0]);
    }

    #[test]
    fn runtime_lookup_reports_missing_library() {
        let missing = Path::new("definitely-not-a-real-folder-for-onnxruntime");
        let err = locate_runtime(Some(missing)).unwrap_err().to_string();
        assert!(err.contains("not found"), "{err}");
        assert!(locate_model("definitely-not-a-real-model").is_err());
    }
}
