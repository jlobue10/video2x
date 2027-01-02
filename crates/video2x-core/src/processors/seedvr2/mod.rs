//! SeedVR2: one-step diffusion video restoration and super-resolution.
//!
//! Unlike the GAN upscalers, SeedVR2 re-synthesizes detail for real-world
//! footage (faces, skin, foliage) from a whole clip of frames at once. It runs
//! from ONNX graphs through ONNX Runtime:
//!
//! 1. the frames are resized to the output size (the model restores, it does
//!    not enlarge), or to a smaller size of the same shape when a restore
//!    height is set; the encoder stage then enlarges the result, which costs
//!    next to nothing beside the model,
//! 2. a causal 3D VAE encodes the clip to latents, tile by tile,
//! 3. the diffusion transformer removes the degradation in a single step,
//! 4. the VAE decodes the latents back to frames, tile by tile,
//! 5. the overall colour is pulled back to the source (wavelet colour fix).
//!
//! Long videos are processed as overlapping clips that are cross-faded.
//!
//! The model is SeedVR2-3B by ByteDance (Apache-2.0); the graph layout and the
//! glue around it follow the ONNX export's reference `pipeline.py` (Apache-2.0).

// The tensor loops below index several buffers with the same coordinates;
// plain index loops read better there than iterator chains.
#![allow(clippy::needless_range_loop)]

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{RunOptions, Session};
use ort::value::{DynValue, Tensor, ValueType};

use super::onnx::{self, ort_err, rgb_planes_to_image, round_up, window_to_rgb_planes, ActiveProvider, SessionTuning};
use super::{gpumem, Cancel, ImageFilter};
use crate::config::{seedvr2_restore_size, ColorFix, OnnxProvider, Processor, ProcessorConfig};
use crate::convert::{Depth, Image, Resizer};
use crate::error::{Error, Result};
use crate::resources::find_resource;

pub mod colorfix;
pub mod rng;
pub mod tiles;
pub mod windows;

/// The VAE's latent scaling factor.
const VAE_SCALE: f32 = 0.9152;
/// Latent channels.
const LATENT: usize = 16;
/// The VAE shrinks each side by this factor.
const SPATIAL: usize = 8;
/// Frame sides must be multiples of this (VAE factor x transformer patch).
const SIDE_ALIGN: usize = 16;
/// Default VAE tile size in pixels, and the least neighbouring tiles share.
/// The VAE's memory grows with the tile area (about 6 GB at 256 px on CUDA),
/// and small tiles are also the fastest per pixel. Seams stay invisible down
/// to 16 px of overlap; 32 leaves a margin.
const DEFAULT_TILE: usize = 256;
const TILE_OVERLAP: usize = 32;
/// The transformer runs on tiles of at most this many latent units per side
/// (1024 px, close to the 720p frames it was trained on), sharing 16 (128 px).
const DIT_TILE: usize = 128;
const DIT_OVERLAP: usize = 16;
/// Free video memory the model needs at its default settings: on CUDA alone,
/// and with the VAE compiled by TensorRT, whose engines keep their working
/// memory while the transformer runs (15.5 GiB measured at its peak, and
/// room for what other programs take meanwhile).
pub const CUDA_MEMORY: u64 = 17 << 30;
pub const TENSORRT_MEMORY: u64 = 19 << 30;
/// The larger tile TensorRT engines are also made for, and the free video
/// memory it takes (18.7 GiB measured at its peak). Tiles are squares of one
/// size that overlap, so a frame is covered with more or less waste:
/// 1440x1080 takes 35 tiles of 256 px or 12 of 384 px, a quarter fewer pixels
/// for the VAE, while 3840x2160 is covered best by the small ones.
const LARGE_TILE: usize = 384;
const LARGE_TILE_MEMORY: u64 = 22 << 30;
/// The transformer's memory grows with its tile, steeply near the largest
/// (2.3 GiB more at 128x128 latent units than at 128x98): the larger VAE
/// tile then needs this much more.
const LARGE_DIT_TILE_AREA: usize = 128 * 98;
const LARGE_DIT_TILE_MEMORY: u64 = 3 << 30;
/// Clips of this many frames are restored together when no length is asked
/// for, the VAE runs on TensorRT and there is room: 29 of 33 frames are new
/// instead of 17 of 21, which makes a frame about a tenth cheaper, and longer
/// clips are steadier over time.
///
/// The transformer's memory for them does not follow a simple rule, so the
/// limits are what was measured on a 32 GB card: 23.5 GiB at the peak while
/// its tiles are no larger than 128x76 latent units (1920x1080, 1440x1080,
/// 1280x720 and smaller frames), 24.7 GiB at 120x90, the whole card at
/// 128x98 (1920x1440), and a failed run at 128x128.
const LONG_CLIP: usize = 33;
const LONG_CLIP_MEMORY: u64 = 26 << 30;
const LONG_CLIP_DIT_TILE_AREA: usize = 128 * 76;

/// Number of frames the model sees for `frames` real ones: 4n + 1, at least 5.
pub fn padded_frame_count(frames: usize) -> usize {
    let n = frames.max(5);
    (n - 1).div_ceil(4) * 4 + 1
}

/// Latent frames for a padded frame count.
fn latent_frames(padded: usize) -> usize {
    (padded - 1) / 4 + 1
}

/// The files a model folder holds.
pub const MODEL_FILES: [&str; 6] =
    ["dit.onnx", "dit.onnx.data", "vae_enc_first.onnx", "vae_enc_next.onnx", "vae_dec_first.onnx", "vae_dec_next.onnx"];

/// Find the folder holding the model's graphs.
pub fn locate_model(model: &str) -> Result<PathBuf> {
    let direct = Path::new(model);
    if direct.join("dit.onnx").is_file() {
        return Ok(direct.to_path_buf());
    }
    let rel = Path::new("models").join(model).join("dit.onnx");
    find_resource(&rel).and_then(|p| p.parent().map(Path::to_path_buf)).ok_or_else(|| {
        Error::Resource(format!(
            "SeedVR2 model not found: '{model}' is not a folder with the ONNX graphs, and there is no {} either",
            rel.display()
        ))
    })
}

struct Graph {
    session: Session,
    /// Number of `new_mem*` outputs (0 for the transformer).
    memories: usize,
    /// The sizes of the `new_mem*` outputs, when the graph fixes them all.
    memory_shapes: Option<Vec<Vec<i64>>>,
}

/// What a causal VAE carries from one slice of a tile to the next: the tails
/// of its causal convolutions, which stay on the device.
enum Memories {
    /// Allocated by the graph at every slice (graphs with free sizes).
    PerSlice(Vec<DynValue>),
    /// Two sets of a fixed size from the [`MemoryPool`], allocated once for
    /// all tiles of a pass: each slice reads one set and writes the other.
    Fixed { read: Vec<Tensor<f32>>, write: Vec<Tensor<f32>> },
}

/// Video memory for the VAE's fixed memories.
///
/// ONNX Runtime gives every session a device memory pool of its own that
/// grows to the session's peak and keeps it. Memories that each slice
/// allocates anew therefore cost each of the four TensorRT VAE graphs a pool
/// as large as its peak: 5.4 GB together at 256 px tiles, for under 1 GB of
/// memories in use at any time, and more than a 32 GB card has left at 384 px.
/// This pool holds the memories of one pass and is emptied after it, so the
/// encoder, the transformer and the decoder take turns with the same memory.
struct MemoryPool {
    // Dropped before the session it belongs to.
    allocator: Allocator,
    session: Session,
    /// Run options that return the pool's unused memory to the GPU.
    release: RunOptions,
}

impl MemoryPool {
    fn open(cfg: &ProcessorConfig, device_memory: &MemoryInfo<'static>) -> Result<Self> {
        let session = onnx::open_pool_session(&cfg.onnx, cfg.device_index)?;
        let allocator = Allocator::new(&session, device_memory.clone()).map_err(err)?;
        let mut release = RunOptions::new().map_err(err)?;
        release.set("memory.enable_memory_arena_shrinkage", format!("gpu:{}", cfg.device_index)).map_err(err)?;
        Ok(Self { allocator, session, release })
    }

    /// Return the memory of dropped tensors to the GPU.
    fn release(&mut self) -> Result<()> {
        let x = Tensor::from_array(([1usize], vec![0f32])).map_err(err)?;
        self.session.run_with_options(ort::inputs!["x" => x], &self.release).map_err(err)?;
        Ok(())
    }
}

impl Memories {
    /// Memories for the VAE graph pair that starts with `first`. They are
    /// fixed sets from `io`'s memory pool when there is one and the graph
    /// fixes their sizes.
    fn new(io: &Io, first: &Graph) -> Result<Self> {
        let (Some(shapes), Some(pool)) = (&first.memory_shapes, &io.memory_pool) else {
            return Ok(Memories::PerSlice(Vec::new()));
        };
        let set = || -> Result<Vec<Tensor<f32>>> {
            shapes.iter().map(|shape| Tensor::<f32>::new(&pool.allocator, shape.clone()).map_err(err)).collect()
        };
        Ok(Memories::Fixed { read: set()?, write: set()? })
    }

    /// A new tile starts: its first slice reads no memories, so the previous
    /// tile's can go (the fixed sets are simply written over).
    fn start_tile(&mut self) {
        if let Memories::PerSlice(values) = self {
            values.clear();
        }
    }
}

/// Where the graphs' tensors live and how each run is made.
struct Io {
    device_memory: MemoryInfo<'static>,
    cpu_memory: MemoryInfo<'static>,
    run_options: RunOptions,
    /// Run options that give the CUDA arena's memory back after the run
    /// (`None` where there is no such arena). On CUDA the graphs take turns
    /// on one GPU, and each one's peak would otherwise stay allocated.
    release_options: Option<RunOptions>,
    /// The VAE runs on CUDA too and releases its memory like the transformer.
    /// (TensorRT engines keep their own working memory instead.)
    release_vae: bool,
    /// Where the TensorRT VAE's memories live (`None`: each slice allocates
    /// its own, in its graph's pool).
    memory_pool: Option<MemoryPool>,
}

impl Io {
    fn options(&self, release: bool) -> &RunOptions {
        match &self.release_options {
            Some(options) if release => options,
            _ => &self.run_options,
        }
    }
}

/// The five ONNX graphs and how to run them.
struct Model {
    enc_first: Graph,
    enc_next: Graph,
    dit: Graph,
    dec_first: Graph,
    dec_next: Graph,
    io: Io,
    /// Time spent inside ONNX Runtime since it was last taken.
    run_time: std::time::Duration,
    /// Says when the run was stopped; checked before every model call.
    cancel: Option<Cancel>,
}

fn err(e: ort::Error) -> Error {
    ort_err("SeedVR2 inference failed", e)
}

impl Graph {
    /// Open one graph file, on `provider` if given and else on the configured one.
    fn open(
        cfg: &ProcessorConfig,
        path: &Path,
        provider: Option<OnnxProvider>,
        tuning: &SessionTuning,
    ) -> Result<(Graph, ActiveProvider)> {
        if !path.is_file() {
            return Err(Error::Resource(format!("SeedVR2 graph not found: {}", path.display())));
        }
        log::debug!("Loading {}", path.display());
        let mut rt = cfg.onnx.clone();
        if let Some(provider) = provider {
            rt.provider = provider;
        }
        let started = std::time::Instant::now();
        let (session, active) = onnx::open_session(&rt, cfg.device_index, path, tuning)?;
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        log::debug!(
            "{name}: ready on {} after {:.1} s{}",
            active.label(),
            started.elapsed().as_secs_f32(),
            used_memory_note(cfg.device_index)
        );
        let memories = session.outputs().iter().filter(|o| o.name().starts_with("new_mem")).count();
        let memory_shapes = (0..memories)
            .map(|i| {
                let name = format!("new_mem{i}");
                match session.outputs().iter().find(|o| o.name() == name)?.dtype() {
                    ValueType::Tensor { ty: ort::value::TensorElementType::Float32, shape, .. }
                        if shape.iter().all(|side| *side > 0) =>
                    {
                        Some(shape.to_vec())
                    }
                    _ => None,
                }
            })
            .collect::<Option<Vec<_>>>()
            .filter(|shapes| !shapes.is_empty());
        let expected_input = if name == "dit" { "vid" } else { "x" };
        if !session.inputs().iter().any(|i| i.name() == expected_input) {
            return Err(Error::Processor(format!(
                "Unsupported SeedVR2 graph {}: it has no '{expected_input}' input",
                path.display()
            )));
        }
        Ok((Graph { session, memories, memory_shapes }, active))
    }

    /// Run one causal VAE slice. The causal convolutions' memories stay on the
    /// device between slices. Returns the shape and data of `y`.
    fn vae_slice(
        &mut self,
        io: &Io,
        first: bool,
        x: Tensor<f32>,
        memories: &mut Memories,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let mut binding = self.session.create_binding().map_err(err)?;
        binding.bind_input("x", &x).map_err(err)?;
        match memories {
            Memories::PerSlice(values) => {
                if !first {
                    for (i, memory) in values.iter().enumerate() {
                        binding.bind_input(format!("mem{i}"), memory).map_err(err)?;
                    }
                }
                for i in 0..self.memories {
                    binding.bind_output_to_device(format!("new_mem{i}"), &io.device_memory).map_err(err)?;
                }
            }
            Memories::Fixed { read, write } => {
                if read.len() != self.memories || write.len() != self.memories {
                    return Err(Error::Processor("Internal error: SeedVR2 VAE memories of the wrong graph".into()));
                }
                if !first {
                    for (i, memory) in read.iter().enumerate() {
                        binding.bind_input(format!("mem{i}"), memory).map_err(err)?;
                    }
                }
                for (i, memory) in write.iter_mut().enumerate() {
                    binding.bind_output(format!("new_mem{i}"), memory).map_err(err)?;
                }
            }
        }
        binding.bind_output_to_device("y", &io.cpu_memory).map_err(err)?;
        let mut outputs = self.session.run_binding_with_options(&binding, io.options(io.release_vae)).map_err(err)?;
        let y = outputs.remove("y").ok_or_else(|| Error::Processor("The SeedVR2 VAE returned no output".into()))?;
        match memories {
            Memories::PerSlice(values) => {
                let mut new_memories = Vec::with_capacity(self.memories);
                for i in 0..self.memories {
                    new_memories.push(
                        outputs
                            .remove(format!("new_mem{i}"))
                            .ok_or_else(|| Error::Processor("The SeedVR2 VAE returned too few memories".into()))?,
                    );
                }
                drop(outputs);
                *values = new_memories;
            }
            Memories::Fixed { read, write } => {
                drop(outputs);
                // What this slice wrote is what the next one reads.
                std::mem::swap(read, write);
            }
        }
        let (shape, data) = y.try_extract_tensor::<f32>().map_err(err)?;
        Ok((shape.to_vec(), data.to_vec()))
    }
}

/// ", N GB of video memory in use" for the debug log, or nothing when the
/// driver does not say.
fn used_memory_note(device_index: u32) -> String {
    match gpumem::nvidia_memory(device_index) {
        Some(m) => format!(", {:.1} GB of video memory in use", (m.total - m.free) as f64 / (1u64 << 30) as f64),
        None => String::new(),
    }
}

/// Whether the GPU has the free memory SeedVR2 wants before it uses TensorRT
/// on its own.
pub fn tensorrt_fits(device_index: u32) -> bool {
    gpumem::nvidia_memory(device_index).is_some_and(|m| m.free >= TENSORRT_MEMORY)
}

/// The pixels a TensorRT VAE works on for a `w`x`h` frame with `tile` px tiles.
fn tiled_area(w: usize, h: usize, tile: usize) -> usize {
    let count = |side: usize| {
        let side = round_up(side, SIDE_ALIGN).max(tile);
        tiles::even_spans(side / SPATIAL, tile / SPATIAL, TILE_OVERLAP / SPATIAL, 2).len()
    };
    count(w) * count(h) * tile * tile
}

/// The area of the largest tile the transformer works on for a `w`x`h`
/// frame, in latent units.
fn transformer_tile_area(w: usize, h: usize) -> usize {
    let side = |px: usize| {
        let spans = tiles::balanced_spans(round_up(px, SIDE_ALIGN) / SPATIAL, DIT_TILE, DIT_OVERLAP, 2);
        spans.iter().map(|span| span.len()).max().unwrap_or(0)
    };
    side(w) * side(h)
}

/// The clip length for a `w`x`h` frame: `asked`, or a longer one when the
/// length is the processor's to choose (`auto`), the VAE runs on TensorRT
/// (the only path the memory was measured on) and `free` bytes of video
/// memory are enough.
fn clip_length(asked: usize, auto: bool, tensorrt: bool, w: usize, h: usize, free: Option<u64>) -> usize {
    let fits = tensorrt
        && transformer_tile_area(w, h) <= LONG_CLIP_DIT_TILE_AREA
        && free.is_some_and(|free| free >= LONG_CLIP_MEMORY);
    if auto && fits {
        asked.max(LONG_CLIP)
    } else {
        asked
    }
}

/// The tile size a TensorRT VAE gets for a `w`x`h` frame when none is asked
/// for: the default, or the larger one where that is less work and `free`
/// bytes of video memory are enough for it.
fn tensorrt_tile(w: usize, h: usize, free: Option<u64>) -> usize {
    let needed = if transformer_tile_area(w, h) > LARGE_DIT_TILE_AREA {
        LARGE_TILE_MEMORY + LARGE_DIT_TILE_MEMORY
    } else {
        LARGE_TILE_MEMORY
    };
    let fits = free.is_some_and(|free| free >= needed);
    if fits && tiled_area(w, h, LARGE_TILE) < tiled_area(w, h, DEFAULT_TILE) {
        LARGE_TILE
    } else {
        DEFAULT_TILE
    }
}

/// The VAE graphs in the order `[enc_first, enc_next, dec_first, dec_next]`.
type VaeGraphs = [Graph; 4];

impl Model {
    /// Load the graphs. `tile` is the tile side in latent units (0 = no
    /// tiling) that a VAE compiled by TensorRT gets. Returns the model, the
    /// provider it runs on and whether the VAE was compiled by TensorRT.
    fn load(cfg: &ProcessorConfig, dir: &Path, tile: usize) -> Result<(Self, ActiveProvider, bool)> {
        let lean = SessionTuning { lean_memory: true, ..SessionTuning::default() };
        let memory = gpumem::nvidia_memory(cfg.device_index);
        // The transformer uses operators TensorRT does not have, so it runs
        // on CUDA even when TensorRT is asked for.
        let asked_for_tensorrt = cfg.onnx.provider == OnnxProvider::TensorRt;
        let base_provider = asked_for_tensorrt.then_some(OnnxProvider::Cuda);
        // A download that was cut off leaves some of the files; say so
        // instead of failing somewhere inside ONNX Runtime.
        if let Some(absent) = MODEL_FILES.iter().find(|name| !dir.join(name).is_file()) {
            return Err(Error::Resource(format!(
                "The SeedVR2 model in '{}' is incomplete: {absent} is missing. If its download was interrupted,                  start it again to continue it.",
                dir.display()
            )));
        }
        let (dit, provider) = Graph::open(cfg, &dir.join("dit.onnx"), base_provider, &lean)?;

        let device_memory = provider.device_memory(cfg.device_index)?;
        let cpu_memory =
            MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::Default).map_err(err)?;
        let release_options = if provider == ActiveProvider::Cuda {
            let mut options = RunOptions::new().map_err(err)?;
            options.set("memory.enable_memory_arena_shrinkage", format!("gpu:{}", cfg.device_index)).map_err(err)?;
            Some(options)
        } else {
            None
        };
        let mut io = Io {
            device_memory,
            cpu_memory,
            run_options: RunOptions::new().map_err(err)?,
            release_options,
            release_vae: true,
            memory_pool: None,
        };

        if provider == ActiveProvider::Cuda {
            match memory {
                Some(memory) if memory.free < CUDA_MEMORY => log::warn!(
                    "SeedVR2 needs about {} GB of free video memory and this GPU has {:.1} GB free; expect it to be \
                     very slow or to fail. Closing other programs that use the GPU helps.",
                    CUDA_MEMORY >> 30,
                    memory.free_gib()
                ),
                Some(memory) => log::debug!("Free video memory: {:.1} GB", memory.free_gib()),
                None => log::debug!("Free video memory: unknown"),
            }
        }

        let mut vae = None;
        let mut try_tensorrt = provider == ActiveProvider::Cuda
            && (asked_for_tensorrt || (cfg.onnx.provider == OnnxProvider::Auto && onnx::tensorrt_available(&cfg.onnx)));
        if try_tensorrt && !asked_for_tensorrt && !memory.is_some_and(|m| m.free >= TENSORRT_MEMORY) {
            log::info!(
                "TensorRT is installed, but SeedVR2 needs about {} GB of free video memory with it ({}); using CUDA, \
                 which is slower and needs less",
                TENSORRT_MEMORY >> 30,
                match memory {
                    Some(memory) => format!("{:.1} GB is free", memory.free_gib()),
                    None => "the free amount is unknown".to_owned(),
                }
            );
            try_tensorrt = false;
        }
        if try_tensorrt && tile == 0 {
            if asked_for_tensorrt {
                return Err(Error::Config(
                    "TensorRT compiles the SeedVR2 VAE for one tile size, so it cannot run without tiling.".into(),
                ));
            }
            log::warn!("Without tiling the SeedVR2 VAE cannot use TensorRT; it runs on CUDA, which is slower");
        } else if try_tensorrt {
            // The memory figures of the TensorRT path hold with the pool only.
            let opened = MemoryPool::open(cfg, &io.device_memory).and_then(|pool| {
                io.memory_pool = Some(pool);
                Self::open_vae_tensorrt(cfg, dir, tile, &io)
            });
            match opened {
                Ok(graphs) => vae = Some(graphs),
                Err(e) if asked_for_tensorrt && !onnx::tensorrt_available(&cfg.onnx) => {
                    return Err(Error::Resource(format!(
                        "TensorRT could not be used: {e}\nIts libraries were not found beside ONNX Runtime; see \
                         docs/models.md for how to add them."
                    )))
                }
                Err(e) if asked_for_tensorrt => return Err(e),
                Err(e) => log::warn!(
                    "TensorRT could not be used for the SeedVR2 VAE ({e}); it runs on CUDA instead, which is slower"
                ),
            }
        }
        let tensorrt = vae.is_some();
        if !tensorrt {
            io.memory_pool = None;
        }
        let [enc_first, enc_next, dec_first, dec_next] = match vae {
            Some(graphs) => graphs,
            None => {
                let open = |name: &str| {
                    Graph::open(cfg, &dir.join(format!("{name}.onnx")), base_provider, &lean).map(|(graph, _)| graph)
                };
                [open("vae_enc_first")?, open("vae_enc_next")?, open("vae_dec_first")?, open("vae_dec_next")?]
            }
        };
        io.release_vae = !tensorrt;
        let model = Model {
            enc_first,
            enc_next,
            dit,
            dec_first,
            dec_next,
            io,
            run_time: std::time::Duration::ZERO,
            cancel: None,
        };
        Ok((model, provider, tensorrt))
    }

    /// The VAE compiled by TensorRT for square tiles of `tile` latent units.
    /// The compiled engines are kept in a folder beside the model; a folder
    /// left by another TensorRT version or GPU is rebuilt once.
    fn open_vae_tensorrt(cfg: &ProcessorConfig, dir: &Path, tile: usize, io: &Io) -> Result<VaeGraphs> {
        let cache = dir.join("tensorrt-cache").join(format!("tile{}", tile * SPATIAL));
        let marker = cache.join("ready");
        let fresh = !marker.is_file();
        if fresh {
            log::info!(
                "Preparing the SeedVR2 VAE for TensorRT. This is done once for {} px tiles on this GPU and takes a \
                 few minutes.",
                tile * SPATIAL
            );
        }
        let graphs = match Self::build_vae_tensorrt(cfg, dir, &cache, tile, io) {
            Ok(graphs) => graphs,
            Err(e) if !fresh => {
                // Set the saved engines aside instead of deleting them: when
                // TensorRT itself is the problem they are still good.
                log::warn!("The saved TensorRT engines could not be used ({e}); building them again");
                let aside = cache.with_extension("old");
                let _ = std::fs::remove_dir_all(&aside);
                if std::fs::rename(&cache, &aside).is_err() {
                    return Err(e);
                }
                match Self::build_vae_tensorrt(cfg, dir, &cache, tile, io) {
                    Ok(graphs) => {
                        let _ = std::fs::remove_dir_all(&aside);
                        graphs
                    }
                    Err(e) => {
                        let _ = std::fs::remove_dir_all(&cache);
                        let _ = std::fs::rename(&aside, &cache);
                        return Err(e);
                    }
                }
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&cache);
                return Err(e);
            }
        };
        let _ = std::fs::write(&marker, b"");
        Ok(graphs)
    }

    fn build_vae_tensorrt(cfg: &ProcessorConfig, dir: &Path, cache: &Path, tile: usize, io: &Io) -> Result<VaeGraphs> {
        std::fs::create_dir_all(cache)?;
        let tensorrt = Some(OnnxProvider::TensorRt);
        let tuning = |fixed_dims: Vec<(String, i64)>| SessionTuning {
            lean_memory: true,
            fixed_dims,
            engine_cache: Some(cache.to_path_buf()),
            ..SessionTuning::default()
        };
        let mut graphs = Vec::with_capacity(4);
        // The encoder takes tiles in pixels, the decoder in latent units.
        for (kind, side) in [("enc", tile * SPATIAL), ("dec", tile)] {
            let mut dims = vec![("H".to_owned(), side as i64), ("W".to_owned(), side as i64)];

            // The graph for a clip's first slice branches on sizes computed
            // at run time, which TensorRT cannot follow: give it a copy with
            // the tile size written in.
            let name = format!("vae_{kind}_first.onnx");
            let fixed_copy = cache.join(&name);
            if !fixed_copy.is_file() {
                let started = std::time::Instant::now();
                onnx::write_static_model(&cfg.onnx, &dir.join(&name), &fixed_copy, &dims)?;
                log::debug!("{name}: fixed-size copy written in {:.1} s", started.elapsed().as_secs_f32());
            }
            let (first, _) = Graph::open(cfg, &fixed_copy, tensorrt, &tuning(Vec::new()))?;

            // The following slices take the first one's memories; their sizes
            // are the remaining unknowns of that graph.
            for output in first.session.outputs() {
                let Some(index) = output.name().strip_prefix("new_mem") else { continue };
                let size = match output.dtype() {
                    ValueType::Tensor { shape, .. } if shape.len() == 5 && shape[3] > 0 && shape[4] > 0 => {
                        (shape[3], shape[4])
                    }
                    other => {
                        return Err(Error::Processor(format!(
                            "The size of SeedVR2 VAE memory {index} is not fixed ({other:?})"
                        )))
                    }
                };
                dims.push((format!("h_mem{index}"), size.0));
                dims.push((format!("w_mem{index}"), size.1));
            }
            let (next, _) = Graph::open(cfg, &dir.join(format!("vae_{kind}_next.onnx")), tensorrt, &tuning(dims))?;
            graphs.push(first);
            graphs.push(next);
        }
        let mut graphs: VaeGraphs =
            graphs.try_into().map_err(|_| Error::Processor("Internal error: expected four VAE graphs".into()))?;

        // Run every engine once, so one that does not work is found now and
        // not in the middle of a video.
        let zeros = |channels: usize, frames: usize, side: usize| {
            Tensor::from_array(([1, channels, frames, side, side], vec![0f32; channels * frames * side * side]))
                .map_err(err)
        };
        let [enc_first, enc_next, dec_first, dec_next] = &mut graphs;
        let mut memories = Memories::new(io, enc_first)?;
        enc_first.vae_slice(io, true, zeros(3, 5, tile * SPATIAL)?, &mut memories)?;
        enc_next.vae_slice(io, false, zeros(3, 4, tile * SPATIAL)?, &mut memories)?;
        let mut memories = Memories::new(io, dec_first)?;
        dec_first.vae_slice(io, true, zeros(LATENT, 2, tile)?, &mut memories)?;
        dec_next.vae_slice(io, false, zeros(LATENT, 1, tile)?, &mut memories)?;
        drop(memories);
        Ok(graphs)
    }

    /// Memories for the tiles of one encode or decode pass.
    fn memories(&self, decoder: bool) -> Result<Memories> {
        Memories::new(&self.io, if decoder { &self.dec_first } else { &self.enc_first })
    }

    /// The pass that used `memories` is over: give their video memory back.
    fn release_memories(&mut self, memories: Memories) {
        drop(memories);
        if let Some(pool) = &mut self.io.memory_pool {
            if let Err(e) = pool.release() {
                log::debug!("The SeedVR2 VAE's memory pool was not emptied: {e}");
            }
        }
    }

    /// Run one causal VAE slice (see [`Graph::vae_slice`]).
    fn vae_slice(
        &mut self,
        decoder: bool,
        first: bool,
        x: Tensor<f32>,
        memories: &mut Memories,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        self.check_cancelled()?;
        let graph = match (decoder, first) {
            (false, true) => &mut self.enc_first,
            (false, false) => &mut self.enc_next,
            (true, true) => &mut self.dec_first,
            (true, false) => &mut self.dec_next,
        };
        let started = std::time::Instant::now();
        let result = graph.vae_slice(&self.io, first, x, memories);
        self.run_time += started.elapsed();
        result
    }

    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(|cancel| cancel())
    }

    /// A clip takes many model calls; a stopped run leaves between two of
    /// them instead of finishing the clip.
    fn check_cancelled(&self) -> Result<()> {
        if self.cancelled() {
            return Err(Error::Processor("The run was stopped.".into()));
        }
        Ok(())
    }

    /// Run the transformer: `vid` is `[t, h, w, 33]`; returns `[t, h, w, 16]`.
    fn denoise(&mut self, vid: Vec<f32>, t: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        self.check_cancelled()?;
        let mut inputs: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)> = Vec::new();
        inputs.push(("vid".into(), Tensor::from_array(([t, h, w, 2 * LATENT + 1], vid)).map_err(err)?.into()));
        for (m, shifted) in [false, true].into_iter().enumerate() {
            let wi = windows::window_inputs(t, h / 2, w / 2, shifted);
            let text = windows::WindowInputs::TEXT_LEN;
            let rot = windows::WindowInputs::ROTARY_DIM;
            inputs.push((
                format!("idx{m}").into(),
                Tensor::from_array(([wi.count, wi.size], wi.idx)).map_err(err)?.into(),
            ));
            inputs.push((
                format!("mask{m}").into(),
                Tensor::from_array(([wi.count, wi.size + text], wi.mask)).map_err(err)?.into(),
            ));
            inputs.push((format!("inv{m}").into(), Tensor::from_array(([wi.inv.len()], wi.inv)).map_err(err)?.into()));
            inputs.push((
                format!("cos{m}").into(),
                Tensor::from_array(([wi.count, wi.size, rot], wi.cos)).map_err(err)?.into(),
            ));
            inputs.push((
                format!("sin{m}").into(),
                Tensor::from_array(([wi.count, wi.size, rot], wi.sin)).map_err(err)?.into(),
            ));
        }
        let started = std::time::Instant::now();
        let outputs = self.dit.session.run_with_options(inputs, self.io.options(true)).map_err(err)?;
        self.run_time += started.elapsed();
        let v =
            outputs.get("v").ok_or_else(|| Error::Processor("The SeedVR2 transformer returned no output".into()))?;
        let (shape, data) = v.try_extract_tensor::<f32>().map_err(err)?;
        let expected = [t as i64, h as i64, w as i64, LATENT as i64];
        if shape.to_vec() != expected {
            return Err(Error::Processor(format!("Unexpected SeedVR2 transformer output shape {shape:?}")));
        }
        Ok(data.to_vec())
    }
}

/// A frame as three planes (R, G, B) of floats in [0, 1].
type Planes = Vec<f32>;

/// Geometry of one clip.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    /// Output size.
    out_w: usize,
    out_h: usize,
    /// Output size rounded up to the model's alignment.
    pad_w: usize,
    pad_h: usize,
    /// VAE tile size and overlap in latent units.
    tile: usize,
    overlap: usize,
    /// Every VAE tile has exactly the tile size (TensorRT engines are
    /// compiled for one size); otherwise tiles shrink to share the frame.
    fixed_tiles: bool,
}

impl Geometry {
    fn latent_w(&self) -> usize {
        self.pad_w / SPATIAL
    }

    fn latent_h(&self) -> usize {
        self.pad_h / SPATIAL
    }

    /// The VAE tiles along an axis of `len` latent units.
    fn vae_spans(&self, len: usize) -> Vec<tiles::Span> {
        if self.fixed_tiles {
            tiles::even_spans(len, self.tile, self.overlap, 2)
        } else {
            tiles::balanced_spans(len, self.tile, self.overlap, 2)
        }
    }
}

/// Splits the frame stream into overlapping clips and cross-fades the shared
/// frames, independent of how a clip is restored.
struct Clips {
    clip: usize,
    overlap: usize,
    /// Source frames from stream index `base` on.
    frames: VecDeque<Arc<Image>>,
    base: usize,
    /// Stream index where the next clip starts.
    clip_start: usize,
    /// Number of frames returned so far.
    emitted: usize,
    /// Restored frames `emitted..` that wait to be cross-faded with the next clip.
    tail: Vec<Planes>,
    /// The tail came from an earlier run's output instead of a clip.
    seeded: bool,
}

impl Clips {
    fn new(clip: usize, overlap: usize) -> Self {
        Clips {
            clip,
            overlap,
            frames: VecDeque::new(),
            base: 0,
            clip_start: 0,
            emitted: 0,
            tail: Vec::new(),
            seeded: false,
        }
    }

    /// Continue an earlier run: `previous` holds that run's frames for the
    /// first frames that will be pushed. The first clip fades from them to
    /// its own, as it would from a clip before it.
    fn seed(&mut self, mut previous: Vec<Planes>) {
        if self.base + self.frames.len() == 0 && self.emitted == 0 {
            previous.truncate(self.overlap);
            self.seeded = !previous.is_empty();
            self.tail = previous;
        }
    }

    /// Add a frame; returns the frames that became final.
    fn push<F>(&mut self, image: Arc<Image>, restore: F) -> Result<Vec<Planes>>
    where
        F: FnMut(&[Arc<Image>]) -> Result<Vec<Planes>>,
    {
        self.frames.push_back(image);
        let total = self.base + self.frames.len();
        if total < self.clip_start + self.clip {
            return Ok(Vec::new());
        }
        let start = self.clip_start;
        let done = self.run_clip(start, false, restore)?;
        // The next clip starts `overlap` frames before this one ends. Keep the
        // sources from this clip's start on, in case the last clip has to
        // reach back for a full length.
        self.clip_start = start + self.clip - self.overlap;
        while self.base < start {
            self.frames.pop_front();
            self.base += 1;
        }
        Ok(done)
    }

    /// The end of the stream: returns everything still owed.
    fn flush<F>(&mut self, restore: F) -> Result<Vec<Planes>>
    where
        F: FnMut(&[Arc<Image>]) -> Result<Vec<Planes>>,
    {
        let total = self.base + self.frames.len();
        if self.seeded {
            // No clip ran yet: the tail is an earlier run's, and every frame
            // pushed still needs a clip. Fewer frames than the tail is long
            // can be left.
            self.tail.truncate(total);
        }
        let covered = self.emitted + self.tail.len();
        let done = if total > covered || (self.seeded && total > 0) {
            // Frames no clip has covered yet: run a last clip that ends at the
            // end of the video, reaching back for a full length where possible.
            let start = total.saturating_sub(self.clip).max(self.base).min(self.emitted);
            self.run_clip(start, true, restore)?
        } else {
            // Only the cross-fade tail is left; it is final as it is.
            let tail = std::mem::take(&mut self.tail);
            self.emitted += tail.len();
            tail
        };
        self.frames.clear();
        self.base = total;
        Ok(done)
    }

    /// Restore the clip starting at stream index `start`, cross-fade it with
    /// the waiting tail and return the frames that are final. `last` means no
    /// further clip follows.
    fn run_clip<F>(&mut self, start: usize, last: bool, mut restore: F) -> Result<Vec<Planes>>
    where
        F: FnMut(&[Arc<Image>]) -> Result<Vec<Planes>>,
    {
        let sources: Vec<Arc<Image>> = self.frames.iter().skip(start - self.base).cloned().collect();
        let mut restored = restore(&sources)?;
        if restored.len() != sources.len() {
            return Err(Error::Processor(format!(
                "Internal error: a clip of {} frames came back with {} frames",
                sources.len(),
                restored.len()
            )));
        }

        // Frames before `emitted` were already returned by the previous clip.
        let skip = self.emitted - start;
        let fade = tiles::crossfade(self.tail.len());
        for (i, (previous, share)) in self.tail.iter().zip(&fade).enumerate() {
            let Some(current) = restored.get_mut(skip + i) else { break };
            for (c, p) in current.iter_mut().zip(previous) {
                *c = p * share + *c * (1.0 - share);
            }
        }
        self.tail.clear();
        self.seeded = false;

        let keep = if last { 0 } else { self.overlap.min(restored.len().saturating_sub(skip)) };
        self.tail = restored.split_off(restored.len() - keep);
        restored.drain(..skip);
        self.emitted += restored.len();
        Ok(restored)
    }
}

/// The model plus everything needed to restore one clip.
struct Engine {
    model: Model,
    device_index: u32,
    geometry: Geometry,
    seed: u64,
    color_fix: ColorFix,
    resizer: Resizer,
    clips_done: usize,
}

pub struct SeedVr2 {
    engine: Engine,
    clips: Clips,
    depth: Depth,
    runs_on: String,
    /// The size of the finished video. It is larger than the size the model
    /// restores at when a restore height is set; the encoder stage enlarges
    /// the frames then.
    final_size: (usize, usize),
}

/// What a loaded model runs on, in words for the user.
fn runs_on_text(provider: ActiveProvider, tensorrt: bool) -> String {
    if tensorrt {
        format!("{} with TensorRT", provider.label())
    } else {
        provider.label().to_owned()
    }
}

impl SeedVr2 {
    /// `final_w` x `final_h` is the size of the finished video. The frames
    /// this filter returns have that size, or the smaller one the
    /// configuration's restore height gives.
    pub fn new(cfg: &ProcessorConfig, final_w: usize, final_h: usize) -> Result<Self> {
        let Processor::SeedVr2 { model, seed, clip_frames, clip_overlap, color_fix, .. } = &cfg.processor else {
            return Err(Error::Config("Internal error: not a SeedVR2 configuration".into()));
        };
        if final_w < 64 || final_h < 64 {
            return Err(Error::Config(format!("SeedVR2 needs an output of at least 64x64 (got {final_w}x{final_h}).")));
        }
        let (out_w, out_h) = seedvr2_restore_size(final_w as u32, final_h as u32, cfg.restore_height);
        let (out_w, out_h) = (out_w as usize, out_h as usize);
        let dir = locate_model(model)?;
        let asked_tile = match cfg.tile_size {
            Some(0) => Some(0),
            Some(t) => Some(round_up((t as usize).max(128), SIDE_ALIGN)),
            None => None,
        };
        // What is free before the model is loaded decides the tile and the clip.
        let free = gpumem::nvidia_memory(cfg.device_index).map(|memory| memory.free);
        let tensorrt_tile_px = asked_tile.unwrap_or_else(|| tensorrt_tile(out_w, out_h, free));
        let (model, provider, tensorrt) = Model::load(cfg, &dir, tensorrt_tile_px / SPATIAL)?;
        let tile_px = if tensorrt { tensorrt_tile_px } else { asked_tile.unwrap_or(DEFAULT_TILE) };
        let clip_frames = clip_length(*clip_frames as usize, cfg.auto_clip, tensorrt, out_w, out_h, free);

        // Fixed-size tiles need a frame of at least one tile.
        let pad = |side: usize| round_up(side, SIDE_ALIGN).max(if tensorrt { tile_px } else { 0 });
        let geometry = Geometry {
            out_w,
            out_h,
            pad_w: pad(out_w),
            pad_h: pad(out_h),
            tile: tile_px / SPATIAL,
            overlap: TILE_OVERLAP / SPATIAL,
            fixed_tiles: tensorrt,
        };
        log::info!(
            "SeedVR2: {} on {}{}, clips of {} frames ({} shared), {}",
            dir.file_name().unwrap_or_default().to_string_lossy(),
            provider.label(),
            if tensorrt { " (VAE on TensorRT)" } else { "" },
            clip_frames,
            clip_overlap,
            if tile_px == 0 { "no tiling".to_owned() } else { format!("{tile_px} px tiles") }
        );
        if (out_w, out_h) != (final_w, final_h) {
            log::info!(
                "SeedVR2 restores at {out_w}x{out_h}; the result is enlarged to {final_w}x{final_h} (about {:.1} times \
                 as fast as restoring at that size)",
                (final_w * final_h) as f64 / (out_w * out_h) as f64
            );
        }
        if provider == ActiveProvider::Cpu {
            log::warn!("SeedVR2 is running on the CPU; expect minutes per frame");
        }
        Ok(SeedVr2 {
            engine: Engine {
                model,
                device_index: cfg.device_index,
                geometry,
                seed: *seed,
                color_fix: *color_fix,
                resizer: Resizer::new(),
                clips_done: 0,
            },
            clips: Clips::new(clip_frames, *clip_overlap as usize),
            depth: Depth::Eight,
            runs_on: runs_on_text(provider, tensorrt),
            final_size: (final_w, final_h),
        })
    }

    fn to_images(&self, frames: Vec<Planes>) -> Vec<Image> {
        let g = self.engine.geometry;
        frames
            .iter()
            .map(|planes| {
                let mut image = Image::with_depth(g.out_w as u32, g.out_h as u32, self.depth);
                rgb_planes_to_image(planes, g.out_w, g.out_h, 0, 0, g.out_w, g.out_h, &mut image, 0, 0);
                image
            })
            .collect()
    }
}

impl Engine {
    /// Resize a source frame to the output size and pad it to the model's
    /// alignment by repeating the edges.
    fn prepare(&mut self, image: &Image) -> Result<Planes> {
        let g = self.geometry;
        let resized;
        let src = if image.width() as usize == g.out_w && image.height() as usize == g.out_h {
            image
        } else {
            resized = self.resizer.resize(image, g.out_w as u32, g.out_h as u32)?;
            &resized
        };
        Ok(window_to_rgb_planes(src, 0, 0, g.pad_w, g.pad_h))
    }

    /// Encode the clip to latents `[t, h, w, 16]` (already scaled).
    fn encode(&mut self, input: &[Planes], frames: usize, eps: &[f32]) -> Result<Vec<f32>> {
        let g = self.geometry;
        let (lw, lh, lt) = (g.latent_w(), g.latent_h(), latent_frames(frames));
        let (xs, ys) = (g.vae_spans(lw), g.vae_spans(lh));
        let (wx, wy) = (tiles::weights(&xs), tiles::weights(&ys));
        let mut sum = vec![0f32; lt * lh * lw * LATENT];
        let mut weight = vec![0f32; lh * lw];
        let plane = g.pad_w * g.pad_h;
        let mut memories = self.model.memories(false)?;

        for (yi, ty) in ys.iter().enumerate() {
            for (xi, tx) in xs.iter().enumerate() {
                let (tw, th) = (tx.len() * SPATIAL, ty.len() * SPATIAL);
                let (px0, py0) = (tx.start * SPATIAL, ty.start * SPATIAL);
                memories.start_tile();
                let mut lat_t = 0usize;
                let mut start = 0usize;
                while start < frames {
                    let n = if start == 0 { 5 } else { 4 };
                    // [1, 3, n, th, tw] in [-1, 1]; frames past the end repeat the last one.
                    let mut x = vec![0f32; 3 * n * th * tw];
                    for f in 0..n {
                        let src = &input[(start + f).min(input.len() - 1)];
                        for c in 0..3 {
                            for y in 0..th {
                                let s = c * plane + (py0 + y) * g.pad_w + px0;
                                let d = ((c * n + f) * th + y) * tw;
                                for (dst, v) in x[d..d + tw].iter_mut().zip(&src[s..s + tw]) {
                                    *dst = v * 2.0 - 1.0;
                                }
                            }
                        }
                    }
                    let tensor = Tensor::from_array(([1, 3, n, th, tw], x)).map_err(err)?;
                    let (shape, moments) = self.model.vae_slice(false, start == 0, tensor, &mut memories)?;
                    let nt = shape.get(2).copied().unwrap_or(0) as usize;
                    if shape.len() != 5
                        || shape[1] != 2 * LATENT as i64
                        || shape[3] != ty.len() as i64
                        || shape[4] != tx.len() as i64
                        || nt == 0
                        || lat_t + nt > lt
                    {
                        return Err(Error::Processor(format!("Unexpected SeedVR2 encoder output shape {shape:?}")));
                    }
                    let tile_plane = ty.len() * tx.len();
                    for t in 0..nt {
                        for y in 0..ty.len() {
                            for x in 0..tx.len() {
                                let w = wy[yi][y] * wx[xi][x];
                                let (gy, gx) = (ty.start + y, tx.start + x);
                                let out = (((lat_t + t) * lh + gy) * lw + gx) * LATENT;
                                for c in 0..LATENT {
                                    let mean = moments[(c * nt + t) * tile_plane + y * tx.len() + x];
                                    let logvar = moments[((LATENT + c) * nt + t) * tile_plane + y * tx.len() + x]
                                        .clamp(-30.0, 20.0);
                                    let sample = mean + (0.5 * logvar).exp() * eps[out + c];
                                    sum[out + c] += w * sample * VAE_SCALE;
                                }
                            }
                        }
                    }
                    lat_t += nt;
                    start += n;
                }
                if lat_t != lt {
                    return Err(Error::Processor(format!(
                        "The SeedVR2 encoder returned {lat_t} latent frames, expected {lt}"
                    )));
                }
                for y in 0..ty.len() {
                    for x in 0..tx.len() {
                        weight[(ty.start + y) * lw + tx.start + x] += wy[yi][y] * wx[xi][x];
                    }
                }
            }
        }
        self.model.release_memories(memories);
        for (i, v) in sum.iter_mut().enumerate() {
            *v /= weight[(i / LATENT) % (lh * lw)];
        }
        Ok(sum)
    }

    /// Run the transformer over the latents `[t, h, w, 16]`, in overlapping
    /// spatial tiles when the frame is large, and return the clean latents.
    fn denoise(&mut self, noise: &[f32], latent: &[f32], lt: usize) -> Result<Vec<f32>> {
        let g = self.geometry;
        let (lw, lh) = (g.latent_w(), g.latent_h());
        let xs = tiles::balanced_spans(lw, DIT_TILE, DIT_OVERLAP, 2);
        let ys = tiles::balanced_spans(lh, DIT_TILE, DIT_OVERLAP, 2);
        let (wx, wy) = (tiles::weights(&xs), tiles::weights(&ys));
        let channels = 2 * LATENT + 1;
        let mut sum = vec![0f32; lt * lh * lw * LATENT];
        let mut weight = vec![0f32; lh * lw];

        for (yi, ty) in ys.iter().enumerate() {
            for (xi, tx) in xs.iter().enumerate() {
                let (tw, th) = (tx.len(), ty.len());
                // [t, th, tw, 33]: noise | degraded latent | 1.
                let mut vid = vec![1f32; lt * th * tw * channels];
                for t in 0..lt {
                    for y in 0..th {
                        for x in 0..tw {
                            let src = ((t * lh + ty.start + y) * lw + tx.start + x) * LATENT;
                            let dst = ((t * th + y) * tw + x) * channels;
                            vid[dst..dst + LATENT].copy_from_slice(&noise[src..src + LATENT]);
                            vid[dst + LATENT..dst + 2 * LATENT].copy_from_slice(&latent[src..src + LATENT]);
                        }
                    }
                }
                let velocity = self.model.denoise(vid, lt, th, tw)?;
                for t in 0..lt {
                    for y in 0..th {
                        for x in 0..tw {
                            let w = wy[yi][y] * wx[xi][x];
                            let dst = ((t * lh + ty.start + y) * lw + tx.start + x) * LATENT;
                            let src = ((t * th + y) * tw + x) * LATENT;
                            for c in 0..LATENT {
                                // One Euler step from pure noise to the clean latent.
                                sum[dst + c] += w * (noise[dst + c] - velocity[src + c]);
                            }
                        }
                    }
                }
                for y in 0..th {
                    for x in 0..tw {
                        weight[(ty.start + y) * lw + tx.start + x] += wy[yi][y] * wx[xi][x];
                    }
                }
            }
        }
        for (i, v) in sum.iter_mut().enumerate() {
            *v /= weight[(i / LATENT) % (lh * lw)];
        }
        Ok(sum)
    }

    /// Decode latents `[t, h, w, 16]` to the first `wanted` frames at the
    /// padded size.
    fn decode(&mut self, latent: &[f32], lt: usize, wanted: usize) -> Result<Vec<Planes>> {
        let g = self.geometry;
        let (lw, lh) = (g.latent_w(), g.latent_h());
        let (xs, ys) = (g.vae_spans(lw), g.vae_spans(lh));
        // Pixel-resolution blend weights: each latent weight covers 8 pixels,
        // interpolated so the ramp stays smooth.
        let expand = |spans: &[tiles::Span]| -> Vec<Vec<f32>> {
            let px: Vec<tiles::Span> =
                spans.iter().map(|s| tiles::Span { start: s.start * SPATIAL, end: s.end * SPATIAL }).collect();
            tiles::weights(&px)
        };
        let (wx, wy) = (expand(&xs), expand(&ys));
        let plane = g.pad_w * g.pad_h;
        let mut out: Vec<Planes> = (0..wanted).map(|_| vec![0f32; 3 * plane]).collect();
        let mut weight = vec![0f32; plane];
        let mut memories = self.model.memories(true)?;

        for (yi, ty) in ys.iter().enumerate() {
            for (xi, tx) in xs.iter().enumerate() {
                let (tw, th) = (tx.len(), ty.len());
                let (pw, ph) = (tw * SPATIAL, th * SPATIAL);
                let (px0, py0) = (tx.start * SPATIAL, ty.start * SPATIAL);
                memories.start_tile();
                let mut frame = 0usize;
                let mut start = 0usize;
                while start < lt && frame < wanted {
                    let n = if start == 0 { 2 } else { 1 };
                    // [1, 16, n, th, tw], unscaled.
                    let mut z = vec![0f32; LATENT * n * th * tw];
                    for t in 0..n {
                        for y in 0..th {
                            for x in 0..tw {
                                let src = (((start + t) * lh + ty.start + y) * lw + tx.start + x) * LATENT;
                                for c in 0..LATENT {
                                    z[((c * n + t) * th + y) * tw + x] = latent[src + c] / VAE_SCALE;
                                }
                            }
                        }
                    }
                    let tensor = Tensor::from_array(([1, LATENT, n, th, tw], z)).map_err(err)?;
                    let (shape, pixels) = self.model.vae_slice(true, start == 0, tensor, &mut memories)?;
                    let nf = shape.get(2).copied().unwrap_or(0) as usize;
                    if shape.len() != 5 || shape[1] != 3 || shape[3] != ph as i64 || shape[4] != pw as i64 || nf == 0 {
                        return Err(Error::Processor(format!("Unexpected SeedVR2 decoder output shape {shape:?}")));
                    }
                    for f in 0..nf {
                        let Some(dst) = out.get_mut(frame + f) else { break };
                        for c in 0..3 {
                            for y in 0..ph {
                                let wyv = wy[yi][y];
                                let s = ((c * nf + f) * ph + y) * pw;
                                let d = c * plane + (py0 + y) * g.pad_w + px0;
                                for x in 0..pw {
                                    // [-1, 1] -> [0, 1]
                                    dst[d + x] += wyv * wx[xi][x] * (pixels[s + x] * 0.5 + 0.5);
                                }
                            }
                        }
                    }
                    frame += nf;
                    start += n;
                }
                for y in 0..ph {
                    for x in 0..pw {
                        weight[(py0 + y) * g.pad_w + px0 + x] += wy[yi][y] * wx[xi][x];
                    }
                }
            }
        }
        self.model.release_memories(memories);
        for frame in &mut out {
            for (i, v) in frame.iter_mut().enumerate() {
                *v /= weight[i % plane];
            }
        }
        Ok(out)
    }

    /// Restore one clip. Returns one frame (planes at the output size) per
    /// source frame.
    fn restore(&mut self, sources: &[Arc<Image>]) -> Result<Vec<Planes>> {
        let started = std::time::Instant::now();
        let g = self.geometry;
        let count = sources.len();
        let frames = padded_frame_count(count);
        let (lt, lh, lw) = (latent_frames(frames), g.latent_h(), g.latent_w());

        let mut input = Vec::with_capacity(count);
        for image in sources {
            input.push(self.prepare(image)?);
        }

        // The same noise for every clip keeps the look steady across clips.
        let mut noise_source = rng::Gaussian::new(self.seed);
        let eps = noise_source.vec(lt * lh * lw * LATENT);
        let noise = noise_source.vec(lt * lh * lw * LATENT);

        let prepared = started.elapsed();
        self.model.run_time = std::time::Duration::ZERO;
        let latent = self.encode(&input, frames, &eps)?;
        let encoded = started.elapsed();
        let mem_encoded = used_memory_note(self.device_index);
        let encode_gpu = std::mem::take(&mut self.model.run_time);

        let clean = self.denoise(&noise, &latent, lt)?;
        drop(latent);
        let denoised = started.elapsed();
        let mem_denoised = used_memory_note(self.device_index);
        let denoise_gpu = std::mem::take(&mut self.model.run_time);

        let decoded = self.decode(&clean, lt, count)?;
        let decoded_at = started.elapsed();
        let mem_decoded = used_memory_note(self.device_index);
        if !mem_decoded.is_empty() {
            log::debug!(
                "SeedVR2 clip {}: after the encoder{mem_encoded}; after the transformer{mem_denoised}; after the \
                 decoder{mem_decoded}",
                self.clips_done + 1
            );
        }
        let decode_gpu = std::mem::take(&mut self.model.run_time);

        // Crop the padding, fix the colours, clamp: per frame and on the CPU,
        // so the frames share the cores.
        let (plane, out_plane) = (g.pad_w * g.pad_h, g.out_w * g.out_h);
        let crop = |src: &[f32]| -> Planes {
            let mut dst = vec![0f32; 3 * out_plane];
            for c in 0..3 {
                for y in 0..g.out_h {
                    let s = c * plane + y * g.pad_w;
                    dst[c * out_plane + y * g.out_w..c * out_plane + (y + 1) * g.out_w]
                        .copy_from_slice(&src[s..s + g.out_w]);
                }
            }
            dst
        };
        let color_fix = self.color_fix;
        let finish = |restored: &Planes, source: &Planes| -> Planes {
            let mut frame = crop(restored);
            if color_fix == ColorFix::Wavelet {
                colorfix::wavelet_fix(&mut frame, &crop(source), g.out_w, g.out_h, 3);
            }
            for v in &mut frame {
                *v = v.clamp(0.0, 1.0);
            }
            frame
        };
        let mut result: Vec<Planes> = vec![Vec::new(); count];
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
        let share = count.div_ceil(workers).max(1);
        std::thread::scope(|scope| {
            for ((out, restored), sources) in
                result.chunks_mut(share).zip(decoded.chunks(share)).zip(input.chunks(share))
            {
                let finish = &finish;
                scope.spawn(move || {
                    for ((frame, restored), source) in out.iter_mut().zip(restored).zip(sources) {
                        *frame = finish(restored, source);
                    }
                });
            }
        });
        self.clips_done += 1;
        log::debug!(
            "SeedVR2 clip {}: {count} frames in {:.1} s (prepare {:.1}, encode {:.1} [model {:.1}], transformer {:.1} \
             [model {:.1}], decode {:.1} [model {:.1}], colour {:.1})",
            self.clips_done,
            started.elapsed().as_secs_f32(),
            prepared.as_secs_f32(),
            (encoded - prepared).as_secs_f32(),
            encode_gpu.as_secs_f32(),
            (denoised - encoded).as_secs_f32(),
            denoise_gpu.as_secs_f32(),
            (decoded_at - denoised).as_secs_f32(),
            decode_gpu.as_secs_f32(),
            (started.elapsed() - decoded_at).as_secs_f32()
        );
        Ok(result)
    }
}

impl ImageFilter for SeedVr2 {
    fn push(&mut self, image: Arc<Image>) -> Result<Vec<Image>> {
        self.depth = image.depth();
        let engine = &mut self.engine;
        match self.clips.push(image, |sources| engine.restore(sources)) {
            Ok(done) => Ok(self.to_images(done)),
            // A stopped run: the clip in progress is given up.
            Err(_) if self.engine.model.cancelled() => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    fn flush(&mut self) -> Result<Vec<Image>> {
        let engine = &mut self.engine;
        match self.clips.flush(|sources| engine.restore(sources)) {
            Ok(done) => Ok(self.to_images(done)),
            Err(_) if self.engine.model.cancelled() => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    fn runs_on(&self) -> Option<String> {
        Some(self.runs_on.clone())
    }

    fn set_cancel(&mut self, cancel: Cancel) {
        self.engine.model.cancel = Some(cancel);
    }

    fn seed_frames(&self) -> usize {
        self.clips.overlap
    }

    fn seed(&mut self, previous: Vec<Image>) {
        let g = self.engine.geometry;
        let mut planes = Vec::with_capacity(previous.len());
        for image in &previous {
            let size = (image.width() as usize, image.height() as usize);
            let small;
            let restored = if size == (g.out_w, g.out_h) {
                image
            } else if size == self.final_size {
                // The earlier output was enlarged: bring it back to the size
                // the clips are cross-faded at.
                match self.engine.resizer.resize(image, g.out_w as u32, g.out_h as u32) {
                    Ok(resized) => small = resized,
                    Err(_) => return,
                }
                &small
            } else {
                return;
            };
            planes.push(window_to_rgb_planes(restored, 0, 0, g.out_w, g.out_h));
        }
        self.clips.seed(planes);
    }

    fn scale(&self) -> u32 {
        1
    }

    fn max_depth(&self) -> Depth {
        Depth::Sixteen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_larger_tensorrt_tile_is_used_where_it_is_less_work_and_fits() {
        assert_eq!(tiled_area(1440, 1080, 256), 35 * 256 * 256);
        assert_eq!(tiled_area(1440, 1080, 384), 12 * 384 * 384);
        let plenty = Some(28u64 << 30);
        assert_eq!(tensorrt_tile(1440, 1080, plenty), 384);
        assert_eq!(tensorrt_tile(1920, 1080, plenty), 384);
        assert_eq!(tensorrt_tile(1280, 720, plenty), 384);
        // Covered with less waste by the small tiles.
        assert_eq!(tensorrt_tile(3840, 2160, plenty), 256);
        assert_eq!(tensorrt_tile(2880, 2160, plenty), 256);
        // A frame smaller than the tile is padded to it.
        assert_eq!(tensorrt_tile(320, 240, plenty), 256);
        // Not enough memory, or an unknown amount.
        assert_eq!(tensorrt_tile(1440, 1080, Some(LARGE_TILE_MEMORY - 1)), 256);
        assert_eq!(tensorrt_tile(1440, 1080, Some(LARGE_TILE_MEMORY)), 384);
        assert_eq!(tensorrt_tile(1440, 1080, None), 256);
        // The transformer's largest tile takes more memory itself.
        assert_eq!(tensorrt_tile(1920, 1440, Some(LARGE_TILE_MEMORY)), 384);
        assert_eq!(tensorrt_tile(1024, 1024, Some(LARGE_TILE_MEMORY)), 256);
        assert_eq!(tensorrt_tile(1024, 1024, Some(LARGE_TILE_MEMORY + LARGE_DIT_TILE_MEMORY)), 384);
    }

    #[test]
    fn the_transformer_tile_of_common_frames() {
        assert_eq!(transformer_tile_area(1440, 1080), 98 * 76);
        assert_eq!(transformer_tile_area(1920, 1080), 128 * 76);
        assert_eq!(transformer_tile_area(1280, 720), 88 * 90);
        assert_eq!(transformer_tile_area(960, 720), 120 * 90);
        assert_eq!(transformer_tile_area(1920, 1440), 128 * 98);
        assert_eq!(transformer_tile_area(1024, 1024), 128 * 128);
        assert_eq!(transformer_tile_area(640, 480), 80 * 60);
    }

    #[test]
    fn longer_clips_are_taken_where_they_were_measured_to_fit() {
        let plenty = Some(28u64 << 30);
        let auto = |w, h, free| clip_length(21, true, true, w, h, free);
        for (w, h) in [(1440, 1080), (1920, 1080), (1922, 1080), (1280, 720), (640, 480)] {
            assert_eq!(auto(w, h, plenty), 33, "{w}x{h}");
        }
        // Frames whose transformer tiles are too large for 33 frames.
        for (w, h) in [(960, 720), (1920, 1440), (1024, 1024), (2880, 2160), (3840, 2160)] {
            assert_eq!(auto(w, h, plenty), 21, "{w}x{h}");
        }
        // Too little memory, or an unknown amount.
        assert_eq!(auto(1440, 1080, Some(LONG_CLIP_MEMORY)), 33);
        assert_eq!(auto(1440, 1080, Some(LONG_CLIP_MEMORY - 1)), 21);
        assert_eq!(auto(1440, 1080, None), 21);
        // A length the user gave stays, and so does the default off TensorRT.
        assert_eq!(clip_length(21, false, true, 1440, 1080, plenty), 21);
        assert_eq!(clip_length(21, true, false, 1440, 1080, plenty), 21);
        assert_eq!(clip_length(45, true, true, 1440, 1080, plenty), 45);
    }

    #[test]
    fn what_the_model_runs_on_is_put_in_words() {
        assert_eq!(runs_on_text(ActiveProvider::Cuda, true), "CUDA with TensorRT");
        assert_eq!(runs_on_text(ActiveProvider::Cuda, false), "CUDA");
        assert_eq!(runs_on_text(ActiveProvider::Cpu, false), "CPU");
    }

    #[test]
    fn frame_counts_follow_the_vae() {
        assert_eq!(padded_frame_count(1), 5);
        assert_eq!(padded_frame_count(5), 5);
        assert_eq!(padded_frame_count(6), 9);
        assert_eq!(padded_frame_count(21), 21);
        assert_eq!(padded_frame_count(22), 25);
        assert_eq!(latent_frames(5), 2);
        assert_eq!(latent_frames(21), 6);
    }

    /// A stand-in for the model: every restored frame holds its source frame's
    /// index and the number of the clip it was restored in. Returns, per output
    /// frame, that index and the (possibly blended) clip number, plus the
    /// length of every clip that was run.
    fn run(total: usize, clip: usize, overlap: usize) -> (Vec<(f32, f32)>, Vec<usize>) {
        run_seeded(total, clip, overlap, Vec::new())
    }

    /// The same, continuing an earlier run whose frames are `seed`.
    fn run_seeded(total: usize, clip: usize, overlap: usize, seed: Vec<Planes>) -> (Vec<(f32, f32)>, Vec<usize>) {
        let mut clips = Clips::new(clip, overlap);
        clips.seed(seed);
        let mut clip_no = 0usize;
        let mut lengths = Vec::new();
        let mut out = Vec::new();
        let mut restore = |sources: &[Arc<Image>]| -> Result<Vec<Planes>> {
            clip_no += 1;
            lengths.push(sources.len());
            Ok(sources.iter().map(|s| vec![f32::from(s.pixels()[0]), clip_no as f32]).collect())
        };
        for i in 0..total {
            let mut image = Image::new(1, 1);
            image.pixels_mut()[0] = i as u8;
            out.extend(clips.push(Arc::new(image), &mut restore).unwrap());
        }
        out.extend(clips.flush(&mut restore).unwrap());
        (out.into_iter().map(|p| (p[0], p[1])).collect(), lengths)
    }

    #[test]
    fn every_frame_comes_back_once_and_in_order() {
        for &(total, clip, overlap) in
            &[(1, 9, 2), (8, 9, 2), (9, 9, 2), (10, 9, 2), (16, 9, 2), (17, 9, 2), (40, 9, 2), (50, 21, 4), (21, 21, 4)]
        {
            let (out, lengths) = run(total, clip, overlap);
            assert_eq!(out.len(), total, "total={total} clip={clip}");
            for (i, (index, _)) in out.iter().enumerate() {
                assert!((index - i as f32).abs() < 1e-3, "total={total} clip={clip}: frame {i} is {index}");
            }
            // Only a video shorter than one clip is restored as a short clip.
            if total >= clip {
                assert!(lengths.iter().all(|&l| l == clip), "total={total}: {lengths:?}");
            } else {
                assert_eq!(lengths, vec![total]);
            }
        }
    }

    #[test]
    fn shared_frames_fade_from_one_clip_to_the_next() {
        // Clips of 9 sharing 2: clip 1 = frames 0..9, clip 2 = frames 7..16.
        let (out, lengths) = run(16, 9, 2);
        assert_eq!(lengths, vec![9, 9]);
        assert_eq!(out[6].1, 1.0);
        // Frame 7 is two thirds clip 1, frame 8 two thirds clip 2.
        assert!((out[7].1 - (1.0 + 1.0 / 3.0)).abs() < 1e-4, "{}", out[7].1);
        assert!((out[8].1 - (1.0 + 2.0 / 3.0)).abs() < 1e-4, "{}", out[8].1);
        assert_eq!(out[9].1, 2.0);
    }

    #[test]
    fn a_continued_run_fades_in_from_the_earlier_output() {
        // The earlier run's frames count as clip 0.
        let old = |n: usize| -> Vec<Planes> { (0..n).map(|i| vec![i as f32, 0.0]).collect() };
        let (out, lengths) = run_seeded(16, 9, 2, old(2));
        assert_eq!(lengths, vec![9, 9]);
        assert_eq!(out.len(), 16);
        assert!(out.iter().enumerate().all(|(i, f)| (f.0 - i as f32).abs() < 1e-3));
        // Two thirds old, then one third old, then the new clip alone.
        assert!((out[0].1 - 1.0 / 3.0).abs() < 1e-4, "{}", out[0].1);
        assert!((out[1].1 - 2.0 / 3.0).abs() < 1e-4, "{}", out[1].1);
        assert_eq!(out[2].1, 1.0);
        // The next clip border is as always.
        assert!(out[7].1 > 1.0 && out[7].1 < 2.0);

        // More old frames than clips share: the extra ones are not used.
        let (out, _) = run_seeded(16, 9, 2, old(5));
        assert_eq!(out.len(), 16);
        assert_eq!(out[2].1, 1.0);

        // Fewer frames left than old frames given: each still comes back once.
        for left in 1..=3 {
            let (out, lengths) = run_seeded(left, 9, 4, old(4));
            assert_eq!(lengths, vec![left]);
            assert_eq!(out.len(), left);
            assert!(out[0].1 > 0.0 && out[0].1 < 1.0, "{}", out[0].1);
        }
        // Nothing left at all: nothing comes back.
        let (out, lengths) = run_seeded(0, 9, 4, old(4));
        assert!(out.is_empty() && lengths.is_empty());
    }

    #[test]
    fn last_clip_reaches_back_for_a_full_length() {
        // 12 frames, clips of 9 sharing 2: the second clip covers frames 3..12
        // instead of being a short clip of 5.
        let (out, lengths) = run(12, 9, 2);
        assert_eq!(lengths, vec![9, 9]);
        assert_eq!(out[6].1, 1.0);
        assert!(out[7].1 > 1.0 && out[7].1 < 2.0);
        assert_eq!(out[11].1, 2.0);
        // Without shared frames the clips simply follow each other.
        let (out, lengths) = run(12, 9, 0);
        assert_eq!(lengths, vec![9, 9]);
        assert_eq!((out[8].1, out[9].1), (1.0, 2.0));
    }

    #[test]
    fn missing_model_is_reported() {
        let e = locate_model("no-such-seedvr2-model").unwrap_err().to_string();
        assert!(e.contains("not found"), "{e}");
    }
}
