//! Fetching what the ONNX processors need and the package cannot ship:
//! ONNX Runtime with NVIDIA's CUDA libraries, the SeedVR2 model and,
//! optionally, TensorRT.
//!
//! Every file is pinned to one version by its SHA-256 checksum. Downloads are
//! kept as `<name>.part` until they are complete, so an interrupted download
//! continues where it stopped. Certificates are checked against the operating
//! system's store, which also works behind security software that inspects
//! TLS connections.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::resources;

/// How a downloaded file becomes part of the installation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unpack {
    /// The file is used as it is.
    Keep,
    /// An archive (zip, wheel or tar.gz): every shared library in it is
    /// taken out, and the archive is deleted.
    Libraries,
}

/// One file to download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Item {
    /// File name of the download.
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    /// Folder below the data directory the item goes into.
    pub folder: &'static str,
    pub unpack: Unpack,
    /// A file in `folder` that is there once the item is installed.
    pub probe: &'static str,
}

/// A group of files that is installed together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Component {
    pub id: &'static str,
    pub title: &'static str,
    pub items: &'static [Item],
}

impl Component {
    /// Bytes to download when nothing of it is there yet.
    pub fn size(&self) -> u64 {
        self.items.iter().map(|item| item.size).sum()
    }
}

const RUNTIME_DIR: &str = "onnxruntime";
const SEEDVR2_DIR: &str = "models/seedvr2-3b-fp16";

macro_rules! library {
    ($name:expr, $url:expr, $size:expr, $sha256:expr, $probe:expr) => {
        Item {
            name: $name,
            url: $url,
            size: $size,
            sha256: $sha256,
            folder: RUNTIME_DIR,
            unpack: Unpack::Libraries,
            probe: $probe,
        }
    };
}

macro_rules! pypi {
    ($path:expr, $name:expr) => {
        concat!("https://files.pythonhosted.org/packages/", $path, "/", $name)
    };
}

/// ONNX Runtime 1.32.0 (GPU build for CUDA 12) and the CUDA 12 / cuDNN 9
/// libraries it loads, from NVIDIA's redistributable packages on PyPI.
#[cfg(windows)]
const RUNTIME_ITEMS: &[Item] = &[
    library!(
        "onnxruntime-win-x64-gpu_cuda12-1.32.0.zip",
        "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-gpu_cuda12-1.32.0.zip",
        463_230_136,
        "11b2ee6bc3c25b559503ec52eca14515d6e38dc4c532cc3017644b0f01d83a39",
        "onnxruntime_providers_cuda.dll"
    ),
    library!(
        "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
        pypi!(
            "20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed",
            "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl"
        ),
        553_162_896,
        "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
        "cublasLt64_12.dll"
    ),
    library!(
        "nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl",
        pypi!(
            "59/df/e7c3a360be4f7b93cee39271b792669baeb3846c58a4df6dfcf187a7ffab",
            "nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl"
        ),
        3_591_604,
        "8e018af8fa02363876860388bd10ccb89eb9ab8fb0aa749aaf58430a9f7c4891",
        "cudart64_12.dll"
    ),
    library!(
        "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl",
        pypi!(
            "52/de/823919be3b9d0ccbf1f784035423c5f18f4267fb0123558d58b813c6ec86",
            "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl"
        ),
        76_408_187,
        "72972ebdcf504d69462d3bcd67e7b81edd25d0fb85a2c46d3ea3517666636349",
        "nvrtc64_120_0.dll"
    ),
    library!(
        "nvidia_nvjitlink_cu12-12.9.86-py3-none-win_amd64.whl",
        pypi!(
            "dd/7e/2eecb277d8a98184d881fb98a738363fd4f14577a4d2d7f8264266e82623",
            "nvidia_nvjitlink_cu12-12.9.86-py3-none-win_amd64.whl"
        ),
        35_584_936,
        "cc6fcec260ca843c10e34c936921a1c426b351753587fdd638e8cff7b16bb9db",
        "nvJitLink_120_0.dll"
    ),
    library!(
        "nvidia_cufft_cu12-11.4.1.4-py3-none-win_amd64.whl",
        pypi!(
            "20/ee/29955203338515b940bd4f60ffdbc073428f25ef9bfbce44c9a066aedc5c",
            "nvidia_cufft_cu12-11.4.1.4-py3-none-win_amd64.whl"
        ),
        200_067_309,
        "8e5bfaac795e93f80611f807d42844e8e27e340e0cde270dcb6c65386d795b80",
        "cufft64_11.dll"
    ),
    library!(
        "nvidia_curand_cu12-10.3.10.19-py3-none-win_amd64.whl",
        pypi!(
            "e5/98/1bd66fd09cbe1a5920cb36ba87029d511db7cca93979e635fd431ad3b6c0",
            "nvidia_curand_cu12-10.3.10.19-py3-none-win_amd64.whl"
        ),
        68_774_847,
        "e8129e6ac40dc123bd948e33d3e11b4aa617d87a583fa2f21b3210e90c743cde",
        "curand64_10.dll"
    ),
    library!(
        "nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl",
        pypi!(
            "3e/fe/ed733d2337cdde5af83f6520778c90d5fe6bd5e5cbca16e368e8392ae5f8",
            "nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl"
        ),
        698_319_054,
        "69e3b98a4307d9981cdb9503e252a9c7d1d760ded838b5728db98b714ba97088",
        "cudnn_engines_precompiled64_9.dll"
    ),
];

#[cfg(not(windows))]
const RUNTIME_ITEMS: &[Item] = &[
    library!(
        "onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz",
        "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz",
        464_621_578,
        "78d4893569fb3a9ed61cb860a89241133c33e09b08d25043a1b6e72bd918099b",
        "libonnxruntime_providers_cuda.so"
    ),
    library!(
        "nvidia_cublas_cu12-12.9.2.10-py3-none-manylinux_2_27_x86_64.whl",
        pypi!(
            "cb/c0/0a517bfe63ccd3b92eb254d264e28fca3c7cab75d07daea315250fb1bf73",
            "nvidia_cublas_cu12-12.9.2.10-py3-none-manylinux_2_27_x86_64.whl"
        ),
        581_240_110,
        "e4f53a8ca8c5d6e8c492d0d0a3d565ecb59a751b19cfdaa4f6da0ab2104c1702",
        "libcublasLt.so.12"
    ),
    library!(
        "nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        pypi!(
            "bc/46/a92db19b8309581092a3add7e6fceb4c301a3fd233969856a8cbf042cd3c",
            "nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
        ),
        3_493_179,
        "25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3",
        "libcudart.so.12"
    ),
    library!(
        "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        pypi!(
            "b8/85/e4af82cc9202023862090bfca4ea827d533329e925c758f0cde964cb54b7",
            "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
        ),
        89_568_129,
        "210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4",
        "libnvrtc.so.12"
    ),
    library!(
        "nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        pypi!(
            "46/0c/c75bbfb967457a0b7670b8ad267bfc4fffdf341c074e0a80db06c24ccfd4",
            "nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
        ),
        39_748_338,
        "e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9",
        "libnvJitLink.so.12"
    ),
    library!(
        "nvidia_cufft_cu12-11.4.1.4-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        pypi!(
            "95/f4/61e6996dd20481ee834f57a8e9dca28b1869366a135e0d42e2aa8493bdd4",
            "nvidia_cufft_cu12-11.4.1.4-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
        ),
        200_877_592,
        "c67884f2a7d276b4b80eb56a79322a95df592ae5e765cf1243693365ccab4e28",
        "libcufft.so.11"
    ),
    library!(
        "nvidia_curand_cu12-10.3.10.19-py3-none-manylinux_2_27_x86_64.whl",
        pypi!(
            "31/44/193a0e171750ca9f8320626e8a1f2381e4077a65e69e2fb9708bd479e34a",
            "nvidia_curand_cu12-10.3.10.19-py3-none-manylinux_2_27_x86_64.whl"
        ),
        68_295_626,
        "49b274db4780d421bd2ccd362e1415c13887c53c214f0d4b761752b8f9f6aa1e",
        "libcurand.so.10"
    ),
    library!(
        "nvidia_cudnn_cu12-9.29.0.40-py3-none-manylinux_2_27_x86_64.whl",
        pypi!(
            "b0/d4/61e0dbc4673928440c8be78293ae2eb8c485889d29e71b09cc3041934c59",
            "nvidia_cudnn_cu12-9.29.0.40-py3-none-manylinux_2_27_x86_64.whl"
        ),
        722_408_951,
        "d9b9184290e7f9997bcd7ccaef4e992f7f736e0717755bbd6002afac611e97aa",
        "libcudnn.so.9"
    ),
];

/// TensorRT 10.14.1, the version ONNX Runtime 1.32.0 is built against.
#[cfg(windows)]
const TENSORRT_ITEMS: &[Item] = &[library!(
    "tensorrt_cu12_libs-10.14.1.48-py2.py3-none-win_amd64.whl",
    "https://pypi.nvidia.com/tensorrt-cu12-libs/tensorrt_cu12_libs-10.14.1.48-py2.py3-none-win_amd64.whl",
    1_879_160_299,
    "4585a3e8ff288ab63699f40566d9931dae663e3baa242c6c5b2e0b2262f1d777",
    "nvinfer_10.dll"
)];

#[cfg(not(windows))]
const TENSORRT_ITEMS: &[Item] = &[library!(
    "tensorrt_cu12_libs-10.14.1.48-py2.py3-none-manylinux_2_28_x86_64.whl",
    "https://pypi.nvidia.com/tensorrt-cu12-libs/tensorrt_cu12_libs-10.14.1.48-py2.py3-none-manylinux_2_28_x86_64.whl",
    3_960_384_445,
    "ee475168a5706791a9dbe7bfcae0f42d79bcd334cd4ed4111a57bdd2d0095b27",
    "libnvinfer.so.10"
)];

macro_rules! seedvr2_file {
    ($name:expr, $size:expr, $sha256:expr) => {
        Item {
            name: $name,
            // Pinned to one revision of the repository.
            url: concat!(
                "https://huggingface.co/moonbox-dev/SeedVR2-3B-ONNX/resolve/",
                "e2a111d55922e9059a0d663bc189da766fc6b775/fp16/",
                $name
            ),
            size: $size,
            sha256: $sha256,
            folder: SEEDVR2_DIR,
            unpack: Unpack::Keep,
            probe: $name,
        }
    };
}

/// SeedVR2-3B in half precision as ONNX graphs (Apache-2.0).
const SEEDVR2_ITEMS: &[Item] = &[
    seedvr2_file!("LICENSE.txt", 11_535, "fa62fea050d25dbb5915b80cbb0a27b43317fe3c3fc614c0142b7d7429b24a3c"),
    seedvr2_file!("dit.onnx", 1_560_101, "2abfbfe54b7a8d35d57b82194ea60f127f37f00f89e4bdcfabe1c34343a0c36c"),
    seedvr2_file!(
        "vae_enc_first.onnx",
        200_468_788,
        "d6a9041ed8a4eacf403229894704327dab9275218ac933dcd54cd44cb0db6dbe"
    ),
    seedvr2_file!("vae_enc_next.onnx", 200_339_836, "bcffa79fd16db2acc4953c043722f26defaa84723865a64a0a9cfe3af64f45d2"),
    seedvr2_file!(
        "vae_dec_first.onnx",
        301_715_063,
        "8250314ef04dcae8adf28b5209baa254ba478537257206cce5f6670cd7eb05a7"
    ),
    seedvr2_file!("vae_dec_next.onnx", 301_538_837, "e300dd92f6f72a1bd2857fd3bbe04c5e31b71a93b88edd0ed390028baf46ff73"),
    seedvr2_file!("dit.onnx.data", 6_690_503_344, "bd4afa1dd50ea2a967757f52a717ca38843483f1af676fc46b87a83a3000a618"),
];

/// ONNX Runtime and the NVIDIA libraries: needed by `onnx` and `seedvr2`.
pub const RUNTIME: Component =
    Component { id: "runtime", title: "ONNX Runtime with the NVIDIA CUDA libraries", items: RUNTIME_ITEMS };

/// The SeedVR2 model.
pub const SEEDVR2: Component = Component { id: "seedvr2", title: "the SeedVR2 model", items: SEEDVR2_ITEMS };

/// TensorRT: optional, makes SeedVR2 faster.
pub const TENSORRT: Component = Component { id: "tensorrt", title: "NVIDIA TensorRT", items: TENSORRT_ITEMS };

/// Where downloads are installed: the folder named by `VIDEO2X_DATA_DIR`,
/// else the program's own folder when it can be written to, else the
/// per-user data folder. All three are searched when resources are looked up.
pub fn install_root() -> PathBuf {
    if let Some(dir) = std::env::var_os(resources::DATA_DIR_ENV).filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    let beside_program = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf));
    if let Some(dir) = beside_program.filter(|dir| writable(dir)) {
        return dir;
    }
    resources::user_data_dir().unwrap_or_default()
}

fn writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".video2x-write-test-{}", std::process::id()));
    let ok = File::create(&probe).is_ok();
    let _ = fs::remove_file(&probe);
    ok
}

fn installed(item: &Item, root: &Path) -> bool {
    // Anywhere the program looks counts, not only where downloads go.
    let relative = Path::new(item.folder).join(item.probe);
    root.join(&relative).is_file() || resources::find_resource(&relative).is_some_and(|found| found.is_file())
}

/// The items of `components` that are not installed yet.
pub fn missing(components: &[Component], root: &Path) -> Vec<Item> {
    components.iter().flat_map(|c| c.items.iter()).filter(|item| !installed(item, root)).copied().collect()
}

pub fn is_installed(component: &Component, root: &Path) -> bool {
    missing(&[*component], root).is_empty()
}

/// Where a download is kept until it is complete.
fn part_path(item: &Item, root: &Path) -> PathBuf {
    root.join("downloads").join(format!("{}.part", item.name))
}

/// Bytes still to download for `components`: what is missing, less what an
/// earlier, unfinished download has brought already.
pub fn missing_size(components: &[Component], root: &Path) -> u64 {
    missing(components, root).iter().map(|item| item.size - file_len(&part_path(item, root)).min(item.size)).sum()
}

/// A file that is there from the start of a component's installation until
/// its end.
fn pending_path(component: &Component, root: &Path) -> PathBuf {
    root.join("downloads").join(format!("{}.pending", component.id))
}

/// Whether an installation of `component` below `root` was started and did
/// not get to its end: some of its files may be there and look usable while
/// others are still missing.
pub fn is_unfinished(component: &Component, root: &Path) -> bool {
    pending_path(component, root).is_file() && !is_installed(component, root)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Downloading,
    Checking,
    Unpacking,
}

/// Where an installation is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// The file being worked on.
    pub name: &'static str,
    pub step: Step,
    /// Bytes downloaded, over all files of this installation.
    pub done: u64,
    pub total: u64,
}

/// How an installation ended when it did not fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Done,
    /// Stopped on request; what was downloaded so far is kept for next time.
    Cancelled,
}

/// Attempts in a row that get nowhere before a download is given up.
const ATTEMPTS: u32 = 6;
/// Times a file may arrive with the wrong checksum.
const DAMAGED_LIMIT: u32 = 2;
const CHUNK: usize = 1 << 18;
/// Bytes collected from the network before they are written to the file.
const WRITE_SIZE: usize = 1 << 20;

/// How files are fetched.
struct Net {
    agent: ureq::Agent,
    /// Wait before another attempt, times the failures in a row.
    pause: Duration,
}

impl Net {
    fn new(https_only: bool, pause: Duration) -> Net {
        let tls = ureq::tls::TlsConfig::builder().root_certs(ureq::tls::RootCerts::PlatformVerifier).build();
        let agent = ureq::Agent::config_builder()
            .tls_config(tls)
            .https_only(https_only)
            .user_agent(concat!("video2x/", env!("CARGO_PKG_VERSION")))
            .timeout_resolve(Some(Duration::from_secs(30)))
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            // A stalled connection ends instead of hanging; the download
            // then continues on a new one.
            .timeout_per_read(Some(Duration::from_secs(60)))
            .build()
            .new_agent();
        Net { agent, pause }
    }
}

fn sha256_hex(path: &Path, cancelled: &dyn Fn() -> bool) -> Result<Option<String>> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; CHUNK];
    loop {
        if cancelled() {
            return Ok(None);
        }
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(Some(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()))
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path).map_or(0, |m| m.len())
}

/// One attempt at bringing `part` up to the item's size. `Ok(false)` means
/// cancelled. Errors are worth another attempt.
fn fetch_once(
    agent: &ureq::Agent,
    item: &Item,
    part: &Path,
    on_bytes: &mut dyn FnMut(u64) -> bool,
) -> std::result::Result<bool, String> {
    let io_err = |e: io::Error| e.to_string();
    let mut have = file_len(part);
    if have > item.size {
        fs::remove_file(part).map_err(io_err)?;
        have = 0;
    }
    if have == item.size {
        return Ok(!on_bytes(have));
    }
    let mut request = agent.get(item.url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let mut response = match request.call() {
        Ok(response) => response,
        Err(ureq::Error::StatusCode(416)) => {
            // The server will not continue from here: start the file over.
            fs::remove_file(part).map_err(io_err)?;
            return Err("the server refused to continue the download".into());
        }
        Err(e) => return Err(e.to_string()),
    };
    let continued = response.status().as_u16() == 206;
    let mut file = OpenOptions::new().create(true).write(true).truncate(false).open(part).map_err(io_err)?;
    if continued {
        file.seek(SeekFrom::Start(have)).map_err(io_err)?;
    } else {
        // The whole file is being sent again.
        file.set_len(0).map_err(io_err)?;
        have = 0;
    }
    let mut reader = response.body_mut().as_reader();
    // The network hands over a few kilobytes at a time. They are collected
    // and written a megabyte at a time: where every write to the file is
    // slow (security software that looks at each one), small writes would
    // hold the whole download back.
    let mut buffer = vec![0u8; WRITE_SIZE];
    let mut filled = 0;
    let mut ended = false;
    while !ended {
        if on_bytes(have + filled as u64) {
            // Keep what has arrived.
            file.write_all(&buffer[..filled]).map_err(io_err)?;
            return Ok(false);
        }
        // An error here still leaves what was collected before it in the file.
        let read = reader.read(&mut buffer[filled..]);
        match read {
            Ok(0) => ended = true,
            Ok(n) => filled += n,
            Err(_) => ended = true,
        }
        if have + filled as u64 > item.size {
            return Err("the server sent more data than expected".into());
        }
        if filled == buffer.len() || ended {
            file.write_all(&buffer[..filled]).map_err(io_err)?;
            have += filled as u64;
            filled = 0;
        }
        read.map_err(io_err)?;
    }
    file.flush().map_err(io_err)?;
    if have < item.size {
        return Err("the connection ended early".into());
    }
    Ok(true)
}

/// Whether a file inside an archive is a shared library to take out.
fn is_library(name: &str) -> bool {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    if cfg!(windows) {
        base.to_ascii_lowercase().ends_with(".dll")
    } else {
        base.starts_with("lib") && (base.ends_with(".so") || base.contains(".so."))
    }
}

/// The file name of an archive member; only that is used, so nothing can be
/// written outside the folder being filled.
fn base_name(name: &str) -> Option<&str> {
    let base = name.rsplit(['/', '\\']).next()?;
    (!base.is_empty() && base != "." && base != "..").then_some(base)
}

/// Write `reader` to `folder/name` by way of a temporary file, so a stop
/// halfway leaves no half-written library under its real name.
fn write_out(reader: &mut dyn Read, folder: &Path, name: &str, cancelled: &dyn Fn() -> bool) -> Result<bool> {
    let temporary = folder.join(format!("{name}.v2x-tmp"));
    let mut out = File::create(&temporary)?;
    let mut buffer = vec![0u8; CHUNK];
    loop {
        if cancelled() {
            drop(out);
            let _ = fs::remove_file(&temporary);
            return Ok(false);
        }
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        out.write_all(&buffer[..n])?;
    }
    out.flush()?;
    drop(out);
    let target = folder.join(name);
    let _ = fs::remove_file(&target);
    fs::rename(&temporary, &target)?;
    Ok(true)
}

fn bad_archive(item: &Item, e: impl std::fmt::Display) -> Error {
    Error::Resource(format!("'{}' could not be unpacked: {e}", item.name))
}

fn unpack_zip(item: &Item, archive: &Path, folder: &Path, cancelled: &dyn Fn() -> bool) -> Result<bool> {
    let mut zip = zip::ZipArchive::new(File::open(archive)?).map_err(|e| bad_archive(item, e))?;
    let mut members: Vec<(usize, String)> = Vec::new();
    for index in 0..zip.len() {
        let entry = zip.by_index(index).map_err(|e| bad_archive(item, e))?;
        if !entry.is_dir() && is_library(entry.name()) {
            if let Some(base) = base_name(entry.name()) {
                members.push((index, base.to_owned()));
            }
        }
    }
    // The probe goes last: its presence says the item is complete.
    members.sort_by_key(|(_, base)| base == item.probe);
    for (index, base) in members {
        let mut entry = zip.by_index(index).map_err(|e| bad_archive(item, e))?;
        if !write_out(&mut entry, folder, &base, cancelled)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(not(windows))]
fn unpack_tar_gz(item: &Item, archive: &Path, folder: &Path, cancelled: &dyn Fn() -> bool) -> Result<bool> {
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(File::open(archive)?));
    // Versioned libraries come with short names that are links to them.
    let mut links: Vec<(String, String)> = Vec::new();
    let last = format!("{}.v2x-last", item.probe);
    let mut probe_waits = false;
    for entry in tar.entries().map_err(|e| bad_archive(item, e))? {
        let mut entry = entry.map_err(|e| bad_archive(item, e))?;
        let path = entry.path().map_err(|e| bad_archive(item, e))?.to_string_lossy().into_owned();
        let Some(base) = base_name(&path).map(str::to_owned) else { continue };
        if !is_library(&base) {
            continue;
        }
        let kind = entry.header().entry_type();
        if kind.is_symlink() || kind.is_hard_link() {
            let target = entry.link_name().map_err(|e| bad_archive(item, e))?;
            if let Some(target) = target.as_ref().and_then(|t| t.to_str()).and_then(base_name) {
                links.push((base, target.to_owned()));
            }
        } else if kind.is_file() {
            // The probe gets its real name last: its presence says the item
            // is complete.
            let name = if base == item.probe {
                probe_waits = true;
                last.as_str()
            } else {
                base.as_str()
            };
            if !write_out(&mut entry, folder, name, cancelled)? {
                return Ok(false);
            }
        }
    }
    // The links become copies. They may point at other links; a few rounds
    // settle them.
    for _ in 0..4 {
        for (name, target) in &links {
            let from = if probe_waits && target == item.probe { folder.join(&last) } else { folder.join(target) };
            let to = folder.join(name);
            if name != item.probe && from.is_file() && !to.exists() {
                fs::copy(&from, &to)?;
            }
        }
    }
    if probe_waits {
        fs::rename(folder.join(&last), folder.join(item.probe))?;
    } else if let Some((_, target)) = links.iter().find(|(name, _)| name == item.probe) {
        fs::copy(folder.join(target), folder.join(item.probe))?;
    }
    Ok(true)
}

fn unpack(item: &Item, archive: &Path, folder: &Path, cancelled: &dyn Fn() -> bool) -> Result<bool> {
    #[cfg(not(windows))]
    if item.name.ends_with(".tgz") || item.name.ends_with(".tar.gz") {
        return unpack_tar_gz(item, archive, folder, cancelled);
    }
    unpack_zip(item, archive, folder, cancelled)
}

/// Download and install what is missing of `components` below `root`.
///
/// `progress` is called often; `cancelled` is asked often and ends the
/// installation when it returns `true`. Finished files stay, and so does a
/// partly downloaded one, which a later call continues.
pub fn install(
    components: &[Component],
    root: &Path,
    progress: &mut dyn FnMut(Progress),
    cancelled: &dyn Fn() -> bool,
) -> Result<Outcome> {
    install_with(components, root, &Net::new(true, Duration::from_secs(2)), progress, cancelled)
}

fn install_with(
    components: &[Component],
    root: &Path,
    net: &Net,
    progress: &mut dyn FnMut(Progress),
    cancelled: &dyn Fn() -> bool,
) -> Result<Outcome> {
    let items = missing(components, root);
    if !items.is_empty() {
        fs::create_dir_all(root.join("downloads"))?;
        for component in components.iter().filter(|c| !is_installed(c, root)) {
            File::create(pending_path(component, root))?;
        }
        let outcome = install_items(&items, root, net, progress, cancelled)?;
        if outcome != Outcome::Done {
            return Ok(outcome);
        }
    }
    // The markers of everything that is complete go, also those another
    // installation left.
    for component in components.iter().chain(&[RUNTIME, SEEDVR2, TENSORRT]) {
        if is_installed(component, root) {
            let _ = fs::remove_file(pending_path(component, root));
        }
    }
    // Empty now, unless other downloads wait there.
    let _ = fs::remove_dir(root.join("downloads"));
    Ok(Outcome::Done)
}

fn install_items(
    items: &[Item],
    root: &Path,
    net: &Net,
    progress: &mut dyn FnMut(Progress),
    cancelled: &dyn Fn() -> bool,
) -> Result<Outcome> {
    let total: u64 = items.iter().map(|item| item.size).sum();
    fs::create_dir_all(root.join("downloads"))?;
    let mut finished = 0u64;

    for item in items {
        let folder = root.join(item.folder);
        fs::create_dir_all(&folder)?;
        let part = part_path(item, root);
        log::info!("Downloading {} ({:.0} MB)", item.name, item.size as f64 / 1e6);

        let mut failures = 0;
        let mut damaged = 0;
        loop {
            let before = file_len(&part);
            let mut on_bytes = |have: u64| {
                progress(Progress { name: item.name, step: Step::Downloading, done: finished + have, total });
                cancelled()
            };
            match fetch_once(&net.agent, item, &part, &mut on_bytes) {
                Ok(true) => {}
                Ok(false) => return Ok(Outcome::Cancelled),
                Err(reason) => {
                    // An attempt that got somewhere does not count against
                    // the limit: a long download may be cut off many times.
                    if file_len(&part) >= before + (item.size / 64).clamp(1, 1 << 20) {
                        failures = 0;
                    }
                    failures += 1;
                    if failures >= ATTEMPTS {
                        return Err(Error::Resource(format!(
                            "Downloading {} failed: {reason}. What was downloaded is kept; starting the download \
                             again continues it.",
                            item.name
                        )));
                    }
                    log::warn!("Downloading {} was interrupted ({reason}); trying again", item.name);
                    let wait_until = Instant::now() + net.pause * failures;
                    while Instant::now() < wait_until {
                        if cancelled() {
                            return Ok(Outcome::Cancelled);
                        }
                        std::thread::sleep(Duration::from_millis(100).min(net.pause));
                    }
                    continue;
                }
            }

            progress(Progress { name: item.name, step: Step::Checking, done: finished + item.size, total });
            match sha256_hex(&part, cancelled)? {
                None => return Ok(Outcome::Cancelled),
                Some(sum) if sum == item.sha256 => break,
                Some(_) => {
                    // Never keep or unpack a file that is not the pinned one.
                    fs::remove_file(&part)?;
                    damaged += 1;
                    if damaged >= DAMAGED_LIMIT {
                        return Err(Error::Resource(format!(
                            "{} arrived damaged or is not the expected file (its checksum differs).",
                            item.name
                        )));
                    }
                    log::warn!("{} arrived damaged; downloading it again", item.name);
                }
            }
        }

        match item.unpack {
            Unpack::Keep => {
                let target = folder.join(item.name);
                let _ = fs::remove_file(&target);
                fs::rename(&part, &target)?;
            }
            Unpack::Libraries => {
                progress(Progress { name: item.name, step: Step::Unpacking, done: finished + item.size, total });
                if !unpack(item, &part, &folder, cancelled)? {
                    return Ok(Outcome::Cancelled);
                }
                if !folder.join(item.probe).is_file() {
                    return Err(bad_archive(item, format!("it does not hold {}", item.probe)));
                }
                fs::remove_file(&part)?;
            }
        }
        finished += item.size;
    }
    Ok(Outcome::Done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Cursor};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn the_lists_are_consistent() {
        for component in [RUNTIME, SEEDVR2, TENSORRT] {
            assert!(!component.items.is_empty());
            for item in component.items {
                assert!(item.url.starts_with("https://"), "{}", item.url);
                assert!(item.url.ends_with(item.name), "{}", item.url);
                assert_eq!(item.sha256.len(), 64, "{}", item.name);
                assert!(item.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
                assert!(item.size > 0);
                match item.unpack {
                    Unpack::Keep => assert_eq!(item.probe, item.name),
                    Unpack::Libraries => assert!(is_library(item.probe), "{}", item.probe),
                }
            }
        }
        assert!(SEEDVR2.size() > 7_000_000_000 && SEEDVR2.size() < 8_000_000_000);
        // The largest file goes last, so that a stop costs the least.
        assert_eq!(SEEDVR2.items.last().unwrap().name, "dit.onnx.data");
        // What the program looks for is among what the runtime download brings.
        assert!(RUNTIME.items[0].name.starts_with("onnxruntime-"));
    }

    #[test]
    fn libraries_are_recognised() {
        if cfg!(windows) {
            assert!(is_library("nvidia/cudnn/bin/cudnn64_9.dll"));
            assert!(is_library("onnxruntime-win-x64-gpu-1.32.0/lib/onnxruntime.DLL"));
            assert!(!is_library("onnxruntime-win-x64-gpu-1.32.0/lib/onnxruntime.lib"));
            assert!(!is_library("nvidia/cudnn/include/cudnn.h"));
        } else {
            assert!(is_library("nvidia/cublas/lib/libcublas.so.12"));
            assert!(is_library("onnxruntime-linux-x64-gpu-1.32.0/lib/libonnxruntime.so"));
            assert!(is_library("lib/libonnxruntime.so.1.32.0"));
            assert!(!is_library("nvidia/cublas/include/cublas.h"));
            assert!(!is_library("share/notes.so.txt"));
        }
        assert_eq!(base_name("a/b/c.dll"), Some("c.dll"));
        assert_eq!(base_name("a\\b\\c.dll"), Some("c.dll"));
        assert_eq!(base_name("a/.."), None);
        assert_eq!(base_name("a/"), None);
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("v2x-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sha256_of(bytes: &[u8]) -> &'static str {
        let sum: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
        Box::leak(sum.into_boxed_str())
    }

    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761).max(1);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect()
    }

    /// Names of two libraries as this platform spells them.
    fn library_names() -> (&'static str, &'static str) {
        if cfg!(windows) {
            ("one.dll", "two.dll")
        } else {
            ("libone.so.1", "libtwo.so")
        }
    }

    fn zip_of(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (name, bytes) in members {
            zip.start_file(*name, options).unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    /// A small HTTP server for one test: serves `files`, honours `Range`,
    /// and cuts the first answer for each name in `cut` off halfway.
    struct Server {
        port: u16,
        /// Every request as `"<path> <range or ->"`.
        requests: Arc<Mutex<Vec<String>>>,
    }

    fn serve(files: Vec<(&'static str, Vec<u8>)>, cut: &'static [&'static str]) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                if reader.read_line(&mut line).is_err() {
                    continue;
                }
                let path = line.split_whitespace().nth(1).unwrap_or("/").trim_start_matches('/').to_owned();
                let mut start = 0usize;
                let mut range = "-".to_owned();
                loop {
                    let mut header = String::new();
                    if reader.read_line(&mut header).unwrap_or(0) == 0 || header.trim().is_empty() {
                        break;
                    }
                    if let Some(value) = header.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        range = value.trim().to_owned();
                        start = value.trim().trim_end_matches('-').parse().unwrap();
                    }
                }
                let first = {
                    let mut seen = seen.lock().unwrap();
                    let first = !seen.iter().any(|r: &String| r.starts_with(&format!("{path} ")));
                    seen.push(format!("{path} {range}"));
                    first
                };
                let Some((_, body)) = files.iter().find(|(name, _)| *name == path) else {
                    let _ =
                        stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                };
                let rest = &body[start.min(body.len())..];
                let head = if start > 0 {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\n",
                        body.len() - 1,
                        body.len()
                    )
                } else {
                    "HTTP/1.1 200 OK\r\n".to_owned()
                };
                let head = format!("{head}Content-Length: {}\r\nConnection: close\r\n\r\n", rest.len());
                let send = if first && cut.contains(&path.as_str()) { &rest[..rest.len() / 2] } else { rest };
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(send);
            }
        });
        Server { port, requests }
    }

    fn item(server: &Server, name: &'static str, body: &[u8], folder: &'static str, unpack: Unpack) -> Item {
        let probe = if unpack == Unpack::Libraries { library_names().0 } else { name };
        Item {
            name,
            url: Box::leak(format!("http://127.0.0.1:{}/{name}", server.port).into_boxed_str()),
            size: body.len() as u64,
            sha256: sha256_of(body),
            folder,
            unpack,
            probe,
        }
    }

    fn test_net() -> Net {
        Net::new(false, Duration::ZERO)
    }

    impl Server {
        /// Where each request for `name` started: `None` for the whole file,
        /// else the first byte asked for.
        fn starts(&self, name: &str) -> Vec<Option<u64>> {
            let requests = self.requests.lock().unwrap();
            let ranges = requests.iter().filter_map(|r| r.strip_prefix(name)?.strip_prefix(' '));
            ranges.map(|range| range.trim_end_matches('-').parse().ok()).collect()
        }
    }

    /// The file was asked for once from its start and then, if at all, only
    /// from further and further in: never started over. (A connection on the
    /// test machine may break off on its own, which adds requests.)
    fn assert_continued(starts: &[Option<u64>]) {
        assert_eq!(starts.first(), Some(&None), "{starts:?}");
        assert!(starts[1..].iter().all(Option::is_some), "{starts:?}");
        assert!(starts[1..].windows(2).all(|pair| pair[0] < pair[1]), "{starts:?}");
    }

    #[test]
    fn files_are_downloaded_checked_and_unpacked() {
        let (one, two) = library_names();
        let model = noise(300_000, 1);
        let archive = zip_of(&[
            (&format!("pkg/bin/{one}"), b"first library"),
            // A hostile path: only the file name counts.
            (&format!("../../{two}"), b"second library"),
            ("pkg/readme.txt", b"not a library"),
        ]);
        // The model's first answer breaks off halfway.
        let server = serve(vec![("model.bin", model.clone()), ("libs.zip", archive.clone())], &["model.bin"]);
        let items = [
            item(&server, "model.bin", &model, "models/test", Unpack::Keep),
            item(&server, "libs.zip", &archive, "runtime", Unpack::Libraries),
        ];
        let root = scratch("download");
        let mut steps = Vec::new();
        let mut last = 0;
        let mut progress = |p: Progress| {
            assert!(p.done >= last && p.done <= p.total, "progress goes forward and stays within the total");
            last = p.done;
            if steps.last() != Some(&(p.name, p.step)) {
                steps.push((p.name, p.step));
            }
        };
        let list = [Component { id: "t", title: "test", items: Box::leak(Box::new(items)) }];
        let outcome = install_with(&list, &root, &test_net(), &mut progress, &|| false).unwrap();
        assert_eq!(outcome, Outcome::Done);
        assert_eq!(last, (model.len() + archive.len()) as u64);
        assert_eq!(
            steps,
            vec![
                ("model.bin", Step::Downloading),
                ("model.bin", Step::Checking),
                ("libs.zip", Step::Downloading),
                ("libs.zip", Step::Checking),
                ("libs.zip", Step::Unpacking),
            ]
        );

        assert_eq!(fs::read(root.join("models/test/model.bin")).unwrap(), model);
        let mut names: Vec<String> = fs::read_dir(root.join("runtime"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, vec![one.to_owned(), two.to_owned()], "only the libraries, all in the one folder");
        assert_eq!(fs::read(root.join("runtime").join(one)).unwrap(), b"first library");
        assert!(!root.join("downloads").exists(), "no download is left behind");

        // The broken-off download was continued, not started over.
        let model_starts = server.starts("model.bin");
        assert_continued(&model_starts);
        // From where the first answer broke off (or a little before, when
        // the end of it was lost with the connection).
        assert!(matches!(model_starts.get(1), Some(Some(from)) if (1..=150_000).contains(from)), "{model_starts:?}");
        assert_continued(&server.starts("libs.zip"));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_stopped_download_continues_next_time() {
        let model = noise(2_000_000, 2);
        let small = noise(1_000, 4);
        let server = serve(vec![("small.bin", small.clone()), ("big.bin", model.clone())], &[]);
        let items = [
            item(&server, "small.bin", &small, "models/test", Unpack::Keep),
            item(&server, "big.bin", &model, "models/test", Unpack::Keep),
        ];
        let list = [Component { id: "t", title: "test", items: Box::leak(Box::new(items)) }];
        let root = scratch("download-stop");
        assert!(!is_unfinished(&list[0], &root));
        assert_eq!(missing_size(&list, &root), (small.len() + model.len()) as u64);

        // Stop once the small file is in and some of the big one has arrived.
        let big_reports = AtomicUsize::new(0);
        let stopped = std::cell::Cell::new(false);
        let mut progress = |p: Progress| {
            if p.name == "big.bin" && big_reports.fetch_add(1, Ordering::SeqCst) >= 2 {
                stopped.set(true);
            }
        };
        let outcome = install_with(&list, &root, &test_net(), &mut progress, &|| stopped.get()).unwrap();
        assert_eq!(outcome, Outcome::Cancelled);
        let part = root.join("downloads/big.bin.part");
        let kept = file_len(&part);
        assert!(kept > 0 && kept < model.len() as u64, "{kept}");
        assert!(root.join("models/test/small.bin").is_file());
        assert!(!root.join("models/test/big.bin").exists());
        // One file looks installed, yet the component is not usable.
        assert!(is_unfinished(&list[0], &root));
        assert_eq!(missing_size(&list, &root), model.len() as u64 - kept, "what arrived does not count again");

        let outcome = install_with(&list, &root, &test_net(), &mut |_| {}, &|| false).unwrap();
        assert_eq!(outcome, Outcome::Done);
        assert_eq!(fs::read(root.join("models/test/big.bin")).unwrap(), model);
        assert_continued(&server.starts("small.bin"));
        let big_starts = server.starts("big.bin");
        assert_continued(&big_starts);
        assert_eq!(big_starts.get(1), Some(&Some(kept)), "continued from what was kept");
        assert!(!is_unfinished(&list[0], &root));
        assert!(!root.join("downloads").exists(), "no download or marker is left behind");

        // What is installed is not fetched again.
        assert!(missing(&list, &root).is_empty());
        assert_eq!(missing_size(&list, &root), 0);
        let requests = server.requests.lock().unwrap().len();
        assert_eq!(install_with(&list, &root, &test_net(), &mut |_| {}, &|| false).unwrap(), Outcome::Done);
        assert_eq!(server.requests.lock().unwrap().len(), requests);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_wrong_file_is_never_installed() {
        let model = noise(50_000, 3);
        let server = serve(vec![("model.bin", model.clone())], &[]);
        let root = scratch("download-bad");

        let mut wrong = item(&server, "model.bin", &model, "models/test", Unpack::Keep);
        wrong.sha256 = sha256_of(b"something else");
        let error = install_items(&[wrong], &root, &test_net(), &mut |_| {}, &|| false).unwrap_err().to_string();
        assert!(error.contains("checksum"), "{error}");
        assert!(!root.join("models/test/model.bin").exists());
        assert!(!root.join("downloads/model.bin.part").exists(), "the damaged download is thrown away");
        let whole_file_requests = server.starts("model.bin").iter().filter(|start| start.is_none()).count();
        assert_eq!(whole_file_requests, DAMAGED_LIMIT as usize);

        // A file the server does not have: given up after a few attempts.
        let mut absent = item(&server, "absent.bin", &model, "models/test", Unpack::Keep);
        absent.probe = "absent.bin";
        let error = install_items(&[absent], &root, &test_net(), &mut |_| {}, &|| false).unwrap_err().to_string();
        assert!(error.contains("absent.bin") && error.contains("404"), "{error}");

        // An archive without the library it is downloaded for.
        let archive = zip_of(&[("pkg/readme.txt", b"no libraries here")]);
        let server = serve(vec![("empty.zip", archive.clone())], &[]);
        let empty = item(&server, "empty.zip", &archive, "runtime", Unpack::Libraries);
        let error = install_items(&[empty], &root, &test_net(), &mut |_| {}, &|| false).unwrap_err().to_string();
        assert!(error.contains("could not be unpacked"), "{error}");
        fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(not(windows))]
    #[test]
    fn tar_archives_give_up_their_libraries_and_links() {
        let root = scratch("untar");
        let archive = root.join("a.tgz");
        let gz = flate2::write::GzEncoder::new(File::create(&archive).unwrap(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        let mut add = |path: &str, bytes: &[u8]| {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            tar.append_data(&mut header, path, bytes).unwrap();
        };
        add("pkg/lib/libone.so.1.2", b"the library");
        add("pkg/lib/libother.so", b"another");
        add("pkg/include/one.h", b"a header");
        for (name, target) in [("pkg/lib/libone.so", "libone.so.1"), ("pkg/lib/libone.so.1", "libone.so.1.2")] {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Symlink);
            header.set_size(0);
            tar.append_link(&mut header, name, target).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap();

        let out = root.join("out");
        fs::create_dir_all(&out).unwrap();
        for probe in ["libone.so", "libother.so"] {
            let item =
                Item { name: "a.tgz", url: "", size: 1, sha256: "", folder: "", unpack: Unpack::Libraries, probe };
            assert!(unpack(&item, &archive, &out, &|| false).unwrap());
            let mut names: Vec<String> =
                fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
            names.sort();
            assert_eq!(names, ["libone.so", "libone.so.1", "libone.so.1.2", "libother.so"]);
            for name in ["libone.so", "libone.so.1", "libone.so.1.2"] {
                assert_eq!(fs::read(out.join(name)).unwrap(), b"the library", "{name}");
            }
        }
        fs::remove_dir_all(&root).unwrap();
    }
}
