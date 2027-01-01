//! Real-ESRGAN, Real-CUGAN and RIFE through ncnn + Vulkan.

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use video2x_ncnn_sys as native;

use super::{DeviceInfo, DeviceKind, ImageFilter, Interpolator, ProcessorInstance};
use crate::config::{self, Processor, ProcessorConfig};
use crate::convert::{Depth, Image};
use crate::error::{Error, Result};
use crate::resources::find_resource;

fn vk_version(v: u32) -> (u32, u32, u32) {
    (v >> 22, (v >> 12) & 0x3ff, v & 0xfff)
}

/// Decode a Vulkan `driverVersion`, which NVIDIA and Intel (on Windows) pack
/// differently from the standard layout.
pub(crate) fn driver_version(vendor_id: u32, v: u32) -> (u32, u32, u32) {
    match vendor_id {
        0x10DE => (v >> 22, (v >> 14) & 0xff, (v >> 6) & 0xff),
        0x8086 if cfg!(windows) => (v >> 14, v & 0x3fff, 0),
        _ => vk_version(v),
    }
}

/// Release the Vulkan instance. Call once, after every processor is dropped and
/// before the process exits; leaving it to static destructors can crash in the
/// GPU driver on exit.
pub fn shutdown() {
    // SAFETY: the caller guarantees no ncnn object is alive any more.
    unsafe { native::v2x_destroy_gpu_instance() }
}

pub fn list_devices() -> Vec<DeviceInfo> {
    // SAFETY: the out pointers are valid for the duration of each call.
    unsafe {
        let count = native::v2x_gpu_count().max(0);
        (0..count)
            .filter_map(|i| {
                let mut name = [0 as c_char; 256];
                let (mut kind, mut vendor, mut device, mut api, mut driver) = (0, 0, 0, 0, 0);
                let ret = native::v2x_gpu_info(
                    i,
                    name.as_mut_ptr(),
                    name.len(),
                    &mut kind,
                    &mut vendor,
                    &mut device,
                    &mut api,
                    &mut driver,
                );
                if ret != 0 {
                    return None;
                }
                Some(DeviceInfo {
                    index: i as u32,
                    name: std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
                    kind: match kind {
                        0 => DeviceKind::Discrete,
                        1 => DeviceKind::Integrated,
                        2 => DeviceKind::Virtual,
                        3 => DeviceKind::Cpu,
                        _ => DeviceKind::Unknown,
                    },
                    vendor_id: vendor,
                    device_id: device,
                    api_version: vk_version(api),
                    driver_version: driver_version(vendor, driver),
                })
            })
            .collect()
    }
}

fn check_device(index: u32) -> Result<c_int> {
    // SAFETY: plain query.
    let count = unsafe { native::v2x_gpu_count() }.max(0) as u32;
    if count == 0 {
        return Err(Error::Processor(
            "No Vulkan device found. A GPU (and driver) with Vulkan support is required.".into(),
        ));
    }
    if index >= count {
        return Err(Error::Config(format!(
            "Invalid Vulkan device index {index}; {count} device(s) available (use --list-devices)."
        )));
    }
    Ok(index as c_int)
}

fn heap_budget(gpuid: c_int) -> u32 {
    // SAFETY: gpuid was validated by `check_device`.
    unsafe { native::v2x_gpu_heap_budget(gpuid) }
}

fn locate(rel: &Path, what: &str) -> Result<PathBuf> {
    find_resource(rel).ok_or_else(|| Error::Resource(format!("{what} not found: {}", rel.display())))
}

fn c_path(path: &Path) -> Result<CString> {
    let s =
        path.to_str().ok_or_else(|| Error::Resource(format!("Model path is not valid UTF-8: {}", path.display())))?;
    CString::new(s).map_err(|_| Error::Resource("Model path contains a NUL byte".into()))
}

fn dims(image: &Image) -> Result<(c_int, c_int)> {
    if image.depth() != Depth::Eight {
        return Err(Error::Processor("Internal error: this model only accepts 8-bit images".into()));
    }
    let (w, h) = (image.width(), image.height());
    if w == 0 || h == 0 || w > 32_768 || h > 32_768 {
        return Err(Error::Processor(format!("Unsupported image size {w}x{h}")));
    }
    Ok((w as c_int, h as c_int))
}

pub struct RealEsrgan {
    handle: *mut c_void,
    scale: u32,
}

impl Drop for RealEsrgan {
    fn drop(&mut self) {
        // SAFETY: the handle came from v2x_realesrgan_new and is freed once.
        unsafe { native::v2x_realesrgan_free(self.handle) }
    }
}

impl ImageFilter for RealEsrgan {
    fn push(&mut self, image: Arc<Image>) -> Result<Vec<Image>> {
        let (w, h) = dims(&image)?;
        let mut out = Image::new(image.width() * self.scale, image.height() * self.scale);
        // SAFETY: both buffers hold w*h*3 (input) and (w*scale)*(h*scale)*3 (output) bytes.
        let ret = unsafe { native::v2x_realesrgan_process(self.handle, image.as_ptr(), w, h, out.as_mut_ptr()) };
        if ret != 0 {
            return Err(Error::Processor(format!("Real-ESRGAN processing failed (code {ret})")));
        }
        Ok(vec![out])
    }

    fn scale(&self) -> u32 {
        self.scale
    }
}

pub struct RealCugan {
    handle: *mut c_void,
    scale: u32,
}

impl Drop for RealCugan {
    fn drop(&mut self) {
        // SAFETY: the handle came from v2x_realcugan_new and is freed once.
        unsafe { native::v2x_realcugan_free(self.handle) }
    }
}

impl ImageFilter for RealCugan {
    fn push(&mut self, image: Arc<Image>) -> Result<Vec<Image>> {
        let (w, h) = dims(&image)?;
        let mut out = Image::new(image.width() * self.scale, image.height() * self.scale);
        // SAFETY: both buffers hold w*h*3 (input) and (w*scale)*(h*scale)*3 (output) bytes.
        let ret = unsafe { native::v2x_realcugan_process(self.handle, image.as_ptr(), w, h, out.as_mut_ptr()) };
        if ret != 0 {
            return Err(Error::Processor(format!("Real-CUGAN processing failed (code {ret})")));
        }
        Ok(vec![out])
    }

    fn scale(&self) -> u32 {
        self.scale
    }
}

pub struct Rife {
    handle: *mut c_void,
}

impl Drop for Rife {
    fn drop(&mut self) {
        // SAFETY: the handle came from v2x_rife_new and is freed once.
        unsafe { native::v2x_rife_free(self.handle) }
    }
}

impl Interpolator for Rife {
    fn interpolate(&mut self, prev: &Image, next: &Image, timestep: f32) -> Result<Image> {
        if prev.width() != next.width() || prev.height() != next.height() {
            return Err(Error::Processor("Cannot interpolate between frames of different sizes".into()));
        }
        let (w, h) = dims(next)?;
        let mut out = Image::new(next.width(), next.height());
        // SAFETY: all three buffers hold w*h*3 bytes.
        let ret = unsafe {
            native::v2x_rife_process(self.handle, prev.as_ptr(), next.as_ptr(), w, h, timestep, out.as_mut_ptr())
        };
        if ret != 0 {
            return Err(Error::Processor(format!("RIFE processing failed (code {ret})")));
        }
        Ok(out)
    }
}

pub fn create(cfg: &ProcessorConfig) -> Result<ProcessorInstance> {
    let gpuid = check_device(cfg.device_index)?;
    let tta = |b: bool| c_int::from(b);
    match &cfg.processor {
        Processor::RealEsrgan { model, scale, noise_level, tta: tta_mode } => {
            let (param_rel, bin_rel) = config::realesrgan_model_files(model, *scale, *noise_level);
            let param = locate(&param_rel, "Real-ESRGAN model param file")?;
            let bin = locate(&bin_rel, "Real-ESRGAN model bin file")?;
            let tile = cfg.tile_size.unwrap_or_else(|| config::realesrgan_tile_size(heap_budget(gpuid)));
            log::debug!("Real-ESRGAN tile size: {tile}");
            // SAFETY: the path strings are NUL-terminated and outlive the call.
            let handle = unsafe {
                native::v2x_realesrgan_new(
                    gpuid,
                    tta(*tta_mode),
                    c_path(&param)?.as_ptr(),
                    c_path(&bin)?.as_ptr(),
                    *scale as c_int,
                    tile as c_int,
                    10,
                )
            };
            if handle.is_null() {
                return Err(Error::Processor("Failed to load the Real-ESRGAN model".into()));
            }
            Ok(ProcessorInstance::Filter(Box::new(RealEsrgan { handle, scale: *scale })))
        }
        Processor::RealCugan { model, scale, noise_level, threads, syncgap, tta: tta_mode } => {
            let (param_rel, bin_rel) = config::realcugan_model_files(model, *scale, *noise_level);
            let param = locate(&param_rel, "Real-CUGAN model param file")?;
            let bin = locate(&bin_rel, "Real-CUGAN model bin file")?;
            let tile = cfg.tile_size.unwrap_or_else(|| config::realcugan_tile_size(*scale, heap_budget(gpuid)));
            // The "nose" models have no squeeze-and-excitation blocks to synchronize.
            let syncgap = if model.contains("models-nose") { 0 } else { *syncgap };
            log::debug!("Real-CUGAN tile size: {tile}, sync gap mode: {syncgap}");
            // SAFETY: the path strings are NUL-terminated and outlive the call.
            let handle = unsafe {
                native::v2x_realcugan_new(
                    gpuid,
                    tta(*tta_mode),
                    *threads as c_int,
                    c_path(&param)?.as_ptr(),
                    c_path(&bin)?.as_ptr(),
                    *scale as c_int,
                    *noise_level,
                    tile as c_int,
                    config::realcugan_prepadding(*scale) as c_int,
                    syncgap as c_int,
                )
            };
            if handle.is_null() {
                return Err(Error::Processor("Failed to load the Real-CUGAN model".into()));
            }
            Ok(ProcessorInstance::Filter(Box::new(RealCugan { handle, scale: *scale })))
        }
        Processor::Rife { model, uhd, tta: tta_mode, tta_temporal, threads, .. } => {
            let params = config::rife_model_params(model)?;
            let dir = locate(&Path::new("models").join("rife").join(model), "RIFE model directory")?;
            // SAFETY: the path string is NUL-terminated and outlives the call.
            let handle = unsafe {
                native::v2x_rife_new(
                    gpuid,
                    tta(*tta_mode),
                    tta(*tta_temporal),
                    tta(*uhd),
                    *threads as c_int,
                    tta(params.v2),
                    tta(params.v4),
                    params.padding as c_int,
                    c_path(&dir)?.as_ptr(),
                )
            };
            if handle.is_null() {
                return Err(Error::Processor("Failed to load the RIFE model".into()));
            }
            Ok(ProcessorInstance::Interpolator(Box::new(Rife { handle })))
        }
        other => Err(Error::Config(format!("Internal error: {} is not an ncnn processor", other.name()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_versions() {
        // NVIDIA 621.47: 10 | 8 | 8 | 6 bits.
        let nvidia = (621 << 22) | (47 << 14);
        assert_eq!(driver_version(0x10DE, nvidia), (621, 47, 0));
        // Standard layout (AMD, Mesa): 10 | 10 | 12 bits.
        let amd = (2 << 22) | (1 << 12) | 353;
        assert_eq!(driver_version(0x1002, amd), (2, 1, 353));
        assert_eq!(vk_version((1 << 22) | (4 << 12) | 357), (1, 4, 357));
    }
}
