//! Free and total memory of an NVIDIA GPU, asked from the driver's management
//! library (NVML). It ships with the driver, so nothing is linked at build
//! time and a machine without it simply gets no answer.

use std::ffi::c_void;

#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

/// Memory of one GPU in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemory {
    pub free: u64,
    pub total: u64,
}

impl GpuMemory {
    pub fn free_gib(&self) -> f64 {
        self.free as f64 / (1u64 << 30) as f64
    }
}

fn library_path() -> std::path::PathBuf {
    if cfg!(windows) {
        // The driver installs it in System32; a full path keeps a stray copy
        // elsewhere on the search path from being picked up.
        match std::env::var_os("SystemRoot") {
            Some(root) => std::path::Path::new(&root).join("System32").join("nvml.dll"),
            None => "nvml.dll".into(),
        }
    } else {
        "libnvidia-ml.so.1".into()
    }
}

/// Memory of the NVIDIA GPU with this index, or `None` when the driver's
/// library is missing or does not know the device.
pub fn nvidia_memory(index: u32) -> Option<GpuMemory> {
    type Init = unsafe extern "C" fn() -> i32;
    type HandleByIndex = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
    type MemoryInfo = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32;

    // SAFETY: the symbols are looked up by their documented names and called
    // with the signatures NVML documents; the handle and the struct outlive
    // the calls, and the library is shut down before it is unloaded.
    unsafe {
        let library = libloading::Library::new(library_path()).ok()?;
        let init: libloading::Symbol<Init> = library.get(b"nvmlInit_v2\0").ok()?;
        let shutdown: libloading::Symbol<Init> = library.get(b"nvmlShutdown\0").ok()?;
        let handle_by_index: libloading::Symbol<HandleByIndex> =
            library.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
        let memory_info: libloading::Symbol<MemoryInfo> = library.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
        if init() != 0 {
            return None;
        }
        let mut handle = std::ptr::null_mut();
        let mut memory = NvmlMemory { total: 0, free: 0, used: 0 };
        let found = handle_by_index(index, &mut handle) == 0 && memory_info(handle, &mut memory) == 0;
        shutdown();
        found.then_some(GpuMemory { free: memory.free, total: memory.total })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_device_gives_no_answer() {
        // Index 4096 does not exist anywhere; with or without an NVIDIA
        // driver the answer is `None`, never a crash.
        assert_eq!(nvidia_memory(4096), None);
        if let Some(memory) = nvidia_memory(0) {
            assert!(memory.free <= memory.total && memory.total > 0);
        }
    }
}
