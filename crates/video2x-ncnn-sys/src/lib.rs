//! Raw bindings to the native `video2x_ncnn` helper library (see `native/shim.cpp`).
//!
//! Images are tightly packed 8-bit BGR: 3 bytes per pixel, row stride `width * 3`.
//! Paths are NUL-terminated UTF-8.

use std::os::raw::{c_char, c_int, c_void};

extern "C" {
    pub fn v2x_gpu_count() -> c_int;
    pub fn v2x_gpu_info(
        gpuid: c_int,
        name: *mut c_char,
        name_len: usize,
        device_type: *mut c_int,
        vendor_id: *mut u32,
        device_id: *mut u32,
        api_version: *mut u32,
        driver_version: *mut u32,
    ) -> c_int;
    pub fn v2x_gpu_heap_budget(gpuid: c_int) -> u32;
    pub fn v2x_destroy_gpu_instance();

    pub fn v2x_realesrgan_new(
        gpuid: c_int,
        tta_mode: c_int,
        param_path: *const c_char,
        bin_path: *const c_char,
        scale: c_int,
        tilesize: c_int,
        prepadding: c_int,
    ) -> *mut c_void;
    pub fn v2x_realesrgan_process(handle: *mut c_void, input: *const u8, w: c_int, h: c_int, output: *mut u8) -> c_int;
    pub fn v2x_realesrgan_free(handle: *mut c_void);

    pub fn v2x_realcugan_new(
        gpuid: c_int,
        tta_mode: c_int,
        num_threads: c_int,
        param_path: *const c_char,
        bin_path: *const c_char,
        scale: c_int,
        noise: c_int,
        tilesize: c_int,
        prepadding: c_int,
        syncgap: c_int,
    ) -> *mut c_void;
    pub fn v2x_realcugan_process(handle: *mut c_void, input: *const u8, w: c_int, h: c_int, output: *mut u8) -> c_int;
    pub fn v2x_realcugan_free(handle: *mut c_void);

    pub fn v2x_rife_new(
        gpuid: c_int,
        tta_mode: c_int,
        tta_temporal_mode: c_int,
        uhd_mode: c_int,
        num_threads: c_int,
        rife_v2: c_int,
        rife_v4: c_int,
        padding: c_int,
        model_dir: *const c_char,
    ) -> *mut c_void;
    pub fn v2x_rife_process(
        handle: *mut c_void,
        in0: *const u8,
        in1: *const u8,
        w: c_int,
        h: c_int,
        timestep: f32,
        output: *mut u8,
    ) -> c_int;
    pub fn v2x_rife_free(handle: *mut c_void);
}
