// C API over ncnn and the Real-ESRGAN / Real-CUGAN / RIFE wrappers.
//
// Images cross this boundary as tightly packed 8-bit BGR (3 bytes per pixel,
// row stride = width * 3). Paths are UTF-8. No C++ exception leaves this file.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>

#include "gpu.h"
#include "mat.h"

#include "realcugan.h"
#include "realesrgan.h"
#include "rife.h"

#if defined(_WIN32)
#define V2X_API extern "C" __declspec(dllexport)
#else
#define V2X_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

std::filesystem::path path_from_utf8(const char* s) {
    return std::filesystem::u8path(s);
}

ncnn::Mat wrap_bgr(const uint8_t* data, int w, int h) {
    return ncnn::Mat(w, h, const_cast<void*>(static_cast<const void*>(data)), static_cast<size_t>(3), 3);
}

bool valid_gpu(int gpuid) {
    return gpuid >= 0 && gpuid < ncnn::get_gpu_count();
}

}  // namespace

// --- devices ----------------------------------------------------------------

V2X_API int v2x_gpu_count(void) {
    return ncnn::get_gpu_count();
}

// type: 0 = discrete, 1 = integrated, 2 = virtual, 3 = CPU
V2X_API int v2x_gpu_info(
    int gpuid,
    char* name,
    size_t name_len,
    int* type,
    uint32_t* vendor_id,
    uint32_t* device_id,
    uint32_t* api_version,
    uint32_t* driver_version
) {
    if (!valid_gpu(gpuid)) {
        return -1;
    }
    const ncnn::GpuInfo& info = ncnn::get_gpu_info(gpuid);
    if (name != nullptr && name_len > 0) {
        std::strncpy(name, info.device_name(), name_len - 1);
        name[name_len - 1] = '\0';
    }
    if (type) *type = info.type();
    if (vendor_id) *vendor_id = info.vendor_id();
    if (device_id) *device_id = info.device_id();
    if (api_version) *api_version = info.api_version();
    if (driver_version) *driver_version = info.driver_version();
    return 0;
}

// Available device memory in MiB, or 0 when the device is not usable.
V2X_API uint32_t v2x_gpu_heap_budget(int gpuid) {
    if (!valid_gpu(gpuid)) {
        return 0;
    }
    ncnn::VulkanDevice* dev = ncnn::get_gpu_device(gpuid);
    return dev != nullptr ? dev->get_heap_budget() : 0;
}

V2X_API void v2x_destroy_gpu_instance(void) {
    ncnn::destroy_gpu_instance();
}

// --- Real-ESRGAN ------------------------------------------------------------

V2X_API void* v2x_realesrgan_new(
    int gpuid,
    int tta_mode,
    const char* param_path,
    const char* bin_path,
    int scale,
    int tilesize,
    int prepadding
) {
    if (!valid_gpu(gpuid)) {
        return nullptr;
    }
    RealESRGAN* r = nullptr;
    try {
        r = new RealESRGAN(gpuid, tta_mode != 0);
        if (r->load(path_from_utf8(param_path), path_from_utf8(bin_path)) != 0) {
            delete r;
            return nullptr;
        }
        r->scale = scale;
        r->tilesize = tilesize;
        r->prepadding = prepadding;
        return r;
    } catch (...) {
        delete r;
        return nullptr;
    }
}

V2X_API int v2x_realesrgan_process(void* handle, const uint8_t* in, int w, int h, uint8_t* out) {
    if (handle == nullptr || in == nullptr || out == nullptr || w <= 0 || h <= 0) {
        return -1;
    }
    try {
        RealESRGAN* r = static_cast<RealESRGAN*>(handle);
        ncnn::Mat in_mat = wrap_bgr(in, w, h);
        ncnn::Mat out_mat = wrap_bgr(out, w * r->scale, h * r->scale);
        return r->process(in_mat, out_mat);
    } catch (...) {
        return -1;
    }
}

V2X_API void v2x_realesrgan_free(void* handle) {
    delete static_cast<RealESRGAN*>(handle);
}

// --- Real-CUGAN -------------------------------------------------------------

V2X_API void* v2x_realcugan_new(
    int gpuid,
    int tta_mode,
    int num_threads,
    const char* param_path,
    const char* bin_path,
    int scale,
    int noise,
    int tilesize,
    int prepadding,
    int syncgap
) {
    if (!valid_gpu(gpuid)) {
        return nullptr;
    }
    RealCUGAN* r = nullptr;
    try {
        r = new RealCUGAN(gpuid, tta_mode != 0, num_threads);
#if _WIN32
        int ret = r->load(path_from_utf8(param_path).wstring(), path_from_utf8(bin_path).wstring());
#else
        int ret = r->load(path_from_utf8(param_path).string(), path_from_utf8(bin_path).string());
#endif
        if (ret != 0) {
            delete r;
            return nullptr;
        }
        r->scale = scale;
        r->noise = noise;
        r->tilesize = tilesize;
        r->prepadding = prepadding;
        r->syncgap = syncgap;
        return r;
    } catch (...) {
        delete r;
        return nullptr;
    }
}

V2X_API int v2x_realcugan_process(void* handle, const uint8_t* in, int w, int h, uint8_t* out) {
    if (handle == nullptr || in == nullptr || out == nullptr || w <= 0 || h <= 0) {
        return -1;
    }
    try {
        RealCUGAN* r = static_cast<RealCUGAN*>(handle);
        ncnn::Mat in_mat = wrap_bgr(in, w, h);
        ncnn::Mat out_mat = wrap_bgr(out, w * r->scale, h * r->scale);
        return r->process(in_mat, out_mat);
    } catch (...) {
        return -1;
    }
}

V2X_API void v2x_realcugan_free(void* handle) {
    delete static_cast<RealCUGAN*>(handle);
}

// --- RIFE -------------------------------------------------------------------

V2X_API void* v2x_rife_new(
    int gpuid,
    int tta_mode,
    int tta_temporal_mode,
    int uhd_mode,
    int num_threads,
    int rife_v2,
    int rife_v4,
    int padding,
    const char* model_dir
) {
    if (!valid_gpu(gpuid)) {
        return nullptr;
    }
    RIFE* r = nullptr;
    try {
        r = new RIFE(
            gpuid,
            tta_mode != 0,
            tta_temporal_mode != 0,
            uhd_mode != 0,
            num_threads,
            rife_v2 != 0,
            rife_v4 != 0,
            padding
        );
        if (r->load(path_from_utf8(model_dir)) != 0) {
            delete r;
            return nullptr;
        }
        return r;
    } catch (...) {
        delete r;
        return nullptr;
    }
}

V2X_API int v2x_rife_process(
    void* handle,
    const uint8_t* in0,
    const uint8_t* in1,
    int w,
    int h,
    float timestep,
    uint8_t* out
) {
    if (handle == nullptr || in0 == nullptr || in1 == nullptr || out == nullptr || w <= 0 || h <= 0) {
        return -1;
    }
    try {
        RIFE* r = static_cast<RIFE*>(handle);
        ncnn::Mat in0_mat = wrap_bgr(in0, w, h);
        ncnn::Mat in1_mat = wrap_bgr(in1, w, h);
        ncnn::Mat out_mat = wrap_bgr(out, w, h);
        return r->process(in0_mat, in1_mat, timestep, out_mat);
    } catch (...) {
        return -1;
    }
}

V2X_API void v2x_rife_free(void* handle) {
    delete static_cast<RIFE*>(handle);
}
