//! GLSL shader processing (Anime4K and custom shaders) through FFmpeg's
//! `libplacebo` filter.

use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

use crate::decoder::StreamInfo;
use crate::error::{Error, Result};
use crate::ff::{self, sys, Frame, Rational};
use crate::resources::find_resource;

const AV_OPT_SEARCH_CHILDREN: c_int = 1;

pub struct LibplaceboFilter {
    graph: *mut sys::AVFilterGraph,
    src: *mut sys::AVFilterContext,
    sink: *mut sys::AVFilterContext,
    flushed: bool,
}

/// Resolve a shader name (built-in) or path to a file on disk.
pub fn resolve_shader(shader: &str) -> Result<PathBuf> {
    let direct = Path::new(shader);
    if direct.is_file() {
        return Ok(direct.to_path_buf());
    }
    let rel = Path::new("models").join("libplacebo").join(format!("{shader}.glsl"));
    find_resource(&rel).ok_or_else(|| Error::Resource(format!("libplacebo shader file not found: '{shader}'")))
}

unsafe fn set_opt(ctx: *mut sys::AVFilterContext, key: &str, value: &str) -> Result<()> {
    let k = CString::new(key).unwrap();
    let v = CString::new(value).map_err(|_| Error::Config(format!("Filter option '{key}' contains a NUL byte")))?;
    ff::check(
        sys::av_opt_set(ctx as *mut c_void, k.as_ptr(), v.as_ptr(), AV_OPT_SEARCH_CHILDREN),
        &format!("Cannot set libplacebo option '{key}'"),
    )?;
    Ok(())
}

impl LibplaceboFilter {
    pub fn new(info: &StreamInfo, out_width: i32, out_height: i32, vk_device_index: u32, shader: &str) -> Result<Self> {
        let shader_path = resolve_shader(shader)?;
        // libplacebo does not accept the Windows '\' path separator.
        let shader_str = shader_path
            .to_str()
            .ok_or_else(|| Error::Resource(format!("Shader path is not valid UTF-8: {}", shader_path.display())))?
            .replace('\\', "/");

        // SAFETY: every pointer below is created by the FFmpeg calls in this
        // block and owned by the filter graph, which `filter` owns.
        unsafe {
            let graph = sys::avfilter_graph_alloc();
            if graph.is_null() {
                return Err(Error::Processor("Unable to create the filter graph".into()));
            }
            let mut filter = LibplaceboFilter { graph, src: ptr::null_mut(), sink: ptr::null_mut(), flushed: false };

            let find = |name: &str| -> Result<*const sys::AVFilter> {
                let c = CString::new(name).unwrap();
                let f = sys::avfilter_get_by_name(c.as_ptr());
                if f.is_null() {
                    Err(Error::Config(format!(
                        "FFmpeg filter '{name}' not found; this FFmpeg build lacks {name} support."
                    )))
                } else {
                    Ok(f)
                }
            };

            // Source.
            let in_name = CString::new("in").unwrap();
            filter.src = sys::avfilter_graph_alloc_filter(graph, find("buffer")?, in_name.as_ptr());
            if filter.src.is_null() {
                return Err(Error::Processor("Cannot create the buffer source".into()));
            }
            let par = sys::av_buffersrc_parameters_alloc();
            if par.is_null() {
                return Err(Error::Processor("Cannot allocate buffer source parameters".into()));
            }
            (*par).format = info.pix_fmt as c_int;
            (*par).width = info.width;
            (*par).height = info.height;
            (*par).time_base = info.time_base;
            (*par).sample_aspect_ratio =
                if ff::q_valid(info.sample_aspect_ratio) { info.sample_aspect_ratio } else { ff::q(1, 1) };
            if ff::q_valid(info.frame_rate) {
                (*par).frame_rate = info.frame_rate;
            }
            (*par).color_space = std::mem::transmute::<c_int, sys::AVColorSpace>(info.color.colorspace);
            (*par).color_range = if info.color.full_range {
                sys::AVColorRange::AVCOL_RANGE_JPEG
            } else {
                sys::AVColorRange::AVCOL_RANGE_MPEG
            };
            let ret = sys::av_buffersrc_parameters_set(filter.src, par);
            sys::av_free(par as *mut c_void);
            ff::check(ret, "Cannot configure the buffer source")?;
            ff::check(sys::avfilter_init_dict(filter.src, ptr::null_mut()), "Cannot initialize the buffer source")?;

            // libplacebo.
            let lp_name = CString::new("libplacebo").unwrap();
            let lp = sys::avfilter_graph_alloc_filter(graph, find("libplacebo")?, lp_name.as_ptr());
            if lp.is_null() {
                return Err(Error::Processor("Cannot create the libplacebo filter".into()));
            }
            set_opt(lp, "w", &out_width.to_string())?;
            set_opt(lp, "h", &out_height.to_string())?;
            set_opt(lp, "custom_shader_path", &shader_str)?;

            let device = CString::new(vk_device_index.to_string()).unwrap();
            match ff::create_hw_device(sys::AVHWDeviceType::AV_HWDEVICE_TYPE_VULKAN, Some(&device)) {
                Ok(dev) => (*lp).hw_device_ctx = dev.new_ref(),
                Err(e) => log::error!("Failed to create the Vulkan device for libplacebo: {e}"),
            }
            ff::check(sys::avfilter_init_dict(lp, ptr::null_mut()), "Cannot initialize the libplacebo filter")?;

            // Sink.
            let out_name = CString::new("out").unwrap();
            filter.sink = sys::avfilter_graph_alloc_filter(graph, find("buffersink")?, out_name.as_ptr());
            if filter.sink.is_null() {
                return Err(Error::Processor("Cannot create the buffer sink".into()));
            }
            ff::check(sys::avfilter_init_dict(filter.sink, ptr::null_mut()), "Cannot initialize the buffer sink")?;

            ff::check(sys::avfilter_link(filter.src, 0, lp, 0), "Error connecting the buffer source to libplacebo")?;
            ff::check(sys::avfilter_link(lp, 0, filter.sink, 0), "Error connecting libplacebo to the buffer sink")?;
            ff::check(sys::avfilter_graph_config(graph, ptr::null_mut()), "Error configuring the filter graph")?;
            Ok(filter)
        }
    }

    /// Time base of the frames returned by `push` / `flush`.
    pub fn time_base(&self) -> Rational {
        // SAFETY: the sink is valid once the graph is configured.
        unsafe { sys::av_buffersink_get_time_base(self.sink) }
    }

    fn drain(&mut self, out: &mut Vec<Frame>) -> Result<()> {
        loop {
            let mut frame = Frame::new()?;
            // SAFETY: the sink is valid and the frame is empty and exclusively owned.
            let ret = unsafe { sys::av_buffersink_get_frame(self.sink, frame.as_mut_ptr()) };
            if ret == ff::AVERROR_EAGAIN || ret == ff::AVERROR_EOF {
                return Ok(());
            }
            ff::check(ret, "Error getting a frame from the filter graph")?;
            out.push(frame);
        }
    }

    /// Feed one frame (its `pts` in the input stream time base); returns the
    /// frames that are ready.
    pub fn push(&mut self, mut frame: Frame) -> Result<Vec<Frame>> {
        // SAFETY: the source is valid; the call takes over the frame's buffers.
        unsafe {
            ff::check(
                sys::av_buffersrc_add_frame(self.src, frame.as_mut_ptr()),
                "Error while feeding the filter graph",
            )?;
        }
        let mut out = Vec::new();
        self.drain(&mut out)?;
        Ok(out)
    }

    pub fn flush(&mut self) -> Result<Vec<Frame>> {
        let mut out = Vec::new();
        if self.flushed {
            return Ok(out);
        }
        self.flushed = true;
        // SAFETY: a NULL frame signals end of stream.
        unsafe {
            ff::check(sys::av_buffersrc_add_frame(self.src, ptr::null_mut()), "Error while flushing the filter graph")?;
        }
        self.drain(&mut out)?;
        Ok(out)
    }
}

impl Drop for LibplaceboFilter {
    fn drop(&mut self) {
        // SAFETY: the graph owns all its filter contexts and is freed once.
        unsafe { sys::avfilter_graph_free(&mut self.graph) }
    }
}
