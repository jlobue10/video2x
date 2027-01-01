//! Thin RAII wrappers over the FFmpeg C API. All raw FFmpeg ownership lives here
//! and in the decoder / encoder / filter modules.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::ptr;

pub use ffmpeg_sys_next as sys;

use crate::error::{Error, Result};

pub type Rational = sys::AVRational;

/// `AVERROR(EAGAIN)`.
pub const AVERROR_EAGAIN: c_int = -libc::EAGAIN;
pub const AVERROR_EOF: c_int = sys::AVERROR_EOF;
pub const NOPTS: i64 = sys::AV_NOPTS_VALUE;

pub fn err_string(code: c_int) -> String {
    let mut buf = [0 as c_char; 256];
    // SAFETY: the buffer is valid for its whole length and av_strerror NUL-terminates it.
    unsafe {
        sys::av_strerror(code, buf.as_mut_ptr(), buf.len());
        CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
    }
}

/// Turn a negative FFmpeg return code into an error.
pub fn check(ret: c_int, context: &str) -> Result<c_int> {
    if ret < 0 {
        Err(Error::ffmpeg(context, ret))
    } else {
        Ok(ret)
    }
}

pub const fn q(num: c_int, den: c_int) -> Rational {
    Rational { num, den }
}

pub fn q_valid(r: Rational) -> bool {
    r.num > 0 && r.den > 0
}

pub fn q2d(r: Rational) -> f64 {
    if r.den == 0 {
        0.0
    } else {
        f64::from(r.num) / f64::from(r.den)
    }
}

pub fn inv_q(r: Rational) -> Rational {
    q(r.den, r.num)
}

pub fn rescale_q(value: i64, from: Rational, to: Rational) -> i64 {
    // SAFETY: pure arithmetic helper.
    unsafe { sys::av_rescale_q(value, from, to) }
}

/// Convert the integer pixel format stored in frames / codec parameters.
pub fn pix_fmt_from_int(v: c_int) -> sys::AVPixelFormat {
    // SAFETY: the value comes from the FFmpeg libraries these bindings were
    // generated for, so it is a valid `AVPixelFormat` discriminant.
    unsafe { std::mem::transmute::<c_int, sys::AVPixelFormat>(v) }
}

pub fn pix_fmt_name(fmt: sys::AVPixelFormat) -> String {
    // SAFETY: av_get_pix_fmt_name returns a static string or NULL.
    unsafe {
        let p = sys::av_get_pix_fmt_name(fmt);
        if p.is_null() {
            "unknown".to_owned()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// Bits per sample of a pixel format's first component (8 when unknown).
pub fn pix_fmt_depth(fmt: sys::AVPixelFormat) -> i32 {
    // SAFETY: the descriptor is a static table entry or NULL.
    unsafe {
        let desc = sys::av_pix_fmt_desc_get(fmt);
        if desc.is_null() {
            8
        } else {
            (*desc).comp[0].depth
        }
    }
}

/// An owned `AVFrame`.
pub struct Frame {
    ptr: *mut sys::AVFrame,
}

// SAFETY: an AVFrame and its reference-counted buffers can be moved between threads.
unsafe impl Send for Frame {}

impl Frame {
    pub fn new() -> Result<Self> {
        // SAFETY: plain allocation; NULL is handled.
        let ptr = unsafe { sys::av_frame_alloc() };
        if ptr.is_null() {
            return Err(Error::Processor("out of memory allocating a frame".into()));
        }
        Ok(Frame { ptr })
    }

    /// Allocate a writable video frame with its buffers.
    pub fn alloc_video(fmt: sys::AVPixelFormat, width: i32, height: i32) -> Result<Self> {
        let frame = Frame::new()?;
        // SAFETY: the frame was just allocated and is exclusively owned.
        unsafe {
            (*frame.ptr).format = fmt as c_int;
            (*frame.ptr).width = width;
            (*frame.ptr).height = height;
            check(sys::av_frame_get_buffer(frame.ptr, 0), "Failed to allocate frame buffers")?;
        }
        Ok(frame)
    }

    pub fn as_ptr(&self) -> *const sys::AVFrame {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut sys::AVFrame {
        self.ptr
    }

    pub fn width(&self) -> i32 {
        // SAFETY: ptr is valid for the lifetime of self.
        unsafe { (*self.ptr).width }
    }

    pub fn height(&self) -> i32 {
        // SAFETY: as above.
        unsafe { (*self.ptr).height }
    }

    pub fn format(&self) -> c_int {
        // SAFETY: as above.
        unsafe { (*self.ptr).format }
    }

    pub fn pts(&self) -> i64 {
        // SAFETY: as above.
        unsafe { (*self.ptr).pts }
    }

    pub fn set_pts(&mut self, pts: i64) {
        // SAFETY: as above.
        unsafe { (*self.ptr).pts = pts }
    }

    pub fn unref(&mut self) {
        // SAFETY: as above.
        unsafe { sys::av_frame_unref(self.ptr) }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        // SAFETY: ptr came from av_frame_alloc and is freed exactly once.
        unsafe { sys::av_frame_free(&mut self.ptr) }
    }
}

/// An owned `AVPacket`.
pub struct Packet {
    ptr: *mut sys::AVPacket,
}

// SAFETY: an AVPacket and its reference-counted buffer can be moved between threads.
unsafe impl Send for Packet {}

impl Packet {
    pub fn new() -> Result<Self> {
        // SAFETY: plain allocation; NULL is handled.
        let ptr = unsafe { sys::av_packet_alloc() };
        if ptr.is_null() {
            return Err(Error::Processor("out of memory allocating a packet".into()));
        }
        Ok(Packet { ptr })
    }

    pub fn as_ptr(&self) -> *const sys::AVPacket {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut sys::AVPacket {
        self.ptr
    }

    pub fn stream_index(&self) -> usize {
        // SAFETY: ptr is valid for the lifetime of self.
        unsafe { (*self.ptr).stream_index.max(0) as usize }
    }

    pub fn unref(&mut self) {
        // SAFETY: as above.
        unsafe { sys::av_packet_unref(self.ptr) }
    }
}

impl Drop for Packet {
    fn drop(&mut self) {
        // SAFETY: ptr came from av_packet_alloc and is freed exactly once.
        unsafe { sys::av_packet_free(&mut self.ptr) }
    }
}

/// An owned reference to an `AVBufferRef` (used for hardware device contexts).
pub struct BufferRef {
    ptr: *mut sys::AVBufferRef,
}

// SAFETY: AVBufferRef reference counting is thread-safe.
unsafe impl Send for BufferRef {}

impl BufferRef {
    /// Take ownership of a reference. Returns `None` for NULL.
    ///
    /// # Safety
    /// `ptr` must be NULL or a reference the caller owns.
    pub unsafe fn from_raw(ptr: *mut sys::AVBufferRef) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(BufferRef { ptr })
        }
    }

    pub fn as_ptr(&self) -> *mut sys::AVBufferRef {
        self.ptr
    }

    /// Create a new reference for handing to an FFmpeg structure that will own it.
    pub fn new_ref(&self) -> *mut sys::AVBufferRef {
        // SAFETY: ptr is a valid reference.
        unsafe { sys::av_buffer_ref(self.ptr) }
    }
}

impl Drop for BufferRef {
    fn drop(&mut self) {
        // SAFETY: we own exactly one reference.
        unsafe { sys::av_buffer_unref(&mut self.ptr) }
    }
}

/// Create a hardware device context of the given type.
pub fn create_hw_device(kind: sys::AVHWDeviceType, device: Option<&CStr>) -> Result<BufferRef> {
    let mut raw: *mut sys::AVBufferRef = ptr::null_mut();
    let dev = device.map_or(ptr::null(), CStr::as_ptr);
    // SAFETY: out pointer is valid; the device string is NULL or NUL-terminated.
    let ret = unsafe { sys::av_hwdevice_ctx_create(&mut raw, kind, dev, ptr::null_mut(), 0) };
    check(ret, "Error initializing hardware device context")?;
    // SAFETY: on success FFmpeg hands us one owned reference.
    unsafe { BufferRef::from_raw(raw) }.ok_or_else(|| Error::Processor("hardware device context is NULL".into()))
}

/// Look up a hardware device type by its FFmpeg name (`cuda`, `vaapi`, `d3d11va`, ...).
pub fn hw_device_type_by_name(name: &str) -> Option<sys::AVHWDeviceType> {
    let c = std::ffi::CString::new(name).ok()?;
    // SAFETY: the string is NUL-terminated.
    let t = unsafe { sys::av_hwdevice_find_type_by_name(c.as_ptr()) };
    if t == sys::AVHWDeviceType::AV_HWDEVICE_TYPE_NONE {
        None
    } else {
        Some(t)
    }
}

/// True if an encoder with this name is available in the linked FFmpeg.
pub fn encoder_exists(name: &str) -> bool {
    match std::ffi::CString::new(name) {
        // SAFETY: the string is NUL-terminated.
        Ok(c) => !unsafe { sys::avcodec_find_encoder_by_name(c.as_ptr()) }.is_null(),
        Err(_) => false,
    }
}

/// Parse a pixel format name (`yuv420p`, `yuv420p10le`, ...).
pub fn pix_fmt_by_name(name: &str) -> Option<sys::AVPixelFormat> {
    let c = std::ffi::CString::new(name).ok()?;
    // SAFETY: the string is NUL-terminated.
    let f = unsafe { sys::av_get_pix_fmt(c.as_ptr()) };
    if f == sys::AVPixelFormat::AV_PIX_FMT_NONE {
        None
    } else {
        Some(f)
    }
}

/// Set FFmpeg's own log threshold (`AV_LOG_*` numeric level).
pub fn set_ffmpeg_log_level(level: c_int) {
    // SAFETY: simple global setter.
    unsafe { sys::av_log_set_level(level) }
}

impl Packet {
    pub fn pts(&self) -> i64 {
        // SAFETY: ptr is valid for the lifetime of self.
        unsafe { (*self.ptr).pts }
    }

    pub fn dts(&self) -> i64 {
        // SAFETY: as above.
        unsafe { (*self.ptr).dts }
    }

    pub fn is_corrupt(&self) -> bool {
        // SAFETY: as above.
        unsafe { (*self.ptr).flags & sys::AV_PKT_FLAG_CORRUPT != 0 }
    }
}

impl Packet {
    /// Another reference to the same data.
    pub fn try_clone(&self) -> Result<Packet> {
        // SAFETY: ptr is valid; NULL (out of memory) is handled.
        let ptr = unsafe { sys::av_packet_clone(self.ptr) };
        if ptr.is_null() {
            return Err(Error::Processor("out of memory copying a packet".into()));
        }
        Ok(Packet { ptr })
    }

    pub fn size(&self) -> usize {
        // SAFETY: ptr is valid for the lifetime of self.
        unsafe { (*self.ptr).size.max(0) as usize }
    }

    pub fn is_key(&self) -> bool {
        // SAFETY: as above.
        unsafe { (*self.ptr).flags & sys::AV_PKT_FLAG_KEY != 0 }
    }
}

/// `AVBSFContext` from libavcodec's `bsf.h`, which the bindings leave out.
#[repr(C)]
struct AvBsfContext {
    av_class: *const std::os::raw::c_void,
    filter: *const std::os::raw::c_void,
    priv_data: *mut std::os::raw::c_void,
    par_in: *mut sys::AVCodecParameters,
    par_out: *mut sys::AVCodecParameters,
    time_base_in: Rational,
    time_base_out: Rational,
}

extern "C" {
    fn av_bsf_get_by_name(name: *const c_char) -> *const std::os::raw::c_void;
    fn av_bsf_alloc(filter: *const std::os::raw::c_void, ctx: *mut *mut AvBsfContext) -> c_int;
    fn av_bsf_init(ctx: *mut AvBsfContext) -> c_int;
    fn av_bsf_send_packet(ctx: *mut AvBsfContext, pkt: *mut sys::AVPacket) -> c_int;
    fn av_bsf_receive_packet(ctx: *mut AvBsfContext, pkt: *mut sys::AVPacket) -> c_int;
    fn av_bsf_free(ctx: *mut *mut AvBsfContext);
}

/// A bitstream filter that rewrites packets one for one (such as
/// `h264_mp4toannexb`).
pub struct BitstreamFilter {
    ctx: *mut AvBsfContext,
}

// SAFETY: the context is owned exclusively and not tied to a thread.
unsafe impl Send for BitstreamFilter {}

impl BitstreamFilter {
    /// `params` and `time_base` describe the stream the packets come from.
    ///
    /// # Safety
    /// `params` must point to valid codec parameters.
    pub(crate) unsafe fn new(name: &CStr, params: *const sys::AVCodecParameters, time_base: Rational) -> Result<Self> {
        let filter = av_bsf_get_by_name(name.as_ptr());
        if filter.is_null() {
            return Err(Error::Processor(format!(
                "This FFmpeg build has no '{}' bitstream filter",
                name.to_string_lossy()
            )));
        }
        let mut ctx = ptr::null_mut();
        check(av_bsf_alloc(filter, &mut ctx), "Failed to allocate a bitstream filter")?;
        // From here on Drop frees the context.
        let this = BitstreamFilter { ctx };
        check(sys::avcodec_parameters_copy((*ctx).par_in, params), "Failed to set up a bitstream filter")?;
        (*ctx).time_base_in = time_base;
        check(av_bsf_init(ctx), "Failed to start a bitstream filter")?;
        Ok(this)
    }

    /// Rewrite `packet` in place.
    pub fn apply(&mut self, packet: &mut Packet) -> Result<()> {
        // SAFETY: both pointers are valid; send takes the packet's contents
        // and receive fills the (now blank) packet again.
        unsafe {
            check(av_bsf_send_packet(self.ctx, packet.as_mut_ptr()), "Bitstream filter failed")?;
            check(av_bsf_receive_packet(self.ctx, packet.as_mut_ptr()), "Bitstream filter failed")?;
        }
        Ok(())
    }
}

impl Drop for BitstreamFilter {
    fn drop(&mut self) {
        // SAFETY: the context came from av_bsf_alloc and is freed once.
        unsafe { av_bsf_free(&mut self.ctx) }
    }
}
