//! Ending the process without running exit handlers.

/// End the process now with `code`, without running `atexit` handlers or
/// static destructors. For leaving while worker threads are still in the
/// middle of a frame: the GPU libraries can crash in their exit handlers then.
pub fn terminate(code: i32) -> ! {
    #[cfg(windows)]
    {
        use std::os::raw::c_void;

        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
        }
        // SAFETY: ends this process; nothing runs afterwards.
        unsafe {
            TerminateProcess(GetCurrentProcess(), code as u32);
        }
        // TerminateProcess on the own process does not return.
        std::process::abort()
    }
    #[cfg(unix)]
    // SAFETY: _exit has no preconditions.
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(any(windows, unix)))]
    std::process::exit(code)
}
