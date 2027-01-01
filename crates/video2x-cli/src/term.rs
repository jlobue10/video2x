//! Console setup and non-blocking single-key input.

use std::io::IsTerminal;

/// Prepare the console for UTF-8 output and ANSI escape sequences.
pub fn init_console() {
    #[cfg(windows)]
    win::init_console();
}

/// Undo what [`init_console`] and [`KeyReader`] changed. Safe to call more than
/// once and from any thread.
pub fn restore_console() {
    #[cfg(windows)]
    win::restore_console();
    #[cfg(unix)]
    unix::restore();
}

/// Leave immediately with `code`, without running destructors or `atexit`
/// handlers: GPU libraries can crash in theirs while worker threads are still
/// in the middle of a frame. The console is restored first.
pub fn hard_exit(code: i32) -> ! {
    restore_console();
    #[cfg(windows)]
    win::terminate(code);
    #[cfg(unix)]
    // SAFETY: _exit has no preconditions.
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(any(windows, unix)))]
    std::process::exit(code)
}

/// Reads single key presses without blocking while it is alive. On Unix it
/// switches the terminal out of line mode and restores it when dropped.
pub struct KeyReader {
    active: bool,
}

impl KeyReader {
    pub fn new() -> Self {
        let active = std::io::stdin().is_terminal();
        #[cfg(unix)]
        let active = active && unix::raw_mode();
        KeyReader { active }
    }

    /// The next pending key press, if any.
    pub fn poll(&mut self) -> Option<u8> {
        if !self.active {
            return None;
        }
        #[cfg(windows)]
        {
            win::poll_key()
        }
        #[cfg(unix)]
        {
            let mut b = 0u8;
            // SAFETY: reads at most one byte into a valid buffer.
            let n = unsafe { libc::read(libc::STDIN_FILENO, (&mut b as *mut u8).cast(), 1) };
            (n == 1).then_some(b)
        }
        #[cfg(not(any(windows, unix)))]
        {
            None
        }
    }
}

impl Drop for KeyReader {
    fn drop(&mut self) {
        #[cfg(unix)]
        unix::restore();
    }
}

#[cfg(unix)]
mod unix {
    use std::sync::Mutex;

    /// Terminal attributes from before raw mode, while raw mode is on.
    static SAVED: Mutex<Option<libc::termios>> = Mutex::new(None);

    /// Switch stdin to unbuffered, no-echo input. Returns whether that worked.
    pub fn raw_mode() -> bool {
        let mut saved = SAVED.lock().unwrap_or_else(|e| e.into_inner());
        if saved.is_some() {
            return true;
        }
        // SAFETY: plain termios calls on stdin with a valid struct.
        unsafe {
            let mut t: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(libc::STDIN_FILENO, &mut t) != 0 {
                return false;
            }
            *saved = Some(t);
            t.c_lflag &= !(libc::ICANON | libc::ECHO);
            // Return immediately from read() when no key is waiting.
            t.c_cc[libc::VMIN] = 0;
            t.c_cc[libc::VTIME] = 0;
            libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &t);
        }
        true
    }

    pub fn restore() {
        let mut saved = SAVED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = saved.take() {
            // SAFETY: restores the attributes read in `raw_mode`.
            unsafe {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &t);
            }
        }
    }
}

#[cfg(windows)]
mod win {
    use std::os::raw::{c_int, c_void};
    use std::sync::atomic::{AtomicU32, Ordering};

    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    const CP_UTF8: u32 = 65001;

    /// The console's output code page from before `init_console` (0 = unchanged).
    static SAVED_CODE_PAGE: AtomicU32 = AtomicU32::new(0);

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(handle: u32) -> *mut c_void;
        fn GetConsoleMode(handle: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: *mut c_void, mode: u32) -> i32;
        fn GetConsoleOutputCP() -> u32;
        fn SetConsoleOutputCP(code_page: u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
    }

    extern "C" {
        fn _kbhit() -> c_int;
        fn _getch() -> c_int;
    }

    pub fn init_console() {
        // SAFETY: plain console API calls; failures (no console attached) are ignored.
        unsafe {
            let previous = GetConsoleOutputCP();
            if previous != 0 && previous != CP_UTF8 && SetConsoleOutputCP(CP_UTF8) != 0 {
                SAVED_CODE_PAGE.store(previous, Ordering::SeqCst);
            }
            for id in [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
                let handle = GetStdHandle(id);
                let mut mode = 0u32;
                if !handle.is_null() && GetConsoleMode(handle, &mut mode) != 0 {
                    SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
                }
            }
        }
    }

    /// Give the console back the code page the calling shell was using.
    pub fn restore_console() {
        let previous = SAVED_CODE_PAGE.swap(0, Ordering::SeqCst);
        if previous != 0 {
            // SAFETY: plain console API call.
            unsafe {
                SetConsoleOutputCP(previous);
            }
        }
    }

    pub fn terminate(code: i32) -> ! {
        // SAFETY: ends this process; nothing runs afterwards.
        unsafe {
            TerminateProcess(GetCurrentProcess(), code as u32);
        }
        // TerminateProcess on the own process does not return.
        std::process::abort()
    }

    pub fn poll_key() -> Option<u8> {
        // SAFETY: CRT console input functions without preconditions.
        unsafe {
            if _kbhit() == 0 {
                return None;
            }
            let c = _getch();
            if c == 0 || c == 0xE0 {
                // Function / arrow key: swallow the second half.
                _getch();
                return None;
            }
            u8::try_from(c).ok()
        }
    }
}
