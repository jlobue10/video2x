//! Console setup and non-blocking single-key input.

use std::io::IsTerminal;

/// Prepare the console for UTF-8 output and ANSI escape sequences.
pub fn init_console() {
    #[cfg(windows)]
    win::init_console();
}

/// Reads single key presses without blocking while it is alive. On Unix it
/// switches the terminal out of line mode and restores it when dropped.
pub struct KeyReader {
    active: bool,
    #[cfg(unix)]
    saved: Option<libc::termios>,
}

impl KeyReader {
    pub fn new() -> Self {
        let active = std::io::stdin().is_terminal();
        #[cfg(unix)]
        {
            let mut saved = None;
            if active {
                // SAFETY: plain termios calls on stdin with a valid struct.
                unsafe {
                    let mut t: libc::termios = std::mem::zeroed();
                    if libc::tcgetattr(libc::STDIN_FILENO, &mut t) == 0 {
                        saved = Some(t);
                        t.c_lflag &= !(libc::ICANON | libc::ECHO);
                        // Return immediately from read() when no key is waiting.
                        t.c_cc[libc::VMIN] = 0;
                        t.c_cc[libc::VTIME] = 0;
                        libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &t);
                    }
                }
            }
            let active = saved.is_some();
            KeyReader { active, saved }
        }
        #[cfg(not(unix))]
        {
            KeyReader { active }
        }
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
        if let Some(t) = self.saved {
            // SAFETY: restores the attributes read in `new`.
            unsafe {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &t);
            }
        }
    }
}

#[cfg(windows)]
mod win {
    use std::os::raw::{c_int, c_void};

    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    const CP_UTF8: u32 = 65001;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(handle: u32) -> *mut c_void;
        fn GetConsoleMode(handle: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: *mut c_void, mode: u32) -> i32;
        fn SetConsoleOutputCP(code_page: u32) -> i32;
    }

    extern "C" {
        fn _kbhit() -> c_int;
        fn _getch() -> c_int;
    }

    pub fn init_console() {
        // SAFETY: plain console API calls; failures (no console attached) are ignored.
        unsafe {
            SetConsoleOutputCP(CP_UTF8);
            for id in [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
                let handle = GetStdHandle(id);
                let mut mode = 0u32;
                if !handle.is_null() && GetConsoleMode(handle, &mut mode) != 0 {
                    SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
                }
            }
        }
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
