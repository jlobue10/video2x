//! Locating models and shaders on disk.

use std::env;
use std::path::{Path, PathBuf};

/// Environment variable naming a directory that contains `models/`.
pub const DATA_DIR_ENV: &str = "VIDEO2X_DATA_DIR";

fn exe_dir() -> Option<PathBuf> {
    env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

/// The per-user data directory: where downloads go when the program's own
/// folder cannot be written to.
pub fn user_data_dir() -> Option<PathBuf> {
    let var = |name: &str| env::var_os(name).filter(|d| !d.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        var("LOCALAPPDATA").map(|d| d.join("video2x"))
    } else {
        var("XDG_DATA_HOME")
            .map(|d| d.join("video2x"))
            .or_else(|| var("HOME").map(|home| home.join(".local").join("share").join("video2x")))
    }
}

/// Directories searched for resources, in priority order.
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = env::var_os(DATA_DIR_ENV).filter(|d| !d.is_empty()) {
        dirs.push(PathBuf::from(d));
    }
    // The working directory (relative paths resolve against it).
    dirs.push(PathBuf::new());
    if cfg!(not(windows)) {
        if let Some(appdir) = env::var_os("APPDIR").filter(|d| !d.is_empty()) {
            dirs.push(PathBuf::from(appdir).join("usr").join("share").join("video2x"));
        }
        dirs.extend(user_data_dir());
        dirs.push(PathBuf::from("/usr/local/share/video2x"));
        dirs.push(PathBuf::from("/usr/share/video2x"));
    }
    if let Some(exe) = exe_dir() {
        dirs.push(exe.clone());
        dirs.push(exe.join("..").join("share").join("video2x"));
        // Running from a cargo target directory inside the source tree.
        dirs.push(exe.join("..").join(".."));
    }
    if cfg!(windows) {
        // Downloads made by a copy installed where it cannot write.
        dirs.extend(user_data_dir());
    }
    dirs
}

/// Find a resource (file or directory) given its path relative to a data directory.
pub fn find_resource(resource: &Path) -> Option<PathBuf> {
    find_resource_in(&search_dirs(), resource)
}

pub fn find_resource_in(dirs: &[PathBuf], resource: &Path) -> Option<PathBuf> {
    if resource.is_absolute() {
        return resource.exists().then(|| resource.to_path_buf());
    }
    dirs.iter().map(|d| d.join(resource)).find(|candidate| candidate.exists())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn finds_in_first_matching_dir() {
        let base = env::temp_dir().join(format!("v2x-res-test-{}", std::process::id()));
        let a = base.join("a");
        let b = base.join("b");
        fs::create_dir_all(a.join("models")).unwrap();
        fs::create_dir_all(b.join("models")).unwrap();
        fs::write(b.join("models").join("x.param"), b"x").unwrap();

        let dirs = vec![a.clone(), b.clone()];
        let rel = Path::new("models").join("x.param");
        assert_eq!(find_resource_in(&dirs, &rel), Some(b.join("models").join("x.param")));
        assert_eq!(find_resource_in(&dirs, Path::new("models")), Some(a.join("models")));
        assert_eq!(find_resource_in(&dirs, Path::new("models/missing.bin")), None);

        let abs = b.join("models").join("x.param");
        assert_eq!(find_resource_in(&[], &abs), Some(abs));
        fs::remove_dir_all(&base).unwrap();
    }
}
