use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn cmake_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn have_ninja() -> bool {
    Command::new("ninja").arg("--version").output().map(|o| o.status.success()).unwrap_or(false)
}

/// The folder cargo puts the finished programs in (`target/release`), found
/// from this build script's `OUT_DIR`: the parent of the `build` folder above
/// it. Cargo has used both `build/<package>-<hash>/out` and
/// `build/<package>/<hash>/out`, so the depth is not fixed.
fn profile_dir(out_dir: &Path) -> Option<&Path> {
    out_dir.ancestors().skip(1).find(|dir| dir.file_name().is_some_and(|name| name == "build"))?.parent()
}

fn main() {
    println!("cargo:rerun-if-changed=native/CMakeLists.txt");
    println!("cargo:rerun-if-changed=native/shim.cpp");
    println!("cargo:rerun-if-env-changed=VIDEO2X_THIRD_PARTY_DIR");
    println!("cargo:rerun-if-env-changed=VIDEO2X_SYSTEM_NCNN");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let third_party = env::var_os("VIDEO2X_THIRD_PARTY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("..").join("..").join("third_party"));
    let system_ncnn = env::var("VIDEO2X_SYSTEM_NCNN").map(|v| v == "1").unwrap_or(false);

    for (module, source) in [
        ("librealesrgan_ncnn_vulkan", "realesrgan.cpp"),
        ("librealcugan_ncnn_vulkan", "realcugan.cpp"),
        ("librife_ncnn_vulkan", "rife.cpp"),
    ] {
        if !third_party.join(module).join("src").join(source).exists() {
            panic!(
                "the sources of {module} are missing under {}; run `git submodule update --init --recursive`",
                third_party.display()
            );
        }
    }
    if !system_ncnn && !third_party.join("ncnn").join("glslang").join("CMakeLists.txt").exists() {
        panic!(
            "the bundled ncnn (with its glslang submodule) is missing under {}; run \
             `git submodule update --init --recursive` or set VIDEO2X_SYSTEM_NCNN=1",
            third_party.display()
        );
    }

    let mut cfg = cmake::Config::new(manifest_dir.join("native"));
    cfg.define("V2X_THIRD_PARTY_DIR", cmake_path(&third_party))
        .define("V2X_SYSTEM_NCNN", if system_ncnn { "ON" } else { "OFF" })
        // The inference code is always built optimized, also for debug Rust builds.
        .profile("Release")
        .build_target("video2x_ncnn");
    if have_ninja() {
        cfg.generator("Ninja");
    }
    let dst = cfg.build();
    let out = dst.join("build").join("out");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=video2x_ncnn");
    println!("cargo:libdir={}", out.display());

    // Put the runtime library beside the binaries cargo produces, so the
    // programs find it without touching PATH / LD_LIBRARY_PATH.
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    if let Some(profile_dir) = profile_dir(&out_dir) {
        for name in ["libvideo2x_ncnn.dll", "video2x_ncnn.dll", "libvideo2x_ncnn.so", "libvideo2x_ncnn.dylib"] {
            let src = out.join(name);
            if src.exists() {
                for dir in [profile_dir.to_path_buf(), profile_dir.join("deps")] {
                    let _ = fs::create_dir_all(&dir);
                    let _ = fs::copy(&src, dir.join(name));
                }
            }
        }
    }
}
