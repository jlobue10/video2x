# Building

The project is a Cargo workspace:

| Crate              | What it is                                                                                   |
| ------------------ | -------------------------------------------------------------------------------------------- |
| `video2x-core`     | The library: decoding, encoding, the processors and the three-thread pipeline                |
| `video2x`          | The command line program (`crates/video2x-cli`)                                              |
| `video2x-gui`      | The desktop program (egui)                                                                   |
| `video2x-ncnn-sys` | Builds ncnn and the Real-ESRGAN, Real-CUGAN and RIFE wrappers into one helper library (CMake) |

You need Rust 1.92 or newer, a C++17 compiler, CMake, Ninja (optional, faster),
`glslangValidator`, libclang (for the FFmpeg bindings) and the FFmpeg
development files, version 8 or 9.

Get the sources with the submodules the build uses:

```
git clone https://github.com/jlobue10/video2x
cd video2x
git submodule update --init --depth 1
git -C third_party/ncnn submodule update --init --depth 1 glslang
```

## Linux

Arch Linux:

```
sudo pacman -S --needed rust clang cmake ninja pkgconf ffmpeg glslang vulkan-headers vulkan-icd-loader
cargo build --locked --release --workspace
```

The programs are in `target/release`, with `libvideo2x_ncnn.so` beside them;
keep the two together (or put the library in `../lib`). Models are looked up
in `$VIDEO2X_DATA_DIR`, beside the program, in `~/.local/share/video2x`,
`/usr/local/share/video2x` and `/usr/share/video2x`, so running from the
repository needs `VIDEO2X_DATA_DIR=$PWD`.

Other distributions work the same way as long as their FFmpeg is new enough;
Ubuntu 24.04's is not.

## Windows

The supported toolchain is MSYS2 (UCRT64). In the "MSYS2 UCRT64" shell:

```
pacman -S --needed git zip mingw-w64-ucrt-x86_64-{rust,gcc,clang,cmake,ninja,pkgconf,ffmpeg,glslang}
export LIBCLANG_PATH="$(cygpath -m "$MINGW_PREFIX/bin")"
cargo build --locked --release --workspace
scripts/package-windows.sh
```

The last step collects the programs, every DLL they need, the models and the
licence files into `dist/video2x-<version>-windows-x64` and a zip of it. That
folder runs on a PC with nothing else installed.

A rustup toolchain works too (`stable-x86_64-pc-windows-gnu`) as long as the
UCRT64 `bin` folder is on `PATH` for the compiler, CMake and FFmpeg.

## Checks

```
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

The tests need no GPU. `cargo build -p video2x-core --no-default-features`
skips the native helper library and ONNX Runtime support, which is handy for
quick checks of the FFmpeg side.

## Features

| Feature | Default | Adds                                                            |
| ------- | ------- | --------------------------------------------------------------- |
| `ncnn`  | on      | Real-ESRGAN, Real-CUGAN and RIFE (builds the helper library)    |
| `onnx`  | on      | The `onnx` and `seedvr2` processors. ONNX Runtime is loaded at run time, so nothing is needed to build. |
