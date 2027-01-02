# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Version 7 is a rewrite of the program in Rust (`crates/`). The C++ sources are gone.

### Added

- `video2x-gui`, a desktop program over the same library: file choice with drag and drop, presets for real-world footage, animation and frame interpolation, start / pause / stop, progress and a log.
- `seedvr2` processor: SeedVR2 one-step diffusion video restoration through ONNX Runtime, with overlapping clips, tiling and a wavelet colour fix.
- `onnx` processor: any single-image upscaling model in ONNX format (CUDA, TensorRT, DirectML or CPU).
- `--resume` (Resume in the window) continues a run that was stopped or cut off, from the output file it left: the finished frames are copied without re-encoding and processing goes on after them. Works with every processor, including frame interpolation.
- Stopping a SeedVR2 run takes effect within about a second instead of at the end of the clip in progress.
- The programs download what SeedVR2 and the `onnx` processor need (ONNX Runtime with the NVIDIA CUDA libraries, the SeedVR2 model, and TensorRT on request): a Download button in the window, `--download seedvr2|onnx|tensorrt` on the command line. Downloads are checked against fixed checksums and continue where they ended after an interruption.
- SeedVR2 runs its encoder and decoder through TensorRT when TensorRT is installed and 24 GB of video memory is free: about 1.7 times the speed (0.7 fps instead of 0.4 at 1080p on an RTX 5090) for the same picture.
- The window says whether a SeedVR2 run uses TensorRT: below the choice before a run (with the free video memory when too little of it is free), and below the progress bar while one is going.
- 16-bit frames inside the pipeline, so sources with more than 8 bits keep their precision through the ONNX processors.
- With only `-w` or only `-h`, the other side keeps the shape of the source.
- `scripts/package-windows.sh` builds a self-contained Windows folder and zip.
- Option to recalculate the PTS.
- Real-ESRGAN models `realesr-general-x4v3` and `realesr-general-wdn-x4v3` (#1319).
- (Video2X Qt6) Korean translation.

### Changed

- Source timestamps are kept by default; `--recalculate-pts` restores a constant frame rate.
- Default quality when no encoder option is given: CRF 17 for `libx264`, 18 for `libx265`, 24 for `libsvtav1`.
- H.264 output of a source with more than 8 bits defaults to 8-bit.
- The build uses Cargo; CMake only builds the ncnn helper library. Supported toolchains: MSYS2 UCRT64 on Windows, FFmpeg 8 or newer on Linux.
- Separate audio and subtitle stream copying options.
- Matroska output is written in clusters of one second instead of five, so less is lost when a run is cut off.

### Removed

- The C++ library and headers (`libvideo2x`), the Boost and spdlog submodules, the container image, AppImage, Arch and Debian packaging, and the mdBook documentation (now `docs/*.md`).

### Fixed

- Crash on exit after `--list-devices`.
- Crash when Ctrl+C is pressed a second time; it now ends the program with exit code 130.
- Wrong NVIDIA driver version in the device list.
- Console code page left changed after exit on Windows.
- Null pointer dereference in Real-ESRGAN, Real-CUGAN, and RIFE processors when frame conversion fails.
- Vulkan hardware device context leak on error paths in libplacebo filter initialization.
- Incorrect spdlog format string using printf-style specifiers instead of fmt-style placeholders.
- Division by zero in CLI progress display within the first second of processing.
- `unhook_ffmpeg_logging` disabling all FFmpeg logging instead of restoring the default callback.

## [6.4.0] - 2025-01-24

### Added

- Multi-versioning to critical functions to enhance performance in generic architecture builds.
- RIFE models `v4.25` and `v4.26` (#1304).
- Support for processing videos without PTS information (#1278).
- The feature to copy input streams' metadata to the output streams (#1282).
- (Video2X Qt6) German translation (#1279).
- (Video2X Qt6) Option to remove finished tasks from the queue.
- (Video2X Qt6) Option to specify actions after processing is complete.
- (Video2X Qt6) Support for adding and removing tasks during processing (#1281).
- (Video2X Qt6) The feature to automatically set codec to PNG for images (#1204).
- (Video2X Qt6) The preferences dialog.

### Changed

- Improve the CMake optimization flags and option names.
- (Video2X Qt6) Embed translation files in the executable to avoid missing resources (#1250).
- (Video2X Qt6) Redesign the main window UI to improve usability.

### Fixed

- A bug that causes the wrong encoder to be selected.
- (Video2X Qt6) Incorrect font used for the Japanese translation (#1276).

## [6.3.1] - 2024-12-21

### Fixed

- The issue of decreasing PTS precision with increasing video duration (#1269).
- (Video2X Qt6) Errors restoring Real-CUGAN configs in the Edit Task dialog.
- (Video2X Qt6) The incorrect comparison of version numbers.

## [6.3.0] - 2024-12-20

### Added

- A logger manager to provide unified logging across the application.
- Support for Real-CUGAN ncnn Vulkan (#1198).
- (Video2X Qt6) A check to ensure the required VC++ Redistributable version is installed.
- (Video2X Qt6) A configuration manager to save user preferences like the last selected language.
- (Video2X Qt6) A new logging widget to display logs in the UI.
- (Video2X Qt6) Custom options `crf=20` and `preset=slow` to the default encoder options.
- (Video2X Qt6) French translation.
- (Video2X Qt6) The ability to check for available updates and prompt the user to update.
- (Video2X Qt6) Tooltips for processor and encoder options.

### Changed

- Improve optimization flags and add namespaces for better code organization.
- (Video2X Qt6) Add processor names to processed videos instead of `.processed`.
- (Video2X Qt6) The output video suffix from auto-generated to `.mkv`.

### Fixed

- Make the encoder always use the calculated PTS with corrected math.
- (Video2X Qt6) The issue where task configs are being restored incorrectly in the UI.

## [6.2.0] - 2024-12-11

### Added

- Automatic selection of the most suitable pixel format for the output video.
- Frame interpolation processing mode.
- More `AVCodecContext` options.
- Support for RIFE ncnn Vulkan.
- Support for specifying arbitrary `AVOptions` for the encoder (#1232).
- (Video2X Qt6) Visual C++ Redistributable version check to the installer.

### Changed

- Improve CLI argument validation.
- Improve error handling and error messages.
- Improve the CLI help message structure and clarity.
- (Video2X Qt6) Improve the UI with a complete redesign.

### Removed

- The C API for easier maintenance and development.

### Fixed

- Timestamp errors processing frames with PTS equal to 0 (#1222).

## [6.1.1] - 2024-11-07

### Added

- Time remaining, and processing speed to the status bar.

### Fixed

- Stream mapping for cases where the video stream is not the first stream in the input file (#1217).
- The encoder using the wrong color space for the output video.

## [6.1.0] - 2024-11-04

### Added

- A better timer that gets paused when the processing is paused.
- Detection for the validity of the provided GPU ID.
- The `--listgpus` option to list available Vulkan GPU devices.
- Vulkan device selection for libplacebo.
- (Video2X Qt6) Status bar and processing statistics.

### Changed

- Automatically detect if options `colorspace` and `range` are supported by the buffer filter.
- Resource file missing error messages.
- Rewritten the CLI with C++.

### Fixed

- Wide character string paths support on Windows systems without UTF-8 support enabled (#1201).

## [6.0.0] - 2024-10-29

### Added

- The initial release of the 6.0.0 version of Video2X.
