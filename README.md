# Video2X (Rust)

Machine learning video upscaling and frame interpolation. This is a fork of
[k4yt3x/video2x](https://github.com/k4yt3x/video2x) with the program rewritten
in Rust and extended for real-world footage.

> **Status: 7.0.0-alpha.** It builds and passes its tests on Windows and
> Linux and has been run on an NVIDIA RTX 5090. Other GPUs, long files and
> Linux with a GPU have not been tested yet. There are no releases yet; build
> it from source or take a package from the "Build" workflow runs.

## What it does

| Processor    | Kind                 | Runs on                    | Best for                                       |
| ------------ | -------------------- | -------------------------- | ---------------------------------------------- |
| `seedvr2`    | diffusion restoration | NVIDIA GPU, ONNX Runtime   | real-world footage: faces, skin, fine texture  |
| `realesrgan` | upscaling            | any Vulkan GPU (ncnn)      | animation; general footage, fast               |
| `realcugan`  | upscaling            | any Vulkan GPU (ncnn)      | animation                                      |
| `libplacebo` | shader upscaling     | any Vulkan GPU             | animation in real time (Anime4K)               |
| `onnx`       | upscaling            | ONNX Runtime               | any single-image model in ONNX format          |
| `rife`       | frame interpolation  | any Vulkan GPU (ncnn)      | higher frame rates                             |

There are two programs over the same library: `video2x-gui`, a window, and
`video2x`, the command line.

![The Video2X window restoring a clip with SeedVR2](docs/images/gui.png)

```
video2x -i input.mp4 -o output.mkv -p seedvr2 -h 1080
video2x -i input.mp4 -o output.mp4 -p realesrgan -s 4
video2x -i input.mp4 -o output.mp4 -p rife -m 2
```

- [Using the programs](docs/usage.md)
- [Models, SeedVR2 and ONNX Runtime setup](docs/models.md)
- [Building from source](docs/building.md)

## What changed from Video2X 6.4

New:

- **SeedVR2** one-step diffusion restoration. Real-ESRGAN and Real-CUGAN give
  real-world footage a smooth, waxy look; SeedVR2 rebuilds believable detail.
  Video goes through in overlapping clips that are cross-faded, and in
  overlapping tiles, so 1080p output fits on one GPU.
- **ONNX Runtime backend** for current upscaling models (CUDA, TensorRT,
  DirectML or CPU).
- **More than 8 bits end to end** for the ONNX processors: 10-bit sources keep
  their precision.
- With only `-w` or only `-h`, the other side keeps the source's shape.
- **Interrupted runs can be continued** (`--resume`, or Resume in the window)
  from the output file they left, after a stop as well as after a crash.
- **A desktop program** (`video2x-gui`) in the same workspace: choose a video,
  what to do with it and the size, then start, pause or stop.

Fixed or improved:

- Source timestamps are kept, so variable frame rate video stays in sync
  (`--recalculate-pts` gives the old behaviour).
- Sensible default quality when no encoder option is given (CRF 17 for
  `libx264`, 18 for `libx265`, 24 for `libsvtav1`).
- No crash on exit after `--list-devices`, and none when Ctrl+C is pressed
  twice.
- The NVIDIA driver version is shown correctly.
- The console code page is restored on exit (Windows).
- H.264 output of a 10-bit source defaults to 8-bit, which players can decode.

Not carried over: the container image, the AppImage and the distribution
packages. The upstream Qt6 desktop program is a separate project built on the
C++ library; `video2x-gui` takes its place here.

## Requirements

- Windows 10 or 11, or Linux with FFmpeg 8 or newer; 64-bit x86.
- A GPU with Vulkan support for the ncnn and libplacebo processors.
- For `seedvr2`: an NVIDIA GPU with about 20 GB of free video memory at the
  default settings (with or without the faster TensorRT path), and a one-time
  download of about 10 GB that the programs fetch themselves (see
  [docs/models.md](docs/models.md)).

## Licence

GNU AGPL version 3, like the original. Copyright (C) 2018-2025 K4YT3X and
contributors; Rust port and additions copyright (C) 2027 their authors.

It includes or depends on:

| Project                                                                               | Licence         |
| ------------------------------------------------------------------------------------- | --------------- |
| [FFmpeg](https://www.ffmpeg.org/)                                                     | LGPLv2.1, GPLv2 |
| [Tencent/ncnn](https://github.com/Tencent/ncnn)                                       | BSD 3-Clause    |
| [bloc97/Anime4K](https://github.com/bloc97/Anime4K)                                   | MIT             |
| [nihui/realcugan-ncnn-vulkan](https://github.com/nihui/realcugan-ncnn-vulkan)         | MIT             |
| [nihui/rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan)                   | MIT             |
| [xinntao/Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) | MIT             |
| [ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR)                     | Apache-2.0      |
| [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) (loaded at run time) | MIT             |

More in [NOTICE](NOTICE).

## Thanks

To [K4YT3X](https://github.com/k4yt3x) and the Video2X contributors for the
original program, its architecture and the packaged models, and to the authors
of the projects above.
