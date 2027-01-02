# Models and optional components

## What is included

The repository and the Windows package carry the models of the built-in
processors:

| Processor    | Models                                                                                 | Good for                           |
| ------------ | -------------------------------------------------------------------------------------- | ---------------------------------- |
| `realesrgan` | `realesr-animevideov3`, `realesrgan-plus-anime`, `realesrgan-plus`, `realesr-generalv3` | animation; general footage         |
| `realcugan`  | `models-se`, `models-pro`, `models-nose`                                               | animation                          |
| `libplacebo` | Anime4K v4 shaders, or any mpv-compatible GLSL shader                                  | animation in real time             |
| `rife`       | `rife-v4.26` and older versions                                                        | frame interpolation                |

These run through ncnn and Vulkan on any recent GPU from NVIDIA, AMD or Intel.

## Real-world footage: SeedVR2

Real-ESRGAN and Real-CUGAN sharpen edges well, but on real-world footage,
faces and skin above all, they give a smooth, waxy look. `seedvr2` runs
[SeedVR2](https://github.com/ByteDance-Seed/SeedVR), a one-step diffusion
model for video restoration, which rebuilds believable texture instead. It is
much slower and needs a large NVIDIA GPU.

What to expect (RTX 5090, SeedVR2-3B in half precision):

| Output    | With TensorRT | Without        |
| --------- | ------------- | -------------- |
| 1280x720  | about 1.5 fps | about 0.9 fps  |
| 1920x1080 | about 0.7 fps | about 0.45 fps |

It needs about 20 GB of free video memory, with or without TensorRT. The
picture is the same either way.

It needs ONNX Runtime with NVIDIA's CUDA libraries (2.1 GB) and the model
(7.7 GB). Neither is in the package because of their size, and TensorRT
(1.9 GB) is an optional third. The programs download them for you.

### Downloading what it needs

In the window, choose the SeedVR2 mode and press **Download**. Once that is
in, the same place offers TensorRT on GPUs with the memory for it.

On the command line:

```
video2x --download seedvr2            # ONNX Runtime, the CUDA libraries and the model (9.8 GB)
video2x --download seedvr2,tensorrt   # the same plus TensorRT (11.7 GB)
video2x --download onnx               # only ONNX Runtime and the CUDA libraries, for -p onnx
```

What is there already is not fetched again. A download that is stopped (Stop
in the window, Ctrl+C on the command line), or cut off by a lost connection or
a power cut, continues where it ended the next time it is started. Every file
is checked against a fixed SHA-256 checksum before it is used, and the
connection is verified with the certificates your system trusts, so it also
works behind security software that inspects encrypted connections.

The files go beside the program, into its `onnxruntime` and
`models/seedvr2-3b-fp16` folders. When the program is installed where it
cannot write, they go to `%LOCALAPPDATA%\video2x` (Windows) or
`~/.local/share/video2x` (Linux) instead; `VIDEO2X_DATA_DIR` names another
place. They come from the ONNX Runtime releases on GitHub, NVIDIA's
redistributable packages on PyPI and pypi.nvidia.com, and the model's
repository on Hugging Face. The CUDA, cuDNN and TensorRT libraries are
NVIDIA's and come under NVIDIA's licence terms.

The rest of this section describes the same files for doing it by hand.

### 1. ONNX Runtime with CUDA, by hand

Make an `onnxruntime` folder beside `video2x.exe` and put these in it:

- From the **ONNX Runtime 1.32.0** release, `onnxruntime-win-x64-gpu_cuda12-1.32.0.zip`
  (<https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0>): every DLL
  from its `lib` folder.
- The **CUDA 12** and **cuDNN 9** libraries it loads. Either install the CUDA
  Toolkit 12.x and cuDNN 9 from NVIDIA (their folders must be on `PATH`), or
  take NVIDIA's redistributable packages from PyPI and copy the DLLs out of
  them, which installs nothing:

  ```
  pip download --no-deps --only-binary=:all: --platform win_amd64 --python-version 3.10 -d wheels ^
      nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12 ^
      nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cudnn-cu12
  ```

  Each `.whl` file is a zip archive; copy every `.dll` inside into the
  `onnxruntime` folder. Versions known to work: cuBLAS 12.9.2, cuDNN 9.29,
  cuFFT 11.4.1, cuRAND 10.3.10, NVRTC 12.9.86.

The folder can live elsewhere: pass `--onnxruntime <folder>` or set
`VIDEO2X_ONNXRUNTIME`. An `onnxruntime.dll` in `C:\Windows\System32` (Windows
ships an old one) is never used.

On Linux, use the GPU build of ONNX Runtime for Linux (`libonnxruntime.so`)
with CUDA 12 and cuDNN 9, from the download above or from your distribution.

### 2. The SeedVR2 graphs, by hand

From <https://huggingface.co/moonbox-dev/SeedVR2-3B-ONNX/tree/main/fp16>
(Apache-2.0, 7.7 GB), download into `models/seedvr2-3b-fp16` beside the
program:

```
dit.onnx  dit.onnx.data  vae_enc_first.onnx  vae_enc_next.onnx  vae_dec_first.onnx  vae_dec_next.onnx
```

Another folder works too: `--seedvr2-model <folder>`.

### 3. Optional: TensorRT, for nearly twice the speed

Most of SeedVR2's time goes into its encoder and decoder (the VAE). NVIDIA's
TensorRT compiles those two for your GPU, which makes the whole run about
1.7 times as fast. `video2x --download tensorrt`, or the button in the window,
fetches it. By hand: ONNX Runtime 1.32.0 needs **TensorRT 10.14.1**:

```
pip download --no-deps --only-binary=:all: --platform win_amd64 --python-version 3.10 -d wheels ^
    --extra-index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.14.1.48
```

Copy every `.dll` from that `.whl` (1.9 GB) into the `onnxruntime` folder.
On Linux, install TensorRT 10.14 so that `libnvinfer.so.10` is found.

With `--onnx-provider auto` (the default) TensorRT is used when its libraries
are in the `onnxruntime` folder and at least 19 GB of video memory is free;
otherwise SeedVR2 runs as before. `--onnx-provider tensorrt` and
`--onnx-provider cuda` force one or the other.

There is nothing to switch on. The window says below the SeedVR2 choice
whether a run started now would use TensorRT, and how much video memory is
free when that is what stands in the way; while a run is going, the line below
the progress bar says "Running on CUDA with TensorRT" or "without TensorRT".
On the command line the same is in the log line that starts with `SeedVR2:`.

The first run with a tile size compiles the VAE, which takes a few minutes and
is announced in the log. The result is kept in `tensorrt-cache` inside the
model folder (about 2 GB) and reused from then on; a new GPU, driver or
TensorRT version compiles again. The transformer itself cannot go through
TensorRT, so it always runs on CUDA.

### Running it

```
video2x -i input.mp4 -o output.mkv -p seedvr2 -h 1080
```

SeedVR2 restores at the output size, so give it a size (`-w`, `-h`, or both)
or a factor (`-s 2`). Options:

| Option                  | Default   | Meaning                                                                                            |
| ----------------------- | --------- | -------------------------------------------------------------------------------------------------- |
| `--seedvr2-clip`        | 21 or 33  | Frames restored together (4n+1). Longer clips are steadier over time and need more memory.          |
| `--seedvr2-overlap`     | 4         | Frames shared by neighbouring clips and cross-faded, so clip borders do not show.                   |
| `--seedvr2-seed`        | 666       | Noise seed. The same seed gives the same output.                                                   |
| `--seedvr2-color-fix`   | `wavelet` | Keeps the colours of the source; `none` turns it off.                                              |
| `--seedvr2-restore-height` | none   | Restore at no more than this height and enlarge the result to the output size. See below.          |
| `--tile-size`           | 256 or 384 | Tile size in pixels for the encoder and decoder. Smaller needs less memory; 0 turns tiling off (not with TensorRT). |

Tiles are squares of one size that overlap, so some sizes cover a frame with
less repeated work than others. With TensorRT and 22 GB of free video memory,
384 px tiles are chosen where they are less work: at 720p and 1080p, where a
clip then takes about a seventh less time. 2160p is covered best by 256 px
tiles. Each tile size is compiled once, as described above.

Neighbouring clips share four frames, so longer clips spend less on them: a
frame costs about a tenth less in clips of 33 than in clips of 21. Clips of 33
are taken when no length is given, TensorRT is in use, 26 GB of video memory
is free (a 32 GB card) and the frame is one they were measured to fit:
1920x1080, 1440x1080, 1280x720 and smaller. Larger and squarer frames keep
21, because the transformer's memory grows steeply with them. Giving
`--seedvr2-clip` fixes the length.

### Large outputs: restore smaller, then enlarge

The time SeedVR2 takes follows the number of pixels it restores: 2160p costs
four times as much as 1080p. The GPU is busy the whole time, so no setting
makes the same size much faster. What does help is to let the model work at a
smaller size and enlarge its result the rest of the way, which costs next to
nothing:

```
video2x -i input.mp4 -o output.mkv -p seedvr2 -h 2160 --seedvr2-restore-height 1080
```

In the window this is the **Restore** choice below the size. The output is
2160p as before; SeedVR2 restores at 1080p and a Lanczos filter doubles that.
The detail in the picture is that of the smaller size, so it suits sources
far below the output size: a 480p video restored at 1080p has already been
enlarged more than twice by the model. When the output is not taller than the
given height, nothing changes.

Measured on an RTX 5090 with TensorRT, 854x480 to 3844x2160:

| Restored at          | Time per 21-frame clip | Speed         |
| -------------------- | ---------------------- | ------------- |
| 2160p (the default)  | 67 s                   | about 0.25 fps |
| 1080p, then enlarged | 16 s                   | about 1.05 fps |
| 720p, then enlarged  | 7.7 s                  | about 2.2 fps  |

In that test the face restored at 1080p showed at least as much skin texture
as the one restored at 2160p: the further the model has to enlarge, the
softer its input and the less it adds. Compare a short piece of your own
video before a long run.

The model invents detail. That is the point, and also the risk: small text and
faces far from the camera can come out different from the source. Check the
result before you replace an original.

Stopping takes effect within about a second: the clip in progress is given
up, and `--resume` (Resume in the window) does it again later. Pausing takes
effect between clips.

## Other ONNX models

`-p onnx --onnx-model <file>` runs any single-image upscaling model in ONNX
format with one input shaped `[N, 3, H, W]` in float32 or float16, fixed or
free size: current ESRGAN, RealPLKSR, DAT, SPAN and similar exports, for
example from <https://openmodeldb.info>. The factor is read from the model. A
name instead of a path is looked up as `models/onnx/<name>.onnx`.

```
video2x -i input.mp4 -o output.mkv -p onnx --onnx-model 4xNomosWebPhoto_RealPLKSR.onnx
```

It needs the `onnxruntime` folder described above. `--onnx-provider` picks the
execution provider: `auto` (CUDA, then DirectML, then CPU), `cuda`,
`tensorrt`, `directml` or `cpu`. Only `cuda` and `cpu` have been tested with
these models; on CUDA they are slower than the ncnn ones, so prefer
`realesrgan` where one of its models fits.

Sources with more than 8 bits per sample keep their precision through `onnx`
and `seedvr2` (16-bit frames inside). The ncnn processors work in 8 bits.
