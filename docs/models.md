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

| Output    | Speed         | Video memory in use |
| --------- | ------------- | ------------------- |
| 1280x720  | about 0.8 fps | 15 to 20 GB         |
| 1920x1080 | about 0.4 fps | 15 to 20 GB         |

It needs two downloads, neither of which is in the package because of their
size.

### 1. ONNX Runtime with CUDA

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
with CUDA 12 and cuDNN 9 from your distribution. The Linux build has been run
with the CPU build of ONNX Runtime only.

### 2. The SeedVR2 graphs

From <https://huggingface.co/moonbox-dev/SeedVR2-3B-ONNX/tree/main/fp16>
(Apache-2.0, 7.7 GB), download into `models/seedvr2-3b-fp16` beside the
program:

```
dit.onnx  dit.onnx.data  vae_enc_first.onnx  vae_enc_next.onnx  vae_dec_first.onnx  vae_dec_next.onnx
```

Another folder works too: `--seedvr2-model <folder>`.

### Running it

```
video2x -i input.mp4 -o output.mkv -p seedvr2 -h 1080
```

SeedVR2 restores at the output size, so give it a size (`-w`, `-h`, or both)
or a factor (`-s 2`). Options:

| Option                  | Default   | Meaning                                                                                            |
| ----------------------- | --------- | -------------------------------------------------------------------------------------------------- |
| `--seedvr2-clip`        | 21        | Frames restored together (4n+1). Longer clips are steadier over time and need more memory.          |
| `--seedvr2-overlap`     | 4         | Frames shared by neighbouring clips and cross-faded, so clip borders do not show.                   |
| `--seedvr2-seed`        | 666       | Noise seed. The same seed gives the same output.                                                   |
| `--seedvr2-color-fix`   | `wavelet` | Keeps the colours of the source; `none` turns it off.                                              |
| `--tile-size`           | 256       | Tile size in pixels for the encoder and decoder. Smaller needs less memory; 0 turns tiling off.     |

The model invents detail. That is the point, and also the risk: small text and
faces far from the camera can come out different from the source. Check the
result before you replace an original.

Once a clip has started it runs to its end; pausing and stopping take effect
between clips.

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
`tensorrt`, `directml` or `cpu`. Only `cuda` and `cpu` have been tested; on
CUDA these models are slower than the ncnn ones, so prefer `realesrgan` where
one of its models fits.

Sources with more than 8 bits per sample keep their precision through `onnx`
and `seedvr2` (16-bit frames inside). The ncnn processors work in 8 bits.
