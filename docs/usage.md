# Using the command line program

```
video2x -i <input> -o <output> -p <processor> [options]
```

`video2x --help` lists every option. The common cases:

```
# Animation, 4x
video2x -i input.mp4 -o output.mp4 -p realesrgan -s 4 --realesrgan-model realesr-animevideov3

# Real-world footage to 1080p with SeedVR2 (see models.md for its downloads)
video2x -i input.mp4 -o output.mkv -p seedvr2 -h 1080

# Real-world footage, faster and plainer: Real-ESRGAN's general model
video2x -i input.mp4 -o output.mp4 -p realesrgan -s 4 --realesrgan-model realesrgan-plus

# Animation in real time with Anime4K
video2x -i input.mp4 -o output.mp4 -p libplacebo --libplacebo-shader anime4k-v4-a -h 2160

# Double the frame rate
video2x -i input.mp4 -o output.mp4 -p rife -m 2

# Any ONNX upscaling model
video2x -i input.mp4 -o output.mkv -p onnx --onnx-model model.onnx
```

## Output size

- `-s <factor>` multiplies the source size. The factor must be one the model
  offers (Real-ESRGAN: 2, 3 or 4 depending on the model; Real-CUGAN: 2, 3, 4).
- `-w` and `-h` set the final size. With only one of them, the other keeps the
  shape of the source. For the AI upscalers this is a resize after the model.
- `libplacebo` and `seedvr2` work at the output size directly and need `-w`,
  `-h` or (SeedVR2) `-s`.

## Encoding

The default is H.264 (`libx264`) at CRF 17, which is visually lossless for
most material. Change it with `-c` and `-e`:

```
# HEVC, 10-bit, slower preset
video2x -i in.mkv -o out.mkv -p realesrgan -s 2 -c libx265 --pix-fmt yuv420p10le -e crf=18 -e preset=slow

# NVIDIA hardware encoder
video2x -i in.mkv -o out.mkv -p realesrgan -s 2 -c hevc_nvenc -e preset=p7 -e rc=constqp -e qp=18
```

Defaults when no quality option is given: CRF 17 for `libx264`, 18 for
`libx265`, 24 for `libsvtav1`.

Audio, subtitles, chapters, attachments and metadata are copied as they are.
MP4 cannot hold every subtitle format; use MKV as the output when the source
has SRT or ASS subtitles, or they are skipped with a warning.

Sources with more than 8 bits per sample stay that way with `libx265` and
other codecs that support it. H.264 output is 8-bit unless `--pix-fmt` says
otherwise, because few players decode 10-bit H.264.

## Timing

Source timestamps are kept, so variable frame rate video stays in sync with
its audio. `--recalculate-pts` replaces them with a constant frame rate.

## Decoding on the GPU

`-a <method>` decodes on the GPU: `d3d11va`, `d3d12va`, `dxva2`, `cuda`,
`vulkan` on Windows; `vaapi`, `vdpau`, `cuda`, `vulkan` on Linux. The model is
almost always the slow part, so this rarely changes the speed.

## Choosing the GPU

`video2x --list-devices` prints the Vulkan devices; `-d <index>` picks one.
The same index selects the GPU for the ONNX processors.

## While it runs

- Space pauses and resumes.
- `q` stops after the current frames and leaves a playable file.
- Ctrl+C does the same; a second Ctrl+C ends the program at once.

`-b` (benchmark) processes without writing a file and prints the speed.

## Exit codes

0 on success, 1 on an error, 2 when stopped by the user, 130 when forced to
end by a second Ctrl+C.
