# Using the programs

## The window: `video2x-gui`

![The Video2X window](images/gui.png)

1. Choose a video with Browse, or drop one on the window.
2. Pick what to do. The line below each choice says what it is good at. The
   SeedVR2 choice needs a one-time download of 9.8 GB first: the window says
   so when it is missing, starts on Real-ESRGAN, and has a **Download** button
   below the SeedVR2 choice. The download shows its progress, can be stopped,
   and continues where it ended when it is started again; the other modes
   keep working meanwhile. See [models.md](models.md).
3. Pick the size: a height (the width keeps the source's shape) or a factor.
   The resulting size is shown beside it. With SeedVR2, **Restore** below it
   can make large outputs several times faster: the model works at 1080p or
   720p and the picture is enlarged from there. See
   [models.md](models.md#large-outputs-restore-smaller-then-enlarge).
4. Press Start. Pause, Resume and Stop work while it runs; a stopped file
   plays normally up to where it got.
5. To go on with a video that was stopped, or cut off by a crash or a power
   cut, press Start again with the same choices. The window offers **Resume**,
   which continues where the file ends, and **Start over**. See
   [Continuing an interrupted run](#continuing-an-interrupted-run).

The result is saved beside the input as `<name>_<what>.mkv` unless you choose
another place. MKV is the default because it holds every audio and subtitle
format the input may have. "Log" at the right shows what the program is doing,
including the equivalent `video2x` command line.

Closing the window while a video is being processed stops it first, so the
file stays playable; a running download is stopped the same way and keeps what
has arrived. Closing a second time ends the program at once.

For scripts and documentation, the window takes a few options:
`video2x-gui [video] [--start] [--screenshot <file.png> [--screenshot-after <seconds>]]`.
`--start` begins at once with the default choices; `--screenshot` saves a
picture of the window and closes it.

## The command line: `video2x`

```
video2x -i <input> -o <output> -p <processor> [options]
```

`video2x --help` lists every option. The common cases:

```
# Animation, 4x
video2x -i input.mp4 -o output.mp4 -p realesrgan -s 4 --realesrgan-model realesr-animevideov3

# Real-world footage to 1080p with SeedVR2 (the first line is needed once)
video2x --download seedvr2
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

## Continuing an interrupted run

Long jobs get interrupted. Run the same command again with `--resume` (in the
window: Start, then Resume) and the work goes on where the output file ends:

```
video2x -i input.mp4 -o output.mkv -p seedvr2 -h 1080 --resume
```

The frames already in the file are copied over as they are, without encoding
them again, and the input is only decoded up to that point, which takes
seconds to a few minutes. The finished file has the same frames and
timestamps as an uninterrupted run. With SeedVR2 the first frames after the
join are cross-faded with the old ones, as they are between two clips.

What to know:

- The input and the settings must be the same as before. A small file
  `<output>.v2x-resume` beside the output records them while a run is
  unfinished, and is removed when the run completes. With other settings
  `--resume` refuses instead of replacing hours of work; without `--resume`
  the output is replaced, as always.
- Everything a continued run needs is in those two files, so the program can
  be closed and the computer restarted in between. A run started in the
  window can be continued on the command line and the other way round: "Log"
  in the window shows the command line its choices stand for.
- The window does not keep its choices from one start to the next: set them
  as they were, with the same output file. If it then says the file is an
  unfinished run started with other choices, one of them differs. Press
  Cancel and correct it; Overwrite would replace the unfinished file.
- After a stop (Stop, `q`, Ctrl+C) every finished frame is in the file. After
  a crash or a power cut, the last frames the encoder was still holding are
  missing, up to about a hundred with `libx264`; they are done again.
- Use `.mkv` for long jobs. A Matroska file that was cut off can still be
  read; an MP4 file is only readable after a stop, so after a crash an `.mp4`
  job starts over.
- While a run is being continued the old file is kept as
  `<output>.v2x-part` until the new one is complete or stopped, so the disk
  needs room for the unfinished file twice.
- `--resume` on an output that is already complete leaves it alone and says so.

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
