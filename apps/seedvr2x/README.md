# seedvr2x

A [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) video upscaler for long runs: whole
episodes and films, on one GPU, as a job that stops and resumes. It takes one video file and
gives back its upscale as a lossless, correctly tagged master, or as a finished file with the
source's audio and subtitles. The same command upscales a still picture too ([a picture in, a
picture out](#a-picture-in-a-picture-out)).

> **Version 0.1.0.** [DESIGN.md](../../DESIGN.md) is the specification, and this README and the
> [manual](MANUAL.md) describe version 1 as it is built. What comes in later versions is listed
> under [Status](#status).

SeedVR2 is ByteDance Seed's one-step diffusion model for video restoration. seedvr2x runs
ByteDance's model code, as
[numz's ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)
modified it, and builds what surrounds the model for long runs: reading and writing video,
cutting it into pieces, fitting the GPU's memory: the parts where a long run is won or lost.

- **Shot by shot.** seedvr2x finds the cuts itself and upscales each shot on its own, from cut
  to cut. Nothing crosses a cut, and no batch boundary is left inside a shot: a long shot runs
  in overlapping windows, blended before the frames are rebuilt, which removes 80% of a
  boundary's jump without softening anything ([stitching.md](../../research/docs/stitching.md)).
- **A lossless master.** FFV1, 10-bit 4:2:0 by default, written from the model's float frames
  with no 8-bit step, tagged so that it looks like its source in any player, each frame with a
  checksum. seedvr2x has no encoder options: you compress the master your own way, afterwards,
  or during the run with your own command (`--segment-cmd`). Every master, finished file and
  picture carries seedvr2x's record: what made it (the version, the model files, the seed, the
  tiles) and a mark that it was made with a generative AI model, always written.
- **Colours corrected against the source.** The model shifts colours. seedvr2x's own
  correction, `split`, takes the source's coarse colour and brightness and keeps the model's
  detail: a lower colour error than numz's `lab` at every scale, and less flicker
  ([colour.md](../../research/docs/colour.md)).
- **It stops and resumes.** Every piece of work is saved as it is made. The same command
  resumes a stopped job, and the result is the uninterrupted run's, bit for bit. `--until 07:30`
  stops cleanly before a set time. Run once the job is finished, the same command says so at
  once and makes nothing.
- **It fits your GPU without tuning, and says how.** A planner sizes the work from the memory
  free on the card: how many frames the model takes at once, how much of the model waits in
  system memory, how the picture is tiled. Every run prints its plan, a line per choice with
  its reason and the option that changes it, then each unit's time left. It is developed on a
  96 GB card, and its plans ran on that card held to every size from 8 to 96 GB, alone and
  beside a desktop, and on an RTX 5090 under WSL2 from 8 GB to its whole 32 driving a desktop,
  every step within the memory its plan gave it.
- **Crisper frames, for more GPU time.** The model rebuilds the last frame of every 4 closest to
  the original, the 3 before it further from it, with doubled lines on fast motion, so at the
  default, `--quality standard`, one frame in four looks sharper and edges pulse, most on line
  art, dark scenes and motion. `--quality enhanced` or `maximum` runs each shot 2 or 4 times,
  shifted a frame each time, and keeps each frame from its best run: with `maximum`, every frame
  from a run where it is rebuilt closest to the original
  ([the manual](MANUAL.md#several-runs-of-a-shot---quality) shows it). Where fast animation
  still ghosts, `--quality deghost` upscales each frame on its own, at about twice `standard`'s
  time; a level can be marked shot by shot in the cut list.
- **It refuses what it can't do right.** Version 1 is for SDR, progressive, constant-frame-rate
  sources. An HDR, interlaced or variable-frame-rate file is refused with a message that says
  why, and the manual says what to do with each.

The output looks redrawn, not merely enlarged: crisper lines and text, cleaner colours than a
plain upscale, the source's style kept. The [manual](MANUAL.md#what-the-model-does-to-a-picture)
says what that means on live action and at 4K, with the measurements.

## Two workflows

Both start from the source, one video file, and differ only at the end.

- **The regular workflow: a file in, a finished file out.** seedvr2x finds the cuts, upscales,
  and assembles one file with the source's audio, subtitles and chapters. ffmpeg is the only
  other tool. The video is lossless unless you give `--segment-cmd` your own encoder's command.
- **The [sptenc](https://github.com/hekmon/sptenc) workflow: the source in, a directory of
  segments out.** sptenc, by seedvr2x's author, encodes a film shot by shot. The segments are
  lossless masters, cut where the shots are, for `sptenc encode`, which encodes them as they
  are and takes the audio and subtitles back from the source. It stays lossless up to
  sptenc's encode, and takes the disk space that goes with it. seedvr2x never requires sptenc.

## Requirements

- **Linux or Windows**, on x86-64: Linux, WSL2 included ([under WSL2](MANUAL.md#under-wsl2)),
  and Windows itself, which upscales pictures and videos from the command line as Linux does,
  stopped and resumed alike, with what differs there said in the manual
  ([on Windows itself](MANUAL.md#on-windows-itself)). macOS, on Apple's M chips, comes with
  version 0.2.0.
- **An NVIDIA driver of the 580 series or later** (580.65.06 on Linux; under WSL2, the
  Windows driver), which PyTorch's CUDA 13.0 build needs, and a card that CUDA 13 supports:
  NVIDIA's release notes list them. seedvr2x refuses, before it downloads or reads a model file,
  a machine with no CUDA device and a card its torch carries no code for (a Pascal or Volta card
  with the torch it ships, built for compute capabilities 7.5 to 12.0 with no PTX), naming the
  card and the build.
- **A CUDA GPU**: one NVIDIA card per job. What counts is the memory free at the start, not the
  card's size: at least 6.58 GiB for a 1080p output and 11.64 GiB for 4K on a Linux card nothing
  else uses, and 6.08 and 14.83 GiB on a run held to the card, [under
  WSL2](MANUAL.md#under-wsl2) or beside a desktop on Linux, which leaves each step a reserve of
  its own; more gives longer windows and fewer swapped blocks
  ([the plan](MANUAL.md#the-plan)). Measured, 1080p ran on cards of 8 GB and up, alone, beside
  a desktop and under WSL2; 4K on 16 GB and up alone, and over 16 GB beside a desktop or under
  WSL2.
- **System memory**: the plans shown in the manual took 19 to 28 GiB: up to 15.8 GiB pinned for
  what leaves the card, 2.3–2.5 GiB for the process, and a tiled shot's scratch up to an
  allowance ([small cards](MANUAL.md#small-cards)). A host short of it gets a plan that fits,
  or a refusal naming what it needs.
- **ffmpeg and ffprobe 7.1 or later** on `PATH`, built with zscale (libzimg), idet and FFV1, for
  a video: seedvr2x checks the build at a video's start and refuses to run without them, saying
  what is missing. A picture needs neither. The builds of
  [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds) will do, and so will Ubuntu's
  ffmpeg package from 25.04 on (24.04's is 6.1). Why zscale and nothing else: [the
  manual](MANUAL.md#why-zscale-is-required).
- **[uv](https://docs.astral.sh/uv/)**, which installs Python 3.13 and the locked dependencies,
  PyTorch's CUDA 13.0 build among them.
- **Nothing to build.** The attention is PyTorch's own SDPA, installed with PyTorch. At SeedVR2's
  window lengths attention is 4 to 9% of the DiT's time, so no kernel can make the DiT faster
  than that: measured, SDPA, FlashAttention 2 and SageAttention 2 and 3 ran it in the same time
  within 1.5% ([the manual](MANUAL.md#attention)).
- **Disk space**: 17 GB for the model files, downloaded once, and room for the output. A
  lossless master takes about 100–135 GiB per hour of 1080p, and four times that at 4K; a
  finished file needs about twice that while it is assembled, beside it. `--plan` and every run
  say how much the job will take against the disk's free space ([disk use](MANUAL.md#disk-use)).

## Install

```
git clone https://github.com/hekmon/seedvr2x.git
cd seedvr2x/apps/seedvr2x
uv sync
uv run seedvr2x --version
```

`uv run seedvr2x` runs it from that directory. From anywhere else, name the project:
`uv run --project /path/to/seedvr2x/apps/seedvr2x seedvr2x …`.

## Quick start

`uv run seedvr2x --help` lists every option; the [manual](MANUAL.md#options) explains them.

### A file in, a finished file out

```
uv run seedvr2x film.mkv -o film.1080p.mkv
```

The output's short side is 1080 pixels by default (`--resolution`), with square pixels at the
source's display aspect: a 1080p source comes out at its own size, redrawn rather than
enlarged ([colour and shape](MANUAL.md#colour-and-shape-of-the-output)). The first run downloads
the model files (17 GB). Then:

1. The source's other streams (audio, subtitles, a cover) are copied once, ahead, so that one the
   finished file can't take is found at once rather than after the night's work. A first pass
   then decodes the whole source: it counts the frames, checks the frame rate against them, and
   finds the cuts. It takes minutes, up to an hour for a long 4K film; the upscale takes hours
   or days.
2. The plan is made and printed, a line per choice, the disk the job will take among them; the
   models load; a calibration, about a minute at 1080p and two and a half at 4K, measures the
   job's own steps. From then on each line says the time left and when the job should end
   ([reading a run](MANUAL.md#reading-a-run)). The log goes to the terminal (standard error)
   only: keep it with `2>&1 | tee -a film.log`.
3. Each shot is upscaled, and its frames are written as they come out.
4. The pieces are joined into `film.1080p.mkv`, with the source's other streams, and checked
   before it is put in place. Until then the job waits in `film.1080p.mkv.work`.

To get a compressed file instead of a lossless one, give your encoder's command. It runs once
per piece of the output, reads it lossless on its standard input, and writes the file seedvr2x
names:

```
uv run seedvr2x film.mkv -o film.1080p.mkv --segment-cmd 'ffmpeg -i - -c:v libx265 -crf 16 {out}'
```

To run a job night after night, stop it at a set time, and run the same command again the next
evening; stopped by the clock, it exits with 75:

```
uv run seedvr2x film.mkv -o film.1080p.mkv --until 07:30
```

Exit status 0 means finished. Run again then, the same command says
`film.1080p.mkv: finished already` within seconds and makes nothing: the job's record stays
beside the file, `film.1080p.mkv.manifest.json`, and another job to that name is refused.

For crisper frames at 4 times the GPU time, `--quality maximum`; `enhanced` takes twice the
time. On a long job, `--compile` saves about a tenth of the GPU time, for minutes of
compilation at each start: a short job loses ([the manual](MANUAL.md#compiling-the-vae---compile)
says where the line falls).

For animation, try short clips of the source first (a dark gradient, a fast scene, a held scene
with fine details): `--quality maximum` where the picture is clean; `--deband` where gradients
come out in terraces; `deghost` where fast scenes still ghost, each frame upscaled on its own at
about twice `standard`'s time, its fine details that hold still free to change from frame to
frame ([the manual's animation](MANUAL.md#animation) says why and how). `--quality` is the level
of every shot the cut list doesn't mark: a level's name at the end of a cut's line runs that shot
at that level, so that one job takes `deghost` for the fast scenes alone and `maximum` for the
rest ([the manual](MANUAL.md#a-level-per-shot-marked-in-the-cut-list)). seedvr2x marks no shot by
itself: your eyes choose, on the clips, and a very short shot the detector missed takes a cut
added to the list by hand.

A source whose smooth gradients come in fine steps, most often dark shaded animation and
near-black haze, can come out with those steps drawn as contour lines across the sky or the
shadows: the steps of an 8-bit source, invisible there, are what the model sharpens.
`--deband` smooths them first, with ffmpeg's deband (thresholds 0.012, no blur) at 16 bits on
every frame the job reads, at any `--quality`; the shots are still found on the source as it is
([the manual](MANUAL.md#banded-sources---deband)). It costs some precision of the lines on
animation and detail on live action, so it is never on by default: advised for animation, once a
short clip shows terraces without it. It is a setting of the job, which a resume repeats; a
picture refuses it.

Ctrl-C, once, also stops cleanly: it finishes the piece of work in progress first. The same
command resumes.

### When a resume is refused: `--accept-env-change`

A resume promises the uninterrupted run's output, bit for bit. So the same command refuses to
go on when something that changes bits has changed since the job began, and says what. Two
such refusals name `--accept-env-change` as a way out:

```
uv run seedvr2x film.mkv -o film.1080p.mkv --accept-env-change
```

- **The environment changed:** another GPU, another PyTorch, CUDA or ffmpeg, an upgraded
  package. The NVIDIA driver isn't compared: updating it is no change. Without the flag, a job
  of tens of GPU hours would be lost to an upgrade or to a new card.
- **The card no longer has the memory the job's plan took,** another program holding part of
  it. The job's windows and tiles, which its record keeps so that its output stays the same,
  no longer fit. The refusal says the job is kept, what it lacks, and the ways out: quit what
  holds the card ([GPU memory](MANUAL.md#what-else-holds-the-card)) and run the same command,
  the output kept bit for bit; or the flag, by which the rest of the job is planned again for
  the memory free now, with shorter windows or smaller tiles, or on another card with more of
  it.

With the flag, what was made is kept, and the change is written in the job's record: what changed,
when, and how much was made before it. It is needed once: from there the new environment, or the new
windows and tiles, are the job's own, so a nightly script shouldn't pass it every night. What it
gives up: from there the frames are not the uninterrupted run's, as another card's aren't, unless
only the memory changed and no window or tile that a run takes moved (the warning then says nothing
of a drift). The upscale is as correct; with smaller tiles the colour drifts slightly, which the
colour correction mostly removes. A shot keeps its encode, and its windows where all were done;
windows begun under a cap that no longer fits are made again from the shot's first. Where the frames
changed, nobody, the same command included, can make that output again bit for bit, and
`seedvr2x verify` checks that the files are as written, not that they equal another run.

It is not the default because the bit-for-bit promise is the point of a resume: leave it off
where an output must be made again exactly, and prefer freeing the card's memory when that is
possible. It doesn't cover seedvr2x itself: another version of its code is another job, refused
with or without the flag, so update seedvr2x between jobs, or finish a job with the commit it
began with (`git rev-parse HEAD` before it, `git checkout` and `uv sync` after an update). A
finished job needs no flag: run in another environment, it says the difference and makes nothing
(a file's job with only its assembly left isn't finished yet, and needs it under another PyTorch
or ffmpeg). The manual has the details ([resume](MANUAL.md#--accept-env-change)).

### The source in, a directory of segments out, for sptenc

```
uv run seedvr2x film.mkv -o film.segments
uv run seedvr2x verify film.segments && sptenc encode film.segments film.1080p.mkv -f film.mkv
```

Any `-o` that isn't a video file's name is a directory (`.mp4`, `.mov` and the like are refused,
and so are `.png` and `.webp`, a picture's outputs): it gets the output segments, FFV1 masters
of 5 seconds or more each (`--min-segment`), their checksums, and `manifest.json`, the job's
record. `seedvr2x verify` decodes every frame and checks it against its checksum before sptenc
trusts the directory.

### A picture in, a picture out

```
uv run seedvr2x photo.jpg --resolution 2160 -o photo.2160p.png
```

The same command upscales a still picture, told by its content, never by its name: PNG, JPEG,
WebP, TIFF, BMP or a GIF of one frame. It goes through the same models, tiling and colour
correction, needs no ffmpeg and makes no job: no work directory, nothing to resume. `-o` is a
new `.png` file, 16 bits, all the model made (`--format png8` for 8 bits), or a new `.webp`
file, lossless, 8 bits; nothing is replaced. The output is turned upright and keeps the source's
colour profile and tags, and nothing else of its metadata but seedvr2x's record. `--resolution`
is the short side, 1080 by default as for a video: where that makes the output smaller than its
source, a line says so and names the size that keeps it. `--plan` alone, with no file (`-o`
still given), says the picture's plan on your card and stops, loading nothing. The options a
picture has no use for (`--quality`, `--cuts`, `--segment-cmd`, `--until` and the like) are
refused, saying why ([the manual](MANUAL.md#still-pictures)). Many pictures go to the [image
server](../imgserver/README.md), which loads the models once.

### Looking before running

```
uv run seedvr2x film.mkv -o film.segments --plan film.cuts.txt
```

`--plan` stops before the upscale. It prints what the job would be on your card, a line per
choice, and how long it would take; on an RTX 5090, for a 4.4-minute short to 1080p:

```
05:37:34 plan: windows: 19 latents at most (73 frames), the longest the budget holds: 40 of 62 shots in one window, 60 joins; a longer window, fewer joins; --window N caps them
05:37:34 plan: blocks swapped: 35 of the DiT's 36, the fewest that hold the window: slower, not worse; --swap-blocks N
05:37:34 plan: decode: tiles of 1088 px overlapping by 64, 2 across, 2 down, the whole frame not fitting the budget, the largest that do, up to 2048 px: a slight colour drift, which split corrects; --decode-tile PX
05:40:01 time: about 1 h 31 min on this GPU as it runs now: 21 min 19 s for 62 encodes, 18 min 44 s for 122 windows, 51 min 22 s for the decode and write of 24 segments
05:40:01 time at each --quality: standard about 1 h 31 min (this job's), enhanced about 3 h 1 min, maximum about 6 h 0 min
```

It also writes the cuts it found to `film.cuts.txt`, the doubtful ones commented, for you to
[check and edit](MANUAL.md#how-shots-are-found), with two playlists to check them in VLC. The
same command without `--plan` then runs the job as planned, with no second first pass; with
`--cuts film.cuts.txt`, it runs with your cuts. The manual reads a whole run line by line
([reading a run](MANUAL.md#reading-a-run)).

## Model files

seedvr2x's model files come from its own Hugging Face repository,
[hekmon/seedvr2x](https://huggingface.co/hekmon/seedvr2x), at a revision pinned in the code.
They are ByteDance's SeedVR2 weights and TransNetV2's, each converted by a script of
[../../models/](../../models/) that pins its inputs and checks its output: unofficial conversions,
neither ByteDance's files nor TransNetV2's authors'.

A run downloads only the files it uses, one by one, never the repository whole (122 GB):

| File | Size | Downloaded |
|---|---|---|
| `seedvr2x_ema_7b_sharp_fp16.safetensors` | 16.5 GB | by default: the sharp 7B, the model that upscales |
| `seedvr2x_ema_7b_fp16.safetensors` | 16.5 GB | only with `--dit-model seedvr2x_ema_7b_fp16.safetensors`: the regular 7B |
| `seedvr2x_ema_7b_sharp_int8_convrot.safetensors` | 8.3 GB | only with `--dit-model seedvr2x_ema_7b_sharp_int8_convrot.safetensors`: the sharp 7B in int8 |
| `seedvr2x_ema_7b_int8_convrot.safetensors` | 8.3 GB | only with `--dit-model seedvr2x_ema_7b_int8_convrot.safetensors`: the regular 7B in int8 |
| `seedvr2x_ema_7b_sharp_dyn.gguf` | 4.8 GB | only with `--dit-model seedvr2x_ema_7b_sharp_dyn.gguf`: the sharp 7B in the dynamic GGUF |
| `seedvr2x_ema_7b_dyn.gguf` | 4.8 GB | only with `--dit-model seedvr2x_ema_7b_dyn.gguf`: the regular 7B in the dynamic GGUF |
| `seedvr2x_ema_vae_fp16.safetensors` | 0.5 GB | always: the VAE, which turns frames into the model's input and back |
| `transnetv2.safetensors` | 30 MB | unless `--cuts` gives the cuts, and never for a picture: the shot detector |

- **Where they go.** Into Hugging Face's cache, each file once: `~/.cache/huggingface/hub`, or
  `$HF_HOME/hub`, or the directory `HF_HUB_CACHE` names, to put it on another disk. The log
  names it. Before a download, the free space of its disk is checked against every file left
  to download, so that a run short of room is refused before its first 16.5 GB.
- **Checked as they load.** Each of seedvr2x's files is checked by its pinned size before it
  loads, and by its SHA-256 as it loads: the load reads the file once, hashing every byte as it
  goes, so a version of seedvr2x always runs the same bytes and no file is read twice. A file of
  another size is refused at once, one of other bytes at the end of its load, before any shot or
  picture is upscaled, with both sizes or both hashes and how to fetch it again; seedvr2x never
  deletes a model file. A job that resumes knows its files by the size and modification time its
  record holds, and reads an unchanged one only in its load.
- **Offline.** `HF_HUB_OFFLINE=1` keeps the network out: the files are taken from the cache.
  The same files downloaded another way, at another revision of the repository (`hf download`
  without `--revision`), are taken from the cache as they are.
- **A directory of your own.** `--model-dir DIR` reads the files from DIR instead, by name, and
  downloads nothing.
- **Nothing is sent.** The repository is public: no token is sent, even one you have stored.
  Hugging Face's telemetry is off: seedvr2x sets `HF_HUB_DISABLE_TELEMETRY=1` unless you have
  set it.
- **Recognised by content.** A model file is checked by its own tensors, not by its name.
  SeedVR2's 7B, sharp or regular, in float16, in seedvr2x's int8 files or in its dynamic GGUF
  files, is accepted; anything else is refused, saying what the file is.

### Which file to use

Version 0.1.0 runs the float16 files, the sharp 7B by default,
`seedvr2x_ema_7b_sharp_fp16.safetensors`, and takes the int8 files and the dynamic GGUF files
with `--dit-model`. Judged
by eye on 75 crops at 4K and 1080p, the sharp 7B was preferred to the regular 7B or no
different on 67 (preferred on 27, the regular 7B on 8), and it has the same memory and time
([the model](MANUAL.md#the-model)).

- **The int8 files,** `--dit-model seedvr2x_ema_7b_sharp_int8_convrot.safetensors` or
  `seedvr2x_ema_7b_int8_convrot.safetensors`: the same 7Bs in half the weights, 7.76 GiB in
  place of 15.35, multiplied in 8 bits. Measured on 2026-11-15 against the sharp 7B in float16
  at the same seed: 55.50 dB of PSNR-Y from its output at 1080p and 55.99 at 4K, closer than
  float16 itself at another seed (40.43 and 42.54); every int8 job ran where float16's did; and
  no faster: fewer blocks swapped, its windows 17 to 30% longer than float16's, its jobs 1.6 to
  5.5% longer under Linux's driver, none longer under WSL2's. The plan counts a window's memory
  as float16's, plus int8's buffers, on the side of too much. An int8 DiT is refused where
  PyTorch would compute its rotation, a float32 matrix product, in TF32, which would move its
  codes far beyond those figures: `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` in the environment, or a
  setting of PyTorch's turned on in the process; the refusal gives the way out, unset it or take
  the float16 file ([the manual](MANUAL.md#the-int8-files)).
- **The dynamic GGUF files,** `--dit-model seedvr2x_ema_7b_sharp_dyn.gguf` or
  `seedvr2x_ema_7b_dyn.gguf` (4.8 GB): the model card's 4 GB tier and the closest 4 GB file to
  float16 ([VALIDATION.md](../../models/VALIDATION.md)). A type per block matrix (Q3_K, Q4_K or
  Q5_K), the other tensors in float16. With every block swapped, the DiT's weights take about
  4.5 GiB of pinned system memory in place of float16's 15, and a swap moves under a third of
  float16's bytes. It saves no VRAM where the VAE's floor binds (an 8 GB card at 1080p).
  seedvr2x reads the file and dequantises each matrix on the card just before its multiply, with
  its own code, in float32, equal bit for bit to llama.cpp's own (its `gguf` package) on all 288
  block matrices of both files. Measured on the RTX 5090 at 1080p: the DiT 10 to 15% slower than
  in float16, the models' load half as long (read from a Windows drive under WSL2), and a
  window's memory float16's plus 0.07 GiB for the dequantisation.
- **Only an option.** The sharp 7B in float16 stays the default, and seedvr2x never changes the
  file by itself: where float16 is short of the card's or the host's memory, the plan names the
  smaller files, in a line and in the refusal's way out ([the manual](MANUAL.md#small-cards)).
- **Smaller files, already published.** The repository also holds fp8, NVFP4 and the other GGUF
  types of both 7Bs, each measured against the float16 model on video, as the int8 ones are;
  seedvr2x will run them with version 0.2.0 ([the roadmap](../../README.md#roadmap)). The
  [model card](https://huggingface.co/hekmon/seedvr2x) has their tables: what each gives up, its
  speed, its error per weight, and other repositories' files against seedvr2x's, with each
  file's SHA-256, origin and change. [FORMATS.md](../../models/FORMATS.md) holds the formats and
  [VALIDATION.md](../../models/VALIDATION.md) the runs.
- **Other repositories' files.** numz's float16 7B files hold the same values as seedvr2x's,
  only their header differs: version 1 runs them, given with `--model-dir` and `--dit-model`,
  the log saying such a file isn't one of the pinned ones and the job's record keeping its
  SHA-256. Comfy-Org's float16 7B is refused, for the text embeddings it holds beside the
  model's tensors.
- **No 3B,** now or later: neither 3B in float16 (6.8 GB) comes as close to the source as the
  sharp 7B's 4.8 GB dynamic GGUF ([VALIDATION.md](../../models/VALIDATION.md)).

## Documentation

- [MANUAL.md](MANUAL.md), for users: the terms in plain words, colour correction, the pipeline for
  SeedVR2 users coming from numz's CLI, how shots are found, what the model does to a picture,
  several runs of a shot (`--quality`), animation, the finished file, disk and memory, the refused
  sources and what to do with each, still pictures, resume and `--until`, integrity, a real run read
  line by line, and every option.
- [The image server's README](../imgserver/README.md): pictures over HTTP, the models loaded
  once and kept on the GPU, in a container.
- [The ComfyUI nodes' README](../comfyui/README.md): a picture, a batch or a video upscaled in
  ComfyUI, on the same library.
- [DESIGN.md](../../DESIGN.md): what is built and why, with the measurement behind each decision.
- [AGENTS.md](../../AGENTS.md): how to work on the code.
- [../../research/](../../research/): the measurements.

## Credits and licence

seedvr2x is under the Apache License 2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) and the library's
([core/NOTICE](../../core/NOTICE)) credit what it includes:

- **[SeedVR2](https://github.com/ByteDance-Seed/SeedVR)**, by ByteDance Seed (Apache-2.0): the
  model, its weights and its code, vendored in `core/seedvr2x/vendor/` as numz's copy of it
  (below).
- **[ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)**, by
  numz and its contributors (Apache-2.0): seedvr2x runs its code. The model layer is numz's copy
  of ByteDance's, taken at commit `4490bd1` and changed where seedvr2x needs it, each change
  marked under the file's original header; seedvr2x's VAE passes are adapted from numz's
  modified copies of SeedVR's, and its VAE tiling from numz's own. It was also the reference all
  of seedvr2x's measurements started from.
- **The shot detector, TransNetV2** (Tomáš Souček, MIT,
  [soCzech/TransNetV2](https://github.com/soCzech/TransNetV2)): its official PyTorch model,
  vendored unchanged in `core/seedvr2x/transnetv2/` with its licence, and its official weights
  converted to PyTorch by its own script, `transnetv2.safetensors` in seedvr2x's Hugging Face
  repository.
- **The colour correction's wavelet split** is StableSR's method, whose code is under a
  non-commercial licence: seedvr2x's is rewritten from the method, with none of that code.
- **The int8 linear's arithmetic**, comfy-kitchen's (Comfy Org, Apache-2.0,
  [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen), version 0.2.37): its
  rotation and the arithmetic of its int8 linear, written in PyTorch in `core/seedvr2x/int8.py`;
  no comfy-kitchen code runs in seedvr2x.
- **The GGUF reader and the dequantisation**, from GGUF's format and ggml's arithmetic
  (llama.cpp, by the ggml authors, MIT,
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)): written in PyTorch in
  `core/seedvr2x/gguf_file.py` and `core/seedvr2x/kquant.py`; no llama.cpp code runs in
  seedvr2x. Its `gguf` package is the tests' reference only.

The manual's example picture, [images/quality-teeth.png](images/quality-teeth.png), and the
front page's, [images/before-after.png](images/before-after.png), are made from frames of
[Sol Levante](https://opencontent.netflix.com/), Netflix and Production I.G, CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/): frames of the SDR UHD master, downscaled,
compressed and upscaled with seedvr2x to compare its `--quality` levels.

The model files are under the Apache License 2.0, as ByteDance's, and TransNetV2's under the MIT
License: the [model card](https://huggingface.co/hekmon/seedvr2x) and its notices say what each
file is made from, and what was changed.

## Status

Version 0.1.0 is version 1 of [DESIGN.md](../../DESIGN.md), built and held by the tests on an RTX
5090 and on two 96 GB cards one after the other: the first failed on 2026-10-23, its replacement in
from 2026-11-10, its references made again on it. Built: the first pass and its shot detector, the
pipeline per shot with its windows, `--quality` (`standard`, `enhanced`, `maximum` and `deghost`,
and a level marked shot by shot in the cut list), the colour correction, the memory planner with
BlockSwap and VAE tiling, the time estimates and `--until`, resume and `--accept-env-change`, the
lossless masters and their checksums, the finished file's assembly and its manifest beside it,
`--segment-cmd`, `--compile` (the VAE alone), `--deband` (a video's), `seedvr2x verify`, still
pictures (PNG or lossless WebP), the int8 and dynamic GGUF files of both 7Bs, and seedvr2x's record
in every output. The [image server](../imgserver/README.md) and the [ComfyUI
nodes](../comfyui/README.md) are built beside the command, on the same library.

What comes next: [the roadmap](../../README.md#roadmap).
