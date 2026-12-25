# seedvr2x design

> Status: **being built.** It holds the decisions taken and the questions still open, and the
> code follows it: milestones 1 to 7 and the I/O layer have passed, milestone 3's time
> estimates on an RTX 5090 (2026-10-30); the 96 GB card, back by 2026-11-10 with its
> references made again on 2026-11-10 and 11 (impl-box-1), measures them again before v0.1.0
> (see [Validation milestones](#validation-milestones)). Each decision links to the measurement it
> rests on in [research/](research/).

## Goal

A SeedVR2 video upscaler for **long runs** (whole episodes or films) that:
- produces a lossless, correctly tagged master that the next encoding step can trust
- looks redrawn, not merely enlarged: crisper lines and text, cleaner colours than a plain
  upscale, the source's style kept. The user's eyes judge the look. Full-reference metrics,
  which reward a copy of the ground truth's own blur and grain, guard against damage: colour
  drift, flicker, banding, artefacts
  ([colour.md](research/docs/colour.md#the-users-eyes)).
- has no visible seams inside a shot
- fits the GPU it runs on without the user tuning memory options. It is developed on a 96 GB
  card, but made for consumer cards of 16–32 GB as well, where the planner, BlockSwap and
  tiling carry the run:
  - At 1080p the planner gives a long shot windows of 26 latents at 16 GB, 41 at 24 and 58
    at 32 on a Linux card nothing else uses, BlockSwap moving 34 or 35 of the DiT's 36 blocks
    to the host for the room, and 20, 34 and 48 on a run held to the card beside a desktop
    (the planner on 2026-11-15, docs-5; see [Memory planner](#memory-planner)).
  - A 16 GB card can't hold the 7B fp16's weights (15.35 GiB) at all, and the 7B's smaller
    files lighten it, int8 and the dynamic GGUF from v0.1.0 (see [Weights](#weights)). A
    1080p job plans from 6.58 GiB of free VRAM, 6.08 beside a desktop, so that an 8 GB card
    runs it.
  - Below 48 GB, the 1080p VAE decode only fits tiled. At 4K, every card tiles the decode,
    the 96 GB one included, and that one's windows hold 44 latents.
  - 4K takes 11.64 GiB of free VRAM for the DiT's smallest window, every block swapped, and
    14.83 beside a desktop, and is refused under it. What counts is the memory free at the
    start, whatever the card: a 16 GB card runs it headless, and beside a desktop 4K takes a
    card over 16 GB, on Linux's driver and under WSL2.
  - 1080p ran on every size from 8 to 96 GB, headless, beside a desktop and under WSL2, and 4K
    from 16 GB headless and from 24 GB beside a desktop (see [To measure](#to-measure), The
    cards v0.1.0 is tested on).
  - These cards also compute more slowly (an RTX 5080 has 84 SMs, the 96 GB card 188), so a
    job lasts longer there, and resume and `--until` matter most.
- gives its best with little tuning (the user, 2026-11-09): few options, each a switch or a
  few named levels with an opinionated default that a measurement chose, never a filter's or
  a model's raw parameters; the users' documents say when to take each, and where seedvr2x
  can tell from the source, its plan says so, as the size line names the `--resolution` that
  keeps the source's size. Raw control stays with the tools around it: ffmpeg's filters
  before seedvr2x, `--segment-cmd` after.
- can be paused and resumed (run at night, give the computer back in the morning)

v1 is for SDR sources, made as perfect as they can be: the user's priority, SDR being what gets
upscaled today. HDR comes in a later version (see
[Not in the first version](#not-in-the-first-version)).

It replaces numz's orchestration and I/O (about 14.6k lines, where nearly all of the
[26 bugs](research/bugs/README.md) live). It keeps ByteDance's model code.

### Two kinds of users, both first-class
- **Standalone, the regular workflow:** a video file in, an upscaled file out, with ffmpeg as
  the only other tool. seedvr2x finds the cuts itself and assembles the finished file, the
  source's audio, subtitles and chapters included. File size matters here, hence
  `--segment-cmd` (see [Output](#output)).
- **With sptenc**, the first use case and the reason for this project. This is the manual
  workflow: the source in, a directory of segments out, then
  `sptenc encode <dir> <out> -f <source>`, which encodes the segments as they are and takes the
  audio and subtitles back from the source. It stays lossless up to sptenc's encode, and its
  users bring the disk space.
  - seedvr2x takes the source itself because shot detection is the biggest quality lever
    outside the model ([cuts.md](research/docs/cuts.md)). sptenc's split merges scenes
    shorter than 5 s into their neighbours, which suits encoding but hides real cuts inside its
    segments, and a cut the model doesn't see is its costliest error. seedvr2x keeps every cut
    for the model's shots and merges only its output segments, by sptenc's rule.
  - The source is seedvr2x's only input, in both workflows (the user's decision, 2026-10-05):
    a directory of segments from an outside splitter is no input (see [Input](#input)).

Both workflows start from the source and differ only at the end: seedvr2x's assembly, or
sptenc's encode.

sptenc shapes the interfaces (segment directories, cut lists, master formats), but seedvr2x
never requires it.

### Not in the first version
- AMD/ROCm (still images and the image server are in v0.1.0 since 2026-11-02:
  [Repository and apps](#repository-and-apps), step 3)
- macOS: v0.2.0, the version with every model file (the user: macOS and the files with it on
  2026-11-04). v0.1.0 runs on Linux, WSL2 included, and on Windows, with a card of its own
  memory (the user, 2026-11-17; Windows had been v0.2.0's since 2026-10-24, and the command
  has run natively there since 2026-11-09, impl-win-2 to 5); a machine whose CPU and GPU share
  one memory is v0.2.0's.
- A job's work directory away from its output file (the user asked, on 2026-10-24, for the
  scratch on one disk and the file on another): its masters live there, as large as the file.
- Machines whose CPU and GPU share one memory: NVIDIA's DGX Spark (128 GB for both) and its RTX
  Spark PCs (Windows on an ARM CPU, up to 128 GB; NVIDIA, Computex 2026), Apple's M chips. The
  planner counts the card's free memory and the host's as two pools, one there, and swaps blocks
  between them, a copy within the same memory there. They need a planner of one pool, nothing
  swapped or pinned, the model and the scratch drawing on it alike, and the stack built for an
  ARM CPU. Apple's M chips first, with macOS in v0.2.0 (the user, 2026-11-04; the larger base
  of users): they also need PyTorch's MPS backend in place of CUDA. Later, on a DGX Spark,
  which the user means to get (2026-10-29), and on the RTX Spark PCs (the user, 2026-11-02),
  which run Windows, both on the planner of one pool the M chips bring.
- Multi-GPU in one process. Separate processes, one per card, each taking its own shots of one
  job, come after v0.2.0 (the user, 2026-11-04), on one machine first, and are tested on a
  machine with several cards before they ship (see [Pause and resume](#pause-and-resume))
- Options that only work around numz's own design (see [Options](#options-kept-and-dropped))
- Models other than ByteDance's 7B and sharp 7B in fp16, their int8 files and their dynamic
  GGUF files (the model card's tiers; the GGUF for small cards, the user, 2026-11-04), built
  and tested before v0.1.0 is tagged. Phase 2, in v0.2.0 (the user, 2026-11-04), brings their
  other smaller files (fp8, Q8_0, Q4_K, NVFP4); no other model is planned (see
  [Weights](#weights))
- An output size whose smallest plan doesn't fit the VRAM free at the start, 4K under 11.64
  GiB free for one (14.83 beside a desktop): refused, naming the free VRAM it takes and the
  largest size that fits (see [Memory planner](#memory-planner))
- Variable frame rate sources: refused with a clear message, as sptenc does
- A frame rate above 1,000 fps (decided on 2026-10-12, built on 2026-10-29): every FFV1
  output is Matroska, whose millisecond can't tell two such frames apart. Written today,
  seedvr2x's own
  master at 2,000 fps is refused when read back, 15 of its 30 frames a whole frame off; 1,000
  fps itself holds. Refused once, before the first pass, whatever gives the rate the job would
  write at: the one declared, the one Matroska's frames are read at, or `--frame-rate`
  (2026-10-28), which is refused above it on the command line, before the file is read.
- Sources refused in v1, each with a clear message, every reason a source has given in one
  numbered refusal:
  - HDR: the PQ (`smpte2084`) and HLG (`arib-std-b67`) transfers. The model was trained on SDR
    video: what PQ-coded pixels passed through untouched would give is unmeasured, and HDR10's
    metadata (mastering display, MaxCLL) isn't carried. The message says how to get an SDR
    upscale: tone-map the source to SDR first, a grading choice for the user's own tools, as a
    gamut conversion is.
    - Dolby Vision is read through its base layer: accepted when that layer is SDR, refused
      otherwise, profile 5's included, which isn't viewable without Dolby's processing.
    - Read from the stream's tags and from the first decoded frame's, since a container can
      declare tags its bitstream contradicts; Dolby Vision from its configuration record.
      Dolby Vision metadata on the frames with no record leaves the base layer unknown: refused
      too, with the ways out (the original file, a remux to Matroska, or the metadata stripped
      from a base layer known to be SDR). Done on 2026-10-09: of 30 real files, 27 SDR ones
      accepted, 3 HDR films refused.
    - Only the first frame is read: a stream that turns to HDR later passes, which the user
      docs say.
    - The later version measures passthrough against tone mapping first (2 HDR clips at
      1080p, about 1 GPU hour) and carries HDR10's metadata.
  - a rotation or flip in the display matrix (phone and camera files). The decode passes
    `-noautorotate`, so nothing rotates behind seedvr2x's back. The likely later way is to
    process the frames as stored and carry the rotation to the output.
  - declared cropping (MP4 `clap`, Matroska `PixelCrop`), which ffmpeg applies on decode. The
    likely later way is to accept the cropped picture and size everything from it.
  - any pixel format outside the tested list. Accepted:
    - planar YUV 4:2:0, 4:2:2 and 4:4:4 at 8 to 16 bits
    - 4:1:1, 4:1:0 and 4:4:0 at 8 bits
    - `yuvj` 4:2:0, 4:2:2 and 4:4:4
    - planar RGB at 8 to 16 bits
    - 26 packed or semi-planar formats, repacked exactly

    Everything else is refused: alpha (dropping it changes the picture wherever it isn't
    opaque), palette, grey, XYZ, Bayer, float, 5-6-5 RGB, 4:4:0 above 8 bits,
    `yuvj440p`/`yuvj411p`.
  - matrices other than BT.709, BT.601 (`bt470bg`, `smpte170m`) and BT.2020 non-constant
    luminance. The constant-luminance ones and ICtCp need the transfer function, which seedvr2x
    never converts. FCC, SMPTE 240M and YCgCo are rare and would go untested.
  - RGB tagged limited range: rare, most likely a mis-tag, and either reading could be wrong
  - timestamps that jump: a step back of more than 0.1 s, or one forward of more than 10 s
    (ffmpeg's own bounds). The first pass keeps the source's timestamps, which the frame index
    needs, where ffmpeg would otherwise smooth such a jump over, as in joined MPEG-TS
    recordings. The message names the frame and both times, and ffmpeg's remux as the way out
    for the formats it corrects. Measured on 2026-10-21
    ([seeking.md](research/docs/seeking.md)): a joined transport stream keeps its jump under
    `-copyts` (995.96 s there), read as a 33-bit wrap, 2^33/90000 = 95,443.7 s later, where the
    later piece's timestamps are lower; remuxed to MKV with `-c copy`, it comes out continuous.
- Interlaced and telecined sources, in any version. Deinterlacing and inverse telecine are
  workflows of their own, with specialised tools and many ways to do them. Detection:
  - refused when the stream declares interlacing
  - a warning when ffmpeg's `idet`, run on every frame of the first pass, finds 10% of them or
    more combed (its multiple-frame detection) in a source not declared interlaced, as
    hard-telecined sources often are. Measured: at most 2.1% on 36 real progressive sources'
    first 6,000 frames and 0.09% over 7 whole films and episodes, against 88% on a telecined
    DVD (97% over the whole). Its counts go in the manifest, for information.
- Windows and macOS: Linux first, since inference is mostly a Linux world. Both come in
  v0.2.0, first-class (the user: Windows on 2026-10-24, macOS with it and both first-class on
  2026-11-04, ComfyUI's nodes needing them). Decided again on 2026-11-17 (the user): Windows,
  on a card of its own memory, is v0.1.0's with Linux, the command and the nodes stable there;
  what this file leaves to v0.2.0 on Windows itself (the share kept back for its desktop, a
  resume's early reading by NVML) is v0.1.0's now, settled or shipped as provisional and said
  so. Windows starts with an analysis of:
  - `torch.compile`'s Triton there: none in PyTorch's Windows build, so `--compile` is refused
    on Windows, saying why (built 2026-11-09, impl-win-2); FlashAttention 2 is gone since
    2026-11-08, SDPA, the one kernel, working everywhere
  - the driver spilling VRAM into system memory instead of failing (numz enforces the physical
    limit for this), which the planner must prevent. A Windows driver does it under WSL too,
    where seedvr2x runs today (see [Allocator](#allocator)), and Windows itself does it in
    the nodes' process: held to the card there too since 2026-11-08 (Allocator, Windows
    itself)

## Terms

- **Frame:** one picture of the video.
- **Latent:** the VAE's compressed form of frames. The first latent of a sequence holds 1
  frame and every next one holds 4, so a sequence of 4n + 1 frames makes n + 1 latents.
- **Shot:** the frames from one cut to the next. Nothing crosses a cut: each shot is encoded,
  upscaled and decoded on its own.
- **Window** (DiT window): a run of consecutive latents of one shot that the DiT processes in
  one pass.
  - A shot that fits is one window. A longer one is split into windows of balanced lengths that
    overlap by 2 latents (8 frames), and the overlapping latents are mixed before decoding, so
    the joins don't show.
  - The length comes from the GPU's memory, through the per-token model in
    [vram.md](research/docs/vram.md): 16 GiB of weights plus about 1 GiB per latent at
    1080p with the 7B fp16 model, and four times that per latent at 4K. With every block on
    the GPU and the VAE away, as the planner has it (see [Memory planner](#memory-planner)):
    - At 1080p: 6 latents (21 frames) on a 24 GB card, 14 (53 frames) on a 32 GB card, 76
      (301 frames) measured on the 96 GB card.
    - At 4K: 19 latents (73 frames) on a 96 GB card.
    - Swapped blocks give their memory to the window: with all 36 swapped, 20 latents (77
      frames) at 1080p on a 24 GB card, measured on an emulated one.
  - No cap goes under 5 latents: a window in the middle of a shot shares 2 latents with each
    neighbour and keeps at least one of its own. A shorter shot is one window of its length.
  - A window bounds the DiT only. The VAE's memory depends on the frame size, not on the
    window, since it streams in 4-frame slices (flat beyond ~9 frames). At 4K the untiled
    decode needs ≈ 134 GiB, so 4K needs tiled decoding, about 18 GiB with 1024-px tiles. The
    planner sizes the two separately: window length for the DiT, tile size for the VAE.
  - Not to be confused with the DiT's **attention windows**: the space-time tiles its
    attention works in inside one pass ([attention.md](research/docs/attention.md)), which
    `na.unconcat_coalesce` counts.
- **Output segment:** an output file. It holds one or more whole shots, at least 5 s long by
  sptenc's rule. It is the unit of output and of decode resume.
- **Unit:** a piece of saved work for resume: a shot's encode, a window, a segment's decode.

## Repository and apps

Decided with the user on 2026-11-01, before v0.1.0, while the repository's paths aren't public.
One library and thin apps, in the repository `hekmon/seedvr2x`:

```
seedvr2x/                the repository
  README.md              the front page, short, linking to the rest
  DESIGN.md AGENTS.md LICENSE NOTICE
  core/                  the library: import seedvr2x (distribution seedvr2x-core)
  apps/
    seedvr2x/            the seedvr2x command: video (long runs), still images, verify
    imgserver/           an HTTP server for images only
    comfyui/             ComfyUI's nodes
  research/  models/  upstream/
```

- **core/** is the library, a collection of bricks that can be assembled together; an **app**,
  one of many, is a pipeline that assembles them into a workflow, the value it brings the user
  (the user, 2026-11-02). The bricks, each one step of a SeedVR2 upscale: the model code and its
  loading, the model files' pull and check, the DiT's placement and BlockSwap, its sampling of
  latents, a VAE pass and its tiling, the VAE's compilation, the colour correction, and the
  memory model that says what each brick takes. The workflows are the apps': the CLI's for long
  videos (shots, segments, a job's plan, saving and resume), the image server's, ComfyUI's
  nodes. No workflow, nor any part of one, sits in the library: a part two apps would share is
  discussed when it appears. The first is the shot's pass, its windows and their plan, moved
  to the library for ComfyUI's nodes (the user, 2026-11-04; built that night, below). The
  library is not the CLI stripped of its command. It declares version ranges, not exact pins,
  so that it can run in another program's environment (ComfyUI's, with its own torch).
- **Each app is its own uv project, with its own lock**, `core/` by path, so that an app's
  environment changes for its own reasons only. The CLI's is the one every job records and
  checks on a resume: no image server's dependency moves it. The exact pins held today
  (milestone 1 compares with numz's environment) are the CLI's. The library's tests run in the
  CLI's environment: the most complete app, with every dependency, and the one shipped. The
  image server's lock holds the same versions of what they share, a test checking it.
- **The CLI:** `seedvr2x` keeps its command and options. The same command upscales a still
  image (the user, 2026-11-02: no `seedvr2x image` subcommand),
  `seedvr2x photo.png --resolution 2160 -o photo.4k.png`, told from a video by its content,
  which the library's reader identifies, never by its name; the output's format from `-o`'s
  extension. It assembles the library's bricks: the same models, files, tiling and colour
  correction, none of the long-run machinery (shots, windows, segments, jobs, resume,
  calibration, masters). The options a still has no use for (`--cuts`, `--until`,
  `--segment-cmd`, `--quality`, `--compile`, ...) are refused on one, saying why, never
  ignored. What a still is, how it is read and written: [Still images](#still-images).
- **The image server, `apps/imgserver/`:** images only, hence its name (a "server" would promise
  every CLI feature over HTTP). Python, the models in its own process, loaded once and kept on
  the GPU. Its settings in the request's headers, the picture's bytes as the body both ways,
  the picture told by its content and the answer's format chosen by `Accept`. Linux first. Its
  pictures follow [Still images](#still-images)'s rules; its specification is
  [The image server](#the-image-server)'s. In v0.1.0 with the CLI's still images (the user,
  2026-11-02), built and measured with the rest, neither holding the release if it isn't
  ready with it.
- **ComfyUI's nodes, in v0.1.0 and in ComfyUI's registry with it** (the user: after v0.1.0
  on 2026-11-02, in it on 2026-11-03, published with v0.2.0 on 2026-11-04; in v0.1.0 on Linux
  and Windows on 2026-11-17, in the registry with v0.2.0 and macOS that morning and with
  v0.1.0 that evening: their GPU checks, video-3, and the user's runs from start to end in a
  ComfyUI on each, installed from the registry, are v0.1.0's). ComfyUI is where
  most users will meet seedvr2x first, on their own cards, small ones included: the nodes show
  what seedvr2x brings, and send users on to the CLI for the rest. Their specification began
  on 2026-11-04 (the user):
  - **Published with v0.1.0** (the plan of 2026-11-04 was v0.2.0, the version on several
    platforms; since 2026-11-17 the command runs on Windows too, and the nodes and their entry
    in ComfyUI's registry are v0.1.0's, on Linux and Windows). With seedvr2x's own placement
    (below), Windows and macOS are first-class for the nodes: the library runs right there, not
    only imports. Their design and code began in `apps/comfyui/`, installed by hand into a
    local ComfyUI for development (ComfyUI v0.44.0 under WSL2, the library installed editable
    in its environment; the user's ComfyUI Desktop on Windows is the user's side of the test).
  - **In ComfyUI's registry with v0.1.0** (the user, 2026-11-17 evening; the registry's
    specification: its `classifiers` help users find a node, and its documents don't say
    whether ComfyUI's Manager hides or refuses a node by them), on these conditions, each built
    and tested before the entry is published:
    - classifiers for Windows, Linux and NVIDIA's CUDA; macOS's with v0.2.0;
    - the nodes refuse by themselves wherever they can't run (macOS, an AMD or Intel card, no card,
      a CPU and GPU sharing one memory), in their words, before any download; built on 2026-12-09
      (impl-nodes-9): one check each node makes first, the Models node's before its download,
      refusing any system but Linux and Windows, a ROCm build of torch, ComfyUI on the CPU or on a
      device other than CUDA's, no CUDA device, a card whose memory is the system's (torch's
      `is_integrated`) and one without bfloat16 (by torch's check, which counts emulated bfloat16,
      so that a card older than Ampere passes and runs, unmeasured; decided with the user on
      2026-12-24, int8 being the fast path on RTX 20, see [Weights](#weights)), the machine read
      once a process and never asked of a card a CUDA error failed; a real card read as one they
      run on, on both cards and natively on Windows, on the night of 2026-12-09/10; and, decided on
      2026-12-15 (the user, from the registry-study's GPU night), a torch whose build carries no
      code for the card: Comfy Desktop offers its torches on CUDA 12.6 and 13.0, 2.9.1 to 2.11.0 on
      12.8 too, and on the RTX 5090
      torch 2.12.1+cu126 (built for compute capabilities 5.0 to 9.0) passed every other check, torch
      only warning, and its first kernel failed with "no kernel image is available for execution on
      the device"; the nodes compare the card's capability with torch's build list by NVIDIA's rules
      and refuse, naming the build, the card and torch built for a later CUDA (or an earlier one,
      for an older card) as the way out;
    - the install the registry runs, built and tested on fresh setups (ComfyUI Desktop, the
      portable build, Linux), never moves ComfyUI's own packages (the registry's standards:
      nothing installed by pip at run time, nothing done to other nodes);
    - ComfyUI's API: `comfy_api.latest` while they are built; published, the numbered version
      they were tested on, pinned (today v0_0_2, which ComfyUI's documents call "current (and
      first)" and say may change "without warning"; the stable one will be the version before
      the latest, none yet), `requires-comfyui` set to the versions tested, and a smoke test at
      each ComfyUI release;
    - the publisher account and its key are the user's.
    A baton of its own, after impl-anim-2.
    Published,
    they sit in this repository, where ComfyUI's own install (its Manager, its registry) finds
    them. Only the bare minimum ComfyUI needs to find, install and import them sits at the root,
    commented so: a `pyproject.toml` (the registry's entry), an `__init__.py`, a
    `requirements.txt` and a `.comfyignore`; the `__init__.py` puts `core/` on `sys.path` and
    imports the nodes from `apps/comfyui/`, where all their code is. Real files, not symbolic
    links, which Git on Windows checks out as text files.
  - **The registry's entry, decided on 2026-12-14** (the user, from the registry-study of that
    day; built the same day, CPU only):
    - **the library ships in the nodes' archive, never on PyPI**: the archive `comfy node pack`
      makes holds `core/seedvr2x/` beside `apps/comfyui/`, and the root's `__init__.py` puts
      `core/` first on `sys.path`; its import refuses where ComfyUI would name the folder's
      module `seedvr2x`, the library's own name, saying to rename the folder. The library's
      version is in its code (`seedvr2x.__version__`), which the nodes' record and the probe's
      fingerprint read: no distribution of it is installed there;
    - **the current stable ComfyUI alone**, `requires-comfyui = ">=0.48.2"`, the stable release
      of that day: an older ComfyUI is not refused by the nodes, only not offered them;
    - **any torch Comfy Desktop offers from 2.10 on**: the library's floor torch 2.10.0 and
      torchvision 0.25.0, the oldest of Desktop's torches its suites pass with on the processor
      (2.10.0, 2.11.0, 2.12.1 and 2.13.0, 2026-12-14); under 2.9.1 the sampler's noise
      (`randn_like` given a generator, sampling.py:81) fails, so the nodes refuse a torch below
      2.10 at their start, before any download, saying to choose 2.10 or later (Desktop offers
      2.9.1 to 2.13.0); a version that names no release is taken and said once;
    - **the install's rows** (`requirements.txt`): the library's packages that ComfyUI's own
      requirements lack, at the library's ranges (diffusers, omegaconf, rotary-embedding-torch,
      safetensors); ComfyUI's torch, torchvision, transformers, huggingface_hub, numpy, Pillow
      and einops never named. TorchCodec, the 16-bit PNG's decoder, is the library's extra
      `files`, which the command line and the image server take: its 0.16.0 doesn't load under
      torch 2.10.0, and the nodes read no file;
    - **`.comfyignore`** leaves the research, the models' tools, the upstream trees, the
      command line, the image server, the tests and the documents out, each entry anchored at
      the root: an unanchored `models/` also left `core/seedvr2x/vendor/models/` out, and the
      archive imported nothing;
    - **no `eval`**: the vendored configs' `${eval:...}` expressions, which numz registered as
      Python's `eval` under omegaconf, are computed by a resolver of literal arithmetic alone
      (`vendor/common/config.py`), the same configs on omegaconf 2.3.1 and 2.4.0; the registry's
      validation (comfy-cli 1.30.0) then passes with no warning;
    - published by hand, from a workflow run on demand (`.github/workflows/comfy-registry.yml`),
      with the user's key as a secret of the repository; the publisher's id set by the user.
    - **`comfy_api.v0_0_2` pinned** (2026-12-14): in the user's seedvr2x instance, ComfyUI
      0.45.4 and 0.48.2, every name the nodes import from it is `comfy_api.latest`'s own object
      (its `InputImpl` a namespace of its own giving latest's `VideoFromFile`), read at run time.
    - **Smoke test at the current stable** (2026-12-15): in that instance at ComfyUI 0.48.2, the
      registry's archive and the whole repository each import with no error on the CPU and
      register the seven nodes, the library their own `core/`.
    - **On a card under Desktop's torches** (2026-12-15, the RTX 5090, under WSL2 and natively): the
      nodes' GPU tests (the machine read, Upscale Video's file the library's pass on the card bit
      for bit) and the library's (`to_rgb` on the card, the loader with `HELD`, the rest of its `-m
      gpu`) pass under torch 2.10.0 to 2.13.0 on CUDA 13.0 and at the library's floors (Python 3.12,
      torch 2.10.0); under 2.10.0 and 2.11.0 on CUDA 12.8, the nodes' and `to_rgb`'s; natively under
      Windows at 2.12.1 (Desktop's default), the machine read and Upscale Video under torch's own
      allocator and under cudaMallocAsync, ComfyUI's default there. Under 2.12.1 on CUDA 12.6 the
      card was let through and its first kernel failed: refused since (above).
    - **The output follows the user's torch**: the regression's references hold for the command
      line's lock (torch 2.14.1) alone. At the library's floors every pinned case differs from them
      in every frame, and so does the lock with torch alone moved to 2.10.0, its figures the floors'
      frame for frame (diffusers 0.39 and the other floors moving nothing); 2.11.0, 2.12.1 and
      2.13.0 differ too, each with bits of its own. Under 2.10.0, 2.12.1 and 2.13.0 the output is
      57.9 to 58.2 dB of PSNR-Y from the references (worst frame 54.6 to 56.0; 45 frames of
      1280x720), 57.4 to 57.5 between two releases; another seed is 36 to 38 dB, a frame alone's
      encode tiles 40 to 45 (research/docs/frame-tiles.md). So the nodes are held to the library's
      pass under the torch they run on, never to the command line's frames, and no reference is made
      per torch.
    Left: the user's runs from the registry's install, once published (the release's order,
    below).
  - **The release's order** (the user, 2026-12-24): the GPU checks on the final code; the version
    0.1.0 in every place, one commit; a tag `v0.1.0-rc.1`, which runs the image's workflow alone
    (a pre-release: no `latest`), its image watched and made public; the tag `v0.1.0`; the
    registry's publish, by hand and last (a version published can't be changed); a run from the
    registry's install.
  - **ComfyUI runs SeedVR2 itself** since its v0.28.0 (July 2026, its pull request 14424): its
    own nodes, the 3B, the 7B and the sharp 7B in several precisions, int8 among them, on
    ComfyUI's model and memory management. numz's nodes load and place the models their own
    way, with a setting for each choice. Both were measured beside seedvr2x on the RTX 5090
    before the nodes were specified (comfy-study, 2026-11-04), smaller cards emulated: time,
    memory, what runs on which card, and the pictures for the eyes.
  - **seedvr2x's own loaders and placement**, reversing 2026-11-02's "ComfyUI's own model and
    memory management": on ComfyUI's, the nodes would be ComfyUI's own SeedVR2 again, and its
    partial loading knows none of the plan's windows, tiles and measured peaks. The nodes load
    the models with the library and place them by the plan for the card. Kept after
    comfy-study (the user, 2026-11-05): ComfyUI's dynamic VRAM streams the weights through the
    card as BlockSwap does (on 12 GB, every block swapped, seedvr2x's 4K picture took 12 s
    against 14 s on the whole card), and handing it the placement would lose the refusal
    before loading (ComfyUI's 7B clips on an 8 GB card died or crawled), the plan's bits, one
    code path with the CLI and the server, and the tuning shown to the user. Decided that day:
    - The weights stay in pinned host memory between runs, a choice of the loader node ("keep
      in RAM between runs": auto, on or off; off, the next run reads the files again). Auto,
      the default (the user, 2026-11-05, after an outside review): kept where they fit under
      ComfyUI's own cap on pinned memory for the platform (40% of the RAM on Windows in
      v0.44.0), the node saying which and why; a 32 GB machine running ComfyUI, a desktop and
      a browser would swap under 15.8 GiB kept. Registered with ComfyUI's model manager for
      that memory alone, a minimal `ModelPatcher`, the only way ComfyUI counts a node's memory
      and frees it by its "unload models". Under its dynamic VRAM, ComfyUI drops such an entry
      at nearly every load of its own models, and never for want of RAM, which it judges by
      its dynamic models alone (impl-nodes' reading of v0.44.0); posing as one would lean on
      comfy-aimdo's internals, so the registration stays plain and the cap is seedvr2x's guard.
    - On the card only while a node runs. The plan is made for the card as it would be with
      ComfyUI's models gone (its free memory and what ComfyUI says its own models hold), less
      the room it leaves the rest of the card: since 2026-11-08 ComfyUI's own reserve for the
      system too (its `--reserve-vram`, by default 0.68 GiB on a 32 GB card under Windows),
      decided that day as the larger of it and what a held run leaves the rest of the card
      (0.5 GiB, 3 where NVML can't read the card: [Allocator](#allocator)), not their sum, the
      two being one need, so that a small card gives up no more than one of them (built so the
      same day, impl-nodes-5: the card line names the room once, by what set it); and
      ComfyUI is asked to free only the room that plan needs (`free_memory`) and 0.25 GiB: its
      partial unload stops at the free memory asked and keeps a buffer of its own, and an exact
      ask left the card 0.04 to 0.11 GiB short (impl-nodes, 2026-11-05). Its models stay where
      both fit, and the output never depends on what else was loaded. No limit is set on torch
      in ComfyUI's process: it would hold ComfyUI's own nodes too, and under `cudaMallocAsync`
      it holds nothing ([Allocator](#allocator)). A long clip on a
      consumer card takes it whole; a picture, a short clip or a large card leave room. The
      card is freed when the node ends, on Cancel and on an error too. ComfyUI's nodes run one
      at a time, so nothing of ComfyUI's touches the card meanwhile (read in v0.44.0's
      executor, its `async` nodes included, before it is relied on); its Cancel is honoured
      after each tile, window and run, and its progress is said (below).
  - **Four nodes, and three that give the plan's settings** (the user, 2026-11-05):
    - seedvr2x Models: the DiT file by a name a user reads ("Sharp 7B, int8"), with its size
      and the model card's typical error (0.86% for int8), from Hugging Face's cache or a
      folder wired into its optional input (the model files, below); the RAM choice above.
      Since 2026-11-08 the one node of the models (the user: one node, one action, and one
      node for every download): it gives seedvr2x Cuts the shot detector's file too, and the
      card, once GPU selection chooses one, will be chosen on it alone and carried to Cuts and
      the upscale nodes. A change on it makes Cuts scan again, ComfyUI keying a node's cache by
      its ancestors' inputs: a few seconds, accepted. It reads no weights: an upscale node reads
      them when it runs, after its plan, which places them (two upscale nodes on one Models
      node share one read where the weights are kept in RAM; another DiT chosen frees the kept
      set before the new one is read), as both nodes' tooltips say since the user's third test
      (2026-11-08: plan only's "no model is loaded" read as the Models node's work undone). The
      read in seedvr2x Models was weighed that day and kept out: ComfyUI runs a cached node
      once, so the upscale nodes would read again wherever the kept weights are gone (keep in
      RAM off, ComfyUI's Unload models, another DiT between), plan only would read the files
      for nothing, and a plan refused for the input would come after the read.
    - seedvr2x Cuts: seedvr2x's shot detector on the clip's frames, detecting with a threshold,
      its file from seedvr2x Models' output (no mode and no folder of its own since 2026-11-08:
      a clip taken as one shot is Upscale Video's with no cut list wired); its cut list is
      wired to Upscale Video (a clip's fact, not a setting), and it says the cuts and the
      possible cuts (the user, 2026-11-05: a short
      clip of 3 or 4 shots is handled as the CLI handles a film), each with its probability in
      ComfyUI's console and their count on the node ("2 shots · 1 possible cut below 0.30"),
      its text output gone since 2026-11-08 (Progress, below); the cut list's own text, what
      ComfyUI's Preview as Text wired to it shows, is the cuts themselves, a line a cut ("Cut
      #1 - 0:00:01.440 (frame 36)"; the user, 2026-11-08: a readable cut list, not the
      console's text), the time the cut frame's at the clip's frame rate, in the command line's
      form (`shotcuts.timecode`, moved to the library), counted from the clip's first frame at
      a constant rate; a clip with no cut one line (built 2026-11-09, impl-nodes-7). The rate
      is the VIDEO's own since Cuts takes a VIDEO (2026-11-13, the VIDEO path below), its
      optional frame rate socket gone with the frames. No STRING output: the text shows in the
      user's own preview node, not in seedvr2x's status box. The frames are shrunk to the
      detector's 48×27 in torch (antialiased bicubic), with no ffmpeg: a file's read a few at a
      time through the library's conversion, their probabilities those of the same frames
      taken whole, bit for bit; Create Video's frames as ComfyUI holds them. Checked on
      ComfyUI's own frames before the node relied on them (impl-nodes,
      2026-11-06): on nine films of 240 frames, the study's own sources not at hand, the cuts
      and the possible cuts at 0.3 equal those of TransNetV2's own extraction, the largest
      difference in a probability 0.014, from the decode (ffmpeg's 8-bit RGB against
      ComfyUI's float frames), not the shrink; other thresholds untested. The drawing of the
      cuts from the probabilities moved from the CLI's `cuts.py` to the library
      (`shotcuts.py`).
    - seedvr2x Upscale Image, a batch of pictures each upscaled on its own, and seedvr2x
      Upscale Video, a clip's frames shot by shot, each in sliding windows, its cut list the
      first of its optional inputs since 2026-11-08 (unwired, the clip is one shot, said once
      in the console; its tooltip recommends seedvr2x Cuts, a clip with cuts upscaled as one
      shot having frames mixed across them; the user: no node to add for a one-shot clip, and
      no detection folded into the upscale), one plan for the shots, each shot seeded by the
      seed and its first frame
      as the CLI seeds it. Upscale Video's quality (standard, enhanced, maximum and, since
      2026-11-20, deghost) is the CLI's `--quality` (the user, 2026-11-06: quality isn't the
      CLI's alone): the model runs once, twice or 4 times over each shot, each frame kept from
      the run that rebuilds it best, at 2 or 4 times the time and the memory of the longest
      run's windows (decided on 2026-12-24: the plan counts each run's), each run writing only
      the frames it keeps into the clip's one output, or at deghost over each frame of a shot
      on its own, its plan a frame's
      ([Each frame on its own](#each-frame-on-its-own---quality-deghost)); none on Upscale
      Image, a picture being one frame in a latent of its own. The levels and their runs moved
      from the CLI to the library (`shotruns.py`). On
      the RTX 5090 a clip of three shots, and a 35-frame shot at maximum, gave the CLI's frames
      bit for bit (impl-nodes, 2026-11-06).
    - Each upscale node shows as widgets the choices a user keeps at their default: the
      output's resolution, the colour correction (a toggle, on `split`, off `none`), the seed
      (ComfyUI's own, fixed) and "plan only" (a Tuning node first specified would only have
      forwarded them; the attention kernel's widget went on 2026-11-08 with FlashAttention 2).
      The plan's numbers are optional inputs of
      seedvr2x's own types, with no widget: each pass's tile, the blocks swapped, a clip's
      window length (none at deghost, where a linked one is refused). Unconnected, the plan
      chooses, and its text says what it chose;
      connected, the value is pinned (the user's review of the nodes in ComfyUI Desktop,
      2026-11-05: an INT widget with a value standing for "auto" offered tiles of 64 px). A
      value node gives each, in the node library's `seedvr2x/plan settings`, with its range,
      its step and a description: seedvr2x Tile (512 to 2048 px by 64, or the whole image at
      once), seedvr2x Blocks Swapped (0 to 36), seedvr2x Window Length (in frames, 17 to 509
      by 4, the model's own steps), which ComfyUI offers first on a link released from the
      socket; an Int node still drives one through its widget's socket. A value off the grid
      is refused when it is queued, or, brought by a link, when the node runs. One pinned,
      the plan makes the others around it, as the CLI's pins do: that tuning is seedvr2x's
      first value, and every plan says it.
    - Every label, tooltip and line a node shows is in a ComfyUI user's words, with no word of
      the library's (pinned, latent, phase): the upscale nodes take `images`, then `models`,
      and give `images` (their `plan` output gone on 2026-11-08: it repeated the console),
      named in lowercase as ComfyUI's V3 nodes name theirs; the
      model file's tooltip says what its error per weight measures, and that it measures the
      file, not the picture.
    - The plan is made in the upscale node, at run time, where the input's size, the shots and
      the card are known. "Plan only", off by default, has the node make it and say it, loading
      nothing and reading no weight, and stops what follows it, as the CLI's `--plan` does: a
      button could not know the input's size before the nodes ahead of it have run. Each node
      says its plan in ComfyUI's console, whole: what each "auto" became and the host memory it
      counts (the input's frames, the output's, the weights kept) beside the card's, its first
      line the sizes with the upscale factor by the short sides since the user's third test
      ("320x240 to 1440x1080 (x4.5, resolution 1080)", to two decimals; the command line's lines
      of the output's size say it too, `frames.factor_said`). On the
      node, since 2026-11-08, a line of it under "plan only" ("plan: window 41 frames · decode
      1088 px · encode 1024 px" over "whole plan in the console"), and none otherwise.
    - Progress (the user, 2026-11-06): ComfyUI gives a node one bar, one text box replaced at
      each message, and one preview. The bar is the upscale's expected time, never a count by
      phase: its units are the plan's (each encode tile, DiT window and decode tile of every run
      and shot; at deghost a frame's, made again for each frame), weighted by their size, each
      kind's rate the card's measured figure (at deghost a picture's) until a unit of that kind
      is measured in the run, then the run's own, the rest spread again and the bar never going
      back. The text is a progress hint and never a log (the user,
      2026-11-08: ComfyUI squeezes the text box, a preview below it for one, and a longer text
      must then be scrolled): two lines at most, which ComfyUI's box always holds (it keeps 58
      px, frontend 1.57.6; two lines take 48). Line 1 is where the run is and what it does,
      never trimmed, a user wanting it whole widening the node (the user, the same day): the
      shot (several only), the run (several only) or at deghost the frame and its count, the
      unit and its count, then the action in it ("shot 2/4 · run 3/4 · window 2/3 · upscaling",
      "shot 2/4 · frame 12/118 · decoding", "tile 2/4 · decoding", "frames 60/118 · decoding";
      a phase in one piece the action alone). Line 2 is the global progress, the
      time, within 40 characters: "6 s elapsed · estimating time left" until a unit is
      measured, then "~38 min left"; a wait on the GPU past its bound keeps line 1 and puts
      "GPU not answering for 3 min" on line 2. The end, a refusal and the card's states are one
      line ("480 frames in 4 min 32 s"). Everything else goes to ComfyUI's console, one record
      a line, each beginning "[seedvr2x]" (the library's too, set in the nodes' process
      alone): the plan whole, the cuts, each refusal, each run's frames; the library's checks
      of the model files left out there unless ComfyUI's root logger is at DEBUG, its verbose
      mode, whatever its handlers' levels (decided on 2026-12-24: made DEBUG alone, they showed in
      a probe under a handler of no level), the Models node saying one line a file, and the
      command line's warnings of a driver that lends left out for the nodes' own line (WSL2's
      other one too since impl-fa2out), which says what seedvr2x does first, then why, NVIDIA's
      setting named as measured: on Windows a run's memory went past the card even with "Prefer
      No Sysmem Fallback", under WSL2 whatever the setting (the user's third test, 2026-11-08,
      the setting off: the line had read as a contradiction). Built so on 2026-11-08
      (impl-nodes-5, then impl-nodes-6 after the user's test), tests holding every form; a
      refusal keeps ComfyUI's error dialog, the node saying "refused: see the error", its type
      named there `seedvr2x.Refused` (ComfyUI names a custom node's module by its folder's path,
      which showed the user's own folder) and the models handle among its inputs saying whether
      a folder was given, never which (2026-11-09, impl-nodes-7; the traceback's file paths stay
      ComfyUI's own). The read into
      RAM goes on the same bar first, by bytes (the download on the Models node's own since
      2026-11-08), and
      the Cuts node's by the frames scanned, Cancel honoured between its batches. The preview
      is the newest frame the run keeps, at ComfyUI's preview size. Decided the same day and
      built on 2026-11-07 (impl-nodes' third pass): a later run names its own frames (run 3
      from the shot's third frame, "frames 123 to 240", in the console since 2026-11-08); the
      time is said each second between events too, so that a long window's text never stands
      still (a thread for the text
      alone, waiting on the event its stop sets, its sends queued by ComfyUI and never
      blocking, so that its join needs no time cap); and, once a unit's time is measured, the
      nodes name their units for the waits on the GPU ([Allocator](#allocator), the hang): a
      wait past its bound is said on the node ("GPU not answering for 3 min"), the way out in
      the console, and Cancel leaves such a wait. The release after a run that a Cancel or an
      error ended waits for the card's last
      work in the same poll, ComfyUI's Cancel its check (decided 2026-11-06: not a stream's
      query, which can't tell a slow card from a dead one), the node saying that it is
      freeing the card, waiting for the GPU's last work, and that Cancel again leaves the
      wait; a healthy card's release ends in a moment and the text before it comes back, and
      a release after a run that ended well checks nothing. A second Cancel leaves the wait
      and marks the card abandoned, whatever its bound, the user's repeated press deciding as
      a repeated signal does in the CLI; models not kept wait for the card in the same poll
      (`model.synchronize`, the library's brick: no release of their own until a second app
      needs one) before they are freed, and stay held while the card is marked. The mark is
      per card, and one the card itself clears (decided on 2026-11-07, since a second Cancel
      pressed in impatience on a healthy card would otherwise cost a restart; built on
      2026-11-08, impl-stop-2): the work the release left, or a wait in the run that Cancel
      left, is kept as its streams' events (`waiting.expect`, `pend`), and the next run's
      start asks them, without waiting, whether it has finished (`waiting.settle`, a query
      alone). Finished, the release is completed then, in the same poll and Cancel check (the
      models held freed), the mark cleared and the run goes on; not finished, the run is
      refused with nothing read, saying that the card is still busy with an earlier run's
      last work, to wait and run again, or to restart ComfyUI if it doesn't finish. The Cuts
      node settles and refuses the same way (decided on 2026-11-22, built on 2026-12-09 by
      impl-nodes-9: Allocator, A stall at `deghost`). A Cancel
      during that release keeps the mark; a release on that card whose waits all completed,
      or a new process, clears it too. A card a CUDA error failed is never asked and never
      cleared: ComfyUI is restarted ([Allocator](#allocator), Windows itself). While one card
      is marked, runs are refused on every card, until GPU selection places runs on other
      cards: then by card. Settling is the nodes' alone: the CLI's and the server's processes
      end on a repeated stop, and a new process starts with no mark. README's Limits say so.
      The nodes' texts for all this became one line each on 2026-11-08 (impl-nodes-5):
      "freeing the GPU… Cancel again to leave", "GPU busy: run again or restart ComfyUI",
      "GPU failed: restart ComfyUI", their sentences in the console and ComfyUI's error.
    - A clip was whole in RAM until the VIDEO path (below): the plan counted its frames in host
      memory and refused past it, saying first what the CLI does instead: it streams the clip
      from its file, shot by shot, never holding it whole, so that a clip of any length fits,
      resumes after a stop and writes lossless masters (the user, 2026-11-08: the refusal named
      the CLI without the one feature that fixes it; and no "film" in a user's text, a 4K clip
      of 360 frames taking 33.4 GiB of output already: built 2026-11-09, impl-nodes-7). Since
      2026-11-13 the nodes read a VIDEO from its file shot by shot and write the result as it
      comes, their RAM the same whatever the length; Create Video's frames are still taken
      whole, under that refusal; nothing resumes. ComfyUI's console says the CLI once, when the
      nodes load, by its place beside the nodes (the user, 2026-11-05: the repository that
      brings the nodes brings it), with what it adds to a long run (a resume after a stop, a
      stop at a time of day, its own read of the source, a command on each segment, lossless
      masters); never at each run. The nodes' README opens with it.
    - A path through ComfyUI's VIDEO, studied on 2026-11-12 on the user's question
      (impl-videostudy: ComfyUI 0.45.3 read, PyAV 19.0.2 measured). Load Video gives a file's
      path and decodes nothing until a node asks for the frames, which then come whole; Save
      Video, given a VIDEO backed by a file, copies its streams with no decode into the file's
      own container, or re-encodes it a frame at a time, by default to an 8 or 10-bit H.264
      MP4: a node that returns a VIDEO of its own file holds no clip whole. PyAV writes FFV1 a
      batch at a time into one open file, 16-bit 4:4:4 YCbCr or RGB, a 16-bit RGB file read
      back bit for bit. Save Video's MP4 codes a 16-bit RGB master as BT.601 and leaves it
      untagged or mislabelled, where a 16-bit 4:4:4 YCbCr master tagged BT.709 limited comes
      out right. The source's audio packets, copied into that file as they are, decode to the
      source's own samples bit for bit, Matroska rounding their times to the millisecond (the
      study's count of 448 samples short was its test tone's, never wholly encoded). PyAV's
      FFmpeg has no zscale, and ComfyUI's own decode reads an untagged source as BT.601
      whatever its size, its limited white at 0.996. A 10 s clip from 1080p to 4K would hold
      about 2 GiB of frames, against 44.4 GiB today, with the tiled pass's scratch, the colour
      reference and the runs' frames in files as the command line keeps them; its master would
      take about 7.3 GiB of ComfyUI's temp folder, which ComfyUI empties only as it starts and
      ends. Decided on 2026-11-13, for the nodes' next pass: Upscale Video takes a VIDEO and
      gives a VIDEO backed by a lossless file of its own (FFV1, 16-bit 4:4:4 YCbCr tagged
      BT.709 limited, in Matroska, in ComfyUI's temp folder), written shot by shot; the source
      read shot by shot from its file and converted by the command line's rules (its matrix
      guess, the exact range, the bilinear chroma), in torch where zscale is not to be had,
      held to the command line's frames; the source's other streams copied packet for packet,
      as the command line's assembly copies them (Output); seedvr2x Cuts reading a VIDEO the
      same way. A VIDEO with no file of its own (Create Video's, a concatenation) is taken
      whole, as frames are today, under the same RAM plan. Upscale Video takes and gives a
      VIDEO alone, with no input or output of frames (the user, the same day): a generation's
      frames enter through Create Video and leave through Get Video Components. Its file
      carries seedvr2x's record, as every output does (The record in each output). Built on
      2026-11-13 in two halves, the first by impl-video-1:
      - the conversion a brick of the library (`seedvr2x/yuv.py`): the command line's table of
        formats, matrices and sitings, its guesses and its refusals moved there, the command
        line taking them with its own words; `to_rgb` converting as zimg does, in float32, a
        frame at a time, held to the command line's frames through zscale on 115 cases of
        every format, depth, range, matrix and siting it reads: no sample more than one 16-bit
        code off, 0.14% one off; a frame whose sides its subsampling doesn't divide refused,
        as zimg refuses it (Input);
      - the file's planes a brick of the library (`yuv.master_planes`), the file written
        through PyAV a shot at a time into one open file (`apps/comfyui/master.py`), no node
        writing it yet and no record in it yet: its planes read back bit for bit by PyAV 17
        and 19 and by ffmpeg, its tags read back as written, its RGB within two 16-bit codes
        of the RGB given (0.29% of the samples two off), the format's own: 16-bit limited YCbCr
        spans 56,064 codes of luma and 57,344 of chroma for RGB's 65,535;
      - PyAV a dev dependency of the command line's environment (19.0.2) and in the floors'
        (17.0.0, ComfyUI 0.45.3's own floor), never the library's or the shipped environment's:
        imported into the command line's test process, it hung the command line's first pass
        under pytest (the cause not isolated), so those tests decode with it in a process of
        their own.
      The second by impl-video-2 the same day, ComfyUI 0.45.3 read for each point:
      - Upscale Video and Cuts take a VIDEO. A VIDEO from a file (Load Video's, Trim Video's,
        Crop Video's; a path or bytes) is read forward through PyAV, a few frames at a time,
        each converted on the card by `yuv.to_rgb`, then turned and cropped as ComfyUI's own
        decode does (Crop Video's crop read where ComfyUI keeps it and resolved by its rule;
        a crop that can't be read refused, never left out). Its frames are counted by decoding
        them once before the run (a count of packets misses frames a decoder drops or packs;
        Cuts thus decodes twice), its sample aspect honoured ([Colour and
        shape](#colour-and-shape-sd-sources-included)), and a frame half a frame or more off
        its rate's timeline refused: the audio, copied by its own times, would drift (the
        command line fills missing frames on its grid instead, from its index). Any other
        VIDEO (Create Video's, a concatenation) is taken by its components, whole, under the
        RAM plan, its audio left out with a warning.
      - The pass is the command line's, in ComfyUI's process: its plan (the windows in files,
        not in RAM), its windows, the tiled passes' scratch beyond their allowance, the shot's
        input copy (16-bit codes, exact: 6 bytes a pixel, 2 to 3 times FFV1's) and the earlier
        runs' frames in files of a run directory in ComfyUI's temp folder, removed at the run's
        end however it ends, a removal Windows refuses retried as the command line retries it;
        the output's planes made and encoded on the CPU by a writer thread, two slices behind
        the decode. At deghost each frame takes its three passes before the next, as
        `clip.upscale` runs them (the command line makes a shot's encodes, then its windows,
        then its decodes), corrected against the frame itself, which stays in memory: no input
        copy, one window file a frame, a tiled pass's scratch a frame's (2026-11-20). The file's
        planes are bit for bit `yuv.master_planes` of the library's pass in memory on the same
        frames, at every quality, tiled and not, corrected and not, on the CPU's stand-ins.
      - The RAM is the plan's, plus the frames on their way (5 read and 5 for the correction,
        the decode's slice, the writer's 2 queued and the one it encodes, a preview; at deghost
        a frame read and the next, and slices of one frame): 0.78 GiB from 1080p to 1080p, 2.41
        from 1080p to 4K, 3.11 at 4K at the other levels, whatever the length; on the
        stand-ins, a clip ten times as long held within 2 MiB of the shorter one at each shot's
        end, 0.10 to 0.19 MiB more in 20 runs alone (glibc's bytes in use, impl-tests-2,
        2026-11-15). In no plan: the source frame's conversion on the card, about 50 MB at
        1080p and 200 at 4K (inferred). The disk the run takes is said in the plan beside the
        temp folder's free room, with a warning where it looks short and never a refusal, as
        the command line says it; the file counted at 4.8 bytes a pixel (synthetic frames' 3.95
        and a fifth: PROVISIONAL).
      - The file: one a run, kept in the temp folder until ComfyUI empties it, as it starts and
        as it closes (a VIDEO made from it, Trim Video's, shares its path, so nothing deletes it
        sooner); the source's audio and subtitles copied packet for packet, a trimmed VIDEO's
        packets overlapping its window copied whole, which is said once; data streams,
        attachments and cover pictures left out, each said; seedvr2x's record ([The record in
        each output](#the-record-in-each-output)). The VIDEO given reports the source's own
        rate (a Matroska NTSC reading taken back to N × 1000/1001 within 2 parts in 10^6:
        PROVISIONAL, the command line's exact rule not yet the library's); Save Video never
        asks for it: its copy keeps the frames' times, and its new encode takes the file's
        reading, 19001/317 for 60000/1001, 5 parts in 10^8 off.
      - Each kind of a source's refusal is worded in ComfyUI's terms, its way out the file
        made again, or ComfyUI's own decode through Get Video Components and Create Video
        (whole in RAM, an untagged file read as BT.601).
      - ComfyUI being GPL-3.0, what the nodes follow of its decode (Crop Video's rectangle, the
        rotation) and the tests' stand-ins of its classes are written from a description of its
        behaviour, never from its code: decided that day, when design's check found such
        functions copied, which were written again so before the commit.
      - Run on the GPU on the night of 2026-12-09/10 (both cards, the RTX 5090 natively too): the
        streamed pass's file holding the planes of `clip.upscale` on the card, bit for bit, and the
        conversion's memory measured ([To measure](#to-measure), the nodes' VIDEO path). Left: a
        cover picture and attachments, which PyAV 19 can attach and 17 can't; the audio of Create
        Video's frames, a waveform with no packets to copy; the user's own run.
    - No node saves: Upscale Image gives ComfyUI's image, float32, which ComfyUI's savers or
      others write, and Upscale Video its VIDEO, which Save Video copies or re-encodes; a 16-bit
      PNG with seedvr2x's record is the CLI's. Writing no file, Upscale Image carries no record;
      Upscale Video's file carries it ([The record in each output](#the-record-in-each-output)).
  - **Refusals by kind** (the user, 2026-11-05): the library raises a refusal as an exception
    class of its kind carrying its facts (the phase, what it needs, what the card has, the
    smaller files that would fit), and each app words it and its way out: the CLI with its
    options, the server with no file or command, the nodes in ComfyUI's terms ("choose the
    int8 file in seedvr2x Models"). The library keeps a plain message for its logs, and its
    log lines name no option of an app (decided 2026-11-05: ComfyUI's console shows them),
    the CLI's own lines changing where they quoted one; the CLI's refusals stay as they are,
    the plan matrix holding them byte for byte.
  - **The code:** `core/seedvr2x/clip.py`, one shot from frames in memory through models already
    loaded, the video's counterpart of `still.py`; the refusal classes in `errors.py`;
    `shotcuts.py` and `shotruns.py`, the cuts and the runs of a shot, moved from the CLI;
    `apps/comfyui/progress.py`, a run's bar, text and preview, beside the nodes' other files;
    `apps/comfyui/`: `nodes.py` (the nodes and ComfyUI's calls), `models.py` (loading,
    the RAM kept, the placement per run), `words.py` (the nodes' words for each refusal), the
    example workflows and a README; its tests against a stand-in for ComfyUI's few calls, in
    the CLI's environment. Not a uv project of its own, unlike the other apps: the nodes run
    in ComfyUI's environment. They are written to ComfyUI's V3 schema (`comfy_api`, its
    numbered v0_0_2 pinned since 2026-12-14, `io.ComfyNode`, `comfy_entrypoint`; the user,
    2026-11-05): ComfyUI's own nodes use it, and
    its documentation says new node features come to it alone, the older dictionaries
    (`NODE_CLASS_MAPPINGS`) still loading. `comfy_api.latest` is marked unstable in v0.44.0,
    which is one more reason for the list of versions tested (below). The nodes' ids are kept
    once published: a saved workflow names them.
  - **The model files from Hugging Face's cache**, as the CLI and the image server take them, or
    from a directory given; not ComfyUI's `models/` folders, where its own SeedVR2 files sit and
    its loaders would list seedvr2x's. A user who goes on to the CLI finds the files there
    already. The README says where the cache is and how to move it (`HF_HOME`), for users who
    keep their models on another disk. seedvr2x's files stay without the two text-conditioning
    tensors ComfyUI's own SeedVR2 wants in a DiT file (the user, 2026-11-05): seedvr2x holds
    that conditioning in its code, and the nodes read the files with its own loader. Kept so
    on 2026-11-08 (the user, a move to ComfyUI's `models/` folder proposed and withdrawn:
    seedvr2x's files are none ComfyUI's loaders take, and one copy serves every app), and
    built that day (impl-nodes-5): the folder is an optional string input, a socket with no
    widget that any string node gives (the user: an empty widget reads as something to fill
    in, where ComfyUI draws an optional input apart, as the plan's numbers' sockets), a value
    that is no folder refused, a "~" at its start the home folder; on seedvr2x Models alone
    since impl-nodes-6, which gives seedvr2x Cuts its file too. A folder given is the user's
    choice of no cache and no download (the user, 2026-11-08: how the folder got its files
    is not seedvr2x's concern): every file from it alone, one it lacks refused where it is
    needed, the DiT's and the VAE's at seedvr2x Models, the detector's at seedvr2x Cuts, with
    the way to fetch it, built so the same day by impl-fa2out (impl-nodes-6 had taken the
    detector from the cache there): Cuts refuses a detector's file the folder lacks, or one gone
    since Models ran, naming the file, the folder and its URL, and seedvr2x Models says nothing
    of it, Cuts being perhaps unwired; with a folder, nothing is fetched and the cache is not
    read. With no folder,
    a detector that can't be had is said at WARNING without refusing the models (Cuts tries
    again, or refuses in Models' words), and seedvr2x Models fetches what the cache lacks
    when it runs, on its own bar, and its console line names each file, its
    size, where it is, and that `HF_HOME` moves the cache; the README says where the cache is
    on Windows and Linux and how to set `HF_HOME` for ComfyUI. No widget of the nodes is
    empty by default (the user's rule, 2026-11-08): an option with a meaningful default stays
    a widget.
  - **What stays the CLI's is a film's length, not its quality** (the user, 2026-11-06): the
    nodes have the shots (seedvr2x Cuts, with no ffmpeg), the several runs of a shot and every
    plan the CLI makes; ComfyUI's video nodes load and save, and until 2026-11-13 a clip and its
    output were held in memory, as ComfyUI holds any video (about 100 MB a 4K frame in float32),
    a VIDEO's file read and written shot by shot since (the VIDEO path, above). The CLI keeps
    what a long run needs: a film stopped and resumed, its own reading of the source (its rate
    checked, missing frames filled on its grid where the nodes refuse a frame off its timeline),
    `--until` and `--segment-cmd`, and later several GPUs.
    Until 2026-11-13 the nodes upscaled ComfyUI's own decode of an 8-bit YUV video, 8 bits a
    channel, where the CLI converts to 16: the outputs differed by a fraction of a level (0.26
    at most on the clip measured), and from an RGB source they were the CLI's bit for bit in the
    same environment (the same torch, its CUDA build and the attention kernel). Since, a VIDEO's
    file is converted as the CLI converts it, within one 16-bit code of the CLI's frames (the
    VIDEO path, above), Create Video's frames alone taken as ComfyUI holds them. Across
    environments they differ as any two environments' outputs do: ComfyUI's torch 2.12.1
    under Windows against the CLI's 2.14.1 under WSL2, both on SDPA, gave no frame equal, 38.7
    and 43.7 dB of PSNR on the two shots of a lossless RGB clip, 2.0 and 0.5% of the pixels
    off by more than 8 levels of 255, the nodes repeating theirs bit for bit (impl-win-1,
    2026-11-08).
    Nothing resumes in ComfyUI: a stopped run starts over, and the README points long films to
    the CLI.
  - **Small cards are the nodes' users,** not a side case: v0.1.0 gives them seedvr2x's own
    smaller files of the 7B (the user, 2026-11-04), int8's 8.3 GB and the dynamic GGUF's
    4.8 GB, the model card's tiers, in every app ([Weights](#weights)). Measured by place-study
    (2026-11-05, smaller cards emulated on the RTX 5090 under WSL2): on 16 and 12 GB the fp16,
    int8 and GGUF files plan and run alike, a 73-frame 1080p clip in 87 to 95 s, most of it
    the VAE's, a 4K picture in 12 to 13 s; impl-gguf's 12 GB refusal was its emulation's
    (10.24 GiB free against 10.69). On 8 GB everything was refused; with the changes
    decided that day, built on 2026-11-06 ([Allocator](#allocator), Small cards), the shipped
    code ran the 4K picture there in 10.6 and 12.1 s (two runs) and the 1080p clip in 98.0
    and 102.5 s, the clip in 74.6 and 82.5 s on 16 GB. On Linux's driver the command line
    planned and ran a 1080p job on every size from 8 to 96 GB on 2026-11-11, headless, the
    8 GB card's in 4.0 min; beside a desktop's 0.54 GiB the 8 GB card was refused unheld,
    0.31 GiB short (impl-box-2), and runs under the hold built on 2026-11-12, its VAE's room
    at 0.5 GiB (impl-box-4, 2026-11-13; To measure, The cards v0.1.0 is tested on). Native
    Windows' share kept back is provisional in v0.1.0 (Goal, 2026-11-17), still to measure.
  - **The shot's pass moves to the library.** The sliding windows, their blend and the plan
    that sizes them, over frames in memory, which the CLI and ComfyUI's nodes both need, are
    bricks of `core/` since 2026-11-04 (impl-shotpass), moved from the CLI: `shots.py`, a shot
    and its windows' layout and blend, and `shot_plan.py`, the plan, both importing no torch;
    `shot_pass.py`, the pass through the models. The CLI keeps its jobs, cuts, segments and
    resume; `planner.py` keeps the plan's lines, the smaller DiT files it names, the checks on
    a resume, the compiled shapes and the scratch's place; `shot.py`, the copy of the input
    the colour correction reads. The CLI hands the pass its tiled store and that copy. A plain
    move: 87 of its 116 definitions byte for byte, the others the same code but for the names
    in their docstrings and comments, a logger's name and the two things handed in; the plan
    matrix's 5,120 cases byte for byte under each DiT file's figures (float16, int8, both
    GGUFs); on the RTX 5090, the milestone-1 regression bit for bit and the GPU tests passing.
    The shot's entry for frames in memory, `clip.py`, is built with the nodes (above).
  - The nodes need Windows and macOS: the library must then import and run there, its Linux-only
    parts kept to the apps. On macOS that is Apple's M chips, with PyTorch's MPS backend and
    the planner of one pool ([Not in the first version](#not-in-the-first-version)). On Windows
    the library must run right, not only import: pinned host memory, the card's readings, and
    the driver's fallback to system memory, on by default. Built for the nodes on 2026-11-08
    (impl-win-1, ComfyUI 0.44.2 on the RTX 5090 under Windows itself, its torch 2.12.1, the
    desktop on the card): the card read through NVML's `nvml.dll` and the driver's
    `nvcuda.dll`, Windows itself taken for a driver that lends, each step keeping its
    allocator's reserve, ComfyUI's own reserve for the system kept, and a CUDA error said
    before anything is freed ([Allocator](#allocator), Windows itself).
  - ComfyUI's process is not seedvr2x's: its Python, its torch and its allocator are its user's.
    ComfyUI's defaults are the nodes' first case, nearly every user's (the user, 2026-11-05):
    `cudaMallocAsync` on its CUDA 13 builds, its dynamic VRAM on. Under `cudaMallocAsync`
    nothing slows and no bit moves, but its pool takes more of the card than torch's limit
    counts, which the plan counts on the card ([Allocator](#allocator), place-study,
    2026-11-05): on an 8 GB card a picture still fits, a 1080p clip only under torch's own
    allocator with its expandable segments. Under WSL2's driver, which lends system memory,
    where seedvr2x itself runs them, not `cudaMallocAsync`, the nodes say once that
    `--disable-cuda-malloc` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` gives them
    (ComfyUI sets no segments of its own, impl-nodes' reading; without them torch's own
    allocator plans with the 4.5 GiB alone, as the CLI's does under a user's own such
    setting), and their README says what they give on a small card. Torch's Windows build has
    none (2026-11-08), so on Windows itself `cudaMallocAsync` stays the nodes' allocator, each
    step planned with its pool's reserve and said at INFO, and torch's own allocator, which
    `--disable-cuda-malloc` gives there, is warned of with the way back; an 8 GB card's 1080p
    clip, which only the segments fit, is unmeasured there. Its
    Desktop app offers torch 2.9.1 to 2.13.0 on
    CUDA 12.6, 12.8 or 13.0, so no list of figures made ahead holds: an environment probe, a
    brick of the library, checks at the first run in an environment that each kernel the
    chosen file needs gives the right numbers, and is to measure the allocator's margin on a
    few small steps (not built: its record's field is null, the plan reading it where set,
    Allocator); cached on disk by a fingerprint (seedvr2x's version, torch and its CUDA, the
    driver, the GPU, the allocator), run again when any of them changes; where it fails, the
    loader refuses, saying why. The versions tested are listed before the nodes' publication,
    with v0.1.0.
    The library's caps on Pillow and huggingface_hub, below 14 and 3, were widened on
    2026-11-05 for the Windows portable's 13.0.0 and 2.3.0, its tests passing with them. Met in
    the user's own ComfyUI on 2026-11-12 (Comfy Desktop: Python 3.12, torch 2.13, transformers
    4.57): the library refused Python 3.12; the install's diffusers (0.42 or later) brought
    huggingface_hub 2.4, which transformers 4.x refuses (it takes below 1.0); the library's
    ranges were the command line's pins, not minimums; its download imported an error class of
    huggingface_hub 1.x alone and failed under 0.36; and a seed from the user's generation
    workflow, past seedvr2x's range, was refused. Built on 2026-11-13 (impl-nodes-8):
    - the library on Python 3.12 and later (3.14 untested), each range's floor a version its
      suites pass with: torch 2.12.1 and torchvision 0.27.1 (the user's ComfyUI made for
      seedvr2x's tests; Comfy Desktop's 2.13.0 and 0.28.0 until impl-video-1 lowered them the
      same day; 2.10.0 and 0.25.0 since 2026-12-14, the registry's entry above), numpy 2.2.6,
      Pillow 12.0.0 and einops 0.8.0 (Comfy Desktop's),
      huggingface_hub 0.34.0 (transformers 4.57's own floor), diffusers 0.39.0 (the newest
      that takes huggingface_hub below 1.0), safetensors 0.8.0 (diffusers 0.39.0's own floor),
      TorchCodec 0.16.0 (the first release with the image decoder the library imports: 0.12.0,
      made for torch 2.12, to 0.15.0 have none; its CPU build decodes under torch 2.12.1; the
      library's extra `files` since 2026-12-14, not loading under torch 2.10.0),
      omegaconf 2.3.1 and rotary-embedding-torch 0.9.1 (the command line's pins); the caps as
      before. The command line's environment, the one shipped, stays as it was: Python 3.13
      and its lock;
    - two test environments: the command line's, where every suite runs, and the floors' (its
      command in AGENTS.md, Tests), where the library's and the nodes' suites run at the end of
      a baton that moves a range;
    - the download on huggingface_hub from 0.34 and on 1.x and 2.x, each line's errors held by
      tests; its bar from huggingface_hub 1.1 on, before it a warning and the bar at 0;
    - the install: the library without its dependencies, then those ComfyUI's environment
      lacks, at the versions tested; ComfyUI's torch, torchvision, transformers,
      huggingface_hub, numpy, Pillow and einops never moved; diffusers only where there is
      none, 0.39.0 under a huggingface_hub below 2 and 0.42 or later from 2; TorchCodec left
      out, the nodes reading no file (the command line and the image server keep it; since
      2026-12-14 the install is the registry's, its rows above, the library in the archive);
    - a seed of any whole number (a generation's 64-bit seed, a negative one by a link) folded
      modulo 4,293,967,296, the plan's line giving the seed used beside the one given; a clip
      whose folded seed still takes a later shot's seed past the range is refused, naming
      both seeds (a fold that hung on the cut list would move every shot's noise with the
      cuts); the command line still refuses a seed past the range;
    - left: the nodes' versions against the references on the GPU
      ([To measure](#to-measure), the nodes' versions).
- **The front README:** short, there to catch a visitor long enough to send them on to the
  app's README (the user, 2026-11-02). A line saying what seedvr2x does; a picture of the best
  it makes, an input beside seedvr2x's output at `--quality maximum`, the caption saying so;
  the few points that make it worth trying, each with its figure where it has one, seedvr2x's
  own strengths and never another tool's weaknesses (the user); the commands to try it, then
  the link to the app's README. A section on seedvr2x's own model files, unofficial
  conversions made from their originals, the smaller ones each made to lose as little as
  possible: as close to the originals as any file of the same kind another repository
  publishes, or closer, the model card measuring them ([models/hf/README.md](models/hf/README.md)).
  A roadmap of what is decided only (the user): in development, next (started, or chosen to
  follow v0.1.0), later (not started), a version named where one is decided; a table of the
  repository; the credits, every work seedvr2x includes or builds on; the licence. Its figures
  are the app README's, checked with them.

In steps:
1. Before the 96 GB card's batch, a plain move with no change of behaviour. Today's package goes
   into `core/` whole, its import name kept; `apps/cli/` holds the `seedvr2x` command, its
   pyproject and its lock, resolving to the same versions; the README and the manual go to
   `apps/cli/`, DESIGN.md and AGENTS.md to the root; links, tests, tools and scripts follow.
   The whole GPU suite runs on the RTX 5090 on exactly that code before it is pushed.
   Built on 2026-11-02 and gated so:
   - the lock's 65 packages as they were;
   - a job's code hash taken by the package's own paths, so that a move alone keeps it;
   - the environment record read from `seedvr2x-core`'s requirements, the same whether the
     CLI is installed editable, not editable, or not at all;
   - `core/` unmanaged by uv (`managed = false`): its checks and tests run from it, in the
     CLI's environment;
   - the CLI requires `seedvr2x-core` with no version until the release, which pins the
     version both are released at.
   The library's ranges as built, lower bounds the CLI's pins and upper ones the next major,
   admit minors nothing has tested. They become the tested minor series
   (`diffusers>=0.40.0,<0.41` and so on) with the next gated change, and widen as other
   environments are tested (ComfyUI's).
   A first stage only: it left the whole package, `cli.py` included, in `core/`, and no code in
   `apps/cli/`. That is not the layout agreed (the user, 2026-11-02); step 2 makes it.
2. The split, now, before the 96 GB card's batch (the user, 2026-11-02). The rule: `core/`
   holds the bricks, each one step of an upscale; the CLI's app holds its pipeline, which
   assembles them for long videos, and everything of a job: its plan, saving and resume.
   - The apps are named after their programs: `apps/cli/` becomes `apps/seedvr2x/`, beside
     `apps/imgserver/` and, after v0.1.0, `apps/comfyui/`.
   - No `src/` folder, and no `runtime/` level: the runtime is the app itself (the user).
   - `core/seedvr2x/`, the library (import `seedvr2x`), flat, its bricks: the model code
     (`vendor/`) and its loading (`model.py`); the model files' pull and check (`weights.py`,
     `pull.py`); the DiT's placement and BlockSwap (`blockswap.py`) and its sampling of latents,
     the noise's draw and one window's pass (`sampling.py`, from `shot.py`); a tiled VAE pass
     (`tiling.py`, `tilegrid.py`), its store handed in, and the VAE's compilation
     (`compiling.py`); the colour correction (`colour.py`); the shot detector, TransNetV2 run
     over frames (`detector.py`, `transnetv2/`), where the cuts fall staying the CLI's; the
     card's memory (`memory.py`) and what each brick takes for its shapes (`peaks.py`, from
     `planner.py`: the DiT's, the encode's and the decode's peaks, the tokens, the fits, the
     compiled range). What the bricks share: their refusals (`errors.py`, `Refusal`, the base
     of the CLI's errors), the frame's sizes (`frames.py`), the passes' types (`passes.py`:
     the phases, tiles, shapes, compilation, and `ModelPlan`, what the loaded models follow),
     a file's hash (`files.py`), the clock and the durations said (`clock.py`, the bricks
     saying their own). Its licence "Apache-2.0 AND MIT", TransNetV2's model with the detector.
   - `apps/seedvr2x/`, the CLI, flat, with no package folder (the user): `main.py` (the
     command, today's `cli.py`), the pipeline per shot (`shot.py`, `run.py`), where the cuts
     fall (`cuts.py`), the plan (`planner.py`, `plan.py`, `job.py`: the windows, tiles and
     swapped blocks a job takes, its segments and quality, the host's count of its pipeline,
     its compiled shapes and predicted peaks, its lines), a job's saving and resume
     (`manifest.py`, `resume.py`, `units.py`, `scratch.py`: a tiled pass's store in memory or
     a file of the shot's), the environment record a job keeps and checks on a resume
     (`environment.py`) and its code identity, time (`calibration.py`, `timing.py`, `stop.py`,
     `--until`), the disk line (`disk.py`), and the I/O (`media/`). Its licence "Apache-2.0".
     - Each of its files is a top-level module, `import shot`, global to its environment as a
       package folder would not be. None clashes today, with the standard library or the 248
       packages uv holds on the machine; a test holds that each name resolves to the CLI's
       own file, so that a dependency bringing a `run` or a `media` fails it, never replaces
       the CLI's own silently. The CLI is never installed into a shared Python.
     - It builds with setuptools, its modules listed (uv's backend packages folders only,
       tested on 2026-11-02); the `seedvr2x` command installs as before.
     - The library's import name `seedvr2x` and the folder's name don't meet: Python looks
       inside the folders on its path, and there is no `seedvr2x` inside `apps/seedvr2x/`.
       The CLI declares `seedvr2x-core`, found at `../../core`, installed editable.
     - Its loggers are named explicitly under `cli.` (`cli.shot`, `cli.media.reader`), beside
       the library's `seedvr2x.`; under `--verbose` the names change so, the default output
       not at all. `python -m seedvr2x` goes; the `seedvr2x` command stays.
   - The library imports nothing of the CLI's, a test holding it. Where it does today, the
     shared part moves into the library (the types a brick needs, the durations said), or the
     CLI hands it in (the tiled pass's store, the compile cache's place).
   - A job's code identity, the CLI's, covers both the library's files and the CLI's: a change
     to either refuses an older job's resume, as a change to the one package does today.
   - The tests split the same way, `core/tests/` and `apps/seedvr2x/tests/`, all run in the
     CLI's environment.
   - Where each module, and each part of `planner.py`, goes is mapped first and agreed with
     the user before any code moves. No behaviour changes. The whole GPU suite runs on the
     result before it is pushed: on the 96 GB card if it is back, else on the RTX 5090.
   - Built on 2026-11-02 (impl-split), the end state as agreed, file by file: the plan's choices
     the same byte for byte over 5,480 cases and 8,051 bricks' results, the environment record
     and the lock unchanged, the CPU suite passing. Its GPU run is the 96 GB card's first job,
     before the push. The shot's pass and its plan have since moved to the library (above):
     the CLI's `plan.py` is gone, its `shot.py` and `planner.py` keep the input's copy and the
     plan's lines.
3. The image upscale, in v0.1.0 (the user, 2026-11-02): the CLI's still images, detected by
   content, then the image server, measured on the 96 GB card, both by
   [Still images](#still-images)'s rules. What the two take alike for one picture is shared
   from the start, not built in the CLI and moved later (the user, 2026-11-03, after the
   split): a picture read with its profile, orientation and alpha rule, its pass through the
   models, the PNG written, the plan for one picture. Three of the server's needs shape it:
   the picture comes as bytes in memory, not a path; the pass takes models already loaded and
   never loads them; a plan is made once for the largest picture and holds for any smaller
   one, apart from the pass. Mapped file by file and agreed on 2026-11-03 (the user), the
   library's rules held: it imports nothing of the CLI, starts no process (the scan of
   `test_ends_with_us.py` finds none in it), and imports on Windows and macOS, for ComfyUI's
   nodes. New in `core/seedvr2x/`:
   - `picture.py`: a picture's bytes read and told by their content, to pixels `(H, W, 3)`
     float32 in [0, 1], its profile, colour chunks and orientation, with the refusals;
   - `png.py`: a PNG's bytes, 8 or 16 bits, grey or RGB, with the profile, the colour chunks
     and the orientation before the image data;
   - `still.py`: one picture through models already loaded, never loading them: the resize,
     the encode, one latent sampled, the decode, the colour correction against the picture in
     memory;
   - `still_plan.py`: the plan for one picture ([Still images](#still-images)).

   `peaks.py` takes the colour correction's term by its frames, and the planner's `MARGIN` and
   `VAE_ROOM` (about 40 lines, `planner.py` importing them back); `passes.py` takes `job.py`'s
   `ENCODE_SEED_OFFSET`, which `sampling.py` imports (`sampling.py` imports torch, which
   `job.py` must not: the planner imports it before torch). Nothing else moves. `core/`
   declares Pillow, already locked and imported by the vendored model code. The CLI branches
   in `main.py` by content, before its ffmpeg check, to its own `stills.py`; the server,
   later, takes the same four modules. Built on 2026-11-03 (impl-still), on the CPU, no video
   plan moving over the plan matrix's 5,480 cases. Neither holds the release if it isn't ready
   with the rest; the roadmap shows them under next until then.
4. ComfyUI's nodes, begun before v0.1.0 (the user, 2026-11-04: published with v0.2.0; since
   2026-11-17 in v0.1.0, and in ComfyUI's registry with it), assembling the same bricks, built
   by a conductor of their own. Their specification, begun
   on 2026-11-04 (above), waited for two things, both done that day: the measurement of
   ComfyUI's own SeedVR2 and numz's nodes beside seedvr2x, and the shot's pass moved to the
   library (above). Specified on 2026-11-05 (above) and built that day (impl-nodes): the
   refusals by kind, the models placed per run from their pinned copies, `clip.py`, the
   environment probe, the library's caps widened to Pillow 13 and huggingface_hub 2, and the
   nodes, whose outputs gave the CLI's bits for the same plan and seed in ComfyUI v0.44.0 (the
   4K picture in float16, int8 and the dynamic GGUF, the 73-frame clip in int8). The Cuts node
   followed (above). They didn't hold v0.1.0 then, the roadmap showing them under next; they
   are v0.1.0's since 2026-11-17 (above).

## Architecture

| Layer | Contents | Origin |
|---|---|---|
| Model | DiT 7B/3B, VAE, windowed attention, RoPE, Euler sampler, configs, text embeddings | **vendored** from `upstream/seedvr2-numz` (ByteDance code, numz changes) |
| Runtime | shot pipeline, latent stitching, memory planner, BlockSwap, resume | seedvr2x's |
| I/O | ffmpeg pipes in and out, FFV1/PNG writers, manifest | seedvr2x's |
| CLI | options, logging | seedvr2x's |

**One long-running process** handles a whole job: the models are loaded once, and the plan says
which stay on the GPU in each phase (see [BlockSwap, rewritten](#blockswap-rewritten)).

**What it prints** (the user, 2026-10-20; built on 2026-10-21): a foreground process, but a
long one. Every line starts with the time of day, then its message (`23:05:12 plan: …`); a
warning adds `WARNING`, an error `ERROR`. The date, the milliseconds and the logger's name are
for `--verbose`, which keeps the old format whole. Python's own warnings go through the same
lines, one line each ("23:05:12 WARNING UserWarning: … (file.py:12)"; built on 2026-10-22);
a download's progress bar keeps its own. torch's own C++ lines, c10's log, which no Python
warning carries, are kept out of the lines but under `--verbose` (decided on 2026-10-23, built
on 2026-10-30): where `cudaMallocAsync` runs (the default where the driver refuses until
2026-11-13, Windows itself's since, or a user's setting), it prints "[W1023
00:04:28.18… CUDAMallocAsyncAllocator.cpp:377] [cudaMallocAsync] recovered from an allocation
failure by trimming the pool and retrying" each time it trims (see [Allocator](#allocator)),
108 times in a 2-hour job on the 96 GB card, about every 8 s in its longest windows, one glued
to the sampler's progress bar. A whole run's default output is read line by line with it,
memory tight, on both drivers: nothing but seedvr2x's lines and a download's bar (read so on
the RTX 5090 under WSL2 on 2026-10-30, beside a program holding 13 GiB, and on Linux's driver
with the 96 GB card on 2026-11-11, a 1080p job whose card line says the driver refuses memory
the card doesn't have, with no word of a lending driver: impl-box-1). Each step's GPU peaks,
allocated and reserved, are said in bytes at debug before the unit's line (built on
2026-11-13: a measurement needs no rounding). The plan's lines teach
as they go (see
[Memory planner](#memory-planner)).

Milestone 7's four nights on an RTX 5090 under WSL2 (2026-10-24 to 27), read so, found the
rest to mend (decided on 2026-10-28, built on 2026-10-30):
- the sampler's progress bar, one per window, 848 lines in a night, printed by the vendored
  sampler's tqdm, which nothing turns off: gone, as torch's lines;
- the calibration's own working ("time estimates: the decode's two lengths, 5 in 3.093 s, 13
  in 8.520 s, give no line with a constant of 0 or more and a rate above 0 …"): under
  `--verbose`;
- the two warnings of a driver that lends system memory, 501 and 521 characters at every
  start, resumes included: a line each, the manual explaining;
- the plan's budget line where the reserve of 2.5 GiB is taken, 851 characters, the refused
  plan's whole refusal inside it: the two lines a plan's line may take;
- a refusal's advised command, a remake or a join, on a line of its own, so that it can be
  copied whole (the join refusals run to 2.6 KB): built on 2026-10-29 for the joins, the
  remakes and the assembly's remuxes, a message's time on its first line alone; on
  2026-10-30 for the tags' remux, the remux of timestamps that wrap, `hf download` and the
  segment command's example;
- the silences of a start: about a minute before the models' checks at every start of a
  one-file job, and 6 min on an 18.5 GB source, its remux rehearsed (see
  [Output](#output)): a line says what is read, and for about how long;
- lines that carry the time of day alone: the night the clocks went back, 02:00 to 02:59
  came twice. A run says the date in a line when it changes, and the clock's change when the
  clock moves.

A whole default run read on the RTX 5090 on 2026-10-29 left lines a user can't read, mended in
the same batch (decided on 2026-10-29, built on 2026-10-30): what a user does nothing with goes
under `--verbose`, and the plan's lines stay, in plain words:
- the conversions' fingerprint, every run's first line: under `--verbose`;
- the calibration's figures, each kind's constant and rate: under `--verbose`, its line saying
  what it is for and how long it took;
- the rehearsal says what it is for: the source's other streams (audio, subtitles, a cover)
  copied once ahead, so that one the finished file can't take is found then, not after the
  night's work;
- the assembly's time: about how long joining the segments will take, its rate and its count
  of the masters under `--verbose`; before any master is written, the masters counted by the
  format's figure, at most, as the plan's disk line counts them, and at their raw size where
  the format has no figure (a segment command's) (decided on 2026-11-24, built on 2026-11-25
  by impl-levels-1: counted at their raw size, the plan of an animated episode on the RTX 5090
  said 1 h 28 min to join it, 216.6 GiB of masters, where the join took 17 min 32 s on the
  42.16 GiB its FFV1 made; by the figure, 58.5 GiB, about 25 min from the same log; the run's
  own estimate, from the masters written, 15 min 31 s; built, the same episode's plan said
  20 min 21 s, impl-wsl2-12, 2026-12-01);
- the memory line: what the run holds to and why, what is free less the margin, the driver's
  own figure under `--verbose` (its warnings already say what it lends), as on the plan's card
  line since 2026-10-31;
- the shots' line: the cuts found, and the places the detector is less sure of, which
  `--plan` lists, the threshold said as `--cut-threshold`'s;
- the plan's lines for the VAE's room, the DiT in the VAE's passes and the scratch: each in
  the manual's words, what it is for first, its figure after;
- a duration said before the run has measured its clock's ratio comes from the wall clock, as
  the lines' times do: "models loaded in 88.2 s" was said for 79 s. Built so: such a span is
  the wall clock's, held to 0.8 to 1.25 times the run's own seconds, else the run's own; on
  2026-10-30, "models loaded in 80.3 s" for 80 s by the lines' times. Under WSL2 the run's
  own clock ran 1.06 to 1.08 times the wall's on the night of 2026-11-22 (1.010 on
  2026-11-20), the wall, stepped back by about 1.8 s some 530 times through the night,
  keeping Windows' time.

### Language: all Python
Every layer is Python, in one process per job. seedvr2x stands alone; with sptenc, the two
connect through files.

- **Why:** inference is Python territory. The model, the frames as tensors, the latents,
  stitching, the planner (`mem_get_info`), BlockSwap, colour correction and the resume manifest
  all need torch, so a Python environment is required whatever language orchestrates it, and
  Python imports the model code and its libraries directly. sptenc could be all Go because it
  only drives external programs (ffmpeg), which process calls handle completely.
- **With sptenc:** seedvr2x → `sptenc encode <dir> <out> -f <source>`. sptenc encodes a
  directory of segments as it is given, RGB ones included, "such as an upscaler delivers"
  (its MANUAL). In that chain, seedvr2x does the scene detection, and sptenc the encodes, VMAF,
  concat and the final mux.
- **Door left open:** the runtime is a library (job → shots → units, emitting events), so a
  protocol front end can be added if sptenc ever drives seedvr2x directly.
- **Rejected:**
  - Go orchestration around a persistent Python worker. The worker would still hold everything
    above, the manifest included (only it knows windows and latents). Go's share would mostly
    re-wrap sptenc's `ffmpeg` package (probing, frame counts, scdet, split, concat; ~1.9k
    lines), at the permanent cost of a versioned protocol, signal translation (sptenc cancels
    at once and kills its children), progress bridging, `--until` estimates crossing the
    boundary, and two packagings.
  - One Python process per segment. Each one reloads the models, and with compilation (see
    [Memory planner](#memory-planner)) recompiles them: 10–50 s of DiT compilation, and
    108.5 s for the first compiled VAE encode batch against 4.79 s steady
    ([vram.md](research/docs/vram.md#torchcompile)). That's 27–136 min of DiT compilation
    alone over a 163-segment episode, and no stitching across joins.
  - An upscale stage inside sptenc: the same protocol, plus changes in sptenc's package `main`.

### Vendored model code
- Copied from `upstream/seedvr2-numz` at `4490bd1`:
  - `src/models/{dit_7b,dit_3b,video_vae_v3}` and `src/common/diffusion`
  - the parts of `src/common` and `src/core/infer.py` (`VideoDiffusionInfer`) that the model
    needs
  - `src/data/image/transforms/`, the input preparation of [step 0](#pipeline-per-shot):
    `NaResize`, plus `DivisiblePad` (numz) or `DivisibleCrop` (ByteDance) to reach multiples
    of 16. numz chains them at `src/core/generation_utils.py:73-81`. seedvr2x pads its own
    way (see step 0).
  - the configs and `pos_emb.pt`/`neg_emb.pt`

  About 11k lines ([provenance](research/docs/provenance.md)).
- The submodules stay untouched. A script (`tools/vendor.py diff`) diffs seedvr2x's copy against
  numz and ByteDance, so every change stays visible.
- **seedvr2x's own model since 2026-11-04** (the user, cutting the link to numz that day
  rather than at v0.1.0, as decided that morning: the link held features back, and its proof
  was made). seedvr2x's output was numz's bit for bit at the gate of 2026-11-04 (main
  4325101): numz's 7B fp16, seedvr2x's own 7B and its sharp 7B against numz's run of its sharp
  7B, all in numz's padding, and seedvr2x's own padding against numz patched to pad the same
  way, at 1080p, at 720p and on a crop: the proof that seedvr2x runs numz's model. Since then:
  - the milestone-1 regression keeps its bit-for-bit check, on seedvr2x's own references: its
    output made once on main's code and checked equal to numz's in the same run, the last
    comparison with numz (built on 2026-11-04, impl-gguf: on the RTX 5090 its 12 cases equal to
    numz's; the references kept per card, the 96 GB card's made at its return, a card without
    its own skipped and named); a change that moves the output's bits is allowed with a
    measured reason, and remakes them, said in its commit;
  - this copy is seedvr2x's to change, each change still marked as the licence asks, and
    `tools/vendor.py` still showing the diff against numz and ByteDance;
  - numz's padding mode and the tests' other modes kept for numz's bits, its mirrored tail and
    its noise drawn on the GPU, retired on 2026-11-04, the references made in seedvr2x's own
    defaults;
  - what the link kept out is looked at again, each on its measurement: batching several
    pictures in one DiT pass, ByteDance's `repeat_concat_idx` restored
    ([The image server](#the-image-server)), a picture's resize from a contiguous input
    ([Still images](#still-images)), and numz's bugs in this copy
    ([research/bugs](research/bugs/)).

  numz stays credited for the code seedvr2x runs: this copy, and the VAE passes and tiling
  adapted from numz's own (`core/NOTICE`).
- Changes made in seedvr2x's copy, each one checked bit-identical to numz by the milestone-1
  regression test:
  - **numz's runtime dependencies removed:** `retry_on_oom`, the attention dispatch, MPS
    detection, the banners and import-time shims, the model registry
    (`src/utils/model_registry`), and the performance helpers
    (`src/optimization/performance`).
  - **Logging:** `VideoDiffusionInfer` logs through numz's `Debug` object, which seedvr2x's
    runtime supplies as a logging adapter.
  - **Attention:** PyTorch's SDPA, the one kernel since 2026-11-08 (decided with the user, who
    asked why FlashAttention 2 was kept: no gain measured), any other mode an error. Attention
    is 4 to 9% of the DiT's time at SeedVR2's window lengths, 2.1 to 13.5% by the FLOP model
    ([attention.md](research/docs/attention.md)), so that no kernel can make the DiT faster
    than that share; SDPA, FlashAttention 2 and SageAttention 2 and 3 gave the DiT the same
    time within 1.5% there (the 96 GB card, numz's code, 1080p and 4K, under the run-to-run
    drift), SageAttention 3 never running (windows of unequal lengths fall back to
    SageAttention 2) and SageAttention taking up to 3 GiB more; on the lean attention the two
    kernels peak alike to the MiB and SDPA ran as fast or faster in the two steps timed on
    the RTX 5090 ([Allocator](#allocator), Small cards). FlashAttention 2 was a long build
    per GPU generation, no dependency, and a second set of references. Built that day
    (impl-fa2out): its branch gone from the vendored 7B and 3B (`FlashAttentionVarlen`,
    numz's name, runs SDPA and refuses any other mode), from the library and from the apps,
    no plan or load line naming a kernel; the nodes' attention widget gone (a workflow saved
    before has its value shifted into the next widget, ComfyUI applying a node's values by
    position: its upscale nodes are added again); the plan matrix's 4,760 cases planning
    byte for byte; the record, the image server's info and a job's environment keep their
    attention field, constant `sdpa`, so that an output made before says what made it. The
    documents say why, as a strength: nothing to build, nothing lost.
  - **Conv3d:** numz's workaround is removed. It called `torch.cudnn_convolution` directly,
    because plain Conv3d takes ≈ 3× the memory with torch ≥ 2.9 and cuDNN ≥ 9.10.2
    ([environment.md](research/docs/environment.md)).
    - On the pinned stack (torch 2.14.1, cuDNN 9.24), the standard path gives bit-identical
      output, the same peaks (encode 19.03 GiB, decode 34.49 GiB on 21 frames at 1080p) and the
      same time. [vram.md](research/docs/vram.md#other-knobs) found the same memory and time.
    - The bug depends on the torch and cuDNN versions. The stack therefore stays pinned
      (`uv.lock`), and any upgrade of torch or cuDNN re-runs the regression test and this
      memory check.
  - **Sequence parallelism:** dropped: `common/distributed/{advanced,ops}.py`, numz's stubs in
    the VAE, and the dead DDP and TF32 helpers, 804 lines in all. On one GPU every call was an
    identity.
- **Upstream quirks**, left as they are:
  - The 3B DiT only works with its cache on: its `vid_out_ada` gets its shape from a cache key
    that block 0 fills.
  - `na.unconcat_coalesce` fails on a batch whose samples have different window counts. Each
    DiT call therefore takes one window (see [Pipeline](#pipeline-per-shot)).
- **Numerics:** keep numz's or go back to ByteDance's, change by change, each measured against
  the other before choosing. What numz's 7B fp16 path actually does (implementation probe):
  - it computes in bf16: the pipeline dtype comes from a probe at import, the fp16 VAE weights
    are cast to bf16, the fp16 DiT runs under bf16 autocast, and attention computes in bf16
  - q and k reach RoPE and attention in fp32 (probed on a 2-layer model)
  - the RoPE frequencies are stored in fp16 in the checkpoint (36 equal tensors of 10 values),
    and `rotary_embedding_torch` computes the angles in that dtype
  - input frames are cast fp32 → fp16 → bf16: 26 of the 256 8-bit codes differ from a direct
    bf16 cast
  - VAE encode takes the posterior mode

  Measured since ([numerics.md](research/docs/numerics.md)): none of ByteDance's choices
  moves the output beyond the spread between seeds, alone or all together (float32 RoPE angles,
  a float32 input chain, the fp32 weights, posterior sampling, bf16 DiT norms, the decode under
  bf16 autocast, fp16 attention), on 4 animated clips and every metric (PSNR-Y within 0.14 dB,
  VMAF within 1.1). So numz's numerics stay, and with them bit-identity with milestone 1. The
  exception is the padding to multiples of 16, which measured better done otherwise (step 0 of
  the [Pipeline](#pipeline-per-shot)).

  The decode stays in bf16 too. bf16 bands nowhere: CAMBI gives every output 0.004 at most, the
  model's rendering dithering bf16's steps. A float16 decode brings the raw output's
  low-frequency colour closer to the ground truth (ΔE00 −0.05 to −0.09 on 8 of 8 clips, for
  4.4% more decode time), but colour correction replaces that band with the input's: after it,
  float16 moves ΔE00 by 0.01 at most, 0.002 after a 4 px blur, within the spread between seeds
  on 5 to 8 of the 8 clips for every score
  ([colour.md](research/docs/colour.md#a-float16-decode)). So no float16 decode, and no
  overflow fallback to go with it.
- Licence: Apache-2.0. seedvr2x keeps the copyright headers, adds a NOTICE, and marks modified
  files. The StableSR-derived colour code (`color_fix.py`, non-commercial licence) is **not**
  vendored: see [Colour correction](#colour-correction).

### Weights
v1 runs ByteDance's sharp 7B by default, and the regular 7B, both DiTs in fp16 with the fp16
VAE, Apache-2.0 (seedvr2x's own files: see the Hugging Face repo below). Phase 2 brings the
two 7Bs' smaller files (below), their int8 and dynamic GGUF files before v0.1.0:
- **int8 before v0.1.0 is tagged** (the user, 2026-11-02): the int8 files, INT8 W8A8 with
  comfy-kitchen's rotation, phase 2's first runtime (below), are built into seedvr2x and
  tested on the 96 GB card with the rest of v0.1.0's checks. They become the default where
  seedvr2x's own runs show (a) an output as close to float16's as another seed, at 1080p and
  4K, (b) a run on every card seedvr2x supports, (c) no card slower than with float16; else
  float16 stays the default and int8 is an option. Checked on 2026-11-15 (below): (a) and (b)
  hold, (c) does not on Linux's driver: float16 stays the default, int8 an option one
  `--dit-model` away, milestone 1's regression held on float16, and the roadmap shows int8
  as an option. Its gain is memory: half the DiT's weights, so fewer blocks swapped; at
  1080p the plans keep fp16's windows on every card, bounded by their tokens once every block
  is swapped (24 GB: 17 latents either way, 20 blocks swapped instead of 28). Its cost is the
  DiT's time: its windows 17 to 30% longer on the 96 GB card, whether blocks swap or not.
  - comfy-kitchen's compiled kernels ship as `cp312-abi3` wheels (0.2.40, on PyPI on
    2026-11-02), Python's stable ABI: they install on 3.13, seedvr2x's, and their CUDA
    extension imports there with the locked torch (impl-int8, 2026-11-02; a first reading of
    the wheels' tags without their ABI had said otherwise). seedvr2x's own W8A8 linear
    (`torch._int_mm`, the rotation rebuilt in `models/`) adds no dependency and keeps every
    buffer known to the planner; whether comfy-kitchen's fused kernel is worth a dependency
    for its speed was decided on 2026-11-03 (below): a test's reference, not a dependency.
  - Built on 2026-11-02 on the CPU (impl-int8, then impl-int8-2; three reviews):
    `seedvr2x/int8.py`, a W8A8 linear with the arithmetic of comfy-kitchen 0.2.37's CUDA
    kernel, the files' validation path (each 256 columns of the input rotated, a scale per
    token, `torch._int_mm`, the epilogue's order and dtypes). Its rotation is a float32
    matmul: against an emulation of the kernel's transform, on synthetic activations shaped
    as the DiT's, the codes are 100% and 99.9999% equal and the outputs 99.81-100% bit-equal,
    where W8A8's own error is about 0.6%; a transform in torch's operations would be four
    passes where the matmul is one. The 288 block matrices are swapped to it on the meta
    device, the vendored model untouched; the files are recognised by their tensors and
    their 288 markers, pinned (8.33 GB each) and fetched only when chosen; their blocks swap
    as fp16's do; the DiT's figures go by format, read from the files' headers (weights 7.76
    GiB against 15.35), the format recorded in the plan (`dit_format`, fp16 where an older
    manifest has none). A window's memory is fp16's measured figure plus 0.38 GiB for int8's
    buffers (rows 4,096 at a time), measured on 2026-11-15 to be on the side of too much
    (below); an int8 plan says so in a line of its own, an fp16 plan prints as before.
  - On the card first, `pytest -m gpu` in `core/` (green on the RTX 5090, below): the CUDA path
    against the CPU's for the 7B's four shapes, comfy-kitchen 0.2.37's kernel on the same
    activations (opt-in, never a dependency; its one-row kernel, `int8_linear_m1`, not yet
    compared), and real int8 blocks swapped against the DiT loaded whole. Then the DiT's
    peaks in int8 (windows, swaps, FA2 and SDPA), the rows at a time (1,024 frees 0.28 GiB),
    the weight's view in `torch._int_mm` on its cuBLAS, and seedvr2x's linear against
    comfy-kitchen's on the model's own activations, whose figures replace the synthetic ones.
  - Measured on the RTX 5090 (2026-11-03; 1080p, FA2, one 239-frame shot): the GPU gate is
    green on main's code with two fixes to tests; an int8 job runs, its DiT peak 0.41 GiB
    under the plan, 20 blocks swapped instead of 28, 7.9 GiB of host memory pinned against
    15.8; its output is 52.2 dB of PSNR-Y from fp16's at the same seed, where two fp16 seeds
    are 37.3 dB apart. Speed: given to `torch._int_mm` as a contiguous transposed copy, the
    weight made cuBLASLt pick a slow kernel; as a view of the file's own layout it gets the
    int8 tensor-core kernel, the output the same bit for bit, the DiT 51.7 s against 60.1 s,
    about fp16's 45.8-55.2 s (the desktop moved the blocks swapped). The view is built, the
    copy's 36 MiB gone from the buffers. One chunk's computation under `torch.compile`, with
    `emulate_precision_casts` (without it 4% of the codes move), is the same bit for bit and
    takes the DiT to 42.7 s, for 13.6 s of compiling a job (4.5 s from a warm cache of 16
    MB): it comes with `--compile`, in v0.2.0 (below). comfy-kitchen 0.2.37's kernel
    loads there (Python 3.13, sm_120), gives the same codes and is about twice as fast a call
    still; it stays a test's reference, not a dependency: int8's speed comes from PyTorch,
    maintained with it (the user, 2026-11-03). An int8 block kept on the card holds 2 MiB
    more than its bytes (torch's allocator rounds its two 27 MiB QKV matrices to 28; 72 MiB
    with all 36 kept): the planner counts it in that pass.
  - Checked on 2026-11-15, the sharp 7B's int8 file against its float16 one, standard, seed
    42 (impl-box-5: the 96 GB card headless under Linux's driver, emulating 8 to 72 GB, and
    whole; impl-wsl2-2: the RTX 5090 under WSL2's, 8 to 24 GB emulated, and whole):
    - (a) holds: PSNR-Y from float16's output at the same seed 55.50 dB on average and 50.48
      at the worst frame at 1080p, 55.99 and 52.86 at 4K, where float16 at another seed is
      40.43 and 36.50, 42.54 and 39.57; on a third clip at 4K, 56.34 and 52.81 against
      42.09 and 37.87;
    - (b) holds: every int8 job ran where float16's did, on both drivers, every step at or
      under its plan; 4K is refused for both at 12 GB, and under WSL2 at 16 GB;
    - (c) does not hold on Linux's driver: int8's jobs 1.6 to 5.5% slower at every size but
      one (32 GB's 4K, 0.4% faster by the rest of its job, its DiT 29% slower), its windows
      17 to 30% longer whether blocks swap or not, the 2 to 13 fewer blocks swapped not
      buying them back. Under WSL2's driver no size is slower: the same time where its
      windows are fp16's (16 GB: 37.6 s of DiT against 37.5), less where fewer blocks swap
      (the whole card: 33.8 s against 36.1 at 1080p, 98.1 against 111.0 at 4K), a swap
      costing more there;
    - a window's memory: int8's 0.41 to 0.46 GiB under its plan, float16's 0.05 to 0.08
      under theirs, on both cards: in windows of 7 latents and more at 1080p and of 6 at
      4K, int8's buffers take nothing beyond float16's figure. They stay counted, on the
      side of too much: a picture's window and shorter ones are unmeasured.
    So float16 stays the default, by the rule above. int8's speed would come from its chunk
    compiled (42.7 s of DiT against 51.7, above), under `--compile` alone: in v0.2.0, int8
    being an option (decided that day).
  - Measured on the default model only (the user, 2026-11-02): the sharp 7B stays the default,
    and int8 changes only its format, to `seedvr2x_ema_7b_sharp_int8_convrot.safetensors`,
    where checks (a)-(c), run on that file against the sharp 7B's float16, hold. The regular
    7B's int8 file has the same memory and speed by construction (the same architecture and
    arithmetic), and its quality is the model card's (both 7Bs, 1080p and 4K). Every
    measurement but int8's own stays in float16: milestone 1's regression, the regular 7B its
    reference and the sharp 7B beside it, and seedvr2x's own quality figures, on the sharp 7B.
  - TF32: the rotation is a float32 matmul, so TF32 in cuBLAS would change its codes far
    beyond those figures. It is off by default and seedvr2x never sets it, but
    `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` forces it, and a program can turn it on in its own
    process, another custom node in ComfyUI's among them. An int8 run refuses both, saying
    why, as no difference stays silent (built on 2026-11-15): the variable, which torch
    reads once as it starts, read by each app before its models load, `--plan` too; torch's
    own settings (the matmul's `allow_tf32`, the float32 matmul precision and the newer
    per-backend one) read as each app loads the DiT, and by the nodes at every run, models
    kept and plan only too. cuDNN's TF32, on by default, stays as it is: the rotation is
    cuBLAS's.
- **The dynamic GGUF before v0.1.0 too** (the user, 2026-11-04, for the small cards ComfyUI's
  nodes serve): the model card's 4 GB tier, `seedvr2x_ema_7b_sharp_dyn.gguf` and the regular
  7B's beside it (4.8 GB, each block matrix in Q3_K, Q4_K or Q5_K, chosen among Q3_K to Q8_0
  when the files were made), in every app, the CLI, the image server and the nodes alike: a
  model file is a brick of the library, and a file the nodes took and the CLI refused would
  stop a user on the way to it. Its gain is memory, the
  host's above all: every block swapped, the DiT's weights take about 4.5 GiB of pinned host
  memory in place of float16's 15, and a swap moves under a third of float16's bytes. It saves
  no VRAM where the VAE's floor binds (an 8 GB card at 1080p), and runs a little slower than
  float16 (the model card). First-class from v0.1.0, as float16 and int8 are (the user,
  2026-11-04: most users on consumer cards will take this tier): in the plan matrix, the GPU
  tests, the release's checks on the 96 GB card and on emulated cards, its figures measured,
  never provisional, and in the READMEs. Decided for its build (the user, 2026-11-04):
  - seedvr2x's own code: the file's reader and the dequantisation written from GGUF's format
    and ggml's arithmetic (llama.cpp, MIT, credited in `core/NOTICE`), not adapted from numz's
    copy of city96's; the `gguf` package, llama.cpp's own, is the tests' reference only;
  - each matrix dequantised on the card just before its multiply and freed after it: SeedVR2
    samples in one step, so once per window, and a block kept on the card holds its quantised
    bytes, not 16-bit ones; its buffers in the planner by measurement;
  - the file checked by its own header, as int8's, and both 7Bs' files pinned;
  - an option, never the default: where the card or the host's memory is short for float16,
    the plan names the smaller files, in a line and in a refusal's way out, the CLI's plan and
    the image server's start alike (design, 2026-11-04), and never changes the file by itself.

  Held to GGUF's own arithmetic, not to numz's run (the user, 2026-11-04, the link to numz cut:
  [Vendored model code](#vendored-model-code)): its dequantisation equal, in float32, to
  ggml's, and its output within the model card's figures for the file, measured against
  float16 as the model card measures it. numz's GGUF path, which the model card's validation
  ran (`models/VALIDATION.md`), decodes in float16: its output is compared once, for the
  record, not matched.

  Built on 2026-11-04 (impl-gguf), on the RTX 5090:
  - the dequantisation equal bit for bit, in float32, to llama.cpp's (gguf-py 0.19.0) on all
    288 block matrices of both files, CUDA's to the CPU's; the blocks swapped give the bits of
    the DiT loaded whole;
  - its buffers measured, 72 MiB beside the output of a 12288x3072 matrix's multiply in
    bfloat16 (8,280 rows), the planner's term; at 1080p every phase at or under its plan;
  - at 1080p, one shot of 239 frames: the DiT 10 to 15% slower than float16's, the models'
    load half as long; PSNR-Y to float16 at the same seed 40.19 dB (int8 50.87; two seeds of
    float16 are 37.25 dB apart); a 4K picture from 1080p in 38 s against float16's 90, the
    models read from a Windows drive;
  - numz's run of the same file, on milestone 1's input at 720p: numz decodes in float16, 3
    to 4 roundings where ggml rounds once, and its GGUF output is 44.72 dB from its float16,
    seedvr2x's 45.69 dB from its own; the two GGUF outputs differ as the two float16 ones do
    (37.3 dB), by the noise draw, the padding and the tail, not by the dequantisation.
- **The sharp 7B is the default, on the user's eyes** (2026-10-07): on 75 windows of 4K and
  1080p crops they preferred it or saw no difference on 67 (it 27, the 7B 8), the grainy first
  film's skin no longer "almost reptilian". At 4K it invents less of the fine texture the eyes
  rejected with the 7B: 2.6–5.7 times the ground truth's fine detail per kind of source on 13
  shots, against the 7B's 3.4–7.3, the same kind of texture, and on the first film 1.0 against
  2.0. No guard gets worse: the same banding and colour after the split, fewer colour fringes
  and less flicker. At ×2 to 1080p the metrics barely tell them apart
  ([colour.md](research/docs/colour.md#step-6-the-sharp-7b-for-the-eyes)). It has the 7B's
  architecture, memory and time.
  At ×1.5, ×3 and ×4 it stays the default, on the user's eyes again (2026-10-24, blind, 34
  places at 1080p and 11 loops: it 9, the 7B 8, the same 14, undecided 3; every loop alike):
  no factor separates them, nor outweighs the verdicts at ×2 and 4K, and a DVD to 1080p,
  ×2.25, sits by ×2. The eyes followed the content instead: on a flat-colour cartoon and on
  live-action faces the 7B was preferred on 6 of 18 places and the sharp on none ("less
  banding in the flat colors", "skin a bit cleaner"). Two clips, one viewer, one seed: no
  rule, a thing to watch on later sets. ×4's −3.5 dB on one clip was one row of its
  letterbox, the sharp drawing the picture's top edge a row high: −0.20 dB over the
  picture's rows. The colour study's scores count the bars, all but ΔE00's lightness and
  colour parts ([colour.md](research/docs/colour.md#what-step-7-recommends)).
- **The regular 7B stays the reference** milestone 1 is checked with: numz's 7B fp16 file, and
  seedvr2x's equal to it, until 2026-11-04; since then the regression's references are
  seedvr2x's own output of it, made per card ([Vendored model code](#vendored-model-code)).
- **Recognised by content.** A model file is checked by its own tensors, not by its name, which
  is what numz goes by (`src/core/model_configuration.py:718-720`): their names and shapes,
  pinned per architecture, and every tensor's dtype, read from the file's header without
  torch, before anything else runs (the resume's comparison, the first pass). Anything but a 7B
  in fp16, the sharp one or the regular one (and their int8 and dynamic GGUF files: above), is
  refused, saying what the file is; so is a file holding other tensors beside the model's.
- **Small cards** rely on BlockSwap and tiling (milestone 3): the 7B fp16 DiT's weights alone
  take 15.35 GiB. Milestone 3 measures how small a card that reaches, 16 GB being the aim:
  there every block is swapped, its weights in pinned host RAM (about 15 GiB of it). numz's
  Q4_K_M, every block swapped, ran 1080p in batches of 13 latents on an emulated 16 GB card,
  and of 5 on an 8 GB one ([vram.md](research/docs/vram.md#recipe-per-card-size-validated)):
  the smaller files, int8 and the dynamic GGUF from v0.1.0 and phase 2's others in v0.2.0,
  make small cards lighter on memory, host RAM and transfers.

#### Phase 2: the other models
A phase of its own, in v0.2.0 (the user, 2026-11-04: v0.2.0 is the multi-platform version and
the one with every model file; int8 and the dynamic GGUF excepted, in v0.1.0: above), settles
which models to keep, which to make again and how, how they differ and by which metrics, and
how users are guided to them. What is known already:
- **numz's registry**, Apache-2.0: the 3B and the 7B in fp16, fp8 (`e4m3fn`; the 7B's file
  keeps its last block in fp16) and GGUF (Q4_K_M, and Q8_0 for the 3B), and the sharp 7B in
  fp16, fp8 and Q4_K_M, all with the one VAE. Its default is the 3B fp8
  (`src/utils/model_registry.py:56`).
  - Running them takes numz's fp8 conversions for arithmetic (its `CompatibleDiT` wrapper,
    `src/optimization/compatibility.py`), its GGUF dequantisation (`gguf_dequant.py` and
    `gguf_ops.py` there, adapted from city96's ComfyUI-GGUF, Apache-2.0) with the `gguf`
    library (llama.cpp's, MIT), the 3B's cache quirk, and the planner's constants per model
    ([vram.md](research/docs/vram.md)).
- **Comfy-Org's own repo** (`Comfy-Org/SeedVR2` on Hugging Face, apache-2.0, "repackaged
  model files for ComfyUI") ships the 3B, 7B and sharp 7B in fp16, fp8 (a plain cast, like
  numz's), MXFP8, INT8 W8A8 with a rotation, and NVFP4 (the 7B 4.76 GB); its VAE is numz's file.
  Its 7B in fp16 holds the positive and negative text conditioning in bf16 beside the model's
  1,128 tensors, so v1's check refuses it. It is made by a GPL converter, never read.
- **numz's fp8 files are plain casts.** Every tensor of the 3B's, and all but the last block's
  in the 7B's, is rounded to `e4m3fn` (3 mantissa bits), with no scale, down to the biases,
  norms, modulation tables, input and output layers and RoPE's frequencies. The 7B's file is
  ByteDance's fp32 master cast straight to `e4m3fn`, bit for bit, not numz's fp16 file cast
  again, which would differ on 0.28% of the values. The 3B's is cast the same way, from
  ByteDance's first 3B weights: ByteDance replaced the 3B's master on 2025-06-22, and numz's 3B
  files, fp16 included, are the earlier one's (635 of 635 tensors). Every 3B figure in
  models.md ran those first weights ([FORMATS.md](models/FORMATS.md)). The Q4_K_M file
  quantises only the 288 attention and MLP matrices of the blocks, 8 per block, 99% of the
  weights, with a scale every 32 weights. Its other 840 tensors, the 6 matrices outside the
  blocks included, are the fp16 file's byte for byte
  ([models.md](research/docs/models.md)). That is why it measures closer to the source than
  fp8: a cast without a scale puts a median 36% of a matrix's weights in E4M3's subnormal range,
  all of the timestep embedding's (15.5% error per weight) and 70–100% of the last blocks' text
  matrices' (up to 16.7%), where one scale per tensor gives 2.65%. One of those 6,
  `emb_in.proj_out` (56.6M values), is larger than any matrix it quantises.
- **RoPE's frequencies are constants of the architecture,** never trained, yet the fp8 files
  hold them rounded: up to 6% off in the 7B's blocks 0–34, and in the 3B's, the 5 lowest of 21
  at zero and others up to 41% off. numz runs the 7B's file on block 35's fp16 values in every
  block anyway, through [bug 24](research/bugs/24-rope-wrapper-late-binding.md). Any file
  seedvr2x runs takes the fp16 files' values.
- **What the measurements found**
  ([models.md](research/docs/models.md): 4 animated clips, a ×2 upscale of a mild
  degradation, against the ground truth):
  - Q4_K_M is as close to the source as fp16, or closer (PSNR-Y +0.11 to +0.49 dB, one seed),
    with a DiT peak of 17.2 GiB against 28.2 at 45 frames of 1080p, for 2–3% more DiT time.
  - fp8 is further from the source on all 4 clips (PSNR-Y −0.25 to −0.58 dB), takes more memory
    than Q4_K_M (20.7 GiB) and saves only 2–3% of DiT time: its weights are widened for the
    arithmetic, so they save memory, not time.
  - The 3B is a different model. In fp16 it is perceptually worse than the 7B on all 4 clips
    (LPIPS and DISTS), and its fp8 file stays close to it. Its DiT is 25–38% faster, but the VAE
    takes most of the run (15 s saved out of 215), and it needs as much memory as the 7B's
    Q4_K_M (17.2 GiB in fp8) or more (20.3 GiB in fp16).
  - The sharp 7B is the closest of all to the source: PSNR-Y +0.40 to +0.67 dB on all 4 clips,
    its seeds apart from 7B fp16's, VMAF up by 1.9 to 3.5, and less colour error. Despite its
    name, it adds no more fine texture than 7B fp16. ByteDance publishes it beside the regular
    7B (`seedvr2_ema_7b_sharp.pth`), without a word about it in either readme.
  - A quantized file moves the output no more than a change of seed does: 40–48 dB from its
    parent at the same seed, against 37–44 dB between two seeds of the 7B fp16 (about equal on
    one clip). A distance to the 7B fp16 alone would overstate what a smaller file loses, so
    each figure is read against the spread between seeds.
  - Fidelity is not quality: the model re-renders, so closer to the source can mean redrawing
    less. Live action and blurrier inputs aren't measured.
- **No 3B in phase 2** (2026-10-08). ByteDance's current 3B master (`SeedVR2-3B` at `37255ff`)
  isn't the first one numz's files hold: on the 8 clips at 1080p their outputs lie 36.5 dB
  apart, as far as the 7B's from the sharp 7B's (35.5), and the current one is further from the
  source on every mean, flickers more and draws more fine texture. Neither 3B in fp16 (6.8 GB)
  comes as close to the source as the sharp 7B's dynamic GGUF (4.8 GB): PSNR-Y 30.7 and 31.4 dB
  against its 32.2, DISTS 0.131 and 0.120 against 0.107, and the user's eyes find both
  systematically worse ([VALIDATION.md](models/VALIDATION.md)). Small cards get the sharp
  7B's 4 GB file.
- **Sources: ByteDance's fp32 releases,** the masters: `seedvr2_ema_7b.pth` and
  `seedvr2_ema_7b_sharp.pth` (33 GB each), `seedvr2_ema_3b.pth` (13.6 GB), `ema_vae.pth`.
  numz's files are 16-bit, so a file made from them is rounded twice.
  - The fp16 rounding is small, about 0.05%, and only matters where it tips a value over a
    rounding boundary of the smaller format. For the reference itself, the 7B's fp32 weights in
    place of numz's fp16 file move the output by 0.38 8-bit levels on average, against 1.90
    for another seed: within the seed spread on every metric
    ([numerics.md](research/docs/numerics.md#results)).
  - Converting from the master costs nothing more, so every file seedvr2x makes starts there.
- **seedvr2x's own files,** made by `models/`'s scripts from the fp32 masters, the small tensors
  and RoPE's frequencies kept in 16 bits, as in the Q4_K_M file. They are prepared ahead of
  phase 2, on the CPU (the user's request, 2026-10-06), validated by GPU runs before
  implementation's next steps, and uploaded with v1's files, every format of both 7Bs, each with
  its measured quality (the user's choice, 2026-10-07):
  - Made, for the 7B and the sharp 7B, reproducible byte for byte, the 840 tensors outside the
    288 block matrices seedvr2x's fp16 file's ([FORMATS.md](models/FORMATS.md); error per
    weight, median and worst):
  - fp8: the 288 block matrices in `e4m3fn` with one float32 scale per tensor (max |W| / 448),
    in comfy-kitchen's layout (weight and weight scale): 2.65% (2.67%); a scale per row gains
    nothing (2.64%). The activations get their scale at run time: multiplied in fp8 (W8A8) from
    the RTX 40 generation on, widened to 16 bits (W8A16) before it.
  - GGUF, made by ggml's own quantize function (llama.cpp's, MIT) and written by gguf-py in
    city96's conventions, which numz's loader reads: Q4_K on the 288 block matrices (numz's
    Q4_K_M layout, 7.35% for both) and Q8_0 (0.56%), everything else in 16 bits. numz decodes
    them in float16, which rounds Q4_K's values twice: seedvr2x decodes in float32. Then a
    dynamic file within Q4_K's bytes: each matrix's type (Q3_K to Q8_0) chosen from an
    importance matrix of each linear's inputs, collected on the GPU over 4 calibration clips
    (as Unsloth's method chooses from a calibration set): mostly Q4_K, the attention's output
    projections in Q5_K, a few in Q3_K, mostly in the text branch. Its importance files are
    published with it, the only reproducible start of the file, their metadata naming no path,
    account or time.
  - NVFP4 for Blackwell, 4-bit weights and activations, in comfy-kitchen's layout (a scale
    every 16 values), each block's scale chosen among 8 to minimise its error: 8.80% (8.94%),
    against 9.45% with comfy-kitchen's own scales, lower on every matrix. At 4 bits, Q4_K stays
    closer per weight: NVFP4's case is its 4-bit multiply on Blackwell, its 4-bit activations
    the risk.
  - INT8 W8A8 with comfy-kitchen's rotation, the fast path on the RTX 20 and 30 generations,
    where fp8 can't multiply: each 256 input columns of a matrix rotated by a Hadamard matrix,
    its own inverse, one int8 scale per row; at run time comfy-kitchen rotates and quantizes
    each input the same way. 0.86% (1.08%), against 1.01% unrotated.
  - The weights need no data: their scales come from their own values. Activations quantized
    to 4 bits are where quality can go, and on video DiTs mostly because their ranges drift
    across the denoising steps; SeedVR2 runs a single step. Should a calibration set be needed,
    the full-reference clips of each kind of source can serve.
  - Kernels: comfy-kitchen (Comfy-Org, Apache-2.0) quantizes and multiplies FP8 (natively from
    sm_89), NVFP4 (Blackwell), MXFP8 (from sm_100) and INT8 W8A8 (from sm_75), its activations
    quantized on the fly, but converts no model. ComfyUI's own code is GPL-3.0, never copied.
    - comfy-kitchen 0.2.37 indexes its fp8 and NVFP4 activation quantizers in 32 bits. From
      2^32 values in one linear's input, the 7B's MLP output projection from 41 frames at
      3840×2160, fp8 W8A8 turns the video to NaN and NVFP4 W4A4 quantizes wrong values without
      a word; int8 indexes in 64 bits. seedvr2x quantizes such an input in row chunks at the
      whole tensor's scale, bit-identical below the limit, until a fixed comfy-kitchen: at 4K
      the validation's fp8 W8A8 and NVFP4 W4A4 runs went through it with no NaN. The report
      upstream is the user's
      ([comfy-kitchen-32-bit-quantizer-indices.md](research/bugs/comfy-kitchen-32-bit-quantizer-indices.md)).
    - Phase 2's runtime starts with INT8 W8A8: the closest 8-bit file after Q8_0, the fastest
      8-bit multiply on GeForce cards from RTX 20, and comfy-kitchen's cheapest activation
      quantizer, fused, per token (its wheels install on 3.13: see the int8 note under
      [Weights](#weights)).
  - **Validated on the GPU** (numz with comfy-kitchen's layers for seedvr2x's safetensors files,
    its own loader for the GGUF ones; [VALIDATION.md](models/VALIDATION.md)), each file against
    its own model's float16 output at the same seed, at 1080p on 8 clips and at 4K on 5 shots
    for every file of the sharp 7B, on 6 for the 7B's (fp8 multiplied in 8 bits on 2; its Q4_K
    files and NVFP4 not yet):
    - Every 8-bit file (Q8_0, INT8, fp8 multiplied in 16 or 8 bits) is as close to its float16
      model as another seed of it, or closer, for both 7Bs, at 1080p and 4K. At 1080p, two seeds
      of the 7B fp16 are 40.6 dB apart; Q8_0 is 56.3 dB from it, INT8 53.8, fp8 50.6 in 16 bits
      and 48.0 in 8. At 4K, two seeds of the sharp 7B are 39.2 dB apart; Q8_0 is 55.5 dB from
      it, INT8 52.8, fp8 49.3 and 46.8. One cell crosses the line there, fp8's flicker in 16
      bits on one shot whose seeds agree closer than the scores print: within, in practice.
    - At 4 bits a file moves the output about as much as a seed does, each in its own way. The
      7B's Q4_K is softer at 1080p; at 4K the sharp's Q4_K and NVFP4 add fine detail to a clean
      live-action close-up, and NVFP4 moves the grainy film's colour before the correction.
      NVFP4 multiplied in 4 bits is clearly worse on DISTS, the only file further from its
      float16 than another seed (on 2 of 5 4K shots). The dynamic GGUF is the closest 4 GB file,
      0.3–0.8 dB closer than Q4_K with the same importance at 4K, and passes there for both
      7Bs. Every 4-bit file of the sharp 7B goes past the line somewhere at 1080p.
    - The user's eyes found nothing to report on the 7B's files at 1080p, Q4_K and NVFP4 W4A4
      included, and saw the sharp 7B's at 4K alike (INT8, the dynamic GGUF, Q4_K, fp8 W8A8 and
      Q8_0 beside float16).
    - The card leads with a pick per memory tier (the user's word, 2026-10-07): the sharp 7B in
      fp16, its INT8 file at 8 GB, its dynamic GGUF at 4 GB. All three pass at 4K.
  - The gain is mostly memory. ComfyUI reports about 2× over fp8 or bf16 on Blackwell, but the
    DiT is about a fifth of a 1080p run here: a DiT twice as fast shortens a job by about 10%.
- **One Hugging Face repo, seedvr2x's own, from v1 on**,
  [`hekmon/seedvr2x`](https://huggingface.co/hekmon/seedvr2x) (the user's plan, 2026-10-05),
  holds every file seedvr2x runs, each made by a documented script: each file's origin can be
  checked, and nothing depends on another party's repo staying as it is. Apache-2.0 allows it,
  with the licence and a notice of the changes; TransNetV2's weights are MIT.
  - v1 seeds it with the 7B and sharp 7B fp16 DiTs and the fp16 VAE, rounded from ByteDance's
    fp32 masters (`ByteDance-Seed/SeedVR2-7B` at `eb0c428`), and TransNetV2's weights (see
    [Shot detection](#shot-detection)): `seedvr2x_ema_7b_fp16.safetensors`,
    `seedvr2x_ema_7b_sharp_fp16.safetensors`, `seedvr2x_ema_vae_fp16.safetensors` and
    `transnetv2.safetensors`. They went up in one upload with phase 2's files and the card's
    table of every file (the user's choice, 2026-10-06): revision
    `c14a2bc4aab04cf38ad9b0d324014c4213f07048`, 2026-10-08, 25 files (v1's 4, phase 2's 14, the
    two importance files, the licences, the notice, the card and `SHA256SUMS`), each one's
    SHA-256 read back equal to `SHA256SUMS` and to its script's pin.
    - The names aren't numz's: numz's downloader deletes a file named like one of its own whose
      SHA-256 differs (`src/utils/downloads.py:216-235`), and seedvr2x's differ by their header,
      so a model directory shared with numz would lose them.
  - `models/`, at the repository's root, holds the scripts that make them. Each records its
    inputs (URL, revision and SHA-256) and its outputs' SHA-256, and runs its check: seedvr2x's
    fp16 files equal numz's element for element; TransNetV2 in PyTorch matches its TensorFlow
    original. A run from the masters gives the same bytes: the files are written in the
    safetensors layout by seedvr2x's own writer, since the library writes the metadata in a
    random order. The scripts run on
    their own, with inline dependencies (TensorFlow only in TransNetV2's conversion), so
    seedvr2x stays the repository's only uv project.
  - Every file is safetensors, TransNetV2's PyTorch conversion included: no pickle, and a
    header the model check reads without torch.
  - The files are made in `models/dist/`, which git ignores, and the user uploads that
    directory as it is (`hf upload`, from the GPU box), with a list of each file's SHA-256 and
    a model card giving the licences and how each file was made.
  - Licences: the repo is `apache-2.0`, as ByteDance's SeedVR2 repos and seedvr2x are, with
    the Apache-2.0 text and a NOTICE at its root. The NOTICE names each SeedVR2 file's origin
    (ByteDance's file and revision) and its change (rounded to fp16; later, the quantization),
    as Apache-2.0 asks of modified files, and each file's safetensors metadata says so too.
    TransNetV2's file keeps its MIT licence, the notice beside it. The card says the files are
    unofficial conversions, not ByteDance's.
  - seedvr2x pulls its files from that repo at a revision pinned in its code, each checked by a
    SHA-256 pinned there too, so a version always runs the same bytes. A local directory
    holding the same files works offline. How (decided 2026-10-09):
    - File by file, only those the run uses: the DiT it runs (the sharp 7B by default, 16.5 GB)
      and the VAE (0.5 GB), the regular 7B only when asked for, TransNetV2's weights (30 MB)
      when the shot detector runs, so not with `--cuts`. Never the repository whole: 122 GB,
      most of it phase 2's files, of which v1 runs only the int8 and dynamic GGUF ones (above).
    - `huggingface_hub`'s download of one file, at the pinned revision (`c14a2bc4`), into Hugging
      Face's own cache, with no token: the repo is public. The library is already in the
      environment through diffusers; seedvr2x declares it.
    - The cache holds only the files downloaded, each once, by its hash. It sits in
      `~/.cache/huggingface` unless `HF_HOME` (or `HF_HUB_CACHE`) puts it on another disk, and
      `HF_HUB_OFFLINE` keeps the network out. The log names it, and before a download the free
      space of its disk is checked against the pinned sizes of every file still to fetch: too
      little is refused, naming the directory, `HF_HOME` and `--model-dir`.
    - `--model-dir` becomes optional: given, the files are read from it by name and nothing is
      downloaded.
    - Each of seedvr2x's own files is checked against its pinned size before it loads and its
      SHA-256 as it loads (below), hashed once per run, the manifest's record reusing that
      hash. A mismatch is refused, naming the file, both hashes and how to fetch it again;
      nothing is deleted.
      - Decided on 2026-11-03 (the user), to build after the image server as one change
        across every load: the CLI's pictures and videos, the image server, the shot
        detector, ComfyUI's nodes (why in [Still images](#still-images), Model files). Every
        model load reads its file once per run, hashing every byte as it reads it, in the
        file's order; the record and the manifest take that hash. The size is checked against
        the pin before the load, the SHA-256 at its end: a mismatch is refused there, before
        any picture or unit is made. Before its load, a model file is read only where nothing
        vouches for it ([Pause and resume](#pause-and-resume)).
      - Built on 2026-11-04 (impl-oneread): the DiT and the VAE are read front to back into
        their tensors' memory in 8 MiB pieces, a thread hashing each piece one behind the
        read, the header, the tensors a load skips and any gap included, so that the digest
        is the whole file's; the shot detector's 30 MB is read once into memory, hashed and
        loaded from those bytes. The check by content still reads each file's header first,
        before torch and the first pass (kilobytes to a few MB, a second open): the data is
        read once. A new video job's pinned file of the right size and other bytes is now
        refused at the end of its load, after the first pass, which is kept, the refusal
        saying so. Figures: [Still images](#still-images), Model files.
    - A file the user names that isn't one of seedvr2x's own (numz's 7B fp16, for one) runs
      when the model check accepts it, its SHA-256 recorded in the manifest and a line in the
      log saying it isn't pinned.
    - The repo's head moved to `502436ca` on 2026-10-08 with a new card alone: no model byte
      changed, and the pin stays `c14a2bc4`.
    - A file downloaded at another revision is taken from the cache by its SHA-256, offline too.
      No token is ever sent, even one the user stored, and seedvr2x sets
      `HF_HUB_DISABLE_TELEMETRY` unless the user has set it. Without a network, a missing file
      is refused after the library's retries, about 23 s.
    - Built on 2026-10-09: the first pull on the GPU box fetched the three v1 files, 33.46 GB, in
      746 s, and the milestone-1 regression ran from the cache, offline, bit for bit.
  - seedvr2x's fp16 changes no bit of v1's output. numz's 7B and sharp 7B fp16 DiTs and its fp16
    VAE are the masters rounded to the nearest fp16, ties to even: every element of 1,128, 1,128
    and 250 tensors, under the same names, the data sections byte for byte seedvr2x's (the files
    differ in their headers' metadata alone). Truncation would differ on half the elements, a
    cast through bf16 on 87%. numz's 3B fp16 is ByteDance's first 3B master rounded the same
    way.
- **The VAE stays in 16 bits.** Quantizing a model means one of two things, and neither suits
  the VAE:
  - The weights alone, stored in 8 or 4 bits and widened back for the arithmetic. The VAE's
    take 0.47 GiB, so that saves nothing, and widening gains no time: it is why numz's fp8 DiT
    is only 2–3% faster than fp16.
  - The activations too, the values the model computes, so that the arithmetic itself runs in
    8 or 4 bits: that is where the speed comes from.
    - The VAE's work is 3D convolutions (128 to 512 channels, one attention block at the
      smallest size). PyTorch has no fp8 or fp4 convolution (`torch._scaled_mm` multiplies
      matrices), and comfy-kitchen's kernels are matrix multiplies too.
    - In the decoder's last stages, the activations are the picture taking shape, so their
      precision becomes the picture's. In bf16, 8 significant bits, near-white values already
      sit on 8-bit steps ([numerics.md](research/docs/numerics.md#vae-decode-precision));
      fp8 keeps 4 significant bits, NVFP4 2. The latent itself is untouched: its rendering
      into pixels is what would lose precision. In the encoder, the latent itself would.
  - The VAE's memory is activations, about 34 GiB for an untiled 1080p decode: tiling is the
    lever there.
  - The VAE is about four fifths of a 1080p run, so its speed matters most. Its levers are
    `compile_vae` (−16 to −19% of VAE time on numz, open: see
    [Memory planner](#memory-planner)) and, unmeasured, the convolutions' memory layout.
- **What a smaller DiT file buys** is VRAM, for longer windows (fewer joins) and, on small
  cards, less BlockSwap; time only through quantized activations. BlockSwap already gives the
  fp16 weights the same windows, for host RAM and transfers its prefetch should mostly hide.
  So a smaller file is weighed against the 7B fp16 with BlockSwap, at the same window length.
  On the 96 GB card at 1080p, windows are already longer than most shots: the gain is on small
  and mid-sized cards, and at 4K.
- **Checks:** a file kept from numz is bit-identical to numz on milestone 1's input, the 3B fp8
  against numz patched to use the fp16 RoPE values. A file seedvr2x makes is judged against its
  float16 model's own seed spread on every kind of source, by the calibrated rule: a difference
  counts when its 95% interval excludes 0 and it exceeds K times that spread, K = 2.7 with 3
  seeds and 10.9 with 2, the multiple a further float16 seed exceeds 5% of the time. The plain
  rule (K = 1) fails a further float16 seed on 94% of 8-clip runs. A file is read by its count
  of cells past the line, its worst multiple, its distance and the pattern, and the user's eyes
  have the last word. Where the seeds agree to the precision the scores are printed at, one unit
  of that precision stands in for their spread (PSNR-Y and VMAF 0.01; SSIM, LPIPS and DISTS
  0.0001; CAMBI, ΔE00 and flicker 0.001; detail 0.01 of the ground truth's), at 1080p and 4K
  alike.
- **Guiding users:** a table of the files, on the Hugging Face card and in seedvr2x's README
  alike (the user's requirement, 2026-10-06: "to help users choose in their right mind"):
  each file's size, how it multiplies on each GPU generation (W8A8, W8A16, W4A4, W4A16), where
  it is faster and what that buys (the DiT is about a fifth of a 1080p run), and its measured
  quality against its float16 model's seed spread. A second table sets other repositories' files
  (numz's, Comfy-Org's) against seedvr2x's, measured the same way. Then the docs, per kind of
  source (anime, dark, live action…), each figure read against the spread between seeds;
  `--plan` showing what each model gets on the user's own card (window length, BlockSwap, tiles,
  time); and whether the planner may pick a smaller file when the user allows it.

## Input

One input, a video file, made into a list of shots: a source as it is (any codec ffmpeg
decodes, no intermediate master needed) or a lossless master. The cuts come from seedvr2x's own
detection by default (see [Shot detection](#shot-detection)), run as a first pass before the
model's work so the planner knows every shot (time estimate, `--until`, manifest). Or they come
from a cut list.
- The cut list format: one frame number per line, the first frame of each shot except the
  first, `#` comments, no timestamps. Frame numbers are exact on the frame grid. A cut being a
  shot's first frame, the cuts increase and stay within the source: a cut at frame 0, or not
  after the one before it, or past the source's last frame, is refused, and a frame cut twice
  is refused naming both its lines (as the code does; recorded by design on 2026-12-24).
- Numbers and times after the frame number are ignored, so an export carrying scores
  (sptenc's, once it has one) stays readable. A level's name there runs the shot from that cut
  at that level, and any other word is refused (decided on 2026-11-24, built on 2026-11-25:
  [a level per shot](#a-level-per-shot-marked-in-the-cut-list)).
- A machine with no CUDA device is refused before any model file is downloaded or hashed, a
  video's run and a picture's, the driver's count of devices read without torch, as the nodes
  refuse before any download (decided and built on 2026-12-24); the check once torch is loaded
  stays.
- A card the torch build carries no code for is refused by the command line and the image
  server too, by the nodes' rule (NVIDIA's, the library's `runs_on`), before any model file:
  the card's name and compute capability read from the driver without torch, the build's list
  asked of torch. The command line asks it in a child process, so that the allocator is still
  set before torch's import, and caches the answer by torch's installed distribution (its
  version, its RECORD's SHA-256, its location; the child took 0.9 to 2.2 s, the cached answer
  about 10 ms at most, 2026-12-24); the image server asks in its own process, the allocator
  set, before its model files. On the torch both ship (2.14.1 for CUDA 13.0, built for compute
  capabilities 7.5 to 12.0, no PTX) a Pascal or Volta card would fail at its first kernel
  (inferred, no such card run) where it is now refused, naming the card and torch's build and
  saying that it needs torch built for an earlier CUDA, which their locked environments and
  the server's image don't install: no run is promised on such a card (decided with the user
  and built on 2026-12-24).
  The child is given `CUDA_VISIBLE_DEVICES=-1`, which hides the card natively on Windows and
  under WSL2 alike: an empty value hides it under WSL2 but natively showed the RTX 5090, as an
  unset one does (impl-nat-1225; decided on 2026-12-25).
- A directory of segments is no input (the user's decision, 2026-10-05). The source is the only
  gateway, so every cut and every output segment comes from seedvr2x's own detection and
  rules, never from an outside splitter's joins: of an earlier split's 411 joins, 63 scored
  under scdet's threshold of 10 and 14 under 4
  ([scene-detection.md](research/docs/scene-detection.md)). Segments split losslessly can
  be joined back into one file: a directory given is refused, saying how; one that holds pictures
  and no segment is refused saying both ways: a still picture is upscaled on its own, one run
  a picture, and a video's frames go as a video, joined first into a lossless file, never run
  frame by frame; the join's command given only where the video path reads its file as the
  frames are (RGB frames, numbered in order), the way said in words elsewhere (decided and
  built on 2026-12-24). The join must keep the frame grid, as seedvr2x's own assembly does and
  as `sptenc concat` does where it snaps: a file seedvr2x's assembly builds is never refused
  (its own output, read back as a source, is part of milestone 6's acceptance), nor a join
  `sptenc concat` has snapped.
  - ffmpeg's concat demuxer alone gives every frame back, but its joins drift: at 24000/1001 in
    Matroska, 0.77 ms early a join on segments split from one file and 0.31 ms late on segments
    encoded on their own; 0.35 to 0.37 ms at 30000/1001; a whole millisecond where the segments
    hold 24 or 48 frames; nothing at 25 fps nor from MP4. Such a file is refused once it has
    drifted half a frame from its declared rate's timeline, after 21 to 68 joins on the files
    measured (see the frame rate, below). Those figures are ffmpeg 9.0's: its master rounds
    Matroska's frame durations to the nearest tick since 2026-07-21 (642ae726), and 20-frame
    segments joined there drifted 0.166 ms late a join, where 9.0.2 gave 0.834 ms early
    (2026-12-24); the rule is the same.
  - The refusal gives three joins, each a command to copy. By ffmpeg and ffprobe alone: each
    segment listed with its exact duration, its frames over the rate, and every timestamp
    snapped to the grid in one stream copy, tested with that rule. By `sptenc concat`, for
    segments of its split. And, where no stream copy holds (segments that carry audio, MPEG
    program streams, transport streams of a single frame), the pictures remade as an FFV1
    master, numbered at the rate as they come, every one kept. The commands take the rate from
    two shell variables and the segments in name order, stop before ffmpeg on a name holding an
    apostrophe, which the list can't quote (status 1, no file made), and take a directory whose
    name begins with a hyphen.
  - `sptenc concat` declines to snap files whose videos don't start as long after their files,
    or files of different rates, and says so: such a join is judged as any other file. Joined by
    the sptenc of 2026-10-11, segments with AAC audio in Matroska, or whose video starts after
    their audio, came out off the grid and were refused, four files of 37: defects of sptenc's
    snap, fixed in sptenc on 2026-10-12, its fix still to be run on those files.

Cuts matter for quality, not only for the VAE context: see [Pipeline](#pipeline-per-shot).

Decoding goes through an ffmpeg pipe:
- frame-accurate, counting the frames actually decoded (never trusting the container's count,
  bug 11)
- 16-bit RGB, converted by ffmpeg's zscale with every parameter given (matrix, range, chroma
  location, chroma kernel). Each is the tags' value; untagged values are guessed with a
  warning, and the matrix has an override:
  - matrix: BT.709 when the width is at least 1280 or the height above 576, else BT.601.
    That's mpv's rule for untagged video, a player's explicit rule, as seedvr2x's rule (the
    upscale looks like its source in a player) wants. Sizes in between, such as 960×540, count
    as SD.
  - range: limited for YUV (the `yuvj` formats are full); RGB is read full range
  - chroma location: left, the H.264, HEVC and MPEG-2 default. The JPEG family is
    centre-sited, and ffmpeg declares it so (MJPEG in AVI, MKV and MOV, with ffmpeg 6.1.1 and
    n9.0.2), so the tags cover it.
  - chroma kernel: bilinear, zscale's own (`filter=bilinear`, given explicitly), decided on
    2026-10-20 and built that day in place of Catmull-Rom
    (`filter=bicubic:param_a=0:param_b=0.5`, Keys' cubic with a = −0.5, the kernel of step 0's
    resize). A job read with Catmull-Rom isn't resumed with bilinear: the code differs, and so
    does the conversions' fingerprint. No GPU test's reference moved, every one reading RGB.
    Measured on 2026-10-19 on numz,
    8 clips, with `split`'s correction
    ([numerics.md](research/docs/numerics.md#the-decodes-chroma-the-kernel-the-models-input-is-read-with)):
    against bilinear, a source read with Catmull-Rom gives an output whose luma stays within
    the seeds' spread (VMAF higher on 2 of the 8) and whose chroma is further from the ground
    truth: PSNR-Cb 0.17 dB and PSNR-Cr 0.25 lower on average, lower on 5 of 8 clips each and
    higher on none, colour edges 0.16 ΔE00 further, ringing beyond 2 levels 0.37 points more;
    Spline36 and Lanczos further still. The user's eyes, on blind crops of both after `split`
    (8 places on 4 clips, the two 0.5 to 1.9 levels apart on average), saw no difference on
    any. So the measures decide: bilinear's chroma rings less, and every full-reference run,
    colour's study and its correction among them, was fed sources read with it.
  - primaries and transfer: the same on both sides of zscale, so never converted; no dither
  - **zscale is required.** Without it, seedvr2x refuses to run and says how to get a build
    that has it.
  - swscale is no fallback. Measured with ffmpeg n9.0.2, even the bit depth alone differs:
    zscale expands 8-bit RGB to 16 bits exactly (v × 257, white at 65535), while swscale, its
    accuracy flags included, puts white at 65283 (0.4% low), 128 at 32767 and 1 at 256. A
    systematic error on every frame the model sees breaks the rule that the upscale looks like
    its source.
  - zscale expands 10-bit RGB exactly too. At 9, 12 and 14 bits, some values land one code off
    out of 65535, because zimg computes in float32. That is far below the fp16 cast that
    follows, which keeps 11 significant bits.
  - zscale must be fed planar RGB: given packed RGB, ffmpeg puts swscale in front of it, which
    then does the expansion.
  - zimg refuses a frame whose sides its chroma subsampling doesn't divide (an odd width or
    height at 4:2:0, a width not a multiple of 4 at 4:1:1), and a run then failed with the
    reader's "ffmpeg's frames end before frame 0", which names no cause (impl-video-1's
    review, 2026-11-13). Decided that day: such a source is refused at the start, naming its
    size and its subsampling, with the lossless remake that crops it to the subsampling's
    multiple; the library's conversion refuses it already (`yuv.to_rgb`, built that day), and
    so does the command line, before its first pass (built the same day, impl-video-2).
- colour tags read per property from the stream and from the first decoded frame: ffmpeg
  gives the stream the container's primaries, transfer and matrix as a group as soon as the
  container declares one of them, and its range or chroma location each when declared
  (`libavformat/demux.c`, `parameters_from_context`). A value declared on one side is taken;
  declared on both sides and different in meaning, the source is a bad file, refused naming
  both, as a contradicted frame rate is. Two names of one meaning are no contradiction, by
  H.273's tables and ffmpeg's own: `bt470bg` and `smpte170m` are one matrix, BT.709's
  transfer is SMPTE 170M's and BT.2020's, and `smpte170m` and `smpte240m` are one set of
  primaries. They are read, the stream's name kept. The way out of a refusal is the user's:
  a remux setting the container's tags to the frames'; or, when the container is right, the
  bitstream's own fix, whose command the refusal gives when the codec's bitstream filter can
  set every contradicted tag (H.264, HEVC, AV1, VP9, MPEG-2, ProRes and APV have one); or,
  for a YUV source, the matrix given with `--input-matrix`. An MJPEG file its container tags
  BT.709 is refused so: its decoder always says BT.601.
  - The chroma location is the exception. A decoder gives its codec's default where the
    bitstream carries none (left for H.264, HEVC, MPEG-2 and MPEG-4 at 4:2:0, centre for
    MPEG-1), and ffmpeg's encoders and Matroska muxer write their frames' siting: a difference
    proves nothing, and a remux to the frames' would mis-site what ffmpeg itself writes. The
    stream's siting is taken (the container's, else the decoder's), the first frame's where the
    stream has none, and a difference is said in an info line.
- exact rational frame rate, checked against the frames themselves. The first pass (below)
  decodes every frame before the model's work and refuses the source when its shortest and
  longest frame durations differ by more than 1 ms, sptenc's rule, or when a frame lies half
  a frame or more from its place on the declared rate's timeline, counted from the first
  frame: the output is written at that rate.
  - The second test is seedvr2x's own (decided 2026-10-10). sptenc's rule alone passes clean
    timestamps that run at another rate within 1 ms of the declared period: 24000/1001
    declared 24/1 would come out 0.1% short, 3.6 s an hour off its audio, and 48 fps declared
    50, 4% short. Real sources hold their declared timeline: none of 34 Blu-ray, DVD and web
    files measured leaves it.
  - Comparing declared rates alone fails on Matroska: sptenc found a 24/30 fps mix declared
    24/1 for both.
  - Matroska declares a frame's duration, in whole nanoseconds, and ffprobe gives it back as a
    fraction of terms up to 30,000: 60000/1001 comes back as 19001/317, 48000/1001 as 7001/146,
    120000/1001 as 29011/242, from an FFV1 master as from a finished file. Such a reading of N ×
    1000/1001, N a whole number up to 240, is read as that rate, WebM alike, and an info line
    says so (built on 2026-10-12): 86 of the 240 come back as themselves, and taken as given the
    others ran off their grid, 0.76 ms after 4 hours at 60000/1001. MP4 holds the rate itself.
  - Under 6 fps or above 1,000, ffprobe's rate for a Matroska stream can be its guess from the
    timestamps instead: seedvr2x's own master written at 3000/1001 declares 12000/1001, at
    2000/1001 2/1, a master of one frame 1000/1, and was refused when read back, or read at the
    guess. There the stream is read at its frame duration's rate (ffprobe's `avg_frame_rate`),
    an info line saying so where the two differ, and at ffprobe's rate where it has no frame
    duration. So a Matroska stream is read by its frame's duration at every rate, and one whose
    frames contradict it is a bad file like any other: 48 frames at 24 fps under a duration of
    one second, read before at ffprobe's guess, are refused, naming 24/1.
  - A stream read at another rate than ffprobe gives is said to declare ffprobe's rate once; the
    rate rule's messages then say the rate it is read at (the plain refusal's own two sentences
    too, since 2026-10-29).
  - A file whose timestamps contradict its declared rate is a bad file: refused like any
    other, never reinterpreted on seedvr2x's own (the user's decision). The case measured: a
    Blu-ray remux declared 24/1 whose frames step at 24 fps, with one frame in 500 held 62–63
    ms instead of 42, which keeps every frame within ±10.9 ms of a steady 24000/1001
    timeline, its audio's ([seeking.md](research/docs/seeking.md), mechanism 7).
  - The fix is the user's, and seedvr2x guides it. A refusal names another rate in two cases
    only (2026-10-12): the timestamps are that rate's exactly, to one tick of the file's time
    base, over 7 timestamps at least; or, where sptenc's rule fails as there, it is the declared
    rate's NTSC twin, N × 1000/1001 for a whole number N and N for N × 1000/1001, nothing else,
    once it holds every frame within half a frame and the two timelines have parted by a frame
    or more over the file. The message then gives that rate, the largest deviation, and two
    fixes:
    - Remake the file: an FFV1 master at that rate, the other streams copied with it, a clean
      file for every tool. ffmpeg keeps every frame doing so: on that file's first 3,000
      frames, `fps=24000/1001`, `-fps_mode cfr -r 24000/1001` and a plain retiming all gave
      the source's frames in order, none dropped or doubled. The message's command gives the
      rate as an input option (`-r:v:0`), which numbers the frames as they come: on a file
      whose video starts 23 ms after its audio, `fps` dropped a frame and doubled another, and
      `-fps_mode cfr` doubled the first. It costs about 80 GB for that film (0.53–0.55 MB per
      frame, against the source's 14.5 GB) and a full encode. ffmpeg warns there of two
      codecs named for the video, the copy then FFV1: it is what is meant, and the docs say
      so.
    - Or `--frame-rate R`, an override like the matrix's and the sample aspect's: the frames are
      taken at R, accepted only if every one lies within half a frame of R's timeline, or sits
      on R's grid with places left empty, by the rule of missing frames (below), so none is
      dropped or doubled, and R is recorded as a setting. The same frames on the same timeline,
      without the intermediate file. R is then the job's rate everywhere: the writers, the
      segments' merge rule, the manifest.
  - Why a rate is named so narrowly. Named by half a frame alone, as first built, a short file
    was offered every multiple of 1/12 fps (109/12 fps for one), and by R × 1000/1001 of any R,
    fifty one-second segments joined 1 ms late were named 24000000/1002001 fps. And a few frames
    whose rounded steps happen to be equal were named a rate that isn't theirs: on 17 common
    rates, up to 4 frames in milliseconds, 5 in 90 kHz ticks and 6 in microseconds, which 7
    timestamps clear. Not every rate: 165 fps in milliseconds is still named 500/3 up to 17
    frames, and `--frame-rate` then holds every frame to half a frame of the rate given.
  - Anything else that sptenc's rule refuses, frames missing on the grid aside (below), keeps
    sptenc's refusal as it is, a variable frame rate or a declared rate that isn't the frames'
    own: no rate is named and `--frame-rate` isn't offered, a rate found by fitting being a
    guess. `--frame-rate` still takes such a file at a rate the user knows, checked as above.
  - The twin and a join. Timestamps can't tell a join of one-second segments by ffmpeg's concat
    demuxer from a mislabelled file: fifty segments of 24 frames at 24000/1001, one join 2 ms
    early, lie within 1.3 ms of 24/1's timeline and are named 24/1. So a refusal that names the
    twin says first that such a join reads so too, and is joined again on the frame grid, as a
    directory's refusal says how. It said so in both directions until 2026-10-29; since then
    only where the twin rule names the whole rate N for a file declared N × 1000/1001, never
    the exact rule, the one way a join was seen to read (decided on 2026-10-12, worded so on
    2026-10-28). Segments at a whole rate last whole
    milliseconds, and a Blu-ray remux declared 24/1 that runs at 24000/1001, the case this
    guidance was made for, is no join.
  - When the timestamps follow no rate exactly, as a file joined by ffmpeg's concat demuxer
    does, timestamps alone can't tell a drifting join from a retagged file: the message says
    how far the frames wander and from which frame, and the ways out are a join that keeps the
    frame grid, or the remake at the declared rate. `--frame-rate` can't hold there. Met on a
    real source on 2026-11-11 (impl-box-3: an episode's 156 lossless segments joined so,
    18,395 of its 34,548 frames half a frame or more off their places from frame 15,909, up to
    39.9 ms): the first join the message gives, each segment's exact duration and every
    timestamp snapped to the grid, made a file seedvr2x read, its 34,548 frames and 1,440.94 s
    the disc's.
  - Missing frames are filled, not refused (decided with the user, 2026-10-10). Frames that
    sit on the declared rate's grid with places left empty, as when a decoder drops a
    keyframe's leading pictures (found on a Blu-ray episode: two frames right after its first
    frame, [seeking.md](research/docs/seeking.md), mechanism 1), have one reading, the
    one a player shows: the frame before the hole, held. seedvr2x repeats that frame in each
    empty place, says so (the frame, the hole's length, how many holes) and records it: the
    output keeps the source's length and stays with its audio. A contradicted rate has two
    readings, which is why it is refused; so is a frame off the grid, a variable frame rate.
    - By seedvr2x's own rule, from the frame index, not by ffmpeg's constant-rate mode: that
      mode fills holes, but also drops and doubles frames elsewhere on its own judgement (it
      doubled the first frame of a file whose video starts after its audio), and "no frame
      dropped or doubled" could no longer be checked.
    - A file whose encoder dropped repeated frames on a constant grid is read the same way,
      each drawing held as it was. The share of filled places is said, however large.
    - The rule, as built (2026-10-11). A jump in the timestamps is refused first. No hole is
      looked for where sptenc's rule passes: the strict test judges. Where it fails by the
      spread of the frames' steps, or under `--frame-rate` when R's timeline doesn't hold, each
      frame takes its nearest place counted from the first, and the file is refused when a frame
      has no timestamp, lies exactly between two places or shares one. A step over k places must
      last k frames to within half a frame, and to sptenc's 1 ms a place. And the steps' spans
      must share no divisor above 1: frames at 12 fps declared 24/1 stay a contradicted rate,
      named 12/1, not a film half missing. Anything else keeps the refusal it had.
    - Frame numbers count places from there on, everywhere: the frame index, the shots, the
      segments, the cut list and `--cuts`, the manifest. The cut list's header says so for a
      source with holes: a list made by a tool that counts decoded frames is off by the frames
      missing before each cut. A finished file and a `--segment-cmd` output get a frame for each
      place.
    - A warning says it on every run: the first hole, how many there are and the places filled;
      from a tenth of the places, that an encoder dropping repeated frames leaves such a file.
    - Kept as built: a join whose step is a whole number of frames reads as such a file does,
      the frame before each gap held; frames missing before the first frame or after the last
      aren't seen; and a file with holes on its declared rate's twin's grid isn't named the
      twin: it is refused as a variable frame rate, and `--frame-rate` with the twin reads it.
    - The episode it was decided for is read whole: 99,585 frames, two of them filled right
      after the first.
  - The pass costs one software decode: 171 fps on an HEVC master, 730–2,360 on 1080p H.264
    (a 26 Mbit/s Blu-ray: 735 on 16 threads, about 4 min for a 2-hour film), and 204 fps on
    16 threads, 315–326 on 48, on a 4K UHD HEVC remux: at least 19–30 min for a 4-hour film
    ([seeking.md](research/docs/seeking.md),
    [scene-detection.md](research/docs/scene-detection.md)). The shot detector and idet
    join it (see [Shot detection](#shot-detection)).
  - Built on 2026-10-10 as one ffmpeg process that keeps the source's timestamps (`-copyts`),
    each of its jobs an output of its own: the frames' CRC-32 for the index (ffmpeg's
    `framehash`), idet, and the shot detector's 48×27 frames. The decoder's own log ties each
    error report to its frame. The index costs a pass about 5% (581 and 1,223 fps against 612
    and 1,282 on two 1080p H.264 files), idet 1.4–3.2% at 1080p. At 4K idet is the pass's
    bottleneck, a ProRes 4:2:2 10-bit pass falling from 190 to 98 fps, and it reads every
    frame all the same: a 4-hour 4K film's pass stays about an hour, against days of GPU
    time.
  - Software, not NVDEC (the user asked). The decode is about 0.03% of a run (1.4 ms per
    1080p frame against about 4 s of GPU time), seen only as the first pass's wait. The frame
    index's CRC-32s must match every later read: H.264, HEVC, AV1 and VP9 decode bit-exactly
    by their specs, but MPEG-2 and MPEG-4 Part 2 allow IDCT differences, so a hardware first
    pass could disagree with a software read. NVDEC also lacks FFV1 and some profiles on some
    generations, so a software path stays anyway.
- interlacing: refused when the field order is neither progressive nor unknown (sptenc's
  rule)
- frame-exact reading from any frame, through an index the first pass builds
  ([seeking.md](research/docs/seeking.md)):
  - The first pass, which decodes every frame anyway, records each frame's timestamp, a CRC-32
    of the decoded picture and whether the decoder reported an error on it, plus the keyframes'
    timestamps from a packet scan. Frames are counted as they arrive, never from ffmpeg's own
    counters, which restart when it rebuilds its filter graph mid-stream.
  - Reading frames n to m (a resumed job's first unfinished shot, later another process's
    range) seeks to the keyframe one GOP before n's own, selects by timestamp, and checks every
    frame against the index, its timestamp and its CRC-32. A mismatch starts again one
    keyframe further back, doubling; the last resort decodes from the start and counts. n's
    own keyframe is the last whose timestamp is at most n's. A frame before the third
    keyframe, or after one the first pass flagged as damaged, is read from the start at once.
  - Why every part: seeking to n / fps missed on 6 of 10 real sources, by up to 142 frames on
    a Blu-ray declaring 24/1. The exact timestamp lands late on open-GOP leading pictures, and
    keyframes that aren't valid entry points (6.7% and 8.3% on two Blu-ray remuxes) return
    wrong pictures with the right timestamps. One GOP early and selected by timestamp was exact
    on 538 of 540 targets outside one passage of dense keyframes, where the CRC-32 caught what
    it missed.
  - Cost: 0.04–0.23 s per read on DVD, Blu-ray and web H.264, 1.3 s median and 16 s worst on a
    long-GOP HEVC master, against 1.2–17 min to decode a 2-hour source to its end. The CRC-32
    takes 0.47 ms per 1080p frame, which keeps up with the first pass on one thread.
  - The index is written once with the first pass's record, beside the manifest, which names
    it by its SHA-256; a resume trusts it as it trusts that record. It holds the shot
    detector's probabilities too (see [Shot detection](#shot-detection)). Its rows are
    places: where frames are missing, a held row carries the frame before it, with its
    checksum and error flag, and the file is then at version 2, which older code refuses;
    without one it is version 1's, byte for byte.
  - Built on 2026-10-10 and exact on measurement's real sources: 704 targets in 22 cases,
    every one at the first try but 9 in a passage of dense keyframes (8 keyframes back at
    most, 0.34 s at worst) and 2 damaged frames, read from the start. A read takes 0.15–0.27 s
    (median) on Blu-ray and web H.264, and 1.24 s on a long-GOP HEVC master, 16 s at worst.
  - A damaged frame doesn't decode the same way twice: ffmpeg's frame threads conceal it
    differently from one decode to the next. On a real Blu-ray remux, three first passes gave
    one damaged frame three CRC-32s, and flagged it in two of them only. So an index can hold
    a frame that no later decode gives again, flagged or not. Read from the start, a frame at
    its place with its timestamp is therefore taken as decoded whatever its CRC-32, with a
    warning; a wrong timestamp, a missing or an extra frame still fails, and seeks stay
    strict. One decoder thread settles it for H.264 and MPEG-2, not for HEVC (2026-10-21,
    [seeking.md](research/docs/seeking.md)): on one thread, 8 of 8 copies decoded their
    damaged frames the same every time, and a read started at a damaged frame's keyframe, or up
    to 3 before, gave the start's pictures on 60 of 60 reads in 5 of them; HEVC repeated on one
    thread in none of its 3 copies. A real file's damage doesn't always repeat from its own
    keyframe (2026-10-22): the Blu-ray remux's last damaged frame, a B-frame right after its
    last keyframe, an IDR, so referring to nothing before it, came out another way decoded
    from that keyframe, the same every time, and as from the start from 1 to 3 keyframes
    back. A read starts one keyframe before a frame's own, so it holds there too.
  - **One decoder thread isn't built** (decided on 2026-10-22,
    [seeking.md](research/docs/seeking.md#the-first-pass-on-one-decoder-thread)): it would
    make the decode the first pass's slow part on HD sources. On the 99-minute Blu-ray remux
    (H.264, 142,477 frames), the pass's ffmpeg command (the decode, the hashes, idet and the
    detector's small frames) took 1,024 to 1,035 s on one thread against 143 s on the default
    threads, 7.2 times; the shot detector, which hides
    the decode today (the pass 158 s), would wait on it, the pass about 1,029 s (projected).
    On a DVD it costs nothing (18 s, within the detector's 45 s). For
    that, the same picture in every read at 2 frames of 142,477, on H.264 and MPEG-2 only. So
    damaged frames stay as built: read from the start and taken as decoded, with a warning,
    and a resume is bit-identical for a source that decodes the same each time (see
    [Pause and resume](#pause-and-resume)). The reads' `-threads 1` sets their encoders (the
    hashes'), not their decoder, whose setting would go before `-i`.
  - Real open-GOP HEVC in MKV is tested (an x265 encode: one IDR, then 435 CRA, 54 leading
    pictures): frame-exact on 136 targets, 96 of them around every leading picture, at 0.21 s
    per read. A decode started exactly at a CRA outputs none of its leading pictures and says
    nothing, but every later frame is right: frames go missing, never come out wrong. Starting
    one GOP early avoids it, and the CRC-32s would catch it.
  - Real VOB, broadcast TS, open-GOP MPEG-2, open-GOP HEVC in MP4 and TS, and BLA pictures
    aren't tested yet. The check covers them: a wrong or missing picture fails its CRC-32, and
    the read falls back.

ffmpeg does every colour conversion, in and out: seedvr2x pins its parameters rather than
reimplementing them. A startup check refuses a build lacking any filter, encoder, decoder or
muxer the passes use (zscale, idet and ffv1 among them; for a finished file, the concat and
Matroska demuxers and the `setts` bitstream filter too), or one whose `setparams` lacks
`chroma_location` (ffmpeg 7.1 and later have it), saying which. Tests verify its conversions:
round trip, white at 940, black at 64, chroma siting.

Every zscale runs on one slice, with libavfilter's per-filter option `threads=1`, in the decode
and in the `yuv420p10le` writer alike
([numerics.md](research/docs/numerics.md#the-masters-chroma-420-kernels-and-zscales-slices)).
By default, ffmpeg cuts zscale into slices, one per CPU the process may use, and each slice is
a zimg graph of its own:
- A `yuv420p10le` master then changes with the slice count, so with the machine, on the rows at
  the slices' edges, where the vertical chroma filter stops: on real frames up to 1.7% of its
  chroma samples, by up to 13 ten-bit codes (on a random frame 5.4%, by up to 75). Every count
  from 1 to 16 gave other bytes.
- A 10-bit 4:2:0 source reads off the exact conversion from 4 slices on, on every row: on real
  frames nearly every sample, by up to 0.57 level; on a random frame up to 49 levels. Why at 10
  bits and not at 8 is not known: an 8-bit source reads exactly at any count, which is why
  nothing so far showed it.

One slice costs 2.3–2.6 ms per 1080p frame, against about 4 s of GPU time. Reproduced with
seedvr2x's own chains on the 48-CPU box: with `threads=1`, 48 slices give the one-slice bytes,
both ways. A test holds the chains to that at 1080p, on 1 and 16 threads; the writer's graph is
a `-filter_complex` one, whose slices follow `-filter_complex_threads`, not `-filter_threads`.

### Shot detection
Shot detection is the biggest quality lever outside the model, and what both workflows start
from (see [Two kinds of users](#two-kinds-of-users-both-first-class)). The detector was chosen
on the user's labels: 130 candidates in two rounds, drawn where the detectors disagree, shown
blind ([scene-detection.md](research/docs/scene-detection.md#decision-brief), jointly with
[cuts.md](research/docs/cuts.md#what-it-means-for-shot-detection)).
- **The detector: TransNetV2**, the official model (MIT): its PyTorch code vendored, its
  weights converted from the official TensorFlow ones by its own `convert_weights.py` (PyTorch
  matches TensorFlow within 5.1e-7, with the same detections), saved as safetensors by
  `models/`'s script and pulled from seedvr2x's Hugging Face repo (see [Weights](#weights)).
  - It reads every frame of the first pass's decode, scaled to 48×27 as its official extraction
    scales them (ffmpeg's default scaler; another scaler is untested), on a fixed number of
    threads, 4, so that its input doesn't depend on the CPU count. A test holds the scaled bytes
    of 18 pixel formats to be the same on 1 thread, on 4 and on ffmpeg's own count, and one
    thread, as first built, capped a fast pass at about half its speed (820–843 fps against
    1,427–1,474 on 1080p cartoons).
  - It runs on the job's GPU, idle during the first pass, 4 windows a forward, and gives its
    memory back before the models load (0.56 GiB allocated at its peak, 0.66 reserved). Its
    weights (30 MB) are fetched and checked only when it runs, so not with `--cuts`.
  - Built on 2026-10-10. On the CPU, seedvr2x's first pass gives measurement's probabilities
    bit for bit on its 11 single-file sources. On the GPU they differ by 1.04e-06 at most,
    and every cut list and possible-cut list is the CPU's. On the power-capped card it scores
    810 fps under sustained load, 107 s per hour of source, and is then a fast pass's bound
    (723–808 fps on five films, where they decode at 807–1,126); where the decode is the
    slower, 2,200–2,500 fps. On the CPU, 490–575 fps on 16 threads, 2.5 to 3.3 min per hour.
    Those passes had the scaler on one thread: on four, the pass with the detector on the GPU
    ran at 779–899 fps on the five films and 1,403–1,480 on 1080p cartoons.
- **A cut:** a detection is a run of frames whose single-frame probability (the sigmoid of
  TransNetV2's single-frame head) reaches the threshold, one per run, at its peak. The cut is
  the frame after the peak: TransNetV2 marks the outgoing shot's last frame (offset −1 on 98%
  of the sure cuts). Every detection starts a shot, however short: no burst filter and no
  minimum shot length. A short shot is better run alone than merged into its neighbour, from 1
  frame on (10–21 dB·frames of PSNR-Y), and real cuts come 1–3 frames apart in action anime.
- **The threshold is 0.3 by default**, confirmed by the second round. Against 0.5 it misses an
  estimated 92 cuts per hour of animation instead of 122, and 19 per hour of live action
  instead of 70, for more false cuts (animation's precision 0.82 against 0.89). A miss costs
  fidelity (5–31 dB·frames of PSNR-Y on four of six cuts), a false cut none (at most a
  low-frequency step on a continuous shot).
  - `--cut-threshold P` sets it (the user's proposal, 2026-10-06), a setting the manifest
    records: lower where cuts go missing, higher where false ones show. Erring lower is the
    cheaper mistake. It is refused with `--cuts`, whose list replaces the detection.
  - Below 0.3 the trade turns (measured 2026-10-09): at 0.2 or 0.15 each cut found costs 6 to
    14 false cuts on animation and 14 to 21 on live action, where going from 0.5 to 0.3 cost
    2.5 and 0.5; and most misses score under 0.1, beyond any threshold (77 to 81 of
    animation's 92 per hour). 0.3 stays the default. The cut share between 0.2 and 0.3 isn't
    labelled: a third round would tell, should a lower default be wanted.
- **No gate on a picture change.** Its measure, scdet's MAFD at the cut frame (the mean
  absolute difference between that frame's luma and the previous one's, at full resolution and
  native bit depth, in percent), at 2 keeps every labelled cut but adds only 0.02–0.03 of
  precision, and at 3 loses live-action cuts. The lowest real cuts sit at 2.14 and 2.93
  (low-contrast cuts in a slow film) and 2.45 (rolling credits); TransNetV2's false cuts on
  still pictures run from 0.42 to 3.87.
  - Should false cuts on held pictures show in the user's visual review (stitching found a
    unit boundary's step visible on held drawings), the fallback keeps a detection only at a
    MAFD of 1.5 or more, 0.6 under the lowest labelled cut.
- **Why TransNetV2:**
  - Live action: recall 0.98 at 0.3, against 0.25 for scdet as sptenc runs it (threshold 10),
    precision 0.84 against 0.89: scdet misses three quarters of the cuts.
  - Animation: recall 0.90 against scdet's 0.84, precision 0.82 against 0.62. scdet bursts by
    construction: its score is the smaller of the frame difference and that difference's change
    from the previous frame, so every new drawing after a held one scores its whole difference
    (351 bursts per hour against TransNetV2's 19). Filtering scdet's bursts loses a third of
    its cuts. PySceneDetect avoids bursts only through its 15-frame minimum scene length, which
    merges real flash cuts too.
  - Its blind spot is fast action anime, inside scdet's bursts: of 14 labelled lone scdet hits
    there, 2 were real cuts (14%, 5–35%) that TransNetV2 scored under 0.1. So it misses about
    60–70 cuts per hour of action anime (25–180 at the interval's ends). Taking them back with
    scdet would bring 6 false cuts for each real one, a burst again: not taken. Such content
    gets its missing cuts by hand, through a cut list.
  - Fast camera work in animation made natively in 4K too: in a fast camera flight, every
    frame differs from the last by as much as a cut does (MAFD 13–16 on every frame), so two
    real cuts between similar-coloured moving shots scored 0.207 and 0.155, while a shot in the
    same flight peaked at 0.232. No threshold separates them there: 0.2 finds 1 of the 2 and 1
    false cut, 0.15 both and 2 false ones
    ([scene-detection.md](research/docs/scene-detection.md#native-4k-animation-cuts-inside-fast-camera-motion)).
    Full-resolution measures missed both cuts as well (scdet 1.8 and 1.3), and on a 1080p
    downscale TransNetV2 scores every frame within 0.016 of the 4K pass: the misses come from
    the motion, not the resolution.
  - Unlabelled: the 548 animated candidates TransNetV2 alone scores 0.1–0.3 hold at most
    about 80 cuts, under 3% of animation's estimated 2,910.
- scdet and PySceneDetect aren't used, and the startup check doesn't require scdet. idet stays,
  for telecined sources declared progressive.
- The first pass's record keeps TransNetV2's per-frame probabilities (its single-frame head),
  a column of the frame index, and the cuts derive from them and the threshold: another
  threshold gives its cuts without a second decode or detection. A resume trusts the record.
- A cut list given with `--cuts` replaces the detection, and `--plan FILE` writes the detected
  one to FILE in the same format, so that adding or removing a few cuts is an edit, not a
  rewrite. A line holds the cut's frame, its probability, and its time from the file's start,
  rounded up to the millisecond.
  - The possible cuts go in it too, as comments: each run peaking from 0.1 up to the
    threshold, with its probability and timecode. Checking them is a jump to each timecode in
    a player, and keeping a real one is uncommenting its line. `--plan` prints the counts: a
    4.4-minute short made natively in 4K has 61 cuts at 0.3 and 39 possible cuts, and planned
    again at 0.2, with no decode, 76 and 24. On the labelled sources, about 250 possible cuts
    per hour of animation and 100 of live action, about one real cut in 7 to 18 of them.
  - The player is VLC, the user's choice (2026-10-10). Its Go to Time takes whole seconds, and
    it steps forward only: one goes to the time's second, then a frame a key press, and the
    cut comes within the second. Given the list's milliseconds on its command line, VLC lands
    within 3 frames of the cut on a file with B-frames, mostly before it, which a time rounded
    up serves better than one rounded down; mpv lands on the cut frame.
  - `--plan FILE` also writes two playlists beside the list when the shots are detected,
    `FILE.cuts.m3u8` of the detected cuts and `FILE.possible.m3u8` of the possible ones, an
    entry a cut, from a second before it to three after, so that VLC goes from one to the next
    with no time to type (the user's go, 2026-10-10). None is written without a cut of its kind,
    an older one then being left and said, and none with `--cuts`. FILE and both playlists are
    held to the same refusals, compared with the source, the cut list given and the output as
    files, not as names. Played in VLC on 19 possible cuts: an entry starts within 3 frames of
    its start, 20 to 26 frames before the cut on 18 of them, and stops from a frame before its
    stop to 9 after; the cut was inside the entry on 19 of 19 in MP4 and in Matroska, on 18 of
    19 with the MP4 played as a list, and on 14 of 19 in MPEG-TS. The detected cuts' playlist
    wasn't played.
  - A possible cut inside a run that holds a detection isn't listed, the run being the
    detection's (0 to 7 such runs per labelled recording).
- The milestone-1 regression's clip holds two cuts at 0.3 (0.324 and 0.388: two short shots at
  its end, which numz's one batch runs through). Its runs pass `--cut-threshold 0.5`, the
  detector running all the same.

### Colour and shape, SD sources included
The rule: the upscale must look like its source in any given player.
- **Matrix:** BT.709 for the `yuv420p10le` master at HD sizes and above, whatever the source's
  (BT.601 for SD). Players read the tag, or assume BT.709 at HD sizes, so this is what keeps
  the colours identical everywhere.
  - Below HD, by the same mpv rule (width under 1280 and height up to 576), the master is
    BT.601.
  - It is tagged as the source is when the source says `bt470bg` or `smpte170m`, which have
    the same coefficients; otherwise it is tagged `smpte170m`.
- **Primaries and transfer:** copied as the source declares them (untagged stays untagged),
  never converted.
  - Converting the gamut (SD's SMPTE 170M or BT.470 BG to BT.709) changes the RGB values
    themselves. Most players ignore the primaries tag, so they would show the upscale
    differently from its source.
  - A gamut conversion is a grading choice, for the user's own tools.
- **Shape:** the declared sample aspect is honoured (with an override for broken tags), and the
  output has square pixels at the source's display aspect.
  - The masters and a `--segment-cmd`'s stdin declare no sample aspect: square by omission, as
    every reader tried takes it. Declared 1:1, every FFV1 packet would change for nothing
    (kept on 2026-10-28).
  - Players honour the sample aspect. numz ignores it (OpenCV), so its upscale of a 16:9 DVD
    comes out 16% too narrow (NTSC) or 30% too narrow (PAL).
  - The ITU-R BT.601 question of 704 or 720 active pixels (≈ 2%) is left to the stream's
    declaration.
  - The correction is only a different target size for the input resize (step 0 of the
    [Pipeline](#pipeline-per-shot)).

### Banded sources: `--deband`
Decided by the user on 2026-11-09, on impl-win-4's renders of the user's dark animation's sky
(240 frames at 540p, x2 to 1080p, seed 42, both 7B models; measured on 96 of the frames).
- **What the model does with banding.** An 8-bit source's smooth gradient comes in steps of
  one code, about 0.4%, which no eye sees in the source; both models, at `standard` and at
  `maximum`, draw them as contour lines across the sky, which the eye sees (on high-pass
  pictures, read by eye and not measured, the outputs' lines show at a gain of 10 where the
  source's steps need 40). The likely trigger is a compressed source's wide flat plateaus
  with hard borders, the grain that would hide the steps taken off by its encoder (inferred,
  not isolated).
- **Measured** (the terraces left in the sky: a band-pass's robust spread, in 8-bit codes).
  ffmpeg's `deband` on the input at 16 bits (`format=yuv420p16le,deband`, so that its
  in-between values stay, the CLI reading every source at 16 bits) brought the open sky under
  the plain bicubic's (0.36 against 0.47, the unfiltered runs' 0.59 to 0.64), and the sky by
  the tower's and the clouds' edges too (0.56 against the bicubic's 0.72 and the unfiltered
  runs' 0.81 to 0.84). ffmpeg's `gradfun` (8 bits, dithered) cleared the open sky less (0.40
  to 0.46) and left lines by the edges, as the eyes saw. A stronger `deband` turned the dark
  mountain to speckle (its edges +38% on the input), and numz's input noise (ffmpeg's `noise`
  standing in) hid the steps under grain without smoothing them.
- **The user's eyes:** `deband` first, no terrace left and the mountain closer to the
  original without blur (the model's texture there had been too prominent: its edges 26 to
  28% under the unfiltered runs'); at `maximum` the best clip, for the sky, the mountain and
  as a whole, but with a speckle along the clouds' borders. `deband`'s `blur` compares a pixel
  with the average of its four random references, which near a border can straddle it and
  average close to the pixel, which then takes a mix of both sides; with `blur=0` each of the
  four must be within the threshold. By the edges, on the input, `blur=0` changed 50% of the
  pixels against 69% and left 44% less speckle, the open sky within 4% of the default's; its
  output at `maximum` keeps the sky (0.38) and most of the mountain's texture (its edges 8%
  under the unfiltered run's), the clouds' borders crisp, and the user's eyes saw less noise
  by the clouds' edges than with the default (2026-11-10): `blur=0` is where the study
  starts. A smaller `range` (8) let the terraces back (+21 to 22%).
- **Decided:** an input deband becomes an option, never a default. Some sources can't be
  restored cleanly without it, this one among them; on others it may take thin faint lines
  or fine gradients for banding. One switch, `--deband`, at a measured setting, named levels
  only if the material needs them (Goal), the users' documents saying when to take it.
- **Before any code, a study:** more material (bright animation with clean lines, live
  action, film grain, bright scenes), the setting, starting from `blur=0`, the eyes, and
  whether the plan can tell a banded source (8 bits, wide flat areas with hard borders) and
  say that `--deband` may help, as the size line names the `--resolution` that keeps the
  source's size. Every read must give the same frames, a resume reading a shot from its
  first frame: checked on this clip on the CPU (impl-win-5, 2026-11-10), a read by the
  reader's seek from frame 144, standing for a shot's start, against the same 96 frames of a
  whole read, by framemd5, at 16 bits and after the CLI's conversion, the default and
  `blur=0`: equal in every comparison, ffmpeg's threads its own or one. The clip is
  all-intra, and that the filter keeps nothing from one frame to the next is inferred, not
  read: the study's sources are checked the same way.
- **The study, measured** (impl-box-1, 2026-11-10 and 11, on the GPU box's CPUs): 295
  excerpts of one shot from 8 sources, each brought to 540p as the full-reference clips'
  inputs are (a bicubic downscale, then an 8-bit x264 encode): the downscale and the encode
  make most of the bands, as they would in a low-resolution source (the 1080p excerpts score
  far lower). Banding (CAMBI, libvmaf's banding score, at 4.5 or more) sat in dark shaded
  animation, a TV series' (12 excerpts of 46) and a film's (8 of 50), in a live-action
  film's near-black haze (5 of 12) and in another's dark scenes (3 of 40); none in a third
  live-action film, a cel film with its grain, a bright cartoon or a painted short. CAMBI on
  the input tells those scenes from the rest (an AUC of 0.997 on 65 excerpts labelled by the
  study's own eye, not blind and not the user's, 0.948 with 5 doubtful ones counted banded;
  at 4.5, 11 of 11 banded, the lowest at 4.84, with one false alarm in 54), but the user's
  banded clip scores 2.12, as the negatives do, and at 2 the scan fires on 80 excerpts of
  295: no line of the plan says that `--deband` may help (decided on 2026-11-11), the
  documents say when to take it. Every read gives the same frames on five inter-coded
  sources (H.264, a shot starting inside a group of pictures, both settings, before and
  after the conversion): 60 comparisons, all equal, so the filter keeps nothing from one
  frame to the next. Its renders (four banded scenes, four at risk: thin faint lines on
  grain, flat bright fields, live action's grain, painted gradients; and the user's clip,
  each at `maximum` with and without `blur=0`) wait for the user's eyes.
- **The eyes' verdict** (the user, 2026-11-11, the renders' lossless copies side by side): the
  deband taken on animation with banded gradients (the series', the film's and the user's
  clip: the terraces gone, the lines kept, the user's clip's dark vegetation a little softer,
  fine for animation), refused on live action (the films' dark scenes lose too much detail, at
  lighter thresholds too), next to no difference on the scenes at risk. Lighter thresholds at
  `blur=0`, the same renders at 0.012 and 0.008 against 0.02: on animation the eye could not
  choose between them, the user's clip keeping its sky at 0.012 and differing at the clouds'
  edges alone, seen paused and zoomed. Measured on five of the 540p inputs (the painted short,
  the series' and the film's scenes, the user's clip and a live-action one), 0.012 moves 1.4
  to 3.5% of the luma samples by more than an 8-bit code, 0.02 3.8 to 8.2% and 0.008 0.5 to
  1.3%; the study's terrace score falls as far at 0.012 as at 0.02 on the series' and the
  film's scenes (0.145 and 0.128, from 0.331 and 0.315; 0.148 and 0.129 at 0.02), on the
  user's clip a little less (0.563, from 0.691; 0.477 at 0.02), its sky fixed to the eye all
  the same. Decided on 2026-11-11, the user leaving the choice to the measures: `--deband` at
  0.012 on all four thresholds, `blur=0`, the documents advising it for animation with banded
  gradients and against it for live action. The painted short, whose fine shadows 0.02 took
  (seen side by side), keeps them at 0.012, a little more precise (the user, 2026-11-12: its
  three renders made on one card, the input alone differing). Built on 2026-11-13
  (impl-batch-1), the documents advising it so.
- **Then the CLI:** ffmpeg's own `deband` in the reader's chain at 16 bits, before the RGB
  conversion, and that conversion built from the 16-bit format: its chain begins with the
  source's own planar format (`yuv420p` on this clip), which after `deband` would cut its
  output back to 8 bits (impl-win-5). Its setting in the job's settings and record (it
  changes the output). Built on 2026-11-11 (impl-deband-1) at `blur=0`, before the eyes'
  verdict on the study's renders, the setting one constant whose string the settings and
  the record hold, so that they say what ran. zscale brings the frames to their 16-bit
  format exactly, their matrix, range and siting kept (a limited range shifted, a full range
  scaled, where swscale's full-range expansion is not exact); a conversion without it is the
  chain of before, byte for byte. Every read takes it: the model's frames, the input copies
  and a copy made again, the calibration, a resume; the first pass doesn't, so the cuts are
  the source's. `yuv411p`, `yuv410p` and `yuv440p` are refused with it, ffmpeg having no
  16-bit format of their subsampling, and a picture refuses it, its frames read without ffmpeg
  (a deband in torch for it, once planned, is not since 2026-11-19).
  The settings' key, the record's field (`deband`) and the plan's line are there only when it
  is on, a job without it as before; a resume with the other value is another job, and a
  plan with no unit made is planned again. Every start checks ffmpeg for `deband`, and two
  of its chains are in the conversions' fingerprint, so that a change of the filter alone
  is an environment change for every job: narrowed to the jobs that take it, as inductor's
  modules count only between two compiled jobs (decided on 2026-11-11, built on 2026-11-12:
  the two chains a digest of their own, on a gradient frame, 77 and 88% of whose samples the
  filter moves in a limited and a full range, against 0.32 and 2.3% of the noise frame's (67
  and 80%, against 0.13 and 2.2%, at 0.012);
  run and recorded by a `--deband` job alone, `deband` still required of every build). The
  nodes
  and pictures after: their frames never pass through ffmpeg, so a deband in torch, written
  from the algorithm's description, never from ffmpeg's code (LGPL). None is planned since
  2026-11-19 (below).
- **The model's input precision.** The encoder's input is cast to bfloat16 (from float16 on
  the host), 8 significant bits, in [0, 1], and the resize and the normalisation to [-1, 1]
  after it run in bfloat16 too: about one 8-bit code in the bright half and half a code
  under it, the normalisation bringing the darkest quarter to that half code too (read in
  the code, not measured). Measured on this sky, the casts alone (impl-win-5, at 540p, by
  the terraces' measure above): they keep about 98% of `deband`'s smoothing in the luma,
  `blur=0`'s alike, and all of it in the red, 98% of whose pixels sit in [0.5, 1), where the
  step is one code. That measure blurs at σ = 2, which averages most of one step's rounding
  out. Measured through the resize and the normalisation too (impl-box-1, nine scenes, the
  same measure at the output's size): `blur=0`'s smoothing reaches the model whole in the
  dark tones (99 to 101%) and over all (99 to 101%, a bright cartoon's 95%, 92% in its flat
  bright fields); the few mid and bright tones of a live-action haze, 6% and 1% of its
  frame, keep 55 and 61% of it, lost by the resize itself (the float32 resize alone keeps
  50 to 54%), not by the casts. `gradfun`'s dither reaches it at about half its amplitude,
  as texture, the resize halving it (84% of it in the bright cartoon's flat fields).
- **Dropped as an option** (the user, 2026-11-17; reversed on 2026-11-19, below): `--deband`
  goes, and the deband runs
  inside `--quality animation`
  ([Each frame on its own](#each-frame-on-its-own---quality-deghost)). The eyes found it a
  gain on animation (two dark shaded animations and the user's dark animation) and a loss of
  detail on live action (two films, 2026-11-11), and on an animation that needed none it
  changed nothing (2026-11-16). Its chain, its fingerprint, the settings' key and the record's
  field stay, the level taking them.
- **A switch again** (the user, 2026-11-19), off by default, at every level, the level reading
  its source as it is ([Each frame on its own](#each-frame-on-its-own---quality-deghost)): at
  the level the eyes saw it take from the drawing on four scenes of six and smooth only where
  a source is banded, and the level alone draws far fewer terraces than packed frames. The
  users' documents advise it for animation alone, once a short clip shows terraces without it.

## Pipeline, per shot

0. **Resize** of the input to the output size. The model restores a picture that is already at
   its final size: ByteDance's reference pipeline upsamples first ("Upsample image, model only
   trained for high res."), with torchvision's bicubic (`NaResize`). That is a compiled
   C++/CUDA kernel, not Python code, and seedvr2x keeps it as the default.
   - Other kernels (zimg's Spline36 or Lanczos, through ffmpeg) are a measured choice, not a
     default: a sharper kernel pre-sharpens and rings, and the model takes that for content.
   - To pin: torchvision's bicubic depends on its `antialias` flag (PIL-like a = −0.5 with
     it, OpenCV-like a = −0.75 without), and that flag's default changed in torchvision 0.17.
     Verified with torchvision 0.29.1: `TVF.resize` defaults to `antialias=True`, so NaResize
     runs a = −0.5.
   - The target size follows the display aspect. At square pixels it is the size torchvision
     computes from NaResize's int, and the resize to it is the same call, bit for bit.
   - Measured, the default stays: without antialiasing, worse on 7 of 7 clips; zimg's Spline36
     and Lanczos gain a little on some grainy or detailed clips and cost colour and flicker on
     fast live action ([numerics.md](research/docs/numerics.md)). No kernel option in v1.
   - The frame is then padded to multiples of 16: at least 8 rows reflected from the picture,
     then 16 black rows, all trimmed after decoding (`reflect>=8+black+16`,
     [numerics.md](research/docs/numerics.md#reflectblack16)).
     - numz pads with black alone (8 rows at 1080p, none at 720p), which costs the bottom 16
       rows 3–10 dB. Padding without black, or cropping as ByteDance does, repairs that band
       but makes the whole frame worse on clips without black areas of their own (−0.6 to
       −1.1 dB PSNR-Y): the black rows anchor the model's tone.
     - Reflected rows, then black ones: the bottom band +7 to +13 dB at 1080p and the rest as
       good or better (PSNR-Y +0.29 to +0.40 dB on 3 of 4 clips); at 720p better on all 4
       clips (PSNR-Y +0.07 to +1.03 dB, VMAF +0.9 to +10.2). Effects 1.7–8 times the spread
       between seeds; through `lab` they hold, smaller.
     - At 4K, measured inside a letterboxed film's picture (2048 rows, where numz pads
       nothing, as at 720p): the bottom band +1.9 to +4.8 dB on 4 of 4 clips, but no gain
       across the frame. The rest is worse on 2 clips (−0.94 and −0.38 dB, beyond the seeds'
       band) and within it on 2; LPIPS is better on 3, VMAF on 2, low-frequency colour worse on
       3 (ΔE00 +0.07 to +0.29), which colour correction works on. The rule stays at every size,
       since a second rule would buy nothing measured (one film, 25 frames, colour correction
       off; the latent grid's change, 260 rows instead of 256, isn't separated from the black
       rows).
     - Columns, when the width isn't a multiple of 16, the same way (not measured: outputs are
       mostly 1920 or 3840 wide). It costs 24 rows at 1080p (1,104 for numz's 1,088, +1.5% of
       the tokens) and 32 at 720p.
     - That ends bit-identity with numz on the default path. The milestone-1 regression ran
       with numz's padding through a mode internal to the tests until 2026-11-04 (retired with
       the link to numz), and the new padding was checked
       bit-identical to numz with measurement's `NUM_PAD` patch, as milestone 2 checked the
       stitching. Done on 2026-10-09: bit-identical at 1080p (8 rows reflected), at 720p (16)
       and from a 956×530 input to 1912×1060 (12 rows and 8 columns). A target under 17 rows
       or 16 columns is refused before the first pass: a reflection needs fewer rows than the
       picture holds.
1. **VAE encode** of the whole shot in one causal pass. The VAE already streams in 4-frame
   slices; resetting it at each cut is correct (no context should cross a cut).
   - The frames are read from ffmpeg's decoding of the source at the VAE's own pace: 5, then 4
     at a time. The first latent holds 1 frame and every next one 4, and the causal VAE works
     in those slices anyway. This is not a batch size: the shot is encoded in one pass.
   - The padding to 4n + 1 is made from the frames already read (the last one, repeated: see
     below), so the latent is the one-pass encode's, bit for bit.
   - Only the latents are ever whole in memory, unless the encode is tiled: each tile then
     runs over the whole shot, whose transformed input waits in the shot's scratch (step 3).
     The latent is made in system memory, a slice at a time, and waits there; the shot's noise
     is drawn beside it there (built on 2026-10-16), and a window's slices of both go to the GPU
     at a time (see [Memory planner](#memory-planner)).

   Shots must start at real cuts:
   - each latent packs 4 frames (latent frames = 1 + (frames − 1)/4), so a cut inside a group
     mixes both scenes in one latent
   - windows stitched across a cut would cross-fade the two scenes

   Measured ([cuts.md](research/docs/cuts.md)): a missed cut costs the next shot's first
   frames, mostly through the causal VAE, which carries the previous shot over. It is the
   costliest detection error (see [Open questions](#open-questions)).

   A shot's first frame is encoded alone, the first latent holding 1 frame. It comes out closer
   to the ground truth than the next 8 frames (by 0.04–5.5 dB of PSNR-Y, on 11 shots), but
   re-rendered less by one measure: less sharp on 9 of them, by 3–55%, by the luma's
   Laplacian variance against the ground truth's
   ([cuts.md](research/docs/cuts.md#a-shots-first-frame-prepending-mirrored-frames)), a
   measure the user's eyes contradicted on the latent grid (see [To measure](#to-measure)).
   Prepending 4 mirrored frames, as numz's `--prepend_frames` does, gives it the next frames'
   look for one more latent per shot (2–8% more GPU time per hour of animation), at the cost of
   0.6–2.8 dB of that lead on 7 of the 11: not done. Settled by the user's eyes, blind
   (2026-10-20, 4 cuts, no colour correction on either side): in no loop across a cut does the
   frame right after it look different from the next ones, and the first frame alone looks no
   worse than with the 4 frames before it (better on 2 of the 4, the same on 2).

   A shot that isn't 4n + 1 frames long is padded, then trimmed after decoding. numz mirrors
   its end (`generation_utils.py:651-656`: a shot of 42 frames gets its frames 40, 39 and 38,
   counted from 0) and repeats its last frame only where the padding is longer than the shot
   (:635-648); ByteDance repeats the last frame (`inference_seedvr2_7b.py:178-196`). Decided
   and built on 2026-10-19: the last frame repeated, as ByteDance does. The padded length
   is the same, and the shot's end comes closer to the ground truth
   ([cuts.md](research/docs/cuts.md#a-shots-end-repeating-its-last-frame-against-mirroring)).
   Measured on numz on the 96 GB card, without colour correction, repeat against mirror:
   - 8 clips cut to 42 frames (3 padded), seeds 42 and 43: the last frame 3.4 dB higher in
     PSNR-Y (3.39 and 3.41 by seed) and 21.9 in VMAF, beyond the seeds' spread on 7 of the 8
     clips at both seeds; the three frames before it 0.44 to 0.27 dB higher, the whole shot
     0.16.
   - 1 frame padded (44 frames): the last frame 2.05 dB higher, the one before it 1.10 lower
     (mirror's one padding frame is that one), the two together 0.47 higher.
   - cuts.md's 31 shots run alone (22 to 60 frames): the last frame 1.33 dB higher, beyond the
     spread on 20, lower on none.
   - Over a whole shot, no group lower by PSNR-Y, SSIM, LPIPS, DISTS or VMAF. Against it: a
     slow pan over a near-flat sky, its last frame 0.9 to 1.2 dB lower. A shot of 2 frames is
     padded alike by both.
   - The user's eyes, blind (2026-10-20, 4 clips of 42 frames, no colour correction on either
     side): the last frame better repeated on 3 of 4 (one "way better"), the frame before it
     the same on 3 of 4, no difference in any loop of the shot's last second. On the slow pan
     over a flat sky, the mirrored end picked, uncertainly: the detail it keeps could be noise
     or the water's reflection.
   - As with step 0's padding, milestone 1's regression kept numz's mirror through a mode of
     the tests' own (`SEEDVR2X_TESTS_NUMZ_TAIL`, retired on 2026-11-04). Checked on 2026-10-19
     on a shot of 42 frames
     at 1080p, all 42 frames: bit-identical to numz patched to repeat (measurement's
     `NUM_TAIL`), and in that mode to numz itself.
2. **DiT** on windows:
   - one window per shot when it fits
   - otherwise windows sharing **M = 2 latents** (8 frames). Their lengths are balanced,
     differing by at most 1, with as few windows as the cap allows: 21 latents under a cap of
     6 give 6, 6, 6, 6, 5. A grid of full windows plus a short last one can leave a window of
     3 latents with only 1 new.
   - the shared latents are mixed before decoding with cosine weights (0.75 then 0.25 for
     M = 2), the curve the study measured
   - noise drawn once per shot from the seed, sliced per window. Each latent gets the noise a
     one-window run of the shot would give it, and a shared latent gets the same noise in both
     of its windows. The study reseeded every window instead, so its shared latents mixed two
     different renderings. Milestone 2 kept the sliced scheme: it is 1.2–2.0 dB closer to the
     one-batch run at every offset to the boundaries, with the same boundary steps (see
     [Validation milestones](#validation-milestones)).
     - It is drawn on the CPU (decided on 2026-10-13, the user's go; built on 2026-10-16): by a
       generator of the draw's own, torch's CPU one seeded with the shot's seed, in the latent's
       shape, dtype and memory layout, then sent a window's slices at a time. Drawn on the GPU,
       as numz and ByteDance draw it, the noise followed the card: torch's CUDA generator lays
       its draw out by the card's count of processors, so that for one seed an RTX 5090 and an
       RTX PRO 6000 drew other noise at a shot's size, and the same job gave frames 35 to 39 dB
       apart (PSNR-Y, 66 frames), where SDPA against FlashAttention 2 on one card is 55 to 57 dB
       (found on 2026-10-12). Drawn on the CPU, the noise is the same on both cards, digest for
       digest, and only the noise: the encode, the DiT and the decode each follow the GPU model
       from identical inputs, and one job's frames stood 54 to 57 dB apart on them (2026-10-16).
       One card repeats itself bit for bit, and cuDNN's deterministic algorithms change no bit
       on either: a regression stays held to its card's references. The draw takes 8.8 to 9.0 s
       and 0.99 GiB of system memory for 1,000 latents at 1080p, 12.2 to 12.6 s and 1.42 GiB for
       361 at 4K (a desktop's 16-core CPU), memory the plan counts already, and nothing of the
       GPU; a job resumed on another card draws the same noise. Milestone 1's regression kept
       numz's draw on the GPU through a mode of the tests' own, as it kept numz's padding, until
       2026-11-04, when the modes retired and its references were made again in seedvr2x's own
       defaults; the other references were made again on 2026-10-16, on the RTX PRO 6000.
   - each shot's generator is seeded with the seed plus the shot's first frame index in the
     source.
     - A shot starting at frame 0 gets the plain seed, as numz's single batch does.
     - Shots never share a noise pattern.
     - A shot's output depends only on the seed, its frames and its place in the source, so a
       resumed or re-cut job reproduces the untouched shots exactly.
     - Its encode uses the seed plus its first frame plus 1,000,000, as numz does.
     - numz seeds NumPy, which takes seeds below 2^32, so the highest valid seed depends on
       the source's length. seedvr2x refuses an out-of-range seed before loading the model.
   - one window per DiT call. Batching windows breaks `na.unconcat_coalesce` when their
     window counts differ, and the planner sizes a window to fill the memory anyway.

   [Measured](research/docs/stitching.md) with `lab`: −80% boundary jump against independent
   batches, no softening, output 40.5–40.8 dB from the single-window result, about +3–9%
   compute (the VAE is most of the time).
3. **VAE decode** of the shot: one streaming pass, or tiled when the planner says so.
   - A tiled decode can't stream. Each tile keeps its own causal state over the whole shot, so
     the tiles run one after the other, each over every frame, as numz's do over a batch, and
     a frame is whole only after the last tile.
   - The weighted tiles are summed in a scratch, in bf16: system memory up to an allowance, a
     memory-mapped file in the shot's unit directory beyond it. It takes 12.7 MB per 1080p
     frame and 50.5 MB per 4K frame, the padding included. After the last tile, the sums are
     divided by the summed weights and handed on slice by slice, so colour correction and the
     writers get what a streamed decode gives them. numz's CLI sums a whole batch on the CPU
     and divides it on the GPU: its batches are short, a shot can be any length.
     - Where each step runs changes no bit: the ramp, the multiplies, the sums and the divide
       each give the same bits on the CPU and on the GPU, and six placements gave numz's
       output, with its own offload and without (one card, one torch). seedvr2x keeps the one
       that fits a shot of any length: the weights on the GPU, the sums in the scratch, the
       divide on the GPU slice by slice.
     - The file is allocated whole before use, so that a full disk refuses there, the units
       kept, where a mapping written into later would kill the run, and it is mapped through
       the descriptor it was allocated by, whatever has become of its name. It is removed
       when the pass ends or fails; a kill leaves it, and the resume discards it. One
       scratch at a time: the encode's input, then the decode's sums.
     - The allowance is the planner's to set, from the host's memory (see
       [Memory planner](#memory-planner)). A shot that outgrows it writes its frames' bytes to
       disk once per tiled pass: at 4K with both passes tiled, 101 MB a frame. On a Windows
       drive seen from WSL the file is allocated at 29 MB/s and takes as long again to close
       (18 s each for 509 MB, against 0.005 s and 0.06 s on ext4): there the docs say to
       keep the output on the Linux side. The allocation is glibc's: drvfs has no
       fallocate(2), which says so (EOPNOTSUPP), and `posix_fallocate` then writes the file,
       21.7 to 27.9 s for 512 MiB, where setting its size reserves its room on the drive at
       once, 0.001 s, Windows' free space down by the 512 MiB and the file's blocks counting
       them; writing through the mapping goes at 17 to 25 MB/s there, 1 GB/s on ext4 (the RTX
       5090's machine, 2026-12-01). Decided that day, on Linux (Windows reserves its own
       way), and narrowed on review before it shipped: a file's room is reserved by
       fallocate(2) itself; where the filesystem refuses it (EOPNOTSUPP) and the file is on a
       Windows drive under WSL2 (its device found in /proc/self/mountinfo, 9p with
       aname=drvfs or drvfs, as `--compile`'s cache finds one), by setting its size, kept
       where the blocks then counted (st_blocks) cover it and set back to 0 otherwise;
       everywhere else, and where the blocks fall short, by glibc's writing (a size set
       reserves nothing on ext4, and no other filesystem was measured); every such file the
       same, a run's kept frames and the nodes' scratch among them. Built on 2026-12-01
       (impl-fix-6): 512 MiB on a Windows drive in 0.0007 s against 17.5 s by
       `posix_fallocate`, Windows' free space down by the 512 MiB; past the free space the
       size set itself refused (ENOSPC, 0.0004 s). Run on 2026-12-02 (impl-wsl2-13): the
       fast clip's 10 files of kept frames each reserved so, the pauses before the shots'
       first decodes 2.8 s in all, against 292 on impl-wsl2-11's night with the code of
       before. The writes through the mapping stay as they are: a store written without a
       mapping on such a drive is not studied.
   - The grid and the blend are numz's, bit for bit, in v1: tiles laid from the top left
     corner, a stride of the tile's side less the overlap, a cosine ramp across the overlap on
     the edges inside the picture, in bf16. It gives a bit-identity test against numz. Built
     on 2026-10-11: seedvr2x tiled equals numz tiled bit for bit on milestone 1's input, at a
     1024-px decode, at a 1344-px encode with it, and at 512 px for both; a run killed in a
     tiled encode, then in a tiled decode, resumes bit for bit.
     - A tile that covers the whole padded frame is no tiling: such a pin is refused, naming
       0, the untiled pass, and the planner never plans one.
     - The overlap is fixed at 64 px: the colour study's tiles after `split` and the recipes
       validated per card size ran at 64 (see [Beyond numz's `lab`](#beyond-numzs-lab)), and
       the one pair measured, 512-px decode tiles at 1080p, gained nothing at 128 (38.3 dB
       from the untiled decode both ways, [vram.md](research/docs/vram.md#tiling)).
     - A balanced grid, without the sliver row this one leaves (144 px at 1080p and 272 px at
       4K under 1024-px tiles), is a later change, measured as the padding was.
   - A tiled encode goes the same way, each tile over the whole shot: the transformed input is
     kept in the same scratch, exact, with no seeking back into the source. Its own sums,
     of the half of the encoder's output the latent is made from, wait in system memory
     (0.26 MB per 1080p frame, 1.05 MB per 4K frame) and are divided slice by slice.
   - Streaming a tiled decode slice by slice would hold every tile's causal caches at once,
     8.05 GiB per megapixel decoded ([decode-resume.md](research/docs/decode-resume.md)): a
     later way, for large cards.
4. **Colour correction** against the input (see below).
5. **Write** frames as they come out.

No fallback where latent stitching can't be used, on a card too small for a window of 5
latents: the size is refused (see [Memory planner](#memory-planner)). The alternative measured,
a linear pixel cross-fade over K = 4 frames (−67% boundary jump, mixed frames ~20% softer),
isn't built.

### Several runs of a shot, an option for quality

Decided on 2026-10-20 (the user, on blind stills and loops) and built that day: an option that
runs each shot several times, its latent grid shifted, and takes each frame from the run where
it ends its group of 4. Off by default: it costs as many times the GPU time.
- **Why.** The VAE packs a shot's first frame alone into a latent, then 4 frames per latent
  (step 1), and one latent's 4 frames don't come out equal: the group's last is the closest
  to the ground truth (0.8–5.0 dB of PSNR-Y over the group's second, on 8 of 8 clips by VMAF
  and LPIPS), and on fast motion the three before it carry ghosts, line art doubled. The
  vendored VAE's code shows why (`attn_video_vae.py`, `causal_inflation_lib.py`): its
  encoder halves time twice with causal convolutions padded at the front, so a latent sums up
  its group and a little before it, stamped on the group's last frame; its decoder splits the
  latent's channels into time steps twice, then convolves causally, so the three earlier
  frames are rebuilt back in time from a summary stamped at the group's end. The code shows
  the wiring, not what training made of it. Said to users where they pick the quality since
  2026-11-09 (impl-nodes-7: Upscale Video's quality tooltip, the nodes' README, the CLI's
  README and MANUAL): at `standard` one frame in four comes out closer to the original than
  the three before it, and looks sharper (the measure and the eye kept apart, as "Every
  fourth frame is the model's best" has them), the edges pulsing, most on line art, dark
  scenes and motion, and `maximum` is the fix (the user, 2026-11-08, stepping a dark
  animation at `standard`: its edges sharper and lighter every 4th frame; most users would
  give up before finding the cause alone). The eyes confirmed it on 2026-11-09 for both 7B
  models, on the same animation at `maximum`: the sharp 7B's pulse gone, and the regular
  7B's noise as the camera moves gone or nearly (impl-win-3 and impl-win-4; Open questions,
  "Every fourth frame is the model's best").
- **What.** Run s, for s from 0 to 3, is fed the shot from its frame s; frame f is taken from
  run f mod 4, where it ends its group (frames 0 to 3 each a run's own first frame, a latent
  of its own). Each run is a whole one: its plan of windows, its padded end (step 1), its
  colour correction, and its shot's seed, as measurement's composites took it (the code's
  provisional choice, kept on 2026-10-23). The earlier runs' frames wait on disk until the
  last run's decode puts
  every frame in order: up to (N − 1)/N of the longest shot (three quarters with 4 runs), at
  the 16 bits the master is written from, so no byte of it changes (12.4 MB a 1080p frame,
  49.8 MB at 4K: 37 GB for 750 frames of a 1,000-frame 4K shot). `--plan` says it, and a job
  whose disk can't hold it is refused once its plan is made, before the models load, its first
  pass kept (see [Pause and resume](#pause-and-resume)). The check counts what the job writes
  beside its manifest at a shot's peak: the kept frames, and the scratch file of a tiled pass
  where the plan puts it on disk (one at a time, step 3), at every level, so at `standard` too
  (built on 2026-10-21). The input copy isn't counted: FFV1, its size follows the content, as
  the masters' does. Frames asked for in
  float (`--dump-frames`) are written by the run that makes them.
- **Measured** (2026-10-20, numz, the 8 full-reference clips, seed 42;
  [numerics.md](research/docs/numerics.md#every-fourth-frame-the-latent-grid)): against
  one run, PSNR-Y +2.01 dB and VMAF +10.4 without correction (+1.51 and +7.85 after `split`),
  beyond the seeds' spread on 8 of 8 clips by VMAF, from +0.06 dB on a slow pan over a
  near-flat sky to +3.96 on a dark anime clip; the temporal errors lower on 8 of 8, so the
  runs, which differ as seeds do, don't flicker when mixed. Seeds 43 (8 clips) and 1234 (5)
  gave the same gain within 0.2 dB of PSNR-Y on every clip. Lower at every seed: the bottom 16
  rows of two live-action clips (0.3 to 7.1 dB), their letterbox bars, black within 0.2 of a
  level on average in every version: no eye sees it. The user's eyes, blind: the
  several runs' frames on 8 of 8 stills ("the sharpest, the cleanest; the other is way more
  blurry") and on 4 of 4 loops, 2 of them hard to tell in motion.
  On seedvr2x itself at three seeds (2026-11-22, impl-box-12, the 8 clips at 1080p;
  [numerics.md](research/docs/numerics.md#deghost-and-maximum-at-three-seeds)): `maximum`
  closer than `standard` on 3 to 6 of the 6 animation clips by each measure, and on both
  live-action clips by every one, further on none.
- **At 4K** (2026-10-21, ×2 from 1080p, the 96 GB card, seed 42, 4 shots of a grainy
  live-action film and a painted animation shot;
  [numerics.md](research/docs/numerics.md#in-seedvr2x---quality-at-4k-and-in-the-manuals-example)):
  `maximum` closer to the ground truth on every measure on all 5,
  PSNR-Y +0.09 to +1.98 dB and VMAF +1.3 to +19.1 (its 4K model), the temporal errors lower.
  To the eyes, blind, only on the painted shot: 2 of 2 places ("sharper, way less
  artifacts", "more natural leaf forms"). On live action `standard` was preferred on 4 of 8
  places ("smoother", "better quality") and `maximum` on 1, the rest the same or undecided;
  5 of 5 loops alike. At 1080p, a live-action clip's 2 places had gone to the several runs.
  A 45-frame 4K shot took about 63 min at `maximum`, 15 at `standard`.
- **At 4K, more shots and a second seed** (2026-10-22, the same way: the grainy film's 4
  clips at seed 43; at seed 42, 3 clips of a digital live-action film, a face in a helmet,
  clouds and a jet blurred all over by motion (cut falsely into shots of 2, 42 and 1 frames,
  by a whip pan's blur and a jet coming in), and 2 of a grainy cel animation scanned in 4K,
  a fast tilt and a still night street;
  [numerics.md](research/docs/numerics.md#more-shots-and-a-second-seed)): `maximum` closer
  to the ground truth on all 9 by PSNR-Y and VMAF, from +0.06 dB and +1.7 on the grainy film's
  still face to +2.31 dB and +17.2 on the fast tilt; the grainy film's gains within 0.06 dB
  and 0.4 of VMAF of seed 42's. To the eyes, blind: `maximum` on 8 places of 18, `standard`
  on 4, the same on 6, 4 of them leaning to `maximum`; 3 loops of 9 to `maximum`, each seen
  only once paused, 5 alike, 1 not judgeable. By kind of picture:
  - The fast tilt: `maximum` on 2 of 2 places ("way better: the other looks like a draft")
    and in its loop. The face in a helmet: 2 of 2 ("cleaner", "finer and more controlled
    details"), its loop alike.
  - Still shots, the night street and the clouds: the same on 4 of 4, the clouds leaning to
    `maximum` ("might be slightly smoother"), their loops alike.
  - The grainy film: `standard` on 4 places ("smoother skin", "the reflection in the eyes
    cleaner", "less noise"), `maximum` on 2 ("steel structures wobble too much on the
    other"), the same on 2, leaning to `maximum`; 2 of its 4 loops to `maximum`. With seed
    42's places, `standard` on 8 of 16, `maximum` on 3.
  - The jet blurred all over: its 2 places to `maximum` ("sharper"), the eyes not knowing what
    they showed; its loop too fast to judge.
- **At 4K, 17 clips at three seeds** (2026-11-25 to 12-01, impl-box-14 to impl-box-16, the
  96 GB card, ×2 from 1080p, seeds 42, 43 and 1234;
  [numerics.md](research/docs/numerics.md#deghost-and-maximum-at-three-seeds)): each clip
  scored whole by 8 measures, `maximum` better or worse where the interval of its paired
  difference to `standard` excludes 0 and passes `standard`'s spread over its seeds. Better
  on 103 of the 136, within on 29, worse on 4: on 8 animation clips 55, 8 and 1, better by
  all 8 measures on 5; on 9 live-action ones 48, 21 and 3, better by all 8 on 4, the grainy
  film's close-up and street within by most. No eyes judged these runs.
- **What the manual says** (decided on 2026-10-22): at 4K, `maximum` pays on animation,
  grain and all, and on clean footage, more so with motion, where a paused frame shows it
  best; on still shots it changes little. On the one grainy live-action film tried,
  `standard` was preferred more often (smoother skin, less noise): one film, and the manual
  says it as that. `standard` stays the default.
- **The manual's example** (Sol Levante, 960×540 to 1080p): on two fast extracts with line
  art, `maximum` +1.5 to +1.9 dB of PSNR-Y, VMAF +10 to +12, LPIPS −0.017 to −0.021, both
  temporal errors lower, `enhanced` about 40% of that; on a calm one +0.16 dB. The user's pick
  (2026-10-21): a bird across a painted wave, first its teeth, whose lines wobble at
  `standard`, a little less at `enhanced`, and keep the original's shape at `maximum`; then
  its feathers, which `maximum` starts to recover. The manual shows the teeth alone, in the
  whole 384-px window the user judged, 3 times enlarged: a smaller crop of it looked worse,
  and the feathers' detail is too small for a public demo. Its panels tell what the model
  does: the 960×540 input first, its pixels shown as they are, then `standard`, `enhanced`
  and `maximum`, then the original; beside the original alone, every level looked like a
  failure (the user, 2026-10-23).
- **Cost.** Every phase runs as many times: 4× the GPU time. A run takes the memory a single
  run takes. The time estimate (`--plan`, `--until`) counts the runs, and a job's units are
  its shots' runs (see [Pause and resume](#pause-and-resume)). At 4K on the 96 GB card each
  run's units took 0.97 to 1.00 times its estimate (17 clips, impl-box-14, 2026-11-25); on
  the RTX 5090 a clip of fast action came out 17% short, 51 min 41 s planned against 62 min
  9 s run (799 frames in 10 shots, 720p to 1080p with `--deband`, the job on a Windows drive
  under WSL2; impl-wsl2-11, the same night). The Windows drive made it (impl-wsl2-12,
  2026-12-01, from that run's log): 292 s of pauses before the shots' first decodes, 0.36 s a
  frame, most likely the room of their kept frames reserved by writing it (inferred from the
  call's own cost on that drive, 21.7 to 27.9 s for 512 MiB), and the later runs' decodes
  1.26 to 1.29 times their model against the first's 1.04, most likely the writes through
  their mappings, at 17 to 25 MB/s there (inferred; step 3 of the
  [pipeline](#pipeline-per-shot)). On WSL's own disk the same job ran in 3,056 s against
  3,729, every run's decodes 0.91 to 0.94 times their model, and a shorter job at `maximum`
  took 561 to 562 s on the drive against 466 on WSL's disk, the same plan and frames. There
  its plan came out 18% long: 343 of the 550 s over in its windows, by the calibration's
  warm-up ([Memory planner](#memory-planner), decided that day), the rest its decodes and
  encodes, 8.7 and 7.5% long. With the reservation and the warm-up's rule built
  (impl-wsl2-13, 2026-12-02): the job on the drive planned 3,489 s against 3,476 upscaled,
  its pauses gone, but its windows 24% long (731 s against 591) and its encodes 7% (865
  against 807), its decodes 8% short (1,893 against 2,053, the later runs' still about 1.2
  times the first's there), so its 0.4% is those cancelling; the calibration timed the same
  37-latent window in 31.0 s there and 25.5 on WSL's disk, not explained. On WSL's disk the
  job planned 3,300 s against 3,103, 6% long.
- **Two runs**, from frames 0 and 2, each frame from the run where its place is 3 or 2: half
  the GPU time, 37–47% of the measured gain. Offered (the user, 2026-10-20): blind, two runs
  beat one on 7 of 8 stills ("a bit better", the eighth too close to call) and in 1 of 2
  loops, the other the same; four beat two on 7 of 8 stills (2 "way better", 1 the same) and
  in 1 of 2 loops, the other the same.
- **The option:** `--quality standard|enhanced|maximum` (the user, 2026-10-20: a name a user
  understands, the runs a shot being the code's): `standard` by default, one run a shot;
  `enhanced`, 2 runs; `maximum`, 4 runs; and since 2026-11-17 `deghost` (named `animation`
  until 2026-11-19), each frame on its own ([below](#each-frame-on-its-own---quality-deghost)).
  A shot's own level may be marked in the cut list, `--quality` being every other shot's
  (decided on 2026-11-24, built on 2026-11-25: [a level per
  shot](#a-level-per-shot-marked-in-the-cut-list)).
- **Validated** on 2026-10-21. On the 96 GB card, `maximum` gave measurement's 4-run
  composite and `enhanced` its 2-run composite, 45 of 45 frames each, bit for bit
  (cartoon-bright at 1080p, untiled, numz's draw and padding, no correction). On an RTX 5090,
  tiled as its plan said (encode tiles of 1856 px, decode tiles of 1088 px, 17 blocks
  swapped), each of `maximum`'s 45 frames equal to its run alone, fed the shot from that
  frame. Kept at 16 bits, the frames change no byte of a master, in `gbrp16le`,
  `yuv420p10le` or PNG, with `split` or none, nor of the float frames dumped (a CPU test
  against the frames kept in float). Milestone 7's long runs were `standard` alone
  (2026-10-28): left, the user's eyes on a long run at a level above it.

### Each frame on its own: `--quality deghost`

Decided on 2026-11-17 (the user, on impl-box-7's renders of six shots of an animated episode
against impl-box-6's): a fourth level, which upscales each frame of a shot on its own, in a
latent of its own, every frame from the shot's noise (its source debanded from 2026-11-17 to
2026-11-19: below). Built before v0.1.0, in the command line and in the nodes.
- **Built** in the library and the command line (impl-anim-1, 2026-11-17) **and run on both
  cards** (2026-11-18): its GPU test passed on the 96 GB card under Linux's driver and on the
  RTX 5090 natively and under WSL2; on the six shots below, its frames were the research
  renders' bit for bit (673 of 673, each shot at its seed, impl-box-9), a second run of one
  shot the same. `--window` is refused where every shot is at the level, as a picture refuses
  it: each frame is one latent in the DiT, with no windows to cap; where the cut list gives
  shots of a job other levels, it caps the windows of the shots that have any ([a level per
  shot](#a-level-per-shot-marked-in-the-cut-list)).
- **In the nodes** since 2026-11-20 (impl-anim-3, built and tested on the CPU): Upscale
  Video's quality offers the four levels, `standard` by default; its tooltip and the nodes'
  README say when to take `deghost` and what it costs, as the command line's documents do (the
  guidance below), the README pointing to their section on animation and saying that
  `--deband` has no node. Each frame of a shot goes through the streamed pass alone, as a shot
  of one frame at the shot's seed, corrected against the frame itself, which stays in memory:
  no copy of the shot's frames, one window file a frame, a tiled pass's scratch a frame's
  ([Repository and apps](#repository-and-apps), the nodes' VIDEO path). The plan is a frame's,
  as `clip.plan` makes it, and a Window Length linked there is refused before anything is
  read, planned or loaded, as `--window` is. The bar counts a shot's frames as one pass of a
  frame's units, made again for each frame, its sums kept as the units are made, so that
  moving the bar costs the same however long the clip; it prices them at a picture's rates until the
  run has measured its own, a frame alone sharing no causal memory with other frames, as a picture
  shares none (rates 1.4 to 1.5 times a run's for the encode and the decode, kept: [To
  measure](#to-measure), the nodes' VIDEO path on the GPU). The nodes run a frame's three passes
  (encode, DiT, decode) before the next frame, as `clip.upscale` does, where the command line makes
  all of a shot's encodes, then all its windows, then all its decodes. So the nodes change phase
  three times a frame: that moves nothing where the plan keeps both models on the card, and moves
  weights where it swaps blocks or sends the VAE away during the DiT, 0.23 to 0.34 s a frame at
  1080p on cards of 12 to 24 GiB emulated on the 96 GB card, a frame 17 to 24% longer than on the
  whole card (impl-box-21, 2026-12-09/10; [To measure](#to-measure), the nodes' VIDEO path on the
  GPU).
- **Why.** The packing that makes `maximum` worth its runs (above) also blends drawings. On
  six shots of an animated episode, 720p to 1080p with the sharp 7B (impl-box-7, 2026-11-17),
  every frame was a new drawing in 132 of the 170 groups (some 16-px block changing its mean
  by more than 2 codes), and at `standard` a group's first frame carried about a quarter of
  the later frames' lines (0.26 and 0.29 of them on a shot of fast motion, on high-passed
  luma), its third 0.05. The VAE alone, each latent decoded as encoded, made none (within
  0.013), so the DiT's step blends them. A frame alone in its latent measured within 0.005,
  `maximum`'s choice of run within 0.011; the eyes still saw ghosts at `maximum` when played,
  and none with each frame on its own. On another animated episode's ten fastest scenes, 799
  frames (720p to 1080p, the RTX 5090, 2026-11-25), `maximum` with `--deband` showed no
  ghosting at all to the user's eyes, beside the same frames at `deghost` and the original.
  The user's guess: that episode's fast animation follows each movement frame by frame, where the
  first's fast scenes move a drawing back and forth between two positions, again and again, a way of
  drawing fewer pictures. Measured on 2026-11-27 (design's study of both episodes' frames,
  impl-box-7's six shots and those ten scenes, on the CPU): no drawing moved back and forth. A block
  coming back to its value of two frames before, inside a group, read 0.00 to 0.11 on the six shots
  and 0.02 to 0.19 on the ten, where drawings moved back and forth read 1.00 and unrelated pictures
  about 0.2. In both episodes every frame of the fast shots was a new picture, 91 to 100% of the
  model's groups of four frames holding four (a pan 78%; the first episode's shot 5, held on threes,
  26%), by impl-box-7's rule, which a moving camera alone meets: a drawing held for two frames while
  the camera moves (drawn on twos) was not told apart by it (inferred), and an earlier reading here,
  that both draw their fast shots frame by frame, is withdrawn. What differs is the neighbours: the
  ten scenes are montage and flash, in 8 of them a frame's lines unrelated to the next's (a
  correlation of 0.00 to 0.07), where the first episode's shots 1, 2, 4 and 6 move related drawings
  (0.30 to 0.59), which the DiT's step may blend (a hypothesis, not measured); its shot 3, ghosting
  most with shot 4, has unrelated neighbours (0.004), so the neighbours alone don't tell either.
  With the camera's shift taken out (study-ghost-1, 2026-12-01, on the CPU), shot 4 holds its
  drawings in pairs, and four other shots of the passage that holds it (below) are on twos, where
  the ten scenes are on ones (55 to 88% of a block's changes a frame apart); but the twos don't
  order the ghosts: at `maximum` the largest is the passage's first shot's, drawn on ones, and its
  shots on twos measure nothing above the ten scenes. A drawing weighs more where it is repeated
  exactly: `standard`'s two largest ghosts (0.17 and 0.26) sit in a shot's padded tail, where its
  last frame fills 3 of a latent's 4 places, against 0.03 at most inside groups of four drawings.
- **The noise.** Each frame made a shot of its own, seeded as a shot is, by its first frame,
  flickered where the picture holds still: its mean change from frame to frame 0.11 to 0.30
  8-bit codes over `standard`'s, 1.0 on a vertical pan. With the same noise for every frame,
  the still parts came back to `standard`'s level on three shots (1.12, 1.10 and 1.02 against
  1.15, 1.11 and 1.21), two thirds of the extra gone on the pan and a third on a slow shot
  held on threes; where the picture moves, steadier than `standard` on five shots of six
  (4.44 against 5.00 on the first), 2% less on the sixth, and `maximum` steadier there on five
  shots of six (the pan: 3.97 against 4.43).
  So every frame of a shot takes the shot's noise, the shot's seed as today, its first
  frame's.
- **The eyes** (the user, 2026-11-17, against `maximum`): sharper, firmer lines, the faces
  better; no ghosting when played; the 16-px columns gone from a sky (weaker by the measure
  too: 0.75 of `standard`'s amplitude, a new noise for each frame). Against it: a simpler,
  softer sky with fewer colour levels, a little noise in hair where `maximum`'s flat colours
  are clean, and a little flicker on the pan, less than `standard`'s. The user: "If I had to
  choose, oneframe" (impl-box-7's name for it), and the episode as `standard` leaves it is not
  shippable. That episode whole at the level (impl-box-11, its source debanded as the level
  then read it, which changed little there: below), by the user's eyes on 2026-11-22: one of
  the cleanest outputs of its series so far, its few artefacts the source's and upscaling's;
  no ghosting at all; the columns still faint on a grey sky, far less visible; and small
  details changing from frame to frame (below).
- **Against the ground truth** (the full-reference protocol on seedvr2x at 5c21219, three
  seeds, the 8 clips of 1080p and the 17 of 4K, the 96 GB card; impl-box-12 and impl-box-13,
  2026-11-22 to 24; [numerics.md](research/docs/numerics.md#deghost-and-maximum-at-three-seeds)):
  against `standard` at the same seeds, on animation (6 clips at 1080p, 8 at 4K) the level
  follows the ground truth from frame to frame more closely, its low-frequency temporal error
  lower on all 14 and the plain one on 11, and is closer by VMAF on 10 and by PSNR-Y on 9; it
  is further by DISTS on 9 (7 of the 8 at 4K), by SSIM-Y on 6 and by LPIPS on 5. On live
  action (2 clips at 1080p, 9 at 4K), mixed: further by SSIM-Y on all 11 and by PSNR-Y on 5,
  closer by VMAF on 8 and by DISTS on 7. `maximum`, beside it at 1080p, was further on none
  ([Several runs of a shot](#several-runs-of-a-shot-an-option-for-quality)). The causes of
  the losses are not isolated.
- **Cost.** On one shot of 206 frames, by research means (a cut at every frame), 1.8 times
  `standard`'s time: 6 min 47 s against 3 min 47 s and `maximum`'s 11 min 13 s, on the 96 GB
  card; the level as built, 5 min 59 s (impl-box-9, 2026-11-18). Over an episode it costs more
  (the first night of each, 2026-11-18, the whole by extrapolation from the frames finished):
  - on the 96 GB card, 1.61 s a frame (13,479 of 34,548 frames made): about 2.1 times
    `standard`'s 0.75 s a frame on the same episode, run on older code under cudaMallocAsync
    with a 120-latent window cap (impl-box-3, 2026-11-11), and 2.2 times by the plan's own
    estimate at `standard` on today's code (7 h 0 min, against 15 h 26 min);
  - on the RTX 5090, about 2.1 s a frame (7,289 of 37,393 frames, impl-wsl2-6), where
    `standard` wasn't run then: its plan's estimate, 19 h 24 min, is 1.87 s a frame.
  Measured against `standard` the next night (2026-11-19/20), the same code (2c22b10), card
  and frames: `standard` run on each episode for about 43 and 72 minutes, both jobs cutting
  the same segments, the time from the first unit to each segment's last decode on both
  sides:
  - on the 96 GB card, **2.17 times**: 1.61 s a frame against 0.74, over the first 12
    segments (3,109 frames, each segment 2.14 to 2.21; impl-box-10). `standard` ran nearer
    the card's 600 W limit, 531 W on average against the level's 481, its clock 3% lower, as
    it runs there;
  - on the RTX 5090 under WSL2, **1.81 times**: 2.07 s a frame against 1.14, over the first
    16 segments (3,412 frames; impl-wsl2-7). There `standard` swaps all 36 of the DiT's
    blocks and decodes in tiles, where the level holds the whole DiT for its window of one
    latent: `standard` takes 1.54 times its time a frame on the 96 GB card, the level 1.29.
    The two ran 5.7% apart in core clock (the level at 3,067 MHz, `standard` at 2,891, the
    card set to another clock curve the second night: the user, 2026-11-20): 1.92 at the
    most had `standard`'s time followed the clock, where the level's did not (its units
    within 0 to 7% across the two). By segment it ran 1.66 to 1.87, lower where the shots
    are short (18 to 24 frames against about 86), the level's time a frame the same on
    every segment: `standard` pays its windows' fixed costs over fewer frames (inferred).
  The whole episode at the level on the 96 GB card, finished on 2026-11-22 (impl-box-11):
  15 h 21 min over three nights from each night's first unit to its last, 1.600 s a frame
  (each night 1.590 to 1.605), 2.16 times `standard`'s 0.741 over its 12 segments; 15 h 24
  min with the three starts and the join, 56 s: 34,548 frames in 167 segments, 43.07 GiB.
  On the RTX 5090 under WSL2, another animated episode finished on 2026-11-24 (impl-wsl2-6 to
  impl-wsl2-10, five nights): 20 h 59 min from each night's first unit to its last, 2.021 s a
  frame (each night 1.972 to 2.167), 1.26 times the 96 GB card's on its own episode; 37,393
  frames in 180 segments, 42.16 GiB, joined in 17 min 32 s with the source's audio and
  subtitles. Its one stall, at 04:53 on 2026-11-22 after that night's last unit made, is
  outside those spans (Allocator, "A stall at `deghost`").
  At that code the level read its source debanded: the deband's read costs 5 ms a frame on
  the RTX 5090's episode (2,000 frames, ffmpeg alone, the read alone; the other episode not
  read), under 0.4% of the level's time a frame on either card, whether or not the reads
  overlap the GPU's work: the ratios stand for the level as it is. The plan's time at
  `standard` held on both cards, against the frames made on those first segments:
  7 h 22 min against 7 h 7 min, and 11 h 52 min against 11.9 h.
  The DiT runs a latent for every frame where `standard` runs one for four, and on the 96 GB
  card the VAE's passes cost more a frame too: 0.37 s a frame to encode and 0.72 to decode and
  write, against the 0.19 and 0.41 the calibration takes from a window's frames (about
  `standard`'s: its plan for the episode at `standard` is within 3% of impl-box-3's run). A
  frame alone fills a latent of its own, where `standard`'s frames share them four to one
  (inferred).
  - **The plan's time is off at this level,** by the first nights' rates: short by a third on
    the 96 GB card (10 h 8 min for that episode, against 15 h 26 min), long by about 15% on
    the RTX 5090 (25 h, against 21.8 h). The calibration times the VAE's passes on a window's
    frames, and the level prices its frames alone at that rate: to encode, 0.19 and 0.24 s a
    frame on the two cards against 0.37 and 0.52 run; to decode and write, 0.41 and 1.43
    against 0.72 and 0.79, the cause of each gap not isolated; its DiT within 13% (0.44 s a
    frame against 0.50 on the 96 GB card). To fix: the calibration times the level's own
    units, a frame alone through each pass. Built on 2026-11-19 (impl-anim-2: three frames,
    `calibration.ALONE_FRAMES`) and measured on 2026-11-22, by main's `--plan` on each card
    against the frames run there: 6% short on the 96 GB card (1.501 s a frame against the
    episode's 1.600: to encode 0.337 against 0.364, the DiT 0.448 against 0.500, to decode
    and write 0.716 against 0.721; impl-box-11), within 2% on the RTX 5090 (2.142 against
    2.10 to 2.17, each pass within 4%; impl-wsl2-8). Three frames are enough: the constant is
    no longer provisional. The RTX 5090's 1.43 to decode was the cost of the calibration's
    own files: its decodes of 13 and 5 frames kept their scratch beside the job, there on a
    Windows drive under WSL2 (below).
    `--until` held all the same, the run's own clock taking over as
    its units are made: the runs stopped at 05:57 and 06:00.
    On the RTX 5090's whole episode, main's `--plan` there (impl-wsl2-10, 2026-11-24, the job
    on a Windows drive) said 19 h 27 min against the 21.0 h it took (2.021 s a frame; the
    first nights' 2.10 gave 21.8 h, above), 7% short, its DiT 0.706 s a frame against 0.775
    run; its calibration's rate a token, 0.092 ms, was among the lowest of five on that card
    (0.086 to 0.106, 2026-11-22 to 24), so a plan's times there moved by about a tenth from
    one day's calibration to another's. Within a night they hold: seven plans of the same job
    one after another (2026-11-25, impl-wsl2-11, main's code of 2026-11-22), whether the card
    had stood idle for 15 min before or not, gave 0.083 to 0.084 ms a token, under all five
    before, and 19 h 19 min to 20 h 1 min, within 1.8% of their mean and 5 to 8% short of the
    21.0 h; the spread followed the frames alone's decode, 0.716 to 0.772 s a frame, not the
    DiT's rate or the card's clock (3,075 to 3,090 MHz). What moves the rate from one day to
    another is not isolated: on 2026-12-01 the same plan said 18 h 59 min, 0.081 ms a token
    (impl-wsl2-12, the block's code). Across the card's other jobs the calibration's window
    rate ran 5 to 7% under the run's (the median of 73 jobs' logs, design's reading that
    day), the cause not isolated either.
  - **The other levels' times in its plan** were off where the job is on a Windows drive
    under WSL2. The plan at `deghost` prices the packed levels by the calibration's encodes
    and decodes of 5 and 13 frames, made on the frame's plan, whose scratch allowance is a
    frame's: their tiled passes kept their scratch in files beside the job. `standard`'s time
    came out 77% long on the RTX 5090 (21 h 1 min, against 11.9 h), its decode timed at
    1.608 s a frame against 0.599 in `standard`'s own plan (5.70 GiB of scratch allowed, in
    system memory) and 0.641 run (impl-wsl2-8, 2026-11-22); the same frame plan's 13-frame
    decode took 0.654 s a frame with the job on WSL's own disk, 1.498 on a Windows drive
    under WSL2 and 0.533 natively on one (impl-wsl2-7, 2026-11-19). On the 96 GB card, the
    job on Linux's disk, `standard`'s time held (6 h 58 min, against 7 h 7 min). Decided:
    where the job's plan is a frame's, the calibration's passes over 5 and 13 frames keep
    their scratch in system memory (0.15 GiB at 13 frames of 1080p, four times that at 4K,
    given back with the calibration), as a packed level's plan keeps a short shot's, so that
    each level is timed as its own plan would run it. Built on 2026-11-22 (impl-fix-5):
    `calibrate`'s `frame_plan`, set by `main._calibrated` where every shot's level takes
    each frame alone, allows those passes at least 13 padded frames' scratch (165,335,040 bytes
    at 1080p, 656,547,840 at 4K), the frames alone keeping the plan's; no plan moves.
    Measured on 2026-11-24 (impl-wsl2-10, main's `--plan` at `deghost` on the RTX 5090, the
    job on a Windows drive): every tiled decode of the calibration in system memory, its 13
    frames' at 0.576 s a frame (0.599 in `standard`'s own plan, 0.641 run), and `standard`'s
    time 10 h 20 min against the 11.9 h its first 16 segments' rate gives, 13% short where it
    was 77% long, by the same calibration's rates as the level's (above).
  - **The users' documents and the plan's line** lose "about 1.8 times": the plan prints each
    level's time on the card it runs on, right once the calibration is; the documents say
    about twice `standard`'s time, as measured on the 96 GB card and on the RTX 5090
    (above), with no card's figure: the ratio moves with the card and with the shots.
- **Its VAE plan, a frame's** (decided on 2026-12-01, narrowed on review before it shipped). Read
  in each unit's own phase (impl-box-16, emulated cards of 8 to 16 GB at 1080p and 16 GB at 4K;
  [Validation milestones](#validation-milestones)), the level's encodes and decodes peaked at 0.35
  to 0.50 of their plan, the resident weights counted: a frame alone's DiT and host are planned as
  a frame's, its VAE passes by the video slice's figures, `standard`'s (12.73 and 12.82 GiB at 16
  GB, 1080p). Planned wholly by one frame's figures, the plan would have run out of memory in its
  own calibration, whose passes over 5 and 13 frames take the plan's tiles and place (by the
  planner's figures, a 5-frame decode at 1080p on 16 GB needing 40.95 GiB against a budget of
  14.31: design's review of impl-fix-6's first build, never run). So where the plan is a frame's
  (every shot it is made for of one frame: each shot at `deghost`, a source of one frame, a packed
  shot of one frame where no packed shot is longer), all of it is the video slice's as before: the
  DiT's place in each phase, the blocks swapped, the scratch, the rungs and its own tiles, which
  the calibration's packed passes take. Only the frames alone's tiles come from one frame's
  figures, as a picture's plan takes them ([Still images](#still-images)): the largest of at most
  1280 px to encode and 832 px to decode that fit each VAE phase beside that same place (decided
  on 2026-12-04, below), at the reserve's own floor (never the room rung's), the whole frame only
  where it is no larger than that side, never smaller than the plan's own where that is within
  those sides, the plan's own where none fits; a pin, and `--compile`, give them the plan's own,
  and in the plan's own tiles the slice's figure counts alone. A run takes them where the plan is
  a frame's or where it takes each frame alone; elsewhere a packed run takes the plan's own, of
  one frame or not; the output's record names them where the plan is a frame's, the plan and a
  job's record hold both pairs. So the level keeps no more of the DiT on the card than before,
  takes larger tiles than the plan's own on small cards, and 1280 and 832 px wherever they fit.
  Tiles shape the output. Run on 2026-12-02, before the cap (impl-box-18 on the 96 GB card's
  emulated cards, 1080p from 8 to 48 GB and 4K from 16 to 48 GB; impl-wsl2-13 on the RTX 5090
  beside the desktop, its emulated cards of 8 to 24 GB at 1080p and 16 and 24 GB at 4K and the
  whole card): every calibration ran, every unit at or under its phase's plan (a frame alone's
  decode at 0.992 of it at 8 GB), and where a card's frames took the whole card's tiles they were
  the whole card's bit for bit (1080p from 12 GB up on both cards, 4K at 48 GB on the 96 GB card's
  and at 24 GB on the RTX 5090's); a stop inside the level's frames resumed to the same frames;
  the decoder's tail changed no bit of one frame's decode; compiled, the frames took the plan's
  own tiles, each unit within its plan. A source of one frame at `standard` recorded the frames'
  tiles, its encode and decode 1.2 and 1.7 times their estimate, most likely because the
  calibration prices them in the plan's own tiles and keeps its scratch in files (design's review,
  traced, not run): seconds on such a job, left for later.
- **Its larger tiles are slower** (impl-box-18, impl-wsl2-13, 2026-12-02). A frame alone's VAE
  passes took longer the larger their tiles, the whole frame slowest. On the 96 GB card's emulated
  cards the level's jobs took 10 to 12% longer at 4K than the same jobs with the plans of before,
  run on other nights with the code of before (an encode 1.59 s a frame in 2048-px tiles, 1.83
  untiled; a decode 2.98 s in 1792-px tiles, 3.11 in 2048, 3.42 untiled), 3.6 and 5.0% longer at
  1080p on 12 and 16 GB (untiled, against 768 and 1088 px), and 14% less on 8 GB (1024 px against
  512). On the RTX 5090 the 1080p whole card's job pinned to its plan's own tiles (1472 and 960
  px) ran 6.7% faster than untiled, its encodes 69.2 s against 87.5 and its decodes 156.5 against
  164.9 (one night, one code); its frames' encodes took 18% longer at 1080p and 51% at 4K than
  impl-wsl2-11's of the same jobs (across nights, so inferred), and the episode's plan at the
  level said 20 h 56 min against 18 h 59. The VAE's attention, whose cost grows faster than the
  tile's area, is the likely cause (inferred). Each pass's time and output by tile side, measured
  since, decided a cap (below).
- **A frame alone's tiles, at most 1280 px to encode and 832 to decode** (decided on 2026-12-04,
  design's proposal, the user's go). Measured by tile side on the night of 2026-12-03/04
  (impl-box-19 on the 96 GB card, impl-wsl2-14 on the RTX 5090;
  [frame-tiles.md](research/docs/frame-tiles.md)): a frame alone's encode and decode run fastest in
  middle sides, 1280 px to encode and 832 px to decode within 6% of the fastest side on both cards
  at 1080p and at 4K, the whole frame 14 to 32% slower than the fastest side at 1080p and 48 to 76%
  at 4K, the largest tiles that ran 7 to 9% (1792 px) and 24 to 34% (2048 px); a slice's passes vary
  little with the side. In jobs at the level, tiles of those sides or near them made the units 8.5%
  shorter on the RTX 5090 at 1080p and 15.8% at 4K (1088/832 against the frames' tiles of before the
  cap: whole frames at 1080p, a whole encode and a 2048-px decode at 4K) and 11.8 and 19.6% shorter
  on the 96 GB card (1536/832 against untiled, 1280/832 against a decode pinned to 2048 px). Tiles
  move a frame alone's output further than a slice's, less than another seed does ([Memory
  planner](#memory-planner), A plan shapes the output a little). So a frame upscaled on its own
  (each frame at `deghost`, and a shot of one frame where the plan is a frame's) takes the largest
  tiles that fit of at most 1280 px to encode and 832 px to decode; the packed levels, whose slices
  vary little with the side, and pictures, whose passes take seconds, keep the largest that fit
  ([Allocator](#allocator), the tiles). Built that day (impl-fix-7): the planner's cap
  (`shot_plan.FRAME_ENCODE_TILE_MAX` and `FRAME_DECODE_TILE_MAX`), the plan's lines saying it ("the
  largest of at most 1280 px that fit by one frame's figures"), a resume planned again keeping a
  frame alone's recorded tiles where they still fit and choosing them again under the cap where they
  don't, and the nodes' Upscale Video capped the same wherever it takes the frames' tiles, its tile
  tooltips saying so. Run first on the night of 2026-12-04/05 (impl-wsl2-15, the RTX 5090 beside a
  desktop holding 5.1 to 5.5 GiB of it): the study's 48 frames at the level took 1280/832 at 1080p
  and 4K, the frames those of the same jobs pinned to 1280/832 bit for bit, their units 88.4 and
  331.5 s, 10.2 and 17.0% under the same jobs with the frames' tiles of before the cap, the night
  before (98.4 and 399.2 s), the plan's time within about 3% of the run; on its emulated cards of 8
  to 24 GB at 1080p and 16 and 24 GB at 4K and the whole card, every unit under its phase's plan,
  the frames in 1280/832 but on the 8 GB card at 1080p, where 1152/832 fit as before the cap, and
  the whole card's bit for bit wherever they took its tiles, the jobs 11 to 12% shorter at 1080p (1%
  on 8 GB) and 13 to 18% at 4K; the episode's plan at the level said 18 h 33 min, against 20 h 56
  min, and the fast scenes' job ran 11.9% shorter, its plan within 1% (each against the code of
  before, on another night). Run again on the night of 2026-12-07/08, on the code committed with it.
  On the RTX 5090 (impl-wsl2-16, its desktop holding 3.3 to 3.5 GiB of it), a job at the level
  stopped on the whole card and resumed on a 16 GB card kept its frames' 1280/832 from its record
  and said nothing of a drift, its 192 frames those of the job run whole, bit for bit; one begun on
  an 8 GB card, its frames in 1152/832, and resumed on a card of 7.5 GB took 1024/768 under the cap,
  with the decoder's tail and the least room, said that a frame encoded in other tiles is drawn a
  little differently (its first shot, its encode made in the old tiles, had drifted by its decode
  tiles alone: both reasons are said since 2026-12-09, Pause and resume), and gave each shot the
  frames of a job pinned on the whole card to the tiles that shot took, without the tail (the tail
  moved no bit of a frame decoded alone in 768-px tiles, as on the CPU); one begun on the whole card
  and resumed on 8 GB was refused, a resume never taking the decoder's tail its record lacks, the
  job kept, and finished on the whole card with the frames of the job run whole; a job at `standard`
  on 12 GB whose cut list marks a shot `deghost` took 1280/832 for that shot's frames beside the
  packed shots' 768/576, each shot's frames those of a job at its level alone; the command line's 8
  GPU tests passed. On the 96 GB card (impl-box-20), a frame alone took 1280/832 at 1080p and 4K,
  its frames those of jobs pinned to 1280/832 bit for bit, its units 65.4 and 256.9 s, 13 and 20%
  under jobs untiled and with a 2048-px decode on the night of 2026-12-03/04 (75.5 and 321.4 s), the
  plan's time about 4% short at 1080p and 2.5% at 4K; on its emulated cards of 8 to 48 GB at 1080p
  and 16 to 48 GB at 4K, every unit at or under its phase's plan, the place and the plan's own tiles
  as before the cap, the frames in 1280/832 but on the 8 GB card at 1080p, where 1024/832 fit as
  before, and the whole card's bit for bit wherever they took its tiles, the jobs 5.5 to 13% shorter
  at 1080p (2% on 8 GB) and 10 to 22% at 4K than on the night of 2026-12-02/03; milestone 1's
  regression bit for bit and the GPU tests passed. Pinned in turn to the pairs around the cap
  (encodes of 1024 to 1536 px with 832, decodes of 704 to 960 px with 1280; the study's 48 frames at
  1080p and 4K, 51 jobs on the 96 GB card and 40 on the RTX 5090), no pair's units ran more than
  0.3% faster than 1280/832's on the 96 GB card, nor 0.7% on the RTX 5090; decodes in 896- and
  960-px tiles took 2 to 10% longer, and in 768-px tiles 6 to 7% longer at 4K; encodes in 1536-px
  tiles took 17% longer at 4K on the 96 GB card, where the RTX 5090's plan refused them. Watched
  blind on 2026-12-08 by the user (the fast scenes on the RTX 5090 and the passage on the 96 GB
  card, each at `deghost` with a frame alone's tiles capped against whole frames, in an order drawn
  at random), each pair's two looked very alike played and paused; paused and zoomed, the capped one
  looked a little sharper if one had to choose: in the fast scenes overall, in the passage on one
  group of faces alone.
- **Its source as it is, the deband a switch again** (the user, 2026-11-19). From 2026-11-17
  the level debanded its source, taking `--deband`'s place
  ([Banded sources](#banded-sources---deband)), and the nodes were to get a deband in torch.
  Kept on 2026-11-18, on an episode that gains little from a deband: on six of its shots the
  level with it and without could hardly be told apart played; paused, without it the colours
  and lines a little more vivid and more noise in the textures, maybe the source's own grain,
  with it a very little paler and less noise (the user's eyes, 2026-11-18, on impl-box-8's
  renders against impl-box-7's); where the picture holds still, it lowered the flicker on all
  six shots, by 0.04 to 0.15 8-bit codes, under `standard`'s on four; where it moves, the
  same within 0.12 but on one shot, 0.33 steadier. Then the level's renders of the deband
  study's scenes, with it and without (impl-wsl2-6, 2026-11-18; the user's eyes, 2026-11-19):
  - where the source is banded, it smooths what is left: a lit face's terraces gone, a dark
    sky and a mountain's shadow smoother; the three banded scenes' terraces 7 to 10% lower
    with it, CAMBI's maximum lower on all three and its mean on two, the dark sky's mean
    rising across its frames (0.67 to 1.09; the terraces read from the eyes' 10-bit copies
    cut to 8 bits, CAMBI at 10);
  - on four scenes of six, it takes from the drawing: less precise lines on two dark shaded
    animations and a cel film (an eye's drawing among them), less precise small details on a
    painted short (seen paused); nothing changed on a bright cartoon;
  - and the level alone draws far fewer terraces than packed frames: on the dark sky "way less
    obvious" than with packed frames (the user); the terrace measure 0.52 at the level against
    0.61 at `maximum` on the dark sky's scene, 0.33 against 0.38 on the lit face's, 0.34
    against 0.35 on the third (the deband study's `maximum` on the 96 GB card, the level on
    the RTX 5090, from the same 540p inputs).
  So the level reads its source as it is, and `--deband` is a switch again, off by default, at
  every level, as decided on 2026-11-09. The users' documents advise it for animation alone,
  and only once a short clip of the source, run without it, shows terraces: no need to soften
  the drawing where there are none (the user, 2026-11-19); they say what it costs. The nodes
  offer the level with no deband since 2026-11-20 (none is planned for them).
- **Fine details that hold still** may change from frame to frame: small text on a ticket a
  character holds, in a bright cartoon's scene, changed at every frame (the user's eyes,
  2026-11-19). Each frame is redrawn alone, so nothing ties one frame's small details to the
  next's: at `maximum`, the deband study's render of that scene, the ticket held still about
  90% of the time and the picture was clean (the user's eyes, 2026-11-19). The users'
  documents say so. On the whole episode at the level (the user, 2026-11-22): distant
  characters' eyes, too small for their drawing, changed a little from frame to frame, as did
  the unreadable content of barrels in one scene, and kanji as they moved, as expected. What
  would hold them still is not for v0.1.0: a held drawing's frames packed into one latent (parked,
  below). What keeps that cost to the shots that need the level is the level marked shot by shot in
  the cut list ([a level per shot](#a-level-per-shot-marked-in-the-cut-list), decided on 2026-11-24,
  built on 2026-11-25). Which shots pay it is not told by seedvr2x (decided on 2026-12-16):
  study-ghost-1 (2026-12-01, on the CPU) found the level's still parts moving more than `maximum`'s
  on 7 of the 8 ground-truth clips whose picture holds still over 60% of its blocks, and proposed a
  line of the plan for a shot whose still share reaches 0.6; it missed one of those clips and the
  pan that flickered a little to the eyes (0.41), the eyes saw nothing shimmer at the level on the
  passage (the user, 2026-12-01), and no file it measured holds details like the ticket's text. As
  for the ghosts ([a level per shot](#a-level-per-shot-marked-in-the-cut-list), not chosen by
  seedvr2x), the users' guidance stays the way: short clips first, the level marked shot by shot.
- **The users' guidance for animation** (the user, 2026-11-19), in their documents: test the
  source on short clips first (a dark gradient, a fast scene, a held scene with fine details);
  start at `maximum` and keep it where the picture is clean; where terraces show, add
  `--deband`; where fast scenes still ghost, take `--quality deghost`, with `--deband` only if
  terraces show there too, or mark the shots of those scenes `deghost` in the cut list and
  keep `maximum` for every other shot ([a level per
  shot](#a-level-per-shot-marked-in-the-cut-list)). The deband applies to a whole job, a level
  to every shot the cut list doesn't mark: `maximum` runs a shot four times, `deghost` takes
  about twice `standard`'s time, and `--plan` prints each level's time on the user's card, and
  the job's own as its cut list marks it.
- **Live action,** by the measures alone (above): mixed, further from the ground truth than
  `standard` by SSIM-Y on all 11 clips and closer by VMAF on 8. The level is for animation's
  ghosts, and no eyes have judged it on live action: it stays advised for animation alone.
  **Not measured:** its sharpness by a number (the eyes judged it).
- **Parked** (the user, 2026-11-17): a held drawing's frames packed into one latent (a cut at
  each new drawing, impl-box-7's `drawings`): 16% faster than each frame on its own on a shot
  animated on threes and a little steadier there (0.64 against 0.74), the same in fast
  action, where every frame is a new drawing; a change of drawing the rule misses would be
  packed and blended, on content not tested.
- **The option:** `--quality deghost`, and the nodes' quality widget (the user, 2026-11-17:
  a level, since a frame on its own leaves `maximum`'s runs nothing to choose; its name says
  when to take it). Named `animation` until 2026-11-19, then `deghost` (the user: an option is
  named by its goal, not by its technique; named for animation, it would be taken for every
  animated source, where the guidance above starts at `maximum` and takes this level only
  where fast scenes still ghost).

### A level per shot, marked in the cut list

Decided on 2026-11-24 (the user: an advanced user takes `deghost` for the fast scenes that
ghost and `maximum`, with or without `--deband`, for the rest), and built in the command line
on 2026-11-25 (impl-levels-1, below): a cut's line in the cut list may name a level, which the
shot from that cut to the next runs at; `--quality` is the level of every shot with no mark.
- **Why.** `deghost` ends the ghosts of fast scenes, but fine details that hold still change
  from frame to frame there ([above](#each-frame-on-its-own---quality-deghost)), as the user
  saw on two whole episodes: distant eyes and small text on the first (2026-11-22), textures
  vibrating in the first scenes of the second (2026-11-24). At one level, a job pays that cost
  on every shot, or keeps the ghosts of its fast ones.
- **The mark.** A level's name after the frame number: `215 0.598 0:00:08.958 deghost` runs
  the shot from frame 215 to the next cut at `deghost`. The first shot, which starts at no cut,
  takes a line `0 LEVEL`, `0` alone staying refused. Any of the four levels may be marked. The
  numbers and the time after the frame number stay ignored, so that an export carrying scores
  stays readable; a word there that is no level, or a second level on a line, is refused,
  naming the line, so that a misspelt level can't pass unseen. `--plan FILE`'s header says how
  to mark a shot, and the list it writes carries the marks of a list given, none of a
  detection.
- **The job.** One job with its shots at their levels: one load of the models; one plan, made
  for the shots as their levels plan them (a `deghost` shot as its frames, the others whole);
  one finished file with every other stream of the source; a stop and a resume as any job's.
  Each shot's frames are those of the same shot in a job at its level alone, under the same
  plan. The plan's quality line names each level with its count of shots, its time counts each
  shot at its own level, and `--plan` prints both before anything runs. `--deband` stays a
  switch of the whole job. `--window` caps the windows of the shots that have any, refused only
  where none has (every shot at `deghost`).
- **The record and a resume.** The marks are among the job's settings: the cut list's plain
  text, whose SHA-256 the record carries, holds each cut's number and its mark, a list with no
  mark keeping today's text and hash. The record keeps `--quality` and names each marked level
  with its count of shots. A changed mark is a change of the cut list: before a unit is made,
  the plan is made again from the record, with no decode; after, it is another job, every shot
  made again. So the marks are best chosen before the long run, on short clips (the users'
  guidance, above). Remaking only the segments that hold a changed shot is an idea, not
  studied.
- **At a cut.** A level changes only at a cut, where the picture changes anyway: how the change of
  look between two shots shows is for the eyes, not yet judged. Where the detector missed a cut,
  most often in fast action anime ([Shot detection](#shot-detection)), a line added cuts there: a
  false cut costs no fidelity, at most a low-frequency step on a continuous shot. On the passage
  below, two very short shots inside its second shot, of 2 frames and 1, were missed: TransNetV2
  scored their cuts 0.024 and 0.076, under the possible cuts' 0.1, so the list named neither, and
  their frames, run inside the shot before, ghosted at `maximum` (the user's eyes, 2026-12-10). Most
  misses score so, beyond any threshold ([Shot detection](#shot-detection)): nothing in the
  detection changes for them, and cuts added to the list by hand are the way (2026-12-10).
- **Not a file a shot.** A split of the source into a lossless file a shot, each run on its own
  and joined back, would take a lossless copy of the whole source (492 files for the RTX 5090's
  episode), a load of the models and a calibration a file, and a join that keeps the audio, the
  subtitles and the frame grid, which seedvr2x's assembly makes for one job ([Input](#input)).
- **Not in the nodes** for now: their cut list is the Cuts node's, with no line to edit, and Upscale
  Video's quality stays the clip's.
- **Not chosen by seedvr2x** (the user, 2026-12-10: an automatic choice is too hazardous): nothing
  marks a shot by itself, from the source or from an output; the user marks the shots that ghost, on
  short clips first (the users' guidance, [above](#each-frame-on-its-own---quality-deghost)). What
  the eyes saw at `maximum`, and two studies on the CPU that looked for a rule:
  - **The eyes.** On impl-box-7's six shots (the user, 2026-12-01): a massive ghost on the fast shot
    4, seen played; ghosts on the eyes and eyebrows of a close-up of 7 frames; one on the first
    shot, seen paused alone; none on a girl's shot, a slow shot held on threes and a pan over a
    still drawing. On the passage of the same episode that holds shot 4 (115 frames, 7 shots,
    below), run at `maximum` with shot 4 at `deghost`: no ghost played, the traces of its first
    three shots seen paused frame by frame, and none anywhere in the passage at `deghost`
    (2026-12-01). Then, at `maximum` (2026-12-10): on a still, the head of the frame before in the
    sky of a frame of the second shot; and on the last three shots a ghost on one or two frames
    each, a shot's first or last frame three times of four (design's count), whether seen played or
    only paused not said.
  - **The level changes how many frames ghost, not the ghost** (the user, 2026-12-04, shot 4 at the
    three packed levels): of three frames in a row, the first ghosted at `standard` alone, the
    second at `standard` and `enhanced`, the third at all three, alike. Shot 4 is drawn on twos, and
    by the runs' layout (`shotruns`) a frame taken from the same run at two levels is the same
    frame: `standard` and `enhanced` may take a ghost from the next drawing, `maximum` only from the
    drawings before (design's reading).
  - **study-ghost-1** (2026-12-01) read the eyes' two ghosts at `maximum`, the first shot's and shot
    4's, in a tile of 160x144 px alone (+0.068 and +0.022 over `deghost`'s frames, at the tiles'
    90th percentile), the whole frame diluting shot 4's to +0.008, and found no rule in the source
    alone.
  - **study-ghost-2** (2026-12-04) ordered the first episode's 9 shots with a verdict as the eyes
    did, by the new lines a drawing makes once the camera's shift is taken out (a rank correlation
    of +0.94), and proposed `deghost` for a shot of 9 codes or more whose picture moves as one,
    fitted on its two ghosting shots. Checked, the order was fragile: 6 of the 23 changes of one
    verdict took it under 0.8. On the passage's last three shots, which the eyes then found
    ghosting, the rule said none (5.58, 8.24 and 8.95 codes): it missed 3 of 3, a score for a whole
    shot missing a ghost on one or two of its frames.
  - **A frame swapped to `deghost` where an output's frame ghosts** (the user's idea, 2026-12-10) is
    not built either: it needs a reading of the ghost on the output, which neither study made sure
    (study-ghost-1's tile reading on a `maximum` clip flagged the two ghosting shots at 0.022 or
    more against the ten scenes' 0.017 at most, a thin margin, and needs a control).
- **Built** on 2026-11-25 (impl-levels-1), tested on the CPU's stand-ins, not yet run on a
  card. The marks are the settings' `cut_levels` (each marked cut's frame and level, the first
  shot's at 0), written only where the list marks a shot, and the record's `marked_levels`
  (`maximum:1,deghost:3`, in `--quality`'s order). A mark equal to `--quality` is a mark all
  the same: the list's text and hash are another list's, and the job another job. The plan's
  quality line names each level with its count of shots and the runs in all, and its time at
  each `--quality` ends with the job's own as marked. Each shot's masters are those of the same
  shot in a job at its level alone, the tiles pinned in both, runs merged from two windows
  among them: at `maximum` with shots marked `deghost`, at `deghost` with shots marked
  `maximum`, at `standard` with shots marked `enhanced` and `maximum`, a segment holding two
  levels among them; a job stopped inside such a segment, in a `deghost` shot's frames, resumes
  to the uninterrupted job's masters. Where the disk is short, the way out names what the user
  changes: the mark of the shot that keeps the most, or `--quality` where that shot has no mark.
  The list is read as UTF-8, a byte-order mark taken. No case of the plan matrix moved.
- **Run on both cards** on 2026-12-01 (impl-box-16, impl-wsl2-12, the block's code): every GPU
  test that runs passed (the opt-in comfy-kitchen tests skipped), the regression's 13 cases
  bit for bit on the 96 GB card. On a passage of the
  episode whose ghosts impl-box-7 measured (115 frames, 7 shots, 720p to 1080p; its ghosting
  shot marked `deghost`, the rest at `maximum`; untiled at a window of 10, then in 512-px
  tiles at `--window 5`, 4 joins) and on two of the other episode's fast scenes (121 frames,
  `--deband`, the second marked), each shot's frames were those of the same shot in a job at
  its level alone, bit for bit, and a job stopped inside the marked shot resumed to the same
  frames. The plan's time as marked: 5 min 32 s on the 96 GB card, between `deghost`'s 2 min
  57 s and `maximum`'s 5 min 45 s.
- **The fixes run on both cards** on 2026-12-02 (impl-box-18, impl-wsl2-13, impl-fix-6's
  stack): every GPU test passed (the nodes and the image server have none), the regression's
  13 cases bit for bit. On the 96 GB card's emulated 8 GB card, the same passage at
  `standard` with its ghosting shot marked `deghost` planned the packed shots' place (36
  blocks swapped) and the frames alone beside it, in 1152 and 832-px tiles: the packed shots'
  frames were those of the job at `standard` alone, the marked shot's not those of the job at
  `deghost` alone, whose place (25 blocks swapped) left room for 1024-px encodes; every unit
  at or under its plan, the 1152-px encode, a side between two measured, among them.

## Colour correction

The model shifts colours, and the VAE's tiles shift each tile's level and colour. seedvr2x
corrects both against the input with `split`, the colour study's winner
([colour.md](research/docs/colour.md)), which goes beyond numz's `lab` (see
[Beyond numz's `lab`](#beyond-numzs-lab)). `--color-correction {split,none}`, `split` by
default, is a setting, so a resume compares it. `lab`, which milestone 5 matched to numz's,
goes, and with it the decode's two passes and their buffer (the user's decision, 2026-10-06,
after looking at the study's crops).

What `split` does, frame by frame:
- **Two scales, in Y'CbCr.** The model's decode keeps its detail, and takes its coarse lightness
  and colour from the input: BT.709 Y'CbCr, the gamma-encoded RGB through BT.709's matrix, a
  linear map (so equal scales would be a plain RGB split). Each channel is moved by the
  difference of the low bands, then the frame goes back to RGB, clamped.
  - Lightness (Y') below 4 à-trous stages, σ 6.5 px of output, at every upscale factor.
  - Colour (Cb, Cr) below the stage whose σ is nearest 1.6 source pixels: round(2 + log2(f))
    stages, so 3 (σ 3.2 px) from ×1.41 to ×2.83, 4 (σ 6.5 px) from ×2.83 to ×5.66, and 2 (σ
    1.6 px) below ×1.41. f is the upscale factor, from the stored frame to the target; where the
    display aspect gives the two axes different factors (anamorphic SD), their geometric mean.
    The formula is the rule: the stages' exact σ would put the upper boundaries at ×2.87 and
    ×5.77, with no factor measured between; above ×5.66 it gives 5 stages, untested.
  - The stages are the wavelet split's: the 3×3 binomial kernel, its taps 2^s pixels apart at
    stage s, at most an eighth of the frame's smaller side, edges replicated at each stage.
- **Why these scales.**
  - Colour finer than about 1.6 source pixels, the input's own colour resolution (a 4:2:0 source
    has a chroma sample every 2 source pixels), costs LPIPS and DISTS; coarser leaves colour
    fringes. Checked at ×1.5, ×2, ×3 and ×4: at ×1.5 and ×3, the stage below cost DISTS on 2 of
    3 clips, the stage above colour fringes or LPIPS. Between those factors (×2.25, 480p to
    1080p) the rule is an interpolation, and outside them it is untested.
  - Lightness at 6.5 px works at every factor measured. At 13 px, numz's split, the model's own
    lightness flickers more than `lab`'s; at 3.2 px, fine texture starts to go.
  - No histogram step: numz's a\*b\* matching is what costs `lab` colour, moving it at every
    scale. With no statistics pooled over the shot, each frame needs only its own decode and
    its reference frame, so the correction asks for no second pass and no buffer: an untiled
    decode streams, a shot's first frames out as they are decoded (a tiled one holds them
    until its last tile, see [Pipeline](#pipeline-per-shot), step 3).
- **Against seedvr2x's `lab`** (colour.md: 7B fp16, shots of 45 frames, each verdict paired by
  frame and beyond `lab`'s seed spread, counted better / worse / within):
  - 1080p, ×2 from the mild degradation (8 clips, 3 seeds): ΔE00 −0.30, −0.46 and −0.29 after
    blurs of 0, 4 and 16 px (8 / 0 / 0); PSNR-Y +0.63 dB (4 / 0 / 4); LPIPS −0.0096 (7 / 0 / 1);
    DISTS −0.0023 (2 / 2 / 4); flicker −0.44 (6 / 0 / 2), at low frequency −0.76 (8 / 0 / 0);
    colour fringes −0.46 (7 / 0 / 1); no clip loses detail.
  - The heavier degradation (7 clips): ΔE00 after 4 px −0.27 (7 / 0 / 0), PSNR-Y +0.65 dB
    (5 / 0 / 2), low-frequency flicker −0.70 (7 / 0 / 0); DISTS +0.0011 (1 / 4 / 2), 0.003 to
    0.005 worse on four compressed inputs, as every split is.
  - Through the default `yuv420p10le` master: VMAF +3.7 (7 / 0 / 1), no banding added.
  - ×4, colour at 4 stages (5 clips): ΔE00 after 4 px −0.18 (5 / 0 / 0), LPIPS −0.0020
    (4 / 0 / 1), low-frequency flicker −0.58 (5 / 0 / 0).
  - 4K: on the first film's 4 shots, PSNR-Y +0.40 dB and VMAF +4.0 (4 / 0 / 0); on 13 more
    (clean live action, animation made in 4K, a grainy scan), low-frequency ΔE00 −0.33, PSNR-Y
    +0.57 dB, VMAF +5.3 and low-frequency flicker −0.58 (13 / 0 / 0 each), LPIPS better on 10
    of 13, DISTS 6 / 6 / 1.
  - Clip B's window joins: the low-frequency step 40% lower (0.046 to 0.028).
  - The user's eyes, on crops beside the ground truth: never worse than `lab`, and better where
    `lab`'s colour noise shows (a cartoon in fast motion, a compressed live-action shot).
  - Lightness at 3.2 px too (`ycc:3:3`) scores higher still on fidelity (PSNR-Y +1.69 dB, VMAF
    +9.7 in the master), but loses faint texture (15% of a sky's Laplacian variance) and is
    mixed on DISTS on compressed inputs; the user's eyes couldn't tell it from `split`.
- **Cost:** 22.8 ms and 0.56 GiB per 4K frame on the GPU, against `lab`'s 104.6 ms and 0.84
  GiB. It runs on each decoded slice as it comes out, so the planner counts it in the decode's
  phase.
- **Licences.** The wavelet split is StableSR's method, whose code is non-commercial: seedvr2x's
  is rewritten from the method, clean room (another agent read StableSR's code and passed on
  only the method). No numz code is left in the correction: the CIELAB conversions and the
  histogram matching ported from numz (Apache-2.0) go with `lab`.
- **Numerics.**
  - The split runs in float32. numz's bf16 is 0.10 level off on average, 1.17 at most.
  - The low band is moved by adding the difference of the low bands: content +
    (low(reference) − low(content)), computed as low(reference − content) in one cascade, the
    same by linearity. That is the same sum as high(content) + low(reference),
    without rounding a high band on its own. A float32 high band added back to its low band
    misses the image at 0.4–2.2% of values on test frames, whereas content moved onto itself
    comes back bit for bit.
  - In the pipeline, the correction runs on the GPU; the CPU path serves the tests.
  - The reference is the input copy's frames through the encoder's transform (the same resize,
    clamp, padding and normalisation) in float32, ByteDance's precision. It is not the
    encoder's own tensor, decided after milestone 5:
    - numz's numerics cast the frames to bf16 before the resize
      (`generation_phases.py:380-413`), and 89% of 8-bit codes round up in bf16: +0.114 level
      on average, +0.186 over codes 128–255, where the fp16 path averages 0.000.
    - A resize keeps the mean, so a reference built that way brightens the corrected output by
      the clip's own bias. As first built, seedvr2x's `lab` exceeded numz's Y shift on 5 of 8
      full-reference clips, by 0.10–0.16 level, as predicted from their codes.
    - numz's own `lab` never used that tensor: it transforms the fp16 frames without the cast
      (`:127-168`).
  - The corrected frames stay float32 for the writer. The low bands are computed in float32,
    and a bf16 cast would cut them back to 8 significant bits. The output then fills the 16
    bits: a `gbrp16le` master took 2.0–2.5 times numz's with `lab` (see [Output](#output)).
- **Input copy.** An FFV1 `gbrp16le` copy of the 16-bit frames the encode reads, at input
  resolution (about 32 MiB per second of 1080p input: 1.38 MB per frame on clip B). It is
  written to `resume/shot_<start>/input.mkv` while the encode reads the frames, recorded with
  the shot's latent, and kept until its segment is finished. It's exact, sequential, and
  independent of seeking.
  - It is derived data. It's a lossless decode of an input whose content is checked, so it can
    be remade bit for bit with the same ffmpeg and conversions.
    - After an accepted change of ffmpeg or its conversions, a remade copy holds the new
      decode's frames. The correction's reference may then differ from the encoder's input by
      what the change changed. Only bit-identity is given up, as with any accepted change.
  - **Integrity, checked end to end.**
    - Each frame gets a CRC-32 over its 16-bit planes as written, kept in
      `resume/shot_<start>/input.crc32`. That file is written whole with the copy, before the
      latent is recorded, and a missing checksum file counts as a missing copy.
    - Each frame read back is checked before the correction uses it. That costs about 2 ms per
      1080p frame. The checksums guard the file, not the decode, so a remade copy gets new
      ones.
    - The copy is also read strictly. ffmpeg's errors go to a file, and a read fails on
      anything ffmpeg reports, checked after every read before its frames are used. That
      names the cause.
  - Why both checks are needed:
    - No ffmpeg option makes a slice failing its CRC fail the decode. With
      `-err_detect crccheck+explode` or `-xerror`, ffmpeg n9.0.2 decodes through it and exits
      0, hiding the slice under the previous frame's. Its only signal is a line on stderr.
    - A damaged slice-size field in FFV1 v3 can make ffmpeg skip slices without a word. The
      skipped area keeps whatever its frame buffer held: another frame's picture, or zeros
      (black) in a newly allocated buffer, so a black frame can come back right by chance. The
      damage is silent on any flat frame whose slices are all one size.
      - A frame came back with 2,880 of its 3,072 pixels from another frame.
      - Fuzzing small copies gave 2 silent wrong frames in 17,585 byte positions on random
        content, and 2 in 13,160 on smooth content.
      - The test uses a flat frame at 255.
    - The Matroska demuxer silently drops a block whose ID is damaged.
    - A full temporary directory would silence ffmpeg's errors altogether.
  - **A missing or damaged copy.**
    - A copy missing when a run starts is remade from the input before the shot's windows or
      decode, reading the input in shot order.
    - A copy the decode finds missing, cut short or damaged stops the run. It is named and
      removed, and the next run remakes it, keeping the shot's latent and windows. A lost or
      damaged temporary file never ends a multi-hour job.
  - The decode writes a shot's last frames only once its copy has been read whole and
    checked, since they may finish the output segment, which is then recorded.
  - For `-o x.mkv`, the same files live in the job's work directory, `<output>.work` (see
    [Output](#output)), kept as an output directory's are until the file is assembled.
- With `none`, nothing is copied.

`split` is validated against the colour study's own implementation, frame for frame, and the
study validated it against `lab` (see [Validation milestones](#validation-milestones), 5).

### Beyond numz's `lab`

Milestone 5 matched numz's `lab`: a floor, not the aim. The user counts colour correction among
seedvr2x's critical parts: it decides how faithful the output's colours are, it repairs what
tiling does to them, and the measurements left room. The colour study
([colour.md](research/docs/colour.md)) went past it, to `split`.

numz's `lab`, per batch slice (numz `4490bd1`):
- **Inputs.** The content is the VAE's bf16 output, unclamped. The reference is the input
  rebuilt with the model's input transform, in fp16 on the CPU. That is not the tensor the
  encoder saw; ByteDance uses that one.
- **Wavelet split.** The output is the content's high band plus the reference's low band,
  clamped. The low band is 5 à-trous stages of the 3×3 binomial kernel, edges replicated at
  each stage: away from the edges, a separable 63-tap tent filter, σ ≈ 13 px. The high band
  is the image minus the low band.
  - The dilation at stage s is min(2^s, max(1, ⌊min(H, W) / 8⌋)): 1 to 16, capped only on
    frames under 128 px.
- **Matching**, in float32: RGB to CIELAB (sRGB, D65), then histogram matching per channel by
  exact rank over all the slice's frames (a* and b* fully, L* = 0.8 content + 0.2 matched),
  then back to RGB, clamped, bf16.

Milestone 5 built it pooled per shot, one mapping per shot through integer histograms, so the
decode made two passes over a bf16 buffer of the shot's frames (17.9 GB per minute of 1080p
shot). `split` needs neither.

- **The gap.** On the full-reference clips, `lab` brings the low-frequency colour error to the
  ground truth down by 37–55%, to a ΔE00 of 1.07–1.58 after a 4 px blur, but the input itself,
  upscaled with Catmull-Rom, is at 0.6–0.7 ([numerics.md](research/docs/numerics.md)). The
  split replaces only what is coarser than about 30–60 px (σ ≈ 13 px), while the model's extra
  saturation and colour drift sit finer
  ([quality.md](research/docs/quality.md#colour-correction)). The histogram matching then
  corrects their distribution over the shot, not where they are.
- **The aim:** colour and brightness as close to the source as the input holds them, at every
  scale where it does, with the model's detail kept: no detail lost, no flicker, halo or
  banding added.
- **What the study found** (step 0 on numerics.md's masters, CPU only; steps 1–3 on dumps of 7B
  fp16 runs, every variant post-processing the same decode and reference; step 4 the user's
  eyes):
  - Colour and brightness at different scales, in a luma-chroma space, chroma finer than luma:
    the winner, `split` (above).
  - numz's histogram step is what costs `lab` colour. Its L\* blend alone only helps a split
    whose lightness sits at 13 px, against flicker, and adds nothing at 6.5 px.
  - The scale following the upscale factor: yes for colour, no for lightness (above).
  - An edge-aware transfer, a guided filter steered by the decode's lightness: its gain on
    colour fringes is colour at 1.6 px's, at a higher cost.
  - CIELAB or OKLab rather than Y'CbCr: the same within a few hundredths, and Y'CbCr is a 3×3
    matrix.
  - The uncorrected model's drift: more saturation on 9 of 10 clips, b\* toward yellow on 7.
    "Toward blue" held on the dark anime clips alone.
- **Tiles are part of it.** The VAE runs tiled at 4K on every card, the 96 GB one included (an
  untiled 4K decode needs ≈ 134 GiB), and at 1080p below 48 GB. A tile's damage is a colour
  drift: each tile shifted uniformly, by up to 2 levels in the decode and 4 in the encode at
  512 px ([vram.md](research/docs/vram.md#tiling)).
  - After `split`, the worst 60-px block of a frame moves by 0.04–0.50 8-bit levels at 1080p
    (5 clips: decode tiles from 1280 down to 512 px, and the consumer cards' encode / decode
    recipes 1344 / 1024 and 1024 / 768), and up to 0.77 with 512-px encode tiles, 0.27 at
    most on the flattest areas. At 4K it moves by 0.14–0.49 (4 shots: decode tiles from 1536
    down to 512 px and the two recipes, against the 2048-px decode). That is about half of what
    `lab` leaves (0.10–1.39 and 0.38–1.10).
  - seedvr2x's own tiled passes drift alike (one clip at 1080p, 2026-10-11): 0.25 and 0.26
    with 1024- and 512-px decode tiles, 0.45 with 512-px tiles for both passes, where its
    flattest third moves by 0.32, above the study's 0.13–0.23 in numz's padding.
  - So colour sets no floor on tile size down to 512 px, the smallest measured: the planner's
    tiles are the largest that fit (see [Memory planner](#memory-planner)), 512 px at the
    least. At 4K it holds on flat content too (a smooth sky, near space, painted animation):
    with 512-px decode tiles the flattest third moves by 0.08–0.15, the worst block by up to
    0.77, in painted texture
    ([colour.md](research/docs/colour.md#4k-tiles-on-flat-content)).
- **Protocol:** no model run per variant. The raw decodes and the float32 reference are dumped
  once per clip and tiling, and each variant post-processes them, built on `runtime/colour.py`
  so that the winner ports as it is. Scores: ΔE00 after blurs of 0 to 16 px, PSNR-Y, LPIPS,
  DISTS, the Laplacian variance (detail kept), flicker, colour fringes at strong edges, CAMBI
  (banding), milestone 2's boundary steps on clip B, and the finalists through the default
  `yuv420p10le` master. Verdicts are paired against seedvr2x's `lab` and must exceed its seed
  spread. Then the user's eyes, on crops of edges, skin, skies and flat areas.
- **Constraints:** written from its own maths, never from StableSR's code (the clean room
  holds).

## Output

seedvr2x delivers the upscale losslessly and owns no encoder flags. How the output gets
compressed is the user's choice: afterwards, from the master, or during the run with
`--segment-cmd` (below).

- **FFV1 masters**, every frame a keyframe, per-slice CRCs, exact frame rate, from the float
  frames (no 8-bit step, bugs 09/19):
  - `yuv420p10le`, **the default** (the user's decision, 2026-10-04): BT.709, limited range,
    explicit conversion (zscale). It is what sptenc and every encoder take. sptenc takes such
    a file as it is, without any conversion, which its MANUAL recommends for tools that can
    write YUV. So the RGB→YUV conversion happens once, in the tool that requires zscale, and
    exactly (white at 940).
    - With `gbrp16le` the default, that conversion would fall to whatever reads the master:
      sptenc's swscale (white at 943), or the user's `--segment-cmd`. And a corrected `gbrp16le`
      master takes 540–690 GiB per hour of 1080p, five times as much: impossible to keep.
    - This is sptenc's intended input, not a workaround. sptenc converts RGB sources with
      swscale (16-bit white at 943 instead of 940), a documented trade-off: zscale isn't in
      every ffmpeg build, and sptenc ships for any build.
    - The master shares the pixel format and tags of `sptenc master`, chroma sited left
      included. The conversion tests (see [Input](#input)) check that zscale sites the chroma
      left, as tagged.
    - The chroma is downsampled with zscale's bilinear, pinned, as `ffv1_out.py` does, on one
      slice (see [Input](#input)). Decimation wants a low-pass, not a sharp interpolator, and the
      measurement agrees
      ([numerics.md](research/docs/numerics.md#the-masters-chroma-420-kernels-and-zscales-slices)):
      - On the 8 full-reference clips, bilinear gives the lowest ΔE00 on every clip, against
        Catmull-Rom, Spline16, Spline36 and Lanczos. These lose 0.3–0.5 dB on Cb and Cr on
        average, 0.05–0.07 of ΔE00, and ring more.
      - The round trip even brings the output closer to the ground truth (PSNR-Cb +1.1 dB),
        whose colour comes from 4:2:0 sources. The luma metrics don't move (PSNR-Y within
        0.012 dB, VMAF within 0.24).
  - `gbrp16le`, on request: closest to the model, the master for precision work and for
    measurements on short samples, where methods are searched and verified (the tests and the
    research scoring use it). At its full size (see Master sizes below), it isn't meant for
    whole films.

  Validated with the [`ffv1_out.py` wrap](research/docs/output.md): bit-exact round trip,
  tags checked by ffprobe. seedvr2x's writers give a `yuv420p10le` bit-identical to its output.
  They set every tag both on the frames (`setparams`) and on the encoder: ffmpeg n9 converts
  frames whose tags differ from the encoder's.
  And they give the rate to ffmpeg's raw input twice, as its `-framerate` and as `-r`: with the
  first alone ffmpeg guessed the rate from 101 fps up, and seedvr2x's own masters at 120000/1001
  and 240000/1001 were written at 120/1 and 240/1, one place skipped in 1,100 frames and the
  file read back with a frame more (found and fixed on 2026-10-12, in the `--segment-cmd` stream
  too). At six rates in use the files are the bytes of before, but 44 that ffmpeg draws.
- **PNG** (16-bit) as an alternative, one directory per segment, frames numbered from
  `000000`. ffmpeg's PNG encoder writes the primaries and transfer as cICP, cHRM and gAMA
  chunks from the frame tags, and none for an untagged frame. So PNG copies the tags as the
  masters do.
- **What `-o` names:**
  - `-o x.mkv` is the finished file: the upscaled video with the source's other streams (see
    Assembly, below). Its job runs in `x.mkv.work` beside it, a directory job in every
    respect: made and locked at the start, so that a second run to the same file is refused,
    resumed by the same command, and removed once the file is proven whole, anything of the
    user's found in it left and named.
  - Any other `-o` is a directory of segments plus `manifest.json`, never assembled. It is
    either new or empty, or an unfinished job's directory, which the same command resumes (see
    [Pause and resume](#pause-and-resume)). One seedvr2x at a time writes it, and anything
    else found in it is refused, so another run's files never reach what sptenc reads.
  - An `-o` with another video suffix (`.mp4`, `.mov`…) is refused, and so is one that names
    the source.
- **Output segments**, the resume units of the output, listed in a manifest:
  - **Layout, by sptenc's rule.** The detector picks the cuts, then the minimum segment length
    (5 s by default) merges each too-short segment into its shorter neighbour, on the frame
    grid.
    - `sptenc encode` takes any segments, so they needn't match sptenc's own split, whose
      cuts come from scdet (seedvr2x's come from TransNetV2, see
      [Shot detection](#shot-detection)).
    - The rule counts in frames: the minimum is rounded up (5 s is 120 frames at 24000/1001),
      a segment exactly that long is kept, and ties merge left.
    - Ported, and checked against sptenc's `FilterShortScenes` on 20,000 random cases, run
      against its Go code.
    - One known difference: sptenc ends the last segment at the container's duration rounded
      to a frame, where seedvr2x counts frames. They agree unless that duration is off by
      half a frame or more.
  - **Shots, the model's units, keep every cut.** A segment can hold several shots, and the
    model still resets at each cut inside it. So the merge costs no quality. It saves what
    short segments cost an encoder: a forced keyframe each, and too few frames to amortise it
    (sptenc's MANUAL, "Too fine: many short segments").
  - **Checksums.** The segments are the product, and the silent FFV1 damage found on input
    copies could hit a finished master on disk too. So each frame of an FFV1 or PNG segment
    gets a CRC-32 over the planes the file holds, computed at write time, the only cheap
    moment (about 2 ms per 1080p frame).
    - `gbrp16le` and PNG hold the planes seedvr2x feeds ffmpeg, so their CRC-32 is computed
      on those planes.
    - A `yuv420p10le` master holds what ffmpeg converts. Its CRC-32 comes from ffmpeg itself:
      `framehash -hash crc32` on the converted frames, as a second output of the same process
      (through the `split` filter), checked equal to zlib's CRC-32 of the raw frames. The
      startup check therefore requires `split`, and `framehash` for a `yuv420p10le` output.
      The master's bytes are unchanged by the second output: decoded frames, size and metadata
      were compared with the previous writer's in 7 cases (BT.709, untagged SD, `smpte170m`,
      `bt470bg`, BT.2020 with PQ, an odd chroma width, an odd size).
    - They are kept in `<out>/checksums/`, one per frame in order, written whole before the
      segment is recorded. They outlive the job, unlike `resume/`, and sptenc only reads `.mkv`
      and `.mp4` files.
      - Each file is named after its segment, then `.crc32`: an FFV1 file's name without the
        `.mkv` seedvr2x gives it, a PNG directory's name as it is.
      - A resume refuses a finished segment whose checksums are missing, since they are
        written before it is recorded. It discards an unfinished segment's checksums and
        partial files, and refuses anything else there.
    - For `-o x.mkv`, they go in `<output>.crc32` beside it: the segments' checksums in
      order, written once the file is in place.
    - A resume checks a finished segment's size against the manifest: cheap, and it catches a
      truncated file.
    - `seedvr2x verify` decodes and checks every frame, on demand, for instance before sptenc or
      an archive trusts the output.
      - It takes an output directory, one of its segments (checked against the directory's
        checksums), or a finished file, checked by its first video stream. Every decoded
        frame is kept as it comes (`-fps_mode passthrough`): ffmpeg's constant-rate default
        doubled the first frame of a video that starts 23 ms after its file's start.
      - A PNG segment must hold exactly its frames, `NNNNNN.png` from 0, before any is decoded.
      - Anything ffmpeg reports while decoding fails the check.
      - It exits 1 when a frame isn't as written, when checksums are missing, and when a
        segment is unfinished: the output isn't to be trusted whole yet, so
        `seedvr2x verify out && sptenc encode out` never hands sptenc an incomplete directory.
        Its summary says which, e.g. "of 2, 1 unfinished".
      - It needs only ffmpeg and ffprobe, not zscale: the frames are decoded as stored.
    - `--segment-cmd` outputs have no checksums, their frames being the user's encoder's:
      their frame counts are checked against the manifest, and `seedvr2x verify` says so.
  - **Writer.** FFV1 by default. With `--segment-cmd`, the user's command runs once per
    segment: it reads the segment, lossless and tagged, on stdin, in the master's format
    (`yuv420p10le` by default, so the encoder converts nothing), and writes the file seedvr2x
    names, e.g. `--segment-cmd 'ffmpeg -i - -c:v libx265 -crf 16 {out}'`. Disk use is then the
    compressed size, and a stop keeps every finished segment. Built on 2026-10-12:
    - The stream on stdin is Matroska holding FFV1, the master's own packets: from a pipe,
      ffprobe reads every tag and the exact rate as it reads the master's file, with no
      duration and millisecond timestamps. NUT loses the colour tags there, yuv4mpegpipe all
      but the rate and the range, raw video everything.
    - The command is run by `/bin/sh`, never parsed, in a process group of its own, which a
      stop sends SIGTERM, then SIGKILL to what is left of it after 5 s, a line saying so
      meanwhile and that Ctrl-C again kills it at once (decided on 2026-10-28, the user; built
      on 2026-10-29, the line 0.2 s after SIGTERM where the command still runs). 2 s before,
      short for a command flushing to a slow disk; 5 s stays within the 10 s a container's
      stop gives the whole process. A stop the watcher ends, its main thread held, kills the
      group at once (2026-11-08, [Allocator](#allocator)).
      `{out}` is
      required and written bare: seedvr2x replaces it by the quoted name of a partial file,
      a `.mkv` by its suffix, put in place once whole.
    - Checked: the command's status, then its file's decoded frames, counted, which also
      proves the file readable. A failure stops the run at its segment, with the command's
      status and last lines; the same seedvr2x command resumes there, no model work done
      again.
    - Tried before any work, at every start, on 5 black frames of the output's size, format
      and tags (0.3 s with libx265 at 1080p), in a directory whose name a quoted `{out}`
      fails on.
    - A setting the manifest records: another command is another job, so a command that may
      need mending goes in a script the option names. Refused with PNG.
  - **Master sizes,** per hour of 1080p at 24000/1001, four times that at 4K: about 100–135
    GiB in `yuv420p10le`, the default, and 540–690 GiB in `gbrp16le` with colour correction
    (measured with `lab` in milestone 5; with `split` in milestone 7, 98.8 GiB an hour on an
    anime episode and 104.8 on a live-action film). The corrected float32 output fills the 16
    bits, tens of thousands of distinct codes in a frame against 300–400 in numz's bf16
    output, whose
    `gbrp16le` masters took 250–350 GiB ([output.md](research/docs/output.md) measured 2.97
    MiB per frame). Rounding the corrected output to bf16 would save 34–43%, for 8 significant
    bits.
  - **Rejected:** `--stream`, the output on stdout for a single compressor process. That
    process can't be paused, so a stopped run would leave parts to join by hand.
- **Assembly** of the segments:
  - **standalone:** joined into one Matroska file by stream copy, with the source's other
    streams (audio, subtitles, chapters, attachments). The join carries sptenc's lessons: each
    segment's duration comes from its frame count, and timestamps are snapped to the frame
    grid. Otherwise the video drifts: 46 ms behind the audio over a 163-segment episode, in
    sptenc's measurements. Built on 2026-10-12 (milestone 6):
    - The job's last unit: made when the last segment is finished, or by a later run of the
      same command, which loads no model. A stop or a failure during it keeps every segment.
    - One ffmpeg process: its concat demuxer with a duration per segment, every packet's
      timestamps set to the frame grid: frame k at the source's first frame's time, counted
      from the file's start, plus k frames, rounded once to Matroska's millisecond, the
      clock of every Matroska file seedvr2x's ffmpeg writes: from 2026-11-18 ffmpeg's master
      (9ced9e34) gives a file with audio a clock of 10 µs, so `-timestamp_scale 1000000` is
      passed where the build lists it, and a finished file is the same under both (decided by
      design on 2026-12-24: under that clock the assembly refused its own file). Packet
      for packet the same frames written as one master, over 131 segments at 24000/1001, 25
      and 30000/1001 and 420 at 24000/1001. A source's own Matroska may hold frames 1 ms
      early, up to 14% of a film's: the finished file holds the grid.
    - The other streams come out as ffmpeg's own remux of the source at that clock holds
      them, packets, chapters, languages, titles and dispositions, the upscaled video in the
      source video's place. They are read from two openings of the source: a plain two-input
      join isn't interleaved (the audio 10 s ahead of the video in the file), which ffmpeg then
      reads badly. A cover picture comes out as Matroska holds one, attached to the file, its file
      name, type and bytes the source's (decided on 2026-10-28, the user: MakeMKV adds one to
      every file it writes; built on 2026-10-29). ffmpeg's remux makes it a one-frame video
      track
      instead, which players list as a second video, and so did the finished file until then:
      the picture is taken out of the remux and attached again, and checked against the
      source's. Another container's cover, an MP4's, is attached the same way, and so is the
      cover of the remake a refusal advises (see [Input](#input)), which made it a video track
      too. As built: its bytes are its stream's one packet, read back from the finished file
      and compared by name, type and bytes, a difference failing the assembly; an MP4's cover
      is named cover.jpg or cover.png by its codec, a second one cover_2, one of another codec
      without a file name and type of its own refused with the remux that leaves it out; the
      advised remake takes the picture out in a command of its own first. Another stream more
      than 1 s ahead of the video in the finished file is warned of,
      not refused: a source's audio that starts late or has gaps leads there, the file whole
      (kept on 2026-10-28).
    - Proven before it is put in place, without a decode: the video's packets those the join
      read, each at its place on the grid, and every other stream's equal to a remux of the
      source's. A failure removes the partial and keeps the segments.
    - Before any work, at every start, the other streams are tried: each into the Matroska
      muxer by ffmpeg itself, then their whole remux rehearsed (2 to 3 min on a film of 33 GiB,
      under 2 s on files up to 5 GiB). Refused there, naming the stream and the remux that
      mends the source: a stream Matroska can't hold (MP4's `mov_text`, Blu-ray and DVD PCM,
      CEA-608; a data stream is left out instead, below) and a stream that starts
      before the file's start, by which the muxer would move the others. A source whose first
      video frame comes before the file's start is refused too, before any unit: no real file
      has shown one (kept on 2026-10-28). A directory output takes every such source.
      - Met on 2026-10-23 (milestone 7, on WSL2): a Blu-ray rip of 18.5 GB was read for 6 min
        with nothing said, then refused for ffmpeg's warning that it couldn't estimate the
        rate of the source's cover picture, a stream of one frame, which the remux the
        refusal advises keeps. Decided on 2026-10-28, built on 2026-10-29: that warning, for
        a cover's stream alone, is tolerated as the codec parameters' are, the picture
        attached to the finished file as above; a line says what the rehearsal reads and for
        at least how long, timed on a read of 64 MiB, before it does; and its result is
        recorded with the first pass's, with the `ffmpeg` and conversions it ran with, a
        resume trusting it once the source's content is compared, for the same `ffmpeg` and
        conversions, where every start of a one-file job paid it again (66 s on a 7.5 GB
        source).
    - Disk: at the end the segments and the finished file sit side by side, about twice the
      master, with the other streams twice while they are compared. Without the room the
      run stops, everything kept, and the same command assembles later.
    - A `--segment-cmd` job's files are checked as the join needs them, at the trial and as
      each segment is finished: Matroska, every frame on the grid, codec headers that are
      the first segment's or decode its frames alike (libx265 writes its build and its
      threads in them).
    - Two assemblies of the same segments hold the same packets, timestamps and records, not
      the same bytes: Matroska's identifiers differ, about a hundred bytes.
    - Built on 2026-10-29, as decided on 2026-10-12:
      - A data stream Matroska can't hold (a MOV's timecode track, an MP4's chapter track, an
        MPEG-TS data stream) is left out of the finished file: a warning at every start names
        it and ffmpeg's reason, the source's chapters being copied all the same, and the
        assembly's last line says what was left out. Audio and subtitles are still refused,
        their refusal's remux leaving the data streams out.
      - The job's manifest stays beside the finished file (`x.mkv.manifest.json`), written
        whole after its checksums, before the work directory goes. The same command again
        makes nothing, the file held to the size recorded; another job to that file is
        refused; an `x.mkv` with no manifest beside it, a link included, is refused before any
        work, nothing replaced, where a new job used to replace it without a word (while a
        job's work directory holds its manifest, the name is that job's); `seedvr2x verify`
        counts a `--segment-cmd` file's frames against it. A stop between any two of the end
        steps is finished by the next run, a test for each.
      - Each segment's SHA-256 is recorded when it is finished, and every segment's is checked
        again before the join, said in a line, `--until` counting it as one more read of the
        masters. A damaged or missing one is recorded unfinished and its shots made again, by
        the run that finds it, at once, where its models are loaded, said in a warning (its
        bytes changed since it was finished: the disk, or another program), once, a segment
        damaged again stopping the run with status 1; a run that loaded none, the assembly
        alone left to it, stops with status 1, naming it, the same command then making it
        again and assembling (2026-10-28). Such segments used to be joined and removed. A
        finished segment found missing or of another size at a start, refused there until
        then, is made again the same way, said in the same warning (decided on 2026-10-29,
        built on 2026-10-30), where a refusal left a job of tens of GPU hours to the user's
        hands; `--plan` says it would be made again, and writes nothing.
      - The assembly's ffmpeg and ffprobe end with seedvr2x (Linux's PR_SET_PDEATHSIG), where a
        killed seedvr2x left its join writing. The others end on their pipes (an encoder at
        its input's end, a decoder at its next write); since 2026-10-30 every ffmpeg and
        ffprobe seedvr2x starts ends with it the same way (decided on 2026-10-29), the user's
        `--segment-cmd` aside, which ends at its input's end, its file discarded.
      - The FFV1 and PNG writers remove a segment's old checksums only once its new file's data
        is on the disk; every name handed to ffmpeg and ffprobe is absolute or begins with
        `./`, so that a relative `-o` holding ": " is no longer taken for a protocol.
  - **with sptenc:** the directory as it is, for `sptenc encode <dir> <out> -f <source>` (or
    `sptenc concat` for one master)

## The record in each output

Decided on 2026-11-03 (the user, after sptenc's own tags): every output carries seedvr2x's
record, what made it, and nothing of the source's but its size. Always written, no option: it
holds nothing personal.

- **What it holds:**
  - the app that made it, its version and seedvr2x's address: `seedvr2x 0.1.0
    (https://github.com/hekmon/seedvr2x)` for the CLI, `seedvr2x-imgserver 0.1.0 (...)` for the
    server, the apps being released at one version;
  - the source's size as stored and the output's as written, upright; the short side asked
    (`--resolution`, given or its default) and the sample aspect used, which the sizes don't
    pin (1080 and 1081 both give 1920×1080 from 1920×1080, by the even crop, with other bits);
  - the DiT's and the VAE's files, by their file names alone (a path would put the user's
    directories in every output), with their SHA-256;
  - the seed, the colour correction, the encode's and the decode's tiles (0 for untiled; where
    the plan is a frame's, its frames' tiles: [each frame on its
    own](#each-frame-on-its-own---quality-deghost), decided on 2026-12-02), and
    the attention kernel, `sdpa` (constant since 2026-11-08, SDPA being the one kernel: an
    output made before with `flash_attn_2` says so);
  - for a video, its window cap in latents (0 for one window per shot), `--quality`,
    `--compile`, its cuts (the threshold they were detected at, or the SHA-256 of the list
    `--cuts` named) and, with `--deband`, the filter its frames were read through; where the
    list marks shots, each marked level with its count of shots, the list's SHA-256 saying
    which ([a level per shot](#a-level-per-shot-marked-in-the-cut-list), decided on 2026-11-24,
    built on 2026-11-25).

  That is what changes the output's bits, so an output can be made again from it, the GPU and
  the libraries' versions aside (a video's manifest records those); the tiles' overlap is fixed
  by the version. The tiles change the bits: each tile passes the VAE with its own surroundings
  and the overlaps are blended, invisibly. Blocks swapped don't: the tests hold them bit for
  bit.
- **The AI mark** (the user, 2026-11-03): IPTC's digital source type
  `http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia`,
  "augmentation, correction or enhancement using a Generative AI model", the field platforms
  read to label a picture so. The EU's AI Act (Article 50) asks providers of generative systems
  to mark their outputs in a machine-readable way, with an exception for standard editing that
  doesn't substantially alter the input; seedvr2x marks them either way.
- **Pictures, PNG and WebP:** one XMP packet (PNG's `iTXt` chunk `XML:com.adobe.xmp`, before the
  image data; WebP's XMP chunk): the version in `xmp:CreatorTool`, the mark in
  `Iptc4xmpExt:DigitalSourceType`, the rest under seedvr2x's own namespace,
  `https://github.com/hekmon/seedvr2x/xmp/1.0/`, whose version changes when a field's meaning
  changes or a field goes, not when one is added. PNG also has its standard `Software` text, for
  the tools that read no XMP. The image server's pictures carry the same. About 1.4 kB a
  picture, no date in it, so the bytes stay deterministic.
- **Videos:** tags on the video stream, named as sptenc names its own (`seedvr2x_url`,
  `seedvr2x_version`, `seedvr2x_dit_model`, ...), the mark among them, on the FFV1 masters and
  on the stream `--segment-cmd` reads, about 0.7 kB a file: the masters' frames, packets and
  checksums are unchanged, and nothing compares their bytes. The finished `.mkv`'s record is
  written by the assembly from the job, as it sets the video's language and title, whatever
  the segments carry: a `--segment-cmd` whose encoder drops stream tags leaves none on its
  segments (the review, 2026-11-03; an MP4 segment the assembly refuses anyway, its time base
  not Matroska's), and the record is still written. A job re-planned on a resume
  (`--accept-env-change`) says so (`replanned`), its values the manifest's for the job, each
  unit's own in the manifest. A PNG directory's frames carry none: the directory's manifest
  holds the record. Upscale Video's file in ComfyUI carries the same tags, its app
  `seedvr2x-comfyui` (decided on 2026-11-13), on its video stream and as the file's own:
  ComfyUI's Save Video drops a stream's tags, in its copy (measured with PyAV 19.0.2) and in
  its new encode (read in ComfyUI 0.45.3), and keeps the file's in both, so the record reaches
  the file a user saves (built that day, impl-video-2).
  The source's video tags stay dropped, its language and title aside (`media/assembly.py`,
  `VIDEO_TAGS`): they describe an encode that seedvr2x's redraw replaces (the user). sptenc,
  the masters' usual next step, keeps its input's stream tags by ffmpeg's default copy unless
  it drops them: checked on sptenc's side.

## Still images

Decided on 2026-11-03 (the user), for v0.1.0: the CLI's still images, and the image server's
pictures, which follow the same rules. A picture is read and written in the library,
in-process, never through ffmpeg: Pillow (12.3) identifies and decodes it, TorchCodec reads
a 16-bit RGB PNG (below), which Pillow cuts to 8 bits, and seedvr2x writes its PNG itself,
no library locked writing one in 16-bit RGB; a still needs no ffmpeg. The figures below were
measured that day on test files, against ffmpeg 9.0's decode.

- **What a still is:** a file the library's reader identifies by its content as one of the
  formats it reads, holding one frame, never told by its name: PNG, JPEG, WebP, TIFF, BMP and
  a GIF of one frame, each tested.
  - Pillow decodes PNG (RGB, palette, grey, 16-bit grey, alpha), BMP, TIFF, GIF and lossless
    WebP as ffmpeg does, bit for bit. JPEG and lossy WebP come from their own decoders
    (libjpeg-turbo, libwebp) in 8-bit RGB, at most 2.5 levels from the CLI's 16-bit reading
    through zscale (57.4 dB of 16-bit PSNR on a 4:2:0 JPEG), about an 8-bit rounding.
  - A 16-bit TIFF is refused in v0.1.0, the refusal giving the command that makes a 16-bit
    PNG of it: Pillow reads it at 8 bits, and nothing locked reads it at 16.
  - A 16-bit colour PNG is decoded by TorchCodec (0.17), torchvision's image decoding being
    deprecated since 0.29 (the user, 2026-11-03: no new code on a deprecated decoder), and only
    there: Pillow, which cuts it to 8 bits, reads every other picture with its metadata in the
    same pass, which TorchCodec doesn't return. TorchCodec is imported on that path alone, its
    import loading the system's FFmpeg libraries where present; it always applies an EXIF
    orientation, so the PNG reaches it as stored. Held to ffmpeg's decode bit for bit. Since
    2026-12-14 the library's extra `files`, not one of its requirements (the registry's entry):
    where it is missing or doesn't load, the 16-bit PNG is refused saying so and how to install
    it, an error of the environment and not of the picture (the image server's 500, not 422).
  - A camera's raw file built on TIFF (DNG, NEF, CR2 and the like) is refused, told by its
    markers (DNG's version tag, a first image marked as a reduced-resolution preview), to be
    developed first, to a 16-bit PNG: Pillow reads its preview as a TIFF, which seedvr2x
    would otherwise upscale without a word (found on 2026-11-03).
  - An MPO, a camera's stereo pair or a JPEG carrying an HDR gain map as its second image (as
    Ultra HDR photos do), is read as its first image, a warning saying what is left out: the
    output is the picture every viewer shows, without its HDR.
  - A raw MJPEG stream and a TIFF of several pages hold several frames: refused as animated
    pictures are, each with its command.
  - A picture over Pillow's limit against decompression bombs (178,956,970 pixels at Pillow
    12.3) is refused, the refusal giving the command that makes a smaller one; one over half
    that, a 108 MP phone photo, is read, a line of seedvr2x's own in place of Pillow's warning.
  - A damaged file is refused, never read in part: a PNG's chunks before its image data are
    held to their CRCs.
  - After v0.1.0: HEIC (stored as tiles, in Display P3), AVIF and JPEG XL. TorchCodec decodes
    the first two, their profile then read from the file's own boxes. Until then the video path
    refuses them, and any other image format ffprobe reads (by its brand where ffprobe reads it
    as an MP4 file, as it reads an AVIF), naming the formats read as pictures, so that none
    runs as a video of one frame.
- **Animated GIF, APNG and WebP,** found holding several frames, are refused in v0.1.0, the
  refusal giving the ffmpeg command that makes a video of the file, at a steady 10 frames a
  second, its transparency dropped, both said (`-vf fps=10,format=rgb24 -c:v ffv1`: an FFV1
  file the video path reads): a GIF's frame delays, palette and transparency would each need
  rules of their own.
- **Transparency:** an alpha plane opaque at every pixel is dropped, said in one line, nothing
  of the picture changing (ffmpeg 9.0 decodes a lossless WebP and a GIF with one, the test
  files holding no transparent pixel). A picture with any pixel not opaque is refused: the
  model would redraw the colours hidden under it and fringe the edges. Its alpha upscaled
  apart and put back is for later, measured first.
- **Pixel formats:** RGB and grey at 8 or 16 bits, and palette pictures; grey and palette are
  expanded exactly to RGB for the model. A grey picture comes back grey, the mean of the
  output's three planes, which start equal. CMYK, and any other mode, is refused.
- **Colour:** the stored values are processed, never converted, as a video's are. The
  source's ICC profile is carried to the output unchanged, and a PNG's colour chunks (cICP,
  cHRM, gAMA, sRGB) verbatim, which seedvr2x reads from the file's chunks itself, Pillow
  reading no cICP; a picture with neither is sRGB, as viewers take it. HDR (a cICP transfer of
  PQ or HLG) is refused, as for video. Other HDR stills come as AVIF, HEIC or JPEG XL, refused,
  or as Ultra HDR JPEGs, read as their SDR picture (above); an ICC profile's own transfer (its
  `cicp` tag) is not read in v0.1.0, the profile carried as any other.
- **Orientation:** processed as stored; the output's pixels are turned upright after the model,
  an exact permutation of the 8 EXIF orientations (a rotation, a mirror or both), and no
  orientation is written, in PNG and in WebP alike (the user, 2026-11-03: seedvr2x recreates
  every bit, so the picture leaves it the right way up, with no tool after it left to honour a
  tag, or to turn and re-encode it; Chrome and Firefox ignore a WebP's, many tools a PNG's
  eXIf). Measured in the card's batch: a few phone photos upscaled stored sideways and
  upright, compared by figures and the user's eyes; revisited if the model draws a sideways
  picture worse.
- **Metadata:** nothing else of the source's is carried, no camera, date or place (its EXIF, its
  XMP). The output holds its profile, its colour tags and seedvr2x's record
  ([The record in each output](#the-record-in-each-output)), upright.
- **Output:** PNG, or lossless WebP (the user, 2026-11-03), in v0.1.0. `-o` is a `.png` or a
  `.webp` file; another extension is refused, the refusal giving the command that converts the
  PNG (seedvr2x owns no lossy encoder: [Output](#output)); a directory, the source itself, a
  file already there or a missing directory is refused, nothing replaced or made. The file is
  written whole, as a finished file is. A PNG has 16 bits by default, all the model made, 8
  bits with `--format png8`, rounded to the nearest code; the video formats are refused. A
  video with `-o x.png` is refused, naming `--format png` and a directory, and `--format png8`
  on a video too.
  - Lossless WebP holds 8 bits and an ICC profile, not PNG's other colour chunks: `-o x.webp`
    writes 8 bits, `--format` refused with it, and a picture of 16 bits, or one carrying cICP,
    cHRM or gAMA without a profile, is refused, naming `.png`, and so is an output side over
    16,383 px, WebP's limit, each before any model loads (decided 2026-11-05: the side was
    refused only once the picture was upscaled). Pillow writes it with the profile, at
    libwebp's method 4 and quality 50, lossless's effort, not its fidelity: 28 to 42% under
    the 8-bit PNG, methods 5 and 6 saving
    nothing more.
  - seedvr2x writes the PNG with numpy and zlib, each row's filter chosen as libpng chooses
    it, at zlib's level 6: in the four cases measured, the smallest file or within 4.5% of
    the smallest, at about 1.3 times the Up filter's time. A grainy 3840×2880 picture at 16
    bits comes out at 46 MB (66 MB before compression), written in about 4 s; level 9 saves
    0.5 to 4.5% for 2.3 to 7.6 times the time. Level 1 wrote the 4K picture of 16 bits in
    1.26 s against 1.80, for 1% more (place-study, 2026-11-05): decided that day, it is taken
    if the same four cases grow by 3% at most. Not taken (design, 2026-12-24): over the four
    cases level 1 grows the files 2 to 7% at 16 bits and the smooth picture 33% at 8 bits
    (`png.py`'s comment), so the level stays 6 (`png.LEVEL`).
- **Options taken on a still:** `--resolution`, `--seed`, the model files' (`--model-dir`,
  `--dit-model`, `--vae-model`), the pins (`--encode-tile`, `--decode-tile`, `--swap-blocks`),
  `--color-correction`, `--input-sar`, `-v`, and `--plan` alone, without a file, which says
  the picture's plan and runs nothing (`-o` still given). Every other is refused, saying why,
  a refusal exiting 1, as a job's does. `--plan` alone on a video is refused, a video's plan
  writing its cut list to the file it names. `--format`, `--quality` and `--min-segment` have
  no value by default, so that one given is told from its default.
- **Size:** `--resolution` is the output's short side, 1080 by default, as for a video
  (numz's). A size given is taken as asked, smaller than the picture included: a large photo
  is redrawn smaller, and the planner's refusals on a small card name a smaller size as the
  way out. Its only bounds are the padding's (17 rows and 16 columns) and the card's memory.
  Where the default makes the output smaller than its source, a picture or a video, one line
  says so and names the `--resolution` that keeps the source's size (the user, 2026-11-03: a
  12 MP photo, 4032×3024, comes out 1440×1080 by default); a size given says nothing more.
- **Model files:** a picture's run checks each model file's SHA-256 as its load reads it, once
  ([Weights](#weights)): the record's SHA-256 is that of the bytes put on the card, pinned file
  or not. Until 2026-11-04 it read each file whole to check it, the DiT's 16.5 GB in about 84 s
  on the RTX 5090's disk, then again to load it; kept so at first (the user, 2026-11-03): the
  CLI is a practical way to upscale one picture; many go to the image server, which loads and
  checks its models once, or to ComfyUI's nodes, which may become the usual way for pictures.
  A 4K picture from 1080p took 181 s on the RTX 5090: 86 reading the DiT to check it, 77
  loading the models, 14 upscaling (2026-11-03, the desktop live, rough).
  - The hash is not that cost (design's agent, 2026-11-03, on the Ryzen 9 9950X3D beside the
    RTX 5090). Python's hashlib, OpenSSL's, uses the CPU's SHA instructions: 2.7 GB/s in
    memory, 0.97 GB/s with them masked, about 6 s for the DiT's 16.5 GB. The models sat on a
    Windows drive, which WSL2 reads through 9p, one 64 KiB message at a time: 170 to 250 MB/s
    whatever the chunk, a second pass no faster, where Windows reads the same file at 4 to
    9 GB/s. From Linux's disk the DiT hashes in about 14 s. The load read the whole file again,
    over the same path: 67 s of its 77.
  - Decided (the user, 2026-11-03), to build after the image server: any model load reads its
    file once, hashing the bytes as it reads them ([Weights](#weights)). A picture's SHA-256
    is then that of the very bytes put on the card, checked at the end of the load, before the
    picture: about 80 s less from a Windows drive, and on Linux's disk the 14 s go inside the
    load.
  - Built on 2026-11-04 (impl-oneread). On the RTX 5090, a 1080p picture to 2160p, the models
    from Hugging Face's cache on the Windows drive, the desktop live: 204.6 s before, 89.7 s
    after, the start alone (the picture excluded) from 191 to 75 s; no hash before the load,
    the load 71.4 s with the hash inside it against 73.9 s without; the two PNGs byte for
    byte the same, the record included. On the CPU, the page cache dropped: the DiT from that
    drive 156.8 s (its hash 94.1, the load's read 62.7) to 66.6 s, the read the bound (247
    MB/s); 3.93 GB of it from Linux's disk 3.5 s to 1.7 s, the hash's rate the bound (2.25
    GB/s, hashlib's 2.7 in memory), about 7.3 s for the whole DiT where hash and read took
    about 15. The read goes in 8 MiB pieces, one thread hashing a piece behind it: hashed in
    turn on the read's own thread, the same 3.93 GB took 2.5 s.
  - Several reads at once double 9p's rate (about 480 MB/s on 4 streams): not taken, the gain
    being WSL's alone.
- **The plan for one picture** (`still_plan.py`): made for a bound, the output's long and
  short sides: the server's, its largest picture in either orientation; the CLI's, its one
  picture as stored, the way the model sees it (decided on 2026-11-04, design, to build: in
  either orientation, a pin of 0 was refused for a landscape 1080p picture that the plan
  itself took untiled, the portrait frame being past the one measured untiled).
  - The DiT's and the VAE's placement (`ModelPlan`) is fixed once for the bound: the DiT on
    one latent (the VAE away first, then the fewest blocks swapped), the colour correction's
    term at the bound's area, and the floor proved over every shape a picture within the
    bound cuts: per class of pictures (the pair of tile spans their padded frame cuts), the
    lesser of the 512-px tile's peak and the class's largest untiled pass. The tiles are
    chosen per picture under that placement, never refused within the bound. The bound's own
    picture is its largest padded rows by its largest padded columns, in each orientation.
  - The picture's resize to its output size runs on the card, from its stored size (in the
    encode's dtype, and in float32 for the colour correction's reference): the plan counts
    those copies in the phase where they live, so a bound takes a largest input too, in
    pixels, the CLI's its picture's (found by design on 2026-11-03: a 100 MP photo is 1.2 GB
    in float32 on the card before its resize). Counted from the tensors' sizes; measured on
    the RTX 5090 at 1.4 to 1.8 times that count (below).
  - The DiT is held to its least at the bound's largest padded frame, plus 0.996 MiB for each
    attention window at the most windows any picture within the bound takes: the 7B's
    windows aren't monotone in the size (a 3000×2000 bound takes 72, a smaller picture within
    it 81), up to 361 at 8K, 0.35 GiB (2.726 MiB a window and 0.96 GiB until the lean
    attention, 2026-11-06: Allocator, Small cards; `peaks.PER_WINDOW`).
  - The largest picture's tiles don't hold for every smaller one: a cut-off tile is counted
    at its rule plus 0.3 GiB, and measured steps aren't monotone (an encode at 752×896 takes
    8.09 GiB, at 752×960 7.70).
  - An addition beside the shot's plan, the CLI's planner then, not a move: the planner's
    choices take a job's types, and its plan matrix (5,120 cases since 2026-11-04) would have
    to hold again. Its margins and its order of choices are the planner's.
  - Measured on the RTX 5090 (2026-11-03, design's agent; SDPA and FlashAttention 2, the
    desktop live):
    - one frame's VAE passes take 0.18 to 0.34 of the video slice's figures the plan counts,
      the same for a tile at every size: the plan is 3.0 to 5.6 times over;
    - the DiT's figure holds: SDPA 0.04 to 0.13 GiB under, FlashAttention 2 at most 5 MiB over,
      within the margin;
    - the colour correction's term at one frame is 1.09 to 1.31 times its count: the decoded
      frame, the float32 reference and cuBLAS's 32 MiB workspace sit beside split's own;
    - the picture's copies are 1.4 to 1.8 times their count. torch's antialiased bicubic, given
      a channels-last view, copies its float32 input and writes its output twice: 30 bytes an
      input pixel and 24 an output pixel in the encode, 24 and 24 in the decode. That is about
      2 GiB short at Pillow's limit, hidden today by the VAE's over-count;
    - reserved memory runs up to 2.75 GiB over the allocated peak (FlashAttention 2, 8K, 36
      blocks swapped).
  - Decided (design, 2026-11-03): the plan for one picture moves onto those figures in the
    image server's first patch, provisional until the card's batch: one frame's VAE fits per
    tile, the copies by the measured rule, the colour term with its frame, reference and
    workspace, and the server's reservation on reserved figures. A contiguous input to the
    resize, which would drop a copy and a write, waits for its bits to be checked against the
    video path's.
  - Built (1b96b25) and run on the RTX 5090 (2026-11-04, the desktop live, a 4 GiB ballast):
    every phase's allocated peak at or under the plan's, the DiT's the tightest, 0.13 to 0.14
    GiB under (1920×1080 to 4K, 3000×2000 to 6000×4000, 12000×6750 down to 4K); the plan's
    own untiled 1080p picture bit for bit to a shot of one frame, 21.39 GiB allocated against
    the decode's 21.52 predicted.
  - The host's figure for the CLI is a video job's process (2.4 GiB, `HOST_RESIDENT`) plus
    the picture's own arrays, provisional until the card measures a still's; the server's is
    a parameter of the plan.
- **The model on one picture:** a still is encoded alone, as a shot's first frame is
  ([Pipeline, per shot](#pipeline-per-shot), step 1: closer to the ground truth, less
  re-rendered by one measure). Measured in the card's batch on blind stills: the picture alone
  against the picture repeated 5 times, its 5th frame kept, at a few times the GPU time. The
  picture alone until then.
- **Measured before it ships** (the card's batch, then the RTX 5090), the planner keeping no
  blind spot: the DiT on one latent at 4K to 8K (FA2 and SDPA, no block and 36 swapped), its
  attention windows' term included, never measured past a video's windows; the one-frame VAE
  passes at 8K and 6000×4000, tiles of 512 to 2048 px, cut-off shapes, and the colour
  correction's term; a still's process memory; whole pictures on card sizes emulated from 16
  to 48 GB, each peak against its prediction; 8K on the 32 GB card; the still's pass on CUDA
  against a one-frame shot's, bit for bit, as it is on the CPU.

## The image server

Decided on 2026-11-03 (the user): `apps/imgserver/`, a production server of pictures, not the
CLI over HTTP. A request sets its size and, if it wants, its seed; everything else is fixed at
the server's start. Its pictures follow [Still images](#still-images)'s rules, through the
library's four modules.

- **Its start:** `seedvr2x-imgserver`, with `--listen` (127.0.0.1:8390 by default, a port of
  its own, not ComfyUI's 8188; or `SEEDVR2X_LISTEN`, the option winning), `--max-size` (the
  largest output, 3840×2160 by default, in either orientation), `--max-input` (the largest
  picture taken, 50 MP by default), `--max-concurrent` (the pictures in flight, 1 by default),
  `--queue` (the pictures waiting, 8 by default), the CLI's model options, its pins (at one
  picture at a time only), `--api-key`, and `-v`. Built on 2026-11-03 and 04 (impl-imgserver).
  - It listens at once, then checks the model files as the CLI does, sizes first and each
    SHA-256 by its load's one read ([Weights](#weights)), pulling them at the pinned revision
    where they are missing, reads the card, and makes its reservation: what the
    models and `--max-concurrent` pictures at `--max-size` from inputs of `--max-input` take
    with the plan's tiles, and the margin, not the whole card (4K from 50 MP: 40.7 GiB on the
    96 GB card). More than one picture at a time needs the whole DiT on the card; one at a
    time may swap blocks. For several, the plan's tiles first, then both VAE passes pinned to
    each tile side down to 512 px, the first plan that keeps the DiT whole and fits; the log
    names the tiles. Where the card can't free the reservation, the start is refused, naming
    the most pictures at that size, and the largest size at that count, that would fit. The
    search remembers the tiles' figures while it runs, and forgets them at its end (built
    2026-11-09, impl-diet-3: a start refused for two 4K pictures on 22 GiB from 67 s to 28 s,
    81 MiB held meanwhile, no plan moved; whole plans remembered would have saved 9%, 270 of
    its 301 plans being distinct).
  - Its allocator is torch's own with expandable segments, a user's setting kept and
    `cudaMallocAsync` warned of: the cap must hold, which `cudaMallocAsync` went 2.06 GiB past
    ([Allocator](#allocator)).
  - The reservation is held: taken in allocations kept until torch has reserved it, freed into
    torch's cache and capped there (`torch.cuda.set_per_process_memory_fraction`, as
    `memory.hold` sets it on a driver that spills). torch gives cached memory back to the card
    on `empty_cache()`, which the placement's trims call as the plan moves the models between
    phases, and where an allocation under the cap can't be served from its cache: the trims do
    nothing while the server holds its reservation, and it takes back what was given when no
    picture runs, saying so. Lost after every picture before that (the RTX 5090, 2026-11-04:
    14.6 of 17.8 GiB kept), the pictures ran 13% (int8) and 27% (fp16) slower. The CUDA
    context, outside torch's allocator, comes on top, said so.
  - A warm-up runs `--max-concurrent` pictures at `--max-size` at once through the models, at
    the bound's ratio with the input as large as `--max-input` allows there, in both
    orientations, proving the plan on the card before the first request.
  - Its log says the reservation, what it holds, and what fits: one picture at a time within
    `--max-size`, a larger one refused; or that many pictures in flight within it, two on the
    GPU at a time, one in each model.
- **A request:** `POST /upscale`, the picture's bytes as the body, told by its content as a
  file is, never by its Content-Type.
  - `Seedvr2x-Resolution`, the output's short side, is required. `Seedvr2x-Seed` is optional:
    a random seed where it is absent, within the range a seed is checked to, and the seed used
    always returned in `Seedvr2x-Seed`, so that any answer can be made again. Any other
    `Seedvr2x-` header is refused, never ignored. The colour correction is always `split`.
  - The answer's format by `Accept`: PNG by default, lossless WebP where it is asked for. A
    picture WebP can't hold (16 bits, cICP, cHRM or gAMA without a profile, or an output side
    over 16,383 px) gets PNG where the client takes it, else 406 before the upscale. The output
    keeps the input's depth, 8 bits for 8, 16 for 16 (a grainy 3840×2880 picture: 10 MB at 8
    bits, 46 MB at 16).
  - The answer: the picture, with `Seedvr2x-Seed`, the source's and the output's sizes, and
    `Server-Timing` (the wait in the queue, the upscale).
  - `OPTIONS /upscale` says what it takes (the user, 2026-11-04): 204, `Allow: POST, OPTIONS`
    and `Accept-Post` (W3C LDP's field) with the media types of the library's formats, behind
    the key; the 422 for a body that is no picture taken carries the same field.
  - Errors, each with seedvr2x's message as text: 400, a header wrong or unknown; 401, a key
    missing or wrong; 406, an `Accept` it can't meet; 413, a body over the limit; 422, a
    picture refused or over the limits; 503 with `Retry-After`, the queue full, or the server
    starting or stopping; 500, a picture failed (out of memory, an output not finite), the
    server still running. The library's refusals carry the reason and the way out apart: the
    CLI adds its ffmpeg command, with the file's name; the server words its own, with neither
    (the user, 2026-11-03: Pillow alone, no ffmpeg, in production).
  - Built so too (impl-imgserver, design's yes, 2026-11-03): 411 for a body without its
    length; 404, 405 and 501 for another path or method; `Retry-After: 15`; a client's head
    within 20 s and its body at 64 KiB/s at least, plus 20 s, the rate held at every moment:
    a client that stops sending loses its place 20 s after its last byte's allowance (decided
    by design on 2026-12-24); connections capped at the pictures in flight and waiting, plus
    32. A client that reconnects at once to keep the places is the reverse proxy's to stop,
    as further authentication is (below, the API key).
- **Running:** a picture is read and checked in its request's thread, a refusal answered at
  once. At most `--max-concurrent` pictures are in flight, the others waiting, up to `--queue`.
  On the GPU, one picture per model at a time (the VAE's encode or decode, the DiT's pass): one
  picture's DiT runs while another's VAE does, their work on the CPU (reading, tiles, PNG)
  beside them, and the reservation counts the models, one VAE share and one DiT share. A
  picture's bits are its own alone, the same kernels on the same shapes, nothing drawn from
  torch's global generators: equal to the CLI's for the same picture, seed and tiles (the RTX
  5090, 2026-11-04, at one at a time and at two). Its file is written in its request's thread.
  Nothing is written to disk; a client gone while its picture waits is dropped.
- **Several pictures at once** (the user, 2026-11-03: in v0.1.0, a small scope to measure it
  in). A picture is one DiT pass over thousands of tokens (about 1,000 at 512×512, 8,000 at
  1080p, 32,000 at 4K), as an LLM's prompt is, not its token-by-token decoding, where batching
  gains the most. Two passes in one VAE at once can't run: its causal convolutions keep their
  memory in its modules.
  - Measured on the RTX 5090 (2026-11-04, the desktop live, rough): 12 pictures, 720p and
    1080p from 4 clients, 40.3 a minute with the int8 DiT one at a time, 42.8 two at once
    (+6%); 38.5 with fp16 one at a time, two refused on 32 GB (the DiT whole leaves no room).
  - Batching, several pictures in one DiT pass, measured there too: 8 to 11% less DiT time for
    two 720p pictures or a 720p and a 1080p, and a picture's bits no longer its own (43 to
    48 dB against the picture alone; int8's integer products don't make it hold). numz's
    rewrite of `repeat_concat_idx` (`vendor/models/dit_7b/na.py:320`) gives a batch's windows
    the text of the wrong sample and fails on two sizes, where ByteDance's
    (`models/dit_v2/na.py:101-142` at e4de8c2) doesn't: harmless at the batch of one seedvr2x
    runs.
  - Decided (the user, 2026-11-04): the 96 GB card measures 1, 2 and 4 at once by the locks as
    built. The link to numz cut the same day ([Vendored model code](#vendored-model-code)),
    batching is measured there too with ByteDance's `repeat_concat_idx` restored, and its
    figures decide whether v0.1.0 has it.
- **`/health`**, for a container's probes: 503 `starting` until the warm-up has passed; 200
  `ready`; on a ready server, 503 `stalled` while a wait on the GPU is past its bound
  (Allocator, the hang), `ready` again once it ends; 503 `stopping`; 503 `failed` after a
  CUDA error other than out-of-memory, which leaves the card's state untrusted: the pictures
  running are answered 500, the waiting ones 503, then the process exits with code 3 (0
  stopped, 1 a start refused, 2 a wrong option, 128+N a second signal), so that Docker's
  `--restart` and Kubernetes restart it (the user, 2026-11-03: plain Docker acts on an exit,
  never on a health check).
- **`/metrics`:** Prometheus' text format, written by the server with no dependency, its tests
  reading it with `prometheus_client`'s parser, a dependency of the tests alone: requests by
  status, the upscale's and the wait's times, the pictures running and waiting, the output's
  pixels, the VRAM reserved and its peak, ready, the longest wait on the GPU in progress, and
  the version and model files. `/health` and `/metrics` take no key.
- **The API key** (the user, 2026-11-03, as vLLM's): optional, `--api-key` or
  `SEEDVR2X_API_KEY`, the option winning, the log saying the key's source and never the key.
  `/upscale` then takes `Authorization: Bearer KEY`, compared in constant time, else 401 with
  `WWW-Authenticate: Bearer`; an empty key is refused at the start. TLS and further
  authentication stay a reverse proxy's, the key making sure that only it reaches the server,
  on a LAN too. Over plain HTTP the key crosses the network in clear, and an option shows in
  the host's process list: the docs say so, and advise the variable.
- **Stopping** (SIGTERM, Ctrl-C): no new request, the pictures running finished, the waiting
  ones answered 503, then the exit.
- **Access:** 127.0.0.1 by default. In a container the server listens on 0.0.0.0, which port
  publishing needs, set by the image's `SEEDVR2X_LISTEN` (the user, 2026-11-04: an address in
  the entrypoint can't be changed, and one in `CMD` is dropped by any option given); the docs
  publish it on 127.0.0.1 unless a proxy is in front.
- **HTTP:** Python's standard library (`ThreadingHTTPServer`), no new dependency; Python's own
  docs call it not hardened for production, which the proxy covers.
- **The Docker image:** a Dockerfile in `apps/imgserver/`, the server's lock installed by uv
  on a slim Linux image, CUDA's libraries coming with PyTorch's wheels; the host gives the
  NVIDIA driver and Container Toolkit. No ffmpeg. Its entrypoint the bare command and `CMD`
  empty, so that options append; `SEEDVR2X_LISTEN=0.0.0.0:8390`, and a `HEALTHCHECK` on
  `/health` through Python at that variable's port. A user other than root (UID 10001), torch's
  and Triton's caches under `/tmp`, so that the image runs under any UID. Published to
  `ghcr.io/hekmon/seedvr2x-imgserver` by a GitHub Actions workflow on release tags,
  linux/amd64, its title, description and licences the Dockerfile's (the workflow's automatic
  labels would have replaced them, the licence then Apache-2.0 alone; decided on 2026-12-24),
  the package made public once first pushed (a personal account's first package is private).
  - The models stay outside, three ways (the user, 2026-11-04): a volume for Hugging Face's
    cache, the default, filled at the first start; the host's cache, the production pattern,
    its `hub` directory alone mounted read-only with `HF_HUB_OFFLINE=1` (never the whole
    Hugging Face home, which holds any token stored); or that directory read-write, the
    container run as the host's user (`--user`). Or a model directory read-only, with
    `--model-dir`. Both bind mounts ran on the RTX 5090 (2026-11-04), nothing written in the
    read-only cache.
  - SDPA, the one kernel of every app since 2026-11-08 ([Attention](#vendored-model-code)); the
    image never had FlashAttention 2 (PyPI has its source only, a long build per GPU
    generation).
- **Tests:** on the CPU with stand-in models, over real sockets on localhost; on the card by
  hand (the RTX 5090, 2026-11-04) and with the batch; no `-m gpu` test of its own yet.

## Memory planner

Built into the CLI, from the validated models in [vram.md](research/docs/vram.md) and
[planner-limits.md](research/docs/planner-limits.md). It makes one plan per job, after the
first pass, whose shots are its input, and before the models load:
- **Budget:** the free memory the driver reports (`mem_get_info`) once the shot detector has
  given its own back and before the models load, minus 0.6 GiB. That covers the desktop and
  other programs without guessing, where the driver refuses a full card. Where it gives
  memory the card doesn't have, that figure isn't the card's, and the plan counts on less
  (see [Allocator](#allocator)).
  - It is read with a first allocation in place, and after a small convolution and a small
    product: a process's first allocation and its libraries take 0.29 GiB that no reading
    before them shows, the margin was bisected against readings after them, and a job whose
    shot detector didn't run (a cut list, a resume) then reads what a new job reads. On the
    96 GB card that gives 94.21 GiB, a budget of 93.61; on a card emulated at N GB, N − 1.49.
    The small product loads torch's cuBLAS workspace, 32 MiB that stay allocated: a pass run
    after it leaves nothing behind.
  - The margin holds for the DiT's phase: on nine emulated cards and the bare one, 5 to 76
    latents, 0 to 36 blocks swapped, its peak came within 0.07 GiB of the prediction.
  - It does not hold for the VAE's passes (2026-10-11): packed to the margin, three plans of
    nine ran out of memory in a VAE pass, at one large request (2 to 5 GiB in one piece, a
    whole frame's or tile's concatenation), the GPU full while torch counted 3.3 to 5.5 GiB
    less than it started with: the pool's slack (see [Allocator](#allocator)). Every VAE
    pass is held 1.25 GiB further under the budget (1.5 from 2026-10-11 to 2026-10-19, a guard
    while the cause wasn't known; see below): with it the nine plans ran with their references'
    frames, the least room left to a VAE pass 1.88 GiB. It costs tile size on every card under
    48 GB (see [To measure](#to-measure)).
    - Measured on 2026-10-13, on emulated cards with the room at 0. The two plans whose passes
      are large fail every time (1080p on 32 GB, its decode in 1600-px tiles, three runs of
      three; 4K on 48 GB, its decode in 1664-px tiles, two of two), at the concatenation of a
      split convolution's pieces, the pieces and their copy both whole: the pass's own peak.
      Emptying the pool on entering the phase, before that request or before every slice doesn't
      save the 4K decode; the pieces written into one output allocated ahead save both, and move
      no bit. Built on 2026-10-16 and taken on 2026-10-17, the one-output convolution: its
      floor, an output of 2.5 GiB, is judged at each convolution's own call by the output it
      gives a slice of four frames, so that every slice of a pass takes one path at that
      convolution (a pass's first slice holds a frame more at every convolution). It takes the
      decodes in square tiles from 1152 px, in tiles of 1104 rows from 1216 px and untiled, the
      encodes in square tiles from 1664 px and 4K's untiled one, and at 1440p its decodes in
      tiles of 1472 rows and untiled, its encodes from 1472×1792 px and untiled. Measured again
      with it on the 96 GB card by the tiles' own driver (21 frames, both codes): every pass
      bit-identical with and without it, and its peaks 0.18 to 5.17 GiB under the planner's
      table, the untiled 4K encode 4.48 under its fit, but for the two passes just over the
      floor, a decode in 1152-px tiles 0.036 GiB over and one in tiles of 1104×1216 0.042 over.
      Built on 2026-10-19: the planner takes the peaks measured with it, rounded up to the
      hundredth, for the passes it takes, those two included (21.99 GiB for the decode in
      1152-px tiles, 22.25 in tiles of 1104×1216), the other passes' as they are, the untiled
      passes their fits (1.61 and 4.48 GiB over their peaks with it, 1080p's decode and 4K's
      encode). Every pass with it that a plan for the cards of 12 to 48 GB or the bare card can
      take, at 1080p, 1440p and 4K, has a run under it that peaked under its prediction. A
      tile's first slice, of five frames, can still ask for its
      concatenation where the four-frame output is just under the floor: in 4K's 1600-px tiles
      3.05 GiB, refused in a whole run with 0.67 GiB of room, loudly, never with other frames,
      1.2 GiB or more under what the planner leaves a pass. Kept as built (2026-10-18).
    - A pass that runs can give other frames, and says nothing. Packed closer than about 1 GiB
      to its peak, a decode ended, a little slower, with frames that are not those of the same
      plan with room to spare, nor always the same from one run to the next: in 640-px tiles
      none of 53 frames moved with 0.90 GiB left, 24 with 0.80 and 48 with 0.70 to 0.50 (157 s,
      then 160 to 188); in 832-px tiles none of 85 with 1.08 and 80 with 0.89 and 0.68; in
      1104×1152 tiles none of 149 with 0.94. One convolution of a decode, run alone: with 0.7
      GiB or more left, its bits in 0.05 s, 0.49 GiB of workspace taken; with 0.6 to 0.2 left,
      other bits, 8.5 times slower, no workspace; refused with 0.1; and the other bits again
      once the memory was free, three calls of three in that process. The cause, read in torch
      2.14.1's source and shown in cuDNN's log (2026-10-16): torch reaches cuDNN through its v8
      frontend, by heuristics, not benchmarks; a convolution whose workspace the allocator
      refuses is tried on cuDNN's next configurations without a word until one runs (on that
      card engine 28, which takes no workspace), and the plan that ran is kept for that shape
      for the process's life; under `cudaMallocAsync` torch counts no refused allocation. So a
      room is judged by the frames against a run with room to spare, not by a run's exit status
      and its peaks, as every plan was until 2026-10-13; and it can't go to 0.
    - By tile size (2026-10-16 to 18, the 96 GB card, emulated cards, `cudaMallocAsync`): a pass
      alone in a fresh process, each tile against its own run on the bare card by every frame's
      CRC-32, an encode by its latent, the deciding cards twice. Every decode the one-output
      convolution takes that ran, from 1104×1216 px to 4K's 2048 and 1080p's and 1440p's untiled
      ones, keeps its frames with 0.68 to 0.97 GiB left and moves them with 0.1 less, refused
      nowhere; its encodes keep their latent with 0.50 to 0.63, and 4K's untiled encode, the 96
      GB card's own, kept it with 0.60 and was refused below (8.03 GiB in one request). The
      passes it doesn't take keep the path they had: decodes from 576 to 1088 px and 1104×1152
      keep their frames with 0.67 to 0.90 GiB (those from 1024 px refused at the concatenation
      first), encodes their latent with 0.47 to 0.87 (4K's 1536- and 1600-px ones, 1080p's and
      1440p's untiled ones and 1440p's other tiles refused at the concatenation first). Whole
      runs, the encode, the windows and the decode in one process, in six tiles under the
      one-output convolution (2026-10-17): their floor the pass alone's within 0.2 GiB either
      way, their frames kept with 1.08 GiB or less left; near it two runs at one card didn't
      always agree (5 of 12), where the passes alone always did. Nothing in torch shows the
      change there; cuDNN's own log does (19 to 40 plans built over the reference's on every
      pass that moved, none on a kept one), a library's log, no interface.
    - Decided on 2026-10-18, built and taken on 2026-10-19: the room is 1.25 GiB, the encode's
      0.4 GiB staying. A VAE pass is left at least 1.85 GiB beyond its predicted peak with the
      budget's margin (2.1 with the room of 1.5): 0.77 over the most a whole run was seen to
      need (1.08) and 0.88 over the most a pass alone needs (0.97). The 0.25 kept over the 1.0
      those measures allow is for what wasn't measured: whole runs in other tiles, cards not
      emulated, other GPU generations and cuDNN builds, whose engines and workspaces are their
      own. With the table under the one-output convolution it gives back a tile one step
      larger in 26 decodes and 14 encodes of the 74 plans for cards of 12 to 48 GB (25 and 13
      for shots of two windows; the room alone, on the old table, 12 and 7), no window or
      swapped block moving. The matrix's nine cases kept their references' frames under it
      (three shapes made again: 1080p on 12 GB, its decode in 640-px tiles, on 32 GB in
      1536-px tiles, and 4K on 48 GB in 1664-px tiles), every refusal one notch under, the
      least room a VAE pass had 1.88 GiB, and the whole GPU suite passed on that code.
  - The plan is made once, from what is free at the start: no option reserves more, and a run
    never plans again as it goes (the user's decision, 2026-10-09).
  - The margin was bisected on emulated cards: a run needs 0.15–0.45 GiB between the free
    memory it starts with and the torch peak of its bounding phase, the decode-bound 8 GB card
    the most (it failed with 0.37 GiB). 0.6 GiB keeps 0.23 over the worst failure, and gives
    back the validated "torch peak ≤ card size − 2 GiB" on those cards.
  - Below the margin a run fails in its bounding phase, after dozens of silent allocator
    retries: it stops in one line, the units it made kept.
- **Host RAM** too. Once the weights are loaded the process holds its own 2.3 to 2.5 GiB, and
  the shots stay flat (2.3–2.4 GiB resident over 6 shots). The weights' file is read at its own
  offsets, never mapped (built on 2026-10-16): a load peaks at what it leaves, 1.1 GiB with
  nothing pinned, 7.5 with 6.38 GiB pinned, 16.3 with the 36 blocks', the same tensors loaded,
  and a file cut short as it loads is refused in one line. Mapped, as safetensors gives a file's
  tensors, every page copied stayed in the process until the file's read ended, and a load
  peaked at 16.3 to 16.8 GiB whatever the plan pinned: no need, since the kernel takes such
  pages back when asked, but a peak no plan could count. On top of the process's own memory come
  the
  pinned host copies of what leaves the GPU (15.19 GiB for the DiT's 36 blocks, 15.81 with
  its other parameters and the VAE's when a plan keeps the two models apart, see
  [BlockSwap, rewritten](#blockswap-rewritten)) and a tiled shot's scratch, up to its
  allowance. The plan counts them against the host's available memory: a job they don't fit,
  or whose copies the host won't pin, is refused before the run, naming the RAM it needs.
  The plan reads the host's available memory as the load does, a container's memory limit
  included, and the load checks again; on Windows, GlobalMemoryStatusEx's available physical
  memory, Task Manager's "Available" (2026-11-08, impl-nodes-6: within 0.11 GB of Windows'
  own counter in three readings on the user's desktop; unread there before, so that a clip's
  12.51 GiB output beside 8.23 GiB of weights kept went unchecked).
  - The planner sets the scratch's allowance per job: half of what the host has available
    once the pinned copies and the longest shot are counted, and no more than the longest
    tiled shot needs
    (provisional, until measured on a consumer host). Too small, shots go to disk; too
    large, the system kills the run. It is recorded for information: it shapes no bit. It
    never takes what the process's own 2.4 GiB need, so that no job is refused for its
    allowance; where the host's memory can't be read, said in a warning, it is the longest
    scratch, 8 GiB at most. A frame taken alone counts too: where its tiles are tiled and the
    plan's own passes are not, the allowance holds a frame's scratch, within the same bounds
    (decided by design on 2026-12-24: it was 0 there, each frame making and removing a scratch
    file a pass, 634 ms against 75 ms a 1080p store on a Windows drive under WSL2).
  - A shot waits in system memory between its units, a latent half a byte a padded pixel (1.01
    MiB at 1080p, 4.01 at 4K), and the plan counts what the run holds of a shot at the moment it
    holds the most, for the job's shot that holds the most, with the pinned copies and ahead of
    the scratch's allowance (built on 2026-10-12). For a shot of L latents in n windows: its
    encode's end, 2 L, the latent and the buffer it is made from; the check of its latent for
    NaN and inf, read a latent at a time, L + 2.5; its windows, 2 L and the window being
    written; its decode's start, its windows read back (L + 2 (n − 1)), the merged latent,
    allocated once (L), and one join's mix (6); its decode, L. The most is 3 L for a shot in one
    window, 1.5 bytes a padded pixel and a latent, and for a long shot its merge, 1 byte and the
    latents its windows share: 0.76 GiB for a shot of a minute at 1080p in windows of 20 and 7.5
    for ten minutes, 3.03 and 30.1 at 4K in windows of 17 (1.25, 12.4, 4.95 and 49.4 as first
    built, the check then holding 3.5 L). A shot in fewer windows can hold more than a longer
    one (12 latents in one window hold 36 latents' worth, 13 in two 34): the plan's line and a
    refusal name the shot. A job that doesn't fit is refused, naming each part and the shot.
    - Left: the windows are read back whole at the decode's start; read one at a time into the
      merged tensor, a long shot would hold 2 L and a window.
    - The count is the code's, held by one measure on the CPU: a long shot's resident memory
      against it is still unmeasured.
- **Per-phase peaks** (P = output megapixels, T² = a tile's area in megapixels):
  - VAE encode ≈ 1.2 + 8.8·P GiB, decode ≈ 0.8 + 16.1·P GiB (flat beyond 9 frames)
  - tiled, from 1024-px tiles: encode ≈ 1.36 + 8.66·T², decode ≈ 0.44 + 16.29·T², refitted
    at 4K up to 2048-px tiles, where vram.md's fits fell 1.7 GiB short. Below 1024 px,
    vram.md's: encode ≈ 1.7 + 8.4·T², decode ≈ 1.6 + 15.6·T². The overlap doesn't move them.
    Each adds what is on the GPU before the call: the VAE's weights (0.47 GiB) and the DiT
    blocks the plan leaves there in that phase, not the shot's frames, since seedvr2x feeds the
    encode slice by slice (numz moves a batch's frames there first, 0.046 GiB per 4K frame).
    - Measured on seedvr2x's own tiled passes (2026-10-11, 21 frames, encode and decode): 512
      px 3.52 and 5.89 GiB, 768 px 7.08 and 11.11, 1024 px 10.47 and 17.46, 1280 px cut off at
      1080p's 1,104 rows 13.55 and 23.34, 1536 px 21.50 and 38.73, 2048 px 37.76 and 68.51.
      Then every square from 512 to 2048 px in steps of 64 and the tiles cut off at 1080p's
      1,104 rows and at 720p's 752, each tile fed alone: up to 0.03 GiB under the same tile
      in a whole frame. Under the one-output convolution (2026-10-17) the passes it takes
      measure lower: 1536 px's decode 36.74, 2048 px's encode and decode 36.33 and 63.34; the
      decodes of squares from 1152 px and of 1104-row tiles from 1216 px 0.18 to 5.17 GiB
      lower but for two 0.04 higher, the encodes of squares from 1664 px 0.22 to 1.43 lower.
    - The fits don't hold to the margin. From 1024 px up a decode sits 0.07 to 0.34 GiB
      under its fit, and below up to 0.67 over it (576 px). An encode moves in steps, not
      with the tile's area: from 0.39 GiB under its fit (1472 px) to 0.80 over (832 px). A
      cut-off decode tile follows its area between the squares within 0.09 GiB but one, 0.30
      over (752×896); a cut-off encode tile stands from 0.68 under that line to 0.20 over.
    - So the planner takes the measured peak of every tile measured, the 25 squares and the
      20 tiles cut off at those two sizes' rows, the larger where one was measured twice, but
      for the passes the one-output convolution takes, which take their tile's measure with it
      (whole frames in those tiles peaked under it). A
      cut-off tile of another size takes the larger of its fit and of the squares' line at
      its area, and 0.3 GiB more, the most a measured one stood above that being 0.27. A
      tiled pass takes the most any tile of its grid takes: at 720p's rows an encode tile of
      896 px takes more than one of 960. One card and one cuDNN measured them all: another
      generation's may choose other kernels, unmeasured. Measured again in bytes on the RTX
      5090 on 2026-11-15 (To measure, the cards), a decode in tiles of 960 px is 5.00 MiB
      over its figure, at 1080p and 4K alike and in every shot, where every other side
      measured is 2.4 to 10.2 MiB under: decided that day, that side takes its measure, the
      larger as for a tile measured twice. Built that day, 15.675 GiB for 15.67; and, the
      table read again against planner-limits.md's thousandths, the two decodes still under
      their measure, both of tiles cut off at 720p's rows, take theirs too: 752×832's
      11.493 GiB for 11.49 and 752×960's 12.694 for 12.69, 3.1 and 4.1 MiB more. Every
      decode is planned at or over its measure. The encodes keep their hundredth, 16 of
      them up to 4.3 MiB under their measure, the 0.4 GiB every encode is planned over its
      peak covering them.
    - Built on 2026-10-12. On nine emulated cards a tiled decode came within 0.02 GiB of its
      measured tile, and a tiled encode 0.39 to 0.41 GiB under its prediction: the 0.4 GiB
      every encode is still taken to hold over its peak, which a measured tile no longer
      needs (see [To measure](#to-measure)).
    - Untiled, the fits hold in step 0's padding: at 1080p 19.35 GiB to encode against the
      fit's 19.85, and 34.83 to decode against 34.93.
    - A pass's peak doesn't grow with the shot: no VAE pass keeps anything of the shot on
      the GPU (built on 2026-10-11). An encode takes each slice's part of the latent off the
      GPU as it is made, a decode takes its latents from system memory slice by slice, and a
      tiled encode sums there and divides slice by slice. At 1080p a shot of 301 frames
      peaked where one of 21 does, to the byte, untiled and in 1024-px tiles, as did one of
      101 frames at 4K in those tiles. A process's first VAE pass left 32 MiB allocated
      behind it: torch's cuBLAS workspace, taken at a process's first matrix product and
      kept, which the planner's footing has loaded before the free memory is read.
  - the colour correction, counted in the decode's phase, where it runs on each decoded slice:
    0.56 GiB per 4K frame it corrects at once
    ([colour.md](research/docs/colour.md#cost-and-what-streams)).
  - DiT (7B fp16) ≈ 15.87 GiB + 127.16 KiB per token + 2.726 MiB per attention window, the
    windows counted with the model's own window functions (the larger of its two layouts).
    That fits 26 window lengths, 1–78 latents at 1080p and 1–19 at 4K, to 0.005 GiB; tokens
    alone were up to 0.83 GiB off at 4K, since each attention window repeats the 58 text
    tokens. The other models' constants are in vram.md. Those are the plain attention's
    figures: since the lean attention (2026-11-06, below) the planner takes 61.24 KiB a token
    and 0.996 MiB a window (`peaks.PER_TOKEN`, `PER_WINDOW`).
    - The fit is FlashAttention 2's: 12 latents at 1080p measured 28.316 GiB for 28.320. Under
      SDPA, which a machine without a FlashAttention build runs, the DiT peaks higher, the same
      with blocks swapped, so the planner holds a fit per attention backend and takes the run's
      (built on 2026-10-12). SDPA's is 4.69% more a token and 0.141 GiB, an upper bound of the
      45 windows measured under it, each with its swapped blocks and its VAE: 29 on the 96 GB
      card (1 to 70 latents at 1080p, 1 to 17 at 4K; 0.017 to 0.131 GiB under the bound) and 16
      on an RTX 5090 (1 to 21 at 1080p, 1 to 5 at 4K; 0.0009 to 0.105), which reads 0.02 to 0.03
      GiB over the first card at the same windows and sets the constant: the 29 alone give 0.124
      GiB, which the desktop card's 4 latents of 4K pass by 0.016. Since the lean attention
      (2026-11-06, below) the two kernels peak alike and share one fit, and since 2026-11-08
      SDPA is the one kernel.
    - The 15.87 GiB hold the DiT's weights (15.35) and the VAE's (0.47), which numz keeps on
      the GPU in its DiT phase. A swapped block takes its 0.42 GiB off, but for the two blocks
      in the slots (see [BlockSwap, rewritten](#blockswap-rewritten)), and the VAE sent away
      for the phase its 0.47 (measured on numz: 28.15 to 27.68 GiB). numz's own swap, one
      block on the GPU at a time, saved 0.42 GiB × (S − 1) for S blocks, to 0.01 GiB.
      seedvr2x's, measured on 2026-10-11: 0.4220 GiB a swapped block but the two in the
      slots, to 0.001 GiB, at 1, 6 and 12 latents at 1080p and at 4K (28.316 GiB to 13.968 at
      12 latents with all 36 swapped), so that one or two swapped blocks save nothing; and
      0.467 more with the VAE away.
    - Between a shot's windows the run keeps nothing of the shot on the GPU (built on
      2026-10-12), and its noise is drawn in system memory (built on 2026-10-16): latent and
      noise wait there, each window's slices are sent for its pass, and its output leaves before
      the next runs. The DiT's phase is judged by its longest window alone. A shot of 48 latents
      in 8 windows at 1080p peaked at 9.49 GiB on its windows of 8 latents and 8.40 on those of
      7, as one-window shots of those lengths do (measured with the noise drawn on the GPU,
      whose draw took 1.15 GiB there). The nine matrix plans didn't move with the draw's term
      gone: in each the window's peak was the larger already.
  - On the 96 GB card, in numz's padding (1,088 rows at 1080p): windows of 78 latents (309
    frames) at 1080p, 0.56 GiB to spare, and 19 (73 frames) at 4K; one latent more fails
    within 3 s.
  - As the planner has them, in step 0's padding (1,104 rows at 1080p, 2,192 at 4K), on
    cards emulated at 16, 24, 32 and 48 GB and on the 96 GB one:
    - every block on the GPU, the VAE away: at 1080p 6 latents on 24 GB, 14 on 32 GB, 30 on
      48 GB and 77 on 96 GB, where 76 (301 frames) ran in 92.92 GiB; at 4K 3 on 32 GB, 7 on 48
      GB (run: 44.86 GiB) and 19 on 96 GB
    - all 36 blocks swapped: at 1080p 12, 20, 28, 44 and 91 latents on 16, 24, 32, 48 and 96
      GB (run: 12 with 35 swapped, 20 in 21.58 GiB of a 21.94 budget, 44 in 45.69); at 4K 3,
      5, 6, 10 and 22 (run: 5 on 24 GB, 22 on the 96 GB card in 93.41 GiB)
- **Choices, in order,** the same plan for every shot of the job:
  1. The window, the biggest quality lever (fewer joins): the longest shot's length when it
     fits; else the longest window that fits, the VAE off the GPU for the DiT's phase first,
     then as many blocks swapped as it takes, up to all 36. A card swaps blocks before it
     shortens a window, the 96 GB one included, on a shot longer than its 76 latents. The
     plan records the longest window the job really runs, 5 latents at least once a shot is
     split: under any cap from 20 to 37, a shot of 38 latents runs as two windows of 20.
     Each run of a shot is laid out under the cap by its own length, and the layout doesn't
     grow with the length (39 latents under a cap of 20 run as 15, 14 and 14, 38 as two of
     20), so a later run (`enhanced`, `maximum`, or a shot marked so) can run longer windows
     than its shot's first: at 1080p, a shot of 150 frames at `maximum` under `--window 20`
     needed 2.37 GiB more than its budget in its later runs, by the planner's own figures
     (review1224, 2026-12-24). Decided by design on 2026-12-24: the DiT's phase is judged by
     the longest window of every run, a job of one run a shot planned as before; the plan may
     then differ by level.
  2. The fewest swapped blocks that hold that window.
  3. The largest VAE tiles, the decode's then the encode's, none where the untiled pass fits;
     a frame upscaled on its own takes at most 1280 and 832 px ([each frame on its
     own](#each-frame-on-its-own---quality-deghost)). The DiT leaves the GPU for the VAE's
     phases before a tile shrinks.

  Where the plan so made takes more system memory than the host has, the VAE's weights stay
  on the GPU for the DiT's phase and the fewest more blocks are swapped in their place, when
  that fits the host or takes less of it (0.47 GiB of pinned memory; never under
  `--swap-blocks`; provisional).

  Where it still takes more than the host has, before the window shortens, the DiT stays on the
  GPU for the VAE's phases, a block more at a time, and their tiles shrink as that takes, the
  largest whose plan fits the host too (built on 2026-10-16), the window being the larger lever.
  The VAE's weights kept, above, never cost tiles that sending them away would keep: of 4,594
  plans of a grid of 67,200 jobs where both fit, the same tiles in 3,026, smaller ones with the
  VAE away in 1,568, larger in none. Then the planner takes the longest window whose plan fits
  the host as well as the card, the other choices made again under it (built on 2026-10-12). The
  plan's lines say what the card alone takes and what its plan takes of the host. The tiles
  shrink under `--window` and `--swap-blocks`, being the planner's there, never under a tile pin
  nor on a resume, whose plan is recorded; the window never shortens under `--window`, whose
  refusal names the window that would fit. A job is refused for the system memory only where no
  such plan fits both: on a grid of 4,000 jobs at 36 free memories and hosts of 2 to 40 GiB,
  31,649 plans were refused and 16,736 are, none any more where a plan made with less free VRAM
  runs, and 9 plans changed, each to a longer window. A 1080p shot of 301 frames with 80 GiB of
  VRAM free and 16 GiB of system memory runs in two windows of 39 latents with nothing pinned,
  where the card's own window of 76 pins 35 blocks, 17.40 GiB. Where the VAE kept and the tiles
  shrunk don't fit, the tiles shrink from the plan with the VAE away too (provisional). Where
  both fit, the VAE away is taken when its tiles are no smaller on either pass and it swaps
  fewer blocks (built on 2026-11-12: the matrix's case 2385, int8, 48 GB, 4K, 6 GiB of system
  memory, swapped 4 blocks with the VAE kept for the tiles the VAE away reaches with none;
  the two plans' times on a card unmeasured, provisional).

  What follows from them:
  - The tiles are squares, their side a multiple of 64 px from 512 up, cut off at the
    picture's edges (a 1280-px tile at 1080p is 1104×1280), the largest that fit (a frame
    upscaled on its own: at most 1280 px to encode and 832 to decode, [each frame on its
    own](#each-frame-on-its-own---quality-deghost)). A shot's frames take about the same time
    whatever the tile (a 4K frame 5.3–5.6 s to encode and 11.5–12.3 s to decode in numz's
    batches of 21 frames with 1024-, 1536- or 2048-px tiles; seedvr2x's jobs at `standard` on
    the 96 GB card within about 6% from one pair of tiles to another, 2026-12-04), a frame
    upscaled on its own not, and smaller tiles drift more in colour, though after `split` too
    little to set a floor down to 512 px, the smallest tile the planner makes (see [Beyond
    numz's `lab`](#beyond-numzs-lab)). The eyes agree (2026-10-21, blind, seedvr2x at 1080p on
    5 clips with flat areas, `split`): tiled against untiled, with decode tiles of 1024 or 512
    px, encode and decode tiles of 512 px, or a 32 GB card's plan, the same on 16 of 37 places,
    7 for untiled and 6 for tiled by small margins ("hard to tell", "a little bit"), 1
    undecided (sharper against smoother), and 4 of 4 loops alike; 7 crops of a flat sky
    couldn't be judged at all, nothing in them to recognise, the uncorrected control's two
    among them. The worst 60×60 block moved 0.07 to 0.54 of a level and the flattest third 0.03
    to 0.28, where 512-px decode tiles move it 9.36 without correction
    ([colour.md](research/docs/colour.md#through-seedvr2xs-split-for-the-eyes)).
    The encode's drift more than the
    decode's (at 512 px, 33.4 dB from the untiled run against 38.3,
    [vram.md](research/docs/vram.md#tiling)). The planner chooses none above 2048 px, the
    largest measured.
  - Nothing caps a large card but a frame alone's tiles, by speed: the memory a 16–32 GB card
    spends on BlockSwap and tiles goes, on 96 GB and more, to longer windows.
  - **`torch.compile`: the VAE, opt-in, in v0.1.0; the DiT, not** (decided on 2026-10-24,
    the user, on compile-2's study on an RTX 5090,
    [compile.md](research/docs/compile.md); built on 2026-10-30). PyTorch's compiler turns a
    model's Python code into fused GPU kernels the first time the model meets an input of a
    given shape, and compiles again for each new shape. A job's frame size being fixed, the
    DiT's shape is its window's length in latents, and the VAE's, called slice by slice,
    stays the same all job long. numz's figures
    ([vram.md](research/docs/vram.md#torchcompile)) don't hold for seedvr2x: its compiled
    VAE took twice its memory because its exclusion of the causal convolutions never took
    effect ([bug 15](research/bugs/15-compile-vae-exclusion-dead-code.md)).
    - `--compile` compiles the VAE with those convolutions left out of the graph, as numz
      meant: each pass 0.79–0.95 of plain's time, its peak 1.04–1.10 times plain's, 4 to 6
      min of compilation per process in the study (238 s for its 1080p job), paid before the
      DiT loads. Built (2026-10-31), a new 1080p job compiles in 4 min 0 s on the RTX 5090's
      machine with its directory on Linux's own disk, 1 min 31 s on a resume, its cache warm,
      and in 6 min 23–27 s and 1 min 49 s on a Windows drive under WSL2, where the cache's
      8,273 small files are written through the drive's mount; a 4K job's 8 shapes took 8 min
      42 s there. The study's 238 s had one shape fewer, its encode untiled, its cache on
      Linux's disk. On a 32 GB card a whole 1080p job's units took 10% less (880 s against 980
      at plain's own tiles), so a long job gains about a tenth, an hour of 1080p about 2 h of
      22: its units saved 100 s over 1,079 frames, 0.093 s a frame. So a job under about 2,600
      frames loses on Linux's disk, about 1,000 more for each resume, and under about 4,200 on
      a Windows drive, about 1,300 more for each resume (the plan line's 4 min and 1 min 30 s,
      6 min 30 s and 2 min).
      It is a setting, recorded as compile_vae: its frames are not plain's, but the same in
      every process. The VAE alone, compiled against plain on the same latent, gave frames
      59.0–61.8 dB apart (2 to 9 levels at most), the encode's latent 0.10–0.14 apart at most
      ([compile.md](research/docs/compile.md)); the 51–61 dB said here until 2026-10-31
      were the compiled DiT's. A whole job's frames, measured on 2026-11-01 on the RTX 5090
      (three 1080p excerpts of about 100 frames, two live action and one anime, plain code
      pinned to the compiled plan's tiles, window and blocks): 54–61 dB from plain code's
      (medians 54.9, 55.1 and 60.3), where another seed is 34–46 dB. That is 4–7 dB under the
      VAE alone's range on the live clips' medians and inside it on the anime's, the DiT
      carrying the encode's difference through a whole job; the VAE alone was measured in the
      study, not on these jobs. The live clips' largest differences sit in the frame's top-left
      corner, far from the tiles' seams, where the two seeds' single largest one sits too.
    - Built with it (2026-10-30):
      - inductor's deterministic mode, kept on through every trace: torch 2.14.1 resets it at
        each trace's end (its restoring use_deterministic_algorithms sets inductor's flag too).
        Without it, Triton's runtime autotune picks a reduction's block size by timing, so two
        processes sum in other orders and their frames differ; with it, cold processes, warm
        caches and a resume with a fresh cache gave the same frames, at no measured cost;
      - the planner holding a compiled pass to 1.1 times its tile's plain peak, from its
        measured table, and choosing smaller tiles where that doesn't fit;
      - only the VAE's shapes measured compiled (decided on 2026-10-24: the planner keeps no
        blind spot): tiles up to 2,048 px on both passes, a tile's side its edge-cut tiles'
        too, and the 1080p frame whole (padded to 1,104 by 1,920 at most) for both passes,
        the decode's since 2026-11-12. Up to 1856 and 1152 px until the
        96 GB card measured larger ones on 2026-11-11 (impl-box-1): a 4K job's passes
        compiled on tiles of 1,536 and 2,048 px, each at or under the plan's 1.1 times its
        plain peak, the 2,048-px encode the closest (56.20 GiB allocated against 56.23), its
        decode 82.89 against 85.55. Widened that day (impl-box-2), the planner's own compiled
        plans then ran every step at or under plan, 4K at 96 and 48 GB, 1080p and 1440p at
        96 GB, their edge-cut tiles too (1,104 px by 1,856 and by 128, 1,472 by 2,048 and by
        576); other frames' edge-cut tiles are taken by their side, unmeasured (PROVISIONAL).
        The widening moved compiled plans alone, none to a smaller tile or a refusal, and
        10 refused before are planned; in one case of the matrix (int8, 48 GB, 4K, a host
        of 6 GiB) the planner took 4 more blocks swapped for the same tiles, its host short
        of a larger tile's room: mended on 2026-11-12 (Choices, the VAE away where both
        fit). The compiled decode untiled at 1080p peaked 1.06 times plain, 22% faster
        (impl-box-2, one clip): it takes the encode's rule, the 1080p frame whole (decided on
        2026-11-11, built on 2026-11-12), an untiled pass one shape of the warm-up's;
      - the VAE compiled right after the plan, before the DiT loads (the user's idea,
        2026-10-24): the VAE alone on the card, its shapes compiled with torch's own
        workers, then the workers shut at once (`shutdown_compile_workers`), before the
        DiT's blocks are pinned. The workers' 4.4 GiB of host memory (32 of them here, 16
        GiB summed RSS, most of it shared) comes and goes while the host holds little; the
        calibration then times the compiled passes;
      - inductor's modules imported before the environment is recorded, so that a resume
        compares the same;
      - the compile cache in the job's work directory, warm on a resume. Kept there under
        WSL2 too (decided on 2026-10-31), where a job on a Windows drive compiles longer than
        on Linux's own disk (6 min 23 s against 4 min 0 s for a new job, 1 min 49 s against 1
        min 31 s on a resume, on the RTX 5090's machine): the cache's 8,273 small files cost
        that through the drive's mount, but a second place for a job's files would outlive
        the job deleted by hand, on the disk with the least room; the plan's line says the
        drive's time;
      - `--plan` and the plan's line saying the compilation's time;
      - its `--help` with no figure that drifts (2026-11-01): what it gives and costs, the
        times left to the plan's line, the break-even to the manual;
      - the decoder warmed in the layout the run hands it its latent in, the DiT's, dense, the
        calibration's decodes handed it too, so that they time the run's own decode (built on
        2026-10-31): warmed in the encode's channel-major layout alone, an RTX 5090 run had
        compiled 12 graphs in its decodes, after the warm-up. At 1080p the calibration's decode
        then read 0.497 s a frame against 0.528, one calibration each, the job's decodes
        estimated 0.4% over where they had been 1.4% under;
      - numz's recompile limit, 128, raised to 1024 and the accumulated one to 8192, never
        lowered, and a hit during the warm-up refused, nothing run (built on 2026-10-31,
        provisional until the 96 GB card's larger shapes): torch 2.14.1 counts the limit per
        code object, and with the causal convolutions out of the graph every ResnetBlock3D's
        frames share one. Warmed in two layouts at 4K, one reached 127 entries and hit it, its
        other shapes then running plain without a word.
      Nothing of the warm-up could go (2026-10-31): every graph is one the job meets, each tile
      shape, interior and edges, at each kind of slice its shots and its calibration call (a
      shot of one slice, a first slice, the next ones). Its time is the cache's drive (above):
      the plan's line says the drive's figures, a new job's and a resume's, provisional until
      the 96 GB box measures them, inductor's compilation being the CPU's work. Those are a
      1080p job's 6 tile shapes: a 4K job's 8 took 8 min 42 s where its line said 6 min 30 s,
      about 65 s a shape both times. Since 2026-11-01 the line counts the job's own shapes
      (decided on 2026-10-31): about 65 s a shape for a new job and 20 s on a resume on a
      Windows drive, fitted on those two jobs, and 40 and 15 s on Linux's disk, fitted on one
      1080p job; provisional until the 96 GB box measures. Replayed on those same two jobs, it
      said 6 min 30 s for 6 shapes and 8 min 40 s for 8, where the compilations took 6 min 27 s
      and 8 min 38 s: a check of the fit, not of another host, disk or set of shapes. On
      the 96 GB box (impl-box-1, 2026-11-11, Linux's disk and 48 CPUs), a 1080p job's 3
      shapes compiled in 1 min 46 s new and 33 s on a resume, where the line said about 2
      min and 45 s, and a 4K job's 8 in 4 min 9 s and 1 min 23 s, where it said about 5 min
      20 s and 2 min: the line, fitted on one host, says more on that one, and stays. The
      1080p job's calibration then compiled 3 graphs more, which the warm-up missed (under
      main's range and the widened one, impl-box-1 and 2). Found on 2026-11-12 (impl-box-3):
      the untiled encode is given `input_transform`'s view of the frames, channels first by a
      `permute` and not contiguous, where the warm-up gives contiguous zeros, so that the
      encoder's guards failed on the stride, once for each kind of slice; a tiled encode's
      crops are copies, so 4K and 1440p met none. The same job with the encoder's input made
      contiguous compiled none, its 192 frames the same bits. Decided that day: the warm-up
      makes its zeros in the layout the run gives each pass, the untiled encode's through the
      run's own transform, which costs the run nothing (a copy in the run would take 64 MB a
      slice at 1080p). Built on 2026-11-13 (impl-batch-1: a test holds the run's encoder
      inputs, shapes and strides, to the warm-up's). Checked on 2026-11-15 (impl-box-5): a
      compiled 1080p job compiled no graph after its warm-up, and with impl-box-3's tiles
      pinned gave its 192 frames bit for bit.
    - The DiT isn't compiled in v0.1.0: 2–3% of a long 1080p job on a 32 GB card (the DiT is
      a fifth of its units; compiled block by block over seedvr2x's own swap, a window takes
      0.77–0.80 of plain's time), a loss on a short one (each new window length compiles
      mid-job, 68–85 s at 1080p), and three memory failures not understood: a window's first
      call from 20 latents, a new length's first call mid-job near the budget, and a resumed
      process's leftover. The whole model compiled fails over seedvr2x's swap; one
      compilation for every length (dynamic shapes) compiled again anyway, and ran slower.
      Later, maybe: only the lengths that pay, PyTorch's recompile limit (8) raised, once the
      jump is explained, on the 96 GB card too. Measured there on 2026-11-12 (impl-box-3, the
      shipped sharp 7B at 1080p under SDPA, each block compiled, 36 swapped or none): a step
      14 to 18% faster from 45 to 104 latents (22% at 20), and every peak, the first call's
      included, at or under plain's from 20 to 104 latents: the jump at 20 latents is gone
      under SDPA and the lean attention. But each new length compiles anew, 85 s at 20
      latents to 220 s at 104, torch's limit of 8 stopping it after three lengths, and a job
      meets many (that episode 71): its compiles would take hours to save some 10 minutes of
      its windows' 1.17 h. Its bits are its own, each step equal to its first and not to
      plain's. Still not in v0.1.0; one compile for many lengths, or few lengths, after it.

    The plan's record keeps both flags: compile_vae as the user sets it, compile_dit false.
    A job that `--compile` can't run within the shapes measured compiled is refused, never run
    plain in its place (decided on 2026-10-29, built on 2026-10-30): a pin beyond them, or no
    compiled plan fitting where a plain one would. The refusal names the pass and the shapes
    measured, and advises the same command without `--compile`, or with a pin within them,
    found by planning it, each on a line of its own; the first pass is kept, as after any
    refusal, and `--plan` says the same. The modules `--compile` brings in (inductor's) count
    in the environment only between two runs that both compile: a plan switched to or from
    `--compile` is planned again from its record, as for a pin, with no flag asked, its
    compile cache removed when it turns plain.
  - **A size that doesn't fit is refused, never degraded.** When the smallest window, 5
    latents, doesn't fit the DiT's phase with every block swapped, the job is refused before
    the run; no pixel cross-fade stands in (see [Pipeline](#pipeline-per-shot)).
    - The rule counts in free VRAM, never in card sizes (the user's word, 2026-10-10): the
      message gives the free VRAM the size takes, what the driver reports free, and the
      largest output size that fits in it. A card that drives a desktop is judged by what it
      has left, and a 96 GB card half taken by another program is a 48 GB one to seedvr2x.
    - At 4K the smallest window takes 22.40 GiB of free VRAM with FlashAttention 2: a peak of
      21.80 GiB (21.78 measured) and the margin. A 16 GB card never has that. A card emulated
      at 24 GB, 22.51 GiB free, runs it whatever the shot's length (101 frames run, every
      window at 21.78 GiB), its VAE passes in 1408- and 1088-px tiles; a quarter of a GB
      less is refused, naming `--resolution 2144`.
    - Under SDPA that window takes 23.47 GiB of free VRAM, a peak of 22.87 GiB (22.80 measured
      on the 96 GB card) and the margin: a 24 GB card is refused 4K without FlashAttention 2. No
      window goes under 5 latents to make the room. Both figures are the plain attention's:
      since the lean attention and the reserve by the step (2026-11-06) the planner plans a 4K
      shot in 11.63 GiB free (impl-fa2out's review, 2026-11-08: a 240-frame shot, 36 blocks
      swapped), and since 2026-11-08 SDPA is the one kernel. Run so on 2026-11-11 on a 16 GB
      card emulated beside a desktop's still 0.54 GiB (impl-box-2): windows of 6 latents, 35
      blocks swapped, tiles of 1024 and 768 px, every step under its plan, 9.5 min; 12 GB is
      refused, 10.27 GiB free against 11.64, naming `--resolution 1984`. The CLI's README
      and MANUAL give these figures since 2026-11-15 (docs-5).
    - A shot's length no longer bounds the DiT's phase (2026-10-16): with the noise drawn in
      system memory, that card plans a 4K shot of any length (2,661 latents and 10,000 tested),
      and no refusal names a cut. A long shot is bounded by the host's memory alone, its refusal
      naming the shot (see Host RAM, above).
    - The VAE has a floor too: its decode in 512-px tiles, with its room. At 1080p that is
      8.27 GiB of free VRAM (8.52 with the room of 1.5): an 8 GB card stays out, offered
      `--resolution 288`. Since the lean attention, the reserve by the step and the floor's
      last rungs (2026-11-06), a 1080p job's smallest plan takes 6.58 GiB free (a peak of
      4.73 GiB, the VAE's room of 1.25 and the margin; impl-box-2, 2026-11-11): an 8 GB
      card runs it headless, 6.82 GiB free (impl-box-1). Beside a desktop's 0.54 GiB it was
      refused unheld (impl-box-2) and runs held, the hold built on 2026-11-12, its VAE's
      room at 0.5 GiB, the floor's last rung (impl-box-4, 2026-11-13).
- **Pins.** `--window N`, `--swap-blocks N`, `--encode-tile PX` and `--decode-tile PX` (0 for
  untiled) each fix one choice, and the planner makes the others around it. A pin is taken
  exactly or refused, never adjusted: the refusal names what fits, the longest window, the
  fewest blocks or the largest tile. `--window N` pins the cap, 5 at least: no window longer
  than N latents, a shorter shot still one window of its own length. Two runs pinned alike
  match bit for bit, while no VAE pass is short of room (see the budget, above). The tile
  pins are settings, which a resume must repeat; `--swap-blocks`
  isn't, shaping no bit, and `--swap-blocks 1` or `2` is taken with a warning that it frees
  nothing, the two slots holding as much. Of two pins that don't fit together, `--window` is
  the one refused while some cap fits the pinned blocks, `--swap-blocks` when none does. A
  tile pin above 2048 px is taken by the larger of its fit and of the squares' line, with a
  warning: no peak is measured there. Under a `--swap-blocks` pin, a resume that no longer
  fits says the pin's part of what it is short of.
- **Time estimates** (for `--until`, `--plan` and progress) are measured, never constants.
  - One model per kind of unit, each a constant plus a rate: a shot's encode and a segment's
    decode by the frame, a window by the token. A window or a decode that opens a change of
    phase also pays it, a term measured too (entering the DiT's phase took 0.42 s on an RTX
    5090, the decode's 0.30); an encode, which always follows one, holds it in its constant;
    and a run's first window pays the run's noise draw, by the token (decided on 2026-10-21:
    without them a shot's first window ran 1.5 to 2 s over its estimate, the windows' median
    miss 10.1% where a unit varies 0.6% from run to run; built on 2026-10-23). A change is
    timed once the device has finished the copies it starts: the same 1080p job took 1,462 to
    1,470 s so and 1,484 to 1,555 s without, its encodes missing by 3.8–4.6% against
    8.1–15.6%. The DiT's time per
    token is flat within ±5% across window lengths and resolutions, but anywhere from 0.23 to
    0.45 ms on this one GPU, with its clock.
  - One calibration sets them once the models are loaded, at the job's size and tiles,
    through the job's own passes (the reader and its index checks, the input copy, the
    correction, the writer, the tiles), its files beside the job's directory and removed: a
    warm-up first, at the job's largest shapes, the process's first encode costing 3.4 s more
    and its first window 1.5 s more on an RTX 5090; then each kind at two lengths, since one
    length can't give both the constant and the rate: encodes of 5 frames and a second length
    (below), windows of 2 latents and a longer length, decodes of 5 and 13 frames; the
    noise's draw timed alone; each term the median of the changes the steps make (built on
    2026-10-23). It counts as a first ratio of 1 among the last 5, and a resumed run's first
    seek isn't counted. Every run runs it, `--plan` included, its cost said in its line
    (decided on 2026-10-21: a run without it could say no time left before its first
    segment's decode, and a job of one segment never).
    - It took 47–56 s at 1080p and 43–49 s at 720p on an RTX 5090 on 2026-10-23 (63–68 s
      at 1080p on 2026-10-29; since, 65.7 s with windows of 21 latents, the card 28.4 GiB
      free, and 57.3–60.0 s with windows of 19, 26.7 GiB free; below): a short job pays a
      large share (a 2-minute 720p job 49 s more). Its cost follows the job's longest
      window, not the size: 138 s on that card at 4K then (144 to 160 s since), its windows
      of 5 latents, but 826 s on the 96 GB card at 1080p, a long shot's windows of 91
      latents, its clock capped. Shortened where a unit is long (decided on 2026-10-23,
      built on 2026-10-30):
      - a window's longer length by time, about 3 s, as an encode's second length is, but
        never under the job's longest or 30 latents, whichever is less: the DiT's attention
        window grows up to 30 latents, so a shorter sample misses a long window's rate, and
        on the RTX 5090 a 5-latent one put the encodes 10% high, an encode's sample
        following it;
      - the warm-up counted as the longer sample where its first call's cost is under 5% of
        it, the encode's less that cost; a window's only where no block is swapped (decided
        on 2026-12-01). Taken so, a window's warm-up put the rate at 0.97 to 0.99 times the
        run's on the 96 GB card with no block swapped (14 jobs) and 1.03 to 1.08 with some
        (9), but 1.29 to 1.64 on the RTX 5090 with 27 to 36 swapped (4 jobs), its first call
        9 to 15 s over the run's rate against the 1.5 s the rule allows; no warm-up there
        passed 30 s with none swapped, so swapping and the card are not separated (inferred;
        design's reading of the logs: 27 jobs whose warm-up was taken, among 214 with
        windows). The plan of a fast clip at `maximum`, 30 blocks swapped, came out 18% long,
        its windows 904 s against 561 run, its decodes and encodes 8.7 and 7.5% long
        (impl-wsl2-12). With blocks swapped, a warm-up long enough to be the sample is set
        aside and a window of its own length, the job's longest, timed again after it
        (narrowed on 2026-12-02, before it shipped): with a length chosen by time instead,
        as first built, a job whose windows were 167 latents (1080p, 10 swapped, the 96 GB
        card) had 30 timed and its windows planned 17% short (203.6 s by the calibration's
        model against 245.2 run; impl-box-17), the rate a token higher in longer windows:
        0.055 ms from 2 to 30 latents at 1080p, 0.067 at 4K's 21, 0.068 to 0.070 at 1080p's
        167 (why, not isolated). As built
        (impl-box-18, impl-wsl2-13): that job's windows ran in 0.947 of their planned time,
        its calibration 216.2 s against 118.2 with the warm-up taken, and the RTX 5090's fast
        clip, 29 and 30 swapped, its calibration 102.3 s against 83.1 and 73.8, was planned
        within 0.4% with its job on a Windows drive and 6% long on WSL's disk. A warm-up too
        short to be the sample is followed by the rule above, blocks swapped or not;
      - decodes kept at 5 and 13 frames: `split`'s correction needs an encode of the decode's
        length, which would cost more than it saves.
      So the saving is in windows over 30 latents with no block swapped, about half their
      cost (on the 96 GB card's 91, two long calls become one); none on the RTX 5090, at
      1080p (57–66 s, its windows of 19 to 21) nor at 4K (144–160 s, its windows of 5),
      where a minute of video takes over an hour, the calibration about 3% of it.
  - Each kind's two lengths are measured as most of its units come in a run (decided on
    2026-10-22, built on 2026-10-23):
    - A window's and a decode's after a unit of their own kind, the first after a change of
      phase carrying the phase's term. Measured right after a change, each step paid part of
      it, which the fit put in the rate: at 720p on an RTX 5090 the estimate ran 18% over, a
      decode measured at 0.247 s a frame where the run's took 0.205; measured after their own
      kind, 5.9% under.
    - An encode's right after a change, since a run's encodes always follow one, the change
      then counted once, in the encode's constant. Measured after an encode, the constant lost
      the change (0.10 s, where 0.23 and 0.66 s before), and at 1080p each encode's estimate
      missed by a median of 17.6%, against 3.8–4.6% measured after a change. Built so, each
      right after a window: a run makes a segment's encodes and windows, then its decode, so
      a segment's first encode follows a decode and the others a window, 61% of encodes on
      the cut lists of 12 sources (36 to 68% by source). Under a placement plan (blocks
      swapped, the VAE away in the DiT's phase), leaving the DiT's phase costs more than
      leaving the decode's, so the encodes that follow a decode are estimated over by the
      difference: measured on 2026-10-29 on the RTX 5090 (a 1080p job twice, 32 and 35 of the
      DiT's 36 blocks swapped), 1.6–1.9% over in total, 0.8–1.3 s a unit, within a unit's
      scatter (a median of 2.9%) and on `--until`'s safe side. `--quality maximum`'s encodes
      came out 1.6% under, its whole job 2.8%. Neither has a term of its own.
    - An encode's second length takes about 3 s at the first length's rate, on the VAE's grid
      of 4n + 1 frames, never fewer than 13, no longer than the job's longest run nor than the
      source's frames left, within the plan's memory (13 at 1080p in tiles on an RTX 5090, 25
      and 29 at 720p): with 5 and 13 frames, the encodes' estimate at 1080p came out 11.8%
      under and 15.3% over on two identical runs.
    - The result on an RTX 5090 (2026-10-23): each encode's estimate missed by a median of 5.2
      and 2.0% at 1080p (17.6% after the first rule) and 2.3% at 720p (8.2%), windows and
      decodes 1.3 to 2.4%; `--plan`'s whole job −3.6 and −1.3% at 1080p, −2.1% at 720p (+18%
      before both rules), the corrected estimates within 1.4%. A single unit still misses by
      up to 22 to 31%, one in 20 per phase over 1.15 times its estimate at most. On 2026-10-31,
      the same card, plain: `--plan`'s time against the run's own by the wall clock, −2.6% at
      1080p (20 shots, the units' measured seconds 2.5% under the wall's span: what passes
      between units) and +0.1% at 4K (115 frames), each kind within 4.4% of its units.
    - Over long runs beside a desktop (milestone 7, an RTX 5090 under WSL2, 2026-10-24 to
      27), by the wall clock: an anime episode's units, 11 h 33 min at its start, took
      10 h 54 min; a film's first 32 min, 12 h 0 min at its first start, took 14 h 52 min
      over three nights, its two resumes planned with the reserve of 2.5 GiB for want of free
      memory, a slower plan, their decodes calibrated at 0.72 and 0.73 s a frame where the
      first night's had 0.53. Each resume said its own time again; the last ran 10% under it.
      What slowed those calibrations, the plans or the desktop's use of the card then,
      nothing there separates. `--until` stopped each night 19 and 75 s before its hour, the
      night the clocks went back included.
  - **One clock** (decided on 2026-10-28, built on 2026-10-30). The run timed its units by
    its own clock, Python's monotonic one, and said its ends and checked `--until` by the
    wall's.
    Under WSL2 the two parted: the VM's clock ran at 0.90 to 0.91 of the wall clock every
    day but the last (a 5-min sleep took 333 s by the wall, and Windows' file times agree
    with the wall), so every duration printed came out a tenth short, every "ending about"
    early by a tenth of the time left (at 02:02 one said 04:49; the episode ended at 05:05),
    and `--until`'s margin of 1.15 stood at 1.035. The run keeps timing its units by its own
    clock, steady, and says them, its ends and `--until`'s check in the wall clock's time,
    by the ratio of the two it measures as it goes. On 2026-10-29 they parted the other way on
    that machine, the run's own durations 2 to 10% longer than the wall clock's, which stepped
    back now and then (progress bars timed by it read negative times): the ratio is measured
    both ways, and a step of the wall clock is never a unit's time. Built so: the ratio from a
    run's first 2 min; a gap between the two clocks beyond 60 s and 5% is a step, said, the
    ratio held across it. That night the ratio stayed at 0.909 to 0.910 for 112 min (the
    run's clock 1.10 times the wall's), and the wall clock moved by −0.5 to +2.6 s against
    Windows' own between readings a minute apart.
  - Each unit's progress line says the job's time left and the time of day it should end
    ("…; about 27 min 37 s left, the job ending about 19:26"; decided on 2026-10-21, built on
    2026-10-23).
  - After every unit, each model is corrected by the median of the last 5 ratios of measured
    to predicted time, which follows a card whose speed drifts.
  - The RTX 5090's figures come from a healthy card, its owner's overclocking profile maybe
    on (its cores at 2.78 to 2.80 GHz under load on three days alike). Every other time
    figure in this document comes from a 96 GB card: until 2026-10-23 the first, whose faulty
    power reading capped its clock under load (about 580 MHz, where it ran 2.6 GHz free), its
    values holding but a healthy card taking 2 to 3 times less, unmeasured; from 2026-11-10 its
    replacement, a healthy card's clock (about 1.9 to 2.9 GHz under load, impl-box-1 to 3), each
    figure by its date (recorded on 2026-12-24). The user documents tell no card's story: they
    say a 96 GB card, keep the figures a capped clock doesn't move and leave out the times only
    the first card gave (decided with the user on 2026-12-24). Milestone 3's estimates were
    measured on the RTX 5090 (2026-10-21 to 23).
- **A plan shapes the output a little.** Its window lengths set where a long shot's joins
  fall, and its VAE tiles where the picture is cut. A larger card gives fewer joins and larger
  tiles, closer to the one-window, untiled run, but for a frame upscaled on its own, whose
  tiles stop at 1280 and 832 px:
  - Windows change the output about as much as a change of seed: milestone 2's came out
    41.9 dB from the one-window run, and two seeds are 37–44 dB apart
    ([models.md](research/docs/models.md)).
  - Tiles drift in colour, uniformly across each tile, more as they get smaller: 1024-pixel
    decode tiles came out 37.9–43.6 dB from the untiled decode on two clips, 512-pixel encode
    tiles 33.4 ([vram.md](research/docs/vram.md#tiling)). Colour correction removes most of
    it: tiled and untiled, both through `lab`, came out 48.9 dB apart
    ([quality.md](research/docs/quality.md#vae-tiling-on-flat-areas)), and `split` leaves
    about half of what `lab` leaves
    ([colour.md](research/docs/colour.md#vae-tiles-at-1080p)).
  - A frame upscaled on its own moves further with its encode's tiles, most likely because the DiT
    redraws it from its latent (inferred): at `deghost` about 40 to 45 dB of PSNR-Y from the
    reference run (untiled where the card allowed), its decode's tiles alone 51 to 55, where another
    seed moves it 36 to 38, and a slice's encode tiles alone 44.6 to 50.3 at `standard` (a distance
    from a reference job, not a quality: [frame-tiles.md](research/docs/frame-tiles.md),
    2026-12-03/04).
  - So the plan is part of the job, and the manifest records it in two parts:
    - What shapes the output: the window cap, the tiles and their overlap, and the two compile
      flags. A resume compares them as it does the layout, and takes them as recorded.
    - What doesn't: the swapped blocks, what stays on the GPU in each phase, the free memory,
      the budget and its reserve, the predicted peaks and the timings, recorded for information.
      Free memory
      varies from one start to the next, so a resume plans these again around the recorded
      shape, from the memory free that day.
    - A resume whose recorded shape no longer fits stops, naming the phase and the shortfall.
      A plan recorded with no unit made yet is made again whole.
      - Met on 2026-10-27, milestone 7's third night on an RTX 5090 beside its desktop: a
        1080p job planned with its encode untiled, resumed a second time, was refused 2.84
        GiB short (the encode taking 22.03 GiB, 19.19 counted free), the desktop's share of
        the card grown from 3.2–4.8 GiB to 9.0, programs closed to the tray keeping theirs.
        With them quit, 4.0 GiB, it finished. 3 min 45 s had passed first: the remux
        rehearsed (66 s), the model files hashed (2 min), then the source (36 s).
      - Decided on 2026-10-28, built on 2026-10-29: the refusal says first that the job is kept
        and the same command resumes it; then the phase and what it lacks, in GiB; then how to
        free it: quit the programs using the GPU, those closed to the tray too, the manual's
        "GPU memory" saying how to see them on each system; then `--accept-env-change`, the
        third way out. Where quitting programs can't free enough, it says the job needs a
        card with more memory free. NVML's and the driver's readings and both reserves are
        said under `--verbose`.
      - And as soon as the record is read, before the rehearsal and the hashes, the room is
        read through NVML: where the recorded shape doesn't fit, a warning says so at once,
        with what to free while the files are checked, and for about how long. The check
        that refuses stays where it is, the memory moving meanwhile, so that no memory
        refusal hides the others (another job, a model file, the source). Built on
        2026-10-29, by NVML and the driver's API, no CUDA context made, before torch is
        imported; the warning says it is an early reading, and how long the checks ahead take
        (since 2026-10-30 from the source's size, at one night's rates of a disk, and, where
        quitting programs can't free enough, saying so as the refusal does). It counts
        seedvr2x's own context as 0.83 GiB (since 2026-11-12; 0.75 from 2026-10-30 and 1.23
        before, the rise once measured through a first pass): the RTX 5090 measured 0.67 on a
        resume under WSL2 (the bare context 0.49, the probe and warm-up 0.18 more), the same
        to 0.01 GiB three times, and the 96 GB card 0.83 on Linux's driver (impl-box-2,
        2026-11-11: three resumes at 96 GB and three at 24, equal to the MiB), where 0.75 left
        a shortfall under 0.08 GiB to the check alone. Decided that day, the larger: an early
        warning a little early under WSL2 rather than one missed on Linux. On Windows itself
        NVML counts what a process has made resident, not what it allocated, so the early
        reading is optimistic there: the CLI's, shipped provisional with v0.1.0 (Goal,
        2026-11-17), still to measure.
      - With `--accept-env-change`, a recorded shape that no longer fits is planned again for
        what is left, from the memory free then, as a new GPU is taken (decided on
        2026-10-28, the user's go; built on 2026-10-29). What still fits of it is kept, and
        what is
        made: a shot whose windows were begun under a cap that no longer fits makes them again
        from its first. The manifest's `environment_changes` says when, the shape before and
        after, and what was made. From there the output isn't the uninterrupted run's bit for
        bit where a run's bits move: a packed run's by the plan's own tiles and its window
        cap, a frame alone's by the frames' tiles alone, every run of the job counted, made or
        not. The warning says so and why, each reason once: smaller tiles drift slightly in
        colour, which `split` corrects for the most part (a window cap alone moves the joins,
        which no reason claims to correct); a frame encoded in other tiles is drawn a little
        differently, and one decoded in other tiles differs slightly, each said where its tile
        changes and both where both do (above, A plan shapes the output a little; decided on
        2026-12-09: the encode's words alone were said where both changed, and on the RTX 5090 such
        a job's first shot, its encode made in the old tiles, had drifted by its decode tiles
        alone). Where no run's bits move, as at `deghost` where the frames keep their tiles, it says
        nothing of a drift (decided on 2026-12-04, design's review of impl-fix-7: the sentence came
        wherever a tile changed, the frames' kept included, and gave a frame alone's other draw a
        packed run's colour words). Without the flag the refusal names it, a third way out. The new
        shape is written with the next unit made, as a new environment is, both then: a run stopped
        before one leaves the manifest as it was, nothing discarded, and the next start plans from
        the memory free then, the recorded shape kept where it fits again. `--plan` with the flag
        says the shape it would take and the windows it would make again, and writes nothing
        of the job, its cut list aside (2026-10-28). As built: the planner pins the recorded
        window cap and tiles, then releases the part of the refusing phase, up to three times
        (where the host refuses: the decode's tiles, then the encode's, then the window); a
        shot whose windows are all done keeps their layout, recorded as its own cap where it
        differs (`window_cap`, the manifest still at version 3); a shot with none done is laid
        out anew. Run on 2026-10-29 on the RTX 5090 beside a program holding 12 GiB of it: a
        job of 16 segments, stopped by `--until` after 8, refused three times without the
        flag, its early warning each time 0.1 s in; with it, planned again (windows of 12
        latents to 7, the encode untiled to tiles of 832 px, the decode's tiles of 1152 px to
        640), its 8 segments, 8 encoded shots and 8 windows kept, finished and verified.
    - This rests on swapping changing no bit of the output, milestone 3's first gate (see
      [BlockSwap, rewritten](#blockswap-rewritten)). Run on 2026-10-11: a job stopped on a
      card emulated at 16 GB was refused on 10 GB, its manifest untouched, and finished on 24
      GB with the same shape and 16 blocks swapped where it had 35, its frames those of the
      uninterrupted run.
- `--plan FILE` prints the plan and the time estimate without running the job, after the first
  pass (the shots are the plan's input), and writes the detected cut list to FILE for editing
  (see [Shot detection](#shot-detection)), a plan refused included: the cuts are the first
  pass's, kept with it, the refusal saying where (built on 2026-10-22). It fetches and checks
  the model
  files as a run does, and loads them, for the calibration. It prints:
  - the card, its free memory and the budget
  - the padded size and the tokens per latent
  - the shots and the longest one; the window cap, the shots that run in one window, the joins
  - the swapped blocks and the pinned host memory, with the longest shot's part of the
    system memory and the moment it is held
  - the tiles and their grid, and the scratch of the longest tiled shot
  - the disk the job takes beside its output: its masters, about 100–135 GiB an hour of
    1080p in `yuv420p10le` (98.8 on milestone 7's anime; see [Output](#output)), twice that
    while a file is assembled, against what its disk has free; a run says it too, warning
    where they won't fit, since
    the disk may be cleared as the job runs (decided on 2026-10-28, built on 2026-10-30: a
    whole film's `--plan` said only its assembly's time, where its disk had 85 GiB free for
    about 200 GiB of masters; now "plan: disk: the masters at most 186 GiB, twice that, 372
    GiB, while the file is assembled, and the source's other streams; 85 GiB free on its
    disk, 287 GiB short")
  - each phase's predicted peak, and which one bounds the plan
  - the calibration's cost, the time per phase, the total, the longest unit, which is how early
    `--until` may stop, and each `--quality` level's time on a job not yet run, with the job's
    own as its cut list marks it where it marks any. The plan is the job's own; another level's
    shots are priced on it each in one window, by its cap where it split a shot (decided by
    design on 2026-12-24: on a list marking several levels `--plan` failed pricing them)
  - what was pinned
- **Every choice of the plan is said, at every run, in plain words** (the user, 2026-10-20:
  most users learn seedvr2x by watching its runs and logs, not by reading the manual; built on
  2026-10-21). A run, `--plan` and a resume print the same block before the first unit, one line
  per choice, each saying:
  - the value, its unit in words (windows of 13 latents, 49 frames; tiles of 1024 px, a grid
    of 2 × 2);
  - why it was taken: the rule and its figure (the longest window that fits the budget; the
    fewest blocks that hold it; untiled, the pass fitting);
  - what it gives or costs, in a few words (fewer joins; slower, not worse; a slight colour
    drift that `split` corrects);
  - the option that changes it (`--window N`, `--decode-tile PX`, `--quality`).

  Every value the planner sets is in it, those said today only under `--verbose` too: the
  tiles' overlap, the reserve and the margin by their names and figures. So are the quality
  level and the time (built on 2026-10-23). A value a resume takes from the job's record says
  so, and why: kept, so that the output stays bit for bit. The lines stay short, one terminal
  line where they can, two at most, in the manual's words (see [Terms](#terms)). Each line
  names its
  choice, in this order: the card, the budget (on a run held to the card), the frames, the
  attention, the shots, the windows, the quality, the blocks swapped, the VAE, the DiT in the
  VAE's passes, the system memory, the encode, the decode, the VAE's room, the scratch (where a
  pass is tiled), the predicted peaks, the time, and what was pinned. On the 96 GB card at
  1080p: "windows: 12 latents at most (45 frames), the longest shot whole, which the budget
  holds: 3 of 3 shots in one window, 0 joins; --window N caps them"; on an RTX 5090: "decode:
  tiles of 1088 px overlapping by 64, 2 across, 2 down, the whole frame not fitting the
  budget, the largest that do, up to 2048 px: a slight colour drift, which split corrects;
  --decode-tile PX".
- Validated before release with `vram_cap.py` emulation, from the smallest card the 7B fp16
  reaches up to 48 GB, and on a real consumer card for what emulation doesn't show: pinned
  host memory, the transfers, a desktop's share of the card, and the times.

### BlockSwap, rewritten
numz swaps its first N blocks: each goes to the GPU for its forward pass and back to pageable
memory after it, synchronously, about 25 ms up and 95 ms back per block
([measured](research/docs/vram.md#blockswap)). Weights never change, so:
- one **pinned** host copy per block that leaves the GPU, host→device only (57 GB/s pinned vs
  4 GB/s back to pageable memory): nothing is ever copied back. Each copy takes its bytes and
  no more: seedvr2x maps and registers the memory itself, torch's pinned allocator rounding
  every allocation up to a power of two (0.5 GiB for a block's 0.42)
- the **last** S blocks are the swapped ones, so the first upload hides behind the resident
  blocks' compute
- they stream through **two slots** on the GPU, allocated once and written in place: the
  DiT's peak falls by each swapped block's 0.42 GiB, but for those two
- only parameters move: the blocks' rotary caches and buffers stay on the GPU
- **prefetch**: the next block is copied on a side stream while the current one computes. A
  copy waits for its slot's last reader and a block for its copy, by the GPU's own events,
  the host never waiting. The synchronous version is built first: it is the reference the
  prefetch is checked against, and already rid of numz's way back.
- **Per phase.** The plan says what stays on the GPU in each phase; the rest waits in its
  pinned copy. Below 48 GB at 1080p the DiT leaves for the VAE's encode and decode: an untiled
  decode takes about 35 GiB with the VAE alone (34.9–35.7 measured on numz, which has the DiT
  off the GPU in those phases), and the DiT's 15.35 GiB beside it would pass that card's
  budget. It comes back in 0.30 s (measured on a desktop card, 15.35 GiB). The VAE's 0.47 GiB
  leave for the DiT's phase the same way, when the window wants them. Once a model has left,
  the GPU holds what the other alone would, and the 0.06 GiB that never moves (the blocks'
  rotary caches and buffers, the text embeddings, cuBLAS's workspace: `peaks.DIT_BUFFERS`).
  What leaves is handed back to the driver at once, 0.3 s at most: torch's
  allocator would keep it (5.5 GiB free of a 32 GB card after the DiT had left, 29.3 once
  handed back).
- **The loader** never puts a swapped DiT whole on the GPU, which a 16 GB card couldn't hold:
  its swapped blocks are read from the file straight into their pinned copies (0.026 GiB on the
  GPU at such a load's peak). Every other tensor is read from the file at its own offsets too,
  through one buffer of the largest tensor that passes through it (108 MiB for the 7B loaded
  whole) on its way to the GPU: nothing of the file is mapped (built on 2026-10-16), and a load
  with the 36 blocks swapped peaks at 16.3 GiB in the process, the copies' 15.19 and its own.
- **Pinned memory refused, or too little host RAM:** the job is refused before the run, naming
  the RAM it needs. A pageable copy (18–25 GB/s to the GPU, measured) is a later fallback,
  logged.
- **The gate: swapping changes no bit** of the output, for any number of swapped blocks, with
  and without the prefetch. numz's own swap changed none
  ([models.md](research/docs/models.md#blockswaps-free-q4_k_m-swap-the-power-cap-test)).
  The resume rule rests on it (see [Memory planner](#memory-planner)). Passed on 2026-10-11,
  on the 96 GB card and on a 32 GB desktop card: 0, 3, 12 and 36 blocks swapped, with the
  prefetch and without, at 1, 6 and 12 latents at 1080p and at 4K; a plan that keeps the two
  models apart, as a 16 GB card too; and through the command line, the same frames with 0, 12
  and 36 blocks swapped.

Its cost, measured on a healthy desktop card: without the prefetch, 8.2 ms a swapped block and
forward, about 30% on a window of one latent with all 36 swapped and 6% at 6 latents; with
it, 2 to 10% at one latent and nothing measurable at 6.

### Allocator
Torch's own allocator with expandable segments is the allocator where the driver gives memory
the card doesn't have, on a card another program uses (below) and, since 2026-11-13, where
the driver refuses a full card too: `cudaMallocAsync`, there before (it trims its pool;
`native` fragments and fails), could not give a long window's pieces of 20 to 32 GiB at any
room the 96 GB card left it, where the segments gave them, the same bits and as fast or
faster (below, a driver that refuses). On Windows itself, whose torch has no expandable
segments, the allocator stays `cudaMallocAsync`, its pool counted beside each step (Windows
itself, below). Set by seedvr2x
before torch is imported, documented, overridable: a user's `PYTORCH_CUDA_ALLOC_CONF` or
`PYTORCH_ALLOC_CONF` stands, an empty one being no setting. The GPU's memory refused stops a
run in one line, before the models load as after.
- During a window the GPU holds more than torch's peak, the pool's slack: 2.7 to 3.7 GiB at 6
  latents of 1080p, 3.4 on the 96 GB card at 12. Where the driver refuses a full card, the
  pool gives it back, and the planner's margin was measured that way.
- **A driver that gives memory it doesn't have** never makes it give it back. Seen on
  2026-10-11 under WSL2, with a Windows driver whose fallback to system memory the user had
  turned off in its panel, which doesn't reach WSL2: a request for more than was free was
  granted, where a Linux driver refuses it in 0.2 s; a window over the card ran 2 to 3 times
  slower, then CUDA failed with an error that no Python code can catch and the process
  aborted; in one run, two forwards gave other bits before it, not seen again and not
  explained.
- **seedvr2x holds itself to the card there** (built on 2026-10-11 and 12; its figures
  provisional, measured on one card, an RTX 5090 under WSL2):
  - Found at every start, once the model files are checked and before torch is imported, and
    only behind WSL2's GPU device. The whole card's free memory is read through NVML: such
    a driver reports the process's own while the card has room (30.20 GiB free where the
    card, its desktop holding 2.73, had 28.22; the same beside a program holding 8 GiB). A
    driver that reports more free than the card has, by more than 0.25 GiB, is taken for one
    that gives, unasked: asking it for that much pushed another program's memory off the
    card. Otherwise it is asked, by one request of the free memory and 0.25 GiB, freed at
    once (1 to 2 s): refused, nothing changes; given, or no answer, the run is held. It
    says so, and the plan's first line and its refusals name each figure for what it is.
    On Windows itself the driver is taken for one that lends, unasked (Windows itself,
    below).
  - Held by torch's own allocator under torch's limit: the smaller of the driver's figure and of
    the card's, less what is left to the rest of the card, 0.5 GiB (3 GiB where NVML doesn't
    answer, said in a warning). At 0.2, as first built, the checks ran with 0.16 to 0.20 GiB to
    spare, 0.10 once, and a desktop that wakes at night mustn't stop a job nobody will start
    again before morning. The limit is set a first time before the first pass, and again once
    the plan is made. A window past the limit is refused in 0.2 to 0.7 s, an error the run
    catches, where `cudaMallocAsync` went 2.06 GiB past its limit.
  - The plan counts on 4.5 GiB less again, what it leaves torch's allocator beyond a step's
    allocated peak. The planner's 0.6 GiB margin is counted in it, the two measuring the same
    need: on such a driver the budget is what the plan counts on, and the plan's first line says
    the two figures apart. That need follows nothing a plan knows (measured on 2026-10-13, one
    process a configuration): no function of the tokens (98,640 need 2.6 GiB at 4K, 99,360 need
    1.2 at 1080p), no threshold (4K's window of 3 latents is refused 2.5 GiB over its peak and
    runs with 2.4 down to 1.6), and it moves with what else is on the card (an encode in tiles
    of 1856 px: 3.4 GiB, 5.2 with the DiT off the GPU). So one figure stays, and no room by the
    kind of step: a bound over everything measured gives a 1080p plan 0.1 GiB back. The largest
    need measured, 5.9 GiB for a 4K decode in tiles of 1088 px, is 0.1 under what a VAE pass is
    left, the 4.5 and its room.
  - Checked before every unit, on the card's own figure: when the card has less left than the
    run may still take, another program having taken it, the run stops in one line, its units
    kept, and the same command resumes. On the smaller of the two figures the check stopped six
    runs of six for nothing. Within a unit nothing protects. NVML failing at a check, once it
    has answered in the run, is asked again, then that check alone is skipped with a warning,
    never judged on the driver's figure. Built on 2026-10-16: the plan, the limit and the checks
    stand on one footing, the plan's. NVML failing at any reading is asked again. Where the plan
    had the card's figure, a limit whose reading NVML fails twice is set from the card's figure
    the plan was made in, and a check it fails twice at is skipped with a warning. Where NVML
    failed the plan's reading twice, the plan counts on the driver's figure less 3 and 4.5 GiB,
    torch is held 3 GiB under that figure and every unit is checked on it, NVML asked no more,
    as the plan's warning says. The first limit, before the first pass, goes by its own reading.
  - The driver's figure is no figure to plan in. While the card has more than 5 to 7 GiB free it
    is a fixed budget less the process's own use, whatever else is on the card; near a full card
    it stood 1.2 to 2.9 GiB over the card's own beside a desktop holding 3.7 to 5.8 GiB, and 0.3
    to 0.8 under beside one holding 1.0.
  - Run so on that card (2026-10-11 to 13): a 1080p job alone, beside a program holding 8 GiB
    (planned in what was left, 25 blocks swapped where 5, the same frames), stopped then
    resumed, and with NVML silent; a program arriving mid-run stops the job at its next unit,
    and the same command finishes with the same frames. Beside a desktop holding 4.6 to 5.8 GiB
    of the card, the plan counted on 20.0 to 21.2 GiB of the 25.0 to 26.2 the card had free
    (30.03 reported), and the reference job gave the frames of the days before, its checks with
    0.47 to 0.50 GiB to spare. 4K's smallest window is refused beside such a desktop, 1.72 GiB
    short under SDPA: it bears one of 2.9 GiB, 4.0 with FlashAttention 2, whose wheel built for
    the 96 GB card loads on this one.
  - Expandable segments (built on 2026-10-16). With torch's `expandable_segments`, a step short
    of room slows down and runs, where the plain allocator refuses it: every window measured ran
    down to 0.1 GiB over its peak with the reference's bits, 1.8 to 4.4 times slower there, and
    the card is no longer filled. A held run takes torch's own allocator with them by default
    (`backend:native,expandable_segments:True`). The user's own setting stands, read once as
    torch reads it as it is loaded (blanks dropped, the first backend, the last
    `expandable_segments`), and torch's own allocator set without the segments is said in the
    start-up's warning. Run on that card under them and under the plain allocator, three runs of
    each of three jobs, most of them on the patch's earlier cut: the same frames wherever the
    plan was the same; in the two best-controlled pairs 1.2% and 5.3% slower under them; the
    card never under 2.1 GiB free under them, down to 0.36 under the plain allocator. A VAE pass
    under them keeps its frames down to 0.40 GiB over its peak and loses them at 0.35 (decodes
    alone in 832- and 1024-px tiles, the room set by torch's limit over the pass's peak,
    2026-10-17), by the same engine change as under `cudaMallocAsync`, whole runs as the pass
    alone; on the 96 GB card under them, three decodes kept their frames with 0.46 to 0.54 GiB
    left, 0.30 to 0.51 less than under `cudaMallocAsync` there. Torch's count of refused
    allocations across a pass (`num_ooms`) is 0 on every kept pass and 19 to 38 on every lost
    one, cuDNN's refused workspaces. Built on 2026-10-22, as decided on 2026-10-18: a held run
    under torch's own allocator warns after a shot's encode or decode where that count grew
    during it, its frames maybe not those of a run with more room. On the RTX 5090, a decode in
    832-px tiles squeezed to about 0.3 GiB over its peak (the reserve and the VAE's room lowered
    by a test's driver, which no user's run reaches): the warning, 19 to 59 requests refused,
    and 40 of 45 frames other than the same job's with room, which warned nothing.
  - A desktop in use stopped 3 runs of 6 under them and none of 4 under the plain allocator, the
    memory outside torch grown 0.50 to 0.59 GiB past its level at the plan, most of it before
    the first unit: the segments leave room on the card, and the desktop took it. Built on
    2026-10-16, as decided that day: under the segments, as seedvr2x reads the allocator's
    setting, and on the card's figure, a check that finds the card short holds torch again to
    what it holds and the card's free memory less 0.5 GiB, said in a warning, and the run goes
    on, as long as what the limit has lost since the plan's limit stays within the reserve the
    plan took (4.5 GiB, or 2.5 where it took the smaller one: decided on 2026-10-21), the losses
    adding up over the run: a step is left that much less beyond its peak, and the VAE's room,
    inside the budget, is never touched. A check never raises the limit again. Past that
    reserve, under torch's allocator without the segments, or on the driver's figure, the run
    stops as before. Every stop and every re-hold says how much the memory outside torch's
    allocator grew since its limit was set, counted from the card's figure and what torch held
    then, against the 0.5 GiB left to it. Run on that card, a program taking memory once the
    plan's limit was set: 1.0 and 2.0 GiB held again, the same frames; 5.0 stopped, and the same
    command, the program gone, gave them; 0.6 stopped under the plain allocator, and under the
    segments needed nothing, the desktop having given 0.14 back. Torch is held again only where
    the card has the 0.5 GiB free, the new limit then at or above what torch holds; with less
    the run stops, saying so: a re-hold under what torch held left every later check passing,
    the bound gone (a review's find). Built on 2026-10-22, as decided on 2026-10-18: such a
    check gives torch's cache back first and judges the card again (NVML failing at that second
    reading: judged on the first and what was given back), so that a growth larger than torch's
    room within the plan's reserve is held again, not stopped; the stop and the re-hold say what
    the cache gave back. On that card a program taking 3.5 GiB mid-run: 19.67 GiB given back,
    held again 4.18 GiB under the plan's limit, the run on, 1.49 times as long, the same
    frames. On that job torch's room at a check stayed above the reserve, so the case only this
    rule saves didn't arise; the CPU tests hold it.
  - With a reserve of 2.5 GiB under those segments, 4K's smallest window planned and ran on that
    card beside a desktop holding 3.2 GiB, four times, with the frames of a run that had room to
    spare, in 134 to 139 s for 65.6; but every other plan packed tighter, and a job that fitted
    ran 1.4 to 1.5 times as long. Decided on 2026-10-13 (the user's go), built on 2026-10-22:
    the plan is made with 4.5, and a reserve of 2.5 GiB is taken only where the job would be
    refused otherwise, said slow in the
    plan's lines, the VAE's room untouched. A resume's plan too (decided on 2026-10-21): a
    recorded shape that no longer fits with 4.5 takes 2.5 before the resume stops. On that card
    two resumes of a 1080p job, planned 0.29 GiB under its budget, were refused 0.11 and 0.20
    GiB short within the hour, the desktop's share grown 0.4 to 0.5 GiB: `--until`'s own use,
    night after night. Only under the segments, where the 2.5 was measured (2026-10-21): under a
    user's own setting without them, or under `cudaMallocAsync`, the job is refused with 4.5 as
    before, the refusal saying that torch's default would run it, slower. Pins included: a
    pinned shape refused with 4.5 runs with 2.5, its budget line saying so and naming the pin
    that would run with 4.5, where one does, checked by planning with it. A job refused for the
    system memory alone is planned with 2.5 too: a larger budget on the card swaps fewer blocks,
    and pins less memory. Refused with both, a job is refused by the 2.5 plan's figures. On the
    RTX 5090, a 1080p job pinned to its plan's shape beside a program holding 1.3 GiB: new,
    refused with 4.5 and run with 2.5 in 403 s against 372 with room, the same frames (its 2.5
    plan had the budget of the roomy one); stopped, then resumed beside it, its recorded shape
    refused with 4.5 and taken with 2.5, the same frames. So the plan's line says up to 1.5
    times as long, not 1.4 to 1.5: by how tightly the plan packs (decided on 2026-10-22, built
    on 2026-10-23). The calibration, run under the job's plan and reserve, measures the job's
    own decode: on that card a pinned 1080p job's decode estimate missed by 1.8% with 2.5 and
    by 0.4% with 4.5. Superseded under the segments on 2026-11-06 (Small cards, below): the
    reserve there is measured by the step, and the 2.5 and its line retire.
  - **Small cards** (place-study, 2026-11-05, [small-cards.md](research/docs/small-cards.md):
    the RTX 5090 under WSL2, smaller cards emulated, 4 GiB of the card always left to the
    desktop, its core's clock raised by an undervolted curve throughout and its memory's and
    crossbar's by offsets until 2026-11-07, the bits below; a stock card's times unmeasured),
    decided that day with the user and built on 2026-11-06 by one baton (impl-place), the
    milestone-1 regression bit for bit on its last code, its follow-ups on 2026-11-07
    (impl-place-2):
    - The lean attention, a marked change in the vendored 7B: the projection's q, k and v
      freed once windowed, q and k cast to bfloat16 before the windows' concatenation, the
      norm, RoPE and cast 4,096 tokens at a time, the windows' outputs written into one
      tensor, the MLP's GELU in place. A 4K picture's DiT step from 5.53 to 3.08 GiB, a 1080p
      window of 5 latents from 6.58 to 3.57, the same bits under SDPA and FlashAttention 2 (a
      cast and a copy commute; the rest acts on each token alone), 0.3 to 0.7 s faster. The
      attention kernels stay as they are. The milestone-1 regression proves it whole, int8's
      and the GGUF's windows keep their bits, and the planner's per-token term is measured
      again (about 0.46 of today's), not scaled. Built so: the regression and the windows bit
      for bit, the DiT's working set refitted on 19 windows of the sharp 7B (1 to 19 latents
      at 1080p and 1 to 4 at 4K, 36 blocks swapped or none) at 61.24 KiB a token and 1.0 MiB
      a window over 0.081 GiB, where the plain code's was 127.16 KiB and 2.73 MiB. A job's
      368 windows of 2 to 104 latents at 1080p peaked 0.06 to 0.08 GiB under the fit (the
      96 GB card, 2026-11-12). The two kernels peak alike to the MiB; on the RTX 5090 the lean
      SDPA ran as fast as FlashAttention 2 or faster (a 4K picture's DiT step 2.80 s against
      2.87, a 1080p window of 11 latents 7.37 against 8.16), so neither is said to be the
      faster.
    - The reserve under the segments is measured by the step (decided 2026-11-06, after the
      night below): max(0.6, 0.33 × P) GiB beyond a DiT step's peak P, P its peak over the
      weights it keeps resident, by the lean attention, and max(1.25, 0.2 × P) beyond a VAE
      pass's, over the models resident in its phase. The DiT's is capped at 4.5 GiB, max(0.6,
      min(0.33 × P, 4.5)), reached from P = 13.6 GiB, by impl-place's scan on the evening of
      2026-11-06, the room the lean windows want having grown faster than P at first (0.18,
      0.20, then 0.29 × P): the sharp 7B in int8, every block swapped, its windows of 19, 27
      and 31 latents (P 9.34, 13.21 and 15.14 GiB) kept their speed down to 3.0, 4.0 and 3.25
      GiB beside them (0.32, 0.30 and 0.21 × P), took 1.13 to 1.34 times as long a quarter of
      a GiB under that, and 2.1 to 2.7 times at 1.0 GiB: the want stops growing past 27
      latents. Scanned again by 0.05 GiB on 2026-11-07 (impl-place-2), the windows of 19 and
      27 latents kept their speed down to 2.70 and 3.95 GiB in int8 and 2.80 and 4.05 in fp16
      (0.29 to 0.31 × P), a room 0.05 GiB under that costing 1.1 to 2.1 times their time; the
      same window of 19 had wanted 0.30 GiB more the night before. The share, decided on
      2026-11-07, is the least to two decimals that leaves every want of both sessions 0.04
      GiB more: 0.33 × 9.34 = 3.08 over that night's 3.0, where 0.32 leaves 2.99, and fp16's
      27-latent window, the largest want, has 4.36 for its 4.05; 0.03 × P more costs at most
      a latent of window where the DiT's step binds the plan. Provisional past P = 15 GiB,
      where a window of 35 latents could not reach its want beside the desktop, the 96 GB
      card's to measure. The 4.5 and the 2.5 retire there;
      under torch's own allocator without the segments the 4.5 stays, and under
      `cudaMallocAsync` the reserve is its pool's (below). On a card left exactly its size,
      really full, at night (place-study, 2026-11-05 to 06), twelve whole jobs on emulated 16,
      12 and 8 GB cards, at 4.5, 2.5, the earlier max(0.6, 0.1 × P) and the floor, gave the
      frames of the same plan run on the whole card, 1 to 3% slower for a clip and 6 to 9% for
      a picture, mostly the moves between phases: a picture's passes within 0.2 s, and one
      clip window at 0.1 × P 15% slower, near the lean windows' want (it had about 3.4 GiB
      beyond its measured peak, the scan's 3.0 being its edge): they need more room beside
      them than the plain ones' tenth. Windows of 7, 11 and 19 latents (P 4.56, 6.53 and
      10.40 GiB) ran 2.7 to 3.4 times as long with 0.1 × P, and keep their speed from
      0.18 to 0.29 × P, their bits all the way down. The other bits some steps gave were the
      card's, not the room's (impl-place-2's study, 2026-11-07): the window of 31 latents at
      2.75 GiB in the int8 scan, and in the finer scans int8's window of 27 latents at 6 of
      its 55 rungs, from 5.10 down to 3.70 GiB of room, fp16's at one, none at 19 latents.
      The same window gave them with no limit set (12 calls in 40) and with no block swapped
      (6 in 40); seedvr2x left out, a chain of its kernels in plain torch did (4 passes in
      40), and so did one bf16 cuBLAS product on fixed inputs (5 calls in 18,898, a few values
      in one row or one column of one output tile: one input read wrong). The card's memory
      ran at 14,801 MHz under that load, where its maximum reads 14,001, its memory and
      crossbar clocked over stock by offsets; without them, the same afternoon, none in 36,659
      such products and none in 40 windows. So no bit followed the room, and a card clocked
      past its maker's settings can give a long window other bits now and then, which seedvr2x
      cannot tell from a sound result. Torch's deterministic algorithms, their new tensors
      filled, gave none on that card (none in 60 calls, 1.17 to 1.35 times as long; 2 in 30
      without the fill) and are no option: the clocks were the cause. No GPU test is added for
      a card's clocks; MANUAL says it where two runs of a job differ (the pre-release docs
      pass).
      October's 1.4 to 1.5 times as long did not come back: the same jobs on the full card
      ran 69.4 s at both reserves pinned to one shape, and 121 against 132 s unpinned, all of
      it the decode, in the 2.5 plan's 1280-px tiles where the 4.5 took 1152, which no run
      tells from the smaller room beside them; at equal tiles the reserve slowed nothing, and
      October's remainder is not explained. A desktop that grows past the reserve during a
      run stops it at its next unit, resumable.
    - The floor, last rungs for a clip that fits no other way: the decoder's blocks after its
      last temporal upsampling run a frame at a time, its causal memory carried (20 to 27%
      less at every tile, a decode 3 to 11% longer; the frames the same at 640 px and up,
      other at 512 and 576, the same in every run, recorded in the plan); then the VAE's room
      down to 0.5 GiB, where its frames still hold (its decode about 1.2 times as long).
      Measured again through the shipped code at 1080p, every side from 512 to 1152 px
      (impl-place, 2026-11-06): the tail's decode 1.06 to 1.17 times as long, its frames the
      plain decoder's at 640 to 896, 1024 and 1088 px and other at 512, 576 and 960, the same in
      every run. A frame decoded alone, as at `deghost`, gave the same bits with the tail and
      without where it was measured (one frame on the CPU; 192 frames in 768-px tiles on the RTX
      5090, 2026-12-08), and the plan's line says so of the runs that take each frame alone, no more
      (2026-12-09). Built so: a plan refused for its decode takes the tail, then the tail with
      the room; one refused for its encode takes the room alone, then the tail too if the
      decode refuses next; the room on a held run under the segments alone, where it was
      measured (elsewhere a pass packed that close can give other frames and say nothing, as
      the room's own measures found); no rung under `--compile`, unmeasured there: a compiled
      job only a rung would fit is refused, saying that it runs without `--compile` (decided
      2026-11-06, built 2026-11-07: `CompileRefused`, its facts `tail_frames` and `vae_floor`,
      "The same command without --compile runs, with the decoder's tail (its last blocks a
      frame at a time)" and, where the plan takes it, "and the VAE's least room (the VAE
      passes' reserve floor lowered to 0.50 GiB)"; a job no plain plan fits, rungs or not, is
      refused as before). A refusal after every rung gives the least the plan takes, its rungs
      said; a pin's, the rungs beside its figure, and beside the tile it names only where that
      tile needs them (built on 2026-12-04, impl-fix-7: on the 96 GB card at 4K
      `--decode-tile 0` had named `--decode-tile 2048` "with the decoder's tail a frame at a
      time", where jobs pinned to 2048 px planned at 79.22 GiB and ran without it; on the RTX
      5090 at 4K, 2026-12-05, `--decode-tile 0` named 1216 px with the tail, which it needs
      there, and `--encode-tile 0` 1472 px with none; on the 96 GB card again, the night of
      2026-12-07/08, `--decode-tile 0` named 2048 px with none, the tail said beside the
      untiled decode's 114.23 GiB). With the lean attention and the measured reserve, a 1080p
      clip ran on an emulated 8 GB card in 101 s (93 on 16 GB), and the 4K picture in 11.9 s;
      on the card really full, at night, the clip in 89.5 s and the 4K picture's upscale in
      7.4 s warm, each with the frames of the same plan on the whole card.
    - Under `cudaMallocAsync` on a driver that lends (ComfyUI's default there, or a user's
      setting), torch's limit binds the allocated bytes alone: the pool held 0.14 to 0.30
      × P more of the card, slowing nothing and moving no bit. That pool is the reserve there,
      counted on the card: max(0.85, 0.24 × P) beyond a DiT step, measured again on the lean
      attention (impl-place, 2026-11-06: 1080p windows of 1 to 19 latents and the 4K
      picture's step, the pool 0.35 to 1.70 GiB beyond the allocated peak, every point under
      the rule by 0.039 GiB at least, where the earlier max(0.6, 0.2 × P) fell short by up to
      0.20), and max(1.25, 0.35 × P) beyond a VAE pass, unmeasured under 1.25; under Windows
      itself every step measured kept within the rule (2026-11-08, Windows itself below).
      The check between units on the card's figure is the only bound there, and may lose a
      step's whole reserve before it stops the run (provisional). ComfyUI's environment probe
      is to measure the pool's share where the nodes run (read by the plan, not yet
      measured), and the larger figure counts, under the segments too.
    - The tiles stay the largest that fit, untiled where the frame was measured so (the user:
      a large card runs as close to ByteDance's untiled code as it holds; quality is not
      traded on speed alone), and no rule by speed alone: a frame upscaled on its own takes at
      most 1280 px to encode and 832 to decode, where its larger tiles and the whole frame ran
      slower and its tiles moved its output less than another seed does (decided on
      2026-12-04, [each frame on its own](#each-frame-on-its-own---quality-deghost)). Measured
      against the untiled output (the same night, after `split`), tiles move the picture's
      colour by a fraction of a level but leave its luma 37 to 54 dB of PSNR-Y from the
      untiled output, the differences spread over the whole picture (the overlap bands hold
      about their share of them, twice for the 4K picture's 2048-px tiles), and the encode's
      tiles cost 7 to 9 dB more than the decode's on the 4K picture, 3 to 7 on a clip. So
      where memory is short the plan tiles the decode first and keeps the encode's tiles the
      larger, as built: each pass takes its own largest tile, and where the host binds both
      phases keep the same count of the DiT's blocks, each pass in its largest tile that keeps
      it (one pinned copy serves the two phases, so unequal counts would spare no host
      memory). The 4K picture's untiled passes, measured that night, are the planner's: the
      decode 23.7 GiB over the models in 3.5 s (the plan's ratio said 29.0), the encode 14.7
      in 1.85 s, which a 32 GB card holds whole (built 2026-11-06, predicted at 23.72 and
      14.68 GiB); a 1080p clip's untiled decode, past 27 GiB, is the 96 GB card's to measure.
      A 1080p clip's decode took 34 s at night from 960 to 1152 px, 38.7 at 1280, and 45 to 63
      from 1344 with torch's reserve at its limit, which that scan can't tell from the tile's
      side; a 4K picture's 2.9 to 3.1 s from 640 to 1472 px, 3.5 at 2048. ComfyUI's one-frame
      convolution for a picture (its kernel summed over time, a third of the picture's VAE
      work) gives other bits: after v0.1.0, measured first.
    - Built (impl-place, 2026-11-06), against main's plans in the plan matrix's 4,760 cases a
      DiT file: 218 fp16 cases refused before now planned (256 int8, 254 each GGUF), about
      1,000 fp16 plans a longer window, and two cases planned before now refused, each
      planned with a figure the measure retired: an untiled 1440p decode on 80 GB whose
      0.2 × P passes the 5.75 GiB it had, pinning more of the DiT than a 6 GiB host holds
      (fp16, int8), and a compiled 24 GB job in 1024-px tiles planned only with the 2.5,
      0.08 GiB short of the measured 3.84 (int8, both GGUFs). On the emulated cards, the
      desktop's 4 GiB kept, the shipped code ran the 73-frame 1080p clip in 98.0 and 102.5 s
      on 8 GB (the tail taken), 85.4 and 89.7 on 12 and 74.6 and 82.5 on 16, and the 4K
      picture in 10.6 and 12.1 s on 8, 11.2 and 12.1 on 12 and 13.1 and 14.0 on 16 (larger
      tiles). Every unit's allocated peak was at or under its prediction but two decodes',
      inside their reserve and at speed: the 8 GB picture's in 832-px tiles by 0.17 GiB and
      the 16 GB clip's in 768-px tiles by 1.1 MiB. Both were measured and corrected on
      2026-11-07 (impl-place-2). The 4K picture's one-frame decode at the 25 sides the planner
      takes, 512 to 2048 px: its peak set during the tiles at every side, the copies and the
      colour correction after them, a moment apart as the plan counts them; 832 px the one
      side over, 0.3463 of the slice's figure where the plan took its neighbour 768's 0.33,
      the other sides counted at or over their measure (by 1.31 times at most), so
      `peaks.ONE_FRAME_DECODE_4K` holds each side's ratio and a picture's decode takes the
      larger of it and the rule (832 px alone moves). The clip's 1.1 MiB: the vendored RoPE's
      tables kept into the VAE's phases (below). With both, the emulated 8 GB picture and clip
      and the 16 GB clip ran every unit under its prediction, by 3.2 MiB to 0.40 GiB, and the
      milestone-1 regression bit for bit. Against the plans before (the plan matrix's 4,760
      cases a DiT file): the tables' clearing keeps a block of the DiT more beside a VAE pass,
      or takes a tile larger (fp16 2 cases, int8 14, the GGUFs 23 and 41); the share of 0.33
      swaps more blocks or runs a shorter window in 88 fp16 cases, 93 int8 and 82 each GGUF,
      none longer, and refuses one case planned before (int8 on a 12 GB card, a compiled
      1080p job pinned to `--window 8` with 20 blocks swapped, 0.02 GiB short, the refusal
      naming `--window 7`); the compiled jobs only a rung would fit, 4 to 9 a file, are
      refused as above.
- **Windows itself** (impl-win-1, 2026-11-08: the RTX 5090 under Windows, its desktop on the
  card and a browser drawing ComfyUI's page, the nodes in ComfyUI 0.44.2 on its torch 2.12.1
  and `cudaMallocAsync`, a synthetic clip of 120 frames at the sizes of the user's). The
  nodes' abort the user met, the desktop lagging and then ComfyUI gone with exit code 3, had
  one cause. Windows itself was taken for a driver that refuses, the probe being behind
  WSL2's device alone, so the plan kept no reserve beside each step for the pool. A 1080p
  clip's untiled decode, planned at 28.03 GiB of the 30.05 free, peaked at the 26.88 GiB
  allocated that it was predicted, but the pool held 5.2 to 5.6 GiB more, and ComfyUI's
  process took the card past its 31.82 GiB: Windows paged the desktop's own memory off it
  (its compositor's 1,321 MiB to 1,050, the browser's 232 to 124, a browser frame of
  1,004 ms) and the decode's slices ran 30 times slower. The run then failed one of two
  ways: the allocator's out of memory, clean (8 runs of 9), or, the browser drawing, a
  kernel's asynchronous "CUDA error: out of memory" met at an event's query, which ComfyUI's
  own unloading met again after. Such an error pending when a free comes ends the process:
  under `cudaMallocAsync` a free is a CUDA call, made in torch's deleter, which may not throw
  (shown alone on the card: a pending error, then a tensor freed, gave the user's exit code
  and fatal error; torch's own allocator frees there with no call, the error raised at the
  next synchronisation). With `CUDA_LAUNCH_BLOCKING=1` the same decode passed, the pool
  0.74 GiB over its peak: the 5 GiB grow with the CPU running ahead, and no kernel was at
  fault. Decided for that baton and built that night, by the cause:
  - Windows itself is taken for a driver that lends, unasked. The probe's one request was
    refused there, in a process alone, the driver's fallback to system memory turned off in
    its panel, and yet ComfyUI's process took the card past its size: one request doesn't
    tell what a run meets. A run is held and each step keeps its allocator's reserve.
    Torch's Windows build has no expandable segments ("not supported on this platform"), so
    seedvr2x reads them as off there, and `cudaMallocAsync` is the CLI's and the server's
    default there too.
  - The card is read through NVML's `nvml.dll` and the driver's `nvcuda.dll`. NVML counts
    what a process has made resident there, not what it allocated (24 GiB allocated: NVML
    12.15 GiB free, the driver 4.69), so the smaller figure a held reading takes was the
    driver's at every step measured; Windows' own budget for the process (DXGI's) is
    advisory, the use going past it with no failure.
  - ComfyUI's own reserve for the system is kept (its `extra_reserved_memory()`), taken off
    the card's free memory and said on the card line (the room it makes: Repository and
    apps, the nodes).
  - A CUDA error is said before anything is freed. Any CUDA error but torch's out of memory, a
    kernel's "CUDA error: out of memory" among them (the context is lost: ComfyUI met it
    again), marks its card failed, per card and never cleared; every free on an error's way
    out asks the card first and frees nothing on a failed card, an interrupt during that
    question still freeing (since 2026-11-22 it neither asks nor frees on a card whose wait
    was abandoned, and an interrupt of that question past its bound frees nothing: A stall
    at `deghost`). The nodes keep the error and the models, say that the graphics
    card failed, with CUDA's line and the restart, on the node, at ERROR in ComfyUI's console
    and in its error, and refuse every later run, the Cuts node's too, with nothing read.
    The CLI and the server end their process on it, as before.
  The user's case then ran end to end, the browser drawing the previews, twice with the same
  frames bit for bit: 101.6 s, the decode in 1088-px tiles, over 3 GiB of the card left at
  its fullest, no browser frame over 33 ms and the desktop's memory untouched; a picture to
  4K in 18.2 s. Measured beside it:
  - The pool beyond each step's allocated peak: 1.00 GiB at a DiT window of 17 latents, 3.2
    to 3.7 at an untiled clip encode, 4.66 at a decode in 1088-px tiles, 5.18 to 5.62 (about
    0.21 × P) at an untiled decode, 0.98 and 1.46 at an encode and a decode in 512-px tiles,
    1.61 at a 4K picture's encode: every step within the pool's rule (above).
  - ComfyUI's dynamic VRAM (comfy-aimdo 0.6.0) held 8 to 40 MB, none of seedvr2x's memory;
    with it off, the same figures and the same outcome.
  - The desktop, about 2.4 GiB of the card, lost its memory only where the plan before took
    the card past it. With the changes it kept it in every run, ComfyUI's reserve kept or not
    (without it 1.3 GiB left at the fullest and one frame of 392 ms as a phase began; with
    it 263 ms at most, as a phase began too): the room buys margin, not fluidity, and the
    nodes need no room of their own for the desktop.
  Decided on 2026-11-08, on its questions:
  - A driver that refuses keeps its plan, the pool trimming itself where the card is full
    (the planner's margin and the VAE's room were measured so): each step's reserve by its
    allocator stays a held run's. A desktop on such a card, its share growing mid-run, is the
    96 GB card's to measure (the cards v0.1.0 is tested on). Measured on 2026-11-11
    (impl-box-2, the cards emulated, a desktop played by a program beside the run, its
    0.54 GiB growing toward 1.1 GiB and back): torch's cache filled the card as when
    headless, so the desktop's growth was refused 5 to 18 times in each 1080p run from 12 to
    48 GB, and every 4K job from 16 to 48 GB failed, out of memory in its first window once
    the desktop had grown into the planner's 0.6 GiB margin: the window's next piece, 1.3 to
    4.1 GiB, found 25 to 27 MiB free on the card and no piece that size in the pool. With the
    desktop held still, 4K ran at 16, 24 and 48 GB. Decided on 2026-11-11: a card another
    program uses under Linux's driver, a desktop or any process on it at the start, is held
    as under WSL2 (above): torch's own allocator with expandable segments under torch's
    limit, 0.5 GiB left to the rest of the card, each step's reserve by that allocator, and
    a check before every unit with its re-hold; a card nothing else uses keeps
    `cudaMallocAsync` and its plans. Built on 2026-11-12 (impl-hold-1): at the start, before
    torch, NVML says whether a display is active on the card (none where the card has no
    display engine) and which other processes are listed on it, compute or graphics, its own
    left out (ComfyUI's, for the nodes); NVML unread, the card is taken for shared and held
    0.5 GiB under the driver's figure, the card's own there. The start's line and the
    plan's card line say which and why; a card nothing else uses says so in one line and
    keeps its plans byte for byte. The image server and the nodes take it through the same
    start, the nodes planning held with no limit set. In a container NVML likely lists no
    other container's processes (unmeasured): there a share was seen by its display alone,
    until a display stopped counting (2026-11-12, below).
    The regression's references were made on a card nothing else used, so its cases fail a
    held run: `pytest -m gpu` runs that file in a process of its own on Linux. Then the desktop
    to run again, the emulation's own ballast left out of the share (research's
    `small_card.py`: it holds a CUDA context, which NVML lists).
  - The pool where the driver refuses, on a real job (impl-box-3, 2026-11-11 and 12, the 96 GB
    card headless): the release's defaults on the user's 720p descale of a 24-minute animated
    episode planned its longest shot, 167 latents, as one window with 10 blocks swapped,
    0.07 GiB under the budget, the planner's margin of 0.6 GiB (measured on short windows)
    the room beside it. The window's calibration asked for 31.65 GiB at once, the MLP's
    intermediate for 1.38 M tokens, and `cudaMallocAsync` refused it after trimming its pool
    31 times. Under expandable segments the same plan's calibration ran, torch recovering from
    137 refused 20-MiB mappings, the card down to 21 MB free. The plan's figures were not at
    fault: the job's 368 windows, run at 120 latents at most, peaked 0.06 to 0.08 GiB under
    their predictions. Decided on 2026-11-12, PROVISIONAL: torch's own allocator with
    expandable segments where the driver refuses too, the plans unchanged (no reserve on that
    driver, the margin kept), the hold, its limit and its checks a shared card's alone;
    `cudaMallocAsync` stays Windows itself's. To build, then to measure on the 96 GB card
    before it stands: that window in a run, the cards emulated headless at 1080p and 4K under
    the segments, their speed against the pool's on the same plans (the pool by the user's
    setting), and the room the pool would need at that window. Built on 2026-11-13
    (impl-batch-1: one rule for the default, `cudaMallocAsync` on Windows itself and the
    segments everywhere else, held or not; the plan matrix unmoved) and measured that night on
    the 96 GB card (impl-box-4). The pool refused that window at every pin from 10 to 36 blocks
    swapped, up to 10.57 GiB under the budget, its pieces of 20 to 32 GiB refused once it had
    filled the card, whatever the room; it ran 104 latents with nothing swapped and not 142.
    The segments ran it on the defaults' plan, 0.50 GiB reserved over its allocated peak, and a
    cut of 1,771 frames holding it in a run. The regression's cases passed under the segments
    against references made under the pool, and one plan gave the same frames both ways.
    Headless, the cards emulated from 8 to 48 GB ran every step at or under its plan, their
    plans the pool's but for the card's 0.09 GiB more free (the allocator's own reading), which
    keeps one more DiT block in the encode at 12 and 8 GB and moves the smaller files' line at
    four sizes; the DiT's windows 8.6 to 21% faster where blocks swap, the jobs 1.1 to 4.7%,
    the two even where nothing swaps (the pool 0.3% slower on the whole card at one plan). No
    out of memory under the segments in any of those runs, nor in the 8 held ones beside a
    desktop (To measure, the cards v0.1.0 is tested on), the planner's margin and the VAE's
    room, measured under the pool, holding in every one. Decided on 2026-11-13, no longer
    provisional, the code's marks of it gone the same day (impl-nodes-8). An unheld run there
    recovers from 3 to 930 refused 20-MiB mappings a run, every one, no step past its plan:
    the warning a held run gives for the allocator's retries stays a held run's, its
    docstring saying why.
  - A display active no longer makes a card shared (decided on 2026-11-12): the 96 GB card,
    no program on it and no display server running, reads one through NVML (its text console,
    inferred), with no process listed and 10 MiB used, so that every run there would be held
    and fail the regression. Another program is seen by the processes NVML lists, compute or
    graphics (a desktop's display server holds a graphics context; a real desktop on Linux's
    driver is unmeasured here), or by NVML unread; in a container a share is then seen by
    nothing (unmeasured). Built on 2026-11-13 (impl-batch-1): the display is no longer read.
  - The abort's mechanism is torch's, and ComfyUI's own cleaning after such an error can
    still meet it: the restart the nodes ask for is the way out. A report to PyTorch with the
    minimal reproduction is the user's to send.
  - The CLI on Windows itself is v0.1.0's since 2026-11-17 (Goal; v0.2.0's before), the server
    v0.2.0's: `cudaMallocAsync` their default there, a resume's early reading NVML's alone
    (what is resident: optimistic there, provisional). The CLI's first landing, 2026-11-09
    (impl-win-2): one lock for both platforms (Windows on x86-64 beside Linux, torch's CUDA
    13.0 wheels from the same index, the Linux resolution unchanged), a `.gitattributes`
    keeping every file's bytes in a
    checkout (Git for Windows' default turned 525 of 533 files into CRLF, which the vendored
    code's check and TransNetV2's pin refused), the command starting there (`fcntl` imported
    where a video's lock needs it) and writing a file whole (synced through a descriptor open
    for writing, a directory left to the filesystem: before, a picture's write failed at its
    end), its lending line in the nodes' order; a picture upscaled natively on the RTX 5090,
    untiled and tiled, to PNG and WebP, its plan Linux's. A video there, built the same day
    (impl-win-3): ffmpeg's side channels on named pipes of seedvr2x's own (the first instance
    only, remote clients refused, 1 MiB buffers, the connection waiting on ffmpeg's process
    too), seedvr2x and every child it starts in a Job Object that kills on close (PDEATHSIG's
    twin), the directory's lock a named mutex of the directory's volume and file id (no file
    added to the directory: a lock file would be foreign to the job's own listings; two
    machines writing one directory on a share are not covered, as flock over a network has
    its own limits), a file Windows won't replace or remove refused naming it and Windows'
    reason, never retried, `--segment-cmd` in cmd.exe (/d /v:off) in a Job Object of its own;
    milestone 1's input upscaled natively on the RTX 5090, killed after a window and resumed,
    its frames the uninterrupted run's. Torch loaded before the allocator is chosen (a 16-bit
    PNG's decoder imports it) keeps the allocator it loaded with, said at INFO, rather than a
    still's decode moved after the card is asked. The stop there, built the next night
    (impl-win-4) and measured natively on the card with milestone 1's input: every child in
    a process group of its own, as on Linux (`CREATE_NEW_PROCESS_GROUP`), so that a console's
    Ctrl-C reaches seedvr2x alone, once finishing the unit in progress and twice stopping at
    once (130 both); Ctrl-Break and the console's close are SIGTERM's twins (143, each said
    by name), the close within the 5 s Windows leaves a handler before it ends the process
    (5.00 to 5.01 s, measured); the watcher reads Windows' wakeup on a socket pair, so that a
    main thread held in C is ended as on Linux; a segment command is sent Ctrl-Break, given
    5 s, then its job ended. No stop left an ffmpeg, and each stopped run, resumed, made the
    uninterrupted run's frames. A stop at once ends the process by TerminateProcess on
    itself, POSIX `_exit`'s twin: after a close, with torch loaded, `os._exit(143)` and
    `sys.exit(143)` both ended it with status 0. A segment command blocked reading its pipe
    doesn't see Ctrl-Break (ffmpeg took the whole 5 s), where SIGTERM wakes it on Linux (mended
    the next morning, below); `uv run`'s Ctrl-Break, which ends uv and leaves the run on its
    own, is said in the users' manual. Measured beside it: a scratch file's room reserved
    without writing its zeros (32 GiB in 0.03 s, 34.2 s before), a tiled shot's scratch on its
    file natively, its frames the uninterrupted run's, and the suites of the CLI, the library
    and the nodes natively, each test passing or skipped by a reason Windows has (2,195, 2,286
    and 442 passed; the library's synthetic model files sparse on NTFS too). Decided on
    2026-11-10, on its questions: every stop at once there ends by TerminateProcess
    (ExitProcess would run every library's detach, CUDA's among them), the console's handler
    left registered once a close is handled (its removal waits for it to return); a close
    gives the main thread 2 s to unwind as a stop at once, then the handler's thread ends the
    process, its line and cleanup given 1.5 s, within the 5 s Windows leaves (`stop.CLOSE_WAIT`,
    `CLOSE_FINISH`; the main thread ran the close's SIGBREAK 0.04 s after it, natively on
    2026-11-09; recorded by design on 2026-12-24, as built); a test whose
    subject Windows lacks skips there naming its reason, and a check that can't hold there is
    left out of its test and counted. Built the next morning (impl-win-5, 2026-11-10), each
    measured natively: a segment command's input ended right after its Ctrl-Break, so that one
    blocked reading its pipe ends at once (an abort 5.02 s before, 0.015 s after), the
    Ctrl-Break kept first, as SIGTERM is on Linux, for a command that cleans up; the grid
    join's advised commands said to be a POSIX shell's there, Git for Windows' bash running
    them as printed (every frame and timestamp the master's), cmd having no equivalent (its
    arithmetic integers alone, the durations frames over the rate to the microsecond); a
    directory where a file goes said as one (a replace onto it and its removal WinError 5, its
    opening errno 13); the library's tests' `mappings()`, empty natively before, read there by
    VirtualQuery, the twin of /proc's maps, so that their checks run; and the calibration's
    refusal traced to its cause (To measure, the hold). Left: the logoff's and shutdown's
    events, handled as the close but unmeasured (Windows calls no console handler for them in a
    process that has loaded user32, as torch's has).
  - The detector's close waited on the card outside the poll (`torch.cuda.synchronize`), and
    nothing tested its close on a failed card: mended on 2026-11-08 (impl-nodes-5), its wait
    through the poll, the Cuts node's Cancel its check; a wait an exception ends, or a failed
    card, keeps its model (its weights, about 30 MB) for the process's life, and so, since
    2026-11-22, does an error on a card whose wait was abandoned (A stall at `deghost`).
- **The vendored RoPE's tables** (`vendor/models/dit_7b/rope.py:44`, an `lru_cache` of 128
  keyed by each block's rotary module and the window's shape, float16, 60 values a
  position), live since numz's wrapper went
  ([bug 24](research/bugs/24-rope-wrapper-late-binding.md)), which a film of many shot
  lengths would grow past what the planner counts (impl-nodes, 2026-11-05). Cleared when a
  node's run ends (built that day, `model.forget`), at each shot's start in every app (built
  with the placement on 2026-11-06, `model.forget_rope_tables`, in
  `shot_pass.sample_windows` and `still.sampled`: 80 shots of many lengths held one shot's
  tables at most, the same bits) and where the DiT's work on a shot ends, a raise included
  (decided and built on 2026-11-07, impl-place-2: a 16 GB card's clip decode had found the
  128 beside it, 11.27 MB kept into the VAE's phases, its 1.1 MiB over); a raise on a
  failed card, or on one whose wait was abandoned, keeps them until the process ends or the
  nodes' next run completes its release (A stall at `deghost`, below). A shot's windows
  share their shapes, and a table is made again from the same numbers. No VAE pass holds or
  counts one now: at every VAE phase's entry, after windows of 19 and of 7 latents, the card
  held the VAE's weights and 59,613,696 bytes beside them, under `peaks.DIT_BUFFERS`,
  59,643,736 (the census before the clearing, the larger kept): the blocks' rotary caches
  (24,772,608), the text embeddings and the rotary buffers (1,250,290), and cuBLAS's 32 MiB
  workspace with 66 KB more that no tensor holds (33,620,838). The windows' fit counts a
  window's own tables; a shot's later windows found the earlier ones' beside theirs (4.4 to
  4.5 MB) and peaked 75 MiB under their prediction. cuBLAS's workspace is counted twice in a
  picture's VAE phases, in `DIT_BUFFERS` and in the one-frame figures measured with it (32
  to 64 MiB over, the safe side): left so, to be taken out of one when a picture's VAE
  figures are measured on the 96 GB card.
- **A hang** (place-study, 2026-11-06 02:32, on the card really full at the 4.5 reserve): a
  66-frame job's second run stopped in its second shot's decode and never moved, the card
  4.25 GiB free and 6% busy, the main thread in a timed sleep, CUDA's threads polling, both
  ffmpegs waiting on their pipes; SIGTERM was logged as stopped at once 34 minutes later, and
  the process was still there 20 s after, when it was killed. Its first run, three minutes
  before, took 69.4 s; nothing else hung that night. The cause, most likely (design's
  investigation the same morning, read only): a GPU fault below seedvr2x. Windows' System log
  holds an NVIDIA driver error (nvlddmkm, event 153) 3.5 s into that decode, the only one in
  place-study's 307 runs, on a machine whose stability was in question since 2026-11-04 (its
  card's memory and crossbar clocked over stock by offsets, which on 2026-11-07 were found to
  give wrong reads, Small cards above: the likeliest cause of that fault as well, inferred);
  the
  work it stopped neither completed nor failed, so the decode's wait on the GPU, inferred to
  be `model.synchronize`'s poll (the only sleep on that path, with no bound), waited, while
  seedvr2x's threads and pipes were in their usual state. The stop was handled at once, and
  the process then stayed, most likely in CUDA's teardown waiting on the same work. Decided
  that day, before v0.1.0, by their cause, not by a timeout:
  - A stop ends the process once its own work is done (the writers aborted, the readers
    killed, the scratch gone, the lock released), without Python's and CUDA's teardown, which
    can wait on the GPU, saying so.
  - A wait on the GPU longer than several times its unit's estimate says so once, with NVML's
    reading and the way out (a stop keeps every unit done; the same command resumes), and
    goes on waiting: the run can't tell a GPU its driver stopped without a word from a slow
    one.
  - Every thread's stack on SIGUSR1 (`faulthandler`), in the CLI and the image server, the run
    going on.
- **Built the same day** (impl-stop): the hang came back on demand on main's code, a wait
  queued on the GPU that nothing ends (`research/scripts/stall_hook.py`), and the stopped
  process stayed in the pinned memory's finalizer (cudaHostUnregister), run once main's except
  block let the traceback go. Now:
  - The command (`main:command`, in both apps) ends a stop at once from inside that block: its
    work directories removed, its locks released, logging and the console flushed, then
    `os._exit` (143 or 130), Ctrl-C and SIGTERM ignored from its line on: "stopped at once
    (SIGTERM), 1 min 1 s into a wait on the GPU; the process ends without waiting for it".
    `main(argv)` returns its status as before, for every other caller. A CUDA error other than
    out of memory ends the CLI the same way, its traceback in its line, and the image server
    ends so once `serve` has returned, whatever its code. A process that never used CUDA exits
    as before.
  - A wait on the GPU (`waiting.py`, the poll of `model.synchronize` and `Cuda.wait`) says
    once that it has lasted past max(60 s, 4 × its whole unit's estimate): four times leaves
    2.7 times over the slowest unit measured, 1.5 times its estimate, and the floor keeps short
    units clear of a desktop's pauses. Without an estimate nothing is said (the calibration, a
    picture in the CLI, the server's warm-up, the nodes). The line names the unit, the wait,
    the estimate, NVML's reading of the card (busy, its performance state, the memory its
    programs hold) and the way out; every thread's stack follows the process's first such
    line. The image server names each step with its longest warm-up time; `/health` answers
    503 `stalled` while a wait is past its bound, and it doesn't exit: a stall is no CUDA
    error, and the orchestrator decides.
  - The night's stall in a decode, reproduced on the RTX 5090: the line at 1 min 1 s against
    an estimate of 15.2 s, the card 6% busy at P8; SIGTERM ended the process 3.4 s later, no
    ffmpeg left. Copies to the CPU that waited outside the poll went behind it where that cost
    nothing (a picture's finite check, a window's copy from pageable memory).
- **Out of the stop's reach** (the same day): a stall inside a DiT window. The vendored DiT
  waits on the host in every block, in C (`repeat_interleave` with lengths on the GPU, shapes
  and lengths copied to the CPU), where no signal's handler runs: reproduced, SIGTERM went
  unanswered and SIGUSR1's stacks came. Decided by design, to be built once the lean attention
  has landed, by cause and never by a timer:
  - The DiT's waits in each block removed (vendored, marked): the shapes and lengths kept on
    the CPU or made once a window, then an event polled every few blocks, so that the DiT
    waits only in the poll; taken where the regression keeps its bits, its speed measured.
  - A thread that needs no main thread reads the signals as they come (`signal.set_wakeup_fd`)
    and samples the main thread's frame: a main thread held in one call past its unit's bound
    gets the stall's line, naming the frame, and a stop at once asked again before the main
    thread has answered it ends the process from that thread, with what of the stop's work
    needs no main thread, saying so. The user's repeated signal decides, not a grace period.
  - Any error once CUDA was used ends through the command's exit, its traceback first, in both
    apps; the first copy after a phase change is waited for in the poll at the phase's entry.
- **Built on 2026-11-08** (impl-stop-2, the RTX 5090), out of reach no more:
  - The DiT's waits. Torch's sync debug mode counted 5,050 host syncs in one 1080p window of
    21 latents, every block making its windows' indices, lengths and sizes again (3,960 of
    them the attention windows' shapes). Those are now made once a forward and kept on the
    host (`Cache.held`, the vendored cache's, whatever its `disable`), but RoPE's frequencies
    and the modulation's repeated embedding, a token's size each, made in each block as
    before (held, the embedding alone would add gigabytes to the peak). An event after each
    block, the one two blocks back waited for in the poll before the next is queued, holds
    the host two blocks ahead of the card. 260 syncs are left, each behind a poll. The same
    bits (milestone 1's regression, 6 of 6; each window's digest), a window 3% (21 latents)
    to 22% (1 latent) faster, its peak about 40 bytes a token more (6.7 MiB at 21 latents of
    1080p; 0.35 MB at 1 latent, under the fit's margin at its tightest point; 4K's points
    the 96 GB card's to measure with the rest). The 3B's blocks keep theirs, outside the
    files changed.
  - The watcher, the CLI's and POSIX's: `signal.set_wakeup_fd`'s pipe, read by a thread as
    the signals come, each Python handler writing its answer into the same pipe, so that the
    signals left unanswered are counted in order, with no clock. A stop at once asked while
    another is unanswered (SIGTERM twice, Ctrl-C a third time) ends the process from that
    thread, once: the lines flushed within 5 s, one line naming the frame held and for how
    long, a `--segment-cmd`'s process group killed at once, then `os._exit` (143 or 130). A
    main thread held in one call past its unit's bound, outside a wait, gets the stall's
    line, naming the frame. A stall at a shot's first window, reproduced: the main thread was
    held in C in a kernel's launch as each block's rotary module made its tables
    (`get_axial_freqs`), most likely with CUDA's launch queue full behind the stalled stream
    (inferred); the line came by itself at 56 s, one SIGTERM went unanswered, and the second
    ended the process 1.4 s later, no ffmpeg left (on main's code a SIGTERM there stayed
    unanswered 20 s, until SIGKILL).
  - Any exception once CUDA was used ends the CLI through the command's exit, at ERROR with
    its traceback ("the run failed: …; the process ends without waiting for the GPU", a CUDA
    error keeping its own line), the refusals still returning their status; the image server
    the same for an unexpected exception from `serve`. A change of phase ends with the poll
    for the copies it queued (`Models.enter`). SIGUSR1's stacks are behind a check that the
    platform has it; the statuses 128 + the signal, ffmpeg's end with its parent and the
    watcher (Windows' wakeup takes a socket) are POSIX's, their Windows twins the CLI's on
    Windows, v0.1.0's since 2026-11-17 (Goal). Measured natively for them on 2026-11-09
    (impl-win-2): ffmpeg's side channels on named pipes (`pipe:N` fails there; a 1080p
    frame's 16 bits at 2.8 times stdout's rate), children ended by a Job Object within 0.15 s
    of a killed parent, `uv run`
    included, the wakeup on a socket's descriptor read while the main thread sits in C; and a
    Ctrl-Break under `uv run` ends uv at once and leaves Python running, a Ctrl-C making uv
    wait, which the CLI's stop there is to answer. The children's end is built (impl-win-3:
    a Job Object, a hard-killed run leaving no ffmpeg or cmd.exe); Ctrl-C's groups, the
    watcher's socket, the statuses and a segment command's grace the next night
    (impl-win-4: Windows itself, above).
  Decided the same day, on its questions:
  - In a launch a single stop is not answered; the repeated one is the way, as decided. One
    set of RoPE tables for all blocks (fewer launches and less memory, where the blocks'
    rotary buffers are equal: the checkpoint stores each block's, unchecked) is a measure
    for later, not the stop's.
  - Milestone 1's references were made with FlashAttention 2, and a run under SDPA fails every
    case, by 40 to 63 levels of 16 bits on average, which reads as a regression: the test is
    to say the kernel a run took and the one its references were made with, and to skip each
    case naming both where they differ, as a card without references skips; references under
    SDPA, the kernel most users run, are made at the next GPU session, so that the gate holds
    both. Superseded on 2026-11-08 by SDPA alone (Vendored model code, Attention), never
    built: milestone 1's references made again under SDPA on the RTX 5090 (impl-fa2out, on main
    666a6cb), the regression passing against them on main's code (12, one skipped by its own
    rule) and on the final code (13 of 13), FlashAttention 2's set kept beside them under a
    name that says so; the 96 GB card's, FlashAttention 2's until then, made again under SDPA
    once it was back (impl-box-1, 2026-11-10, main 1491099: nine cases, the regression's 13
    passing against them). Windows gives bits of its own: a picture made natively differs
    from the same run
    under WSL2 on the same card (54 to 57 dB PSNR, 21 to 93% of the samples), and Windows
    repeats its own; torch's Windows wheel has no FlashAttention backend in SDPA, so another
    kernel runs there (inferred, not isolated). Decided that day: Windows' references are to be
    its own, per card, under a platform level of `SEEDVR2X_REFERENCE_DIR`, made with the video
    path (impl-win-3), and the planner's DiT peaks measured again there for that backend.
    Built so the same day (impl-win-3): `seedvr2x/windows/<card>/` beside Linux's unchanged
    `seedvr2x/<card>/`, the RTX 5090's made natively by the stack's own code (main's could not
    run a video natively yet), milestone 1's gate 6 of 6 natively and Linux's still 6 of 6; the
    DiT's peaks under Windows' SDPA, 15 windows, each at or under the fit (the tightest, 1
    latent at 1080p, 0.9 MiB under, Linux's 1.2; Windows 0.3 to 6.1 MiB over Linux's, growing
    with the window), so the fit is kept for both.
  - The watcher's open points stay so: a main thread that answered the first stop and then
    hangs in that stop's own cleaning is not covered (the signals are ignored from the stop's
    line on), though since 2026-11-22 its frees on the way out wait on no card whose wait was
    abandoned (below); the frame named is the innermost Python one; its NVML reading is
    card 0's until GPU selection.
- **A stop Python swallowed** (decided on 2026-12-25): a stop at once asked of the command
  (SIGTERM, Ctrl-C twice, Windows' Ctrl-Break and the console's close) is never lost. A
  handler's exception raised inside a finalizer is swallowed by Python ("Exception ignored in
  ..."): natively the console's close, raised in a subprocess handle's close, let the run go
  on and fail with 1, its segment's ffmpeg ended by the same close, and under Linux a SIGTERM
  in a finalizer ended a run with 0 (2026-12-25, on 28b19b0's code). Such a stop, alone or
  carried by another error's context, is taken back from Python's hook for unraisable
  exceptions; the run stops at once with the stop's line and status (130 or 143), never after
  its unit: its signal is sent again to seedvr2x's own handler, which raises it. Where another
  handler is in force (Python's own Ctrl-C handler, where the stop watcher could not start),
  the stop is raised at the next change of the run's stop handlers, at the latest by the
  command's end, which raises any stop still lost. The run's own error after a lost stop is
  said at debug, the stop's line being the user's answer.
- **A stall at `deghost`, and the stop's cleaning** (impl-wsl2-8, 2026-11-22, the RTX 5090
  under WSL2, the episode on 2c22b10's code, whose waits and frees are main's): about 50
  minutes into the night's run, a wait in the DiT's poll never ended, the card at P8, 5% busy,
  19.74 GiB held, and no CUDA error. Windows' System log holds an NVIDIA driver error
  (nvlddmkm, event 153) at 04:53:07, the second the stall began, the night's only one, as on
  2026-11-06. The line came at 56 s, as built. The night's guard asked a stop 50 minutes
  later: its Ctrl-C waited for the unit, as built, and its SIGTERM ended the wait, but on the
  way out the shot's windows cleared the RoPE tables behind a poll of the card
  (`shot_pass.sample_windows`'s `finally`, through `model.unless_failed`), which waited on
  the same card until a second SIGTERM a minute later: the open point above, met. A change of
  phase and a release wait on no card a wait was abandoned on (`Models.enter`,
  `Models.release`); the frees on an error's way out did. Decided: they don't either. On a
  card whose wait was abandoned, a free on an error's way out neither waits nor frees, as on
  a failed card: what it held goes with the process (the command line, the server), or with
  the release the nodes complete at the next run. So one SIGTERM, or Ctrl-C twice, ends a
  stall in a window once its wait has passed its bound, at every level; its test, a window
  whose wait never ends. A stall stopped before its wait passed its bound, or in a wait with
  none (the calibration's), leaves no card abandoned and takes a second stop, as before.
  Built on 2026-11-22 (impl-fix-5): `model.unless_failed` became `model.unless_abandoned`,
  which reads the abandoned mark a failed card carries too, and an interrupt of its own
  question past its bound frees nothing; the detector's `__exit__` and
  `compiling._on_the_device` on an error, and the Cuts node's emptying of torch's cache,
  follow the same mark. A window whose wait never ends, at `standard` and at `deghost`, was
  ended by one SIGTERM, or by Ctrl-C twice, with 143 or 130 (`tests/test_stop.py`'s modes
  `window-stall` and `frame-stall`); on the code before, the process was still there 30 s
  after the signal, in a second wait. The Cuts node still ran on a card whose wait was
  abandoned, where the upscale nodes refuse a run until the card's work has finished
  ([Repository and apps](#repository-and-apps), the nodes). Decided: it settles and refuses as they
  do; built on 2026-12-09 (impl-nodes-9), through the one function the upscale nodes' sessions call
  (`models.settle_left`), guarded as theirs, so that a healthy card makes no machine.

## Pause and resume

Work is saved in resumable units; a stop loses only the unit in progress. Milestone 4 passed on
2026-10-03.

| Stage | Saved | Resume granularity |
|---|---|---|
| VAE encode | the shot's latent | per shot |
| DiT | each window's output | per window: an encoded shot resumes at its first missing window, its noise drawn again from the seed |
| VAE decode | the output segment (FFV1, or the user's `--segment-cmd`) | per output segment: its decode and write restart whole |

- **Where:** the units are kept in `<out>/resume/shot_<start>/` (`latent.pt`,
  `window_NNNN.pt`), `<out>` being the output directory, or a finished file's work directory.
  - They are `torch.save` copies on the CPU, values and memory layout kept, since the noise
    depends on the latent's layout. They are loaded with `weights_only=True`, so a tampered
    file can't run code.
  - Each file is written as `.partial`, fsync'd, renamed, and only then recorded.
  - A tiled shot's scratch goes there too when it outgrows its allowance of system memory (see
    [Pipeline](#pipeline-per-shot), step 3). It is derived data, never recorded: a stopped
    encode or decode starts again, and a resume discards the file.
  - A latent is deleted once its windows are done, a shot's directory once its segment is
    finished, and `resume/` once the job is.
  - `-o x.mkv` resumes as a directory does, in its work directory. Its assembly is one more
    unit, made again whole.
- **Order:** a segment's shots are all encoded and sampled before its decode and write, which
  reads their windows back, so units never interleave. The first frames come out later.
- **Manifest** (`manifest.json`, version 3), the truth:
  - settings, with the SHA-256 of the models and of seedvr2x's own files. Any code change
    refuses a resume, even a comment.
  - environment, compared on resume:
    - torch, CUDA, cuDNN, GPU, attention backend and ffmpeg (the backend constant, `sdpa`, since
      2026-11-08: a job recorded with FlashAttention 2 differs there, though one begun before
      that change is refused first as another job, by its code's hash; FlashAttention's own
      entry gone: nothing imports it, so it can't shape an output)
    - a fingerprint of the conversion chain: the SHA-256 of 19 test conversions of fixed
      frames, run in one ffmpeg process at every start (40–100 ms). They cover the decode's
      zscale chain at every input depth, chroma subsampling, matrix, range and siting, and
      the writers' chains. The value is the same on two CPUs with one ffmpeg build, and with
      zscale on one slice it can't depend on the CPU count (see [Input](#input)). It catches
      a zimg upgrade that ffmpeg's version string doesn't show.
    - versions, derived rather than hand-kept, so a new dependency can't be missed:
      torchvision (the resize), diffusers (the VAE's blocks) and rotary-embedding-torch
      change the output bits as surely as torch does, and a venv can drift from its lock.
      The record holds:
      - the distributions imported once every module of seedvr2x is (the vendored models
        included), narrowed to the closure of seedvr2x's declared requirements, followed
        through extras. Dev-only or tooling installs therefore never refuse a resume.
        - cuda-bindings, which `import torch` imports, is among them.
        - setuptools' start-up hook is left out. Every Python process imports
          `_distutils_hack` from `distutils-precedence.pth`, unless
          `SETUPTOOLS_USE_DISTUTILS=stdlib`. The run itself imports no setuptools, and
          counting the hook would make the record depend on that variable.
      - flash-attn, until 2026-11-08 (not a declared dependency, and imported by nothing since:
        a stray install refuses no resume)
      - torch's runtime libraries, loaded without being imported: the distributions it
        requires (through extras) that ship a shared library other than a Python extension
        module, since an extension module is loaded only by an import. On the pinned stack,
        that is its 15 nvidia-* wheels and triton.
      - Python's version

      On the GPU box that is 47 distributions, read in 1.75 s at start. A check at the end of
      every run with a manifest warns of any of the run's distributions it imported after the
      record. Known limits:
      - As for any version record, third-party code shadowed on `PYTHONPATH` or installed
        editable isn't seen changing.
      - An import from outside the closure is neither recorded nor warned
        of, so a dependency the code imports must be declared. With uv's exact sync, only
        dev-group packages can be installed outside the closure.
      - Environment markers other than extras aren't evaluated: another platform's or Python
        version's requirement counts when it is installed, which only errs toward recording.

    The NVIDIA driver is recorded through NVML for information, not compared: the math kernels
    ship with torch.
  - input, the source: path and mtime for information; the content, compared by size and
    SHA-256 (hashed by a thread while the first pass decodes); the first pass's facts: its
    frames, counted in places, and where frames were missing what was filled (the frames
    decoded, the holes, the places filled, the first hole and the longest), compared on a resume
    as the frame count is; the frame index by its name, size and SHA-256, and idet's counts, for
    information. Also compared: the pixel format it is decoded from, and the primaries and
    transfer the output copies. An accepted ffmpeg change must read and tag the source exactly
    as before.
  - output, shots (windows, encoded, windows done), and segments (bytes when finished)
  - plan: what shapes the output (the window cap, the tiles and their overlap, the compile
    flags), compared on resume, and what doesn't, for information (see
    [Memory planner](#memory-planner)): among it the memory the plan was made in, what the
    driver reported and what the whole card had, and the longest shot's part of the system
    memory (the attention backend too until 2026-11-08)
  - `environment_changes`: each change accepted with `--accept-env-change`. It records when,
    each field that changed with its values before and after (the driver included, for
    information), and how many segments, shots and windows were already made.

  It is rewritten whole after every unit: a temporary file, fsync, rename, then a directory
  fsync. A unit is recorded only once its file is whole. The manifest is at version 3 since
  2026-10-09, its input one record, the source: a change of shape bumps the version, so that
  older code refuses a newer manifest cleanly. A version-2 manifest is still read, for a
  resume to refuse it as another job and for `seedvr2x verify` to check its segments. New
  fields stay additive, and a manifest written by older code is refused anyway, since its
  `settings.code` differs. A write that fails removes its temporary file, the manifest's as
  the frame index's, the checksums', the cut list's and the playlists'; a unit's is discarded
  by the next run.
- **Resuming:** the same command on the same `-o`, a directory or a file, with no `--resume`
  flag.
  - Refused, with each difference listed: any difference in settings, the source (by content),
    models or code, except progress. A moved or touched source with the same content is
    accepted, since path and mtime are information.
  - The comparison has two stages, and what the command line alone can refuse is refused
    ahead of both, before the model files and the first pass:
    - Before the first pass: settings (models hashed), environment and the source's content.
      Another job is refused without any decode, and the refusal lists only these
      differences, not the layout differences that would follow from them.
    - After the first pass, trusted or run again: everything else, the first pass's facts and
      the layout.
  - Environment differences are refused too, unless `--accept-env-change` is given. When they
    are the only differences, the refusal names the flag. A different GPU, stack or ffmpeg only
    breaks bit-identity across the resume, not the upscale's correctness, and refusing
    outright would throw away tens of GPU hours over an upgrade. The flag also takes a
    recorded shape the memory free no longer holds, planned again for what is left (see
    [Memory planner](#memory-planner), decided on 2026-10-28, built on 2026-10-29).
    - The new environment and its `environment_changes` record are written with the next unit
      made. A resume stopped before making one leaves the manifest as it was, and the job
      still resumes in its old environment. Two things rewrite it at once: a plan taken up or
      planned again (below), and a frame index made again by the same ffmpeg and conversions.
    - Re-running a finished job doesn't rewrite its manifest, and makes nothing again, its frame
      index and its plan included: no memory is read, and nothing can "no longer fit". Its frame
      index, kept when the job ends, may be deleted: only `--plan FILE` on the finished job
      reads it. A finished file's job is finished once the file is in place: with every segment
      made and no file yet, the same command assembles.
    - A finished directory job is finished in any environment (2026-10-12): run again under
      another stack or ffmpeg, it is said finished, nothing being made, with no refusal and no
      flag asked. The difference is said in one line, and its manifest keeps the environment
      that made it. It is still held to its settings, its model files, its source's content and
      its directory. `--plan FILE` on a finished directory job asks no flag either: its list is
      written when the frame index is trusted, by the same ffmpeg and conversions, and is said
      not written otherwise, exit 1.
    - A finished job, a file's or a directory's, compares its model files and its source by
      size and modification time with its record, and reads neither where both match
      (decided on 2026-10-29, built on 2026-10-30): it says it is finished at once, 3 s
      after its start on the RTX 5090, where the models' SHA-256 alone took 84 s. A file
      whose size or time differs is hashed as before, said before it starts; the record
      keeps each model file's size and time beside its SHA-256. A job with anything left to
      make, its assembly included, hashed them at every start until 2026-11-04: what it makes
      depends on their bytes. Decided on 2026-11-03 (the user) and built on 2026-11-04
      (impl-oneread) with every load's one read ([Weights](#weights)): such a job vouches for
      its model files the same way at its start, and its load proves them, hashing the bytes
      it reads; a file changed with its size and time kept is refused at the end of its load,
      before any unit is made, the job's record untouched. A file whose size or time differs
      is still hashed at the start, and again by its load; so is an unpinned file on a new
      job, whose settings record its SHA-256 from the start. A job with its assembly alone
      left reads no model file its record vouches for: its segments were made from bytes
      their load checked; a touched one is hashed at its start, as a finished job's is, so
      that the job's identity holds (design, 2026-11-04). The source is vouched for at its
      recorded path only, and a touched file of the same content is hashed at every later
      start, a finished job's manifest not being rewritten.
    - A job with every segment made is known before anything asks for the GPU: it needs no CUDA
      device, asks the driver nothing and reads no NVML (see [Allocator](#allocator)), a
      finished directory job as a file's job with its assembly alone left, unless its first pass
      must run again with the shot detector. A library it imports asks once whether CUDA is
      there: no context, no memory. So the GPU isn't asked its name there, and another GPU alone
      is neither said nor refused: nothing such a job makes can depend on it, an assembly being
      ffmpeg's work alone. A file's job with its assembly left isn't finished: under another
      ffmpeg, conversions or stack, its assembly is refused without the flag, as any resume.
      Built on 2026-10-16: such a job, finished or with its assembly alone left, whose own model
      file isn't in Hugging Face's cache is held to the file's pin, its size and SHA-256
      compared with the record's, and fetches nothing, said in the log; a file in `--model-dir`
      must be there, as before. Built on 2026-10-16: a job that loads no model fetches none even
      where its first pass must run again: a file's job with its assembly alone left, its frame
      index gone and its shots detected, fetches the shot detector's file alone (30 MB), which
      that pass loads, its DiT's and VAE's files held to their pins, neither downloaded nor
      read.
  - **A plan** is a job with no unit made: what `--plan FILE` leaves in an output directory
    or in a finished file's work directory, its manifest and its frame index (see
    [Shot detection](#shot-detection)). A run refused after its first pass accepted the source
    leaves one too, whatever refuses it (its disk, the planner, the model load), and its
    refusal says the first pass is kept, and that the same command takes it up (built on
    2026-10-21; until then such a run wrote nothing, and its first pass, about 17 min on a
    2-hour HEVC master, was paid again). A plan whose first pass runs again (its frame index
    lost, `ffmpeg` or the conversions changed and accepted, a cut list dropped) writes the new
    pass the same way, at once, in the run's environment.
    - The same command without `--plan` runs it, with no second first pass.
    - A run whose settings differ only in its cuts (the cut list and its marks, the threshold,
      the detector's file) plans it again from its record, with no decode: the cuts are derived
      again and the manifest rewritten at once, in the run's environment. A plan cut by a list
      and planned again without one costs a first pass, no probabilities having been kept.
    - A run whose settings differ in what the first pass doesn't read (the quality level, the
      pins, the resolution, the models, the colour correction, the output's format, the
      segments' command, the shortest segment, the input's matrix and pixel aspect, the seed)
      plans it again from its record too, with no decode, the manifest rewritten at once
      (built on 2026-10-21): every way out a refusal names keeps the first pass, but another
      disk. The first pass reads the source, `--frame-rate` and the shot detector's file.
    - A difference in what the first pass reads (the source, the frame rate), in the code, or
      a unit made, is another job, as above.
  - The first pass's record is trusted, and the pass isn't run again, when the content and the
    settings it reads are unchanged and neither `ffmpeg` nor `conversions` changed. The shot
    detector's probabilities are part of that record, though torch computes them: a torch,
    CUDA, GPU or attention change doesn't run the detector again, so that a job's cuts stay its
    own. That saves a full decode per resume, about 17 min on a 2-hour HEVC master.
  - The frame index is derived data: missing or damaged on a resume, the first pass runs again
    and writes it; a finished job makes none again.
  - The directory must hold what the manifest names and nothing of anyone else's, dotfiles
    included: anything else is refused, never deleted, and before anything is written there.
    A recorded job's directory is judged from its record as soon as the record is read, before
    its first pass and before a file output's remux rehearsal, seedvr2x's own files known by
    their names; then again by the plan's layout after the pass, before the pass's record is
    written again (built on 2026-10-22).
  - These are discarded: `.partial` files, an unfinished segment's file, unrecorded units, and
    the units of finished segments.
  - A recorded input copy that is missing or damaged is remade from the input, keeping the
    shot's latent and windows (see [Colour correction](#colour-correction)).
  - Finished segments and kept units are skipped. A finished segment's size is checked against
    the manifest, and its frames by `seedvr2x verify` (see [Output](#output)). The input
    frames of skipped shots are reached through the frame index (see [Input](#input)).
  - One seedvr2x at a time per directory (flock; on Windows a named mutex of the directory's
    volume and file id, since 2026-11-09); a filesystem without locks is warned about.
    A filesystem that can't sync a directory is warned about once.
  - `--dump-frames` is refused inside the output directory.
- **Stopping:**
  - Ctrl-C once finishes the unit in progress and stops before the next (exit 130).
  - Twice, or SIGTERM, stops at once (exit 130, or 143 for SIGTERM). Asked again while the
    main thread answers neither (SIGTERM twice, Ctrl-C a third time), the process ends from a
    thread that needs no main thread (2026-11-08, [Allocator](#allocator)).
  - ffmpeg runs in its own process groups, out of the terminal's reach.
  - The run polls the GPU (every 10 ms) before device-to-host copies: Python can't run a
    signal handler during a blocking CUDA copy (a decode slice takes ~8 s at 1080p), and two
    presses would merge into one.
  - `--until HH:MM` stops cleanly before a unit that wouldn't finish in time: the next time the
    local clock shows HH:MM, logged as a full date. Before each unit, the run stops when now
    plus 1.15 times the unit's estimate passes it (see [Memory planner](#memory-planner), time
    estimates). Units are never reordered to fill the time left. It exits 75 (`EX_TEMPFAIL`),
    so that a script tells a job stopped by the clock, to be run again, from a finished one
    (0) and from a Ctrl-C (130). The longest unit, a segment's decode, sets how early it may
    stop: `--plan` prints it. With a one-file output, the assembly is the job's last unit,
    estimated from the masters' and the source's sizes at the rate a 256 MiB write, flushed,
    takes beside the output: cautious (55 s estimated where 7.2 s ran, the masters still in
    the page cache). `--plan` given `--until` says whether the job ends by then and, if not,
    the unit it would stop before (decided on 2026-10-21; the track's first build refused
    both). A time the clock skips that night is the next day's, a time it shows twice the
    first still to come; a time passed before the first unit stops the job before the models
    load, its first pass kept. Built on 2026-10-23. With the track's earlier code, on an RTX
    5090, a 720p job stopped by the clock 3 times and a 1080p one twice, resumed two days
    later, wrote their uninterrupted runs' frames, segment by segment. On the final code, the
    resume tests of the GPU suite on both cards, and on the 96 GB card, its clock drifting, a
    2-hour job held to the clock before every unit, its frames those of the code before,
    ending 1.2 min before its estimate.
- **The source's end** is checked as its last frame is read, before the last shot's latent is
  recorded (2026-10-12). A source that gives a frame more there than its first pass counted
  stops the run. The count is the job's record, which the same command trusts and would stop on
  again: the message names the source and says to run the job to another `-o`, whose first pass
  counts again, and it says what is kept, not that the same command resumes.
- Exiting frees the GPU entirely.
- **Non-finite values** (NaN, inf) stop the run, in both colour correction modes, with a
  message naming the stage, shot, window or frames. numz writes NaN patches about 63 px wide
  through its `lab`, and with `none` a master would get whatever the VAE produced.
  - Every unit is checked before it is recorded: the encode's latent, each DiT window, and
    each decode slice. A unit holding a non-finite value is never recorded, so a resume can't
    reuse it.
  - Stopping at the first stage that produces one names the culprit and saves the decode.
  - A resume restarts that unit once the cause is fixed.
- **Resume is bit-identical** to an uninterrupted run: deterministic noise per shot, exact
  latents, deterministic attention (FA2 reruns are bit-identical), for a source that decodes
  the same each time (a damaged frame may not: see [Input](#input)). Checked on 2026-10-03 on
  milestone 1's input in 3 shots (one in 3 windows) and 2 segments:
  - stopped by a kill in an encode, a kill in a window, Ctrl-C once in a window, and twice, a
    kill and once in a segment's decode, then resumed after each
  - every segment equals the uninterrupted run's bit for bit, and every stopped process exits
    and leaves the GPU
- **Later:**
  - Resuming a segment's decode mid-way
    ([decode-resume.md](research/docs/decode-resume.md)). Decoding a warm-up of min(s, 37)
    latents before the resume point and dropping them is bit-identical, never with fewer: 37
    is the decoder's receptive field, to the frame. A snapshot of its 33 causal-conv caches is
    the exact alternative, 8.05 GiB per output megapixel (18 GB at 1080p).
    - Either needs the run's own tiling, memory limits and slice size, which the recorded plan
      keeps.
    - A warm-up costs 4.7 min at 1080p (148 frames), so it only pays off on segments much
      longer than that. `--until` avoids most of the loss anyway.
  - The same manifest lets separate processes take separate shot ranges (several GPUs or
    machines).

## Options kept and dropped

| numz option | seedvr2x |
|---|---|
| `input` (a video, an image or a directory) | one video, or one still picture told by its content; a directory refused |
| `--output` | `-o`, required: a `.mkv` path gives the finished file, any other path a directory of segments; for a picture, a new `.png` or `.webp` file; no default directory |
| `--attention_mode` | dropped: SDPA, the one kernel since 2026-11-08 (FA2 when installed before); no kernel measured faster |
| `--color_correction` | `split` (seedvr2x's own, beyond numz's `lab`) by default; `none` available; numz's `lab`, `wavelet`, `wavelet_adaptive`, `hsv` and `adain` dropped |
| `--input_noise_scale` | dropped (numz's own addition, only degrades); on a banded source it hides the steps under grain without smoothing them, where `--deband`, an input deband, smooths them (see [Banded sources](#banded-sources---deband)) |
| `--latent_noise_scale` | dropped from v1 (ByteDance uses 0; corrected version possibly later as an experiment, see bug 08) |
| `--batch_size`, `--temporal_overlap`, `--prepend_frames`, `--uniform_batch_size` | replaced by shots, windows and latent stitching, chosen by the planner; `--window` pins the window cap |
| `--blocks_to_swap`, tile sizes, offload devices | chosen by the planner; `--swap-blocks`, `--encode-tile` and `--decode-tile` pin them, exactly or refused; no offload device, the DiT's host copy being pinned memory |
| `--compile_dit`, `--compile_vae` | replaced by `--compile`: the VAE compiled, opt-in (decided on 2026-10-24, built on 2026-10-30); the DiT not in v0.1.0 (see [Memory planner](#memory-planner)) |
| `--cache_dit`, `--cache_vae`, `--chunk_size` | dropped: one long-running process, streaming by design |
| `--seed` | kept (comparisons, reproducibility) |
| `--output_format`, `--video_backend`, `--10bit` | replaced by FFV1 (`yuv420p10le` by default, `gbrp16le`) and 16-bit PNG for a video; for a still picture, PNG at 16 bits or 8 (`--format png8`), or lossless WebP, by `-o`'s extension |
| `--resolution` | kept: the output's short side, 1080 by default, numz's; a line where the default makes the output smaller than its source, naming the value that keeps its size |
| `--max_resolution` | dropped from v0.1.0 (2026-10-31; said kept here, never built): the short side is the one size asked, and a size that doesn't fit is refused, naming the largest that does |
| `--skip_first_frames`, `--load_cap` | dropped (2026-10-31): no option takes part of a source; the part wanted is cut first, and that file is the source. `--until` stops a job at a set time, which is not that |
| `--swap_io_components` | dropped (2026-10-31): `--swap-blocks` swaps whole blocks; the DiT's other parameters (0.16 GiB) leave the GPU with the model when the plan sends it away for the VAE's passes, where numz's option left every unswapped block on the GPU through the decode ([bug 12](research/bugs/12-swap-io-dit-leak.md)) |
| `--tile_debug` | dropped (2026-10-31): the plan's lines say each pass's tiles, their size, overlap and count |
| `--compile_backend`, `--compile_mode`, `--compile_fullgraph`, `--compile_dynamic`, `--compile_dynamo_cache_size_limit`, `--compile_dynamo_recompile_limit` | dropped (2026-10-31): `--compile` takes no tuning: numz's settings (inductor in its default mode, not full-graph, static shapes), inductor's deterministic mode kept on, and the recompile limits raised to hold every shape the job meets, numz's 128 being too few at 4K |
| `--debug` | replaced by `-v`, `--verbose` (2026-10-31) |
| `--dit_model`, `--model_dir` | kept, the sharp 7B by default; the files come from seedvr2x's own Hugging Face repo, pinned by revision and SHA-256, `--model_dir` holding a local copy; no silent deletion (bug 22) |
| `--cuda_device` | one device per process |

## Documentation for users

seedvr2x's README and manual explain what would otherwise surprise a newcomer, with the reason
and the measurement behind each point.

They open with the [Terms](#terms) in plain words. A window, for instance: "a stretch of a shot
that the model upscales in one go. A long shot is done in several windows that overlap a
little, blended where they overlap before the frames are rebuilt, so the joins don't show.
seedvr2x sizes the windows from your GPU's memory; you can cap them." The model's internal
attention windows stay out of the user docs; they matter only to developers.

**Colour correction, first and in full:**
- **The model itself shifts colours.** Raw SeedVR2 output is more saturated than its input,
  and its hue moves with the content. On a dark anime clip (clip A), with colour correction
  off, the saturation spread is +34% on a* and +28% on b*, toward blue, and the low-frequency
  colour error is ΔE 4.44 ([quality.md](research/docs/quality.md#colour-correction)). On 7
  of 10 full-reference clips the shift is toward yellow
  ([colour.md](research/docs/colour.md)).
- **ByteDance's own pipeline corrects it, with a fix it can't ship.** Its inference script
  runs StableSR's wavelet colour fix after the model (`projects/inference_seedvr2_7b.py:300`),
  but the file is under a non-commercial licence, so the readme asks users to download it
  themselves (`readme.md:142`). Without it, the script prints "Color fix is not avaliable" and
  writes the drifted output.
- **numz bundles that code** (uncredited) as `wavelet`, and adds `lab` on top, its default:
  the wavelet step, then CIELAB colour matching. The wavelet fix does most of the work (ΔE
  1.04); `lab` brings the saturation closer still (ΔE 1.01).
- **seedvr2x:** `split` by default: the input's colour below about 1.6 source pixels and its
  brightness below 6.5 px, the model's detail above, and no histogram matching, which is what
  moves `lab`'s colours. Against `lab` it gives a lower colour error at every scale, less
  flicker and half the tiles' drift, and the user's eyes found it never worse
  ([colour.md](research/docs/colour.md)). Its wavelet split is rewritten from the method,
  with no non-commercial code. `none` gives the raw model's colours, for comparison or for
  users who grade themselves.

**The pipeline, for SeedVR2 users coming from numz.** numz's main knobs (`--batch_size`,
`--temporal_overlap`, `--chunk_size`…) are absent from seedvr2x, which would puzzle its users.
So the docs don't go knob by knob. They explain numz's pipeline with each knob where it acts,
then seedvr2x's, then why seedvr2x has no use for them. The
[Options kept and dropped](#options-kept-and-dropped) table is the reference, not the
explanation.
- **numz works in phases over fixed batches.**
  - It reads the whole clip into RAM, or each `--chunk_size` chunk.
  - It cuts the clip into batches of `--batch_size` frames that ignore the cuts, each padded
    to 4n + 1 frames.
  - It then runs four phases, each over every batch: encode every batch, upscale every batch,
    decode every batch, colour-correct every batch.
  - The latents wait in RAM between phases (`--tensor_offload_device cpu`), and the decoded
    frames gather in RAM before they are written. Without the cache options, the DiT is
    loaded for each file or chunk ([cli-flags.md](research/docs/cli-flags.md)).
  - So RAM grows with the clip, every batch boundary is a visible jump, and a stop loses
    everything. Most knobs patch what this design creates:
    - `--temporal_overlap` cross-fades batch boundaries in pixels, after decoding. Its
      weights only blend with odd values ≥ 3
      ([bug 06](research/bugs/06-temporal-overlap-blend-weights.md)): 1, 2 and 4 are a
      hard switch that costs compute. Even corrected, a pixel cross-fade removes 67% of the
      jump, softens the mixed frames by about 20%, and costs +16%.
    - `--chunk_size` bounds the RAM, and leaves a hard seam at every chunk boundary.
    - `--cache_dit` and `--cache_vae` keep the models between files or chunks, since each
      chunk is a full run.
    - `--prepend_frames` makes the clip's first frame not a batch's first. The causal VAE
      encodes a batch's first frame alone, and it comes out less restored
      ([quality.md](research/docs/quality.md#--prepend_frames)). On one GPU, numz doesn't
      remove the prepended frames ([bug 05](research/bugs/05-prepend-frames-not-removed.md)).
    - `--uniform_batch_size` pads a short last batch to full size.
    - The offload devices, `--blocks_to_swap` and the tile sizes fit the GPU, by hand.
- **seedvr2x works per shot, from cut to cut, with no batch size.** A shot of any length is
  padded once to 4n + 1 frames, because the VAE's first latent holds 1 frame and every next
  one holds 4. Its DiT windows are as long as the memory allows.
  - Frames stream from ffmpeg's decoding of the source into the VAE encoder at the VAE's own
    pace: 5 frames, then 4 per latent. So the shot never has to sit in memory.
  - A long shot runs as DiT windows sharing 2 latents, mixed before one streamed decode, so
    no boundary is left inside a shot.
  - Frames are written into output segments as they come out.
  - Only the latents are ever whole in memory, so RAM stays flat with length (2.3–2.4 GiB
    over a 377-frame, 6-shot job).
  - That is the untiled VAE. Tiled, as the decode is below 48 GB at 1080p and on every card at
    4K, each tile runs over the whole shot, whose frames wait in a scratch: system memory up to
    an allowance, then a file beside the saved units (see [Pipeline](#pipeline-per-shot),
    step 3). The docs give its size per frame.
  - The models stay loaded for the whole job.
  - Every unit is saved, so a job stops and resumes, bit for bit.
- **Why the knobs go:**
  - No batch boundary is left inside a shot, so there is nothing to cross-fade. Latent
    windows share whole latents, so there is no parity quirk. They remove 80% of a window
    boundary's jump, with no softening, for about +3–9%
    ([stitching.md](research/docs/stitching.md)).
  - Streaming keeps RAM flat, so there are no chunks. One process runs the whole job, so
    there is no cache to keep.
  - Only a shot's first frame is encoded alone, right after its cut, where it is least
    visible. numz has one at every batch. Windows are balanced, so none is short.
  - The planner fits the GPU from its free memory, so offload, swap and tiling aren't tuned
    by hand, though they stay overridable.

**Also explained:**
- the two workflows: a file in and a finished file out, or the source in and a directory of
  segments out for sptenc's encode
- how shots are found: TransNetV2, why a missed cut costs more than a false one, and for content
  it gets wrong (fast action anime first, fast camera work) `--cut-threshold`, the possible
  cuts `--plan` lists, a cut list (`--cuts`), and how to check a cut in a player (VLC takes a
  time's whole seconds, then steps a frame a key press; the two playlists `--plan` writes go
  from cut to cut); frame numbers count places where a source has frames missing
- the model: v1 runs ByteDance's 7B in fp16, the sharp 7B by default and the regular one as the
  reference every check is made against; int8 too, an option (half the DiT's memory, its
  windows slower), and the dynamic GGUF, 4.8 GB, for small cards ([Weights](#weights));
  phase 2, in v0.2.0, brings the other smaller files, each with its measured quality
- what the model does to live action ([numerics.md](research/docs/numerics.md)): the
  perceptual metrics side with it over a plain upscale, the pixel ones with the plain upscale.
  It redraws grain and detail of the right kind at the wrong place, and from a heavily degraded
  grainy source it gives back about half of the film's grain.
- what the model does at 4K
  ([colour.md](research/docs/colour.md#step-5-4k-on-clean-and-grainy-sources-and-a-detail-strength),
  step 6): ×2 from 1080p, it redraws rather than enlarges. Full-reference metrics, which reward
  a copy of the source's own blur and grain, put it behind a plain upscale on every score but
  banding, on clean sources as on grainy ones (17 shots, PSNR-Y 4–9 dB lower), while the eyes
  prefer its redraw of lines and text. The regular 7B invents fine texture the eyes rejected
  (skin "almost reptilian"); the sharp 7B, the default, invents less of it and keeps the
  redraw. A more compressed input changes neither. Clouds and smooth gradients from compressed
  sources can still show light artefacts.
- lossless delivery: why there are no encoder options, and how `--segment-cmd` compresses with
  the user's own command: what its stdin holds, `{out}` written bare, the trial before any
  work, a command kept in a script
- the finished file: its work directory, what is refused before any work and the remux that
  mends the source, its checksums and its manifest beside it
- still pictures ([Still images](#still-images)): what is read and refused, PNG or lossless
  WebP out, colour, orientation and metadata, size, seed and plan, the options a picture takes
- the record in each output ([The record in each output](#the-record-in-each-output)): a
  video's tags, a picture's XMP, the AI mark, and where none is written
- disk use: master sizes per hour, the input copies during a run, and twice the master while
  a finished file is assembled, in its work directory beside it; a long tiled shot's scratch
  (a film's credits, one shot of 8,055 frames: 95 GiB at 1080p)
- GPU memory, two points:
  - nvidia-smi can show the card nearly full while a phase needs much less: the allocator keeps
    freed memory reserved, and trims it only when an allocation would fail
  - which phase sets the peak: the DiT through the window length, the VAE through the frame
    size, which is why 4K needs tiled decoding
  - what else holds the card, and how to see it: Windows' Task Manager, its Details tab and
    its "Dedicated GPU memory" column, where programs closed to the tray keep theirs;
    nvidia-smi on Linux
- what a small card asks of the host and can't run: pinned RAM for the DiT's swapped blocks
  (15.19 GiB with all 36), a tiled shot's scratch, and the sizes refused for want of free
  VRAM, counted from what is free at the start, not from the card's size (4K: 11.64 GiB,
  14.83 beside a desktop)
- under WSL2: the Windows driver gives memory the card doesn't have, so seedvr2x holds itself
  to the card: why the plan counts on less than is shown free, what stops a run there and
  how it resumes, and one seedvr2x per card
- under WSL2, where a job's work goes: Linux's own disk stays the advice, and where the room
  inside WSL2's disk is short a job on a Windows drive costs little a frame wherever its
  tiled passes keep their scratch in memory, as the level's units keep each frame's. On the
  RTX 5090 (impl-wsl2-7, 2026-11-19, one run of 300 frames at `--quality deghost` each way)
  its units took 2.160 s a frame with the job on a Windows drive and 2.165 on Linux's disk;
  its fixed steps about 40 s longer there: the calibration 26 s of it, whose tiled decodes
  of 13 and 5 frames kept their scratch in files of 64 to 165 MB beside the job (2.3 times
  slower to decode there; to stay in memory, decided on 2026-11-22: Each frame on its own),
  the assembly 5 s. The models, read from a Windows drive in both runs, loaded in 75 and
  78 s (9.3 s natively, perhaps from Windows' file cache)
- why zscale is required, and how to get an ffmpeg build that has it
- the refused sources (VFR, HDR, interlaced, telecined, rotated, cropped, unusual pixel
  formats or matrices, timestamps that jump, tags that contradict each other),
  and what to do with each; for a rate its timestamps contradict, the two fixes and what each
  costs; a directory of segments and the three joins that keep the grid; missing frames,
  filled and said (see [Input](#input))
- colour and shape: what the output is tagged with and why (BT.709 at HD, primaries and
  transfer kept, square pixels)
- resume: the same command resumes; what refuses a resume and why; a resume short of the
  card's memory, what to free, the job kept
- `--accept-env-change`, in the README as in the manual (the user, 2026-10-28), plainly:
  - why it is there: a job of tens of GPU hours kept through an upgrade, onto another card, or
    on a card that no longer has the memory its plan took;
  - why it isn't the default: a resume otherwise gives the uninterrupted run's output bit for
    bit, and the flag gives that up for the job;
  - what changes, and the risks: the frames made after the change differ from the uninterrupted
    run's, as another card's do, or as smaller tiles and shorter windows do (a slight colour
    drift, which `split` corrects for the most part; a frame upscaled on its own, at `deghost`,
    comes out a little differently in other tiles), unless only the memory changed and no
    window or tile that a run takes moved, as at `deghost` where the frames keep their tiles
    (the warning then says nothing of a drift); a shot's windows begun in a shape that no
    longer fits are made again from its first; a shot keeps what was made of it, its encode and
    its windows where all were done, the rest of it made in the new shape; the output, where
    its frames changed, can't be made again bit for bit, not even by the same command on
    another directory; `seedvr2x verify` checks the masters' integrity, not their identity to
    another run;
  - what to expect: the manifest records each change, when, before and after, and what was
    already made;
  - when not to use it: where an output must be made again bit for bit; and a finished
    directory job never needs it.
- the default size, a short side of 1080, numz's default kept: a 1080p source comes out at
  its own size, redrawn, not enlarged; a size the cards the planner aims at all run (from 6.58
  GiB of free VRAM, the floor's last rungs), where 4K's smallest window takes 11.64 GiB
- stopping at a set time: `--until`, what it stops before, its exit code (75) for scripts that
  run a job night after night, and the longest unit `--plan` prints
- integrity: the per-frame checksums kept with the output, and `seedvr2x verify` to check a
  job's masters before trusting them
- seeds and reproducibility: the same settings and plan (window lengths and tiles, which
  `--plan` prints) give the same output, bit for bit
- a run's plan, as a run prints it, line by line: what each value is, why the planner took
  it, and the option that changes it (see [Memory planner](#memory-planner)), so that the runs
  teach and the manual explains a real run's lines

**Several runs of a shot, explained so that a user tries it** (the user, 2026-10-20: the cost
must be understood, and the gain shown clearly enough that a user tries it; see
[Several runs of a shot](#several-runs-of-a-shot-an-option-for-quality)):
- the latent grid in plain words: the model packs 4 frames into one latent and rebuilds 3
  of them softer than the fourth, with doubled lines on fast motion;
- what the option does about it and what it costs on the user's own card: `--plan` gives
  the time with one run and with several, before anything runs; the memory doesn't change;
- what it gives, shown: stills, one run against several, from a freely licensed source,
  credited, with the measured gain of `maximum` over `standard` beside them (no loop: GitHub
  doesn't play a repository's video in its Markdown, 2026-10-23).
  The user's pick (2026-10-21): Sol Levante's bird across a painted wave, its teeth, in the
  window the user judged, the feathers left out (2026-10-23; see
  [Several runs of a shot](#several-runs-of-a-shot-an-option-for-quality)),
  credited, the title linking Netflix's open content (https://opencontent.netflix.com/):
  "Sol Levante, Netflix and Production I.G, CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/). Frames of the SDR UHD master, downscaled,
  compressed and upscaled here to compare seedvr2x's --quality levels.";
- what the original beside them is, said first (the user, 2026-10-21: else a reader asks why
  the best image isn't an option): the source's own frame, downscaled to make the input, which
  seedvr2x brings back to the original's size, so that what it restores can be set against
  what was there. The figures are against it; a plain upscale's aren't shown beside them, the
  full-reference metrics rewarding its blur (see what the model does at 4K, above);
- where it gains most and least: fast motion and line art the most, at 1080p and at 4K; a
  slow pan over flat colour hardly; live action at 4K not to the eyes, its metrics gaining
  little;
- how to see it on the user's own video before paying for a whole film: a short extract,
  run both ways, the commands given.

## Validation milestones

The numbers name the checks, not the build order. After milestones 1 and 2 came the I/O layer:
- decode, writers, cut-list and directory input, output segments and the manifest
- checked by the conversion tests (see [Input](#input)), frame counts, and per-shot identity

Every later milestone needs it: resume needs segments and a manifest, assembly needs decode and
writers, and the planner needs real shot lengths.

**The I/O layer passed on 2026-10-03.** The milestone-1 regression is still bit-identical.
- Writers: `yuv420p10le` bit-identical to `ffv1_out.py`'s; white at 940, black at 64, chroma
  sited left; tags as declared.
- Shots: each shot of a cut-list job is identical to the same shot run alone, from its own
  frames, with its seed.
- Display aspect: 720×480 at 16:9 gives 1920×1080.
- Directory input: the output mirrors names and frame counts, and equals the one file cut at
  the joins, frame for frame. (Dropped since, the source being the only input.)
- Segments: joined, they equal the one-file output, byte for byte. The merge rule is
  identical to sptenc's on 20,000 random cases.
- Long real segment: 377 frames at 1080p, 6 shots including 1- and 2-frame ones, run at 540p
  with window 8. Every frame came out, resident RAM stayed flat at 2.3–2.4 GiB, and VRAM
  peaked at 19–26 GiB.

**The build order:**
1. Resume (milestone 4): passed on 2026-10-03. Real episodes needed it: at 4.4 s per 1080p
   frame ([stitching.md](research/docs/stitching.md#cost-model)), a 24-minute episode
   takes about 40 GPU hours on the power-capped card (see
   [Memory planner](#memory-planner)).
2. The `lab` rewrite (milestone 5): passed on 2026-10-04. Then, as small steps of their own:
   zscale on one slice (see [Input](#input)), the default master format (`yuv420p10le`, see
   [Output](#output)) and the model check of [Weights](#weights), done on 2026-10-08, the
   milestone-1 regression bit-identical with numz's 7B, with seedvr2x's, and with seedvr2x's
   sharp 7B against numz's own run of it. Then, on 2026-10-09: the padding of step 0 (see
   [Pipeline](#pipeline-per-shot)), the refusal of HDR sources (see
   [Not in the first version](#not-in-the-first-version)) and `split` in place of `lab` (see
   [Colour correction](#colour-correction)): the decode streams, its buffer, the histograms
   and the code ported from numz gone.
3. The model files from seedvr2x's own Hugging Face repo: the upload is done (revision
   `c14a2bc4`, 2026-10-08), and seedvr2x's pull, pinned to it and to its `SHA256SUMS`, since
   2026-10-09 (see [Weights](#weights)). Then the first pass's new work,
   ahead of the planner, since both workflows start from it: the directory input went on
   2026-10-09, the source being the only input; then, built on 2026-10-10, the shot detector
   (see [Shot detection](#shot-detection)) at 0.3 by default with `--cut-threshold`, no gate,
   and `--plan`'s cut list with its possible cuts; the frame index (see [Input](#input)), so
   that a resume seeks instead of decoding from the start; the frame-rate refusal's guidance
   and `--frame-rate`; idet's warning. The milestone-1 regression stays bit-identical with the
   detector running before the models.
   Its follow-ups, built on 2026-10-11 and 12 (see [Input](#input) and [Shot
   detection](#shot-detection)): missing frames filled; a rate named only when it is the
   timestamps' own or the declared rate's twin; Matroska's rates read by the frame's duration; a
   directory's refusal with its three joins; the two playlists; a finished directory job said
   finished in any environment; the source's end checked; the masters' rate above 100 fps. On 40
   real sources, run before the last patch, nothing changed but the one with missing frames, now
   read; the whole GPU suite, 32 tests, passed with them in.
4. The planner, BlockSwap and tiling (milestone 3), then `--until`. On the 96 GB card at
   1080p, windows and the streamed decode already bound memory. The planner's inputs (budget,
   margin, the DiT's and the tiled VAE's peaks, 4K limits, measured times) are in
   [Memory planner](#memory-planner). Consumer cards need it to run 1080p at all. Decided on
   2026-10-10, ahead of the build: how a tiled encode and decode run and where their frames
   wait (see [Pipeline](#pipeline-per-shot), step 3), which blocks swap and what leaves the
   GPU in each phase (see [BlockSwap, rewritten](#blockswap-rewritten)), the order of the
   planner's choices, the pins, what of a plan a resume keeps, the time model and `--until`'s
   rule. It was built without `torch.compile`; the VAE's, opt-in, came on 2026-10-30
   (decided on 2026-10-24, see [Memory planner](#memory-planner)).
5. Assembly and `--segment-cmd` (milestone 6), for the regular workflow: built on 2026-10-12
   (see [Output](#output)). The manual sptenc workflow already worked without it.

Phase 2, in v0.2.0, brings the two 7Bs' other smaller files; their int8 and dynamic GGUF
files are built and tested before v0.1.0 is tagged (see [Weights](#weights)).

**v0.1.0 waits for the 96 GB card** (the user, 2026-10-24: a first version's features aren't
half-baked). Meanwhile the RTX 5090 keeps the work going; once the card is back, everything
is measured and tested on it, and on emulated cards of the sizes users have (see
[To measure](#to-measure)), before the release. The card came back on 2026-11-10, its
references made again under SDPA that day (impl-box-1).

1. **Reproduce numz.** Passed on 2026-10-02: 45 of 45 frames bit-identical, on the FFV1
   masters and on the float32 dumps. Same settings: one batch, no tiling, `flash_attn_2`, same
   seed, numz's input preparation, colour correction off (numz's `lab` runs the StableSR code
   seedvr2x doesn't vendor).
   - Both sides read the same RGB frames, from an 8-bit RGB copy of the sample. numz decodes
     with OpenCV at 8 bits (`inference_cli.py:469`, `/ 255` at `:336`), which seedvr2x's 16-bit
     ffmpeg decode can't match bit for bit. seedvr2x's decode is validated by the conversion
     tests instead (see [Input](#input)).
   - The result must be bit-identical, or within quantisation, to numz's float frames, checked
     with the FFV1 masters.
   - The numerics choices (RoPE precision, attention dtype, VAE mode vs sample, input
     preparation) are measured beforehand on numz, with patches, and applied once this
     milestone passes.
2. **Stitching.** Passed on 2026-10-02, with colour correction off. It isn't implemented yet,
   and `lab` cuts the remaining low-frequency jump about 3×
   ([stitching.md](research/docs/stitching.md)), so the study's figures don't carry over.
   - Material: an 8-bit RGB copy of clip B's frames 20–100, against new numz runs: one batch
     of 81, independent batches of 21, and `STITCH_LATENT` 6:2. The windows are latents 0–6,
     4–10, 8–14, 12–18 and 16–21.
   - seedvr2x's windowing, mixing and decode, run in an internal per-window reseed mode (tests
     only, not user-facing), reproduce numz + `STITCH_LATENT` bit for bit. That mode went on
     2026-10-09, nothing calling it since; git keeps it.
   - The sliced noise against that reseed mode, both measured against the one-batch run:

     | Metric | Reseed | Sliced |
     |---|---|---|
     | PSNR, mean | 40.14 dB | 41.91 dB |
     | PSNR, worst frame | 39.20 dB | 40.42 dB |
     | Hold excess step | 0.170 | 0.171 |
     | Low-frequency excess step | 0.050 | 0.069 |
     | Hold excess total | 0.185 | 0.297 |
     | Low-frequency excess total | −0.197 | 0.023 |
     | Against independent batches: hold step | −85% | −85% |
     | Against independent batches: low-frequency step | −93% | −91% |

     - Sliced's PSNR is better at every offset to the boundaries.
     - The excess figures are in 8-bit levels.
     - Steps read lower-is-better. Totals are signed sums and read closer-to-0-is-better: a
       negative total means the boundary zone changes less than the one-batch run's, which is
       a deviation too. The reseed mode is lower on the hold total partly through such a
       boundary.
     - Sliced is kept on the dB, which is the closeness to the seamless run; the differences
       left are fractions of a level. One clip and four boundaries: the visual review of
       milestone 7 covers the rest.
   - The single-window case stays bit-identical to milestone 1.
3. **Planner, BlockSwap and tiling.**
   - Swapping changes no bit: the output with any number of blocks swapped, with and without
     the prefetch, equals the output with none. Passed on 2026-10-11, on both cards.
   - Tiling is numz's, bit for bit: a tiled encode and decode equal numz's on milestone 1's
     input, in numz's padding. Passed on 2026-10-11, at three pairs of tile sizes, with a kill
     in each tiled pass resumed bit for bit.
   - Every card size passes under `vram_cap.py` emulation, each phase's predicted peak within
     a few percent of the measured one. Run on 2026-10-12 on the planner with its measured
     tiles: nine plans from 12 to 96 GB, at 1080p and 4K, each DiT phase within 0.07 GiB of
     its prediction, each tiled decode within 0.02, the encodes 0.30 to 0.91 under theirs,
     and each plan refused one notch under. Then, on the stack as it stood before its merge
     with the assembly's commits: a 4K shot of 101 frames on a card emulated at 24 GB, a
     shot of 48 latents in 8 windows peaking as one-window shots do, and the whole GPU
     suite, 32 tests. On the merged code the whole suite passed again, 32 tests, once more
     with the detector's follow-ups in, and again with the integration's own (2026-10-12),
     the box's CPU suite then running its padding tests too, skipped there until then.
     Every plan of these runs was judged by its exit status and its peaks; from 2026-10-13
     a plan is judged by its frames against a run with room to spare as well (see
     [Memory planner](#memory-planner), the budget).
     Built into the matrix on 2026-10-16: each case is judged by its frames against its own
     shape (the clip, the window, the tiles) run once on the bare card with room to spare, its
     swapped blocks pinned as the case's, every block swapped for the bare case; the frames
     compared by ffmpeg's checksum of each decoded frame and seedvr2x's own. On an emulated card
     the memory other programs hold of the card is taken off the ballast at each run's start and
     read again at its end.
     On the code of 2026-10-16's night (the noise on the CPU, the re-hold, the one-output
     convolution), its nine references made again with the noise drawn on the CPU: the box's CPU
     suite, the whole GPU suite, 34 tests, and the nine cases, each with its reference's frames
     and the day's plan, the passes the one-output convolution takes measured lower than before
     (2026-10-17).
     On the code of 2026-10-19 (the room of 1.25 GiB, the table under the one-output
     convolution), three of the nine references made again for their moved shapes: the box's
     CPU suite, the nine cases with their references' frames, the whole GPU suite, 34 tests;
     with a shot's end repeated besides, the whole suite again, and a shot of 42 frames at
     1080p bit-identical to numz patched to repeat its last frame, and to numz itself in the
     tests' mirror mode.
     On the code of 2026-10-20 (the decode's chroma kernel bilinear, `--quality`), on
     2026-10-21: the box's CPU suite and the whole GPU suite, 34 tests. On the code of
     2026-10-21 (the plan said, a refused run keeping its first pass) and of 2026-10-22 (the
     consumer card's memory rules): the same on the box, every hold proving its tree, and the
     RTX 5090's whole suite against its own references, 34 tests on 2026-10-22. On the code of
     2026-10-23 (the time estimates, `--until`): the same on both cards, every hold proving its
     tree, and on the box a 2-hour `--until` job, its frames those of the code before.
   - On a real desktop card, an RTX 5090 under WSL2 held to its card (2026-10-12): the same
     job alone, beside a program holding 8 GiB, stopped then resumed, and with NVML silent,
     the same frames each time; each phase within 0.3 GiB of its prediction but the
     encodes, 0.39 to 0.91 under.
     With the follow-up's hold (2026-10-12 and 13), beside a desktop holding 4.6 to 5.8 GiB of
     the card: the same frames again, each phase within 0.1 GiB of its prediction but the
     encode, 0.4 under. The 96 GB card's frames can't be held to that card's, nor its references
     run there: the encode, the DiT and the decode follow the card, and the noise, drawn on the
     CPU since 2026-10-16, no longer does (see [Pipeline](#pipeline-per-shot), step 2).
     As a gate of its own (2026-10-21, on the code of 2026-10-20; about 24 GB beside the
     desktop, the plan counting on 21.7 GiB), of the 34 GPU tests: 19 passed, held to that
     card's own runs; 7 of the regression's were refused before the models load, as they
     should be, each pinning an untiled pass the card can't hold (1080p's decode takes 36.2
     to 36.7 GiB, its encode 21.76); 3 of them ran, and their frames differ from the 96 GB
     card's references, as frames from another card do; one skipped, its plan tiling a pass;
     and `split`'s study test assumes an untiled decode. So a gate there takes references of
     its own (built on 2026-10-21): seedvr2x's own frames on that card, made by the code the
     96 GB card gated that day, whose frames there are numz's bit for bit, in the regression's
     cases, untiled at 792 rows, the largest that fitted that morning, and at the tile pairs
     that fit. numz itself, run on that card in 7 of the 8 cases with its blocks swapped and
     its VAE offloaded, gave the same frames, 45 of 45, masters and float frames: its swap and
     offload change no bit. The 96 GB card's references keep the full check against it. The
     tests take their card's references; a case no reference covers on a card is skipped
     there, saying why. `split`'s study test takes the decoded slices where both decodes hand
     them to the correction. On the code of 2026-10-21, the whole GPU suite on that card: 31
     passed and 3 skipped, refused by their plans 0.05 to 0.50 GiB short (milestone 1 and a
     padding case at 792 rows, the untiled encode of a tiled case at 1080p), the desktop
     holding up to 1.1 GiB more of the card that afternoon; one case at 792 was refused in the
     hold where two others at 792 ran. Decided on 2026-10-21 and built on 2026-10-22: a gate's
     case has room for a desktop's growth, its size one whose plan beside a program holding
     2 GiB of the card is neither refused nor made with the reserve of 2.5 GiB, and keeps its
     window and tiles. (A plan's peaks can't stand 2 GiB under its budget: the planner swaps the
     fewest blocks that hold its window, and fills the budget.) So milestone 1 at 720 rows, the
     padding cases at 648, 576 and 530, the tiled cases at 864 and 1080, their references made
     again by the code gated on 2026-10-21; numz's frames equal to them on milestone 1 at 720,
     45 of 45; a case planned there with 2.5 fails, naming the card.
   - A job resumed with other memory free gives the uninterrupted run's output, bit for bit:
     run on 2026-10-11, from 16 GB to 24 GB.
   - Time estimates within a few percent of the measured times, on a healthy card: the
     power-capped one's time per token moves between 0.23 and 0.45 ms. A real consumer card
     also shows what emulation can't: pinned host memory, the transfers, a desktop's share of
     the card.
4. **Resume:** interrupted and resumed runs bit-identical to uninterrupted ones.
5. **Colour correction:** seedvr2x's `lab` against numz's `lab`, one batch = one shot.
   - Material: milestone 1's input, clip B and the measurement campaign's full-reference
     clips, plus multi-window shots against numz + `STITCH_LATENT` with `lab` (clip B, 6:2).
   - Both sides are scored alike from 16-bit masters.
   - Accepted when seedvr2x's is at least as good on every metric. Differences below the
     tolerance count as equal.

     | Metric | Better is | Tolerance |
     |---|---|---|
     | ΔE of the low frequencies to the input; ΔE00 to the ground truth on the full-reference clips | lower | 0.1 ΔE |
     | a*/b* spread | closer to the input's | 1% of the input's spread, or 0.1 unit if larger |
     | Y shift (signed) | closer to 0 | 0.1 level |
     | Hold and low-frequency boundary steps, as the excess over each run's own one-batch output (milestone 2's measure) | lower | 0.02 level |

   - PSNR between seedvr2x's and numz's is reported for information.
   - A GPU test, `test_lab.py`, holds the result on milestone 1's input, with thresholds set
     from the first runs.
   - Two rules were sharpened after the first run, on 2026-10-04. On a near-neutral sky, 1% of
     the input's a\* spread is 0.0097 unit, far below anything else the milestone resolves,
     hence the 0.1-unit floor, the ΔE tolerance's unit. A raw boundary step also counts each
     pipeline's own motion there (seedvr2x's one-batch run 1.223, numz's 1.246): the excess
     isolates the boundary.
   - **Passed on 2026-10-04: 11 of 11 materials,** with the float32 reference (step 3b).
     - The first run, with the encoder's bf16 tensor as the reference, passed 4: seedvr2x's came
       out brighter than numz's on 5 of 8 full-reference clips, by each clip's own bf16 bias
       (see [Colour correction](#colour-correction), Numerics).
     - ΔE to the input: equal everywhere (within 0.008). ΔE00 to the ground truth: lower than
       numz's on 7 of 8 clips (anime-bright +0.0014). PSNR to numz: 53.6–60.3 dB on the
       one-batch materials, 0.5–1.5 dB above the first run's.
     - Closest calls: anime-sky's a\* spread, 0.023 unit narrower than the input's against
       numz's 0.001 (inside the 0.1-unit floor, outside 1% alone); clip B 6:2's low-frequency
       excess, 0.036 against 0.033. Its hold excess: 0.152 against 0.156.
     - `test_lab.py` holds it on milestone 1's input: PSNR to numz 60.18 dB, floor 59.5.
   - **`split` replaces `lab` (2026-10-06).** The colour study measured it against `lab` on
     every set (see [Colour correction](#colour-correction)): milestone 5's floor, numz's
     `lab`, is cleared. Its step is accepted when:
     - its output equals the study's own `split()` (`colour_variants.py`, built on
       `runtime/colour.py`) on the same decode and reference, within float32 rounding, under
       one 16-bit code, at ×2 and ×4, on one window and on several;
     - the decode streams, with no buffer, and resume stays bit-identical (milestone 4's
       tests);
     - the GPU test that follows `test_lab.py` holds it on milestone 1's input, its thresholds
       set from the first runs.
   - **Passed on 2026-10-09.** Equal to the study's `split()` to 0.0 on 20 CPU cases (×1.2 to
     ×6, an NTSC DVD at 4:3 and at 16:9) and on the GPU at ×2 and ×4, in one window and in
     three; the decode streams and resume stays bit-identical. On milestone 1's input: ΔE of
     the low frequencies 0.131 against numz's `lab`'s 0.625, Y shift −0.007 against +0.030,
     a\*/b\* spreads 2.187/5.245 against the input's 2.161/5.212. `test_lab.py` is retired. With
     the noise drawn on the CPU (2026-10-16) the GPU test's run gave ΔE of the low frequencies
     0.130, Y shift −0.006 and a\*/b\* spreads 2.188/5.246, its thresholds set from it,
     milestone 5's tolerances kept.
6. **Assembly (standalone):** the finished file's video timestamps are the frame grid's from
   the source's first frame, equal to the source's to Matroska's millisecond, and every other
   stream is copied. Given back to seedvr2x as a source, the file is accepted, its frames on
   their grid. Passed on 2026-10-12 on the CPU and on real containers: 6 real sources joined
   from 122 to 1,189 segments, a whole film of 178,949 frames among them, every frame on the
   grid and at most 1 ms from the source's own time, always later, the sources' muxers
   having rounded early; the other streams' records and chapters the source's, but a cover
   picture's; each file read back by seedvr2x with no warning, every frame within 0.5 ms of
   its place, at 24000/1001, 25 and 30000/1001. On the GPU: 49 frames in 3 segments with 6
   other streams, stopped and resumed to the same packets, and through `--segment-cmd` with
   libx265; the whole GPU suite, 32 tests, passed on it. Tests hold seedvr2x's own files to be
   read back at their rate from 3000/1001 to 240000/1001. Left: ffmpeg 7.1 (n9.0.2 ran
   everything).
7. **Visual review** of long runs by the user: fast motion, where the frames inside a latent
   group can ghost (see [To measure](#to-measure)); held pictures, where a false cut's step
   would show (see [Shot detection](#shot-detection): the fallback gate); and shots' first
   frames, re-rendered less than the next ones (see [Pipeline](#pipeline-per-shot), step 1).
   Passed on 2026-10-28, on an RTX 5090 under WSL2 beside its desktop, with seedvr2x's
   defaults at `standard`, two 1080p Blu-ray sources upscaled at their own size, a redraw: an
   anime episode, 37,327 frames in 561 shots, in one night, and a live-action film's first 32
   min, 46,036 frames in 599 shots, over three, stopped twice by `--until` and resumed, each
   file with its source's audio, subtitles and chapters. The user watched both against their
   sources through playlists of each kind: 12 runs of fast motion inside a shot, spread over
   each; 18 and 20 held pictures beside a detected cut, those whose two sides look alike
   first; 12 shot starts. No ghost, no false cut's step, no weak start, and nothing of
   seedvr2x's own (cuts, windows, joins, tiles, colour, resume) was seen. The live action
   couldn't be told from its source. On the anime, the model's own weak spot, the smallest
   details meant to be sharp: small faces in motion looked redrawn, kanji moving in the
   credits showed artefacts, and the source's faint noise in flat colours came out a little
   blockier. A pristine source leaves a same-size redraw little to repair: the model's use,
   an old or damaged source, wasn't run.

## Open questions

### To measure
- **Numerics:** settled ([numerics.md](research/docs/numerics.md)). numz's choices stay
  (see [Vendored model code](#vendored-model-code)), its bf16 decode included, and so does its
  resize; the padding of a frame changes (step 0 of the [Pipeline](#pipeline-per-shot)), and
  so does that of a shot's end (step 1, decided on 2026-10-19). The decode's chroma kernel is
  bilinear (2026-10-20, see [Input](#input)), and so is the master's downsampling (see
  [Output](#output)).
- **Every fourth frame is the model's best**
  ([numerics.md](research/docs/numerics.md#every-fourth-frame-the-latent-grid)). After a
  shot's first frame, the causal VAE packs 4 frames per latent, and the last frame of each
  group comes out closest to the ground truth: on 8 of 8 clips by VMAF and LPIPS, 7 of 8 by
  PSNR-Y, 0.8–5.0 dB above the group's second frame, the seeds agreeing within 0.5 dB, with
  `lab` too. On fast motion, the frames inside a group carry ghosts (doubled line art). A
  shot's first frame is the same effect. Colour correction narrows the gap as far as it takes
  from the input, which has no grid: PSNR-Y's from 2.72 dB without it to 1.87 with `lab` and
  1.59 with `split`, colour's (ΔE00 after a 4 px blur) from 0.50 to 0.29 and 0.12. The
  perceptual gap barely moves (LPIPS from 0.021 to 0.018): the inner frames' texture, ghosts
  included, stays the model's ([colour.md](research/docs/colour.md#the-latent-grid)).
  Nothing in one run removes it. By the luma's Laplacian variance against the ground truth's,
  the group's last frame is less sharp than its second on 6 of 8 clips; the user's eyes
  contradict that measure (below): it isn't theirs.
  Taking each frame from the run whose grid ends a group there, 4 runs per shot, was measured
  and seen on 2026-10-20 and is decided as an option (see
  [Several runs of a shot](#several-runs-of-a-shot-an-option-for-quality)), two runs too.
  Milestone 7 (2026-10-28): over two long runs at `standard`, the user saw no ghost on the
  fast motion of 12 places in each.
  Measured on the user's dark animation (impl-win-3, 2026-11-09; one clip of 240 frames, one
  seed, x2 to 1080p): per group, the last frame's score over the three before it, less a plain
  bicubic's own rhythm. The sharp 7B at `standard` pulses in its edges (the luma's gradient
  about 2.4 points stronger, 42 of 59 groups), as the user saw; the regular 7B shows none in
  its edges but 16% less Laplacian variance at the group's last frame; and `maximum` leaves a
  rhythm too, the frames from the run that starts at the shot's first frame scoring higher in
  48 to 49 of 59 groups (the runs differing by where they start: inferred). Measures, not
  eyes, and the eyes settled it the same day: at `maximum` the user saw no pulse left, the
  rhythm measured there invisible, so the users' documents, which call `maximum` the fix
  (impl-nodes-7), stand. The regular 7B at `maximum` (impl-win-4, the same clip and setup):
  its dip at a group's last frame is gone (on the mountain's crop the Laplacian variance's
  median +2.1%, 37 of 59 groups up, where `standard`'s was 16% under), and the user saw its
  noise as the camera moves cleared, or most of it. So both models' 4-frame artefacts are
  `maximum`'s to mend, by the same mechanism most likely (inferred).
- **The VAE's room, by the frames** (see [Memory planner](#memory-planner), the budget).
  Measured by tile size on the 96 GB card (2026-10-16 to 18): every tile the 12 to 48 GB cards
  take, passes alone, six of them in whole runs, three decodes under expandable segments; a room
  of 1.25 GiB decided and taken, the matrix's nine cases keeping their frames under it
  (2026-10-19). Left: whole runs beyond
  those six tiles, their outcome near the floor not repeatable to 0.1 GiB; a card that isn't
  emulated; other GPU generations and cuDNN builds; torch's own allocator on that card beyond
  its three decodes; the 512-px decode, which no plan of those cards takes; the pass's time as a
  signal, on a card whose clock holds; the 0.4 GiB every encode is taken to hold over its peak.
  A run sees nothing of an engine changed under `cudaMallocAsync`.
- **The hold on a driver that gives memory the card doesn't have** (see
  [Allocator](#allocator)). Expandable segments on the patch's own code, three runs a job; their
  frames' floor beyond the two decodes measured (the encodes, other tiles), and the plain
  allocator's; the re-hold's runs at 2.0 and 5.0 GiB and the plain allocator's 0.6, run on the
  rule's first cut, not run again on its final code.
  The check judged by what the next unit needs, not by all the run may still take: on the logs
  of 33 runs it only ever gives back, 4 of the 5 stops passing, but torch took more than that
  need in 12 units of 93, so it wants torch's limit lowered for the unit, or its cache emptied
  first. Both constants on a card with nothing else on it. The other bits seen once after a
  window had passed the card. And the Windows side: a desktop took 0.44 to 0.58 GiB back and
  forth within minutes, and gave up 455 MiB at once as the card filled. Natively under
  `cudaMallocAsync` (impl-win-4, 2026-11-09, the CLI on milestone 1's input): a plan 0.17 GiB
  under its budget, 28.30 GiB free, was refused in the words of torch's limit ("would exceed
  allowed memory") 1 s into the calibration's encode, where the same job ran at 27.59 GiB free.
  Measured the next morning (impl-win-5): the plan held there step by step (the encode 22.97
  GiB allocated against its 23.36, a DiT window 21.83 against 21.90, the decode 21.08 against
  21.09, the pool beyond the encode's and the decode's peaks 2.37 and 5.08 GiB, within their
  reserves of 3.80 and 6.11); the refusal was the test's guard on the system's memory, a job
  memory limit of 24.9 GiB: Windows charges the GPU memory a process holds to its commit (its
  private bytes followed the pool's reserved bytes one to one, and torch's own allocator's
  alike: Windows' charge, not the pool's), and torch under `cudaMallocAsync` words every
  refusal of the driver as its own limit's. The CLI now says such a refusal as the driver's,
  with the system's commit. Left for Windows:
  - whether the plan counts the GPU's memory against the system's commit limit: a run
    committed 31.2 GiB at its peak on the RTX 5090, the system 71 GiB of its 94.7, and a
    system with little page file could refuse a plan the card holds. The commit run out showed three
    ways: torch's out of memory (said now as the driver's), a cuDNN error ("GET was unable to find
    an engine") and a crash with no message (0xC0000005, an access violation). The GPU tests of the
    library, the command line and the nodes, run natively one after another (impl-wsl2-17,
    2026-12-09/10), brought the system's commit within 0.10 GiB of its limit, Windows growing its
    page file as the commit neared it (the limit from 105.67 to 109.74 GiB, the commit's peak
    108.49), and no allocation was refused (the commit read natively, not under WSL2): whether a
    ComfyUI keeping its models in RAM beside other programs meets a refusal no plan sees is to
    measure with the user's runs;
  - torch's own allocator there (`backend:native`, not the default; ComfyUI's
    `--disable-cuda-malloc` gives it): its flat 4.5 GiB fell short in the calibration's
    window by fragmentation, 20.19 GiB allocated and 6.02 reserved beyond it, of 27.32
    allowed.
- **The load through WSL's file bridge.** One read serves the 7B's file at 253 MB/s from an NVMe
  drive on the Windows side, a load of 75 s; two or more at once, 480 MB/s and 42 to 43 s. A
  patch reading each tensor in four pieces is held, level on a Linux NVMe drive; not measured on
  a hard disk, where four streams of one file may cost seeks, and not taken until it is.
- **The cards v0.1.0 is tested on** (the user, 2026-10-24; once the 96 GB card is back, before
  the release). One size per class of real cards: 8 GB (RTX 5060, 4060: 1080p when
  headless), 12 (RTX 5070, 4070, 3060), 16 (RTX 5080, 5070 Ti, 4080: the edge of 4K), 24
  (RTX 4090, 3090, RTX PRO 4000), 32 (RTX 5090, RTX PRO 4500), 48 (RTX PRO 5000, RTX 6000
  Ada: the 1080p decode untiled from there), 72 (RTX PRO 5000's 72 GB version) and 96 GB
  (RTX PRO 6000). Each one two ways:
  - headless, the whole card free, as the 96 GB box;
  - with a desktop on it, a few GiB held by the graphical environment, its share able to
    grow mid-run.
  Two drivers in v0.1.0: Linux's own, which refuses (the 96 GB card emulates every size,
  headless or with a desktop's share played by a program holding memory and moving it), and
  WSL2's, which lends system memory (the RTX 5090 with its real desktop, emulating 32 GB and
  less). Windows itself, in v0.2.0, is a third, which lends too (2026-11-08, Allocator).
  Headless on Linux's driver, measured on 2026-11-11 (impl-box-1: the 96 GB card emulated at
  each size by a ballast held through the driver, leaving a run the size less 0.35 GiB; a
  1080p job of 8 s, three shots, x2 from 540p, and from 24 GB up a 4K job of 120 frames, x2
  from 1080p, at `standard`): every run finished, and no step went over its planned peak,
  the DiT's windows within 0.1 GiB of it, the tiled decodes within 0.01, the other passes
  0.4 to 4.9 GiB under; 1080p took 3.4 to 4.0 min and 4K 8.9 to 9.6 min whatever the card.
  The 8 GB card plans and runs the 1080p job there: 6.82 GiB free, windows of 9 latents, 35
  blocks swapped, tiles of 512 px, 4.0 min. Nothing holds torch to the plan's budget on
  that driver, and its cache took the card down to its last 0.00 to 0.02 GiB from 48 GB
  down, no run failing. Beside a desktop's share there (impl-box-2, the same jobs, the share
  played by a program, its 0.54 GiB growing toward 1.1 GiB and back): 1080p ran from 12 to
  96 GB, its steps under plan and its times the same, but the desktop's growth was refused
  from 12 to 48 GB; 4K ran at 72 and 96 GB and failed from 16 to 48 GB, out of memory in
  its first window once the desktop had grown; the desktop held still, 4K ran at 16, 24
  and 48 GB, 16 GB's in 9.5 min. Beside it 8 GB was refused, 6.27 GiB free against the 6.58
  its smallest plan took, and 4K at 12 GB, 10.27 against 11.64. The hold decided for a
  card shared on that driver (Allocator, 2026-11-11), built on 2026-11-12, ran the same slice
  on 2026-11-13 (impl-box-4, the display left out as decided on 2026-11-12): the desktop's
  moving share was never refused, 0 of 288 pieces in 8 runs, where impl-box-2's 1080p runs had
  5 to 18 refusals each; 4K ran at 24, 32 and 48 GB, where it had run out of memory, and 1080p
  from 8 to 48 GB (8 GB's with the VAE's room at 0.5 GiB, the floor's last rung), every step at
  or under its plan, each run held again once at its first check. 4K at 16 GB beside a desktop
  is refused at the start, 14.33 GiB needed and 13.86 of the 14.36 free counted on; headless it
  runs, in 9.2 min under the segments: on Linux's driver, 4K beside a desktop takes a card over
  16 GB.
  The release's defaults on a real job there (impl-box-3, 2026-11-11 and 12: the user's 720p
  descale of a 24-minute animated episode, 365 shots, to 1080p on the whole card) ran out of
  memory in their calibration, a window of 167 latents (Allocator, 2026-11-12); under the
  segments that window ran, a cut of 1,771 frames holding it upscaled in 22.2 min at the
  defaults (impl-box-4). Run with
  `--window 120` (3 shots in two windows each, none swapped, both passes untiled), it took
  7 h 12 min, 1.6% over its estimate, the VAE 84% of the GPU's time, every step under its
  plan. The user's eyes on it, beside the disc's own 1080p (an upscale of the same 720p
  master), on 2026-11-15: sharper and cleaner than the disc's, the lines, text and focus
  better, but ghosts on moving parts, faint vertical lines across a cloudy sky, noise added
  everywhere, most in dark scenes, and a canvas-like texture on flat hair and skin. The study
  of a latent's frames followed ([Each frame on its own](#each-frame-on-its-own---quality-deghost)),
  and the same episode at `deghost`, on 2026-11-22: one of the cleanest outputs of its series
  so far.
  Under WSL2, measured on 2026-11-11 (impl-wsl2-1: the RTX 5090 with the user's desktop on it,
  the same jobs, the sizes emulated by the same ballast with room kept for the desktop's
  growth, and the whole card): every run held itself (the lending driver's two warnings, torch
  at the free memory less 0.5 GiB). 1080p ran at every size from 8 to 32 GB, 8 GB's with the
  decoder's tail a frame at a time (6.69 GiB free, windows of 7 latents, 36 blocks swapped,
  9.4 min); 4K at 24 GB (3.5 GiB kept for the desktop, 6.5 not fitting beside it) and 32 GB,
  and on a 16 GB emulation that the desktop's shrinking left 16.25 GiB free, 1.56 over a 16 GB
  card's; 4K at 12 GB is refused, its smallest plan taking 14.33 GiB of the 10.69 free, naming
  `--resolution 1776`. Every encode and DiT window ran under its plan, every decode at it to
  the hundredth but two with tiles of 960 px, 3 to 14 MiB over it (16.20 and 17.20 GiB
  measured, two decimals kept, against 16.19 and 17.19 planned), inside the decode's reserve
  of 3.1 to 3.4 GiB. A held plan is smaller than an unheld one at a size, for the reserve it
  plans each step with: at 16 GB, 1080p in windows of 13 latents with 26 blocks swapped, where
  Linux's driver headless ran 23 latents with 32, the free memory 0.13 GiB apart. The checks
  re-held twice, each at the first check after the load, the memory outside torch's allocator
  0.62 and 0.64 GiB up; nothing else stopped or slowed a run. The desktop's share moved both
  ways: from 5.4 to 7.4 GiB over the first three runs, then 3.2 from the fourth on, given up
  while a 4K run brought the card within 4 to 6 GiB of full (the cause not isolated). Its
  growth in a 4K decode on the whole card took the room kept for it 0.48 GiB under the
  emulation's floor, 5.77 GiB still free, and the emulation ended the run; run again with the
  desktop at 3.2 GiB, it passed. Measured on 2026-11-15 (impl-wsl2-2, the desktop at 3.1 to
  4.5 GiB): 4K on a 16 GB card exactly is refused, 14.33 GiB needed and 14.18 counted on of
  the 14.68 free, so that under WSL2 too 4K at the defaults takes a card over 16 GB; the
  whole card with no room kept ran 4K and 1080p, the hold's margin alone between the run and
  the desktop (0.69 to 1.13 GiB free at the least), nothing held again; and in bytes, the
  960-px decodes are 5.00 MiB over their plan, every other side under (Memory planner,
  decided and built that day). int8 at every size on both drivers: Weights.
  At `deghost`, and at `standard` again, on main's code of 2026-11-22 (2026-11-24 to 25, the
  same jobs: impl-box-14 headless, from 8 to 48 GB at 1080p and 16 to 48 at 4K; impl-wsl2-11
  beside the desktop, from 8 to 32 GB at 1080p and 16 to 32 at 4K): every job ran but
  `standard` at 4K on 16 GB beside the desktop, refused at its start 0.15 GiB short as on
  2026-11-15 (14.68 GiB free), where `deghost` ran with 12 blocks swapped. `standard`'s plans
  and peaks were those of impl-box-4 and impl-wsl2-1 within 0.03 GiB where the free memory was
  the same, and every DiT window was within 0.08 GiB of its plan, never over, at both levels.
  Every other step was at or under its plan but `deghost`'s VAE units that follow a frame's
  window, which logged peaks over theirs on 8 to 16 GB (5.70 GiB against 5.02 and 4.73 at
  8 GB, 1080p): the DiT's weights, their reading begun before the change of phase took the
  DiT off the card. The units read in their own phase allocated 2.10 GiB to encode and 2.38
  to decode there. Decided and built on 2026-11-25 (impl-levels-1): a unit's peak is read from
  its phase entered; whether `deghost`'s VAE plans are high is judged once its units are read
  so. Over these short jobs, the load and the calibration in both, `deghost` took 1.49 to 1.80
  times `standard`'s time on the 96 GB card (its units 1.67 to 2.11) and 1.34 to 1.57 at 1080p
  and 1.42 to 1.44 at 4K on the RTX 5090; on the 96 GB card its DiT took the same time a frame
  whatever the blocks swapped, 0.500 to 0.505 s at 1080p from 0 to 25 and 1.902 to 1.905 at 4K
  from 0 to 10. Read so on 2026-12-01 (impl-box-16, the block's code, the four jobs headless at
  1080p on 16, 12 and 8 GB and at 4K on 16, at `deghost`, `standard` and `maximum`): at
  `standard` and `maximum` each decode peaked at its plan to the hundredth, each encode at
  0.92 to 0.97 of it and each window at 0.988 to 0.995, the same at both levels and as
  impl-box-14's; at `deghost` each VAE unit peaked at 0.35 to 0.50 of its plan, as much after
  a frame's window as after another VAE unit, its windows at 0.995 to 1.000 (Each frame on its
  own, its VAE plan, decided that day). The least free memory on the emulated card, by its
  own reading: 0.008 to 0.057 GiB at `standard` and `maximum`, 0.055 to 0.657 at `deghost`.
  Each unit took 0.97 to 1.06 times its estimate, and `maximum`'s 3.86 to 3.94 times
  `standard`'s. With a frame alone's tiles by one frame's figures (impl-box-18, 2026-12-02,
  the same jobs at `deghost` on cards of 8 to 48 GB at 1080p and 16 to 48 GB at 4K), each unit
  peaked at or under its phase's plan, a frame alone's encode at 0.27 to 0.92 of it and its decode
  at 0.36 to 0.99, the least free memory 0.02 to 0.66 GiB. Capped at 1280 and 832 px (impl-wsl2-15,
  2026-12-05, the RTX 5090 beside its desktop, emulated cards of 8 to 24 GB at 1080p and 16 and 24
  GB at 4K), each unit under its phase's plan, a frame alone's encode at 0.27 to 0.99 of it and its
  decode at 0.29 to 0.99. On the 96 GB card (impl-box-20, the night of 2026-12-07/08, cards of 8 to
  48 GB at 1080p and 16 to 48 GB at 4K), each unit at or under its phase's plan, a frame alone's
  encode at 0.21 to 0.92 of it and its decode at 0.15 to 0.99, the least free memory 0.003 to 0.66
  GiB.
- **`torch.compile` on the 96 GB card** (see [Memory planner](#memory-planner)). The study ran
  on an RTX 5090 alone: the 96 GB card died before its part
  ([compile.md](research/docs/compile.md)). Left for it:
  - the VAE untiled at 1080p and on 4K's 1536 to 2048-px tiles: which tiles a compiled VAE
    may take on 48 to 96 GB cards. Measured on 2026-11-11, the range widened to 2,048 px
    (Memory planner, the shapes measured compiled); the 1080p decode untiled measured on one
    clip, decided and built (2026-11-12), and checked in a job on 2026-11-15 (impl-box-5: the
    planner's own compiled plan on the whole card, 54.99 GiB planned, 51.19 allocated);
  - the DiT above 22 latents and in long windows (76 and more), under SDPA, the one kernel
    since 2026-11-08: whether its compile pays on large cards, and what the jump at 20
    latents is. Measured on 2026-11-12 (Memory planner): 14 to 18% a step, the jump gone,
    each length compiled anew; not in v0.1.0;
  - the convolutions in the graph: 21–23% faster at 768-px tiles, but a first call 1.4 to
    1.6 times plain's peak, its cause not isolated. Measured on that card, by tile and for
    the first call and the next (the user, 2026-10-24: the planner is seedvr2x's own, no
    blind spot in it): its speed against the convolutions left out, and its peaks, so that
    the planner can weigh it against its other ways of making room in the VAE's passes
    (the DiT's weights off the GPU, smaller tiles). Then it is built into the planner, made
    an option, or left out, on those figures. Measured on 2026-11-11 (impl-box-2: a 4K
    clip's passes in tiles of 768 to 2,048 px, a fresh process each) and left out that day:
    8 to 15% faster again than the convolutions left out, but the decode's peak grows with
    the tile, 1.12 times plain at 768 px, 1.26 at 1,024 and 1.42 at 1,536, its first call
    1.55 to 1.94, out of memory at 2,048 on the 96 GB card, and its compile 2 to 2.5 times
    as long; the shipped way peaks 1.06 to 1.11 times plain at every tile, its first call
    no higher, about a fifth faster than plain;
  - the recompile limits at the larger shapes (PROVISIONAL): 671 compilations at 4K's
    2,048-px tiles, a 5-frame shot's 120 among them, under the 1,024 per code object
    (impl-box-2); the 3 graphs a compiled 1080p job meets after its warm-up, found on
    2026-11-12 (the untiled encode's layout, Memory planner), the warm-up's fix built on
    2026-11-13, and checked on 2026-11-15: no graph after a compiled 1080p job's warm-up.
  Other window layouts were modelled on the 12 cut lists: none pays more than the balanced
  windows, and none has fewer lengths.
- **The nodes' versions on the GPU** (see [Repository and apps](#repository-and-apps), the
  nodes' install). The library at its floors (diffusers 0.39.0, and torch 2.10.0 since
  2026-12-14, the registry's entry: unmeasured on a card), as
  ComfyUI's environments run it, against the references, made in the command line's
  environment (diffusers 0.40.0, torch 2.14.1): the same bits, or how close. Only the CPU
  suites ran there (impl-nodes-8, 2026-11-13). Before the nodes' publication, with v0.1.0,
  which lists the versions tested.
  Measured on 2026-11-15 (impl-wsl2-2, the RTX 5090, milestone 1's 7b and
  sharp cases at 720): torch 2.12.1 and torchvision 0.27.1, with the CUDA libraries they
  bring (cuDNN 9.20 against 9.24 among them, not isolated), move every frame against 2.14.1's,
  PSNR-Y 58.53 dB on average and 56.00 at the worst frame (7b), 56.82 and 53.28 (sharp),
  where two seeds are 37 to 43 dB apart (Weights); diffusers from 0.39.0 to 0.42.1,
  huggingface_hub, numpy, Pillow, einops and safetensors, at the floors and at the versions
  of the ComfyUI instance made for seedvr2x's tests, move none. So a ComfyUI on another torch
  gets the same upscale, not the references' bits; the regression stays the command line's
  environment's. The upscale took the same time under both within a second; the start before
  the first pass took 52 to 60 s more under 2.14.1's, both environments on a Windows drive
  under WSL2, no line of the log inside it (not isolated).
- **The nodes' VIDEO path on the GPU** (see [Repository and apps](#repository-and-apps), the nodes'
  VIDEO path, built on the CPU on 2026-11-13). Measured on the night of 2026-12-09/10 (impl-box-21
  on the 96 GB card, impl-wsl2-17 on the RTX 5090 natively and under WSL2, on impl-nodes-9's code),
  every test passing:
  - Upscale Video's file, 10 frames to 720p in two shots, holding the planes of `clip.upscale` on
    the card bit for bit, at standard, maximum and deghost, in the node's own plan on an FFV1 source
    and in 512-px tiles on an x264 one, natively under torch's own allocator and cudaMallocAsync
    alike;
  - `yuv.to_rgb` on the card the CPU's to the bit for every planar format in each range it reads
    (CUDA divides by a number from the host as a product with its reciprocal; that product, emulated
    on the CPU, put 225 of 252 cases one code off, so every division of `to_rgb` and `master_planes`
    is by a tensor on the frames' device since, impl-nodes-9);
  - the source frame's conversion on the card, in no plan: 0.093 to 0.094 GiB above its planes at
    1080p and 0.374 at 4K, 0.070 and 0.281 beside the output, whatever its format and on both cards;
  - the models kept between runs, loaded from the real weights and placed in turn for the whole card
    and for 24 blocks swapped: a picture's bits those of models loaded for each plan, and after each
    release nothing of theirs found on the card and its allocated memory back within 64 MiB;
  - Cuts' probabilities on the frames the nodes decode (PyAV, `yuv.to_rgb` on the card) against the
    command line's (ffmpeg, zscale), on the 96 GB card, over two short clips of earlier nights (115
    and 48 frames) and two passages of a live-action source (4,317 and 4,321 frames): the same cuts
    at 0.3 and the same possible cuts on all four, the largest difference 0.031, the two decoders'
    (inferred);
  - at deghost in the nodes (the 96 GB card, 48 frames to 1080p, cards of 24, 16 and 12 GiB
    emulated), where the plan moves weights: a frame took 1.56 to 1.65 s against 1.34 on the whole
    card, 17 to 24% longer, most of it each frame's change of phase into its window (0.18 to
    0.28 s), each pass's own work within 5% of the whole card's;
  - the bar's first rates at deghost, a picture's, 1.4 to 1.5 times the run's for the encode and the
    decode, kept (decided on 2026-12-10): they price the run until its first frame is made, the bar
    taking the frames' own rates from then on, the first frame's warm-up among them (just after it
    the encode's 2.7 to 3.9 times the run's, the window's 1.6 to 2.0), by the end the window's and
    the decode's within 2.1% of the run's and the encode's 10 to 13% over;
  - left: the file's bytes a pixel on real content (4.8 counted).
- **A detail scale, not in v1.** The user proposed a "detail recreation" scale for the
  over-rendering at 4K. With the sharp 7B the eyes' main complaint, invented skin texture, is
  gone, and what remains goes both ways with the content: the 7B's sharper thin cel lines, the
  sharp's fused gradient colours and its clouds from a compressed input. A global strength
  would mend one case by harming another, and the global blend measured
  (A · split + (1 − A) · input lightness) washes lines out to the eyes. Should users need one,
  the candidate is a strength that keeps the model's lines and tames its isotropic invented
  texture, measured on the colour study's runs
  ([colour.md](research/docs/colour.md#step-6-the-sharp-7b-for-the-eyes)).
