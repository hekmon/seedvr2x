# seedvr2x

**Upscale whole films and episodes with [SeedVR2](https://github.com/ByteDance-Seed/SeedVR), in
one command.**

SeedVR2 is ByteDance Seed's one-step diffusion model for video restoration. Its original code
restores a video in one pass, every frame held in the GPU's memory at once: an 80 GB card holds
about 4 seconds at 720p, and a film runs two hours.

seedvr2x is a runtime built around SeedVR2 for long videos: it finds the shots, sizes the work
to the GPU it is given, and runs for days if it must, stopping and resuming where it left off.
It gives back a lossless master, or a finished file with the source's audio and subtitles.

![The same square of a frame: the 960×540 input, then seedvr2x's 1920×1080 output](apps/seedvr2x/images/before-after.png)

<sub>A frame of [Sol Levante](https://opencontent.netflix.com/) (Netflix and Production I.G,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): its master downscaled to 960×540 and
compressed (left), then upscaled to 1080p by seedvr2x at `--quality maximum` (right), the same
square of each enlarged. [The manual](apps/seedvr2x/MANUAL.md#an-example-sol-levante) sets it
beside the original and the other levels.</sub>

## Why seedvr2x

- **It fits your GPU without tuning.** A planner sizes the work from the memory free on the
  card: how many frames the model takes at once, how much of the model waits in system memory,
  how the picture is tiled. Each run prints its plan, a line per choice with its reason and the
  option that changes it.
- **Every frame at the model's best, on demand.** The model packs frames 4 at a time and
  initially rebuilds 3 of every 4 softer, only the last at its best. `--quality maximum`, the
  picture above, runs each shot 4 times, shifted a frame each time, and takes every frame from
  the run that rebuilds it best, in four times the GPU time. `--quality enhanced` takes 1 frame
  in 2 from its best run and the others from the next best, in twice the time.
- **Against ghosts in fast animation.** Where every frame is a new drawing, the model blends the
  drawings it packs together, and lines show twice. `--quality deghost` upscales each frame on its
  own, from one noise for the whole shot, at about twice `standard`'s time. A level can be given
  shot by shot in the cut list, `deghost` for the fast scenes alone and `maximum` for the rest,
  in one job.
- **It stops and resumes.** Every piece of work is saved as it is made. Stop it, or let
  `--until 07:30` stop it before morning: the same command resumes, and the result is the
  uninterrupted run's, bit for bit.
- **Processed shot by shot:**
  - When a cut falls inside what the model upscales at once, the model carries the end of one
    shot into the start of the next: up to 12% of the last frame before the cut shows through
    the first after it, and up to 17 frames come out worse. seedvr2x finds the cuts itself and
    upscales each shot on its own, so that no shot bleeds into another.
  - A long shot is too much for the GPU's memory at once, so it runs in overlapping windows,
    and where two windows meet, the picture flickers, even where nothing moves. seedvr2x blends
    the windows in the model's latent space, the compressed form the model works in, before the
    frames are rebuilt. Blended in pixel space, on the finished frames, as a temporal overlap
    does, the flicker drops by two thirds at best and the picture softens; blended in latent
    space, it drops by 80% and nothing softens.
- **The source's colours, the model's detail.** The model shifts colours. seedvr2x's own
  correction takes the colour back from the source and keeps the model's detail, with less
  colour error than a LAB correction, from fine detail to broad areas, and less flicker.
- **Lossless, then your way.** A 10-bit FFV1 master, tagged so that it looks like its source in
  any player, every frame checksummed. Compress it with your own encoder's command, during the
  run or after.
- **Built on measurement.** Its defaults are measured, and the measurements are published in
  [research/](research/) with the scripts that made them: memory, speed, quality, colour.

## Try it

On Linux (WSL2 included) or Windows, with an NVIDIA GPU (one per job), ffmpeg 7.1 or later and
[uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/hekmon/seedvr2x.git
cd seedvr2x/apps/seedvr2x
uv sync
uv run seedvr2x film.mkv -o film.1080p.mkv
```

The first run downloads the model files (17 GB). Nothing else to build or install: the attention
is PyTorch's own SDPA, which runs the DiT as fast as the other kernels measured, attention being 4
to 9% of the DiT's time at SeedVR2's window lengths ([attention.md](research/docs/attention.md)).
Each run prints its plan, then the time left. A still picture goes through the same command:

```
uv run seedvr2x photo.jpg --resolution 2160 -o photo.2160p.png
```

**→ [The seedvr2x README](apps/seedvr2x/README.md)** has the rest: what ffmpeg needs, the two
workflows, the options that matter and the model files. The [manual](apps/seedvr2x/MANUAL.md)
explains every detail, for SeedVR2 users coming from numz's CLI too.

**In ComfyUI,** seedvr2x's nodes upscale a picture, a batch or a video on the same library, its
planner and its model files, with the plan said in ComfyUI's console: [their
README](apps/comfyui/README.md) says how to install them.

## Model files

seedvr2x downloads its own model files from Hugging Face,
[hekmon/seedvr2x](https://huggingface.co/hekmon/seedvr2x), and checks each against its published
SHA-256. They are unofficial conversions, each made from its original (ByteDance's float32
weights, TransNetV2's TensorFlow ones) by a script of [models/](models/) that pins its inputs
and checks its output. Version 0.1.0 runs the float16 files, by default the sharp 7B,
ByteDance's sharper version of the model, and the 7Bs in int8 and in the dynamic GGUF, 4.8 GB
(`--dit-model`): the closest 4 GB file to float16 ([VALIDATION.md](models/VALIDATION.md)), for
the smaller cards.

The same 7Bs come in smaller files (int8, fp8, GGUF, NVFP4), each made to lose as little as
possible:

- **Only the 288 block matrices are quantized,** 99% of the weights. The other 840 tensors
  (biases, norms, modulation tables and the 6 matrices outside the blocks) stay in 16 bits.
- **A method per format, measured weight by weight:** fp8 with a scale per tensor, int8 rotated
  before it is rounded, NVFP4's scales searched block by block for the least error, and the
  4.8 GB GGUF a precision per matrix, weighted by the model's own activations on anime, cel,
  live action and dark scenes.
- **Measured, not assumed:** where another repository publishes a file of the same kind,
  seedvr2x's is as close to the originals or closer, and the int8 file's output is closer to the
  float16 model's than a second float16 run with another seed, at 1080p and 4K: 55.5 dB of
  PSNR-Y against 40.4 at 1080p, 56.0 against 42.5 at 4K. The
  [model card](https://huggingface.co/hekmon/seedvr2x) measures every file.
- **Read by seedvr2x's own code:** the GGUF files are dequantised on the card, matrix by matrix
  just before each multiply, in float32, equal bit for bit to llama.cpp's own (its `gguf`
  package) on all 288 block matrices.

## Roadmap

- **In development: version 0.1.0,** on Linux and Windows, one GPU per job, a card with its own
  memory:
  - **The `seedvr2x` command** for long videos and for still pictures
    (`uv run seedvr2x photo.png --resolution 2160 -o photo.2160p.png`), through the same
    models, tiling and colour correction.
  - **A quality against ghosts,** `--quality deghost`: each frame upscaled on its own, from
    one noise for the whole shot, so that the drawings of fast animation stay apart rather
    than blend into ghosts.
  - **ComfyUI nodes,** built on the same library, for ComfyUI's own workflows: pictures, and
    videos written to a file shot by shot, installed from ComfyUI's registry.
  - **An image server:** pictures over HTTP, the models loaded once and kept on the GPU, in a
    container.
  - **The 7B in smaller files,** for smaller cards: int8, 8.3 GB, and the dynamic GGUF, 4.8 GB,
    instead of the float16's 16.5, less of it held in the computer's memory and moved to the
    card. Options, never the default: where float16 is short, the plan names them.
  - **seedvr2x on its own:** its output was numz's CLI's bit for bit on 2026-11-04, the proof
    that it runs the same model. Since then seedvr2x's own outputs are its reference, and the
    model code changes wherever a measurement shows a gain.
- **Next, after 0.1.0:**
  - **Version 0.2.0, macOS and every model file:** the `seedvr2x` command and the nodes on
    macOS (Apple's M chips); and the 7B's other smaller files, already published: fp8, NVFP4
    and the other GGUF types, 4.8 to 8.8 GB instead of 16.5.
- **Later:**
  - **Several GPUs for one job,** one process per card, each taking its own shots.
  - **HDR sources,** their HDR10 metadata carried to the output.
  - **NVIDIA's machines whose CPU and GPU share one memory,** as a Mac's do: the DGX Spark and
    the RTX Spark PCs.

## In this repository

| Where | What |
|---|---|
| [apps/seedvr2x/](apps/seedvr2x/) | The `seedvr2x` command, for videos and pictures, its [README](apps/seedvr2x/README.md) and [manual](apps/seedvr2x/MANUAL.md) |
| [apps/imgserver/](apps/imgserver/) | The image server: pictures over HTTP, the models kept on the GPU, in a container; its [README](apps/imgserver/README.md) |
| [apps/comfyui/](apps/comfyui/) | seedvr2x's ComfyUI nodes, their example workflows and their [README](apps/comfyui/README.md); the repository's root files make it a ComfyUI custom node |
| [core/](core/) | The library the apps assemble: SeedVR2's model and each step of an upscale |
| [models/](models/) | The scripts that make the model files |
| [research/](research/) | The measurements behind every decision, with the scripts that made them |
| [DESIGN.md](DESIGN.md), [AGENTS.md](AGENTS.md) | The specification, and how to work on the code |
| [upstream/](upstream/) | numz's and ByteDance's code at pinned commits, as submodules, for the vendored code's checks and the research: `git clone --recurse-submodules` |

## Credits

seedvr2x stands on others' work:

- **[SeedVR2](https://github.com/ByteDance-Seed/SeedVR)**, by ByteDance Seed: the model, its
  weights and its code (Apache-2.0), which seedvr2x runs.
- **[ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)**, by
  numz and its contributors (Apache-2.0): seedvr2x runs its code. The model layer is numz's copy
  of ByteDance's, taken at commit `4490bd1` and changed where seedvr2x needs it, each change
  marked; seedvr2x's VAE passes and its VAE tiling are adapted from numz's. It was also the
  reference all of seedvr2x's measurements started from.
- **[TransNetV2](https://github.com/soCzech/TransNetV2)**, by Tomáš Souček and Jakub Lokoč: the
  shot detector's model and weights (MIT).
- **[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)**, by Comfy Org: the layouts and
  the rotation of the int8, fp8 and NVFP4 files, and the arithmetic of seedvr2x's int8 linear
  (Apache-2.0).
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, by the ggml authors: the quantizer and
  the importance-matrix method of the GGUF files, and the format and arithmetic of seedvr2x's
  GGUF reader and dequantisation, written anew from them (MIT).
- **[StableSR](https://github.com/IceClear/StableSR)**: the wavelet method behind seedvr2x's
  colour correction, written anew from the method.
- **[Sol Levante](https://opencontent.netflix.com/#h.yk08awhc210g)**, by Netflix and Production I.G: the frames
  of the picture above ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **In the research scripts:** [DISTS](https://github.com/dingkeyan93/DISTS), by Keyan Ding
  (MIT), and [PySceneDetect](https://github.com/Breakthrough/PySceneDetect), by Brandon
  Castellano (BSD 3-Clause).
- **And what it runs on:** [PyTorch](https://pytorch.org), [FFmpeg](https://ffmpeg.org) with
  [zimg](https://github.com/sekrit-twc/zimg),
  [huggingface_hub](https://github.com/huggingface/huggingface_hub) and
  [uv](https://docs.astral.sh/uv/).

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE), [core/NOTICE](core/NOTICE) and
[apps/seedvr2x/NOTICE](apps/seedvr2x/NOTICE) say what each included work is and its licence. The
submodules in [upstream/](upstream/) keep their own licences, and the model files their own card
and notices.
