# seedvr2x's ComfyUI nodes

[ComfyUI](https://github.com/Comfy-Org/ComfyUI) nodes that run
[SeedVR2](https://github.com/ByteDance-Seed/SeedVR) with seedvr2x's own model files, loaders and
memory planner: a picture, a batch of pictures or a video upscaled shot by shot on the card you
have, with the plan said in ComfyUI's console and a refusal, where one is due, before any model
loads.

> **A video is read from its file, a shot at a time.** seedvr2x Upscale Video takes a `VIDEO`
> (Load Video's, Trim Video's or Crop Video's) and gives a `VIDEO`: it reads the source from its
> file shot by shot, never whole, and writes the result as it comes to a lossless file of its own
> in ComfyUI's temp folder, so a video of any length runs in a few GiB of RAM (the plan says the
> figure in the console). A `VIDEO` made of frames in ComfyUI's memory (Create Video's) is taken
> whole, as frames. What a long run needs beyond that is [the command
> line](../seedvr2x/README.md)'s, beside the nodes in `apps/seedvr2x`: it resumes after a stop
> (a run stopped part way here starts over), stops at a time of day (`--until`), reads the source
> itself (its frame rate and missing frames checked, its other streams remuxed by ffmpeg, a cover
> picture attached), runs your command on each segment (`--segment-cmd`) and keeps lossless
> masters.

> **Not published yet.** The nodes are built and tested against ComfyUI v0.44.0 (their video path
> against v0.45.3) and are installed by hand, as below; they are published in ComfyUI's registry
> with version 0.1.0, for ComfyUI 0.48.2 and later ([DESIGN.md](../../DESIGN.md)). Both ways in,
> the registry's archive and the whole repository, import with no error and register the seven
> nodes in ComfyUI 0.45.4 and 0.48.2.

## The nodes

- **seedvr2x Models** chooses the model file by name, with its size and its error per weight, as the
  [model card](../../models/hf/README.md) gives it (how far its stored weights are from ByteDance's
  original, the median over the 7B's 288 large matrices): `Sharp 7B, float16 (16.5 GB, 0.02%)` (the
  default), `Sharp 7B, int8 (8.3 GB, 0.86%)`, `Sharp 7B, dynamic GGUF (4.8 GB, 7.55%)`, and the
  regular 7B in each. It downloads what Hugging Face's cache lacks of the model file, the VAE and
  the shot detector's file (for seedvr2x Cuts) when it runs, once ([Model files](#model-files)), and
  says on the node the file chosen and whether it is kept in RAM. It also chooses whether the model
  stays in RAM between runs: `auto`, `on` or `off` ([Memory](#memory)). Its optional input `model
  folder`, unconnected by default, reads the files from a folder you give instead of the cache.
  It reads no weights into memory: the upscale nodes and seedvr2x Cuts read the files when they
  run.
- **seedvr2x Cuts** finds where a clip changes scene ([Cuts and shots](#cuts-and-shots)): it takes
  the `VIDEO` (the same that goes to Upscale Video) and the output of seedvr2x Models (which
  provides the shot detector's file), and gives the cut list that Upscale Video takes; ComfyUI's
  Preview as Text node (PreviewAny) wired to its output shows the list, a line a cut with its time
  and its frame, and ComfyUI's console says each cut's probability and the possible cuts.
- **seedvr2x Upscale Image** upscales each picture of a batch on its own, to the output's short
  side given by `resolution` (1080 by default).
- **seedvr2x Upscale Video** upscales a `VIDEO` shot by shot, each shot in sliding windows of the
  model, no window crossing a cut, and gives the upscaled `VIDEO` ([The video](#the-video)).
- **seedvr2x Tile**, **seedvr2x Blocks Swapped** and **seedvr2x Window Length**, in the node
  library's `seedvr2x/plan settings`, set one of the plan's numbers yourself
  ([Setting a value yourself](#setting-a-value-yourself)). The other four are in `seedvr2x`.

Upscale Image takes `images` first, then `models`, and gives `images`; Upscale Video takes `video`
first, then `models`, and gives `video`. The settings are widgets, each at its default:

| Widget | Default | Notes |
| --- | --- | --- |
| resolution | `1080` | The output's short side, in pixels. |
| quality (Upscale Video only) | `standard` | How many times the model runs over each shot: `standard` once, `enhanced` twice, `maximum` four times, each run starting a frame or two further into the shot, each frame kept from the run that rebuilds it best. At `standard` one frame in four comes out closer to the original than the three before it, and looks sharper: edges that pulse ([below](#edges-that-pulse-at-standard)); `maximum` takes every frame from a run where it is rebuilt closest to the original. Sharper lines and less flicker where there is motion, little change on a still shot; 2 or 4 times as long as `standard`, and the memory of the longest run's windows. `deghost` upscales each frame on its own, so that fast scenes of an animation don't ghost, at about twice `standard`'s time ([below](#deghost-each-frame-on-its-own)). A picture is one frame, so Upscale Image has no quality. |
| colour correction | on (`split`) | On, `split`, keeps the input's overall colours and brightness with the model's fine detail; off, `none`, leaves the model's own colours, which can drift. |
| seed | `42` | ComfyUI's seed with its control after generate, `fixed`. Any whole number is taken: outside 0 to 4,293,967,295, it is taken modulo 4,293,967,296, and the plan in the console says the seed used. |
| plan only | off | Make the plan, say it in the console, and stop: the model's weights are not read into memory (seedvr2x Models finds the files; the upscale node reads them when it runs, after its plan), ComfyUI's loaded models stay, and the nodes after its output do not run. |

### Edges that pulse at `standard`

The model's VAE packs a shot's frames 4 into one latent, the unit the model works on, and
rebuilds the last frame of each 4 closest to the original: on all 8 clips measured by VMAF and
LPIPS, and 0.8 to 5.0 dB of PSNR above the group's second frame on 7 of them. So at `standard`
one frame in four comes out closer to the original than the three before it, and looks sharper:
played, the edges pulse, most on line art, dark scenes and motion. Stepping a dark animation frame
by frame at `standard` shows its edges sharper and lighter every 4th frame. `maximum` runs the
shot 4 times, each run from a frame further in, and takes every frame from a run where it is
rebuilt closest to the original, at 4 times the GPU time. `enhanced` runs it twice, at twice the
time. The command line's [manual](../seedvr2x/MANUAL.md#several-runs-of-a-shot---quality) shows
the levels side by side.

### `deghost`: each frame on its own

The same packing blends drawings: where every frame of an animation is a new drawing, at
`standard` a group's first frame carried about a quarter of the later frames' lines, a ghost
that `maximum` lessens and the eyes still saw played. `deghost` upscales each frame on its own,
in a latent of its own, every frame of a shot from the shot's noise, so that no drawing is
blended with another:

- **When:** for animation whose fast scenes still ghost at `maximum`. Try a short clip at
  `maximum` first, and keep it where the picture is clean.
- **What it costs:** about twice `standard`'s time over an episode, measured on the command
  line, and a frame's memory; the plan in the console is a frame's. The nodes make each frame's
  three passes (encode, model, decode) before the next frame's, where the command line makes a
  shot's encodes, then its windows, then its decodes: where the plan swaps the model's blocks or
  sends the VAE off the card, the weights move three times a frame, and a frame took 17 to 24%
  longer than on the whole card (1080p, cards of 12 to 24 GiB emulated on a 96 GB card).
- **Its tiles:** a frame's encode and decode take tiles of at most 1280 and 832 pixels, within
  about 6% of the fastest sizes measured, where the largest tiles and the whole frame ran
  slower ([seedvr2x Tile](#setting-a-value-yourself)'s tooltip says so too).
- **What it may change:** fine details that stay still, such as small text, may change from frame
  to frame, each frame being redrawn alone. No eyes judged it on live action, where its measures
  are mixed.
- **The window length** has no meaning there: a `window length` connected at `deghost` is refused
  before anything loads.

The command line's [manual](../seedvr2x/MANUAL.md#animation) has the guidance for animation, step
by step, and what each level does to it. The command line's `--deband`, for a source whose
gradients come out in terraces, has no node.

The quality is the whole video's: the command line's cut list marks a level shot by shot, `deghost`
for the fast scenes that ghost and another level for the rest, which the nodes' cut list doesn't
([the manual](../seedvr2x/MANUAL.md#a-level-per-shot-marked-in-the-cut-list)). Neither chooses a
shot's level by itself: which shots ghost is for your eyes, on short clips.

There is no attention widget. seedvr2x runs PyTorch's own SDPA, which ComfyUI's PyTorch has, with
nothing to install. At SeedVR2's window lengths attention is 4 to 9% of the DiT's time, so no
kernel can make the DiT faster than that share: measured, SDPA, FlashAttention 2, SageAttention 2
and SageAttention 3 ran it in the same time within 1.5%, and SageAttention took up to 3 GiB more
([attention.md](../../research/docs/attention.md)). On seedvr2x's lean attention FlashAttention 2
took the same memory as SDPA to the MiB, and no less time
([small-cards.md](../../research/docs/small-cards.md#flashattention-2-against-the-lean-sdpa)).

The numbers the plan makes are optional inputs: [Setting a value yourself](#setting-a-value-yourself).

Each upscale node makes its plan at run time, where the input's size and the card are known, and
says it whole in ComfyUI's console; the node itself shows two short lines, where the run is and
its time ([While it runs](#while-it-runs)). The nodes have no text output: the plan and the cuts are
read in the console. The plan is made for the card as it would be without ComfyUI's own models.

## The video

seedvr2x Upscale Video takes a `VIDEO` and gives a `VIDEO`, and has no input or output of frames.

- **From a file** (Load Video, and Trim Video or Crop Video after it), the video is read from its
  file shot by shot, never whole, and its frames are converted as seedvr2x's command line converts
  them (its guess of the colour matrix for an untagged video, its exact range, its chroma
  siting). Trim Video's start and duration are honoured, and so is Crop Video's crop.
- **From frames in memory** (Create Video's output), the video is taken whole, as frames, and the
  plan counts them in the RAM it needs. To upscale a generation's frames, send them through
  Create Video; to get frames out of the result, send it through Get Video Components.
- **The result** is written shot by shot, as it comes, to a lossless file of its own in ComfyUI's
  temp folder: FFV1 in Matroska, 16 bits a channel (4:4:4 YCbCr, tagged BT.709, limited range), with
  the source's audio and subtitles copied packet for packet and seedvr2x's record in its tags (the
  video stream's, as the command line's masters carry it, and the file's own). The `VIDEO` the node
  gives is that file. A trimmed video's audio and subtitles are copied packet for packet, so they
  may start and end up to a packet beyond the trim.
- **The file stays in the temp folder**, one file a run, until ComfyUI empties that folder, which
  it does when it starts and when it closes. At 4K it is large: lossless 16-bit frames take
  gigabytes a minute, so keep room there for a long video. A run stopped part way starts over.

Save Video, wired after Upscale Video, does one of two things with that file, by the format you
choose:

- **Format `mkv`, codec `auto`** copies the streams packet for packet into an `.mkv` in ComfyUI's
  output folder: nothing is decoded or encoded, so the video stays lossless (16 bits a channel,
  FFV1), with its audio and subtitles. The copy keeps the file's own tags, seedvr2x's record among
  them, and adds ComfyUI's (the prompt and the workflow); the video stream's tags are not copied
  (PyAV, which ComfyUI copies with, drops a stream's tags on a copy: measured with PyAV 19.0.2).
  The clip example saves this way.
- **Format `auto` or `mp4`** (and the other formats and codecs) encodes the video again, a frame
  at a time, to H.264 by default (8 or 10 bits, at CRF 18 unless you choose another), which is
  lossy and much smaller; it keeps one audio track, encoded to AAC, and no subtitles. It writes
  the file's own tags, seedvr2x's record among them, and ComfyUI's.

## Cuts and shots

The model works on a stretch of frames at once, in windows that overlap, and a window that holds a
cut blends the two scenes. So Upscale Video takes the clip's **cut list** from seedvr2x Cuts and
upscales each shot of it on its own: no window crosses a cut. The `cuts` input is optional but
recommended: unwired, the clip is upscaled as one shot (the console says so), and a clip with cuts
would have frames mixed across them. The list is a fact of the clip (the same video goes to Cuts and
to Upscale Video), not a setting, and the plan is made once for the clip, the longest shot's
windows deciding it. Each shot is seeded as the command line seeds a shot: the `seed` plus the
shot's first frame, counted from 0. The plan names the shots one by one: where each is, and its
windows.

seedvr2x Cuts runs seedvr2x's shot detector, TransNetV2 (a file of about 30 MB), on the clip's
frames, a few at a time as they are read from its file, each shrunk to its small input in torch,
with no ffmpeg. The file is seedvr2x Models': Models
fetches it into Hugging Face's cache with the other files or, with a `model folder`, reads it from
the folder alone, under the name `transnetv2.safetensors`: a folder without it is refused by Cuts
when it runs, which says where to get the file (nothing is downloaded and the cache is not read
when a folder is given). Cuts takes Models' output, so a clip that needs cuts wires Models into
both. The detector runs on the card ComfyUI uses while the node runs, and frees its memory after.
Its cuts matched the command line's, which reads the frames through ffmpeg: on two short clips and
two passages of a live-action source (4,317 and 4,321 frames), the same cuts at 0.3 and the same
possible cuts, the probabilities 0.031 apart at most.
`threshold` is how sure the detector must be that a frame starts a new shot: 0.3 by default, the
command line's. A cut found for nothing only gives a shot its own windows, so the default errs
toward cutting.

The cut list, wired to ComfyUI's Preview as Text node (PreviewAny), reads a line a cut, numbered
from 1, by the frame its shot starts at, counted from 0, and its time:

```
Cut #1 - 0:00:01.440 (frame 36)
Cut #2 - 0:00:04.000 (frame 100)
```

The time is at the video's own frame rate, which the `VIDEO` carries: Cuts has no frame rate input.
A clip with no cut says `no cut: the clip is one shot`. The time is the command line's form,
counted from the clip's first frame at a constant rate and rounded up to the millisecond, so that
a player's jump to it lands on the cut where the clip is the file from its start.

The console lists each cut by its frame with the detector's probability, and the **possible
cuts**: scenes it found less sure than the threshold, which are not in the list. Look at them in
the clip; a threshold under a possible cut's probability makes it a cut. The node's own line says
how many: `2 shots · 1 possible cut below 0.30`.

## Setting a value yourself

The numbers the plan makes are optional inputs of the upscale nodes, each a socket of its own
type: `encode tile` and `decode tile`, `blocks swapped`, and Upscale Video's `window length`.
Unconnected, the plan chooses, and the plan in ComfyUI's console says what it chose
(`encode tile: auto -> 1024 px`).
To set one, drag a link out of the socket and release it on the canvas: ComfyUI offers the one
node that gives that type, first in its search box, where Enter adds it already connected, and
among the suggestions of its link menu, which a release with Shift opens instead (ComfyUI's
setting `Comfy.LinkRelease.Action` swaps the two). The node library lists them under
`seedvr2x/plan settings`. Each value node carries its range, its step and a description:

| Node | Widgets | Gives |
| --- | --- | --- |
| seedvr2x Tile | tile size (px): 512 to 2048 in steps of 64, 1024 by default; whole image at once: off by default | a tile for encode tile or decode tile, or no tiles where whole image at once is on |
| seedvr2x Blocks Swapped | blocks swapped: 0 to 36, 0 by default | the model's blocks that wait in RAM and pass through the card in turn |
| seedvr2x Window Length | window length (frames): 17 to 509 in steps of 4, 41 by default | the longest stretch of a clip the model works on at once (none at `deghost`, where each frame is on its own) |

A value connected is taken exactly and the plan is built around it, or the run is refused before
anything loads. Each widget keeps ComfyUI's input socket, so an `Int` node, or any node that gives
an integer, can drive the value through its value node; a number off the node's grid is then
refused when the value node runs.

## While it runs

The node shows how far it has got, in what ComfyUI gives a node:

- **The bar** is the time the upscale should take, not a count of steps: every tile of the encode,
  every window of the model and every tile of the decode, of every shot or picture, each by its
  size. It starts from the speed seedvr2x measured on an RTX 5090, and as soon as the node has made
  a unit of one kind (an encode tile, a window, a decode tile) it uses your computer's own speed
  for that kind and spreads the rest of the bar over what is left; it never goes back.
- **The text on the node** is two short lines at most, a progress hint and never a log
  (ComfyUI's box holds two lines, and a longer text has to be scrolled). The first says where the
  run is and what it does, whole: widen the node to read a long one. The second is the time, at
  most 40 characters: the time so far until the first window is done, then the time left. The
  text moves when a tile, a window or a few frames are done, and its time each second between
  them, so that a long window's text does not stand still:

  | State | First line | Second line |
  | --- | --- | --- |
  | the node starts | `planning…` | |
  | downloading, reading the files | `downloading 3.1/8.3 GB`, `reading 2.0/8.8 GB` | the time left at the bytes' speed |
  | a clip, encoding | `shot 2/4 · encoding`, `shot 2/4 · tile 3/6 · encoding` | `6 s elapsed · estimating time left` |
  | a clip, the model | `shot 2/4 · window 2/3 · upscaling` (one window: `shot 2/4 · upscaling`) | `~38 min left` |
  | a clip, decoding | `shot 2/4 · frames 60/118 · decoding`, `shot 2/4 · tile 2/4 · decoding` | `~12 min left` |
  | enhanced or maximum | `run 3/4 · window 2/3 · upscaling`, and with several shots `shot 2/4 · run 3/4 · window 2/3 · upscaling` | `~3 min left` |
  | deghost, each frame on its own | `frame 12/118 · upscaling`, and with several shots `shot 2/4 · frame 12/118 · decoding`, `shot 2/4 · frame 12/118 · tile 3/6 · encoding` | `~1 h 7 min left` |
  | a picture of a batch | `picture 3/8 · tile 2/4 · encoding`, `picture 3/8 · upscaling`, `picture 3/8 · tile 1/4 · decoding` | `~45 s left` |
  | the GPU does not answer | the line it was on | `GPU not answering for 3 min` |
  | plan only | `plan: window 41 frames · decode 1088 px · encode 1024 px`, `plan: each frame alone · decode whole · encode whole`, `plan: encode 1024 px · decode 1088 px` | `whole plan in the console` |
  | finished | `480 frames in 4 min 32 s`, `8 pictures in 41 s` | |
  | seedvr2x Cuts | `scanning 64/120 frames`, `2 shots · 1 possible cut below 0.30`, `1 shot · no possible cut` | |

  A clip of one shot has no shot part, a run part is there only at enhanced and maximum, and a
  frame part only at deghost, where a frame's decode is one frame, with no frames part. The
  time is rough: the time so far in seconds under a minute, then in whole minutes (whole hours
  past 1,000 minutes, whole days past 1,000 hours); the time left in seconds under a minute,
  whole minutes under an hour, then hours and minutes. A download's or a reading's time left is
  at the speed its bytes have come since their first.
- **ComfyUI's console** has the rest, each of seedvr2x's lines beginning with `[seedvr2x]`, the
  library's included, so that they read apart from other nodes' lines, which are left as they are:
  the plan whole before a run (with `plan only`, the same), the cuts with their probabilities and
  the possible cuts, each shot's frames, the time a run took ("480 frames upscaled in 4 min
  32 s"), where each model file is, and the full sentence of everything the node's line only
  points at. Each line is a record of its own, so each carries ComfyUI's `[INFO]` or `[WARNING]`.
  The model files' checks (the cache, each file's path in it, its size and SHA-256 against the
  pin) are at DEBUG there, the Models node saying one line a file; ComfyUI's `--verbose DEBUG`
  shows them.
- **A refusal** shows `refused: see the error` on the node. Its text is in ComfyUI's error and,
  once, in the console, with the way out in the nodes' terms.
- **A wait that lasts.** Once the node has made one unit of a kind, it knows how long the next
  should take. If the card has not answered for more than four times that (and at least a
  minute), the node's second line says `GPU not answering for 3 min` (the minutes it has waited),
  under the line it was on, and ComfyUI's
  console says it with the card's reading and the way out. The wait is not given up on its own: a
  slow card (shared with a game) answers in the end, and the line goes back to normal. Cancel leaves
  the wait. If the card has stopped answering, though, the work queued on it can't be undone inside
  ComfyUI. A run left that way gives nothing back to the card on its way out, as that would wait on
  it again. At the next run's start the node asks the card, without waiting, whether the work has
  finished: if so it gives the models back and goes on; if not, the run is refused, saying that the
  card is still busy, and you can wait and run again or restart ComfyUI.
- **The card's states** have a line each, and the full sentence in the console:

  | State | Line |
  | --- | --- |
  | the models are given back after a Cancel or an error | `freeing the GPU… Cancel again to leave` (a second Cancel leaves it, run again once the card has finished, or restart ComfyUI) |
  | the card has not finished its last work, after that, or a run refused for it | `GPU busy: run again or restart ComfyUI` |
  | a CUDA error failed the card, now or in an earlier run | `GPU failed: restart ComfyUI` |

- **The preview** is the newest frame decoded, as ComfyUI's samplers show their steps, once for each
  few frames of a clip and once for each picture of a batch, at ComfyUI's preview size
  (`--preview-size`, 512 by default).
- **Before the upscale**, the downloads are seedvr2x Models': a bar of its own, in bytes, and on the
  node the bytes ("downloading 3.1/8.3 GB") over the time left at their speed, then one line, the
  file chosen and whether it is kept ("Sharp 7B int8 · kept in RAM"); ComfyUI keeps the node's
  output, so this happens once for as long as the node's inputs stay as they are. The upscale node's
  bar starts with the reading of the files into memory, in bytes ("reading 2.0/8.8 GB"), and again
  at 0 for the upscale; if a file has gone from the cache since seedvr2x Models ran, the upscale
  node says so in ComfyUI's console and downloads it again on that bar. seedvr2x Cuts shows the
  frames it has scanned, and downloads its detector's file on its own bar if the cache lacks it
  (lost since Models ran, or never downloaded).
- **Cancel** stops the run after the tile or the window being made, or the piece of a file being
  read, and frees the card. Hugging Face's fast downloader (Xet) reports from a thread of its own,
  where a Cancel cannot stop it: the node leaves the pressed Cancel as it is and honours it as soon
  as that file has finished downloading.

## Install

The nodes run on an NVIDIA graphics card with its own memory that computes in bfloat16, under
Linux or Windows. Elsewhere (macOS, an AMD or Intel card, a graphics chip that shares the
computer's memory, a card torch reports as unable to compute in bfloat16, ComfyUI started on the
CPU) ComfyUI still lists them, and each refuses when it runs, before anything is downloaded,
saying what it found; so does a torch the nodes don't run on (below). The bfloat16 check is
torch's, which counts bfloat16 emulated as supported: cards older than Ampere pass it and run,
and seedvr2x has measured none of them.

**From ComfyUI's registry**, once published: find seedvr2x in ComfyUI's Manager and install it.
The Manager puts the nodes and their library (this repository's `apps/comfyui` and `core`, nothing
else of it) in ComfyUI's `custom_nodes` folder, and installs into ComfyUI's environment the
packages of [requirements.txt](../../requirements.txt) that it lacks: diffusers, omegaconf,
rotary-embedding-torch and safetensors, at the ranges the library's tests pass with.

**By hand, before then:** put the whole repository in ComfyUI's `custom_nodes` folder, by `git
clone` or by extracting the ZIP that GitHub's Code button gives (its folder, `seedvr2x-main`, may
keep that name: any name will do), then install the same rows with ComfyUI's own Python (in Comfy
Desktop's terminal), the folder's own name in place of `seedvr2x` (`seedvr2x-main` for the ZIP's):

```
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/hekmon/seedvr2x
python -m pip install -r seedvr2x/requirements.txt
```

The portable build's Python is two folders up from `custom_nodes`, so there the last line is
`..\..\python_embeded\python.exe -m pip install -r seedvr2x\requirements.txt`.

ComfyUI imports the folder's `__init__.py` alone, which loads the nodes and their library; the
rest of the repository (the command line among it) stays beside them, unused by ComfyUI.

- **ComfyUI's packages stay as they are**: torch, torchvision, transformers, huggingface_hub,
  numpy, Pillow and einops are ComfyUI's, and no row names them. The library takes each from the
  version its tests pass with (the ranges are in [core/pyproject.toml](../../core/pyproject.toml)):
  Python 3.12, torch 2.10, torchvision 0.25, numpy 2.2.6, Pillow 12.0, einops 0.8.0,
  huggingface_hub 0.34 (the library's download runs on 0.34 to below 3). In a fresh Comfy Desktop
  (ComfyUI 0.48.2), the rows install diffusers and move none of its packages. The library itself
  is the copy in `core`, beside the nodes: nothing of it is installed in ComfyUI's environment.
- **torch** is ComfyUI's, and Comfy Desktop lets you choose its version. The nodes run on torch
  2.10 or later; under an older one (Comfy Desktop offers 2.9.1) each node refuses when it runs,
  saying so. torch's CUDA build must carry code for your card: an RTX 50 card needs CUDA 12.8 or
  later (Comfy Desktop's cu128 or cu130), and under a build without it (cu126) each node refuses
  when it runs, naming the build to choose: on an RTX 5090, torch 2.12.1 built for CUDA 12.6
  passed every other check, and its first kernel failed. The nodes' and the library's tests pass
  on the processor under torch 2.10, 2.11, 2.12 and 2.13, and on an RTX 5090 under 2.10 to 2.13
  built for CUDA 13.0 (2.10 and 2.11 for 12.8 too), and natively on Windows under 2.12.1, Comfy
  Desktop's default (2026-12-15).
- **An older ComfyUI, with transformers 4.x**: diffusers from 0.40 on takes a huggingface_hub of
  1.23 or later, which transformers 4.x refuses (it takes below 1.0), so installing the rows
  there would upgrade huggingface_hub and break transformers. Install diffusers 0.39.0 first, the
  newest that takes a huggingface_hub below 1.0, then the rows, which then find it already
  satisfied: `python -m pip install "diffusers==0.39.0"`. To see first what pip would change, add
  `--dry-run`: it must name none of ComfyUI's own packages. The nodes are published for the
  current ComfyUI, whose transformers 5 takes huggingface_hub 2.
- **TorchCodec is left out**: the library decodes a 16-bit colour PNG file with it (its extra
  `files`, which the command line and the image server take), and the nodes read no file (ComfyUI
  decodes the pictures).
- **To check**: `python -m pip check` names no package of the rows', and
  `python -c "import diffusers, transformers"` prints nothing where both import.
- The two example workflows, `workflows/picture.json` and `workflows/clip.json`, load by dragging
  them into ComfyUI. Each has seedvr2x Models connected, every widget at its default and every
  optional input unconnected, but for the clip's `cuts`: it has seedvr2x Cuts between Load Video
  and Upscale Video, with Models wired into Cuts as well as into Upscale Video, and Save Video
  after it, set to `mkv` so that it copies the lossless file as it is
  ([The video](#the-video)). The clip's Load Video names `input.mp4`, which ComfyUI doesn't ship:
  put a video of your own in ComfyUI's `input` folder and choose it there.

## Model files

The files are seedvr2x's own conversions, from [hekmon/seedvr2x](https://huggingface.co/hekmon/seedvr2x)
at a revision pinned in the code, each checked by its pinned size and SHA-256 before it is used.
They are no files ComfyUI's loaders take, so they are not in its `models/` folders (its own SeedVR2
files sit there and are not seedvr2x's): they stay in Hugging Face's cache, where one copy serves
every seedvr2x app, the command line and the image server included ([the command line's
README](../seedvr2x/README.md#model-files)).

- **What they take.** The model file chosen: 16.5 GB for float16, 8.3 GB for int8, 4.8 GB for the
  dynamic GGUF; the VAE, 0.5 GB; the shot detector (for seedvr2x Cuts), 30.5 MB.
- **int8, measured.** Against the sharp 7B in float16 at the same seed (2026-11-15), the int8
  file's output is 55.50 dB of PSNR-Y from float16's at 1080p and 55.99 at 4K, closer than
  float16 itself at another seed (40.43 and 42.54 dB), and every int8 job ran where float16's
  did, from 8 GB cards up. It is no faster: its windows took 17 to 30% longer than float16's
  under Linux's driver, its jobs 1.6 to 5.5% longer, the fewer blocks it swaps not buying that
  back; under WSL2's driver no job was longer. float16 stays the default.
- **int8 and TF32.** The int8 file's rotation is a float32 matrix product, which TF32 would round
  far beyond those figures, so an int8 run is refused where torch computes those products in
  TF32: `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` in the environment ComfyUI was started in, or a
  setting of torch's turned on in ComfyUI's process (ComfyUI itself turns none on, 0.45.3:
  another custom node most likely), read at every run, plan only and kept models included. Its
  refusal says which, with the way out: unset the variable where ComfyUI is started and start it
  again, or turn TF32 off where it was turned on, or choose the float16 file in seedvr2x Models:
  `Sharp 7B int8: something in ComfyUI's process turned TF32 on for CUDA's float32 matrix
  products (torch.backends.cuda.matmul.allow_tf32 reads True), ...`. float16 and the dynamic
  GGUF run as before.
- **Where they are.** On Windows `%USERPROFILE%\.cache\huggingface\hub`, on Linux
  `~/.cache/huggingface/hub`; or `hub` under the directory `HF_HOME` names, or the directory
  `HF_HUB_CACHE` names. ComfyUI's console says where each file is when seedvr2x Models runs
  ("Sharp 7B int8, 8.3 GB, in Hugging Face's cache: ...").
- **Downloaded when missing.** seedvr2x Models downloads what the cache lacks of the model file,
  the VAE and the shot detector's file when it runs, with its bar and its line, and again only if
  its inputs change or the cache loses a file. A huggingface_hub before 1.1, as ComfyUI's
  transformers 4.x keeps it, gives no way to follow a download: the bar then stays at 0 while the
  files download, and the console says so for each file. With `HF_HUB_OFFLINE` set
  nothing is downloaded and the node says so. The shot detector's file holds no other node up:
  where it can't be downloaded, the console says so and seedvr2x Models goes on, and seedvr2x
  Cuts tries again when it runs.
- **Moving the cache.** Set `HF_HOME` before ComfyUI starts, to a folder on a disk with room for
  the files. For ComfyUI Desktop on Windows, in the user environment variables (Settings, System,
  About, Advanced system settings, Environment Variables; or `setx HF_HOME D:\hf` in a terminal),
  then restart ComfyUI. For the portable build, a line `set HF_HOME=D:\hf` before the line that
  starts python in `run_nvidia_gpu.bat`. On Linux, in the shell that starts ComfyUI
  (`HF_HOME=/data/hf python main.py`). Files already in the old cache are not moved: copy the
  `models--hekmon--seedvr2x` folder of its `hub` into the new one, or let the node download them
  again.
- **Using a folder instead.** Connect a string node (ComfyUI's String node, for one) holding the
  folder's path to seedvr2x Models' `model folder` input; quotes around the path (Windows' "Copy as
  path" adds them) and spaces at its ends are taken off, a `~` that begins it is your home folder
  (`~/models`), and an empty value is the same as nothing connected. The files are read there by
  name, the DiT's and the VAE's never downloaded: the VAE, `seedvr2x_ema_vae_fp16.safetensors`, and
  the model file chosen, under its name in the repository (`seedvr2x_ema_7b_sharp_fp16.safetensors`
  for the default), the same files and names the command line reads from a folder. A path that is no
  folder, or a folder lacking the DiT's or the VAE's file, is refused by the node, saying which. A
  folder is your choice of no cache and no download: every file comes from it, the shot detector's
  `transnetv2.safetensors` too, and Hugging Face's cache is not read. A folder without the
  detector's file is fine for pictures; seedvr2x Cuts refuses it when it runs, naming the file, the
  folder and where to get it. Nothing is written into the folder.

**On Windows.** Without Windows' Developer Mode, huggingface_hub can't make the links its cache is
built of: it copies the files instead, and says so once in ComfyUI's console, in a warning that
begins "`huggingface_hub` cache-system uses symlinks by default". Setting the environment variable
`HF_HUB_DISABLE_SYMLINKS_WARNING` silences it. For seedvr2x's files nothing is duplicated: each is
downloaded once, and only a change of the version seedvr2x pins keeps the earlier copies beside
the new ones. Developer Mode turns the links on. A cache written under WSL can't be read from
Windows: its links are WSL's own, and Windows fails on them with "The system cannot access the
file", which the nodes' refusal shows. Give each side its own cache (`HF_HOME`).

## Limits

- **RAM follows the shot, not the video.** A video from a file is read and written shot by shot,
  so its RAM follows the longest shot and the models, whatever its length; the plan's `RAM` line
  says the figure, and a video the computer can't run that way is refused before any model loads.
  A video of frames in memory (Create Video's) is ComfyUI's, whole, already: its frames are read
  from there, and its output is written to the file as the rest. The file the result is written to
  takes disk in ComfyUI's temp folder, which the plan's `disk` line says beside the room free
  there ([The video](#the-video)).
- **Nothing resumes.** A run that stops starts again, from the video's first frame. For a long
  video, [the command line](../seedvr2x/README.md) picks up after a stop, and stops at a time of
  day, reads the source itself, runs your command on each segment and keeps lossless masters.
- **A card that stopped answering may need ComfyUI restarted.** When a second Cancel leaves the
  wait for the card, the next run asks the card, without waiting, whether it has finished its last
  work: if it has, the nodes give their models back and the run goes on; if not, the run is
  refused ("the graphics card is still busy"), and only a new ComfyUI is certain to have a card
  that answers.
- **A graphics card that failed needs ComfyUI restarted too.** A CUDA error other than running out
  of memory (an illegal memory access, a "CUDA error: out of memory" that a kernel met) leaves the
  card's state untrusted, and under ComfyUI's cudaMallocAsync freeing memory there can end ComfyUI's
  process at once, with no message. So the nodes free nothing on that card: the node shows `GPU
  failed: restart ComfyUI`, ComfyUI's console and error say it with CUDA's own words, and every
  later run is refused at its start until ComfyUI is restarted. Running out of memory (torch's "out
  of memory" error) is not a failure: the card is freed as after any error.
- **ComfyUI's image and savers.** Upscale Image gives ComfyUI's `IMAGE`, float32, which its savers
  write at 8 bits, and carries no record. Upscale Video's file is lossless and carries the record,
  which Save Video keeps in the file it saves; its default format encodes the video again, lossy
  ([The video](#the-video)). The command line writes 16-bit PNG and lossless masters, with
  seedvr2x's record in each output.
- **Sources.** From a file, the nodes convert the video as the command line does, in torch where
  the command line uses ffmpeg's zscale: no sample more than one 16-bit code from the command
  line's frames (0.14% one off, on 115 cases of every format, range, matrix and siting it reads).
  A video whose sides its chroma subsampling doesn't divide is refused at the start, as the
  command line refuses it. From frames in memory (Create Video's), the nodes upscale the frames
  ComfyUI has. Where both run the same torch, its CUDA build (the attention kernel is
  PyTorch's SDPA), the nodes' frames from an RGB source are the command line's bit for bit. Across
  versions and platforms the frames differ, as any two environments' do: ComfyUI's torch 2.12.1
  under Windows against the command line's 2.14.1 under WSL2, both on SDPA, gave 38.7 and 43.7 dB
  of PSNR on a clip's two shots, each side repeating its own frames bit for bit. torch's release
  alone, on one platform, moves them less: under torch 2.10, 2.12 and 2.13 the command line's
  frames were 57.9 to 58.2 dB of PSNR-Y from its own under 2.14.1, where another seed gives 36 to
  38 dB.

## Memory

- **In RAM between runs.** `keep in RAM between runs` on the Models node is `auto`, `on` or
  `off`. The weights are kept in pinned system memory after a run, up to 15.81 GiB for the float16
  file and the VAE, and the next run does not read them again. `auto` (the default) keeps them
  where they fit under ComfyUI's own cap on pinned memory (its `MAX_PINNED_MEMORY`: 40% of the
  RAM on Windows, up to 90% of it on Linux, none where pinned memory is off); `on` keeps them
  whatever the cap; `off` reads the files for each run and drops them after it. The plan says
  which: `keep in RAM between runs: auto -> kept, 8.23 GiB (ComfyUI allows 12.80 GiB)`, or
  `auto -> not kept: 15.81 GiB is over the 12.80 GiB ComfyUI allows`. Under ComfyUI's
  `--disable-smart-memory`, which unloads every model after each prompt, nothing is kept.
  ComfyUI's `Unload models` frees them, and ComfyUI may drop them itself when its own models need
  the room: the next run then reads the files again, and says so in the console. Choosing another
  file frees the first one's memory before the second is pinned.
- **On the card, only while a node runs.** The plan counts on the card as it would be without
  ComfyUI's models and less the room left to the rest of the card, and ComfyUI is asked to free
  only the room the plan needs, with 0.25 GiB over it for the buffer its partial unloads keep: its
  models stay where both fit. That room is one figure, the larger of ComfyUI's own reserve for the
  system (its `--reserve-vram`, 0.4 to 0.7 GiB by default) and the least seedvr2x leaves on a held
  run (0.5 GiB: a driver that lends system memory, or a Linux card another program uses; 3 GiB on
  a driver that lends whose card NVML can't read, its own figure leaving other programs out), not
  the two added; the plan says which set it, and raising `--reserve-vram` raises the room. The
  card is freed when the node ends, on Cancel and on an error too.
- **A driver that lends system memory** (Windows, WSL2): seedvr2x's plan leaves room on the card,
  because the driver can borrow your computer's RAM where the card is full, which Windows shows as
  "shared GPU memory" and which slows a run. Turning NVIDIA's "CUDA - Sysmem Fallback Policy" to
  "Prefer No Sysmem Fallback" does not keep a run on the card: on Windows, with that setting, a
  single request past the card was refused, but a run's memory pool still went past it and its
  decode slowed thirtyfold; under WSL2 the driver lends whatever the setting says. ComfyUI's
  allocator decides how well the run is kept to the card. Under its default, cudaMallocAsync (on its
  CUDA 13 builds), nothing slows and no bit
  of a picture moves, but it holds more of the card than it uses, which the plan counts: on an 8 GB
  card a picture fits either way, and a 1080p clip only under torch's own allocator with its
  expandable segments. That is ComfyUI's `--disable-cuda-malloc` launch option together with the
  environment variable `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set before ComfyUI
  starts (ComfyUI sets no segments of its own; without them torch's own allocator plans with
  4.5 GiB of the card kept free beside the model's work, and a step short of room fails where the
  segments slow it down and run it). On Windows itself, torch has no expandable segments, and the
  driver is taken for one that lends: keep ComfyUI's default, cudaMallocAsync, for which the plan
  leaves each step its room (torch's own allocator there keeps 4.5 GiB of the card free and still
  fails where a step is short). The nodes say which applies once, in the console, where the
  driver lends system memory. The nodes set no limit on torch's memory: ComfyUI's process is
  shared with its other nodes, and a limit set there cannot be taken back.
- **A card another program uses, on Linux** (a program other than ComfyUI that NVML, the
  driver's own reading, lists on the card, a desktop's display server among them): Linux's driver
  lends nothing, but that program has only the room the plan leaves to grow into, so the plan
  leaves the same room as on a driver that lends, and the console says so, with what it found:
  `seedvr2x's plan leaves room on the card: another program uses this graphics card (2 other
  programs on it (Xorg, gnome-shell)), and it needs room to grow`. A display attached to the
  card with no program listed on it, a text console, is no other program. Where NVML can't be
  read, the card is taken for shared, held 0.5 GiB under what the driver reports free (on Linux
  the card's own figure), and the console says that another program may use it, `maybe, NVML
  unread`, with the reason. ComfyUI in a container most likely sees no program outside it listed
  (not measured). A card ComfyUI alone uses is planned as before.
- **A card too small** is refused before any model loads, with the way out in the nodes' own
  words: a smaller file in seedvr2x Models, a tile or the blocks swapped connected to the upscale
  node.
