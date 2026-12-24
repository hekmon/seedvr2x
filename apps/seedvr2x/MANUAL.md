# seedvr2x: the manual

The [README](README.md) says what seedvr2x is, what it needs and how to install it. This manual
explains what would otherwise surprise you, with the reason and the measurement behind each
point. [DESIGN.md](../../DESIGN.md) holds every decision in full, and
[../../research/docs/](../../research/docs/) the measurements, linked where a figure comes from.

> **Version 0.1.0.** This manual describes seedvr2x as it is built. What comes in a later
> version is said so where it comes up.

What surprises a newcomer most:

- **It takes one video file, or one picture, and nothing else:** no directory of segments or of
  frames. Every cut of a video is seedvr2x's own, or yours through a cut list ([the two
  workflows](#the-two-workflows)); a picture is upscaled whole, to a PNG or a lossless WebP
  ([still pictures](#still-pictures)).
- **It has no batch size,** and none of the options that go with one in other SeedVR2 tools
  ([the pipeline](#the-pipeline-for-seedvr2-users-coming-from-numz)).
- **It reads the whole source before it upscales anything.** That first pass counts the
  frames, checks the frame rate against them and finds the cuts, in minutes, up to an hour for
  a long 4K film ([how shots are found](#how-shots-are-found)).
- **It says what it does.** Before its first unit of work, every run prints its plan, a line
  per choice: the value, why it was taken, what it costs and the option that changes it. Then
  each unit's line says the time left and when the job should end. [Reading a
  run](#reading-a-run) goes through a real one, line by line.
- **It is slow, and made to be stopped.** On an RTX 5090, a 4.4-minute short to 1080p was
  estimated at about an hour and a half ([reading a run](#reading-a-run)): at that rate a
  2-hour film takes about 40 hours. Hence [resume](#resume) and
  [`--until`](#stopping-at-a-set-time), which stops before a set time, for a job run night
  after night.
- **It can run each shot several times,** for crisper frames, at 2 or 4 times the GPU time
  (`--quality`, [several runs of a shot](#several-runs-of-a-shot---quality)), or upscale each
  frame on its own, for animation whose fast scenes ghost, at about twice the time (`--quality
  deghost`, [animation](#animation)); a shot may take a level of its own, marked in the cut list.
- **Its output is big:** about 100–135 GiB per hour of 1080p, lossless
  ([disk use](#disk-use)). Compressing it is your choice and your encoder's
  ([lossless delivery](#lossless-delivery)).
- **Its output is redrawn,** not a larger copy of the source: pixel metrics score it below a
  plain upscale, while eyes prefer its redraw of lines and text
  ([what the model does to a picture](#what-the-model-does-to-a-picture)).
- **It refuses rather than degrades.** A source it can't read right, a size that doesn't fit
  the card, a tool that would be inexact: each is refused with the reason and the way out
  ([refused sources](#refused-sources)), and a refusal after the first pass keeps that pass for
  the next try.
- **nvidia-smi can show the card nearly full** while the job needs much less
  ([GPU memory](#gpu-memory)).

## Contents

- [The terms, in plain words](#the-terms-in-plain-words)
- [Colour correction](#colour-correction)
- [The pipeline, for SeedVR2 users coming from numz](#the-pipeline-for-seedvr2-users-coming-from-numz)
- [The two workflows](#the-two-workflows)
- [How shots are found](#how-shots-are-found)
- [The model](#the-model)
- [What the model does to a picture](#what-the-model-does-to-a-picture)
- [Several runs of a shot: `--quality`](#several-runs-of-a-shot---quality)
- [Animation](#animation)
- [Lossless delivery](#lossless-delivery)
- [The finished file](#the-finished-file)
- [Still pictures](#still-pictures)
- [The record in each output](#the-record-in-each-output)
- [Disk use](#disk-use)
- [GPU memory](#gpu-memory)
- [Small cards](#small-cards)
- [A card another program uses, on Linux](#a-card-another-program-uses-on-linux)
- [Under WSL2](#under-wsl2)
- [On Windows itself](#on-windows-itself)
- [Why zscale is required](#why-zscale-is-required)
- [Refused sources](#refused-sources)
- [Colour and shape of the output](#colour-and-shape-of-the-output)
- [Resume](#resume)
- [Stopping at a set time](#stopping-at-a-set-time)
- [Compiling the VAE: `--compile`](#compiling-the-vae---compile)
- [Integrity](#integrity)
- [Seeds and reproducibility](#seeds-and-reproducibility)
- [Reading a run](#reading-a-run)
- [Options](#options)
- [Exit codes](#exit-codes)
- [The files of a job](#the-files-of-a-job)
- [Environment variables](#environment-variables)

## The terms, in plain words

- **Frame:** one picture of the video.
- **Shot:** the frames from one cut to the next. seedvr2x upscales each shot on its own:
  nothing crosses a cut.
- **The model's two parts.** The **VAE** turns frames into a compressed form the model works
  on (the encode), and that form back into frames (the decode). The **DiT** is the part that
  restores the picture, in between. At 1080p the VAE takes about four fifths of a job's time.
- **Latent:** the VAE's compressed form of frames. A shot's first latent holds 1 frame and
  every next one holds 4, so 4n + 1 frames make n + 1 latents. Windows are counted in latents:
  13 latents are 49 frames.
- **Window:** a stretch of a shot that the model upscales in one go. A long shot is done in
  several windows that overlap a little, blended where they overlap before the frames are
  rebuilt, so the joins don't show. seedvr2x sizes the windows from your GPU's memory; you can
  cap them.
- **Tile:** a square piece of the picture. When a whole frame doesn't fit the GPU's memory, the
  VAE works tile by tile; the tiles overlap and are blended.
- **Swapped block:** the DiT is a stack of 36 blocks. A swapped block waits in system memory
  and goes to the GPU for its turn only, which leaves the GPU's memory to the window. This is
  BlockSwap.
- **First pass:** the decode of the whole source that comes before the upscale. It counts the
  frames, checks their timestamps, looks for combed frames and runs the shot detector.
- **Master:** a lossless video file: every frame as the upscale made it, to be kept, or
  compressed by an encoder.
- **Output segment:** an output file. It holds one or more whole shots, and lasts 5 seconds at
  least by default. A job's output is its segments, in a directory, or joined into one file.
- **Unit:** a piece of saved work: a shot's encode, a window, a segment's decode, and for a
  finished file its assembly. A stop loses only the unit in progress.
- **Plan:** what seedvr2x decides for a job on your card before it starts: the longest window,
  how many blocks are swapped, the tiles. Every run prints it, a line per choice.
- **Run of a shot:** one pass of the model over a shot. By default each shot has one;
  `--quality enhanced` and `maximum` give it 2 or 4, each with the shot's grid of latents
  shifted by a frame, and keep each frame from the run that rebuilds it best. At `--quality
  deghost` the one run takes each frame on its own, a latent and a window a frame.
- **Scores:** how close an output is to the original. PSNR-Y and VMAF compare pixels, higher
  is closer; LPIPS and DISTS are perceptual distances, lower is closer; ΔE00 is a distance
  between colours, lower is closer. Two seeds of the model give outputs 37–44 dB of PSNR apart:
  the yardstick ([seeds](#seeds-and-reproducibility)).
- **The 96 GB card:** the card seedvr2x was developed on, an RTX PRO 6000 Blackwell, two of them one
  after the other. The first, whose clock a fault capped under load (about 580 MHz at its 600 W
  limit, found on 2026-10-06), failed on 2026-10-23: a figure of its own names it, the first 96 GB
  card, and where its time is said with its clock capped, a healthy card should take 2 to 3 times
  less, which isn't measured. Its replacement, in from 2026-11-10, ran at about 1.9 to 2.9 GHz under
  load, a healthy card's clock: every other time figure of the 96 GB card is its own. The RTX 5090's
  times are a healthy card's too.
- **Calibration:** a minute or two of the job's own work, timed once the models are loaded, from
  which seedvr2x estimates the time of every unit and of the whole job.

## Colour correction

Colour correction comes first, and in full: the model changes the colours, and every tool
around it corrects them its own way.

### The model itself shifts colours

Raw SeedVR2 output is more saturated than its input, and its hue moves with the content.

- On a dark anime clip, with colour correction off, the colours spread 34% wider on the
  green-red axis (a\*) and 28% on the blue-yellow one (b\*), towards blue, and the coarse
  colour is ΔE 4.44 from the input's
  ([quality.md](../../research/docs/quality.md#colour-correction)). ΔE is a distance between two
  colours: lower is closer.
- Over 10 clips that have an original to compare with, the output is more saturated on 9, and
  shifts towards yellow on 7. "Towards blue" held on the dark anime clips alone
  ([colour.md](../../research/docs/colour.md)).
- Tiles add their own: a tiled VAE shifts each tile's level and colour uniformly, by up to 2
  8-bit levels in the decode and 4 in the encode with 512-pixel tiles
  ([vram.md](../../research/docs/vram.md#tiling)).

### How the others correct it

- **ByteDance's own pipeline corrects it, with a fix it can't ship.** Its inference script runs
  StableSR's wavelet colour fix after the model, but that file is under a non-commercial
  licence, so ByteDance's readme asks users to download it themselves. Without it, the script
  prints "Color fix is not avaliable" and writes the drifted output.
- **numz bundles that code,** uncredited, as `wavelet`, and adds `lab` on top, its default: the
  wavelet step, then colour matching in CIELAB. The wavelet fix does most of the work (ΔE 1.04
  from the input on that dark anime clip); `lab` brings the saturation closer still (ΔE 1.01).
- **What `lab` leaves.** Against the original, on four animated clips, it brings the coarse
  colour error down by 37–55%, to a ΔE00 of 1.07–1.58, where the input itself, plainly
  upscaled, is at 0.6–0.7 ([numerics.md](../../research/docs/numerics.md)). Its wavelet step
  replaces only what is coarser than about 30–60 pixels, while the model's extra saturation
  and drift sit finer ([quality.md](../../research/docs/quality.md#colour-correction)). Its
  matching step then corrects how the colours are distributed over a batch, not where they
  are, and that is what moves `lab`'s colours.

### What seedvr2x does: `split`

`split` is seedvr2x's own correction, and its default. Frame by frame, it takes from the
source what the source holds, and keeps from the model what the model adds:

- **the source's coarse colour,** below about 1.6 source pixels. That is the source's own
  colour resolution: a 4:2:0 video has one colour sample every 2 pixels.
- **the source's coarse brightness,** below about 6.5 pixels of the output;
- **the model's detail,** everything finer;
- **no matching of colour statistics,** the step that moves `lab`'s colours.

Why these scales ([colour.md](../../research/docs/colour.md)):

- Colour taken finer than the source's own colour resolution costs perceptual quality (LPIPS
  and DISTS); taken coarser, it leaves colour fringes at edges. The scale follows the upscale
  factor, to stay near 1.6 source pixels: checked at ×1.5, ×2, ×3 and ×4. Between those
  factors the rule interpolates; below ×1.5 and above ×4 it is untested.
- Brightness at 6.5 pixels works at every factor measured. Coarser, at numz's 13 pixels, the
  model's own brightness flickers more than `lab`'s; finer, at 3.2, fine texture starts to go.
- Each frame needs only itself and its source frame: nothing is pooled over a shot, so the
  frames stream out as they are decoded, with no second pass.

Against numz's `lab`, as seedvr2x first built it, measured with the regular 7B on shots of 45
frames. Each line counts the clips where `split` is better / worse / within the spread
between seeds:

| Material | Colour error (ΔE00) | Other scores |
|---|---|---|
| 1080p, ×2 from a mildly degraded source (8 clips, 3 seeds) | −0.30 at full detail, −0.46 after a 4-pixel blur, −0.29 after 16 (8 / 0 / 0 each) | PSNR-Y +0.63 dB (4 / 0 / 4); LPIPS −0.0096 (7 / 0 / 1); DISTS −0.0023 (2 / 2 / 4); flicker −0.44 (6 / 0 / 2), its coarse part −0.76 (8 / 0 / 0); colour fringes −0.46 (7 / 0 / 1); no clip loses detail |
| The same, from a heavily degraded source (7 clips) | −0.27 after a 4-pixel blur (7 / 0 / 0) | PSNR-Y +0.65 dB (5 / 0 / 2); LPIPS −0.0044 (4 / 1 / 2); coarse flicker −0.70 (7 / 0 / 0); DISTS +0.0011 (1 / 4 / 2): 0.003 to 0.005 worse on four compressed inputs |
| Through the default master, 10-bit 4:2:0 | | VMAF +3.7 (7 / 0 / 1), no banding added |
| ×4 (5 clips) | −0.18 after a 4-pixel blur (5 / 0 / 0) | PSNR-Y +0.55 dB (3 / 0 / 2); LPIPS −0.0020 (4 / 0 / 1); DISTS +0.0009 (2 / 2 / 1); coarse flicker −0.58 (5 / 0 / 0) |
| 4K, ×2 from 1080p (13 shots: clean live action, animation made in 4K, a grainy scan) | −0.33 on the coarse colour (13 / 0 / 0) | PSNR-Y +0.57 dB, VMAF +5.3, coarse flicker −0.58 (13 / 0 / 0 each); LPIPS −0.0086 (10 / 3 / 0); DISTS −0.0012 (6 / 6 / 1) |

- **To the eye,** on crops beside the original: never worse than `lab`, and better where
  `lab`'s colour noise shows, a cartoon in fast motion and a compressed live-action shot.
- **Window joins:** the coarse step at a long shot's joins is 40% lower (0.046 to 0.028 of an
  8-bit level, on one clip).
- **Tiles:** after `split`, the worst 60-pixel block of a frame moves by 0.04–0.50 8-bit levels
  at 1080p and 0.14–0.49 at 4K, with decode tiles down to 512 pixels, and by up to 0.77 with
  512-pixel encode tiles: about half of what `lab` leaves. So colour sets no lower limit on
  the tiles, down to 512 pixels. It holds on flat content at 4K too, a smooth sky or painted
  animation, where the worst block moves by up to 0.77, in painted texture
  ([colour.md](../../research/docs/colour.md#4k-tiles-on-flat-content)).
- **Cost:** 22.8 ms and 0.56 GiB of GPU memory per 4K frame, against `lab`'s 104.6 ms and
  0.84 GiB.
- **Licences:** the wavelet split is StableSR's method, whose code is under a non-commercial
  licence. seedvr2x's is written from the method, without that code, and holds no numz code
  either.

What `split` doesn't do: it converts no gamut and grades nothing. The primaries and transfer
of the source are the output's ([colour and shape](#colour-and-shape-of-the-output)).

### `--color-correction none`

`none` gives the raw model's colours, which drift: for comparison, or if you grade the result
yourself. The choice is one of the job's settings: a job that has made a unit with one isn't
resumed with the other ([resume](#resume)).

### The input copies

To correct a frame, seedvr2x needs the source frame the model was given. It keeps a lossless
copy of each shot's source frames (`input.mkv`, 16-bit RGB in FFV1), at the source's
resolution, written while the shot is encoded and removed when the shot's output segment is
finished: about 32 MiB per second of 1080p source (1.38 MB per frame on one clip). See
[disk use](#disk-use).

- Each copied frame has a checksum, checked when it is read back, and ffmpeg's own messages
  are read too. Both are needed: ffmpeg decodes through a damaged part of a frame with nothing
  but a line among its messages, and some damage it doesn't report at all
  ([integrity](#integrity)).
- A copy found missing before the shot's windows is made again from the source, said in a
  line, and the run goes on. A copy found missing or damaged as the shot is decoded stops the
  run, naming it ("removed, made again from the input on resuming"); the same command makes it
  again and keeps the shot's encode and windows. A lost temporary file never ends a job of many
  hours.
- With `none`, nothing is copied.

## The pipeline, for SeedVR2 users coming from numz

If you come from numz's ComfyUI-SeedVR2_VideoUpscaler, you will look for `--batch_size`,
`--temporal_overlap` or `--chunk_size`, and not find them. They aren't missing: the work they
tune is done another way. This section follows numz's pipeline with each option where it acts,
then seedvr2x's, then says why the options have nothing left to do. The
[table](#numzs-options-one-by-one) at the end is the reference.

### numz: phases over fixed batches

- It reads the whole clip into RAM, or each `--chunk_size` chunk of it.
- It cuts the clip into batches of `--batch_size` frames that ignore the cuts, each padded to
  4n + 1 frames.
- It then runs four phases, each over every batch: encode every batch, upscale every batch,
  decode every batch, colour-correct every batch.
- The latents wait in RAM between phases (`--tensor_offload_device cpu`), and the decoded
  frames gather in RAM before they are written. Without the cache options, the DiT is loaded
  for each file or chunk ([cli-flags.md](../../research/docs/cli-flags.md)).

So RAM grows with the clip, every batch boundary is a visible jump, and a stop loses
everything. Most options patch what this design creates:

- `--temporal_overlap` cross-fades the batch boundaries in pixels, after decoding. Its weights
  only blend with odd values of 3 or more
  ([bug 06](../../research/bugs/06-temporal-overlap-blend-weights.md)): 1, 2 and 4 are a hard
  switch that still costs compute. Even corrected, a pixel cross-fade removes 67% of the jump,
  softens the mixed frames by about 20%, and costs 16% more.
- `--chunk_size` bounds the RAM, and leaves a hard seam at every chunk boundary.
- `--cache_dit` and `--cache_vae` keep the models between files or chunks, since each chunk is
  a full run.
- `--prepend_frames` makes the clip's first frame not a batch's first. The VAE encodes a
  batch's first frame alone, and it comes out less restored
  ([quality.md](../../research/docs/quality.md#--prepend_frames)). On one GPU, numz doesn't remove
  the prepended frames ([bug 05](../../research/bugs/05-prepend-frames-not-removed.md)).
- `--uniform_batch_size` pads a short last batch to full size.
- The offload devices, `--blocks_to_swap` and the tile sizes fit the GPU, by hand.

### seedvr2x: per shot, from cut to cut

There is no batch. A shot of any length is padded once to 4n + 1 frames, because the VAE's
first latent holds 1 frame and every next one holds 4, and its windows are as long as the
memory allows.

- **Encode.** Frames stream from ffmpeg's decoding of the source into the VAE at the VAE's own
  pace: 5 frames, then 4 per latent. The shot never has to sit in memory.
- **Upscale.** A shot that fits the memory is one window. A longer one runs as windows of
  balanced lengths that share 2 latents (8 frames) with each neighbour; the shared latents are
  mixed before the decode, so no boundary is left inside a shot.
- **Decode.** One streamed pass over the shot, then the colour correction, and the frames are
  written into the output segments as they come out.
- **Memory.** Only the latents are ever whole in memory, so RAM stays flat whatever the length:
  2.3–2.4 GiB over a 377-frame job of 6 shots, run at 540p.
- **Tiled, it differs.** When the VAE works in tiles, as the decode does
  below 48 GB at 1080p and on every card at 4K, each tile runs over the whole shot, so the
  shot's frames wait in a scratch until the last tile: system memory up to an allowance, then
  a file beside the saved work. It takes 12.7 MB per 1080p frame and 50.5 MB per 4K frame.
- **The models stay loaded** for the whole job.
- **Every unit is saved,** so a job stops and resumes, bit for bit.

### Why the options go

- **Nothing to cross-fade.** No batch boundary is left inside a shot. Windows share whole
  latents, so there is no odd-or-even quirk, and mixing them removes 80% of a window
  boundary's jump, with no softening, for about 9% more compute on the clip measured, and an
  estimated 12% on long shots ([stitching.md](../../research/docs/stitching.md)).
- **No chunks, no caches.** Streaming keeps RAM flat, and one process runs the whole job.
- **No prepended frames.** Only a shot's first frame is encoded alone, right after its cut,
  where it is least visible; numz has one at every batch. Prepending frames to it was measured
  and not kept: it costs 2–8% more GPU time on animation, and takes 0.6–2.8 dB off that frame's
  closeness to the original on 7 shots of 11
  ([cuts.md](../../research/docs/cuts.md#a-shots-first-frame-prepending-mirrored-frames)).
- **No short last batch.** Windows are balanced: 21 latents under a cap of 6 run as windows of
  6, 6, 6, 6 and 5.
- **No memory options to tune.** The planner fits the GPU from its free memory: the window,
  the swapped blocks, the tiles. They stay yours to fix ([GPU memory](#gpu-memory)).

### numz's options, one by one

| numz option | seedvr2x |
|---|---|
| `input` (a video, an image or a directory) | one video file, or one picture (PNG, JPEG, WebP, TIFF, BMP or a GIF of one frame), told by its content ([still pictures](#still-pictures)); a directory is refused: of segments, with the three ways to join them back into one file ([the two workflows](#the-two-workflows)); of pictures, with both ways, a still picture a run each and a video's frames joined first into one lossless video, with the ffmpeg command where the frames allow it |
| `--output` | `-o`, required: a `.mkv` path gives the finished file, another video suffix being refused; any other path is a directory of output segments, new or empty, or an unfinished job's, which the same command resumes ([the two workflows](#the-two-workflows)); for a picture, a new `.png` or `.webp` file; there is no default `output/` directory |
| `--batch_size`, `--temporal_overlap`, `--prepend_frames`, `--uniform_batch_size` | gone: shots, windows and the mixing of shared latents replace them, sized by the planner; `--window` caps the windows, in latents: a batch of 4n + 1 frames is a window of n + 1 latents, so `--batch_size 49` is `--window 13` |
| `--chunk_size`, `--cache_dit`, `--cache_vae` | gone: one process for the whole job, streaming |
| `--vae_encode_tiled`, `--vae_decode_tiled`, `--vae_encode_tile_overlap`, `--vae_decode_tile_overlap` | no switch: each pass is tiled when its untiled run doesn't fit the card, in the largest tiles that do, with an overlap fixed at 64 px (numz's default is 128); `--encode-tile 0` and `--decode-tile 0` pin an untiled pass ([GPU memory](#fixing-a-choice-yourself)) |
| `--blocks_to_swap`, the tile sizes, the offload devices | chosen by the planner; `--swap-blocks`, `--encode-tile` and `--decode-tile` fix them, exactly or refused; no offload device to name |
| `--compile_dit`, `--compile_vae` | `--compile`, the VAE alone, opt-in ([compiling the VAE](#compiling-the-vae---compile)): numz's compiled VAE takes twice its memory, its exclusion of the causal convolutions never taking effect, and the DiT isn't compiled in version 0.1.0, which would compile again at every new window length |
| `--attention_mode` | gone: PyTorch's SDPA, the one kernel ([attention](#attention)) |
| `--color_correction` | `--color-correction`: `split` by default, or `none`; numz's `lab`, `wavelet`, `wavelet_adaptive`, `hsv` and `adain` are gone |
| `--input_noise_scale` | gone: numz's own addition, which only degrades |
| `--latent_noise_scale` | gone from version 1: ByteDance uses 0 |
| `--seed` | `--seed`, kept |
| `--resolution` | `--resolution`, the output's short side, 1080 by default, numz's |
| `--max_resolution` | dropped from version 0.1.0: the short side is the one size asked, and a size that doesn't fit is refused, naming the largest that does |
| `--skip_first_frames`, `--load_cap` | gone: no option takes part of a source; cut the part you want with ffmpeg first and give that file as the source. `--until` stops a job at a set time, which is not the same ([stopping at a set time](#stopping-at-a-set-time)) |
| `--swap_io_components` | gone: `--swap-blocks` swaps whole blocks only; the DiT's other parameters (0.16 GiB) leave the GPU with the model when the plan sends it away for the VAE's passes, where numz's option left every unswapped block on the GPU through the decode ([bug 12](../../research/bugs/12-swap-io-dit-leak.md)) |
| `--tile_debug` | gone: in place of numz's picture of the tiles, the plan's lines say each pass's tiles, their size, overlap and count ([the plan, line by line](#the-plan-line-by-line)) |
| `--compile_backend`, `--compile_mode`, `--compile_fullgraph`, `--compile_dynamic`, `--compile_dynamo_cache_size_limit`, `--compile_dynamo_recompile_limit` | gone: `--compile` takes no tuning. It keeps numz's settings (inductor in its default mode, not full-graph, static shapes), with inductor's deterministic mode kept on and the recompile limits raised to hold every shape the job meets, numz's 128 being too few at 4K ([compiling the VAE](#compiling-the-vae---compile)) |
| `--debug` | `-v`, `--verbose` ([the lines](#the-lines)) |
| `--output_format`, `--video_backend`, `--10bit` | `--format`: FFV1 masters (`yuv420p10le` by default, `gbrp16le`) or 16-bit PNG; for a picture, a 16-bit PNG, an 8-bit one (`png8`) or a lossless WebP |
| `--dit_model`, `--model_dir` | `--dit-model` and `--model-dir`, the sharp 7B by default; version 0.1.0 runs the two 7Bs in float16, and in int8 and in the dynamic GGUF from seedvr2x's own files, any 3B, fp8 or other GGUF file refused; the files come from seedvr2x's own Hugging Face repository, pinned; no model file is ever deleted |
| `--cuda_device` | one device per process |

## The two workflows

Both take the source, one video file: any codec ffmpeg decodes, as it is, with no intermediate
master to make first. They differ only at the end.

- **A file in, a finished file out.** `-o film.1080p.mkv` gives one file: the upscaled video,
  joined from its segments by stream copy, with every other stream of the source (audio,
  subtitles, chapters, attachments, cover pictures), as ffmpeg's own remux of the source holds
  them. Each segment's duration comes from its frame count and every timestamp sits on the
  frame grid, so the video keeps the source's timeline, frame for frame. Joined carelessly, the
  video drifts: 46 ms behind the audio over a 163-segment episode, in sptenc's measurements.
  [The finished file](#the-finished-file) says how it is made and checked.
- **The source in, a directory of segments out.** Any `-o` that isn't a video file's name is a
  directory, new or empty, or an unfinished job's, which the same command resumes: the output
  segments, their checksums and the job's record ([the files of a job](#the-files-of-a-job)).
  It is what `sptenc encode <dir> <out> -f <source>` takes, or `sptenc concat` for one master.
  The default master, 10-bit 4:2:0, is the format sptenc takes as it is, with no conversion.

A video suffix other than `.mkv` (`.mp4`, `.mov`, `.m4v`, `.avi`, `.webm`, `.ts`, `.m2ts`,
`.mts`, `.mxf`, `.nut`, `.mpg`) is refused as `-o`, and so is the source itself; `.mkv` is
refused with `--format png`, whose frames go to a directory. `.png` and `.webp` name a picture's
output, and are refused for a video.

**Output segments follow sptenc's rule.** The cuts give the segments, then each segment
shorter than the minimum (5 seconds by default, `--min-segment`) is merged into its shorter
neighbour. The rule counts in frames: 5 seconds are 120 frames at 24000/1001.

- The merge costs no quality. A segment can hold several shots, and the model still starts
  afresh at each cut inside it: the shots are the model's units, the segments the encoder's.
- It saves what short segments cost an encoder: a forced keyframe each, and too few frames to
  make up for it.
- `--min-segment 0` keeps a segment per shot.

**A directory of segments is no input.** Segments cut by another tool carry that tool's joins,
and those aren't all cuts: of an earlier split's 411 joins, 63 scored under the threshold
ffmpeg's scene detector takes for a cut
([scene-detection.md](../../research/docs/scene-detection.md)). A directory is refused, and the
message gives three ways to join segments split losslessly back into one file, each keeping
every frame at its place on the frame grid: ffmpeg alone, its command written out with each
segment's exact duration; `sptenc concat`; or, where no stream copy holds, a lossless remake.
A plain join by ffmpeg's concat demuxer gives every frame back, but each join's timestamps up
to 1 ms off, and such a file is refused once a frame lies half a frame from its place: after
21 to 68 joins at 24000/1001, by how the segments were made; none drifted at 25 fps, nor from
MP4 segments ([a frame rate its timestamps contradict](#a-frame-rate-its-timestamps-contradict)).

**A directory of pictures is no input either.** A still picture is upscaled one at a time, a run
each. A video's frames, a PNG segment of seedvr2x's among them, go as a video, joined first into
one lossless video at their frame rate, in their order; a run a frame would upscale each frame
alone. The message gives the ffmpeg command that joins them, FFV1 in Matroska at a rate you
choose, only where the file it makes is read as the frames are: every file of the directory a
frame named by its number in order, of one width and with no gap, all RGB PNGs of 8 or 16 bits
with no transparency, whose every sample the file keeps, or all colour JPEGs with their chroma
at 4:2:0 or 4:4:4, whose planes it keeps whole, read back within 3 of 255 levels of the still
path's reading of each JPEG (ffmpeg n9.0.2). Anywhere else, grey or transparent frames, mixed
kinds, gaps or other names, it says the way in words alone.

## How shots are found

Finding the cuts is the biggest lever on quality outside the model itself.

### Why cuts matter

- Each latent packs 4 frames, so a cut inside a group of 4 mixes both scenes in one latent.
- The VAE carries what it has seen from frame to frame, and windows are mixed where they
  overlap: across a cut, both would blend two scenes.
- Measured ([cuts.md](../../research/docs/cuts.md)): a missed cut costs the next shot's first
  frames, 5–31 dB·frames of PSNR-Y on four cuts of six. A false cut costs nothing measured:
  at most a small step in coarse brightness on a shot that was continuous.

So a missed cut costs more than a false one, and seedvr2x errs on the side of cutting.

### The detector

The detector is [TransNetV2](https://github.com/soCzech/TransNetV2), the official model. It
runs on the GPU during the first pass, on every frame, and gives each frame a probability of
being a shot's last. A cut is drawn after the peak of each run of frames that reaches the
threshold, 0.3 by default.

- **Every detection starts a shot, however short.** There is no minimum shot length: real cuts
  come 1–3 frames apart in action anime, and a short shot is better run alone than merged into
  its neighbour, from 1 frame on.
- **Chosen on labelled cuts,** 130 candidates in two rounds, drawn where detectors disagree
  and judged blind
  ([scene-detection.md](../../research/docs/scene-detection.md#rounds-1-and-2-pooled)).
  Against ffmpeg's scdet as usually run (threshold 10):

  | | TransNetV2 at 0.3 | scdet at 10 |
  |---|---|---|
  | Live action: cuts found | 98% | 25% |
  | Live action: detections that are cuts | 84% | 89% |
  | Animation: cuts found | 90% | 84% |
  | Animation: detections that are cuts | 82% | 62% |

  scdet takes every new drawing after a held one for a cut, so it fires in bursts: 351 per
  hour of animation, against TransNetV2's 19.
- **Why 0.3.** Against 0.5 it misses an estimated 92 cuts per hour of animation instead of
  122, and 19 per hour of live action instead of 70, for more false cuts (82% of animation's
  detections are cuts, against 89%). Below 0.3 the trade turns: at 0.2 or 0.15 each cut found
  costs 6 to 14 false cuts on animation and 14 to 21 on live action, and most of the misses
  score under 0.1, out of any threshold's reach.
- **The first pass's cost.** It decodes every frame once, in software, and the detector scores each.
  The decode alone runs at 730–2,360 frames per second on 1080p H.264 and 171 on an HEVC master
  ([seeking.md](../../research/docs/seeking.md)); the detector scores 810 frames per second on the
  first 96 GB card, its clock capped, 107 s per hour of source, and is then the slower of the two:
  the pass ran at 723–808 frames per second on five films. A 4-hour 4K film's pass stays about an
  hour. Against days of upscale, that is nothing.
- **Kept with the job.** The probabilities are saved with the first pass's record, so another
  threshold gives its cuts with no second decode, and a resumed job keeps its cuts.

### When it gets it wrong

- **Fast action anime** is its blind spot: it misses about 60–70 cuts per hour there (25–180
  at the ends of the estimate), cuts it scores under 0.1.
- **Fast camera work,** found in animation made natively in 4K: in a fast camera flight every
  frame differs from the last by as much as a cut does. Two real cuts there scored 0.207 and
  0.155, while a continuous shot in the same flight peaked at 0.232: no threshold separates
  them
  ([scene-detection.md](../../research/docs/scene-detection.md#native-4k-animation-cuts-inside-fast-camera-motion)).
- **Very short shots** can be missed: on a fast passage of an animated episode, two shots of 2
  frames and 1 scored their cuts 0.024 and 0.076, under the possible cuts' 0.1, so the list
  named neither; their frames, run inside the shot before them, ghosted at `maximum`. Most misses
  score so, beyond any threshold's reach: a cut added to the list by hand is the way (below).
- **Still pictures** can give false cuts. They cost no fidelity, but a step may show on a held
  drawing.

What you can do, from the lightest:

1. **`--cut-threshold P`**: lower where cuts go missing, higher where false ones show. Erring
   lower is the cheaper mistake. It is one of the job's settings.
2. **The possible cuts.** `--plan FILE` writes the cuts found to FILE and, commented, the
   possible ones: each run of frames peaking from 0.1 up to the threshold. Check them in a
   player, and uncomment the real ones. Expect about 250 possible cuts per hour of animation
   and 100 of live action, one real cut in 7 to 18 of them.
3. **A cut list of your own,** `--cuts FILE`, which replaces the detection: the planned list
   edited, or any list in the same format. `--cut-threshold` is refused with it.

### The cut list

`--plan FILE` stops before the upscale and writes the list. Sol Levante, a 4.4-minute short
made in 4K, has 61 cuts at 0.3 and 39 possible cuts (40 on its 960×540 copy); planned again
at 0.2, with no decode, 76 and 24. The list of its 960×540 copy, which this manual's examples run on, starts so:

```
# seedvr2x cut list of sollevante-540.mkv: 6314 frames at 24 fps
# Shot detector: TransNetV2, transnetv2.safetensors (SHA-256 bb8c8388), threshold 0.3
# Found: 61 cuts at 0.3 (62 shots), 40 possible cuts from 0.1 up to 0.3
#
# A line per cut: the frame it cuts at, the first frame of a shot, counted from zero;
# the shot detector's peak probability, on the frame before it; the time of that frame
# from the source's start, H:MM:SS.mmm, as a player shows it. seedvr2x reads the frame
# number, and a level's name after it, ignoring the numbers and times. A possible cut is
# a commented line: checking it is a jump to its time in a player.
# A level's name (standard, enhanced, maximum, deghost) at the end of a cut's line runs
# the shot from that cut at that level, every other shot at --quality's; a line
# `0 LEVEL` marks the first shot. A mark changed is another job once a unit is made.
# Uncomment a possible cut to keep it, delete a line to drop a cut, then run with --cuts
# FILE, this file.
215 0.598 0:00:08.958
454 0.863 0:00:18.917
# 456 0.109 0:00:19.000
467 0.331 0:00:19.458
519 0.920 0:00:21.625
```

- A line per cut: the frame the new shot starts at, counted from 0; the detector's peak
  probability, which it gives the frame before; and the cut frame's time from the file's start,
  rounded up to the millisecond (here at 24 frames per second).
- A possible cut is a commented line. Uncomment it to keep it; delete a line to drop a cut;
  add a line to cut somewhere else.
- seedvr2x reads the frame number: the first frame of each shot except the first, one per line,
  `#` for comments, the numbers and times after it ignored. A list from another tool needs
  nothing more. Times aren't read: only a frame number is exact.
- A level's name after the number marks the shot from that cut to the next: it runs at that
  level, and every shot with no mark at `--quality`'s ([a level per
  shot](#a-level-per-shot-marked-in-the-cut-list)).
- The probability is cut to 3 decimals, never rounded up: a cut that shows 0.300 reached the
  threshold.
- The file is read as UTF-8, whatever the system's language, a byte order mark at its start
  taken, as some Windows editors write one; a file in another encoding is refused naming the
  line.
- A list is refused for a first field that isn't a whole number, for a word after it that is
  neither a level nor a number or a time (a misspelt level among them), and for two levels on a
  line, naming the line; for a frame cut twice, naming both lines; and for a cut at frame 0, cuts
  that don't increase, or a cut past the source's last frame, naming the frame. An empty list is
  one shot.
- Where the source has frames missing, frame numbers count their filled places too
  ([missing frames](#missing-frames)), and the list's header says so.

Then run with `--cuts FILE`. `--plan` also leaves the job's record and frame index in the
output directory, or in `film.1080p.mkv.work` for a finished file: the same command without
`--plan` runs the plan with no second first pass, and another `--cut-threshold`, a `--cuts`
list or any other setting the first pass doesn't read plans it again from that record, with no
decode.

### Checking a cut in a player

The time on each line is there for this. Measured on VLC 3.0.24:

- VLC's Go to Time (Ctrl+T) takes whole seconds. Type the hours, minutes and seconds of the
  cut's time, then step a frame per press with E: the cut comes within the second.
- VLC doesn't step back (Shift+Left goes 3 seconds back).
- On a `.ts` file its seeks are rough: go a few seconds earlier, and play.
- **The playlists.** With the shots detected, `--plan FILE` also writes two playlists beside
  the list, named after it: with `--plan film.cuts.txt`, `film.cuts.txt.cuts.m3u8` for the cuts
  and `film.cuts.txt.possible.m3u8` for the possible ones. VLC
  plays an entry per cut, from a second before it to 3 seconds after, then goes on to the
  next by itself: no time to type. Each entry's title gives the cut's frame, time and
  probability:

  ```
  #EXTINF:-1,possible cut 456 at 0:00:19.000 (0.109)
  #EXTVLCOPT:start-time=18.000
  #EXTVLCOPT:stop-time=22.000
  sollevante-540.mkv
  ```

  A playlist names the source by its file name alone, so it plays from the source's directory:
  keep it there, or move it beside the source. On Matroska the cut fell inside its entry for 19
  cuts of 19; on MPEG-TS, for 14.

mpv lands on the cut frame from the list's time itself.

## The model

Version 1 runs ByteDance's SeedVR2 7B in float16, with its VAE in float16, and takes
seedvr2x's int8 and dynamic GGUF files of the 7B with `--dit-model`. ByteDance publishes two 7B
models of the same architecture, memory and time:

- **The sharp 7B is the default.** Judged by eye on 75 crops at 4K and 1080p, it was preferred
  or no different on 67 (preferred on 27, the regular 7B on 8). At 4K it invents less of the
  fine texture the eyes rejected with the regular 7B, whose skin came out "almost reptilian"
  on a grainy film. No measured guard gets worse: the same banding and colour, fewer colour
  fringes, less flicker. At ×2 to 1080p the metrics barely tell the two apart
  ([colour.md](../../research/docs/colour.md#step-6-the-sharp-7b-for-the-eyes)). Despite its
  name, it adds no more fine texture than the regular one there, on average.
- **The regular 7B is the reference** every check of seedvr2x is made against. seedvr2x's output
  of it was numz's CLI's, bit for bit, on 2026-11-04, padded as numz pads; since then seedvr2x's
  own outputs, in its own padding, are the references.
  `--dit-model seedvr2x_ema_7b_fp16.safetensors` runs it.
- **At other upscale factors** than ×2, the sharp 7B's lead isn't settled. The metrics side
  with it at ×1.5 (3 clips of 3) and mostly at ×3, and are mixed at ×4, where one clip is
  3.5 dB further from the original; no eyes have looked yet.

The files, where they come from and how they are checked are in the README's
[Model files](README.md#model-files); the [model card](https://huggingface.co/hekmon/seedvr2x)
has the table of every format. The int8 files hold the DiT's weights in 7.76 GiB in place of
15.35 ([below](#the-int8-files)). Version 0.2.0 brings the fp8 and NVFP4 files of both 7Bs and
the other GGUF types, each with its measured quality. The VAE stays in float16: its weights take
0.47 GiB, so a smaller file would save nothing, and its memory is the pictures it computes,
which tiling bounds.

### The int8 files

`--dit-model seedvr2x_ema_7b_sharp_int8_convrot.safetensors` or
`--dit-model seedvr2x_ema_7b_int8_convrot.safetensors` (8.3 GB): the two 7Bs, their block
matrices rotated before they are rounded to int8 and multiplied in 8 bits. Measured on
2026-11-15, the sharp 7B's int8 file against its float16 one, at `standard` and the same seed,
on the 96 GB card under Linux's driver, held to every size from 8 to 72 GB and whole, and on an
RTX 5090 under WSL2, from 8 GB to the whole card:

- **Closer to float16 than float16 itself at another seed.** 55.50 dB of PSNR-Y from float16's
  output on average at 1080p and 55.99 at 4K, 50.48 and 52.86 at the worst frame, where float16
  at another seed is 40.43 and 42.54 dB from it, 36.50 and 39.57 at its worst frame; on a third
  clip at 4K, 56.34 against 42.09.
- **It runs wherever float16 runs.** Every int8 job ran where float16's did, every step at or
  under its plan, and 4K was refused for both at 12 GB, and at 16 GB under WSL2. Its weights
  take 7.76 GiB in place of 15.35, and a swapped block 0.21 GiB of pinned system memory in place
  of 0.42, so the plan swaps fewer blocks: 2 to 13 fewer in the jobs measured on Linux.
- **No faster.** Under Linux's driver its windows take 17 to 30% longer than float16's, whether
  blocks swap or not, and the fewer blocks swapped don't buy that back: its jobs took 1.6 to
  5.5% longer at every size but one (a 4K job at 32 GB, 0.4% shorter by the rest of the job).
  Under WSL2's driver, where a swap costs more, no job was longer: the same time where its
  windows are float16's, less where it swaps fewer blocks (on the whole card its DiT took 33.8 s
  against 36.1 at 1080p, 98.1 against 111.0 at 4K).
- **Only an option.** The sharp 7B in float16 stays the default. int8's speed would come from
  its computation compiled, which comes with `--compile` in version 0.2.0.
- **What the plan says.** Its DiT line says that it counts a window's memory as float16's, plus
  int8's buffers: on the side of too much, int8's windows having peaked 0.41 to 0.46 GiB under
  their plan, where float16's peak 0.05 to 0.08 under theirs.
- **Refused where PyTorch computes in TF32.** The rotation is a float32 matrix product, which
  TF32 would round far beyond the figures above. PyTorch leaves TF32 off for those products, and
  seedvr2x never turns it on, but `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` in the environment forces
  it, and a program can turn it on in its own process. So an int8 DiT is refused, saying why,
  where the variable is `1`, read at the start before any model loads, `--plan` too, or where
  one of PyTorch's settings reads TF32 on as the DiT loads (the matmul's `allow_tf32`, the
  float32 matmul precision, or the per-backend precision); float16 and the GGUF run as before,
  and cuDNN's own TF32 is left as it is. The way out is in the refusal: unset the variable, or
  turn the setting off where it was turned on, or take the float16 file. The refusal's text, as
  the code words it:

```
seedvr2x_ema_7b_sharp_int8_convrot.safetensors: TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 in the environment has torch turn TF32 on for cuBLAS's float32 matrix products, and the int8 DiT's rotation is one: its codes would move far beyond those seedvr2x measured, so an int8 DiT doesn't run there. Unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE, or take --dit-model seedvr2x_ema_7b_sharp_fp16.safetensors
```

### The dynamic GGUF

`--dit-model seedvr2x_ema_7b_sharp_dyn.gguf` (4,757,129,024 bytes) or
`--dit-model seedvr2x_ema_7b_dyn.gguf` (4,757,055,264 bytes), the two 7Bs in the model card's 4 GB
tier: a ggml type per block matrix (Q3_K, Q4_K or Q5_K), every other tensor in float16. It is the
closest 4 GB file to float16 ([VALIDATION.md](../../models/VALIDATION.md)).

- **What it saves.** Memory, the host's above all. With every block swapped, the DiT's weights
  take about 4.5 GiB of pinned system memory in place of float16's 15, and a swap moves under a
  third of float16's bytes. It saves no VRAM where the VAE's floor binds (an 8 GB card at
  1080p). Measured on an RTX 5090 at 1080p, the DiT runs 10 to 15% slower than in float16, and
  the models load in half the time, read from a Windows drive under WSL2.
- **How it runs.** seedvr2x reads the file and dequantises it with its own code, written from
  GGUF's format and ggml's arithmetic (llama.cpp, MIT): each matrix is dequantised on the card
  just before its multiply, in float32, equal bit for bit to llama.cpp's own (its `gguf`
  package) on all 288 block matrices of both files. The file is recognised by its tensors and
  their types, read from its header before anything runs, and the log says what it is: `DiT
  seedvr2x_ema_7b_sharp_dyn.gguf: SeedVR2's sharp 7B DiT in seedvr2x's dynamic GGUF, its block
  matrices in Q3_K, Q4_K and Q5_K`.
- **Only an option.** The sharp 7B in float16 stays the default, and seedvr2x never changes the
  file by itself. Where float16 is short of the card's or the host's memory, the plan names the
  smaller files ([small cards](#small-cards)).
- **What the plan says.** Its DiT line:

```
plan: DiT: its weights in seedvr2x's dynamic GGUF, 4.43 GiB, under a third of fp16's; a window's memory counted as fp16's plus 0.07 GiB for the dequantisation's buffers; --dit-model names the file
```

### Attention

The DiT's attention runs on PyTorch's own SDPA, the one kernel: nothing to build or install, and
nothing lost.

- **Attention is a small share of the DiT's work** at SeedVR2's window lengths: 4 to 9% of the
  DiT's time measured (2 to 13.5% by its FLOP count, from short windows to the longest). No
  attention kernel can make the DiT faster than that share.
- **The kernels measured run the DiT in the same time.** On the first 96 GB card, at 1080p and 4K,
  on numz's code: SDPA, FlashAttention 2, SageAttention 2 and SageAttention 3 within 1.5% of one
  another, under the drift between back-to-back runs (up to 9%). SageAttention 3 never ran in
  SeedVR2's calls: windows of unequal lengths fall back to SageAttention 2. SageAttention took up to
  3 GiB more of the card. Each kernel's output differs from another's by 55 to 56 dB PSNR, which
  VMAF doesn't see ([attention.md](../../research/docs/attention.md)).
- **On seedvr2x's lean attention**, measured on an RTX 5090: FlashAttention 2 peaked at the same
  memory as SDPA to the MiB, and SDPA ran a 4K picture's DiT step in 2.80 s against 2.87, and a
  1080p window of 11 latents in 7.37 s against 8.16
  ([small-cards.md](../../research/docs/small-cards.md#flashattention-2-against-the-lean-sdpa)).
  So FlashAttention 2 went, and with it a long CUDA build per GPU generation.

## What the model does to a picture

SeedVR2 restores: it redraws the picture rather than enlarging it. That is what it is for,
and it changes what a measurement means. A metric that compares the output with an original
rewards a copy of that original's own blur and grain. seedvr2x uses such metrics as guards
against damage (colour drift, flicker, banding, artefacts), and eyes for the look.

### On live action

Measured ([numerics.md](../../research/docs/numerics.md)):

- The perceptual metrics side with the model over a plain upscale, and the pixel ones with
  the plain upscale.
- It redraws grain and detail of the right kind at the wrong place.
- Its grain follows its input's. From an input that kept a quarter of a film's grain, it gave
  back about half; from one that kept most of it, a little more than the original's.

### At 4K

×2 from 1080p, it redraws rather than enlarges
([colour.md](../../research/docs/colour.md#step-5-4k-on-clean-and-grainy-sources-and-a-detail-strength)):

- Metrics against an original put it behind a plain upscale, on clean sources as on grainy
  ones: on PSNR-Y and VMAF on every one of 17 shots (PSNR-Y 4–9 dB lower), on LPIPS and DISTS
  on most. It adds less banding than the plain upscale on 16 shots of 17, and the eyes prefer
  its redraw of lines and text.
- The regular 7B invents fine texture the eyes rejected. The sharp 7B, the default, invents
  less of it and keeps the redraw: 2.6–5.7 times the original's fine detail per kind of source
  on 13 shots, against the regular 7B's 3.4–7.3.
- A more compressed input changes neither.
- Clouds and smooth gradients from compressed sources can still show light artefacts.

There is no strength or detail option in version 1. What remains of the over-rendering goes
both ways with the content, and the one global blend measured washes lines out to the eye.

### Banded sources: `--deband`

An 8-bit source's smooth gradient comes in steps of one code, about 0.4% of the range, which no
eye sees in the source. On a dark animated sky both 7B models drew them as contour lines across
the gradient, at `standard` and at `maximum`, which the eye sees: most likely where a compressed
source leaves the steps as wide flat plateaus with hard borders, the grain that would hide them
taken off by its encoder.

`--deband` smooths the steps before the model sees them, at any `--quality`: ffmpeg's own
`deband` without its blur and with its four thresholds at 0.012
(`deband=1thr=0.012:2thr=0.012:3thr=0.012:4thr=0.012:blur=0`), on every frame the job reads,
brought to 16 bits first so that the values it puts between two codes are kept, then converted
to RGB as any read is. On that sky it brought the terraces under a plain bicubic upscale's, where
ffmpeg's `gradfun` left lines by the edges; without its blur it left less speckle along the
clouds' borders than with it, and kept most of the mountain's texture below. The thresholds are
0.012, under ffmpeg's default of 0.02: on animation the eye could not choose between the two,
and 0.012 moved 1.4 to 3.5% of the luma samples by more than an 8-bit code where 0.02 moved 3.8
to 8.2%, keeping the fine shadows of a painted short. The model's input keeps that smoothing
through its own casts and resize, whole in the dark tones where the banding was found: 99 to
101% of it on the study's scenes.

- **Advised for:** animation, once a short clip of the source run without it shows terraces
  ([animation](#animation)). The eyes took it on animation with banded gradients, and found it
  changed nothing on an animation that needed none.
- **What it costs:** some precision of the lines. At `deghost` the eyes saw it take from the
  drawing on four scenes of six (less precise lines on dark shaded animation and on a cel film,
  less precise small details on a painted short) and smooth only where the source was banded;
  `deghost` itself draws fewer terraces than packed frames. On live action its dark scenes lose
  detail to it. So it is never on by default.
- **Where it helps:** eight sources were scanned as the study's 540p re-encodes of them, the
  downscale and the encode making most of the bands, as they would in a low-resolution source:
  the banding found was in dark shaded animation and near-black haze with smooth gradients, and
  in some dark live action; not in bright animation with clean lines, nor in finely painted
  gradients.
- **What it touches:** the frames the model is given and the colour correction's reference, the
  input copies, which hold the frames the model saw; every read, a resume's too: a shot read from
  its first frame gives the frames a read from the start gives. The shot detector reads the
  source as it is, so the cuts are the same with it or without.
- **A setting of the job:** in its manifest, in the record of each output (`seedvr2x_deband`)
  and on a line of the plan. A resume with `--deband` given or left out otherwise than its job
  began is another job, refused naming the option, once a unit is made; a plan that has made
  none is planned again.
- **What it doesn't do:** seedvr2x doesn't tell a banded source by itself, so the plan never
  suggests `--deband`: the scores tried found the strongly banded scenes but missed the clip the
  option was made for. A picture refuses it, being read without ffmpeg, and so do sources in
  `yuv411p`, `yuv410p` or `yuv440p`, a chroma subsampling ffmpeg has no 16-bit format of.

## Several runs of a shot: `--quality`

`--quality` is the one option that buys quality with time. `standard`, the default, runs the
model once over each shot; `enhanced` runs it twice and `maximum` four times, each run with
the shot's grid of latents shifted by a frame, and keeps each frame from the run that rebuilds
it best. It costs 2 or 4 times the GPU time, and the memory of the longest run's windows.
`deghost` upscales each frame on its own ([below](#each-frame-on-its-own---quality-deghost)), at
about twice `standard`'s time, for animation whose fast scenes still ghost
([animation](#animation)). `--quality` is the level of every shot; a shot may take another,
marked in the cut list ([a level per shot](#a-level-per-shot-marked-in-the-cut-list)).

### Why one run isn't the best the model can do

The VAE packs a shot's frames 4 to a latent (after the first, which has one of its own), and
the 4 frames of a latent don't come back equal. The last of the 4 is rebuilt closest to the
original; the three before it come out further from it, and on fast motion they carry ghosts:
line art drawn twice. On 8 clips that have an original to compare with, a group's last frame was
the closest to it on all 8 by VMAF and LPIPS, and 0.8–5.0 dB of PSNR-Y above the group's second
on 7 of them ([numerics.md](../../research/docs/numerics.md#every-fourth-frame-the-latent-grid)).

At `standard` that shows: one frame in four comes out closer to the original than the three
before it, and looks sharper; played, the edges pulse, most on line art, dark scenes and motion.
Stepping a dark animation frame by frame at `standard` shows its edges sharper and lighter every
4th frame.

So `maximum` runs the shot 4 times, from its frame 0, 1, 2 and 3: every frame then ends a group
of 4 in one of the runs, or is a run's own first frame, packed alone, and is taken from that
run, where it is rebuilt closest to the original, at 4 times the GPU time. `enhanced` runs it
from frames 0 and 2, and takes each frame from the run where it sits third or fourth in its
group. Each run is a whole run of its own, windows, colour correction and all.

### What it gives

Measured on 8 clips at 1080p, against one run: `maximum` +2.01 dB of PSNR-Y and +10.4 of VMAF
before colour correction (+1.51 and +7.85 after `split`), on every clip beyond the spread of
seeds, from +0.06 dB on a slow pan over a near-flat sky to +3.96 dB on a dark anime clip, and
less flicker on every clip: the runs differ as seeds do, but don't flicker once mixed. To the
eyes, blind, the several runs' frames won on 8 stills of 8 ("the sharpest, the cleanest; the
other is way more blurry") and on 4 loops of 4, 2 of them hard to tell in motion. `enhanced`
gives 37–47% of `maximum`'s gain for half its time, and beat one run on 7 stills of 8
([numerics.md](../../research/docs/numerics.md#every-fourth-frame-the-latent-grid)).

Where it gains most and least:

- **Fast motion and line art gain the most,** at 1080p and at 4K. At 4K, on a fast tilt in a
  grainy cel animation, the eyes took `maximum` on every place shown ("way better: the other
  looks like a draft").
- **A slow pan over flat colour hardly gains,** and still shots change little.
- **At 4K, live action is mixed.** `maximum` came closer to the original on every shot measured
  ([numerics.md](../../research/docs/numerics.md#more-shots-and-a-second-seed)). The eyes took it
  on clean digital footage, a face in a helmet ("cleaner", "finer and more controlled
  details"); on the one grainy live-action film tried, they preferred `standard` more often:
  smoother skin, less noise. One film: try yours (below).

### Each frame on its own: `--quality deghost`

The packing that makes `maximum` worth its runs also blends drawings. On six shots of an
animated episode, where nearly every frame was a new drawing, the DiT put about a quarter of a
group's later frames' lines into its first frame at `standard`, and the eyes still saw ghosts at
`maximum` when played. `--quality deghost` upscales each frame of a shot on its own, in a
latent of its own, so that no drawing is packed with another:

- **What it does:** each frame goes through the model as a shot of one frame would: its own
  encode, its own step of the DiT, its own decode and colour correction against its own source
  frame. Every frame of a shot takes the shot's noise, its seed the shot's, so that the noise
  doesn't change from frame to frame where the picture holds still. Its source is read as it is;
  `--deband` applies to it as to any level ([banded sources](#banded-sources---deband)).
- **What it gave:** to the eyes, against `maximum`, sharper and firmer lines, better faces and
  no ghosting when played; a simpler, softer sky with fewer colour levels, a little noise in hair
  where `maximum`'s flat colours are clean, and a little flicker on a pan, less than
  `standard`'s. Against the original, at three seeds on 14 animation clips (6 at 1080p, 8 at
  4K), it followed the original from frame to frame more closely than `standard`, its coarse
  flicker lower on all 14 and its whole flicker on 11, and came closer by VMAF on 10 and by
  PSNR-Y on 9; it was further by DISTS on 9, by SSIM-Y on 6 and by LPIPS on 5
  ([numerics.md](../../research/docs/numerics.md#deghost-and-maximum-at-three-seeds)).
- **What it may change:** fine details that hold still may change from frame to frame. Each
  frame is redrawn alone, so nothing ties one frame's small details to the next's: the small
  text on a ticket a character holds changed at every frame, where at `maximum` it held still
  about 90% of the time and the picture was clean.
- **What it costs:** about twice `standard`'s time, measured over an episode on a 96 GB card and
  on an RTX 5090, a frame's memory, and no frames kept on disk between runs. `--plan` prints its
  time on your card with every level's. Its frames take tiles of at most 1280 pixels to encode
  and 832 to decode, within 6% of the fastest side measured, where the largest tiles measured ran
  7 to 34% slower and the whole frame 14 to 76% slower ([the plan](#the-plan)); the episodes were
  measured before that.
- **For animation:** no eyes judged it on live action, and its measures there are mixed: on 11
  clips, further from the original than `standard` by SSIM-Y on all 11, closer by VMAF on 8.
  Which level an animated source wants, and when to add `--deband`, is [animation](#animation)'s.

### An example: Sol Levante

The picture below is from [Sol Levante](https://opencontent.netflix.com/), an animated short
Netflix released under a free licence. A bird crosses a painted wave, fast, its beak open: each
panel is the same square of the same frame, to be read in order.

1. **The input,** what seedvr2x was given: the short's UHD master scaled down twice, to
   960×540, and compressed with x264, as a web video would be. It is enlarged without
   smoothing, so that its own pixels show.
2. **`standard`, `enhanced` and `maximum`:** seedvr2x's 1080p output at each level. The teeth's
   lines wobble at `standard`, a little less at `enhanced`, and keep the original's shape at
   `maximum`.
3. **The original:** the master scaled down once, to 1080p, before the input was made from it:
   what the input lost. No tool is given it; it is there to set each level against.

![The bird's teeth: the input, then standard, enhanced and maximum, then the original](images/quality-teeth.png)

*[Sol Levante](https://opencontent.netflix.com/), Netflix and Production I.G, CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Frames of the SDR UHD master, downscaled,
compressed and upscaled here to compare seedvr2x's --quality levels. Each panel is the same
square of the frame: 384 pixels of the 1080p ones, enlarged 3 times, and 192 of the input's,
enlarged 6 times. Click the picture for its full size.*

Against the original, over the 73 frames of each extract, `maximum` against `standard`:

| Extract | PSNR-Y | VMAF | LPIPS | Flicker (temporal error) |
|---|---|---|---|---|
| The bird across the wave (above) | +1.92 dB | +11.8 | −0.021 | 4.44 → 3.39 |
| A close-up pulling back fast | +1.50 dB | +10.1 | −0.017 | 6.88 → 5.76 |
| Trees against a sunset sky, almost still | +0.16 dB | +1.0 | −0.002 | 2.72 → 2.71 |

Higher PSNR-Y and VMAF, and lower LPIPS and flicker, are closer to the original.

### What it costs

- **GPU time:** 2 or 4 times `standard`'s. `--plan` prints the job's time at each level on your
  card before anything runs (`time at each --quality: standard about …, enhanced about …,
  maximum about …, deghost about …`), and at 4K a 45-frame shot took about 63 minutes at
  `maximum` against 15 at `standard`, on the first 96 GB card, its clock capped.
- **Memory:** the memory of the longest run's windows. A later run, starting a frame to three
  into the shot, can split it into fewer, longer windows than the first, and the plan counts
  every run's, so that a few jobs swap more blocks, take a shorter window, or are refused, where
  `standard` fits.
- **Disk:** the earlier runs' frames wait on disk until the last run's decode puts every frame
  in order, at 16 bits so that no byte of the master changes: up to half of the longest shot at
  `enhanced` and three quarters at `maximum`, 12.4 MB a 1080p frame and 49.8 MB a 4K frame, so
  37 GB for a 1,000-frame shot at 4K. The plan's `quality:` line gives it, and a job whose disk
  can't hold it is refused before the models load, its first pass kept.
- **It is a setting of the job:** a job that has made a unit is never resumed at another level.
  A plan, which has made none, takes another level without a second first pass.

The bird's 73 frames at `maximum` on an RTX 5090: the plan's line, then each run's units, named
by the frame it starts from.

```
05:52:56 plan: quality: maximum, 4 runs a shot, 8 in all, each frame from its best run: about 4 times standard's GPU time, the memory of the longest run's windows; 0.56 GiB of frames on disk for the longest shot; --quality standard or enhanced: 1 or 2 runs; deghost takes each frame on its own, for animation whose fast scenes ghost
05:55:15 time: about 4 min 20 s on this GPU as it runs now: 1 min 4 s for 8 encodes, 53 s for 8 windows, 2 min 23 s for the decode and write of 1 segment
05:55:58 shot 1/2, run 2/4 (from its frame 1), frames 1 to 62 (62), seed 42: encoded in 13.1 s, VRAM peak 19.88 GiB; about 3 min 48 s left, the job ending about 06:00
05:56:13 shot 1/2, run 2/4 (from its frame 1): window 1/1, latents 0 to 16, in 11.6 s, VRAM peak 21.80 GiB; about 3 min 38 s left, the job ending about 06:00
```

### Trying it on your own video

Before paying for a whole film, run an extract both ways and look at them, paused on motion and
in motion. A few seconds with fast motion or line art in them tell the most:

```
ffmpeg -ss 0:12:30 -i film.mkv -t 10 -map 0:v:0 -c copy extract.mkv
uv run seedvr2x extract.mkv -o extract.standard.mkv
uv run seedvr2x extract.mkv -o extract.maximum.mkv --quality maximum
```

A stream copy cuts at a keyframe, so the extract may start a little before 0:12:30. Then
`--plan` on the whole film prints what each level would cost there, before anything runs:

```
uv run seedvr2x film.mkv -o film.1080p.mkv --plan film.cuts.txt
```

### A level per shot, marked in the cut list

A level can be given to a shot alone: its name at the end of its cut's line runs that shot at
that level, and `--quality` is the level of every shot the list doesn't mark. So one job takes
`deghost` for the fast scenes that ghost and `maximum` for the rest, with one load of the models,
one plan and one finished file:

```
# the first shot, which starts at no cut, takes a line 0 LEVEL
0 maximum
215 0.598 0:00:08.958 deghost
454 0.863 0:00:18.917
467 0.331 0:00:19.458 deghost
519 0.920 0:00:21.625
```

```
uv run seedvr2x episode.mkv -o episode.1080p.mkv --cuts episode.cuts.txt --quality maximum
```

- **What a mark is:** one of the four levels, `standard`, `enhanced`, `maximum` or `deghost`,
  spelt as `--quality` takes them, after the frame number, the probability and the time around it
  ignored. A word that is no level, and two levels on a line, are refused naming the line, so that
  a misspelt level can't pass unseen. `0` alone is still refused: the first shot is marked by a
  line `0 LEVEL`.
- **What each shot gets:** its frames are those of the same shot in a job at its level alone,
  with the same plan's tiles. `--deband` stays the whole job's. `--window` caps the windows of the
  shots that have some, and is refused only where every shot is at `deghost`.
- **What the plan says:** its quality line names each level with its count of shots, and its
  time counts each shot at its own level; `--plan` prints both before anything runs, beside each
  level's time for the whole job. `--plan FILE` writes a list given back with its marks.
- **A mark changed** is a changed cut list: before the job's first unit, its plan is made again
  from its record, with no decode; once a unit is made, it is another job, every shot made again.
  Choose the marks on short clips before the long run ([animation](#choosing-on-short-clips)).
- **The marks are yours:** seedvr2x marks no shot by itself, from the source or from an output.
  Two studies looked for a rule that tells the shots that ghost from the source. The second,
  fitted on an episode's two ghosting shots, missed all three shots of a passage of it that the
  eyes then saw ghost at `maximum`, each on one or two of its frames: a score for a whole shot
  misses a ghost on a few frames. So the eyes choose, on short clips.
- **The level changes how many frames ghost, not the ghost:** on a fast shot whose drawings are
  held two frames each, of three frames in a row the first ghosted at `standard` alone, the second
  at `standard` and `enhanced`, the third at all three packed levels, alike. So `maximum` can leave
  a ghost on a frame or two; on that passage, `deghost` left none.
- **A shot the detector missed** takes no mark of its own: its frames run inside the shot before.
  Where a very short shot ghosts at its neighbour's level, add its cut to the list by hand (a line
  of its first frame's number, and the level after it), as for any missed cut ([when it gets it
  wrong](#when-it-gets-it-wrong)).
- The record in each output keeps `--quality`, and names each level the list marks with its count
  of shots ([the record](#the-record-in-each-output)).

## Animation

An animated source meets three things the model does, and seedvr2x has an answer to each. The
deband applies to a whole job and `--quality` to every shot the cut list doesn't mark, so try
them on short clips of your source first.

### What the model does to it

- **The pulse, at `standard`.** The VAE packs a shot's frames four to a latent and rebuilds the
  last of each four closest to the original, so one frame in four comes out closer to the
  original than the three before it, and looks sharper: played, the edges pulse, most on line
  art, dark scenes and motion ([why one run isn't the best](#why-one-run-isnt-the-best-the-model-can-do)).
- **Ghosts, in fast action.** Where nearly every frame is a new drawing, the model blends the
  drawings a latent packs: on six shots of an animated episode at `standard`, a group's first
  frame carried about a quarter of its later frames' lines. Played, lines show twice.
- **Terraces, on smooth gradients.** An 8-bit source's smooth gradient comes in steps of one
  code, which no eye sees in the source; the model draws them as contour lines across a dark sky
  or a shadow ([banded sources](#banded-sources---deband)).

### What each answer does, and costs

- **`--quality maximum`** runs each shot four times, its grid of latents shifted a frame each
  time, and takes every frame from the run where it is rebuilt best: the pulse gone, the picture
  clean and steady. Four times `standard`'s GPU time, the memory of the longest run's windows,
  and disk for the frames waiting between the runs ([several runs of a
  shot](#several-runs-of-a-shot---quality)). The
  eyes still saw ghosts at `maximum` in fast action, played.
- **`--quality deghost`** upscales each frame on its own, in a latent of its own, from the shot's
  noise: no drawing is packed with another, so no ghost ([each frame on its
  own](#each-frame-on-its-own---quality-deghost)). About twice `standard`'s time, measured over
  an episode on a 96 GB card and on an RTX 5090, and a frame's memory. Against `maximum`, the eyes
  saw sharper, firmer lines, better faces and no ghosting when played; a simpler, softer sky with
  fewer colour levels, a little noise in hair where `maximum`'s flat colours are clean, and a little
  flicker on a pan. Fine details that hold still may change from frame to frame: each frame is
  redrawn alone, so nothing ties one frame's small details to the next's. The small text on a ticket
  a character holds changed at every frame, where at `maximum` it held still about 90% of the time.
- **`--deband`** smooths a smooth gradient's one-code steps before the model redraws them as
  terraces, with either level. It costs some precision of the lines: at `deghost` the eyes saw it
  take from the drawing on four scenes of six (less precise lines on dark shaded animation and on
  a cel film, less precise small details on a painted short), and smooth only where the source
  was banded. `deghost` itself draws fewer terraces than packed frames: on a dark sky, 0.52 by the
  study's terrace measure against 0.61 at `maximum`. So it is off by default, and worth taking
  only where a clip run without it shows terraces ([banded sources](#banded-sources---deband)).

### Choosing, on short clips

1. Cut a few seconds of each kind of scene the source has (below): a dark gradient, such as a
   night sky or a shadow; a fast scene; and a held scene with fine details, such as small text
   or thin lines.
2. Run them at `--quality maximum`. Where the picture is clean, keep it.
3. Where terraces show, add `--deband`.
4. Where fast scenes still ghost, mark their shots `deghost` in the cut list and keep `maximum`
   for every other shot ([a level per shot](#a-level-per-shot-marked-in-the-cut-list)); or, where
   most of the source ghosts, take `--quality deghost`. `--deband` only if terraces show there
   too.

Then `--plan FILE` on the whole source writes its cut list: mark the fast scenes' shots there,
add by hand the cut of a very short shot the list misses, and run with it. seedvr2x chooses no
shot's level by itself: which shots ghost is for your eyes
([a level per shot](#a-level-per-shot-marked-in-the-cut-list)). The marks and the deband you
settle on run the whole job: a mark changed once the job has made a unit is another job, every
shot made again, so settle them on the clips first. `maximum` runs a shot four times and
`deghost` takes about twice `standard`'s time, and `--plan` prints each level's time on your
card, and this job's as marked, before anything runs. No eyes judged `deghost` on live action,
where its measures are mixed, so it is for animation until they do; on live action, the eyes
found that `--deband` took detail from dark scenes.

### Cutting a clip and comparing two runs

```
ffmpeg -ss 0:04:10 -i episode.mkv -t 8 -map 0:v:0 -c copy sky.mkv
uv run seedvr2x sky.mkv -o sky.maximum.mkv --quality maximum
uv run seedvr2x sky.mkv -o sky.deband.mkv --quality maximum --deband
```

A stream copy cuts at a keyframe, so the clip may start a little before the time given. Look at
the two in a player that steps frame by frame: paused on the gradient for terraces, played and
stepped on the fast scene for ghosts, played on the held scene for details that change. Side by
side in one lossless file, the first on the left:

```
ffmpeg -i sky.maximum.mkv -i sky.deband.mkv -filter_complex hstack -c:v ffv1 sky.side.mkv
```

## Lossless delivery

seedvr2x delivers the upscale, losslessly, and has no encoder options: no codec, no quality
setting, no preset. How the output gets compressed is your choice, with your encoder and its
flags: afterwards, from the master, or during the run with `--segment-cmd`.

### The formats

`--format` chooses among three, all written from the model's float frames, with no 8-bit
step:

- **`yuv420p10le`, the default:** an FFV1 master in 10-bit YUV 4:2:0, limited range, BT.709 at
  HD sizes. It is what encoders take. The conversion from the model's RGB happens once, here,
  exactly (white at 940). Left to whatever reads an RGB master, it can come out a little off:
  ffmpeg's default converter puts white at 943.
- **`gbrp16le`:** an FFV1 master in 16-bit RGB, the closest to the model. It is five times as
  big (measured with `lab`, the earlier correction), and meant for precision work and
  measurements on short samples, not for whole films.
- **`png`:** 16-bit PNG files, a directory per segment, frames numbered from `000000.png`.

`png8`, an 8-bit PNG, is a picture's alone ([still pictures](#still-pictures)); a video refuses
it.

The FFV1 masters have every frame a keyframe, a checksum per slice, and the source's exact
frame rate. The 4:2:0 master's colour is reduced with a bilinear filter, measured against
four sharper ones: the lowest colour error on every one of 8 clips
([numerics.md](../../research/docs/numerics.md#the-masters-chroma-420-kernels-and-zscales-slices)).

### `--segment-cmd`: your encoder, during the run

A lossless film is too big for most disks, and one pipe into one encoder can't be paused. So
seedvr2x runs your command once per output segment:

```
uv run seedvr2x film.mkv -o film.1080p.mkv --segment-cmd 'ffmpeg -i - -c:v libx265 -crf 16 {out}'
```

On Windows itself, in cmd or PowerShell, the command in double quotes:

```
uv run seedvr2x film.mkv -o film.1080p.mkv --segment-cmd "ffmpeg -i - -c:v libx265 -crf 16 {out}"
```

- **Its input:** the segment on its standard input, lossless and tagged: the master's own
  stream, FFV1 in Matroska, in the master's format (`yuv420p10le` by default, so your encoder
  converts nothing), with its colour tags and its exact frame rate.
- **Its output:** the file seedvr2x names, which `{out}` stands for. Write `{out}` bare, never
  in quotes: seedvr2x puts the name in, quoted for the shell. A command without `{out}` is
  refused.
- **It is run by `/bin/sh`,** never parsed; on Windows itself by cmd.exe, `{out}` put in in
  double quotes there (an output whose path holds `%`, which cmd would expand, is refused).
  Anything a shell runs will do, and a command that may need mending is best kept in a script
  that the option names.
- **Tried before any work,** at every start, a resume's included: the command is run on 5 black
  frames of the output's size, format and tags, in a scratch directory whose name holds a
  space, a quote and a dollar on purpose, so that a quoted `{out}` fails there and not hours
  later. Its line, with libx265 on a 1080p film: `--segment-cmd: tried on 5 black frames, 1920x1080
  yuv420p10le at 24000/1001 fps, in 0.3 s`.
- **Checked:** its exit status, then the frames of its file, decoded and counted against those
  written. A failure stops the run at that segment, saying the command's status and its last
  lines; the finished segments and the next shots' work are kept, and the same seedvr2x command
  resumes there, no model work done again.
- **For a finished file,** its files must be joinable: Matroska (with ffmpeg, an `{out}` ending in
  `.mkv`, which the name seedvr2x gives does), every frame at its time on the rate, and the same
  codec, size, format and settings from one segment to the next. The trial's file is asked too,
  so a command whose files can't be joined is refused before any work. A directory output asks
  nothing of them.
- **It is a setting of the job:** another command is another job. Refused with `--format png`.
- Disk use is then the compressed size, and a stop keeps every finished segment.
- The frames in those files are your encoder's: they get no checksum from seedvr2x, and
  `seedvr2x verify` counts them ([integrity](#integrity)).

This is why output segments last 5 seconds at least: an encoder pays for each short segment
with a keyframe it can't make up for.

## The finished file

`-o film.1080p.mkv` names the finished file. Until it is whole, the job lives in a work
directory beside it, `film.1080p.mkv.work`, a job directory in every respect
([the files of a job](#the-files-of-a-job)): made and locked at the start, so that a second
run to the same file is refused, and resumed by the same command.

**Refused before any work.** The finished file takes every other stream of the source, and
drops or converts none in silence, a data stream aside (below). So at every start, before the
first pass, seedvr2x tries each of the source's other streams into Matroska with ffmpeg itself,
then rehearses their whole remux, which would otherwise fail only at the job's end, every
segment made. A line says what it reads, and for at least how long:

```
03:34:13 clip.mkv: the source's other streams (audio, subtitles, a cover) copied once ahead, so that one the finished file can't take is found now, not after the night's work; reading its 12 MiB, under a second
```

It takes 2 to 3 minutes on a film of 33 GiB, and 6 minutes on a Blu-ray rip of
18.5 GB read through WSL2. Its result is kept in the job's record with the ffmpeg it ran with,
so that a resume under the same ffmpeg doesn't pay it again. It refuses, naming the stream and
giving the remux that mends the source:

- an audio, subtitle or caption stream Matroska can't hold: MP4's `mov_text` subtitles (the
  remux converts them to SubRip, their text and times kept, their styling lost), Blu-ray PCM
  (rewrapped as it is, nothing lost), DVD PCM, CEA-608 captions;
- anything ffmpeg warns of in that remux;
- a stream that starts before the file's start, by which Matroska's muxer would move every other
  stream, the video off its grid with them;
- a first video frame before the file's start, found by the first pass.

A directory output takes every such source: its segments are then muxed with the source's
streams by your own tools.

**A data stream Matroska can't hold** (a MOV's timecode track, an MP4's chapter track, an MPEG-TS
data stream) is left out of the finished file instead, with a warning at every start that names
it and gives ffmpeg's reason. The source's chapters are copied all the same, and the assembly's
line says what was left out. Captured from the tests, on a MOV with a timecode track:

```
WARNING film.mov: Matroska can't hold one of its data streams, which is left out of the finished file: stream 1 (data): ffmpeg says "Only audio, video, and subtitles are supported for Matroska."
```

**A cover picture** (MakeMKV adds one to every file it writes) is attached to the finished file as
Matroska holds one, its file name, type and bytes the source's, and checked against the source's
once the file is written. An MP4's cover is attached the same way, as `cover.jpg` or `cover.png`;
one neither JPEG nor PNG, with no file name and type of its own, is refused, with the remux that
leaves it out.
ffmpeg's own remux would turn it into a second video track of one frame, which players list.

**The assembly** is the job's last unit, made once the last segment is finished, or by a later
run of the same command, which loads no model. One ffmpeg process joins the segments by stream
copy, every frame on the grid: frame k at the source's first frame's time plus k frames,
rounded once to Matroska's millisecond. The video's timestamps are then the source's, less the
source's start time, as ffmpeg's own remux writes them. The other streams come as that remux
holds them: packets, chapters, languages, titles, dispositions, attachments, the video in the
source video's place.

**The segments' bytes are checked first.** Each segment's SHA-256 is recorded when it is
finished, and every one is read again before the join, said in a line, since that read is
otherwise silent: on a slow disk, half an hour or more for a two-hour film's masters. A
segment damaged or missing since (the disk, or another program) is recorded unfinished, and the
run that finds it makes it again at once, its shots encoded, upscaled and decoded again, with a
warning that ends `its bytes changed since it was finished (…): the disk or another program is
to suspect; made again now`. Damaged a second time, the run stops (exit 1). A run that has
loaded no model, the assembly alone left to it, stops instead (exit 1), naming the segment: the
same command then makes it again and assembles. A finished segment found missing or of another
size at a start is made again the same way, said in the same warning.

**Proven before it is put in place,** without a decode: each video packet is the one the join
read, at its place on the grid, with the first segment's codec headers; every other stream's
packets equal a remux of the source's; the attachments and the chapters are the source's. A
failure removes the partial file and keeps the segments. Then, each step safe to stop after:
the file put in place, its checksums written beside it (`film.1080p.mkv.crc32`, one per frame),
the job's manifest beside it (`film.1080p.mkv.manifest.json`), the work directory removed. Its
lines, on a clip with an audio track and a cover:

```
03:38:47 checking the bytes of 1 segment, 45 MiB, under a second
03:38:49 clip.1080p.mkv: assembled, 45 frames of 1 segment with its audio and its cover picture, and 0 chapters of clip.mkv, 45 MiB: joined in 0.7 s, checked by its packets in 0.5 s; the other streams at most 0.04 s ahead of the video in the file
03:38:49 wrote clip.1080p.mkv: 45 frames from 1 segment, with its audio and its cover picture, and 0 chapters, assembled in 1.4 s
03:38:49 clip.1080p.mkv.work: removed, its job assembled
```

**No ffmpeg is left behind.** Every ffmpeg and ffprobe seedvr2x starts ends with it, however
seedvr2x ends, a kill included: the kernel ends them (Linux's `PR_SET_PDEATHSIG`), so a killed
run leaves no join writing. Your `--segment-cmd` is the exception: it ends at its input's end,
its file discarded.

**Then the job is finished, and says so.** The manifest beside the file is its record. The same
command again makes nothing: it compares the model files and the source with that record by size
and modification time, reads neither where both match, and says so within seconds (3 s on an RTX
5090, where a start with work left reads the model files for over a minute as they load):

```
03:38:54 clip.1080p.mkv: finished already, its 45 frames
```

A model file or a source whose size or time differs is hashed again first; one whose content
changed, or another setting, makes it another job, refused. Another job to that name is refused,
and a `.mkv` that has no manifest beside it is never replaced. To make a finished file again,
with other settings, remove both the file and its manifest, or choose another `-o`.
Run in another environment, a finished file says the difference in one line, makes nothing and
keeps its record, no flag asked.

**Disk:** while it is assembled, the segments and the file sit side by side, the masters in the
work directory beside the file, about twice the master, and the other streams twice more while
they are compared. The plan's `disk:` line says it at the start ([disk use](#disk-use)). Without
the room the run stops before the join, saying how much more it needs, every segment kept, and
the same command assembles later.

## Still pictures

The same command upscales a still picture. The source is told by its content, never by its name,
and a picture takes its own path, with the video's models, tiling and colour correction and none
of a job's machinery: no shots, no work directory, nothing to resume.

```
uv run seedvr2x photo.jpg --resolution 2160 -o photo.2160p.png
```

- **What is read:** PNG (RGB, palette or grey, at 8 or 16 bits), JPEG, WebP, TIFF, BMP and a GIF
  of one frame, with no ffmpeg, which a picture neither needs nor checks. Grey and palette
  pictures are expanded exactly to RGB for the model, and a grey picture comes back grey in a
  PNG, as three equal planes in a WebP, which has no grey mode. An alpha plane opaque at every
  pixel is dropped, said in one line, nothing of the picture changing. An MPO, a camera's stereo
  pair or a photo with an HDR gain map, is read as its first image, a warning saying what is
  left out. A 16-bit colour PNG is read by TorchCodec's decoder, which `uv sync` installs (the
  library's extra `files`): where it is missing or doesn't load, that PNG is refused as the
  environment's, saying how to install it, never as a damaged picture.
- **What is refused,** each with its reason: a picture of several frames (an animated GIF, APNG
  or WebP, JPEGs one after another, a TIFF's pages), with the ffmpeg command that makes a video
  of it (for a TIFF's pages, save each as a file of its own); a camera's raw file (DNG, NEF, CR2
  and the like), to develop first; a 16-bit TIFF, with the command that makes a 16-bit PNG of
  it; a picture with any pixel not opaque, whose hidden colours the model would redraw; CMYK and
  the other modes; a PNG whose cICP chunk says an HDR transfer (PQ or HLG); a picture over
  178,956,970 pixels, twice Pillow's limit against decompression bombs, where it refuses to
  decode, with the command that makes a smaller one (a picture between the two is read, said in
  one line); a damaged file. JPEG XL, AVIF and HEIC aren't read in version 0.1.0 ([refused
  sources](#refused-sources)).
- **The output:** `-o` names a new `.png` file, 16 bits, all the model made, or 8 bits with
  `--format png8`, rounded to the nearest code; or a new `.webp` file, lossless and 8 bits,
  which takes no `--format`: 28 and 42% smaller than the 8-bit PNG in the two cases measured, a
  grainy picture and a smooth one. A WebP refuses a source stored at 16 bits, and one with a
  cICP, cHRM or gAMA chunk and no profile, before any model loads, and an output side over
  16,383 px, its limit, once the picture is upscaled; each refusal names `.png`. Another
  extension is refused, with the command that converts the PNG, and so are a directory, the
  source itself, a file already there and a missing directory: nothing is replaced. The file is
  written whole.
- **Colour, orientation and metadata:** the stored values are processed, never converted, as a
  video's are. The source's ICC profile is carried unchanged, and, in a PNG, the source's colour
  chunks (cICP, cHRM, gAMA, sRGB) as they are, a WebP holding the profile alone; a picture with
  neither is sRGB, as viewers take it. A picture stored turned (an EXIF orientation) is upscaled
  as stored, then turned upright, exactly, and written with no orientation. Nothing else of the
  source's metadata is carried, no camera, date or place; the file holds seedvr2x's record ([the
  record in each output](#the-record-in-each-output)).
- **Size:** `--resolution` is the short side, 1080 by default as for a video, and a size given
  is taken as asked, smaller than the picture included. Where the default makes the output
  smaller than its source, a line says so and names the `--resolution` that keeps its size: a 12
  MP photo, 4032×3024, comes out 1440×1080 by default.
- **The model on one picture:** it is encoded alone, as a shot's first frame is, its noise drawn
  from `--seed` ([seeds](#seeds-and-reproducibility)).
- **The plan:** one latent, so no window: the blocks swapped and the VAE's tiles are its
  choices, printed at every run, with the smaller DiT files' line where one would swap fewer
  blocks ([small cards](#small-cards)). `--plan` alone, with no file, prints it and stops,
  loading and writing nothing. `--encode-tile`, `--decode-tile` and `--swap-blocks` pin it, as
  for a video.
- **The options a picture takes:** `-o`, `--format` (`png` or `png8`), `--model-dir`,
  `--dit-model`, `--vae-model`, `--resolution`, `--plan` alone, `--seed`, `--color-correction`,
  `--input-sar`, the three pins and `-v`. Every other is refused, saying why, never ignored: a
  picture has no shots, segments, frame rate, windows, job to resume or time to stop in.
- **The model files** are checked as a video's are, by their load
  ([README](README.md#model-files)). Many pictures go faster through the [image
  server](../imgserver/README.md), which loads the models once and keeps them on the GPU.

## The record in each output

Every master, finished file and picture carries seedvr2x's record of what made it, which holds
nothing of the source's but its size: the app and its version, the source's size and the
output's, the short side asked and the sample aspect used, the DiT's and the VAE's files by name
with their SHA-256, the seed, the colour correction, the tiles and the attention kernel (always
"sdpa", kept so that an output made before
says what made it), and for
a video its window cap, `--quality`, `--compile`, its cuts (the threshold they were detected
at, or, for a list given with `--cuts`, the SHA-256 of its cuts written one frame number a line,
a marked cut's level after its number and the first shot's mark first as `0 LEVEL`, not of the
file), the levels the list marks shots with, each with its count of shots (`marked_levels`,
`deghost:4`, only where it marks any) and, with `--deband`, the filter its frames were read
through. That
is what changes the output's bits, so an output can be made again from it, on the same GPU and
libraries. It is always written, with no option to leave it out, and
holds nothing personal: no path, no date, no machine. Beside it is the mark platforms read to
label a picture made or enhanced with a generative AI model, IPTC's digital source type
`compositeWithTrainedAlgorithmicMedia`.

- **A video:** tags on the video stream, named `seedvr2x_…` (Matroska writes them in upper
  case), on the masters and on the stream `--segment-cmd` reads, and on the finished `.mkv`,
  written by the assembly from the job whatever the segments carry. A job planned again on a
  resume says so (`replanned`). The masters' frames, packets and checksums are the same with or
  without them. A directory of PNG frames carries none: its manifest holds the record. The
  source's own video tags aren't carried, its language and title aside: they describe an encode
  that the redraw replaces.
- **A picture:** one XMP packet, in a PNG's `iTXt` chunk or a WebP's XMP chunk, and in a PNG the
  standard `Software` text too, for the tools that read no XMP.

## Disk use

**The output.** Per hour of 1080p at 24000/1001 frames per second, and four times that at 4K:

| Format | Per hour of 1080p |
|---|---|
| `yuv420p10le`, the default | about 100–135 GiB |
| `gbrp16le`, with colour correction (measured with `lab`, the earlier one) | 540–690 GiB |
| with `--segment-cmd` | what your encoder makes of it |

The 16-bit RGB master is that big because the corrected output fills its 16 bits: tens of
thousands of distinct values in a frame.

**During a run,** beside the output:

- **The input copies** the colour correction reads: about 32 MiB per second of 1080p source,
  for the shots of the segment being made, removed when it is finished
  ([the input copies](#the-input-copies)).
- **The saved units:** each shot's latent, removed once its windows are done, and each
  window's output, removed once the shot's segment is finished.
- **A tiled shot's scratch:** 12.7 MB per 1080p frame and 50.5 MB per 4K frame, in system
  memory up to an allowance, then whole in a file (`scratch.bf16`), for the one shot being
  encoded or decoded. The plan's `scratch:` line says which. A long shot makes it big: a film's
  end credits, one shot of 8,055 frames, take 95 GiB of it at 1080p.
- **With `--quality enhanced` or `maximum`,** the earlier runs' frames, for the shot being made:
  up to half of it or three quarters, 12.4 MB a 1080p frame and 49.8 MB a 4K frame
  ([what it costs](#what-it-costs)).
- **While a finished file is assembled,** the segments and the file side by side, on the
  file's own disk: the masters wait in its work directory, `film.1080p.mkv.work`, beside it.
  About twice the master ([the finished file](#the-finished-file)).

**Said before the run.** The plan's `disk:` line, in `--plan` and at every run's start, gives
the masters the job will write, twice that while a file is assembled, against the free space
of their disk, here a finished file's and a directory job's:

```
03:35:43 plan: disk: the masters at most 72 MiB, twice that, 144 MiB, while the file is assembled, and the source's other streams; 84 GiB free on its disk, enough
02:39:43 plan: disk: the masters at most 184 MiB in the output directory; 86 GiB free on its disk, enough
```

Until a first segment is written, the masters are counted at their largest, 135 GiB an hour of
1080p in `yuv420p10le`; after, from the segments written. Where they won't fit, the line ends
with how much is short, and a warning follows, never a refusal: the disk may be cleared as the
job runs. Short of room at the assembly, the run stops there, every segment kept. With
`--segment-cmd`, until a first segment is finished, the line gives the free space alone, your
encoder deciding the size; then it counts from the segments written.

**Checked before the run.** Once the plan is made, before the models load, the job's disk is
also checked against what it writes beside its manifest at its largest shot's peak: the frames
kept between runs and a scratch file. Short of that room, the job is refused, saying how much
each part takes and the ways out (make room, another disk, a lower `--quality`, free system
memory for the scratch), its first pass kept; `--plan` only warns. The input copies aren't
counted: their size follows the content.

**Once:** 17 GB of model files in Hugging Face's cache, the default's: the int8 DiT is 8.3 GB in
place of 16.5, the dynamic GGUF 4.8 ([README](README.md#model-files)).

## GPU memory

### What nvidia-smi shows

nvidia-smi can show the card nearly full while the job needs much less. PyTorch's allocator
keeps the memory it has freed reserved for itself, and trims it only when an allocation would
fail. The figures to read are the peaks seedvr2x logs for each unit, and those the plan
predicts. On Linux the allocator is PyTorch's own, with expandable segments: on a full card a
step short of room slows down and runs where PyTorch's plain allocator fragments and fails, and
on a 96 GB card `cudaMallocAsync` refused a long window's 31.65 GiB piece that the segments gave
(a choice to be measured further). [Under WSL2](#under-wsl2) and on a card
[another program uses](#a-card-another-program-uses-on-linux) seedvr2x also limits PyTorch to
the card; on a card nothing else uses it doesn't. [On Windows itself](#on-windows-itself), whose
PyTorch has no expandable segments, the allocator is `cudaMallocAsync`. seedvr2x
sets it through `PYTORCH_CUDA_ALLOC_CONF` unless you have set that variable or
`PYTORCH_ALLOC_CONF` (an empty one counts as unset).

### What else holds the card

The plan counts what is free when the job starts, and every resume counts again: what other
programs hold of the card is the job's to lose. A resume refused for want of the card's memory
names this section. To see what holds it:

- **On Windows, WSL2 included:** Task Manager's Details tab, with its "Dedicated GPU memory"
  column (right-click a column's header, then Select columns, to add it), sorted by it. A
  program closed to the system tray is still running and keeps its share: quit it from the tray.
- **On Linux:** `nvidia-smi`, whose process list gives each program's memory on the card.

On an RTX 5090 driving a Windows desktop, the desktop's share grew from 3.2–4.8 GiB to 9.0
over a few days, programs closed to the tray keeping theirs; with them quit, it went back to
4.0 GiB.

### Which phase sets the peak

A shot goes through three phases, and each has its own peak
([vram.md](../../research/docs/vram.md)):

- **The DiT's peak follows the window's length:** 15.9 GiB for the two models' weights on the
  card (the DiT's alone are 15.35 GiB), plus about 1 GiB per latent at 1080p and four times that
  per latent at 4K. This is where a card's memory turns into quality: a longer window means
  fewer joins in a long shot. Those are float16's weights: the int8 files hold the DiT's in 7.76
  GiB, the dynamic GGUF in 4.43 ([the model](#the-model)).
- **The VAE's peak follows the frame's size, not the shot's length,** since it works through
  the frames 4 at a time and keeps nothing of the shot on the GPU: about 19 GiB to encode and
  35 GiB to decode at 1080p, and four times as much at 4K, about 134 GiB for the decode. No card
  decodes a 4K frame whole, which is why 4K needs tiles: about 18 GiB with tiles of 1024 pixels.

### The plan

seedvr2x makes one plan per job, after the first pass and before the models load, and prints it
at every run, a line per choice ([reading a run](#reading-a-run)). A picture has a plan of its
own, of one latent ([still pictures](#still-pictures)).

- **From the memory free at the start,** less a margin of 0.6 GiB left to the desktop and other
  programs: the budget. What counts is what is free, not the card's size: a card that drives a
  desktop is judged by what it has left, and a 96 GB card half taken by another program is a
  48 GB one to seedvr2x. On a Linux card nothing else uses, the plan is made once: what another
  program takes later isn't planned for. [Under WSL2](#under-wsl2), and on a card
  [another program uses](#a-card-another-program-uses-on-linux), the plan counts on less, and
  each unit checks.
- **The window first,** the biggest lever on quality: the longest shot whole when it fits,
  else the longest window that fits, with the VAE off the GPU and as many blocks swapped as it
  takes. A card swaps blocks before it shortens a window.
- **Then the fewest swapped blocks** that hold that window. The planner never swaps 1 or 2:
  the two blocks being streamed take the GPU memory those would free.
- **Then the largest tiles,** for the decode, then for the encode, and none where the whole
  frame fits. The DiT leaves the GPU for the VAE's phases before a tile shrinks. Tiles are
  squares of 512 to 2048 pixels, in steps of 64, overlapping by 64, cut off at the picture's
  edges. A shot's frames take about the same time whatever the tile: within about 6% at
  `standard` on the 96 GB card. A frame upscaled on its own, at `deghost`, is the exception: its
  passes ran slower in the largest tiles that fit and slower still whole, so it takes tiles of at
  most 1280 pixels to encode and 832 to decode, the largest of those that fit, and the whole frame
  only where it is no larger. In tiles of those sides or near them its units ran 8.5% shorter on
  an RTX 5090 at 1080p (1088/832 against whole frames) to 19.6% on the 96 GB card at 4K (1280/832
  against a 2048-px decode).
- **Every VAE pass keeps 1.25 GiB of the budget free,** the VAE's room, for the large pieces of
  memory a pass asks for at once. Packed closer, a pass can run and give other frames without a
  word: cuDNN, refused a workspace, falls back to other kernels
  ([DESIGN.md](../../DESIGN.md#memory-planner)).
- **Then the system memory.** A plan the host's memory can't hold is changed before it is
  refused: the VAE stays on the GPU and more blocks are swapped, then the DiT stays on the GPU
  for the VAE's passes and their tiles shrink, then the window shortens. Each such line says
  so, with the figures (`shortened from 17 latents for the host's memory`).

The windows this gives a long shot at the two usual sizes, in latents, with the blocks swapped,
from the planner's own figures: on a card nothing else uses on Linux ("alone"), and on a run
held to the card ("held": [under WSL2](#under-wsl2), or beside [another
program](#a-card-another-program-uses-on-linux) on Linux), each from the free memory seedvr2x
found on the 96 GB card held to that size, about the size less 1.1 GiB, and on its whole card:

| Card | Free | 1080p, alone | 1080p, held | 4K, alone | 4K, held |
|---|---|---|---|---|---|
| 8 GB | 6.91 GiB | 10, 36 swapped | 7, 35 | refused | refused |
| 12 GB | 10.91 GiB | 18, 36 | 14, 36 | refused | refused |
| 16 GB | 14.91 GiB | 26, 35 | 20, 36 | 6, 34 | 5, 36 |
| 24 GB | 22.91 GiB | 41, 34 | 34, 36 | 10, 33 | 8, 34 |
| 32 GB | 30.91 GiB | 58, 34 | 48, 33 | 14, 32 | 12, 34 |
| 48 GB | 46.91 GiB | 86, 29 | 74, 25 | 23, 35 | 21, 36 |
| 96 GB | 94.27 GiB | 169, 12 | 169, 23 | 44, 19 | 44, 29 |

A held plan is the smaller at a size: it leaves 0.5 GiB to the rest of the card and each step a
reserve of its own beyond its peak. A window takes 5 latents at least (it shares 2 with each
neighbour and keeps one of its own). By the planner, the least free memory each size takes:

| Output | Alone | Held |
|---|---|---|
| 1080p | 6.58 GiB: its decode in 512-px tiles, the decoder's tail a frame at a time, a peak of 4.73 GiB, the VAE's room of 1.25 and the margin of 0.6 | 6.08 GiB: the same decode, a reserve of 0.85 beyond its peak, the VAE's room lowered to 0.5, and the 0.5 GiB left to the card |
| 4K | 11.64 GiB: the 5-latent window with every block swapped, a peak of 11.04 GiB, and the margin | 14.83 GiB: the same window, 3.29 of reserve beyond its peak, and the 0.5 GiB left to the card |

So a card of 8 GB runs 1080p, and 4K takes a card of 16 GB alone, over 16 GB held: a 16 GB card
beside a desktop, or under WSL2, had 14.36 to 14.68 GiB free.

The jobs run on those sizes (2026-11-11 to 15), the sharp 7B in float16 at `standard`: an 8 s
clip of three shots to 1080p, ×2 from 540p, and 120 frames to 4K, ×2 from 1080p. On Linux's
driver, the 96 GB card held to each size by a program holding the rest of it, alone, and beside
a desktop's share played by a program, 0.54 GiB growing to 1.1 and back; under WSL2, an RTX 5090
beside its own desktop, held to each size with room kept for the desktop, and whole. Each cell
gives the window, in latents, and the blocks swapped (at 1080p the clip's longest shot is 23
latents, which caps its windows from 16 GB up). Every step ran at or under its planned peak but
the 960-px decodes under WSL2, 3 to 14 MiB over it, inside their reserve (planned at their
measure since):

| Card | 1080p, alone | 4K, alone | 1080p, beside a desktop | 4K, beside a desktop | 1080p, WSL2 | 4K, WSL2 |
|---|---|---|---|---|---|---|
| 8 GB | 9, 35 swapped | refused | 7, 36 | – | 7, 36 | – |
| 12 GB | 13, 30 | refused | 13, 36 | – | 13, 35 | refused |
| 16 GB | 23, 32 | 6, 34 | 13, 27 | refused | 13, 26 | refused |
| 24 GB | 23, 13 | 9, 28 | 23, 23 | 7, 31 | 23, 22 | 7, 30 |
| 32 GB | 23, 0 | 12, 23 | – | 12, 35 | 23, 12 (whole card) | 9, 27 to 30 (whole card) |
| 48 GB | 23, 0 | 21, 26 | 23, 0 | 12, 0 | | |
| 72 GB | 23, 0 | 21, 0 | – | – | | |
| 96 GB | 23, 0 | 21, 0 | – | – | | |

(– not run.) On the 96 GB card, 1080p took 3.4 to 4.0 min and 4K 8.9 to 9.6 min at every size,
alone and beside the desktop: a smaller card costs little time there. The desktop's share was
never refused under the hold, none of its 288 requests; before the hold, the same desktop was
refused 5 to 18 times a 1080p run from 12 to 48 GB, and 4K ran out of memory from 16 to 48 GB
once it grew. Under WSL2, the whole card left 26.5 to 27.7 GiB to a run beside its desktop of
3.1 to 4.5 GiB, and both sizes ran with the hold's margin alone between them, 0.69 to 1.13 GiB
free on the card at the least.

- **Nothing caps a large card:** the memory a small card spends on swapped blocks and tiles
  goes, on a large one, to longer windows.
- **A size that doesn't fit is refused, never degraded.** No window goes under 5 latents: a
  window in the middle of a shot shares 2 with each neighbour and keeps at least one of its own.
  When the smallest window doesn't fit with every block swapped, or the smallest tiles don't,
  the job is refused before the models load. The message gives the free memory that size
  takes, what is free, and the largest output size that fits: 4K takes 11.64 GiB free, and 14.33
  counted on a held run, under the 0.5 GiB left to the card. A shot's length doesn't count on
  the card: a very long shot is bounded by the host's memory alone, its refusal naming the shot.

### Fixing a choice yourself

`--window N`, `--swap-blocks N`, `--encode-tile PX` and `--decode-tile PX` (0 for an untiled
pass) each fix one choice, and the planner makes the others around it. What you fix is taken
exactly or refused, never adjusted: the refusal names what fits, the longest window, the fewest
blocks or the largest tile.

- `--window N` caps the windows, 5 at least: no window is longer than N latents, and a shorter
  shot is still one window of its own length.
- `--swap-blocks N`, from 0 to 36: the DiT's last N blocks wait in system memory. 0 keeps every
  block on the GPU. 1 or 2 free nothing.
- `--encode-tile PX`, `--decode-tile PX`: a multiple of 64 from 512 up, or 0. A tile as large as
  the padded frame is refused (`--decode-tile 0` pins an untiled decode), and a tile above
  2048 px, the largest measured, is taken with a warning that its peak is a fit's.
- Of two pins that don't fit together, `--window` is refused while some cap fits the blocks
  pinned, `--swap-blocks` when none does.

A refusal reads like this (here `--window 40` at 1080p on a card with 22.51 GiB free):

```
--window 40: its longest window, 39 latents, takes 41.30 GiB of free VRAM with every block of the DiT swapped, and the driver reports 22.51 GiB free: the longest window that fits is --window 17
```

### A plan shapes the output a little

Its window lengths set where a long shot's joins fall, and its tiles where the picture is cut.
A larger card gives fewer joins and larger tiles.

- Windows change the output about as much as a change of seed does: 41.9 dB from the
  one-window run on one clip, where two seeds are 37–44 dB apart
  ([models.md](../../research/docs/models.md)).
- Tiles drift in colour, each as a whole, and more as they get smaller. The colour correction
  removes most of it ([colour correction](#what-seedvr2x-does-split)). A frame upscaled on its
  own, at `deghost`, moves further with its encode's tiles, most likely because the model
  redraws it from its latent: about 40 to 45 dB of PSNR-Y from a run untiled where the card
  allowed, its decode's tiles alone 51 to 55, where another seed moves it 36 to 38
  ([frame-tiles.md](../../research/docs/frame-tiles.md)). On crops of 5 clips
  with flat areas, tiled against untiled, the eyes saw no difference on 16 places of 37, took
  the untiled run on 7 and the tiled one on 6, by small margins ("hard to tell", "a little
  bit"), the rest undecided or nothing in them to judge.

So the plan is part of the job: its window cap and its tiles are recorded, as are your
`--window` and tile pins, and a resumed job keeps them ([resume](#resume)). Two runs with the
same settings and the same plan give the same output, bit for bit; swapping blocks changes no
bit, so `--swap-blocks` isn't a setting, and a resume may swap more or fewer.

## Small cards

seedvr2x is developed on a 96 GB card and made for cards of 16 to 32 GB too: its plans ran on
that card held to every size from 8 to 96 GB, alone and beside a desktop, and on an RTX 5090
under WSL2 from 8 GB to its whole 32, every step within the memory its plan gave it ([the
plan](#the-plan)). There, the plan decides whether a job runs at all, and it asks more of the
rest of the machine.

**What a small card asks of the host:**

- **Pinned system memory for what leaves the GPU:** 0.42 GiB per swapped block, 15.19 GiB with
  all 36, 15.81 with the DiT's other parameters and the VAE when the plan keeps the two models
  apart. A swapped block is copied to the GPU from pinned memory, which the system can't page
  out: 57 GB/s, against 18–25 from ordinary memory. Nothing is copied back, since the weights
  never change. Those are float16's figures: the int8 files halve them (0.21 GiB a block, 7.61
  with all 36), and the dynamic GGUF takes under a third (4.28 GiB with all 36).
- **A tiled shot's scratch,** up to its allowance in system memory: 12.7 MB per 1080p frame,
  50.5 MB per 4K frame. The allowance is half of what the host has left once the pinned copies
  and the shot are counted, and no more than the longest tiled shot needs; past it, a shot's
  scratch goes whole to a file on the job's disk. Where the host's memory can't be read, said in
  a warning, it is the longest shot's whole scratch, 8 GiB at most.
- **The process itself:** 2.3 to 2.5 GiB once the weights are loaded, flat whatever the job's
  length. The weights are read straight into place, never mapped, and hashed as they are read
  (the check of the model files): a load peaks at 1.1 GiB with nothing pinned, 7.5 with 6.38 GiB
  pinned, 16.3 with the 36 blocks'.

The plan counts all of this against the host's available memory, a container's limit
included. A job it can't fit, or whose copies the host won't pin, is refused before the run,
naming the memory it needs, part by part.

**The last rungs.** A job that fits no other way is planned again with what costs time and
nothing else, each said in a line of its own with its cost:

- **The decoder's tail a frame at a time,** where the decode is what doesn't fit: the decoder's
  last blocks, after its last temporal upsampling, run a frame at a time, their peak 20 to 27%
  lower, the decode 1.06 to 1.17 times as long. Its frames are the plain decoder's in tiles of
  640 to 896, 1024 and 1088 px, and other in tiles of 512, 576 and 960, the same in every run; a
  frame decoded on its own, at `deghost`, gave the same bits with it and without, where measured.
- **The VAE's least room,** under PyTorch's expandable segments on a held run, where it was
  measured: the room each VAE pass leaves free lowered from 1.25 GiB to 0.5, its decode about
  1.2 times as long.

A plan refused for its decode takes the tail, then the room too; one refused for its encode
takes the room, then the tail where the decode is short next. A refusal beyond them, or a pin's,
says the rungs its figure counts. `--compile` takes neither, unmeasured there: a compiled job only
a rung would fit is refused, saying that it runs without `--compile`.

**What a small card can't run:** a size whose smallest window or smallest tiles don't fit,
counted from what is free at the start, not from the card's size. 4K takes 11.64 GiB free on
a card alone, 14.83 on a run held to the card, and 1080p 6.58 and 6.08 ([the plan](#the-plan)):
an 8 GB card runs 1080p, and 4K takes 16 GB alone, more than 16 held.

**What to expect:**

- A 16 GB card can't hold the float16 DiT's 15.35 GiB of weights: it swaps most of its
  blocks, 26 to 34 of the 36 in the jobs measured.
- Below 48 GB, a 1080p decode only fits tiled; at 4K every card tiles it, the 96 GB one
  included.
- These cards also compute more slowly: an RTX 5080 has 84 compute units (SMs) where the
  96 GB card has 188. A job lasts longer there, and [resume](#resume) and
  [`--until`](#stopping-at-a-set-time) matter most.
- The smaller model files lighten the swapping: int8 and the dynamic GGUF
  ([README](README.md#which-file-to-use)), the others with version 0.2.0.

**The smaller files, named by the plan.** Where float16 or int8 is short, the plan names the
smaller files of the same 7B (for an int8 file, the dynamic GGUF), never taking one by itself:

- In a refusal for memory (the card's or the host's), after its words, the files that would plan
  the job, with their option and size, and only those that do. Where you gave `--model-dir`, it
  says once that the file goes there (the files are named as Hugging Face's repository has them,
  and only a file put in that directory is read there):

```
...; or a smaller DiT file that plans this job: int8 (--dit-model seedvr2x_ema_7b_sharp_int8_convrot.safetensors, 8.3 GB) or the dynamic GGUF (--dit-model seedvr2x_ema_7b_sharp_dyn.gguf, 4.8 GB)
...; or a smaller DiT file that plans this job, put in --model-dir: int8 (--dit-model seedvr2x_ema_7b_sharp_int8_convrot.safetensors, 8.3 GB) or the dynamic GGUF (--dit-model seedvr2x_ema_7b_sharp_dyn.gguf, 4.8 GB)
```

- In the plan, after the line of the blocks swapped, a line of those that plan the job better
  than the plan itself, by the blocks they swap (fewer) or by the window they run (longer: a
  host short of memory shortens float16's window, where the smaller files' pinned copies fit),
  with both figures for the plan and for each file. For a picture, one latent, the blocks alone:

```
plan: smaller DiT files plan this job better: this plan swaps 11 blocks with windows of 10 latents; int8 19 blocks, windows of 17; the dynamic GGUF 17 blocks, windows of 19; --dit-model names them
```

For a file that is not one of seedvr2x's pinned ones (another repository's, or a renamed one),
which does not say which 7B it holds, the files of both 7Bs are named, each after "for the sharp
7B," or "for the 7B," (in the plan's line, in brackets), separated by semicolons. A DiT in the dynamic GGUF is offered nothing,
being the smallest.

## A card another program uses, on Linux

On Linux the driver refuses memory the card doesn't have, and a job alone on its card takes
the whole of the plan above, PyTorch unlimited. But PyTorch keeps the memory a job has had,
so a desktop or another program on the same card has only the plan's 0.6 GiB margin to grow
into: on a 96 GB card emulating 16 to 48 GB, a desktop growing by 0.6 GiB stopped every 4K job
out of memory, and saw its own requests refused during 1080p ones. So at its start seedvr2x asks
the driver (NVML) whether another program is on the card, a desktop's display server among them,
and if so holds itself to the card as [under WSL2](#under-wsl2): PyTorch's own allocator with
expandable segments, PyTorch limited to the card's free memory less 0.5 GiB, each step planned
with a reserve of its own, and each unit checking the card first. It says which at its start:

```
03:35:41 WARNING seedvr2x holds itself to the card's own memory: torch limited to the memory free less 0.5 GiB, and each step planned with a reserve by its own peak
03:35:41 WARNING the GPU is shared: 2 other programs on it (Xorg, gnome-shell); held so that the rest of the card keeps room to grow into
```

and the plan's card line ends with `the card shared:` and the same words. A card nothing else
uses says `no other program on the GPU at the start`, with the allocator, and runs as before.
Where NVML can't tell, the card is taken for shared, and the line says why. Your own
`PYTORCH_CUDA_ALLOC_CONF` stands either way. To run a card unheld, no other program may hold a
context on it when the job starts; a display attached to the card with nothing running on it, a
text console, is no other program.

Held so, the same growing desktop beside the 96 GB card held to 8 to 48 GB (2026-11-13) had none
of its 288 requests refused, and 4K ran at 24, 32 and 48 GB, 1080p from 8 to 48, every step at
or under its plan, in the time the card took alone. 4K at 16 GB is refused at the start there,
its smallest plan taking 14.33 GiB of the 13.86 counted on, the 14.36 free less the 0.5 left to
the card: on Linux, 4K beside a desktop takes a card over 16 GB, and alone a card of 16 GB runs
it ([the plan](#the-plan)).

## Under WSL2

In practice: nothing to set. The plan counts on 0.5 GiB less than the card has free and leaves
each step a reserve of its own beyond its peak; keep other programs off the GPU during a job,
run one seedvr2x per card, and keep seedvr2x, its jobs and its model files on Linux's own disk
([below](#where-each-part-goes)). Why:

Under WSL2, the GPU is Windows', and Windows' driver gives memory the card doesn't have: past
the card, it lends system memory, whatever NVIDIA's "CUDA - Sysmem Fallback Policy" says. A
window over the card then runs 2 to 3 times slower, until CUDA fails with an error no program
can catch, and the process aborts. So there, seedvr2x holds itself to the card, and says so at
its start:

```
03:35:41 WARNING seedvr2x holds itself to the card's own memory: torch limited to the memory free less 0.5 GiB, and each step planned with a reserve by its own peak
03:35:41 WARNING the GPU's driver lends system memory where the card is full, under WSL2, whatever NVIDIA's "CUDA - Sysmem Fallback Policy" says: a run that passes the card slows down, then fails without an error to catch; the manual's "Under WSL2" section says why
```

`--verbose` gives each in full, with the driver's own figures.

- **It reads the whole card's free memory** through NVML, the driver's own figure being the
  process's, not the card's. PyTorch is limited to that, less 0.5 GiB left to the rest of the
  card, and a step past the limit is refused, an error the run catches, where the driver would
  have lent.
- **Each step keeps a reserve of its own beyond its peak,** the room PyTorch's allocator needs
  there to keep its speed, measured step by step: beyond a DiT window's peak P (its memory over
  the weights it keeps on the card), the larger of 0.6 GiB and 0.33 of P, at most 4.5 GiB;
  beyond a VAE pass's, the larger of 1.25 GiB and a fifth of P. The plan's budget is the card's
  free memory less the 0.5 GiB, and a step fits where its peak and its reserve do: 4K's smallest
  window, a peak of 11.04 GiB, keeps 3.29 beside it. The plan's first two lines give each
  figure, the second the reserve of each step. Under PyTorch's own allocator without the
  expandable segments (a `PYTORCH_CUDA_ALLOC_CONF` of your own), the reserve is 4.5 GiB beside
  every step, taken off the budget.

  A build before 0.1.0 took that 4.5 GiB under the segments too, and 2.5 where a job would
  otherwise have been refused, said in a `reserve:` line: 0.1.0 has neither, and these lines of
  its plan of the Sol Levante example at 4K, on an RTX 5090 beside a desktop holding 3.2 GiB,
  wait for a run of this version to take their place:

  ```
  06:02:17 plan: budget: 24.19 GiB, the 27.19 GiB free less torch's limit, 0.50 GiB under it, and the reserve of 2.50 GiB left to torch's allocator beyond a step's peak; the margin of 0.60 GiB is in the reserve
  06:02:17 plan: reserve: 2.50 GiB and not 4.50, the plan with 4.50 having been refused (--verbose says why); slow: a step short of room beyond its peak slows down where it would be refused, and a job that fits with 4.50 runs up to 1.5 times as long with 2.50; memory freed on the card gives the 4.50 back
  06:02:17 plan: windows: 5 latents at most (17 frames), the longest the budget holds: 8 of 62 shots in one window, 471 joins; a longer window, fewer joins; --window N caps them
  ```

- **What a job needs free,** by the planner's own rules, on the whole card (NVML's figure):

  | Output | On Linux, a card nothing else uses | Held: under WSL2, or beside another program on Linux |
  |---|---|---|
  | 1080p | 6.58 GiB | 6.08 GiB |
  | 4K | 11.64 GiB | 14.83 GiB |

  Held, the Linux floor's 0.6 GiB margin goes, and the 0.5 GiB left to the card and each step's
  reserve come on top ([the plan](#the-plan)). On an RTX 5090 beside its desktop, 1080p ran on
  every size from 8 GB to the whole card, and 4K at 24 GB and on the whole card, refused at
  12 GB and at 16 GB exactly, where 14.18 GiB were counted on of the 14.68 free: under WSL2, 4K
  takes a card over 16 GB. The whole card, 27.0 to 27.7 GiB free beside an idle desktop of 3.1
  to 3.8, ran both with the hold's margin alone, the card 0.69 to 1.13 GiB from full at the
  least.
- **Each unit checks the card first.** When another program has taken memory since the plan,
  the run gives PyTorch's cache back, and, within the reserve the plan took, holds itself again
  to what is left, says so in a warning, and goes on. Past that, it stops in one line, its units
  kept: the same command resumes once the memory is back. On an RTX 5090, a program taking
  3.5 GiB mid-run was taken in, the run 1.49 times as long and its frames the same; one taking
  5 GiB stopped it, and the same command, the program gone, finished with the same frames.
- **A pass short of room may give other frames.** After each shot's encode and decode the run
  counts the requests PyTorch's allocator was refused during it; any is said in a warning, the
  frames being maybe not those of a run with more room.
- **One seedvr2x per card:** each plans from what is free when it starts, and the other's
  growth would stop it.

### Where each part goes

WSL2 reads and writes a Windows drive through its 9p bridge, one read at 170 to 250 MB/s where
Windows itself reads the same file at 4 to 9 GB/s, and every file opened there goes through it.
So what seedvr2x reads or writes at every start, and a job's work, go on Linux's own disk, inside
WSL2's virtual disk, where it has room:

- **seedvr2x itself, and its environment:** clone the repository, and so its `.venv`, on Linux's
  disk. The environment is thousands of small files: from a Windows drive, `seedvr2x --help`
  took 1.5 s against 0.12 from Linux's disk, and the modules a run imports before its first line
  90 s against 2.6 (each the median of five runs, warm, the card hidden), at every start of a
  job and of a resume, diffusers alone 49 s of it
  ([load-memory.md](../../research/docs/load-memory.md#the-environment-on-a-windows-drive)).
- **The model files:** `HF_HOME` or `HF_HUB_CACHE` pointing into WSL2's own file system, or
  `--model-dir` a directory there. Each start's load reads every model file once, checking its
  SHA-256 as it reads: the DiT's 16.5 GB take about 70 s to read and hash from a Windows drive,
  against about 7 s from Linux's disk, where the hash is the bound.
- **The output, and so the job's directory:** a tiled pass's scratch file, past its allowance in
  system memory, and the frames a shot's runs keep at `enhanced` and `maximum`, sit beside the
  job's units. A Windows drive reserves their room at once, 512 MiB in under a hundredth of a
  second as on Linux's disk, but takes the writes through their mapping at 17 to 25 MB/s,
  against 1 GB/s on Linux's disk. Write the output on Linux's disk, and copy the finished file
  to Windows after.
- **The compile cache,** which `--compile` keeps in the job's directory: its thousands of small
  files took a new 1080p job 6 min 23 s to 6 min 27 s to compile on a Windows drive, against
  4 min 0 s on Linux's disk ([compiling the VAE](#compiling-the-vae---compile)).

The trade-off is the room: 17 GB of model files, and the output's masters (100 to 135 GiB an
hour of 1080p, [disk use](#disk-use)), inside WSL2's virtual disk. Where that room is short, a job
on a Windows drive costs little a frame wherever its tiled passes keep their scratch in memory, as
a frame upscaled on its own does: at `--quality deghost` on an RTX 5090, 300 frames took 2.160 s a
frame with the job on a Windows drive and 2.165 on Linux's disk, its fixed steps about 40 s longer
there (2026-11-19). 26 s of that was the calibration's scratch in files, which a plan at `deghost`
keeps in system memory since.

## On Windows itself

The command line runs natively on Windows on x86-64, pictures and videos alike: a job, its
resume and its finished `.mkv`, as on Linux. Windows, with a card of its own memory, is version
0.1.0's beside Linux. What differs there:

- **What it needs:** the same as on Linux, from Windows' own builds: an NVIDIA driver of the 580
  series or later, and an ffmpeg and ffprobe of 7.1 or later on `PATH`, built with zscale (a
  "full" build).
- **Its output is Windows' own.** The same job gives slightly different bits on Windows than on
  Linux or under WSL2, on the same card (most likely another attention kernel: PyTorch's
  Windows build has no FlashAttention backend in SDPA), and the same bits every time on Windows.
- **Ending it** is as on Linux ([stopping](#stopping)), Ctrl-Break standing for SIGTERM: Ctrl-C
  once finishes the unit in progress (exit 130), twice stops at once (130); Ctrl-Break stops at
  once (143), and so does closing the console window (143), within the 5 seconds Windows
  leaves a closed console's programs: what a stop can't finish by then is left as a killed run
  leaves it, and the same command resumes as after a crash. `--until` stops before a unit as on
  Linux. A process killed some other way (Task Manager, a crash) takes every ffmpeg it started
  with it, and your `--segment-cmd`; its units done are kept, and the same command resumes.
- **Under `uv run`,** a Ctrl-Break ends uv at once and leaves seedvr2x running on its own, its
  window's prompt back while it still works, and a second Ctrl-Break can no longer reach it
  through uv. Run the environment's `seedvr2x.exe` itself (`.venv\Scripts\seedvr2x.exe`), or
  stop with Ctrl-C, which uv passes on and waits for.
- **`--segment-cmd`** is run by cmd.exe, `{out}` in double quotes; a stop at once sends it
  Ctrl-Break, Windows' SIGTERM (a Python script gets SIGBREAK), and ends it with whatever it
  started 5 seconds later, as on Linux. A command waiting for its next frame on the pipe doesn't
  see the Ctrl-Break while it waits, where Linux's SIGTERM wakes it, so on Windows seedvr2x ends
  its own ffmpeg right after the Ctrl-Break: the command finds its input's end and ends at once,
  ffmpeg in a hundredth of a second, and its partial file is removed as any other.
- **A file another program has open,** a segment or the finished file in a player, can't be
  replaced or removed on Windows: seedvr2x stops, naming the file and Windows' reason. Close it
  there, then run the same command again. A directory where seedvr2x puts a file is said as one:
  move or rename it, or give another name.
- **The GPU's memory counts in Windows' commit charge,** as a program's own memory does: a 1080p job
  on a 32 GB card committed 33.5 GB at its peak, up to 28 GB of it the GPU's. Where the commit limit
  is reached (the memory and the page file, or a limit a job object sets), the driver refuses the
  GPU's memory under seedvr2x's own limit, and the run stops saying so, with the system's commit:
  give Windows a larger page file, or close what else commits.
- **The joins a directory's refusal advises** are a POSIX shell's commands: run them in one, as
  Git for Windows' Git Bash, which ran them as given, with ffmpeg and ffprobe on its `PATH`; cmd
  and PowerShell take none of them.
- **A model folder of links made under WSL** can't be read by Windows: give the files
  themselves, or hard links to them (`mklink /H`).
- **`--compile`** is refused: PyTorch's Windows build has no Triton.

## Why zscale is required

ffmpeg does every colour conversion, in and out, and seedvr2x gives it every parameter: the
matrix, the range, the chroma's position and filter. It does them with zscale, ffmpeg's filter
over the zimg library, and refuses to run without it.

- **ffmpeg's default converter is inexact,** even on the bit depth alone. zscale expands 8-bit
  values to 16 bits exactly, white at 65535. swscale, its accuracy flags included, puts white
  at 65283, 0.4% low. An error on every frame the model sees breaks the rule that the upscale
  looks like its source.
- **So swscale is no fallback:** without zscale, seedvr2x refuses to run.
- **Getting a build that has it.** zscale comes with libzimg (ffmpeg configured with
  `--enable-libzimg`). The builds of [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds)
  have it, and so does Ubuntu's ffmpeg package from 25.04 on; 24.04's ffmpeg is 6.1, too old.
  `ffmpeg -hide_banner -filters | grep zscale` tells whether yours does.
- **Why 7.1.** The masters' tags need an option of ffmpeg's `setparams` filter that came with
  7.1 (`chroma_location`). seedvr2x checks for the option itself, and for every filter,
  encoder, decoder and muxer it uses, at each start: a build lacking one is refused at once,
  saying which, rather than hours in.
- **The same bytes on every machine.** By default ffmpeg splits zscale's work in slices, one
  per CPU, and a master then changes with the machine: up to 1.7% of its colour samples, on the
  rows at the slices' edges. seedvr2x runs every zscale on one slice, for 2.3–2.6 ms per 1080p
  frame
  ([numerics.md](../../research/docs/numerics.md#the-masters-chroma-420-kernels-and-zscales-slices)).

`seedvr2x verify` needs only ffmpeg and ffprobe: it decodes the frames as they are stored.

## Refused sources

Version 1 is for SDR, progressive sources at a constant frame rate, and it reads what a file
says about itself strictly. A source it can't read right is refused with a message, before
any GPU work for what the file declares, and after the first pass for what only its frames
show. Interlacing, HDR, contradicted colour tags, a rotation and a crop are refused in one
message, numbered when there are several; a pixel format, a matrix or an RGB range comes in a
message of its own. An HDR master, for instance:

```
ERROR SolLevante_HDR10_r2020_ST2084_UHD_24fps_1000nit.mov: HDR, transfer smpte2084 (PQ): not supported: the model was trained on SDR video, what it makes of PQ-coded pixels is unmeasured, and HDR10's metadata (mastering display, MaxCLL) isn't carried; for an SDR upscale, tone-map the source to SDR first, a grading choice for your own tools, as a gamut conversion is
```

| The source | Why it is refused | What to do |
|---|---|---|
| **HDR:** a PQ (`smpte2084`) or HLG (`arib-std-b67`) transfer | The model was trained on SDR video; what it makes of HDR-coded pixels is unmeasured, and HDR10's metadata isn't carried. HDR comes in a later version. | Tone-map the source to SDR first, with your own tools: a grading choice, as a gamut conversion is. |
| **Dolby Vision** whose base layer isn't SDR, profile 5's included | The same. A base layer that is SDR is read, as a player without Dolby Vision shows it: the output has no Dolby Vision. | The same. |
| **Dolby Vision metadata on the frames, with no record saying what the base layer is** | A base layer is never guessed. | Read the file it came from, if that has the record (ffmpeg keeps it when it remuxes to Matroska). Or, if you know the base layer is SDR, drop the metadata: `-c copy -bsf:v dovi_rpu=strip=1`. |
| **Interlaced,** declared by the stream | Deinterlacing is a workflow of its own, with specialised tools and many ways to do it. Refused in every version. | Deinterlace it first, with a tool made for it. |
| **A variable frame rate:** frames whose durations differ by more than 1 ms | The output is written at one exact rate, frame for frame. | Make it constant first, with your own tools. If the frames follow one rate and the file is merely wrong about it, see [below](#a-frame-rate-its-timestamps-contradict). |
| **A frame rate above 1,000 fps,** declared, read, or given by `--frame-rate` | Every FFV1 output is Matroska, whose timestamps count milliseconds: two frames closer than that can't be told apart. A master written at 2,000 fps came back with 15 of its 30 frames a whole frame off; 1,000 fps itself holds. Refused before the first pass, and `--frame-rate` above it on the command line. | None in version 1. |
| **Timestamps that jump:** a step back of more than 0.1 s, or forward of more than 10 s and longer than the frames' shortest step | A discontinuity, as in joined MPEG-TS recordings. seedvr2x keeps the source's timestamps, which its frame index needs, where ffmpeg would smooth the jump over. | For the formats ffmpeg corrects (MPEG-TS and MPEG-PS among them), a remux takes it out, every frame kept: the message gives the command, `ffmpeg -i SOURCE -map 0 -map -0:d -c copy fixed.mkv`. |
| **Colour tags that contradict each other:** the container says one thing, the first frame another, with different meanings | A bad file: either reading could be wrong, and seedvr2x doesn't guess. Two names of one meaning (`bt470bg` and `smpte170m`, one matrix) are no contradiction. | If the frames are right, correct the container's tags with a remux, or `mkvpropedit` on Matroska. If the container is right, correct the bitstream's: the message gives ffmpeg's command when the codec has a filter for it (H.264, HEVC, AV1, VP9, MPEG-2, ProRes, APV). For a YUV source's matrix, `--input-matrix` settles it. |
| **A rotation or a flip** in the display matrix, as phone and camera files have | Not read in version 1; a later version may process the frames as stored and carry the rotation over. | Apply the rotation with your own tools first. |
| **Cropping declared by the container** (MP4 `clap`, Matroska `PixelCrop`) | Not read in version 1. | Apply the crop with your own tools first. |
| **A pixel format outside the tested list:** an alpha channel, palette, grey, XYZ, Bayer, float, 5-6-5 RGB | The conversions are tested format by format. Dropping an alpha channel would change the picture wherever it isn't opaque. | Convert it to a format of the list below first. |
| **A matrix other than BT.709, BT.601 or BT.2020 non-constant luminance** | The others need a conversion seedvr2x never makes, or are too rare to be tested. | Convert it with your own tools. |
| **RGB tagged limited range** | Rare, and most likely a wrong tag: either reading could be wrong. | Correct the tag, or convert the file. |
| **A full-range `yuvj` format tagged limited range** | A contradiction: `yuvj` is full range by definition. | Correct the tag, or convert the file. |
| **A directory** | The source is the only input ([the two workflows](#the-two-workflows)), and a picture is one file. | Give the file the segments came from, or join them back into one. Of pictures: one run a still picture, or a video's frames joined first into one lossless video at their frame rate, in their order (the message gives the ffmpeg command where the frames allow it), never a run a frame, which would upscale each frame alone. |
| **An image file seedvr2x doesn't read as a picture:** JPEG XL, AVIF, HEIC, EXR and the like | ffmpeg would run it as a video of one frame. seedvr2x reads PNG, JPEG, WebP, TIFF, BMP and a GIF of one frame as pictures ([still pictures](#still-pictures)), and refuses any other image format. | Make a PNG of it with a tool that reads it; the message gives an ffmpeg command, for where your ffmpeg decodes it. |

The pixel formats read: planar YUV 4:2:0, 4:2:2 and 4:4:4 at 8 to 16 bits; 4:1:1, 4:1:0 and
4:4:0 at 8 bits; the full-range `yuvj` 4:2:0, 4:2:2 and 4:4:4; planar RGB at 8 to 16 bits; and
the usual packed or semi-planar formats (`nv12`, `p010le`, `yuyv422`, `rgb24`, `rgb48le` and
their kin), repacked exactly.

A file with no video stream, or whose codec this ffmpeg build doesn't decode, is refused too.

Two limits to know:

- **HDR is looked for at the start only:** in the stream's tags and on the first decoded
  frame. A stream that turns to HDR later passes.
- **A file with several video streams** is read by its first.

### A frame rate its timestamps contradict

Some files declare one rate while their frames follow another. The case measured: a Blu-ray
remux that declares 24 frames per second, whose frames step at 24 with one in 500 held half as
long again, which keeps them on the timeline of 24000/1001, its audio's rate
([seeking.md](../../research/docs/seeking.md#failure-mechanisms), mechanism 7). Read at 24, the
upscale would end
0.1% short of its audio, 3.6 seconds an hour.

seedvr2x doesn't reinterpret such a file on its own: it is a bad file, and it is refused like
any other. But the message does the work. When the timestamps follow another rate, it names
that rate, how far the frames stray from it, and two fixes:

- **Remake the file** at that rate: a lossless FFV1 master with the other streams copied, a
  clean file for every tool. The message gives the ffmpeg command, which keeps every frame,
  none dropped or doubled. It costs a full encode and the disk space of a lossless file: about
  80 GB for that film, whose source took 14.5 GB.
- **Or give `--frame-rate R`**: the frames are taken at R, without the intermediate file. It
  is accepted only if every frame lies within half a frame of R's timeline, so that none is
  dropped or doubled, and R becomes one of the job's settings. Write R exactly, as a fraction
  or a whole number: `24000/1001`, not 23.976.

A rate is named only where it is sure: when the timestamps follow it exactly, to their time
base's rounding, or when the declared rate's NTSC twin (24 for 24000/1001, and the other way)
holds every frame within half a frame and the two timelines have parted by a frame or more.
Anything else is refused as a variable frame rate, no rate named.

**Frames off their places are refused too,** when their durations stay within the 1 ms rule but
the frames lie half a frame or more from their place on the declared rate's timeline, as 48
frames per second declared 50 would. The message says how many, from which frame and how far,
and:

- when the timestamps follow another rate exactly, it names that rate and gives the two fixes
  above;
- when they follow no rate exactly, as in a file joined by ffmpeg's concat demuxer, which
  drifts up to 1 ms a join, `--frame-rate` can't hold, and isn't offered: the ways out are a
  join that keeps the frame grid (the message gives the command), or the remake at the
  declared rate.

### Missing frames

Some files have frames on a regular grid with places left empty: a decoder that drops the
pictures before a keyframe, an encoder that dropped repeated frames. Those have one reading,
the one a player shows: the frame before the hole, held. seedvr2x repeats that frame in each
empty place, says so in a warning at every run, and records it in the job's manifest:

```
WARNING film.mkv: 3 frames missing after frame 1233: its timestamps step from 51.427 to 51.552 s there, 4 frames of the rate it declares, 24000/1001, leaving places 1234 to 1236 empty on that rate's grid; read as a player shows it, frame 1233 held in their place: 100000 frames, 3 of them filled (0.0030%), 99997 decoded
```

- The output keeps the source's length and stays with its audio.
- Frame numbers count places, the filled ones among them: in the cut list, whose header says
  so, and in `--cuts`. A list numbered by a tool that counts the decoded frames is off by the
  holes before each cut.
- The rule is strict: each hole must last a whole number of frames to within half a frame, and
  every frame keep its place. Anything else is a variable frame rate, refused.
- When 10% of the places or more are filled, the warning adds that so large a share is what an
  encoder leaves that drops repeated frames.

### What is read with a warning

- **Combed frames in a source that doesn't declare interlacing,** as hard-telecined sources
  often are. ffmpeg's `idet` looks at every frame during the first pass, and seedvr2x warns
  when it finds 10% of them or more combed. The run goes on: the frames are read as they are,
  combing and all. For a clean upscale, inverse-telecine or deinterlace the source first.
  Measured: at most 2.1% of frames on the first 6,000 of 36 real progressive sources, against
  88% on a telecined DVD.
- **Missing tags,** guessed, said in one warning (`untagged, guessed: matrix bt709 (from
  1920x1080), limited range, chroma sited left`):
  - the matrix: BT.709 when the width is 1280 or more or the height above 576, else BT.601.
    That is the rule the player mpv applies. `--input-matrix` sets it.
  - the range: limited for YUV;
  - the chroma's position: left, the default of H.264, HEVC and MPEG-2;
  - no sample aspect: square pixels, said in the log without a warning. `--input-sar` sets
    it.
- **Frames ffmpeg decodes with an error,** said with the first errors and the frames. The run
  goes on. Such a frame doesn't decode the same way twice, so the output of a damaged source
  isn't guaranteed bit-identical from one run to the next.

## Colour and shape of the output

One rule decides all of it: the upscale must look like its source, in any player.

- **Matrix.** The default master is BT.709 at HD sizes and above, whatever the source's.
  Players read the tag, or assume BT.709 at HD sizes, so this is what shows the same colours
  everywhere. Below HD (a width under 1280 and a height of 576 or less), it is BT.601, tagged
  as the source tags it when the source says `bt470bg` or `smpte170m`, else `smpte170m`.
- **Range and chroma.** Limited range, white at 940 and black at 64 in 10 bits, the chroma
  sited left: what `sptenc master` writes too.
- **Primaries and transfer.** Copied as the source declares them, never converted; untagged
  stays untagged. Converting the gamut, an SD source's primaries to BT.709's, changes the RGB
  values themselves, and most players ignore the primaries tag: they would show the upscale
  differently from its source. A gamut conversion is a grading choice, for your own tools.
- **Shape.** The sample aspect the source declares is honoured, and the output has square
  pixels at the source's display aspect: a 720×480 DVD at 16:9 gives 1920×1080. numz's CLI
  ignores the sample aspect, so its upscale of a 16:9 DVD comes out 16% too narrow (NTSC) or
  30% (PAL). `--input-sar` corrects a wrong or missing tag.
- **Size.** `--resolution` is the output's short side, a portrait source's too, 1080 by default:
  numz's default, kept, and a size every card the planner aims at runs (from 6.58 GiB free, where 4K
  takes 11.64; [the plan](#the-plan)). A 1080p source given the default comes out at its own size,
  redrawn rather than enlarged; a larger source comes out smaller by default, and a line says so,
  naming the `--resolution` that keeps its size. On two 1080p Blu-ray sources at their own size,
  judged by eye, a live-action film couldn't be told from its source; on an anime episode, small
  faces in motion looked redrawn and moving credits' kanji showed artefacts. A clean source leaves a
  same-size redraw little to repair: the model is made for old or damaged ones. The model works on
  frames padded to multiples of 16, and the padding is trimmed: the output is the size asked.
  seedvr2x pads with rows mirrored from the picture, then black ones, where numz pads with black
  alone, which costs the bottom 16 rows of its output 3–10 dB
  ([numerics.md](../../research/docs/numerics.md#reflectblack16)).
- **A video's PNG frames** carry the primaries and transfer too, as the chunks ffmpeg's PNG
  encoder writes from the tags, and none for an untagged source. A picture keeps its own profile
  and colour chunks ([still pictures](#still-pictures)).

## Resume

Work is saved in units, each written whole before it is recorded. A stop loses only the unit
in progress.

| Stage | What is saved | What a stop loses |
|---|---|---|
| VAE encode | the shot's latent (each run's, with `--quality`) | the run's encode |
| DiT | each window's output | the window in progress |
| VAE decode | the output segment | the segment's decode and write, which start again whole |
| Assembly, for a finished file | the file | the assembly, made again whole |

A segment's shots are all encoded and upscaled before the segment is decoded and written, so
a job's first frames come out later than its first log lines suggest.

**To resume, run the same command again,** with the same `-o`, a directory or a `.mkv` path,
whose job waits in `PATH.work`. There is no resume option. Finished segments and saved units
are skipped, and the log says what was found:

```
resuming film.segments: 3 of 12 segments finished, 14 of 20 shots encoded, 9 windows kept; 2 leftovers discarded
```

A finished job run again says so within seconds and makes nothing:
`film.segments: finished already, its 12 segments`, or, for a finished file, whose manifest
stays beside it, `film.1080p.mkv: finished already, its 45 frames`
([the finished file](#the-finished-file)). It compares the model files and the source with its
record by size and modification time, and hashes only one that differs. A run stopped after
the file was put in place, and before its work directory went, says
`film.1080p.mkv: assembled already, …` and finishes the clean-up.

**A job with work left knows its model files the same way.** At its start, nothing reads a file
whose size and modification time are those its record holds beside its SHA-256: its load reads
it once, hashing every byte as it goes, and refuses it before any unit if the bytes are others,
the record as it was. A file whose size or time differs is hashed at the start, saying for about
how long, and again by its load. A job with only its assembly left reads no model file its
record vouches for.

**A directory holds one job.** The same command is that job; anything else is another job,
and is refused with the list of what differs, each line giving the recorded value and the new
one:

```
ERROR film.segments/manifest.json: another job than the one asked, which differs in:
  settings.seed: 42 -> 43
```

What is compared:

- **the settings:** every option that shapes the output (`--quality`, `--window` and the tile
  pins, `--segment-cmd` and `--min-segment` among them, `--swap-blocks` not), the model files by
  their SHA-256, and seedvr2x's own code. Any change to the code refuses a resume: update
  seedvr2x between jobs, not during one. A finished job run by another version is another job
  too, refused. The code is known by its files: a job begun before an update is resumed by the
  code it began with (note the commit with `git rev-parse HEAD` before a long job, and
  `git checkout` it, then `uv sync`, to finish one).
- **the source,** by its content: its size and SHA-256. A source that was moved or re-dated is
  the same source.
- **the environment:** the GPU, PyTorch, CUDA and cuDNN, the attention kernel, ffmpeg
  and a fingerprint of its conversions, Python and its packages'
  versions. The NVIDIA driver is recorded but not compared.

It is that strict because a resume promises the uninterrupted run's output, bit for bit, and
each of these can change bits. Among what may change from one run of a job to the next:
`--until`, `--swap-blocks`, `--verbose`, `--plan`, `--accept-env-change`, `--dump-frames`, and
`--model-dir`, whose files are compared by their SHA-256, not by where they are. `-o` names the
job itself.

**A plan takes other settings.** A job that has made no unit yet, what `--plan` leaves, takes
any setting the first pass doesn't read (the cuts, the threshold, `--quality`, the pins, the
resolution, the models, the colour correction, the format, the segment command, the seed…)
and is planned again from its record, with no second decode. Only the source, `--frame-rate`
and seedvr2x's code make it another job. So does any setting once a unit is made.

**A refused run keeps its first pass.** Once the first pass has accepted the source, its record
is written. A refusal after it, for the card's memory, the host's, the disk or the model files,
says so (`the first pass is kept in film.segments: the same command takes it up, or one changing
what is named here, without decoding the source again`), and the first pass, 17 minutes on a
2-hour HEVC master, isn't paid twice.

When the environment is all that differs, the refusal says so and names `--accept-env-change`
([below](#--accept-env-change)).

**What a resume doesn't do again:**

- **The first pass.** Its record is trusted when the source, the settings and ffmpeg are
  unchanged, which saves a full decode per resume. The job's cuts stay its own.
- **Decoding from the start.** A resumed job reads the source from its first unfinished shot,
  through the frame index the first pass built, and checks every frame it reads against that
  index, by its timestamp and its checksum. A read takes 0.15–0.27 s on Blu-ray and web H.264,
  1.24 s on an HEVC master with long gaps between keyframes, 16 s at worst. The checks aren't
  zeal: seeking by time alone missed on 6 real sources of 10, by up to 142 frames
  ([seeking.md](../../research/docs/seeking.md)).

**The plan across a resume.** A resumed job keeps what shapes its output, the window cap and
the tiles, and plans the rest again from the memory free that day: the swapped blocks, what
stays on the GPU. Its plan's lines say so (`kept from the job's record, so that the output
stays bit for bit`). If what it recorded no longer fits, it says so early and stops before the
models load, the job kept ([below](#a-resume-short-of-the-cards-memory)).

**The directory is the job's.** It must hold what the job's record names and nothing else,
dotfiles included: a file from anywhere else is refused before anything is written there, never
deleted (`film.segments: not this job's: notes.txt`). One seedvr2x at a time writes a
directory: a second is refused. What a stopped run left half-written is discarded.

**A source that changed under the job** is caught: a source that gives a frame more than its
first pass counted stops the run, and the message says to run the job to another `-o`, whose
first pass counts again.

**It was checked the hard way:** a job stopped by a kill during an encode, during a window
and during a segment's decode, by Ctrl-C once and twice, and resumed after each. Every segment
equalled the uninterrupted run's, bit for bit. Jobs stopped by `--until` and resumed two days
later did too. This holds for a source that decodes the same each time; a damaged one may not.

### A resume short of the card's memory

A resumed job keeps the shape its record took, its window cap and its tiles, so that its output
stays the uninterrupted run's. If the memory free that day no longer holds that shape, another
program having taken part of the card since, the job can't go on as it is.

- **Said early.** As soon as the job's record is read, before the model files, the source and
  the other streams are checked, the card is read, and a warning says what is missing while
  there is time to free it. On an RTX 5090 beside a program holding 12 GiB of it, 0.1 s in
  (from a slightly older build; 0.1.0 counts its own share of the card 0.48 GiB lower, so it
  would print that much less):

  ```
  03:07:12 WARNING the card's free memory, read now, does not hold the recorded plan: the encode lacks 9.95 GiB of the card's memory; this is an early reading, the check that counts comes once the files are checked
  to free it, quit the programs using the GPU, those closed to the system tray too (the manual's "GPU memory" section says how to see them on each system); the checks now running take about 2 min, within which to free it
  ```

  The checks take minutes on a large source, which the warning estimates from its size. It is
  an early reading, counting ahead the memory seedvr2x itself will take, and the check that
  counts comes once the files are checked. Where quitting programs can't free that much on this
  card, the warning says instead that the job needs a card with more memory free.
- **Refused in plain words** if the memory is still short when the plan is made (exit 1):

  ```
  03:08:36 ERROR the job is kept, nothing is lost, and the same command resumes it
  the encode lacks 9.38 GiB of the card's memory
  to free it, quit the programs using the GPU, those closed to the system tray too (the manual's "GPU memory" section says how to see them on each system)
  or run it again with --accept-env-change, which plans the rest of the job again for the memory free now, its output from there no longer the uninterrupted run's bit for bit
  ```

  A job whose tiles you pinned close to the budget is the likeliest to meet this on a card that
  drives a desktop, whose programs take a little more or less of it from one day to the next: a
  pin 0.14 GiB under its budget was refused at its resume when the desktop held 0.2 GiB more
  (an RTX 5090 on Windows, 2026-11-09). Leave the planner a margin, or no pin at all, for a job
  you expect to stop and resume there.

  `--verbose` adds the planner's figures. The ways out: free the memory and run the same
  command, which keeps the output bit for bit ([what else holds the
  card](#what-else-holds-the-card)); or `--accept-env-change`, which plans the rest again for
  this card's memory free, or takes the job to another card with more of it, another GPU being
  another environment.

### `--accept-env-change`

A resume promises the uninterrupted run's output, bit for bit, so what would break that is
refused by default. `--accept-env-change` gives that promise up for the job, to keep tens of GPU
hours through an upgrade, onto another card, or on a card that no longer has the memory its
plan took. Its two uses:

- **Another environment:** the GPU, PyTorch, CUDA and cuDNN, the attention kernel, ffmpeg
  and its conversions' fingerprint, Python and its packages. Where they
  are all that differs, the refusal lists them and ends `Only its environment differs:
  --accept-env-change resumes it anyway, though its output then differs from an uninterrupted
  run's`. With the flag the job goes on; where ffmpeg or its conversions changed, its first pass
  runs again. Not covered: seedvr2x's own code, a model file, the source or a setting, each of
  which makes another job, refused with or without it.
- **A recorded shape the memory free no longer holds**
  ([above](#a-resume-short-of-the-cards-memory)). The rest of the job is planned again for what
  is free now, as for a new card. What was made is kept; a shot whose windows were begun under a
  cap that no longer fits makes them again from its first. The same RTX 5090, the program still
  holding 12 GiB, with the flag:

  ```
  03:12:49 WARNING film.1080p: its recorded shape no longer fits the memory free; planned again for what is left, as --accept-env-change takes, and written with the next unit made (a run stopped before one keeps the manifest as it is, and the next start plans from the memory free then): window cap 12 latents -> 7 latents, encode none -> tiles of 832 px, decode tiles of 1152 px -> tiles of 640 px
  kept: 8 segments finished, 8 runs encoded, 8 windows made and kept as they were
  made again, from their first: 0 windows of runs begun under a window cap that no longer fits
  from here the output is not the uninterrupted run's bit for bit: smaller tiles drift slightly in colour, which --color-correction split corrects for the most part
  ```

  The job, stopped after 8 of its 16 segments, finished so, and `seedvr2x verify` passed.

**What changes, and the risks.** From the change on, the frames are not the uninterrupted run's:
they differ as another card's or another PyTorch's do, or as shorter windows and smaller tiles do
(more joins, and a slight colour drift that `split` corrects for the most part; a frame upscaled on
its own, at `deghost`, is drawn a little differently where its encode's tiles change, and differs
slightly where its decode's alone do, the warning saying which: [a plan shapes the
output](#a-plan-shapes-the-output-a-little)). Where only the memory changed
and no window or tile that a run takes moved, as in a job at `deghost` whose frames keep their
tiles, the frames stay the uninterrupted run's, and the warning says nothing of a drift. The upscale
is as correct. A shot keeps what was made of it, its encode and its windows where all were done, and
the rest of it is made in the new shape. Where the frames changed, nothing can make that output
again bit for bit, not even the same command on another directory, and `seedvr2x verify` checks that
the files are as written, not that they equal another run.

**What to expect.** The job's record keeps each change, in its `environment_changes`: when, each
value before and after, and what was already made. The flag is needed once: from the next unit
made, the new environment or shape is the job's own, and the next nights resume without it,
which is also why a script shouldn't pass it every night, accepting changes it never sees. A
change is written with the next unit made:
a run stopped before one leaves the record as it was, and the next start plans again from the
memory free then, the recorded shape kept where it fits again. `--plan` with the flag says the
shape it would take and what it would make again, and writes nothing of the job.

**When not to use it:** where an output must be made again bit for bit, and wherever freeing
the card's memory is enough. A finished job never needs it: run in another environment, it says
the difference in one line and makes nothing. A file's job with every segment made and its
assembly alone left isn't finished: under another PyTorch, ffmpeg or conversions it needs the
flag, as any resume; another GPU alone is no change to it, its assembly being ffmpeg's work.

### Stopping

- **Ctrl-C, once,** finishes the unit in progress, then stops (exit 130). seedvr2x says which
  at once, then what is kept:

  ```
  05:12:44 stopping after shot 3/62's encode; Ctrl-C again stops at once
  05:12:58 WARNING stopped after shot 3/62's encode, as asked; 0 of 24 segments finished, and the units of the next ones kept: the same command resumes
  ```

- **Ctrl-C twice, or SIGTERM,** stops at once (`ERROR stopped at once (Ctrl-C)`, exit 130, or
  `(SIGTERM)`, 143). On Windows Ctrl-Break, or the console window closed, is SIGTERM's twin
  (`(Ctrl-Break)`, `(the console closed)`, 143; [on Windows itself](#on-windows-itself)). Only the unit in progress is lost. Before the first unit (the first pass,
  the model load, the calibration), a single Ctrl-C stops at once. Once the GPU has been used,
  the process then ends without waiting for its work, which a stalled card might never finish:
  `stopped at once (SIGTERM); the process ends without waiting for the GPU`, or `..., 34 min 12 s
  into a wait on the GPU; ...` where the stop came inside one.
- **If the process does not answer** (the main thread held in one call to the driver, on a
  stalled card, answers no signal): ask again. SIGTERM twice, or Ctrl-C three times (the first
  stops after the unit, the second at once), ends the process from another thread, `stopped at
  once (SIGTERM), asked again before the main thread answered the first: it had been held in one
  call for 3 min 2 s, at ...`, exit 143 or 130. The unit in progress is lost and made again by
  the same command; every unit done is kept. On Windows, Ctrl-Break twice.
- **A CUDA error** other than out of memory ends the run the same way, exit 1, its line saying so:
  every unit done is kept, and the same command resumes.
- **With `--segment-cmd`,** a stop at once ends your command too: its process group gets SIGTERM,
  then SIGKILL after 5 s, with a line meanwhile, `the segment command was sent SIGTERM: it has 5 s
  to end before SIGKILL; Ctrl-C again kills it at once` (on Windows Ctrl-Break, then its job ended:
  `the segment command was sent Ctrl-Break: it has 5 s to end before its job is ended; Ctrl-C
  again ends it at once`). Its file is discarded. A single Ctrl-C
  lets it finish its segment. Where the process is ended from another thread (a stop asked again
  while the main thread answers nothing, below), the command's process group gets SIGKILL at
  once.
- Either way the GPU is freed entirely, no ffmpeg is left running, and the same command resumes.
- **A wait on the GPU that lasts** more than four times its unit's estimate, and at least a
  minute, is said once, the run going on: `WARNING segment 2/5's decode and write: a wait on the
  GPU has lasted 4 min 10 s, the whole unit estimated at 17.9 s; CUDA has reported no error;
  NVML reads the card 6% busy at P8, ...`, then every thread's stack, the first time. A slow card
  and a stalled one look the same from here, so seedvr2x waits; a stop at once keeps every unit
  done, and `the wait on the GPU ended after ...` says it if it ends. The same line comes for a
  main thread held in one call outside a wait (`the main thread has been held in one call for ...,
  at FILE:LINE in FUNCTION`), with the repeated signal as its way out. Units with no estimate yet
  (the calibration's) say nothing.
- **SIGUSR1** (`kill -USR1 PID`) prints every thread's stack to stderr; the run goes on.
- **A value that isn't a number** (NaN, infinity) coming out of the model stops the run, with
  a message naming the stage, the shot and the window or frames. Such a unit is never saved,
  and never written to a master.

## Stopping at a set time

`--until HH:MM` stops the run cleanly before a unit that wouldn't finish in time, to give the
computer back in the morning.

```
uv run seedvr2x film.mkv -o film.1080p.mkv --until 07:30
```

- **The time** is the next time the local clock shows HH:MM, written `7:30` or `07:30`, from
  `00:00` to `23:59`. The log gives it as a full date: `--until 07:30: the run stops before the
  first unit that wouldn't finish by 2026-10-24 07:30 CEST`. Asked at 07:30 or later, it is the
  next day's. An hour the clock skips that night is the next day's; one it shows twice, the
  first still to come.
- **What it stops before:** before each unit, the run stops if now plus 1.15 times the unit's
  estimated time passes it. Units are never reordered to fill the time left. With a finished
  file, the assembly is the job's last unit, estimated from the masters' size at the rate the
  output's disk writes at: cautiously (55 s estimated where 7.2 s ran).
- **How early it may stop** is set by the longest unit, which `--plan` names with its time.
- **What each start costs,** a resume's included, before its first unit: the source's check (36
  s for a 7.5 GB file; a finished job doesn't read it), the models' load, which checks the model
  files as it reads them (about 70 to 80 s on an RTX 5090 from a Windows drive through WSL2),
  the calibration (a minute or two), and with `--compile` its compilation ([compiling the
  VAE](#compiling-the-vae---compile)). A night starts its first unit a few minutes after the
  command.
- **A time already past** once the first pass is done stops the job before the models load,
  its first pass kept.
- **With `--plan`,** it says whether the job, run now, ends by then, and if not, the unit it
  would stop before and how much would be done.
- **Its exit code is 75,** so that a script tells a job stopped by the clock, to be run again,
  from a finished one (0) and from a Ctrl-C (130):

  ```bash
  uv run seedvr2x film.mkv -o film.1080p.mkv --until 07:30 2>&1 | tee -a film.log
  case ${PIPESTATUS[0]} in
    0)  echo "finished: run again, it says so and makes nothing" ;;
    75) echo "stopped by the clock: the same command goes on tonight" ;;
    *)  echo "stopped or refused: read the log" ;;
  esac
  ```

### The time estimates

**Measured, never constants.** Once the models are loaded, every run times a calibration, a
little of the job's own work at its size, with its tiles and its plan: a warm-up at the job's
largest shapes, then encodes of 5 frames and of about 3 seconds' worth, windows of 2 latents and
of about 3 seconds' worth (never shorter than the job's longest or 30 latents, whichever is
less: the DiT's attention grows with the window up to there), decodes of 5 and 13 frames, and
the changes between phases. Its files go beside the job's and
are removed. From it each kind of unit gets a constant and a rate (per frame for an encode or a
decode, per token for a window), and after every unit each estimate is corrected by the median
of the last 5 ratios of measured to estimated time, which follows a card whose speed drifts: on
the first 96 GB card, its clock capped, the DiT's time per token moved between 0.23 and 0.45 ms.

- **Its cost** is said as it ends, `time estimates: the job's own steps timed once, in 65.7 s,
  for the time left and --until`, and again in the line `time: estimated from a calibration
  of …`. On an RTX 5090: 65.7 s at 1080p with windows of 21 latents, 155.7 s at 4K with windows
  of 5, 44.9 s on a 45-frame clip at 1080p. Windows over 30 latents are sampled shorter, which
  saves about half their share: on the first 96 GB card, its clock capped, a 1080p job with
  windows of 91 latents calibrated in 13 min 46 s before that rule, not measured since. Where
  blocks of the DiT are swapped and the job's longest window takes over 30 s, the window is
  sampled at the job's longest instead, timed again after the warm-up: a window's time per token
  grows with its length (on the 96 GB card at 1080p, 0.055 ms up to 30 latents and 0.070 at
  167), and a shorter sample put a job's windows 17% short. That costs one more of the job's
  longest windows, 30 to 100 s.
  `--plan` pays it too, and the run pays it again. `--verbose` adds its figures, each kind's
  constant and rate.
- **At `deghost`:** a frame alone fills a latent of its own, and its passes cost more a frame
  than a window's frames do: priced at a window's rate, the plan said 10 h 8 min for an episode
  that took 15 h 26 min on the 96 GB card. So the calibration of a job at that level, and of
  every `--plan`, which says each level's time, also times frames alone, three of them through
  each pass. Against the frames run, the level's time came out 6% short on the 96 GB card and
  within 2% on an RTX 5090 (2026-11-22); over a whole episode on the RTX 5090, 5 to 8% short, its
  plans moving by about a tenth from one day's calibration to another's. The other levels' times
  in such a plan are timed with their scratch in system memory, as their own plans would run
  them.
- **How close:** on an RTX 5090, each unit's estimate missed by a median of 1.3 to 5.2% by kind,
  and `--plan`'s whole job by −1.3 to −3.6%; by the wall clock, on 2026-10-31, `--plan`'s time
  against the run's was −2.6% at 1080p and +0.1% at 4K. A single unit can still miss by 22 to
  31%; one in 20 per phase at most ran over 1.15 times its estimate, the margin `--until` takes.
- **Each unit's line** ends with the job's time left and the time of day it should end:
  `about 1 h 12 min left, the job ending about 07:42`.
- **One clock.** The run times its units by its own steady clock, and says every duration, time
  left, ending and `--until`'s check in the wall clock's time, by the ratio of the two clocks it
  measures as it goes. Under WSL2 they part, by up to a tenth either way: on one machine the
  run's own clock ran at 0.90 to 0.91 of the wall's for days, then 1.10 of it one night. A step
  of the wall clock, the time set or the machine woken from sleep, is said in a line and never
  counted as a unit's time. A long job also says the date when it changes, and the new offset
  when the clocks change: the lines' times of day alone would repeat an hour the night the
  clocks go back.

## Compiling the VAE: `--compile`

`--compile` compiles the VAE with PyTorch's compiler, `torch.compile`, which turns its encoder
and decoder into fused GPU kernels for the shapes the job meets. Its causal convolutions stay out
of the graph, as numz meant them to; numz's exclusion never took effect, which is why its compiled
VAE took twice its memory ([bug 15](../../research/bugs/15-compile-vae-exclusion-dead-code.md)). The
DiT isn't compiled in version 0.1.0: it would save 2–3% of a long job, and compile again,
mid-job, at every new window length. Off by default.

- **What it gains.** Each VAE pass takes 0.79 to 0.95 of plain code's time, its memory peak 1.04
  to 1.10 times plain's, which the plan counts. The VAE being most of a job's time, a whole 1080p
  job's units took a tenth less on an RTX 5090: 880 s against 980, its encodes 14% and its
  decodes 12% faster ([compile.md](../../research/docs/compile.md)). An hour of 1080p saves about
  2 hours of some 22.
- **What it costs: a compilation at every start**, a resume's included, after the plan and
  before the DiT loads, its cache kept in the job's directory (`compile-cache/`) for a resume.
  On an RTX 5090 at 1080p, a new job compiled in 4 min 0 s with its directory on Linux's own
  disk, and a resume in 1 min 31 s. Under WSL2 with the directory on a Windows drive, the
  cache's thousands of small files go through the drive's mount: 6 min 23 s to 6 min 27 s for a
  new job, 1 min 49 s for a resume, and 8 min 38 s to 8 min 42 s for a new 4K job. On the 96 GB
  card's host, the directory on Linux's disk, a new 1080p job of 3 shapes compiled in 1 min 46 s
  and its resume in 33 s, a new 4K job of 8 shapes in 4 min 9 s and its resume in 1 min 23 s.
  `--plan` pays it too, to calibrate the compiled passes.
- **The plan's `compile:` line says how long,** from the job's own tile shapes and its drive:
  about 40 s a shape for a new job and 15 s on a resume on Linux's own disk, 65 s and 20 s on a
  Windows drive. The 1080p job measured had 6 shapes, the 4K one 8: on Linux's disk, 4 min for a
  new job and 1 min 30 s for a resume for 6 shapes, 5 min 20 s and 2 min for 8 shapes. These
  rates were measured on the RTX 5090's host; the compilation is the CPU's work, so another
  machine's may differ: the 96 GB card's host took less than the line said in every case (about
  2 min, 45 s, 5 min 20 s and 2 min for its four compilations above), and the rates stay
  provisional until more are measured. Here is a new 1080p job on a Windows drive, for which
  the line said 6 min 30 s. The Windows drive's rates were fitted on this job and the 4K one
  (Linux's on one 1080p job), so this checks the fit, not another machine:

  ```
  03:55:15 plan: compile: the VAE compiled (--compile), each pass held to 1.1 times its plain peak, in the shapes measured only; compiling its 6 shapes takes about 6 min 30 s for this new job, about 2 min on a resume, its cache warm (measured on an RTX 5090's host, on a Windows drive), paid before the DiT loads, at every start and resume, its cache kept in the job's directory
  03:55:17 compiling the VAE: its encoder and decoder, 62 causal convolutions left out of the graph, warmed at the encode's 1664x1104, 320x1104 and the decode's 1024x1024, 960x1024, 1024x144, 960x144, shots of 2, 3 latents or more; the cache in film.segments/compile-cache
  04:01:44 the VAE compiled in 6 min 27 s
  04:04:10 time: estimated from a calibration of 49 s, the models loaded in 8 min 7 s, 6 min 28 s of it compiling the VAE
  ```

- **Who gains, who loses.** At 1080p, a job of 6 shapes, the units save about 0.093 s a frame
  (100 s over 1,079 frames), and a job gains once that has paid for its compilation at the plan
  line's times. With the job's directory on Linux's own disk, a job under about 2,600 frames
  loses (under 2 minutes of video at 24 frames a second), and each resume adds about 1,000
  frames to that; on a Windows drive, about 4,200 frames, and about 1,300 a resume. A film run
  night after night gains a tenth of its time. At 4K the units' saving per frame isn't measured:
  these figures are 1080p's.
- **Its frames are not plain code's,** but they are the same in every process, a resume's
  included. Measured on whole 1080p jobs, three excerpts of about 100 frames (two of live
  action, one of anime), plain code pinned to the compiled plan's tiles, window and blocks: the
  frames under `--compile` came out 54 to 61 dB from plain code's (medians 54.9, 55.1 and 60.3),
  where another seed's came out 34 to 46 dB from them, frame by frame, on these clips. By the
  medians, the compiled frames sit 17 to 20 dB closer to plain code's than another seed's do.
  The VAE alone, compiled against plain on the same latent in the study, gave frames 59.0 to
  61.8 dB apart, 2 to 9 levels at most, and the encode's latent 0.10 to 0.14 apart at most
  ([compile.md](../../research/docs/compile.md)). Against that range, the whole jobs' medians sit 4
  to 7 dB lower on the live action and inside it on the anime; the likely reading is the DiT
  carrying the encode's small difference on, though the VAE alone wasn't measured on these
  jobs. On the live clips the largest differences sit in the frame's top-left corner, far from
  the tiles' seams, where the largest difference between two seeds sits too. So `--compile`
  is a setting of the job, recorded: a job that has made units can't be resumed with it
  switched, which is another job; a plan that has made none is planned again either way.
- **Only the shapes measured compiled:** encode and decode tiles up to 2048 px, or the 1080p
  frame whole (a frame padded to 1920x1104 at most, rows and columns each). So with it, a 1080p
  job decodes untiled where a plain one does, 22% faster than the plain VAE on the 96 GB card
  measured (1.06 times its peak, within the 1.1 the plan holds it to); above that frame the
  decode is tiled even on a card that would decode it whole: the slight colour drift of tiles,
  which `split` corrects for the most part, and a tiled pass's scratch ([disk use](#disk-use)). A
  job outside them is refused, never run plain in its place: a tile pin, or an untiled pin on a
  larger frame, beyond them, or a card where no compiled plan fits where a plain one would. The
  refusal names the pass and the shapes, and gives the ways out; here, from the planner, for
  `--decode-tile 2112` at 4K (2160x3840):

  ```
  --decode-tile 2112: the VAE compiled has the decode in tiles of 2112 px beyond the shapes measured (decode tiles up to 2048 px, or untiled on a frame padded to 1920x1104 at most)
  The same command without --compile fits
  The same command with --decode-tile 2048 fits, within the shapes measured
  ```

- **A compilation that fails** stops the run before the DiT loads, nothing run: the same command
  without `--compile` runs the plain VAE. So does a compilation that reaches PyTorch's recompile
  limit, which would leave part of the VAE uncompiled: `--compile: the compiler's recompile
  limit was reached while compiling the VAE, which would have left part of it uncompiled;
  nothing was run, the same command without --compile runs the plain VAE`.

## Integrity

A master is the product, and a lossless file can be damaged without anything saying so.

- **FFV1 damage can be silent.** ffmpeg decodes through a slice that fails its own checksum
  and exits with success, the slice hidden under the previous frame's; its only sign is a line
  among its messages. A damaged size field can make it skip slices without a word: a frame
  came back with 2,880 of its 3,072 pixels from another frame.
- **So every frame gets a checksum,** a CRC-32 computed as the frame is written, the only
  cheap moment (about 2 ms per 1080p frame). The checksums are kept with the output and
  outlive the job: `checksums/` in an output directory, a file per segment, and
  `<output>.crc32` beside a one-file output.
- **`seedvr2x verify OUTPUT`** decodes every frame and checks it, on demand: before an encoder
  or an archive trusts the output. OUTPUT is an output directory, one of its segments, or a
  one-file output. Anything ffmpeg reports while decoding fails the check too.
- **It fails on anything short of whole:** a frame that isn't as written, checksums that are
  missing, a segment that is unfinished. So this never hands sptenc an incomplete directory:

  ```
  uv run seedvr2x verify film.segments && sptenc encode film.segments film.1080p.mkv -f film.mkv
  ```

  Its last line says `film.segments: 12 checked, every frame as written` (exit 0), or which
  were not: `ERROR film.segments: of 12, 1 not as written and 1 unfinished` (exit 1).
- **Every start** checks each finished segment's size against the job's record, which is cheap,
  and makes again one that is missing or of another size, said in a warning. A finished file's
  assembly first reads every segment again against the SHA-256 recorded when it was finished
  ([the finished file](#the-finished-file)).
- **`--segment-cmd` outputs** have no checksums, their frames being your encoder's: `verify`
  decodes each segment and counts its frames against the job's record, and says so in its last
  line (`12 checked, by their frame counts alone`). A finished file made with a command has
  none either: `verify` counts its frames against the manifest beside it.

The same care goes to what the job reads: each of seedvr2x's model files is held to its pinned
size before it loads and to its pinned SHA-256 as its load reads it, once, a file that isn't the
one expected refused before any unit, and any other file is hashed at a new job's start
([README](README.md#model-files)); and the input copies frame by frame ([the input
copies](#the-input-copies)).

## Seeds and reproducibility

`--seed` sets the seed of the model's noise, 42 by default.

- **The same settings and the same plan give the same output, bit for bit,** in the same
  environment. The plan is the window cap and the tiles: on another card, fix them with
  `--window`, `--encode-tile` and `--decode-tile` to get the same output
  ([GPU memory](#fixing-a-choice-yourself)).
- **Each shot has its own noise,** drawn from the seed and the number of the shot's first
  frame in the source. So a shot's output depends only on the seed, its frames and its place:
  a resumed job, or a job run again with other cuts elsewhere, gives the untouched shots
  again, exactly.
- **A long shot's windows share one draw,** made once for the shot: a latent shared by two
  windows gets the same noise in both, which brings the result 1.2–2.0 dB closer to the
  one-window run than a draw per window.
- **The largest seed depends on the source's length:** the seed plus the last shot's first
  frame plus 1,000,000 must stay under 2^32. A seed out of range is refused before the model
  loads, with the bound for that source.
- **A picture** draws its noise from the seed itself, and its encode from the seed plus
  1,000,000: its seed goes from 0 to 4,293,967,295.
- **What changes the output's bits:** another seed, another plan, another environment (the
  GPU, PyTorch, ffmpeg). **What doesn't:** stopping and resuming, and
  how many blocks are swapped.

How much is a seed? Two seeds of the same model give outputs 37–44 dB apart
([models.md](../../research/docs/models.md)). That spread is the yardstick every figure of this
manual is read against: a change that moves the output less than another seed does is within
it.

## Reading a run

Most of seedvr2x is learnt by watching it run: each run says what it checks, what it plans and
why, and how long it has left. This section reads a real one, from a build of seedvr2x shortly
before 0.1.0, on an RTX 5090, a 32 GB card driving a Windows desktop, under WSL2.
Another program held 13 GiB of the card, which left the plan little room. The
source is a short clip, 45 frames of 960×540 at 24000/1001 frames per second with a FLAC audio
track and a cover picture, upscaled to a finished file at 1080p; then the same command is run
again:

```
uv run seedvr2x clip.mkv -o clip.1080p.mkv
```

Here paths are shown as in the default cache, and a few lines that repeat another's form are
left out; the plan's card line is shown as 0.1.0 prints it: the run printed the driver's own
figure in it too, which 0.1.0 prints only under `--verbose`. Two things of 0.1.0 differ from
this run and are said where they stand: the model files' check, which 0.1.0 makes as the models
load (below), and the plan's line naming the smaller DiT files where one would swap fewer
blocks, which 0.1.0 prints after the blocks swapped ([small cards](#small-cards)). A longer job
prints the same lines, more of them.

### The lines

Every line starts with the time of day, then its message; a warning adds `WARNING`, an error
`ERROR`, and the last line of a refused or failed run says why. The lines go to the terminal, on
standard error, and nowhere else: to keep them, `2>&1 | tee -a film.log`. Python's own warnings
come the same way, one line each (`05:15:19 WARNING UserWarning: … (file.py:10)`). A line says
the date when it changes, and the new offset when the clocks change.

`--verbose` adds debug lines, and gives every line its date, milliseconds, level and source.
Among them: ffmpeg's conversions' fingerprint, the calibration's figures, the assembly time's
disk rate and masters' size, the driver's own memory figures, the system memory the plan counts
on, and a refusal's full figures. It also shows two kinds of lines that aren't seedvr2x's, kept
out of the default output: the model's sampler's progress bar, one per window (`EulerSampler:
100%|██████████| 1/1 [00:07<00:00,  7.68s/it]`), and PyTorch's own lines from its C++ code, such
as `cudaMallocAsync`'s, where it is the allocator (Windows itself, or your own setting), each
time it trims its pool to make room (`[W1023 03:24:11.423298250
CUDAMallocAsyncAllocator.cpp:377] [cudaMallocAsync] recovered from an allocation failure by
trimming the pool and retrying.`), every few seconds in a long window packed to the budget. Both
are harmless. A `TORCH_CPP_LOG_LEVEL` of your own decides PyTorch's lines; a download's progress
bar shows either way.

### Before the plan

```
03:34:13 ffmpeg n9.0.2-22-g46d8f462ee-20261001
03:34:13 clip.mkv: the source's other streams (audio, subtitles, a cover) copied once ahead, so that one the finished file can't take is found now, not after the night's work; reading its 12 MiB, under a second
03:34:13 hekmon/seedvr2x at c14a2bc4, in Hugging Face's cache, ~/.cache/huggingface/hub
03:34:13 seedvr2x_ema_7b_sharp_fp16.safetensors: in the cache, ~/.cache/huggingface/hub/models--hekmon--seedvr2x/snapshots/c14a2bc4…/seedvr2x_ema_7b_sharp_fp16.safetensors
03:34:13 DiT seedvr2x_ema_7b_sharp_fp16.safetensors: SeedVR2's 7B DiT in fp16
03:34:13 VAE seedvr2x_ema_vae_fp16.safetensors: SeedVR2's VAE in fp16
03:34:13 Shot detector transnetv2.safetensors: TransNetV2 in fp32
03:34:15 seedvr2x_ema_7b_sharp_fp16.safetensors: reading its 15.3 GiB to check its SHA-256, about 1 min 24 s
03:35:38 seedvr2x_ema_7b_sharp_fp16.safetensors: SHA-256 5eb47fdee4b620765573a697b6f82442234e7dc7aa0beeb3ba72fc63b917a817, in 82.6 s
03:35:38 seedvr2x_ema_7b_sharp_fp16.safetensors: its size and SHA-256 as seedvr2x pins them, hekmon/seedvr2x at c14a2bc4
03:35:41 WARNING seedvr2x holds itself to the card's own memory: torch limited to the memory free less 0.5 GiB, and each step planned with a reserve by its own peak
03:35:41 WARNING the GPU's driver lends system memory where the card is full, under WSL2, whatever NVIDIA's "CUDA - Sysmem Fallback Policy" says: a run that passes the card slows down, then fails without an error to catch; the manual's "Under WSL2" section says why
03:35:41 clip.mkv: the first pass decodes its 12 MiB once, every frame, to count, time and index them and find the shots, and hashes the file meanwhile
03:35:42 shot detector: TransNetV2 (transnetv2.safetensors) on cuda:0, 4 windows of 100 frames per forward
03:35:43 clip.mkv: the shot detector scored 45 frames in 1.1 s of its own (41 fps), during a first pass of 1.4 s (33 fps)
03:35:43 shot detector: VRAM peak 0.15 GiB, given back (0 MiB still reserved by torch)
03:35:43 clip.mkv: 45 frames, 960x540 bgr0 at 24000/1001 fps, sample aspect 1:1 (display 16:9), read as RGB
03:35:43 3 shots: 2 cuts detected at --cut-threshold 0.3, and 1 possible cut (where the detector is less sure) from 0.1 up to 0.3, which --plan lists
03:35:43 1 output segment; output 1920x1080, square pixels
```

- **ffmpeg** is checked at every start, and its conversions are fingerprinted: a resume compares
  the fingerprint, which `--verbose` prints ([why zscale is required](#why-zscale-is-required)).
- **The source's other streams** are copied once ahead, for a finished file only: what the file
  can't take is found before the night's work, not at its end ([the finished
  file](#the-finished-file)).
- **The model files** are found and recognised by their tensors, and a pinned file's size is
  held to its pin. This run's build then read the 16.5 GB DiT whole to check its SHA-256, 82.6 s
  from a Windows drive, before loading it. Since 2026-11-04 nothing of seedvr2x's pinned files
  is read ahead: the line says `its size as seedvr2x pins it, hekmon/seedvr2x at c14a2bc4; its
  SHA-256 checked as it loads`, and the load hashes every byte as it reads it, once, saying `its
  size and SHA-256 as seedvr2x pins them` at its end, or refusing the file there. A file
  seedvr2x doesn't pin, on a new job, or a resume's file changed since its record, is still
  hashed at the start, the line saying first for about how long. The first run downloads them
  instead (`not in the cache, downloading 16.5 GB from hekmon/seedvr2x at c14a2bc4`).
- **The two warnings** are [WSL2's](#under-wsl2): a Linux driver gives instead one line saying
  it refuses what the card can't hold.
- **The first pass** says what it reads first, then decodes every frame, scores it for cuts, and
  says what the source is and how it is read: here an RGB source. A 1080p film runs at 700 to
  800 frames a second.
- **The shots and the segments:** 3 shots, from 2 cuts and a possible one that `--plan` would
  list, and 1 segment, the clip being under 5 seconds.

### The plan, line by line

This run's plan, its card line as 0.1.0 prints it (0.1.0 adds the smaller DiT files' line after
the blocks swapped, where one would swap fewer: [small cards](#small-cards)). Its budget line is
the earlier build's: the flat reserve of 4.5 GiB beside every step, which 0.1.0 takes only under
PyTorch's own allocator without the expandable segments, its budget line giving each step's own
reserve in its place ([under WSL2](#under-wsl2)); the block waits for a run of this version:

```
03:35:43 plan: card: NVIDIA GeForce RTX 5090, 14.91 GiB free on the whole card by NVML: the run is held to the card's own memory, its driver giving more than the card has
03:35:43 plan: budget: 9.91 GiB, the 14.91 GiB free less torch's limit, 0.50 GiB under it, and the reserve of 4.50 GiB left to torch's allocator beyond a step's peak; the margin of 0.60 GiB is in the reserve
03:35:43 plan: frames: 1920x1080 padded to 1920x1104 for the model, 8,280 tokens a latent
03:35:43 plan: shots: 3, the longest of 42 frames (12 latents)
03:35:43 plan: windows: 7 latents at most (25 frames), the longest the budget holds: 2 of 3 shots in one window, 1 join; a longer window, fewer joins; --window N caps them
03:35:43 plan: quality: standard, the default, one run a shot; --quality enhanced or maximum runs 2 or 4 and takes each frame from the one that rebuilds it best, for 2 or 4 times the GPU time; deghost takes each frame on its own, for animation whose fast scenes ghost
03:35:43 plan: blocks swapped: 33 of the DiT's 36, the fewest that hold the window: slower, not worse; --swap-blocks N
03:35:43 plan: the VAE: off the GPU in the DiT's phase, its 0.47 GiB given to the window
03:35:43 plan: the DiT in the VAE's passes: which model stays on the GPU in which phase, as much of the DiT as fits beside each: in the encode, 1 of the DiT's blocks on the GPU; in the decode, the DiT off the GPU
03:35:43 plan: system memory: 18.77 GiB in all; 15.81 GiB pinned for 36 blocks, the DiT's other parameters and the VAE; 0.03 GiB for the longest shot at the most, as its windows are merged
03:35:43 plan: encode: tiles of 768 px overlapping by 64, 3 across, 2 down, the whole frame not fitting the budget, the largest that do, up to 2048 px: a slight colour drift, which split corrects; --encode-tile PX
03:35:43 plan: decode: tiles of 640 px overlapping by 64, 4 across, 2 down, the whole frame not fitting the budget, the largest that do, up to 2048 px: a slight colour drift, which split corrects; --decode-tile PX
03:35:43 plan: the VAE's room: what each VAE pass leaves free, for the large pieces of memory a pass asks for at once: 1.25 GiB of the budget
03:35:43 plan: scratch: what a tiled pass keeps of the shot's frames between its tiles: 0.53 GiB for the longest tiled shot; in system memory up to an allowance of 0.53 GiB, which holds every shot's
03:35:43 plan: disk: the masters at most 72 MiB, twice that, 144 MiB, while the file is assembled, and the source's other streams; 84 GiB free on its disk, enough
03:35:43 plan: predicted peaks: encode 8.58 GiB, DiT 9.67 GiB, decode 8.61 GiB; the decode bounds the plan, its room counted, 0.04 GiB under the budget
03:35:43 plan: time: measured, not guessed: a calibration of the job's own steps once the models are loaded, its cost said then; it gives the job's time and each unit's time left and end; --until HH:MM stops before a unit that wouldn't finish by then
03:35:43 plan: pinned: nothing; --window, --swap-blocks, --encode-tile and --decode-tile each fix a choice
03:35:43 torch held to 14.45 GiB on the GPU: the 14.91 GiB free on the whole card, less 0.5 GiB, and what it holds
```

Every run prints this block before its first unit, a resume too, whose kept choices say
`kept from the job's record, so that the output stays bit for bit`. Each line names its value,
why it was taken, what it costs, and the option that changes it ([GPU memory](#gpu-memory)):

- **card** and **budget:** what the plan counts on. Under WSL2, the whole card's free memory
  (14.91 GiB here, the other program and the desktop holding the rest), less 0.5 GiB left to the
  card and, in that build, the 4.5 GiB reserve: 9.91 GiB; 0.1.0 counts on the 14.41 and leaves
  each step its own reserve beyond its peak, which the budget line names. On Linux, on a card
  nothing else uses, it is one line, the free memory less the 0.6 GiB margin. Under WSL2,
  `--verbose` puts a line after the card's with the driver's own figure, which the run isn't
  held to.
- **frames:** the model works on frames padded to multiples of 16 (the padding is trimmed);
  a latent of this size is 8,280 tokens, what a window's memory and time go by.
- **shots:** the longest decides the windows: here 42 frames, 12 latents.
- **windows:** the longest window the budget holds, 7 latents: the biggest lever on quality.
  The two short shots fit whole; the long one runs in two windows, 1 join.
- **quality:** the level, and what the others would cost ([several runs of a
  shot](#several-runs-of-a-shot---quality)). Where the cut list marks shots, the line begins
  `quality: by the cut list's marks,` and names each level with its count of shots and what it
  does, `--quality`'s said as every shot the list doesn't mark where some are unmarked, then the
  runs in all, each shot's at its level, and the frames on disk for the shot that keeps the most
  between its runs, where one keeps any ([a level per
  shot](#a-level-per-shot-marked-in-the-cut-list)). The windows line then counts the shots that
  have windows, the `deghost` ones said after it, one a frame.
- **deband:** with `--deband` alone, after the quality line: the filter, where it runs, and the
  shot detection reading the source as it is ([banded sources](#banded-sources---deband)).
- **blocks swapped:** 33 of the DiT's 36 wait in system memory, so that the window gets their
  room. Slower, not worse: swapping changes no bit. A DiT file in float16 or int8 that swaps
  blocks may be followed by a line naming the smaller files that would plan the job better,
  swapping fewer blocks or running a longer window ([small cards](#small-cards)).
- **the VAE** and **the DiT in the VAE's passes:** which model stays on the GPU in which phase.
- **system memory:** 18.77 GiB of the host, 15.81 pinned. A host short of it gets another plan,
  or a refusal naming each part ([small cards](#small-cards)).
- **encode** and **decode:** untiled where the whole frame fits, else the largest tiles that
  do: with 9.91 GiB, both passes tiled. Where some shot takes each frame on its own (`deghost`),
  or every shot is of one frame, each is followed by a line of its own, `encode of a frame
  alone:` and `decode of a frame alone:`, the frames' tiles, of at most 1280 and 832 px, and why
  ([the plan](#the-plan)); the line above it is then the calibration's passes', and the other
  shots' where there are some.
- **the VAE's room:** what each VAE pass leaves free ([the plan](#the-plan)).
- **scratch:** a tiled pass keeps the shot's frames between its tiles: in system memory up to
  an allowance, and past it in a file beside the job. Here every shot's fits in memory. Where
  every shot takes each frame on its own, it is a frame's (`for a frame, each frame's pass
  alone`), or `none` where a frame's encode and decode are untiled.
- **disk:** the masters the job will write, twice that while the file is assembled, against the
  free space of their disk ([disk use](#disk-use)).
- **predicted peaks:** each phase's, and which one bounds the plan: here the decode, 0.04 GiB
  under the budget.
- **time:** the times come once the calibration has run.
- **pinned:** what you fixed. Nothing here.
- **torch held to:** under WSL2, the limit PyTorch is held to, past which a step is refused
  rather than lent the system's memory.

A longer job on the first 96 GB card, under Linux, plans otherwise: the
960×540 copy of Sol Levante (the short of [the example](#an-example-sol-levante), 6,314 frames
in 62 shots) to 1080p, planned by a build before 0.1.0, these lines worded as 0.1.0 words them:

```
03:23:11 plan: card: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 94.21 GiB free, a budget of 93.61 GiB: the margin of 0.60 GiB left to the desktop and other programs; no reserve, the driver refusing memory the card doesn't have
03:23:11 plan: windows: 91 latents at most (361 frames), the longest the budget holds: 60 of 62 shots in one window, 5 joins; a longer window, fewer joins; --window N caps them
03:23:11 plan: blocks swapped: 36 of the DiT's 36, the fewest that hold the window: slower, not worse; --swap-blocks N
03:23:11 plan: system memory: 19.03 GiB in all; 15.66 GiB pinned for 36 blocks and the VAE; 0.97 GiB for the longest shot at the most, at its longest window
03:23:11 plan: encode: untiled, the whole frame fitting the budget; --encode-tile PX tiles it
03:23:11 plan: decode: untiled, the whole frame fitting the budget; --decode-tile PX tiles it
03:23:11 plan: predicted peaks: encode 21.78 GiB, DiT 93.39 GiB, decode 37.15 GiB; the DiT's phase bounds the plan, 0.22 GiB under the budget
```

Its windows are 91 latents long, 5 joins in all, where the RTX 5090, beside its desktop, planned
the same job in windows of 19 latents, 60 joins; and nothing is tiled; it swaps every block, to
give the longest shot windows of 91 latents.

### The time

```
03:37:03 15.81 GiB of host memory pinned for the weights that leave the GPU: 36 of the DiT's blocks, the DiT's other parameters, the VAE; the DiT's last 33 blocks swapped
03:37:03 models loaded in 80.3 s
03:37:50 time estimates: the job's own steps timed once, in 44.9 s, for the time left and --until
03:37:50 time: about 57 s on this GPU as it runs now: 14 s for 3 encodes, 14 s for 4 windows, 29 s for the decode and write of 1 segment
03:37:50 time: then about 6 s to join the segments into the finished file
03:37:50 time: the longest unit, segment 1/1's decode and write, about 29 s: --until may stop up to about 1.15 times that before its time
03:37:50 time: estimated from a calibration of 45 s, the models loaded in 1 min 20 s
```

- **The models load,** the pinned memory with them, then **the calibration** times the job's own
  steps ([the time estimates](#the-time-estimates)): 45 s here.
- **The job's time,** by phase, then the assembly's, estimated cautiously.
- **The longest unit,** the segment's decode here: how early `--until` may stop.

`--plan` says more, before a job has made a unit: each `--quality` level's time, every shot at
it, and with `--until` whether the job ends by then. Where the cut list marks shots, the job's
own time is its shots' each at its level, said last on that line, `as marked in the cut list
about … (this job's)`. The Sol Levante short, 4.4 minutes, planned to 1080p on
that RTX 5090 by a build before 0.1.0, beside its desktop,
`--until 07:30`, its assembly line left out (0.1.0 words it otherwise):

```
05:40:01 time: about 1 h 31 min on this GPU as it runs now: 21 min 19 s for 62 encodes, 18 min 44 s for 122 windows, 51 min 22 s for the decode and write of 24 segments
05:40:01 time: the longest unit, segment 24/24's decode and write, about 14 min 16 s: --until may stop up to about 1.15 times that before its time
05:40:01 time at each --quality: standard about 1 h 31 min (this job's), enhanced about 3 h 1 min, maximum about 6 h 0 min
05:40:01 time: estimated from a calibration of 55 s, the models loaded in 1 min 17 s, which the run pays again before its first unit
05:40:01 --until: by its estimate the job ends by 2026-10-23 07:30 CEST, at about 07:23
```

About an hour and a half on that card, the decode the longest phase; 3 h for `enhanced`, 6 h for
`maximum`; and the verdict of `--until`: this job ends by 07:30, at about 07:23. The first 96 GB
card, its clock capped by a fault, estimated it at about 9 hours, its calibration alone taking 13
min 46 s, before windows over 30 latents were sampled shorter:

```
03:36:59 time: about 8 h 58 min on this GPU as it runs now: 2 h 13 min for 62 encodes, 1 h 43 min for 67 windows, 5 h 2 min for the decode and write of 24 segments
03:36:59 --until: by its estimate the job doesn't end by 2026-10-23 07:30 UTC: it would stop before segment 14/24's decode and write, at about 07:25, 3 h 34 min of its 8 h 58 min done; the same command then resumes
```

### Each unit

```
03:38:01 shot 1/3, frames 0 to 41 (42), seed 42: encoded in 11.3 s, VRAM peak 8.19 GiB; about 51 s left, the job ending about 03:39
03:38:07 shot 1/3: window 1/2, latents 0 to 6, in 5.9 s, VRAM peak 9.67 GiB; about 46 s left, the job ending about 03:39
03:38:12 shot 1/3: window 2/2, latents 5 to 11, in 5.3 s, VRAM peak 9.67 GiB; about 40 s left, the job ending about 03:39
03:38:14 shot 2/3, frames 42 to 43 (2), seed 84: encoded in 1.7 s, VRAM peak 7.04 GiB; about 39 s left, the job ending about 03:39
03:38:16 shot 2/3: window 1/1, latents 0 to 1, in 2.0 s, VRAM peak 4.50 GiB; about 37 s left, the job ending about 03:39
03:38:17 shot 3/3, frames 44 to 44 (1), seed 86: encoded in 0.7 s, VRAM peak 3.36 GiB; about 36 s left, the job ending about 03:39
03:38:18 shot 3/3: window 1/1, latents 0 to 0, in 1.3 s, VRAM peak 3.41 GiB; about 35 s left, the job ending about 03:39
03:38:43 shot 1/3: decoded in 24.9 s, VRAM peak 8.61 GiB; RAM 18.04 GiB, peak 18.86 GiB; about 9 s left, the job ending about 03:39
03:38:46 shot 2/3: decoded in 2.7 s, VRAM peak 6.25 GiB; RAM 18.02 GiB, peak 18.86 GiB; about 7 s left, the job ending about 03:39
03:38:47 shot 3/3: decoded in 1.4 s, VRAM peak 3.03 GiB; RAM 18.04 GiB, peak 18.86 GiB; about 1 s left, the job ending about 03:39
03:38:47 upscaled in 57.3 s; wrote clip.1080p.mkv.work: 45 frames, yuv420p10le
03:38:47 checking the bytes of 1 segment, 45 MiB, under a second
03:38:49 clip.1080p.mkv: assembled, 45 frames of 1 segment with its audio and its cover picture, and 0 chapters of clip.mkv, 45 MiB: joined in 0.7 s, checked by its packets in 0.5 s; the other streams at most 0.04 s ahead of the video in the file
03:38:49 wrote clip.1080p.mkv: 45 frames from 1 segment, with its audio and its cover picture, and 0 chapters, assembled in 1.4 s
03:38:49 clip.1080p.mkv.work: removed, its job assembled
```

- **Each shot's encode** names its frames and its seed (the seed plus the shot's first frame,
  [seeds](#seeds-and-reproducibility)), its time and the GPU memory it peaked at, then the
  job's time left and the time of day it should end, corrected after every unit.
- **Each window** names its latents. The 12-latent shot runs as `window 1/2` and `window 2/2`,
  sharing 2 latents. With `--quality`, each run is named too:
  `shot 1/2, run 2/4 (from its frame 1)`.
- **The decode** comes once every shot of the segment is encoded and upscaled, a line per shot:
  the frames come out late, then all at once. `RAM` is the process's system memory, the
  pinned copies included.
- **The VRAM peaks** are what to read beside nvidia-smi ([GPU memory](#what-nvidia-smi-shows)):
  none over the plan's prediction.
- **The assembly** checks the segments' bytes, joins them with the audio and the cover, checks
  the file by its packets, puts it in place with its manifest beside it, and removes the work
  directory ([the finished file](#the-finished-file)). The whole run took 57.3 s for about 57 s
  estimated, after 1 min 20 s of model load and 45 s of calibration: on a short job, those two
  weigh most.

The same command again, the job finished:

```
03:38:51 ffmpeg n9.0.2-22-g46d8f462ee-20261001
03:38:51 hekmon/seedvr2x at c14a2bc4, in Hugging Face's cache, ~/.cache/huggingface/hub
03:38:51 seedvr2x_ema_7b_sharp_fp16.safetensors: in the cache, ~/.cache/huggingface/hub/models--hekmon--seedvr2x/snapshots/c14a2bc4…/seedvr2x_ema_7b_sharp_fp16.safetensors
03:38:51 seedvr2x_ema_7b_sharp_fp16.safetensors: its size and SHA-256 as seedvr2x pins them, hekmon/seedvr2x at c14a2bc4
03:38:54 clip.1080p.mkv: finished already, its 45 frames
```

The model files and the source have the size and the time the record holds, so nothing is read
or hashed: 3 s, where hashing the model files took 85 s at the first run's start.

`seedvr2x verify` then checks every frame against the checksums written beside the file; on
another finished file, the 73 frames of the bird of [the example](#an-example-sol-levante):

```
05:46:04 bird.1080p.mkv: every frame as written
05:46:04 bird.1080p.mkv: 1 checked, every frame as written
```

## Options

`uv run seedvr2x --help` is the reference for what the installed version takes; for figures,
this manual is.

**Input and output**

| Option | What it does |
|---|---|
| `input` | The source: one video file, or one picture (PNG, JPEG, WebP, TIFF, BMP or a GIF of one frame), told by its content, never by its name ([still pictures](#still-pictures)). |
| `-o`, `--output OUTPUT` | A `.mkv` path: the finished file, its job in `OUTPUT.work` until it is whole ([the finished file](#the-finished-file)). Another video suffix (`.mp4`, `.mov`…) is refused. Anything else: a directory of output segments, new or empty, or an unfinished job's, which the command resumes ([the two workflows](#the-two-workflows)). A picture's: a new `.png` or `.webp` file, nothing replaced; a video refuses both. |
| `--format {gbrp16le,yuv420p10le,png,png8}` | The output's format, `yuv420p10le` by default ([the formats](#the-formats)). A picture's `.png` is 16-bit, `png8` 8-bit; a `.webp` takes none. |
| `--segment-cmd CMD` | Your encoder's command, run once per output segment, `{out}` the file it writes ([`--segment-cmd`](#--segment-cmd-your-encoder-during-the-run)). Refused with `--format png`. |
| `--resolution RESOLUTION` | The output's short side in pixels, 1080 by default. |
| `--min-segment SECONDS` | Output segments last this long at least, 5 by default; 0 keeps every cut. |

**Shots**

| Option | What it does |
|---|---|
| `--cuts FILE` | A cut list, in place of the detector ([the cut list](#the-cut-list)). |
| `--cut-threshold P` | The shot detector's threshold, above 0 and at most 1; 0.3 by default. Refused with `--cuts`. |
| `--plan [FILE]` | Plan the job and stop before the upscale: the first pass, the cut list written to FILE with its two playlists, the models loaded for the calibration, the plan and the times printed ([reading a run](#reading-a-run)). A video needs FILE; for a picture, `--plan` alone, with no file: its plan, nothing loaded or written. |

**The model and the picture**

| Option | What it does |
|---|---|
| `--model-dir MODEL_DIR` | Read the model files in that directory, by name, and download nothing ([README](README.md#model-files)). |
| `--dit-model DIT_MODEL` | The DiT's file: `seedvr2x_ema_7b_sharp_fp16.safetensors` by default, or `seedvr2x_ema_7b_fp16.safetensors`, or the two in int8, `seedvr2x_ema_7b_sharp_int8_convrot.safetensors` and `seedvr2x_ema_7b_int8_convrot.safetensors`: half the DiT's weights, multiplied in 8 bits, or the two in the dynamic GGUF, `seedvr2x_ema_7b_sharp_dyn.gguf` and `seedvr2x_ema_7b_dyn.gguf`: under a third of float16's weights ([the model](#the-model)). |
| `--vae-model VAE_MODEL` | The VAE's file, `seedvr2x_ema_vae_fp16.safetensors` by default. |
| `--seed SEED` | The seed, 42 by default ([seeds](#seeds-and-reproducibility)). |
| `--quality LEVEL` | `standard` (the default), `enhanced` or `maximum`: each shot run 1, 2 or 4 times ([several runs of a shot](#several-runs-of-a-shot---quality)); `deghost`: each frame on its own, about twice `standard`'s time, for animation whose fast scenes still ghost ([each frame on its own](#each-frame-on-its-own---quality-deghost), [animation](#animation)). |
| `--color-correction {split,none}` | `split` by default ([colour correction](#colour-correction)). |
| `--deband` | Smooth the source's banding before the model: ffmpeg's deband at 16 bits on every frame the job reads, at any level, the shots found on the source as it is; it costs some precision of the lines on animation and detail on live action, so it is never on by default; a setting of the job, refused for a picture ([banded sources](#banded-sources---deband), [animation](#animation)). |
| `--compile` | Compile the VAE: about a tenth less time on a long job, minutes of compilation at every start, its frames not plain code's; a setting of the job ([compiling the VAE](#compiling-the-vae---compile)). |

**What the source says of itself, when it is missing or wrong**

| Option | What it does |
|---|---|
| `--input-matrix {bt2020nc,bt470bg,bt709,smpte170m}` | The matrix of a YUV source. |
| `--input-sar N:D` | The source's sample aspect ratio. |
| `--frame-rate N/D` | The source's frame rate, when its timestamps contradict the one it declares, written exactly: `24000/1001`, or a whole number ([a frame rate its timestamps contradict](#a-frame-rate-its-timestamps-contradict)). |

**Memory** ([fixing a choice yourself](#fixing-a-choice-yourself))

| Option | What it does |
|---|---|
| `--window LATENTS` | A cap on the windows, in latents, 5 at least. |
| `--encode-tile PX`, `--decode-tile PX` | The VAE's tiles: a multiple of 64 from 512 up, or 0 for an untiled pass. |
| `--swap-blocks N` | The DiT's last N blocks swapped, from 0 to 36. Not a setting of the job: a resume may change it. |

Each is taken exactly or refused; without them, the planner chooses.

A picture takes `-o`, `--format`, the model files' three, `--resolution`, `--plan` alone,
`--seed`, `--color-correction`, `--input-sar`, the three pins above and `-v`, and refuses every
other option, saying why ([still pictures](#still-pictures)).

**Running**

| Option | What it does |
|---|---|
| `--until HH:MM` | Stop before the first unit that wouldn't finish by then, exit 75 ([stopping at a set time](#stopping-at-a-set-time)). With `--plan`, say whether the job ends by then. |
| `--accept-env-change` | Resume a job whose environment changed, or whose recorded shape no longer fits the card's memory free, its output from there no longer the uninterrupted run's bit for bit ([`--accept-env-change`](#--accept-env-change)). |
| `--dump-frames DIR` | Also save every output frame as a float32 `frame_NNNNNN.npy` file, for measurements. Refused inside the job's directory. |
| `-v`, `--verbose` | Debug lines, each with its date, level and source ([reading a run](#the-lines)). |
| `--version`, `-h`, `--help` | The version; the help. |

`uv run seedvr2x verify OUTPUT` checks an output ([integrity](#integrity)).

seedvr2x runs on the first CUDA device its process sees. On a machine with several cards,
CUDA's own `CUDA_VISIBLE_DEVICES` chooses which, and separate jobs run on separate cards.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The job is finished, by this run or an earlier one (`finished already`); or a plan written by `--plan`, a finished directory job's cut list included; or `--plan` on a file's job with its assembly alone left, its cut list written and the assembly's time said. For `verify`: every frame as written. |
| 1 | Refused or failed: the last log line says why. Also `--plan` on a finished file's job, or on a finished directory job whose frame index isn't trusted, which make no cut list; or a cut list `--plan` couldn't write. For `verify`: a frame not as written, checksums missing, a segment unfinished, or no output to check. |
| 2 | An unknown option, a missing argument, or a value of the wrong form (`--until 7h30`, `--frame-rate 23.976`). |
| 75 | Stopped by `--until`, to be run again. |
| 130 | Stopped by Ctrl-C. |
| 143 | Stopped at once by SIGTERM; on Windows by Ctrl-Break, or the console window closed. |

A picture's run takes the same codes: 0 once its file is written, or its plan said by `--plan`.

## The files of a job

An output directory:

```
film.segments/
  seg_000000.mkv           the output segments, in order
  seg_000001.mkv
  checksums/               none with --segment-cmd
    seg_000000.crc32       a CRC-32 per frame; kept with the output
    seg_000001.crc32
  manifest.json            the job's record: settings, environment, source, plan, shots, segments
  frame_index.bin          the first pass's record: each frame's timestamp, checksum and
                           probability of a cut
  compile-cache/           with --compile, the VAE's compiled kernels, for a resume
  resume/                  saved work, removed as the segments finish
    shot_000123/           a shot, named by its first frame
      latent.pt
      window_0000.pt
      latent_000000.pt     at deghost, each frame's latent, given up once its window is kept;
                           its window is window_0000.pt, one a frame
      run1_latent.pt       with --quality, the later runs' units (run1_ to run3_)
      runs.kept            with --quality, the earlier runs' frames
      scratch.bf16         a tiled pass's scratch, past its allowance of system memory
      input.mkv            the input copy, and its checksums
      input.crc32
```

- With `--format png`, each segment is a directory, `seg_000000/`, of frames numbered from
  `000000.png`.
- Every file is written under a `.partial` name and renamed when whole (a segment command's
  file under `seg_000000.partial.mkv`, keeping the suffix its muxer goes by).
- When the job is finished, the segments, `checksums/`, `manifest.json` and `frame_index.bin`
  remain, and `compile-cache/` with `--compile`, for you to remove. sptenc reads the `.mkv`
  files alone.

A finished file, `film.1080p.mkv`, has its job in `film.1080p.mkv.work` beside it, laid out as
above, until the file is whole. Then `film.1080p.mkv`, `film.1080p.mkv.crc32` (none with
`--segment-cmd`) and the job's manifest, `film.1080p.mkv.manifest.json`, remain: the record by
which the same command knows the job is finished. A work directory that holds anything else is
left as it is, with its manifest, and named.

A picture keeps none of these: its output is the one file `-o` names.

## Environment variables

| Variable | Effect |
|---|---|
| `HF_HOME`, `HF_HUB_CACHE` | Where Hugging Face's cache is: `HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`. The model files go there. |
| `HF_HUB_OFFLINE=1` | Keeps the network out: the model files are taken from the cache, and a missing one is refused. `TRANSFORMERS_OFFLINE` does the same where `HF_HUB_OFFLINE` is unset. |
| `HF_HUB_DISABLE_TELEMETRY` | Set to `1` by seedvr2x unless you have set it. |
| `TORCH_CPP_LOG_LEVEL` | PyTorch's lines from its C++ code: set to `ERROR` by seedvr2x unless `--verbose` is given, so that they stay out of the default output; a value of your own is kept ([the lines](#the-lines)). |
| `TORCHINDUCTOR_CACHE_DIR` | PyTorch's compile cache: under `--compile`, replaced by the job's own `compile-cache/` ([compiling the VAE](#compiling-the-vae---compile)). |
| `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_ALLOC_CONF` | PyTorch's allocator. Unless you set one, seedvr2x sets the first: `backend:native,expandable_segments:True` on Linux, WSL2 included, `backend:cudaMallocAsync` on Windows itself ([GPU memory](#what-nvidia-smi-shows)). |
| `CUDA_VISIBLE_DEVICES` | CUDA's own: which card the job sees. |
| `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` | PyTorch's: `1` has it compute float32 matrix products in TF32. An int8 DiT is refused where it is `1`, read at the start, `--plan` too; float16 and the GGUF run as before ([the int8 files](#the-int8-files)). |
