# The VAE's tiles by speed and by output: a frame alone and a slice, on two cards

> Status: **measured** (the night of 2026-12-03/04, seedvr2x at `aaacf9c`, tree `1105130d`, on two
> cards: an RTX PRO 6000 Blackwell of 96 GB under Linux, impl-box-19, and an RTX 5090 of 32 GB
> under WSL2 beside its desktop, impl-wsl2-14; torch 2.14.1+cu130 on both). Models: the sharp 7B
> DiT in fp16 (`seedvr2x_ema_7b_sharp_fp16`) and the VAE in fp16 (`seedvr2x_ema_vae_fp16`), read
> from the jobs' own logs. Through [`scripts/hold_probe.py`](../scripts/hold_probe.py) (step 1),
> seedvr2x's own command (steps 2 and 3), and
> [`scripts/frame_tiles_psnr.py`](../scripts/frame_tiles_psnr.py),
> [`scripts/frame_tiles_hash_pieces.py`](../scripts/frame_tiles_hash_pieces.py) and
> [`scripts/frame_tiles_hash_whole.py`](../scripts/frame_tiles_hash_whole.py). Every figure is
> measured unless it is marked *inferred*; where the two nights' own reports and design's checks of
> them differ, the checks' figures are the ones here.

## Why

DESIGN.md (Each frame on its own, "Its larger tiles are slower") records that a frame alone's VAE
passes, which took the largest tiles that fit, ran longer the larger the tile, the whole frame
slowest, and leaves one question open: each pass's time and output by tile side, a frame alone's
and a slice's, on both cards, before a cap is decided. This document answers it. Tiles shape the
output (DESIGN.md), so speed and output are measured here apart, then together on whole jobs.

## Method

**The clip.** 48 frames of a 720p animation clip (the first 48 frames of the source, stream-copied
FFV1; the framemd5 of the frames is the source's own). Every job: an empty cut list (one shot),
`--seed 42`, `--format gbrp16le` (16-bit RGB masters, which the comparison reads) and `-v`.

**Step 1: speed by tile side**, `hold_probe.py --without dit` (the shipped VAE alone, the DiT off
the card), one process a size, torch's own allocator with expandable segments. Each step three
times in a row, the first a warm-up; the figure is the mean of the other two, in seconds a frame.
The steps: `e1` a frame alone's encode and `d1` its decode (one latent), `e13` a slice's encode
(13 frames) and `d4` its decode (4 latents, 13 frames), each at 512, 640, 768, 832, 1024, 1280,
1536 and 1792 px, 2048 px at 4K, and untiled (`v1`, `v4` for the untiled decodes). 1080p is
padded to 1920x1104, 4K to 3840x2192. The decode steps hash their output (SHA-256 of
`piece.float().cpu().numpy().tobytes()`, as `hold_probe` does) to check bits, so their seconds
include the hash, which does not depend on the tile side:
- the 96 GB card timed it alone and subtracts it (its decodes below are the decode's own
  seconds): 1080p 0.020 s for one frame and 0.27 s for 13, 4K 0.083 and 1.07 s
  ([`frame_tiles_hash_pieces.py`](../scripts/frame_tiles_hash_pieces.py): a random tensor of the
  decode's output shape and dtype, hashed one frame at a time);
- the RTX 5090 timed it the same way but did not subtract it (its decodes include it): 1080p
  0.02 s and 0.30 s, 4K 0.09 and 1.9 s
  ([`frame_tiles_hash_whole.py`](../scripts/frame_tiles_hash_whole.py): one piece for the whole
  output, fixed padded sizes 1104x1920 and 2176x3840, 0.7% fewer rows than the probe's 4K
  frame). Its decode percentages are over times that hold a constant, so the differences between
  sides are slightly understated, by arithmetic. The two hash scripts differ in how the output is
  cut and in the 4K padded height, so both are kept.

The RTX 5090 ran `--under 0.5` (torch held 0.5 GiB under the memory free, seedvr2x's own hold: under
WSL2 the driver lends system memory, so without a cap a step past the card would be slowed rather
than refused); the 96 GB card ran uncapped, its driver refusing what the card lacks. The RTX 5090
ran the untiled slice steps, the most likely refused, last in a process, so that a refusal would
move no other step's cuDNN choices; its tiled slice decodes refused at the cap still came before the
untiled `e13` and `v4` (its report's third question); the 96 GB card did not empty torch's cache
between steps. The RTX 5090 repeated the whole step 1 once (after2) and measured sides between the
grid's (after4, 1,088 to 1,664 px for the encode, 576 to 1,152 for the decodes).

**Steps 2 and 3: the clip by tile pins**, jobs of seedvr2x's command at `--quality deghost` (step 2:
each frame alone, `e1`/`d1`'s passes) and at `--quality standard` (step 3: the packed slice, one
shot, windows of 13 latents at most), `--encode-tile` and `--decode-tile` pinned in pairs, at
`--resolution 1080` and `2160`. The pairs: 512/512 and 1088/832 (the tiles frames alone took on the
emulated cards of 8 to 16 GB, DESIGN.md), the fastest sides step 1 found for each pass with the
other pass at the reference's, and, at standard, the slice's fastest sides. Each pass's seconds a
frame come from the job's unit lines ("upscaled" is the job's units, without the load, the first
pass and the calibration). At `standard` the windows were pinned to the reference's own plan so that
only the tiles change: `--window 13 --swap-blocks 0` at both sizes on the 96 GB card, at 1080p on
the RTX 5090, and `--window 8 --swap-blocks 26` at 4K on the RTX 5090.
- **The references are tiled** on both cards where a pass could not be untiled, and a reference
  is the job every pair is compared with.
  - 96 GB card: untiled encode and decode at 1080p (`0/0`, both levels; the plan's own, *inferred*:
    its pinned jobs' plan lines predict 36.12 and 51.50 GiB with 40.92 GiB to spare, and no
    unpinned plan was run); at 4K the plan refuses `--decode-tile 0` (114.23 GiB needed, 94.26
    free), so both 4K references are untiled encode and 2048-px decode (`0/2048`), and a pair
    whose decode was to be untiled took 2048. The refusal names that tile "with the decoder's
    tail a frame at a time"; the pinned `0/2048` jobs ran without the tail (none in any log), so
    that reference is not what an unpinned plan would run.
  - RTX 5090: the plan refused `0/0` everywhere, because the calibration's 13-frame passes take
    the pin too. The references are `0/1472` at 1080p and `1472/1280` at 4K, the refusal's
    "largest tile that fits" (a 64-px search found 1472 at 1080p; at 4K the refusal's own named
    tile was taken), and they took the decoder's tail (below).
- **The plan's own jobs** (RTX 5090 only, deghost, unpinned): the frames' tiles by one frame's
  figures, 1080p whole frames for both passes, 4K whole encode and 2048-px decode; neither took
  the tail. Their calibration took the slice's tiles (1080p: decode 1152 px; 4K: encode 1472,
  decode 1088).

**The output comparison** ([`frame_tiles_psnr.py`](../scripts/frame_tiles_psnr.py)): both masters
read through ffmpeg's rawvideo pipe as 16-bit RGB; per frame the PSNR of BT.709 luma
(0.2126 R + 0.7152 G + 0.0722 B, float64 on the codes), peak 65535; the mean over the 48 frames
and the worst frame (PSNR-Y mean / worst, in dB), and the largest R, G or B code difference. Both
cards' figures came from this method (the RTX 5090's script was the same reading and arithmetic
with fewer output fields). The 96 GB card's later comparisons also give the differences' spread.
PSNR-Y here is a distance from a reference job, not a quality.

**The controls.**
- Same pins again: on the RTX 5090 the four references gave 48 of 48 frames equal bit for bit; on
  the 96 GB card two pairs (1080p deghost 512/512 and 1088/832) gave every PSNR, worst frame,
  largest difference and the masters' CRC to the digit, their units' times differing by 1.3% and
  0.1%. Run-to-run spread of the units on the RTX 5090: 0.3% (1080p deghost), 1.1% (4K deghost),
  1.1% (1080p standard), 0.9% (4K standard).
- `--seed 43` at each reference's settings: how far a seed alone moves the output. Mean / worst
  PSNR-Y, 96 GB card: deghost 1080p 36.21 / 26.83, 4K 38.09 / 28.35; standard 1080p 41.87 / 32.34,
  4K 43.52 / 35.64. RTX 5090: deghost 36.22 / 26.81 and 37.91 / 28.26; standard 41.82 / 32.21 and
  43.67 / 36.11.

## Step 1: seconds a frame by tile side

Allocated peaks are the same on both cards to the figure printed but one (GiB, torch's allocated
peak above the weights): the 4K slice decode `d4` in 1280-px tiles, 26.89 GiB on the 96 GB card and
26.10 on the RTX 5090, at its cap with one of its runs refused; the table gives the 96 GB card's.

| side | 1080 e1 | d1 | e13 | d4 | 4K e1 | d1 | e13 | d4 |
|---|---|---|---|---|---|---|---|---|
| 512 | 1.50 | 2.35 | 4.02 | 6.39 | 1.50 | 2.35 | 4.02 | 6.39 |
| 640 | 2.07 | 3.00 | 5.42 | 8.59 | 2.07 | 3.00 | 5.42 | 8.59 |
| 768 | 2.76 | 4.10 | 7.58 | 11.60 | 2.76 | 4.10 | 7.58 | 11.60 |
| 832 | 3.15 | 4.73 | 8.81 | 12.80 | 3.15 | 4.73 | 8.81 | 12.80 |
| 1024 | 4.01 | 5.25 | 10.97 | 17.95 | 4.01 | 5.25 | 10.97 | 17.95 |
| 1280 | 4.34 | 5.90 | 14.05 | 23.66 | 4.95 | 6.74 | 16.17 | 26.89 |
| 1536 | 5.10 | 6.98 | 16.75 | 27.80 | 6.15 | 8.48 | 22.00 | 37.24 |
| 1792 | 5.87 | 7.52 | 18.89 | 31.78 | 7.58 | 10.29 | 28.94 | 49.43 |
| 2048 | - | - | - | - | 8.84 | 12.57 | 36.83 | 63.84 |
| untiled | 5.58 | 7.69 | 19.85 | 33.82 | 15.17 | 24.16 | 71.29 | refused |

The 4K untiled slice decode (`v4`) was refused on the 96 GB card in three runs out of three, and
again in a fresh process with the cache emptied (88.32 GiB allocated, 20.07 more asked, beyond the
card); on the RTX 5090 it and every other step past its cap were refused.

### The 96 GB card (a decode is its own seconds, the hash out)

| side | 1080 e1 | d1 | e13 | d4 | 4K e1 | d1 | e13 | d4 |
|---|---|---|---|---|---|---|---|---|
| 512 | 0.325 | 0.645 | 0.187 | 0.417 | 1.175 | 2.492 | 0.731 | 1.679 |
| 640 | 0.295 | 0.549 | **0.174** | **0.395** | 1.210 | 2.322 | **0.703** | **1.639** |
| 768 | 0.280 | 0.549 | 0.178 | 0.403 | 1.220 | 2.417 | 0.787 | 1.763 |
| 832 | 0.270 | **0.530** | 0.181 | 0.407 | 1.085 | **2.257** | 0.763 | 1.703 |
| 1024 | 0.275 | 0.559 | 0.185 | 0.413 | 1.080 | 2.257 | 0.760 | 1.680 |
| 1280 | 0.260 | 0.554 | 0.182 | 0.405 | **1.075** | 2.417 | 0.775 | 1.700 |
| 1536 | **0.250** | 0.565 | 0.182 | 0.403 | 1.270 | 2.672 | 0.776 | 1.696 |
| 1792 | 0.270 | 0.580 | 0.187 | 0.410 | 1.355 | 2.802 | 0.783 | 1.706 |
| 2048 | - | - | - | - | 1.435 | 2.937 | 0.788 | 1.717 |
| untiled | 0.330 | 0.679 | 0.178 | 0.396 | 1.750 | 3.337 | 0.807 | refused |

### The RTX 5090 (first run; a decode includes the hash; OOM: refused)

| side | 1080 e1 | d1 | e13 | d4 | 4K e1 | d1 | e13 | d4 |
|---|---|---|---|---|---|---|---|---|
| 512 | 0.455 | 0.865 | 0.247 | 0.556 | 1.66 | 3.29 | 0.935 | 2.20 |
| 640 | 0.355 | 0.750 | **0.211** | **0.510** | 1.40 | 3.08 | **0.879** | **2.08** |
| 768 | 0.350 | 0.720 | 0.222 | 0.516 | 1.50 | 3.09 | 0.949 | 2.19 |
| 832 | 0.355 | **0.690** | 0.224 | 0.513 | 1.34 | **2.83** | 0.917 | 2.11 |
| 1024 | 0.335 | 0.730 | 0.225 | 0.519 | 1.35 | 2.91 | 0.897 | 2.09 |
| 1280 | 0.310 | 0.700 | 0.223 | 0.638 | **1.32** | 3.04 | 0.916 | 3.47 (at the cap) |
| 1536 | **0.305** | 0.715 | 0.222 | OOM | 1.48 | 3.28 | 0.924 | OOM |
| 1792 | 0.325 | 0.740 | 0.228 | OOM | 1.63 | 3.39 | OOM | OOM |
| 2048 | - | - | - | - | 1.74 | 3.52 | OOM | OOM |
| untiled | 0.385 | 0.805 | 0.213 | OOM | 2.02 | 4.98 | OOM | OOM |

The 1280-px slice decode ran close to the 26.3 GiB cap (1080p 23.7 GiB peak, 8.3 s a run; 4K 26.1
GiB, 45 s, and one of its runs refused): a step near the cap is slow, most likely from the
allocator's retries (*inferred*).

**The RTX 5090's repeat and the sides between.** The repeat (each step again, hours later) kept
each step within 3% in 54 of 65 comparable steps, the largest moves 4K e1/512 -7.9%, 1080p e1/832
-7.0%, 4K e1/768 -6.0%. The fastest side moved for a frame alone's encode (1080p 1536 to 1280 px,
0.315 s; 4K 1280 to 832 px, 1.300 s) and for the 1080p slice's decode (640 to 768 px, 0.512 s);
the 4K 1280-px slice decode, 45 s the first time, was refused in all three runs of the repeat
(the cap had moved with the free memory, 26.119 against 26.313 GiB). Between the grid's sides: e1
at 1080p 0.305 to 0.345 s from 1152 to 1664 px (1216 px 0.305), at 4K 1.245 to 1.34 s from 1088 to
1408 px (1152 px 1.245, the 4K encode's fastest measured side); d1 at 1080p 0.695 s at 704 and 896
px, and at 4K 2.84 s at 896 px; the 1080p slice at 704 px, e13 0.208 s a frame (2.705 s) and d4
0.493 s a frame (6.415 s), the fastest sides of that grid.

### Plateaus

Sides within 5% of the fastest side measured on that card (design's check; the RTX 5090's with
the sides between, first run and repeat):

| size, pass | 96 GB card: fastest, plateau | RTX 5090: fastest (first run / repeat), plateau with the sides between |
|---|---|---|
| 1080 e1 | 1536 (0.250); 1280, 1536 | 1536 / 1280 (0.305 / 0.315); 1216 to 1536 |
| 1080 d1 | 832 (0.530); 640, 768, 832, 1280 (1024 5.7%, 1536 6.6% out) | 832 / 832 (0.690 / 0.700); 704, 768, 832, 896, 1152, 1280, 1536 (not contiguous: 960, 1024, 1088 are 6 to 10% over) |
| 1080 e13 | 640 (0.174); 640, 768, 832, 1280, 1536 | 640 / 640 (0.211); 640, 704 (0.208) |
| 1080 d4 | 640 (0.395); 640 to 1792 (512 5.4% out) | 640 / 768 (0.510); 640, 704 (0.493), 768, 832 |
| 4K e1 | 1280 (1.075); 832, 1024, 1280 (768 13.5% out) | 1280 / 832 (1.315 / 1.300); 1152 (1.245), 1344, 1408 (1280 is 5.6% over 1152) |
| 4K d1 | 832, 1024 tie (2.257); 640, 832, 1024 | 832 / 832 (2.825 / 2.795); 704, 832, 896, 960, 1024 (1088 +11%, 1280 +8%) |
| 4K e13 | 640 (0.703); 512, 640 only | 640 / 640 (0.879); 576 to 1280, eight sides (704 0.878) |
| 4K d4 | 640 (1.639); 512 to 2048 (all) | 640 / 640 (2.076); 576, 640, 704, 832, 896 (2.057), 960, 1024 |

Against the fastest side, for a frame alone:

| size, pass | 96 GB card: untiled / largest tile | RTX 5090: untiled / largest tile that ran |
|---|---|---|
| 1080 e1 | +32% / 1792 +8% | +26% (repeat +25%) / 1792 +7% |
| 1080 d1 | +28% / 1792 +9% | +17% (+14%) / 1792 +7% |
| 4K e1 | +63% / 2048 +34% | +54% (+55%) / 2048 +32% |
| 4K d1 | +48% / 2048 +30% | +76% (+75%) / 2048 +24% |

For the slices the sides are flat where the cards allow them. Untiled against the fastest tiled
side, 96 GB card: 1080p e13 +2.7% and d4 +0.3%, 4K e13 +14.7% (d4 refused); RTX 5090 1080p e13
+1% (its d4 refused). The largest tile at 1080p, 1792 px: e13 +7.3% (96 GB card), +8% (RTX 5090),
d4 +3.6% (96 GB card). Across the tiled sides of the 96 GB card the spread is 7.5% (1080p e13),
5.6% (1080p d4), 12.1% (4K e13, 2048 px 0.788 against 640 px 0.703; 768 px 11.9%) and 7.6%
(4K d4).

## Steps 2 and 3: the clip by tile pins

Each cell is the pair's job; "upscaled" the job's units in seconds, the passes seconds a frame,
PSNR-Y mean / worst frame in dB against the card's reference, the largest R, G or B code difference
(16-bit codes, so 257 is one 8-bit level). Peaks are in the cards' own files.

### The 96 GB card, deghost (reference 0/0 at 1080p, 0/2048 at 4K)

| pins | enc | dec | upscaled s | vs ref | PSNR-Y mean / worst | max diff |
|---|---|---|---|---|---|---|
| 1080 0/0 ref | 0.358 | 0.731 | 75.5 | | | |
| 1080 0/832 | 0.362 | 0.600 | 69.6 | -7.8% | 50.90 / 41.94 | 11,112 |
| 1080 1536/0 | 0.296 | 0.731 | 72.7 | -3.7% | 45.08 / 40.51 | 39,197 |
| 1080 1536/832 | 0.294 | 0.602 | 66.6 | -11.8% | 44.48 / 38.81 | 38,777 |
| 1080 1088/832 | 0.323 | 0.602 | 67.8 | -10.2% | 40.75 / 33.55 | 59,124 |
| 1080 512/512 | 0.362 | 0.727 | 75.7 | +0.3% | 39.97 / 34.15 | 57,626 |
| 1080 seed 43 | 0.356 | 0.731 | 75.3 | -0.3% | 36.21 / 26.83 | 59,167 |
| 4K 0/2048 ref | 1.769 | 3.054 | 321.4 | | | |
| 4K 0/832 | 1.771 | 2.375 | 289.5 | -9.9% | 53.21 / 44.70 | 22,009 |
| 4K 2048/1792 | 1.469 | 2.917 | 301.3 | -6.3% | 40.40 / 32.03 | 60,916 |
| 4K 1280/832 | 1.113 | 2.375 | 258.5 | -19.6% | 40.22 / 30.31 | 58,154 |
| 4K 1280/2048 | 1.123 | 3.050 | 291.3 | -9.4% | 40.16 / 30.16 | 58,350 |
| 4K 1088/832 | 1.171 | 2.379 | 261.2 | -18.7% | 40.13 / 31.39 | 54,065 |
| 4K 512/512 | 1.240 | 2.596 | 274.6 | -14.6% | 39.54 / 30.59 | 56,341 |
| 4K seed 43 | 1.771 | 3.056 | 322.1 | +0.2% | 38.09 / 28.35 | 64,781 |

The wall times (load and calibration included) fall by 6.9% at 1080p (1536/832) and 15.1% at 4K
(1280/832). The DiT runs 0.500 s a frame at 1080p and 1.900 at 4K in every job (the units' lines,
"sampled alone in").

### The 96 GB card, standard (windows of 13 latents, none swapped; reference 0/0, 0/2048)

| pins | enc | dec | upscaled s | vs ref | PSNR-Y mean / worst | max diff |
|---|---|---|---|---|---|---|
| 1080 0/0 ref | 0.198 | 0.442 | 36.7 | | | |
| 1080 1536/0 | 0.198 | 0.442 | 36.6 | -0.3% | 49.49 / 42.32 | 25,190 |
| 1080 0/640 | 0.198 | 0.444 | 36.7 | 0.0% | 47.00 / 36.64 | 24,482 |
| 1080 0/832 | 0.196 | 0.452 | 37.1 | +1.1% | 46.64 / 35.29 | 25,025 |
| 1080 1088/832 | 0.210 | 0.454 | 37.9 | +3.3% | 45.13 / 34.17 | 27,173 |
| 1080 640/0 | 0.192 | 0.442 | 36.3 | -1.1% | 44.71 / 36.68 | 32,348 |
| 1080 640/640 | 0.192 | 0.444 | 36.5 | -0.5% | 43.98 / 35.31 | 32,252 |
| 1080 512/512 | 0.200 | 0.465 | 37.8 | +3.0% | 42.92 / 34.36 | 40,755 |
| 1080 seed 43 | 0.196 | 0.440 | 36.4 | -0.8% | 41.87 / 32.34 | 49,927 |
| 4K 0/2048 ref | 0.838 | 1.879 | 154.2 | | | |
| 4K 0/832 | 0.842 | 1.863 | 153.5 | -0.5% | 48.86 / 37.64 | 19,692 |
| 4K 0/640 | 0.842 | 1.794 | 150.1 | -2.7% | 48.41 / 37.94 | 24,521 |
| 4K 2048/1792 | 0.808 | 1.856 | 151.6 | -1.7% | 47.65 / 36.46 | 34,511 |
| 4K 1280/2048 | 0.800 | 1.879 | 152.4 | -1.2% | 46.66 / 38.69 | 34,088 |
| 4K 1088/832 | 0.812 | 1.856 | 151.7 | -1.6% | 45.00 / 35.39 | 36,322 |
| 4K 640/2048 | 0.727 | 1.881 | 149.0 | -3.4% | 44.80 / 36.42 | 49,974 |
| 4K 640/640 | 0.727 | 1.792 | 144.6 | -6.2% | 43.91 / 35.13 | 43,398 |
| 4K 512/512 | 0.765 | 1.821 | 147.8 | -4.2% | 43.36 / 34.70 | 41,414 |
| 4K seed 43 | 0.840 | 1.879 | 154.3 | +0.1% | 43.52 / 35.64 | 43,691 |

The DiT runs 0.123 to 0.125 s a frame at 1080p and 0.494 to 0.496 at 4K. At 1080p every job is
within -1.1 to +3.3% of the reference, inside what the repeats do not resolve (1.3%); the 4K
pairs are 0.5 to 6.2% shorter, 6.7% from the fastest job to the slowest.

The units' rates over step 1's at the same side: encodes +0.01 to +0.07 s a frame, decodes +0.05
to +0.17 (the units add reading, correction and writing).

### The RTX 5090, deghost (reference 0/1472 at 1080p, 1472/1280 at 4K)

| pins | enc | dec | upscaled s | vs ref / vs plan's own | PSNR-Y mean / worst | max diff |
|---|---|---|---|---|---|---|
| 1080 0/1472 ref | 0.442 | 0.781 | 94.0 | / -4.5% | | |
| 1080 512/512 | 0.483 | 0.911 | 101.6 | +8.1% / +3.3% | 39.91 / 34.08 | 53,416 |
| 1080 1088/832 | 0.394 | 0.752 | 90.0 | -4.3% / -8.5% | 40.58 / 33.36 | 58,790 |
| 1080 1536/1472 | 0.355 | 0.782 | 89.8 | -4.5% / -8.7% | 45.16 / 40.49 | 48,923 |
| 1080 0/832 | 0.452 | 0.750 | 93.0 | -1.1% / -5.5% | 51.47 / 41.93 | 11,185 |
| 1080 plan's own | 0.457 | 0.888 | 98.4 | +4.7% / | 55.89 / 48.82 | 9,488 |
| 1080 seed 43 | 0.452 | 0.774 | 93.1 | | 36.22 / 26.81 | 59,722 |
| 4K 1472/1280 ref | 1.537 | 3.199 | 356.2 | / -10.8% | | |
| 4K 512/512 | 1.663 | 3.496 | 374.5 | +5.1% / -6.2% | 41.29 / 32.32 | 53,429 |
| 4K 1088/832 | 1.406 | 2.977 | 336.0 | -5.7% / -15.8% | 41.93 / 31.47 | 57,080 |
| 4K 1280/1280 | 1.371 | 3.262 | 347.4 | -2.5% / -13.0% | 43.24 / 33.12 | 51,295 |
| 4K 1472/832 | 1.564 | 3.024 | 345.4 | -3.0% / -13.5% | 54.69 / 46.32 | 12,114 |
| 4K plan's own | 2.079 | 3.697 | 399.2 | +12.1% / | 40.05 / 30.50 | 55,502 |
| 4K seed 43 | 1.515 | 3.167 | 351.4 | | 37.91 / 28.26 | 63,640 |

The DiT runs 0.72 s a frame at 1080p and 2.62 to 2.72 at 4K. The reference's repeat: 93.7 s at
1080p and 352.2 at 4K. At 1080p 1088/832 and 1536/1472 (90.0 and 89.8 s) are a tie inside the
spread of about 1% a run; 1088/832 is the fastest at 4K. The plan's own pair is the slowest at
4K (its encode, whole frames, is 35% over the reference's, its 2048-px decode without the tail
16% over).

### The RTX 5090, standard (1080p: window 13, no blocks swapped; 4K: window 8, 26 swapped)

| 1080p pins | enc | dec | upscaled s | vs ref | PSNR-Y mean / worst | max diff |
|---|---|---|---|---|---|---|
| 0/1472 ref | 0.259 | 0.688 | 53.6 | | | |
| 512/512 | 0.266 | 0.600 | 49.0 | -8.6% | 42.86 / 34.15 | 40,744 |
| 1088/832 | 0.263 | 0.597 | 49.0 | -8.6% | 44.97 / 33.41 | 31,312 |
| 1536/1472 | 0.253 | 0.687 | 53.3 | -0.6% | 49.40 / 42.70 | 22,659 |
| 0/832 | 0.263 | 0.585 | 48.7 | -9.1% | 47.04 / 35.01 | 24,412 |
| 640/1472 | 0.255 | 0.691 | 53.3 | -0.6% | 44.62 / 36.44 | 33,046 |
| 0/640 | 0.265 | 0.563 | 47.4 | -11.6% | 47.47 / 37.12 | 25,785 |
| seed 43 | 0.246 | 0.669 | 52.6 | | 41.82 / 32.21 | 52,714 |

| 4K pins | enc | dec | upscaled s | vs ref | PSNR-Y mean / worst | max diff |
|---|---|---|---|---|---|---|
| 1472/1280 ref | 0.969 | 2.847 | 217.6 | | | |
| 512/512 | 0.975 | 2.364 | 193.8 | -10.9% | 45.82 / 38.59 | 34,236 |
| 1088/832 | 0.960 | 2.274 | 189.1 | -13.1% | 47.58 / 39.09 | 30,766 |
| 1280/1280 | 0.987 | 2.884 | 219.7 | +1.0% | 50.29 / 44.04 | 22,900 |
| 1472/832 | 0.983 | 2.321 | 192.9 | -11.4% | 51.50 / 42.42 | 21,388 |
| 640/1280 | 0.925 | 2.865 | 215.3 | -1.1% | 47.55 / 40.53 | 34,100 |
| 1472/640 | 0.987 | 2.272 | 190.7 | -12.4% | 50.82 / 41.19 | 20,099 |
| seed 43 | 0.947 | 2.760 | 215.8 | | 43.67 / 36.11 | 44,853 |

The windows take 0.175 s a frame at 1080p and 0.79 at 4K in every job. The pair 2048/1792 was
refused by the plan at 4K at both levels (decode 47.5 GiB).

## The decoder's tail in the RTX 5090's references

The tail (the decoder's last blocks taken a frame at a time, `model.tail_frames`) changes the
decode's bits and, per the plan's own line, makes its decode "about 1.1 times as long" (design's
check read the plan lines of every job). On the RTX 5090 it was taken wherever the decode pin
was 1280 or more, and not below:
- **took it** (the plan's "taken because the plain decode does not fit"): deghost 1080p
  0/1472, 1536/1472, the repeat and seed 43; deghost 4K 1472/1280, 1280/1280, repeat and seed 43;
  standard 1080p 0/1472, 1536/1472, 640/1472, repeat, seed 43; standard 4K 1472/1280, 1280/1280,
  640/1280, repeat, seed 43. Every reference took it.
- **did not take it**: deghost 1080p 512/512, 1088/832, 0/832 and the plan's own (decode whole);
  deghost 4K 512/512, 1088/832, 1472/832 and the plan's own (decode 2048 px); standard 1080p
  512/512, 1088/832, 0/832, 0/640; standard 4K 512/512, 1088/832, 1472/832, 1472/640.

What it explains. At `standard` the whole of the RTX 5090's decode speed-up is the tail's absence:
the tail-free jobs' decodes are 12.8 to 18.2% shorter than the reference's at 1080p and 17.0 to
20.2% at 4K, while the jobs with the tail and other encode tiles run at the reference's speed
(within 1.3%); among the tail-free jobs the decode's tile side moves little (4K 512 px 2.364 s a
frame, 640 px 2.272, 832 px 2.274 and 2.321). The jobs' 8.6 to 13.1% gain at standard is therefore
confounded with the tail and no measure of the tile side. At deghost the same: 1080p 0/832 -4.0%,
1088/832 -3.7%, 512/512 +16.6% (decode, against the reference) among jobs without the tail. The
plan's own deghost jobs ran without it and are the slow ones (decode 0.888 and 3.697 s a frame,
against the reference's 0.781 and 3.199): a tail-free decode in whole frames or 2048-px tiles.

The 96 GB card's jobs took the tail in none (no log names it), so its pairs differ in tile sides
alone, and its decode-tile comparisons are the clean ones.

## What follows

**Measured.**
- A frame alone's encode and decode have a plateau of mid sides, each faster than the whole frame
  and than the largest tiles (below). 1280 px (encode) and 832 px (decode) are within 6% of the
  fastest side measured on both cards at 1080p and at 4K. The cells, over the fastest side: 96 GB
  card, 1080p encode 1280 +4.0% (over 1536), 4K encode 1280 the fastest; RTX 5090, 1080p encode 1280
  +1.6% (over 1216 and 1536), 4K encode 1280 +5.6% (over 1152); 832 px is the fastest decode side in
  all four cells (96 GB card 4K: tied with 1024). The one cell outside 5%: the RTX 5090's 4K encode,
  where 1280 px (1.315 s) is 5.6% over 1152 px (1.245 s), a side only the finer grid reached; in the
  repeat the fastest was 832 px at 1.300 s and 1280 px 1.9% over it.
- Untiled and the largest tiles are slower for a frame alone: untiled +14 to +32% at 1080p and
  +48 to +76% at 4K over the fastest side; the largest tile that ran +7 to +9% (1080p, 1792 px)
  and +24 to +34% (4K, 2048 px).
- The slices are flat: 640 px is the fastest or within the plateau of every slice pass on both
  cards; the 1080p slice's untiled passes are within 0.3 to 2.7% of their fastest side on the 96
  GB card, and its tiled sides within 5.6 to 7.5% of one another (4K: 7.6 and 12.1%), so for a
  slice the side costs little.
- Units at `deghost`, against the job's own comparison:
  - 8.5% shorter on the RTX 5090 at 1080p, 1088/832 against the plan's own whole frames (90.0 s
    against 98.4);
  - 15.8% on the RTX 5090 at 4K, 1088/832 against the plan's own whole/2048 (336.0 against 399.2);
  - 11.8% on the 96 GB card at 1080p (1536/832 against untiled, 66.6 s against 75.5), 10.2% for
    1088/832;
  - 19.6% on the 96 GB card at 4K, 1280/832 against a decode pinned to 2048 px (258.5 s against
    321.4), 18.7% for 1088/832.
  Only the 96 GB card ran the cap's own pair, 1280/832, as a job at 4K; the RTX 5090 ran 1088/832
  and 1280/1280 there, and neither card ran 1280/832 at 1080p. At `standard` tiles move the time by
  at most about 6% on the 96 GB card (4K 640/640, 6.2%), 1080p unresolved from the repeats'
  spread; the RTX 5090's larger gains there are the tail's (above).
- Output. Any tiled encode moves a frame alone's output far from an untiled one: on the 96 GB card
  about 40 dB at 4K whatever the side (39.5 to 40.4 dB from 512 to 2048 px at deghost); at 1080p
  the side matters, 1536 px 45.1 dB (1536/0) and 44.5 (1536/832), 1088 px 40.8, 512 px 40.0. At
  `standard` the side matters too (1080p 1536/0 49.5 dB against 640/0 44.7; 4K 2048/1792 47.7
  against 512/512 43.4). The RTX 5090's references are themselves tiled in the encode at 4K, so
  its 4K figures are smaller steps: 1536/1472 at 1080p 45.2 dB and 1280/1280 at 4K 43.2,
  against 512/512 39.9 and 41.3 and 1088/832 40.6 and 41.9. A decode's tiles alone move the
  output less: 50.9 and 53.2 dB on the 96 GB card at deghost (0/832, 1080p and 4K), 51.5 and
  54.7 on the RTX 5090 (0/832 and 1472/832, which also dropped the tail); still 11,112 and 22,009
  codes at the largest, and at 1080p 0/832 11% of the samples more than 257 codes (one 8-bit
  level) off.
- Against `--seed 43`: every pair is closer to its reference than seed 43 on the PSNR-Y mean on
  both cards, but the 96 GB card's 4K standard 512/512 (43.36 against the seed's 43.52). On the
  worst frame it is not so there: at 4K standard seed 43's worst is 35.64 dB while 512/512
  (34.70), 640/640 (35.13) and 1088/832 (35.39) are worse. On the RTX 5090 the encode-tile jobs
  are 3.4 to 8.9 dB closer than a seed at deghost (512/512 +3.7 and +3.4, 1088/832 +4.4 and +4.0,
  the encode-alone changes +8.9 at 1080p and +5.3 at 4K) and 1.0 to 7.6 dB at standard; the plan's
  own at 4K is 2.1 dB closer than a seed, its decode differing from the reference's too.

**Inferred.**
- The DiT redraws a frame alone from its latent, so any change of the encode's bits is carried
  far; that the output moves "nearly as far as another seed" holds for the smallest and the
  1088-px tiles (the RTX 5090's check), less so for the largest.
- The larger tiles' slowness in the VAE, the attention's cost growing faster than the tile's
  area, DESIGN.md's likely cause, is neither confirmed nor contradicted here: the plateau and
  the growth past 1280 (encode) and 1024 (decode) at 4K are what was measured.
- By PSNR-Y alone the fastest sides cost no more than a seed's own change; whether that is no loss
  of quality needs the eyes or full-reference metrics against a ground truth. These jobs measure
  a distance from a reference job, not a quality.
- On the 96 GB card at 1080p the plan's own tiles are the whole frame (from the pinned jobs' plan
  lines; no unpinned plan was run).

## Decision

seedvr2x's decision of 2026-12-04, as this measurement informed it: a frame alone takes tiles of
at most 1280 px to encode and 832 px to decode (DESIGN.md, Each frame on its own).

## Scripts

- [`hold_probe.py`](../scripts/hold_probe.py): step 1 on both cards (`--without dit`; the RTX
  5090 with `--under 0.5`).
- [`frame_tiles_psnr.py`](../scripts/frame_tiles_psnr.py): PSNR-Y, worst frame and code
  differences of steps 2 and 3, both cards' figures (the 96 GB card's file; the RTX 5090's was a
  shorter script of the same reading and formulas).
- [`frame_tiles_hash_pieces.py`](../scripts/frame_tiles_hash_pieces.py): the decodes' hash
  timed alone, the 96 GB card's figures, subtracted from its decodes.
- [`frame_tiles_hash_whole.py`](../scripts/frame_tiles_hash_whole.py): the same hash timed
  another way (whole output, 4K padded to 2,176 rows), the RTX 5090's figures, not subtracted.
- The jobs' units are seedvr2x's own `-v` lines.
