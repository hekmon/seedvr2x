# seedvr2x: context for contributors and coding agents

Read this, then [DESIGN.md](DESIGN.md), before changing any code.

## What this is

seedvr2x is a SeedVR2 video upscaler for long runs, built from what [research/](research/)
measured on numz's CLI. DESIGN.md is its specification: what to build and why, with the
measurement behind each decision. The code follows it. A decision the code shows to be wrong or
missing is settled in DESIGN.md first, not changed in passing.

## Layout

```
AGENTS.md DESIGN.md README.md LICENSE NOTICE
pyproject.toml __init__.py requirements.txt .comfyignore     what ComfyUI's registry and its
                         installers read of the repository, the nodes' entry: its id and version,
                         the root package that puts core/ on sys.path and imports apps/comfyui/,
                         the rows installed into ComfyUI's environment, what the archive leaves out
                         (apps/comfyui/tests/test_registry.py holds them)
core/                    the library: distribution seedvr2x-core, import seedvr2x (uv_build)
  pyproject.toml .python-version LICENSE NOTICE
  seedvr2x/              no src/ folder: the package sits at core/seedvr2x/
    model.py weights.py pull.py blockswap.py int8.py sampling.py tiling.py tilegrid.py
    compiling.py colour.py memory.py detector.py      the bricks: models and their files,
                         placement, the int8 linear, sampling, the VAE passes, colour, the
                         memory model, the shot detector
    gguf_file.py kquant.py      a dynamic GGUF file: its header read without torch, and the
                         K-quants' dequantisation on the card with the linear that uses it;
                         pull.py also holds the smaller files of a DiT file, which a plan names
                         (the facts: each file, its size, what its plan swaps; an app words them)
    shots.py shot_plan.py shot_pass.py     a video's shots: a shot and its DiT windows, the
                         job's plan for its shots (the memory planner, no torch at import), and a
                         shot's pass, encode, windows and decode, on models already loaded
    picture.py png.py webp.py still.py still_plan.py     a still picture: read, written as PNG
                         or lossless WebP, upscaled on models already loaded, its plan for a bound
    yuv.py               a video's frames between their planes and RGB: the pixel formats,
                         matrices and chroma sitings the CLI reads, its guesses for an untagged
                         stream and its refusals (plain Python at import: the CLI's
                         media/conversion.py takes them), a source's planes to RGB in torch as
                         the CLI's zscale converts them, and RGB to the planes of the nodes'
                         master, 16-bit 4:4:4 YCbCr, BT.709, limited range
    clip.py              a clip's frames in memory, a call a shot (its seed by the shot's first
                         frame, the clip's one output array written into), upscaled on models
                         already loaded, at deghost each frame alone as a clip of one frame at
                         the clip's seed, its plan for the clip's shots (shot_plan's, the output
                         and the windows and scratch kept in system memory counted; at deghost a
                         frame's)
    shotruns.py          the runs of a shot (the four levels of `--quality`, standard, enhanced,
                         maximum and deghost, and the nodes' quality, each run's first frame,
                         the run each frame is taken from, the frames kept between runs; the
                         level that takes each frame alone, `EACH_FRAME`, deghost; a frame
                         alone's windows, `frame_layout`; each shot's level by the cut list's
                         marks, `shot_levels`, and the shots a plan is made for at one level or
                         at each shot's, `planned_shots`, with their runs, `planned_runs`),
                         plain Python; the CLI's job.py imports it, clip.py runs a clip by it
    shotcuts.py          the cuts drawn from the shot detector's probabilities (Cut, detections,
                         detected, possible, the default and the possible cuts' thresholds) and a
                         time's form (timecode, the CLI's and the nodes'), plain Python and NumPy;
                         the CLI's cuts.py keeps the times from the frame index, the cut list
                         file and the playlists
    record.py            seedvr2x's record in each output: its fields and the AI mark, a picture's
                         XMP packet, a video's stream tags
    probe.py             the environment probe: the kernels a DiT file needs checked on the device
                         against the CPU, cached on disk by a fingerprint of the environment
    frames.py passes.py peaks.py files.py clock.py errors.py     what the bricks share (errors.py:
                         a refusal's message worded by each app, and the plan's refusals by kind)
    waiting.py           a wait on the GPU, polled and timed: said once past 4 times its unit's
                         estimate, the unit and its estimate named by each app, and an app's
                         check called at each poll, which may end the wait
    vendor/              model layer, vendored from numz (below)
    transnetv2/          the shot detector's model, vendored from TransNetV2 (below)
  tests/                 the library's, with library_fixtures.py, stand_ins.py and conftest.py
  tools/vendor.py        copy, diff and check of the vendored code
  tools/compare.py       two runs' outputs compared bit for bit
  tools/plan_matrix.py   the memory planner's plans over a fixed matrix, two runs' compared
apps/seedvr2x/          the seedvr2x command: distribution seedvr2x (setuptools), flat: its
                         modules at the app's root, no package folder
  main.py                options, logging (the script `seedvr2x = "main:command"`, which owns
                         its process: `main(owns_process=True)`)
  shot run cuts planner job manifest resume units scratch environment calibration timing
  stop disk .py          a job: its shots through the library's pass, unit by unit (shot.py: the
                         input copy a decode is corrected against), stitching, the plan's lines
                         and a resume's checks (planner.py), saving and resume, its environment
                         record
  stills.py              a still picture's run: its options, -o, plan, load, pass, PNG or WebP
  torch_build.py         a card torch's build carries no code for, refused before the model
                         files: torch's build list read by a child of the interpreter and cached
                         by torch's distribution (job.check_cuda_device asks it)
  media/                 I/O layer: ffprobe, ffmpeg pipes (its side channels: channel.py), FFV1
                         and PNG writers
  tests/                 the CLI's, with levels.py and conftest.py
  tools/plan_lines.py    the plan matrix with the CLI's lines, on core's tools/plan_matrix.py
  pyproject.toml uv.lock .python-version LICENSE NOTICE
  README.md MANUAL.md images/
apps/imgserver/          the image server: distribution seedvr2x-imgserver (setuptools), flat
  main.py                options, environment, the server's life (`seedvr2x-imgserver =
                         "main:command"`)
  service.py reservation.py admission.py     the start (files, plan, reservation, warm-up), a
                         picture's run under a lock per model, the queue
  web.py answers.py metrics.py     HTTP (ThreadingHTTPServer), a request's headers and the
                         server's words, /metrics
  tests/                 the server's, with serving.py and conftest.py
  pyproject.toml uv.lock .python-version LICENSE NOTICE README.md
apps/comfyui/            seedvr2x's ComfyUI nodes: not a uv project, they run in ComfyUI's own
                         environment; a package ComfyUI imports from its custom_nodes (relative
                         imports, any folder name)
  __init__.py nodes.py   V3 registration (`comfy_entrypoint`, a ComfyExtension; `io.ComfyNode`,
                         `io.Schema`); the nodes (Models, Cuts, Upscale Image, Upscale Video, and
                         the value nodes Tile, Blocks Swapped and Window Length: Upscale Video
                         takes a VIDEO and gives a VIDEO of its own file (stream.py), and
                         takes the Cuts node's cut list, an optional input of its own type (the
                         first of its optional sockets; unwired, the video is one shot), and
                         a quality widget: the library's four levels, the model's runs over each
                         shot or, at deghost, each frame on its own, a Window Length linked
                         there refused (`words.window_alone`); the settings are the
                         upscale nodes' widgets, the plan's numbers their optional sockets of
                         seedvr2x's own types, no Tuning node; the Cuts node takes the VIDEO and
                         the Models node's output, which also provides the shot detector's file,
                         and has no mode, no folder and no frame rate input, the cut list timed
                         at the VIDEO's own rate; the Models node's model folder an
                         optional STRING input with no widget, `force_input`)
                         and ComfyUI's calls (the bar and the status of two lines it gets from
                         progress.py, Cancel, the plan said in the console, plan only, a
                         refusal's line: `_refusing`); no text outputs (the plan, the cuts'
                         probabilities and the possible cuts are the console's; the cut list's
                         own str() is what Preview as Text shows); the one module that imports
                         `comfy_api` (unstable)
  models.py plans.py     the files, the models kept in pinned memory and the one registration
                         with ComfyUI's model manager, a run's room and placement, keep in RAM
                         auto/on/off against ComfyUI's cap; the inputs' values as pins and
                         the plan in the nodes' words (`LEVELS`, the library's four; at
                         deghost a frame's plan, each frame upscaled on its own said where the
                         windows are); what the machine is (`hardware`, the one seam) and
                         its refusal where the nodes don't run (`refuse_unsupported`), which
                         every node and `CudaMachine` call first
  progress.py            what the nodes show while they run: the upscale's bar as its expected
                         time, the text on the node (TWO lines at most: where the run is and
                         what it does, never trimmed, over the time, at most 40 characters,
                         `LIMIT`; `status`, `times`; at deghost the frame and its count where a
                         run would be, a shot's frames one pass of a frame's units made once a
                         frame, `Pass.alone`, the sums kept as units are made, its first rates a
                         picture's, `ALONE`; one line at the end, for a refusal and the
                         card's states), the previews, the download and the reading of the files
                         on one bar (the Models node's downloads on a bar of their own), their
                         bytes over the time left at their rate, the Cuts
                         node's scan; on the library's callbacks, which only observe; a thread
                         for the text alone (the time each second between events); the units
                         named for the library's waits on the GPU, ComfyUI's Cancel their check
  words.py               the nodes' words for each refusal, with the way out in ComfyUI's terms,
                         and the short line the node shows for it (`Refused.line`); the nodes'
                         exception classes (`Refused`, `plans.BadSetting`) of the module
                         `seedvr2x` (`ERRORS_MODULE`), so that ComfyUI's error report, which
                         names a class by its module, never names the nodes' folder's path;
                         `models.Handle`'s repr says whether a folder was given, never which,
                         the report giving the inputs by str(); the traceback's file paths in
                         the report are ComfyUI's own and stay
  console.py             "[seedvr2x] " before each of seedvr2x's lines in ComfyUI's console,
                         installed by `__init__.py` before anything else is imported; a text
                         of several lines said a line a record (`say`); the library's checks of
                         the model files (`QUIET`: pull, weights) in ComfyUI's verbose mode
                         alone, at DEBUG (`Quiet`)
  master.py              the lossless file Upscale Video writes: FFV1 in Matroska, 16-bit
                         4:4:4 YCbCr tagged BT.709 limited, the library's planes
                         (`yuv.master_planes`), written through PyAV (ComfyUI's, 17.0.0 and
                         later) into one file open for the run, seedvr2x's record its video
                         stream's tags, the source's audio and subtitles copied packet for
                         packet as the frames' times reach them (`Others`; `other_streams`
                         tries each into Matroska first, refusing in the nodes' words)
  video.py stream.py     a VIDEO's frames and Upscale Video's streamed pass: a file read forward
                         through PyAV (`probe`, `Decoded`: the trim window, the rotation and Crop
                         Video's crop as ComfyUI 0.45.3 decodes them, the planes through
                         `yuv.to_rgb`, the rate of a Matroska NTSC reading taken back to N x
                         1000/1001); a shot through the library's bricks in the command line's
                         order (`upscale_shot`), what it keeps in files in a run directory of
                         ComfyUI's temp folder (`Workspace`: the scratch beyond the plan's
                         allowance, the shot's input copy, the windows, the earlier runs'
                         frames), at deghost each frame alone through the three passes, held in
                         memory for its correction and no copy made (`_frames_alone`), each
                         frame's planes to a writer thread (`Writer`, a queue of `QUEUED`), the
                         frames on their way counted for the plan (`held_bytes`, at deghost a
                         frame's)
  workflows/ README.md   the two example workflows (picture.json, clip.json: ComfyUI's UI format,
                         Models wired in), and the nodes' README, for users
  ruff.toml pyrightconfig.json pytest.ini     the checks' settings, the CLI's
  tests/                 the nodes', with standins.py, conftest.py and comfy_stand_in/ (ComfyUI's
                         few modules, comfy, comfy_api.latest and the v0_0_2 the nodes import,
                         folder_paths and server, written for the tests)
research/ models/ upstream/
```

The layers are DESIGN.md's (Architecture), the layout its Repository and apps (step 2): the
library is bricks that import nothing of the CLI, the CLI assembles them
(`core/tests/test_library.py` holds the rule). Two uv projects: `core/` declares the library's
dependencies as ranges; `apps/seedvr2x/` is the command's, with the exact pins, the lock and the
dev tools, and installs `core/` by path, editable. Its environment is the one shipped, and the one
the library is checked and tested in. The build backends differ: `core/` is built by uv_build, a
folder package; the CLI by setuptools, which lists each top-level module (`py-modules`,
`packages`), and `apps/seedvr2x/tests/test_names.py` holds the list to the files and to
`manifest.MODULES`, and each name to its own file in the environment, so that no dependency's
`run` or `media` shadows the CLI's. The scripts in `research/` stay standalone.

- The image server, `apps/imgserver/`, is a third uv project: its lock was started from the
  CLI's and holds the same versions of everything the two share (`apps/imgserver/tests/
  test_lock.py`; a moved one comes back by copying the CLI's lock and `uv lock`), `core/` by
  path, editable, and its own venv, `apps/imgserver/.venv`, where its checks and tests run:
  `uv sync`, then `uv run seedvr2x-imgserver --help`. Its loggers are `imgserver.<module>`.
- The CLI, from `apps/seedvr2x/`: `uv sync`, then `uv run seedvr2x --help`. There is no
  `python -m seedvr2x`: the tests start the venv's `seedvr2x` script.
- The checks and the tests, in the CLI's environment: from `apps/seedvr2x/` as written in
  [Checks](#checks), from `core/` with `uv run --project ../apps/seedvr2x` before each command.
- No environment of `core/`'s own: its pyproject says `managed = false`, so that a plain
  `uv run` there makes no lock or environment from the ranges, which wouldn't be the one shipped.
- Paths below are relative to the package they name: a library module is `seedvr2x/X.py` (in
  `core/`), a CLI module `X.py` or `media/X.py` (in `apps/seedvr2x/`), `tools/` is `core/`'s, and
  `tests/` is the directory of the package the test is for ([Tests](#tests)). README.md and
  MANUAL.md are `apps/seedvr2x/`'s.
- The loggers: the library's are `seedvr2x.<module>`, the CLI's `cli.<module>` (`cli.main`,
  `cli.media.reader`), the nodes' `seedvr2x_comfyui.<module>` (ComfyUI's console shows INFO and
  above, as bare messages). In ComfyUI's process alone, each line of the library's and the nodes'
  loggers begins with `[seedvr2x] ` (`apps/comfyui/console.py`: one handler on `seedvr2x` and on
  `seedvr2x_comfyui` that prefixes the record on its way to the root's handlers, every other
  node's line untouched); the nodes' own messages carry no `seedvr2x: ` of their own. There a
  record is one line (ComfyUI's formatter puts the level before a record's first line alone): a
  text of several lines, the plan, the cuts, a refusal and its way out, is said a line a record
  (`console.say`), and the INFO records of `seedvr2x.pull` and `seedvr2x.weights` (the cache,
  each file's path in it, its pin checks, its header) are dropped unless the root logger's level
  is DEBUG or lower (ComfyUI's verbose mode), whatever its handlers' levels (`console.Quiet`, a
  filter on those two loggers: a root handler of no level had shown them as `[DEBUG]` lines), and
  made DEBUG on their way where they pass, the Models node's line a file saying where each is;
  the CLI's and the server's output keep them.
- The ComfyUI nodes, `apps/comfyui/`, are checked and tested in the CLI's environment, from
  `apps/comfyui/` with `uv run --project ../seedvr2x` before each command ([Checks](#checks)):
  they have no lock of their own. ComfyUI imports the folder as a package, its folder not on
  `sys.path`, so their modules import each other by relative imports, and the tests import the
  package as `comfyui` (pytest.ini puts `apps/` on the path, with `core/tests` for the library's
  helpers and `tests/comfy_stand_in` for the stand-in `comfy` and `server`). Installed from
  ComfyUI's registry, the folder ComfyUI imports is the repository's root, whose `__init__.py` puts
  `core/` first on `sys.path` and imports `apps/comfyui/` (apps/ a namespace package, PEP 420): the
  library ships beside the nodes, never from PyPI, and its version is its code's
  (`seedvr2x.__version__`, `core/tests/test_env_probe.py` holding it to `core/pyproject.toml`'s),
  no distribution of it being installed there. The root's `requirements.txt` holds the library's
  packages ComfyUI's own requirements lack, at the library's ranges, never ComfyUI's own;
  `.comfyignore` anchors each entry at the root (a bare `models/` once left `vendor/models/` out);
  `comfy node validate` (comfy-cli 1.30.0) passes with no warning, and `comfy node pack` makes an
  archive of 135 files, 1.64 MB (2026-12-14). `.github/workflows/comfy-registry.yml` publishes,
  run by hand alone.

## The vendored model layer

`core/seedvr2x/vendor/` holds the model code: ByteDance's SeedVR (`e4de8c2`) as modified by numz
(`4490bd1`), under Apache-2.0. [provenance.md](research/docs/provenance.md) says what each file
is and what numz changed in it.

- **Path for path.** numz's `src/X` is `vendor/X`, and its configs and text embeddings
  (`configs_7b/`, `configs_3b/`, `pos_emb.pt`, `neg_emb.pt`) sit at the root of `vendor/`. numz's
  model code imports its own modules with relative imports only, so the copy imports unchanged,
  and its diff against numz only shows real changes.
- **Never reformatted**, and linted for errors only (see [Checks](#checks)): a reformat would bury
  seedvr2x's changes in the diff.
- **Modified files are marked**, as Apache-2.0 §4(b) requires: one line right under the original
  header, `# Modified for seedvr2x: <summary>.`, and a `# seedvr2x: <why>` comment on each change.
- **The lean DiT attention** (DESIGN.md, Allocator, Small cards): `models/dit_7b/attention.py`,
  `mlp.py`, `mm.py` and `nablocks/mmsr_block.py` are modified so that a window's forward holds
  fewer buffers at once (the norm and RoPE in chunks, the varlen attention writing into one
  output, the MLP's activation in place); the arithmetic is the plain code's. Each carries the
  marker. `core/tests/test_lean_attention.py` holds them bit for bit to the plain code, which it
  reads from the repository's git objects at main's commit before the change (`2ba0857`, through
  `tools/vendor.py`'s `git_show`) and loads beside the vendored modules: not numz's own
  `mmsr_block.py`, which imports the sequence parallelism the vendored layer removed and does not
  run here. The test skips where that commit is not in the repository; the reference stays at
  that commit whatever the vendored files become, and a later change to these files is held to
  it or moves the reference with a measured reason. The sizes are stand-ins chosen so that the
  windows are several and of unequal lengths and the chunks end partial; the pipeline's chunked
  path, the branch without a compute dtype and both under autocast are held, under SDPA on both
  sides, and a mode other than 'sdpa' is refused by the 7B's and the 3B's module.
  `models/video_vae_v3/modules/attn_video_vae.py` is modified the same way for the decoder's
  tail a frame at a time (below).
- **The DiT's waits on the host** (DESIGN.md, Allocator, "Out of the stop's reach"): with the
  forward's cache disabled, as the pipeline runs it, every block made its windows' indices,
  lengths and sizes again, copying them from the device, a wait in C out of a stop's reach: 5,050
  host syncs in a 1080p window of 21 latents (torch's sync debug mode, 2026-11-08).
  `common/cache.py`'s `Cache.held` keeps those small values for the forward whatever `disable`,
  the first making after the thread's `cache.hooks.missed` (model.py's poll);
  `nablocks/mmsr_block.py`, `modulation.py` (the repeat's `output_size` from the host) and `na.py`
  (the coalescing's sizes read once) take them, each change marked; RoPE's frequencies and the
  modulation's repeated embedding, a token's size each, are made in each block as before.
  `model._paced`, around `model.sample`'s forward, polls the card as the forward begins, before
  `vid_out` and once it has ended, and holds the host to `PACED` (2) blocks ahead of the card,
  each wait in `waiting.wait`: 260 syncs left a window, all behind a poll. The same bits
  (milestone 1's regression, hold_probe.py's digests), a window faster by 3 to 4% at 21 latents,
  11% at 5 and 22% at 1, under SDPA and FlashAttention 2 alike (RTX 5090, 2026-11-08), its peak
  6.7 MiB higher at 21 latents and 0.35 MB at 1, the fit's tightest point (0.0012 GiB,
  tests/test_peaks.py). `core/tests/test_dit_waits.py` holds `held` and `_paced` on the CPU with
  stand-in events and waits (the order of the waits, the hooks and `missed` gone after a forward,
  a raise included, nothing paced off the card); test_lean_attention.py the bits. The 3B's blocks
  (`models/dit_3b/`) keep their syncs; the poll at the forward's ends and the pacing apply to
  them. What the pacing can't bound: a block's own launches. On a stall queued at block 10 of a
  shot's first window (`research/scripts/stall_hook.py`, 2026-11-08) the main thread sat in C in a
  kernel's launch in `rotary_embedding_torch`'s `get_axial_freqs`, each block's rotary module
  making its tables that first window, most likely with CUDA's launch queue full behind the
  stalled stream (inferred); the stop then comes from the watcher's thread (`stop.Watch`, below),
  which ended it 1.5 s after a second SIGTERM.
- **The configs' arithmetic, no `eval`**: numz registered Python's `eval` as omegaconf's `eval`
  resolver for the configs' `${eval:...}` expressions, which the registry's validation warns of;
  `common/config.py`'s `load_config` reads them through `seedvr2x.arithmetic`, literal numbers,
  strings, lists and tuples under `+ - * //` and negation alone, anything else refused, registered
  by omegaconf 2.4's `register_resolver` where it has `replace` and by 2.3's
  `register_new_resolver` elsewhere: the 3B's and the 7B's configs the same as through `eval` on
  2.3.1 and 2.4.0 (2026-12-14). `core/tests/test_config_resolver.py` holds the values, the
  refusals and that no resolver named `eval` is registered, nor `eval` or `exec` named in the
  library; the tests that load a module from its text go through
  `library_fixtures.module_from_source`.
- **Nothing in it imports numz's runtime** (`src/optimization`, `src/utils`, the rest of
  `src/core`). DESIGN.md (Vendored model code) lists what goes.
- The StableSR-derived colour code is not vendored: its licence is non-commercial (DESIGN.md,
  Colour correction). `seedvr2x/colour.py` writes its wavelet split from the method, clean room:
  whoever changes it doesn't read StableSR's functions in numz's `src/utils/color_fix.py`, lines
  25-247 at 4490bd1 (`adain_color_fix`, `wavelet_color_fix`, `calc_mean_std`,
  `adaptive_instance_normalization`, `wavelet_blur`, `wavelet_decomposition`,
  `wavelet_reconstruction`), nor ComfyUI's `comfy/ldm/seedvr/color_fix.py`, which holds functions
  of the same names (`wavelet_blur` among them), under GPL-3.0 besides. numz's own `lab` code
  there (lines 249-521, Apache-2.0) may be read; no numz code is left in the correction since
  `split` replaced `lab`.
- `tools/vendor.py diff` compares the copy with numz and with ByteDance, both read from the
  submodules' git objects at the pinned commits, never from their work trees: a moved submodule
  can't shift the reference. `tools/vendor.py check`, also run by the tests, verifies that a file
  carries the marker exactly when it differs from numz, that the original headers are kept, that
  nothing imports numz's runtime, and that seedvr2x's edits add no syntax error or undefined
  name.

## The vendored TransNetV2

`core/seedvr2x/transnetv2/` holds the shot detector's model (DESIGN.md, Shot detection), a
brick of the library:
TransNetV2's official PyTorch code (github.com/soCzech/TransNetV2 at `85cef72`, MIT),
`inference-pytorch/transnetv2_pytorch.py` as `transnetv2_pytorch.py`, with TransNetV2's `LICENSE`
beside it; the `__init__.py` is seedvr2x's.

- **A directory of its own,** not `vendor/`: `vendor/` is numz's tree path for path, which
  `tools/vendor.py` diffs against numz, and TransNetV2 is another upstream under another licence.
  The file's own directory is left out, `inference-pytorch` being no name Python imports.
- **Byte for byte,** never reformatted, excluded from ruff and pyright as `vendor/` is:
  `tests/test_detector.py` holds the file and the licence to their SHA-256 at that commit, those
  `models/transnetv2_weights.py` pins (`SOURCES`), so any change is deliberate. It runs with
  the locked torch unchanged; a change would be marked as `vendor/`'s are, its pin changed with it.
- `seedvr2x/detector.py` builds it, loads seedvr2x's `transnetv2.safetensors` into it (pinned in
  `seedvr2x/pull.py`, made by `models/transnetv2_weights.py`) and runs measurement's windows on
  frames pushed to it; the CLI's `media/scan.py` feeds it the frames and the library's
  `shotcuts.py` draws the cuts from its probabilities. The ComfyUI nodes' frames, already
  decoded, `detector.shrink` takes to its 48x27 in torch (antialiased bicubic, no ffmpeg) and
  `detector.probabilities` runs through a new detector, whole. Its licence is the library's:
  `core/`'s pyproject says "Apache-2.0 AND MIT" and ships `transnetv2/LICENSE`; `core/`'s NOTICE
  and `apps/seedvr2x/`'s README.md credit it.

## Environment

- The CLI's uv project, on Python 3.13: `uv sync` in `apps/seedvr2x/` creates
  `apps/seedvr2x/.venv` with the locked versions, `core/` installed editable, and the dev tools.
  The scripts of `research/` that import seedvr2x run with its `bin/python`.
- Its dependencies are pinned to the versions seedvr2x's own references were made with (milestone
  1's regression, below): torch and torchvision (CUDA 13.0 builds, from PyTorch's index),
  diffusers, rotary-embedding-torch and the rest. A bump can move the output's bits: it remakes
  the references, with the measured reason said in its commit (DESIGN.md). torch alone does: the
  floors' environment failed every pinned case of `test_regression.py` in every frame, and the
  lock with torch alone moved to 2.10.0 failed the sharp case with the same figures (diffusers
  0.39 and the other floors moving nothing), 2.11.0 to 2.13.0 each with bits of its own, 57.9 to
  58.2 dB of PSNR-Y from the references under 2.10.0, 2.12.1 and 2.13.0 (registry-study,
  2026-12-15).
- Two environments. The CLI's, the one shipped, on Python 3.13 with the lock's exact versions:
  every check and every suite runs there. The floors', on Python 3.12 with each of the library's
  ranges at its floor (`core/pyproject.toml`: torch and torchvision at 2.10.0 and 0.25.0, the oldest
  of Comfy Desktop's torches the library runs on, a Comfy Desktop's versions of 2026-11-12 where it
  has the others,
  huggingface_hub at the 0.34.0 its transformers 4.57.3 takes, below 1.0, and
  diffusers at the 0.39.0 that takes it), made apart and never in the repository: the library's
  and the nodes' suites run there, the ranges being what the library promises another program's
  environment, ComfyUI's first (DESIGN.md, Repository and apps). Its making is in
  [Tests](#tests). A floor moves to a version the floors' suites pass with, and the CLI's pins
  and lock stay the shipped ones, its references made with them; a change of the library's
  ranges rewrites the requirements the two locks record of `core/` (`uv lock` in
  `apps/seedvr2x/` and `apps/imgserver/`), every locked version as it was.
- Linux x86_64 first (DESIGN.md: Linux first), and Windows on x86-64 beside it in the CLI's
  lock (its pyproject's `environments`): torch and torchvision from the same index, the CUDA
  packages and Triton Linux's alone as torch's own requirements mark them, every Linux pin the
  same (the lock's Linux resolution diffed, 2026-11-09). The image server's lock is Linux's. On
  Windows the command upscales a picture and a video natively, the run, a resume and the
  finished `.mkv` (impl-win-2 and impl-win-3, 2026-11-09, on the RTX 5090 with a gyan.dev 9.0.1
  build of ffmpeg). What differs there, each the twin of a POSIX part:
  - ffmpeg's side channels (a read's framehash and framemd5, the first pass's detector frames)
    on named pipes of seedvr2x's own (`media/channel.py`: `pipe:N` takes no inherited handle
    there; ffmpeg given `-y`, which takes the pipe for an existing file), Linux's `pass_fds` as
    before;
  - the log of ffmpeg's errors, which a decode's strict read takes while ffmpeg runs, read by
    seedvr2x through an opening of its own (`media/decode.py`, `_logs`), on Linux too: a file
    another process is writing is never read or mapped by a descriptor sharing the position it
    writes at (a log read once its writer has exited, as the other logs are, is seedvr2x's
    alone). Python's mmap on Windows moves the position of the descriptor it maps to 0
    (CPython's `new_mmap_object`, 3.8 to 3.14); the decoder mapped the log by the descriptor
    ffmpeg's handle was inherited from, and a stand-in's second piece was written at 0, not 13,
    the line's start lost (impl-fix-3, 2026-11-16). The log is opened twice: on POSIX its name
    is removed before ffmpeg starts; on Windows both openings delete it on close
    (`O_TEMPORARY`, the second because the first's delete access refuses an opening without
    it), as `tempfile.TemporaryFile` does there, the file gone 0.1 to 1.7 ms after the decode's
    end (`tests/test_decode.py`'s `on_windows` twin beside its Linux half);
  - every child in a Job Object that kills them when seedvr2x ends (`media/ffmpeg.py`,
    `_in_a_job`, PDEATHSIG's twin: `ends_with_us` returns None there, no preexec_fn); a
    `--segment-cmd` run by cmd.exe (COMSPEC, `/d /v:off /s /c`: no AutoRun, no delayed
    expansion), started suspended in a job of its own (`ffmpeg.contained`), `{out}` in double
    quotes and an output under a name holding `%` refused at the job's start, a shell that can't be
    put in its job killed and reaped (`tests/test_segment_cmd_windows.py`);
  - the stop as on Linux (`stop.py`, `tests/test_groups.py`, `tests/test_closing.py`): every child
    started in a group of its own on Linux (`process_group=0`) started with
    CREATE_NEW_PROCESS_GROUP there too (`media/ffmpeg.NEW_GROUP`), so that a console's Ctrl-C
    reaches seedvr2x alone and the first finishes the unit; Ctrl-Break (SIGBREAK) SIGTERM's twin
    (`stop.AT_ONCE`, `Terminated.how` naming it, 143), and so is the console's close (the logoff's
    and shutdown's events, handled alike, reach no process that has loaded user32, as torch's
    does) (`stop.Closing`, a console handler that raises SIGBREAK for the
    main thread, gives it `CLOSE_WAIT` (2 s) to unwind, then the ending's own line and cleanup
    `CLOSE_FINISH` (1.5 s), before ending the process itself, within the 5 s Windows leaves a
    closed console's process, measured; the handler stays registered once
    a close is handled, its removal waiting for it); the process ended at once by
    TerminateProcess on itself (`stop.end_process`, `os._exit`'s twin: ExitProcess runs every
    library's detach, and after a close with torch loaded it ended the process with 0), a closed
    run's normal end too (`stop.closed`, `main.main`); the watcher on a socket pair
    (`stop.WATCHED` true there, `Watch.put`); a segment command sent Ctrl-Break
    (`ffmpeg.break_group`), seedvr2x's own ffmpeg ended right after it there
    (`CommandWriter._stop`), then its job ended after `STOP_GRACE`, the line in Windows' words: a
    command blocked reading its pipe, which Ctrl-Break doesn't interrupt, took the 5 s, and with
    its input at its end ends by itself, 0.01 s later natively (impl-win-5, 2026-11-10), Linux's
    order unchanged;
  - a video's directory lock a named mutex of the directory's volume and file id
    (`files.lock_directory`: no file added, the kernel's however the process ends), refused in
    flock's words; a file Windows won't replace or remove (WinError 32, a sharing violation: another
    program has it open; 5, access denied: that, or read-only, or a protected folder, each said)
    refused naming it and Windows' reason (`files.HeldFile`, a MediaError and a PermissionError
    both, `files.held`, main's net, where a refused opening is said as one: `files.refused`), never
    retried; a directory where a file goes (a replace onto it or its removal, WinError 5; its
    opening, errno 13 alone) said as one (`files.in_the_way`), a directory seedvr2x means to remove
    (rmdir, rmtree) not; a scratch file still mapped as its store ends, which Windows won't delete,
    removed at the next store, at the segment's end, as main returns, or at the next start as a
    leftover (`scratch._PENDING`, `scratch.remove_pending`, `tests/test_scratch.py`);
  - the GPU's memory charged to the process's commit, as its own memory is (its private bytes
    grew with the pool's reserved bytes, 8.86 GiB for 8.84, and with torch's own allocator's;
    a job's commit 31.2 GiB at its peak, 1080p on the RTX 5090): an allocation the driver
    refuses under torch's limit, which cudaMallocAsync words as torch's limit ("would exceed
    allowed memory"; an unset limit is said as UINT64_MAX's figure, and judged no limit), is
    said as the driver's, with the system's commit (`main._refused`,
    `blockswap.commit`; met under impl-win-4's RAM guard, a job memory limit of 24.9 GiB, in the
    calibration's encode, and found so by impl-win-5, 2026-11-10); the grid join's advised
    commands said there to be a POSIX shell's (`rate.WINDOWS_SHELL`: Git for Windows' bash ran
    them as given);
  - the RAM line from the working set (`run._working_set`), the free space by
    `shutil.disk_usage` and a scratch file's room reserved and its end set without a byte written
    (`files.free_space`, `files.allocate`: the C runtime's `_chsize_s` wrote the zeros, 34 s for
    32 GiB on an NVMe drive, the reservation 0.03 s, NTFS writing the zeros as the pass reaches
    them, 6.3 s there; Linux's twin the library's `files.reserve`, below); POSIX's own modules,
    `fcntl` and `resource`, imported where Linux takes them (`tests/test_cli.py`: the help
    without either);
  - torch loaded before `memory.startup` (TorchCodec, for a 16-bit PNG) keeps the allocator it
    loaded with: torch refuses another backend at its CUDA's first use (an internal assert,
    `cudaMallocAsync != native`, met natively on 2026-11-09), so where `cudaMallocAsync` would
    be chosen (Windows itself, since 2026-11-12), torch's own allocator is said and taken instead
    (`memory._torch_loaded`, which `library_fixtures.no_driver_asked` answers no to;
    `tests/test_memory.py`); the regression's plan comparison takes the platform's allocator
    (`readings`);
  - a file written whole synced through a descriptor open for writing, a directory left to the
    filesystem (`tests/test_files.py`); the driver's version from `nvml.dll`
    (`model.nvidia_driver`, the probe's reading); a model file the system can't follow (a WSL
    link) refused as `ModelUnreadable`; the commands a refusal advises quoted for cmd
    (`errors.shell_word`).
  Not built there: SIGUSR1's stacks (Windows has no such signal). `--compile` is refused there,
  PyTorch's Windows build having no Triton (`tests/test_compile_cli.py`).
- Every file is checked out with the repository's bytes on every platform (`.gitattributes`:
  `* text=auto eol=lf`, binary types by name, the vendored trees `-text`). Git for Windows'
  default (`core.autocrlf=true`) turned 525 of the 533 files into CRLF, and `tools/vendor.py
  check` (92 problems) and TransNetV2's pin refused that checkout; with the attributes every file
  was the repository's byte for byte there and both passed (2026-11-09).
- `gguf` (llama.cpp's own gguf-py, 0.19.0) is a dev dependency of `apps/seedvr2x` alone, pinned
  there: the tests' reference for the GGUF reader and the dequantisation, never the library's or
  the shipped environment's; the tests that use it skip without it.
- `av` (PyAV, 19.0.2, the version of the ComfyUI instance made for seedvr2x's tests) is a
  dev dependency of `apps/seedvr2x` alone, pinned there, as `gguf` is: ComfyUI ships it, and the
  nodes' video path takes it (DESIGN.md, Repository and apps, the nodes); never the library's,
  which imports it nowhere, nor the shipped environment's. The tests that use it skip without it,
  saying so: the nodes' runs of Upscale Video skip where the run reaches its file, which master.py
  writes through PyAV, and where it is read back (`standins.upscale_video`, `planes_of`:
  `standins.NO_AV`), a refusal before the file and a plan only running (72 of the nodes' tests had
  failed without it, 2026-12-24; 72 skipped and 588 passed since). The floors' environment has it at
  the floor ComfyUI 0.45.3's requirements.txt sets,
  17.0.0.
- huggingface_hub is declared, at the version the lock held already through diffusers: it pulls
  seedvr2x's own model files from its repo at the pinned revision, into Hugging Face's cache
  (`seedvr2x/pull.py`). seedvr2x imports it to look in the cache on every run without
  `--model-dir`, which reads the files from a directory instead; diffusers, which the vendored
  model imports, brings it into every run anyway. Its telemetry is off: `main.main` sets
  `HF_HUB_DISABLE_TELEMETRY` before either import, unless the user has. hf_xet, its Xet
  downloader, seedvr2x never imports: its import writes a log file under `HF_HOME`.
- TorchCodec is the library's extra `files` (`core/pyproject.toml`), which the CLI and the image
  server take and pin (PyPI's wheel), for one use: the decode of a 16-bit colour PNG, which
  Pillow cuts to 8 bits and whose torchvision decoder is deprecated since 0.29
  (`seedvr2x/picture.py`). It is imported there alone, inside the function, never at import:
  its import loads the system's FFmpeg shared libraries where there are any, which no other
  picture and no video run should do; its image decoders bundle libpng and need no FFmpeg. It
  is never in a job's environment record (a video run never imports it), and it turns a picture
  by its eXIf chunk with no switch to leave it, so the chunk is taken out of the bytes it decodes.
  The nodes' install leaves it out (`apps/comfyui/README.md`, Install): the nodes read no file,
  and each TorchCodec wheel is built for one release of torch, which that install can't choose
  for every ComfyUI. Its floor, 0.16.0, is the first release with the image decoder the library
  imports (`torchcodec.decoders.decode_image`: 0.12.0, made for torch 2.12, to 0.15.0 have none),
  its CPU build decoding under torch 2.12.1+cpu, as under 2.13.0+cpu (`tests/test_picture.py`
  whole there, 2026-11-13), and not loading under the library's torch floor, 2.10.0+cpu
  ("undefined symbol: torch_from_blob", 2026-12-14): hence an extra, not a range of the base, and
  the floors' environment without it. Where it is not installed, a test that reaches a 16-bit
  PNG's decode skips, saying so (`library_fixtures.sixteen_bits_need_torchcodec`, `TORCHCODEC`);
  PyPI's 0.16.0 is CUDA's build, which asks for `libc10_cuda.so`. Where TorchCodec is missing or
  doesn't load, a 16-bit PNG is refused as the environment's, `errors.ExtraMissing` (kind
  "extra-missing", the extra and the import's error its facts), never called damaged, an 8-bit
  one read as before, and the image server answers it 500 and logs it (`tests/test_picture.py`,
  `tests/test_errors.py`, `apps/imgserver/tests/test_web.py`, the import stood in for).
- ffmpeg and ffprobe on PATH, 7.1 or later (for setparams' chroma_location), with zscale
  (libzimg), idet and ffv1: seedvr2x checks the build at startup and refuses to run without
  them, or without any other filter, encoder, decoder or muxer it uses (`media/ffmpeg.py`;
  DESIGN.md, Input). The CLI's suite passes under the 9.0.2 release and under ffmpeg's master of
  2026-12-23 (N-130592), every Matroska file seedvr2x's ffmpeg writes given
  `-timestamp_scale 1000000` where the build's muxer lists it (`ffmpeg.matroska_clock`): master
  picks 10 µs for a file with audio (9ced9e34), and the finished file then failed its own check,
  frame 0 at 2300 ms for the grid's 23, in 50 of the suite's 102 failures there (2026-12-24).
- Attention is PyTorch's SDPA, the one kernel, nothing to build: at SeedVR2's window lengths it is
  4 to 9% of the DiT's time, and SDPA, FlashAttention 2 and SageAttention 2 and 3 ran the DiT
  within 1.5% of one another (research/docs/attention.md); FlashAttention 2, the last one kept,
  went on 2026-11-08, peaking at SDPA's memory to the MiB on the lean attention
  (research/docs/small-cards.md). The vendored attention refuses any other mode.

## Checks

From `core/`, in the CLI's environment:

```
uv run --project ../apps/seedvr2x ruff format --check
uv run --project ../apps/seedvr2x ruff check
uv run --project ../apps/seedvr2x pyright
uv run --project ../apps/seedvr2x pyright --pythonplatform Windows
uv run --project ../apps/seedvr2x tools/vendor.py check
CUDA_VISIBLE_DEVICES= uv run --project ../apps/seedvr2x pytest
```

From `apps/seedvr2x/`:

```
uv run ruff format --check
uv run ruff check
uv run pyright
uv run pyright --pythonplatform Windows
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 uv run pytest -n 8
```

From `apps/imgserver/`, in its own environment, the same four as the CLI's, its pytest without
`-n` (as the library's and the nodes'). From
`apps/comfyui/`, in the CLI's environment, the same four with `uv run --project ../seedvr2x`
before each (ruff.toml and pyrightconfig.json there are the CLI's settings).

Every default suite, the four projects' and the floors', runs with the card hidden,
`CUDA_VISIBLE_DEVICES=` (empty) before its pytest, `-1` natively on Windows, where an empty value
shows the card as an unset one does (impl-nat-1225, 2026-12-25; `-1` hides it under Linux's driver
too, which the tests' own processes on a hidden card take): its references are computed on the CPU,
and a pass given a visible card computes on it, one 16-bit code or one float32 ulp from them (13 of
the nodes' tests, 2026-11-15, which also hold torch to no CUDA device, `standins.on_the_cpu`).

The library, the CLI and the nodes are also checked by pyright for the Windows platform
(`--pythonplatform Windows`, a second command line, run from WSL or Linux): a POSIX-only name used
where it can't run is narrowed by a `sys.platform` test, and the tests of POSIX-only behaviour
reach it through an `Any`-typed alias (`posix_os`, `posix_signal`), since pyright reads no skip
marker. The image server, Linux's alone by its lock, has no such line.

- ruff: line length 100, rules E, F, W, I, B, UP and RUF, set in each pyproject. The vendored
  code, `seedvr2x/vendor/` and `seedvr2x/transnetv2/`, is excluded from formatting and from that
  lint (`core/`'s pyproject). `tools/vendor.py check`
  lints `vendor/` for errors only (syntax errors, undefined names), and reports those that numz's
  own files don't have: numz has some already, false positives and a bug in a class nothing
  builds. `transnetv2/` is held to its pinned bytes (`core/tests/test_detector.py`). The CLI's ruff
  counts `seedvr2x` as first-party, so that its imports sort with its own modules.
- pyright: strict on `seedvr2x` in `core/` and on the CLI's modules (`*.py`, `media/`) in
  `apps/seedvr2x/`, standard on the tests and tools. The vendored code is excluded: the tests show
  that it imports and runs. The CLI's pyright reads the library as source and the library's test
  helpers (`extraPaths`).
- A change that may move a plan (`seedvr2x/shot_plan.py` or any module it imports, `peaks.py`,
  `memory.py`, `passes.py`, `weights.py` and the vendored window code among them, or the CLI's
  `planner.py`): the plan matrix for the four DiT formats on the tree before it and on the tree
  after it, then `diff`, which lists the cases it moves: none where none was meant, and the list
  shown where some were. Core's `tools/plan_matrix.py run`, from `core/`, gives the library's
  plans; the CLI's `tools/plan_lines.py run`, from `apps/seedvr2x/`, the same with the CLI's lines
  (the tools' docstrings).

## Tests

- `pytest` (as in [Checks](#checks)) runs on the CPU and needs no model. The four projects run at
  once, each in its own process, basetemp and log, started with SIGINT at its default (a shell's
  background job has it ignored, which `tests/test_stop.py`'s `test_terminable` reads), their
  threads (`OMP_NUM_THREADS`) the machine's count between them: on a desktop of 32, the library 8,
  the CLI 2 in each of its 8 workers (pytest-xdist, `-n 8`), the image server 4, the nodes 4. 7.4
  minutes on 2026-11-09, nothing else running, the library's the wall: the library 7.4, the CLI 5.8,
  the image server 2.5, the nodes 1.4, at 12.1 GiB of system memory used at the most (25.5 minutes
  the day before, the CLI's the wall, its tests in one process: 6.1, 25.5, 2.5, 1.0). The CLI's
  alone, nothing else running, on 2026-11-08: `-n 8` 4.8 minutes at 2 threads a worker, as at 1;
  `-n 4` 8.6 at 4; `-n 12` and `-n 16` 4.9 to 5.0 (xdist's `--dist worksteal` 5.1 at 8 and 4.1 at
  16), the wall being `tests/test_planner.py`'s longest-window test (2.7 minutes) and when it
  starts, the CPU some 30% busy on average; at 1 thread a worker, the shipped widths' clip case took
  77 s, 26 at 4. `-n 8` at 2 threads is the fewest workers that give the default distribution's
  shortest wall, and leaves the other three projects their threads; 16 workers at 2 would take the
  machine's 32 alone. While building, run only the test files of the code just written, with ruff
  and pyright of the project touched, without `-n`; the whole suite once at the end. A failure there
  is fixed in its patch and only its files run again, never a second suite; a patch re-cut on a
  moved main runs the files its conflicts touched. Tests that need ffmpeg skip without a build
  seedvr2x accepts (see [Environment](#environment)), told by what the build lists, never by its
  version string, which a build of ffmpeg's master gives as `N-<commits>-g<hash>`: the library's
  by `library_fixtures.ffmpeg_reason`, the tests' copy of what `media/ffmpeg.py`'s check asks,
  which the CLI's `tests/test_ffmpeg_check.py` holds to the check's own (42 of the library's tests
  skipped under master while they asked for a release 7.1 or later, 2026-12-24).
- **The floors' environment** ([Environment](#environment)): Python 3.12 and each of the
  library's ranges at its floor, made from `core/pyproject.toml` itself by uv's lowest resolution
  of its direct requirements, in one resolution with the CPU builds of torch and torchvision from
  PyTorch's index pinned at their floors (the lowest resolution alone takes PyPI's builds of the
  same versions, CUDA's; and a torch installed first brings the latest numpy and Pillow, which uv
  then keeps), without the extra `files` (TorchCodec 0.16.0 doesn't load under torch 2.10.0: the
  16-bit PNG's tests skip there), in a directory of its own, `$FLOORS`, never in the repository
  (about 2 GB; uv's cache, `UV_CACHE_DIR`, on a disk with room), from the repository's root:

  ```
  uv python install 3.12
  uv venv --seed --python 3.12 "$FLOORS"
  uv pip install --python "$FLOORS" --resolution lowest-direct \
      --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match -r core/pyproject.toml \
      torch==2.10.0+cpu torchvision==0.25.0+cpu \
      pytest==9.1.1 gguf==0.19.0 ruff==0.16.10 av==17.0.0
  uv pip install --python "$FLOORS" --no-deps -e core
  ```

  (the two pins move with their floors; the tools' pins are the CLI's lock's, ruff for
  `tests/test_vendor.py`, whose `tools/vendor.py check` runs it by the interpreter, and av at
  ComfyUI's floor), then the library's suite from `core/` and the nodes' from `apps/comfyui/`, each
  `CUDA_VISIBLE_DEVICES= "$FLOORS"/bin/python -m pytest -p no:cacheprovider --basetemp=<a
  directory on Linux's disk>` with `OMP_NUM_THREADS` as in the CLI's environment. A baton that
  moves a range, or the library's or the nodes' code a range covers, runs them once at its end,
  beside the one full suite. Its torch
  being a CPU build where every other environment's is CUDA's, two of the library's tests met names
  a CPU build lacks: `tests/test_memory.py`'s reading of torch's own allocator variables skips there
  (no CUDA allocator to ask), and `tests/test_detector_close.py` sets its stand-in for cuBLAS's
  workspace clearing whether the build has it or not. On 2026-11-13 (impl-nodes-8, Python 3.12.11,
  the environment on D:'s drvfs): the nodes' 453 passed in 2.9 minutes, the library's 2,307 passed
  and 65 skipped in 19.5 minutes, those two files' 7 cases then fixed and run again there (6 passed,
  1 skipped); no failure came of Python 3.12 or of a floor. Again with torch 2.12.1+cpu and
  torchvision 0.27.1+cpu (impl-video-1, the same day): the library's 2,438 passed and 66 skipped
  (`tests/test_memory.py`'s reading of the allocator among them) in 22.6 minutes, the nodes' 467
  passed and one failed in 2.4, a test of their words lacking the library's new refusal class
  (`tests/test_words.py`), fixed and its file run again there (52 passed); no failure came of a
  floor. At torch 2.10.0+cpu and torchvision 0.25.0+cpu, Python 3.12.16, without TorchCodec (the
  registry build, 2026-12-14): the library's 2,611 passed and 129 skipped in 5.4 minutes, 62
  more skipped than in the CLI's environment, the 16-bit PNG's tests without TorchCodec; the
  nodes' 695 passed in 3.1; no failure came of a floor.
- The CLI's tests under pytest-xdist (a dev dependency of `apps/seedvr2x` alone, pinned; the image
  server's lock doesn't list it): each worker is a process of its own with its own basetemp
  (`popen-gwN`), the tests run on its main thread, and the workers share the controller's process
  group. The collected ids are the same with `-n` and without, and every assertion is kept. What
  shared the machine badly, made safe: `tests/test_segment_cmd.py`'s Ctrl-C test times the kill
  from the signal sent, not from its timer's start (2.62 s from the timer's start, over its 2.5,
  at 1 thread a worker); `tests/test_cli_run.py`'s job run again in a fresh process hides
  torchcodec from `sys.modules` while its in-process job runs, the environment's record being the
  modules the process imported (`environment.imported`), those of the tests a worker ran before
  it too (the tests of a 16-bit colour PNG import torchcodec; with torchcodec imported first in
  every worker, its two cases were the suite's only ones to fail); `tests/conftest.py`'s line of
  the ffmpeg memo's savings sums the workers' counts (`pytest_testnodedown`). Read and found
  safe: every signal a test sends goes to its own process or to a group it started
  (`start_new_session`), never to 0 or to pytest's group; the `/proc` scans select by the test's
  own pids, their children and groups, or by its own tmp_path; no test reads a fixed path, the
  home directory, a port, the load or the CPU count; the timing bounds the other tests take
  (`ENDS_WITHIN` and the rest) held in ten runs of the CLI's suite at 4 to 16 workers.
- The stand-in VAE of the CPU tests, `cpu_models` (`core/tests/stand_ins.py`), is the shipped one
  narrowed to 32, 32, 64 and 64 channels a block (`NARROW`: two widths, so that its resnets'
  shortcuts are built, the decoder's tail's among them; the library reads no channel count of the
  VAE), about nine times faster a pass; `shipped_cpu_models`, at the shipped widths, runs one case
  of `tests/test_clip_cli.py` and one of `tests/test_still_cli.py`, and `tests/test_tiling.py`'s
  `real` its own. In the CLI's tests, ffmpeg's listings (`media/ffmpeg.py`'s check) and the
  conversions' fingerprint are asked once per build in each process, each xdist worker its own
  (`tests/conftest.py`: the program PATH finds, by its path, inode, size, times and, under a
  mebibyte, its bytes, its loader's environment, the options or the conversions): a fake build is
  asked again only when its own bytes change, not files it prints from. They are asked every time in
  `tests/test_ffmpeg_check.py`, `test_fingerprint.py` and `test_ends_with_us.py` (`MEMO_OFF`), whose
  subject they are, and in any process of its own.
- A source a test makes is the same every time: a lavfi source that draws at random is seeded
  (`gradients` picks its line's points at random without `seed`), and an x264 or x265 source whose
  test needs a keyframe or a frame type at a frame has it from its options (keyint and min-keyint
  equal, `scenecut=0`), never from x264's reading of the content (`tests/test_deband.py`'s seek
  test, whose keyframes moved with its unseeded gradients, 2026-11-15), and an ICC profile is
  made once and kept, LittleCMS stamping its creation time into it to the second
  (`tests/test_still_cli.py`'s `srgb_profile`: two made a second apart failed a comparison,
  2026-11-17). The exception is
  `tests/test_index.py`'s `ENCODES`, which keep the encoders' own choices on `testsrc2`, a content
  the same every time (their open GOPs, and the frames its damage tests overwrite at packets 100
  and 101); x264 itself isn't always the same (of 80 encodes, 16 at a time, 2 decoded to other
  frames), so each of those files is made once in its test.
- `pytest -m gpu` runs the tests that need CUDA, never selected by default; run it in each
  directory, without `-n`: the tests share the one card.
- **Windows' cases.** The tests of Windows' twins are named `on_windows` and skip elsewhere, each
  beside a Linux half that holds its words with Windows faked (kernel32 and the platform):
  `tests/test_channel.py`, `tests/test_decode.py`, `tests/test_files.py`,
  `tests/test_ends_with_us.py`, `tests/test_segment_cmd_windows.py`, `tests/test_groups.py`,
  `tests/test_closing.py`, `tests/test_writer.py` (a name with a root or a drive and not
  absolute made absolute for ffmpeg, `ffmpeg.argument`, the name's flavour and
  `os.path.abspath` faked) and
  `tests/test_stop.py`'s (the console's Ctrl-C, Ctrl-Break and close sent to a hidden console of
  the test's own). Each project's suite runs natively too, on the CPU, each test running or
  skipping by its reason (impl-win-4, 2026-11-10, the CLI's and the library's again by impl-win-5
  that day): the CLI's 2,199 passed and 323 skipped (21 reasons) in 8.1 minutes at `-n 4`, 14 GiB
  of memory at the most, the library's 2,291 passed and 30 skipped in 6.4, 9 GiB, the nodes' 442
  passed in 1.2, 2.4 GiB. The CLI's POSIX parts skip there by the
  markers of `tests/posix_only.py` (POSIX programs and `#!/bin/sh` fakes, signals and process
  groups, `/proc`, `time.tzset`, POSIX calls, a name Windows refuses, `fcntl`, permissions); the
  library's by inline reasons (`/proc`, SIGUSR2, `os.mkfifo`), a file's mappings read there by
  VirtualQuery and GetMappedFileNameW (`test_blockswap.mappings`); its synthetic model files are
  sparse on NTFS (`library_fixtures.sparse`, `grow`: a truncate there writes the zeros). Natively
  met and kept in mind: ffmpeg's lines carry its contexts' addresses without `0x`; a file's times
  are kept to 100 ns, so a test that touches a file moves its time by a millisecond or more; a
  write into a pipe whose reader has gone fails with EINVAL (`writer.pipe_gone`); `os.kill` on a
  process is TerminateProcess, so a test signals itself with `signal.raise_signal`; a scratch file
  is removed only once unmapped (`tests/test_scratch.py`'s `gone`); the venv's `python.exe` is a
  launcher whose child is the interpreter. Run natively with `-n 4` for the CLI, its basetemp on a
  local disk. A card another program uses is asked under Linux's driver alone (`memory.startup`),
  so its cases read Linux's platform natively on Windows, as `tests/test_memory.py`'s do (its
  `_Platform` in memory's `sys`, never the process's; its GPU tests, which read the card through
  the real libraries, keep the process's own: with Linux's, `test_the_card_s_free_memory_is_read`
  asked natively for Linux's NVML and read None, impl-wsl2-4, 2026-11-17): `tests/test_share.py`
  by its autouse
  `linux_unless_faked`, taken from it by name, and the CLI's shared and unshared runs of
  `tests/test_cli_run.py` by `shared_card` (impl-batch-1's review, 2026-11-13: both failed natively
  before, read and not yet run there).
- **Where a test file sits.** `tests/test_x.py` is in the directory of the package it tests:
  `core/tests/` for the library's, `apps/seedvr2x/tests/` for the CLI's. File names are unique
  across the two, a helper being imported by name. A file that held both halves is two: the
  library's, and its `_cli` half beside the command (`test_pull_cli.py`, `test_weights_cli.py`,
  `test_compile_cli.py`, `test_detector_cli.py`, `test_padding_cli.py`, `test_int8_cli.py`,
  `test_gguf_cli.py`, `test_shot_cli.py`), which use the library's half's helpers and say so in
  their docstring. The shot's pass and its plan moved to the library on 2026-11-04 (DESIGN.md,
  Repository and apps, "The shot's pass moves to the library"), their tests with them:
  `core/tests/test_shot_plan.py` holds the plan (`seedvr2x/shot_plan.py`, importing no torch) and
  `core/tests/test_shot_pass.py` the pass on the CPU; the CLI's `tests/test_planner.py` what the
  command line does with a plan (its lines, the smaller DiT files, a resume's record checked or
  planned again) and `tests/test_shot_cli.py` the pass with the units' files, the scratch and the
  input copy, and the GPU test of a shot's windows through the real DiT. The helpers both
  directories use are `core/tests/`'s (`library_fixtures.py`, `stand_ins.py`, the fixtures
  `conftest.py` imports from the first); the CLI's pytest puts `../../core/tests` on its
  `pythonpath`.
- The rule between them: `core/tests/test_library.py` holds that no library file imports the
  CLI (a scan and a fresh process); `apps/seedvr2x/tests/test_names.py` holds the CLI's top-level
  names to its files, the standard library's and what else the environment provides (see
  [Layout](#layout)).
- Edit nothing under `core/seedvr2x/` or `apps/seedvr2x/` while a test run is going: a job's
  settings record a hash of both packages' files (`manifest.code_sha256`, the library's
  `seedvr2x/<path>` and the CLI's `cli/<path>`), so a file changed between a test's first run and
  its resume makes the resume another job, and the failure looks like a bug in resume.
- Tests that need the model weights read their directory from `SEEDVR2X_MODEL_DIR`, and skip without
  it. It holds numz's files and seedvr2x's own side by side (links will do): the GPU tests run
  numz's 7B fp16 and VAE, the weights their references were made with, and the regression seedvr2x's
  own as well, and the shot detector's, `transnetv2.safetensors`. With it, the CPU suite also checks
  every known model file there by its header (`tests/test_weights.py`; `test_weights_cli.py` has the
  command line refuse a model, saying what the file is), and runs the shot detector on TransNetV2's
  weights (`tests/test_detector.py`: the windows, and measurement's own run reproduced bit for bit;
  `tests/test_detector_images.py`: the same detector on frames held in memory, `shrink` and
  `probabilities` on a clip equal bit for bit to the frames pushed to a `Detector`;
  `test_detector_cli.py`: the cuts of a synthetic clip; `tests/test_detection.py`: the first pass
  recording the module's probabilities bit for bit); without, the detector's windows run on the
  untrained model's weights, written by the test.
- `tests/test_int8.py` holds seedvr2x's int8 linear (`seedvr2x/int8.py`, W8A8 with
  comfy-kitchen's rotation) on the CPU to a reference written there apart: the rotation in
  float64, the quantization in NumPy with bfloat16's roundings by their bits, the integer
  product in int64, the rescaling in float64; codes, scales and the product equal, the output
  within bfloat16's rounding, the rows taken at a time changing no bit, its module under
  autocast, the 7B's 288 block matrices swapped on the meta device, and its buffers measured by
  torch's memory profiler within `peaks.W8A8_SMALL` of the memory model's count. The CPU path is
  the tests' alone: the pipeline runs int8 on CUDA. `pytest -m gpu`, skipped without CUDA: the
  path on CUDA against the CPU's for the 7B's four shapes, 1 to 4,101 rows (cuBLASLt's int32
  product exact, the codes 99.999% equal at least, the outputs the CPU's but where codes or
  scales differ, a call's memory within its output and `peaks.INT8_BUFFERS`); opt-in, the same
  activations through comfy-kitchen 0.2.37's CUDA `int8_linear`, skipped unless it is installed
  (`uv pip install --no-deps comfy-kitchen==0.2.37`; never a dependency); and
  `tests/test_blockswap.py`'s gate on a real int8 file in `SEEDVR2X_MODEL_DIR`, its blocks
  swapped giving the bits of the DiT loaded whole, skipped without one. `tests/test_weights.py`
  holds the int8 files' headers and markers; `test_int8_cli.py` the command line over a
  synthetic int8 file: its check, the plan by int8's figures and its line, the job's record, a
  resume judged early by int8's figures.
- An int8 DiT where the environment forces torch's TF32 in cuBLAS (`weights.tf32_forced`,
  `check_tf32`; DESIGN.md, Weights, TF32): `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`, read without torch as
  torch reads it once, as its context is made (`c10::utils::check_env`: "1" alone true, no space
  stripped, no case folded), refuses an int8 DiT as `errors.Tf32Forced` (kind "tf32", its `variable`
  and `value` the facts) before the first pass and any model, `--plan` too, fp16 and GGUF untouched:
  `tests/test_weights.py` the 14 values, the facts, the plain and the command line's words, the
  twins (`weights.INT8_TWINS`); the CLI's `test_int8_cli.py` (run and `--plan`, 11 values, nothing
  made) and `test_still_cli.py` (a picture, run and `--plan`, the card never asked); the server's
  `test_service.py` (int8, fp16 and GGUF by 7 values, before the card is read); the nodes'
  `test_plan_only.py` (run and plan only) and `test_words.py` (the variable unset where ComfyUI
  starts, or the fp16 twin).
- An int8 DiT where the process turned TF32 on itself (`weights.tf32_set`, `check_tf32_set`):
  torch's three readings (`weights.TF32_SETTINGS`: the legacy flag, the matrix products' precision,
  the per-backend precision, which gives the generic one where its own is unset; the legacy two
  raise RuntimeError once the newer API set a precision), taken as each app loads an int8 DiT, torch
  imported: the CLI's `main._load` (a video's run and its `--plan`'s calibration, a picture's run; a
  picture's `--plan` loads nothing), the server's `Service.load`, the nodes at every run beside the
  variable's check, kept models and plan only too; `Tf32Forced`'s facts then `setting` and `value`,
  `variable` empty. seedvr2x sets nothing of torch's. `library_fixtures.TF32_WAYS` turns it on each
  way (and a mix of the two APIs), `tf32_turned_on` puts every reading back as found, the legacy
  precision first (the newer API alone leaves it at "high"): `tests/test_weights.py` the readings,
  the refusal, fp16 and GGUF untouched, and a process started with the variable read the same; the
  CLI's, the server's and the nodes' tests above each way, no reading moved by the run. The readings
  on torch 2.12.1 and 2.14.1, the same (2026-11-15); 2.13 not run.
- `tests/test_gguf_file.py` holds `seedvr2x/gguf_file.py`, the GGUF header read without torch or
  the tensors' data, to files written there by hand with struct from the format's specification
  (every size and type, every refusal, every prefix cut short) and to `gguf.GGUFReader` on the
  same files; where `SEEDVR2X_MODEL_DIR` has seedvr2x's two dynamic files, to their real headers.
  `tests/test_kquant.py` holds `seedvr2x/kquant.py` on the CPU: each type's dequantisation (Q3_K,
  Q4_K, Q5_K) equal in float32, bit for bit, to the `gguf` package's, on synthetic blocks of every
  type (random bytes, the fp16 scales of several magnitudes, every 6-bit scale value in every
  position) and, with the files, on real matrices; the dtype rounding per chunk equal to the
  float32 matrix rounded whole, the blocks taken at a time changing no bit, the module under
  autocast, the 7B's 288 block matrices swapped on the meta device. `pytest -m gpu`: the
  dequantisation on CUDA against the CPU's, bit for bit, and a linear's memory printed for the
  planner. `tests/test_weights.py` holds the dynamic files' pins, headers (the types per matrix
  by the test's own reading), recognition by content and every refusal (other types, other
  tensors, versions, a file cut short), the header read without torch; `tests/test_blockswap.py`
  the blocks of unequal sizes swapped as any others, the file read into its parts and hashed once
  (the one read, below), a file cut short refused in safetensors' words, and, `-m gpu`, a real
  GGUF file's blocks swapped giving the bits of the DiT loaded whole, and `HostCopy`'s two
  platforms by their calls with the platform faked (Windows: the anonymous `mmap.mmap(-1,
  length)` with no POSIX flag; Linux: `MAP_PRIVATE | MAP_ANONYMOUS` and `MADV_DONTFORK`), and
  `available()`'s two the same way (Windows: `ullAvailPhys` of a fake kernel32's
  GlobalMemoryStatusEx, `dwLength` set to the structure's 64 bytes, /proc never read, a failed
  call or a kernel32 that can't be loaded None with its reason at debug; Linux: /proc as before,
  kernel32 never called);
  `tests/test_peaks.py` and
  `tests/test_still_plan.py` the GGUF DiT's figures by its own blocks (`peaks.leaving_blocks`)
  and the smaller files' line in a picture's plan; `tests/test_pull.py` the pins and
  `pull.smaller_files` (the facts: files, sizes, `pull.Swaps`); `tests/test_planner.py` and
  `test_gguf_cli.py` (the CLI's) the plan by
  the GGUF's figures and its line, the job's record, a resume judged early, the smaller files
  named in a refusal for memory (with `--model-dir` said once) and in the plan where they swap
  fewer blocks or run a longer window, and the file never
  changed by itself, for a video and for a picture; their sentences are the CLI's
  (`planner.smaller_way`, `planner.smaller_line`, held by `tests/test_planner.py`); the image
  server's `tests/test_reservation.py` and `test_service.py` the same way out in a refused
  start, in the server's own words ("a smaller DiT file that plans this bound";
  `reservation.smaller_way`), a start that then takes the file, and the start's line of the
  smaller files (`reservation.smaller_line`, "smaller DiT files plan this bound better", blocks
  alone) at INFO after its blocks-swapped line, and none where the plan swaps none or runs the
  dynamic GGUF already.
- A refusal's message worded by each app (`seedvr2x/errors.py`): a library refusal names the way
  out as a `Setting` (`SETTINGS`: the library's name for the window, the swapped blocks, the
  tiles, the resolution, the DiT file and compiling), never as an option; `str()` of it is the
  library's own words (`plain`, no `--`), `Refusal.words(say)` the message worded by an app's
  `say`, the CLI's `planner.option` (`--` and the name with hyphens, then the value), which
  `planner.worded` applies to any error before it reaches the user. The plan's refusals are
  `PlanRefused` and its kinds, each carrying its facts apart (`PinRefused`, `MemoryShort`,
  `HostShort`, `InputTooLarge`, `CompileRefused`; `shot_plan.PlanError` and
  `still_plan.PlanRefusal` are the base's names). `core/tests/test_errors.py` holds the
  mechanism, `test_shot_plan.py` and `test_still_plan.py` each kind raised by its sites with its
  facts and its plain words naming no option; a library test that holds a refusal's text with
  its options renders it with `library_fixtures.cli_words`, the CLI's own with `planner.worded`.
  Library logs of a refusal (the plan with the usual reserve refused, said at debug) are in the
  plain words.
- The model files', the picture's and the host's refusals are of a kind too (`seedvr2x/errors.py`):
  `ModelError` and its kinds (`ModelMissing`, `ModelUnknown`, `ModelDamaged`, `ModelChanged`,
  `ModelNotPinned`, `ModelUnreachable`, `ModelNoRoom`, `ModelUnreadable`, `ModelsRefused` for
  several at once), carrying the role, the file's name (not its path, which stays in the
  message), the pinned and the found figure, the settings named as the way out (`vae_model`,
  `model_dir`, `cuts` among `SETTINGS`) and the command that fetches the file again (`hf download`
  and Hugging Face's variables stay text, as the library's tools); `HostMemoryError` (need and
  available, in bytes), `PictureRefused` (kind, reason and way as `picture.KINDS` has them, with
  the pixels and frames counted) and `TargetTooSmall` (`frames.check_target`: the resolution
  asked, the frames' size, the least the padding takes). `weights.ModelError` and
  `blockswap.HostMemoryError` stay importable. `pull.advice` gives a message of `Say` for each
  role, `Hashes.vouch`'s and `expect`'s refusals are functions returning a `ModelError`, and the
  server words its start's refusals with `reservation.worded`, the CLI every error with
  `planner.worded`. `core/tests/test_errors.py` holds the kinds and their plain words (no `--`
  but in a path or the advised command); `test_weights.py`, `test_pull.py`, `test_blockswap.py`
  and `test_picture.py` each kind raised by its sites, their texts with options rendered by
  `cli_words`.
- Models kept in their pinned copies and placed per run (`passes.HELD`, `Models.place` and
  `Models.release` in `seedvr2x/model.py`; DESIGN.md, Repository and apps, the nodes):
  `tests/test_held.py` on `test_blockswap.py`'s toys and simulated streams, loaded as
  `load_models` loads them for `HELD`: models placed for each of five plans, in turn forwards and
  backwards, with a release between or place alone, giving through `Models.enter` the bits of
  models loaded directly for that plan and the bytes the placement keeps; nothing read again
  (reads counted) and the pinned copies the same memory; the VAE staying in the DiT's phase where
  the plan says so, and a job's models keeping the VAE away as before; release leaving nothing on
  the device, idempotent, refusing an `enter` before the next `place`, safe after a forward that
  raised and after a release that failed half-way; a `place` that can't be made changing
  nothing; the VAE's causal memory and the vendored RoPE's `lru_cache` dropped by release and by
  `model.forget`, for any `Models` (a dropped job's models leave no RoPE module alive), and
  the same tables cleared at each shot's start (below); only
  `HELD` itself, never a plan equal to it, making models kept; the
  modules' buffers and the text embeddings copied to the CPU by release and back by place, equal
  to the bit, with a stand-in card and a walk of the models (`strays`) finding no tensor left on
  a device or in a cache. The
  loader with `HELD` on the real weights is `core/tests/test_held_gpu.py` (`-m gpu`, in a
  process of its own, `SEEDVR2X_MODEL_DIR` with the sharp 7B fp16 and the VAE): the models
  loaded for `HELD` and placed for the whole card and for 24 blocks swapped with the VAE
  away, in turn, a 256-px picture's `still.upscale` equal bit for bit to models loaded for
  each plan, each release leaving no tensor of the models (`strays`) and the memory
  allocated back to its figure before the load; the default suite runs its picture's pass on the
  CPU with the stand-ins (`compared` and `picture` on test_still.py's models, and `PLANS`' whole
  card no `HELD`), not its loop: the load for `HELD`, the places and releases, `strays`, the
  memory given back, `drop` and the direct loads run on the card alone. Passed on the RTX 5090,
  natively and under WSL2 (impl-wsl2-17), and on the 96 GB card (impl-box-21), 2026-12-10. The
  planners' `held`
  (`shot_plan.plan`, `still_plan.plan`): `tests/test_shot_plan.py` and `tests/test_still_plan.py`
  hold the plan the card alone gives where the host is short, no pinned copy counted, a job the
  host refused planned, `held=False` changing no plan (the plan matrix's 5,120 cases too), and
  `_vae_kept` and `_dit_kept` returning nothing for weights held.
- The vendored RoPE's tables where the DiT's work on a shot starts and where it ends (the
  class's `lru_cache`; the rotary modules' own buffers, `cached_freqs` and `dummy`, are the rotary
  buffers, which release moves to the host) (`model.forget_rope_tables`; DESIGN.md, Allocator,
  "The vendored RoPE's tables"):
  `NaRotaryEmbedding3d.get_axial_freqs` (rope.py:44) memoises the tables of each window shape for
  the class, so a long run of many shot lengths grew them without end, and they stayed into the
  VAE's phases (a 16 GB card's clip decode 1.1 MiB over its prediction, 2026-11-06).
  `shot_pass.sample_windows` clears them before a shot's first window and again in a `finally`
  once its generator is exhausted, closed or left by a raise (`clip.py` closes it, `run.py` drops
  it, the calibration's is dropped after its one window), and `still.sampled` before its window
  and after it, a raise included; `still.upscale` and `clip.upscale` go through those. No VAE
  pass holds a table, so no VAE peak counts one (`peaks.DIT_BUFFERS`, the census's rest).
  `core/tests/test_rope_tables.py` runs the real rotary module, asked for each window's tables
  by a stand-in DiT, through those entries: a long run of many shot lengths holding at most one
  shot's tables while its windows run and none after, the same run growing past one without the
  clearing (the test proving the clearing is what holds it), a picture run step by step holding
  one table while it samples and none after, the tables gone however a shot's windows end
  (exhausted, closed early, dropped, a window raising; a picture's window raising), every entry
  clearing once before a shot's first window and once after its last, and no output bit moved by
  it; its autouse fixture empties the class's cache before and after each test, so that no test
  sees another's tables. `test_held.py` has one line of isolation for the same reason.
- A clip of frames in memory (`seedvr2x/clip.py`; DESIGN.md, Repository and apps, the nodes), on
  the CPU: `core/tests/test_clip.py` holds it on `cpu_models`' VAE in bfloat16 and `test_still.py`'s
  stand-in DiT: the output's shape and dtype and the input left as it was, the clip's seeds (a
  shot at frame 0, and a shot of a longer clip seeded by its first frame, `start`, as the command
  line seeds it, written into a slice of the clip's one output array, `output`), the phases
  entered in order and nothing loaded, 1, 2 and 3 windows, the steps told in order with their
  counts, a step raising an `Exception` or a `BaseException` at each stage leaving no decode
  open, none of the decode's slices alive (the traceback's frames cleared; `Watched`) and nothing
  for `test_held.strays` to find, the refusals (not `(T, H, W, 3)` float32, no frame, `NonFinite`
  from an encode, a window or a decode, a window's naming the shot by its frames), the correction
  against the clip's own frames, the scratch in `tiling.InMemory` and no file. The plan
  (`clip.plan`, `shot_plan.plan`'s `in_memory`; the clip's shots planned as the planner takes them,
  the output of all of them taken off the host): the output array taken off the host and a host
  short of it refused saying so, a tiled pass's allowance the whole scratch, the windows counted
  all together at the DiT's last window and the latent beside the merge (`host_moments`'
  `in_memory`), and `in_memory=False`
  changing no plan (the plan matrix's cases too). `apps/seedvr2x/tests/test_clip_cli.py` holds
  `clip.upscale` bit for bit to the shot's pass as the command line runs it (`encode_shot`,
  `sample_windows`, `merge_windows`, `decode_shot` with `shot.py`'s `Correction` reading the same
  frames), in 1 to 3 windows, each tiled pass alone and both, corrected and not, and under
  `-m gpu` on CUDA with the sharp 7B in two windows. The runs of a shot (`seedvr2x/shotruns.py`;
  `quality` of `clip.upscale`, the nodes' `quality`): `core/tests/test_shotruns.py` holds the levels
  (standard 1 run, enhanced 2 from frames 0 and 2, maximum 4 from 0 to 3, deghost 1, each frame
  alone, its source read as it is), the run each frame is
  taken from against the closed forms written out apart, a short shot having fewer runs, the
  frames kept between runs and their bytes, and the module importing no torch (the rule held to
  measurement's composer stays the CLI's `tests/test_runs.py`, through `job`'s re-exports, which
  `test_clip_cli.py` holds to be the library's own objects); `test_clip.py` a level's output
  equal to the standard clips of the runs' frames composed by `run_of`, in 1 to 3 windows,
  corrected and not, a clip too short for a run's first frame having no such run, the steps told
  run by run ("run" first, with several runs only: standard's are as before), the output allocated
  once and given back when given, the seed shared by the runs and the correction reading the
  same frames from each run's first, a Cancel between runs leaving nothing alive, an unknown level
  refused; `test_clip_cli.py` each level bit for bit to the shot's pass run run by run as
  `run.py` does (`runs_pipeline`: the shot from the run's first frame, `Correction`'s `first`,
  the shot's seed), 1 to 3 windows, tiled and not, corrected and not, and under `-m gpu` the
  sharp 7B at standard and at maximum, each case after a pass of the library's own at its level:
  under the test's cap a cuDNN workspace refused runs other kernels for the process's life (on the
  RTX 5090, natively and under WSL2, the first pass's untiled encode met 20 refusals and its bits
  differed from the later passes', which agreed among themselves; uncapped, every pass agreed:
  impl-wsl2-4, 2026-11-17), so both sides compared come after it, and an allocation refused while
  they run fails the test as a refusal, not as other bits. The plan counts every run's windows
  (`shot_plan.plan`'s `runs`, each shot's count in the shots' order, one a shot by default: the
  plan of before to the byte), a later run, laid out under the plan's cap as a whole shot, able to
  run longer windows than its shot (39 latents under a cap of 20 run [15, 14, 14], 38 run [20,
  20]), so that the plan depends on the level where it does (design, 2026-12-24); its callers give
  the runs (`main._planned_for` and a resume's `planner.plan_again` and early check, `clip.plan`,
  the nodes' `_stream_plan`), never as shots (`planned_shots`: a run of one frame would be read as
  a frame alone's shot). A new plan refused so says whether the same job with one run a shot
  fits (`PlanRefused.one_run`, a fact), and each app's way out names the level first: the CLI's
  `--quality standard` or the cut list's marks of the shots at a level of several runs, or both
  (`main._level_first`, on a held run after what would have to be freed or what the run is
  short of, `HELD_PART`), the nodes' quality standard (`words._plan`); what holds the most in
  system memory may be a later run, named "a run of 38 latents of a shot of 39 latents"
  (`shot_plan.held_said`) in the plan's line and the host's refusal. `core/tests/
  test_shot_plan.py` holds a pinned window longer than the shots' windows (1080p, 150 frames,
  `--window 20`, 9.19 GiB: its later runs 2.37 GiB over the budget before, by the planner's
  figures) and a 4K shot of 18 frames unpinned refused at 9.83 GiB, `one_run` and the run named,
  a sweep of every run's windows within the budget by `_dit_need`, and one run a shot the plan
  of before; `test_clip.py` `clip.plan` at maximum, the CLI's `tests/test_planner.py` a resume's
  recorded shape judged with the runs and planned again, the level's way out first in each case,
  a held run's too, the system memory line naming a run, `tests/test_levels_cli.py`
  a shot marked maximum whose later runs lengthen the plan's longest window, the level's way out
  in a run's error, a resume's early check and its plan made again counting every run's windows,
  the nodes' `tests/test_plans.py` a pinned Window Length at maximum and quality standard named
  first; the plan matrix, one run a shot, unmoved. Each frame alone, `--quality deghost`
  (DESIGN.md, Each frame on its own: one run a shot, each frame through the pass as a shot of
  one frame, at the shot's seed; named `animation` until 2026-11-19, an option named by its goal,
  not its technique): `test_shotruns.py` holds its flag (`each_frame`, no level debanding),
  `frame_layout` and `planned_shots`; `test_clip.py` its output equal bit for bit to clips of
  each frame alone at the clip's seed, 1, 2 and 5 frames, tiled and not, corrected and not, each
  frame's encode and noise
  seeded by the clip's seed and its draw a latent's, the steps and phases frame by frame ("frame"
  first), a Cancel between frames leaving nothing alive, a NaN naming its frame, and the plan a
  frame's (`planned_shots`), the whole output taken off the host, the other levels' plans as
  before; `test_clip_cli.py` the clip at deghost bit for bit to the shot's pass over each frame
  alone (`frames_alone`), and its GPU case at deghost too, after a pass of the library's own at
  the level, passed on the 96 GB card under Linux's driver and on the RTX 5090 natively and under
  WSL2 (2026-11-18).
- A job at `--quality deghost` (`run.py`'s `_sample_frames` and `_decode_frames`): one run a
  shot; its encode one unit of the shot's frames, each frame's latent in a file of its own
  (`units.frame_latent`, `latent_NNNNNN.pt`), recorded once all are; a unit a frame for the DiT
  (`units.window_file`, `window_NNNN.pt`, the frame's latent given up once its window is kept);
  the segment's decode a frame at a time, one reader of the shot's input copy feeding the
  corrections in turn (`run.Following`, the calibration's frames alone's too). A frame-alone
  run's record lists no windows
  (`manifest.recorded_layout` reads one latent a window from its `latents`); a resume's unit
  files are `window_\d{4,}` and `latent_\d{6,}` (`resume.UNIT_FILE`). The plan is a frame's
  (`shotruns.planned_shots`), its frames' tiles by one frame's figures (below, a shot of one
  frame's VAE plan), and `--window` is refused at the start, nothing made.
  Its source is read as it is, `--deband` a switch at every level (2026-11-19).
  `tests/test_deghost_cli.py` holds a job at deghost, split and none, equal frame for frame
  (masters and `--dump-frames`) to 25 jobs of one frame each on the banded source as it is
  (`test_deband_cli.py`'s), and with `--deband` (split) to such jobs on the source ffmpeg
  debanded, seeded by their shot's first frame, the encodes reading the same frames; the units in
  order, the record (no deband key), the plan's lines (no deband line); `--window` refused for a
  run and for `--plan`, nothing made; a stop inside a shot's frames and its resume, the files kept
  named and the masters the uninterrupted job's; every level's time in its `--plan`; the unit
  files past 9,999 windows; the help.
- A level per shot, marked in the cut list (DESIGN.md, A level per shot, marked in the cut list,
  decided on 2026-11-24): `job.read_cuts` gives the cuts and the marks, a level's name after a cut's
  frame number (the four `QUALITY` spells), a line `0 LEVEL` the first shot's, the numbers and times
  after the number ignored (`_NUMBER`, `_TIME`), any other word, a second level on a line and the
  first shot marked twice refused naming the line, a frame cut twice refused naming both lines
  (`check_order` refusing cuts out of order), `0` alone refused by `check_order` with how to mark
  the first shot, both where the list is read (`main._listed`), before the model files and the first
  pass, `check_cuts` asking it again beside the source's end; the file read as UTF-8 on every
  platform, a byte order mark at its start taken
  (Windows' locale codec read it as part of the first number), one that isn't UTF-8 refused naming
  its line, `--plan FILE` writing UTF-8 with no mark. The marks are `args.marks` (set where the list
  is read, `main._listed`), the settings' `cut_levels` (`manifest.MARKS`, `[frame, level]` pairs,
  written only where the list marks a shot, among `resume.CUT_SETTINGS`), each shot's level
  `shotruns.shot_levels` of them and `--quality` (`main._levels`, `Manifest.levels`): its runs
  (`Manifest.runs_of`), its frames alone (`Manifest.alone(run)`, a run's), its windows and units
  (`timing.units_of`'s `levels`, a segment's decode each run's at its shot's), its kept frames and
  scratch in the disk's check (`main._room_on_disk`, whose way out names what the user changes: the
  mark of the shot that keeps the most where the list marks it, else `--quality`, each level offered
  counted per shot at the level each would then take); the plan made for `planned_shots` of the
  shots' levels (the packed shots, and a frame's shot where any takes each frame alone), the
  calibration's frames alone where any shot takes them and its `frame_plan` where every shot does,
  `--window` refused where no shot has windows (`main._window_refused`, before the first pass). The
  record: `record.cuts_sha256(cuts, marks)` (`{cut} {level}`, the first shot's `0 {level}` first; a
  list with no mark keeps its hash) and `Video.marked`, the field `marked_levels`
  (`maximum:1,deghost:3`, in `QUALITY`'s order, only where the list marks a shot). `--plan FILE`
  writes a list given back with its marks (`cuts.cut_list`'s `marks`), its header saying how to mark
  a shot. The plan's quality line names each level with its count of shots (`planner._marked_said`,
  `--quality`'s named as the unmarked shots' where any is, a mark equal to `--quality` being a mark:
  `main._unmarked`), its windows line the shots with windows and the deghost ones after it, its
  shots line, where every shot is at deghost, saying whether by `--quality` or by the marks;
  `--plan`'s time at each `--quality` adds this job's as marked, a level that packs the shots
  counting them by the plan's window cap where `--window` pinned it or where it split a packed
  shot it was planned for, each shot in one window elsewhere (`main._level_units`: a cap of the
  short packed shots, 2 latents, laid out no shot at deghost and `--plan` failed, the review of
  2026-12-24; under a pin the pin lays out every shot, as a job at that level runs it); a job at
  one level counted as before. `core/tests/ test_shotruns.py`
  holds `shot_levels`, `planned_shots` and `planned_runs` at mixed levels and one level for every
  shot as before; `test_record.py` the hash and the field; the CLI's `tests/test_job.py` the reading
  and each refusal (the encodings and a frame cut twice too), `tests/test_cli_run.py` a cut at 0
  and cuts out of order refused with nothing asked of the pull and no first pass, a run and a
  `--plan`, `tests/test_timing.py` the units at
  mixed levels, and `tests/test_levels_cli.py` a job with marks on a source of 37 frames, each
  shot's masters and `--dump-frames` equal frame for frame to the same shot in a job at its level
  alone (the window and tiles pinned in both, a reference job at deghost unwindowed), at `maximum`
  with a shot marked `deghost`, at `deghost` with the first and the last shot marked `maximum`, at
  `standard` with shots marked `enhanced` and `maximum`, each first segment holding shots of two
  levels, the last shot's runs merged from two windows each at `--window 5`, the marked shots
  differing from the job at `--quality` alone (on the stand-in, a shot of up to 4 frames is the same
  at `maximum` and `deghost`); the settings, the record and the plan's lines, where every shot is
  marked too; a list with no mark giving the settings of before key for key and its hash; `--plan
  FILE`'s list read back with its marks and planned again from it, and its time at each level
  said where the packed shots are one window each; each level's units by the cap where it split a
  packed shot, in one window each where it didn't, and a job at one level's as before; `--window`
  with marks, and
  refused where every shot is at deghost, nothing made; a stop inside a marked shot and its resume,
  and one inside a segment of two levels, at a deghost shot's third frame's window after the packed
  shot's runs (`Steps`' `NAME#N`, a name's Nth call), the resume making nothing again; a mark
  changed before any unit (planned again, no first pass) and after one (another job, its line naming
  `settings.cut_levels`); the disk's check at a mark's level and its way out, the shot that keeps
  the most marked and unmarked; the calibration's switches. The plan matrix holds no mark: its text
  unmoved.
- A unit's VRAM peak (`run._phase_entered`): torch's peak counter is reset once the unit's phase
  is entered (`Models.enter`, which sends what leaves before what comes), `run._started` the
  unit's time alone, so that each unit's line is its own: reset before the change, the VAE units
  right after a DiT phase at deghost logged the DiT's resident weights, 6,116,776,960 bytes
  (5.70 GiB), the encode planned at 5.02 GiB and the decode at 4.73, at 8 GB, 1080p (impl-box-14,
  impl-wsl2-11, 2026-11-25). `tests/test_unit_peaks.py` holds every unit's peak, at standard,
  deghost and maximum, to its own phase's resident bytes on a fake card, the DiT's over the VAE's
  and under them (blocks swapped), so that both directions of a change are held (on the code
  before, the units after a change of phase read the phase before's); `tests/test_shot_cli.py`'s
  `on_the_device` reads the card around `_phase_entered`. The research scripts that read a unit's
  peak: `research/scripts/decode_peaks.py` reads its `before` after `run._phase_entered`'s reset,
  its marks reset with `run._started`; `compile_run.py` its `allocated_before` there, on the unit
  begun last; `vae_room.py` hooks `run._started` alone, its records counted from the phase
  entered since the change and from before it until then.
- The time of a job at deghost (DESIGN.md, Each frame on its own, "The plan's time is off at this
  level": priced at a window's frames' rate, the plan said 10 h 8 min for an episode that took
  15 h 26 min on the 96 GB card, 25 h for one that took 21.8 h on the RTX 5090): a frame alone's
  units are parts of kinds of their own (`timing.ALONE`: `encode-alone`, `window-alone`,
  `decode-alone`, each unit still of its pass's phase, `timing.OF`), which the run's frames alone
  correct (`run._sample_frames`, `_decode_frames`), and the calibration times them where asked
  (`calibrate`'s `alone`, given by a job at deghost and by every `--plan` that says each level's
  time; `main._calibrated`): after its other steps, a frame alone through each pass unmeasured,
  then `calibration.ALONE_FRAMES` (3: by `--plan` against the frames run, the level's time 6%
  short on the 96 GB card and within 2% on the RTX 5090, 2026-11-22) frames each encoded alone
  into one input copy after a window of one latent, each sampled in a window of one latent less
  its draw, each decoded through one reader of the copy; an encode of
  frames alone a constant (the run's change of phase, its copy's start) and a rate a frame, a
  frame's window a rate by the token, a decode of frames alone a constant (its reader's start)
  and a rate a frame; no change of phase of theirs counted among the terms. `tests/test_timing.py`
  holds the units' kinds, a frame alone's frames unpadded, the calibration's steps and models on
  `Steady`, the other kinds' and terms' models the same with it and without (no other level's
  estimate moved), the level's estimate by those models, and the frames alone's parts correcting
  their own models; `tests/test_cli_run.py`'s stand-in calibration has every kind. Where the
  job's own plan is a frame's (`calibrate`'s `frame_plan`, the job's level, given by
  `main._calibrated` as `each_frame(args.quality)`, not `alone`, which every `--plan` sets), the
  passes over 5 and 13 frames that time the other levels keep their scratch in system memory,
  their allowance at least 13 padded frames' (`peaks.scratch`: 0.15 GiB at 1080p, 0.61 at 4K),
  the encode's second length within it (`fits`), as a packed level's plan keeps a short shot's:
  with the frame's allowance their tiled decodes kept their scratch in files beside the job, on
  a Windows drive under WSL2 1.608 s a frame against 0.599, and `standard`'s time came out 77%
  long (DESIGN.md, Each frame on its own, "The other levels' times in its plan", RTX 5090,
  2026-11-22); the frames alone keep the plan's allowance, which counts a frame's scratch where
  their tiles tile a pass and the plan's own passes don't (`shot_plan._kept`, the allowance made
  again once they are chosen, bounded as before, a clip's scratch in system memory whole counted
  in the host; design, 2026-12-24: on the 96 GB card at 1080p at `deghost`, its own passes
  untiled and the frames' 1280/832 px, an allowance of 0 made, mapped and removed a file in each
  frame's tiled pass, a 1080p store 634 ms as a file on a Windows drive under WSL2 against 75 in
  memory, 8.3 against 2.6 on tmpfs, /dev/shm): `core/tests/test_shot_plan.py` the allowance at
  1080p and 720p, at `deghost` and with a shot marked so, and the host's refusal in memory,
  `tests/test_deghost_cli.py` a run's frame alone keeping its scratch in memory,
  `tests/test_planner.py` the scratch line a frame's beside packed shots untiled, the nodes'
  `tests/test_stream.py` no scratch file. `tests/test_timing.py` holds the allowance and each
  store's place at 1080p and 4K (13 frames' 165,335,040 and 656,547,840 bytes, in memory)
  without a pass of that size, the frames alone's the frame's, a packed plan's short
  allowance still a file in the calibration's directory, the encode's second length within it,
  and the models the same either way on `Steady`; `tests/test_deghost_cli.py` the switch told
  by a run and a `--plan` at deghost and not at standard.
- A shot of one frame's tiles (DESIGN.md, Each frame on its own, "Its VAE plan, a frame's", decided
  on 2026-12-01 and narrowed the same day; `Plan.frame_tiles`, `passes.FrameTiles`,
  `shot_plan._alone`, `peaks.frame_encode_peak`, `frame_decode_peak`): a job whose plan is a frame's
  (every shot at `deghost`, `shotruns.planned_shots`' shot of one frame, or a source of one frame at
  any level) or whose marks take some shots' frames alone beside packed shots (the CLI's
  `main._planned_for`, `shot_plan.plan`'s `alone`) is planned by the video slice's figures as any
  job is, its place (the blocks swapped, what of the DiT each VAE phase keeps), its rungs, its
  scratch and its own tiles, which its calibration's passes over 5 and 13 frames and, where the plan
  isn't a frame's, its packed shots take; then a frame alone's tiles, the frames', by one frame's
  figures, a picture's (`one_frame_ratio` of the slice's fit, measured on the RTX 5090 on
  2026-11-03; the encode a picture's, `picture_encode_peak`, no `ENCODE_EXTRA`; the decode one
  frame's pass and the correction of one frame together untiled, the decode open while its slice is
  corrected, the larger of the two tiled): the largest of at most 1280 px to encode and 832 px to
  decode (`shot_plan.FRAME_ENCODE_TILE_MAX`, `FRAME_DECODE_TILE_MAX`, decided on 2026-12-04 from
  `research/docs/frame-tiles.md`: a frame alone's passes ran slower in the largest tiles that fit
  and slower still whole, on both cards at 1080p and 4K, these sides within 6% of the fastest) that
  fit each VAE phase's budget beside that place, the whole frame only where a tile of the cap's side
  would cover it, never smaller than the plan's own where those are within the cap, the plan's own
  where none fits, a pinned tile the frames' too, chosen at the reserve's own floor, never the room
  rung's lowered one (`_frame_need`; design's second review of impl-fix-6, 2026-12-02: at 1440p,
  5.60 GiB counted under the segments, the rung's floor gave 1088/768 where the rule's gives
  1024/768), none under `--compile` (a compiled pass of one frame is not measured), the decoder's
  tail lowering nothing of a frame's figure (`core/tests/test_tail_frames.py`: one frame decoded
  with the tail and without, the same bits, oneDNN on). A frame's place planned by one frame's
  figures, as 03 first built it, put its calibration's passes over 5 and 13 frames over the card: a
  1080p decode of 40.95 GiB on a 16 GB card's 14.31, every card under about 52 GiB at 1080p and
  every card at 4K (design's review of impl-fix-6, 2026-12-01). Each VAE phase's peak is the larger
  of its two passes (`shot_plan._vae_peak` with the frames' tiles), the slice's alone where the
  frames' are the plan's own (a pin's, or where nothing larger within the cap fits): past the
  measured sides a frame's figure is the slice's own without the tail's saving, and a 4K frame at
  `deghost` pinned to 2112-px tiles with the tail, 64 GiB free on a driver that refuses, was planned
  at 77.98 GiB against its 63.40 and its resume refused on the same card (design's second review,
  2026-12-02); within the measured sides the frame's figure was the larger in none of 13,356 such
  phases. The record holds them under `frame_encode_tiles` and `frame_decode_tiles`, only where they
  are set; a resume takes them as recorded, its place planned around both (`_around`, `_resident`);
  a resume planned again keeps each where it still fits by the need a new job's are chosen by, over
  the cap too (one job, one tiling), one that no longer fits chosen anew, capped, the command line's
  own pins alone giving the frames a held pass's own tile (plan's `frame_pins`, design's review of
  impl-fix-7, M1, 2026-12-04; the plan's lines saying a frames' tile kept where it is the record's,
  `planner.said`'s `recorded_frame_tiles`) (plan's `frame_tiles`, `planner.plan_again`;
  `resume.shape_change` names a frame alone's tiles that changed). A record without them, a job
  begun before them, is planned as `shot_plan.plan` makes it (a frame's plan's frames the recorded
  pair where a pass stays pinned, tiles chosen anew where it is released; a mixed job's none), a
  path the CLI never takes: such a job is another job by its settings' code hash. The CLI's runs
  take the frames' tiles by the plan and the run's level, never by a run's length alone
  (`run._passes` by `Manifest.takes_frame_tiles`, decided on 2026-12-02): every run where the plan
  is a frame's, every shot it is made for of one frame (each shot at `deghost`, and any packed shot
  of one frame); elsewhere a run that takes each frame alone (`Manifest.alone`, `_sample_frames`,
  `_decode_frames`), a packed run the plan's own, of one frame or not, as in a job of packed shots.
  The calibration's frames alone (`calibration.calibrate`'s `_alone`), the library's `clip.upscale`
  (`frame_tiles`), the nodes' streamed pass (`stream.Passes.one_frame`) and bar
  (`progress.clip_passes`) take them for a frame alone and for a shot of one frame, the nodes having
  them only where every shot is one frame; the plan's lines say both pairs
  (`planner._frame_pass_said`, the frames' named the largest of at most the cap's side that fit; the
  scratch line a frame's, "each frame's pass alone" where any shot takes each frame alone and "each
  shot's one" where none does, a frame's too where the plan's own passes are untiled, none where
  both frames' passes are untiled), and the output's record
  (the CLI's `main._job_record`, the nodes' `_record`), the nodes' plan text and plan only line the
  frames' where the plan is a frame's, the plan's own elsewhere, a mixed job's frames' pair staying
  in the manifest's plan. No other pass of more than one frame runs on a frame's plan. A job of
  packed shots plans as before, one of one frame among them too (a packed shot, its plan's own
  tiles: `tests/test_cli_run.py`'s stand-in job has one; the plan matrix's 4,760 and 5,120 cases
  unmoved, all four DiT formats: it holds no shot of one frame). `core/tests/test_peaks.py` holds
  the figures; `tests/test_shot_plan.py` impl-box-14's emulated cards (a refusing driver, 6.91,
  10.91 and 14.91 GiB free), the place of before kept (512/512 with the tail, 768/640, 1088/832 at
  1080p, 1088/832 at 4K, 25, 16, 6 and 10 blocks swapped) and the frames' tiles beside it (1024/832,
  then 1280/832 on the other three, whole, whole and 2048/1792 before the cap); the cap: the 96 GB
  card's 94.26 GiB at 1080p and 4K (whole before it, 1280/832 now), the RTX 5090's held 4K plan, its
  own 1472/1088 over the cap (whole/2048 before, 1280/832 now), a card whose largest is under the
  cap as with no cap, a 720p output's encode whole, a pin and `--compile` as before, a record of
  whole frames planned again keeping them where they fit, a picture's plan uncapped; every step of a
  calibration within the budget, as the planner counts it, on those four cards, the RTX 5090's held
  1080p plan and the 96 GB card at 4K, for a job at `deghost`, a source of one frame and a job begun
  before the frames' tiles, resumed; a mixed job's place the packed shots', a pin, a compiled VAE,
  the record's keys and a resume's, one key alone refused, a job of packed shots with one of one
  frame among them as before; a pinned 4K frame plan with the tail at bb312df's 63.36 GiB and its
  resume taken, a resume whose place moves around the frames' tiles (a 12 GB card's held 4K record
  at 11.9 GiB, its frames' 1536/1152 as that card chose them before the cap, a recorded pair taken
  as recorded, its decode keeping one block where the record without them keeps two) and the frames'
  tiles at the rule's floor on the room rung. The CLI's `tests/test_timing.py` each calibration
  step's tiles those of the pair it is for, `tests/test_deghost_cli.py` a run's (`run._passes`, on
  manifests marking levels: a packed shot of one frame beside a longer one and a shot marked
  `deghost`), `tests/test_units.py` a shape planned again, `tests/test_levels_cli.py` a job with
  marks recording its frames' tiles, `tests/test_cli_run.py` the record's tiles
  (`main._job_record`), `tests/test_planner.py` the plan's lines on the 8 and 12 GB cards and at
  640x480, within both caps, each branch of a frame alone's line, the cap's included, and of the
  scratch line, shots of 1, 1 and 30 frames, the last marked `deghost`, among them, and a resume
  planned again (`planner.plan_again`) from records of whole frames written by hand (4K, own tiles
  1408/1024 made on 22 GiB resumed on 21, 1216/896 on 18 resumed on 17): the frames' decode capped
  at 832, a user's pin giving the plan's own, a record without the frames' tiles as before, and a
  frames' tile kept said kept; the library's `tests/test_clip.py` `clip.upscale`'s; the nodes'
  `tests/test_plan_only.py` a 1080p clip's plan only on stand-in cards of 8 and 12 GB (standard's
  encode then decode tiles, 640/576 and 896/640 px, against deghost's frames' 1280/832 px on both,
  whole/1088 and whole before the cap, and a clip of one frame at standard the frames' too; the
  console plan's tile lines the frames' tile alone, "1280 px for each frame", with no figure: every
  pass of the nodes takes the frames' tiles, and the phase's figure is the video slice's passes',
  which they don't run; whole and pinned forms by `plans._clip_tiles`), `tests/test_plans.py` the
  tile sockets' texts and seedvr2x Tile's description word for word (the frames' cap and the speed
  measured where Upscale Video upscales each frame on its own, quality deghost or a video of one
  frame, nothing called faster for a larger tile or the whole image), `tests/test_nodes.py` the
  record's tiles, `tests/test_progress.py` the bar's passes.
- `tests/test_pull.py` holds the pull of seedvr2x's own files (`seedvr2x/pull.py`) on the CPU,
  huggingface_hub's two calls replaced, and the pins to the revision itself;
  `test_pull_cli.py` holds what the command line does over it. `tests/test_pull_lines.py` holds a
  download's failures on each line of huggingface_hub the library takes, each refused by its kind
  and in its words: 0.34 to 0.36, below 1.0, the line ComfyUI's transformers 4.x takes (no
  `RemoteEntryNotFoundError`: the Hub's 404 is `EntryNotFoundError` itself, an `HfHubHTTPError`,
  and its `LocalEntryNotFoundError` subclass carries no response; the network's errors are
  requests', OSErrors), and 1.x, whose classes 2.x keeps (2.x's httpx2 held apart); the installed
  line by its real classes, the other by a stand-in the real ones hold where that line is
  installed (the CLI's environment runs 1.33.0, the floors' 0.34.0: below), and an hf_xet without
  its two refusal classes (hf-xet 1.1.3, the least 0.34 to 0.36 take) refused as a failed
  download. Until 2026-11-13 a download on 0.34 to 0.36 failed at its import of
  `RemoteEntryNotFoundError`, whatever happened.
- One read per load (DESIGN.md, Weights, decided on 2026-11-03): `tests/test_blockswap.py` holds
  `blockswap.read` hashing every byte of the file once, in its order (the header, the tensors
  skipped, bytes after the data), its SHA-256 hashlib's of the whole file and its tensors those
  read without the hash; the hash thread a piece behind the read, the staging buffer read into
  again only once its last piece is hashed (a slow hash, pieces of 5 bytes; the test fails
  without that wait); a file cut short refused in the same words; a GGUF file's header parsed again
  from the bytes hashed, a header read differently the second time refused as changed while it
  loaded; and, where `SEEDVR2X_MODEL_DIR` has them, seedvr2x's VAE and TransNetV2's weights read to
  their pins and to safetensors' own tensors. `tests/test_pull.py` the pin's check with `load`
  reading nothing, its size first, its SHA-256 proved at the load's end or refused there in the
  pin's words; a SHA-256 known before (a record's, a whole read's) held to the pin at once and
  proved by the load, each refused in its own words, but a pinned file's a record vouches for, in
  the pin's; with `whole`, a SHA-256 nothing vouches for read at once once its size has passed; a
  file unknown before taken with the load's; `load_models` refusing a file whose bytes aren't those
  expected at the end of its own load, before the next. `tests/test_detector.py` the detector's file
  opened once for its bytes (and once for its header's check), hashed, loaded from them and proved.
  The picture's run and the server's start read no model file whole (`test_still_cli.py`,
  `apps/imgserver/tests/test_service.py`), their stand-in loads proving the files as the library's
  does. The pins: `SHA256SUMS`, a few kilobytes, downloaded into a temporary `HF_HOME` behind a
  link, and the sizes read from the Hub's API, skipped offline (no network to huggingface.co, or
  `HF_HUB_OFFLINE` set). A test that runs seedvr2x in a process of its own gives it its own
  `HF_HOME` and `HF_HUB_OFFLINE=1`, but that one; hf_xet is imported in such a process only. Its
  runs of the CLI give an empty cut list, so that the shot detector, which it replaces, neither
  fetches nor checks its file, but where a test holds that pull. With `SEEDVR2X_TESTS_PULL=1`, it
  pulls the four v1 files into Hugging Face's cache too, about 33 GB the first time;
  `test_regression.py`'s `test_milestone1_from_the_cache` (GPU) then runs the default models from
  the cache, `HF_HUB_OFFLINE=1`, and skips until the three it takes are there, saying how to fetch
  them alone (`hf download`, 17 GB).
- `tests/test_regression.py` (GPU) holds every change to the runtime or the vendored code to
  milestone 1: the output must stay bit-identical to seedvr2x's own references, FFV1 master and
  float32 frames, made once on main's code in seedvr2x's defaults (its own padding, its tail
  repeating a shot's last frame, its noise drawn on the CPU) and checked equal to numz's in the
  same GPU session (2026-11-04, the last comparison with numz): milestone 1's input with the 7B
  fp16 of numz and of seedvr2x (one reference, `7b`) and with seedvr2x's sharp 7B (`sharp`), at
  1080p, at 720p and on a crop whose width isn't a multiple of 16 (the padding cases), and under
  three pairs of VAE tiles. The references are per card, in `seedvr2x/<card>/` of
  `SEEDVR2X_REFERENCE_DIR` with a `cases.json` giving each case's size on that card, the inputs
  in `m1/`; they are SDPA's, made on 2026-11-08 on the RTX 5090 on main 666a6cb (the FlashAttention
  2 ones moved aside, kept). Windows' are its own, under a platform level,
  `seedvr2x/windows/<card>/` (`platform_level`; `tests/test_regression_cases.py`), made natively on
  2026-11-09 on the RTX 5090 (impl-win-3), Windows' bits being its own (torch's Windows wheel has
  no FlashAttention backend in SDPA, so another kernel runs there: inferred, not isolated); a card
  with no directory skips every case, naming it, and one with a directory fails a case whose
  reference is missing, unless the card can't run it, and a case whose reference it has that the
  planner refuses (`upscaled`'s `reference`: the card ran it once, so a refusal is a regression;
  a refusal had skipped it, the gate green). A change that moves the
  output's bits is allowed with a measured reason, and remakes the references, said in its
  commit (DESIGN.md). Its runs detect their shots, as a user's does without `--cuts`, the shot
  detector on the GPU before the models load, at `--cut-threshold 0.5`, where milestone 1's input
  is one shot (0.3 cuts it in three): each case skips, naming the file, without
  `transnetv2.safetensors` in `SEEDVR2X_MODEL_DIR`. The other GPU tests' runs give a cut list,
  empty for one shot. How to make the references is in the file's docstring;
  `tests/test_regression_cases.py` holds, on the CPU, what a card takes of each case, and a
  refusal failing a case with its reference and skipping one without (the runs stood in).
- `test_milestone1_unpinned` (same file) pins no tile: its two calls, `--plan` then the run, are
  each compared with the plan the planner makes for the memory that call recorded itself
  (`compare_with_planner`), never with each other: a desktop that drives the card moves its free
  memory between them, and a plan that follows it is right.
  `test_plan_and_run_read_the_same_free_memory` holds the two readings to one figure, back to
  back, the run stopped once it has planned, and skips, saying the figures, where the other
  programs' memory on the card moved between them. Its
  name lacks `milestone1`: a gate that selects by `-k milestone1` doesn't run it, so the gate's
  hold names it. Both calls run with `-v`: the free memory is the `--plan` call's from its
  manifest and the run's from its log; the system memory available is each call's own, from its
  log, in bytes (`logged_host`: a plan bound by it moves at steps of a few MiB, which two decimals
  of GiB can't rebuild); the disk line is compared by its masters (size at most, assembled or
  not, rebuilt from the manifest by `recorded_disk`), without the free space and the verdict
  after it. The run's comparison comes after its tiling check, so that a run that tiles where
  `--plan` did not skips or fails as `unpinned()` says. `tests/test_regression_unpinned.py` holds
  the helpers on the CPU, on synthetic inputs: a reading found in a log or a manifest, the
  host's reading found in a log or said unread, the planner's plan rebuilt for them (a plan bound
  by the system memory from the logged bytes), the disk line compared by its masters alone and
  rebuilt from a manifest, errors found with and without `--verbose`, the comparison and its
  failure message (each call's reading, windows, blocks and disk masters), the run stopped.
- seedvr2x runs in no mode for the tests only: numz's padding, tail and noise draw, which the
  regression ran in until 2026-11-04 to reproduce numz's references, retired with them. A
  manifest written before, holding `numz_padding`, `numz_draw` or `numz_tail` among its settings is
  another job (`tests/test_cli_run.py`), refused naming the setting.
- `split`, the colour correction (`seedvr2x/colour.py`), is held to the colour study's own `split()`
  (`research/scripts/colour_variants.py`): on the CPU by `tests/test_colour.py` (`core/tests/`), on
  the GPU in the pipeline by `tests/test_split.py` (the CLI's), at x2 and x4, in one window and in
  three, within one 16-bit code. Both load the study's script with its baseline `colour.py` from the
  repository (the baseline from git), or from `SEEDVR2X_COLOUR_STUDY` (the directory holding
  `colour_variants.py`) and `COLOUR_BASELINE` (that `colour.py`) on a copy of `core/` alone, and
  skip without them; one of the two set without the other fails. `tests/test_split.py` also scores
  `split` against milestone 1's input with milestone 5's metrics, its thresholds its first run's
  figures (2026-10-09) plus milestone 5's tolerances.
- The frame index and the reads through it (`media/index.py`, `media/reader.py`) are held by
  `tests/test_index.py` to full decodes of files it makes, the kinds of
  `research/scripts/seek_test.py`'s `synth` and three of `seeking.md`'s failure mechanisms
  made on purpose; the first pass's reading of ffmpeg's lines (`media/scan.py`) to a fake ffmpeg
  on `PATH` writing chosen ones, and to a source whose titles and language tag are made of its own
  lines; and a jump in the timestamps to MPEG-TS files joined, with the remux its refusal gives,
  a constant rate under 0.1 fps having none. `tests/test_idet.py` holds idet's counts and the
  combing warning to clips made there, and their reading to such a source, its titles idet's own
  lines.
  `tests/test_seek_sources.py` holds the index and its reads to measurement's real sources, on the
  CPU: opt-in, it reads the list of sources named by `SEEDVR2X_SEEK_SOURCES`, each with
  `seek_test.py`'s outputs for it (its docstring says the list's format), and skips without it.
- `--deband` (DESIGN.md, Input, "Banded sources": built on 2026-11-11, inside `--quality
  animation` from 2026-11-17, a switch again on 2026-11-19, off by default at every level;
  `media/conversion.py`'s `DEBAND`, `DEEP` and `Conversion.deband`): the reads' chain brings the
  frames to their 16-bit format by zscale (a
  limited range shifted, a full range scaled, exactly: swscale's full-range expansion is not),
  runs `deband=1thr=0.012:2thr=0.012:3thr=0.012:4thr=0.012:blur=0` there (thresholds 0.012 on
  all four, decided on 2026-11-11) and converts to RGB from that format; a conversion without it
  is the chain of before, byte for byte. `tests/test_deband.py` holds the filter strings with and
  without it against main's literals, every planar format's 16-bit twin (yuv411p, yuv410p and
  yuv440p, which have none, refused naming `--deband`), the 16 bits exact (a full
  range's chroma centred, v * 257 - 128), a read with it equal
  frame for frame (MD5 of the reader's RGB) to the source debanded by ffmpeg alone (the format
  filter, deband on one thread, into a 16-bit FFV1 file) and read without it, the first pass's
  index and shot detector frames the same with it and without (a contract: the first pass
  takes no conversion), and a shot read by the reader's
  seek inside a GOP of an x264 source (B-frames) equal to a read from the start, with it;
  `tests/test_zscale.py` its chain on one slice and its bytes the same on 1 and 16 filter
  threads. `tests/test_deband_cli.py`: the frames the model is given and the correction's
  reference those of the source debanded by ffmpeg; the settings' key, the record's
  `seedvr2x_deband` (masters and finished file) and the plan's line only when on, at standard and
  at deghost alike, none without it at either; a resume with the other value another job naming
  the option (`main.SETTING_OPTIONS`); a plan with no unit made planned again with the other value
  from its first pass's record; a resume with it, its input copy deleted and made again, giving
  the uninterrupted job's masters, at standard and at deghost; the help, no figure in it. A job at
  deghost under `--deband` is also `tests/test_deghost_cli.py`'s. A picture refuses it
  (`stills.REFUSED`, `tests/test_still_cli.py`); `core/tests/test_record.py` the field. deband
  is among `ffmpeg.FILTERS`, so a build without it is refused. Its two chains, a limited and a
  full range, are a digest of their own (`media/fingerprint.py`'s `deband_fingerprint`, run on a
  gradient frame that deband changes 67% and 80% of the samples of, where the noise frame the
  conversions run on changed 0.13% and 2.2%), run and recorded by a job that debands alone,
  under `environment.deband_conversions`, and counted in a resume's comparison and in an
  accepted change's record only between two jobs that both deband (`resume.DEBAND_KEY`,
  `debands`, as inductor's packages count between two compiled jobs): a change in ffmpeg's
  deband alone refuses no job that never used it, and the conversions' digest holds the fifteen
  decodes and the writers' alone. `tests/test_fingerprint.py` holds the two digests apart, the
  deband one moving with the chain alone, and the gradient's share of changed samples;
  `tests/test_deband_cli.py` the comparison and the resume of each kind of job. No line
  suggests `--deband` for a banded source: CAMBI found the strongly banded scenes and missed the
  clip it was made for (impl-box-1), so no detection is built.
- A source's planes to RGB in torch (`seedvr2x/yuv.py`; DESIGN.md, Repository and apps, the
  nodes' VIDEO path), where zscale is not to be had: the CLI's table of pixel formats, matrices and
  chroma sitings, its guesses for an untagged stream and its refusals are the library's
  (`yuv.reading`, refusing as `SourceRefused` with a kind of `yuv.KINDS`), which
  `media/conversion.py` takes, its own words kept for `--input-matrix` and `--deband`.
  A source whose sides its chroma subsampling doesn't divide (zimg refuses them) is refused
  at the start by the same rule (`yuv.check_size`, which `to_rgb` applies; `media/source.py`'s
  `_sides_refusal` in `declare`), naming its size, format and subsampling and giving the lossless
  crop (`rate.crop_remake`): the library's `tests/test_yuv.py` holds the rule, the CLI's
  `tests/test_sides.py` the words, the remake run and read back, and that nothing is planned or
  loaded first. `to_rgb` and `master_planes` divide the samples by 0-dim float32 tensors on the
  frames' device, never by a Python number (the taps' positions, float64, by the subsampling's
  factor alone, 1, 2 or 4, whose reciprocal is exact): CUDA's true division by a CPU scalar is a
  product with its reciprocal, and the four divisions impl-video-2's fix had left moved 1,260
  samples by
  one code in 225 of `tests/test_yuv_gpu.py`'s 252 cases (design's emulation on the CPU,
  2026-12-09; 0 once fixed); on the CPU the bits are the same (the 252 cases, the old
  conversion against the new). `core/tests/test_yuv_gpu.py` (`-m gpu`, in a process of its own)
  holds `to_rgb` on the card equal bit for bit to the CPU's for every format of the table in each
  range it reads (three sitings, two matrices, the nodes' plane dtypes and int32: the
  divisions by tensors on the frames' device, never run on a card before),
  the same body on the CPU in the default suite, which also holds every division of both
  functions to that rule on the meta device (`/` and `/=` recorded: their divisors a Python number
  again, 14 of its cases fail), and prints its peak memory on the card for
  a 1080p and a 4K frame of 8-bit 4:2:0, 10-bit 4:2:0 and 16-bit 4:4:4, a figure no plan
  counts yet. Passed on the RTX 5090, natively and under WSL2 (impl-wsl2-17), and on the 96 GB
  card (impl-box-21), 2026-12-10, 19 cases each.
  `core/tests/test_yuv.py` holds the table, the rules and the conversion on closed forms (limited
  and full white and black exact at every depth, 8-bit RGB as v * 257, the siting's geometry
  worked out by hand, a grey's channels within one code of each other, a 16-bit grey's G one code
  off its R and B on 52 to 112 of 65,536 codes by the matrix, printed and held at 112 at most) and
  importing no torch; the CLI's
  `tests/test_yuv_cli.py` holds `to_rgb` to the CLI's own frames, its reader through zscale, on
  files made there for every planar format in each range, every siting of every subsampling,
  every matrix, the matrix guessed by the size, streams wholly untagged and the JPEG family:
  the library's reading made from the tags the CLI's probe finds, field for field the CLI's
  conversion, and every sample within one 16-bit code (115 cases on 2026-11-13: none more than
  one off, 0.14% of the samples one off, 0.28% at most in a case); frames whose sides the chroma
  subsampling doesn't divide, which zscale refuses, refused by `to_rgb` (`size`); the planes are
  those ffmpeg decodes from the file (FFV1 in
  Matroska, NUT where nothing may be tagged, x264 and x265 for a 4:2:0 siting at the bottom,
  which Matroska can't say, MJPEG for the JPEG family), a siting at the bottom of the other
  subsamplings through the CLI's decode of the raw planes; real codecs' planes decoded by PyAV
  equal to ffmpeg's, PyAV run in a process of its own: imported into the CLI's test process, it
  hung the CLI's first pass in every run of that file under pytest (a thread never started, a
  forked ffprobe never reached exec; 6 of 6, and 6 of 6 passed without it; the cause not
  isolated), so no CLI test imports it; the refusals in the CLI's words.
- The nodes' master (`apps/comfyui/master.py`; DESIGN.md, the nodes' VIDEO path) and its planes
  (`yuv.master_planes`): `core/tests/test_yuv.py` holds the planes of white, black and the
  primaries to BT.709's limited codes and the round trip through `MASTER` within two codes;
  the nodes' `tests/test_master.py`, skipped without PyAV (and its ffmpeg half without ffmpeg),
  writes shots of unequal lengths into one file and reads them back by PyAV and by ffmpeg: the
  planes bit for bit, the tags (matrix, range, and the primaries and transfer given, none where
  none is given), every frame's time within Matroska's millisecond and the rate read back exact
  for the usual rates (60000/1001 and 120000/1001 come back as libavformat's nearest fractions
  of terms up to 30,000, 19001/317 and 29011/242, ffmpeg's own Matroska files the same), each
  frame's host copy behind the library's poll (`model.synchronize`), a frame of another size
  refused and a file left by an exception closed. The RGB read back through the master's reading
  is within two codes of the RGB written, not one: 16-bit limited YCbCr spans 56,064 codes of
  luma and 57,344 of chroma for RGB's 65,535 (0.29% of the samples two off, 2026-11-13); the
  CLI's `tests/test_yuv_cli.py` reads such a file as a source, through zscale, the same.
  The floors' environment runs `test_master.py` with PyAV 17.0.0.
- Upscale Video on a VIDEO (`apps/comfyui/video.py`, `stream.py`, `nodes.py`; DESIGN.md, the
  nodes' VIDEO path, built on 2026-11-13 by impl-video-2), on the CPU with the stand-in models,
  skipped without PyAV: the nodes' `tests/test_stream.py` writes source files with PyAV (FFV1 and
  x264, with a FLAC track) and holds the planes of the node's file bit for bit to
  `yuv.master_planes` of the library's pass (`clip.upscale`, shot by shot, the shot's seed) on the
  frames the node reads (`video.probe`, `Decoded`), for 1, 2 and 3 shots at each quality, tiled
  corrected and not, from a path and from bytes in memory, at deghost too (each frame alone at
  the shot's seed, no copy of the shot's frames made, a window file a frame: `held_bytes` and
  `disk_bytes` a frame's); the audio's packets copied byte for
  byte at their times; a trimmed VIDEO's frames those of ComfyUI's window and its audio the
  packets overlapping it, whole; Crop Video's crop as ComfyUI resolves it (`crop_rect`), and a
  VIDEO whose crop can't be read refused; seedvr2x's record as the stream's tags (app
  `seedvr2x-comfyui`, the SHA-256 the stand-in's load proves); the VIDEO given keeping the
  source's rate where Matroska reads 60000/1001 and 120000/1001 back otherwise; each pixel format
  through `yuv.to_rgb` (nv12 repacked); a plan only writing nothing; a Cancel (between frames at
  deghost too, and inside each of a frame's three passes there: its tiled encode after a tile and
  its tiled decode after its second, from the stand-in bar, and its window from the DiT's poll,
  ComfyUI's Cancel its check, the card then freed with nothing of the models left,
  `test_held.strays`, no later frame made, and the next run made: nothing to fix, 2026-11-22) and
  a writer that fails leaving no file in the temp folder and no writer thread;
  and the memory of a clip ten times as long the same within a shot's frames, at standard and at
  deghost (glibc's bytes in use, mallinfo2, at each shot's
  end, the stand-ins keeping nothing a shot: the resident pages counted what glibc gave back and
  took again, and a run's largest moment counted a leak only from where it fell).
  `tests/test_nodes.py` holds frames given as Create Video gives them (VideoFromComponents) the
  same way, through the same pass, at deghost too; `tests/test_cuts_node.py` the detector's
  probabilities of a file streamed a few frames at a time equal bit for bit to
  `detector.probabilities` on its
  frames whole. The stand-in VIDEO classes are `tests/comfy_stand_in/comfy_api/latest/
  _input_impl.py` (0.45.3's behaviour, described), and ComfyUI's temp folder the test's own
  (`folder_paths`, conftest's `comfy_temp`).
  `tests/test_stream_gpu.py` (`-m gpu`, in a pytest process of its own: `models.CudaMachine`
  runs `memory.startup` in the test) holds the same on the card (DESIGN.md, To measure, "The
  nodes' VIDEO path on the GPU"): Upscale Video through the stand-in ComfyUI on the real card and
  `SEEDVR2X_MODEL_DIR`'s sharp 7B fp16 and VAE (seedvr2x's names, as the Models node's folder),
  10 frames of 640x360 to 720p in shots of 6 and 4, at standard, maximum and deghost, the node's
  own plan on an FFV1 source and both VAE passes pinned to 512-px tiles on an x264 one (8-bit
  4:2:0, keyed), its planes bit for bit to `yuv.master_planes` on the CPU of `clip.upscale` on the
  card with what the node gave `stream.upscale_shot` for each shot, on the frames `video.Decoded`
  reads on the card and the node's kept models placed for its plan; the six cases in one test,
  one load (conftest's `comfy_as_new` drops the kept weights before each test), each after a pass
  of the library's own at its level and plan; ComfyUI's model manager, executor, bar, texts and
  temp folder stay the stand-ins, its `soft_empty_cache` emptying torch's cache too. Skipped
  without the variable, without either file, or without CUDA, each saying so. An allocation refused
  while the node's pass or the library's runs (torch's `num_ooms`, read before and after) fails the
  case as a refusal, not as other bits, as `test_clip_cli.py`'s GPU cases do. Its allocator is
  torch's own unless `PYTORCH_CUDA_ALLOC_CONF` names another (`memory.startup`), cudaMallocAsync by
  `backend:cudaMallocAsync`. Natively on Windows a test marked gpu keeps the process's own
  platform: conftest's `linux_memory_unless_faked` leaves its memory module alone, as
  `standins.on_the_cpu` leaves it CUDA (with Linux's, `memory.startup` would ask NVML through
  libnvidia-ml.so). The default suite runs its body once on the CPU with the stand-ins (at
  maximum, three shots, one of a single frame, the planner's plan and `tiled_plans`).
  `tests/test_machine_gpu.py` (`-m gpu`) reads the card through `models.read_hardware`, unfaked:
  CUDA, bfloat16 and not integrated, the platform Linux's or Windows', no HIP build, and
  `models.refuse_unsupported` passing it. Both passed on the RTX 5090, natively and under WSL2
  (impl-wsl2-17, `test_stream_gpu.py` under cudaMallocAsync too), and on the 96 GB card
  (impl-box-21), 2026-12-10.
- The shot detector in the first pass (`media/scan.py`) is held by `tests/test_detection.py`, a
  recording stand-in in its place: its frames are the official extraction command's byte for
  byte, on 18 pixel formats whatever the official command's scaler threads (1, 4, or ffmpeg's
  own count), every frame of the index once, its scaler's graph on 4 threads of ffmpeg's and its
  encoder on none (counted by the names ffmpeg gives its threads, `/proc`), a slow detector
  holding ffmpeg back, one that stops moving stopped by the watchdog, a thread reading one of
  ffmpeg's pipes that raises stopping the pass at once, the detector's queue full or not; and
  the detector itself, on the untrained model's weights, its probabilities recorded bit for
  bit. The CLI's runs on the CPU take a stand-in detector with
  the stand-in model (`tests/test_cli_run.py`'s `StandInDetector`, each frame's probability its
  mean value): its file an empty `transnetv2.safetensors` beside the stand-in's model files,
  pinned so in place of TransNetV2's weights, which the pin's check then checks.
- The cuts drawn from the probabilities (`seedvr2x/shotcuts.py`) are held by
  `core/tests/test_shotcuts.py` to measurement's own detection
  (`research/scripts/scd_scores.py`'s `tnet_detections`, copied there, on the float32 values read
  as float64, as its analysis reads them), the possible cuts, and a time's form
  (`shotcuts.timecode`, H:MM:SS.mmm rounded up to the millisecond, which the CLI's `cuts.py`
  imports, its own tests unchanged, and the nodes' cut list shows); the cut list `--plan` writes
  with them, read back by `--cuts`, is `tests/test_cuts.py`'s (the CLI's). The CLI's
  (`--cut-threshold`, `--plan`, a plan planned again or taken up in another environment) by
  `tests/test_cli_run.py`, a `ScriptedDetector` giving chosen probabilities in place of the
  stand-in's, about 0.25 on its clips, which cut nothing at 0.3; with `SEEDVR2X_MODEL_DIR`,
  TransNetV2 itself cuts `test_detector_cli.py`'s synthetic clip at its cuts through the CLI.
  The playlists `--plan` writes beside the list for VLC, `FILE.cuts.m3u8` and
  `FILE.possible.m3u8`, are held by `tests/test_cuts.py` (entries, names, what is said of them)
  and by `tests/test_cli_run.py` (written, left from an earlier threshold and said so, refused
  when they would take the place of a file the job reads or writes).
- A source's rate against its frames' timestamps (`media/rate.py`, `media/source.py`'s
  `timing_refusal`) is held by `tests/test_rate.py` to `seeking.md`'s mechanism 7 made on purpose,
  S9's timestamps (`mechanism7`), and to indexes made there. A file whose timestamps contradict
  its declared rate is refused, never read on a guess: the guidance names the rate the timestamps
  are exactly, or the declared rate's NTSC twin they follow (N for N x 1000/1001, nothing
  else), and its two fixes, a remake (its command, a cover picture attached as the finished file
  holds it) and `--frame-rate`; the join sentence is said only where the twin rule alone names N
  for a file declared N x 1000/1001. Files with no rate to name get sptenc's refusal as it is.
  Other rates declared are held to seedvr2x's own test of what sptenc's rule passes (rates
  contradicted within its 1 ms: 24000/1001 declared 24/1, 48 declared 50/1, 33 ms a frame
  declared 30/1; joins by ffmpeg's concat demuxer that drift half a frame, refused with the
  remake that puts them back, each split segment's duration given to the join as n9.0.2 reads
  it, `as_split`: ffmpeg's master rounds the last frame's up, 0.17 ms late a join where n9.0.2
  ran 0.83 ms early, too slowly for half a frame in these files), and what stays read (constant rates to their time base's
  rounding, joins that keep the frame grid, a video starting after its audio). A source
  declared or read at more than 1,000 fps is refused once before the first pass, `--frame-rate`
  too, the master written at 2,000 fps included; 1,000 itself holds. Matroska's readings of the
  NTSC rates are held to files written there. Frames missing on the grid are filled, not
  refused: timestamps made there that sit on a rate's grid with places left empty, read in
  places, with what the source's warning says, and what stays refused. The command line's runs
  are `tests/test_cli_run.py`'s. Opt-in, a real source: `SEEDVR2X_RATE_SOURCE` names it,
  `SEEDVR2X_RATE_EXPECTED` the rate its timestamps follow (N/D); one first pass, then the rule
  without and with `--frame-rate` (its docstring says how).
- Missing frames filled, places and the frame index (`media/grid.py`, `media/index.py`,
  `media/reader.py`): `tests/test_grid.py` holds each decoded frame's nearest place on a rate's
  timeline, the index in places (held rows, maps, what was filled), the detector's probabilities
  and the cuts at the places, and the reads through it, on files with holes made on purpose
  (packets dropped by the noise bitstream filter, the others' timestamps kept) held to the
  frames of the file they were made from; `tests/test_cli_run.py` runs such a source through
  a run, its resumes and a finished job run again.
- `tests/test_cli_run.py`'s `test_a_job_begun_with_flash_attention_2_is_an_environment_change`: a
  manifest of this code whose environment says `flash_attn_2` and a `flash_attn` version, resumed,
  is refused naming the change and `--accept-env-change`, and taken with the flag, its segments'
  record saying `sdpa` (the record's attention field, the image server's info and the job
  environment's entry are the constant `record.ATTENTION`, kept as provenance). A job begun on a
  seedvr2x before the change is refused first as another job, by its settings' code hash.
- A job run again once finished (`tests/test_cli_run.py`) makes nothing: said finished, exit 0,
  with no first pass, detector, plan, memory read, model or unit, its manifest and index
  untouched (whether the index is there, missing, damaged or cut short), still held to its
  settings, model files, source and directory, and to its environment (accepted or refused).
  The files are known by size and modification time (`st_mtime_ns`), recorded beside their
  SHA-256 (the `Finished` fixture; `tests/test_pull.py` for the model files): read where both
  match, nothing; hashed where one differs, the job said finished if the content is the same and
  refused if another file has the same size and a new time; a source vouched for only at its
  recorded path (a copy elsewhere with the same size and time is hashed); a record without the
  time hashed as before. A job with anything left to make vouches for its model files the same
  way (DESIGN.md, Pause and resume, decided on 2026-11-03; `tests/test_cli_run.py`): nothing read
  at a resume's start where size and time match, its load reading each once and proving the
  record's SHA-256 (the stand-in's loads prove as the library's do: `proved`, `LOADED`); a file
  changed with its size and time kept refused at the end of its load, before any unit, the
  record as it was; a touched one hashed at the start and by its load; a new job's unpinned file
  hashed at its start, its pinned one (the stand-in detector's) by its load alone; a job with its
  assembly alone left reading no model file. A pinned file of its size and other bytes is refused
  at the end of its load, the first pass kept, what is kept said before the command the refusal
  advises, which stays its last line (`tests/test_pull_cli.py`). The source is hashed at each start
  of such a job, as before.
  A `.mkv` path's finished file keeps its own manifest beside it (`tests/test_assembled.py`): the
  same command makes nothing, another job or a changed file is refused, `--plan` writes nothing,
  and a stop after each of the end steps (file, checksums, work record, manifest beside it,
  removal) is finished by the next run, whose frames are the uninterrupted run's.
- The assembly (`media/assembly.py`) is held by `tests/test_assembly.py` to ffmpeg's own remux of
  the source and to the source's packets: data streams Matroska can't hold left out with one
  warning, a refusal naming the other streams alone; a cover picture attached to the finished
  file, not a second video track, and checked there by bytes, name and type; ffmpeg's note that
  a cover has no rate to estimate tolerated for the cover alone, its fixture (`unrated`) a
  source whose late MP3 track makes ffmpeg's probe stop short, which the test checks ffmpeg
  does print; the rehearsal's line and its estimate from a timed read; a warning at the join
  refused, naming it (ffmpeg's master warns of a non-monotonic DTS joining MPEG-4 Part 2
  segments of one frame with B-frames at 24000/1001, n9.0.2 not: the user's command's MPEG-4
  segments there are of 2 frames and more). `tests/test_assembled.py`
  holds what the command line does with it: a segment's hash recorded when it is finished
  (`tests/test_units.py`, `tests/test_cli_segment_cmd.py` for a command's), a damaged one made
  again before the join; the rehearsal said before it reads, recorded, trusted by a resume under
  the same ffmpeg and run again under another; the assembly's ffmpeg processes ending with a
  killed seedvr2x (a control variant without the helper, where ffmpeg survives); a finished
  segment found missing or of another size at a start made again, every segment finished and the
  assembly refused for room included, then the file assembled (the start's side in
  `tests/test_cli_run.py`: the segments changed told once, a PNG segment, `--plan` saying it and
  writing nothing).
- Every ffmpeg and ffprobe seedvr2x starts ends with it (`media/ffmpeg.py`'s `ends_with_us`), and
  so does the child that reads torch's build list (`torch_build.py`, below), held
  for all of them by `tests/test_ends_with_us.py`: a static scan of the CLI's files
  (`apps/seedvr2x/`), a function (`scan`) held on its own to synthetic sources, one proof per rule
  (an aliased `subprocess` or `os`, a name imported from either, `os`'s starters by family,
  `spawn*`, `exec*`, `posix_spawn*`, `fork*`, `system` and `popen`; a starter named without being
  called, bound or in a `functools.partial`; the `subprocess` or `os` module itself bound or passed;
  asyncio's and pty's starters by name; multiprocessing whole), one leaving subprocess's exceptions,
  result type and pipe constants alone, and one counting the hooked and unhooked starts and leaving
  plain uses alone; on the CLI's files it finds no violation, 17 starts with the hook, the 17th
  torch_build's child (a new one is counted on purpose) and one without, the segment command's
  shell, and on the library's (`core/seedvr2x/`, the vendored code left out) none at all, the
  processes being the CLI's; `prctl` resolved in the parent before any fork, the hook holding the
  typed C function and no `CDLL` (a lookup in the child would allocate); a child process per kind
  of site (the startup check, probes, fingerprint, packet count and the rest) with a fake ffmpeg
  and ffprobe on `PATH` that only wait, SIGKILLed alone, and its control with the hook replaced by
  none in that site's module, where they stay, torch_build's child the same way (its code one that
  waits), the reader's and the writer's real ffmpeg (skipped without a build seedvr2x accepts),
  and the segment command's shell, left running by a kill, as DESIGN.md has it. `/proc` tells the
  processes left, so Linux only. Windows' twin (`_in_a_job`): on Linux, kernel32 faked (one job,
  its kill-on-close limit and the extended limits' 144 bytes, a job that can't be made refused
  saying which call); natively, a parent hard-killed (TerminateProcess) whose ffmpegs by Popen and
  by subprocess.run and a cmd.exe's ffmpeg are gone, and the control without the job, where they
  stay.
- A stop at once ends the process (DESIGN.md, Allocator, the hang of 2026-11-06): the scripts
  are `main:command`, which call `main(owns_process=True)`; `main(argv)` returns its status in
  every other call, as the in-process tests take it. Where the process has used CUDA, a second
  Ctrl-C or SIGTERM, and a CUDA error other than out of memory, end it with `os._exit` inside
  main's except block, once the work directories made are removed, the locks released and the
  lines flushed: the traceback still holds the run's frames there, so no finalizer of the models
  (`blockswap.HostCopy`'s cudaHostUnregister) runs. `apps/seedvr2x/tests/test_stop.py`'s DRIVER
  runs `main.command()`, each step said as it is called (`CALL`), in modes (`STOP_MODE`): a
  decode whose stand-in event never completes (`waiting.wait(lambda: False, ...)`, the process
  taken for one that used CUDA), with an atexit and with a finalizer on an object of the decode's
  own frame each calling libc's `pause()` (a teardown blocked in C: both fail on the code before,
  the process still there 30 s after the signal), and a decode raising a CUDA error: exit 143 or
  130 within 30 s, the line with the wait's length, the job's files as `test_stopped_at_once`
  checks them and the resume as if uninterrupted; exit 1 and the CUDA error's line; a run that
  never used CUDA keeping the line before (`stopped at once (SIGTERM)`) and its exit. Any other
  error that escapes the run once CUDA was used ends so too, `main`'s `except Exception`: logged
  at ERROR with its traceback (`the run failed: ...; the process ends without waiting for the
  GPU`, the CUDA error keeping its own line) and `_end(1)`; the command's expected refusals
  return their status from `_run` and never get there; mode `type-error` (a TypeError with the
  blocked finalizer: exit 1 within 30 s, the resume as if uninterrupted) and `type-error-plain`
  (no CUDA: Python's traceback and status as before). Modes `window-stall` and `frame-stall`, the
  stall of 2026-11-22 in a window (DESIGN.md, Allocator, "A stall at `deghost`, and the stop's
  cleaning"): the windows the library's own (`shot_pass.sample_windows`, the noise's draw and
  `sampling.window` the stand-in's arithmetic), the step named (`#N`: its Nth call, a frame's
  window at deghost named by its shot) waiting on an event that never completes with its unit
  named at 0.01 s and `waiting.FLOOR` at 1 s, and `model.synchronize` from then on such a wait,
  said on stderr (`POLL`): one SIGTERM, or Ctrl-C twice, sent once at the wait's line, ends the
  process with 143 or 130 within 30 s, its line, no poll on the way out, the job's files and the
  resume as if uninterrupted, at `standard` (window 4:1) and at `deghost` (shot 4's fifth
  frame: `run._sample_frames`); on the code before, all four stayed 30 s after the signal, in a
  second wait (`POLL`). `upscale` sends its signals once, at the first matching line. Ctrl-C and
  SIGTERM are ignored from the line to the exit; a CUDA error in `--compile`'s warm-up is the
  card's, not a CompileError (`seedvr2x/compiling.py`). The image
  server's `command` ends the process the same way once `serve` has returned
  (`apps/imgserver/main.py`'s `_end`), its first SIGTERM still waiting for the pictures running,
  and so does an unexpected exception from `serve` once CUDA was used, logged with its traceback
  first (`tests/test_main.py`; without CUDA it is raised as before). The POSIX-only parts have
  a guard each: `HAS_SIGUSR1` (both apps' `main.py`) for the stacks on SIGUSR1, Windows having
  no such signal; the statuses 130 and 143 (128 plus the signal) are POSIX's, kept on Windows,
  and ffmpeg's end with the parent is PDEATHSIG there and a Job Object on Windows.
- A stop at once that Python swallowed (`stop.never_lost`, around `main`'s run in process and
  owning it; decided on 2026-12-25): a signal's handler runs wherever the main thread's bytecode
  is, a finalizer too, and the exception it raises there ends the finalizer alone, said as
  "Exception ignored in" and lost: natively on 28b19b0 the console's close raised `Terminated`
  in subprocess's `Handle.Close` (a `__del__`), the run went on, met its segment's ffmpeg ended
  by the same close and failed with 1, not 143 (impl-nat-1225, 2026-12-25). Each stop at once a
  handler raises (`_terminated`, `Stop._handle`'s second Ctrl-C, `interrupted`, through
  `stop._at_once`) is remembered; `sys.unraisablehook`, replaced while the run runs
  (`stop._swallowed`, every other exception to the hook before it), takes it back as lost, said
  at debug and not as Python's traceback, and a thread sends its signal again to the main thread
  once it is out of the hook (`stop._again`: `pthread_kill` on POSIX, so that a blocking call
  returns on EINTR; `raise_signal` on Windows), where its handler raises it anew and the watcher
  reads its byte unanswered again: a handler that wrote its ACK and then had its exception
  swallowed answered nothing. A signal handled inside the hook itself is lost there at once, not
  raised (a re-arm by `_thread.interrupt_main` from the hook ran the handler inside it and was
  swallowed again, probed on 2026-12-25). The stop is found as the error swallowed or along its
  `__cause__` and `__context__` (a finalizer's cleanup that raised as the stop unwound it: its
  own error still goes to the hook before, `stop._ours`), never one still propagating, the
  exception handled where the finalizer ran (`sys.exception()` or its chain: a finalizer that
  fails as the stop unwinds has it as context too, and sending it again cut that `finally`
  short); a signal that lands while a stop is
  lost raises that stop as it was asked, whatever handler takes it (a lost second Ctrl-C is no
  first one for a Stop entered since); where the main thread changes a stop's handlers (`Stop`'s
  entry and exit, `terminable`'s) a stop still lost is raised (`stop._boundary`: a lost SIGTERM
  never waits on the default handler `terminable` gives back), the handlers put back even where
  the acquire raises it (`_given_back`), the hook too at `never_lost`'s exit; the signal is sent
  again only where the handler in force is seedvr2x's own (`stop._handles`: `_terminated`,
  `interrupted`, a Stop's), a stop lost under another's (Python's `default_int_handler` in an
  in-process main or with Watch inactive, a caller's) left to the next boundary or main's end:
  such a handler never took the signal and the sending waited for it for ever; and the sending
  holds `stop._lock` from its checks until a handler has taken the signal, `RESEND_WAIT`
  (0.5 s) at the most on every platform, which the main thread takes at each boundary, in
  `again` and at `never_lost`'s exit, its acquire running the signal's handler on POSIX (on
  Windows not known to), so that no signal sent again lands on a handler other than the one
  checked; a signal not taken whose stop was raised meanwhile, or still pending as `never_lost`
  ends, is answered and raises nothing (`_absorb`). (The reviews of 72d4457 and d340a55,
  2026-12-25; a
  user's second SIGTERM landing between a swallow and its signal's byte, about 1 ms, ends the
  process from the watcher with the held main thread's words, its status right: left as is.)
  Main's end is the last net (`main._unlost`, around
  `_run` and `_verify`): a stop still lost, its handler given back so that nothing raised it
  anew, is raised in place of the status or the error that ended the run, the error said at
  debug. `tests/test_stop.py`: DRIVER's mode `swallowed` (a finalizer in Python, in which the
  signals land, inside decode 0) stopped by SIGTERM and by Ctrl-C twice on Linux, by Ctrl-Break
  and Ctrl-C twice natively, each with the stop's line and status, the job's files and the
  resume as `test_stopped_at_once`'s (on the code before, SIGTERM's run ended with 0, Ctrl-C's
  after the unit, Ctrl-Break's with 1 on its ffmpeg, as the native run's close); the console's
  close in a process of its own (`CLOSE_LOST`: `Closing` and `never_lost` around such a
  finalizer, a real WM_CLOSE), its `Terminated` swallowed there and raised anew once out of it,
  not by Closing's own ending 2 s later: in DRIVER's run the close came only once the finalizer
  had ended (natively, 2026-12-25), so its race is held there; in process, the signal sent again
  counted unanswered
  by `Watch` (a stop asked again with the main thread held in C ends the process: the test fails
  with the sending left out), a signal handled inside the hook lost and sent again, and
  `_unlost` raising a stop still lost over a status and over an error; the review's cases, each
  failing on 72d4457's `stop.py`: a stop swallowed as a cleanup error's context, a lost Ctrl-C
  and a Stop entered since, a lost Ctrl-C taken by a Stop's handler, a lost SIGTERM as
  `terminable` ends, the sending held between its checks and its `pthread_kill` while main's end
  runs (the stop raised once, nothing after), and a signal absorbed; and the second review's,
  each failing on d340a55's: a stop lost under `default_int_handler` and under a caller's
  handler, Watch inactive, in a process of its own with a timeout (it hung), raised at main's
  end; a finalizer failing as a stop unwinds, every cleanup step run and the stop propagating;
  a Stop's handlers put back when its end's acquire raises the stop; and a signal pending as
  `never_lost` ends raising nothing. The console's close test
  waits for the helper's file to hold its two words, not for the file alone: natively it was
  read empty between the helper's open and its write.
- A stop at once that needs no main thread (`stop.Watch`, around `main(owns_process=True)`
  alone; DESIGN.md, Allocator, "Out of the stop's reach"): a main thread held in one call in C
  answers no Python handler, so the C handler's byte on `signal.set_wakeup_fd` (a non-blocking
  pipe) is read by a daemon thread, and each Python handler of SIGINT and SIGTERM (`Stop._handle`,
  `_terminated`, `interrupted` for Python's own Ctrl-C) writes an ACK byte (`answered`) into the
  same pipe, so that the unanswered signals are counted in the pipe's own order, no clock. A stop
  at once (SIGTERM; Ctrl-C after a first one unanswered, a Stop asked, or no Stop in force)
  asked while another is unanswered ends the process from the thread: `main._flush` (work
  directories, locks, logging, streams: bounded, 5 s, so a logging lock held by the main thread
  can't hold the stop), one ERROR line (`stopped at once (SIGTERM), asked again before the main
  thread answered the first: it had been held in one call ..., at FILE:LINE in FUNCTION; ...`),
  `os._exit(143 or 130)`, exactly once with `main._end` (`stop.ending`, whichever asks first;
  the other waits for the exit). The same thread samples the main thread's stack once a second
  (the select's timeout, a sampling period and no grace period) and, past its unit's
  `waiting.bound` in one frame and instruction and outside `waiting.wait` (which says its own),
  says the stall's line once per hold (`waiting.held`, the unit read through
  `waiting.unit_of(ident)`). The one guard is `stop.WATCHED` (POSIX's pipe, Windows' socket
  pair, the tests turning it off); off it, off the main thread, or with the
  wakeup descriptor another's, there is no pipe and no thread, said at debug. A process ended
  from the thread leaves the partial segment (a file or a PNG directory) and no cleanup of the
  writers: ffmpeg dies with its parent (PDEATHSIG), a segment command's process group is killed
  (`media/writer.end_commands`, from `main._flush`; `tests/test_segment_cmd.py`), and the
  resume's checks (the writers' partial paths, `resume.leftovers`) are those of a SIGKILL;
  `_unmake` and `_unlock` run one at a time (`main._CLEANING`), the watcher's and main's own.
  `tests/test_stop.py`: DRIVER's mode `held` (the step held in the interpreter's own lock acquired
  twice, through ctypes: no signal ends it and no Python runs) with a unit of 0.01 s and
  `waiting.FLOOR` of 1 s: one SIGTERM ends nothing, two end it with 143 and Ctrl-C three times with
  130 within 30 s, the line, the job's files and the resume as if uninterrupted, for an FFV1 job and
  a PNG one; the stall's line naming the frame and followed by the stacks; mode `wait` (a wait
  polling in the same frame) said by `waiting` alone; the `Watch` class in process, bytes written to
  its pipe (the classification of the stops, the ACK's order, once with `main._end` in both orders,
  the guard, the descriptor and signal handlers given back, a real signal answered by a responsive
  main thread never counted).
- Every thread's stack on SIGUSR1: `command` registers `faulthandler` (all threads, to stderr,
  not chained) in the CLI and the image server; `tests/test_stop.py` sends it inside a slow step,
  the main thread in Python's sleep and in C calls (libc's `usleep`, mode `c-call`): the main
  thread's stack with the step's frame and the other threads', the run ending 0 with every
  segment. SIGUSR1 goes to seedvr2x alone there, never its process group: ffmpeg ends on it.
- A wait on the GPU (`seedvr2x/waiting.py`; DESIGN.md, Allocator, the hang of 2026-11-06), the poll
  `model.synchronize` and `blockswap.Cuda.wait` go through: `core/tests/test_waiting.py` holds it on
  a fake clock whose sleep advances it, nothing sleeping: the line once past 4 times its unit's
  estimate and never under it, the floor of 60 s, nothing said without a unit or an estimate, NVML's
  reading or its absence in the line, the stacks with the process's first such line only (and the
  real `faulthandler` dump to a file), the end of a wait said once it was, a stop raised inside the
  poll (an exception, a real signal's handler) propagating with the wait recorded (`ended`,
  `ended_by`: by the exception's identity, the exception itself not kept, its frames with it), a
  line that fails (a replaced NVML reading that raises, as a research script's did on the GPU) said
  at debug and the wait going on, the waits running seen from another thread (`longest`, `stalled`),
  units per thread, an app's check (`check`, `checking`: a callable the poll calls after each sleep,
  the calling thread's alone, that may raise and so end the wait; the nodes set ComfyUI's Cancel)
  called at each poll and never by a wait done at once, a wait past its bound that an exception
  ended, or a wait inside a release (`releasing`) that one ended whatever its bound and with no
  unit, abandoned per card (`abandoned(index)`, CUDA's numbering; cleared by a release of that
  card whose waits all completed, or by `settle(index)` once the events' queries kept by `wait`,
  `expect` and `pend` (the work the abandoned wait and the rest of the release were waiting for,
  and, recorded by `pend` at the abandon from `Models.queries`, by `Models.release`'s abandoned
  branch and the nodes' lost branch, all that is queued behind it, on the compute and the side
  stream, `Placement.streams`, `Cuda.queries`; none for a failed card) all say finished, asked
  without waiting; the nodes' settle runs the release it then makes, and the synchronize of
  models not kept before their `forget`, inside `waiting.releasing` and ComfyUI's Cancel as the
  check, so that a second Cancel leaves it with the mark kept; never by another wait or card, and
  never on a card `fail` marked, whatever the events say; the queries kept until a release
  completes); `Models.release` sends nothing back while its own card's mark holds
  (`core/tests/test_held.py`, `apps/comfyui/tests/test_release.py`), `cuda_used` and `cuda_failed`,
  and its import making no torch. `Models.enter` ends a change of phase with the poll for the copies
  it queued, so that a stop reaches them, on a card neither abandoned nor failed: `test_held.py`,
  with `run._enter`'s and the calibration's own waits then no-ops and the enter terms
  (`timing.ENTER`) meaning what they meant. `tests/test_memory.py` NVML's activity
  (`memory.activity`) on its stand-in. The CLI names
  each unit in `run._begin` with the calibration's estimate; the image server each step of a picture
  inside its model's lock, the warm-up's longest time of that step its estimate:
  `tests/test_service.py` the estimates and the units named, `tests/test_web.py` /health's `stalled`
  (503, a ready server only, ready again after) and the gauge of the longest wait,
  `tests/test_metrics.py` its family.
- A card a CUDA error failed (`waiting.fail`, `waiting.failed`, `model.marking`,
  `model.unless_abandoned`; the nodes on Windows, 2026-11-07: "Fatal Python error: Aborted" at a
  free, where under cudaMallocAsync a tensor's free reports a pending error inside torch's
  deleter, which aborts: shown alone on the RTX 5090, a device-side assert then a `del`, exit code
  3; torch's own allocator frees silently and the error comes at the next synchronise): a CUDA error
  other than torch's `OutOfMemoryError` (`waiting.cuda_failed`: a "CUDA error: out of memory" a
  kernel met is one) marks its card, abandoned too and never cleared. From then on nothing seedvr2x
  controls frees, closes or waits on that card: each free on an error's way out first asks the card
  (`model.unless_abandoned`: the poll, where a pending error comes back and marks it), since a
  generator's own `finally` runs as the error unwinds through its consumer, before any outer block
  has seen it. Frees inside a forward pass before the error surfaces, ComfyUI's own clean-up and the
  interpreter's exit are not seedvr2x's. A decode's normal end polls the card before its causal
  memory is freed (`model.decode_sliced`); `synchronize` marks an error its event's record or
  query meets; `Models.release` polls before its first free; the environment probe passes such an
  error up uncached (`probe._run`), and the detector's close keeps its model on a failed card and
  waits for the card's work through the poll (`model.synchronize`, never `torch.cuda.synchronize`,
  which holds the main thread in C), so that a stop or the app's check reaches it:
  `core/tests/test_detector_close.py`, on the CPU with torch's CUDA calls replaced, holds a healthy
  close (the event polled, then the memory given back, no blocking wait), a card found failed
  (nothing called, the model kept in `_left`), a CUDA error met by the poll (the card marked, the
  model kept, nothing freed), out of memory and a check that raises (ComfyUI's Cancel: the model
  kept, the exception through, nothing freed); the Cuts node runs the detector, its close
  included, with ComfyUI's Cancel as the waits' check (`apps/comfyui/tests/test_cuts_node.py`).
  `core/tests/test_waiting.py` holds the mark (a wait's error, no bound needed; out of memory and
  other errors unmarked; a completed release leaving it); `tests/test_shot_pass.py` a poll after
  the last write with the memory held, a CUDA error at a poll inside a tile's pass or the
  consumer's, or in the writer, tiled or not, leaving what the decode held and marking the card,
  out of memory freeing as before; `tests/test_clip.py` the decode left open and the frames kept;
  `tests/test_env_probe.py` the probe's. `library_fixtures.no_card_failed` (autouse in the four
  projects) clears the marks before each test. The nodes (`apps/comfyui/tests/test_card_failed.py`):
  the error kept with its frames (`models._failures`), the models held, ComfyUI's cache not emptied,
  the error's first line on the node (`progress.FAILED`), at ERROR in the console and in ComfyUI's
  error with the restart (`words.card_failed`), every later run refused at its start with nothing
  read, a CUDA error at a run's end poll holding models not kept, out of memory freeing as before;
  the Cuts node refused on a failed card and marking one, the first upscale run after it, which
  makes the nodes' machine, refused in an earlier run's words too (`words.Refused`'s `earlier`)
  (`tests/test_cuts_node.py`). The CLI's and the server's CUDA errors still end their process
  (`main.py`, `service.py`).
- A card a wait was abandoned on (`waiting.abandoned`: past its bound, or inside a release, ended
  by an exception; DESIGN.md, Allocator, "A stall at `deghost`, and the stop's cleaning", decided
  on 2026-11-22: on the RTX 5090 under WSL2 a SIGTERM ended a window's stalled wait and the RoPE
  tables' free on the way out polled the same card until a second SIGTERM a minute later): every
  free on an error's way out leaves it as a failed card, neither polling nor freeing
  (`model.unless_abandoned`, named `unless_failed` until then: the mark it reads is
  `waiting.abandoned`, which a failed card carries too; another exception from its own poll frees
  as before unless that poll's wait was past its bound). The sites: `shot_pass.sample_windows`'
  and `still.sampled`'s RoPE tables, `model.encode_sliced`'s and `decode_sliced`'s causal memory
  (through `tiling`'s `closing` of a tile's pass too), `shot_pass._slices`' and `still.decoded`'s
  decode, `clip.upscale`'s and the nodes' `stream.upscale_shot`'s frames cleared and windows
  closed (`clip._merged`, `stream._windows`), the detector's `__exit__` on an exception (the
  model kept, unpolled; `close()` itself as before), `compiling._on_the_device` on an exception
  (nothing waited for or sent away), and the Cuts node's torch cache emptied only on a card not
  abandoned (`nodes.py`, as `models.session`'s end). The Cuts node settles what an
  earlier run left on the card as the upscale nodes do, through the one function they
  share (`models.settle_left`, which `models._session` calls too; DESIGN.md's decision of
  2026-11-22): on a healthy card nothing, no machine made; work still pending refused in
  `words.card_busy`'s words, nothing of the detector's file or the frames read, the node's
  line `progress.STOPPED`; the work finished, the models held given back and the mark
  cleared, said at INFO, and the run made. `tests/test_cuts_node.py` holds it after an
  upscale run a Cancel left past its bound (`test_release.left_wait`) and after the Cuts
  node's own detector wait left past its bound, which refuses the next Cuts run and the
  next upscale run alike until settled, then both run, in either order. What they held goes with the
  process (the command line, the image server) or with the release the nodes complete at the next
  run (`models._settle`, `Models.release`'s `forget`). A card is abandoned only by an exception, so
  the normal path's waits are as they were. `core/tests/test_abandoned.py` holds each site on a
  stand-in poll (a wait on an event that never completes, its unit named, on a clock whose sleep
  raises the stop before the bound or past it, or a CUDA error): past the bound and failed, no poll
  after the stall and what the pass held kept (the RoPE tables cleared once, at the shot's start;
  the untiled decode open, the causal memory of a decode or an encode, untiled and in a tile's pass,
  the traceback's locals), before the bound as before (polled, closed, cleared), and a clip's bits
  the same with the polls stood in; on the code before, its 9 abandoned cases fail.
  `test_detector_close.py` the exit on an abandoned card (nothing called, the model kept), on a
  card answering and at a normal end as before; `test_compile.py` the warm-up's VAE on an
  exception, sent away on a card answering and left on an abandoned one.
- A machine the nodes don't run on (DESIGN.md, Repository and apps, the nodes' registry
  conditions: they refuse by themselves wherever they can't run, before any download): every
  node calls `models.refuse_unsupported` first (Models before `provide`, Cuts, Upscale Image
  and Upscale Video, plan only too), and so does `CudaMachine`; it reads the machine through
  one seam, `models.hardware` (the platform, a ROCm build, torch's version, ComfyUI's device
  type, CUDA, and on a CUDA device its bfloat16, `is_integrated`, name, compute capability and
  torch's build list, `torch.cuda.get_arch_list()`, with the CUDA torch was built with), and
  refuses, in this order, each
  in words of its own and with a line of its own (`progress.NO_SYSTEM` and the rest): a
  system other than Linux and Windows (macOS named), a ROCm build (an AMD card), a torch below
  the library's floor, 2.10 (`models.TORCH_FLOOR`, `words.old_torch`: Comfy Desktop offers 2.9.1,
  whose `randn_like` takes no generator, and choosing 2.10 or later there is the way out; a
  version naming no release taken and said once), ComfyUI's device not CUDA's (the CPU in the
  words of before, an Intel card, any other by its type), no CUDA device, a card whose memory
  is the system's, a card without bfloat16, a torch whose build carries no code that runs on
  the card (the library's `memory.runs_on`, which the command line and the image server ask too,
  below, by NVIDIA's rules as torch's own warning words them:
  a cubin on its major's capabilities from its own on, PTX on any from its own on, an
  arch-specific entry on its own alone, a family-specific one (`f`), cubin or PTX, on its major's
  from its own on;
  `words.no_kernels`, naming the build's CUDA and capabilities (`memory.built_for`,
  `memory.capabilities_said`), the card's, and the way out, torch built for a later, an earlier
  or another CUDA (`memory.cuda_wanted`); a list that names no capability
  taken and said once, as torch takes an empty one): on the RTX 5090, torch 2.12.1+cu126, built
  for 5.0 to 9.0, passed every other check and its first kernel failed with "no kernel image is
  available" (registry-study, 2026-12-15); the words say
  what the machine is and that seedvr2x's nodes run on an NVIDIA card with its own memory,
  on Linux and Windows, and promise nothing of a later version (the build's refusal names the
  build to choose instead). The import never fails: the
  nodes are listed and refuse at their run. torch 2.10.0, the floor, declares
  `_CudaDeviceProperties.is_integrated` (its stubs: its CPU build has no CUDA class to read).
  `tests/test_unsupported.py` holds each case refused by each node before any download, file,
  frame or machine, Hugging Face's cache never made, the order of the cases, `hardware()` on
  the CPU build and on a faked card, and `CudaMachine` through the seam; conftest's autouse
  `a_supported_machine` (`standins.SUPPORTED`) gives every other test a supported machine;
  `tests/test_lines.py` holds the nine lines and `tests/test_words.py` the refusals, and
  `tests/test_unsupported.py` the torch floor the library's own (`core/pyproject.toml`) and the
  build's refusal's words for each way out; `core/tests/test_memory.py` the rule of `runs_on`
  case by case (cu126's list on an RTX 50 card, cu130's on an older one, PTX, the suffixes), the
  build list's capabilities and the way out by them, torch never imported. The
  Cuts node's branch that runs the detector on the CPU where torch finds no CUDA is the
  tests' alone. The reading is made once a process and kept (`models.hardware`; the reading
  itself `read_hardware`): the machine doesn't change while ComfyUI runs. A card
  `waiting.failed` marks is never asked: the check returns, and each node's own refusal of a
  failed card follows as before it. torch's `is_bf16_supported` takes no device and reads the
  current one, so it is asked with ComfyUI's card made current. `tests/test_unsupported.py`
  also holds the reading made once over several runs and a failed card refused in
  `words.card_failed`'s words with the machine never read.
- A machine with no CUDA device, refused by the command line before the model files (decided by
  design on 2026-12-24, as the nodes refuse before any download): `job.check_cuda_device`, called
  by a video's run where it takes the GPU (not a job that only assembles) before `pull.resolve`,
  and by a picture's, asks `memory.no_cuda_device`: the driver's library loaded and asked through
  ctypes, no torch and no context (cuInit, cuDeviceGetCount; `libcuda.so.1`, `nvcuda.dll` on
  Windows), so that `memory.startup` still comes before torch's import; no library, cuInit's
  CUDA_ERROR_NO_DEVICE (`memory.NO_DEVICE`, what CUDA_VISIBLE_DEVICES `-1` gives, and an empty
  value under Linux's driver; natively on Windows an empty value shows the card) or a count of 0
  refused ("no CUDA device (...): seedvr2x runs on an NVIDIA card with CUDA"), any other answer
  left to torch's check after the model files, which stays. `library_fixtures.no_driver_asked`
  and `test_cli_run.stand_in_model` stand the driver in (a device shown); `core/tests/
  test_memory.py` holds the real function on a stand-in library (each answer, both platforms'
  names, no library) and in a process of its own on the hidden card, torch never imported; the
  CLI's `tests/test_cli_run.py` and `tests/test_still_cli.py` the refusal, run and `--plan`, with
  nothing asked of the pull, no header read, no allocator set and no first pass, and a finished
  job asking it nothing (`nothing_asked_of_the_gpu`).
- A card torch's build carries no code for, refused by the command line and the image server
  before the model files, as the nodes refuse it (decided by design on 2026-12-24: on the shipped
  torch, 2.14.1+cu130, built for sm_75 to sm_120 with no PTX, a Pascal or Volta card would pass
  every other check and meet "no kernel image is available" at its first kernel). The card is
  the driver's, read without torch and without a context (`memory.cuda_card`: cuInit,
  cuDeviceGet, the compute capability's two attributes and cuDeviceGetName for CUDA's device 0,
  torch's cuda:0; None, said at debug, where the driver names none), the rule the library's
  (`memory.runs_on`, above), a build list that names no capability taken and said at WARNING.
  The command line: `job.check_cuda_device` asks `torch_build.check` after the device count, so
  only where it is asked (never by a job that takes no GPU), before `pull.resolve`; torch is not
  imported into seedvr2x's process before `memory.startup`, so its build list is a child's
  (`torch_build.read`: `sys.executable -P -c`, the card hidden from it, `CUDA_VISIBLE_DEVICES`
  `-1`, which hides it natively on Windows too, where an empty value showed the RTX 5090
  (impl-nat-1225, 2026-12-25), started with `ends_with_us` and `NEW_GROUP` as ffmpeg is, a
  bound of 300 s), which gives torch's version, its CUDA, its build list and its file; its
  answer kept only where that torch is the distribution's (its version, and its package
  directory the distribution's `torch/`, both resolved: a torch whose files are links, uv's
  `UV_LINK_MODE=symlink`, is checked, another on `sys.path` refused), and cached in
  `torch-build.json` beside the probe's cache
  (`probe.cache_directory`), keyed by torch's distribution read through importlib.metadata
  without importing it (its version, the SHA-256 of its RECORD's text, its location; none
  without RECORD, never cached then), at most `KEPT` (8) torches. Measured on 2026-12-24 (WSL2,
  this machine's disk): the child's torch import 0.9 to 2.2 s, the CLI's venv's CUDA build and
  the floors' CPU build alike, the interpreter's start 0.01 s, the cached answer about 10 ms at
  most (the key alone 8.4 to 10.3 ms on the shipped CUDA build). The driver naming no card, a child failing, timing out or answering of another
  torch, a cache unreadable, damaged (the child again, written over) or unwritable: no refusal,
  said at debug, torch's own checks after the model files deciding. The words name the card, its
  capability, torch's version and CUDA and the torch it needs (`memory.cuda_wanted`: an earlier
  CUDA for an older card), which the app's environment, locked to its torch, doesn't install (nor
  the server's image), no option, no run promised and no later version of seedvr2x. The image
  server: `main.bring_up` asks `service.check_build` before `service.check_files`, torch read in
  its own process (`service.torch_build`, the seam its tests stand in: `get_arch_list`, no CUDA
  call; `memory.startup` came first, in `main._environment`), no child and no cache, refused as a
  `Refusal` in its own words, the start ending with 1. `library_fixtures.no_driver_asked`,
  `test_cli_run.stand_in_model` and the image server's `serving.quiet_driver` stand the driver's
  card in as None (nothing checked); `core/tests/test_memory.py` holds `cuda_card` on a stand-in
  library (the calls in order, each failing, both platforms' names, no library), in a process of
  its own on the hidden card (None, torch never imported) and, `-m gpu`, against torch's reading
  (not yet run on a card); the CLI's `tests/test_torch_build.py` the check and its words, torch
  never imported, the cache (another version, RECORD or location another key, both kept, the
  oldest dropped past `KEPT`, eleven damages each asking the child again and written over, an
  unwritable directory, a torch without RECORD never cached), the child's command and
  environment, a child failing or answering of another torch, a torch of linked files (each file,
  or `torch/` itself) taken and another beside it refused, and the real child on this
  environment's torch; `tests/test_cli_run.py` and `tests/test_still_cli.py` the refusal, run and
  `--plan`, nothing pulled, no header read, no allocator set and no first pass, and a supported
  card's job as before, its card and build asked after the device count and before the pull;
  `tests/test_ends_with_us.py` the child counted among the hooked starts (17) and gone with a
  killed seedvr2x, its control left; the server's `tests/test_service.py` the start refused
  before the pull and the machine, `serve`'s exit 1 and line, a supported card's start as
  before, and the in-process reading of torch.
- The card read on Windows itself (`seedvr2x/memory.py`: `NVML_WINDOWS`, `CUDA_WINDOWS`,
  `_libraries`, `_unread`): NVML through `nvml.dll` (System32, or NVSMI's directory) and the
  driver through `nvcuda.dll`, the probe's too; a reading NVML can't make said at INFO the first
  time a process meets its reason, at debug after. There NVML counts what a process has made
  resident, not what it allocated (the comment at `NVML_WINDOWS`), and a reading takes the smaller
  figure. `core/tests/test_memory.py` holds the names asked in order, the probe's library and the
  INFO line once; `probe.NVML_WINDOWS` is the same tuple. `library_fixtures.no_card_failed` clears
  the reasons said before each test, so that each test's first is at INFO.
- Windows itself taken for a driver that lends (`memory.windows`, `memory.startup`; the nodes'
  first Windows runs, 2026-11-07 and 08): unasked, so that a run is held to the smaller of the
  driver's and NVML's figures, less `HELD_BACK`, and each step keeps its allocator's reserve
  (`peaks.reserve`): planned for a driver that refuses, the nodes' 1080p clip left nothing beside
  cudaMallocAsync's pool, which went past the card in ComfyUI's process (`startup`'s docstring has
  the figures). The expandable segments are never read as on there, torch's Windows build having
  none (`_allocator`), and the nodes' allocator note says what applies on Windows
  (`comfyui/models.py`, `_allocator_note`); without a setting of the user's, the CLI and the
  server run cudaMallocAsync there. `core/tests/test_memory.py` holds the startup on Windows (not
  asked, the warning, the reading held under the pool, a resume's early reading held, the default
  allocator with nothing said of the environment's) and `apps/comfyui/tests/test_machine.py` the
  note on Windows for both allocators. A resume's early reading on Windows is NVML's alone, which
  there counts what is resident: PROVISIONAL, the CLI on Windows being the next baton's.
- A card another program uses under Linux's driver, held as under WSL2 (`memory.share`,
  `memory.Share`, `memory.shared`, `memory.SHARED`, `memory.ALONE`, `memory.held_why`,
  `Reading.shared`; DESIGN.md, Allocator, decided on 2026-11-11, from impl-box-2's desktop on the
  96 GB card): at the start, before torch, on Linux alone (`sys.platform`; WSL2's device and
  Windows go by the lending driver as before), NVML says whether a process other than this one is
  listed on the card (compute or graphics, both lists asked for their count first and again where
  they grew, each process named by `/proc/PID/comm` where it can be read); a display active on it
  is no share and is not asked (decided on 2026-11-12: the 96 GB card, nothing on it and no
  display server running, read one, its text console inferred), a desktop seen by its display
  server's graphics context (unmeasured on Linux's driver); NVML unread, asked twice, is taken for
  shared and said ("maybe, NVML unread", `memory.UNREAD`), the run then held 0.5 GiB under the
  driver's figure, the card's own there, and not WSL2's 3 (`_held_back`). A shared card:
  `memory.startup` holds the run as a lending driver's (torch's own allocator with expandable
  segments by default, the limit, each step's reserve,
  the checks), the hold's warning then the share's line (`shared_line`), the finding at debug; a
  card nothing else uses: a refusing driver's plans, no limit and no check, one INFO line
  (`ALONE`) naming the allocator, torch's own with expandable segments by default there too, in
  cudaMallocAsync's place (DESIGN.md, Allocator, decided on 2026-11-12 and, measured by
  impl-box-4, on 2026-11-13: the 96 GB card's pool refused a 167-latent window's 31.65 GiB piece
  that the segments gave, and its pieces of 20 to 32 GiB at every pin from 10 to 36 blocks
  swapped; the cards emulated from 8 to 48 GB ran every step at or under its plan under the
  segments; the plan matrix unmoved; cudaMallocAsync stays Windows itself's, `memory._default` the
  one place that says so, for the start and a resume's early reading alike, and
  `tests/test_split.py`'s driver sets the platform's default); a driver behind WSL2's device found
  to refuse names the allocator in its line too; the image server sets the segments itself, as
  before, and the nodes take ComfyUI's allocator as it is, a card ComfyUI alone uses planned as
  before. `watched` stays a held run's (decided on 2026-11-13: an unheld run recovers from 3 to 930
  refused 20-MiB mappings a run, every one, no step past its plan).
  A resume's early reading takes the share too (`memory.early`). The plan's held card line, the
  CLI's and a picture's (`still_plan.said`), ends `the card shared: ...` (`held_why`), the CLI's
  refusal of GPU memory says `shared: ...` and keeps the driver's figures (the card's there), and
  the nodes say it in their words (`_allocator_note`, the library's lines left out by
  `_COMMAND_LINE_WORDS`). The same `memory.startup` decides for the image server and the nodes: on
  a Linux desktop their plans are now held plans too, the server's torch limited as the CLI's,
  the nodes' plan alone held (they set no limit in ComfyUI's process). A process of another PID
  namespace (a container's) is likely not listed at all (unmeasured): a container sees no other
  program at all. `Reading.shared` is out of the repr, so the plan matrix's text
  doesn't move. `library_fixtures.no_driver_asked` stands in a card no other program uses
  (`memory.Share()`), the CPU tests' NVML being none, which would read as shared. A GPU test run
  makes the card shared for the commands it starts once its own process has a CUDA context
  (`pytest -m gpu` runs in-process GPU tests before `test_regression.py`), and the references
  under Linux's driver are a card nothing else used: `test_regression.py`'s runs fail a held run
  (`shared_card`), so it runs in a pytest process of its own on Linux, nothing else on the card.
  `core/tests/test_share.py` holds the reading on NVML stood in (a process, compute or graphics,
  both, this process left out, a list grown, a list that keeps growing or fails, a display active
  with no program listed no share and never asked, every way NVML is unread, once and again, no
  CUDA context made), the start (held, its lines whole, the reading, the user's allocator
  standing, NVML unread with 0.5 GiB left, not shared: the segments unheld and the line naming
  the allocator, the user's own standing there too; another platform asking nothing), the early
  reading, WSL2 and Windows asking nothing; `tests/test_memory.py` Windows' early reading planned
  for the pool;
  `test_still_plan.py` a picture's line; the CLI's `tests/test_cli_run.py` a job on a shared card
  and on one alone, and the refusal's words; `tests/test_planner.py` the card line;
  `tests/test_regression_unpinned.py` the regression's guard; the nodes' `tests/test_machine.py`
  their words, NVML unread too.
- The one clock (`seedvr2x/clock.py`): `tests/test_clock.py` holds it on fake monotonic and wall
  readers, nothing sleeping (`Readers`, `Pace`): the ratio of the wall to the run's clock before and
  after its minimum span, steps of the wall told from drift (a few seconds either way, an hour set,
  a VM asleep, a long unit), the band outside which a ratio is not used, and every duration printed
  (time left, the end, `--until`, time spent, the assembly's reading) said in the wall's seconds. A
  span said before the ratio is measured is the wall's own seconds over it, from the readings taken
  at each line logged (`main._sampled`, the handler's filter, tested where `main._logging` installs
  it, with and without `--verbose`); a step of the wall inside a span, or wall seconds outside 0.8
  to 1.25 of the span's own, leave the run's own seconds, said at debug. The autouse fixture
  `one_to_one_clock` (`core/tests/library_fixtures.py`, imported by each directory's `conftest.py`)
  replaces the clock's readers by a frozen pair, so that every other test sees a ratio of 1.0: a
  long session's real drift would leak into their expected durations.
- `tests/test_disk.py` holds the disk a job takes beside its output (`disk.py`): the
  estimate of the masters at 1080p, at 4K and at an odd size, from the segments a resume has
  written, a segment command's unknown and then measured, the room free to a user, and the line
  among `--plan`'s and a run's warning, which never refuses; and the assembly's masters
  (`main._masters`, on `disk.masters`, DESIGN.md, Architecture, What it prints, decided on
  2026-11-24): before any is written the disk line's figure at 1080p and at 4K, a PNG's and a format
  with no figure their raw size, a segment command's job its raw size (`disk.RAW_BYTES`, where
  `disk.masters` gives none), the written ones' bytes a frame once there are some, and what counted
  them, said in the debug line (`main._say_assembly_basis`). Counted at their raw size, an episode's
  plan on the RTX 5090 said 1 h 28 min to join 216.6 GiB; by the figure the same log's rate gives
  about 25 min, for a join that took 17 min 32 s.
- `--compile` is held on the CPU by `tests/test_compile.py` (`seedvr2x/compiling.py`, `peaks.py`'s
  range of shapes) for the library's side and by `test_compile_cli.py` (the compiled
  passes of `seedvr2x/shot_plan.py`'s plan, `planner.py`'s shapes, the job's plan and record)
  for the CLI's: the plan holding a compiled pass to 1.1 times
  its tile's plain peak and to the measured range of shapes (the 1080p frame whole for the decode
  as for the encode, one constant, `COMPILE_ENCODE_WHOLE`), the shapes warmed (the decoder's latent
  in one layout, the DiT's, dense channels last, for the run's decodes and the calibration's: the
  run's own calls, shots of 1 to 64 latents, are compared with the warm-up's), the order of the load
  with fakes (the VAE compiled before the DiT loads, the compile workers shut before its blocks),
  the VAE's exclusion of the causal convolutions from the graph, inductor's deterministic mode kept
  on, the flag recorded and a resume with the other value another job, the cache in the job's own
  directory, and a graph compiled, or tried, after the warm-up said at warning. The recompile limits
  (per code object and for all) are raised past any warm-up and a higher one the process set is
  kept; a limit hit in the warm-up is a refusal naming the way out, with
  `fail_on_recompile_limit_hit` on and `suppress_errors` off while it runs (torch calls them
  incompatible), both as they were afterwards, on the refusal too. A job outside the shapes measured
  (a pin beyond them, an untiled pass pinned on a frame past the 1080p one) is refused, never run
  plain, the refusal naming the pass, its tiles and the shapes, then its advice; a plan with no unit
  made is planned again for the other value of `--compile` without a flag, and units made make it
  another job's settings; inductor's modules count in the environment's comparison only between two
  compiled jobs. The plan's compile line gives the time by the shapes the warm-up compiles (an
  untiled pass is one, never counted by tiles), by kind of job (new, or a resume with the cache
  warm, found so only where the recorded plan is kept as it is: a re-planned resume or a start
  killed while compiling is a new job's figure) and by disk, the line saying only "on a Windows
  drive" and the cache's many small files at debug. A Windows drive is found in
  `/proc/self/mountinfo`, the longest mount point deciding, a 9p mount counting only with
  `aname=drvfs` (the library's `files.on_windows_drive`, which the planner names). Compiled for
  real only on a tiny module, in a subprocess so that no state of inductor stays in the suite
  (two tests, skipped without a C++ compiler); the VAE's compile on a
  GPU is not in the default suite.
- The default output (DESIGN.md, Architecture, What it prints): `tests/test_cli.py` holds
  `TORCH_CPP_LOG_LEVEL` set before torch is imported (seen by a finder at each import, in a
  subprocess) and the user's own value winning, and the early reading of the card in a
  subprocess that must import no torch; `tests/test_model.py` the sampler's progress bars off
  but under `--verbose`, and a download's kept; `tests/test_cli_run.py` the lines saying the date
  or the zone's offset changed, and what a user does nothing with (the conversions' fingerprint,
  the assembly's rate and count) at debug; `tests/test_timing.py` the calibration's working at
  debug and a duration under a second said so, its line saying what it is for;
  `tests/test_assembly.py` and `tests/test_assembled.py` the rehearsal's line saying the same.
  The help texts are `tests/test_cli.py`'s: `--compile`'s with no figure in it (no digit, dB, min
  or px; its four points asserted in words), `--accept-env-change`'s naming both its uses,
  `--segment-cmd`'s the shell of each platform (/bin/sh; cmd.exe on Windows), `--dump-frames`' the
  array it saves and no research script, `--cuts`' level after a frame number marking that shot,
  the other numbers and times after it ignored, and the main help naming `seedvr2x verify`. The
  system memory the plan counts on is said at debug alone
  by `--plan` and by a run, or that none was read, and is not recorded in the manifest
  (`tests/test_cli_run.py`'s `test_the_system_memory_the_plan_counts_on_is_logged_at_debug`).
  The card line leaves the driver's figure where NVML's is the smaller to a debug record beside
  it (`tests/test_planner.py`; `tests/test_cli_run.py`'s
  `test_the_drivers_figure_is_said_under_verbose`).
  The spilling driver's warnings are written out whole in `tests/test_memory.py`
  (`HOLDS_LINE`, `PLAIN_HOLDS_LINE` for torch's own allocator without the segments, which keeps
  the flat 4.5 GiB, then `LENDS_LINE_WSL2` and `LENDS_LINE_WINDOWS`: what seedvr2x does first,
  then why, NVIDIA's setting named by what was measured on each platform, as the nodes say it,
  each line's whole text at debug after it), not built from `memory`'s constants, so that a
  change of wording fails the tests that compare them. `HOLDS_LINE` carries the autouse
  `round_figures` fixture's figures, so `SHIPPED_HOLDS_LINE` is the line with the shipped ones
  (each step planned with a reserve by its own peak), held by
  `test_the_shipped_holds_line_says_the_shipped_figures`,
  and `SHIPPED_PLAIN_HOLDS_LINE` the plain allocator's, held by
  `test_the_plain_allocators_holds_line_keeps_its_4_5_gib`.
- The calibration's measured lengths (`calibration.py`): `tests/test_timing.py`'s
  stand-ins `Steady`, `Heavy` (slow windows, and the first calls costing what the calibration's
  constants say) and `SlowEncode` (slow encodes) give the times, and the tests hold the longer
  window's length by time, never under the attention window's 30 latents or over the job's
  longest, and the warm-up counted as a sample where its first call is small against it, a
  window's only where no block is swapped (DESIGN.md, Memory planner, decided on 2026-12-01: on
  the RTX 5090 with 27 to 36 blocks swapped such a warm-up's first call ran 9 to 15 s over the
  run's rate, and a plan at `maximum` came out 18% long): with `Plan.swapped` a window of the
  warm-up's own length, the job's longest, is timed again after it and taken as the sample, never
  a shorter length by time (decided on 2026-12-02: a token's time grows with the window's tokens,
  0.055 ms from 2 to 30 latents at 1080p and 0.068 to 0.070 at its 167 on the 96 GB card, 10
  blocks swapped, and 30 latents chosen by time priced a 1080p job's windows of 165 and 167
  latents at 203.6 s against 245.2 s run, 17% short, where the warm-up as the sample had been 3%
  long, impl-box-17), one more window of the job's longest, 30 to 100 s, where blocks are swapped
  alone; `_longer_window` stays for a warm-up too short to be the sample, the debug line saying
  why (`test_with_blocks_swapped_the_window_s_warm_up_is_never_its_sample` and its twin for a
  short job; the other kinds' models those of the same job with none swapped). The
  calibration's decodes take the latent in the DiT's layout, `(T', h, w, 16)` dense, whatever the
  encode gave (`Steady` hands on the encode's channel-major view) and a dense one uncopied: a
  compiled decoder's guards read the strides. The frames alone it times for deghost are the
  passage on a job's time at deghost's, above.
- A new file's room reserved on Linux before it is mapped (`seedvr2x/files.reserve`; DESIGN.md,
  Pipeline, per shot, step 3, decided on 2026-12-01), the one implementation for the CLI's kept
  frames and scratch (`media/files.allocate`, whose Windows half stays `_reserve`) and the
  nodes' scratch (`stream.FileScratch`, Windows' branch unchanged): fallocate(2) itself through
  ctypes, `files.fallocate`, the one seam to libc (the descriptor and the size in, its errno
  out); EOPNOTSUPP on a Windows drive under WSL2 alone (drvfs, found by the descriptor's st_dev
  among /proc/self/mountinfo's major:minor, `files.device_on_windows_drive`, parsed as
  `files.on_windows_drive` parses it, which moved from the CLI's planner, the planner's name
  the same object; a device in no line is no Windows drive, said at debug) the size set and
  kept where st_blocks x 512 covers it, else set back to 0; posix_fallocate in
  every other case, no size set before it, its writing said once a process at INFO: a FUSE
  filesystem may make its blocks up from the size (sshfs; design's review of impl-fix-6,
  2026-12-01), where glibc's emulation writes a byte a block; ENOSPC raised at once as
  posix_fallocate's OSError; elsewhere than Linux posix_fallocate. On the RTX 5090's machine
  (2026-12-01, impl-fix-6's script in its scratch) a 512 MiB file on a Windows drive took 17.5 s
  by posix_fallocate and 0.0007 s so, st_blocks counting the 512 MiB either way, Windows' free
  space down by 536,870,912 bytes but once, 537,907,200, after a posix_fallocate; a file of the
  drive's free space plus 1 GiB was refused with ENOSPC by the size set itself, in 0.0004 s,
  nothing left. `core/tests/test_reserve.py` holds it on a stand-in libc, stand-in stat results
  and a stand-in mountinfo (each path and its calls in order, a drvfs mount whose blocks cover
  the size and one whose don't, another filesystem answering EOPNOTSUPP whose blocks cover it
  taking glibc's way, a device of no line, an unreadable mountinfo, the INFO line once, the
  words of a full disk, other errnos, other platforms), the seam's own ESPIPE on a pipe kept
  open, and a real file of the test's directory reserved and mapped;
  `apps/seedvr2x/tests/test_files.py`, `test_runs.py` and `test_scratch.py` replace the seam
  where they replaced `os.posix_fallocate` before, each assertion kept; the nodes'
  `tests/test_stream.py` their scratch's file reserved through it and refused on a full disk.
  The nodes' scratch file a refused reservation leaves goes with the run's directory.
- The writers: `tests/test_writer.py` holds the stale checksums, removed only once the new file
  is safe, and relative names holding `": "` or a leading `-` never taken by ffmpeg for a
  protocol or an option (`media/ffmpeg.argument`), for FFV1 and PNG, and PNG frames written
  and read back under a directory holding `%`, each escaped `%%` for image2's pattern
  (`media/ffmpeg.png_sequence`, which `seedvr2x verify` reads by too: `tests/test_cli_run.py`'s
  `test_png_segments`, a current directory's `%` included where `argument` makes a name
  absolute); `tests/test_segment_cmd.py` the segment command's stop, 5 s between SIGTERM and
  SIGKILL with a line saying so, a second Ctrl-C killing it at once.
- seedvr2x's record on a video (DESIGN.md, The record in each output; `seedvr2x/record.py`'s
  tags): `tests/test_writer.py` holds it as the master's stream tags, gbrp16le and yuv420p10le,
  read back by ffprobe (Matroska writes the names in upper case), the master's packets and
  checksums those written without it; none by default; on the stream `--segment-cmd` reads, and
  carried by an ffmpeg that re-encodes it; none in a PNG directory's frames.
  `tests/test_assembly.py` holds the finished file's record written by the join from the job's
  (`assemble`'s `record`), whatever the segments carry, the first segment's encoder kept
  (`KEPT`), the source's video tags dropped but language and title. The command line's jobs
  (`tests/test_cli_run.py`, `tests/test_cli_segment_cmd.py`) hold each field against the job's
  manifest (`main._job_record`), on the masters, on the finished `.mkv`, on a command's segments,
  the whole record on the finished file of a command writing MP4, which drops stream tags; a
  re-planned resume's segments `replanned`, with the new plan's values; a cut list's SHA-256 or
  the detection's threshold; and none in a PNG job's frames. The tags change the masters' bytes and
  sizes, not their frames, packets or checksums: what compares masters (the milestone-1 regression's
  `tools/compare.py`, the segments' SHA-256 and sizes, each against its own file's record) compares
  frames, or a file with its own record.
- The environment probe (`seedvr2x/probe.py`, DESIGN.md, Repository and apps, "ComfyUI's process is
  not seedvr2x's"): `tests/test_env_probe.py` holds, on the CPU, the fingerprint's parts from
  stand-ins for torch's and NVML's readings (Linux's library, Windows' two names, macOS none), the
  cache directory of each platform, the cache (written, vouching, run again for each part changed
  with the other environment kept, a check added for another layout, a damaged or unreadable file
  ignored and written again, the write atomic, the margin's field kept), each check on the CPU
  device for the three layouts, and a kernel made wrong on purpose per check, refused with its
  facts, the refusal cached and refusing at once on the next run, a kernel that raises a failed
  check and an out-of-memory error uncached; one attention check, "attention sdpa", and no
  flash_attn part in the fingerprint;
  importing the module imports no torch. The
  matrix product's and the attention's tolerances are PROVISIONAL (probe.py); `pytest -m gpu`
  prints every error against its tolerance on CUDA for each layout. The allocator's margin is not
  measured: the cache has the field, null; its reading side is built (`Probed.allocator_margin`,
  carried by an app into `memory.Reading.margin`, which `peaks.reserve` counts where it is
  larger than the rule's share, under the segments and the pool; the nodes do it,
  `apps/comfyui/models.py`), held by
  `test_a_cached_margin_counts_in_the_plan_where_it_is_over_the_rules_share` (under, equal to and
  over the 0.33 share) and, through the plans, by `test_peaks.py`, `test_shot_plan.py`,
  `test_still_plan.py` and the nodes' `test_machine.py`.
- A still picture (DESIGN.md, Still images), on the CPU, in `core/tests/`: `tests/test_picture.py`
  holds `seedvr2x/picture.py` to files it makes, bytes in: every format and mode read (PNG in
  RGB, palette, grey at 1 to 16 bits, 16-bit RGB by TorchCodec's decoder, alpha; JPEG, WebP,
  TIFF, BMP, GIF), values exact and, where an ffmpeg seedvr2x accepts is on `PATH`, ffmpeg's
  decode bit for bit (JPEG and lossy WebP within 3 levels of its bilinear conversion); the
  format told by content (`identify`); the profile, the PNG's colour chunks verbatim and the
  EXIF orientation; an opaque alpha dropped and said; an MPO's first image read and warned of;
  JPEGs one after another (a raw MJPEG stream) refused as frames, found by the markers' walk, an
  EXIF thumbnail no frame; a camera's raw file built on TIFF refused by its markers, read from the
  IFDs' bytes with no pixel decoded (Canon CR2's header, DNGVersion, a first image marked a
  reduced-resolution one, a colour filter array or linear raw photometric interpretation in the
  chain or a SubIFD), on files written by hand there, without a real raw file: which of them
  Pillow opens and which it refuses, a multi-page TIFF whose first page is a preview refused as
  raw and not as pages, one whose reduced-resolution image comes later refused as pages, ordinary
  TIFFs (RGB, grey, LZW, with a profile) still read, a cut or looping file never called raw,
  ORF's and RW2's magic numbers no TIFF; a picture over Pillow's limit and under its refusal said
  in the library's own INFO line, from a header-only PNG, the library touching neither Pillow's
  limit nor the warning filters; every refusal, the commands it gives run. `tests/test_frames.py`
  holds `frames.factor_said` (the upscale factor the apps' plans say beside the sizes, the short
  sides' ratio at two decimals at most: x4.5, x3.54, x2; the nodes' first plan line, the CLI's
  picture read line and video output line: `test_nodes.py`, `test_still_cli.py`,
  `test_cli_run.py`), `frames.short_side` (the `--resolution` that keeps the displayed size) to
  `target_size`,
  and `frames.check_picture_target`: a picture's output is its target cropped to even sides, and
  the plan's bound refuses one under the padding's 17 rows (resolution 17 on a 40x24 picture, a
  28x17 target and a 28x16 output), so the picture is refused first as `TargetTooSmall`, its size
  the output's and its `least` 18 rows, while `check_target` passes the same target for a video,
  whose frames are padded at the target's size and cropped after the decode; the CLI's
  `test_still_cli.py`, the server's `test_web.py` and `test_answers.py` and the nodes'
  `test_nodes.py` hold each caller's refusal in its words, and a video at 17 rows planned.
  `tests/test_png.py` holds `seedvr2x/png.py`: the chunks'
  order and CRCs, the record's tEXt Software and uncompressed iTXt XMP after the colour chunks
  and the profile and before IDAT (read back by Pillow, the Software text by ffprobe, which reads
  no iTXt), the five filters and the adaptive one, 8 and 16 bits, grey and RGB, read back
  by Pillow, torchvision, `picture.read` and ffmpeg, the profile by ffprobe; no eXIf chunk ever,
  and each of the 8 orientations written upright (`picture.upright`, below) read back by Pillow as
  its `exif_transpose` of the same picture with the orientation, no tag, no `displaymatrix` for
  ffprobe. `picture.upright`, an exact permutation per EXIF orientation and a view, is held in
  `tests/test_picture.py` to Pillow's `ImageOps.exif_transpose` for all 8 on a picture whose
  samples all differ, the sides swapped for 5 to 8, turned back by its inverse, 0 and 9 refused.
  `tests/test_webp.py` holds `seedvr2x/webp.py`: the record's XMP chunk, last, flagged in VP8X,
  read from the RIFF chunks by hand and by Pillow; the 8-bit codes of `png.quantised` exact in
  Pillow's decode and ffmpeg's (`rgb24`), grey as three equal planes of the mean, the profile
  carried and no EXIF block written whatever the orientation, the 8 orientations written upright
  and read back by Pillow as its `exif_transpose` of the same picture, the refusals by
  their words (a source stored at 16 bits, cICP, cHRM or gAMA without a profile, a side over
  16,383; an sRGB chunk alone taken, a chunk told by its type), the bytes the same every time
  and the effort constants (`METHOD`, `QUALITY`, measured in the module's comment) pinned,
  `picture.read` giving the pixels back.
  `tests/test_record.py` holds `seedvr2x/record.py`: its XMP packet parsed back by the standard
  library's XML parser (`read_xmp`, which `test_png.py`, `test_webp.py` and `test_still_cli.py`
  read a file's packet with), every field at its place under seedvr2x's namespace, the mark's
  URI in full; the app named in the creator (`seedvr2x`, `seedvr2x-imgserver`); the resolution
  asked and the sample aspect as `N:D`; a video's tags, the same fields prefixed `seedvr2x_`, with
  its window cap, level, compile, `replanned` and cuts (a threshold, or `cuts_sha256`, the hash of
  the plain list's text, its marks in it), and the levels a cut list marks with their counts
  (`marked_levels`, only where it marks any); the bytes the fields' alone; a field out of range
  refused; a model's name that XML can't hold, or a path, written so that it parses, as its file
  name, a Windows path's (split at `\` too) on any platform.
  `tests/test_still.py` holds `seedvr2x/still.py` on `stand_ins.cpu_models`' VAE cast to bfloat16
  and a stand-in DiT: one latent, the two seeds, nothing loaded, the phases in order, tiled
  passes in memory, the correction against the picture, NaN refused. `tests/
  test_still_plan.py` holds `seedvr2x/still_plan.py`, importing no torch: every picture within
  8K and 6000x4000 bounds on cards of 16 to 48 GB given tiles that fit, by `peaks.py` alone; the
  attention windows counted as the DiT's window functions count them, and their most within a
  bound; the floor proved, and what of the DiT a pinned VAE phase keeps lowered for it; the DiT's
  order, int8, SDPA,
  pins, the host's trades and refusal, held readings and each phase's reserve (below); the picture's
  own copies and resize on the GPU (`input_pixels`, a 100 MP input's 1.2 GB in float32 and 0.6 in
  bfloat16, the transform's tensors counted from their sizes, unmeasured): the residents lowered
  where a moment needs it, the refusal naming the largest input that fits, a small input changing
  nothing; the CLI's bound its one picture as stored (`plan`'s `picture`: its own frame, windows
  and pins, a landscape 1080p pinned untiled taken where its plan is untiled, a portrait one
  judged by its own frame, `tiles` taking its target alone), the server's every picture in either
  orientation, unchanged without it. `tests/test_peaks.py`
  holds the colour correction's term by its frames, a video's `SLICE` unchanged.
  `still_plan.said`'s lines point at the DiT file, the swapped blocks and the tiles by a `say`,
  as a refusal's message does (default `errors.plain`: the pointers left out, no `--` in a line):
  `tests/test_still_plan.py` holds the library's own words naming no option and the command
  line's (`library_fixtures.cli_say`) equal to the lines of before; the CLI's `stills.py` gives
  `planner.option`, the server's `service.py` `reservation.option` (its own `--dit-model` and
  `--swap-blocks`: `tests/test_service.py`).
- The command line's still path (`stills.py`, `main.py`'s branch by content): `tests/
  test_still_cli.py` holds `still.upscale` bit for bit to `shot_pass.py`'s pass over a shot of one
  frame, tiled and corrected, and under `-m gpu` on CUDA with the sharp 7B and the VAE from
  `SEEDVR2X_MODEL_DIR`, untiled at 720p, the plan's own at 1080p, and both passes tiled at 1080p
  pinned to 1728 and 1024 px, the models placed by the plan for one picture in the card's free
  memory less 4 GiB left to the desktop (the smaller of the driver's and NVML's readings), each
  case after a pass of the library's own, as `test_clip_cli.py`'s GPU cases; a picture
  told by its content whatever its name, a video named `.png` sent to the video path; every option
  of the parser taken or refused on a still (a new one unclassified fails), each refusal; `-o`'s
  rules and a write that fails leaving nothing; `--plan` alone saying the plan, loading and writing
  nothing, and hashing no model file for the record; seedvr2x's record read
  back from each file, PNG and WebP, upright or turned (the app and version, the mark, the source's
  size as stored and the output's as written, the resolution asked and the sample aspect, 48 and
  49 giving the same size, the model files by name and SHA-256, hashed by their load
  alone, no file read whole before it, the seed, the colour correction, the tiles of the pass, the
  attention kernel: the constant "sdpa"), written out
  in the test; runs on the stand-ins whose file is `png.write` of `still.upscale` with its record
  byte for byte, at 16 and 8 bits (`--format png8`), grey, the
  profile kept, an opaque alpha dropped and its line reaching the user; every picture written
  upright, in PNG and in WebP, the 8 orientations of a source (an eXIf chunk put in the stand-in's
  file by the test) giving the output of the same picture stored upright turned by
  `picture.upright`, the file `png.write` or `webp.write` of the turned `still.upscale` byte for
  byte, no eXIf or EXIF chunk and no tag in Pillow, the read line saying the source's
  orientation and the result line `, turned upright from its orientation N` (nothing at 1) with
  the written size, sides swapped for 5 to 8; `-o x.webp`
  (any case) whose file is `webp.write` of `still.upscale` byte for byte, `--format` refused with
  it, a source stored at 16 bits or with cICP and no profile refused naming `.png` before the card
  is read and taken for a `.png`, the profile carried, grey as equal planes, a
  video with `-o x.webp` refused; no
  ffmpeg on `PATH`; and the video path's refusals: `-o x.png`, `png8`, `--plan` alone, and image
  formats ffprobe reads that seedvr2x doesn't as pictures (JPEG XL, AVIF and HEIC by their
  demuxer or major brand, a video listing a sequence brand among its compatible ones kept;
  files made by ffmpeg where its build can, skipped without); a tile pin covering the picture's
  own padded frame refused in the video planner's words; a seed out of range refused in a
  picture's words (no shot, no source), the bounds taken; Pillow's size warning replaced by the
  library's line in a run of the `seedvr2x` script (its stderr holding the line, no "decompression
  bomb", no `DecompressionBombWarning`), the filter `main._pillow_size_warning_off` installs once
  for the process, in front of any thread (the library's `warnings.catch_warnings` would not be
  thread-safe); the animated refusal's ffmpeg command, run on a GIF of uneven delays, making a
  file the video path's `declare` accepts (FFV1, bgr0, 10/1), skipped without an ffmpeg seedvr2x
  accepts. A directory of pictures given as input (`main._directory_refused`, design,
  2026-12-24) is told both ways, a still picture a run each and a video's frames joined first
  into one lossless video (`_frames_joined`), with the ffmpeg command only where its file is
  sure to be read as the frames are (`_join_command`: every file a frame numbered in order in
  one pattern of one width with no gap, `_numbered`, all of one kind the video path takes,
  `_frame_kind`, an RGB PNG of 8 or 16 bits with no transparency or a colour JPEG at 4:2:0 or
  4:4:4; FFV1 in Matroska at `FRAMES_RATE`, the full range and centred chroma tagged so that
  JPEG frames keep their codes), the way in words alone anywhere else (grey, alpha, mixed kinds,
  gaps, unnumbered names: the video path refuses grey and alpha, and a glob sorts by name), a
  PNG segment's own directory (`_png_segment`, 000000.png and on) the video's way alone: the
  CLI's `tests/test_cli.py` the words, each case of words alone, and the commands run, the
  frames of a 16-bit PNG segment and of numbered frames read back from the file sample for
  sample, JPEG frames at 4:2:0 and 4:4:4 read back by the video path within 3 of 255 levels of
  the still path's reading of each (2.35 at most, ffmpeg n9.0.2), and the file's YCbCr planes as
  ffmpeg decodes them each JPEG's own, byte for byte (under n9.0.2 and master). The video's
  `--format`, `--quality`, `--min-segment` and `--resolution` have no parser default, applied
  after the branch (`main._video_arguments`; the help says 1080, a picture takes it in
  `stills.py`), and `tests/test_cli_run.py` holds a video job's record unchanged, its settings
  recording 1080 with and without the option. The size line (`job.default_smaller`: the
  default makes the output smaller than the source, naming the `--resolution` that keeps its size,
  by the displayed short side) is held for a picture, with `--plan`, with a sample aspect, with a
  size given (nothing more) and where the output is not smaller (nothing), and for a video in the
  run and in `--plan`, a source made larger than 1080 there, with a sample aspect too.
- One picture's figures on the RTX 5090 (DESIGN.md, Still images, decided on 2026-11-03):
  `tests/test_still_measured.py` (`core/tests/`) holds every one-frame VAE pass, colour correction
  and copies measured on that card that day under `peaks.picture_encode_peak`,
  `peaks.picture_decode_peak`, `peaks.colour_one_frame` and `still_plan.copies_peak`, each
  prediction at or over its measure and near it, the untiled 4K encode and decode among them
  (`test_the_4k_untiled_passes_are_within_a_tenth_of_a_gib_over_their_measure`); `tests/
  test_peaks.py` the one-frame ratios by tile side, the untiled ratios by the frame they were
  measured on (`ONE_FRAME_UNTILED_1080P` and `_4K`, a frame between the two taking the smaller
  of the 1080p ratio and a capped 4K one, never falling as the frame grows:
  `test_one_frame_untiled_between_the_two_measured_frames_never_falls_as_the_frame_grows`), the
  video slice's own figure past what one frame was measured on (an untiled pass over a larger
  frame than `ONE_FRAME_UNTILED_MEASURED`, a tile past 2048 px), and a video's figures unmoved;
  `tests/test_still_plan.py`
  the plan choosing no untiled pass past the frame measured (`still_plan._untiled_measured`, 4K
  for both passes now), a pin taking one there at the slice's figure, and a landscape 1080p
  picture pinned untiled taken where its own plan is untiled (the padded 1080p and 1440p
  frames within 4K), the refusal shown on a 4K bound; `tests/test_still_plan.py` the copies'
  measured rule (`still_plan.RESIZE`, cuBLAS's workspace held) and what a phase takes for a
  reservation (`still_plan.Peak`, `bound_peaks`, `picture_peaks`, a picture's passes within a
  `budget`). That patch moved no video plan: the plan matrix's 5,480 cases were main's byte for byte
  (5,120 since the tests' numz modes retired, 2026-11-04; since 2026-11-05 in the repository, core's
  `tools/plan_matrix.py`'s 4,760 and the CLI's `tools/plan_lines.py`'s 360 checks of a record:
  4,760 + 360 = 5,120, the counts still). The patches of 2026-11-06 (the lean attention, the
  reserve by the step, the floor's rungs) move plans on purpose, each commit listing what the
  diff of the two matrices moved.
- A picture's refusals carry their kind, their reason and their way out apart (`errors.Refusal`'s
  `kind`, `reason`, `way`; `picture.KINDS`, and `frames.check_target`'s `too-small`), so that the
  image server words its own way out with no file name and no command (DESIGN.md, The image
  server, Errors): `tests/test_picture.py` holds each refusal's message word for word, its reason
  free of the file's name, of `ffmpeg` and of options, and every kind raised; `tests/test_frames.py`
  `too-small`'s.
- The image server (DESIGN.md, The image server), on the CPU in its own venv, from
  `apps/imgserver/`: `tests/serving.py` puts a stand-in machine in `service.Card`'s place (the
  card's figures chosen, the stand-in models: `cpu_models`' VAE in bfloat16 and the DiT of
  arithmetic of `core/tests/test_still.py`, failures put in on purpose) and runs the server over
  a real socket on 127.0.0.1 (`main.launch`, `bring_up`, `shut`: `main.serve` less its signals,
  which the main thread alone takes); `tests/test_web.py` every endpoint, header, status and
  state, the limits before a body is read, the deadlines, a picture's bytes those the library
  makes of it with the same seed and tiles; `tests/test_service.py` the steps under a lock per
  model, one picture in the DiT while another is in the VAE, each with its bits alone, the
  reservation held again when idle, the warm-up in both orientations, the start refused;
  `tests/test_stop.py` the stop in process and by SIGTERM in a process of its own;
  `tests/test_reservation.py`, `test_admission.py`, `test_answers.py`, `test_metrics.py` (read back
  by prometheus_client's parser, a dependency of the tests alone), `test_main.py`, `test_names.py`
  and `test_lock.py` the parts alone. The library's three steps (`still.encoded`, `sampled`,
  `decoded`) are held to `still.upscale` by the CLI's `tests/test_still_cli.py`, through `upscale`,
  which composes them. The start's search remembers the tiles' figures while it runs
  (`peaks.tiles_remembered`, `reservation.make`): `core/tests/test_peaks.py` holds every tiled pass
  over 1080p's, 4K's and an odd frame's padding the same inside it, the memo the search's alone
  (gone at its end, a raise included, the outer one serving a nested search, a figure set between
  two searches read by the second), and `tests/test_reservation.py` a start's plan, reservation and
  refusal the same with it and without (`_make`), its floor proofs made again.
- The library's callbacks for a caller's bar, text and Cancel (`core/tests/test_progress_hooks.py`),
  all observing only: `tiling.TileStep` told by a tiled encode and decode (0 before the first
  tile, then each; a decode tells every tile before its first slice), through `shot_pass`,
  `clip.upscale`'s `tile` and `still.encoded` and `decoded`, the bits of a tiled picture and clip
  those of the same call without it, an untiled pass telling none, a tile raising a
  `BaseException` stopping the pass with nothing alive; `blockswap.read`'s `progress` (the bytes of
  the file read, in order, ending at its size, hashing or not, the tensors equal to a read
  without); `pull.fetch`'s `progress` through the progress bar class `hf_hub_download` is given
  (huggingface_hub 1.33.0 and 2.4.0's, read in their sources): a plain download's one bar with its
  chunks and a resume's negative step, a Xet download's two bars with the keywords the reporter
  gives them and no `update_transfer`, the most either counted told in order to the file's size,
  0 told for every file before the first begins, none passed to the library without a callback,
  and a huggingface_hub without `tqdm_class` (before 1.1: 0.34 to 0.36, and 1.0) downloading as
  before with a warning;
  `detector.probabilities`' `progress` per batch with the same probabilities.
- The ComfyUI nodes (DESIGN.md, Repository and apps), on the CPU in the CLI's environment, from
  `apps/comfyui/`: `tests/comfy_stand_in/` writes ComfyUI's few modules from the reading of
  v0.44.0, no ComfyUI code (ComfyUI is GPL-3.0, so what the nodes follow of its decode, Crop
  Video's rectangle and the rotation, and the stand-ins are written from a description of its
  behaviour, never from its code; `comfy.model_management`: `current_loaded_models` of weak
  references, `load_models_gpu`, `free_memory` in ComfyUI's order and partial, `unload_all_models`,
  Cancel as a flag that raises a `BaseException`, torch's cache that a partial unload fills and
  `soft_empty_cache` empties; `comfy.model_patcher`; `comfy.utils`' ProgressBar, recording;
  `comfy_api.latest`: `io`'s types, `Schema`, `ComfyNode`, `NodeOutput`, `Hidden` and
  `ComfyExtension`, `comfy_api.v0_0_2` giving latest's objects, as ComfyUI 0.45.4 and 0.48.2 do
  (read at run time, `tests/test_plans.py` holding the nodes' import to the numbered version),
  with the executor's run of a node on a clone of its class that holds the
  hidden values; `server`'s `send_progress_text`, recording), and `tests/standins.py`
  the machine on the CPU (`models.Machine`: the card is the stand-in manager's, the models those
  of `core/tests/test_still.py` with place and release recorded) and ComfyUI's other models on the
  stand-in card. `tests/test_console.py` holds the console's prefix (`console.py`): the nodes', the
  library's and the vendored code's lines prefixed through a root handler of the message alone, as
  ComfyUI's, each line of a message of several, a traceback after its line, the root handlers' and
  the loggers' levels kept, other loggers' lines untouched, the handler installed once and the
  loggers still propagating (pytest 9 captures the records of a logger that propagates no more on
  that logger too, which a copy re-sent to the root would have doubled), `console.say`'s text a
  line a record, each with its level under a formatter of ComfyUI's form ("[INFO] " then the
  message), each holding the whole text (`seedvr2x_text`, which `standins.Said` and `texts`
  read it whole by) and naming its caller, the library's checks of the model files out of a
  console at INFO and at DEBUG under a handler at DEBUG, out of a root at INFO under a root handler
  at INFO and at NOTSET, and with the root at DEBUG shown prefixed at DEBUG by a handler at NOTSET
  and not by one at INFO, its warnings and other loggers' INFO kept, and, in a process of its own
  started as ComfyUI starts, the nodes' import line prefixed
  and a check of a model file not shown; `conftest.py`'s autouse `records_are_one_line` fails any
  test of the nodes' in which a record of `seedvr2x` or `seedvr2x_comfyui` at INFO or above holds a
  newline (the loggers held to INFO for it; a traceback, the record's exc_info, aside).
  `tests/test_registration.py` holds the one patcher (its model's class named `seedvr2x` for
  ComfyUI's "Requested to load seedvr2x", its sizes, strong
  references, Unload models and POST /free dropping the weights, the next run loading again,
  keep in RAM off, `--disable-smart-memory`); `tests/test_room.py` the room (the plan made for the
  card without ComfyUI's models and less the room left to the rest of the card: the larger of
  ComfyUI's reserve (`extra_reserved_memory`, read at each run; the stand-in's `EXTRA_RESERVED` is 0
  unless a test sets it, so that the other tests' figures stay theirs) and seedvr2x's own least on a
  held run (`Reading.left`, `HELD_BACK`, or `HELD_BACK_UNREAD` where the card's figure is unread),
  one need and not their sum (DESIGN.md, Allocator, Windows itself; `models.room_beyond`,
  `with_comfy_gone`): a reserve under the least giving the least, over it the reserve, equal the
  reserve, on a held run (`test_room.py`, `test_machine.py`), the reserve alone where the run is
  not held, torch's own allocator without the segments keeping its flat `RESERVE` on top; the
  room asked of ComfyUI beside the plan's need once, in `asked`, `wanted` and the check after it (a
  card with exactly the need and the room is not asked, a byte less is), the plan's line naming
  the figure asked whole (`plans.Room.wanted`: the need, the reserve beyond seedvr2x's least, the
  driver's free memory over NVML's, the margin); a reserve over the free memory counting 0; the card
  line naming the room once and what set it, ComfyUI's reserve (equal
  figures included) or seedvr2x's least on this driver, and no room part where there is none),
  `free_memory` asked for the plan's largest phase plus
  `ASK_MARGIN` (a partial unload's buffer) and only when the card has less than the phase alone,
  never more, seedvr2x's registration kept, a card still short of the phase refused, the
  library's command-line allocator and limit warnings, its driver that lends (`memory.LENDS`) and
  WSL2's driver that didn't answer, taken for one that lends (`memory.UNANSWERED`), left out of
  ComfyUI's console for the nodes' own lines, once: `tests/test_machine.py`);
  `tests/test_release.py`
  the card freed at the end, on Cancel between steps and on an error, and `strays` finding
  nothing on the real `Models.place` and `release` over test_held's toy models, and the models
  of a run not kept gone while the exception that ended it is held (the frames cleared, a
  refusal raised from the library's error included), with what they keep on the device (the
  RoPE's cache, `model.forget`); `tests/test_nodes.py` each picture of a batch and a clip equal
  bit for bit to `still.upscale` and `clip.upscale`, the batch's output allocated once and
  counted in the plan's `process`, the alpha rule, the plan said whole in the console (never on
  the node, which shows "planning…" and its progress) with what each auto became and the host
  memory beside the host's, a refusal's one line on the node and its text once at
  WARNING in the console, the run's frames and time in the console ("21 frames upscaled in 4 s"),
  colour correction and seed, the probe, a clip of 1, 2 and 3 shots equal bit for bit to
  `clip.upscale` of each shot one after the other (each seeded by its first frame, its frames
  written into the clip's one output array, no window across a cut, the plan made once and said
  shot by shot, the bar over all the shots), a cut list for other frames refused, a clip the host
  can't hold refused before a model loads with the command line's stream its first way out, a
  seed some shot would seed past 2**32 (the seed plus the last shot's first frame and the
  encode's offset) refused before a model loads, the seed used named and the one given where it
  was folded (the nodes take any whole number, a generation's 64-bit seed or a negative one a
  link gives, which ComfyUI never checks against a widget's range: folded into 0 to `SEED_MAX`
  modulo `plans.SEEDS` by `Settings.of`, `given_seed` the integer given; the widget runs from 0
  to 0xffffffffffffffff as ComfyUI's own seeds do; the plan's seed line says both; a folded run
  equal bit for bit to the run of the seed used, a picture and a clip; the command line keeps its
  refusal), a picture at resolution 17 refused and a clip
  at 17 planned, four channels with an opaque alpha a view of the same memory and not a copy,
  the input said in the plan's RAM line and out of the comparison, and the INFO line naming the
  command line (it streams the clip, so a clip of any length fits, and resumes) said once at import
  and never by a run; a clip at enhanced and maximum equal to `clip.upscale` at the
  level shot by shot (the shot of 2 frames with one run of its two), an unwired cut list one shot
  equal to `clip.upscale` of the whole clip with its INFO line once, a level that is no option
  refused at the node's start, the runs writing into the one output array, the bar over the
  runs' units moving forward and ending full, a Cancel between runs (`test_release.py`) freeing
  the card with no later run made; a clip at deghost equal to `clip.upscale` at the level shot by
  shot (a shot of one frame among them), its plan a frame's whatever the shots' lengths and its
  lines (each frame upscaled on its own, the window length none, the quality line), a Window
  Length linked at the level refused before anything loads or is planned (no planning session,
  no plan said, after a run that kept its models), plan only too, and a Cancel between
  frames (`test_release.py`) freeing the card with no later frame made;
  `apps/comfyui/tests/test_progress.py` what the nodes show
  (`progress.py`) on a fake clock and the stand-in bar and text box: the bar the upscale's
  expected time (each tile, window and decode tile of every run of every shot, or picture, by its
  size, a run being a pass over the shot from its first frame with its own windows and tiles; at
  deghost a shot one pass of a frame's units made once a frame, `Pass.alone`, a clip of 100,000
  frames holding one frame's units a shot, the sums kept as the units are made, its first rates
  `progress.ALONE`, a picture's; a
  kind's cost the card's figure until its first unit is made, then the run's own, the rest spread
  again over what remains, monotone, full at the last unit only, an untiled decode moving it by
  its frames written), the status of each form, two lines with no name, the first where the run
  is and what it does ("shot 2/4 · tile 3/6 · encoding", "shot 2/4 · window 2/3 · upscaling",
  "run 3/4 · window 2/3 · upscaling" (a run part at enhanced and maximum only, a shot part for a
  clip of several shots only), "shot 2/4 · frame 12/118 · decoding" (a frame part at deghost
  only, a frame's decode one frame, with no frames part), "shot 2/4 · frames 60/118 · decoding",
  "picture 3/8 · tile 2/4 ·
  decoding", "decoding" for one picture), the second its time ("1 min elapsed · estimating time
  left", and "~3 min left" only once a window is measured); "480 frames in 4 min 32 s" at the end,
  one line with no plan before it; the box replaced and not appended to), the previews (one
  a decode slice or a picture, the newest frame, ComfyUI's preview size, a smaller frame at its
  own), the download and the reading on one bar of a constant total with their lines, Cancel as
  the real hook raises it (the stand-in bar clears the flag and raises) honoured on the node's
  thread and, from another thread, left pending under the flag's lock with the bar and text
  untouched, the Cuts node's scan, and the nodes' runs over the stand-in models with 4 tiles to
  each VAE pass: the bits the library's, the bar, text and previews through the tiles (at
  maximum too, each preview a frame the output then holds, the slice's newest that its run keeps;
  at deghost each frame's tiles in turn, one preview a frame),
  Cancel after a tile freeing the card, the load told on a bar of its own before the upscale's
  (Cancel between runs is `test_release.py`'s, on the run's text); the time said between events
  (`Progress.running`, `Ticker`: a daemon thread, joined at the end with no time cap (it ends at
  once at the stop, its sends never block), on Cancel and on an error,
  its pause cued by the test and its clock the progress's own: the text the events' own with the
  time moved on, nothing before the first event or after the end, the bar never touched, no
  thread alive after a run that ended, was cancelled or failed, a text that can't be sent ending
  the thread and not the run; `conftest.py`'s autouse `no_ticks` keeps it from ticking in the
  other tests, whose runs are slower than its second); `tests/test_stall.py` a wait on the GPU
  that lasts, on the nodes (an event that never completes, `waiting.wait(lambda: False, ...)` on a
  fake wait clock):
  each event naming the next unit with its estimate once a unit of its kind is measured and none
  before, the second line "GPU not answering for 3 min" (whole minutes) under the first, kept,
  and ComfyUI's console the
  library's own line with the way out (restart ComfyUI), the line normal again when it ends, Cancel
  leaving it at a poll, torch's cache not
  emptied and models not kept held rather than dropped after it (Unload models too), `running`
  giving the check and the unit back, and every later run refused at its start, nothing read or
  placed, in the words of a card still busy (`words.card_busy`) while the work the wait was for is
  pending, asked without waiting (`models._settle`); the release after a run an exception ended
  (Cancel or an error) run inside ComfyUI's interrupt as the check, the node's line
  `progress.FREEING` meanwhile (its sentence, `FREEING_SAID`, at INFO in the console), a
  second Cancel leaving it with the card marked whatever the bound, torch's cache not emptied and
  the next run refused while the work is pending, `progress.STOPPED` after it (`STOPPED_SAID` at
  WARNING, and the refused run's line the same), and the next run's
  start completing the release once the work has finished (the models held freed, the mark
  cleared, said at INFO, the run made, nothing read again; a pending side stream's work, the one
  a later wait of the release would have covered, counted; models not kept let go; a mark a CUDA
  error put never cleared; the query never waiting; a wait of the run itself past its bound and
  left by Cancel, whose later work on either stream (`waiting.pend`) keeps the next run refused
  until all of it is done, then the models not kept synchronized in the poll before `forget`, and
  a Cancel during that release leaving the mark kept: `tests/test_release.py`), models not kept
  waiting for the device in the poll first (`model.synchronize`) under the same text and second
  Cancel, a healthy release putting the text back (none said before: cleared) and marking nothing,
  and one after a normal end with no check and no text, and a Cancel past the bound in a frame's
  window at deghost (the third frame's) with no poll or RoPE tables' free made on the way out
  (`model.unless_abandoned`), the models held, the next run refused while the wait's work is
  pending and settled once it has finished, its frames made; `tests/test_cuts_node.py` seedvr2x
  Cuts (on a temporary HF_HOME, an autouse fixture, `hugging_faces_cache`, offline: none reads the
  process's own Hugging Face cache, which natively on Windows was one WSL had written, its links
  unreadable there) over the untrained detector's weights and scripted probabilities (the cut list,
  and the console's text of the cuts with their probabilities and the possible cuts, without a lead;
  the node's line "scanning 64/120 frames",
  "2 shots · 1 possible cut below 0.30"; no text output; no mode and no folder input, the
  models handle required and refused if it is none (naming the node), the threshold, the file the
  handle's folder's alone where a folder is given (the user, 2026-11-08: a folder is the choice of
  no cache and no download), a folder without it, or one it has gone from since Models ran,
  refused in the nodes' words naming the file, the folder and its URL (`words.detector_missing`),
  nothing fetched and the cache not read (`no_cache`), else the cache's fetched by its pin
  (nothing written into a folder), a file the cache lacks (lost since Models ran, or never had)
  fetched with the INFO line before it on Cuts' own bar,
  the detector closed after, the alpha left out, its refusals, its list into
  Upscale Video (`plans.CutList`, the shots and the cut list as a user reads it, a line a cut,
  `Cut #1 - 0:00:01.440 (frame 36)`, timed at the `VIDEO`'s own rate (no frame rate input; the
  rate's float read as the fraction it stands for, `plans.rate_of`: the float of 24000/1001 is
  24000/1001 again), `no cut: the clip is one shot`; which its str()
  gives and json.dumps refuses, so that ComfyUI's Preview as Text (PreviewAny) shows it,
  v0.44.0's order read: JSON, then str(); the output's tooltip saying so; the console keeping
  the probabilities and the possible cuts), its file's refusals worded for seedvr2x
  Models' "model folder" input (unwire it
  for Hugging Face's cache, or wire a folder), sizes with separators);
  `tests/test_models_node.py` seedvr2x Models as the user sees it: the missing files downloaded
  on a bar of the node's own in bytes (one bar of the three downloads, the shot detector's 30.5 MB
  fetched after the DiT's and the VAE's, the total whole from the first, never back, full at the
  end; a detector that can't be had, offline without a folder, said at WARNING and the handle
  given) with its bytes over their time and no
  "seedvr2x" in it ("downloading 3.1/8.9 GB", whole from the first by the pins' sizes, then one
  line, "Sharp 7B int8 · kept in RAM" or
  "· not kept in RAM" by `decide_keeping`; the short label of each DiT file), nothing downloaded
  for the DiT and the VAE with a folder, a file missing from the folder refused at this node (one
  line a file, in the nodes' words naming the "model folder" input; the detector's no part of it),
  a folder with the detector's file using it and one without saying nothing of it (no warning:
  Cuts may not be wired) and asking nothing of the cache, the folder left as it was, a value that is
  no folder refused, quotes, spaces
  and an empty value, a "~" that begins it the home folder (`os.path.expanduser`, HOME and
  USERPROFILE set), the console lines of each file's place and size (`said_where`: in Hugging
  Face's cache with `HF_HOME` named, downloaded into it, or in the model folder; in the order DiT,
  VAE, shot detector; each line
  `[seedvr2x]` once, no `seedvr2x:` of its own), a download refused when offline worded for this
  node, Cancel
  on the node's thread and from the downloader's (left pending, honoured when the download
  returns, no end line), and the upscale node downloading again a file the cache lost since the
  Models node ran, saying so before it downloads (cache mode only: a folder never asks the cache);
  `tests/test_plans.py`
  the DiT files' names, the inputs (the pictures first, then the models, the widgets, then
  Upscale Video's optional `cuts`, then the plan's numbers as optional sockets of seedvr2x's own
  types, no value standing for auto, each type given by its value node alone: Tile, Blocks
  Swapped and Window Length on the planner's grid of tiles, blocks and windows, the whole image
  at once, a window set in frames on the
  model's grid and given in latents, a number off the grid refused queued or linked, a value no
  value node gives refused at the upscale node's start; every input and output with a
  label and a tooltip, none in the library's terms; the colour correction a BOOLEAN, split or
  none, `quality` a combo of the library's four levels (`plans.LEVELS`: standard, enhanced,
  maximum and deghost, with no deband; a level a link gives that is none of them refused in
  their words, `words.level_refused`: `tests/test_nodes.py`) on Upscale Video alone, its
  tooltip's
  points (among them the pulse at standard, one frame in four closer to the original than the
  three before it and looking sharper, the measure and the eye said apart, never "is sharper",
  and maximum's every frame from a run where it is rebuilt closest; nothing said of enhanced's,
  unmeasured; deghost's: each frame redrawn on its own so that fast scenes don't ghost, about
  twice standard's time, fine details that stay still changing from frame to frame, for
  animation once a short clip at maximum still ghosts, no eyes having judged it on live action,
  where its measures are mixed, no figure
  DESIGN.md lacks and no deband) and the plan's quality line (the level and its runs, a short
  shot's missing runs not counted), the seed's fixed control; the Models node's model, folder (an
  optional input: no default, no widget) and RAM tooltips; a value the
  prompt holds or a link gives refused in the nodes' words at queue time and at the node's
  start, an unwired one not given), the settings' pins
  reaching the plan exactly, the text's lines, the V3 registration (the entrypoint, the seven
  ids, names, inputs, outputs and hidden id), `nodes.py` the one user of `comfy_api`;
  `tests/test_keeping.py` keep in RAM auto/on/off against ComfyUI's cap (its MAX_PINNED_MEMORY
  or its rule), what is said, the first file's memory freed before the second is pinned,
  Unload models under a cached Models output said once, the Models node reading nothing;
  `tests/test_plans.py` also plan only's tooltip (the weights not read into memory, the files
  found by seedvr2x Models, read by the node after its plan, the nodes on the node's own output,
  images or video, skipped) and Models' description (it finds and fetches the files; the upscale
  nodes and Cuts read them);
  `tests/test_plan_only.py` the plan alone (the headers read and nothing loaded, registered or
  freed, an execution blocker for the pictures and nothing else, the plan in the console and the
  node's "plan: window 17 frames · decode whole · encode whole" over "whole plan in the
  console", at deghost "plan: each frame alone · decode whole · encode whole");
  `tests/test_lines.py` every text the nodes can send (the table of states: each
  upscale node's steps, end, "planning…", the files, the scan, plan only, the Cuts node, the
  card's states, a wait that lasts, a refusal's `Refused.line`) in its exact form with ordinary
  numbers, and with shots 1234/5678, run 4/4, window 123/456, frames 12345/23456, deghost's
  frame 12345/23456, hours left, days
  so far and byte counts of 16 digits: a running node's two lines, the first whole however long
  (never trimmed), the second within 40 characters (the time so far in one whole unit, minutes
  past a minute, hours past 1,000 minutes, days past 1,000 hours: "14 min elapsed · estimating
  time left"), the end, a refusal, the card's states, the Models node's end and the Cuts node's
  lines one line; "planning…" emptied by an error or a Cancel that is no refusal (a refusal shows
  its own line); `conftest.py`'s autouse `texts_are_a_status` fails any test whose node texts
  (the stand-in server's record) hold more than two lines, a second line over 40 characters or
  empty, or name seedvr2x, so that no path is missed; `tests/
  test_words.py` every exception class the nodes define, found in their source, named
  `seedvr2x.<Name>` as ComfyUI's error report builds the name (v0.44.0's `full_type_name`: the
  module, a dot, the qualified name), a refusal a node raises among them, never the nodes'
  folder's path (the traceback's file paths are ComfyUI's own and stay), and `tests/
  test_plans.py` the models handle's repr saying whether a folder was given, never which, and a
  refused node's inputs as the report formats them (`format_value`: str() of each) holding no
  path; every refusal class worded without "--", and the library's real refusals (a
  damaged or unpinned file in a cache and in a directory written there, the plan with tiny
  figures, the target check) worded with the way out; the four kinds of a plan (memory, host,
  input, pin) worded from their facts and never by the library's sentence, in none of the library's
  terms, with the value node and the socket that take the number that fits, and a clip's host
  refusal naming first the command line's one feature that fixes it (it streams the clip from its
  source file to lossless files shot by shot, never holding it whole, so a clip of any length
  fits; no RAM figure promised), then the nodes' own ways, and no "film" in it (the user,
  2026-11-08: none in the nodes' texts, tooltips and README, `tests/test_plans.py`);
  `tests/test_machine.py` the driver that lends said once at INFO, what seedvr2x does first and then
  why, NVIDIA's "CUDA - Sysmem Fallback Policy" named by what was measured on each platform (on
  Windows even at "Prefer No Sysmem Fallback", under WSL2 whatever it says), the reading shifted by
  ComfyUI's models, torch's
  allocator setting given to `memory.startup` and the
  environment left as it was; `tests/test_process_state.py` torch's memory fraction never set
  and the global random generators as they were after a run; `tests/test_room.py` also the card
  read again after torch's cache is emptied; `tests/test_workflows.py` the two example workflows
  (`workflows/picture.json`, `clip.json`, ComfyUI's UI format): each parses, every node seedvr2x's
  or a stock one of a table read from v0.44.0, seedvr2x's sockets, outputs and widgets equal to
  their V3 schemas' in count, order and defaults, every optional input unwired but Upscale Video's
  `cuts` (optional, recommended by its tooltip, so the clip example wires it), Cuts with no frame
  rate input (the cut list timed at the video's own rate), each optional socket saved
  hollow (`shape` 7) and no required one, every link
  joining an output to an input of its type, Models wired into the upscale node and no Tuning
  node, no text display (no Preview as Text node, no STRING link, no text output, the counters
  agreeing with the nodes and links), the clip's Cuts between Load Video and Upscale Video, with
  Models wired into it. Smoke in the real ComfyUI, CPU only, by hand: the repository's root linked
  into its `custom_nodes` (its `__init__.py` puts `core/` on the path) and `requirements.txt`'s rows
  installed, then
  `CUDA_VISIBLE_DEVICES= python main.py --cpu
  --quick-test-for-ci` in its environment, which lists the nodes
  among the custom nodes imported with no error, and a script that imports ComfyUI's `nodes`
  as the server does, awaits `init_external_custom_nodes` and checks the seven ids registered from
  the extension with their schemas (`GET_NODE_INFO_V1`) and run on the executor's locked clone.
  Run in the user's seedvr2x instance (ComfyUI 0.45.4 on 2026-12-14, and 0.48.2, the current
  stable, on 2026-12-15; Windows, torch 2.12.1+cu130, its rows already there), both ways the nodes
  are installed: the registry's archive (`comfy node pack`) unpacked as
  `custom_nodes/seedvr2x`, and the whole repository dropped as `custom_nodes/seedvr2x-main`, as
  GitHub's ZIP names it: imported with no error, the seven ids registered, the module keyed by the
  folder's path, the library the folder's own `core/` over the seedvr2x-core installed there.
- The image server's container (DESIGN.md, The image server, The Docker image):
  `apps/imgserver/Dockerfile`, built from the repository's root (`docker build -f
  apps/imgserver/Dockerfile .`), its ignore file `Dockerfile.dockerignore` beside it, and
  `.github/workflows/imgserver-image.yml`, which pushes it to ghcr.io on release tags, its
  metadata step labelling the image's title, description and licences with the Dockerfile's own
  values (docker/metadata-action's labels reach the build as `--label`, which wins over a LABEL
  of the same key: the repository's name, description and "Apache-2.0" alone), the rest the
  action's: `apps/imgserver/tests/test_main.py` holds the three to the Dockerfile's, as text. No
  test builds it: a build downloads torch's CUDA wheels, several GB.
- A resume short of the memory free is held by `tests/test_shot_plan.py` (the shortfall and the
  phase a refusal names, planning importing no torch) and the CLI's `tests/test_planner.py` (a
  recorded shape planned again releasing that part), `tests/test_memory.py` (the early NVML reading,
  off this process's own context), `tests/test_units.py` and `tests/test_timing.py` (each run's
  windows decided, kept or made again, from the layouts the manifest records) and
  `tests/test_cli_run.py`: the refusal naming `--accept-env-change`, the warning given before the
  checks, the re-plan under the flag (`peaks.PER_TOKEN` multiplied, so that the DiT phase refuses at
  the stand-in's size), the segments and latents kept, `--plan` looking and writing nothing. The
  warning's drift sentence, the run's and `--plan`'s (`main._drift`, design, 2026-12-04): said where
  some run's bits move, a packed run's by the plan's own tiles and its window cap, a frame alone's
  by the frames' tiles alone, which runs take which by `run._passes`' one rule
  (`Manifest.takes_frame_tiles`), every run of the job counted, made or not, so that a run already
  made still gives its reason; its reasons each once, a packed run's colour drift first, then "a
  frame encoded in other tiles is drawn a little differently" where a frame alone's encode tile
  changes and "a frame decoded in other tiles differs slightly" where its decode tile does,
  both where both do, the encode's first (a job's first shot, its encode made in the old
  tiles, drifted by its decode tiles alone: RTX 5090, 2026-12-08) (research/docs/frame-tiles.md: a
  frame alone's encode tiles moved its output 40 to 45 dB PSNR-Y from untiled, its decode tiles
  alone 51 to 55, another seed 36 to 38); none where no run's bits move, a frame's plan whose
  frames' tiles are kept: `tests/test_deghost_cli.py` a job at `deghost` resumed with its own tiles
  changed and its frames' kept (no sentence, no blank line), a frame alone's encode tile changed,
  its decode tile alone and both, in the run's warning and in `--plan`'s, and
  `tests/test_levels_cli.py` a job of marked levels with both kinds, the reasons joined (the refusal
  and the plan made again stood in for, as `tests/test_cli_run.py`'s colour case stands in for the
  plan made again); the packed jobs' sentences as before.
- The measured table's thousandths (`seedvr2x/peaks.py`'s `MEASURED`;
  `research/docs/planner-limits.md`'s tables of 2026-10-11 and, for the passes the one-output
  convolution takes, of 2026-10-17): `core/tests/test_peaks.py`'s `THOUSANDTHS` holds the 45 tiles'
  encodes and decodes to the thousandth, and `test_every_decode_is_planned_at_or_over_its_measure`
  every decode entry at or over its measure: the 960-px square's 15.675
  (`test_a_decode_in_960_px_tiles_is_planned_at_or_over_its_measure`, whole frames in bytes on the
  RTX 5090, 2026-11-15) and the two tiles cut off at 720p's rows, 752x832's 11.493 and 752x960's
  12.694, each taken to the thousandth that day; the 16 encodes whose hundredth stands under their
  measure, 4.3 MiB at the most, are held over it by `ENCODE_EXTRA`.
- The DiT's fit on the lean attention (`seedvr2x/peaks.py`: `PER_TOKEN`, `PER_WINDOW`, the int8
  and GGUF terms, `DIT_ATTENTION`; `research/docs/small-cards.md`, The lean attention's peak):
  `core/tests/test_peaks.py` holds the prediction at or over the allocated peak of every window
  of `library_fixtures.LEAN_WINDOWS` (one sampling step at 1080p and 4K padding, blocks swapped
  or not, in bytes, from `research/scripts/hold_probe.py`; `research/scripts/lean_fit.py` refits
  from its files) and near it, SDPA's one fit (one constant, no `attention=`), int8 needing less. A
  refit moves
  the tests that held plans or peaks measured on the plain code. Those that hold a run measured
  there (numz's recipes, the first matrices, the windowed shots in `test_shot_plan.py`,
  `test_peaks.py`, `test_shot_pass.py` and the CLI's `test_planner.py`) take the
  `library_fixtures.plain_fit` fixture, which sets the plain fit back (and the SDPA surcharge)
  and keep their assertions as main had them; the others had their literals updated and the
  boundaries of their scenarios re-picked, the direction of each move checked (a refused case
  planned, a window longer, never the reverse), and nothing loosened. The ledger of the moves
  is in the commit's message, not here.
- The reserve by the step (DESIGN.md, Allocator, Small cards; `seedvr2x/peaks.py`'s `reserve`,
  `dit_working`, `vae_working`, `memory.counted`): a held run no longer takes a flat 4.5 GiB
  off the card's free memory; each step (a DiT window, an encode, a decode) needs its peak over
  the models resident in it (P) plus a reserve of its own, a floor or a share of P (the DiT's
  capped at 4.5 GiB under expandable segments, where its want stops growing), by the run's
  allocator (`memory.SEGMENTS`, torch's own with expandable segments, the default;
  `PLAIN`, without them, and a driver that refuses; `POOL`, cudaMallocAsync), which
  `Reading.allocator` names. `PLAIN` is today's behaviour byte for byte (the flat reserve in
  `memory.counted`, the VAE's room), by construction, and the tests that held it keep their
  literals under it. `core/tests/test_peaks.py` holds the working sets (`dit_working` equal to
  the DiT's peak less what is resident, over 72 parameter sets, `vae_working`), the table of
  floors and shares by phase and allocator, the DiT's cap at 4.5 GiB, the pool
  scan's coverage, `PLAIN`'s zero and refusals, and a probe's margin counted where larger;
  `tests/test_memory.py` `counted` without the flat reserve, the reading naming its allocator
  and a refusing driver `PLAIN`, `hold` taking the plan's reserves by step (a mapping, or the
  flat figure under `PLAIN`) and `check` judging the step about to run (stop and re-hold at each
  side of its reserve; no step, the smallest; one figure, all steps), and the pool's check
  (stopped where the card no longer holds the step, the pool's bytes counted with the card's,
  the driver's figure where the card's was not read: PROVISIONAL, no re-hold); `tests/
  test_shot_plan.py` and `test_still_plan.py` the plans by step (the reserve each `Peaks`
  carries, need equal to peak plus reserve within the budget, the floors on both sides, the
  record's per-phase reserve, a picture's phase room and the copies judged by theirs, the
  reserve a picture's plan hands the limit, `_largest_input` exact to the pixel) and the
  direction of the change: where no reserve passes 4.5 GiB the segments need no more than the
  flat reserve (a window no shorter, blocks swapped no more), and cards `PLAIN` refuses that the
  segments run. The 2.5 GiB reserve and its `tightened` and `instead` fields are retired with
  its advice (`test_a_check_judges_the_step_about_to_run` replaces it). The server's start holds
  torch to each step's reserve and says it (`apps/imgserver/tests/test_service.py`; the
  reservation per phase and `Peak.over` by allocator in `test_reservation.py`, its
  `RESERVED_OVER` slack under `PLAIN` alone) and the nodes' plan text says the spare memory of
  each step (`apps/comfyui/tests/test_machine.py`; ComfyUI's models gone counted by the
  allocator's rule, a refusing driver none). The CLI's budget line is per step
  (`apps/seedvr2x/tests/test_planner.py`). A plan refused under `PLAIN` says where the segments
  would run it
  (`test_a_plan_refused_under_torch_s_own_allocator_says_where_the_segments_would_run_it`). The
  pool's VAE floor (1.25 GiB) is design's open question, not a measure.
- The floor's last rungs (DESIGN.md, Allocator, Small cards, "The floor, last rungs";
  `shot_plan.plan`'s `tail_frames` and `rungs`, `Plan.tail_frames` and `Plan.vae_floor`,
  `peaks.VAE_ROOM_LEAST`, `peaks.TAIL_MEASURED`, `peaks.tail_ratio`, `model.tail_frames`): a clip
  that fits no other way is planned again, in this order: a plan refused for the decode takes the
  decoder's tail a frame at a time, then the tail with the VAE passes' room (their reserve floor)
  lowered to 0.5 GiB, under expandable segments only (where it was measured), elsewhere the tail
  alone; one refused for the encode takes the room alone, never the tail; the refusal of a plan no
  rung helps is the last rung's, saying what it counted; a pin's (`_pass`) says the rungs its figure
  counts beside it ("even with the decoder's tail a frame at a time"), and beside the tile it names
  only those that tile needs (`_rungs_needed`), its facts as before: on the 96 GB card at 4K, 94.26
  GiB free, `--decode-tile 0` named `--decode-tile 2048` "with the decoder's tail a frame at a time,
  the least the plan takes", where the same jobs pinned to 2048 px planned and ran without it
  (impl-box-19, 2026-12-04; `tests/test_shot_plan.py` the tail's and the room's cases, each tile
  named fitting without its rung and needing it, in the library's words and the CLI's, and the CLI's
  `tests/test_planner.py` that refusal in its words). The tail shapes the output of the shots'
  frames decoded together (its frames differ from the plain decoder's at tiles of 512, 576 and 960
  px, the same in every run); of a frame decoded alone it changed no bit where measured (one frame
  untiled on the CPU, 192 in 768-px tiles on the RTX 5090, 2026-12-08; the other sides
  unmeasured), and the plan's line says each where it applies (`planner._rungs_said`'s
  `alone` and `packed`, its defaults the packed job's words; the nodes' `plans._slower`'s
  `alone`: `tests/test_planner.py`, `tests/test_plans.py`). The plan
  records it and a resume takes it as recorded, the key written only when it is on and every other
  plan's record as before; the room is planned again. `core/tests/test_tail_frames.py` holds the
  vendored `Decoder3D.tail_frames` on the CPU against the plain decoder bit for bit, on
  `cpu_models`' VAE in float32 and in bfloat16 (the pipeline's), in the slices `model.latent_slices`
  cuts, the causal memory carried slice to slice and frame to frame, the switch on and off again
  giving today's bits, a VAE without a decoder refused, all with oneDNN's convolutions off (it picks
  its algorithm by tensor shape and by thread count, so a frame's convolution and a slice's can
  differ by an ulp: bfloat16 at the shipped widths did on 8 threads and not on 16; off, both dtypes
  hold at 4, 8 and 16 threads at both widths); the cards' sizes are measured on the GPU
  (`research/scripts/tail_probe.py`, hold_probe.py with the tail switched on), not here.
  `test_peaks.py` holds `tail_ratio` at each measured side and off them, the prediction at or over
  each measure, the ratio taken on the part above the weights, the colour correction's term
  untouched and the least room replacing the VAE floor alone; `test_shot_plan.py` the rungs in order
  over the cards, none taken where the plain plan fits or under `--compile` (a compiled decode with
  the tail is not measured), a compiled job only a rung would fit refused as `CompileRefused`,
  saying that it runs without `--compile` and with which rungs, named as the plan's lines name them
  (its facts `tail_frames` and `vae_floor`; the CLI's words in `test_compile_cli.py`; the image
  server and the nodes compile nothing), one no plain plan fits, or whose compiled plan is refused
  for a pin beyond the shapes and not a pass's memory, refused as before the rungs, a pinned decode
  tile helped too, the DiT's and the host's refusals no help, `PLAIN` and a refusing driver taking
  the tail alone and never the room, the record read back, a resume holding the tail keeping it and
  one without never taking it, the refusal after every rung (`rungs=False` is the plain plan a
  compiled job's refusal is judged by first); `test_shot_pass.py` and `test_clip.py` the switch on
  for the decode alone and off after, a raise included, and untouched by a plan without it; the
  CLI's `test_planner.py` the plan's lines saying the tail and the room and what they cost and
  `test_cli_run.py` a resume run with the tail; the nodes' `test_plans.py` a clip that fits only
  with the rungs said in a user's words. The tests of refusal scenarios the rungs now plan
  (`test_every_plan_fits`, the brute force, the floor) were re-picked or extended, with the plan
  checked to fit by its own needs. The 0.5 GiB floor and the tail's ratios beyond the sides measured
  are PROVISIONAL (peaks.py).
- The plan matrix, in two tools ([Checks](#checks)). Core's `tools/plan_matrix.py`, the
  library's alone: `shot_plan.plan` over a fixed matrix, 4,760 cases today (cards, targets, shots,
  system memory, pins, readings, plans recorded on a larger card planned again on smaller
  ones, as many as the larger card plans) and the peaks' bricks, as text, for each DiT format
  (`--dit`), and `diff` of two such texts. The CLI's `tools/plan_lines.py` (`apps/seedvr2x/`),
  on core's `Matrix` and its hooks: the same text with what the command line does with each plan,
  which core can't import: `planner.said`'s lines (with the smaller DiT files' line, as a new
  job's plan says it; `--without-smaller` leaves it out), `card_detail`, `beyond_measured`,
  `check_recorded` on each recorded case and 360 checks of a record (5,120 cases), `plan_again`
  after a recorded plan refused, `compile_shapes` and `on_windows_drive`. The matrix has no kernel
  dimension; its stride keeps the retired kernel's digit unread so that its cases keep their
  numbers, and some sampled cases are now planned twice. `--without-smaller`'s
  text is the private copies' of before (impl-shotpass's, 2026-11-05) for the four formats, their
  messages on several lines written on one and one path renamed. `tests/test_plan_matrix.py`
  (`core/tests/`) keeps core's running: its `--quick` part for each format, in a process of its
  own, with no crash and no torch imported, each format's text its own, and `diff` on two outputs
  made to differ (a plan moved, a case gone, a brick item moved, the recorded cases numbered
  again and compared by what they are, an output unread or cut short). `tests/test_plan_lines.py`
  (the CLI's) the CLI's: the same, core's text in it unchanged but for the lines that hold a
  refusal, which this half words as the CLI does (a plan's refusal under `PlanError`, its
  message in the CLI's options, its parts `instead` as the option string, `phase` and
  `shortfall`, and the Peaks printed as before, `tightened=None, instead=''` kept where the
  retired fields stood, `Matrix.peaks_text`, so that two runs differ in the plans alone): the
  proof that the CLI's words did not move when the refusals got kinds, core's text printing the
  kind, the library's words and the kind's
  facts; the smaller files' line alone left out by `--without-smaller`, and a check of a record
  compared by what it is.
  The matrix's held readings are `memory.SEGMENTS` (kind 2) and `memory.PLAIN` (kind 3,
  `counted` from `memory.counted`); its cases and their counts did not move.
- Met running the suite from a worktree: `git read-tree -u --reset` empties the `upstream/`
  submodule directories (link them again); `--compile`'s cache on a Windows drive under WSL2
  costs minutes, so compile times are measured with the job on Linux's disk; `--until` takes
  a time of day to the minute, so a test that stops a run inside a shot needs a shot of minutes.

## Comments and documents

- A comment gives the reason for the code it sits on, with the measurement or source behind it:
  a section of `research/docs/`, a numz `file:line` at `4490bd1`, a bug of `research/bugs/`.
  Every figure is measured or sourced. A comment repeating what the code says is noise.
- The docstrings of what other modules use give the units (frames, latent frames, GiB), and for a
  tensor its shape, dtype and range: `(T, H, W, C) float32 in [0, 1]`.
- Prose is in British English, as in `research/` and DESIGN.md. Identifiers keep the spelling of
  the libraries they deal with (`color_range`, as ffmpeg, torch and numz write it).
- The documents speak as the project, never "we", "our" or "ours": seedvr2x's model files, found
  by seedvr2x's research, this repository's files (the user, 2026-11-02).
- No silent fallback: a fallback is logged with its reason. numz's silent ones are among its bugs
  ([cli-flags.md](research/docs/cli-flags.md)).
- Each document has its job: DESIGN.md decides; this file says how to work on the code, and
  records the approaches rejected, and why, as they come; README.md is for users;
  `research/docs/` holds the measurements.

## Commits

- Subject: `seedvr2x: <what changed>[: <why, with the figure>]`, on one line.
- A body only when the subject can't carry it, wrapped at about 90 columns.
- One logical change per commit. A vendoring commit names the upstream commit (`numz 4490bd1`).

## Release

A release's steps, in this order (decided on 2026-12-24):

1. The GPU checks on the final code, before anything is tagged: `pytest -m gpu` in each
   project's directory, `test_regression.py` in a process of its own ([Tests](#tests)).
2. One commit, `seedvr2x: 0.1.0`, the version in the five places that say it: the root's
   `pyproject.toml` (the registry's), `core/pyproject.toml`, `core/seedvr2x/__init__.py` (named in
   every output's record), `apps/seedvr2x/pyproject.toml` and `apps/imgserver/pyproject.toml`; the
   two locks' records of the local projects refreshed by `uv lock` in `apps/seedvr2x/` and
   `apps/imgserver/`, every third-party version as it was.
3. The tag `v0.1.0-rc.1`, which runs the image workflow alone
   (`.github/workflows/imgserver-image.yml`): a pre-release, its image tagged `0.1.0-rc.1` and
   never `latest`. The registry's workflow runs by hand only, so the tag publishes nothing there.
4. The image's build and push to ghcr.io watched to their end: the workflow's first run.
5. The user makes the package `ghcr.io/hekmon/seedvr2x-imgserver` public in GitHub's settings: a
   personal account's first package on GitHub's container registry is private, and the image
   server's README's `docker run` would fail for anyone else.
6. The tag `v0.1.0`: the image again, tagged `0.1.0`, `0.1` and `latest`.
7. The registry's workflow run by hand (`.github/workflows/comfy-registry.yml`): it publishes the
   root's version, 0.1.0, which can't be changed once published, so it comes last.
8. A run of the nodes installed from the registry, in a ComfyUI of the user's.
