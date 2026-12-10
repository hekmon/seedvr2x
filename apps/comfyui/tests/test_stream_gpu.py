"""Upscale Video's streamed pass on the card (DESIGN.md, To measure, "The nodes' VIDEO path on the
GPU"): the node run through the stand-in ComfyUI on the real card and models, a source file written
with PyAV and a cut list of two shots of unequal lengths; its file's planes bit for bit to
yuv.master_planes of clip.upscale on the card, shot by shot at the shot's seed, on the frames the
node reads (video.probe, video.Decoded on the card), at standard, maximum and deghost, in the node's
own plan for the card (an FFV1 source) and pinned so that both VAE passes tile (an x264 source).
tests/test_stream.py holds the same on the CPU with the stand-in models.

The cases run one after the other in one test: the conftest's comfy_as_new drops the kept weights
before each test (models.reset), and the sharp 7B's load took 76 to 100 s on the RTX 5090, read
from a Windows drive under WSL2 (impl-wsl2-16's 50 runs, 2026-12-08), so one load serves the six.
Each case comes after a pass of the library's own at its level and plan (AGENTS.md, Tests: under a
cap a cuDNN workspace refused runs other kernels for the process's life, so both sides compared
come after it), on the models the nodes' own session places.

The GPU test, from apps/comfyui/, in a pytest process of its own (memory.startup runs in the test,
before the process's first use of CUDA; the nodes' pytest.ini deselects gpu, a later -m wins):

    CUDA_VISIBLE_DEVICES=0 SEEDVR2X_MODEL_DIR=<the models> uv run --project ../seedvr2x \\
        pytest -m gpu -p no:cacheprovider -s tests/test_stream_gpu.py

SEEDVR2X_MODEL_DIR holds seedvr2x's sharp 7B fp16 and VAE under their own names, read as the
Models node's model folder (no download, no Hugging Face cache). On the real card, ComfyUI stays
its stand-in (tests/comfy_stand_in): its model manager (seedvr2x's registration, no model of its
own on the card, its card's total the real one's), its soft_empty_cache (here also torch's cache
emptied, as ComfyUI's does on CUDA), the executor, the bar and the node's texts recorded, the temp
folder the test's, and the check of the machine (models.hardware, the suite's)."""

import os
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import comfy.model_management as management
import numpy as np
import numpy.typing as npt
import pytest
import torch
from comfy_api.latest import InputImpl
from comfyui import models, nodes, plans, stream, video
from standins import RESOLUTION, StandIn, handle, master_of, upscale_video
from test_progress import tiled_plans

from seedvr2x import clip, frames
from seedvr2x.passes import ModelPlan
from seedvr2x.shotruns import each_frame
from seedvr2x.shots import Shot

av = pytest.importorskip("av")

# Keyframes at fixed frames, never by x264's reading of the content (AGENTS.md, Tests: a test's
# sources); B-frames, as a delivered source has.
X264 = "keyint=5:min-keyint=5:scenecut=0:bframes=2:log-level=error"
RATE = Fraction(24)
SEED = 7


def scene(count: int, size: tuple[int, int], seed: int) -> npt.NDArray[np.uint8]:
    """`count` frames of (width, height) `size`, (T, H, W, 3) uint8, drawn from `seed`: a smooth
    background, discs that move a few pixels a frame and noise, so that the model has edges,
    gradients and texture to redraw and each frame is its own."""
    width, height = size
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[0:height, 0:width].astype(np.float32)
    phase = rng.uniform(0, 6.28)
    background = np.stack(
        [
            40 + 150 * columns / width,
            40 + 150 * rows / height,
            110 + 60 * np.sin(columns / (width / 7) + rows / (height / 5) + phase),
        ],
        axis=-1,
    )
    discs = [
        (rng.uniform(0, width), rng.uniform(0, height), rng.uniform(0.05, 0.2) * height)
        for _ in range(6)
    ]
    colours = rng.uniform(0, 255, (len(discs), 3)).astype(np.float32)
    drawn: list[npt.NDArray[np.uint8]] = []
    for index in range(count):
        frame = background.copy()
        for (x, y, radius), colour in zip(discs, colours, strict=True):
            inside = (columns - x - 2 * index) ** 2 + (rows - y - index) ** 2 < radius**2
            frame[inside] = colour
        frame += rng.normal(0, 6, frame.shape).astype(np.float32)
        drawn.append(np.clip(frame, 0, 255).astype(np.uint8))
    return np.stack(drawn)


def written(path: Path, rgb: npt.NDArray[np.uint8], codec: str) -> Path:
    """A source file at `path`: the frames `rgb` at RATE, `codec` ("ffv1" or "libx264", keyed by
    X264) in 8-bit 4:2:0, tagged BT.709 limited, no audio."""
    height, width = rgb.shape[1:3]
    with av.open(str(path), "w") as container:
        options = {"x264-params": X264} if codec == "libx264" else {}
        stream_: Any = container.add_stream(codec, rate=RATE, options=options)
        stream_.width, stream_.height, stream_.pix_fmt = width, height, "yuv420p"
        stream_.codec_context.colorspace, stream_.codec_context.color_range = 1, 1
        for index, values in enumerate(rgb):
            frame = av.VideoFrame.from_ndarray(values, format="rgb24")
            frame = frame.reformat(format="yuv420p", dst_colorspace=1, dst_color_range=1)
            frame.pts = index
            for packet in stream_.encode(frame):
                container.mux(packet)
        for packet in stream_.encode():
            container.mux(packet)
    return path


def read(path: Path, device: torch.device) -> npt.NDArray[np.float32]:
    """The frames the node reads of a file, whole, converted on `device` as the node converts
    them (video.probe, video.Decoded)."""
    found = video.probe(str(path), video.Trim(), None)
    with video.Decoded(str(path), found, device) as decoded:
        return decoded.next_frames(found.frames)


@dataclass(frozen=True)
class Case:
    """One comparison: the level, the source's codec, the node's settings and whether both VAE
    passes are meant to tile (the pins of `settings` on the card; tiled_plans on the CPU)."""

    quality: str
    codec: str
    settings: plans.Settings
    tiled: bool

    @property
    def name(self) -> str:
        return f"{self.quality}, {'tiled' if self.tiled else 'own plan'}, {self.codec}"


@dataclass(frozen=True)
class ShotCall:
    """A shot as the node hands it to the library (stream.upscale_shot's arguments)."""

    models: Any
    shot: Shot
    target: tuple[int, int]
    seed: int
    passes: stream.Passes
    correct: bool
    quality: str


def libraries(loaded: Any, rgb: npt.NDArray[np.float32], calls: Sequence[ShotCall]) -> Any:
    """The master's planes, (T, 3, H', W') uint16 made on the CPU as the node's writer makes them
    (standins.master_of), of clip.upscale over each shot of `rgb` with what the node gave the
    streamed pass for it: the shot's seed (`start`), the plan's window, tiles, the frames' tiles
    and the decoder's tail."""
    parts = [
        clip.upscale(
            loaded,
            rgb[each.shot.start : each.shot.end],
            each.target,
            each.seed,
            start=each.shot.start,
            window=each.passes.window,
            encode_tiles=each.passes.encode_tiles,
            decode_tiles=each.passes.decode_tiles,
            correct=each.correct,
            quality=each.quality,
            tail_frames=each.passes.tail_frames,
            frame_tiles=each.passes.frame_tiles,
        )
        for each in calls
    ]
    return master_of(np.concatenate(parts))


def difference(out: Any, expected: Any) -> str | None:
    """How the node's planes differ from the library's, or None where they are the same bits."""
    if out.shape != expected.shape:
        return f"planes {out.shape} against the library's {expected.shape}"
    if np.array_equal(out, expected):
        return None
    off = out.astype(np.int32) - expected.astype(np.int32)
    where = sorted({int(each) for each in np.nonzero(off)[0]})
    return (
        f"{np.count_nonzero(off)} of {off.size} samples differ, by {int(np.abs(off).max())} codes"
        f" at most, in frames {where}"
    )


def warm_up(
    h: models.Handle,
    case: Case,
    rgb: npt.NDArray[np.float32],
    cuts: tuple[Shot, ...],
    target: tuple[int, int],
) -> str:
    """A pass of the library's own at the case's level and plan, on the models the nodes' session
    places for the node's planner (nodes.clip_planner, as Upscale Video makes it), its output
    dropped: the first such session loads the weights kept between runs. Returns the plan's line."""
    height, width = rgb.shape[1:3]
    out_height, out_width = frames.output_size(target)
    held = stream.held_bytes((width, height), (out_width, out_height), case.quality)
    planner = nodes.clip_planner(case.settings, target, cuts, held, case.quality)
    with models.session(h, planner) as run:
        made = run.planned.plan[0]
        passes = stream.Passes(
            made.window,
            made.encode_tiles,
            made.decode_tiles,
            made.tail_frames,
            made.scratch_allowance,
            made.frame_tiles,
        )
        settings = case.settings
        calls = [
            ShotCall(run.models, each, target, settings.seed, passes, settings.split, case.quality)
            for each in cuts
        ]
        libraries(run.models, rgb, calls)
        return said(made, run.planned.models)


def said(made: Any, placed: ModelPlan) -> str:
    return (
        f"window {made.window}, encode {made.encode_tiles}, decode {made.decode_tiles}, frames'"
        f" {made.frame_tiles}, tail {made.tail_frames}, {placed.swapped} blocks swapped"
    )


@contextmanager
def recorded(
    patch: pytest.MonkeyPatch,
) -> Generator[tuple[list[ShotCall], list[Any]]]:
    """What a node run gives the library, recorded as it runs: each shot's call of
    stream.upscale_shot, and the plan its session placed the models for (Planned)."""
    calls: list[ShotCall] = []
    planned: list[Any] = []
    shot_pass = stream.upscale_shot
    real_session = models.session

    def upscale_shot(
        loaded: Any,
        given: Any,
        shot: Shot,
        target: tuple[int, int],
        seed: int,
        passes: stream.Passes,
        **kwargs: Any,
    ) -> None:
        calls.append(
            ShotCall(loaded, shot, target, seed, passes, kwargs["correct"], kwargs["quality"])
        )
        shot_pass(loaded, given, shot, target, seed, passes, **kwargs)

    @contextmanager
    def session(*args: Any, **kwargs: Any) -> Generator[Any]:
        with real_session(*args, **kwargs) as run:
            planned.append(run.planned)
            yield run

    patch.setattr(stream, "upscale_shot", upscale_shot)
    patch.setattr(models, "session", session)
    yield calls, planned


def node_against_library(
    tmp_path: Path,
    h: models.Handle,
    rgb: npt.NDArray[np.uint8],
    cuts: tuple[Shot, ...],
    resolution: int,
    cases: Sequence[Case],
    monkeypatch: pytest.MonkeyPatch,
    tile: Callable[[pytest.MonkeyPatch], None] | None = None,
) -> list[str]:
    """Each case: a pass of the library's own (warm_up), Upscale Video's run on the source file of
    the case's codec (the frames `rgb` cut into `cuts`, at `resolution`), then clip.upscale shot by
    shot on the frames the node reads, with what the node gave the streamed pass and on its models
    placed for its plan; the node's planes against the library's. `tile`, where a case is tiled and
    its settings pin nothing, makes the planner's passes tiled (the CPU's tiled_plans). Returns
    what differed, a line a case, and prints each case's plan and times."""
    device = management.get_torch_device() if torch.cuda.is_available() else torch.device("cpu")
    height, width = rgb.shape[1:3]
    target = frames.target_size(width, height, Fraction(1), resolution)
    sources = {
        codec: written(tmp_path / f"source-{codec}.mkv", rgb, codec)
        for codec in sorted({each.codec for each in cases})
    }
    read_back = {codec: read(path, device) for codec, path in sources.items()}
    failures: list[str] = []
    for case in cases:
        try:
            found = _compared(
                h,
                case,
                sources[case.codec],
                read_back[case.codec],
                cuts,
                target,
                resolution,
                monkeypatch,
                tile,
            )
        except BaseException as error:
            error.add_note(f"in the case {case.name}")
            raise
        failures.extend(f"{case.name}: {each}" for each in found)
    return failures


def refused_allocations() -> int | None:
    """The allocations torch's own allocator has refused so far on the card (memory_stats'
    num_ooms, as tests/test_clip_cli.py's and core's test_held_gpu.py count them), None on the CPU
    or where the stats have no such key (cudaMallocAsync's)."""
    if not torch.cuda.is_available():
        return None
    try:
        return torch.cuda.memory_stats(management.get_torch_device()).get("num_ooms")
    except RuntimeError:
        return None


def _compared(
    h: models.Handle,
    case: Case,
    source: Path,
    rgb: npt.NDArray[np.float32],
    cuts: tuple[Shot, ...],
    target: tuple[int, int],
    resolution: int,
    monkeypatch: pytest.MonkeyPatch,
    tile: Callable[[pytest.MonkeyPatch], None] | None,
) -> list[str]:
    """One case of node_against_library: what differed, none where the bits are the same."""
    with monkeypatch.context() as patch:
        if case.tiled and tile is not None:
            tile(patch)
        began = time.monotonic()
        warmed = warm_up(h, case, rgb, cuts, target)
        # Counted from after the warm-up to after the library's pass: under a cap, a refused cuDNN
        # workspace runs other kernels for the process's life (AGENTS.md, Tests), which would read
        # as samples that differ.
        refused_before = refused_allocations()
        node_began = time.monotonic()
        with recorded(patch) as (calls, planned):
            out, _ = upscale_video(
                h,
                case.settings,
                InputImpl.VideoFromFile(str(source)),
                resolution,
                cuts=cuts,
                quality=case.quality,
            )
    library_began = time.monotonic()
    (run_plan,) = planned
    made, placed = run_plan.plan[0], run_plan.models
    # The node's models, kept between runs (keep in RAM on), placed again for its plan.
    loaded = calls[0].models
    loaded.place(placed)
    try:
        expected = libraries(loaded, rgb, calls)
    finally:
        loaded.release()
    refused_after = refused_allocations()
    ended = time.monotonic()
    print(
        f"\n{case.name}: {said(made, placed)}; warm-up {node_began - began:.1f} s ({warmed}),"
        f" node {library_began - node_began:.1f} s, library {ended - library_began:.1f} s"
    )
    found: list[str] = []
    if refused_before is not None and refused_after is not None and refused_after != refused_before:
        found.append(
            f"{refused_after - refused_before} allocations were refused while the node's pass and"
            " the library's ran: a refused cuDNN workspace runs other kernels, so the bits compared"
            " are not the same passes'"
        )
    given = [(each.shot, each.target) for each in calls]
    if given != [(each, target) for each in cuts]:
        found.append(f"the node's shots and targets {given}")
    if case.tiled:
        for each in calls:
            # A frame alone and a shot of one frame run in the frames' tiles (stream.upscale_shot).
            alone = each_frame(case.quality) or each.shot.frames == 1
            used = each.passes.one_frame() if alone else each.passes
            if used.encode_tiles is None or used.decode_tiles is None:
                found.append(f"{each.shot} not tiled: {used}")
    differs = difference(out, expected)
    if differs is not None:
        found.append(differs)
    return found


# ---- On the CPU, the stand-ins: the body above, once -------------------------------------------

# Three shots of the stand-in VAE's 40x24 picture, one of a single frame, at RESOLUTION (80x48).
CPU_SIZE = (40, 24)
CPU_CUTS = (Shot(0, 4), Shot(4, 6), Shot(6, 7))


def test_the_gpu_comparison_holds_on_the_cpu_with_the_stand_ins(
    machine: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The GPU test's body on the CPU with the stand-in models, at maximum (several runs a shot, a
    shot of one frame in the frames' tiles), the planner's own plan on an FFV1 source and tiled
    on an x264 one: the same bits, each shot given the library as the node gave it. And a
    difference is said, frame by frame."""
    rgb = np.concatenate([scene(4, CPU_SIZE, 1), scene(3, CPU_SIZE, 2)])
    cases = [
        Case("maximum", "ffv1", plans.Settings(seed=SEED), False),
        Case("maximum", "libx264", plans.Settings(seed=SEED), True),
    ]
    found = node_against_library(
        tmp_path, handle(tmp_path), rgb, CPU_CUTS, RESOLUTION, cases, monkeypatch, tiled_plans
    )
    assert found == []
    planes = np.zeros((3, 3, 2, 2), dtype=np.uint16)
    moved = planes.copy()
    moved[1, 0, 0, 0] = 2
    assert difference(planes, planes) is None
    assert difference(moved, planes) == "1 of 36 samples differ, by 2 codes at most, in frames [1]"


# ---- On the card ---------------------------------------------------------------------------------

GPU_MODELS = os.environ.get("SEEDVR2X_MODEL_DIR")
# The CLI's GPU cases' models (tests/test_clip_cli.py), under seedvr2x's names: the VAE is the one
# the nodes read from a model folder (plans.VAE_FILE).
GPU_DIT, GPU_VAE = "seedvr2x_ema_7b_sharp_fp16.safetensors", "seedvr2x_ema_vae_fp16.safetensors"
# 10 frames of 640x360 to 720p in two shots of 6 and 4 frames: 3 and 2 latents, one window each.
GPU_SIZE, GPU_RESOLUTION = (640, 360), 720
GPU_CUTS = (Shot(0, 6), Shot(6, 10))
# Tiles of 512 px, the planner's smallest (peaks.TILE_MIN), cut the 1280x720 frame in six: both
# VAE passes tiled whatever the card, a frame alone's too (a pinned tile is the frames' tile).
PINNED = plans.Settings(seed=SEED, encode_tile=512, decode_tile=512)
GPU_CASES = [
    Case(level, codec, settings, tiled)
    for level in ("standard", "maximum", "deghost")
    for codec, settings, tiled in (
        ("ffv1", plans.Settings(seed=SEED), False),
        ("libx264", PINNED, True),
    )
]


@pytest.mark.gpu
@pytest.mark.skipif(not GPU_MODELS, reason="needs SEEDVR2X_MODEL_DIR")
def test_upscale_video_is_the_librarys_pass_on_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upscale Video on the card, through the stand-in ComfyUI with models.CudaMachine, in the
    six GPU_CASES, each the library's pass bit for bit."""
    assert GPU_MODELS is not None
    directory = Path(GPU_MODELS)
    if not ((directory / GPU_DIT).is_file() and (directory / GPU_VAE).is_file()):
        pytest.skip(f"needs {GPU_DIT} and {GPU_VAE} in SEEDVR2X_MODEL_DIR")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA: torch finds no CUDA device")
    # The machine before anything is made on the card: it runs memory.startup, which reads the
    # allocator and the driver as the nodes' first run reads them.
    machine = models.CudaMachine()
    models.use(machine)
    # The stand-in card's total the real one's. Its free memory is ComfyUI's bookkeeping alone
    # (no model of ComfyUI's is on it here): the plan reads the driver's (CudaMachine.free).
    management.card.total = int(torch.cuda.mem_get_info(machine.device)[1])
    stand_in = management.soft_empty_cache

    def soft_empty_cache(force: bool = False) -> None:
        # ComfyUI's empties torch's cache on CUDA (the stand-in's docstring): without it the
        # next case's plan would read the earlier passes' cached blocks as used.
        stand_in(force)
        torch.cuda.empty_cache()

    monkeypatch.setattr(management, "soft_empty_cache", soft_empty_cache)
    rgb = np.concatenate([scene(6, GPU_SIZE, 1), scene(4, GPU_SIZE, 2)])
    began = time.monotonic()
    found = node_against_library(
        tmp_path,
        handle(directory, dit=GPU_DIT),
        rgb,
        GPU_CUTS,
        GPU_RESOLUTION,
        GPU_CASES,
        monkeypatch,
    )
    print(f"\n{len(GPU_CASES)} cases in {time.monotonic() - began:.0f} s on {machine.name()}")
    assert found == [], "\n".join(found)
