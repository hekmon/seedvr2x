"""A job's run: its shots upscaled in order, their frames read from the source and written as they
come (DESIGN.md, Pipeline, per shot), unit by unit (DESIGN.md, Pause and resume)."""

import ctypes
import logging
import math
import mmap
import sys
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
import numpy.typing as npt
import torch

import stop as stopping
import timing
from job import KEPT_SAMPLE_BYTES, OutputSegment, Run, run_of
from manifest import Manifest
from media.checksums import write_checksums
from media.decode import to_float32
from media.ffmpeg import MediaError
from media.files import allocate, make_directories
from media.reader import Reader, listed
from media.source import Source
from media.writer import FFV1Writer, Tags, Writer, quantise
from scratch import Scratch, ScratchError
from seedvr2x import compiling, memory, waiting
from seedvr2x.clock import spent
from seedvr2x.frames import output_size
from seedvr2x.model import Models, synchronize
from seedvr2x.passes import Phase, Plan, Tiles
from seedvr2x.shot_pass import decode_shot, encode_shot, finite, merge_windows, sample_windows
from seedvr2x.shotruns import planned_shots
from seedvr2x.shots import Shot
from shot import CopyError, Correction
from stop import Stop
from timing import ALONE, ENTER, Clock, Key, Kind, Progress, run_name, tokens, units_of
from units import Units

logger = logging.getLogger("cli.run")

GIB = 1024**3

# The frames read at a time when a shot's input copy is made again: 8 at 1080p are 200 MB of
# float32.
COPY_READS = 8


# What the output's frames are written by (run_job's write): (n, H', W', 3) float32 in [0, 1] as the
# decode gives them, or uint16, the values the writers quantise them to (writer.quantise), a shot's
# frames kept between its runs (Kept).
Write = Callable[[npt.NDArray[np.float32] | npt.NDArray[np.uint16]], None]


@dataclass(frozen=True)
class Copies:
    """split's input copies (DESIGN.md, Colour correction): the input's frame size, as stored,
    and rate."""

    width: int
    height: int
    frame_rate: Fraction


def run_job(
    models: Models,
    source: Source,
    shots: Sequence[Shot],
    segments: Sequence[OutputSegment],
    target: tuple[int, int],
    seed: int,
    plan: Plan,
    units: Units,
    write: Write,
    stop: Stop | None = None,
    split: bool = False,
    *,
    progress: Progress | None = None,
    dump: Callable[[int, npt.NDArray[np.float32]], None] | None = None,
) -> None:
    """Upscale the shots of a job, which cover its source in order (job.shots_from_cuts), each
    with its own seed (Shot.seed), its frames resized to target (frames.target_size), as the job's
    plan says (passes.Plan): its DiT windows capped at plan.window latents, or laid out as
    the manifest records a run's (units.manifest.layouts: a run kept by its own cap when the plan
    was made again for the memory free), its encodes and decodes tiled or not; write(frames) takes
    the output frames as they come, (n, H', W', 3) float32 in [0, 1], the segments' in turn; with
    several runs a shot, a shot's frames kept between its runs come as uint16, the values the
    writers quantise a frame to (writer.quantise), which they take as they are. dump(frame,
    values), when given, is told each of those kept frames as its run decodes it, its index in
    the job and its float32 values, for --dump-frames (DESIGN.md, Several runs of a shot: "Frames
    asked for in float are written by the run that makes them"); the frames write is given as
    float32 it isn't told.

    Before each unit, the models are told its phase (Models.enter), which puts on the GPU what
    the plan has there for it.

    A shot's units run in order: its encode, then its windows, each kept by `units` as it is
    done, then its decode. A segment's shots are all encoded and sampled before the first of them
    is decoded: the segment's decode and write is then a unit of its own, and units never
    interleave. With several runs a shot (units.manifest.runs_of; DESIGN.md, Several runs
    of a shot), each run is a whole run of the shot fed from its first frame, its encode and its
    windows units of their own, in turn; the shot's decode decodes its runs in turn, each giving
    the frames job.run_of takes from it, and writes the shot's frames in their order
    (_decode_runs). At a level that takes each frame alone (units.manifest.alone; DESIGN.md,
    Each frame on its own), a shot's one run encodes each of its frames alone, the shot's frames
    a unit, then samples each frame's latent in a window of its own, a unit a frame, and its
    decode decodes each frame's alone, in order (_sample_frames, _decode_frames).

    What units kept already is skipped (DESIGN.md, Pause and resume): a finished segment; a
    shot's encode and the windows done; the input frames of what is skipped, never decoded, the
    next ones reached through the frame index (Inputs). An unfinished segment's decode and write
    restart whole, from its shots' windows kept.

    stop, when given, is checked before each unit (Stop.check). With split, the frames each
    encode reads are copied as they come (units.copy_path), and the shot's decode corrects each
    slice against them as it comes out (DESIGN.md, Colour correction). A copy is derived data: one
    missing, or whose checksums are, is made again from the input before the shot's windows, its
    latent and windows kept; one its decode can't read whole and intact (CopyError) is removed,
    its checksums with it, and the run stops there, for the next run to make it again.

    progress holds the job's units left and the clock that says what they take (timing.py):
    each unit's estimate is held against --until's time before it begins (_begin; DESIGN.md,
    Pause and resume, Stopping), each part's time given to the clock once made, and each unit's
    line says the job's time left and its end. None: a clock of the run's own, which nothing
    calibrated and which takes its first units' times (DESIGN.md, Memory planner, Time
    estimates), over the units job_units lists."""
    if progress is None:
        progress = Progress(Clock(), job_units(units, plan, target), stopping.now)
    stream = source.stream
    copies = Copies(stream.width, stream.height, source.frame_rate) if split else None
    groups = [
        [i for i, shot in enumerate(shots) if s.start <= shot.start < s.end] for s in segments
    ]
    if sorted(i for group in groups for i in group) != list(range(len(shots))):
        raise ValueError("the segments don't hold whole shots")
    if list(units.manifest.shots) != list(shots):
        raise ValueError("the units' manifest is of other shots")
    with Inputs(source) as inputs, _units_named():
        for segment, group in enumerate(groups):
            if units.finished(segment):
                continue
            sample = (models, inputs, shots, target, seed, plan, units, stop, copies)
            for index in group:
                for run in units.manifest.shot_runs(index):
                    _sample(run, *sample, progress)
            key = ("decode", segment)
            unit = f"segment {segment + 1}/{len(segments)}'s decode and write"
            _begin(stop, unit, progress.cost(key))
            decoding = (models, shots)
            for index in group:
                runs = units.manifest.shot_runs(index)
                if len(runs) == 1:
                    _decode(*decoding, runs[0], target, plan, units, write, copies, progress, key)
                else:
                    _decode_runs(
                        *(*decoding, index, target, plan, units, write, copies, dump),
                        progress=progress,
                        key=key,
                    )


def job_units(
    units: Units,
    plan: Plan,
    target: tuple[int, int],
    *,
    start: Phase | None = None,
) -> list["timing.Unit"]:
    """The units the job recorded by units.manifest has left, in the order run_job makes them
    (timing.units_of), its windows capped as plan says, for frames resized to target, the
    models in phase `start` before the first (None: unknown)."""
    manifest = units.manifest
    return units_of(
        *(manifest.shots, manifest.segments, 1, plan.window),
        tokens(target, 1),
        encoded=manifest.encoded,
        windows_done=manifest.windows_done,
        finished=manifest.finished,
        start=start,
        layouts=manifest.layouts,
        levels=manifest.levels,
    )


@contextmanager
def _units_named() -> Generator[None]:
    """The job's units named for the waits on the GPU while it runs (_begin), none after: a
    later wait of the process (another job's calibration, in a test's process) is no unit's."""
    try:
        yield
    finally:
        waiting.clear()


def _begin(stop: Stop | None, unit: str, cost: float | None) -> None:
    """Before a unit: stop there if asked, or if it wouldn't finish by --until's time (Stop.check;
    DESIGN.md, Pause and resume, Stopping), else name it for a Ctrl-C's notice. cost is the time
    the unit is expected to take, in seconds (timing.py), None when nothing estimates
    it. Named for the waits on the GPU too, which say when one lasts past its bound (waiting.py):
    nothing where nothing estimates the unit."""
    if stop is not None:
        stop.check(cost, unit)
        stop.unit = unit
    waiting.unit(unit, cost, WAY)


# The way out a wait on the GPU that lasts says (waiting.py), in the command's words: Ctrl-Break
# is SIGTERM's twin on Windows (stop.AT_ONCE).
WAY = (
    f"Ctrl-C twice or {'Ctrl-Break' if sys.platform == 'win32' else 'SIGTERM'} stops it at once,"
    " every unit done kept, and the same command resumes"
)


def _made(
    progress: Progress,
    key: Key,
    kind: Kind,
    size: int,
    started: float,
    unit: str,
    counted: bool = True,
    *,
    entering: float = 0.0,
    term: float = 0.0,
    drawn: int | None = None,
) -> str:
    """A unit's part made, `size` frames encoded or decoded, or a window of `size` tokens: its
    time since `started` given to the clock (Progress.made), which corrects its kind's model by
    it, and said beside the estimate the clock had for it, to the millisecond, at debug, the
    figures milestone 3's check of the estimates reads. Returns the job's time
    left and its end, in plain words, for the unit's line (Progress.said). Not `counted`: the
    time said, not given to the clock (a resumed run's first seek, _sample).

    Its terms are left out of its kind's time (DESIGN.md, Memory planner, Time estimates): the
    change of phase it opened, `entering` seconds, given to the clock apart (_enter), estimated
    at `term` seconds; for a run's first window, its run's noise draw, `drawn` tokens, at the
    calibration's rate, which no unit corrects. The debug line gives the kind's time and
    estimate, then the whole part's, its terms included."""
    whole = time.monotonic() - started
    # A compiled VAE's pass that compiled again is said, named (compiling.report_late).
    compiling.report_late(unit)
    seconds = whole - entering
    drawing = 0.0
    if drawn is not None:
        drawing = progress.clock.estimate("draw", drawn) or 0.0
        seconds -= drawing
        progress.skipped(key, "draw", drawn)
    # The part's own estimate, as the clock had it before this part corrects it.
    cost = progress.clock.estimate(kind, size)
    estimate = "nothing" if cost is None else f"{cost:.3f} s"
    with_terms = "nothing" if cost is None else f"{cost + term + drawing:.3f} s"
    said = f"{unit}: {seconds:.3f} s, estimated at {estimate}; with its terms {whole:.3f} s,"
    said += f" estimated at {with_terms}"
    if counted:
        progress.made(key, kind, size, seconds)
        logger.debug("%s", said)
    else:
        progress.skipped(key, kind, size)
        logger.debug("%s, not counted: its reader sought its first frame", said)
    return progress.said()


def _enter(models: Models, phase: Phase, progress: Progress, key: Key) -> tuple[float, float]:
    """Put the models in `phase` (Models.enter) before unit `key`: the seconds that took, and its
    estimate. A change of phase is a term of the unit that opens it (DESIGN.md, Memory planner,
    Time estimates), given to the clock here where the unit lists one (timing.units_of): its
    copies waited for, which Models.enter itself waits for in the poll (so a stop reaches it): the
    wait here finds them done and the term is the same. A unit listing none pays its estimate of
    none, its enter's time left out of its kind's (_made: the whole less `entering`): that time
    now holds the transfer, which the unit's own work absorbed before, so that a change of phase
    no term lists (the encode's, the VAE's part alone) is counted in no estimate, a fraction of
    a second (blockswap.py: the 7B whole in 0.30 s)."""
    listed = progress.lists(key, ENTER[phase])
    estimate = (progress.clock.estimate(ENTER[phase], 1) or 0.0) if listed else 0.0
    begun = time.monotonic()
    models.enter(phase)
    if listed:
        # Models.enter waits for the weights' copies in the poll at a phase change itself (it
        # queued them: model.py), so this wait is a no-op there; kept so that the term holds the
        # transfer whatever enter does (a review's finding, 2026-10-21: else the next step
        # absorbed it).
        synchronize(models.device)
    seconds = time.monotonic() - begun
    if listed:
        progress.made(key, ENTER[phase], 1, seconds)
    return seconds, estimate


def _sample(
    index: int,
    models: Models,
    inputs: "Inputs",
    shots: Sequence[Shot],
    target: tuple[int, int],
    seed: int,
    plan: Plan,
    units: Units,
    stop: Stop | None,
    copies: Copies | None,
    progress: Progress | None = None,
) -> None:
    """Run `index`'s encode and windows (units.manifest.runs), those not kept yet; with copies, the
    frames a shot's first run's encode reads copied, the copy and its checksums whole before the
    latent is recorded, so recorded with it, and the copy of a shot whose first run is encoded
    already made again if it or its checksums are missing. A later run makes no copy: its
    correction reads its shot's from its own first frame (shot.Correction's first).
    progress as run_job takes it; without progress, a clock of its own, which times nothing
    ahead.

    The process's first encode whose reader seeks to its first frame through the frame index, a
    resumed run's, isn't given to the clock (DESIGN.md, Memory planner, Time estimates: "a
    resumed run's first seek isn't counted"): the seek is paid once a run, where its next encodes
    read on. PROVISIONAL (implementation, 2026-10-21): not counted is read as neither in the
    estimate nor among the ratios that correct it. A later run of a shot seeks too (Inputs), at
    every shot: those are counted, a part of the job's every such encode.

    Between two of the shot's units the GPU holds nothing of the shot: its latent waits in
    system memory and each window's output in its file (units.Units), and its noise, drawn
    there, in system memory with the latent (shot_pass.sample_windows). A unit's logged VRAM peak is
    then its own; the first window a run makes of a shot takes the noise's draw's time too, on
    the CPU."""
    if progress is None:
        progress = Progress(Clock(), [], stopping.now)
    if units.manifest.alone(index):
        _sample_frames(
            index, models, inputs, shots, target, seed, plan, units, stop, copies, progress
        )
        return
    run = units.manifest.runs[index]
    shot = Shot(run.start, run.end)  # the frames the run is fed
    name = _name(units, shots, index)
    # The run's windows as the record has them, which are the plan's cap's for a job never
    # planned again for the memory free (DESIGN.md, Memory planner, A plan shapes the output a
    # little: a run kept as made keeps its own).
    layout = units.manifest.layouts[index]
    done = units.windows_done(index)
    latent = None if done == len(layout) else units.latent(index)
    encoded = done == len(layout) or latent is not None
    copying = copies if run.offset == 0 else None
    if copying is not None and encoded:
        if not (units.copy_path(index).exists() and units.checksums_path(index).exists()):
            _copy_again(index, name, inputs, shot, units, stop, copying)
    if done == len(layout):
        return
    if latent is None:
        key = ("encode", index)
        _begin(stop, f"{name}'s encode", progress.cost(key))
        logger.debug("%s: encoding", name)
        started = _started(models)
        # Its change of phase timed with it: the encode's model holds it (timing.ENTER).
        models.enter("encode")
        _phase_entered(models)
        counted = not (progress.first_encode and inputs.seeks(shot.start))
        progress.first_encode = False
        read = inputs.reader(shot)
        tiles, _ = _passes(units.manifest, plan, index)
        store = _scratch(units, index, tiles, plan.scratch_allowance)
        # A held run warns where torch refused allocations during the pass (memory.watched).
        with memory.watched(models.device, f"{name}'s encode", "latent, and the frames from it,"):
            if copying is None:
                latent = encode_shot(
                    *(models, read, shot.frames, target, run.seed(seed)),
                    tiles=tiles,
                    store=store,
                )
            else:
                with _copying(units, index, copying) as copy:
                    latent = encode_shot(
                        *(models, _copied(read, copy), shot.frames, target, run.seed(seed)),
                        tiles=tiles,
                        store=store,
                    )
        finite(latent, f"{name}'s encode")
        # In system memory, as its encode gives it: the one the units keep or wrote, which the
        # windows are sampled from, as a resumed run samples them from the one read back.
        latent = units.save_latent(index, latent)
        spent = _spent(models, started, f"{name}'s encode")
        left = _made(
            *(progress, key, "encode", shot.frames, started, f"{name}'s encode", counted),
        )
        logger.info(
            "%s, frames %d to %d (%d), seed %d: encoded in %s; %s",
            name,
            shot.start,
            shot.end - 1,
            shot.frames,
            run.seed(seed),
            spent,
            left,
        )
    # The latent is in system memory, the one the units keep or read back, where the noise is
    # drawn from it, with the first window made here (shot_pass.sample_windows).
    sampled = sample_windows(models, latent, layout, run.seed(seed), done)
    per_latent = tokens(target, 1)
    for number in range(done, len(layout)):
        key = ("window", index, number)
        unit = f"{name}'s window {number + 1}/{len(layout)}"
        _begin(stop, unit, progress.cost(key))
        logger.debug("%s: window %d/%d", name, number + 1, len(layout))
        started = _started(models)
        entering, term = _enter(models, "dit", progress, key)
        _phase_entered(models)
        output = next(sampled)
        finite(output, unit)
        units.save_window(index, number, output)
        start, end = layout[number]
        spent = _spent(models, started, f"{name}: window {number + 1}/{len(layout)}")
        # The run's first window this process makes draws the run's noise (sample_windows).
        drawn = layout[-1][1] * per_latent if number == done else None
        left = _made(
            *(progress, key, "window", (end - start) * per_latent, started, unit),
            entering=entering,
            term=term,
            drawn=drawn,
        )
        logger.info(
            "%s: window %d/%d, latents %d to %d, in %s; %s",
            name,
            number + 1,
            len(layout),
            start,
            end - 1,
            spent,
            left,
        )
        # Kept in its file (units.Units.save_window): the output leaves the GPU before the next
        # window runs, so that a window's peak is its own.
        del output
    del sampled, latent
    units.drop_latent(index)


def _sample_frames(
    index: int,
    models: Models,
    inputs: "Inputs",
    shots: Sequence[Shot],
    target: tuple[int, int],
    seed: int,
    plan: Plan,
    units: Units,
    stop: Stop | None,
    copies: Copies | None,
    progress: Progress,
) -> None:
    """_sample of run `index` of a job whose level takes each frame alone (DESIGN.md, Each frame on
    its own): each frame of the shot through the pass as a shot of that frame alone is, with the
    shot's seed, its noise the same for every frame. The encode, a unit, encodes the shot's
    frames one at a time, read in order through one reader, each in a latent of its own kept in
    its file as it is made (units.save_frame_latent), the input copy written from the same reads
    as a run's; then each frame's latent is sampled in a window of one latent, a unit a frame
    (units.save_window), its latent's file given up once its window is kept. A resumed run
    samples on from its first frame without a window, from the latents kept, or encodes the shot
    again where its encode was not recorded."""
    run = units.manifest.runs[index]
    shot = Shot(run.start, run.end)
    name = _name(units, shots, index)
    frames = units.manifest.layouts[index][-1][1]
    done = units.windows_done(index)
    encoded = units.manifest.encoded[index]
    if copies is not None and encoded:
        if not (units.copy_path(index).exists() and units.checksums_path(index).exists()):
            _copy_again(index, name, inputs, shot, units, stop, copies)
    if done == frames:
        return
    if not encoded:
        key = ("encode", index)
        _begin(stop, f"{name}'s encode", progress.cost(key))
        logger.debug("%s: encoding each frame alone", name)
        started = _started(models)
        models.enter("encode")
        _phase_entered(models)
        counted = not (progress.first_encode and inputs.seeks(shot.start))
        progress.first_encode = False
        read = inputs.reader(shot)
        # Each frame a shot of one frame, in the frames' tiles (Plan.frame_encode_tiles).
        tiles = plan.frame_encode_tiles

        def encode_each(read: Callable[[int], npt.NDArray[np.float32]]) -> None:
            for frame in range(frames):
                store = _scratch(units, index, tiles, plan.scratch_allowance)
                latent = encode_shot(
                    *(models, read, 1, target, run.seed(seed)), tiles=tiles, store=store
                )
                finite(latent, f"{name}'s encode of its frame {frame + 1}/{frames}")
                units.save_frame_latent(index, frame, latent)
                del latent

        with memory.watched(
            models.device, f"{name}'s encode", "latents, and the frames from them,"
        ):
            if copies is None:
                encode_each(read)
            else:
                with _copying(units, index, copies) as copy:
                    encode_each(_copied(read, copy))
        units.frames_encoded(index)
        spent = _spent(models, started, f"{name}'s encode")
        left = _made(
            *(progress, key, ALONE["encode"], shot.frames, started, f"{name}'s encode", counted),
        )
        logger.info(
            "%s, frames %d to %d (%d), seed %d: each frame encoded alone in %s; %s",
            name,
            shot.start,
            shot.end - 1,
            shot.frames,
            run.seed(seed),
            spent,
            left,
        )
    per_latent = tokens(target, 1)
    for frame in range(done, frames):
        key = ("window", index, frame)
        unit = f"{name}'s frame {frame + 1}/{frames}"
        _begin(stop, unit, progress.cost(key))
        logger.debug("%s: frame %d/%d", name, frame + 1, frames)
        started = _started(models)
        entering, term = _enter(models, "dit", progress, key)
        _phase_entered(models)
        # The frame's own latent, its noise drawn from it as a shot of one frame draws its own
        # (shot_pass.sample_windows), the shot's seed: the same noise for every frame.
        sampled = sample_windows(models, units.frame_latent(index, frame), [(0, 1)], run.seed(seed))
        output = next(sampled)
        del sampled
        finite(output, unit)
        units.save_window(index, frame, output)
        units.drop_frame_latent(index, frame)
        spent = _spent(models, started, f"{name}: frame {frame + 1}/{frames}")
        left = _made(
            *(progress, key, ALONE["window"], per_latent, started, unit),
            entering=entering,
            term=term,
            drawn=per_latent,
        )
        logger.info(
            "%s: frame %d/%d (%d), sampled alone in %s; %s",
            name,
            frame + 1,
            frames,
            shot.start + frame,
            spent,
            left,
        )
        del output


def _name(units: Units, shots: Sequence[Shot], index: int) -> str:
    """Run `index`'s name in the logs (timing.run_name): its shot's, "shot 3/12", with several runs
    a shot the run's too, "shot 3/12, run 2/4 (from its frame 1)"."""
    manifest = units.manifest
    shot = manifest.shot_of(index)
    run, runs = manifest.runs[index], manifest.shot_runs(shot)
    per_shot = manifest.runs_of(shot)
    return run_name(shot, len(shots), runs.index(index), len(runs), run.offset, per_shot)


def _copy_again(
    index: int,
    name: str,
    inputs: "Inputs",
    shot: Shot,
    units: Units,
    stop: Stop | None,
    copies: Copies,
) -> None:
    """Make the input copy of run `index`, a shot's first run whose frames are `shot`, again, as
    its encode did, from the input frames it read,
    reached through the frame index (Inputs): bit for bit the frames the first copy held, the
    input's content being checked (DESIGN.md, Colour correction), and each frame against the
    index, unless an environment change accepted since then changed ffmpeg or its conversions,
    the copy then being the new decode's frames (--accept-env-change)."""
    _begin(stop, f"{name}'s input copy", None)
    started = time.monotonic()
    paths = (units.copy_path(index), units.checksums_path(index))
    missing = " and ".join(path.name for path in paths if not path.exists())
    read = inputs.reader(shot)
    with _copying(units, index, copies) as copy:
        for first in range(0, shot.frames, COPY_READS):
            copy.write(read(min(COPY_READS, shot.frames - first)))
    logger.info(
        "%s: %s missing: its input copy made again from the input in %.1f s",
        name,
        missing,
        spent(time.monotonic() - started),
    )


def _decode(
    models: Models,
    shots: Sequence[Shot],
    index: int,
    target: tuple[int, int],
    plan: Plan,
    units: Units,
    write: Callable[[npt.NDArray[np.float32]], None],
    copies: Copies | None,
    progress: Progress,
    key: Key,
) -> None:
    """Run `index`'s decode, from its windows kept, its frames written as they come: with copies,
    each slice corrected against its shot's input copy first, from the run's first frame. A part
    of unit `key`, its segment's decode and write, its time given to progress (_made)."""
    run = units.manifest.runs[index]
    name = _name(units, shots, index)
    if units.manifest.alone(index):
        _decode_frames(index, name, models, target, plan, units, write, copies, progress, key)
        return
    logger.debug("%s: decoding", name)
    started = _started(models)
    entering, term = _enter(models, "decode", progress, key)
    _phase_entered(models)
    merged = merge_windows(units.take_windows(index), units.manifest.layouts[index])
    correction = None
    if copies is not None:
        paths = (units.copy_path(index), units.checksums_path(index))
        correction = Correction(*paths, copies.width, copies.height, run.offset)
    _, tiles = _passes(units.manifest, plan, index)
    try:
        # A held run warns where torch refused allocations during the pass (memory.watched).
        with memory.watched(models.device, f"{name}'s decode", "frames"):
            decode_shot(
                *(models, merged, run.frames, target, write, name, run.start, correction),
                tiles=tiles,
                store=_scratch(units, index, tiles, plan.scratch_allowance),
                tail_frames=plan.tail_frames,
            )
    except CopyError:
        # Derived data: removed, the next run makes it again from the input (_sample).
        units.copy_path(index).unlink(missing_ok=True)
        units.checksums_path(index).unlink(missing_ok=True)
        raise
    spent = _spent(models, started, f"{name}'s decode")
    left = _made(
        *(progress, key, "decode", run.frames, started, f"{name}'s decode"),
        entering=entering,
        term=term,
    )
    logger.info(
        "%s: decoded in %s; RAM %.2f GiB, peak %.2f GiB; %s",
        name,
        spent,
        _resident() / GIB,
        _peak() / GIB,
        left,
    )


@dataclass(frozen=True)
class Following:
    """The reference of a frame decoded alone (_decode_frames, and the calibration's frames alone;
    shot_pass.Reference): the next
    frames of one reader of its shot's input copy, read in order across the shot's frames, so that
    the copy is decoded once a shot, not from its start for each frame."""

    read: Callable[[int], npt.NDArray[np.float32]]
    width: int
    height: int
    first: int = 0

    @contextmanager
    def reader(self, count: int) -> Generator[Callable[[int], npt.NDArray[np.float32]]]:
        yield self.read


def _decode_frames(
    index: int,
    name: str,
    models: Models,
    target: tuple[int, int],
    plan: Plan,
    units: Units,
    write: Callable[[npt.NDArray[np.float32]], None],
    copies: Copies | None,
    progress: Progress,
    key: Key,
) -> None:
    """_decode of run `index` of a job whose level takes each frame alone (DESIGN.md, Each frame on
    its own): each frame's window decoded alone, as a shot of that frame is, in order, its frame
    written as it comes; with copies, corrected against its own frame of the shot's input copy,
    one reader of it giving the frames in turn (Following). A part of unit `key`."""
    run = units.manifest.runs[index]
    frames = run.frames
    logger.debug("%s: decoding each frame alone", name)
    started = _started(models)
    entering, term = _enter(models, "decode", progress, key)
    _phase_entered(models)
    # Each frame a shot of one frame, in the frames' tiles (Plan.frame_decode_tiles).
    tiles = plan.frame_decode_tiles
    store = _scratch(units, index, tiles, plan.scratch_allowance)

    def decode_each(follow: Callable[[int], npt.NDArray[np.float32]] | None) -> None:
        for frame in range(frames):
            merged = merge_windows([units.take_window(index, frame)], [(0, 1)])
            reference = None
            if copies is not None and follow is not None:
                reference = Following(follow, copies.width, copies.height)
            decode_shot(
                *(models, merged, 1, target, write, name, run.start + frame, reference),
                tiles=tiles,
                store=store,
                tail_frames=plan.tail_frames,
            )
            del merged

    try:
        with memory.watched(models.device, f"{name}'s decode", "frames"):
            if copies is None:
                decode_each(None)
            else:
                paths = (units.copy_path(index), units.checksums_path(index))
                correction = Correction(*paths, copies.width, copies.height)
                with correction.reader(frames) as follow:
                    decode_each(follow)
    except CopyError:
        # Derived data: removed, the next run makes it again from the input (_sample_frames).
        units.copy_path(index).unlink(missing_ok=True)
        units.checksums_path(index).unlink(missing_ok=True)
        raise
    spent = _spent(models, started, f"{name}'s decode")
    left = _made(
        *(progress, key, ALONE["decode"], frames, started, f"{name}'s decode"),
        entering=entering,
        term=term,
    )
    logger.info(
        "%s: each frame decoded alone in %s; RAM %.2f GiB, peak %.2f GiB; %s",
        name,
        spent,
        _resident() / GIB,
        _peak() / GIB,
        left,
    )


def _decode_runs(
    models: Models,
    shots: Sequence[Shot],
    index: int,
    target: tuple[int, int],
    plan: Plan,
    units: Units,
    write: Write,
    copies: Copies | None,
    dump: Callable[[int, npt.NDArray[np.float32]], None] | None = None,
    *,
    progress: Progress,
    key: Key,
) -> None:
    """Shot `index`'s decode with several runs (DESIGN.md, Several runs of a shot): its runs
    decoded in turn (_decode), each giving the frames job.run_of takes from it. Those of every run
    but the last are kept in the shot's file of frames (Kept, units.kept_path), as the runs give
    them; the last run's are written as they come, each after the kept frames before it, and
    the kept frames after its last once its decode is done: the shot's frames in their order,
    each written once. So the file holds only the frames the earlier runs give, a frame each,
    the shot's at the most. dump, as run_job takes it, is told each kept frame as it is decoded.
    Each run's decode is a part of unit `key`, its segment's decode and write (_decode)."""
    manifest = units.manifest
    runs = manifest.shot_runs(index)
    shot = shots[index]
    count = manifest.runs_of(index)
    taken = [run_of(count, frame) for frame in range(shot.frames)]
    last = manifest.runs[runs[-1]].offset
    kept = [frame for frame in range(shot.frames) if taken[frame] != last]
    height, width = output_size(target)
    with Kept(units.kept_path(runs[0]), kept, (height, width, 3)) as store:
        for number in runs[:-1]:
            run = manifest.runs[number]
            given = _given(run, taken, store.put, shot.start, dump)
            _decode(models, shots, number, target, plan, units, given, copies, progress, key)
        emit = _interleaved(manifest.runs[runs[-1]], taken, store, write)
        _decode(models, shots, runs[-1], target, plan, units, emit, copies, progress, key)
        store.flush(shot.frames, write)


def _given(
    run: Run,
    taken: Sequence[int],
    put: Callable[[int, npt.NDArray[np.float32]], None],
    first: int = 0,
    dump: Callable[[int, npt.NDArray[np.float32]], None] | None = None,
) -> Callable[[npt.NDArray[np.float32]], None]:
    """A run's decode's write: of the frames it gives in order, (n, H', W', 3) float32, those
    taken from it (taken[frame], the run each of the shot's frames is taken from) put in the
    shot's kept frames, by their frame in the shot, and told dump with their index in the job,
    the shot's first frame being `first`."""
    position = run.offset

    def keep(frames: npt.NDArray[np.float32]) -> None:
        nonlocal position
        for frame in frames:
            if taken[position] == run.offset:
                if dump is not None:
                    dump(first + position, frame)
                put(position, frame)
            position += 1

    return keep


def _interleaved(
    run: Run,
    taken: Sequence[int],
    store: "Kept",
    write: Write,
) -> Callable[[npt.NDArray[np.float32]], None]:
    """The last run's decode's write: of the frames it gives in order, those taken from it written,
    each after the kept frames before it (Kept.flush)."""
    position = run.offset

    def emit(frames: npt.NDArray[np.float32]) -> None:
        nonlocal position
        start = None  # the first of the frames given here written next, with those after it
        for offset in range(frames.shape[0]):
            frame = position + offset
            if taken[frame] != run.offset:
                if start is not None:
                    write(frames[start:offset])
                    start = None
                continue
            if store.pending(frame):
                if start is not None:
                    write(frames[start:offset])
                store.flush(frame, write)
                start = offset
            elif start is None:
                start = offset
        if start is not None:
            write(frames[start:])
        position += frames.shape[0]

    return emit


class Kept:
    """The frames a shot's runs but its last give (_decode_runs), `frames`, the shot's frames
    they are, in order, each (H', W', 3) as `shape`: in a file at path, allocated whole before the
    first is put, so that a full disk refuses there, mapped through the descriptor it was
    allocated by, removed when the block ends, on success and failure alike; a kill leaves it, for
    the resume to discard (resume.UNIT_FILE). Each frame kept as the uint16 values the writers
    quantise it to (writer.quantise), which they take as they are, so that no byte of a master
    changes against a single run's (DESIGN.md, Several runs of a shot, the ruling of 2026-10-20:
    "at the 16 bits the master is written from"): 12.4 MB a 1080p frame, 49.8 MB at 4K
    (job.kept_bytes; --plan says the most a shot's file takes, planner._runs_said; the job is
    refused at its start when its disk can't hold it). The float32 frames --dump-frames writes
    are dumped by the run that decodes them (_given), never from here. A file, never system
    memory: a tiled decode's scratch may hold the plan's allowance meanwhile (DESIGN.md, Memory
    planner). Its
    pages, mapped shared, count in the process's resident memory the decode's log line gives
    (_resident), as a tiled scratch's file does: page cache the system writes out and drops.
    PROVISIONAL (implementation, 2026-10-20): DESIGN.md says the runs keep only the frames they
    give, not where."""

    def __init__(self, path: Path, frames: Sequence[int], shape: tuple[int, int, int]) -> None:
        self.path, self.frames, self.shape = path, list(frames), shape
        self._slot = {frame: slot for slot, frame in enumerate(self.frames)}
        self._next = 0  # the slot of the next frame to write
        self._array: npt.NDArray[np.uint16] | None = None

    def __enter__(self) -> Self:
        if not self.frames:
            return self
        size = len(self.frames) * math.prod(self.shape) * KEPT_SAMPLE_BYTES
        make_directories(self.path.parent)
        # Derived data: a killed run's file, if the resume left it there, is replaced, unlinked
        # rather than truncated, as scratch.Scratch replaces its own.
        self.path.unlink(missing_ok=True)
        try:
            with self.path.open("x+b") as file:
                allocate(file.fileno(), size)
                mapping = mmap.mmap(file.fileno(), size)
        except OSError as error:
            self.path.unlink(missing_ok=True)
            raise ScratchError(
                f"{self.path}: the frames of the shot's runs, {size} bytes: {error}"
            ) from error
        self._array = np.frombuffer(mapping, dtype=np.uint16).reshape(len(self.frames), *self.shape)
        return self

    def put(self, frame: int, values: npt.NDArray[np.float32]) -> None:
        """Keep the shot's frame `frame`, (H', W', 3) float32 in [0, 1], as the values the writers
        quantise it to."""
        assert self._array is not None
        self._array[self._slot[frame]] = quantise(values)

    def pending(self, frame: int) -> bool:
        """Whether a kept frame before `frame` is still to be written."""
        return self._next < len(self.frames) and self.frames[self._next] < frame

    def flush(self, frame: int, write: Write) -> None:
        """Write the kept frames before `frame` not written yet, in order, copies of the file's,
        uint16."""
        end = self._next
        while end < len(self.frames) and self.frames[end] < frame:
            end += 1
        if end > self._next:
            assert self._array is not None
            write(np.array(self._array[self._next : end]))
            self._next = end

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._array = None  # the mapping goes with its last array; copies alone were written
        if not self.frames:
            return
        try:
            self.path.unlink(missing_ok=True)
        except OSError as failure:
            logger.warning("%s: the frames of the shot's runs, not removed: %s", self.path, failure)
        if error is None and self._next != len(self.frames):
            raise RuntimeError(f"{len(self.frames) - self._next} kept frames never written")


def _passes(manifest: Manifest, plan: Plan, index: int) -> tuple[Tiles | None, Tiles | None]:
    """The tiles of run `index`'s encode and decode, by the plan and the run's level, never by
    the run's length alone (DESIGN.md, Each frame on its own, "Its VAE plan, a frame's"; design,
    2026-12-02): the frames' (Plan.frame_encode_tiles and frame_decode_tiles) where the plan is
    a frame's, every shot it is made for of one frame (shotruns.planned_shots: each shot at
    `deghost`, and any packed shot of one frame), every run's pass then a frame alone's; elsewhere
    the frames' only where the run takes each frame alone (Manifest.alone), and a packed run the
    plan's own, of one frame or not, as in a job of packed shots."""
    planned = planned_shots(manifest.shots, manifest.levels)
    if manifest.alone(index) or all(shot.frames == 1 for shot in planned):
        return plan.frame_encode_tiles, plan.frame_decode_tiles
    return plan.encode_tiles, plan.decode_tiles


def _scratch(units: Units, index: int, tiles: Tiles | None, allowance: int) -> Scratch | None:
    """The scratch of a tiled pass of shot `index` (DESIGN.md, Pipeline, per shot, step 3): system
    memory up to allowance, the plan's, in bytes, then a file in the shot's own directory, among
    its units. None for an untiled pass, which keeps none."""
    return None if tiles is None else Scratch(units.shot_directory(index), allowance)


@contextmanager
def _copying(units: Units, index: int, copies: Copies) -> Generator[FFV1Writer]:
    """The writer of shot `index`'s input copy, its directory made first: synced in its parent, as
    a unit's directory is, the copy being recorded with the shot's latent. Once the copy is whole,
    its frames' checksums are written whole beside it (DESIGN.md, Colour correction, input copy).
    Checksums of a copy written before go first, so that checksums beside a copy are always its
    own, even after a stop between the two files: the copy's rename syncs their directory."""
    path = units.copy_path(index)
    make_directories(path.parent)
    units.checksums_path(index).unlink(missing_ok=True)
    size = (copies.width, copies.height, copies.frame_rate)
    with FFV1Writer(path, "gbrp16le", *size, Tags()) as copy:
        yield copy
    write_checksums(units.checksums_path(index), copy.checksums)


def _copied(
    read: Callable[[int], npt.NDArray[np.float32]], copy: Writer
) -> Callable[[int], npt.NDArray[np.float32]]:
    """read, the frames it gives written to copy as well."""

    def read_and_copy(count: int) -> npt.NDArray[np.float32]:
        frames = read(count)
        copy.write(frames)
        return frames

    return read_and_copy


class Inputs:
    """The source's frames, read in order, each checked against the frame index (Reader). A reader
    is opened at the first frame asked, and finished as the source's last frame is read, the
    source's end checked there (Reader.finish: ffmpeg done, with no error and no frame more than
    the first pass counted): by the read that gives the last frame, so before its caller records
    anything made of it, the last shot's latent or its input copy made again, and so before that
    shot's windows and the job's last segment. A source that fails the check leaves the last shot
    unread: the same command reads it again, and checks again. Until 2026-10-12 the end was
    checked once the job had run, its last segment recorded: the next run then said a
    directory's job finished, or assembled a .mkv path's file, short of the frame the source
    gave beyond its count (a finding of milestone 6's wiring).
    DESIGN.md, Pause and resume (decided on 2026-10-12): the end "checked as its last frame is
    read, before the last shot's latent is recorded", earlier than first asked ("before the last
    segment is recorded"). Checked between that shot's windows and its segment's record, a failed
    run would keep the windows, and the next would decode them, never reading the source, so
    never checking it.
    Frames not asked for, those of shots a resume skips, are never decoded: the next frame asked
    is reached through the frame index, a reader opened there (DESIGN.md, Pause and resume). A run
    reading every shot from the source's first frame keeps one reader from the start, which seeks
    nowhere, its frames checked all the same (DESIGN.md, Input, has the check for a read of
    "frames n to m"; from the first frame too, accepted by design as built, 2026-10-10):
    one code path for the run and its resume, at the cost of a CRC-32 a frame in ffmpeg, and a
    source changed under a run said: its frames' count and pts checked, a picture other than the
    first pass's taken from the start with a warning (Reader.otherwise), every such frame of the
    run summed up at its end. Used as a context manager, which stops the reader left open on an
    exception."""

    def __init__(self, source: Source) -> None:
        self._source = source
        self._reader: Reader | None = None
        self._position = 0  # the index of the next frame the reader gives
        self._otherwise: list[int] = []  # each reader's Reader.otherwise, once it is done

    def seeks(self, start: int) -> bool:
        """Whether the reader of frames from `start` on opens there through the frame index, a
        seek (reader): no reader giving that frame next, and not the source's first."""
        return start != 0 and (self._reader is None or self._position != start)

    def reader(self, shot: Shot) -> Callable[[int], npt.NDArray[np.float32]]:
        """read(n), giving the next n of shot's frames, (n, H, W, 3) float32 in [0, 1], from its
        first: shots are asked for in order, a reader opened at a shot whose first frame isn't the
        next one, a later run of the shot read before it among them, through the frame index
        (DESIGN.md, Several runs of a shot: each run fed the shot from its frame)."""
        path = self._source.path
        if self._reader is None or self._position != shot.start:
            if self._reader is not None:
                self._reader.stop()
                self._otherwise += self._reader.otherwise
            self._reader = None  # a failure opening the next leaves none open
            self._reader = self._source.reader(shot.start)
            self._position = shot.start
        reader = self._reader

        def read(count: int) -> npt.NDArray[np.float32]:
            frames = reader.read(count)
            if frames.shape[0] != count:
                raise MediaError(f"{path}: the stream ended after {reader.position} frames")
            self._position += count
            if self._position == self._source.frames:
                self._close(finish=True)  # the source's end, before what is made of these frames
            return to_float32(frames)

        return read

    def _close(self, finish: bool) -> None:
        """Finish the open reader when `finish` and its every frame is read; else stop it."""
        reader, self._reader = self._reader, None
        if reader is None:
            return
        try:
            if finish and self._position == self._source.frames:
                reader.finish()
            else:
                reader.stop()
        finally:
            self._otherwise += reader.otherwise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self._close(finish=error is None)
        finally:
            if self._otherwise:
                # The run's last word on it (Reader._take): what it means for a resume. Each frame
                # once, in order: with several runs a shot, each run reads its frames again.
                self._otherwise = sorted(set(self._otherwise))
                count = len(self._otherwise)
                logger.warning(
                    "%s: %d frame%s in all decoded otherwise than in the first pass, read from the"
                    " start and taken as decoded (%s): an output is bit-identical across a resume"
                    " only for a source that decodes the same each time",
                    self._source.path,
                    count,
                    "" if count == 1 else "s",
                    listed(self._otherwise),
                )


def _started(models: Models) -> float:
    """A unit's start, its time counted from it, its change of phase among it (_made leaves the
    change's own time out of its kind's); the VRAM peak is counted from the phase entered
    (_phase_entered)."""
    return time.monotonic()


def _phase_entered(models: Models) -> None:
    """Count the unit's VRAM peak from here, once its phase is entered (Models.enter), so that its
    line is its own: reset before the change, torch's peak began at what the phase before left
    allocated, and the VAE units right after a DiT phase at deghost logged the DiT's resident
    weights, 6,116,776,960 bytes (5.70 GiB), at 8 GB, 1080p, where the encode was planned at
    5.02 GiB and the decode at 4.73, the last frame's peak less 637,944,832 bytes on two cards
    (impl-box-14 and impl-wsl2-11, 2026-11-25).
    Models.enter sends what leaves before what comes, so no moment holds both phases' weights
    beyond the plan's."""
    torch.cuda.reset_peak_memory_stats(models.device)


def _spent(models: Models, started: float, unit: str) -> str:
    """The time since started, said in the wall clock's seconds (clock.wall), and the VRAM peak
    since, as the unit's line gives them; the step's peaks in bytes said at debug first, `unit`
    naming it: torch's allocated peak and its reserved one, so that a measure of a step against
    its plan needs no rounding (two decimals of GiB left impl-wsl2-1's 960-px decodes read 3 to
    14 MiB over their plan, the night of 2026-11-11 to 12)."""
    allocated = torch.cuda.max_memory_allocated(models.device)
    reserved = torch.cuda.max_memory_reserved(models.device)
    logger.debug("%s: VRAM peak %d bytes allocated, %d reserved", unit, allocated, reserved)
    return f"{spent(time.monotonic() - started):.1f} s, VRAM peak {allocated / GIB:.2f} GiB"


def _resident() -> int:
    """The process's resident memory now, in bytes: /proc's on Linux, the working set on Windows
    (_working_set)."""
    if sys.platform == "win32":
        return _working_set()[0]
    import resource  # POSIX's, so that a run starts on Windows

    with open("/proc/self/statm") as statm:
        return int(statm.read().split()[1]) * resource.getpagesize()


def _peak() -> int:
    """The most resident memory the process has had, in bytes: getrusage's on Linux, the working
    set's peak on Windows (_working_set)."""
    if sys.platform == "win32":
        return _working_set()[1]
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


class _MemoryCounters(ctypes.Structure):
    """psapi.h's PROCESS_MEMORY_COUNTERS."""

    _fields_ = (
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    )


def _working_set() -> tuple[int, int]:
    """Windows' working set of this process and its peak, in bytes (K32GetProcessMemoryInfo),
    the twins of Linux's resident memory and its peak; (0, 0), said at debug, where it can't be
    read."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p  # pyright: ignore[reportUnknownMemberType]
    kernel32.K32GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)  # pyright: ignore[reportUnknownMemberType]
    counters = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
    process = kernel32.GetCurrentProcess()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if not kernel32.K32GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):  # pyright: ignore[reportUnknownMemberType]
        error = int(ctypes.get_last_error())  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownArgumentType]
        logger.debug("the working set unread: WinError %s", error)
        return 0, 0
    return counters.WorkingSetSize, counters.PeakWorkingSetSize
