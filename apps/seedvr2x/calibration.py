"""The calibration of a job's time estimates (DESIGN.md, Memory planner, Time estimates): each kind
of unit run on frames of its own making, at the job's size and tiles, through the job's own
passes, before the job's first unit: every run makes it, --plan included (decided on 2026-10-21),
so that --plan says the job's time, each unit's line its time left from the first unit, and
--until holds each unit's against its time.

The steps are the run's own, taken through run.py's names (run.encode_shot,
run.sample_windows, run.decode_shot), as the run takes them."""

import logging
import statistics
import tempfile
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

import run
from media.checksums import write_checksums
from media.decode import to_float32
from media.writer import FFV1Writer, Tags, Writer
from scratch import Scratch
from seedvr2x import compiling, peaks
from seedvr2x.clock import spent
from seedvr2x.frames import padded_size
from seedvr2x.model import Models, synchronize
from seedvr2x.passes import Phase, Plan
from seedvr2x.sampling import draw
from seedvr2x.shot_pass import finite
from shot import Correction
from timing import ALONE, ENTER, Clock, Kind, Model, tokens

logger = logging.getLogger("cli.calibration")

# What a decode's frames are written by: (n, H', W', 3) float32 in [0, 1] (shot_pass.decode_shot).
Write = Callable[[npt.NDArray[np.float32]], None]

# What a calibration encodes and decodes, in frames (DESIGN.md, Memory planner, Time estimates:
# "5 and 13 frames encoded and decoded"): three of the VAE's slices each way, of 5, 4 and 4
# frames; and the first slice alone, FIRST frames, so that two lengths tell a kind's constant
# from its rate. The encode's second length is FRAMES or more, about SECONDS of it where it is
# quick (_second_length; decided on 2026-10-22).
FRAMES = 13
FIRST = 5

# What the encode's second length takes, about, in seconds at the rate its first length was
# measured at (decided on 2026-10-22): two encodes of 5 and 13 frames, each under a second and a
# half at 1080p on an RTX 5090, put encodes 11.8% under and 15.3% over in two runs of one job.
SECONDS = 3.0

# Its short window, in latents (DESIGN.md: "windows of 2 latents and of the job's longest").
SHORT = 2

# What a process's first encode and first window cost more than the next ones, in seconds, on an
# RTX 5090 at 540p (DESIGN.md, Time estimates, measured 2026-10-23: 3.4 s and 1.5 s). The code
# doesn't measure them: they say whether a warm-up's call is long enough for them to be small
# against it (_small), and the encode's warm-up, the process's first encode, is counted less its
# own. No figure is known for a decode's first call, whose warm-up is never counted.
FIRST_ENCODE = 3.4
FIRST_WINDOW = 1.5

# PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md says "where its first call's cost is small against
# it" and leaves the share open): a first call's cost is small against a warm-up's call when it is
# under this share of it, 5%.
SMALL = 0.05

# The latents after which a window's attention window stops growing with its length: the vendored
# DiT's time window is ceil(min(t, 30) / 4) latents (vendor/models/dit_7b/window.py:35, with the 4
# of vendor/configs_7b/main.yaml:32), so a window's time is not a straight line in its length up
# to there, and a line through the 2-latent window and a window of 5 latents under-predicts the
# longer ones (the review of 2026-10-29, MEDIUM 2). The longer window (_longer_window) is never
# shorter than this, or than the job's longest where that is fewer.
ATTENTION = 30

# The frames a calibration given `alone` takes each through the passes alone, after one alone
# unmeasured (calibrate): a first, which pays its run's change into the encode's phase and its
# input copy's start, as a run's first frame does, and two more for the rate. Three are enough
# (DESIGN.md, Each frame on its own, measured on 2026-11-22 by --plan against the frames run on
# each card): the level's time came within 6% on the 96 GB card (1.501 s a frame against the
# episode's 1.600) and within 2% on the RTX 5090 (2.142 against 2.10 to 2.17).
ALONE_FRAMES = 3

# The rate its input copies are written at, which is no part of their frames.
RATE = Fraction(25)


@dataclass(frozen=True)
class Calibrated:
    """A calibration's clock (calibrate), and what the calibration took, in seconds."""

    clock: Clock
    seconds: float


@torch.no_grad()
def calibrate(
    models: Models,
    target: tuple[int, int],
    plan: Plan,
    longest: int,
    *,
    most: int | None = None,
    source: tuple[int, int] | None = None,
    frames: Callable[[int], npt.NDArray[np.uint16]] | None = None,
    split: bool = False,
    writer: Callable[[Path], Writer] | None = None,
    directory: Path | None = None,
    alone: bool = False,
    frame_plan: bool = False,
) -> Calibrated:
    """A clock for a job whose frames are resized to target, (height, width), run by plan, whose
    longest window is `longest` latents (shots.shot_layout): the models of its three kinds of
    unit, measured on the job's own steps at the job's size and tiles, on frames of its own
    making (DESIGN.md, Memory planner, Time estimates).

    The steps as the run makes them (run.run_job): the source's frames, frames(n) giving its next n,
    (n, H, W, 3) uint16 as the job's reader gives them, read for each encode and timed with it, the
    reader's start paid by the warm-up, through the reader's conversion to float (DESIGN.md:
    "through the job's own passes (the reader, ...)"); without `frames`, black frames of the
    source's size, `source`, (height, width) as stored, the target's without it, for the tests; with
    `split`, the encode's frames copied and the decode corrected against the copy (DESIGN.md,
    Colour correction); the decode's frames written by `writer`, which opens the job's own kind
    of output at a path, dropped without it; the plan's tiles, their scratch where the run's
    goes, in system memory up to the plan's allowance. A decode alone, uncorrected and
    unwritten, came out 9% under a job's decodes at 432p, and that job's first decode took 1.5
    times its estimate (RTX 5090, 2026-10-10). The copies, the scratch and the output go to a
    temporary directory in `directory`, the disk the job's own go to (the system's temporary
    directory without it), removed.

    Each kind at two lengths, which tell its constant from its rate (_fit): FIRST frames then
    about SECONDS' worth encoded (_second_length), at least FRAMES and no more than `most`, the
    job's longest run in frames, which its plan was made for; FIRST then FRAMES decoded; a
    window of SHORT latents and a longer one, the longest that takes about SECONDS and no longer
    than `longest` (_longer_window), or `longest` itself where its warm-up, as long, is counted
    as the sample (_small; DESIGN.md: "each kind's longer length by time, ... and the warm-up
    counted as a sample where its first call's cost is small against it", decided on
    2026-10-23) and no block is swapped; with blocks swapped, a window of `longest` timed
    again after that warm-up, never a shorter length (decided on 2026-12-01 and 2026-12-02:
    with blocks swapped a first call cost 9 to 15 s more, RTX 5090, and a token's time grows
    with the window's tokens, so a 1080p job priced its 167-latent windows 17% short from 30
    latents, the 96 GB card); the encode's warm-up too where its second length is its own. A
    decode's two lengths stay FIRST and FRAMES: its input copy, which the correction reads
    whole, has the frames of an encode (shot._copy_reader), so a decode of another length would
    take an encode of its own. One length spreads the constant over its every frame or token: a
    window's is a third of a 2-latent window at 540p (0.2 s of 0.6), which would put 30% on a
    16-latent one, and an encode's is a frame and a half's time at 432p (0.05 s; RTX 5090,
    2026-10-10), 13% on a long shot's.

    Each kind's steps are taken together, the first of them once at the kind's largest shapes, a
    warm-up not measured (an encode longer than its warm-up's 13 frames runs more slices of the
    same shapes, 4 frames each): a process's first encode takes seconds more than its next ones, and
    its first window too (3.4 s and 1.5 s at 540p on that card), which no unit of the run pays
    again, and a first step at a size allocates for it. Each kind is measured as most of its units
    come in a run (decided on 2026-10-22): a window or a decode after a step of its own kind, the
    first unit after a change of phase paying the change's term besides (timing.units_of; measured
    each after a change, at 720p on an RTX 5090, a decode came out at 0.247 s a frame, where the
    job's own took 0.205, and --plan said 18% over); an encode right after a window, as a run's
    encodes always follow a change of phase, that change timed with it, in its model (timing.ENTER;
    measured after an encode, its constant came out 0.10 s for 0.23 to 0.66 s, and a job's short
    encodes ran 0.5 to 0.7 s over). The terms a unit pays besides its kind's model are measured
    apart (DESIGN.md, Memory planner, Time estimates, decided on 2026-10-21): each change into the
    DiT's phase or the decode's (Models.enter), a constant per phase, the median of those seen,
    three into the DiT's and two into the decode's, one made alone after the steps; the noise's
    draw (sampling.draw), a rate per token, timed alone on the longest window's latent, and taken
    out of the windows' times. The models are left in the decode's phase.

    With `alone`, the job's level takes each frame alone, or the times of every level are said
    (--plan): the kinds of a frame alone too (timing.ALONE; DESIGN.md, Each frame on its own,
    "The plan's time is off at this level": priced at a window's frames' rate, the level's encode
    came out at 0.19 and 0.24 s a frame on the 96 GB card and the RTX 5090 against 0.37 and 0.52
    run), after every step above: a frame alone through each pass, unmeasured, the first call at a
    frame's shapes, then ALONE_FRAMES frames each through the passes alone as such a run makes
    them (_alone). An encode of frames alone is a constant, the run's change of phase and its
    first frame's start, and a rate a frame; a frame's window a rate by the token; a decode of
    frames alone a constant, its reader's start, and a rate a frame. The other kinds' models are
    those of before, so that no other level's estimate moves.

    With `frame_plan`, the job's own plan is a frame's (its level takes each frame alone): its
    scratch allowance is a frame's, and the passes over FIRST and FRAMES frames, which time the
    other levels' kinds, keep their scratch in system memory up to at least FRAMES padded frames'
    (0.15 GiB at 1080p, four times that at 4K, given back with the calibration), as a plan that
    packs a shot's frames keeps a short shot's (DESIGN.md, Each frame on its own, "The other
    levels' times in its plan", decided on 2026-11-22): in files beside the job, on a Windows
    drive under WSL2, their decode took 1.608 s a frame against 0.599 in `standard`'s own plan
    and `standard`'s time came out 77% long (the RTX 5090, 2026-11-22). The frames alone keep the
    plan's allowance, as the level's run does."""
    started = time.monotonic()
    height, width = target if source is None else source
    if frames is None:

        def blank(count: int) -> npt.NDArray[np.uint16]:
            return np.zeros((count, height, width, 3), np.uint16)

        frames = blank
    read_source = frames
    per_latent = tokens(target, 1)
    # The scratch the passes over FIRST and FRAMES frames keep in system memory (scratch.Scratch):
    # the plan's, or, where the plan is a frame's, at least FRAMES padded frames' (frame_plan).
    allowance = plan.scratch_allowance
    if frame_plan:
        allowance = max(allowance, peaks.scratch(padded_size(target), FRAMES))

    def fits(count: int) -> bool:
        """Whether a tiled encode's scratch of `count` frames stays in system memory, as the
        run's does up to its allowance (scratch.Scratch; `allowance` here); an untiled encode
        keeps nothing of its frames."""
        if plan.encode_tiles is None:
            return True
        padded = padded_size(target)
        return peaks.scratch(padded, count) <= allowance

    with tempfile.TemporaryDirectory(prefix=".seedvr2x-calibration-", dir=directory) as made:
        scratch = Path(made)

        # Each change of phase timed on its own (Models.enter), by the phase entered: the run's
        # units pay it apart from their kind's model (timing.units_of).
        entered: dict[Phase, list[float]] = {phase: [] for phase in ENTER}
        left: list[Phase | None] = [None]  # the phase the models are in
        lengths: list[int] = []  # the encode's second length, for the log

        def enter(phase: Phase, counted: bool = True) -> None:
            begun = time.monotonic()
            models.enter(phase)
            if left[0] != phase and phase in ENTER:
                # Its copies waited for, as the run's _enter waits (Models.enter already waits in
                # the poll, so this is a no-op): the term holds the transfer.
                synchronize(models.device)
                if counted:
                    entered[phase].append(time.monotonic() - begun)
            left[0] = phase

        def encode(shot: int, count: int) -> tuple[torch.Tensor, float, float]:
            """The latent of `count` frames of the source, in its own scratch directory; the
            encode's seconds, its change of phase timed with it, as the run's encode times its own
            (timing.ENTER); and the seconds of its steps alone, after the change."""
            begun = time.monotonic()
            enter("encode")
            stepped = time.monotonic()
            read = _reader(read_source)
            where = scratch / f"shot_{shot}"
            where.mkdir()

            def encoded(read: Callable[[int], npt.NDArray[np.float32]]) -> torch.Tensor:
                return run.encode_shot(
                    *(models, read, count, target, 0),
                    tiles=plan.encode_tiles,
                    # The run's: a tiled pass's alone (run._scratch).
                    store=None if plan.encode_tiles is None else Scratch(where, allowance),
                )

            if split:
                # The copy's rate is no part of its frames: any will do.
                with _copied(where, width, height) as copy:

                    def read_and_copy(count: int) -> npt.NDArray[np.float32]:
                        frames = read(count)
                        copy.write(frames)
                        return frames

                    latent = encoded(read_and_copy)
                write_checksums(where / "input.crc32", copy.checksums)
            else:
                latent = encoded(read)
            finite(latent, "the calibration's encode")
            ended = time.monotonic()
            return latent, ended - begun, ended - stepped

        def window(latent: torch.Tensor) -> float:
            enter("dit")
            begun = time.monotonic()
            layout = [(0, latent.shape[0])]
            output = next(run.sample_windows(models, latent, layout, 0))
            finite(output, "the calibration's window")
            del output
            return time.monotonic() - begun

        def decode(shot: int, latent: torch.Tensor, count: int, write: Write) -> float:
            # The latent in the DiT's layout, (T', h, w, 16) dense, as a run's decodes take it
            # (shot_pass.merge_windows; design's ruling of 2026-10-30, baton 3), not the encode's
            # channel-major one (model.to_latent): the compiler's guards read the latent's
            # strides, so a decoder compiled for one layout compiles again for the other (RTX
            # 5090, 1080p, 2026-10-31: in the dense layout the decoder's warm-up 236 s, in the
            # channel-major one 1 graph a call, about 5 s), and --compile warms the layout the
            # run meets (compiling.warm).
            # Made before the decode's span begins, so that the span is the decode's alone. A
            # latent is 1.01 MiB at 1080p (a padded 1104x1920 frame is 138x240 latents of 16
            # bfloat16 channels): the 13 frames' 4 are 4.0 MiB, the 5 frames' 2 are 2.0 MiB, a
            # transient copy beside the window copies this function already makes (windows of
            # up to `longest` latents). Only the values' memory moves: the calibration's decoded
            # frames go to a scratch output of their own, never to the job's.
            latent = latent.contiguous()
            enter("decode")
            begun = time.monotonic()
            where = scratch / f"shot_{shot}"
            correction = None
            if split:
                correction = Correction(where / "input.mkv", where / "input.crc32", width, height)
            run.decode_shot(
                *(models, latent, count, target, write, "the calibration", 0, correction),
                tiles=plan.decode_tiles,
                store=None if plan.decode_tiles is None else Scratch(where, allowance),
                tail_frames=plan.tail_frames,
            )
            return time.monotonic() - begun

        def _alone(
            shot: int, count: int, write: Write, drawn: float, after: torch.Tensor | None
        ) -> tuple[list[torch.Tensor], list[float], list[float], list[float]]:
            """`count` frames of the source each through the passes alone, as a run whose level
            takes each frame alone makes them (run._sample_frames, run._decode_frames): encoded
            one at a time into one input copy, the change into the encode's phase timed with the
            first, as such a run's encode holds it, after a window of one latent sampled from
            `after`, unmeasured, where given; each latent then sampled in a window of its own,
            less its noise's draw, `drawn` seconds; then each decoded, corrected against its own
            frame of the copy through one reader of it (run.Following), and written, the first
            timed from before the reader's start, as a run's decode is. The changes into the DiT's
            phase and the decode's, a unit's terms, are not timed, nor counted among the terms
            (enter's `counted`), whose medians stay those of the steps before. Each pass in the
            frames' tiles (Plan.frame_encode_tiles, frame_decode_tiles), as the run's frames
            alone take them, where the steps above take the plan's own. Returns the latents, and
            the seconds of each frame's encode, window and decode."""
            if after is not None:
                enter("dit", counted=False)
                finite(next(run.sample_windows(models, after, [(0, 1)], 0)), "the calibration")
            where = scratch / f"shot_{shot}"
            where.mkdir()
            read = _reader(read_source)
            latents: list[torch.Tensor] = []
            encodes: list[float] = []
            begun = [time.monotonic()]

            def each(read: Callable[[int], npt.NDArray[np.float32]]) -> None:
                for _ in range(count):
                    latent = run.encode_shot(
                        *(models, read, 1, target, 0),
                        tiles=plan.frame_encode_tiles,
                        store=None
                        if plan.frame_encode_tiles is None
                        else Scratch(where, plan.scratch_allowance),
                    )
                    finite(latent, "the calibration's encode of a frame alone")
                    latents.append(latent.contiguous())
                    ended = time.monotonic()
                    encodes.append(ended - begun[0])
                    begun[0] = ended

            enter("encode")
            if split:
                with _copied(where, width, height) as copy:

                    def read_and_copy(count: int) -> npt.NDArray[np.float32]:
                        frames = read(count)
                        copy.write(frames)
                        return frames

                    each(read_and_copy)
                write_checksums(where / "input.crc32", copy.checksums)
            else:
                each(read)
            sampled: list[float] = []
            for latent in latents:
                enter("dit", counted=False)
                started = time.monotonic()
                output = next(run.sample_windows(models, latent, [(0, 1)], 0))
                finite(output, "the calibration's window of a frame alone")
                del output
                sampled.append(time.monotonic() - started - drawn)
            enter("decode", counted=False)
            decodes: list[float] = []
            begun[0] = time.monotonic()

            def decode_each(follow: Callable[[int], npt.NDArray[np.float32]] | None) -> None:
                for latent in latents:
                    reference = None if follow is None else run.Following(follow, width, height)
                    run.decode_shot(
                        *(models, latent, 1, target, write, "the calibration", 0, reference),
                        tiles=plan.frame_decode_tiles,
                        store=None
                        if plan.frame_decode_tiles is None
                        else Scratch(where, plan.scratch_allowance),
                        tail_frames=plan.tail_frames,
                    )
                    ended = time.monotonic()
                    decodes.append(ended - begun[0])
                    begun[0] = ended

            if split:
                correction = Correction(where / "input.mkv", where / "input.crc32", width, height)
                with correction.reader(count) as follow:
                    decode_each(follow)
            else:
                decode_each(None)
            return latents, encodes, sampled, decodes

        def measure(write: Write) -> dict[Kind, Model]:
            # The warm-up, at the largest shapes, so that no measured step is the first at its
            # size: on an RTX 5090 at 1080p (2026-10-21), a job's windows came out 10-15% under
            # the estimate of a calibration warmed up on its 2-latent window alone. Each kind's
            # warm-up right before its measured steps.
            warm, _, warmed = encode(0, FRAMES)
            short = min(SHORT, longest)
            between = warm[:short].contiguous()
            # Each encode measured after a window, its change of phase timed with it, as most of
            # the run's encodes come: after a shot's windows, a segment's first shot's after the
            # decode before it (decided on 2026-10-22; on the cut lists of 12 sources, 61% of the
            # encodes after a window, 36 to 68% by source, a cartoon's the fewest, segments merging
            # shots up to 5 s). A window of SHORT latents, the cheapest. The second length by the
            # first's own rate, its change left out (_second_length).
            window(between)
            first, encoded_first, stepped_first = encode(1, FIRST)
            second = _second_length(stepped_first / FIRST, most, fits)
            lengths.append(second)
            if second == FRAMES and _small(FIRST_ENCODE, warmed):
                # The warm-up is the second length's own, its first-call cost long gone from a
                # call that long (decided on 2026-10-23: "the warm-up counted as a sample where
                # its first call's cost is small against it"): its steps less that cost, and the
                # change of phase the first length paid, which the warm-up, after no window,
                # didn't take as a run's encodes do (the phases' matching, decided on 2026-10-22).
                encoded = warmed - FIRST_ENCODE + (encoded_first - stepped_first)
                logger.debug(
                    "calibration: the encode's %d frames are the warm-up's, %.1f s less %.1f s of"
                    " first call, its change of phase added",
                    second,
                    warmed,
                    FIRST_ENCODE,
                )
            else:
                window(between)
                _, encoded, _ = encode(2, second)
            # The windows and the decodes each after a step of their own kind, as most of the
            # run's are, the first of a kind after a change of phase paying its term besides
            # (timing.units_of; decided on 2026-10-22: measured each after a change of phase, at
            # 720p on an RTX 5090, a decode came out at 0.247 s a frame, where the job's own took
            # 0.205, and --plan said 18% over).
            repeated = torch.cat([warm] * -(-longest // warm.shape[0]))
            warmed_window = window(repeated[:longest].contiguous())
            # The noise's draw, timed alone on the longest window's latent: a run's first window
            # draws its whole run's (shot_pass.sample_windows), about 1 us a token on a desktop's
            # CPU (sampling.drawn's figure), which a window of the calibration pays for its own
            # tokens.
            begun = time.monotonic()
            draw(models, repeated[:longest].contiguous(), 0)
            drawing = (time.monotonic() - begun) / (longest * per_latent)
            sizes = [short]
            timed = [window(repeated[:short].contiguous())]
            if longest != short:
                # The longer window: the warm-up's own where that call is long enough for its
                # cost to be small against it (the process's first window was the unmeasured
                # one before the encodes, so nothing is taken out of it), else the longest that
                # takes about SECONDS (decided on 2026-10-23). With blocks swapped that warm-up is
                # never the sample, but its length is still the longer one: a window of the job's
                # longest timed again after it (decided on 2026-12-01 and 2026-12-02). The
                # warm-up taken so put the rate at 1.29 to 1.64 times the run's on the RTX 5090,
                # 27 to 36 blocks swapped, its first call 9 to 15 s over the run's rate against
                # FIRST_WINDOW's 1.5 (4 jobs; 1.03 to 1.08 on the 96 GB card with 10 to 27
                # swapped, 9 jobs), and a plan at `maximum` 18% long, its windows 904 s against
                # 561 run (impl-wsl2-12). A shorter length chosen by time can't stand for it: a
                # token's time grows with the window's tokens (on the 96 GB card, 0.055 ms from 2
                # to 30 latents at 1080p and 0.068 to 0.070 at its 167, 10 blocks swapped; 0.067
                # at 4K's 21, 26 swapped), and a 1080p job's 30 latents chosen by time priced its
                # windows of 165 and 167 latents at 203.6 s against 245.2 s run, 17% short,
                # where the warm-up as the sample had been 3% long (impl-box-17). Its cost: one
                # more window of the job's longest, 30 to 100 s, only where blocks are swapped.
                taken = _small(FIRST_WINDOW, warmed_window)
                if taken and not plan.swapped:
                    size, seconds = longest, warmed_window
                    logger.debug(
                        "calibration: the window's %d latents are the warm-up's, %.1f s",
                        size,
                        seconds,
                    )
                else:
                    if taken:
                        size = longest
                        logger.debug(
                            "calibration: the window's longer length, %d latents of the job's %d"
                            " (the warm-up %.1f s), the warm-up not its sample: %d blocks"
                            " swapped, a window of its length timed again",
                            *(size, longest, warmed_window, plan.swapped),
                        )
                    else:
                        size = _longer_window(timed[0], longest, warmed_window)
                        logger.debug(
                            "calibration: the window's longer length, %d latents of the job's %d,"
                            " by time (%.1f s for %d, %.1f s for %d)",
                            *(size, longest, timed[0], short, warmed_window, longest),
                        )
                    seconds = window(repeated[:size].contiguous())
                sizes.append(size)
                timed.append(seconds)
            # The warm-up's shot decoded twice: its 13 frames are the decode's largest.
            decode(0, warm, FRAMES, write)
            decoded_first = decode(1, first, FIRST, write)
            decoded = decode(0, warm, FRAMES, write)
            # The DiT's phase entered three times by the steps, each from the encode's, as a run's
            # windows enter it but a resumed run's first; twice, not three, where the encode's
            # warm-up is counted as the second length (above): the window and the encode of
            # that length are not made (the review of 2026-10-29, LOW 4). The decode's once:
            # entered again from the DiT's, alone, the change into the DiT's phase from the
            # decode's not counted. The models left in the decode's phase, where the job's units
            # start.
            enter("dit", counted=False)
            enter("decode")
            frames_alone: dict[Kind, Model] = {}
            if alone:
                # The first frame alone at its shapes unmeasured, then the frames measured, after
                # the warm-up's window of one latent as a run's encodes come after a window. The
                # models are left in the decode's phase, the last step's.
                drawn = drawing * per_latent
                [first_alone], _, _, _ = _alone(10, 1, write, drawn, None)
                _, encodes, sampled, decodes = _alone(11, ALONE_FRAMES, write, drawn, first_alone)
                frames_alone = {
                    ALONE["encode"]: _fit(
                        [(1, encodes[0]), (ALONE_FRAMES, sum(encodes))], "an encode of frames alone"
                    ),
                    ALONE["window"]: Model(0.0, sum(sampled) / (ALONE_FRAMES * per_latent)),
                    ALONE["decode"]: _fit(
                        [(1, decodes[0]), (ALONE_FRAMES, sum(decodes))], "a decode of frames alone"
                    ),
                }
            # A window less its own draw, which the units count apart.
            windows = [
                (size * per_latent, seconds - drawing * size * per_latent)
                for size, seconds in zip(sizes, timed, strict=True)
            ]
            fitted: dict[Kind, Model] = {
                "encode": _fit([(FIRST, encoded_first), (second, encoded)], "the encode"),
                "window": _fit(windows, "the window"),
                "decode": _fit([(FIRST, decoded_first), (FRAMES, decoded)], "the decode"),
                "draw": Model(0.0, drawing),
            }
            for phase, seconds in entered.items():
                fitted[ENTER[phase]] = Model(statistics.median(seconds) if seconds else 0.0, 0.0)
            fitted.update(frames_alone)
            return fitted

        if writer is None:
            fitted = measure(_dropped)
        else:
            # One output for the calibration's decodes, as a segment's shots share theirs.
            with writer(scratch / "output") as output:
                fitted = measure(output.write)
    seconds = time.monotonic() - started
    compiling.report_late("the calibration")
    said: tuple[tuple[str, Kind, int, str], ...] = (
        ("an encode, its change of phase in its constant,", "encode", 1, "s a frame"),
        ("a window", "window", 1000, "ms a token"),
        ("a decode", "decode", 1, "s a frame"),
    )
    # What it is for and how long it took at every run; the figures, each kind's constant and
    # rate, under --verbose (DESIGN.md, Architecture, What it prints, decided on 2026-10-29: "the
    # calibration's figures ... under --verbose, its line saying what it is for and how long it
    # took").
    logger.info(
        "time estimates: the job's own steps timed once, in %.1f s, for the time left and --until",
        spent(seconds),
    )
    logger.debug(
        "time estimates calibrated, encodes of %d and %d frames: %s; entering the DiT's"
        " phase and the decode %.2f and %.2f s; the noise's draw %.2f us a token",
        FIRST,
        lengths[0],
        "; ".join(
            f"{name} {fitted[kind].constant:.2f} s and {fitted[kind].rate * scale:.3f} {unit}"
            for name, kind, scale, unit in said
        ),
        *(fitted[ENTER[phase]].constant for phase in ("dit", "decode")),
        fitted["draw"].rate * 1e6,
    )
    if alone:
        logger.debug(
            "time estimates calibrated on %d frames alone: an encode %.2f s and %.3f s a frame; a"
            " window %.3f ms a token; a decode %.2f s and %.3f s a frame",
            ALONE_FRAMES,
            fitted[ALONE["encode"]].constant,
            fitted[ALONE["encode"]].rate,
            fitted[ALONE["window"]].rate * 1000,
            fitted[ALONE["decode"]].constant,
            fitted[ALONE["decode"]].rate,
        )
    return Calibrated(Clock(fitted), seconds)


def _dropped(frames: npt.NDArray[np.float32]) -> None:
    """A write that keeps nothing: a calibration given no writer."""


def _reader(
    source: Callable[[int], npt.NDArray[np.uint16]],
) -> Callable[[int], npt.NDArray[np.float32]]:
    """read(n), giving the source's next n frames as the encode asks for them, as run.Inputs gives
    a shot's: through the reader's conversion to float (decode.to_float32), never more of them
    held than the encode's slice (a review's finding: an encode's whole length read first held
    12.4 MB a frame at 1080p beyond what the plan counts, the second length up to 3 s of them)."""

    def read(count: int) -> npt.NDArray[np.float32]:
        return to_float32(source(count))

    return read


@contextmanager
def _copied(where: Path, width: int, height: int) -> Generator[FFV1Writer]:
    """The writer of a calibration's input copy in `where`, as run._copying writes a shot's."""
    with FFV1Writer(where / "input.mkv", "gbrp16le", width, height, RATE, Tags()) as copy:
        yield copy


def _fit(measures: Sequence[tuple[int, float]], kind: str = "a kind") -> Model:
    """The model through a calibration's measures of one kind, each a size and its seconds, the
    longest last: the line through the shortest and the longest. One size alone gives a rate
    alone; so do two whose line would start under zero or run flat, the times' own scatter
    showing in place of a constant, the longest then taken alone."""
    size, seconds = measures[-1]
    if len(measures) > 1:
        short, quick = measures[0]
        rate = (seconds - quick) / (size - short)
        constant = quick - rate * short
        if rate > 0 and constant >= 0:
            return Model(constant, rate)
        # The calibration's working, not its result: at debug, under --verbose (DESIGN.md,
        # Architecture, What it prints, decided on 2026-10-28; built on 2026-10-29). The result
        # line (calibrate's) says the constants in any case.
        logger.debug(
            "time estimates: %s's two lengths, %s, give no line with a constant of 0 or more and"
            " a rate above 0: its longest alone taken, a rate without a constant",
            kind,
            ", ".join(f"{size} in {seconds:.3f} s" for size, seconds in measures),
        )
    return Model(0.0, seconds / size)


def _second_length(per_frame: float, most: int | None, fits: Callable[[int], bool]) -> int:
    """The encode's second length, in frames (calibrate): about SECONDS at per_frame, its first
    length's seconds a frame, on the VAE's grid of 4n + 1 frames (frames.padded_length); no more
    than `most`, the job's longest run, nor than what `fits`, a tiled encode's scratch in the plan's
    memory; never fewer than FRAMES (decided on 2026-10-22: at 4K, an encode's 13 frames take
    more than SECONDS)."""
    wanted = FRAMES if per_frame <= 0 else SECONDS / per_frame
    count = 4 * max(round((wanted - 1) / 4), 0) + 1
    if most is not None:
        count = min(count, 4 * ((max(most, 1) - 1) // 4) + 1)
    while count > FRAMES and not fits(count):
        count -= 4
    return max(count, FRAMES)


def _small(first_call: float, seconds: float) -> bool:
    """Whether a process's first call's extra cost, `first_call` seconds, is small against a
    warm-up's call of `seconds` (SMALL of it, or less)."""
    return first_call < SMALL * seconds


def _longer_window(short_seconds: float, longest: int, warmed: float) -> int:
    """A window's longer length by time, in latents (calibrate), the encode's rule
    (_second_length): the longest that takes about SECONDS, no more than the job's `longest`, and
    never fewer than ATTENTION latents (or `longest` if fewer): the vendored attention window grows
    with the window's length up to there (vendor/models/dit_7b/window.py:35), which a line through
    two short lengths under-predicts. Its time is predicted by the line through the
    SHORT latents' window, `short_seconds`, and the warm-up's window of `longest`, `warmed`, whose
    slope leaves a window's constant out of its rate (the constant is a third of a 2-latent window
    at 540p: _fit's note), as one latent's time would not. A warm-up first at its size runs over,
    so the length comes out short, never long. Where the line is flat or down, the SHORT latents'
    time a latent is the rate.

    Taken only where the warm-up is too short to be the sample (_small false): a warm-up long
    enough, blocks swapped or not, gives `longest` itself, never a length by time (decided on
    2026-12-02). A token's time grows with the window's tokens (on the 96 GB card, 0.055 ms from
    2 to 30 latents at 1080p and 0.068 to 0.070 at its 167, 10 blocks swapped; 0.067 at 4K's 21,
    26 swapped), so a line from a shorter length prices the longest short: a 1080p job's 30 latents
    of its 167, chosen so with blocks swapped, priced its windows at 203.6 s against 245.2 s
    run, 17% short, where the warm-up as the sample had been 3% long (impl-box-17). With blocks
    swapped the warm-up's length is timed again after it, one more window of the job's longest,
    30 to 100 s."""
    slope = (warmed - short_seconds) / (longest - SHORT)
    if slope > 0:
        wanted = SHORT + (SECONDS - short_seconds) / slope
    else:
        wanted = SECONDS * SHORT / short_seconds if short_seconds > 0 else longest
    return min(longest, max(ATTENTION, round(wanted)))
