"""Command line: options and logging."""

import argparse
import datetime
import faulthandler
import logging
import math
import os
import re
import shlex
import shutil
import signal
import sys
import threading
import time
import warnings
from bisect import bisect_right
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from fractions import Fraction
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

import stills
import stop as stopping
from cuts import PLAYLISTS, playlist_path, write_playlists
from disk import RAW_BYTES
from job import (
    DEFAULT_RESOLUTION,
    ENCODE_SEED_OFFSET,
    MIN_SEGMENT,
    QUALITY,
    SEED_LIMIT,
    default_smaller,
    each_frame,
    layout_of,
)
from media.conversion import DEBAND, MATRICES
from media.ffmpeg import MediaError
from media.writer import FORMATS
from seedvr2x import waiting
from seedvr2x.clock import sample, spent, spoken, taking, wall
from seedvr2x.pull import DETECTOR, REPO
from seedvr2x.shotcuts import POSSIBLE, THRESHOLD
from seedvr2x.shotruns import planned_runs, shot_levels
from stills import BARE_PLAN, PNG8
from stop import Deadline, Stop, Stopped, Terminated, deadline, terminable

if TYPE_CHECKING:
    import torch

    from calibration import Calibrated
    from disk import Disk
    from job import OutputSegment
    from manifest import Manifest
    from media.index import FrameIndex
    from media.source import Declared, FirstPass, Source
    from media.writer import Writer
    from seedvr2x.errors import JobError, ModelChanged
    from seedvr2x.model import Models
    from seedvr2x.passes import Compilation, FrameTiles, ModelPlan, Plan
    from seedvr2x.pull import ModelFile, ModelFiles
    from seedvr2x.record import Record
    from seedvr2x.shot_plan import Peaks, Pins, PlanError
    from seedvr2x.shotcuts import Cut
    from seedvr2x.shots import Shot
    from seedvr2x.weights import Architecture
    from timing import Clock, Unit

# Video file names, other than Matroska's, that -o refuses: the finished file is a .mkv path, the
# one container the output segments are assembled into (_output), and anything else names the
# directory of the output segments, which such a name would only hide.
VIDEO_SUFFIXES = frozenset(
    {".mp4", ".mov", ".m4v", ".avi", ".webm", ".ts", ".m2ts", ".mts", ".mxf", ".nut", ".mpg"}
)

# What a video job takes where --format and --quality are not given: the parser has no default for
# either (DESIGN.md, Still images), so that a picture, which takes neither, tells one given from one
# not; _run puts these in args at the video path's start, where every reader then finds them.
DEFAULT_FORMAT = "yuv420p10le"
DEFAULT_QUALITY = "standard"

# The CLI's loggers sit under `cli.` (this one is cli.main), beside the library's `seedvr2x.`; both
# reach the root handler _logging installs (DESIGN.md, Repository and apps).
logger = logging.getLogger("cli.main")

# What a line seedvr2x prints starts with (DESIGN.md, Architecture, What it prints): the time of
# day, then a warning's WARNING or an error's ERROR, then the message; under --verbose, the date
# and the milliseconds, every level's name and the logger's (_Lines).
VERBOSE_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class _Lines(logging.Formatter):
    """A line as seedvr2x prints it, but under --verbose (VERBOSE_FORMAT): "23:05:12 plan: ...",
    "23:05:12 WARNING ...", "23:05:12 ERROR ...", the time of day to the second; a level under
    WARNING not named, a level from it up by its name (CRITICAL as itself).

    The time of day alone says nothing of the day or of the zone: the night the clocks went back,
    02:00 to 02:59 came twice. So a line of the log that finds the date changed since the one
    before it, or the local zone's offset from UTC, is preceded by a line saying so (DESIGN.md,
    Architecture, What it prints, decided on 2026-10-28; built on 2026-10-29). The first line
    says nothing: there is nothing to have changed from.

    PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md leaves open where the change is looked for):
    at each line logged, by the line's own time, so that a unit of 30 minutes crossing midnight
    is said at its end, before the line that ends it, with that line's time of day; no thread
    watches the clock in between."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(message)s", datefmt="%H:%M:%S")
        self._named = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
        # The date (year, month, day) and the offset from UTC, in seconds, of the line before.
        self._seen: tuple[tuple[int, int, int], int] | None = None

    def format(self, record: logging.LogRecord) -> str:
        local = time.localtime(record.created)
        day, offset = (local.tm_year, local.tm_mon, local.tm_mday), local.tm_gmtoff
        before, self._seen = self._seen, (day, offset)
        said = ""
        if before is not None:
            stamp = time.strftime("%H:%M:%S", local)
            if offset != before[1]:
                said += (
                    f"{stamp} the clocks changed: the local time is now UTC{_offset(offset)}"
                    f" (it was UTC{_offset(before[1])}), the times of day below in the new one\n"
                )
            if day != before[0]:
                said += f"{stamp} the date is now {time.strftime('%a %d %b %Y', local)}\n"
        if record.levelno >= logging.WARNING:
            return said + self._named.format(record)
        return said + super().format(record)


def _offset(seconds: int) -> str:
    """A zone's offset from UTC as "+01:00" (to the minute)."""
    sign = "-" if seconds < 0 else "+"
    minutes = abs(seconds) // 60
    return f"{sign}{minutes // 60:02d}:{minutes % 60:02d}"


def _sampled(record: logging.LogRecord) -> bool:
    """A logging filter that lets every line through and reads both clocks (clock.sample)."""
    sample()
    return True


def _logging(verbose: bool) -> None:
    """seedvr2x's lines on stderr, at debug level and in VERBOSE_FORMAT under --verbose, else
    from INFO up as _Lines has them."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(VERBOSE_FORMAT) if verbose else _Lines())
    # A reading of both clocks at every line, so that a duration said before the run has measured
    # its clock's ratio is the wall clock's own, as the lines' times are (clock.py; DESIGN.md,
    # Architecture, What it prints, decided on 2026-10-29).
    handler.addFilter(_sampled)
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=[handler])


def _torch_lines(verbose: bool) -> None:
    """torch's own C++ lines, c10's log, out of the default output (DESIGN.md, Architecture, What
    it prints, decided on 2026-10-23; built on 2026-10-29): where it is the allocator (Windows
    itself's default, and Linux's before 2026-11-12, or a user's setting), cudaMallocAsync prints
    "[W1023 00:04:28.18… CUDAMallocAsyncAllocator.cpp:377] [cudaMallocAsync]
    recovered from an allocation failure by trimming the pool and retrying" each time it trims,
    108 times in a 2-hour job, no Python warning carrying them. c10 reads TORCH_CPP_LOG_LEVEL once,
    as torch is imported (libc10: INFO, WARNING, ERROR or FATAL, or 0 to 3): ERROR keeps a
    warning out and an error in. So it is set here, at the command line's entry, before anything
    imports torch: main imports none (tests/test_cli.py holds it so), and the first
    import is the run's own, from memory.startup's neighbours (model, run, detector), in `_run`.
    Under --verbose the variable is left alone, c10's default (warnings shown). The user's own
    setting wins in both: a variable already set is never overwritten, and a process running
    with it set shows what they chose."""
    if not verbose:
        os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")


# The logger Python's own warnings go through (_warnings_in_lines): the standard library's name
# for them (logging.captureWarnings).
WARNINGS = logging.getLogger("py.warnings")


@contextmanager
def _warnings_in_lines() -> Generator[None]:
    """Python's own warnings (warnings.warn: torch's, a library's, the vendored model's) through
    seedvr2x's lines, each a line of its own, "23:05:12 WARNING UserWarning: ... (file.py:12)",
    where Python prints its own form, two lines, the second the source's (DESIGN.md,
    Architecture, What it prints, decided on 2026-10-21). Set in the CLI's entry points (main,
    verify), once the lines are (_logging), and restored on the way out, so that whatever showed
    them before shows them again: pytest's own capture of the tests' in-process runs, after the
    run. Python's filters stand, which show a warning once a place by default. A download's
    progress bar is no warning, and keeps its own form. The category's name and the place in
    parentheses, as Python gives them (DESIGN.md, Architecture, What it prints, built on
    2026-10-22)."""
    shown = warnings.showwarning

    def show(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: object = None,
        line: str | None = None,
    ) -> None:
        # One line, a message of several joined (the review, 2026-10-21).
        text = " ".join(part.strip() for part in str(message).splitlines() if part.strip())
        WARNINGS.warning("%s: %s (%s:%d)", category.__name__, text, filename, lineno)

    warnings.showwarning = show
    try:
        yield
    finally:
        warnings.showwarning = shown


def _pillow_size_warning_off() -> None:
    """Silence Pillow's DecompressionBombWarning for the whole process: a picture over
    Image.MAX_IMAGE_PIXELS (89,478,485 pixels at Pillow 12.3) and up to twice that is read, with a
    line of seedvr2x's own (seedvr2x/picture.py, _say_large), where Pillow's warning says
    "could be decompression bomb DOS attack" of a photo from a phone (DESIGN.md, Still images).
    The filter is installed here, once, at startup before any thread, and not by the library around
    each read: warnings.catch_warnings swaps the module's global filters and is not safe on
    several threads (Python 3.13), which the image server reads pictures on; the server installs
    the same filter at its own start. Pillow's limit itself is left as it is, and a picture over
    twice it is refused (an exception, no warning). The filter goes in front of the user's -W
    options and PYTHONWARNINGS: the line replaces the warning."""
    from PIL import Image

    warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)


# The exit status of a run stopped by --until (DESIGN.md, Pause and resume, Stopping): sysexits.h's
# EX_TEMPFAIL, "try again later", so that a script tells a job to run again from a finished one
# (0) and from a Ctrl-C (130).
EX_TEMPFAIL = 75


# Windows has no SIGUSR1 (signal.SIGUSR1 is missing there): the stacks on a signal are POSIX's
# (DESIGN.md, Allocator, the hang of 2026-11-06), not built on Windows (AGENTS.md).
HAS_SIGUSR1 = hasattr(signal, "SIGUSR1")


def command() -> int:
    """The seedvr2x script (the pyproject's `seedvr2x = "main:command"`): main, which owns its
    process and ends it at once on a stop at once or a CUDA error (main's owns_process)."""
    return main(owns_process=True)


def main(argv: list[str] | None = None, *, owns_process: bool = False) -> int:
    """Run seedvr2x with argv (sys.argv[1:] when None) and return the exit status. With
    owns_process (command alone sets it), a stop at once (a second Ctrl-C, SIGTERM) and a CUDA
    error other than out of memory end the process once their own work is done (_end), and
    main never returns from them. There too a thread watches for a stop at once that needs no
    main thread (stop.Watch): a main thread held in one call in C, which answers no signal.
    Either way a stop at once that Python swallows (a finalizer's) is caught (stop.never_lost)."""
    if not owns_process:
        with stopping.never_lost():
            return _main(argv, owns_process)
    with stopping.Watch(_flush, WATCH_ALSO), stopping.Closing(_flush), stopping.never_lost():
        try:
            status = _main(argv, owns_process)
        except BaseException as error:
            if not stopping.closed():
                raise
            # Ended below, never by Python's exit: a Ctrl-Break the run's stops didn't take (the
            # options read, seedvr2x verify) or an error the run raised as the console closed.
            if isinstance(error, Terminated):
                logger.error("stopped at once (%s)", error.how)
                status = 143
            else:
                logger.error("the run failed as the console closed: %r", error, exc_info=error)
                status = 1
    if stopping.closed():
        # Windows' console closed: Python's own exit, with torch's libraries loaded, ended the
        # process with 0 (natively, 2026-11-09); stop.end_process keeps the status. Watch and
        # Closing gave Python's handlers back: the stops ignored first, as at every _end.
        _ignore_stops()
        _end(status)
    return status


# What a stall's line says of the repeated signal (waiting.held), in the command's words; the
# Ctrl-C is counted as stop.Watch counts it (the first only stops after the unit).
WATCH_ALSO = (
    f"if the main thread answers nothing, {'Ctrl-Break' if sys.platform == 'win32' else 'SIGTERM'}"
    " twice or Ctrl-C three times ends the process from another thread"
)


def _main(argv: list[str] | None, owns_process: bool) -> int:
    # Hugging Face's telemetry off unless the user set it (DESIGN.md, Weights). huggingface_hub
    # reads the variable once, when imported (constants.py:244-248 in 1.33.0), by seedvr2x/pull.py's
    # lookup in the cache or by diffusers, which the vendored model imports: both after this line,
    # where every entry starts (seedvr2x, seedvr2x verify). Without it, every
    # request the library makes names torch's version and the AI agent it detects running it, from a
    # registry it fetches from the Hub's /api/agent-harnesses at most once a day and writes to
    # HF_HOME/.agent_harnesses.json (utils/_headers.py:183-189, utils/_detect_agent.py:143-163,
    # 180-203).
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if owns_process and HAS_SIGUSR1 and sys.platform != "win32":
        # (The platform test beside the constant: pyright narrows it, so that the Windows
        # platform's check sees no signal.SIGUSR1 here.)
        # Every thread's Python stack on SIGUSR1, to stderr, the run going on (DESIGN.md,
        # Allocator, the hang of 2026-11-06, which had none to show): faulthandler's handler is
        # C's, so it answers with the main thread inside a CUDA call too.
        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["verify"]:
        return verify(argv[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    _logging(args.verbose)
    _torch_lines(args.verbose)
    _pillow_size_warning_off()
    # A stop at once, a second Ctrl-C or SIGTERM during the run (stop.py), SIGTERM during
    # the model files' fetch (stop.terminable), or Ctrl-C before the run: what is kept is what the
    # manifest says, and the same command resumes.
    # Each ends the process (_end) inside its except block, while the exception's traceback still
    # holds the run's frames: released, they free the models, whose pinned memory's finalizer
    # (blockswap.HostCopy) calls cudaHostUnregister, which waits on the GPU's work.
    with _warnings_in_lines():
        try:
            return _unlost(lambda: _run(args))
        except KeyboardInterrupt as error:
            return _stopped_at_once("Ctrl-C", 130, error, owns_process)
        except Terminated as error:
            # SIGTERM, or on Windows Ctrl-Break or the console's close, its twins there.
            return _stopped_at_once(error.how, 143, error, owns_process)
        except Exception as error:
            # A file Windows wouldn't change or read while another program held it, where no
            # refusal of the run's own said it (media.files.refused: a change or removal said
            # as one, a denied read as a read; replace_whole's are HeldFile, refused with
            # what is kept): its words, never a traceback; status 1, ended as below once CUDA was
            # used.
            from media.files import refused as windows_refusal

            refused = windows_refusal(error) if isinstance(error, OSError) else None
            if refused is not None:
                logger.error("%s", refused)
                if owns_process and waiting.cuda_used():
                    _ignore_stops()
                    _end(1)
                return 1
            # Any error once CUDA was used ends through here, not through Python's teardown,
            # which can wait on a stalled GPU forever (impl-stop's R2 hung there after a
            # TypeError; DESIGN.md, Allocator, "Out of the stop's reach"). The command's expected
            # refusals return a status from _run and never get here; what escapes it is a bug,
            # or a CUDA error. Without CUDA, or in process (main(argv)), as before.
            if not (owns_process and (waiting.cuda_used() or waiting.cuda_failed(error))):
                raise
            _ignore_stops()
            # What is kept is the job's to say (a picture's run keeps nothing): MANUAL.md says
            # a video job's units are.
            if waiting.cuda_failed(error):
                logger.error(
                    "the run failed on a CUDA error, after which the GPU's work may never end:"
                    " %s; the process ends without waiting for the GPU",
                    error,
                    exc_info=error,
                )
            else:
                logger.error(
                    "the run failed: %s; the process ends without waiting for the GPU",
                    error,
                    exc_info=error,
                )
            _end(1)
        finally:
            _unmake()
            _unlock()


def _unlost(work: Callable[[], int]) -> int:
    """work's status; or, where a stop at once was swallowed by Python while it ran and nothing
    raised it anew (stop.again), that stop, raised in place of the status or of the error that
    ended the run meanwhile: the run ends as the stop does, its line, its status and its
    cleanup."""
    try:
        status = work()
    except Exception as error:
        stopping.again(error)
        raise
    stopping.again()
    return status


def _stopped_at_once(how: str, status: int, error: BaseException, owns_process: bool) -> int:
    """A stop at once (stop.py), said: its status, or the process ended (_end) where main owns it
    and the process has used CUDA, the line saying it ends without waiting for the GPU and, where
    the stop came inside a wait on it, how long that wait had lasted (waiting.ended)."""
    # The statuses 130 and 143 are 128 plus the signal, POSIX's convention for a process ended by
    # one; Windows has none, and seedvr2x keeps the same numbers there.
    if not (owns_process and waiting.cuda_used()):
        logger.error("stopped at once (%s)", how)
        return status
    _ignore_stops()
    ended = waiting.ended_by(error)
    if ended is not None:
        logger.error(
            "stopped at once (%s), %s into a wait on the GPU; the process ends without waiting"
            " for it",
            how,
            spoken(spent(ended.seconds)),
        )
    else:
        logger.error("stopped at once (%s); the process ends without waiting for the GPU", how)
    _end(status)


def _ignore_stops() -> None:
    """Ctrl-C and SIGTERM (Ctrl-Break too on Windows: stop.AT_ONCE) ignored from here to the end:
    Stop gave Python's handlers back as the run unwound, and another Ctrl-C would raise inside
    _end, the teardown it skips run after all."""
    for number in (signal.SIGINT, *stopping.AT_ONCE):
        signal.signal(number, signal.SIG_IGN)


def _end(status: int) -> NoReturn:
    """End the process with status once its own work is done: the work directories this run
    made and left empty removed, its locks released, the lines logged flushed and print's buffers
    with them. Python's teardown and CUDA's are skipped (stop.end_process), which can wait on the
    GPU's work: the place-study night's hang (2026-11-06) logged its stop at once, then stayed 20 s
    with its card's memory held until it was killed, a normal exit of that job taking 1.4 s at
    most. What they would have done the kernel does: the locks' descriptors closed, the memory
    pinned and the card's given back, ffmpeg's processes killed by their parent's death
    (media/ffmpeg.py: PDEATHSIG on Linux; on Windows seedvr2x is in a Job Object that kills its
    children when it ends, _in_a_job). The writers and readers
    were stopped by the unwinding (media/writer.py's abort, run.Inputs)."""
    # Once, with the stop watcher's own ending (stop.Watch), whichever gets here first.
    stopping.ending()
    _flush()
    stopping.end_process(status)


def _flush() -> None:
    """What ending the process takes besides os._exit, and needs no main thread (stop.Watch runs
    it from its thread): the segment commands running killed (media/writer.end_commands: the
    unwinding that stops them never comes from there), the work directories removed, the locks
    released, the lines logged and print's buffers flushed."""
    from media.writer import end_commands

    end_commands()
    _unmake()
    _unlock()
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        with suppress(Exception):
            stream.flush()


def _parser() -> argparse.ArgumentParser:
    """The command's options (stills.py classifies each one for a picture; tests/test_still_cli.py
    walks them)."""
    parser = argparse.ArgumentParser(
        prog="seedvr2x",
        description="SeedVR2 video upscaler for long runs.",
        epilog="seedvr2x verify OUTPUT checks every frame of a job's output against the checksums"
        " written with it (seedvr2x verify --help). SIGUSR1 prints every thread's stack to"
        " stderr, the run going on",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('seedvr2x')}")
    parser.add_argument(
        "input",
        type=Path,
        help="the source: one video file, or one picture (PNG, JPEG, WebP, TIFF, BMP or a GIF of"
        " one frame), told by the file's content, never by its name",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="a .mkv path: the finished file, the upscaled video with the source's other streams"
        " (audio, subtitles, chapters, attachments), assembled from the output segments once"
        " they are all done; they and the job's other files wait in PATH.work beside it, removed"
        " once the file is whole, and the same command resumes a job stopped before. Else a new"
        " or empty directory: the output segments (FFV1 files, or PNG directories) and their"
        " manifest, the source cut at its shots, merged to --min-segment, never assembled. A"
        " picture goes to a new .png file (16 bits; --format png8: 8) or a new .webp file"
        " (lossless, 8 bits, no --format), nothing replaced",
    )
    # yuv420p10le by default (DESIGN.md, Output): what every encoder takes, converted here by
    # zscale, exactly, rather than later by sptenc's swscale (16-bit white at 943, not 940). The
    # sizes per hour of 1080p at 24000/1001: DESIGN.md, Output, Master sizes (milestone 5).
    # No default in the parser (DESIGN.md, Still images: "--format, --quality and --min-segment
    # have no value by default, so that one given is told from its default"): a picture refuses a
    # video's, and the video path takes DEFAULT_FORMAT where it reads the option (_run).
    parser.add_argument(
        "--format",
        choices=(*FORMATS, PNG8),
        help="output format (default: yuv420p10le): yuv420p10le, FFV1 master in 10-bit YUV 4:2:0"
        " (BT.709 at HD sizes, limited range), what encoders take, converted here exactly by"
        " zscale (white at 940), about 100-135 GiB per hour of 1080p; gbrp16le, FFV1 master in"
        " 16-bit RGB, for precision work, tests and scoring on short samples, 540-690 GiB per hour"
        " of 1080p with colour correction; png, 16-bit PNG; png8, for a picture alone, an 8-bit PNG"
        " (a picture's png is 16-bit); a picture's .webp output takes no --format (lossless, 8"
        " bits)",
    )
    # DESIGN.md, Output, Writer: seedvr2x owns no encoder flags; how the output is compressed
    # during the run is the user's own command, one run per output segment.
    parser.add_argument(
        "--segment-cmd",
        metavar="CMD",
        help="write each output segment with the command CMD, run by the shell (/bin/sh; cmd.exe"
        " on Windows) once per segment, in"
        " place of the FFV1 writer: it reads the segment on stdin, lossless and tagged, in the"
        " master's format (the FFV1 stream --format names, in Matroska: yuv420p10le by default,"
        " so that an encoder converts nothing), and writes the file seedvr2x names, which {out}"
        " stands for, quoted for the shell: --segment-cmd 'ffmpeg -i - -c:v libx265 -crf 16"
        " {out}'. seedvr2x never parses CMD: it tries it on a few black frames before any work,"
        " then checks its exit status and the frames its file holds, and keeps no checksums of"
        " them. A directory -o then holds what CMD wrote, and a .mkv path is assembled from it;"
        " a failing CMD stops the run at its segment, which the same command resumes. A setting:"
        " another CMD is another job. Refused with --format png",
    )
    # Optional (DESIGN.md, Weights, decided 2026-10-09): without it, seedvr2x's own files come
    # from Hugging Face's cache, pulled from its repo when missing (seedvr2x/pull.py).
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="a directory holding the model files, each read there by its name, the shot"
        f" detector's {DETECTOR} among them unless --cuts is given; nothing is downloaded."
        " Without it, --dit-model and --vae-model name seedvr2x's own files, taken from Hugging"
        f" Face's cache (HF_HOME moves it) with the shot detector's, downloaded into it from {REPO}"
        " at a pinned revision when missing (HF_HUB_OFFLINE keeps the network out). Either way,"
        " seedvr2x's own files are checked by their pinned size and SHA-256",
    )
    # The sharp 7B by default, on the user's eyes: preferred or alike on 67 of 75 windows
    # (DESIGN.md, Weights). A file is recognised by its tensors, not its name (seedvr2x/weights.py).
    # float16 stays the default, int8 and the dynamic GGUF options (DESIGN.md, Weights, "int8
    # before v0.1.0 is tagged", "The dynamic GGUF before v0.1.0 too").
    parser.add_argument(
        "--dit-model",
        default="seedvr2x_ema_7b_sharp_fp16.safetensors",
        help="the DiT's file: SeedVR2's 7B DiT, regular or sharp, in fp16, in int8 (seedvr2x's"
        " int8 files: half the DiT's weights, multiplied in 8 bits) or in seedvr2x's dynamic"
        " GGUF (under a third of fp16's weights: about 4.5 GiB of pinned system memory in place"
        " of 15, a swap moving a third of the bytes; a little slower than fp16, and no less VRAM"
        " where the VAE's floor binds), recognised by its tensors; without --model-dir,"
        " seedvr2x_ema_7b_fp16.safetensors, seedvr2x_ema_7b_int8_convrot.safetensors,"
        " seedvr2x_ema_7b_sharp_int8_convrot.safetensors, seedvr2x_ema_7b_dyn.gguf,"
        " seedvr2x_ema_7b_sharp_dyn.gguf or the default (default: %(default)s, the sharp 7B)",
    )
    parser.add_argument(
        "--vae-model",
        default="seedvr2x_ema_vae_fp16.safetensors",
        help="the VAE's file: SeedVR2's VAE in fp16, recognised by its tensors (default:"
        " %(default)s)",
    )
    parser.add_argument(
        "--resolution",
        type=_positive,
        # No value, so that a size given is told from the default (the size line, job.
        # default_smaller): each path takes DEFAULT_RESOLUTION where it reads the option.
        help="short side of the output, square pixels at the source's display aspect"
        f" (default: {DEFAULT_RESOLUTION})",
    )
    # Without it, the shot detector runs in the first pass, its probabilities recorded, and the
    # cuts derive from them and --cut-threshold (DESIGN.md, Shot detection).
    parser.add_argument(
        "--cuts",
        type=Path,
        metavar="FILE",
        help="cut list: the first frame of each shot but the first, one frame number per line,"
        " counted from 0, # comments; a --quality level after the number marks that shot's level"
        " (a line '0 LEVEL' the first shot's), the other numbers and times after it ignored, as"
        " --plan writes it;"
        " frame numbers count the source's frames as seedvr2x counts them, a missing frame's"
        " filled place among them;"
        " in place of the shot detector (default: the cuts TransNetV2 detects, see"
        " --cut-threshold)",
    )
    # The user's proposal, 2026-10-06 (DESIGN.md, Shot detection): erring lower is the cheaper
    # mistake, a miss costing fidelity on four cuts of six, a false cut at most a low-frequency
    # step on a continuous shot (research/docs/cuts.md, What it means for shot detection).
    parser.add_argument(
        "--cut-threshold",
        type=_threshold,
        metavar="P",
        help="the shot detector's threshold, a probability above 0 and at most 1: a cut after the"
        " peak of each run of frames reaching it; lower where cuts go missing, higher where false"
        f" ones show (default: {THRESHOLD}); refused with --cuts, whose list replaces the"
        " detection",
    )
    # DESIGN.md, Shot detection: "`--plan FILE` writes the detected one to FILE in the same
    # format": to a path given, so that --plan works with a one-file output as with a directory,
    # and the list is the user's to edit and keep, never among the job's own files.
    parser.add_argument(
        "--plan",
        type=Path,
        nargs="?",
        const=BARE_PLAN,
        metavar="FILE",
        help="plan the job and stop before the upscale: the first pass, then the cut list"
        f" written to FILE, for editing and --cuts, the possible cuts (runs peaking from {POSSIBLE}"
        " up to the threshold) commented with their probabilities and times, and two playlists"
        " for VLC beside it when the shots are detected, FILE.cuts.m3u8 of the detected cuts and"
        " FILE.possible.m3u8 of the possible ones (none with --cuts); and the counts"
        " printed. The job's manifest and frame index are written too, in the output directory"
        " (PATH.work for a .mkv path): the same command without --plan then runs it, another"
        " --cut-threshold or --cuts plans it again, with no second decode. A video needs the"
        " FILE; for a picture, --plan alone says the picture's plan (the memory, where the"
        " models sit, the VAE's tiles) and stops: nothing is loaded or written",
    )
    # The range job.check_seed enforces, once the shots are known: each shot is seeded with the
    # seed plus its first frame, its encode with ENCODE_SEED_OFFSET more, all under numz's limit.
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="the seed of the model's noise (default: %(default)s): a picture is seeded with it,"
        " and each shot of a video with it plus the shot's first frame; the encode with"
        f" {ENCODE_SEED_OFFSET:,} more, so it is from 0 up to"
        f" {SEED_LIMIT - 1 - ENCODE_SEED_OFFSET:,} (a video's, less the first frame of the"
        " source's last shot), refused otherwise, naming that bound for the source",
    )
    # Several runs of a shot, an option for quality (DESIGN.md, decided on 2026-10-20 on the user's
    # eyes, named for its users): 4 runs gave PSNR-Y +2.01 dB and VMAF +10.4 against one, on the 8
    # full-reference clips, for 4 times the GPU time; 2 runs half the time, 37-47% of the gain. Its
    # documentation is the manual's.
    parser.add_argument(
        "--quality",
        choices=list(QUALITY),
        metavar="LEVEL",
        # The pulse at standard said as the nodes say it (DESIGN.md, Open questions, "Every fourth
        # frame is the model's best": a group of 4's last frame closest to the original on 8 of 8
        # clips by VMAF and LPIPS; looking sharper is the user's eye, 2026-11-08, which the
        # luma's Laplacian variance contradicts on 6 of 8): what was measured and what the eye
        # sees apart, neither from the other.
        # deghost (DESIGN.md, Each frame on its own, decided on 2026-11-17, named on 2026-11-19):
        # what it does, its time against standard's (about twice, over an episode's first
        # segments on the 96 GB card and on the RTX 5090), for what (where fast scenes still
        # ghost, the guidance's last step), what it may change (fine details that hold still, a
        # ticket's small text), and that no eyes judged it on live action, where its measures are
        # mixed (design, 2026-12-24, as the nodes' tooltip and the manual say it).
        help="standard, enhanced or maximum: each shot run 1, 2 or 4 times, its latent grid shifted"
        " a frame each time, and each frame taken from the run that rebuilds it best. The model"
        " packs a shot's frames in groups of 4 and rebuilds the last of each group closest to the"
        " original, so at standard one frame in four comes out closer to the original than the"
        " three before it, and looks sharper: edges that pulse, most on line art, dark scenes and"
        " motion; maximum takes every frame from a run where it is rebuilt closest. 2 or 4 times"
        " the GPU time, the memory of the longest run's windows, and disk for the frames between"
        " the runs. deghost:"
        " each frame of a shot upscaled on its own, from the shot's noise, about twice standard's"
        " time over an episode on a 96 GB card and on an RTX 5090: for animation whose fast scenes"
        " still ghost, where the model blends the drawings a group packs; fine details that hold"
        " still may change from frame to frame; no eyes judged it on live action, where its"
        " measures are mixed. --plan says each level's time on this GPU before anything runs;"
        " see the manual (default: standard)",
    )
    # split, the colour study's winner, in place of numz's lab (DESIGN.md, Colour correction).
    parser.add_argument(
        "--color-correction",
        choices=("split", "none"),
        default="split",
        help="split: the input's coarse lightness and colour under the model's details, frame by"
        " frame; none: the model's colours, which drift (default: %(default)s)",
    )
    parser.add_argument(
        "--min-segment",
        type=_seconds,
        metavar="SECONDS",
        help="output segments last this long at least, each shorter one merged into its shorter"
        f" neighbour, as sptenc's -L (default: {MIN_SEGMENT}; 0 keeps every cut)",
    )
    parser.add_argument(
        "--input-matrix",
        choices=sorted(MATRICES),
        help="matrix of a YUV source, when its tag is missing or wrong",
    )
    parser.add_argument(
        "--input-sar",
        type=_ratio,
        metavar="N:D",
        help="sample aspect ratio of the source, when its tag is missing or wrong",
    )
    # An override like the two above (DESIGN.md, Input: exact rational frame rate), for a file
    # whose timestamps contradict the rate it declares; the refusal of such a file says which.
    parser.add_argument(
        "--frame-rate",
        type=_rate,
        metavar="N/D",
        help="frame rate of the source, when its timestamps contradict the one it declares, N/D or"
        " a whole number (24000/1001, 25): its frames taken at that rate, only if every one lies"
        " within half a frame of that rate's timeline",
    )
    # An input deband, opt-in, never a default, at every level (DESIGN.md, Input, "Banded
    # sources", decided on 2026-11-09; a switch again on 2026-11-19): ffmpeg's deband in the reads'
    # conversion (media/conversion.py, DEBAND). The help names the sources it is for and what it
    # costs (the eyes: a gain on banded animation, detail lost on live action's dark scenes, and at
    # deghost the drawing's lines less precise on four scenes of six), with no figure in it, as
    # --compile's, and the users' guidance's short clip (DESIGN.md, Each frame on its own).
    parser.add_argument(
        "--deband",
        action="store_true",
        help="smooth the source's banding before the model sees it: ffmpeg's deband on every frame"
        " the job reads, at the reads' full precision, before their conversion to RGB; the shot"
        " detection reads the source as it is. For a source whose smooth gradients come out in"
        " terraces: the fine steps of a gradient, invisible in the source, which the model draws"
        " as contour lines; it costs detail on live action and some precision of the lines on"
        " animation, so it is off by default, at every --quality: take it where a short clip run"
        " without it shows terraces. A setting, which a resume repeats; not for a picture",
    )
    parser.add_argument(
        "--window",
        type=int,
        metavar="LATENTS",
        help="pin the cap on the DiT windows, in latents of 4 frames, 5 at least; taken exactly"
        " or refused (default: the planner's, the longest that fits the GPU's free memory)",
    )
    # The planner's other pins (DESIGN.md, Memory planner, Pins), each fixing one choice, taken
    # exactly or refused, never adjusted (shot_plan.plan). Then --until (DESIGN.md, Pause and
    # resume, Stopping).
    parser.add_argument(
        "--encode-tile",
        type=_tile,
        metavar="PX",
        help="pin the VAE encode's tiles: squares of PX output pixels a side, a multiple of 64"
        " from 512 up, or 0 for an encode in one pass, untiled; taken exactly or refused",
    )
    parser.add_argument(
        "--decode-tile",
        type=_tile,
        metavar="PX",
        help="pin the VAE decode's tiles, as --encode-tile pins the encode's; 0 for a decode in"
        " one stream, untiled",
    )
    parser.add_argument(
        "--swap-blocks",
        type=_count,
        metavar="N",
        help="pin the DiT's swapped blocks: its last N wait in system memory and stream through"
        " the GPU, their memory left to the windows; 0 keeps every block on the GPU; taken"
        " exactly or refused",
    )
    # The VAE compiled, opt-in (DESIGN.md, Memory planner, "torch.compile: the VAE, opt-in, in
    # v0.1.0; the DiT, not", decided on 2026-10-24): a setting, its frames not plain code's.
    parser.add_argument(
        "--compile",
        action="store_true",
        help="compile the VAE with torch.compile, its causal convolutions left out of the graph:"
        " about a tenth less time on a long job, and a short one loses (the manual says from how"
        " many frames); the compilation is paid before the DiT loads, at a new job's start and at"
        " each resume (the plan's line says how long), its cache kept in the job's directory; its"
        " frames are not plain code's, but the same in every process; a setting, which a resume"
        " repeats; only the shapes measured are compiled: a job outside them is refused, never"
        " run plain in its place",
    )
    parser.add_argument(
        "--until",
        type=_until,
        metavar="HH:MM",
        help="stop before the first unit that wouldn't finish by the next time the local clock"
        " shows HH:MM, by its estimate and 15%% more, what is done kept (exit status 75): the"
        " same command resumes; with --plan, say whether the job ends by then",
    )
    parser.add_argument(
        "--accept-env-change",
        action="store_true",
        help="resume a job whose environment changed (the GPU, Python, torch or another package,"
        " ffmpeg or its conversions), recorded in its manifest: the output then differs from an"
        " uninterrupted run's; also resume a job whose recorded shape no longer fits the memory"
        " free, planned again for what is left, its output from there no longer the uninterrupted"
        " run's either",
    )
    parser.add_argument(
        "--dump-frames",
        type=Path,
        metavar="DIR",
        help="also save every output frame as frame_NNNNNN.npy, NumPy's file of an (H, W, 3)"
        " float32 array of its RGB as written",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser


def verify(argv: list[str]) -> int:
    """seedvr2x verify: decode a job's output and check every frame against the checksums written
    with it (DESIGN.md, Output, Checksums): an output directory's segments, one of them, or a
    one-file output; a --segment-cmd one-file output, its manifest beside it and no checksums, has
    its frames counted against the manifest's (_counted_beside). Exit status 1 when a frame isn't
    as written, checksums are missing, or a segment isn't finished: the output isn't to be
    trusted whole yet."""
    parser = argparse.ArgumentParser(
        prog="seedvr2x verify",
        description="Check every frame of a job's output against the checksums written with it.",
    )
    parser.add_argument(
        "output", type=Path, help="an output directory, one of its segments, or a one-file output"
    )
    args = parser.parse_args(argv)
    _logging(False)
    with _warnings_in_lines():
        try:
            return _unlost(lambda: _verify(args.output))
        except KeyboardInterrupt:
            logger.error("stopped (Ctrl-C)")
            return 130
        except Terminated as error:
            # Windows' Ctrl-Break or the console's close (stop.Closing), as SIGTERM's default
            # ends it on POSIX.
            logger.error("stopped (%s)", error.how)
            return 143


@dataclass(frozen=True)
class _Checked:
    """What verify checks: an output segment's file or PNG directory, or a one-file output; the
    pixel format of the frames as it holds them; their size; its checksums, None for a segment not
    finished; frames, for a segment command's segment (--segment-cmd), which has no checksums:
    the frames it must hold, counted, where the others' are checked."""

    path: Path
    pix_fmt: str
    size: tuple[int, int]
    checksums: Path | None
    png: bool = False
    frames: int | None = None


def _verify(output: Path) -> int:
    import planner
    from media import ffmpeg
    from media.checksums import check_frames, read_checksums
    from media.ffmpeg import MediaError, input_args, png_sequence
    from media.writer import count_frames
    from seedvr2x.errors import Refusal

    try:
        ffmpeg.found()
        checked = _checked(output)
    except (MediaError, Refusal) as error:
        logger.error("%s", planner.worded(error))
        return 1
    wrong = unfinished = 0
    # A segment command's output has no checksums (DESIGN.md, Output, Checksums: "`--segment-cmd`
    # outputs only get their frame count checked"): each finished segment's frames are counted,
    # as the writer counted them (writer.count_frames), against the manifest's. PROVISIONAL
    # (implementation, 2026-10-10: DESIGN.md doesn't say what verify does of one).
    counted = any(item.frames is not None for item in checked)
    for item in checked:
        if item.checksums is None and item.frames is None:
            unfinished += 1
            logger.warning("%s: unfinished, not checked", item.path)
            continue
        if item.checksums is None:
            try:
                # Strictly: anything ffprobe reports while decoding fails the check (DESIGN.md,
                # Output, Checksums).
                frames = count_frames(item.path, strict=True)
            except MediaError as error:
                wrong += 1
                logger.error("%s", error)
                continue
            if frames != item.frames:
                wrong += 1
                logger.error("%s: %d frames, where %d were written", item.path, frames, item.frames)
            else:
                logger.info("%s: its %d frames there, counted", item.path, frames)
            continue
        try:
            checksums = read_checksums(item.checksums)
            found = _png_listing(item.path, len(checksums)) if item.png else []
            if not found:
                # PNG frames numbered from 0 (writer.PNGWriter), the first one required. image2
                # reads the whole name as its pattern ("sequence": printf's %d alone, no glob),
                # so the writer's own pattern, png_sequence: every % of the name as argument
                # gives it written %%, a current directory's too where argument makes a Windows
                # name absolute, which escaped before argument it was not.
                pattern = ["-pattern_type", "sequence", "-start_number", "0"]
                pattern += ["-start_number_range", "1"]
                reading = (
                    ["-f", "image2", *pattern, "-i", png_sequence(item.path)]
                    if item.png
                    else input_args(item.path)
                )
                found = check_frames(reading, item.pix_fmt, *item.size, checksums)
        except MediaError as error:
            found = [str(error)]
        if found:
            wrong += 1
            logger.error("%s: %s", item.path, "; ".join(found))
        else:
            logger.info("%s: every frame as written", item.path)
    if wrong or unfinished:
        counts = [f"{wrong} not as written"] if wrong else []
        counts += [f"{unfinished} unfinished"] if unfinished else []
        logger.error("%s: of %d, %s", output, len(checked), " and ".join(counts))
        return 1
    if counted:
        logger.info(
            "%s: %d checked, by their frame counts alone: a --segment-cmd output has no checksums,"
            " its frames being its encoder's",
            output,
            len(checked),
        )
        return 0
    logger.info("%s: %d checked, every frame as written", output, len(checked))
    return 0


def _checked(output: Path) -> list[_Checked]:
    """What verify checks of output: the segments its manifest names, or the one it is, or the
    one-file output it is."""
    from manifest import NAME, SUMS, checksums_file, read
    from media.ffmpeg import MediaError
    from media.probe import probe
    from seedvr2x.errors import JobError

    directory, only = (output, None) if output.is_dir() else (output.parent, output.name)
    # A path that isn't there, said first: a mistyped name isn't a file missing its checksums. A
    # segment its directory's manifest names is that manifest's to say, unfinished or missing.
    if not output.exists() and not (directory / NAME).is_file():
        raise JobError(f"{output}: no such file or directory")
    kept = _manifest_beside(output)
    if not output.is_dir() and kept.is_file() and not _checksums_beside(output).is_file():
        return [_counted_beside(output, kept)]
    if not (directory / NAME).is_file():
        if output.is_dir():
            raise JobError(f"{output}: no {NAME}, so not an output directory of seedvr2x")
        # A finished file without its checksums beside it has nothing to be checked against: a
        # --segment-cmd job's has none, and no manifest once its work directory is removed.
        sums = _checksums_beside(output)
        if not sums.is_file():
            raise MediaError(
                f"{sums}: missing, so nothing to check the frames of {output} against; a"
                " --segment-cmd output has no checksums, its frames being its encoder's"
            )
        # No frame read: verify decodes every one, and its report says what doesn't decode.
        stream = probe(output, first_frame=False)
        if stream.pix_fmt not in ("gbrp16le", "yuv420p10le"):
            raise MediaError(f"{output}: {stream.pix_fmt}, not a master seedvr2x writes")
        return [_Checked(output, stream.pix_fmt, (stream.width, stream.height), sums)]
    content = read(directory / NAME)
    try:
        output_format = str(content["output"]["format"])
        width, height = (int(side) for side in content["output"]["size"])
        segments = [
            (str(entry["name"]), bool(entry["finished"]), int(entry["end"]) - int(entry["start"]))
            for entry in content["segments"]
        ]
        commanded = content["settings"].get("segment_cmd") is not None
    except (KeyError, TypeError, ValueError, AttributeError):
        raise JobError(f"{directory / NAME}: not a manifest seedvr2x wrote") from None
    if only is not None:
        segments = [segment for segment in segments if segment[0] == only]
        if not segments:
            raise JobError(f"{output}: not one of the segments of {directory}")
    png = output_format == "png"
    return [
        _Checked(
            directory / name,
            "rgb48be" if png else output_format,
            (width, height),
            None
            if commanded or not finished
            else directory / SUMS / checksums_file(name, output_format),
            png,
            frames if commanded and finished else None,
        )
        for name, finished, frames in segments
    ]


def _counted_beside(output: Path, record: Path) -> _Checked:
    """What verify checks of a finished file with its manifest beside it (_manifest_beside) and no
    checksums, a --segment-cmd job's (DESIGN.md, Output, Assembly, decided on 2026-10-12: "a
    `--segment-cmd` file's frames can be counted"): the file's frames, counted, against the
    job's, the segments' together."""
    from manifest import read
    from media.probe import probe
    from seedvr2x.errors import JobError

    content = read(record)
    try:
        frames = sum(int(entry["end"]) - int(entry["start"]) for entry in content["segments"])
        commanded = content["settings"].get("segment_cmd") is not None
    except (KeyError, TypeError, ValueError, AttributeError):
        raise JobError(f"{record}: not a manifest seedvr2x wrote") from None
    if not commanded:
        raise JobError(
            f"{_checksums_beside(output)}: missing, so nothing to check the frames of {output}"
            " against"
        )
    stream = probe(output, first_frame=False)
    return _Checked(output, stream.pix_fmt, (stream.width, stream.height), None, frames=frames)


def _png_listing(directory: Path, count: int) -> list[str]:
    """What is wrong with a PNG segment's files, before its frames are decoded: each of its
    `count` frames there, NNNNNN.png from 0, and nothing else."""
    if not directory.is_dir():
        return ["missing"]
    names = {entry.name for entry in directory.iterdir()}
    expected = {f"{index:06d}.png" for index in range(count)}
    missing, foreign = sorted(expected - names), sorted(names - expected)
    found = [f"{len(missing)} PNG missing, from {missing[0]}"] if missing else []
    found += [f"not its frames: {', '.join(foreign[:5])}"] if foreign else []
    return found


def _picture(path: Path) -> str | None:
    """The format of the picture the file at path is by its content (picture.identify), None for
    anything else: a video, a file that isn't there or can't be opened, a directory."""
    from seedvr2x import picture

    try:
        # A regular file only: opening a pipe would wait for its writer.
        if not path.is_file():
            return None
        with path.open("rb") as file:
            return picture.identify(file)
    except OSError:
        return None


def _reads() -> "stills.Reads":
    """What the picture's run reads of the machine, as main reads it for a video: the free
    memory, the host's, the DiT's format, the load of the models and the
    words for a refused memory. Taken here at the call, not imported by stills.py, so that one
    function replaces each for a test as it does for the video's run."""
    return stills.Reads(
        free=_free_memory,
        host=_host_available,
        dit_model=_dit_model,
        load=_load,
        refused=_refused,
        out_of_memory=_out_of_memory,
    )


def _video_arguments(args: argparse.Namespace) -> None:
    """The arguments only a video's run reads, refused or defaulted: --format, --quality,
    --min-segment and --resolution, which have no default in the parser (DESIGN.md, Still images),
    take the video's here, once, so that every reader below finds the value it always found and a
    job's settings and record are unchanged (a picture takes --resolution's default in stills.py);
    --plan without a file, the picture's (stills.BARE_PLAN), and a PNG format for a picture alone
    or a .png or .webp name for the output are refused, as a video's; --window at a level that
    takes each frame alone (deghost); and --compile on Windows."""
    from seedvr2x.errors import JobError

    if args.compile and sys.platform == "win32":
        # torch.compile makes the VAE's GPU code with Triton, which torch 2.14.1 requires on
        # Linux alone: its Windows wheel lists none (the lock's torch, its triton marked
        # sys_platform != 'win32'). Refused, never run plain in its place: design's ruling for
        # the first Windows landing (2026-11-08), measured later (DESIGN.md, Windows and macOS,
        # leaves torch.compile's Triton there to the analysis).
        raise JobError(
            "--compile: torch.compile makes the VAE's GPU code with Triton, which PyTorch's"
            " Windows build doesn't have; on Windows, run without --compile"
        )
    if args.plan is BARE_PLAN:
        raise JobError(
            "--plan alone: a video's plan writes its cut list, to the FILE it needs: --plan"
            " FILE (--plan alone is for a picture)"
        )
    if args.format == PNG8:
        raise JobError(
            f"--format {PNG8}: a video's PNG segments are 16-bit; {PNG8}, an 8-bit PNG, is for a"
            " still picture"
        )
    if args.output.suffix.lower() == ".png":
        raise JobError(
            f"{args.output}: a .png file is a picture's output, and a video's PNG frames go in a"
            " directory, one per frame: --format png, with -o naming a new or empty directory"
        )
    if args.output.suffix.lower() == ".webp":
        raise JobError(
            f"{args.output}: a .webp file is a picture's output, and a video's output is a .mkv"
            " file or a directory"
        )
    if args.resolution is None:
        args.resolution = DEFAULT_RESOLUTION
    if args.format is None:
        args.format = DEFAULT_FORMAT
    if args.quality is None:
        args.quality = DEFAULT_QUALITY
    if args.window is not None and args.cuts is None and each_frame(args.quality):
        # A frame alone is one latent in the DiT (DESIGN.md, Each frame on its own): refused, as
        # a picture refuses it (stills.REFUSED), before anything is read or made. With a cut list,
        # once it is read, where it marks no shot at a level with windows (_window_refused).
        raise JobError(
            f"--window: at --quality {args.quality} each frame is one latent in the DiT, with no"
            " windows to cap; run without --window"
        )
    # The cut list's marks, each marked shot's level by the frame it starts at (job.read_cuts):
    # not an option, read with --cuts' list (_run) and kept beside its path for the settings.
    args.marks = {}
    if args.min_segment is None:
        args.min_segment = MIN_SEGMENT


def _levels(args: argparse.Namespace, shots: "Sequence[Shot]") -> list[str]:
    """Each shot's level, in order (DESIGN.md, A level per shot, marked in the cut list): its mark
    in the cut list (args.marks), else --quality's (shotruns.shot_levels)."""
    return shot_levels(shots, args.quality, args.marks)


def _run_layouts(
    shots: "Sequence[Shot]", levels: Sequence[str], window: int | None
) -> list[list[tuple[int, int]]]:
    """Each run's windows, in latents, under the plan's cap `window`: with one run a shot, each
    shot's (DESIGN.md, Several runs of a shot); one a frame where its level takes each frame
    alone (job.layout_of); each shot at its level (DESIGN.md, A level per shot)."""
    from job import shot_runs

    return [
        layout_of(run.frames, window, level)
        for shot, level in zip(shots, levels, strict=True)
        for run in shot_runs(shot, QUALITY[level])
    ]


def _marked(args: argparse.Namespace, levels: list[str]) -> list[str] | None:
    """Each shot's level where the cut list marks any, for the plan's lines (planner.said's
    `levels`); None where it marks none, the lines then as before."""
    return levels if args.marks else None


def _unmarked(args: argparse.Namespace, shots: "Sequence[Shot]") -> int:
    """The count of shots the cut list doesn't mark, at --quality's level, for the plan's lines
    (planner.said's `unmarked`): a mark equal to --quality is a mark."""
    return sum(1 for shot in shots if shot.start not in args.marks)


def _listed(args: argparse.Namespace) -> list[int]:
    """The cut list's cuts (--cuts; job.read_cuts), none without one, its marks kept in args.marks,
    a cut at frame 0 and cuts out of order refused (job.check_order: no frame count needed, so
    before the model files and the first pass), and --window refused where it marks no shot that
    has windows (_window_refused)."""
    from job import check_order, read_cuts

    if not args.cuts:
        return []
    cuts, args.marks = read_cuts(args.cuts)
    check_order(cuts)
    _window_refused(args, cuts)
    return cuts


def _each_level(
    args: argparse.Namespace,
    shots: "Sequence[Shot]",
    segments: "Sequence[OutputSegment]",
    plan: "Plan",
    target: tuple[int, int],
) -> "dict[str, list[Unit]]":
    """The units of the job, nothing made, at each --quality level, every shot at it
    (_level_units), the job's plan made for each shot at its own level (_levels)."""
    job_levels = _levels(args, shots)
    pinned = args.window is not None
    return {
        level: _level_units(shots, segments, level, job_levels, plan, target, pinned=pinned)
        for level in QUALITY
    }


def _window_refused(args: argparse.Namespace, cuts: "Sequence[int]") -> None:
    """Refuse --window where no shot of the cut list has windows to cap, every shot at a level
    that takes each frame alone, --quality's or its mark (DESIGN.md, A level per shot: "`--window`
    caps the windows of the shots that have any, refused only where none has (every shot at
    `deghost`)"), before anything is read or made, as _video_arguments refuses it without a cut
    list. The shots start at 0 and at each cut: a mark on a cut the source lacks is the cut list's
    refusal, after the first pass (job.check_cuts)."""
    from seedvr2x.errors import JobError

    if args.window is None or args.cuts is None:
        return
    starts = [0, *cuts]
    if not all(each_frame(args.marks.get(start, args.quality)) for start in starts):
        return
    if not args.marks:
        # A list with no mark: refused in _video_arguments' words, as without a list.
        raise JobError(
            f"--window: at --quality {args.quality} each frame is one latent in the DiT, with no"
            " windows to cap; run without --window"
        )
    raise JobError(
        "--window: every shot is at deghost, each frame one latent in the DiT, with no windows to"
        " cap; run without --window, or mark some shots at a level with windows in the cut list"
    )


def _planned_for(shots: "Sequence[Shot]", levels: list[str]) -> "tuple[list[Shot], dict[str, Any]]":
    """The shots the plan is made for at each shot's level (shotruns.planned_shots), and the
    planner's keywords: each of those shots' runs (shotruns.planned_runs, shot_plan.plan's
    `runs`), so that the windows of a later run, which may be longer than its shot's, are
    counted; and, where a shot takes each frame alone (shotruns.each_frame), `alone`: the plan's
    shot of one frame is then those frames, beside any packed shots, with tiles of their own; a
    packed shot of one frame is none, and a job without frames alone says nothing of them."""
    from seedvr2x.shotruns import planned_shots

    alone = any(each_frame(level) for level in levels)
    keywords: dict[str, Any] = {"runs": planned_runs(levels, len(shots))}
    if alone:
        keywords["alone"] = True
    return planned_shots(shots, levels), keywords


def _say_default_smaller(args: argparse.Namespace, given: bool, declared: "Declared") -> None:
    """Beside the output's size, in the run and in --plan: one line where --resolution was not
    given and its default makes the output smaller than the source as displayed, naming the value
    that keeps its size (DESIGN.md, Still images, Size); a size given says nothing more. A helper
    of its own: _run is at the limit of what pyright will analyse."""
    if given:
        return
    stream = declared.stream
    said = default_smaller(str(args.input), stream.width, stream.height, declared.sample_aspect)
    if said is not None:
        logger.info("%s", said)


def _kept_whole(kept_plan: "Plan | None", reshaped: "Plan | None") -> bool:
    """Whether a resume keeps its recorded plan whole (planner.said's `recorded`): one recorded and
    not planned again. Here and _recorded_frame_tiles, functions of their own so that _run stays
    within what pyright analyses: one more branch there made it "too complex to analyze"."""
    return kept_plan is not None and reshaped is None


def _recorded_frame_tiles(reshaped: "Plan | None") -> "FrameTiles | None":
    """The recorded frames' tiles of a resume planned again (`reshaped`, its recorded plan), which
    the plan's lines say kept where a pass's are the record's (planner.said's
    `recorded_frame_tiles`)."""
    return None if reshaped is None else reshaped.frame_tiles


def _run(args: argparse.Namespace) -> int:
    import planner
    from job import check_cuda_device, check_seed, shots_from_cuts
    from manifest import (
        ASSEMBLED,
        NAME,
        complete,
        planned,
        read,
        unfinish_changed,
    )
    from media import ffmpeg
    from media.ffmpeg import MediaError
    from media.fingerprint import fingerprint
    from media.source import counted, declare
    from media.writer import check_command
    from seedvr2x import memory, pull
    from seedvr2x.errors import JobError, Refusal
    from seedvr2x.frames import check_target, factor_said, output_size, target_size
    from seedvr2x.shot_plan import Pins
    from seedvr2x.shots import SHARED, Shot
    from seedvr2x.weights import check_models, check_tf32, tf32_forced

    # The build, the source, the target, the cut list and the model files are checked before
    # anything touches the GPU, but for a job resumed, which is first checked against its record
    # (its settings, environment, the GPU's included, and input), before its first pass, which
    # isn't run again when nothing it depends on changed (DESIGN.md, Pause and resume). The job's
    # GPU is checked before its first pass, whose shot detector runs on it.
    prior: _Prior | None = None
    # The job's directory once it holds a plan, the record of its first pass with no unit made
    # (DESIGN.md, Pause and resume, A plan), which a refusal then says is kept (_first_kept).
    kept_first: Path | None = None
    # What --plan's cut list is written from once the first pass has found the shots, so that a
    # refusal after it writes the list all the same (_listed_anyway).
    listing: _Listing | None = None
    until: datetime.datetime | None = None
    try:
        # The source is the only input (DESIGN.md, Input): a directory is refused before anything
        # is done, the build's check included, so that nothing is made.
        if args.input.is_dir():
            raise JobError(_directory_refused(args.input))
        # A picture, told by its content and never by its name, takes its own path (stills.py):
        # before the build's check, so that a still needs no ffmpeg (DESIGN.md, Still images).
        # Anything else is a video's, as before.
        if (kind := _picture(args.input)) is not None:
            return stills.run(args, kind, _reads())
        resolution_given = args.resolution is not None
        _video_arguments(args)
        if args.window is not None and args.window < 2 * SHARED + 1:
            raise JobError(
                f"--window {args.window}: windows share {SHARED} latents with each neighbour, so"
                f" a window needs at least {2 * SHARED + 1}"
            )
        pins = Pins(args.window, args.encode_tile, args.decode_tile, args.swap_blocks)
        if args.until is not None:
            until = _deadline(args)
        # DESIGN.md, Shot detection: --cut-threshold "is refused with --cuts".
        if args.cuts is not None and args.cut_threshold is not None:
            raise JobError(
                f"--cut-threshold {args.cut_threshold}: refused with --cuts, whose list replaces"
                " the detection"
            )
        png = args.format == "png"
        if args.segment_cmd is not None:
            if png:
                raise JobError(
                    "--segment-cmd: refused with --format png: the command reads an FFV1 master's"
                    " stream, and PNG output has none"
                )
            # No {out} in it, or nothing at all: it could write nowhere seedvr2x looks.
            check_command(args.segment_cmd, args.output)
        # A .mkv path is assembled at the job's end (_assemble): what the join needs of the build
        # is asked now, not once every segment is made.
        final = _final(args.output)
        ffmpeg_version = ffmpeg.check(
            ("png",) if png else (), ("image2",) if png else (), assembly=final is not None
        )
        conversions = fingerprint()
        # The fingerprint is for a resume to compare, not for a reader: under --verbose (DESIGN.md,
        # Architecture, What it prints, decided on 2026-10-29: "the conversions' fingerprint,
        # every run's first line: under --verbose").
        # PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md leaves the ffmpeg version in the default
        # line open): it stays, as the one fact of the line a user can give with a bug report.
        logger.info("ffmpeg %s", ffmpeg_version)
        logger.debug("ffmpeg's conversions' fingerprint %s", conversions[:16])
        declared = declare(
            args.input, args.input_matrix, args.input_sar, args.frame_rate, args.deband
        )
        # The size the frames are resized to, from what the source declares; refused, before the
        # first pass, when too small to pad (frames.check_target).
        stream = declared.stream
        target = target_size(stream.width, stream.height, declared.sample_aspect, args.resolution)
        check_target(target, args.resolution)
        cuts = _listed(args)
        # The seed against the last shot known before the first pass, the cut list's, so that a
        # seed out of range is refused at once, before the model files and the first pass, whose
        # shot detector imports torch; against every shot after it (check_seed, below).
        # Accepted by design, 2026-10-12 (DESIGN.md doesn't order the checks): "what the command
        # line alone can refuse is refused before the model files and the first pass".
        last = cuts[-1] if cuts else 0
        check_seed(args.seed, [Shot(last, last + 1)])
        directory = _output(args)
        if args.plan is not None:
            _plan_file(args, directory)
        # A job resumed: its record read first, and whether its first pass's would be trusted
        # (_trusted), so that the shot detector's file is fetched and checked only when the
        # detector runs: without --cuts, whose list replaces the detection, and in a first pass
        # run (DESIGN.md, Weights: TransNetV2's weights with the shot detector). Nor for a job
        # recorded with a cut list and asked without one, another job, refused below (_prior)
        # before any first pass: its refusal neither fetches nor hashes a file it wouldn't run.
        recorded: dict[str, Any] | None = None
        remade: list[tuple[int, str]] = []
        kept: FrameIndex | None = None
        untrusted = ""
        # A finished file's job: its manifest beside the file, no work manifest (DESIGN.md,
        # Output, Assembly, decided on 2026-10-12). Held to its record as a finished directory
        # job is, and makes nothing (_finished_file).
        beside = None if final is None else _manifest_beside(final)
        finished_file = False
        if (directory / NAME).is_file():
            _lock(directory)
            recorded = read(directory / NAME)
            if beside is not None and beside.is_file() and ASSEMBLED not in recorded:
                # PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md doesn't say; no run makes this
                # state, the manifest beside the file being written after the work manifest
                # records the assembly): refused, nothing touched.
                raise JobError(
                    f"{beside} beside {final}, and {directory / NAME} with no record of the"
                    " assembly: two jobs' records, which no run makes; remove the one that isn't"
                    " the job's"
                )
            # A run stopped between its file put in place and its work directory removed: the
            # removal finished, nothing started (_assembled).
            asked = (args, cuts)
            if final is not None and _assembled(*asked, final, directory, recorded):
                return 0
            # Anyone else's files refused as soon as the record is read, before the first pass
            # and a .mkv path's rehearsal, which writes there (DESIGN.md, Pause and resume,
            # decided on 2026-10-21); a plan's layout judges again after its pass (below).
            _refuse_foreign(directory / NAME, recorded, work=final is not None)
            # A finished segment missing or of another size is made again (DESIGN.md, Output,
            # Assembly, decided on 2026-10-29), so the job is no longer finished from here on:
            # it loads its models and plans for the memory free (_resume says it, once the job
            # is known for the one asked).
            remade = unfinish_changed(recorded, directory)
            kept, untrusted = _trusted(directory, recorded, ffmpeg_version, conversions)
            if not planned(recorded) and not complete(recorded):
                # A resume that will plan its recorded shape in the memory free: said at once
                # if the card, read through NVML, doesn't hold it, before the rehearsal and the
                # hashes (DESIGN.md, Memory planner, A plan shapes the output a little). A plan
                # is planned whole, and a finished job (a .mkv path's with its assembly alone
                # left too) asks the card nothing.
                # A one-file job's rehearsal counted where its record doesn't vouch for it
                # (_rehearsed, which runs after the hashes).
                rehearses = final is not None and not _rehearsal_trusted(
                    recorded, ffmpeg_version, conversions
                )
                _early_memory(args, recorded, target, pins, rehearses=rehearses)
        elif beside is not None and beside.is_file():
            recorded, finished_file = read(beside), True
        # The remux rehearsal of a .mkv path's job, recorded with its first pass's
        # (manifest.REHEARSAL); None for a directory's.
        rehearsal: dict[str, Any] | None = None
        if final is not None and not finished_file:
            # Before any work, on a new job and on a resume: what the assembly can't take of the
            # source's other streams would otherwise be found at the job's end, every segment
            # made (_copied). SIGTERM unwinds it as Ctrl-C does, its ffmpeg stopped with it
            # (stop.terminable): the run's handlers come later. Decided on 2026-10-28 (DESIGN.md,
            # Output, Assembly): a new job rehearses here, before its first pass; a resume
            # rehearses only once its input is known for the same content (_prior, below),
            # and trusts the record's rehearsal when it holds one for the same ffmpeg
            # (_rehearsed), where every start of a one-file job read the whole source again.
            with terminable():
                _work(directory)
                if recorded is None:
                    rehearsal = _copied(args.input, directory, ffmpeg_version, conversions)
        if args.segment_cmd is not None and not finished_file:
            _trial(args, declared, output_size(target))
        # A job detecting its shots needs the record's probabilities: a plan cut by a list has
        # none, its first pass run again with the shot detector when it is planned again without
        # one (_prior), which gives the detector its frames (DESIGN.md, Pause and resume, A plan:
        # "A plan cut by a list and planned again without one costs a first pass, no probabilities
        # having been kept"; said in the log). A cut list takes the record with or without them.
        reprobed = args.cuts is None and kept is not None and kept.probabilities is None
        trusted = None if reprobed else kept
        # The detector's file isn't asked for a job recorded with a cut list that has made units,
        # asked without one: another job, which no plan's change takes (_prior).
        detects = (
            args.cuts is None
            and trusted is None
            # A finished file's job makes nothing, no first pass (_finished_file).
            and not finished_file
            # A directory's finished job runs no pass (_finished_already); a .mkv path's does.
            and not (final is None and recorded is not None and complete(recorded))
            and (_detecting(recorded) or (recorded is not None and planned(recorded)))
        )
        # A job with every segment made takes no GPU, and is known for one here, before anything
        # asks for it (DESIGN.md, Pause and resume: "the finished state is known before anything
        # asks for the GPU"; Allocator: "A finished job run again asks the driver nothing"): a
        # directory's, finished, which makes nothing; a .mkv path's, whose assembly alone is
        # left, ffmpeg's work. Its driver isn't asked, no NVML is read, no CUDA device is
        # wanted, and its environment is compared without the GPU (_identity). It is held to its
        # model files as any job, checked below, none of which takes a GPU; but it
        # loads none, and one of seedvr2x's own missing from Hugging Face's cache is held to its
        # pin, not downloaded (pull.resolve; DESIGN.md, Pause and resume, decided on 2026-10-13).
        # But a .mkv path's whose first pass must run again with the shot detector, its frame
        # index gone and its shots detected (`detects`): that pass takes the GPU, as any run, and
        # the detector's file, which it loads, the job still loading no model of its own (`made`;
        # decided on 2026-10-16: "a job that loads no model fetches none even where its first
        # pass must run again", where such a job downloaded the DiT's 16.5 GB for its assembly).
        made = recorded is not None and complete(recorded)
        idle = made and not detects
        # The model files, from --model-dir, or seedvr2x's own from Hugging Face's cache, pulled
        # into it when missing, in one fetch, but for a job with every segment made (`made`), which
        # fetches the shot detector's alone, where its first pass runs with it; checked by their
        # headers, in a second, then seedvr2x's own by their pinned size, and their SHA-256, which
        # the manifest's record takes, vouched for by the job's record or the pin or read where
        # neither does: before the resume's comparison and the first pass, which decodes the whole
        # source; their load, after the plan, reads each once and proves it (DESIGN.md, Weights,
        # decided on 2026-11-03). The header check comes first, as DESIGN.md has it (Weights,
        # Recognised by content); its refusal of one of seedvr2x's own files, given in its own role,
        # says how to fetch it again, as the pin's does (pull.advice). SIGTERM, which kills the
        # process at once until the run installs its handlers (stop.py), unwinds a download as
        # Ctrl-C does, so that the library removes its partial file, up to 16.5 GB that no later
        # download takes up (seedvr2x/pull.py, at its end).
        # A machine with no CUDA device, refused before anything is pulled or hashed
        # (job.check_cuda_device); a job that takes no GPU asks nothing.
        if not idle:
            check_cuda_device()
        with terminable():
            model_files = pull.resolve(
                *(args.model_dir, args.dit_model, args.vae_model),
                detector=detects,
                download=not made,
            )
        detector = model_files.detector
        dit, vae = (
            None if file.absent else file.path for file in (model_files.dit, model_files.vae)
        )
        check_models(
            *(dit, vae, pull.advice(model_files)), None if detector is None else detector.path
        )
        # An int8 DiT where torch's TF32 is forced in cuBLAS is refused before the first pass, as
        # every app refuses it before its models load, --plan too (weights.check_tf32): its header
        # is read again only where the variable is set.
        if dit is not None and tf32_forced():
            check_tf32(_dit_model(dit), dit.name)
        if recorded is not None:
            # A job recorded, finished or not, holds its model files to its record by size and
            # time, and reads none where both match: its load, if it runs, proves them, hashing
            # the bytes it reads, before any unit (DESIGN.md, Pause and resume, decided on
            # 2026-10-29 for a finished job, on 2026-11-03 for any). A file whose size or time
            # differs is hashed at the start, as before, and again by its load.
            _vouch_models(model_files, recorded)
        # A new job's file of seedvr2x's own is vouched for by its pin, its size checked, and
        # proved by its load (a job with every segment made loads no DiT or VAE). On a job
        # recorded, one its record doesn't vouch for is hashed at once, its size first passed by
        # a stat; one seedvr2x doesn't pin is hashed for the job's settings (_model).
        pull.check_pinned(model_files, load=not made, whole=recorded is not None)
        # The allocator, set before torch is imported, which the job's identity does and, for a
        # job recorded, the modules that compare it (_prior): numz's, which DESIGN.md keeps
        # (Allocator), or torch's own where the GPU's driver gives memory the card doesn't have,
        # which is asked here (seedvr2x/memory.py), where a run first takes the GPU: one refused
        # before, for its source, its settings or its model files, asks the card nothing.
        if not idle:
            memory.startup()
        if recorded is not None:
            prior = _prior(
                *(args, directory, recorded, trusted, cuts, declared, ffmpeg_version),
                *(conversions, model_files),
                idle=idle,
                beside=beside if finished_file else None,
            )
            identity = prior.identity
            if finished_file:
                assert final is not None and beside is not None
                return _finished_file(args, final, directory, beside, prior, declared, target)
            # A finished job with no first pass's record to trust: said finished, nothing made.
            done = _finished_already(args, directory, prior, declared, target, untrusted)
            if done is not None:
                return done
            if final is not None:
                # A resume's rehearsal, here and not at the record's reading: the content is
                # compared (_prior), so that the record's rehearsal stands for this input
                # (DESIGN.md, Output, Assembly, decided on 2026-10-28). One refused by it comes
                # after the settings, environment and input comparison, before any first pass.
                with terminable():
                    rehearsal = _rehearsed(
                        args.input, directory, prior.recorded, ffmpeg_version, conversions
                    )
        else:
            identity = _identity(args, cuts, ffmpeg_version, conversions, model_files)
        if not idle:
            # Where the driver spills, torch is held a first time here, before anything of the
            # run works on the GPU: the shot detector in the first pass, then the first
            # allocation and the warm-up the free memory is read with (_free_memory), which ran
            # before any limit existed. Held again once the plan is made, from the memory free
            # then (below).
            memory.hold(identity.device, first=True)
        if prior is not None and prior.known is not None:
            found = prior.known
        else:
            if untrusted:
                # Said once the job is known for the one recorded, never before a refusal.
                logger.warning("%s; the first pass runs again, which makes it", untrusted)
            elif reprobed:
                logger.info(
                    "%s: no shot probabilities in its record, its cuts given by a list: the first"
                    " pass runs again, the shot detector with it",
                    directory,
                )
            # The source's content hashed meanwhile, for the manifest.
            size, how_long = _long_read(declared.path)
            logger.info(
                "%s: the first pass decodes its %s once, every frame, to count, time and index"
                " them%s, and hashes the file meanwhile%s",
                declared.path,
                size,
                " and find the shots" if model_files.detector is not None else "",
                f", at least {how_long}" if how_long else "",
            )
            found = _first_pass(declared, model_files, identity.device)
        source = counted(declared, found)
        if final is not None:
            _grid_start(source)
        found_cuts = _source_cuts(args, cuts, source)
        shots = shots_from_cuts([cut.frame for cut in found_cuts.cuts], source.frames)
        logger.info("%s: %s", _plural(len(shots), "shot"), _said(found_cuts))
        listing = _Listing(source, found_cuts, len(shots), model_files)
        segments, paths = _segments(args, source, shots, directory)
        out_height, out_width = output_size(target)
        # The upscale factor by the short sides, the source's as displayed (frames.factor_said:
        # the nodes' plans say it alike).
        shown = (round(declared.stream.width * declared.sample_aspect), declared.stream.height)
        logger.info(
            "%s; output %dx%d (%s), square pixels",
            _plural(len(segments), "output segment"),
            out_width,
            out_height,
            factor_said(shown, (out_width, out_height)),
        )
        _say_default_smaller(args, resolution_given, declared)
        import manifest

        # The shots the plan is made for: the job's, or a shot of one frame where the level
        # takes each frame alone (DESIGN.md, Each frame on its own), its plan a frame's, and
        # whether that shot is the frames alone beside packed shots, with each shot's runs
        # (_planned_for).
        levels = _levels(args, shots)
        planned_for, keywords = _planned_for(shots, levels)

        def recorded_as(plan_record: dict[str, Any] | None, window: int | None) -> "Manifest":
            """The job's record with the plan's record, its runs laid out under `window`, the
            plan's cap; before the plan, with none, each run in one window (DESIGN.md, Pause and
            resume, A plan: what a run refused after its first pass leaves)."""
            return manifest.Manifest(
                directory / NAME,
                identity.settings,
                identity.environment,
                source,
                shots,
                _run_layouts(shots, levels, window),
                segments,
                [path.name for path in paths],
                {
                    "format": args.format,
                    "size": [out_width, out_height],
                    "frame_rate": str(source.frame_rate),
                },
                plan_record,
                rehearsal=rehearsal,
            )

        # The first pass kept before anything can refuse the job (DESIGN.md, Pause and resume, A
        # plan: "A run refused after its first pass accepted the source leaves one too, whatever
        # refuses it (its disk, the planner, the model load)"): a new job's frame index and
        # manifest, a plan with no plan's record yet, written as soon as the pass accepted the
        # source, its directory made and locked then (_lock); a job recorded as a plan has its
        # own already. Every refusal from here on says the pass is kept (_first_kept).
        if prior is None:
            _lock(directory)
            if not _empty(directory, final is not None):
                raise JobError(f"{directory}: written to since it was checked, by another program")
            _first_write(recorded_as(None, None), source)
            kept_first = directory
        elif planned(prior.recorded):
            if prior.known is None:
                # A plan whose first pass ran again, its record not trusted (its frame index
                # missing or damaged, ffmpeg or its conversions changed and accepted, a plan cut
                # by a list asked without one): the new pass written at once, as a new job's is,
                # its settings as asked, no plan's record, in this run's environment, a change
                # accepted recorded with it (DESIGN.md, Pause and resume, A plan, decided on
                # 2026-10-21), so that a refusal after it keeps the pass it paid for. The plan
                # taken up or planned again rewrites it whole (_taken_up, _replan), from the
                # record read before (prior.recorded). A plan whose record is trusted is kept as
                # it is.
                import resume

                again = recorded_as(None, None)
                # Only where the pass found the job recorded: another source, another number of
                # frames, is another job, refused with its record untouched (_resume).
                if not _taken_differences(again, prior)[0]:
                    # A directory holding anyone else's files refused before anything is written
                    # in it (DESIGN.md, Pause and resume, A plan, decided on 2026-10-21): judged
                    # from the record before the pass (_refuse_foreign), and again by the
                    # plan's own layout, as its taking up judges it (resume.leftovers, _replan),
                    # which deletes nothing, for a file come during the pass; refused, its record
                    # and its directory stay as they were.
                    resume.leftovers(resume.recorded_job(again.path, prior.recorded, again.source))
                    again.environment_changes = list(prior.recorded.get(resume.CHANGES, []))
                    if prior.changed:
                        again.environment_changes.append(
                            resume.environment_change(
                                prior.recorded, again.environment, again.settings
                            )
                        )
                    _first_write(again, source)
                    kept_first = directory
            else:
                kept_first = directory
        # The seed against every shot, once the first pass is kept: a seed is a setting a plan
        # takes (resume.FIRST_PASS_SETTINGS).
        check_seed(args.seed, shots)
        # The job's plan (DESIGN.md, Memory planner): one for the job, made after the first pass,
        # whose shots are its input, and before the models load, from the memory free then. A job
        # resumed that has made a unit keeps its plan's shape, where its joins fall and its
        # picture is cut, and where the weights are is planned again around it; a plan, which
        # has made none, is planned again whole (_resume).
        split = args.color_correction == "split"
        # The reserve the plan leaves torch's allocator beyond each step's peak on a held run
        # (Peaks.reserve_taken), for the limit set once it is made (memory.hold).
        reserve: Mapping[str, int] | int | None = memory.RESERVE
        kept_plan = None
        # The recorded shape a resume planned again, no longer fitting the memory free, with
        # --accept-env-change (_resume, _reshape); else None.
        reshaped: Plan | None = None
        plan_record: dict[str, Any] | None = None
        if prior is not None and not planned(prior.recorded):
            kept_plan = _recorded_plan(directory / NAME, prior.recorded, planned_for, target)
            if complete(prior.recorded):
                # A finished job makes nothing again, and its manifest isn't rewritten
                # (DESIGN.md, Pause and resume), its plan no more than the rest: it stays as
                # recorded, the memory free now none of its business, nor read. Refused for the
                # memory another program holds today, it would no longer say that it is
                # finished.
                plan_record = prior.recorded["plan"]
        if kept_plan is not None and plan_record is not None:
            plan = kept_plan
        else:
            import torch

            # What the driver reports free, and what the plan may count on of it: all of it,
            # but on a driver that gives memory the card doesn't have, where the run is held to
            # less (seedvr2x/memory.py); the plan's lines and its refusals name each figure.
            free = memory.reading(_free_memory(identity.device))
            host = _host_available()
            # The system memory the plan is made with, beside memory.reading's GPU line, so that
            # each call's plan can be rebuilt from its own log (design, baton 4, 2026-10-31, item
            # d: the host's reading from the call's own log, as the GPU's). Not in the manifest's
            # record: a resume compares records. --plan and the run take this path alike. The
            # bytes beside the GiB: the plan's lines say the host's figure to 0.01 GiB and a plan
            # bound by the system memory moves at steps of a few MiB, so that two decimals could
            # not rebuild it (impl-v010, 2026-10-31, found by a sweep that missed such a step).
            if host is None:
                logger.debug("the system memory available was not read: the plan counts on none")
            else:
                logger.debug(
                    "the plan counts on %.2f GiB (%d bytes) of system memory available",
                    host / memory.GIB,
                    host,
                )
            # The DiT's figures by its file's format, fp16's, int8's or a GGUF's (peaks.DITS): a
            # plan made loads the models, so its file is there.
            assert dit is not None, "a plan made loads its models"
            dit_model = _dit_model(dit)
            try:
                plan, peaks = _plan_naming(
                    (args, shots, levels),
                    *(free, target, planned_for, pins, host),
                    split=split,
                    recorded=kept_plan,
                    compile_vae=args.compile,
                    dit_model=dit_model,
                    **keywords,
                    dit_file=dit.name,
                    model_dir=args.model_dir is not None,
                )
            except planner.PlanError as error:
                if kept_plan is None or error.shortfall is None:
                    raise
                # A resume's recorded shape that no longer fits: the words first, the figures
                # under --verbose (DESIGN.md, Memory planner, A plan shapes the output a
                # little, decided on 2026-10-28).
                logger.debug("%s", planner.worded(error))
                if not args.accept_env_change:
                    raise JobError(_kept_refusal(error)) from None
                # With --accept-env-change, planned again for what is left (same place).
                try:
                    plan, peaks = planner.plan_again(
                        *(free, target, planned_for, pins, host),
                        recorded=kept_plan,
                        refused=error,
                        split=split,
                        dit_model=dit_model,
                        runs=keywords["runs"],
                    )
                except planner.PlanError as again:
                    logger.debug("%s", planner.worded(again))
                    raise JobError(_replan_refusal(again)) from None
                if (
                    plan.window,
                    plan.encode_tiles,
                    plan.decode_tiles,
                    plan.frame_encode_tiles,
                    plan.frame_decode_tiles,
                ) != (
                    kept_plan.window,
                    kept_plan.encode_tiles,
                    kept_plan.decode_tiles,
                    kept_plan.frame_encode_tiles,
                    kept_plan.frame_decode_tiles,
                ):
                    reshaped = kept_plan
            reserve = peaks.reserve_taken()
            card = torch.cuda.get_device_name(identity.device)
            # The disk the job takes beside its output, against what its disk has free (DESIGN.md,
            # Memory planner, decided on 2026-10-28): its line among the plan's, its warning after
            # them, where it won't fit; never a refusal (disk.Disk).
            room = _disk(args, directory, segments, prior, target, final)
            # The compile cache decides the compilation's time the plan's line says: warm on a
            # resume, and its disk (planner._compile_time_said).
            from manifest import COMPILE_CACHE

            said = planner.said(
                *(plan, peaks, card, target, shots, pins),
                quality=args.quality,
                levels=_marked(args, levels),
                unmarked=_unmarked(args, shots),
                deband=args.deband,
                recorded=_kept_whole(kept_plan, reshaped),
                recorded_frame_tiles=_recorded_frame_tiles(reshaped),
                layouts=None
                if prior is None
                else _own_layouts(recorded_as(None, plan.window), prior, reshaped),
                disk=room.line(),
                compile_cache=directory / COMPILE_CACHE,
                # The smaller DiT files that plan the job better, for a new job's plan.
                smaller=planner.smaller_swaps(
                    plan,
                    peaks,
                    (free, target, planned_for, pins, host),
                    dict(
                        split=split,
                        recorded=kept_plan,
                        compile_vae=args.compile,
                        dit_model=dit_model,
                        **keywords,
                    ),
                    dit.name,
                ),
            )
            for number, line in enumerate(said):
                logger.info("%s", line)
                # The card line's other figure, the driver's, at debug right after it (design's
                # ruling, baton 3, 2026-10-30), so that --verbose reads the two together.
                if number == 0 and (detail := planner.card_detail(peaks)) is not None:
                    logger.debug("%s", detail)
            # A pass in tiles larger than any measured, which only a pin gives it: warned of,
            # once per pass (planner.beyond_measured).
            for line in planner.beyond_measured(plan):
                logger.warning("%s", line)
            short = room.warning(args.output)
            if short is not None:
                logger.warning("%s", short)
            # What shapes the output, compared on a resume, and under memory what doesn't, the
            # predicted peaks with where the weights are and the scratch's allowance, for
            # information (resume.UNCOMPARED).
            plan_record = plan.record()
            plan_record["memory"].update(peaks.record())
            if prior is None:
                # The plan's record with the first pass's, as --plan leaves it, before anything
                # else can refuse the job.
                recorded_as(plan_record, plan.window).write()
        if prior is None or not complete(prior.recorded):
            _room_on_disk(args, directory, shots, target, prior, plan)
    except (MediaError, Refusal) as error:
        listed = _listed_anyway(args, listing)
        logger.error("%s%s%s", planner.worded(error), listed, _first_kept(kept_first))
        return 1
    except _out_of_memory() as error:
        # The GPU's memory refused before the models load, where a run first works on the
        # device: the shot detector in the first pass, or the first allocation and the warm-up
        # the free memory is read with (_free_memory), another program holding the card. One
        # line and status 1, as at the load and in a unit.
        listed = _listed_anyway(args, listing)
        logger.error(
            "%s, before the models loaded: nothing was run%s%s",
            _refused(error),
            listed,
            _first_kept(kept_first),
        )
        return 1

    import numpy as np
    import numpy.typing as npt

    from media.checksums import write_checksums
    from media.files import make_directories
    from media.reader import FramesLeft
    from media.writer import SegmentWriter, Tags, Writer, open_writer
    from run import job_units, run_job
    from seedvr2x.shot_pass import NonFinite
    from shot import CopyError
    from units import Units

    remaining = list(range(len(segments)))  # the segments to write, those not finished
    # The job's record with its plan: a new job's, written since the plan was made.
    record = recorded_as(plan_record, plan.window)
    if prior is not None:
        # The job recorded there, checked whole and taken up before the models load: a plan
        # whose cuts changed, or whose shape did with the memory free, planned again
        # (_replan).
        try:
            replanned = _resume(
                record, prior, final is not None, reshaped, args.plan is not None, remade
            )
        except Refusal as error:
            logger.error("%s%s", planner.worded(error), _listed_anyway(args, listing))
            return 1
        remaining = [index for index, done in enumerate(record.finished) if not done]
        if not replanned:
            # The job as recorded: what of it is written before a unit, its first pass run
            # again or its plan taken up in another environment (a plan planned again wrote
            # its own, _replan).
            _taken_up(record, prior, looking=args.plan is not None, remade=remade)
        if not remaining:
            # Said for --plan too, which still writes the finished job's cut list, its plan. A
            # .mkv path's job isn't finished until its file is in place (DESIGN.md, Pause and
            # resume: "A finished file's job is finished once the file is in place").
            if final is None:
                logger.info(
                    "%s: finished already, its %s", directory, _plural(len(segments), "segment")
                )
            else:
                logger.info(
                    "%s: every segment made, its %s: %s",
                    directory,
                    _plural(len(segments), "segment"),
                    f"{final} is not assembled yet"
                    if args.plan is not None
                    else f"assembling {final}",
                )
            if args.plan is None:
                # A .mkv path's segments, every one finished by an earlier run, are assembled
                # now, the models not loaded (_assemble).
                return 0 if final is None else _assemble(final, record, paths, until=until)
    units = Units(directory, record)
    tags = Tags.of(stream, source.conversion.matrix_tag)
    # seedvr2x's record on each master and on the stream --segment-cmd reads (DESIGN.md, The
    # record in each output), from the job's manifest as this run has it, a resume planned again
    # included; the finished file's is written by the assembly from the same (_assemble).
    recorded_tags = _job_record(record.content()).tags()
    # The VAE compiled, as the plan has it (--compile, shot_plan.plan): its shapes from the plan,
    # its cache in the job's directory (manifest.COMPILE_CACHE), compiled as the models load.
    compilation = None
    if plan.compile_vae:
        from manifest import COMPILE_CACHE
        from seedvr2x.passes import Compilation

        runs = planned_runs(levels, len(shots))
        shapes = planner.compile_shapes(plan, target, planned_for, runs)
        compilation = Compilation(shapes, directory / COMPILE_CACHE)

    def open_scratch(path: Path) -> Writer:
        # The job's own kind of output, for the calibration's decodes (_calibrated): its master,
        # never through a segment command, which runs on its trial's frames alone (_trial).
        # PROVISIONAL (implementation, 2026-10-21): the command's own time, where it is slower
        # than the decode, shows in the decodes' ratios from the first segment on.
        size = (out_width, out_height, source.frame_rate)
        return open_writer(args.format, path, *size, tags)

    calibrating = (args, source, shots, plan, target, open_scratch, directory)
    if args.plan is not None:
        # No upscale: --plan prints the plan "without running the job" (DESIGN.md, Memory
        # planner). Its cut list first, which the first pass paid for; then the time estimate,
        # for what is left to run, which loads the models for its calibration ("It fetches and
        # checks the model files as a run does, and loads them, for the calibration").
        status = _write_plan(args, source, found_cuts, len(shots), model_files)
        if not status and not remaining and final is not None:
            # Every segment made: the assembly alone is left, ffmpeg's work, no model loaded.
            _say_assembly_left(record, final, until)
        if status or not remaining:
            return status
        loaded = _load(
            model_files,
            identity.device,
            plan.model_plan,
            reserve,
            _first_kept(kept_first),
            compilation,
        )
        if loaded is None:
            return 1
        models, loading = loaded
        planned_kept = "no time estimated; the plan and its cut list are kept"
        # Each level's time is said where nothing is made yet, deghost's from frames timed alone.
        every = planned(record.content())
        calibrated = _calibrated(models, *calibrating, planned_kept, alone=every or None)
        if calibrated is None:
            return 1
        left = job_units(units, plan, target, start="decode")
        each_level = _each_level(args, shots, segments, plan, target) if every else None
        rate = None if final is None else _disk_rate(final.parent)
        assembly = None if rate is None else _assembly_estimate(record, rate)
        said_times = (calibrated, left, args.quality, each_level, loading, assembly, compilation)
        _say_times(*said_times, marked=bool(args.marks))
        if rate is not None:
            _say_assembly_basis(record, rate)
        if until is not None:
            # Run now, after the load and the calibration it pays again.
            start = stopping.now() + datetime.timedelta(seconds=wall(loading + calibrated.seconds))
            last = None if assembly is None else (f"the assembly of {final}", assembly)
            _say_until(calibrated.clock, left, start, until, last)
        if prior is None or planned(record.content()):
            # A new job's plan, or one planned again, written before the models loaded: again,
            # with its timings, for information (DESIGN.md, Memory planner: "the timings,
            # recorded for information"); a job that has made units keeps its manifest as it is.
            assert record.plan is not None, "a plan made"
            record.plan["timings"] = calibrated.clock.record()
            record.write()
        return 0
    if until is not None and stopping.now() >= until:
        # The first pass lasted past it: no model loaded for nothing, its record kept (a new
        # job's written as the first pass accepted the source).
        logger.warning(
            "it is past %s (--until) already: nothing begun; %s",
            _date(until),
            _kept(record, len(segments)),
        )
        return EX_TEMPFAIL
    loaded = _load(
        model_files, identity.device, plan.model_plan, reserve, _first_kept(kept_first), compilation
    )
    if loaded is None:
        return 1
    models, loading = loaded
    import torch  # loaded with the models: named here for the refusals below

    from timing import Progress

    # The time estimates (DESIGN.md, Memory planner): every run calibrates, so that each unit's
    # line gives the job's time left from the first unit (decided on 2026-10-21), and a run given
    # --until holds each unit's estimate against its time. A one-file output's assembly, the job's
    # last unit, at the rate its disk writes at. The calibration leaves the models in the
    # decode's phase (calibration.calibrate), where the job's units start from.
    rate = None if final is None else _disk_rate(final.parent)
    left = job_units(units, plan, target, start="decode")
    made = "nothing of the job made" + _first_kept(kept_first)
    if kept_first is None and prior is not None:
        made = _kept(record, len(segments))
    calibrated = _calibrated(models, *calibrating, made)
    if calibrated is None:
        return 1
    clock = calibrated.clock
    assembly = None if rate is None else _assembly_estimate(record, rate)
    _say_times(calibrated, left, args.quality, None, loading, assembly, compilation, planning=False)
    if rate is not None:
        _say_assembly_basis(record, rate)
    if until is not None:
        last = None if assembly is None else (f"the assembly of {final}", assembly)
        _say_until(clock, left, stopping.now(), until, last)
    # Recorded with the plan, for information, kept current as units are made.
    assert record.plan is not None, "a plan made"
    record.plan["timings"] = clock.record()
    extra = None if rate is None else lambda: _assembly_estimate(record, rate)
    progress = Progress(clock, left, stopping.now, extra)

    if args.dump_frames is not None:
        args.dump_frames.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def open_segment(path: Path) -> Writer:
        size = (out_width, out_height, source.frame_rate)
        if args.segment_cmd is not None:
            # No checksums of what the user's command writes, so none of a file before it.
            return open_writer(
                args.format, path, *size, tags, command=args.segment_cmd, record=recorded_tags
            )
        stale = _checksums_path(directory, path, args.format)
        return open_writer(args.format, path, *size, tags, stale=stale, record=recorded_tags)

    def make(remaining: list[int], progress: Progress, after: str | None = None) -> _Outcome:
        """Make the segments `remaining`, those not finished, in order, each unit checked against
        the stop asked (Ctrl-C once, --until). The outcome's status is the exit status where the
        run stops or fails, the job kept; None where they are all made. `after` names the unit
        a Ctrl-C was asked during before this pass began, the segments' bytes read again at the
        assembly (_assemble): the pass then stops before its first unit, as one asked during the
        unit before it would."""

        def finished(which: int, checksums: list[int]) -> None:
            """A segment whole: its checksums written whole, then the segment recorded (DESIGN.md,
            Output, Checksums); none for a segment command's, whose frames are its encoder's."""
            if args.segment_cmd is None:
                path = _checksums_path(directory, paths[remaining[which]], args.format)
                make_directories(path.parent)
                write_checksums(path, checksums)
            elif final is not None:
                # What the assembly needs of a file the command wrote, asked now, not at the job's
                # end (_joinable); against the first segment finished before it.
                done = [index for index in range(len(segments)) if units.finished(index)]
                _joinable(
                    *(final, paths[remaining[which]], segments[remaining[which]].frames),
                    source.frame_rate,
                    (paths[done[0]], segments[done[0]].frames) if done else None,
                )
            units.segment_finished(remaining[which])

        # The n-th frame written is the job's frame number(n): the segments left, in order.
        ends = list(accumulate(segments[index].frames for index in remaining))

        def number(written: int) -> int:
            which = bisect_right(ends, written)
            return segments[remaining[which]].start + written - (ends[which - 1] if which else 0)

        outputs = [(paths[index], segments[index].frames) for index in remaining]
        with Stop(until) as stop:
            if after is not None:
                # Carried over from the assembly's own Stop, which the signal reached: this pass's
                # is a fresh one, and would make the whole segment before the assembly's check
                # saw it (review of 2026-10-28).
                stop.asked, stop.unit = True, after
            try:
                with SegmentWriter(outputs, open_segment, finished) as writer:

                    def write(frames: npt.NDArray[np.float32] | npt.NDArray[np.uint16]) -> None:
                        # Float frames dumped as written; a shot's frames kept between its runs come
                        # as uint16 and were dumped by the run that made them (dumped, run_job).
                        if args.dump_frames is not None and frames.dtype != np.uint16:
                            for written, frame in enumerate(frames, writer.written):
                                dumped(number(written), frame)
                        writer.write(frames)

                    def dumped(frame: int, values: npt.NDArray[np.float32]) -> None:
                        assert args.dump_frames is not None
                        path = args.dump_frames / f"frame_{frame:06d}.npy"
                        np.save(path, np.ascontiguousarray(values))

                    run_job(
                        *(models, source, shots, segments, target, args.seed, plan, units),
                        *(write, stop, args.color_correction == "split"),
                        progress=progress,
                        dump=None if args.dump_frames is None else dumped,
                    )
                written = writer.written
            except CopyError as error:
                # Derived data, removed (run_job): a resume makes it again.
                again = "; removed, made again from the input on resuming"
                logger.error("%s%s; stopped: %s", error, again, _kept(record, len(segments)))
                return _Outcome(1)
            except _Unjoinable as error:
                # A segment the assembly couldn't join (_joinable): kept, the units; the same
                # command would decode it again and write the same file.
                done = sum(units.finished(index) for index in range(len(segments)))
                logger.error(
                    "%s; stopped: %d of %d segments finished, and the units of the next ones kept:"
                    " the same command decodes that segment again, and meets the same refusal"
                    " unless its cause is gone",
                    error,
                    done,
                    len(segments),
                )
                return _Outcome(1)
            except FramesLeft as error:
                # The source's end, with a frame more than the job's record counts (run.Inputs): the
                # same command would read the last shot again and stop here again, so its line says
                # what is kept and not that it resumes; the way out is the error's own, another -o
                # (design, 2026-10-12). Before MediaError, whose kind it is.
                logger.error("%s; stopped: %s", error, _kept(record, len(segments), resumes=False))
                return _Outcome(1)
            except MediaError as error:
                # A segment command failing among them (--segment-cmd): its segment unfinished,
                # its shots' windows kept, which a resume decodes and writes again. And a tiled
                # pass's scratch that can't be made, its disk full: the user's to fix
                # (scratch.ScratchError). Derived data, its file gone; the units made before it
                # are kept, which the message says as a stop's does.
                logger.error("%s; stopped: %s", error, _kept(record, len(segments)))
                return _Outcome(1)
            except NonFinite as error:
                logger.error(
                    "%s, so not recorded; stopped: %s", error, _kept(record, len(segments))
                )
                return _Outcome(1)
            except torch.OutOfMemoryError as error:
                # The plan passed the GPU's memory: refused by the driver, or by torch where
                # seedvr2x holds it under a driver that would give system memory instead
                # (seedvr2x/memory.py), which also refuses when other programs fill the card.
                # Nothing of the unit is recorded.
                logger.error("%s; stopped: %s", _refused(error), _kept(record, len(segments)))
                return _Outcome(1)
            except Deadline as late:
                # Before Stopped, which it is: a stop by the clock has its own status, so that a
                # script tells a job to run again from a finished one and from a Ctrl-C (DESIGN.md,
                # Pause and resume, Stopping).
                assert until is not None
                logger.warning(
                    "stopped before %s, which wouldn't finish by %s (--until): %s; %s",
                    late.unit,
                    _date(until),
                    _estimated(late.cost),
                    _kept(record, len(segments)),
                )
                return _Outcome(EX_TEMPFAIL)
            except Stopped:
                logger.warning(
                    "stopped after %s, as asked; %s", stop.unit, _kept(record, len(segments))
                )
                return _Outcome(130)
            asked = stop.asked
        return _Outcome(None, asked, written)

    outcome = make(remaining, progress)
    if outcome.status is not None:
        return outcome.status
    from environment import imported

    # The versions recorded were derived before the models loaded: what the run has
    # imported since must be among them, or a resume wouldn't see it change. imported()
    # leaves out what isn't the run's, pytest or a profiler, as the record does.
    recorded = cast(dict[str, str], identity.environment["packages"])
    unrecorded = sorted(imported() - set(recorded))
    if unrecorded:
        logger.warning("not in the manifest's environment, a seedvr2x bug: %s", unrecorded)
    logger.info(
        "upscaled in %.1f s; wrote %s: %d frames, %s",
        spent(time.monotonic() - started),
        directory,
        outcome.written,
        args.format,
    )
    if final is not None:

        def remake_damaged(damaged: list[int], asked: bool) -> _Outcome:
            # The segments found damaged at the assembly, recorded unfinished (_remake): their
            # units made again by this run, its models loaded (DESIGN.md, Output, Assembly,
            # decided on 2026-10-28).
            left = job_units(units, plan, target, start="decode")
            said = "the check of the segments' bytes" if asked else None
            return make(damaged, Progress(clock, left, stopping.now, extra), after=said)

        # The job's last unit. A stop asked during the last segment's (Ctrl-C once) stops before
        # it.
        return _assemble(
            *(final, record, paths),
            asked=outcome.asked,
            until=until,
            rate=rate,
            probed=True,
            remake=remake_damaged,
        )
    return 0


@dataclass(frozen=True)
class _Outcome:
    """What a pass over the segments to make came to (_run): the exit status where it stopped or
    failed, None where they are all made; whether a stop was asked during the last unit (Ctrl-C
    once: the assembly is then not begun); the frames written."""

    status: int | None
    asked: bool = False
    written: int = 0


def _deadline(args: argparse.Namespace) -> datetime.datetime:
    """--until's time, said as a full date (DESIGN.md, Pause and resume, Stopping: "the next time
    the local clock shows HH:MM, logged as a full date"): from the time it is as the command
    starts, before a first pass that may last past it. With --plan, which runs nothing, the time
    --plan says whether the job would end by."""
    until = deadline(args.until, stopping.now())
    shown = f"--until {args.until:%H:%M}"
    if args.plan is not None:
        logger.info("%s: --plan says whether the job, run now, ends by %s", shown, _date(until))
    else:
        logger.info(
            "%s: the run stops before the first unit that wouldn't finish by %s",
            shown,
            _date(until),
        )
    return until


def _date(moment: datetime.datetime) -> str:
    """A time as a full date in its zone, as the logs say --until's: 2026-10-11 07:00 CEST."""
    return f"{moment:%Y-%m-%d %H:%M %Z}"


def _estimated(cost: float | None) -> str:
    """A unit's estimate as a stop by the clock says it: `cost` is Deadline's, already in the wall
    clock's seconds."""
    return "nothing estimates it" if cost is None else f"its estimate {spoken(cost)}"


def _disk_rate(directory: Path) -> float | None:
    """The rate the disk of a one-file output writes at, for its assembly's estimate
    (timing.disk_rate), said at debug; None, said, where the probe can't write there."""
    from timing import PROBE, disk_rate

    try:
        rate = disk_rate(directory)
    except OSError as error:
        logger.warning(
            "%s: its disk's rate not measured (%s): the assembly isn't estimated, and --until"
            " holds it to its time alone",
            directory,
            error,
        )
        return None
    logger.debug(
        "%s: its disk writes at %.0f MB/s (%d MiB written and synced)",
        directory,
        rate / 1e6,
        PROBE // 1024**2,
    )
    return rate


def _say_assembly_left(record: "Manifest", final: Path, until: datetime.datetime | None) -> None:
    """--plan's time for a one-file output whose segments are all made: its assembly alone, at
    the rate its disk writes at, and with --until whether it ends by then (DESIGN.md, Pause and
    resume, Stopping)."""
    from timing import Clock

    rate = _disk_rate(final.parent)
    if rate is None:
        return
    seconds = _assembly_estimate(record, rate)
    # The rate and the masters' count are for --verbose (design's ruling of 2026-10-29: what a user
    # does nothing with goes under --verbose), as the job's own assembly line has them.
    logger.info(
        "time: the assembly alone is left, about %s to join the segments into the finished file",
        spoken(wall(seconds)),
    )
    _say_assembly_basis(record, rate)
    if until is not None:
        _say_until(Clock(), [], stopping.now(), until, (f"the assembly of {final}", seconds))


def _masters(record: "Manifest") -> tuple[int, str]:
    """The bytes a job's masters take, and what counted them (for the debug line): those finished
    as recorded, the others by the finished ones' bytes a frame, or before any is written as the
    plan's disk line counts them (disk.masters: at most the format's figure, a PNG's raw size),
    and at most at their raw size (disk.RAW_BYTES) where it gives none, a segment command's job,
    whose encoder's compression is its own (DESIGN.md, Architecture, What it prints, decided on
    2026-11-24: counted at their raw size, the plan of an animated episode on the RTX 5090 said 1 h
    28 min to join it, 216.6 GiB of masters, where the join took 17 min 32 s on 42.16 GiB)."""
    from disk import FIGURE, masters

    width, height = record.output["size"]
    output_format = str(record.output["format"])
    frames = [segment.frames for segment in record.segments]
    counted = masters(
        frames,
        [
            size if done and size is not None else None
            for size, done in zip(record.sizes, record.finished, strict=True)
        ],
        output_format,
        (int(height), int(width)),
        record.settings.get("segment_cmd") is not None,
    )
    if counted.total is None:
        raw = RAW_BYTES.get(output_format, 6.0) * int(width) * int(height) * sum(frames)
        return round(raw), (
            "at most at their raw size until one is written, the segment command's encoder"
            " deciding their size"
        )
    if not counted.bound:
        return counted.total, "by those written"
    if output_format in FIGURE:
        return counted.total, (
            "at most by the format's figure until one is written, as the plan's disk line counts"
            " them"
        )
    return counted.total, "at most at their raw size until one is written"


def _say_assembly_basis(record: "Manifest", rate: float) -> None:
    """What the assembly's time is counted from, at debug (under --verbose): the rate its disk
    writes at and the bytes of its masters, and how they were counted (_masters)."""
    from seedvr2x.files import size_said

    total, basis = _masters(record)
    logger.debug(
        "time: the assembly counted at the rate its disk writes at, %s/s, its masters counted %s:"
        " %s",
        size_said(round(rate)),
        basis,
        size_said(total),
    )


def _assembly_estimate(record: "Manifest", rate: float) -> float:
    """A one-file output's assembly's estimate, in seconds (timing.assembly_seconds): its masters'
    bytes (_masters), its source's, at the rate its disk writes at."""
    from timing import assembly_seconds

    return assembly_seconds(rate, _masters(record)[0], record.source.path.stat().st_size)


def _say_until(
    clock: "Clock",
    units: "Sequence[Unit]",
    start: datetime.datetime,
    until: datetime.datetime,
    last: tuple[str, float] | None,
) -> None:
    """Say whether the job's units, run from start, end by --until's time under its rule
    (timing.would_end), and if not the unit it would stop before (DESIGN.md, Pause and resume,
    Stopping: "`--plan` given `--until` says whether the job ends by then and, if not, the unit
    it would stop before")."""
    from timing import would_end

    ending = would_end(clock, units, start, until, last)
    if ending.before is None:
        logger.info(
            "--until: by its estimate the job ends by %s, at about %s",
            _date(until),
            f"{ending.at.astimezone():%H:%M}",
        )
        return
    logger.info(
        "--until: by its estimate the job doesn't end by %s: it would stop before %s, at about"
        " %s, %s of its %s done; the same command then resumes",
        _date(until),
        ending.before,
        f"{ending.at.astimezone():%H:%M}",
        spoken(ending.done),
        spoken(ending.total),
    )


def _out_of_memory() -> tuple[type[BaseException], ...]:
    """torch's OutOfMemoryError, for an `except` that torch's import may come after (the
    allocator is chosen before torch is imported: memory.startup): nothing to catch while torch
    isn't loaded, no code of its own having run."""
    torch = sys.modules.get("torch")
    return () if torch is None else (getattr(torch, "OutOfMemoryError"),)  # noqa: B009


# torch's out-of-memory message, one line (c10's CUDACachingAllocator): what was asked, then the
# card's figures as torch reads them, its own count, its limit when one is set, and advice.
_OOM_ASKED = re.compile(r"CUDA out of memory\. Tried to allocate (\S+ \w+)\.")
_OOM_HELD = re.compile(
    r"Of the allocated memory (\S+ \w+) is allocated by PyTorch, and (\S+ \w+) is reserved by"
    r" PyTorch but unallocated"
)
_OOM_ALLOWED = re.compile(r" (\S+ \w+) allowed;")
_OOM_CARD = re.compile(r"GPU \d+ has a total capacity of (\S+ \w+) of which (\S+ \w+) is free")
# cudaMallocAsync's message, several lines (c10's CUDAMallocAsyncAllocator): its first says no
# figure; the request, torch's own count, the card's memory and what CUDA has free of it each
# have a line after it, and torch's limit, when one is set, two.
_OOM_ASYNC = re.compile(
    r"Currently allocated *: (?P<held>.+)\nRequested *: (?P<asked>.+)\n"
    r"Device limit *: (?P<card>.+)\nFree \(according to CUDA\): (?P<free>.+)"
)
_OOM_ASYNC_LIMIT = re.compile(r"PyTorch limit \(set by user-supplied memory fraction\)\n *: (.+)")
# torch's sizes (c10's format_size): bytes, then KiB, MiB and GiB at two decimals.
_SIZE = re.compile(r"(\d+(?:\.\d+)?) (bytes|KiB|MiB|GiB)")
_UNITS = {"bytes": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}
# What three of torch's sizes rounded to two decimals of a GiB can be off by together, and more:
# where the request and what torch holds come under its limit by less, torch's own check may be
# the one that refused.
_ROUNDING = 2**30 // 64


def _refused(error: BaseException) -> str:
    """The GPU's memory refused, in words, and whether the run was held to the card by seedvr2x
    (seedvr2x/memory.py). Of torch's own message, what happened: the request, what torch held
    and, where it is limited, its limit, each read by its own sentence. The rest of it goes: its
    advice on the allocator's settings, which are seedvr2x's here, with its link, on the same
    line; and "this process has 17179869184.00 GiB memory in use", which torch said of a
    process holding 20.7 GiB under WSL2 (an RTX 5090, 2026-10-12). A message that doesn't start
    as torch's does is given by its first line, whole: the per-unit check's (memory.check).

    The card's memory and what the driver had free of it, torch's "GPU 0 has a total capacity
    of 31.82 GiB of which 9.36 GiB is free", are kept on a driver that refuses, where they are
    the card's; they go on a run held to its card, whose driver's figure isn't (it leaves other
    programs' memory out, and stands under the card's near a full card: seedvr2x/memory.py), but
    for a run held for another program on the card under Linux's driver (memory.shared), whose
    driver's figure is the card's.
    There too, cudaMallocAsync's message, the allocator there before 2026-11-12 and a user's
    setting's still, is read
    beyond its first line, which says no figure: what was asked, what torch had allocated, and
    the same two figures, from its own lines (torch 2.14.1's words under each allocator, its
    limit refusing a request of 4 GiB: tests/test_cli_run.py); on a run held to its card, what
    was asked and what torch had allocated alone, torch's own counts. Its first line is torch's
    for its limit whatever refused (c10's CUDAMallocAsyncAllocator words every
    cudaErrorMemoryAllocation so), so where torch's limit is set (under the card's memory: an
    unset one is UINT64_MAX's figure) its figure is said, and where the request and what torch
    held come under it, the refusal is said as the driver's, with
    Windows' commit there (_commit_said)."""
    from seedvr2x import memory

    shared = memory.shared()
    held = (
        ""
        if not memory.spills()
        else " (held to the card's own memory: its driver gives more)"
        if shared is None
        else f" (held to the card's own memory, shared: {shared})"
    )
    # The driver's figures are the card's under Linux's driver, a shared card's too.
    lends = memory.spills() and shared is None
    whole = str(error)
    said = whole.partition(chr(10))[0]
    asked = _OOM_ASKED.match(said)
    if asked is not None:
        words = f"CUDA out of memory. Tried to allocate {asked[1]}"
        card = None if lends else _OOM_CARD.search(said)
        if card is not None:
            words += f", {card[2]} free of the GPU's {card[1]}"
        counted, allowed = _OOM_HELD.search(said), _OOM_ALLOWED.search(said)
        if counted is not None:
            words += f", torch holding {counted[1]} allocated and {counted[2]} more reserved"
        said = words + (f", {allowed[1]} allowed" if allowed is not None else "")
    elif (lines := _OOM_ASYNC.search(whole)) is not None:
        if lends:
            said += f": {lines['asked']} asked, torch holding {lines['held']} allocated"
        else:
            said += (
                f": {lines['asked']} asked, {lines['free']} free of the GPU's {lines['card']},"
                f" torch holding {lines['held']} allocated"
            )
        limit = _OOM_ASYNC_LIMIT.search(whole)
        allowed, card = (None, None) if limit is None else (_size(limit[1]), _size(lines["card"]))
        # torch says a limit unset as UINT64_MAX's 17179869184.00 GiB: no limit, none judged.
        if limit is not None and allowed is not None and card is not None and allowed < card:
            said += f" of the {limit[1]} it is allowed"
            counted, asked = _size(lines["held"]), _size(lines["asked"])
            if counted is not None and asked is not None and counted + asked + _ROUNDING < allowed:
                said += ": the driver refused it, not torch's limit" + _commit_said()
    return f"the GPU's memory was refused{held}: {said}"


def _size(text: str) -> int | None:
    """One of torch's sizes in its message (`_SIZE`), in bytes; None where it is no such size."""
    found = _SIZE.fullmatch(text.strip())
    return None if found is None else round(float(found[1]) * _UNITS[found[2]])


def _commit_said() -> str:
    """Beside a GPU allocation the driver refused under torch's limit, on Windows: the system's
    commit, to which Windows charges the GPU memory a process holds (blockswap.commit): a job
    memory limit of 24.9 GiB, where the run commits 31.2 GiB at its peak, refused the pool's
    growth in the calibration's encode, said in torch's words for its own limit (impl-win-4's
    run, found so by impl-win-5, 2026-11-10). Nothing elsewhere, or where it is unread."""
    from seedvr2x.blockswap import commit

    figures = commit()
    if figures is None:
        return ""
    committed, most = figures
    return (
        "; Windows counts the GPU memory a process holds in its commit charge, which the"
        " system's memory and page file bound, and a job's memory limit where the process runs"
        f" in one: {committed / 2**30:.2f} GiB committed of the system's {most / 2**30:.2f} GiB"
    )


def _directory_refused(path: Path) -> str:
    """Why a directory is no input, and what to give instead (DESIGN.md, Input, the user's
    decision of 2026-10-05; "The advice names a join by ffmpeg alone that holds the grid, tested
    with that rule"): the file its segments were split from, or their join on the frame grid,
    each way with its command (rate.grid_join), the directory in them as a shell takes it, every
    command on a line of its own (DESIGN.md, What it prints). A directory that holds pictures and
    no video segment (_segments_in) is told both ways (decided by design on 2026-12-24): a still
    picture is upscaled one at a time, and frames of a video go as a video, joined first into one
    lossless file, with the command that makes it only where its file is sure to be read as the
    frames are (_frames_joined), never a run per frame, which would upscale each alone; a PNG
    segment's own directory (_png_segment) the video's way alone."""
    from media import rate

    if not _segments_in(path) and _pictures_in(path):
        if _png_segment(path):
            return (
                f"{path}: the frames of one of seedvr2x's PNG segments; seedvr2x takes a video as"
                f" one file: {_frames_joined(path)}"
            )
        return (
            f"{path}: a directory of pictures; seedvr2x takes a still picture or a video, one"
            " file at a time. Still pictures: run it once per picture, each to an -o of its own."
            f" Frames of a video: {_frames_joined(path)}"
        )

    # The source is the only gateway, so that every cut comes from seedvr2x's own detection or a
    # cut list, and every output segment from its rules, never from an outside splitter's joins:
    # of an earlier split's 411 joins, 63 scored under scdet's threshold of 10 and 14 under 4
    # (research/docs/scene-detection.md).
    #
    # The joins, measured with ffmpeg n9.0.2 (2026-10-10) on 320x180 masters whose pictures
    # carry their number: 5,199 frames in 128 segments of 12 to 102 at 24000/1001, 25 and
    # 30000/1001, and 2,517 in 120 segments of 1 to 300, 45 of them one frame, at 24000/1001.
    # The segments: FFV1 split by stream copy, as sptenc's split cuts (the segment muxer,
    # timestamps reset), and each encoded on its own, FFV1, H.264 (libx264: its default
    # B-frames, preset slow, none), HEVC (libx265) and MPEG-2 (two B-frames) in Matroska, H.264
    # and HEVC in MP4, MPEG-2 in a program and a transport stream, H.264 with AAC audio in both
    # containers; at 25 and 30000/1001, FFV1 and H.264 alone. Each join checked for every
    # picture in order (framemd5, and the numbers read back), every timestamp against its
    # frame's time at the rate rounded to the time base, sptenc's rule, the timestamps' order,
    # ffmpeg's warnings, and seedvr2x's own first pass.
    #
    # The plain join, ffmpeg's concat demuxer and a stream copy, starts each segment where the
    # one before ends by its declared duration, which Matroska keeps in milliseconds: every
    # picture in order, but at 24000/1001 0.77 ms early a join for split segments, half a frame
    # off after 24 joins, and 0.31 ms late for segments encoded on their own, whatever the
    # codec, after 68; at 30000/1001, 0.35 and 0.37 ms early, after 41 and 45; none at 25, a
    # frame lasting whole milliseconds, nor from MP4 segments, whose durations are exact. A
    # 2,400-frame FFV1 master at 24000/1001 split into 156 segments came back 1 ms early at each
    # of the 155 joins, the last frame 155 ms early, and a default read of it by ffmpeg (vfr)
    # dropped 3 frames. Such a join was read until 2026-10-10 and is refused since, once a frame
    # lies half a frame off (source._leaves). The demuxer's input option -r changes nothing in
    # a stream copy, and it takes no -framerate.
    #
    # The join advised, a duration line a segment and every timestamp snapped (sptenc's method,
    # its ffmpeg/concat.go): every picture in order and every timestamp the master's, to the
    # tick, on each Matroska and MP4 material, both sets of segments, the three rates, and on
    # the transport streams of 12 frames and more; in MP4, across segments of one or two frames,
    # ffmpeg warned 39 times of a decoding timestamp it then set right. Durations without the
    # snap leave the frames of segments encoded on their own 41 to 43 ms apart at 24000/1001,
    # and those of split ones 33 to 35 at 30000/1001, a variable rate, refused; the snap without
    # durations, on the plain join's timestamps, puts a frame that drifted half a frame on its
    # neighbour's place. A second stream copy of the plain join that counts each packet's
    # distance from the one before in frames held as widely, without the durations, for a whole
    # second copy of the film (rate.grid_join). Typed as the message first gave it, the list by
    # echo from *.mkv, on the GPU machine (2026-10-10), at 24000/1001 on the FFV1, H.264 (with
    # B-frames), HEVC and MPEG-2 Matroska segments, 128 of each, and on H.264's at 25 and
    # 30000/1001: the same, and read by the first pass, where the plain join of each of those
    # at 24000/1001 and 30000/1001 is refused. As it gives it today, the list by printf from
    # ./*.mkv (rate.LISTED), it wasn't typed on those 128 but on the development machine, under
    # dash 0.5.12 (2026-10-12): on 30 segments of unequal lengths each of six materials, FFV1
    # split at 24000/1001, 25 and 30000/1001, and H.264, HEVC and MPEG-2 each encoded on its own
    # in Matroska at 24000/1001, 813 frames, and on 29 MPEG-2 transport streams, 812: every
    # picture in order, each frame at its place in the master (tests/test_rate.py, which types
    # it at each run, its guard against an apostrophe and its cd -- in sh, dash and bash).
    #
    # No stream copy held on Matroska segments with audio, the video's timestamps coming out 0
    # to 84 ms apart (in MP4 with audio the video held and the audio's timestamps were changed
    # at 18 joins); nor on transport stream segments of a single frame, whose timestamps ffmpeg
    # doesn't find (of two, three and four frames, on the grid: 64x48 pictures, 2026-10-12);
    # nor on program streams, whose packets without a timestamp stop Matroska's muxer, 567 of
    # 5,199 frames written, ffmpeg failing: -fflags +genpts joined those right, and 29 smaller
    # ones with 1 frame of 812 out of place, so it isn't advised. The remake held on all 31
    # materials, typed as the message gives it on the segments with audio and the single-frame
    # transport streams, the audio left out.
    return (
        f"{path}: a directory; seedvr2x takes one video file, the source, so that every cut comes"
        " from its own detection or a cut list (--cuts), and every output segment from its rules."
        " Give it the file the segments were split from, or join the segments back into one file"
        " first so that every frame keeps its place on the frame grid:\n"
        # A POSIX shell's command on any platform (a for loop, $N/$D, a glob): quoted for it.
        f"{rate.grid_join(shlex.quote(str(path)))}\n"
        "A plain join by ffmpeg's concat demuxer, -f concat -c copy alone, can drift off the"
        " grid, up to 1 ms a join, and is refused once a frame lies half a frame off its place"
    )


def _segments_in(path: Path) -> bool:
    """Whether a directory holds what a video's segments are, by their names: a video file (.mkv
    or VIDEO_SUFFIXES), or seedvr2x's own manifest, an output directory given back."""
    from manifest import NAME

    try:
        return (path / NAME).is_file() or any(
            entry.suffix.lower() in VIDEO_SUFFIXES | {".mkv"} for entry in path.iterdir()
        )
    except OSError:
        return False


def _pictures_in(path: Path) -> bool:
    """Whether a directory holds a picture, told by its content as an input is (_picture)."""
    try:
        return any(_picture(entry) is not None for entry in path.iterdir())
    except OSError:
        return False


# The rate the command for a directory of a video's frames gives the video it makes, the user's
# to choose (_join_command): the frames hold none, as picture.py's VIDEO_RATE for an animated
# picture's.
FRAMES_RATE = "24000/1001"

# A picture's name numbered as a frame of a sequence: what comes before the number, the number,
# the suffix (_numbered).
_NUMBERED = re.compile(r"(?P<before>.*?)(?P<number>\d+)(?P<suffix>\.[^.]+)", re.ASCII)


def _png_segment(path: Path) -> bool:
    """Whether a directory is one of seedvr2x's PNG segments, by its names: 000000.png and on,
    every file of it a frame (writer.PNGWriter)."""
    try:
        names = [entry.name for entry in path.iterdir() if entry.is_file()]
    except OSError:
        return False
    return "000000.png" in names and all(re.fullmatch(r"\d{6}\.png", name) for name in names)


def _numbered(path: Path) -> "tuple[str, int] | None":
    """The pattern of image2's demuxer for the frames in `path` and the first frame's number,
    where every file of the directory is a frame named by its number in one pattern, the numbers
    of one width (image2's %0Nd) and following one another from the first, with no gap (image2
    stops at the first): `frame_0001.png` to `frame_0240.png`, `DIR/frame_%04d.png` from 1;
    None for any other naming, unpadded numbers of several widths among them."""
    from media.ffmpeg import argument

    try:
        names = [entry.name for entry in path.iterdir() if entry.is_file()]
    except OSError:
        return None
    found = [_NUMBERED.fullmatch(name) for name in names]
    matches = [match for match in found if match is not None]
    if not names or len(matches) != len(names):
        return None
    if len({(match["before"], match["suffix"], len(match["number"])) for match in matches}) != 1:
        return None
    numbers = sorted(int(match["number"]) for match in matches)
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        return None
    before, digits, suffix = matches[0]["before"], matches[0]["number"], matches[0]["suffix"]
    escaped = before.replace("%", "%%") + f"%0{len(digits)}d" + suffix.replace("%", "%%")
    return f"{argument(path).replace('%', '%%')}{os.sep}{escaped}", numbers[0]


def _frame_kind(path: Path) -> "tuple[object, ...] | None":
    """What a frame is, by its header (Pillow, nothing decoded), where it is one the video path
    reads as the still path does once ffmpeg has joined it into FFV1 (_frames_joined): an RGB PNG
    of 8 or 16 bits with no transparency (bgr0, gbrp16le), or a JPEG in colour, its chroma 4:2:0
    or 4:4:4 (yuv420p, yuv444p, full range); the kind with its size, so that frames of one kind
    are told apart from mixed ones. None for any other: grey and alpha, which the video path
    refuses (yuv.py), a palette, other formats and subsamplings, a file Pillow can't open."""
    from PIL import Image

    try:
        with Image.open(path, formats=("PNG", "JPEG")) as image:
            if image.format == "PNG" and image.mode == "RGB" and "transparency" not in image.info:
                return ("PNG", image.tile[0][3] if image.tile else None, image.size)
            layers = getattr(image, "layer", None)
            if image.format != "JPEG" or image.mode != "RGB" or not layers or len(layers) != 3:
                return None
            sampling = tuple((horizontal, vertical) for _, horizontal, vertical, _ in layers)
            if len(set(sampling)) == 1:
                return ("JPEG", "4:4:4", image.size)
            if sampling == ((2, 2), (1, 1), (1, 1)):
                return ("JPEG", "4:2:0", image.size)
            return None
    except (OSError, ValueError, SyntaxError):
        return None


def _join_command(path: Path) -> str | None:
    """The ffmpeg command that joins the frames in `path` into one lossless file the video path
    reads as the still path reads the frames (design, 2026-12-24): only where every file is a
    frame of one kind it takes (_frame_kind) and they are numbered in order with no gap in one
    pattern (_numbered: the command's -start_number and %0Nd from the names); None anywhere
    else, the way then said in words alone. FFV1 in Matroska at FRAMES_RATE, as an animated
    picture's refusal makes one (picture._several_frames). No pixel format is asked: FFV1 keeps
    the frames' own, RGB's samples and a JPEG's YUV planes kept whole (ffmpeg n9.0.2,
    2026-12-24); the full range and the centred chroma tagged, a JPEG's (JFIF): untagged, its
    yuvj420p was squeezed into a limited range's codes, and its chroma's siting left to the
    video path's guess; on RGB frames the two tags change no sample."""
    from seedvr2x.errors import shell_word

    numbered = _numbered(path)
    if numbered is None:
        return None
    kinds = {_frame_kind(entry) for entry in path.iterdir() if entry.is_file()}
    if len(kinds) != 1 or None in kinds:
        return None
    pattern, first = numbered
    video = shell_word(f"{path.resolve().name or 'frames'}.mkv")
    return (
        f"ffmpeg -framerate {FRAMES_RATE} -start_number {first} -i {shell_word(pattern)} -c:v ffv1"
        f" -color_range pc -chroma_sample_location center {video}"
    )


def _frames_joined(path: Path) -> str:
    """The way of a directory of a video's frames: join them into one lossless video first, at
    their rate and in their order, and give seedvr2x that file, never a run per frame; with the
    command that does it where it is sure to be read as the frames are (_join_command)."""
    way = (
        "join them into one lossless video first, at their frame rate, keeping their order, and"
        " give seedvr2x that file, rather than a run per frame, which would upscale each frame"
        " alone"
    )
    command = _join_command(path)
    if command is None:
        return way
    return (
        f"{way}; for these frames, at {FRAMES_RATE} frames a second here (set theirs):\n{command}"
    )


def _kept(record: "Manifest", segments: int, resumes: bool = True) -> str:
    """What a run stopped before its end keeps, of a job of `segments` output segments; without
    `resumes`, for a failure the same command would meet again, whose own message gives the way
    out (reader.FramesLeft), what is kept and no more."""
    kept = (
        f"{sum(record.finished)} of {segments} segments finished, and the units of the next ones"
        " kept"
    )
    return f"{kept}: the same command resumes" if resumes else kept


def _load(
    model_files: "ModelFiles",
    device: "torch.device",
    plan: "ModelPlan",
    reserve: Mapping[str, int] | int | None = None,
    kept: str = "",
    compilation: "Compilation | None" = None,
) -> "tuple[Models, float] | None":
    """The models loaded, as plan places them (the job's Plan.model_plan, or a picture's
    still_plan.StillPlan.models), and the seconds that took, the VAE's
    compilation among them where the plan has one (`compilation`, which the load fills in with
    its seconds); None once a refusal is logged, nothing run, `kept` said after it
    (_first_kept): the memory the driver spills held first, from the memory free now that the
    first pass and the plan are made, the plan's `reserve` by step (memory.hold)."""
    import torch  # loaded since the job's identity: named here for the refusals below

    import planner
    from seedvr2x import memory
    from seedvr2x.blockswap import HostMemoryError
    from seedvr2x.compiling import CompileError
    from seedvr2x.errors import Tf32Forced
    from seedvr2x.model import load_models
    from seedvr2x.weights import ModelError, check_tf32_set, tf32_set

    started = time.monotonic()
    # Where the driver spills, torch is held again, to the memory free now that the first pass
    # and the plan are made, and refuses from here on what passes it; a check may take from that
    # limit what the plan's reserve leaves (memory.check).
    try:
        memory.hold(device, reserve=reserve)
    except torch.OutOfMemoryError as error:
        logger.error("%s, before the models loaded: nothing was run%s", _refused(error), kept)
        return None
    try:
        # An int8 DiT where this process has torch compute CUDA's float32 matrix products in
        # TF32, refused as it loads, torch imported (weights.check_tf32_set): the variable is the
        # plan's (check_tf32), a setting of the process's this. Its header is read again only
        # where a setting reads TF32 on.
        if tf32_set() is not None:
            check_tf32_set(_dit_model(model_files.dit.path), model_files.dit.path.name)
        models = load_models(
            model_files.dit.path,
            model_files.vae.path,
            device,
            model_files.hashes,
            plan,
            compilation,
        )
    except (ModelError, HostMemoryError, CompileError, Tf32Forced) as error:
        # A model file replaced since its check, during the first pass: refused as the check
        # refuses it, or as changed since its hash; or one whose bytes, read by its load, aren't
        # those the run took them for (pull.Hashes.proved). Or a host that can't hold the
        # pinned copies of the weights the plan has away from the GPU: refused before the run,
        # naming the RAM they take (DESIGN.md, BlockSwap, rewritten). Or a VAE that did not compile
        # (--compile), refused as it is, never run plain in its place. Or an int8 DiT where torch
        # computes in TF32.
        logger.error("%s", _kept_before_command(planner.worded(error), kept))
        return None
    except torch.OutOfMemoryError as error:
        # The weights the plan has on the GPU don't fit there after all: other programs hold
        # the card's memory, or the plan is wrong.
        logger.error("%s, as the models loaded: nothing was run%s", _refused(error), kept)
        return None
    seconds = time.monotonic() - started
    logger.info("models loaded in %.1f s", spent(seconds))
    return models, seconds


def _calibrated(
    models: "Models",
    args: argparse.Namespace,
    source: "Source",
    shots: "Sequence[Shot]",
    plan: "Plan",
    target: tuple[int, int],
    writer: "Callable[[Path], Writer]",
    directory: Path,
    kept: str,
    *,
    alone: bool | None = None,
) -> "Calibrated | None":
    """The job's time estimates calibrated (calibration.calibrate), through its own passes: the
    source's size, its colour correction, its writer (`writer`, the job's kind of output at a
    path), its tiles, its longest window and run, the source's first frames read through the job's
    reader, its files on the disk of `directory`, the job's directory, beside it, not in it (a
    kill would leave them there, where a resume refuses what its manifest doesn't name); None once
    a failure is logged, with what is kept (`kept`); with `alone`, frames alone timed through each
    pass too (calibrate's `alone`), for a level that takes each frame alone, the job's or one whose
    time --plan says (None: where any shot of the job takes each frame alone); where every shot's
    level takes each frame alone, its plan a frame's, the passes that time the other levels keep
    their scratch in system memory (calibrate's `frame_plan`). Each shot at its level (_levels).
    SIGTERM unwinds it, as it does the model files' fetch: its scratch removed, its ffmpeg
    processes stopped."""
    import numpy as np
    import numpy.typing as npt
    import torch

    from calibration import FIRST, FRAMES, calibrate
    from job import shot_runs
    from seedvr2x.shot_pass import NonFinite

    levels = _levels(args, shots)
    runs = [
        (run, level)
        for shot, level in zip(shots, levels, strict=True)
        for run in shot_runs(shot, QUALITY[level])
    ]
    layouts = [layout_of(run.frames, plan.window, level) for run, level in runs]
    if alone is None:
        alone = any(each_frame(level) for level in levels)
    longest = max(end - start for layout in layouts for start, end in layout)
    stream = source.stream

    # The source's frames from its first, as the run reads a shot's: through the job's reader,
    # each frame checked against the frame index, one reader read on from encode to encode, as
    # the run's reads on from shot to shot, its start paid by the calibration's warm-up (a
    # review's finding: a reader opened for each encode put ffmpeg's start in every encode's
    # constant); opened again at the first frame where a source shorter than the calibration's
    # encodes ends.
    reading: list[Any] = []  # the reader open, and the frames it has given
    given = 0

    def frames(count: int) -> npt.NDArray[np.uint16]:
        nonlocal given
        parts: list[npt.NDArray[np.uint16]] = []
        while count:
            if not reading or given == source.frames:
                close()
                reading.append(source.reader(0))
                given = 0
            part = reading[0].read(min(count, source.frames - given))
            parts.append(part)
            given += part.shape[0]
            count -= part.shape[0]
        return np.concatenate(parts)

    def close() -> None:
        if reading:
            reading.pop().stop()

    try:
        with terminable():
            return calibrate(
                *(models, target, plan, longest),
                # The encode's second length no longer than the job's longest run, which the plan
                # was made for, nor than the source's frames left after the first two encodes: a
                # reader opened again from the first frame inside that encode would put ffmpeg's
                # start in its time, and in the encode's rate (a review's finding).
                most=min(max(run.frames for run, _ in runs), source.frames - FRAMES - FIRST),
                source=(stream.height, stream.width),
                frames=frames,
                split=args.color_correction == "split",
                writer=writer,
                directory=directory.parent,
                alone=alone,
                # The job's own levels, not `alone`, which every --plan sets: where its plan is a
                # frame's, every shot taking each frame alone, the passes that time the other
                # levels keep their scratch in memory.
                frame_plan=all(each_frame(level) for level in levels),
            )
    except (MediaError, NonFinite) as error:
        logger.error("%s, in the time estimates' calibration: %s", error, kept)
    except torch.OutOfMemoryError as error:
        logger.error("%s, in the time estimates' calibration: %s", _refused(error), kept)
    finally:
        close()
    return None


def _level_units(
    shots: "Sequence[Shot]",
    segments: "Sequence[OutputSegment]",
    level: str,
    job_levels: "Sequence[str]",
    plan: "Plan",
    target: tuple[int, int],
    *,
    pinned: bool = False,
) -> "list[Unit]":
    """The units of a job of shots and segments with nothing made at the --quality level `level`
    (timing.units_of), every shot at it: its runs a shot, and each frame alone where it takes
    them so; the job's `plan` made for each shot at its level in the job, `job_levels`
    (shotruns.planned_shots: the packed shots as they are, a shot of one frame where any takes
    each frame alone). The plan's window cap says what the card holds where the user pinned it,
    `pinned` (--window, the pin itself, at least 5 latents: shot_plan.plan takes it as the cap),
    and where it split one of the packed shots it was planned for (it is then at least 5
    latents, shot_plan._own_cap): a level that packs the shots takes it there, every shot laid
    out under it. Elsewhere it is the longest packed shot's own length, or a latent where none
    is packed (a frame's plan), and lays out no longer shot (a shot at deghost in the job, 21
    frames under a cap of 2 latents, refused by window_layout): each shot is then counted in one
    window, uncapped, the time a plan of that level would take not made here. A job at one level
    is counted as before: its packed shots are all its shots, and where none was split each is
    one window under the cap too."""
    from seedvr2x.shots import shot_layout
    from timing import tokens, units_of

    per_latent = tokens(target, 1)
    packed = [shot for shot, at in zip(shots, job_levels, strict=True) if not each_frame(at)]
    split = plan.window is not None and any(
        len(shot_layout(shot.frames, plan.window)) > 1 for shot in packed
    )
    window = plan.window if pinned or split or each_frame(level) else None
    return units_of(
        shots, segments, QUALITY[level], window, per_latent, each_frame=each_frame(level)
    )


def _say_times(
    calibrated: "Calibrated",
    units: "Sequence[Unit]",
    quality: str,
    levels: "dict[str, list[Unit]] | None",
    loading: float,
    assembly: float | None = None,
    compilation: "Compilation | None" = None,
    *,
    planning: bool = True,
    marked: bool = False,
) -> None:
    """Say the time of the job's units left by a clock just calibrated (DESIGN.md, Memory planner:
    "the time per phase, the total, and the longest unit, which is how early --until may stop"),
    with each --quality level's where nothing is made yet (levels), a one-file output's assembly
    (`assembly`, seconds), and what the estimate cost: the models' load (`loading`, seconds) and
    the calibration. The VAE's compilation (`compilation`) is part of the load, paid once in a
    process, before the DiT loads: said as the part of it that it was, never added to it, and the
    run that follows pays it again in its own load (a resume pays it again at its start,
    DESIGN.md, Memory planner, "torch.compile: the VAE, opt-in, in v0.1.0"). `marked`: the cut
    list marks shots' levels, each level's time then every shot's at it, and this job's, as
    marked, the units' own (DESIGN.md, A level per shot: "`--plan` prints both before anything
    runs")."""
    from timing import job_times

    clock = calibrated.clock
    times = job_times(clock, units)
    assert times is not None, "a calibrated clock estimates every kind of unit"
    counts = {kind: sum(unit.phase == kind for unit in units) for kind in ("encode", "window")}
    decodes = sum(unit.phase == "decode" for unit in units)
    logger.info(
        "time: about %s on this GPU as it runs now: %s for %s, %s for %s, %s for the decode and"
        " write of %s",
        spoken(wall(times.total)),
        spoken(wall(times.encode)),
        _plural(counts["encode"], "encode"),
        spoken(wall(times.windows)),
        _plural(counts["window"], "window"),
        spoken(wall(times.decode)),
        _plural(decodes, "segment"),
    )
    if assembly is not None:
        # How long, at every run; the rate and the count of the masters under --verbose, in
        # _say_assembly_basis (DESIGN.md, Architecture, What it prints, decided on 2026-10-29).
        logger.info(
            "time: then about %s to join the segments into the finished file",
            spoken(wall(assembly)),
        )
    logger.info(
        "time: the longest unit, %s, about %s: --until may stop up to about 1.15 times that"
        " before its time",
        times.unit,
        spoken(wall(times.longest)),
    )
    if levels is not None:
        said: list[str] = []
        for level, listed in levels.items():
            total = job_times(clock, listed)
            assert total is not None
            mark = " (this job's)" if level == quality and not marked else ""
            said.append(f"{level} about {spoken(wall(total.total))}{mark}")
        if marked:
            said.append(f"as marked in the cut list about {spoken(wall(times.total))} (this job's)")
        logger.info("time at each --quality: %s", ", ".join(said))
    again = ", which the run pays again before its first unit" if planning else ""
    compiled = ""
    if compilation is not None and compilation.seconds > 0:
        compiled = f", {spoken(wall(compilation.seconds))} of it compiling the VAE"
    logger.info(
        "time: estimated from a calibration of %s, the models loaded in %s%s%s",
        spoken(wall(calibrated.seconds)),
        spoken(wall(loading)),
        compiled,
        again,
    )


def _final(output: Path) -> Path | None:
    """The finished file a .mkv path names, assembled from the job's output segments once they are
    all done (_assemble); None for a directory, whose segments are the output, never assembled
    (DESIGN.md, Two kinds of users)."""
    return output if output.suffix.lower() == ".mkv" else None


def _work_directory(output: Path) -> Path:
    """Where the job of the .mkv path `output` keeps its files until the file is assembled: beside
    it, its name and .work (DESIGN.md, Colour correction: `<output>.work`)."""
    return output.with_name(f"{output.name}.work")


# The black frames a segment command is tried on (_trial): a few, quick to write and to count.
TRIAL_FRAMES = 5
# What the trial's temporary directory's name begins with: a space, a single quote and a dollar.
TRIAL_PREFIX = "seedvr2x trial '$ "


def _trial(args: argparse.Namespace, declared: "Declared", size: tuple[int, int]) -> None:
    """Try --segment-cmd before any work, at every start: the command run once on TRIAL_FRAMES
    black frames at the output's `size` (height, width), format, rate and tags, through the very
    writer the run uses (writer.CommandWriter), into a temporary directory, the output's own left
    as it is; the file named as a segment is, its suffix the muxer's cue; its frames counted, as a
    segment's are, and, for a .mkv path, what the assembly needs of it asked (_joinable). A
    failure refuses the job (JobError) with the writer's message.

    DESIGN.md, Output, Writer (built on 2026-10-12): tried before any work, at every start, on 5
    black frames. A command with a typo or a missing encoder would otherwise fail once the first
    segment's shots are encoded and sampled, GPU minutes to hours in, and the command mended
    would then be another job (settings.segment_cmd). It costs 0.26 to 0.29 s with DESIGN.md's
    own example, libx265 at -crf 16, at 1920x1080 in yuv420p10le, the assembly's check of the
    file among it (measured on 2026-10-12, ffmpeg n9.0.2, 32 threads)."""
    import tempfile

    import numpy as np

    from media.ffmpeg import MediaError
    from media.writer import Tags, open_writer
    from seedvr2x.errors import JobError

    height, width = size
    stream = declared.stream
    rate = stream.frame_rate if declared.rate_override is None else declared.rate_override
    tags = Tags.of(stream, declared.conversion.matrix_tag)
    black = np.zeros((1, height, width, 3), np.float32)
    started = time.monotonic()
    # SIGTERM unwinds it as Ctrl-C does, the command stopped and the directory removed
    # (stop.terminable): the run's handlers come later.
    # In a directory whose name the shell can't take bare, a space, a quote and a dollar in it: a
    # command that quotes {out} itself, "{out}", where seedvr2x quotes the name it stands for,
    # then fails here, as it would at the first segment whose path holds a space, a parenthesis
    # or an accent (a review's finding, 2026-10-12: `cat > "{out}"` wrote in a directory named
    # plain and was refused, "Directory nonexistent", in one named `with space`).
    with terminable(), tempfile.TemporaryDirectory(prefix=TRIAL_PREFIX) as scratch:
        path = Path(scratch) / "seg_000000.mkv"
        try:
            writing = open_writer(
                args.format, path, width, height, rate, tags, command=args.segment_cmd
            )
            with writing as writer:
                for _ in range(TRIAL_FRAMES):
                    writer.write(black)
            final = _final(args.output)
            if final is not None:
                _joinable(final, path, TRIAL_FRAMES, rate, None)
        except MediaError as error:
            # The count decodes what the command wrote (writer.count_frames): a codec this
            # ffmpeg can't decode fails it, as a wrong count does.
            raise JobError(
                f"--segment-cmd, tried on {TRIAL_FRAMES} black frames before any work: {error}"
                " (its file's frames are counted by decoding them, so this ffmpeg must decode"
                " what it writes; and {out} is to be written bare, seedvr2x quoting the name"
                " it stands for, which holds a space, a quote and a dollar here, on purpose)"
            ) from None
    logger.info(
        "--segment-cmd: tried on %d black frames, %dx%d %s at %s fps, in %.1f s",
        TRIAL_FRAMES,
        width,
        height,
        args.format,
        rate,
        spent(time.monotonic() - started),
    )


class _Unjoinable(MediaError):
    """What a segment command wrote can't be assembled (_joinable): a failure of its own kind,
    which the same command would meet again."""


def _joinable(
    final: Path,
    path: Path,
    frames: int,
    frame_rate: Fraction,
    before: tuple[Path, int] | None,
) -> None:
    """Refuse (MediaError) the file at path, `frames` frames a segment command just wrote for a
    .mkv path's job, when the assembly couldn't join it into `final`: not Matroska at its
    millisecond time base, a packet short or without a timestamp, frames off the rate's grid
    (assembly.segment_refusal); or, `before` being the first segment finished before it, its
    file and frames, another codec, size or pixel format than that one's, or codec headers
    that don't decode it as its own do (assembly.joins, the assembly's own verdict): the concat
    demuxer gives every packet the first file's. A read of its packets, and a decode of the two
    only when their headers differ.

    DESIGN.md, Output, Assembly (decided on 2026-10-12): "A `--segment-cmd` job's files are
    checked as the join needs them, at the trial and as each segment is finished", so that a
    command whose files can't be joined is refused at its first one, not by the assembly's own
    check once every segment is made. A directory's segments, never assembled, are asked
    nothing."""
    from media import assembly

    refusal = assembly.segment_refusal(path, frames, frame_rate)
    if not refusal and before is not None:
        # In the segment's own directory, the job's, where the assembly's files go.
        differing = assembly.joins(before, (path, frames), frame_rate, path.parent)
        refusal = differing and f"{differing}, as {before[0].name} has them"
    if refusal:
        raise _Unjoinable(
            f"{path}: what the segment command wrote can't be assembled into {final}: {refusal};"
            " give a command whose files are Matroska holding every frame at its own time, alike"
            " from one segment to the next (another command is another job), or give -o a"
            " directory, whose segments are joined by your own tools"
        )


def _work(directory: Path) -> None:
    """Make and lock directory, a .mkv path's work directory, before anything is written there
    (_lock), as an output directory is, from the start: a second run to the same file is refused
    before its first pass. What an assembly or a rehearsal killed there left (assembly.work_file)
    goes first. A run refused before it writes anything there, by the rehearsal (_copied) or a
    later check, leaves nothing: the directory, when this made it, goes as main returns if it is
    still empty (_unmake)."""
    from media import assembly

    # Its own to remove (_unmake) only once the lock says so: another seedvr2x may have made
    # it meanwhile.
    made = not directory.exists()
    _lock(directory)
    if made:
        _MADE.append(directory)
    for left in sorted(directory.iterdir()):
        if assembly.work_file(left.name) and left.is_file() and not left.is_symlink():
            left.unlink()
            logger.info("%s: left by an assembly that was stopped, removed", left)


def _copied(source: Path, directory: Path, ffmpeg_version: str, conversions: str) -> dict[str, Any]:
    """Refuse (JobError) a source whose other streams the assembly can't take, before any work
    (assembly.preflight): an audio or subtitle stream Matroska's muxer refuses as it is, a stream
    that starts before the file's start, each named with ffmpeg's own reason and the ways out;
    else anything ffmpeg says of their remux, the very one the assembly makes, rehearsed whole
    in directory, the job's work directory (_work), after a line saying what it reads and for
    about how long. A data stream Matroska can't hold is no refusal: it is left out of the
    finished file and warned of, naming it (DESIGN.md, Output, Assembly, decided on
    2026-10-12). Returns the rehearsal's record, passed, under this ffmpeg and these conversions,
    for the manifest to hold with the first pass's (manifest.REHEARSAL).

    What is refused is refused before any work, the fix being the user's, a remux of the source
    or a directory output, rather than copied without it, or converted (DESIGN.md, Output,
    Assembly, "Before any work, at every start")."""
    from media import assembly
    from seedvr2x.errors import JobError

    refused = assembly.preflight(source, directory)
    if refused:
        raise JobError(refused)
    return _passed(ffmpeg_version, conversions)


def _passed(ffmpeg_version: str, conversions: str) -> dict[str, Any]:
    """The record of a rehearsal passed under this ffmpeg and these conversions
    (manifest.REHEARSAL)."""
    return {"passed": True, "ffmpeg": ffmpeg_version, "conversions": conversions}


def _rehearsal_trusted(recorded: dict[str, Any], ffmpeg_version: str, conversions: str) -> bool:
    """Whether the manifest `recorded` holds a rehearsal a resume takes as it is (_rehearsed)."""
    from manifest import REHEARSAL

    entry: Any = recorded.get("input")
    return isinstance(entry, dict) and cast(dict[str, Any], entry).get(REHEARSAL) == _passed(
        ffmpeg_version, conversions
    )


def _rehearsed(
    source: Path,
    directory: Path,
    recorded: dict[str, Any],
    ffmpeg_version: str,
    conversions: str,
) -> dict[str, Any]:
    """A resume's rehearsal of the source's other streams (_copied), once its input is known for
    the one recorded (_prior): not run when the manifest `recorded` holds a passed one under this
    ffmpeg and these conversions, the same content having passed it (DESIGN.md, Output, Assembly,
    decided on 2026-10-28: "a resume trusting it for the same content and `ffmpeg`"), said in
    one line; run, and returned for the manifest, otherwise (a record without one, a
    record of another ffmpeg accepted, or hand-edited).

    PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md says nothing of the warning of the data
    streams left out, which every start says): said at a trusting start too, recomputed by the
    per-stream trial of the data streams alone (assembly.left_out_said), a header each, rather
    than recorded, so that the record keeps to what DESIGN.md names."""
    from manifest import REHEARSAL
    from media import assembly

    passed = _passed(ffmpeg_version, conversions)
    entry: Any = None
    if isinstance(recorded.get("input"), dict):
        entry = cast(dict[str, Any], recorded["input"]).get(REHEARSAL)
    if entry == passed:
        logger.info(
            "%s: the assembly's rehearsal trusted from the job's record: the same input, under"
            " ffmpeg %s",
            source,
            ffmpeg_version,
        )
        assembly.left_out_said(source)
        return passed
    if entry is None:
        logger.info("%s: no rehearsal of the assembly in the job's record: run now", source)
    else:
        logger.info(
            "%s: the job's record of the assembly's rehearsal is not one of this ffmpeg: run again",
            source,
        )
    return _copied(source, directory, ffmpeg_version, conversions)


def _grid_start(source: "Source") -> None:
    """Refuse (JobError), once the first pass has timed its frames, a source whose first video
    frame comes before its file's start time (assembly.start): the assembly can't place its
    frames, and refuses it (assembly.assemble); said here, before any unit is made, not after
    the last (DESIGN.md, Output, Assembly, "Before any work": no real file has shown one, kept on
    2026-10-28)."""
    from media import assembly
    from seedvr2x.errors import JobError

    if source.index is None:
        raise ValueError(f"{source.path}: no frame index to time the assembly by: a seedvr2x bug")
    first = assembly.start(source.index)
    if first < 0:
        raise JobError(
            f"{source.path}: its first video frame is {float(-first) * 1000:.3f} ms before the"
            " file's start time, where the assembly of a .mkv path can't place it; give -o a"
            " directory, whose segments are then muxed with the source's streams by your own"
            " tools"
        )


def _assemble(
    final: Path,
    record: "Manifest",
    paths: Sequence[Path],
    asked: bool = False,
    *,
    until: datetime.datetime | None = None,
    rate: float | None = None,
    probed: bool = False,
    remake: Callable[[list[int], bool], _Outcome] | None = None,
) -> int:
    """Assemble the finished file `final` from the job's segments, every one finished, at `paths`
    in record's directory, with the source's other streams (DESIGN.md, Output, Assembly), and
    return the exit status. One unit, the job's last, run by the run that finished the last
    segment or by a later one, which loads no model: stopped before it when a stop is asked
    (`asked`: during the last segment's unit), finished when one is asked during it; a stop at
    once unwinds through the join, which kills its ffmpeg and removes its partial file
    (assembly.assemble), every segment kept for the same command to assemble. Stopped before it
    too when it wouldn't finish by --until's time (`until`), exit status 75, its estimate from the
    masters' bytes at the rate their disk writes at (`rate`, bytes per second, measured here unless
    the run `probed` it already, None where it couldn't; _assembly_estimate; DESIGN.md, Pause and
    resume, Stopping: "With a one-file output, the assembly is the job's last unit, estimated from
    the masters' size").

    The join proves its result before putting it in place (assembly.assemble), an old file's
    checksums going only as it is replaced. Then, in this order, each step safe to stop after
    (DESIGN.md, Output, Assembly, decided on 2026-10-12):
    - the file's checksums, the segments' one after the other, the file holding their frames as
      they are (stream copy), written whole beside it (DESIGN.md, Output, Checksums), none for a
      --segment-cmd job;
    - the work manifest's record of the assembly (manifest.ASSEMBLED);
    - the job's manifest beside the file (_manifest_beside), the work manifest's content whole,
      the record of the assembly with it: "The job's manifest stays beside the finished file";
    - the work directory's removal (_clear), its manifest last (resume.clear).
    A run stopped after the file, its checksums or the record assembles again; one stopped after
    the record, or during the removal, leaves the rest to the next (_assembled, _finished_file),
    which starts nothing.

    First, before the join reads them, every segment's bytes are hashed again and held to the
    SHA-256 recorded when it was finished (_damaged; DESIGN.md, Output, Assembly, decided on
    2026-10-12). A run that loaded no model (`remake` None), the assembly alone left to it, records
    a damaged one unfinished and stops, nothing assembled, exit status 1 (_remake): the same
    command then makes it again and assembles. The run that made the last segment, its models
    loaded, `remake` the function that makes segments again, makes the damaged ones again at once,
    then assembles (decided on 2026-10-28: "an unattended job should end there, not on status 1
    with the models to load again for one segment"): said in a warning, once; a segment damaged
    again stops the run with status 1, naming it."""
    from media import assembly
    from media.checksums import read_checksums, write_checksums
    from media.ffmpeg import MediaError

    directory, source = record.path.parent, record.source
    if source.index is None:
        raise ValueError(f"{source.path}: no frame index to time the assembly by: a seedvr2x bug")
    output_format = str(record.output["format"])
    segments = [(path, part.frames) for path, part in zip(paths, record.segments, strict=True)]
    sums = _checksums_beside(final)
    # What the same command does then: its checks of the job first, as at any start, no model
    # loaded and no GPU work.
    kept = (
        f"every segment finished, {len(segments)} in {directory}: the same command assembles"
        f" {final}, once it has checked the job again (its model files, its environment, the"
        " source's other streams), no model loaded"
    )
    # A segment command's segments have no checksums (--segment-cmd), nor the file they make.
    summed = record.settings.get("segment_cmd") is None
    cost = None
    if until is not None:
        rate = rate if probed else _disk_rate(final.parent)
        cost = None if rate is None else _assembly_estimate(record, rate)
    elif not probed:
        rate = None  # not measured: the check's line then gives the bytes alone
    with Stop(until) as stop:
        stop.asked = asked
        try:
            stop.check(cost, f"the assembly of {final}")
            stop.unit = f"the assembly of {final}"
            started = time.monotonic()
            logger.info("%s", _checking_said(paths, rate))
            damaged = _damaged(record, paths)
            if damaged and remake is None:
                _remake(record, paths, damaged, final)
                return 1
            if damaged and remake is not None:
                _remake(record, paths, damaged, final, loaded=True)
                # A Ctrl-C asked so far (during the hash check) stops the remake before its first
                # unit, whose own message says the job is kept.
                remade = remake(damaged, stop.asked)
                if remade.status is not None:
                    return remade.status
                # Once: the segments made again are held to the hash recorded as they were
                # finished, and one that differs stops the run.
                again = _damaged(record, paths, damaged)
                if again:
                    _remake(record, paths, again, final, twice=True)
                    return 1
                stop.asked = stop.asked or remade.asked
                stop.unit = f"the assembly of {final}"
                stop.check(cost, f"the assembly of {final}")
                started = time.monotonic()  # the line's time is the join's alone
            checksums = [
                checksum
                for path in (paths if summed else ())
                for checksum in read_checksums(_checksums_path(directory, path, output_format))
            ]
            if summed and len(checksums) != source.frames:
                raise MediaError(
                    f"{directory}: {len(checksums)} checksums for its segments' {source.frames}"
                    " frames"
                )
            joined = assembly.assemble(
                *(final, segments, source.frame_rate, source.path, source.index),
                work=directory,
                stale=sums,
                # The finished file's record, from the job's manifest, whatever the segments
                # carry: a --segment-cmd writing MP4 or a bare stream drops stream tags (DESIGN.md,
                # The record in each output).
                record=_job_record(record.content()).tags(),
            )
        except Deadline as late:
            assert until is not None
            logger.warning(
                "stopped before the assembly, which wouldn't finish by %s (--until): %s; %s",
                _date(until),
                _estimated(late.cost),
                kept,
            )
            return EX_TEMPFAIL
        except Stopped:
            logger.warning("stopped before the assembly, as asked; %s", kept)
            return 130
        except MediaError as error:
            logger.error("%s; not assembled: %s", error, kept)
            return 1
        if summed:
            write_checksums(sums, checksums)
        record.job_assembled(final.name, final.stat().st_size)
        logger.info(
            "wrote %s: %d frames from %s, with %s, and %s, assembled in %.1f s",
            final,
            joined.frames,
            _plural(len(segments), "segment"),
            joined.others,
            _plural(joined.chapters, "chapter"),
            spent(time.monotonic() - started),
        )
        try:
            _write_beside(final, record.content())
        except OSError as error:
            # The file is in place and recorded in the work directory: the same command writes
            # the manifest beside it and removes the directory (_assembled).
            logger.error(
                "%s: not written: %s; %s is assembled, and the same command writes it",
                _manifest_beside(final),
                error,
                final,
            )
            return 1
        _clear(directory, record.content())
    return 0


def _checking_said(paths: Sequence[Path], rate: float | None) -> str:
    """The line said before the segments' bytes are hashed again (_damaged), which reads every
    master once: how many, their bytes, and for about how long where the disk's rate is known
    (`rate`, bytes per second; the assembly's estimate counts this read, timing.assembly_seconds),
    the bytes alone where it isn't. Said because that read is silent otherwise, 30 to 70 minutes
    on the masters of a two-hour film on a slow disk (review of the assembly, 2026-10-28)."""
    from seedvr2x.files import size_said

    total = 0
    for path in paths:
        with suppress(OSError):  # a missing segment is found by _damaged
            total += path.stat().st_size
    said = f"checking the bytes of {_plural(len(paths), 'segment')}, {size_said(total, 2)}"
    return said if rate is None else f"{said}, {taking(wall(total / rate))}"


def _damaged(
    record: "Manifest", paths: Sequence[Path], only: Sequence[int] | None = None
) -> list[int]:
    """The segments of a job, every one finished, whose bytes are no longer those recorded when
    it was finished (DESIGN.md, Output, Assembly, decided on 2026-10-12: "Each segment's bytes
    are hashed when it is finished and checked at the assembly"): their SHA-256 read again, one
    read of the masters. A segment missing is damaged too. One with no hash recorded, which a
    code change refusing the resume should make impossible (settings.code), is said and not
    checked. `only` the segments to read, those made again by the run that found them damaged."""
    from media.ffmpeg import MediaError
    from units import digest

    found: list[int] = []
    for index, path in enumerate(paths):
        if only is not None and index not in only:
            continue
        recorded = record.hashes[index]
        if recorded is None:
            logger.warning("%s: no SHA-256 recorded for this segment: not checked", path)
            continue
        try:
            now = digest(path)
        except FileNotFoundError:
            found.append(index)
            continue
        except OSError as error:
            raise MediaError(f"{path}: not read to check its bytes: {error}") from None
        logger.debug("%s: SHA-256 %s", path, "as recorded" if now == recorded else "differs")
        if now != recorded:
            found.append(index)
    return found


def _remake(
    record: "Manifest",
    paths: Sequence[Path],
    damaged: list[int],
    final: Path,
    *,
    loaded: bool = False,
    twice: bool = False,
) -> None:
    """Set the damaged segments (_damaged) back to unfinished. Each is recorded as not finished,
    its shots' runs as not begun (their units went with it: Manifest.segment_damaged), then its
    file and checksums removed, as a resume removes an unfinished segment's
    (resume.leftovers); the other segments are kept. DESIGN.md, Output, Assembly (decided on
    2026-10-28):
    - by default, for a run that loaded no model, nothing is assembled: the error names each
      segment, its frames, and says the same command makes it again, then assembles;
    - `loaded`, the run that made the last segment, its models loaded: each segment is named in a
      warning, "its bytes changed since it was finished: the disk or another program is to
      suspect", and the caller makes it again at once (_assemble);
    - `twice`, a segment found damaged again once made again by that run: named, the run stops
      (status 1), the next start makes it again.

    PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md says "a damaged one made again", then
    "an unattended job should end there"): a run with no model loaded doesn't load them for one
    segment, as design ruled; its damaged segments are made again by the next start."""
    directory = record.path.parent
    summed = record.settings.get("segment_cmd") is None
    for index in damaged:
        record.segment_damaged(index)
    for index in damaged:
        path = paths[index]
        segment = record.segments[index]
        sums = _checksums_path(directory, path, str(record.output["format"]))
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
            if summed:
                sums.unlink(missing_ok=True)
        except OSError as error:
            # Recorded unfinished already: the resume discards what is left (resume.leftovers).
            logger.warning("%s: not removed: %s; the same command removes it", path, error)
        frames = f"frames {segment.start} to {segment.end - 1} of the job"
        if loaded:
            _bytes_changed(path, frames)
        elif twice:
            logger.error(
                "%s: damaged again, its bytes changed once more after this run made it again (%s)"
                "; nothing assembled. It is recorded as unfinished and removed",
                path,
                frames,
            )
        else:
            logger.error(
                "%s: damaged, its bytes are not those recorded when it was finished (%s);"
                " nothing assembled. It is recorded as unfinished and removed",
                path,
                frames,
            )
    if not loaded:
        logger.error(
            "%s damaged, none assembled into %s: the same command makes %s again, its shots"
            " encoded, sampled and decoded again, then assembles; the other segments are kept",
            _plural(len(damaged), "segment"),
            final,
            "it" if len(damaged) == 1 else "them",
        )


def _bytes_changed(path: Path, detail: str, again: str = "made again now") -> None:
    """The warning of a finished segment whose bytes are no longer those recorded, said in the
    same words wherever the run finds it (DESIGN.md, Output, Assembly, decided on 2026-10-28 and
    2026-10-29): at the assembly (_remake), where it is hashed, or at a start (_resume), where it
    is missing or of another size. `detail` says which segment's frames and, at a start, what was
    found; `again` what becomes of it."""
    logger.warning(
        "%s: its bytes changed since it was finished (%s): the disk or another program is to"
        " suspect; %s",
        path,
        detail,
        again,
    )


def _assembled(
    args: argparse.Namespace,
    cuts: list[int],
    final: Path,
    directory: Path,
    recorded: dict[str, Any],
) -> bool:
    """Whether the job recorded in directory, the work directory of `final`, was assembled
    already, its manifest saying so (manifest.ASSEMBLED) and the file there with the size
    recorded: a run stopped, or killed, between the file put in place and the work directory
    removed, or one that left the directory for what it held of someone else's. The manifest
    beside the file is written first where it is missing (a kill between the record and it:
    _manifest_beside; DESIGN.md, Output, Assembly, decided on 2026-10-12), then the removal
    finished (_clear), and the run starts nothing: no first pass, no model. Else, the record's
    file missing or of another size, the record is dropped and the job assembled again from its
    segments, which a removal begun then makes a resume refuse, naming the first one missing
    (resume.leftovers).

    Only for the job asked: refused (JobError), nothing removed, when the job recorded is
    another, as far as is told here without a hash: the source's size, and every setting the
    command line gives (_settings without the model files; HASHED). The file there is then
    another job's, which exit status 0 would pass for this one's (a review's finding,
    2026-10-12: another source and seed given the same -o).

    PROVISIONAL (implementation, 2026-10-10: DESIGN.md has the work directory removed and says
    nothing of a stop during it): the record is the cheap way to make a kill during the removal
    of 100 GiB harmless, a directory half removed being otherwise refused by the next run. With
    --plan, FILE isn't written, which is said: the job's first pass's record may be gone with
    the directory, and the manifest beside the file then holds the job (_finished_file)."""
    from manifest import ASSEMBLED
    from seedvr2x.errors import JobError

    entry: Any = recorded.get(ASSEMBLED)
    if not isinstance(entry, dict):
        return False
    record = cast(dict[str, Any], entry)
    size = final.stat().st_size if final.is_file() else None
    if record.get("name") != final.name or size != record.get("bytes"):
        logger.warning(
            "%s: assembled as %s, %s bytes, its manifest says, but %s: assembled again",
            directory,
            record.get("name"),
            record.get("bytes"),
            f"{final} is missing" if size is None else f"{final} holds {size}",
        )
        return False
    import resume

    settings: Any = recorded.get("settings")
    source: Any = recorded.get("input")
    was = {
        "settings": {
            name: value
            for name, value in cast(dict[str, Any], settings).items()
            if name not in HASHED
        }
        if isinstance(settings, dict)
        else settings,
        "input": {"bytes": cast(dict[str, Any], source).get("bytes")}
        if isinstance(source, dict)
        else source,
    }
    now = {
        "settings": _settings(args, cuts, None),
        "input": {"bytes": args.input.stat().st_size},
    }
    found = resume.differences(was, now)
    if found:
        raise JobError(
            f"{directory}: the work directory of another job than the one asked, which {final}"
            " was assembled from already; it differs in:\n  "
            + "\n  ".join(found[:20])
            + (f"\n  and {len(found) - 20} more" if len(found) > 20 else "")
            + f"\nNothing was removed: remove {directory}, or choose another -o"
        )
    logger.info("%s: assembled already, %d bytes", final, size)
    beside = _manifest_beside(final)
    if not beside.exists():
        # A run killed between the record of the assembly and the manifest beside the file
        # (_assemble's steps): written from the work directory's, before it goes.
        try:
            _write_beside(final, recorded)
        except OSError as error:
            raise JobError(
                f"{beside}: not written: {error}; {final} is assembled, and the work directory"
                " kept for the same command to write it"
            ) from None
        logger.info("%s: written, from the manifest in %s", beside, directory)
    _clear(directory, recorded)
    if args.plan is not None:
        logger.warning(
            "--plan %s: not written, the job being finished and its work directory removed: its"
            " frame index, which a cut list is drawn from, is gone with it",
            args.plan,
        )
    return True


def _clear(directory: Path, content: dict[str, Any]) -> None:
    """Remove the work directory of a .mkv path, its job assembled, `content` its manifest's: this
    job's files, then the directory (resume.clear); what else is there is left, and said, as is
    a removal the file system refuses: the file is in place, and its job's manifest beside it
    (_write_beside) before this, so nothing here fails the run."""
    import resume

    try:
        foreign = resume.clear(directory, content)
    except OSError as error:
        logger.warning(
            "%s: not removed: %s; its job is assembled, and it is left as it is: remove it by hand",
            directory,
            error,
        )
        return
    if foreign:
        logger.warning(
            "%s: not removed, holding what isn't this job's: %s%s; it is left as it is, with the"
            " job's manifest: remove it by hand",
            directory,
            ", ".join(foreign[:5]),
            f" and {len(foreign) - 5} more" if len(foreign) > 5 else "",
        )
    else:
        logger.info("%s: removed, its job assembled", directory)


def _output(args: argparse.Namespace) -> Path:
    """The directory the job's files go in: its output segments, manifest, frame index, units and
    checksums. For a .mkv path, the finished file's (_final), its work directory beside it
    (_work_directory), where the segments wait for their assembly; else the output itself, a
    directory of segments (DESIGN.md, Output). Either is new or empty, which keeps another run's
    files out of what sptenc reads or the assembly joins, or holds a job's manifest, which resume
    reads back (resume.leftovers checks the rest); anything else is refused, never deleted. A
    .mkv path's job runs in its work directory as a directory's does in its own: every job keeps
    its units in files (units.Units), none in memory.

    A .mkv path already a file (or a link to one) is no obstacle only to the job that made it:
    its manifest beside it (_manifest_beside), or its work directory's, a run having been killed
    before the manifest was written beside it (DESIGN.md, Output, Assembly, decided on
    2026-10-12: "an `x.mkv` with no manifest beside it is refused, where today a new job replaces
    it without a word"). Refused before anything is written, the file untouched. A work directory
    with no manifest is the removal's leftover of a finished job when the manifest beside the file
    is there (_run finishes it), else refused when not empty."""
    from manifest import NAME
    from seedvr2x.errors import JobError

    output: Path = args.output
    # The output naming the source itself: its file, once assembled, would replace the source,
    # the one thing a job can't make again, and its checksums' file and its manifest likewise.
    # The same file when the name exists, by whatever path (a relative name, a linked directory);
    # else the same place (DESIGN.md, Output, What -o names, decided on 2026-10-12: an -o "that
    # names the source" is refused; found by a review, `seedvr2x film.mkv -o film.mkv` leaving
    # the upscale under the source's name).
    named = {output: "the output"}
    if _final(output) is not None:
        named[_checksums_beside(output)] = "the output's checksums"
        named[_manifest_beside(output)] = "the output's manifest"
    for written, said in named.items():
        if _same(written, args.input):
            said = said if written == output else f"{said}, {written},"
            raise JobError(f"{output}: {said} is the source itself; choose another -o")
    # Matroska is the one container assembled, the segments' own (media/writer.py); the other
    # video suffixes stay refused (DESIGN.md, Output, What -o names, decided on 2026-10-12).
    if output.suffix.lower() in VIDEO_SUFFIXES:
        raise JobError(
            f"{output}: a video file name; the finished file is a .mkv path, such as"
            f" {output.with_suffix('.mkv')}, and the output segments go in a directory"
        )
    directory, what = output, "the output directory"
    finished = False
    if _final(output) is not None:
        if output.is_dir():
            raise JobError(f"{output}: a directory; a .mkv path names the finished file")
        if args.format == "png":
            raise JobError(f"{output}: PNG output goes to a directory")
        directory, what = _work_directory(output), f"the work directory of {output}"
        if os.path.lexists(directory) and (directory.is_symlink() or not directory.is_dir()):
            raise JobError(
                f"{directory}: not a directory; {output}'s job keeps its files there until the"
                " file is assembled: remove it, or choose another -o"
            )
        record = _manifest_beside(output)
        if os.path.lexists(record) and not record.is_file():
            raise JobError(f"{record}: not a file; it holds {output}'s job: remove it")
        finished = record.is_file()
        if os.path.lexists(output) and not finished and not (directory / NAME).is_file():
            raise JobError(
                f"{output}: a file with no {record.name} beside it: not replaced; remove it, or"
                " choose another -o"
            )
    elif output.is_file():
        raise JobError(f"{output}: a file; the output segments need a directory")
    dumps: Path | None = args.dump_frames
    if dumps is not None and dumps.resolve().is_relative_to(directory.resolve()):
        raise JobError(f"--dump-frames {dumps}: in {what}, which holds the job's own files only")
    work = directory != output
    if (
        directory.is_dir()
        and not _empty(directory, work)
        and not (directory / NAME).is_file()
        and not finished
    ):
        raise JobError(
            f"{directory}: not empty, and no {NAME} to resume from; "
            + (
                f"{output}'s job keeps its files there: remove it, or choose another -o"
                if work
                else "the output segments need a new or empty directory"
            )
        )
    return directory


def _segments(
    args: argparse.Namespace,
    source: "Source",
    shots: "Sequence[Shot]",
    directory: Path,
) -> "tuple[list[OutputSegment], list[Path]]":
    """The output's segments and each one's path in the job's directory (_output): the source's
    shots, merged to --min-segment, and named as sptenc's split names its own (DESIGN.md,
    Output)."""
    from job import merged_segments

    segments = merged_segments(shots, source.frames, source.frame_rate, args.min_segment)
    suffix = "" if args.format == "png" else ".mkv"
    return segments, [directory / f"{segment.name}{suffix}" for segment in segments]


def _checksums_path(directory: Path, output: Path, output_format: str) -> Path:
    """Where the checksums of the output segment at path `output` go: in SUMS, in the job's
    directory (DESIGN.md, Output, Checksums); a finished file's own go beside it
    (_checksums_beside)."""
    from manifest import SUMS, checksums_file

    return directory / SUMS / checksums_file(output.name, output_format)


def _same(path: Path, other: Path) -> bool:
    """Whether path and other name one file: the same file when both exist, however each is
    spelled (os.path.samefile); else the same place, links followed."""
    try:
        return os.path.samefile(path, other)
    except OSError:
        return path.resolve() == other.resolve()


def _checksums_beside(output: Path) -> Path:
    """Where the checksums of the finished file `output` go: beside it, its name and .crc32
    (DESIGN.md, Output, Checksums)."""
    return output.with_name(f"{output.name}.crc32")


def _manifest_beside(output: Path) -> Path:
    """Where the manifest of the finished file `output` stays: beside it, its name and
    .manifest.json (DESIGN.md, Output, Assembly, decided on 2026-10-12: "The job's manifest stays
    beside the finished file (`x.mkv.manifest.json`)"). PROVISIONAL (impl-v010, 2026-10-28: the
    suffix is the text's own example, x.mkv.manifest.json)."""
    return output.with_name(f"{output.name}.manifest.json")


def _write_beside(final: Path, content: dict[str, Any]) -> None:
    """Write the job's manifest beside the finished file `final` (_manifest_beside): its content
    whole, the record of the assembly with it, written as every manifest is (manifest.
    write_content)."""
    from manifest import write_content

    write_content(_manifest_beside(final), content)


def _refuse_foreign(path: Path, content: dict[str, Any], work: bool = False) -> None:
    """Refuse (JobError) the directory of the manifest at path, `content` its record as read,
    where it holds anything not this job's, judged from the record alone as soon as it is read
    (main._run): before the first pass, an hour of decode, and before a .mkv path's remux
    rehearsal, which writes in its work directory and removes a stopped assembly's leftovers by
    their names (main._work; DESIGN.md, Pause and resume, decided on 2026-10-21). seedvr2x's own
    files are accepted by their names, what the run discards or takes up: the manifest, the frame
    index and their partial files, the units' directory (STATE), the checksums' (SUMS) and the
    compile cache (COMPILE_CACHE), each segment's file recorded, finished or not, with its
    partial file and a segment command's, and in a .mkv path's work directory (`work`) the
    assembly's work files (assembly.work_file). Anything else is refused, nothing written or
    removed; what the units' and checksums' directories hold is judged later, by the job's
    layout (leftovers). A record whose segments can't be read so is left to the checks after it,
    which refuse it (main._prior).
    Here, not in resume.py, which imports torch: it runs before the allocator is chosen
    (memory.startup). PROVISIONAL (implementation, 2026-10-21): the directory's own entries
    alone are judged here."""
    from manifest import COMPILE_CACHE, INDEX, NAME, STATE, SUMS
    from media.assembly import work_file
    from media.files import command_partial, partial_path
    from seedvr2x.errors import JobError

    directory = path.parent
    segments = content.get("segments")
    if not isinstance(segments, list):
        return
    names = {
        NAME,
        partial_path(path).name,
        STATE,
        SUMS,
        INDEX,
        COMPILE_CACHE,
        partial_path(directory / INDEX).name,
    }
    # A segment command's partial file only where the record has a command, as leftovers has it
    # (the review, 2026-10-21).
    settings = content.get("settings")
    commanded = (
        isinstance(settings, dict) and cast(dict[str, Any], settings).get("segment_cmd") is not None
    )
    for segment in cast(list[Any], segments):
        name: object = (
            cast(dict[str, Any], segment).get("name") if isinstance(segment, dict) else None
        )
        if not isinstance(name, str):
            return
        file = directory / name
        names.update((file.name, partial_path(file).name))
        if commanded:
            names.add(command_partial(file).name)
    foreign = sorted(
        entry.name
        for entry in directory.iterdir()
        if entry.name not in names and not (work and work_file(entry.name))
    )
    if foreign:
        raise JobError(f"{directory}: not this job's: {', '.join(foreign[:5])}")


def _empty(directory: Path, work: bool = False) -> bool:
    """Whether directory holds nothing, but what an interrupted first write of the manifest left,
    which the next write replaces: the manifest's partial file, the frame index written whole
    before it (manifest.INDEX), or the index's partial file; and, in a .mkv path's work
    directory (`work`), what a rehearsal of its assembly left when killed (_work), which the
    next start removes."""
    from manifest import INDEX, NAME
    from media.assembly import work_file

    left = {f"{NAME}.partial", INDEX, f"{INDEX}.partial"}
    return all(
        entry.name in left or (work and work_file(entry.name)) for entry in directory.iterdir()
    )


def _write_index(directory: Path, source: "Source") -> None:
    """Write the source's frame index beside the manifest, whole (manifest.INDEX), the shot
    detector's probabilities with it when it ran."""
    from manifest import INDEX

    if source.index is None:
        raise ValueError(f"{source.path}: no frame index to write")
    source.index.write(directory / INDEX)


# How to free the card's memory, as a resume's refusal and its early warning say it (DESIGN.md,
# Memory planner, A plan shapes the output a little, decided on 2026-10-28: "quit the programs
# using the GPU, those closed to the tray too, the manual saying how to see them on each system").
# PROVISIONAL (impl-v010, 2026-10-28: the manual's text is design's to give): the line points to
# the manual's "GPU memory" section by name, where nvidia-smi and the Task Manager are already
# named; design may name another.
FREE_THE_CARD = (
    "quit the programs using the GPU, those closed to the system tray too (the manual's"
    ' "GPU memory" section says how to see them on each system)'
)
# What the checks that come before a resume's plan take, for the early warning to say for how long
# the memory can be freed: the source's hash and a one-file output's remux rehearsal, both by the
# source's size, at the rates of milestone 7's third night on an RTX 5090, 2026-10-27, whose source
# was a 7.49 GB file: hashed in 36 s and rehearsed in 66 s (DESIGN.md, Memory planner, A resume
# whose recorded shape no longer fits, as design worded it on 2026-10-29), in bytes a second. The
# rehearsal is a one-file output's alone (_copied). PROVISIONAL (impl-v010, 2026-10-29: rates of
# one night's disk, not a timed read). Until 2026-10-29 the source was taken for 26 GB, 3.5 times
# what that night's was. The model files' hashes, 2 min that night, counted until 2026-11-04: a
# resume vouches for them by its record's sizes and times, and their load, after the plan, reads
# them (_vouch_models; DESIGN.md, Pause and resume, decided on 2026-11-03); one touched since
# is hashed before the plan, beyond the minutes said, which never says too much.
CHECK_SOURCE_RATE, CHECK_REHEARSAL_RATE = 7.49e9 / 36, 7.49e9 / 66


# What a refusal, and the early warning, say where no memory freed on the card gives the shape
# what it lacks (shot_plan._freeable). PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md gives the way
# out for programs alone): advice to quit programs would be advice nobody can follow (a review's
# find, 2026-10-12). DESIGN.md, Memory planner, A plan shapes the output a little (decided on
# 2026-10-28): "Where quitting programs can't free enough, it says the job needs a card with more
# memory free."
NOT_FREEABLE = (
    "quitting programs does not free that much on this card: the job needs a card with more"
    " memory free"
)


def _plan_naming(
    job: tuple[argparse.Namespace, "Sequence[Shot]", list[str]], *positional: Any, **options: Any
) -> "tuple[Plan, Peaks]":
    """planner.plan_naming for a new job or a resume (`job`: the arguments, the shots and their
    levels), a new plan refused where one run a shot fits it worded with the level first
    (_level_first)."""
    import planner

    try:
        return planner.plan_naming(*positional, **options)
    except planner.PlanError as error:
        if options.get("recorded") is not None or not error.one_run:
            raise
        naming = {key: value for key, value in options.items() if key not in NAMING_ONLY}
        raise _level_first(error, *job, positional, naming) from None


# planner.plan_naming's own keywords, which planner.plan doesn't take.
NAMING_ONLY = ("dit_file", "model_dir")


def _level_first(
    error: "PlanError",
    args: argparse.Namespace,
    shots: "Sequence[Shot]",
    levels: list[str],
    positional: tuple[Any, ...],
    options: dict[str, Any],
) -> "PlanError":
    """A new plan refused where the same job with one run a shot fits (PlanError.one_run): its way
    out names the level first, before the refusal's own (design, 2026-12-24): --quality standard
    where the shots it sets plan the job run once, else the marks of the shots the cut list marks
    at a level of several runs, else both; the refusal's facts as they are. A later run of a
    shot, laid out as a whole shot, can run longer windows than the shot (shot_plan.plan's
    `runs`): at 4K, a shot of 18 frames at maximum is refused on 9.83 GiB free where standard
    plans it at full resolution."""
    import planner

    several = [index for index, level in enumerate(levels) if QUALITY[level] > 1]
    marked = [index for index in several if shots[index].start in args.marks]
    unmarked = [index for index in several if index not in marked]
    # The runs are the packed shots', in order, a frame alone's shot last (shotruns.planned_runs).
    packed = [index for index, level in enumerate(levels) if not each_frame(level)]

    def fits(once: list[int]) -> bool:
        counts = list(options["runs"])
        for position, index in enumerate(packed):
            if index in once:
                counts[position] = 1
        try:
            planner.plan(*positional, **{**options, "runs": counts})
        except planner.PlanError:
            return False
        return True

    frames = [str(shots[index].start) for index in marked]
    one = len(frames) == 1
    at = frames[0] if one else f"{', '.join(frames[:-1])} and {frames[-1]}" if frames else ""
    named = f"the shot at frame {at}" if one else f"the shots at frames {at}"
    if unmarked and fits(unmarked):
        way = "--quality standard plans it, " + (
            "the shots the cut list doesn't mark run once" if args.marks else "each shot run once"
        )
    elif marked and fits(marked):
        way = f"{named} marked standard in the cut list plan{'s' if one else ''} it,"
        way += f" {'that shot' if one else 'those shots'} run once"
    else:
        way = f"--quality standard, with {named} marked standard in the cut list, plans it, each"
        way += " shot run once"
    said = error.words(planner.option)
    found = said.rfind(planner.option(error.instead)) if error.instead is not None else -1
    colon = said.rfind(": ", 0, found) if found > 0 else -1
    if colon < 0:
        return error.reworded(f"{said}: {way}")
    # On a held run the library's ways follow what would have to be freed, or what the run is
    # short of (shot_plan._to_free): the level's way after that part, not inside its sentence.
    rest = said[colon + 2 :]
    held = HELD_PART.match(rest)
    part = held.group(0) if held else ""
    return error.reworded(f"{said[:colon]}: {part}{way}; or {rest[len(part) :]}")


# shot_plan._to_free's part of a held run's refusal, before the ways out.
HELD_PART = re.compile(r"\d+\.\d\d GiB (?:short|more would have to be freed on the card for it); ")


def _kept_refusal(error: "PlanError") -> str:
    """The words of a resume's refusal for want of memory (PlanError.shortfall), in the order
    DESIGN.md has them (Memory planner, A plan shapes the output a little, decided on 2026-10-28):
    that the job is kept and the same command resumes it; the phase that doesn't fit and what
    it lacks, in GiB; how to free it. The figures (the reading, the budget, both reserves) are
    the error's message, said under --verbose by the caller."""
    import planner

    short = error.shortfall
    assert short is not None
    lines = ["the job is kept, nothing is lost, and the same command resumes it"]
    if short.host:
        # PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md words the card's memory alone): the
        # system's memory falls short, which quitting the GPU's programs doesn't cure and whose
        # figures are the cure's, so they stay in the refusal, whole.
        lines.append(planner.worded(error))
    else:
        lines.append(f"{short.what} lacks {short.short} GiB of the card's memory")
        if short.freeable:
            lines.append(f"to free it, {FREE_THE_CARD}")
        else:
            lines.append(NOT_FREEABLE)
    # The third way out (DESIGN.md, same place: "Without the flag the refusal names it").
    lines.append(
        "or run it again with --accept-env-change, which plans the rest of the job again for the"
        " memory free now, its output from there no longer the uninterrupted run's bit for bit"
    )
    return "\n".join(lines)


def _replan_refusal(error: "PlanError") -> str:
    """The words of a refusal of a resume whose shape --accept-env-change planned again for the
    memory free (planner.plan_again), which that memory still doesn't hold: that the job is kept
    and the same command resumes it, what the plan still lacks as the planner words it, and how
    to free it where the card's memory is what lacks. The pins on the command line are kept (a
    pin is a setting), and the planner's refusal names what a pin lacks. PROVISIONAL (impl-v010,
    2026-10-28: DESIGN.md says "refused as any plan the memory can't hold"): the planner's own
    sentence, its figures with it, as DESIGN.md's refusal of a new job has them."""
    import planner

    lines = [
        "the job is kept, nothing is lost, and the same command resumes it",
        "its shape planned again for the memory free now, as --accept-env-change takes, still does"
        f" not fit: {planner.worded(error)}",
    ]
    if error.phase != "host":
        lines.append(f"to free it, {FREE_THE_CARD}")
    return "\n".join(lines)


def _checks_ahead(args: argparse.Namespace, rehearses: bool) -> int:
    """The seconds the checks that come before a resume's plan take, for the early warning: the
    source's hash and a one-file output's remux rehearsal where it runs, its record not trusted
    (`rehearses`; _rehearsed), both by the source's size (CHECK_*); the model files, vouched for
    by the record, are read by their load, after the plan."""
    try:
        source = args.input.stat().st_size
    except OSError:
        source = 0
    rehearsal = source / CHECK_REHEARSAL_RATE if rehearses else 0
    return round(source / CHECK_SOURCE_RATE + rehearsal)


def _early_memory(
    args: argparse.Namespace,
    recorded: dict[str, Any],
    target: tuple[int, int],
    pins: "Pins",
    *,
    rehearses: bool,
) -> None:
    """Warn at once, as soon as a resume's record is read, where the memory free on the card
    doesn't hold its recorded shape, so that it can be freed while the files are checked (DESIGN.md,
    Memory planner, A plan shapes the output a little, decided on 2026-10-28). The card is read
    through NVML alone (memory.card_state; memory.early takes this process's CUDA context off it):
    no torch, no CUDA context, no GPU probe (memory.startup). The planner's own arithmetic judges
    the record's shot, plan and pins, the system memory and the weights' placement as it will
    later, but for the system memory, unread before torch (blockswap.available). The refusal stays
    at the plan, later, the memory moving meanwhile; this never refuses, and says in a debug line
    where it judged nothing. PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md says "NVML only"
    and no more): the host's memory unchecked here."""
    import planner
    from manifest import NAME, marks_of
    from seedvr2x import memory
    from seedvr2x.errors import Refusal
    from seedvr2x.passes import Plan
    from seedvr2x.shotruns import planned_shots
    from seedvr2x.shots import Shot

    state = memory.card_state()
    if state is None:
        logger.debug(
            "the memory free on the card isn't read through NVML: not judged before the checks"
        )
        return
    try:
        known = Plan.recorded(recorded.get("plan"))
        shots = [Shot(int(shot["start"]), int(shot["end"])) for shot in recorded["shots"]]
        # The recorded job's levels, which a resume is held to (a frame's plan at deghost), each
        # shot's its mark or the job's (manifest.MARKS).
        settings: dict[str, Any] = recorded.get("settings") or {}
        level = str(settings.get("quality", "standard"))
        levels = shot_levels(shots, level, marks_of(settings, Path(NAME)))
        runs = planned_runs(levels, len(shots))
        shots = planned_shots(shots, levels)
        planner.check_recorded(known, shots, target)
        dit_model = _early_dit_model(args)
        if dit_model is None:
            logger.debug(
                "the recorded plan isn't judged before the checks: the DiT's file, which says"
                " the figures of its format, isn't there, or isn't a DiT seedvr2x runs: the"
                " checks say which"
            )
            return
        planner.plan(
            memory.early(*state),
            target,
            shots,
            pins,
            None,
            split=args.color_correction == "split",
            recorded=known,
            dit_model=dit_model,
            runs=runs,
        )
    except planner.PlanError as error:
        short = error.shortfall
        if short is None:
            logger.debug(
                "the recorded plan isn't judged before the checks: %s", planner.worded(error)
            )
            return
        # The error's words say what NVML read and the context counted off it (shot_plan._there).
        logger.debug("before the checks: %s", planner.worded(error))
        # With --accept-env-change, a resume still short at the plan is planned again for the
        # memory free (DESIGN.md, Memory planner, decided on 2026-10-28), not refused: the second
        # line says that, and no more than the freeing the user can still do meanwhile. Where
        # quitting programs can't free enough (shot_plan._freeable), the line says what the refusal
        # would (_kept_refusal), with no advice to free the card and no minutes to do it in.
        if not short.freeable:
            then = (
                "the rest of the job is planned again for the memory free if it is still short at"
                " the plan (--accept-env-change); %s"
                if args.accept_env_change
                else "%s"
            )
            freeing: tuple[object, ...] = (NOT_FREEABLE,)
        else:
            minutes = max(1, math.ceil(_checks_ahead(args, rehearses) / 60))
            if args.accept_env_change:
                then = (
                    "the rest of the job is planned again for the memory free if it is still short"
                    " at the plan (--accept-env-change), unless it is freed meanwhile, within the"
                    " checks now running (about %d min): to free it, %s"
                )
                freeing = (minutes, FREE_THE_CARD)
            else:
                then = (
                    "to free it, %s; the checks now running take about %d min, within which to"
                    " free it"
                )
                freeing = (FREE_THE_CARD, minutes)
        logger.warning(
            "the card's free memory, read now, does not hold the recorded plan: %s lacks %s GiB of"
            " the card's memory; this is an early reading, the check that counts comes once the"
            " files are checked\n" + then,
            short.what,
            short.short,
            *freeing,
        )
    except (Refusal, KeyError, TypeError, ValueError) as error:
        logger.debug("the recorded plan isn't judged before the checks: %s", planner.worded(error))


def _kept_before_command(refusal: str, kept: str) -> str:
    """A refusal with what is kept (_first_kept) said before the command it advises on a line of
    its own, which stays its last line, to be copied whole (DESIGN.md, Architecture, What it
    prints, decided on 2026-10-29): the pin's refusal of a file read by its load, after the first
    pass (pull.check_pin; DESIGN.md, Weights, decided on 2026-11-03)."""
    first, newline, command = refusal.partition("\n")
    return f"{first}{kept}{newline}{command}"


def _first_kept(directory: Path | None) -> str:
    """What a refusal adds once the job's directory holds a plan, the record of its first pass
    with no unit made (_run): that the pass is kept, and that a run takes it up without a second
    decode (DESIGN.md, Pause and resume, A plan): the same command, or one whose settings differ
    in what the pass doesn't read, the ways out a refusal names. Nothing before then."""
    if directory is None:
        return ""
    return (
        f"; the first pass is kept in {directory}: the same command takes it up, or one changing"
        " what is named here, without decoding the source again"
    )


def _first_write(record: "Manifest", source: "Source") -> None:
    """A new job's first write in its directory: the frame index, whole, then the manifest naming
    it (manifest.INDEX)."""
    record.path.parent.mkdir(parents=True, exist_ok=True)
    _write_index(record.path.parent, source)
    record.write()


def _first_pass(
    declared: "Declared", model_files: "ModelFiles", device: "torch.device"
) -> "FirstPass":
    """The first pass over the source, its content hashed meanwhile, for the manifest
    (source.first_pass); with the shot detector when its file was resolved (no --cuts):
    TransNetV2 on the job's device, fed every frame the pass decodes, its memory given back
    before the models load (DESIGN.md, Shot detection; Memory planner, Budget)."""
    from media.source import first_pass
    from seedvr2x.detector import Detector

    if model_files.detector is None:
        return first_pass(declared, hashed=True)
    with Detector(model_files.detector.path, device, hashes=model_files.hashes) as detector:
        return first_pass(declared, hashed=True, detector=detector)


def _free_memory(device: "torch.device") -> int:
    """The memory free on the job's GPU, in bytes, as the driver reports it (mem_get_info): the
    planner's budget, less its margin (DESIGN.md, Memory planner, Budget). Read once a run, after
    the first pass, whose shot detector has given its memory back, and before the models load.

    Read with a first allocation in place, a small tensor held on the device, and no cache
    emptied (DESIGN.md, Memory planner, Budget): a process's first allocation on the GPU takes
    0.2363 GiB outside torch's counters (253,755,392 bytes with cudaMallocAsync, 32 MiB of them
    the pool's first reservation), which no reading before it shows, and a run that builds no
    shot detector, one given a cut list or resumed from a record it trusts, has allocated
    nothing yet when it plans. Emptying the cache after it gives the pool's first reservation
    back, which the next allocation takes again. Measured on the bare 96 GB card (2026-10-10 and
    11): 94.4973 GiB free with the bare context; 94.4308 with a tensor allocated and freed and
    the cache emptied, as this read at first; 94.2609 with a first tensor held; 94.2746 after the
    shot detector ran and closed. The margin was bisected against readings taken with a first
    allocation in place (research/docs/planner-limits.md, The margin over free memory;
    vram_cap.py allocates a tensor and never empties the cache). The freed tensor left the two
    kinds of run 160 MiB apart, a run with a cut list planning on memory its first allocation
    then takes. With the tensor held and no more, a run read after its shot detector 94.24 GiB
    on the 96 GB card, and N - 1.46 on a card emulated at N GB (2026-10-11).

    The tensor alone still left the two kinds of run apart: on a card emulated at 24 GB, a new
    job, whose shot detector ran in the first pass, read 22.54 GiB free, and a resume of it, its
    record trusted and no detector built, 22.56 (2026-10-11). The 0.02 GiB are what the
    detector's run leaves loaded in the process, the libraries of its convolutions and of its
    linear layers (cuDNN's and cuBLAS's handles and kernels, which stay until the process ends:
    detector.Detector.close). So both read on one footing: besides the tensor, a tiny
    convolution (conv3d) and a tiny matrix product run on the device, in float32, as the
    detector computes, and their results are held with the tensor while the driver is read. A
    run without a detector has then loaded what a run with one has, which the models' own load
    brings anyway. On the CPU, the device of the tests' stand-in, they run and load nothing.

    With that warm-up, as this reads (measured 2026-10-11): 94.21 GiB on the 96 GB card
    (101,159,469,056 bytes), and N - 1.49 on a card emulated at N GB (24,168,824,832 bytes at
    24), the same to the byte for a new job, whose shot detector ran, for the same command
    again, its record trusted and no detector built, and for a job given a cut list."""
    import torch

    first = torch.empty(1, device=device)
    # The warm-up: one 3x3x3 kernel over one 3x3x3 volume, and a 2x2 matrix by itself.
    volume = torch.zeros(1, 1, 3, 3, 3, dtype=torch.float32, device=device)
    convolved = torch.nn.functional.conv3d(volume, volume)
    matrix = torch.zeros(2, 2, dtype=torch.float32, device=device)
    product = torch.mm(matrix, matrix)
    free = torch.cuda.mem_get_info(device)[0]
    del first, convolved, product
    return free


def _dit_model(path: Path) -> "Architecture":
    """The architecture of the DiT's file at path, one of the DiT's formats the plan counts by
    (peaks.DITS: fp16, int8, the dynamic GGUF), by its header, as weights.check_models has
    checked it: a second's read. The CPU tests' stand-in replaces it, its model file empty."""
    from seedvr2x import weights

    return weights.check(path, "dit")


def _early_dit_model(args: argparse.Namespace) -> "Architecture | None":
    """The DiT's architecture for the early judgement of a resume's memory (_early_memory), by
    its file's header where the file is there to read before the checks: in --model-dir, or in
    Hugging Face's cache for one of seedvr2x's own (pull.cached); None where it isn't, or is
    refused, which the checks then say."""
    from seedvr2x import pull
    from seedvr2x.weights import ModelError

    try:
        if args.model_dir is not None:
            path: Path | None = args.model_dir / args.dit_model
        elif args.dit_model in pull.PINNED:
            path = pull.cached(args.dit_model)
        else:
            path = None
        return None if path is None else _dit_model(path)
    except ModelError:
        return None


def _host_available(
    proc: Path = Path("/proc"), cgroups: Path = Path("/sys/fs/cgroup")
) -> int | None:
    """The system memory this process can still take, in bytes, as the placement reads it before
    it pins a copy (blockswap.available): the kernel's MemAvailable, what new work can take
    without swapping, or less in a container held to a limit, what is left under its control
    group's. The plan's pinned copies and scratch are counted against it, and the scratch's
    allowance sized from it (DESIGN.md, Memory planner, Host RAM). None when nothing can be
    read: the plan then can't check the system memory it takes, nor size the allowance from the
    host's, a tiled shot's scratch allowed shot_plan.ALLOWANCE_UNKNOWN_HOST at most. Said as a
    warning, once a run, which reads it once (_run)."""
    from seedvr2x import blockswap
    from seedvr2x.peaks import GIB
    from seedvr2x.shot_plan import ALLOWANCE_UNKNOWN_HOST

    available = blockswap.available(proc, cgroups)
    if available is None:
        if sys.platform == "win32":
            # Windows reads no /proc: GlobalMemoryStatusEx's ullAvailPhys, its failure's reason at
            # debug (blockswap.available).
            logger.warning(
                "Windows' GlobalMemoryStatusEx gave no reading of the system memory available, so"
                " the plan can't check what it takes of it, nor size from it what a tiled shot's"
                " scratch may take, which is then the shot's whole scratch, %d GiB at most",
                ALLOWANCE_UNKNOWN_HOST // GIB,
            )
        else:
            logger.warning(
                "%s: no MemAvailable read there, nor a control group's limit under %s: the system"
                " memory available isn't known, so the plan can't check what it takes of it, nor"
                " size from it what a tiled shot's scratch may take, which is then the shot's whole"
                " scratch, %d GiB at most",
                proc / "meminfo",
                cgroups,
                ALLOWANCE_UNKNOWN_HOST // GIB,
            )
    return available


def _recorded_plan(
    path: Path,
    recorded: dict[str, Any],
    shots: "Sequence[Shot]",
    target: tuple[int, int],
) -> "Plan":
    """The plan the manifest at path records, as a resume takes it (Plan.recorded): refused
    (JobError), naming the manifest, when its record isn't a plan's, or is one the planner makes
    for no job of these shots at this target: a cap they can't be laid out by, or a tile that
    covers the whole padded frame (planner.check_recorded)."""
    import planner
    from seedvr2x.errors import JobError, Refusal
    from seedvr2x.passes import Plan

    try:
        plan = Plan.recorded(recorded.get("plan"))
        planner.check_recorded(plan, shots, target)
    except Refusal as error:
        raise JobError(f"{path}: {planner.worded(error)}") from None
    return plan


# The settings that record a hash, of seedvr2x's code or of a model file (_settings): those a
# job can't be told by before its files are read.
HASHED = ("code", "dit_model", "vae_model", "detector_model")


def _settings(
    args: argparse.Namespace,
    cuts: list[int],
    model_files: "ModelFiles | None",
) -> dict[str, object]:
    """The settings a manifest records, those a resume must find again. Without model_files,
    those the command line alone gives, the records that take a hash left out (HASHED): what tells
    one job from another before any file is read (_assembled)."""
    from manifest import MARKS, code_sha256

    detects = args.cuts is None
    hashed: dict[str, object] = {}
    if model_files is not None:
        hashed = {
            "code": code_sha256(),
            "dit_model": _model(model_files.dit, model_files),
            "vae_model": _model(model_files.vae, model_files),
            # The shot detector's file, as the DiT's and the VAE's, when the job detects shots:
            # a resume with another is another job.
            **({"detector_model": _detector_model(model_files)} if detects else {}),
        }
        if not set(hashed) <= set(HASHED):
            raise ValueError(f"{sorted(set(hashed) - set(HASHED))}: not in HASHED: a seedvr2x bug")
    settings: dict[str, object] = {
        "seedvr2x": version("seedvr2x"),
        **hashed,
        "resolution": args.resolution,
        "seed": args.seed,
        # The level, which says how many times each shot runs (DESIGN.md, Several runs of a
        # shot): a job is never resumed at another level.
        "quality": args.quality,
        "color_correction": args.color_correction,
        # The pins that shape the output, as asked, None when not given: the same command
        # resumes (DESIGN.md, Pause and resume), so a resume finds them again. The tile pins
        # are settings, which a resume must repeat; --swap-blocks isn't, shaping no bit, and a
        # resume may change it (DESIGN.md, Memory planner, Pins).
        "window": args.window,
        "encode_tile": args.encode_tile,
        "decode_tile": args.decode_tile,
        # --compile as asked, which a resume repeats: the compiled VAE's frames are not plain
        # code's (DESIGN.md, Memory planner). The plan records the same (Plan.compile_vae): a job
        # that can't be compiled is refused (shot_plan.plan).
        "compile_vae": args.compile,
        "format": args.format,
        # The segments' writer (DESIGN.md, Output, Writer): the user's command, as given, or
        # None, seedvr2x's FFV1 or PNG writer. A setting the manifest records, another command
        # another job (DESIGN.md, Output, Writer, decided on 2026-10-12); a plan with no unit
        # made takes another command, planned again for it (Pause and resume, A plan, and
        # resume.FIRST_PASS_SETTINGS), the units kept not depending on it.
        "segment_cmd": args.segment_cmd,
        # How the source is cut (resume.CUT_SETTINGS): the cut list given, or none and the
        # detection's threshold, "a setting the manifest records" (DESIGN.md, Shot detection),
        # as Python writes the float, which reads back exactly; the cuts it gives are the
        # layout's shots, compared after the first pass.
        "cuts": None if detects else cuts,
        # The cut list's marks (manifest.MARKS), written only where it marks a shot, so that a
        # list with no mark gives the settings of before, key for key (DESIGN.md, A level per
        # shot, marked in the cut list).
        **(
            {MARKS: [[frame, args.marks[frame]] for frame in sorted(args.marks)]}
            if args.marks
            else {}
        ),
        **({"cut_threshold": repr(_cut_threshold(args))} if detects else {}),
        "min_segment": str(args.min_segment),
        "input_matrix": args.input_matrix,
        "input_sar": None if args.input_sar is None else str(args.input_sar),
        # --frame-rate's R, "recorded as a setting" (DESIGN.md, Input), as Fraction writes it:
        # "24" for a whole rate, "24000/1001" otherwise, either read back exactly (kept by
        # design, 2026-10-10).
        "frame_rate": None if args.frame_rate is None else str(args.frame_rate),
        # --deband's filter as the reads run it (media/conversion.py, DEBAND), which changes every
        # frame the model is given: a resume with the other value is another job. Written only
        # when on, so that a job without it records the settings of before.
        **({"deband": DEBAND} if args.deband else {}),
    }
    return settings


# The output directories this process holds locked (_lock), until main returns: their
# descriptors (on Windows, their mutexes: _WINDOWS_LOCKS), and the directories themselves.
_LOCKS: list[int] = []
_WINDOWS_LOCKS: list[int] = []
_LOCKED: list[Path] = []


def _lock(directory: Path) -> None:
    """Lock directory for this process until main returns: one seedvr2x at a time writes an
    output directory, since two would race on the manifest and discard each other's files in
    progress (resume.leftovers). The lock is the kernel's (flock), on the directory itself, so
    no file is added, and it goes with the process, however it ends. Once per directory: a
    .mkv path's work directory is locked from its start (_work), an output directory once its
    job is known (_run), and a second lock on the same directory, even this process's own,
    would be refused, flock's locks being its descriptors'. fcntl is POSIX's: imported here, a
    video job's, so that the command starts on Windows, where a picture needs no lock. There the
    lock is a named mutex of the directory's identity (media.files.lock_directory), refused and
    warned about in the same words."""
    from media.files import lock_directory, make_directories
    from seedvr2x.errors import JobError

    if directory in _LOCKED:
        return
    make_directories(directory)
    if sys.platform == "win32":
        try:
            _WINDOWS_LOCKS.append(lock_directory(directory))
        except BlockingIOError:
            raise JobError(f"{directory}: another seedvr2x is writing it") from None
        except OSError as error:
            logger.warning(
                "%s: not locked (%s); let one seedvr2x at a time write it", directory, error
            )
        _LOCKED.append(directory)
        return
    import fcntl

    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        raise JobError(f"{directory}: another seedvr2x is writing it") from None
    except OSError as error:
        # A filesystem without locks: logged, the run goes on (AGENTS.md: no silent fallback).
        logger.warning("%s: not locked (%s); let one seedvr2x at a time write it", directory, error)
    _LOCKS.append(descriptor)
    _LOCKED.append(directory)


# The work directories this run made for a .mkv path's job (_work), removed as main returns
# when still empty: a run refused before its first write leaves nothing.
_MADE: list[Path] = []


# _unmake's and _unlock's, which the stop's watcher may run (_flush) while the main thread,
# leaving its C call at that moment, runs them in main's finally: one at a time, so that no
# directory is removed and no descriptor closed twice (a descriptor's number reused between).
_CLEANING = threading.Lock()


def _unmake() -> None:
    import contextlib

    # A scratch file Windows kept mapped while the job ran, its mapping gone with the run's
    # frames (scratch.remove_pending): never left in the work directory. Only where the run
    # imported scratch (nothing is pending otherwise): importing it here would import torch,
    # which a refusal before the run never does (tests/test_ffmpeg_check.py). No collection:
    # this runs on a stop at once too, from the watcher's thread (_flush), where a finalizer it
    # would run (blockswap.HostCopy's cudaHostUnregister) can wait on a stalled GPU for ever; a
    # file still mapped then is the next start's leftover (resume.leftovers).
    scratch = sys.modules.get("scratch")
    with _CLEANING:
        if scratch is not None:
            scratch.remove_pending(collect=False)
        while _MADE:
            with contextlib.suppress(OSError):  # the job's files are there, or the directory gone
                _MADE.pop().rmdir()


def _unlock() -> None:
    from media.files import unlock_directory

    with _CLEANING:
        _LOCKED.clear()
        while _LOCKS:
            os.close(_LOCKS.pop())
        while _WINDOWS_LOCKS:
            unlock_directory(_WINDOWS_LOCKS.pop())


@dataclass(frozen=True)
class _Identity:
    """What a job's output depends on besides its frames (DESIGN.md, Pause and resume): its
    settings, the models by hash, and the environment, both recorded in the job's manifest; and
    the GPU it runs on."""

    settings: dict[str, object]
    device: "torch.device"
    environment: dict[str, object]


@dataclass(frozen=True)
class _Prior:
    """A job resumed, as checked against its record before its first pass (_prior)."""

    recorded: dict[str, Any]  # its manifest, as written
    identity: _Identity
    # Its environment's differences: accepted (--accept-env-change), or a finished directory
    # job's, which makes nothing and asks no acceptance (_prior).
    changed: list[str]
    known: "FirstPass | None"  # the first pass's record, unless ffmpeg or conversions changed
    # A plan planned again: its settings' differences, those a plan takes
    # (resume.FIRST_PASS_SETTINGS); else none.
    replanned: list[str] = field(default_factory=list[str])


def _identity(
    args: argparse.Namespace,
    cuts: list[int],
    ffmpeg_version: str,
    conversions: str,
    model_files: "ModelFiles",
    made_in: dict[str, Any] | None = None,
) -> _Identity:
    """The job's identity, refused (JobError) without a CUDA GPU computing in bfloat16; its model
    files are checked before (weights.check_models, pull.check_pinned). The models are hashed
    before any GPU work, each once a run (pull.Hashes).

    made_in: for a job recorded with every segment made, which takes no GPU (_run), the
    environment its manifest records. Nothing is then asked of the GPU: no CUDA device is
    wanted, no torch.cuda called by seedvr2x (a library asks once, as it is imported, whether
    CUDA is there: environment.current), and the environment is this run's but for the GPU, its
    driver and cuDNN's version, which are the record's own, the card that made its segments
    (environment.current).
    The device is still named, and used by nothing."""
    from seedvr2x.errors import JobError

    settings = _settings(args, cuts, model_files)
    import torch

    if made_in is not None:
        import environment

        found = environment.current(
            None,
            ffmpeg_version,
            conversions,
            made_in,
            compiling=args.compile,
            deband=_deband_fingerprint(args),
        )
        return _Identity(settings, torch.device("cuda", 0), found)
    if not torch.cuda.is_available():
        raise JobError("no CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise JobError("the GPU doesn't compute in bfloat16, numz's pipeline dtype")
    device = torch.device("cuda", 0)
    import environment

    found = environment.current(
        device,
        ffmpeg_version,
        conversions,
        compiling=args.compile,
        deband=_deband_fingerprint(args),
    )
    return _Identity(settings, device, found)


def _deband_fingerprint(args: argparse.Namespace) -> str | None:
    """--deband's chains' fingerprint (media/fingerprint.py) for a job that took --deband, which
    runs and records it; None for any other, whose start then runs no deband chain and whose
    record has no such key (resume.DEBAND_KEY)."""
    if not args.deband:
        return None
    from media.fingerprint import deband_fingerprint

    return deband_fingerprint()


def _prior(
    args: argparse.Namespace,
    directory: Path,
    recorded: dict[str, Any],
    trusted: "FrameIndex | None",
    cuts: list[int],
    declared: "Declared",
    ffmpeg_version: str,
    conversions: str,
    model_files: "ModelFiles",
    idle: bool = False,
    beside: Path | None = None,
) -> _Prior:
    """The job recorded in directory, its manifest's content `recorded`, checked against the one
    asked before its first pass: the same settings, environment and source, the source being its
    content (resume.identity), or refused (JobError), but for an environment change accepted
    (--accept-env-change), and for a plan's cuts. The record of the first pass is trusted, and
    the pass isn't run again, with its index `trusted` (_trusted): unless ffmpeg or its
    conversions changed, the same bytes, decoded by the same build, give the same frames, and
    nothing else takes part in the pass's decode (DESIGN.md, Pause and resume); the shot
    detector's probabilities are the record's then, never made again.

    A plan, a job that has made no unit yet (manifest.planned), is planned again when the settings
    asked differ from its own in what its first pass doesn't read alone
    (resume.FIRST_PASS_SETTINGS): how its source is cut (resume.CUT_SETTINGS), another
    --cut-threshold, a cut list given or another, or none, its cuts derived again from its first
    pass's record (DESIGN.md, Shot detection: another threshold gives its cuts without a second
    decode or detection); the quality level, the pins, the resolution, the models and the rest,
    the layout and settings rewritten (_replan): DESIGN.md, Pause and resume, A plan, "A run whose
    settings differ in what the first pass doesn't read ... plans it again from its record too,
    with no decode" (decided on 2026-10-21). The frame rate, which the pass reads, or the code,
    is another job, as a unit made is.

    A finished directory job, every segment made, is taken whatever its environment, with no
    --accept-env-change (design, 2026-10-12: "A finished directory job is said finished whatever
    the environment, nothing being made: no refusal, no --accept-env-change asked"): nothing is
    made in this one, so no output can differ, and the difference is said (ENVIRONMENT_STAYS),
    by _finished_already or by _resume. Its environment alone: other settings, another source
    or, after this, another layout or plan (_resume) are another job, as before. Not a .mkv
    path's job with every segment made and no file, which isn't finished, its assembly the next
    unit, made in this environment: refused, or accepted and recorded, as any resume; but the
    job of a finished file, its manifest beside it (`beside`, _finished_file), which is finished
    as a directory's is.
    With --plan FILE too, which writes the job's cut list and asks no flag either (design,
    2026-10-12; refused without one until then): under another stack the list is written, the
    manifest untouched; under another ffmpeg or other conversions it isn't, the frame index it
    is written from not trusted there (_finished_already).

    idle: the job has every segment made and takes no GPU (_run): its identity is made without
    one (_identity), so that its GPU's name is no difference, not being asked.

    beside: the manifest beside a finished file (_manifest_beside), where `recorded` was read
    from it and not from a work directory: its job is finished as a directory's is, in any
    environment (DESIGN.md, Pause and resume: "A finished file's job is finished once the file is
    in place"), the first pass no part of it (_finished_file)."""
    import resume
    from manifest import NAME, complete, planned
    from media.scan import Idet
    from media.source import FirstPass

    path = directory / NAME if beside is None else beside
    made_in: dict[str, Any] | None = None
    if idle:
        # Not a record of this code's, without an environment: refused below, as another job.
        was: Any = recorded.get("environment")
        made_in = cast(dict[str, Any], was) if isinstance(was, dict) else {}
    identity = _identity(args, cuts, ffmpeg_version, conversions, model_files, made_in)
    finished = (_final(args.output) is None or beside is not None) and complete(recorded)
    was_input: Any = recorded["input"]
    asked = {
        "settings": identity.settings,
        "environment": identity.environment,
        # A finished job's source is compared by size and time first (_content).
        "input": _content(
            declared.path,
            cast(dict[str, Any], was_input) if finished and isinstance(was_input, dict) else None,
        ),
    }
    found = resume.differences(resume.identity(recorded), resume.identity(asked))
    changed = [line for line in found if resume.section(line) == "environment"]
    taken = [line for line in found if resume.replannable(line)]
    other = len(found) > len(changed) + len(taken)
    replanned = taken if taken and not other and planned(recorded) else []
    if other or taken != replanned or (changed and not args.accept_env_change and not finished):
        raise _another_job(
            path,
            found,
            only_environment=len(changed) == len(found),
            units_made=bool(taken) and not other and not replanned,
            plan_elsewhere=bool(replanned) and bool(changed),
        )
    entry: dict[str, Any] = recorded["input"]
    if entry["path"] != str(declared.path.resolve()):
        logger.info(
            "%s: the input recorded at %s, moved: the same content", declared.path, entry["path"]
        )
    if trusted is None:
        return _Prior(recorded, identity, changed, None, replanned)
    logger.info(
        "%s: the same input and ffmpeg, the first pass as recorded%s",
        directory,
        "" if trusted.probabilities is None else ", the shot detector's probabilities with it",
    )
    found = FirstPass(
        entry["frames"], entry["sha256"], trusted, Idet.from_record(entry.get("idet"))
    )
    return _Prior(recorded, identity, changed, found, replanned)


def _detecting(recorded: dict[str, Any] | None) -> bool:
    """Whether the job a manifest records detects its shots, its settings naming the shot
    detector's file (_settings); true without a record, a new job detecting unless a cut list is
    given."""
    if recorded is None:
        return True
    settings: Any = recorded.get("settings")
    return isinstance(settings, dict) and "detector_model" in settings


def _trusted(
    directory: Path,
    recorded: dict[str, Any],
    ffmpeg_version: str,
    conversions: str,
) -> "tuple[FrameIndex | None, str]":
    """The frame index of the first pass the manifest `recorded` in directory records, when a
    resume may trust that record (DESIGN.md, Pause and resume): made by the same ffmpeg and
    conversions (manifest.FIRST_PASS), and there as recorded (_recorded_index); else None, the
    first pass then run again, but a finished job's (_finished_already), and why, when the index
    is the reason, for the run to say. Read before the model files are, so that a resume trusting
    it neither fetches nor reads the shot detector's file, which it doesn't run, its probabilities
    there (main._run); whether the job is the one recorded is _prior's to say. Nothing here imports
    torch, which the model files' check comes before (DESIGN.md, Weights, Recognised by content):
    resume.py does, and isn't read."""
    from manifest import FIRST_PASS

    environment: Any = recorded.get("environment")
    entry: Any = recorded.get("input")
    if not isinstance(environment, dict) or not isinstance(entry, dict):
        return None, ""  # not this code's record: _prior refuses the job
    # The environment's fields the first pass depends on, as environment.py records them.
    current = {"ffmpeg": ffmpeg_version, "conversions": conversions}
    before = cast(dict[str, Any], environment)
    if any(before.get(key) != current[key] for key in FIRST_PASS):
        return None, ""
    # DESIGN.md, Pause and resume: "The frame index is derived data: missing or damaged on a
    # resume, the first pass runs again and writes it": as an input copy is, never trusted
    # unchecked, nor a reason to refuse the job.
    return _recorded_index(directory, cast(dict[str, Any], entry))


def _recorded_index(directory: Path, entry: dict[str, Any]) -> "tuple[FrameIndex | None, str]":
    """The frame index the input's record names, read from directory and checked against the
    record (manifest.INDEX): its size, SHA-256 and frames; or None, and why it isn't trusted. Its
    shot detector's probabilities, when there, come with it: a record this code wrote has them
    when its job detected its shots, which its settings say (_detecting), or when it is a
    detected plan planned again by a cut list, which keeps them (_replan), so that a later
    threshold needs no second decode."""
    import hashlib

    from manifest import INDEX
    from media.index import FrameIndex

    path = directory / INDEX
    recorded: Any = entry.get("index")
    if not isinstance(recorded, dict):
        return None, f"{path}: not in the manifest's record of the input"
    named = cast(dict[str, Any], recorded)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None, f"{path}: the frame index missing"
    except OSError as error:
        return None, f"{path}: the frame index not readable: {error}"
    if len(data) != named.get("bytes"):
        return None, f"{path}: {len(data)} bytes, where the manifest recorded {named.get('bytes')}"
    if hashlib.sha256(data).hexdigest() != named.get("sha256"):
        return None, f"{path}: not the frame index the manifest recorded, by its SHA-256"
    try:
        index = FrameIndex.from_bytes(data)
    except ValueError as error:
        return None, f"{path}: not readable as a frame index: {error}"
    if index.frames != entry.get("frames"):
        return None, f"{path}: {index.frames} frames, where the record has {entry.get('frames')}"
    return index, ""


def _long_read(path: Path) -> tuple[str, str]:
    """The source's size and the time to read it once, both as the logs say them before a long
    read (DESIGN.md, Architecture, What it prints, decided on 2026-10-28; built on 2026-10-29):
    ("12.3 GiB", "about 4 min 10 s"), the time "" where the file can't be sampled or reads in
    under pull.HASH_SAID_FROM seconds, which is no silence worth a line. The time of a sample of
    the file read at the disk's speed (assembly.timed_read), a floor where a cache answers.
    PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md leaves the estimate's way open): the same
    sample the rehearsal's line uses."""
    from media import assembly
    from seedvr2x.files import size_said
    from seedvr2x.pull import HASH_SAID_FROM

    size = size_said(path.stat().st_size)
    try:
        seconds = wall(assembly.timed_read(path))
    except OSError:
        return size, ""
    return size, taking(seconds) if seconds >= HASH_SAID_FROM else ""


def _vouch_models(model_files: "ModelFiles", recorded: dict[str, Any]) -> None:
    """For a job recorded (_run), finished or not, take the SHA-256 its record holds for each model
    file whose size and modification time are those recorded beside it (pull.Hashes.vouch), so
    that neither the pin's check (pull.check_pinned) nor the job's identity (_model) reads the
    file: the DiT's 16.5 GB took 84 s to hash on the RTX 5090. Its load, where the job has
    anything to make, proves it, refusing a file changed with its size and time kept
    (_changed_in_place) before any unit (DESIGN.md, Pause and resume, decided on 2026-11-03). A
    file by another name than the record's, or of another size or time, or from a record that has
    no time (written before it was kept), is hashed as before, said before it starts
    (pull.Hashes.sha256). A finished job's record is not rewritten, so a touched file is hashed
    at every start."""
    from seedvr2x import pull

    settings: Any = recorded.get("settings")
    if not isinstance(settings, dict):
        return
    for _, file in model_files.roles():
        if file.absent:
            continue
        for key in ("dit_model", "vae_model", "detector_model"):
            entry: Any = cast(dict[str, Any], settings).get(key)
            if not isinstance(entry, dict):
                continue
            entry = cast(dict[str, Any], entry)
            size, time_ns, digest = entry.get("size"), entry.get(pull.TIMES), entry.get("sha256")
            if (
                entry.get("name") == file.name
                and type(size) is int
                and type(time_ns) is int
                and isinstance(digest, str)
                and model_files.hashes.vouch(
                    file.path, size, time_ns, digest, _changed_in_place(file.path, digest)
                )
            ):
                logger.debug(
                    "%s: size and modification time as recorded: SHA-256 not read", file.name
                )
                break


def _changed_in_place(path: Path, digest: str) -> "Callable[[str], ModelChanged]":
    """The refusal of a model file vouched for by the job's record, by its size and modification
    time, whose load read another SHA-256 than the record's, found: the file changed with its size
    and time kept, which another job's settings would hold (DESIGN.md, Pause and resume, decided
    on 2026-11-03: the file is refused at the end of its load). A file of seedvr2x's own is
    refused in its pin's words instead (pull.check_pin)."""
    from seedvr2x.errors import ModelChanged

    def refusal(found: str) -> ModelChanged:
        return ModelChanged(
            f"{path}: SHA-256 {found} as it loaded, where the job's record has {digest} for it,"
            " with the size and modification time it records: changed since the job recorded it;"
            " put back the file the job was made with, or give another output directory (-o) to"
            " start a job with the file as it is",
            file=path.name,
            figure="sha256",
            expected=digest,
            found=found,
        )

    return refusal


def _content(path: Path, vouching: dict[str, Any] | None = None) -> dict[str, object]:
    """The source's content, as a resume compares it: its size and SHA-256. A hash that takes
    long is named first, what is read and for about how long (_long_read).

    `vouching`, the input of a finished job's record (_prior): where the file is at the path
    recorded (resolved, manifest._input) and its size and modification time, in nanoseconds, are
    those recorded, the record's size and SHA-256 are taken and the file is not read (DESIGN.md,
    Pause and resume, decided on 2026-10-29); where either differs, or the record has no time, or
    the file is at another path, it is hashed as before.

    PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md says "by size and modification time"): the
    path must be the recorded one, so that another file at another path, a copy made with its
    time kept (cp -p) among them, never passes unread."""
    from seedvr2x.files import sha256

    if vouching is not None:
        status = path.stat()
        digest: Any = vouching.get("sha256")
        if (
            vouching.get("path") == str(path.resolve())
            and type(vouching.get("bytes")) is int
            and vouching.get("bytes") == status.st_size
            and type(vouching.get("modified_ns")) is int
            and vouching.get("modified_ns") == status.st_mtime_ns
            and isinstance(digest, str)
        ):
            logger.debug("%s: size and modification time as recorded: SHA-256 not read", path)
            return {"bytes": status.st_size, "sha256": digest}
    size, how_long = _long_read(path)
    if how_long:
        logger.info("%s: reading its %s to check its SHA-256, %s", path, size, how_long)
    started = time.monotonic()
    digest = sha256(path)
    logger.info("%s: SHA-256 %s, in %.1f s", path, digest, spent(time.monotonic() - started))
    return {"bytes": path.stat().st_size, "sha256": digest}


def _taken_differences(
    record: "Manifest", prior: _Prior, reshaping: bool = False
) -> tuple[list[str], list[str]]:
    """How the job asked, as record holds it, differs from the one recorded (prior): the
    differences that make it another job, and those in a plan's shape (its plan and the windows
    it gives each run), which a plan takes (_resume). So does a job that has made units, when its
    shape is planned again for the memory free (`reshaping`; _reshape): the plan's window cap and
    tiles, and each run's windows and own cap, no other part of the plan. The environment was
    compared before the first pass; a plan's settings were accepted there (_prior), with what
    follows from them: its shots' runs and windows, its segments, the output's format and size,
    and how the source is read (--input-matrix, --input-sar)."""
    import resume
    from manifest import planned

    plan = planned(prior.recorded)

    def reshaped(line: str) -> bool:
        # A plan's shape, made again, and the windows it gives each shot.
        if plan:
            return (
                resume.section(line) == "plan"
                # A shot's first run's windows, and with several runs a shot each later run's
                # (manifest.SHOT_RUNS).
                or re.match(r"shots\[\d+\](?:\.runs\[\d+\])?\.windows\b", line) is not None
            )
        # A job with units made, its shape made again: what shapes the output alone (the
        # compile flags stay as recorded), and the layouts and caps of the runs.
        return reshaping and (
            re.match(r"plan\.(?:window|(?:frame_)?encode_tiles|(?:frame_)?decode_tiles)\b", line)
            is not None
            or re.match(r"shots\[\d+\](?:\.runs\[\d+\])?\.(?:windows|window_cap)\b", line)
            is not None
        )

    def compared(line: str) -> bool:
        if resume.section(line) == "environment" or reshaped(line):
            return False
        follows = resume.section(line) in ("shots", "segments", "output") or line.startswith(
            ("input.read_as:", "input.sample_aspect:")
        )
        return not prior.replanned or not (resume.replannable(line) or follows)

    differences = resume.differences(prior.recorded, record.content())
    return [line for line in differences if compared(line)], [
        line for line in differences if reshaped(line)
    ]


def _resume(
    record: "Manifest",
    prior: _Prior,
    assembles: bool = False,
    reshaped: "Plan | None" = None,
    looking: bool = False,
    remade: Sequence[tuple[int, str]] = (),
) -> bool:
    """Take up the job recorded beside record, checked before its first pass (_prior): refused
    (JobError) unless the rest is the job asked too, what the first pass found and the layout
    following from it; its directory must be as the manifest says. Then record the environment
    change accepted, and discard what a stop left that the manifest doesn't name
    (resume.leftovers). The manifest is written by the next unit made: a resume stopped
    before one keeps the record as it was, but for the index of a first pass run again and for
    a plan's (_taken_up).

    A finished job makes no unit, so nothing records an environment change for it, accepted or
    not, as it needs no acceptance (_prior), and that is what is said (ENVIRONMENT_STAYS, as
    _finished_already says it of one without its first pass's record): a directory's job with
    every segment finished. A .mkv path's (`assembles`) with every segment finished isn't
    finished, its file not in place (DESIGN.md, Pause and resume: "A finished file's job is
    finished once the file is in place"): its assembly is the next unit made, which writes the
    manifest (_assemble).

    A plan, a job that has made no unit yet (manifest.planned), is planned again whole from the
    memory free now (_run; DESIGN.md, Memory planner: "A plan recorded with no unit made yet is
    made again whole"): its plan's shape may differ from the one recorded, and its shots' windows
    with it, which is no other job. Such a plan, and one planned again for its cuts (_prior),
    takes the new plan and layout at once (_replan): True then, the manifest rewritten; False for
    a job taken up as it is recorded.

    A job that has made units, `reshaped` the shape recorded and planned again for the memory free
    (_run; --accept-env-change), is taken up in its new shape, written with the next unit made
    (_reshape): True. `looking` (--plan): the new shape is only taken in memory, for the plan to
    print; nothing is written and nothing discarded. A job recorded after a shape was planned
    again, with runs by their own caps, is laid out by them first (resume.own_windows).

    `remade`, the segments recorded finished whose file was missing or of another size at the
    start, set back to unfinished in the record read (manifest.unfinish_changed, _run), each with
    what was found: said in a warning, once, once the job is known for the one asked, then made
    as any unfinished segment, its file and checksums discarded with the other leftovers
    (DESIGN.md, Output, Assembly, decided on 2026-10-29). With `looking` (--plan), which runs
    nothing, they are said as what a run would do, and neither the file nor its checksums are
    discarded.

    PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md doesn't say what --plan says of such a
    segment): the same warning, ending "it would be made again by a run", its units counted in
    the estimate, and its file left where it is."""
    import resume
    from manifest import complete, planned

    if reshaped is None:
        resume.own_windows(record, prior.recorded)
    found, shape = _taken_differences(record, prior, reshaped is not None)
    if found:
        raise _another_job(record.path, found, only_environment=False)
    held: set[Path] = set()
    for index, what in remade:
        path = record.path.parent / record.files[index]
        segment = record.segments[index]
        _bytes_changed(
            path,
            f"frames {segment.start} to {segment.end - 1} of the job: {what}",
            "it would be made again by a run" if looking else "made again now",
        )
        held.update((path, _checksums_path(record.path.parent, path, str(record.output["format"]))))
    if reshaped is not None:
        _reshape(record, prior, reshaped, looking)
        return True
    if prior.replanned or shape:
        _replan(record, prior, shape)
        return True
    resume.adopt(record, prior.recorded)
    if prior.changed and complete(prior.recorded) and not assembles:
        logger.info(ENVIRONMENT_STAYS, record.path.parent, "; ".join(prior.changed))
    elif prior.changed:
        change = resume.environment_change(prior.recorded, record.environment, record.settings)
        record.environment_changes.append(change)
        logger.warning(
            "%s: resumed in another environment, as accepted, which its manifest records %s: %s",
            record.path.parent,
            # A plan's at once (_taken_up).
            "at once, a plan having made no unit in the one before"
            if planned(prior.recorded)
            else "with the next unit made",
            "; ".join(prior.changed),
        )
    # A plan looks: the files of the segments it would make again stay as they are.
    discarded = [path for path in resume.leftovers(record) if not (looking and path in held)]
    for path in discarded:
        logger.debug("discarded %s", path)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    if complete(prior.recorded) and not assembles:
        # A finished job resumes nothing (design, 2026-10-12): no "resuming DIR: 2 of 2 segments
        # finished" between its environment's line and "finished already"; what was discarded
        # is said as _finished_already says it.
        if discarded:
            logger.info("%s: %s discarded", record.path.parent, _plural(len(discarded), "leftover"))
        return False
    logger.info(
        "resuming %s: %d of %d segments finished, %d of %d %s encoded, %d windows kept; %s"
        " discarded",
        record.path.parent,
        sum(record.finished),
        len(record.finished),
        sum(record.encoded),
        len(record.encoded),
        "shots" if len(record.runs) == len(record.shots) else "runs",
        sum(record.windows_done),
        _plural(len(discarded), "leftover"),
    )
    return False


def _taken_up(
    record: "Manifest",
    prior: _Prior,
    looking: bool = False,
    remade: Sequence[tuple[int, str]] = (),
) -> None:
    """What a job taken up as it is recorded (_resume) writes before any unit: nothing, unless its
    first pass ran again or it is a plan taken up in another environment. The frame index is
    written only with a manifest that names it and records the environment it was made in
    (manifest.INDEX).

    A plan, a job that has made no unit yet (manifest.planned), whose first pass ran again or
    whose environment changed, accepted (--accept-env-change): its index, when made again, then
    its manifest, at once, in this run's environment, the change recorded
    (environment_changes). No unit of it was made in the environment recorded, so nothing is
    left to resume there, and its record then stands for what this run made and found: written
    as recorded, a plan whose pass ran again under another ffmpeg named that ffmpeg's index
    beside the first one's name, and the first ffmpeg then trusted it (a review's finding,
    2026-10-10). DESIGN.md, Pause and resume: "Two things rewrite it at once: a plan taken up or
    planned again (below), and a frame index made again".

    A job that has made units and isn't finished, its first pass run again (_prior; a finished
    job's isn't, and nothing of it is written: _finished_already):

    Its index made in the environment recorded, the recorded one being missing or damaged: at
    once, then the manifest as recorded, naming it, so that the next run trusts the record, a unit
    made after it or not. Left to the next unit, a job stopped before one kept index bytes its
    manifest didn't name when the pass gave others (a damaged source decodes otherwise from one
    pass to the next: media/reader.py), and every later run warned of them and ran the pass
    again.

    Made in another environment, accepted (ffmpeg or its conversions changed): with the next unit
    made, whose manifest records that environment (DESIGN.md, Pause and resume), the directory
    keeping the recorded index until then: a resume stopped before a unit "still resumes in its
    old environment", its record whole.

    So DESIGN.md's rule, a resume stopped before a unit "leaves the manifest as it was", holds
    but for its two exceptions, "a plan taken up or planned again (below), and a frame index
    made again": the index made again in the environment recorded, as above. One made again
    under another ffmpeg, accepted, waits for the next unit with that environment, by the rule
    itself; DESIGN.md's sentence doesn't tell the two apart (said to design, 2026-10-12).

    `looking` (--plan) with `remade`, the segments found changed at the start (_resume): the
    record written is the segments' and their runs' as the manifest on disk has them, finished,
    with their bytes and hash, not the unfinished a run sets them back to: a plan makes no
    decision a run takes (the review of 2026-10-29, LOW 3); a real run then finds the segment
    changed again and makes it, with its warning."""
    from dataclasses import replace

    import resume
    from manifest import FIRST_PASS, planned, read

    directory = record.path.parent
    source = record.source
    if planned(prior.recorded):
        if prior.known is None:
            _write_index(directory, source)
        if prior.known is None or prior.changed:
            record.write()
        return
    if prior.known is not None:
        return
    before: dict[str, Any] = prior.recorded["environment"]
    if any(before.get(key) != record.environment.get(key) for key in FIRST_PASS):
        record.before_write = lambda: _write_index(directory, source)
        return
    _write_index(directory, source)
    # The environment as recorded, the first pass's own fields being the same (FIRST_PASS): a
    # torch or GPU change accepted by this run is no part of the index's record, and is written
    # "with the next unit made" (DESIGN.md, Pause and resume), as any resume's is (kept by
    # design, 2026-10-10).
    as_recorded = replace(
        record,
        environment=before,
        environment_changes=list(prior.recorded.get(resume.CHANGES, [])),
    )
    if looking and remade:
        # Copies, so that the record the plan goes on with (its units counted) is not touched.
        written = read(record.path)
        as_recorded = replace(
            as_recorded,
            layouts=list(as_recorded.layouts),
            window_caps=list(as_recorded.window_caps),
        )
        resume.own_windows(as_recorded, written)
        resume.adopt(as_recorded, written)
    as_recorded.write()


# The input record's fields a source declares, read without a decode (media/source.py, declare;
# manifest._input): what a finished job run again is still compared by (_finished_already).
DECLARED = ("frame_rate", "size", "sample_aspect", "read_as", "pix_fmt", "primaries", "transfer")
# What is said of a finished job run again in another environment: its directory, then the
# differences. No unit is made in it, so no manifest written records it (_finished_already;
# _resume, for a finished job whose first pass's record is trusted). The same line with
# --accept-env-change and without, which such a job doesn't need (design, 2026-10-12; _prior):
# "as accepted" stood after "this one" until then, the flag being asked.
ENVIRONMENT_STAYS = (
    "%s: its environment differs from this one and stays its manifest's, nothing being made in"
    " this one: %s"
)


def _declared_job(
    args: argparse.Namespace,
    path: Path,
    recorded: dict[str, Any],
    declared: "Declared",
    target: tuple[int, int],
) -> "Manifest":
    """The finished job the manifest at `path` records, `recorded` its content, as Manifest holds
    it, held to what a resume compares after its first pass that needs no decode (_resume): what
    the source declares now (DECLARED) and the output's format, size (`target`, its (height,
    width) before the output's rounding) and rate, against its record; another job when they
    differ (JobError, _another_job), the record untouched. Its frame count is the record's, the
    source's frames in places, no index being read (_finished_already, _finished_file)."""
    import resume
    from media.scan import Idet
    from media.source import Source
    from seedvr2x.frames import output_size

    entry: dict[str, Any] = recorded["input"]
    # The source as declared now, its frames the record's count, in places, and no index: nothing
    # reads a frame, and what the index alone says, the places filled (Source.filled), is the
    # record's, not compared.
    source = Source(
        path=declared.path,
        stream=declared.stream,
        conversion=declared.conversion,
        frames=entry["frames"],
        sample_aspect=declared.sample_aspect,
        sha256=entry["sha256"],
        index=None,
        rate_override=declared.rate_override,
        idet=Idet.from_record(entry.get("idet")),
    )
    job = resume.recorded_job(path, recorded, source)
    height, width = output_size(target)
    output = {"format": args.format, "size": [width, height], "frame_rate": str(source.frame_rate)}
    asked = {
        "input": {name: job.content()["input"][name] for name in DECLARED},
        "output": output,
    }
    before = {
        "input": {name: entry.get(name) for name in DECLARED},
        "output": {name: recorded["output"].get(name) for name in output},
    }
    found = resume.differences(before, asked)
    if found:
        raise _another_job(path, found, only_environment=False)
    return job


def _finished_already(
    args: argparse.Namespace,
    directory: Path,
    prior: _Prior,
    declared: "Declared",
    target: tuple[int, int],
    untrusted: str,
) -> int | None:
    """A finished job run again, the record of its first pass not one to trust (_trusted, why in
    `untrusted`): its frame index missing or damaged, or made by another ffmpeg, which needs no
    acceptance (_prior; design, 2026-10-12). It is said finished and nothing is made again
    (DESIGN.md, Pause and resume: "Re-running a finished job doesn't rewrite its manifest, and
    makes nothing again, its frame index and its plan included: no memory is read"): no first
    pass, no shot detector nor its file (main._run), no index, no plan nor the GPU's free memory
    read for one, no manifest written; its exit status, 0. None for any other job, which the run
    goes on with: one unfinished, or a finished one whose record is trusted, for which no pass
    runs either (_prior) and no plan is made (main._run), said finished once it is compared whole
    (_resume).

    A directory's job alone. A .mkv path's job with every segment finished isn't finished: "A
    finished file's job is finished once the file is in place: with every segment made and no
    file yet, the same command assembles" (DESIGN.md, Pause and resume), and the assembly takes
    the source's first timestamp and time base from the frame index (assembly.start). None for
    it then, whatever became of its index: the run goes on as for any job resumed, its first
    pass run again when its record isn't trusted, with the shot detector for a job that detects
    its shots, the index written again (_taken_up), then the file assembled (main._run). One
    whose file is in place never comes here: its record of the assembly answers first
    (_assembled), before the index is looked at; and one whose file is in place and work
    directory gone has its manifest beside the file, which holds it finished (_finished_file).

    The job is checked before this as any job resumed is before its first pass (_prior): the
    same settings, the pins that shape its plan among them, and source by content, or refused,
    its environment said, never refused, with --plan or without (_prior). Of what a resume compares
    after its first pass (_resume), it is held to what needs no decode: what the source declares
    (DECLARED) and the output's format, size (`target`, its (height, width) before the output's
    rounding) and rate, against its record, another job when they differ (JobError), as an
    accepted ffmpeg that reads the source otherwise makes a resume. Its frame count, the places
    filled among them, its shots, windows, segments and plan are the record's own: the pass that
    counts the frames and the probabilities that cut them are what isn't made again, and a
    finished job's plan stays as recorded with an index too (main._run). Its directory is held to
    its manifest as a resume's is (resume.leftovers): a finished segment's checksums missing, or
    anything not the job's, refused; what a stop left, discarded. A finished segment missing or of
    another size no longer reaches it: the job isn't finished then, and is made again (_run,
    manifest.unfinish_changed).

    What it is still compared by without its index is kept as built by design on 2026-10-28
    (the questions of 2026-10-11, DESIGN.md silent): the list above; the recorded plan isn't
    read, where a finished job with its index is refused for one the planner never makes
    (_recorded_plan), a manifest edited by hand.

    --plan FILE on such a job, its index not trusted, writes nothing and fails, 1, saying why
    (DESIGN.md, Pause and resume: its list "is said not written otherwise, exit 1"): the list
    is derived from the frame index and timed by it, and no first pass is run to make one for
    a job that needs none."""
    import resume
    from manifest import NAME, complete

    recorded = prior.recorded
    if _final(args.output) is not None or prior.known is not None or not complete(recorded):
        return None
    job = _declared_job(args, directory / NAME, recorded, declared, target)
    discarded = resume.leftovers(job)
    for path in discarded:
        logger.debug("discarded %s", path)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    if untrusted:
        # Said, the directory holding less than its manifest names; left as it is.
        logger.warning("%s: a finished job needs none, and makes nothing again", untrusted)
    if prior.changed:
        logger.info(ENVIRONMENT_STAYS, directory, "; ".join(prior.changed))
    if discarded:
        logger.info("%s: %s discarded", directory, _plural(len(discarded), "leftover"))
    logger.info("%s: finished already, its %s", directory, _plural(len(job.files), "segment"))
    if args.plan is None:
        return 0
    logger.error(
        "--plan %s: not written: %s is finished already, and a job's cut list is written from its"
        " frame index, which %s and which a finished job doesn't make again: plan the source in"
        " another output directory (-o) for its cut list",
        args.plan,
        directory,
        "isn't there as its manifest records it"
        if untrusted
        else "another ffmpeg or other conversions than this run's made",
    )
    return 1


def _finished_file(
    args: argparse.Namespace,
    final: Path,
    directory: Path,
    beside: Path,
    prior: _Prior,
    declared: "Declared",
    target: tuple[int, int],
) -> int:
    """A finished file's job run again: its manifest beside the file (`beside`, _manifest_beside)
    and no work manifest. Said finished and nothing is made (DESIGN.md, Output, Assembly, decided
    on 2026-10-12: "the same command again makes nothing, another job to that file is refused"):
    no first pass, no rehearsal of the assembly, no trial of --segment-cmd, no model, no GPU
    (main._run), and no manifest written. Its exit status, 0; with --plan FILE, 1, FILE not
    written, the cut list being drawn from a frame index that no longer exists.

    Held as a finished directory job is (_declared_job, _prior): its settings, model files by
    hash, the source's content, what the source declares and the output's format, size and rate,
    or refused (JobError) as another job, nothing touched; its environment said in one line
    (ENVIRONMENT_STAYS), never refused. The file is held to its record: there, with the bytes the
    record of the assembly (manifest.ASSEMBLED) says, else refused, neither the file nor the
    record removed. A work directory left (a removal killed after its manifest went, _clear) is
    removed from the record beside the file first.

    PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md says the file is checked by nothing but its
    manifest): the file's size against the record, the one test that needs no read of it, where
    exit status 0 would otherwise pass for a file that was changed or truncated since. Nor does it
    say how a record with no assembly's record, edited by hand, is read: refused."""
    from manifest import ASSEMBLED, complete
    from seedvr2x.errors import JobError

    recorded = prior.recorded
    made: Any = recorded.get(ASSEMBLED)
    # The way out: a file in its place is refused with no manifest beside it (_output), so
    # the advice names both where the file exists, the manifest alone where it is missing
    # (review of the finished-file refusals, 2026-10-28: the manifest alone took two runs).
    remove = f"{final.name} and {beside.name}" if os.path.lexists(final) else beside.name
    if not complete(recorded) or not isinstance(made, dict):
        raise JobError(
            f"{beside}: not the manifest of a finished file, a record of its assembly missing:"
            f" {final} is not replaced; remove {remove} to make the file again, or choose"
            " another -o"
        )
    _declared_job(args, beside, recorded, declared, target)
    expected = cast(dict[str, Any], made).get("bytes")
    size = final.stat().st_size if final.is_file() else None
    if size != expected:
        raise JobError(
            f"{final} {'is missing' if size is None else f'holds {size} bytes'}, its manifest"
            f" {beside.name} beside it says {expected}: not replaced; remove {remove} to"
            " make the file again, or choose another -o"
        )
    if prior.changed:
        logger.info(ENVIRONMENT_STAYS, final, "; ".join(prior.changed))
    if directory.is_dir():
        # What a removal killed after the work manifest went left, finished from this record.
        _lock(directory)
        _clear(directory, recorded)
    frames = recorded["input"]["frames"]
    logger.info("%s: finished already, its %d frames", final, frames)
    if args.plan is None:
        return 0
    logger.error(
        "--plan %s: not written: %s is finished already, and a job's cut list is written from its"
        " frame index, which a finished file's job no longer has: plan the source in another"
        " output (-o) for its cut list",
        args.plan,
        final,
    )
    return 1


def _own_layouts(
    probe: "Manifest", prior: "_Prior | None", reshaped: "Plan | None"
) -> list[list[tuple[int, int]]] | None:
    """Each shot's windows where a resumed job holds runs of a window cap of their own, else None:
    the job laid out as _resume will lay it out (resume.reshape for a shape planned again,
    `reshaped`, else resume.own_windows), on `probe`, a record of this run's plan that is never
    written, so that the plan's windows line counts the windows the job will run (planner.said).
    A shot's windows are its first run's, which covers the whole shot."""
    import resume
    from manifest import planned

    if prior is None or planned(prior.recorded):
        return None
    if reshaped is None:
        resume.own_windows(probe, prior.recorded)
    else:
        resume.reshape(probe, prior.recorded)
    if all(cap is None for cap in probe.window_caps):
        return None
    first = {shot: run for run, shot in reversed(list(enumerate(probe.run_shots)))}
    # The shots with windows alone: a shot that takes each frame alone has a window a frame,
    # which the plan's windows line doesn't count (planner.said's `levels`).
    return [
        [*probe.layouts[first[shot]]]
        for shot in range(len(probe.shots))
        if not probe.alone(first[shot])
    ]


def _reshape(record: "Manifest", prior: _Prior, old: "Plan", looking: bool = False) -> None:
    """Take up a job that has made units, its shape `old` planned again for the memory free now
    (_run; --accept-env-change; DESIGN.md, Memory planner, A plan shapes the output a little,
    decided on 2026-10-28): what still fits of the shape is kept and what is made, per run
    (resume.reshape). The new plan, the runs' layouts and the change recorded (resume.shape_change)
    are written with the next unit made, as an environment change is, both then when it changed
    too: decided by design on 2026-10-28, for every shape planned again of a job with units made
    ("A plan taken up or planned again" written at once stays for a job with no unit made). A
    run stopped before a unit leaves the manifest as it was and nothing discarded, a shot's begun
    windows included, and the next start plans from the memory free then: a desktop that frees
    its memory overnight keeps the recorded shape, so the uninterrupted run's bits.

    What a stop left that the record before doesn't name is discarded now, as for any resume
    (resume.leftovers). The windows of the runs made again are named by that record and not by
    the new one: they go when the new record is written (Manifest.after_write), which Units
    writes before the first file a unit keeps (Units.settle), a made-again window having the
    name of the one it replaces. So a manifest never names a window whose file is gone, nor a
    file of the new shape stands under a manifest of the old."""
    import resume

    directory = record.path.parent
    counts = resume.reshape(record, prior.recorded)
    new = record.plan or {}
    change = resume.shape_change(prior.recorded, old, _plan_of(new), counts)
    shape = ", ".join(
        f"{SHAPE_PARTS[name]} {_part_said(change['before']['plan'][name])} ->"
        f" {_part_said(change['after']['plan'][name])}"
        for name in change["after"]["plan"]
    )
    kept = (
        f"kept: {_plural(change['segments_finished'], 'segment')} finished,"
        f" {_plural(change['shots_encoded'], 'run')} encoded,"
        f" {_plural(counts.windows_kept, 'window')} made and kept as they were"
    )
    made = (
        f"made again, from their first: {_plural(counts.windows_discarded, 'window')} of runs begun"
        " under a window cap that no longer fits"
    )
    drift = _drift(record, change, old, _plan_of(new))
    said = "" if drift is None else f"\n{drift}"
    if looking:
        # PROVISIONAL (impl-v010, 2026-10-28: DESIGN.md is silent on --plan): a plan only looks
        # (DESIGN.md, Memory planner: "--plan ... without running the job"), so the manifest is
        # not rewritten and no window discarded; the plan prints what a run would do.
        logger.warning(
            "%s: its recorded shape no longer fits the memory free: a run of the same command with"
            " --accept-env-change plans the rest of the job again for it: %s\nit would keep: %s\n"
            "it would make again: %s%s\nnothing was written, nothing was discarded",
            directory,
            shape,
            kept.removeprefix("kept: "),
            made.removeprefix("made again, from their first: "),
            said,
        )
        return
    # What the record before names is kept until the new one is written; what it doesn't name,
    # a stop's leftovers, goes now as for any resume (resume.leftovers).
    unnamed = set(resume.leftovers(resume.recorded_job(record.path, prior.recorded, record.source)))
    discarded = resume.leftovers(record)
    for path in discarded:
        if path in unnamed:
            _discard(path)
    held = [path for path in discarded if path not in unnamed]
    record.environment_changes = list(prior.recorded.get(resume.CHANGES, []))
    if prior.changed:
        record.environment_changes.append(
            resume.environment_change(prior.recorded, record.environment, record.settings)
        )
        logger.warning(
            "%s: resumed in another environment, as accepted, which its manifest records with the"
            " next unit made, with its new shape: %s",
            directory,
            "; ".join(prior.changed),
        )
    record.environment_changes.append(change)
    if prior.known is None:
        # The recorded index missing or damaged: made again with the manifest that names it.
        record.before_write = lambda: _write_index(directory, record.source)

    def discard() -> None:
        for path in held:
            _discard(path)

    record.after_write = discard
    logger.warning(
        "%s: its recorded shape no longer fits the memory free; planned again for what is left,"
        " as --accept-env-change takes, and written with the next unit made (a run stopped before"
        " one keeps the manifest as it is, and the next start plans from the memory free then):"
        " %s\n%s\n%s%s",
        directory,
        shape,
        kept,
        made,
        said,
    )


def _drift(record: "Manifest", change: dict[str, Any], old: "Plan", new: "Plan") -> str | None:
    """What a shape planned again (resume.shape_change's `change`, `old` the recorded plan and
    `new` the plan made again) does to the output from here, said in _reshape's warning and in
    --plan's: None where no run's bits move. A packed run's bits follow the plan's own tiles and
    its window cap, a frame alone's the frames' tiles alone (Manifest.takes_frame_tiles, the rule
    run._passes takes a run's tiles by), its own where neither plan has frames' tiles, as
    resume._shape counts them; every run of the job counted, made or not, so that a run already made
    still gives its reason. The reasons, each once, a packed run's first: smaller tiles drift in
    colour (DESIGN.md, Memory planner, A plan shapes the output a little; a window cap alone changes
    the joins, which no reason claims to correct); a frame alone's encode in other tiles is drawn a
    little differently, its decode in other tiles differs slightly: a frame alone's encode tiles
    moved its output 40 to 45 dB PSNR-Y from untiled, its decode tiles alone 51 to 55 dB, another
    seed 36 to 38 (research/docs/frame-tiles.md). Both said, the encode's first, where both
    change: a job's first shot, its encode already made in the old tiles, drifted by its decode
    tiles alone (RTX 5090, 2026-12-08)."""
    from seedvr2x.passes import FRAME_TILES

    parts = change["after"]["plan"]
    runs = [record.takes_frame_tiles(run) for run in range(len(record.run_shots))]
    framed = old.frame_tiles is not None or new.frame_tiles is not None
    encode, decode = FRAME_TILES if framed else ("encode_tiles", "decode_tiles")
    moved = False
    reasons: list[str] = []
    if not all(runs):
        moved = bool(parts.keys() & {"window", "encode_tiles", "decode_tiles"})
        if parts.keys() & {"encode_tiles", "decode_tiles"}:
            reasons.append(
                "smaller tiles drift slightly in colour, which --color-correction split corrects"
                " for the most part"
            )
    if any(runs):
        if encode in parts:
            reasons.append("a frame encoded in other tiles is drawn a little differently")
        if decode in parts:
            reasons.append("a frame decoded in other tiles differs slightly")
    if not moved and not reasons:
        return None
    said = "from here the output is not the uninterrupted run's bit for bit"
    return f"{said}: {'; '.join(reasons)}" if reasons else said


def _discard(path: Path) -> None:
    """Remove a leftover (resume.leftovers), a file or a directory."""
    logger.debug("discarded %s", path)
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            path.unlink()
        except FileNotFoundError:
            # A window the run itself removed first, as a held one that vanished: nothing to do
            # (review of 2026-10-28).
            logger.debug("%s: already gone", path)


def _plan_of(record: dict[str, Any]) -> "Plan":
    """The plan a manifest's plan record (Plan.record) holds, as a resume takes it."""
    from seedvr2x.passes import Plan

    return Plan.recorded(record)


# The parts of a shape (Plan.record) as a log line names them.
SHAPE_PARTS = {
    "window": "window cap",
    "encode_tiles": "encode",
    "decode_tiles": "decode",
    "frame_encode_tiles": "a frame alone's encode",
    "frame_decode_tiles": "a frame alone's decode",
}


def _part_said(value: Any) -> str:
    """A part of a shape as a log line says it: a window cap in latents, a tile's side in pixels,
    "none" for a pass untiled."""
    if isinstance(value, dict):
        return f"tiles of {cast(dict[str, int], value)['size']} px"
    return "none" if value is None else f"{value} latents"


def _replan(record: "Manifest", prior: _Prior, shape: list[str]) -> None:
    """Take up a plan with other settings (_prior), or whose plan the memory free now shapes
    otherwise (_resume), `shape` the differences in its plan and its shots' windows: what a stop
    left of it, found by its own layout (resume.recorded_job, resume.leftovers: anything not its
    own refused, never deleted), is discarded, its units' directories with it, none of them the
    new layout's; its first pass's index replaced when the pass ran again (a plan cut by a list,
    planned again without one, or one planned again under another ffmpeg, accepted); then its
    manifest rewritten with the new settings, plan and layout, at once, so that the plan is the
    new one whether a unit follows or not, in this run's environment, a change accepted recorded
    with it, as a plan taken up is (_taken_up). DESIGN.md, Pause and resume, A plan: "the cuts
    are derived again and the manifest rewritten at once, in the run's environment", and any
    other setting the first pass doesn't read likewise (resume.FIRST_PASS_SETTINGS)."""
    import resume
    from manifest import COMPILE_CACHE, STATE

    directory = record.path.parent
    planned = resume.recorded_job(record.path, prior.recorded, record.source)
    discarded = resume.leftovers(planned)
    # The compile cache of a plan that compiled (--compile --plan loads the models, and compiles)
    # is the recorded job's own, judged by its settings (leftovers); a plan taken up plain no
    # longer is, and a plain job's directory refuses a cache as it does any name that isn't its
    # own: derived data, removed with the plan it belonged to (as resume.clear removes it),
    # PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md has the cache in the job's directory and says
    # nothing of a plan switched from --compile).
    cache = directory / COMPILE_CACHE
    if (
        resume.compiles(prior.recorded)
        and not resume.compiles(record.content())
        and cache.is_dir()
        and not cache.is_symlink()
    ):
        discarded.append(cache)
    for path in discarded:
        logger.debug("discarded %s", path)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    # Only the plan's units' directories are left there, emptied (leftovers): rmdir, which
    # refuses a directory not empty, removes nothing else.
    state = directory / STATE
    if state.is_dir():
        for shot in state.iterdir():
            shot.rmdir()
        state.rmdir()
    record.environment_changes = list(prior.recorded.get(resume.CHANGES, []))
    if prior.changed:
        record.environment_changes.append(
            resume.environment_change(prior.recorded, record.environment, record.settings)
        )
        logger.warning(
            "%s: planned again in another environment, as accepted, which its manifest records"
            " at once, a plan having made no unit in the one before: %s",
            directory,
            "; ".join(prior.changed),
        )
    if prior.known is None:
        _write_index(directory, record.source)
    record.write()
    # What changed, in one line: the settings, the plan's shape, and, the shots being the same
    # ones, how many of them it lays out otherwise. A plan recorded with no plan's record, by a
    # run refused after its first pass (_run), has its plan made now.
    none = prior.recorded.get("plan") is None
    reshaped = [line for line in shape if resume.section(line) == "plan"]
    changed = [*prior.replanned, *(["its plan made, none recorded"] if none else reshaped)]
    laid_out = {line.partition("]")[0] for line in shape if resume.section(line) == "shots"}
    if laid_out and not prior.replanned and not none:
        changed.append(f"the windows of {_plural(len(laid_out), 'shot')}")
    logger.info(
        "%s: re-planned, its job having made no unit yet: %s; %s discarded",
        directory,
        "; ".join(changed),
        _plural(len(discarded), "leftover"),
    )


# The option a setting's difference names beside its key, where the key alone would not say
# which option to give or leave out: --deband's is written only when on (_settings), its line
# `settings.deband: null -> "deband=1thr=0.012:2thr=0.012:3thr=0.012:4thr=0.012:blur=0"`.
SETTING_OPTIONS = {"deband": "--deband"}


def _another_job(
    path: Path,
    found: list[str],
    only_environment: bool,
    units_made: bool = False,
    plan_elsewhere: bool = False,
) -> "JobError":
    """A resume refused, each difference listed, `where: recorded -> now`; `units_made` when the
    settings differ alone in what a plan would take (_prior, resume.FIRST_PASS_SETTINGS), but the
    job has made units; `plan_elsewhere` when a plan's settings differ, which it takes, and its
    environment too, which --accept-env-change takes. A setting of SETTING_OPTIONS is said with
    its option."""
    import resume
    from seedvr2x.errors import JobError

    found = [
        f"{line} ({SETTING_OPTIONS[name]})"
        if (name := resume.setting(line)) in SETTING_OPTIONS
        else line
        for line in found
    ]
    return JobError(
        f"{path}: another job than the one asked, which differs in:\n  "
        + "\n  ".join(found[:20])
        + (f"\n  and {len(found) - 20} more" if len(found) > 20 else "")
        + (
            "\nOnly its environment differs: --accept-env-change resumes it anyway, though"
            " its output then differs from an uninterrupted run's"
            if only_environment
            else ""
        )
        + (
            "\nThese settings change only while it is a plan, before its first unit, and it has"
            " made some: its settings are its own; another output directory takes new ones"
            if units_made
            else ""
        )
        + (
            "\nA plan, which has made no unit yet, is planned again with other settings; its"
            " environment differs too: --accept-env-change takes it up anyway, its first pass"
            " run again where ffmpeg or its conversions changed"
            if plan_elsewhere
            else ""
        )
    )


def _model(file: "ModelFile", model_files: "ModelFiles") -> dict[str, object]:
    """A model as the manifest records it: its file's name, as given, its size and SHA-256, models
    being identified by hash (DESIGN.md, Options kept and dropped). The 7B fp16 DiT is 16.5 GB to
    read, once a run, by its load: the SHA-256 a job's record or a file's pin vouches for is
    taken unread, and the load proves it before any unit (pull.Hashes; DESIGN.md, Weights,
    decided on 2026-11-03); a file neither vouches for is hashed here, at the start. One of
    seedvr2x's own that a job with every segment made doesn't have, held to its pin
    (pull.ModelFile.absent): the pin's size and SHA-256, those its record has where the file
    passed its pin check, as the shot detector's is taken on a trusted resume
    (_detector_model).

    Its modification time, in nanoseconds, is recorded beside the size and the SHA-256 (decided on
    2026-10-29, DESIGN.md, Pause and resume): a job run again, finished or not, compares the file
    by size and time with it and reads nothing where both match (_vouch_models). Not compared as a
    setting (pull.TIMES), and absent for a file held to its pin, which nothing stat'ed."""
    from seedvr2x import pull

    if file.absent:
        pin = pull.PINNED[file.name]
        return {"name": file.name, "size": pin.size, "sha256": pin.sha256}
    digest = model_files.hashes.sha256(file.path)
    return {
        "name": file.name,
        "size": file.path.stat().st_size,
        "sha256": digest,
        pull.TIMES: model_files.hashes.mtime_ns(file.path),
    }


def _job_record(content: dict[str, Any]) -> "Record":
    """A video job's record (seedvr2x.record.Record; DESIGN.md, The record in each output), from
    its manifest's content (Manifest.content) alone, so that the masters and the finished file
    say the same: this command's name and version; the source's size as its stream stores it and
    its sample aspect as used (input), the output's size (output); from the settings the
    resolution, the model files by the names given and their SHA-256, the seed, the colour
    correction, the level and the cuts (the threshold, or the list's SHA-256, its marks in it),
    the levels the list marks shots with; from the plan the tiles (0 untiled; where the plan is
    a frame's, the frames'), the window cap (0: each shot in one window) and
    --compile; and whether a resume planned it again (environment_changes: a change whose `after`
    holds a plan, resume.shape_change). A job planned again holds the new plan's values: each
    unit's own stay in the manifest (its runs' window_cap)."""
    from fractions import Fraction

    from manifest import MARKS
    from seedvr2x.record import Model, Record, Video, cuts_sha256
    from seedvr2x.shotruns import planned_shots
    from seedvr2x.shots import Shot

    settings, plan, entry = content["settings"], content["plan"], content["input"]

    def model(recorded: dict[str, Any]) -> Model:
        return Model(recorded["name"], recorded["sha256"])

    def side(tiles: dict[str, int] | None) -> int:
        return 0 if tiles is None else tiles["size"]

    width, height = entry["size"]
    out_width, out_height = content["output"]["size"]
    cuts = settings["cuts"]
    replanned = any("plan" in change.get("after", {}) for change in content["environment_changes"])
    # The levels the cut list marks shots with, each with its count of shots (DESIGN.md, A level
    # per shot: "The record keeps `--quality` and names each marked level with its count of
    # shots"), in --quality's order; none where it marks none.
    marks = {int(frame): str(level) for frame, level in settings.get(MARKS, [])}
    marked = tuple(
        (level, count)
        for level in QUALITY
        if (count := sum(1 for each in marks.values() if each == level))
    )
    # The tiles the output's frames were made in: where the plan is a frame's, every shot it is
    # made for of one frame (each shot at deghost, and any packed shot of one frame), the frames'
    # (Plan.frame_tiles), which every run takes (run._passes), the plan's own being the
    # calibration's alone; elsewhere the plan's own, a mixed job's frames' pair staying in the
    # manifest's plan (design, 2026-12-02).
    frames = ""
    if "frame_encode_tiles" in plan:
        shots = [Shot(each["start"], each["end"]) for each in content["shots"]]
        planned = planned_shots(shots, shot_levels(shots, settings["quality"], marks))
        frames = "frame_" if all(shot.frames == 1 for shot in planned) else ""
    return Record(
        app="seedvr2x",
        version=version("seedvr2x"),
        source=(width, height),
        output=(out_width, out_height),
        resolution=settings["resolution"],
        sample_aspect=Fraction(entry["sample_aspect"]),
        dit=model(settings["dit_model"]),
        vae=model(settings["vae_model"]),
        seed=settings["seed"],
        color_correction=settings["color_correction"],
        encode_tile=side(plan[f"{frames}encode_tiles"]),
        decode_tile=side(plan[f"{frames}decode_tiles"]),
        video=Video(
            plan["window"] or 0,
            settings["quality"],
            plan["compile_vae"],
            replanned,
            cut_threshold=None if cuts is not None else settings["cut_threshold"],
            deband=settings.get("deband"),
            cuts_sha256=None if cuts is None else cuts_sha256(cuts, marks),
            marked=marked,
        ),
    )


def _detector_model(model_files: "ModelFiles") -> dict[str, object]:
    """The shot detector as the manifest records it (_model): its file, when the run resolved it;
    else, on a resume whose first pass's record is trusted (_trusted), which runs no detector and
    so neither fetches nor reads its file, the file by its pin: the only one seedvr2x runs in that
    role (pull.check_pinned refuses any other), so the one any run of this code recorded.
    Accepted by design, 2026-10-12 (DESIGN.md records the models by hash, and says no more of
    this one): settings' detector_model is recorded by the pin on a resume whose record is
    trusted."""
    from seedvr2x import pull

    if model_files.detector is not None:
        return _model(model_files.detector, model_files)
    pin = pull.PINNED[pull.DETECTOR]
    return {"name": pull.DETECTOR, "size": pin.size, "sha256": pin.sha256}


def _cut_threshold(args: argparse.Namespace) -> float:
    """The detection's threshold: --cut-threshold's, else THRESHOLD."""
    return THRESHOLD if args.cut_threshold is None else args.cut_threshold


@dataclass(frozen=True)
class _Cuts:
    """How a job's source is cut (_source_cuts): its cuts, and the possible ones a detection
    found (--plan's list); the threshold of a detection, as the manifest records it, or the cut
    list given."""

    cuts: "list[Cut]"
    possible: "list[Cut]"
    threshold: str | None  # the detection's, None for a cut list's
    listed: Path | None  # the cut list given, None for a detection's
    # The cut list's marks, each marked shot's level by the frame it starts at (job.read_cuts),
    # which --plan FILE writes back on their lines; none for a detection's.
    marks: Mapping[int, str] = field(default_factory=dict[int, str])


def _source_cuts(args: argparse.Namespace, listed: list[int], source: "Source") -> _Cuts:
    """The cuts of the job's source: the cut list's, `listed`, as read (--cuts); else detected
    at --cut-threshold from the shot detector's probabilities, its first pass's or its record's
    (DESIGN.md, Shot detection: "the cuts derive from them and the threshold"), with the
    possible ones."""
    from seedvr2x.shotcuts import Cut, detected, possible

    if args.cuts is not None:
        return _Cuts([Cut(frame) for frame in listed], [], None, args.cuts, dict(args.marks))
    probabilities = None if source.index is None else source.index.probabilities
    if probabilities is None:
        # The detector runs in every first pass of a job detecting its shots, and a record
        # without them isn't trusted then (_run).
        raise ValueError(f"{source.path}: no shot probabilities to cut it by: a seedvr2x bug")
    threshold = _cut_threshold(args)
    found = detected(probabilities, threshold), possible(probabilities, threshold)
    return _Cuts(*found, repr(threshold), None)


def _said(found: _Cuts) -> str:
    """How the shots were found, as a run's log says it: "61 cuts detected at --cut-threshold
    0.3, and 39 possible cuts (where the detector is less sure) from 0.1 up to 0.3, which --plan
    lists", or "3 cuts from the cut list cuts.txt".

    PROVISIONAL (impl-v010, 2026-10-29: DESIGN.md, What it prints, says "the cuts found, and the
    places the detector is less sure of, which `--plan` lists, the threshold said as
    `--cut-threshold`'s" and leaves the words open): "possible cuts" is the name --plan's counts
    and the playlists give them, "where the detector is less sure" says what they are, and the
    threshold is named by its option."""
    if found.threshold is None:
        return f"{_plural(len(found.cuts), 'cut')} from the cut list {found.listed}"
    said = f"{_plural(len(found.cuts), 'cut')} detected at --cut-threshold {found.threshold}"
    if float(found.threshold) <= POSSIBLE:
        return said
    possible = _plural(len(found.possible), "possible cut")
    return (
        f"{said}, and {possible} (where the detector is less sure) from {POSSIBLE} up to"
        f" {found.threshold}, which --plan lists"
    )


def _counts(found: _Cuts, shots: int) -> str:
    """The counts --plan prints (DESIGN.md, Shot detection): "61 cuts at 0.3 (62 shots), 39
    possible cuts from 0.1 up to 0.3"; "3 cuts from the cut list cuts.txt (4 shots)"."""
    cuts, shots_said = _plural(len(found.cuts), "cut"), _plural(shots, "shot")
    if found.threshold is None:
        return f"{cuts} from the cut list {found.listed} ({shots_said})"
    said = f"{cuts} at {found.threshold} ({shots_said})"
    if float(found.threshold) <= POSSIBLE:
        # No run from POSSIBLE up peaks under such a threshold (shotcuts.possible).
        return f"{said}, no possible cuts at a threshold of {POSSIBLE} or under"
    possible = _plural(len(found.possible), "possible cut")
    return f"{said}, {possible} from {POSSIBLE} up to {found.threshold}"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _taken(args: argparse.Namespace, directory: Path, where: Path) -> str | None:
    """What of the job's the resolved path `where` would take the place of, as a refusal says it
    (_plan_file), or None: a .mkv path's finished file, its checksums or its manifest, or a place
    in the job's
    directory, the output's or a .mkv path's work directory, which holds the job's own files
    only (resume.leftovers). One test for --plan FILE and for each playlist written beside it
    (cuts.playlist_path), so that what refuses the one refuses the others (design, 2026-10-12:
    "the playlist is never the output file, its checksums beside it, its work directory, nor the
    source"; the source is each one's own line in _plan_file, the cut list given being FILE's
    alone, between the two)."""
    final = _final(args.output)
    # The same file, not the same name (_same, as _output holds the output to the source): see
    # _plan_file's first test.
    if final is not None and _same(where, final):
        return "the output"
    if final is not None and _same(where, _checksums_beside(final)):
        return "the output's checksums"
    if final is not None and _same(where, _manifest_beside(final)):
        return "the output's manifest"
    if where.is_relative_to(directory.resolve()):
        what = "the output directory" if final is None else f"the work directory of {final}"
        return f"in {what}, which holds the job's own files only"
    return None


def _plan_file(args: argparse.Namespace, directory: Path) -> None:
    """Refuse a --plan FILE (JobError) that would take the place of what the job reads or writes:
    the source, the cut list given (--cuts), a .mkv path's finished file or its checksums, or
    anything in the job's directory, the output's or a .mkv path's work directory, which holds
    the job's own files only (resume.leftovers); or that can't be
    written: a directory, in none, or in one that takes no new file. Before the first pass, which
    may take an hour. DESIGN.md has --plan "writes the detected cut list to FILE" (Memory planner)
    and names no refusal of FILE: these, accepted by design as built (2026-10-10).

    Likewise the two playlists, of its detected cuts and of its possible cuts, written beside it
    under its name with .cuts.m3u8 and .possible.m3u8 added (cuts.playlist_path), when the shots
    are detected: a cut list's plan has neither, and no playlist. Each one's place is held to
    FILE's own tests (_taken), for a directory's job and a .mkv path's alike: it is reached by a
    link at the playlist's name, or is the output directory itself, one named FILE.cuts.m3u8."""
    import tempfile

    from seedvr2x.errors import JobError

    plan: Path = args.plan
    where = plan.resolve()
    # The same FILE as the source, by whatever name (_same), not the same resolved name alone: a
    # file system that takes a name in any case (macOS's default, a Windows disk under WSL) has
    # FILM.MKV for film.mkv, two names no resolved path makes equal, and the cut list renamed
    # into its place (files.write_whole) would replace the source, the one thing a job can't
    # make again. Found by a review (2026-10-12), read-only on such a disk: os.path.samefile
    # true of two spellings whose resolved paths differ. A FILE that doesn't exist yet is no
    # file to compare: its resolved name then, as before. The same for the output's files
    # (_taken) and for each playlist's place, below.
    if _same(plan, args.input):
        raise JobError(f"--plan {plan}: the source; it names the cut list's file")
    if args.cuts is not None and _same(plan, args.cuts):
        # The plan of a cut list is that list normalised: written over it, the list's own
        # comments went, the possible cuts it kept commented and their probabilities with them.
        # The same file by whatever name, as the source above (design, 2026-10-12: "the --cuts
        # list compared with FILE as a file"): --cuts list.txt --plan LIST.TXT, on a disk that
        # takes a name in any case, is that list too.
        raise JobError(
            f"--plan {plan}: the cut list given (--cuts), which it would replace, its comments"
            " lost; it names another file"
        )
    taken = _taken(args, directory, where)
    if taken is not None:
        # One of the output's files, which FILE isn't to name; or a place in the job's directory.
        names = "" if taken.startswith("in ") else "; it names the cut list's file"
        raise JobError(f"--plan {plan}: {taken}{names}")
    if plan.is_dir():
        raise JobError(f"--plan {plan}: a directory; it names the cut list's file")
    if not plan.parent.is_dir():
        raise JobError(f"--plan {plan}: no directory {plan.parent} to write it in")
    # A cut list's plan writes no playlist.
    for which in PLAYLISTS if args.cuts is None else ():
        playlist = playlist_path(plan, which)
        there = playlist.resolve()
        if _same(playlist, args.input):
            taken = "the source"
        else:
            taken = _taken(args, directory, there) or ("a directory" if playlist.is_dir() else None)
        if taken is not None:
            raise JobError(
                f"--plan {plan}: the playlist of its {which.cut}s, {playlist.name} beside it, is"
                f" {taken}; it names another file"
            )
    # The list is written beside its place, then renamed into it (files.write_whole): a file made
    # there and removed tells now, not once the first pass has run, whether the directory takes
    # one.
    try:
        with tempfile.NamedTemporaryFile(dir=plan.parent, prefix=f"{plan.name}."):
            pass
    except OSError as error:
        raise JobError(
            f"--plan {plan}: no file can be written in {plan.parent}: {error.strerror}"
        ) from None


@dataclass(frozen=True)
class _Listing:
    """What --plan's cut list is written from (_write_plan), once the first pass has found the
    shots: the source, counted, its cuts, how many shots they make, the model files."""

    source: "Source"
    found: _Cuts
    shots: int
    model_files: "ModelFiles"


def _listed_anyway(args: argparse.Namespace, listing: _Listing | None) -> str:
    """--plan's cut list and playlists written all the same where the job is refused once its
    first pass has found the shots (DESIGN.md, Memory planner, decided on 2026-10-21: "--plan on
    a refusal still writes its cut list and playlists, the refusal saying where the list is"): by
    the planner, the seed, the disk, the GPU's memory, or a record of another job. What the
    refusal adds, where the list is; nothing without --plan, before the shots are known, or
    where the list or its playlists can't be written, which _write_plan says in its own line.
    PROVISIONAL (implementation, 2026-10-21): the words."""
    if args.plan is None or listing is None:
        return ""
    status = _write_plan(args, listing.source, listing.found, listing.shots, listing.model_files)
    return "" if status else f"; its cut list is in {args.plan} all the same"


def _write_plan(
    args: argparse.Namespace,
    source: "Source",
    found: _Cuts,
    shots: int,
    model_files: "ModelFiles",
) -> int:
    """--plan's end: the cut list written to FILE, whole, an existing one replaced (files.
    write_whole), in the cut list format (cuts.cut_list), and the counts said; 0, or 1 when FILE
    can't be written. After each cut, its probability and time (DESIGN.md, Shot detection: "A
    line holds the cut's frame, its probability, and its time from the file's start"), which
    --cuts ignores (DESIGN.md, Input); the header's wording is the code's, the list accepted by
    design as built (2026-10-10)."""
    import textwrap

    from cuts import cut_list, places_note
    from media.files import write_whole

    if source.index is None:
        raise ValueError(f"{source.path}: no frame index to time its cuts by: a seedvr2x bug")
    rate = source.frame_rate
    # No line of the header begins with a digit, nor holds a line break (cuts.cut_list).
    header = [f"seedvr2x cut list of {source.path.name}: {source.frames} frames at {rate} fps"]
    if found.threshold is not None:
        model = _detector_model(model_files)
        header.append(
            f"Shot detector: TransNetV2, {model['name']} (SHA-256 {str(model['sha256'])[:8]}),"
            f" threshold {found.threshold}"
        )
    header += [f"Found: {_counts(found, shots)}", ""]
    detected = found.threshold is not None
    peak = "the shot detector's peak probability, on the frame before it; " if detected else ""
    possible = " A possible cut is a commented line: checking it is a jump to its time in a player."
    lines = (
        "A line per cut: the frame it cuts at, the first frame of a shot, counted from zero;"
        f" {peak}the time of that frame from the source's start, H:MM:SS.mmm, as a player shows it."
        " seedvr2x reads the frame number, and a level's name after it, ignoring the numbers and"
        f" times.{possible if detected else ''}"
    )
    # How to mark a shot's level (DESIGN.md, A level per shot, marked in the cut list: "`--plan
    # FILE`'s header says how to mark a shot"); the figures kept on the line of the word before
    # them, so that no line of the header begins with a digit (cuts.cut_list), as places_note.
    marking = (
        f"A level's name ({', '.join(QUALITY)}) at the end of a cut's line runs the shot from that"
        " cut at that level, every other shot at --quality's; a line `0 LEVEL` marks the first"
        " shot. A mark changed is another job once a unit is made."
    )
    # The mark's form, `0 LEVEL`, kept on one line too.
    joined = re.sub(r" (?=\d)", "\x00", marking).replace("`0 LEVEL`", "`0\x00LEVEL`")
    wrapped = textwrap.wrap(joined, 86)
    usage = (
        "Uncomment a possible cut to keep it, delete a line to drop a cut"
        if detected
        else "Delete a line to drop a cut, add one to cut at its frame"
    )
    header += textwrap.wrap(lines, 86)
    header += [line.replace("\x00", " ") for line in wrapped]
    header += places_note(source.index)
    header += textwrap.wrap(f"{usage}, then run with --cuts FILE, this file.", 86)
    text = cut_list(header, source.index, found.cuts, found.possible, found.marks)
    try:
        write_whole(args.plan, text.encode())
    except OSError as error:
        logger.error("--plan %s: not written: %s", args.plan, error)
        return 1
    logger.info("%s: the cut list in %s", _counts(found, shots), args.plan)
    # The playlists of its cuts and of its possible cuts beside it, said there
    # (cuts.write_playlists); none for a cut list's plan, which detected neither.
    cuts = found.cuts if detected else ()
    return 0 if write_playlists(args.plan, source.index, cuts, found.possible, source.path) else 1


def _threshold(text: str) -> float:
    """--cut-threshold's P: a probability above 0 and at most 1 (DESIGN.md, Shot detection)."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value <= 1:  # NaN fails it too
        raise argparse.ArgumentTypeError(
            f"{text!r}: not a threshold; give a probability above 0 and at most 1, such as"
            f" {THRESHOLD}, the default"
        )
    return value


def _count(text: str) -> int:
    """A whole number, 0 or more."""
    if not re.fullmatch(r"\d+", text):
        raise argparse.ArgumentTypeError(f"{text!r}: not a whole number, 0 or more")
    return int(text)


def _tile(text: str) -> int:
    """A VAE tile's side in output pixels (DESIGN.md, Memory planner): a multiple of 64 from 512
    up, the smallest tile the planner makes; or 0, untiled."""
    if not re.fullmatch(r"\d+", text) or (int(text) and (int(text) < 512 or int(text) % 64)):
        raise argparse.ArgumentTypeError(
            f"{text!r}: not a tile's side: a multiple of 64 from 512 up, in output pixels, or 0"
            " for an untiled pass"
        )
    return int(text)


def _until(text: str) -> datetime.time:
    """A time of day on the local clock, HH:MM, of 24 hours."""
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if match is None or int(match[1]) > 23 or int(match[2]) > 59:
        raise argparse.ArgumentTypeError(f"{text!r}: not a time of day, HH:MM, from 00:00 to 23:59")
    return datetime.time(int(match[1]), int(match[2]))


def _room_on_disk(
    args: argparse.Namespace,
    directory: Path,
    shots: "Sequence[Shot]",
    target: tuple[int, int],
    prior: "_Prior | None",
    plan: "Plan",
) -> None:
    """Refuse a job whose disk can't hold what it writes beside its manifest at a shot's peak,
    at every level (DESIGN.md, Several runs of a shot: "a job whose disk can't hold it is
    refused at its start"; decided on 2026-10-21: the check counts a tiled pass's scratch file
    too): the frames the shot keeps between its runs (job.kept_bytes, at 16 bits, as --plan says
    them) and, where the plan tiles a pass and the shot's scratch is over its allowance in
    system memory, the scratch's file (planner.scratch_file), both on the disk at once in its
    last run's decode, the scratch counted at the shot's whole length, its first run's, an upper
    bound of the last run's; the masters and segments not counted, nor a split's input copy
    (units.COPY). JobError naming the free room, what the shot takes and each part, and the ways
    out; --plan says it as a warning, running nothing. Checked once the plan is made, which says
    which passes are tiled and the allowance, before the models load; the job's first pass is
    kept by then (_first_kept). The shots of the segments a resumed job has finished write
    nothing again. The allocations in a shot's units stay the last guard (run.Kept,
    scratch.Scratch). What a kill left in the shots' unit directories, kept frames or a scratch,
    which the resume discards after this check (resume.leftovers), counts as free."""
    from job import kept_bytes
    from manifest import STATE
    from planner import scratch_file
    from seedvr2x.errors import JobError
    from seedvr2x.frames import output_size
    from seedvr2x.tilegrid import SCRATCH
    from units import KEPT

    gib = 1024**3
    levels = dict(zip(shots, _levels(args, shots), strict=True))
    done: list[tuple[int, int]] = []
    if prior is not None:
        done = [
            (int(s["start"]), int(s["end"])) for s in prior.recorded["segments"] if s["finished"]
        ]
    left = [shot for shot in shots if not any(a <= shot.start < b for a, b in done)]
    size = output_size(target)

    def parts(shot: "Shot") -> tuple[int, int]:
        """What shot keeps of its frames, and its scratch's file, in bytes, at its level."""
        level = levels[shot]
        return (
            kept_bytes(shot, QUALITY[level], size),
            # A frame's scratch where each frame goes alone (DESIGN.md, Each frame on its own).
            scratch_file(plan, target, 1 if each_frame(level) else shot.frames),
        )

    if not left or max(sum(parts(shot)) for shot in left) == 0:
        return
    longest = max(left, key=lambda shot: sum(parts(shot)))
    kept, spilled = parts(longest)
    need = kept + spilled
    runs = QUALITY[levels[longest]]
    place = directory
    while not place.exists():
        place = place.parent
    left_over = sum(
        path.stat().st_size
        for name in (KEPT, SCRATCH)
        for path in (directory / STATE).glob(f"shot_*/{name}")
        if path.is_file()
    )
    free = shutil.disk_usage(place).free + left_over
    if free >= need:
        return
    taken: list[str] = []
    if kept:
        taken.append(
            f"{kept / gib:.2f} GiB of frames kept between its runs at"
            + (
                f" its level, {levels[longest]}"
                if longest.start in args.marks
                else f" --quality {args.quality}"
            )
        )
    if spilled:
        taken.append(
            f"{spilled / gib:.2f} GiB of a tiled pass's scratch file, over the"
            f" {plan.scratch_allowance / gib:.2f} GiB of system memory it may take"
        )
    ways = [
        "make room there",
        "write the output to a disk with room (a new job, its first pass again)",
    ]
    if kept:
        # What the user changes (DESIGN.md, A level per shot): the mark of the shot that keeps the
        # most where the list marks it, else --quality, which a marked shot doesn't follow; each
        # level offered counted per shot at the level each shot would then take.
        marked = longest.start in args.marks

        def taking(level: str, shot: "Shot") -> str:
            followed = shot is longest if marked else shot.start not in args.marks
            return level if followed else levels[shot]

        lower: list[str] = []
        for level, count in QUALITY.items():
            if count >= runs or each_frame(level):
                continue
            most = max(kept_bytes(shot, QUALITY[taking(level, shot)], size) for shot in left)
            lower.append(f"{level} keeps {most / gib:.2f} GiB" if most else f"{level} none")
        if not args.marks:
            ways.append(f"take a lower level ({', '.join(lower)})")
        elif marked:
            ways.append(f"mark its shot at a lower level in the cut list ({', '.join(lower)})")
        else:
            ways.append(
                f"take a lower --quality, which the shots the list marks don't follow"
                f" ({', '.join(lower)})"
            )
    if spilled:
        ways.append("free system memory, which the scratch takes first")
    said = (
        f"{directory}: {free / gib:.2f} GiB free on its disk, where the job writes up to"
        f" {need / gib:.2f} GiB there at a shot's peak, its shot of {longest.frames} frames:"
        f" {' and '.join(taken)}; {', '.join(ways[:-1])} or {ways[-1]}"
    )
    if args.plan is not None:
        logger.warning("%s; a run of this plan would be refused", said)
        return
    raise JobError(said)


def _disk(
    args: argparse.Namespace,
    directory: Path,
    segments: "Sequence[OutputSegment]",
    prior: "_Prior | None",
    target: tuple[int, int],
    final: Path | None,
) -> "Disk":
    """The disk of the job in `directory` (disk.reading): its output segments, the bytes of those a
    resumed job has finished from its record, the output's size, a segment command's files or
    not, a one-file output's assembly or not."""
    from disk import reading
    from seedvr2x.frames import output_size

    taken: dict[tuple[int, int], int | None] = {}
    if prior is not None:
        taken = {
            (int(s["start"]), int(s["end"])): s["bytes"]
            for s in prior.recorded["segments"]
            if s["finished"]
        }
    return reading(
        directory,
        [(s.start, s.end, taken.get((s.start, s.end))) for s in segments],
        args.format,
        output_size(target),
        commanded=args.segment_cmd is not None,
        assembled=final is not None,
    )


def _positive(text: str) -> int:
    """A whole number above 0."""
    if not re.fullmatch(r"\d+", text) or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text!r}: not a whole number above 0")
    return int(text)


def _seconds(text: str) -> Fraction:
    """A duration in seconds, 0 or more, exact: 4.99 is 499/100."""
    try:
        seconds = Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"{text!r}: not a number of seconds") from None
    if seconds < 0:
        raise argparse.ArgumentTypeError(f"{text!r}: negative")
    return seconds


def _rate(text: str) -> Fraction:
    """A positive frame rate, exact, written N/D or as a whole number, as ffprobe's r_frame_rate
    gives it: 24000/1001, not 23.976."""
    match = re.fullmatch(r"(\d+)(?:/(\d+))?", text)
    if match is None or int(match[1]) == 0 or (match[2] is not None and int(match[2]) == 0):
        raise argparse.ArgumentTypeError(
            f"{text!r}: not a frame rate; write it N/D or as a whole number, exact: 24000/1001 for"
            " 23.976, 30000/1001 for 29.97, 25"
        )
    return Fraction(int(match[1]), int(match[2] or 1))


def _ratio(text: str) -> Fraction:
    """A positive ratio written N:D or N/D, as the sample aspect ratio option takes it."""
    match = re.fullmatch(r"(\d+)[:/](\d+)", text)
    if match is None or int(match[1]) == 0 or int(match[2]) == 0:
        raise argparse.ArgumentTypeError(f"{text!r}: not a positive ratio N:D")
    return Fraction(int(match[1]), int(match[2]))
