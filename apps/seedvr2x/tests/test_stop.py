"""Stopping a run (DESIGN.md, Pause and resume), on the CPU: Ctrl-C once lets the unit in progress
finish, twice stops at once, as SIGTERM does; the run stopped resumes as if never stopped.

The runs are processes of their own, the model replaced by test_cli_run.py's stand-in, and the
signals go to their whole process group, as a terminal sends Ctrl-C: ffmpeg's processes must be
out of its reach, else the segment being written would end early."""

import contextlib
import ctypes
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from posix_only import SIGNALS, TZSET

import main as cli
import stop as stop_module
from media import ffmpeg
from media.ffmpeg import MediaError
from stop import (
    MARGIN,
    Deadline,
    Stop,
    Stopped,
    Terminated,
    Watch,
    deadline,
    late,
    terminable,
)

posix_os: Any = os
posix_signal: Any = signal
posix_time: Any = time

TESTS = Path(__file__).resolve().parent

# A run of test_cli_run.py's stand-in, announcing on stderr the step named by argv[2] from inside,
# then taking 2 s in it; a decode, once its first frame is written, so that its segment's ffmpeg
# runs. It runs the command as the script does (cli.command(): the process is its own, and a stop
# at once ends it by os._exit inside main, so nothing printed after main is read): each step
# called is said on stderr as it is called ("CALL name").
#
# The environment variable STOP_MODE (given by upscale's `mode`) makes the step named a hang the
# way the place-study night's decode hung (DESIGN.md, Allocator, the hang of 2026-11-06), on a
# process that "has used CUDA" (waiting.cuda_used replaced):
# - stall: a wait on the GPU that never ends (waiting.wait on an event that never completes);
# - atexit: stall, and an atexit function that blocks in C for ever (pause(2)), as a teardown
#   waiting on the GPU does;
# - finalizer: stall, and a finalizer that blocks in C for ever on an object held by the step's
#   own frame, so that it runs when the stop's traceback is released, as
#   blockswap.HostCopy's does (cudaHostUnregister of pinned memory);
# - cuda-error: the step raises the error CUDA gives after a fault, with the same finalizer;
# - type-error: the same with a TypeError, not a CUDA error (impl-stop's R2 hung in Python's
#   teardown after one);
# - type-error-plain: the TypeError on a process that never used CUDA;
# - c-call: the step's 2 s spent in C calls (libc's usleep), not in Python's sleep;
# - wait: stall, with the wait's unit named with an estimate of 0.01 s and waiting.FLOOR lowered
#   to 1 s, so that the wait says its own line after a second (and the watcher none);
# - held: the step held in one call in C for ever that no signal ends and no Python code runs
#   in (the interpreter's own lock, acquired twice, the second retried on EINTR), as a sync on a
#   stalled card holds the main thread: only stop.Watch's thread can answer. Its unit is named
#   with an estimate of 0.01 s and waiting.FLOOR lowered to 1 s, so that the stall's line comes
#   after a second.
# - window-stall and frame-stall: the night's stall in a window (DESIGN.md, Allocator, "A stall at
#   `deghost`, and the stop's cleaning", 2026-11-22), at `standard` and at `deghost`: the windows
#   are the library's own (shot_pass.sample_windows, the noise's draw and the DiT's window stood
#   in by the stand-in's arithmetic, latent[s:e] + 0), so that a window's way out is its
#   generator's own `finally`; the step named (`#N` after it: its Nth call, a frame's window at
#   deghost being named by its shot alone) waits on an event that never completes, its unit named
#   with an estimate of 0.01 s and waiting.FLOOR lowered to 1 s, and the card's poll
#   (model.synchronize) is from then on a wait on such an event too, each said on stderr ("POLL"),
#   as on a card that stopped answering: a stop past the bound leaves the card abandoned, and a
#   free on the way out that polled it would wait until a second stop.
# - swallowed: the step's first frame written, a finalizer in Python (a __del__, as subprocess's
#   Handle.Close on Windows) says IN and runs for 10 s, so that the stop's handler runs inside it
#   and Python swallows the exception it raises there (sys.unraisablehook): the native run of
#   2026-12-25 on 28b19b0 (impl-nat-1225), whose console's close was lost so; then the step's 2 s.
DRIVER = r"""
import atexit, ctypes, os, sys, time, weakref
sys.path.insert(0, sys.argv[1])
import test_cli_run as t
import main as cli
import run

slow, _, nth = sys.argv[2].partition("#")
nth = int(nth or 1)
mode = os.environ.get("STOP_MODE", "")
# The C library on POSIX; on Windows the interpreter's own DLL, which held() alone needs there.
libc = ctypes.CDLL(None) if os.name == "posix" else ctypes.CDLL("python", handle=sys.dllhandle)

HANGS = ("stall", "atexit", "finalizer", "cuda-error", "type-error", "wait")
WINDOWS = ("window-stall", "frame-stall")
if mode in (*HANGS, *WINDOWS):
    from seedvr2x import waiting
    waiting.cuda_used = lambda: True

class Holder:
    pass

class Swallowing:
    def __del__(self):
        print(f"IN {slow}", file=sys.stderr, flush=True)
        end = time.monotonic() + 10
        while time.monotonic() < end:
            time.sleep(0.02)

def inside(name):
    if name == slow:
        # A wait's modes say IN from inside the wait (hang): a signal sent between this line and
        # the wait would find no wait to name.
        if mode not in ("stall", "atexit", "finalizer", "held", "wait", "swallowed"):
            print(f"IN {name}", file=sys.stderr, flush=True)
        if mode == "held":
            from seedvr2x import waiting
            waiting.FLOOR = 1.0
            waiting.unit(name, 0.01)
            # Said from another thread once the main one is in the call: a signal sent before
            # would find it running Python, which answers it.
            import threading
            say = {"file": sys.stderr, "flush": True}
            threading.Timer(0.3, print, (f"IN {name}",), say).start()
            held()
        if mode == "c-call":
            # 2 s in C calls (usleep), where a signal finds the main thread.
            end = time.monotonic() + 2
            while time.monotonic() < end:
                libc.usleep(100000)
            return
        if mode in HANGS:
            if mode == "atexit":
                atexit.register(libc.pause)
            return
        time.sleep(2)

def held():
    # CDLL releases the GIL for the call; PyThread_*_lock are the interpreter's own exports.
    libc.PyThread_allocate_lock.restype = ctypes.c_void_p
    libc.PyThread_acquire_lock.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lock = libc.PyThread_allocate_lock()
    libc.PyThread_acquire_lock(lock, 1)
    libc.PyThread_acquire_lock(lock, 1)

def hang():
    if mode in ("wait", *WINDOWS):
        waiting.FLOOR = 1.0
        waiting.unit(slow, 0.01)
    said = []
    def never():
        if not said:
            said.append(True)
            print(f"IN {slow}", file=sys.stderr, flush=True)
        return False
    waiting.wait(never, 0.01)

def stalled_card():
    from seedvr2x import model

    def poll(device):
        print("POLL", file=sys.stderr, flush=True)
        waiting.wait(lambda: False, 0.01)

    model.synchronize = poll

class Slow(t.Steps):
    def _call(self, name):
        super()._call(name)
        print(f"CALL {name}", file=sys.stderr, flush=True)
        inside(name)

    def windows(self, models, latent, layout, seed, start=0):
        if mode not in WINDOWS:
            return super().windows(models, latent, layout, seed, start)
        from seedvr2x import sampling, shot_pass
        numbers = iter(range(start, len(layout)))

        def window(models, noise, part):
            name = f"window {seed - t.SEED}:{next(numbers)}"
            self.calls.append(name)
            print(f"CALL {name}", file=sys.stderr, flush=True)
            if name == slow and self.calls.count(name) == nth:
                stalled_card()
                hang()
            return part + 0

        sampling.drawn = lambda models, latent, seed: (latent, latent)
        sampling.window = window
        return shot_pass.sample_windows(models, latent, layout, seed, start)

    def decode(self, models, merged, count, target, write, *names, **tiled):
        name = f"decode {int(merged[0, 0, 0, 0])}"
        print(f"CALL {name}", file=sys.stderr, flush=True)
        written = []
        def first_then_inside(frames):
            write(frames)
            written.append(len(frames))
            if len(written) == 1:
                if mode in ("finalizer", "cuda-error", "type-error"):
                    held = Holder()
                    weakref.finalize(held, libc.pause)
                if name == slow and mode == "swallowed":
                    swallowing = Swallowing()
                    del swallowing
                inside(name)
                if name == slow and mode == "cuda-error":
                    raise RuntimeError("CUDA error: an illegal memory access was encountered")
                if name == slow and mode in ("type-error", "type-error-plain"):
                    raise TypeError("a bug in the run")
                if name == slow and mode in HANGS:
                    hang()
        super().decode(models, merged, count, target, first_then_inside, *names, **tiled)

t.stand_in_model(setattr)
if sys.platform == "win32":
    # conftest.the_linux_driver's answer, in this process of its own: no card is asked.
    from seedvr2x import memory
    memory.windows = lambda: False
steps = Slow()
run.encode_shot, run.sample_windows, run.decode_shot = steps.encode, steps.windows, steps.decode
sys.argv = ["seedvr2x", *sys.argv[3:]]
status = cli.command()
sys.exit(status)
"""

# test_cli_run.py's job: shots of 3, 1 and 21 frames, the last in two windows; segments (0, 3) and
# (4).
UNINTERRUPTED = [
    *("encode 0", "window 0:0", "encode 3", "window 3:0", "decode 0", "decode 3"),
    *("encode 4", "window 4:0", "window 4:1", "decode 4"),
]


def _usable() -> bool:
    try:
        ffmpeg.check()
    except MediaError:
        return False
    return True


@SIGNALS
def test_handlers_while_running() -> None:
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    with Stop() as stop:
        stop.check()
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.asked
        with pytest.raises(Stopped):
            stop.check()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
        with pytest.raises(Terminated):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before


# Python leaves Ctrl-C ignored when it starts so, as a shell starts a job with & (its default
# handler, KeyboardInterrupt, isn't installed then), so that test_terminable's Ctrl-C would go
# unseen on any code: read once, as pytest starts and imports this module.
SIGINT_IGNORED = signal.getsignal(signal.SIGINT) is signal.SIG_IGN


@pytest.mark.skipif(
    SIGINT_IGNORED, reason="SIGINT ignored as pytest started (a job started with &): no Ctrl-C"
)
@SIGNALS
def test_terminable() -> None:
    # Around the model files' fetch, before the run's handlers (main.py): SIGTERM raised as
    # Terminated, so that a download unwinds; Ctrl-C left to Python, KeyboardInterrupt; Python's
    # handlers given back.
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    with terminable():
        assert signal.getsignal(signal.SIGINT) is before[0]
        with pytest.raises(Terminated):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before


@SIGNALS
def test_notice_lost_stop_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    # stderr gone (| tee, ended by the same Ctrl-C): the notice is lost, the stop is not.
    from types import SimpleNamespace

    import stop as module

    def broken(descriptor: int, data: bytes) -> int:
        raise BrokenPipeError

    monkeypatch.setattr(module, "os", SimpleNamespace(write=broken))
    with Stop() as stop:
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.asked
        with pytest.raises(Stopped):
            stop.check()


@pytest.fixture
def job(tmp_path: Path) -> Path:
    if not _usable():
        pytest.skip("needs ffmpeg 7.1 or later with zscale, idet and ffv1")
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=25"),
            *("-frames:v", "25", "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(tmp_path / "in.mkv")),
        ],
        check=True,
    )
    (tmp_path / "cuts.txt").write_text("3\n4\n")
    (tmp_path / "w.safetensors").write_bytes(b"")
    return tmp_path


# The time a process has to end after the signal that stops it at once. A normal exit of a job
# takes 1.4 s at most (DESIGN.md, Allocator, the hang of 2026-11-06), the teardown that hung
# stayed 20 s.
ENDS_WITHIN = 30.0


def upscale(
    directory: Path,
    output: str,
    slow: str = "-",
    signals: tuple[int, ...] = (),
    mode: str = "",
    *,
    within: float | None = None,
    after: str | None = None,
    delay: float = 0.0,
    form: str = "gbrp16le",
    quality: str = "standard",
) -> tuple[int, list[str], str]:
    """Run the job into output, the signals sent to its process group from inside the step slow
    (DRIVER, hanging as `mode` says), 0.3 s apart; its status, the steps it called, its stderr.
    With `within`, the process is killed that many seconds after the last signal (the step
    itself, with none) if it has not ended, and the test fails saying so. With `after`, the
    signals wait for the first line containing it (the stall's line of a held step) instead of
    the step's own, and `delay` seconds more; they are sent once. `form` is --format, `quality`
    --quality: at deghost without --window, which it refuses."""
    process = subprocess.Popen(
        [
            *(sys.executable, "-c", DRIVER, str(TESTS), slow),
            *("in.mkv", "-o", output, "--model-dir", ".", "--dit-model", "w.safetensors"),
            *("--vae-model", "w.safetensors", "--resolution", "96", "--seed", "42"),
            *("--cuts", "cuts.txt", "--min-segment", "0.12"),
            *(("--quality", quality) if quality == "deghost" else ("--window", "5")),
            # The stand-in's frames say which they are (test_cli_run.py), read back as the RGB
            # planes written (indexes).
            *("--color-correction", "none", "--format", form),
        ],
        stderr=subprocess.PIPE,
        text=True,
        cwd=directory,
        start_new_session=True,
        env={**os.environ, "STOP_MODE": mode},
    )
    assert process.stderr is not None
    lines: list[str] = []
    killed = threading.Event()

    def kill() -> None:
        killed.set()
        with contextlib.suppress(ProcessLookupError):
            posix_os.killpg(process.pid, posix_signal.SIGKILL)

    watchdog: threading.Timer | None = None
    sent = False
    try:
        for line in process.stderr:
            lines.append(line)
            # Once, at the first such line: a later one (a second wait's, said as the first was)
            # sends nothing more.
            if not sent and (
                (line.startswith(f"IN {slow}") and after is None)
                or (after is not None and after in line)
            ):
                sent = True
                time.sleep(delay)
                for number in signals:
                    # SIGUSR1 to seedvr2x alone: ffmpeg's default for it is to end.
                    if number == posix_signal.SIGUSR1:
                        os.kill(process.pid, number)
                    else:
                        posix_os.killpg(process.pid, number)
                    time.sleep(0.3)
                if within is not None:
                    watchdog = threading.Timer(within, kill)
                    watchdog.start()
        status = process.wait(timeout=120)
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if sys.platform == "win32":
            process.kill()  # a resume's run here (no signal sent): the driver, with no group
        else:
            with contextlib.suppress(ProcessLookupError):
                posix_os.killpg(process.pid, posix_signal.SIGKILL)
    text = "".join(lines)
    if killed.is_set():
        pytest.fail(f"the process was still running {within} s after the signal:\n{text}")
    calls = [line.split(" ", 1)[1].strip() for line in lines if line.startswith("CALL ")]
    return status, calls, text


def indexes(path: Path) -> list[int]:
    """Each frame's index in the job, as the stand-in writes it (test_cli_run.py)."""
    data = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gbrp16le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    values = np.frombuffer(data, dtype="<u2").reshape(-1, 3 * 96 * 128)
    assert (values == values[:, :1]).all()  # each frame one value throughout
    return [round(int(v) / 65535 * 1000) for v in values[:, 0]]


def resumed_as_uninterrupted(
    directory: Path, resumed: list[str], quality: str = "standard"
) -> None:
    status, calls, text = upscale(directory, "out", quality=quality)
    assert status == 0, text
    assert calls == resumed
    out = directory / "out"
    # The stand-in's frames say their index; at deghost each frame is a shot of its own from its
    # shot's first frame, which they say (test_cli_run.py's stand-in, its latent's first value).
    frames = list(range(25)) if quality == "standard" else [0, 0, 0, 3, *[4] * 21]
    assert indexes(out / "seg_000000.mkv") + indexes(out / "seg_000001.mkv") == frames
    assert sorted(p.name for p in (directory / "out").iterdir()) == [
        "checksums",
        "frame_index.bin",
        "manifest.json",
        "seg_000000.mkv",
        "seg_000001.mkv",
    ]


def progress(directory: Path) -> tuple[list[bool], list[int]]:
    content = json.loads((directory / "out" / "manifest.json").read_text())
    finished = [segment["finished"] for segment in content["segments"]]
    return finished, [shot["windows_done"] for shot in content["shots"]]


@pytest.mark.parametrize(
    ("slow", "done", "kept", "resumed"),
    [
        # Inside a segment's decode, its ffmpeg running: the segment is finished first.
        ("decode 0", UNINTERRUPTED[:6], ([True, False], [1, 1, 0]), UNINTERRUPTED[6:]),
        # Inside a window: it is finished and kept first.
        ("window 4:1", UNINTERRUPTED[:9], ([True, False], [1, 1, 2]), UNINTERRUPTED[9:]),
    ],
)
@SIGNALS
def test_ctrl_c_once_finishes_the_unit(
    job: Path,
    slow: str,
    done: list[str],
    kept: tuple[list[bool], list[int]],
    resumed: list[str],
) -> None:
    status, calls, text = upscale(job, "out", slow, (signal.SIGINT,))
    assert status == 130, text
    # The notice starts with the time of day, as every line does (stop.py).
    assert re.search(r"^\d\d:\d\d:\d\d stopping after ", text, re.MULTILINE)
    assert "stopped after" in text
    assert calls == done
    assert progress(job) == kept
    resumed_as_uninterrupted(job, resumed)


@pytest.mark.parametrize(
    ("signals", "status", "said"),
    [
        ((signal.SIGINT, signal.SIGINT), 130, "stopped at once (Ctrl-C)"),
        ((signal.SIGTERM,), 143, "stopped at once (SIGTERM)"),
    ],
)
@SIGNALS
def test_stopped_at_once(job: Path, signals: tuple[int, ...], status: int, said: str) -> None:
    started = time.monotonic()
    found, calls, text = upscale(job, "out", "decode 0", signals)
    assert found == status, text
    assert said in text
    # A run that has not used CUDA says what it said before the process was ended at once: the
    # line ends there.
    assert re.search(rf"^\d\d:\d\d:\d\d .*{re.escape(said)}$", text, re.MULTILINE), text
    assert time.monotonic() - started < 30
    assert calls == UNINTERRUPTED[:5]  # stopped inside the decode of shot 0
    # The segment being written is gone, partial file and all; the windows are kept.
    assert progress(job) == ([False, False], [1, 1, 0])
    assert sorted(p.name for p in (job / "out").iterdir()) == [
        "frame_index.bin",
        "manifest.json",
        "resume",
    ]
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


@pytest.mark.parametrize(
    ("signals", "status", "said"),
    [
        ((signal.SIGINT, signal.SIGINT), 130, "stopped at once (Ctrl-C)"),
        ((signal.SIGTERM,), 143, "stopped at once (SIGTERM)"),
    ],
)
@SIGNALS
def test_a_stop_at_once_python_swallowed_in_a_finalizer_still_stops_the_run(
    job: Path, signals: tuple[int, ...], status: int, said: str
) -> None:
    # The stop's exception raised inside a finalizer, which Python swallows (DRIVER's mode
    # `swallowed`): the run is stopped at once all the same, as test_stopped_at_once's, where it
    # went on to its end with 0 before.
    found, calls, text = upscale(job, "out", "decode 0", signals, "swallowed", within=ENDS_WITHIN)
    assert found == status, text
    assert re.search(rf"^\d\d:\d\d:\d\d .*{re.escape(said)}$", text, re.MULTILINE), text
    assert "Exception ignored" not in text, text
    assert calls == UNINTERRUPTED[:5]
    assert progress(job) == ([False, False], [1, 1, 0])
    assert sorted(p.name for p in (job / "out").iterdir()) == [
        "frame_index.bin",
        "manifest.json",
        "resume",
    ]
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


# A stop at once in a run stalled in a wait on the GPU that never ends, or hung in a teardown
# (DESIGN.md, Allocator, the hang of 2026-11-06): the process ends by os._exit inside main
# (command), once the job's own work is done, so that neither the atexit functions nor the
# finalizers of the objects the stop's traceback holds can wait on the GPU.
SPOKEN = r"\d+ (?:s|min \d+ s|h \d+ min)"


@pytest.mark.parametrize(
    ("signals", "status", "how"),
    [
        ((signal.SIGTERM,), 143, "SIGTERM"),
        ((signal.SIGINT, signal.SIGINT), 130, "Ctrl-C"),
    ],
)
@SIGNALS
def test_stopped_at_once_in_a_wait_on_the_gpu(
    job: Path, signals: tuple[int, ...], status: int, how: str
) -> None:
    found, calls, text = upscale(
        *(job, "out", "decode 0", signals), mode="stall", within=ENDS_WITHIN
    )
    assert found == status, text
    assert re.search(
        rf"stopped at once \({re.escape(how)}\), {SPOKEN} into a wait on the GPU; the process"
        r" ends without waiting for it$",
        text,
        re.MULTILINE,
    ), text
    assert calls == UNINTERRUPTED[:5]
    assert progress(job) == ([False, False], [1, 1, 0])
    assert sorted(p.name for p in (job / "out").iterdir()) == [
        "frame_index.bin",
        "manifest.json",
        "resume",
    ]
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


@pytest.mark.parametrize("mode", ["atexit", "finalizer"])
@SIGNALS
def test_a_teardown_that_never_ends_is_skipped(job: Path, mode: str) -> None:
    # atexit: a function blocked in C, as CUDA's teardown is when the GPU's work never ends.
    # finalizer: one blocked on an object the stop's traceback holds, which runs when main
    # releases the traceback (blockswap.HostCopy's cudaHostUnregister). Without os._exit inside
    # main's except block, the process stays until it is killed.
    found, _, text = upscale(
        *(job, "out", "decode 0", (signal.SIGTERM,)), mode=mode, within=ENDS_WITHIN
    )
    assert found == 143, text
    assert "stopped at once (SIGTERM)" in text


@SIGNALS
def test_a_cuda_error_ends_the_process_without_waiting_for_the_gpu(job: Path) -> None:
    found, _, text = upscale(*(job, "out", "decode 0"), mode="cuda-error", within=ENDS_WITHIN)
    assert found == 1, text
    assert "the run failed on a CUDA error" in text
    assert "the process ends without waiting for the GPU" in text
    assert "an illegal memory access was encountered" in text
    assert "Traceback (most recent call last)" in text
    # What was done is kept: the same command resumes.
    assert progress(job) == ([False, False], [1, 1, 0])
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


@SIGNALS
def test_any_error_once_cuda_was_used_ends_the_process_without_waiting_for_the_gpu(
    job: Path,
) -> None:
    # A TypeError, no CUDA error, with a finalizer blocked in C on an object of the decode's
    # frame: through Python's teardown the process would stay for ever (impl-stop's R2).
    found, _, text = upscale(*(job, "out", "decode 0"), mode="type-error", within=ENDS_WITHIN)
    assert found == 1, text
    assert "Traceback (most recent call last)" in text
    assert "TypeError: a bug in the run" in text
    line = "the run failed: a bug in the run; the process ends without waiting for the GPU"
    assert line in text
    assert "on a CUDA error" not in text
    # The line is logged with exc_info: the traceback follows its line in the log.
    assert text.index("Traceback (most recent call last)") > text.index(line)
    assert progress(job) == ([False, False], [1, 1, 0])
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


@SIGNALS
def test_an_error_without_cuda_keeps_pythons_traceback_and_status(job: Path) -> None:
    found, _, text = upscale(*(job, "out", "decode 0"), mode="type-error-plain", within=60)
    assert found == 1, text
    assert "TypeError: a bug in the run" in text
    assert "the process ends without waiting for the GPU" not in text


# A stop at once that needs no main thread (stop.Watch; DESIGN.md, Allocator, "Out of the stop's
# reach"): the main thread held in one call in C that no signal ends (mode held), where Python's
# handlers never run. One signal ends nothing; the repeated one ends the process from the
# watcher's thread, the job's partial segment left for the same command to make again.
ASKED_AGAIN = (
    r"^\d\d:\d\d:\d\d .*stopped at once \({how}\), asked again before the main thread answered"
    r" the first: it had been held in one call(?: for {spoken})?, at <string>:\d+ in held;"
)


def png_segments(directory: Path) -> list[int]:
    """The frames of each PNG segment of the job `out`, by directory."""
    segments = sorted(p for p in (directory / "out").iterdir() if p.name.startswith("seg_"))
    return [len(list(p.glob("*.png"))) for p in segments if p.is_dir()]


@pytest.mark.parametrize(
    ("signals", "status", "how"),
    [
        ((signal.SIGTERM, signal.SIGTERM), 143, "SIGTERM"),
        # The first stops after the unit, which a main thread held can't do; the second is the
        # stop at once; the third is asked again.
        ((signal.SIGINT, signal.SIGINT, signal.SIGINT), 130, "Ctrl-C"),
    ],
)
@pytest.mark.parametrize("form", ["gbrp16le", "png"])
@SIGNALS
def test_a_stop_asked_again_ends_a_held_main_thread_from_another_thread(
    job: Path, signals: tuple[int, ...], status: int, how: str, form: str
) -> None:
    found, calls, text = upscale(
        *(job, "out", "decode 0", signals), mode="held", within=ENDS_WITHIN, form=form
    )
    assert found == status, text
    assert re.search(ASKED_AGAIN.format(how=re.escape(how), spoken=SPOKEN), text, re.M), text
    # Said once, and the process ended: no traceback, no unwinding line of the main thread.
    assert text.count("stopped at once") == 1, text
    assert calls == UNINTERRUPTED[:5]
    assert progress(job) == ([False, False], [1, 1, 0])
    # The same command, as if never interrupted: the windows kept, the decode made again, the
    # partial segment (the file or the directory of PNGs) left by the killed process taken away.
    if form == "png":
        status, calls, text = upscale(job, "out", form=form)
        assert status == 0, text
        assert calls == ["decode 0", "decode 3", *UNINTERRUPTED[6:]]
        assert progress(job)[0] == [True, True]
        assert png_segments(job) == [4, 21]
        assert [p.name for p in (job / "out").iterdir() if "partial" in p.name] == []
    else:
        resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


# Windows' twins of the stops above, natively: the same run (DRIVER) in a console of its own,
# hidden, where a helper sends the console's events as keys do (GenerateConsoleCtrlEvent to every
# process of the console: C for Ctrl-C, B for Ctrl-Break) from inside the step `slow`, 0.3 s
# apart, and kills it `within` seconds after the last if it has not ended. The helper ignores
# both events; its status and the run's stderr come back through files.
CONSOLE_HELPER = r"""
import ctypes, signal, subprocess, sys, threading, time
out, slow, events, within = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
command = sys.argv[sys.argv.index("--") + 1:]
kernel32 = ctypes.WinDLL("kernel32")
# Ctrl-C as a user's console has it, whatever this process inherited (a process started in a
# group of its own has it disabled, its children too), then ignored here alone, by Python.
kernel32.SetConsoleCtrlHandler(None, False)
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGBREAK, signal.SIG_IGN)
timer = None
with open(out + ".err", "w") as err:
    process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
    for line in process.stderr:
        err.write(line)
        err.flush()
        if line.startswith(f"IN {slow}") and events:
            for event in events:
                kernel32.GenerateConsoleCtrlEvent(0 if event == "C" else 1, 0)
                time.sleep(0.3)
            events = ""
            timer = threading.Timer(within, lambda: (err.write("KILLED\n"), process.kill()))
            timer.daemon = True
            timer.start()
    status = process.wait()
    if timer is not None:
        timer.cancel()
with open(out + ".status", "w") as done:
    done.write(str(status))
"""


def upscale_on_windows(
    directory: Path, output: str, slow: str, events: str, mode: str = "", within: float = 30.0
) -> tuple[int, list[str], str]:
    """upscale's twin on Windows: the run's status, the steps it called, its stderr."""
    assert sys.platform == "win32"  # for the type checker: the callers skip elsewhere
    helper = directory / "helper.py"
    helper.write_text(CONSOLE_HELPER)
    out = directory / "helper"
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = 0  # SW_HIDE: no window on the desktop
    subprocess.run(
        [
            *(sys.executable, str(helper), str(out), slow, events, str(within), "--"),
            *(sys.executable, "-c", DRIVER, str(TESTS), slow),
            *("in.mkv", "-o", output, "--model-dir", ".", "--dit-model", "w.safetensors"),
            *("--vae-model", "w.safetensors", "--resolution", "96", "--seed", "42"),
            *("--cuts", "cuts.txt", "--window", "5", "--min-segment", "0.12"),
            *("--color-correction", "none", "--format", "gbrp16le"),
        ],
        cwd=directory,
        env={**os.environ, "STOP_MODE": mode},
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=info,
        timeout=600,
        check=True,
    )
    text = (directory / "helper.err").read_text()
    if "KILLED" in text:
        pytest.fail(f"the process was still running {within} s after the last event:\n{text}")
    calls = [
        line.split(" ", 1)[1].strip() for line in text.splitlines() if line.startswith("CALL ")
    ]
    return int((directory / "helper.status").read_text()), calls, text


on_windows = pytest.mark.skipif(sys.platform != "win32", reason="a console's events are Windows'")


@on_windows
@pytest.mark.parametrize(
    ("events", "status", "said"),
    [("CC", 130, "stopped at once (Ctrl-C)"), ("B", 143, "stopped at once (Ctrl-Break)")],
)
def test_on_windows_stopped_at_once(job: Path, events: str, status: int, said: str) -> None:
    found, calls, text = upscale_on_windows(job, "out", "decode 0", events)
    assert found == status, text
    assert re.search(rf"^\d\d:\d\d:\d\d .*{re.escape(said)}$", text, re.MULTILINE), text
    assert calls == UNINTERRUPTED[:5]
    # The segment being written is gone, partial file and all (its ffmpeg got Ctrl-Break too);
    # the windows are kept.
    assert progress(job) == ([False, False], [1, 1, 0])
    assert sorted(p.name for p in (job / "out").iterdir()) == [
        "frame_index.bin",
        "manifest.json",
        "resume",
    ]
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


@on_windows
@pytest.mark.parametrize(
    ("events", "status", "said"),
    [("CC", 130, "stopped at once (Ctrl-C)"), ("B", 143, "stopped at once (Ctrl-Break)")],
)
def test_on_windows_a_stop_at_once_python_swallowed_in_a_finalizer_still_stops_the_run(
    job: Path, events: str, status: int, said: str
) -> None:
    # test_a_stop_at_once_python_swallowed_in_a_finalizer_still_stops_the_run's twin.
    found, calls, text = upscale_on_windows(job, "out", "decode 0", events, mode="swallowed")
    assert found == status, text
    assert re.search(rf"^\d\d:\d\d:\d\d .*{re.escape(said)}$", text, re.MULTILINE), text
    assert "Exception ignored" not in text, text
    assert calls == UNINTERRUPTED[:5]
    assert progress(job) == ([False, False], [1, 1, 0])
    assert sorted(p.name for p in (job / "out").iterdir()) == [
        "frame_index.bin",
        "manifest.json",
        "resume",
    ]
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


# The console's close (stop.Closing): the helper starts the run with its stderr in a file of its
# own, since the helper ends with the console as it closes; once the slow step begins it says the
# console's window and the interpreter's pid, and the test closes the window as a user's click
# does.
CLOSE_HELPER = r"""
import ctypes, subprocess, sys, time
out, slow = sys.argv[1], sys.argv[2]
command = sys.argv[sys.argv.index("--") + 1:]
kernel32 = ctypes.WinDLL("kernel32")
kernel32.GetConsoleWindow.restype = ctypes.c_void_p
with open(out + ".err", "w") as err:
    process = subprocess.Popen(command, stderr=err)
while f"IN {slow}" not in open(out + ".err").read() and process.poll() is None:
    time.sleep(0.05)
# The interpreter itself: sys.executable may be a venv's launcher, whose child it is, and which
# ends on the close with Windows' status, whatever its child's.
class Entry(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("usage", ctypes.c_uint32), ("pid", ctypes.c_uint32),
        ("heap", ctypes.c_size_t), ("module", ctypes.c_uint32), ("threads", ctypes.c_uint32),
        ("parent", ctypes.c_uint32), ("base", ctypes.c_long), ("flags", ctypes.c_uint32),
        ("exe", ctypes.c_wchar * 260),
    ]
kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
snapshot = kernel32.CreateToolhelp32Snapshot(2, 0)
entry, children = Entry(size=ctypes.sizeof(Entry)), {}
found = kernel32.Process32FirstW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
while found:
    children.setdefault(entry.parent, []).append((entry.pid, entry.exe.lower()))
    found = kernel32.Process32NextW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
kernel32.CloseHandle(ctypes.c_void_p(snapshot))
pid = process.pid
while [child for child, exe in children.get(pid, []) if exe == "python.exe"]:
    pid = [child for child, exe in children[pid] if exe == "python.exe"][0]
with open(out + ".close", "w") as said:
    said.write(f"{kernel32.GetConsoleWindow()} {pid}")
process.wait()
"""


@on_windows
def test_on_windows_the_consoles_close_stops_at_once_with_143(job: Path) -> None:
    # Windows ends a closed console's process 5 s after the close (5.00 to 5.01 s, measured
    # natively, 2026-11-09): the run is stopped at once within it, said as such, 143.
    assert sys.platform == "win32"  # for the type checker: the skip above says it
    helper, out = job / "helper.py", job / "helper"
    helper.write_text(CLOSE_HELPER)
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = 0  # SW_HIDE: no window on the desktop
    console = subprocess.Popen(
        [
            *(sys.executable, str(helper), str(out), "decode 0", "--"),
            *(sys.executable, "-c", DRIVER, str(TESTS), "decode 0"),
            *("in.mkv", "-o", "out", "--model-dir", ".", "--dit-model", "w.safetensors"),
            *("--vae-model", "w.safetensors", "--resolution", "96", "--seed", "42"),
            *("--cuts", "cuts.txt", "--window", "5", "--min-segment", "0.12"),
            *("--color-correction", "none", "--format", "gbrp16le"),
        ],
        cwd=job,
        env={**os.environ, "STOP_MODE": ""},
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=info,
    )
    said = job / "helper.close"
    # Its two words, not the file alone: the helper's open and its write are two steps, and the
    # file was read empty between them natively (fix-1225, 2026-12-25).
    until(lambda: len(said.read_text().split()) == 2 if said.exists() else False, 120.0)
    window, pid = (int(word) for word in said.read_text().split())
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, opened before the close: its status stays.
    process = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)
    assert process, ctypes.get_last_error()
    try:
        ctypes.WinDLL("user32").PostMessageW(ctypes.c_void_p(window), 0x0010, 0, 0)  # WM_CLOSE
        closed = time.monotonic()
        assert kernel32.WaitForSingleObject(ctypes.c_void_p(process), 30000) == 0
        took = time.monotonic() - closed
        status = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(ctypes.c_void_p(process), ctypes.byref(status))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(process))
    console.wait(timeout=30)
    text = (job / "helper.err").read_text()
    assert status.value == 143, (status.value, took, text)
    assert took < 5.0, (took, text)
    assert re.search(r"^\d\d:\d\d:\d\d .*stopped at once \(the console closed\)", text, re.M), text
    calls = [
        line.split(" ", 1)[1].strip() for line in text.splitlines() if line.startswith("CALL ")
    ]
    assert calls == UNINTERRUPTED[:5]
    assert progress(job) == ([False, False], [1, 1, 0])
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


# The console's close inside a finalizer, in a process of its own: stop.Closing and never_lost
# around a finalizer in Python that runs 10 s, its console closed as a user's click does once it
# runs, each step said in a file. In DRIVER's run the close came only once such a finalizer had
# ended (natively, 2026-12-25: its handler, a Python callback, ran after it, the stop 12 s after
# the close), so the race is held here, where it lands inside: on 28b19b0's stop.py the close's
# Terminated was swallowed there, the main thread went on, and Closing ended the process 2 s later
# from its own thread (the native run's main thread had met its ffmpeg ended first, and exit 1).
CLOSE_LOST = r"""
import ctypes, sys, time
out = open(sys.argv[1], "a")
sys.path.insert(0, sys.argv[2])
import stop

def say(line):
    out.write(line + "\n")
    out.flush()

kernel32 = ctypes.WinDLL("kernel32")
kernel32.GetConsoleWindow.restype = ctypes.c_void_p
handle = stop.Closing.handle

def handled(self, event):
    say(f"close {event}")
    return handle(self, event)

stop.Closing.handle = handled

class Swallowing:
    def __del__(self):
        say("IN")
        end = time.monotonic() + 10
        while time.monotonic() < end:
            time.sleep(0.02)
        say("finalizer ended")

closing = stop.Closing(
    lambda: say("finish"), leave=lambda status: say(f"leave {status}"), hold=lambda: time.sleep(30)
)
say(f"window {kernel32.GetConsoleWindow()}")
with closing, stop.never_lost():
    try:
        swallowing = Swallowing()
        del swallowing
        say("after the finalizer")
        end = time.monotonic() + 5
        while time.monotonic() < end:
            time.sleep(0.02)
        say("not stopped")
    except stop.Terminated as error:
        say(f"raised {error.how}")
"""


@on_windows
def test_on_windows_the_consoles_close_python_swallowed_in_a_finalizer_is_raised_anew(
    tmp_path: Path,
) -> None:
    assert sys.platform == "win32"  # for the type checker: the skip above says it
    said = tmp_path / "said"
    said.write_text("")
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = 0  # SW_HIDE: no window on the desktop
    process = subprocess.Popen(
        [sys.executable, "-c", CLOSE_LOST, str(said), str(TESTS.parent)],
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=info,
    )
    try:
        until(lambda: "IN" in said.read_text().split("\n") or process.poll() is not None, 60.0)
        lines = said.read_text().splitlines()
        assert "IN" in lines, lines
        (window,) = [int(line.split()[1]) for line in lines if line.startswith("window ")]
        time.sleep(0.3)
        ctypes.WinDLL("user32").PostMessageW(ctypes.c_void_p(window), 0x0010, 0, 0)  # WM_CLOSE
        process.wait(timeout=30)
    finally:
        process.kill()
    lines = said.read_text().splitlines()
    # The close came inside the finalizer, which its Terminated ended, swallowed; raised anew once
    # out of it, and not by Closing's own ending 2 s later.
    assert lines[lines.index("IN") :] == [
        "IN",
        "close 2",
        "after the finalizer",
        "raised the console closed",
    ], lines


@on_windows
def test_on_windows_ctrl_c_once_finishes_the_unit(job: Path) -> None:
    # The run's children in groups of their own (media/ffmpeg.py, NEW_GROUP): the console's
    # Ctrl-C reaches seedvr2x alone, which finishes the decode it is in, then stops, 130.
    # Before them every ffmpeg got it too and ended, and the run stopped with exit 1 (impl-win-3).
    found, calls, text = upscale_on_windows(job, "out", "decode 0", "C")
    assert found == 130, text
    assert re.search(r"^\d\d:\d\d:\d\d stopping after ", text, re.MULTILINE), text
    assert "stopped after" in text and "ERROR" not in text, text
    assert calls == UNINTERRUPTED[:6]
    assert progress(job) == ([True, False], [1, 1, 0])
    resumed_as_uninterrupted(job, UNINTERRUPTED[6:])


@on_windows
@pytest.mark.parametrize(
    ("events", "status", "how"),
    # The first Ctrl-C stops after the unit, which a main thread held can't do; the second is
    # the stop at once; the third is asked again.
    [("BB", 143, "Ctrl-Break"), ("CCC", 130, "Ctrl-C")],
)
def test_on_windows_a_stop_asked_again_ends_a_held_main_thread_from_another_thread(
    job: Path, events: str, status: int, how: str
) -> None:
    found, calls, text = upscale_on_windows(job, "out", "decode 0", events, mode="held")
    assert found == status, text
    assert re.search(ASKED_AGAIN.format(how=re.escape(how), spoken=SPOKEN), text, re.M), text
    assert text.count("stopped at once") == 1, text
    assert calls == UNINTERRUPTED[:5]
    assert progress(job) == ([False, False], [1, 1, 0])
    resumed_as_uninterrupted(job, ["decode 0", "decode 3", *UNINTERRUPTED[6:]])


@SIGNALS
def test_one_signal_ends_nothing_of_a_held_main_thread(job: Path) -> None:
    # Python's handler can't run, so the one SIGTERM is unanswered, and a watcher that ended the
    # process on it would end it on a stop that only asked once.
    with pytest.raises(pytest.fail.Exception, match="still running"):
        upscale(*(job, "out", "decode 0", (signal.SIGTERM,)), mode="held", within=3)


@SIGNALS
def test_a_main_thread_held_in_one_call_gets_the_stalls_line(job: Path) -> None:
    found, _, text = upscale(
        *(job, "out", "decode 0", (signal.SIGTERM, signal.SIGTERM)),
        mode="held",
        within=ENDS_WITHIN,
        after="the main thread has been held in one call",
    )
    assert found == 143, text
    stall = re.search(
        r"^\d\d:\d\d:\d\d WARNING decode 0: the main thread has been held in one call for"
        rf" {SPOKEN}, at <string>:\d+ in held, the whole unit estimated at [\d.]+ s; no error has"
        r" been raised; (?:NVML [^;]+); seedvr2x goes on waiting: [^;]*;"
        r" if the main thread answers nothing, SIGTERM twice or Ctrl-C three times ends the"
        r" process from another thread; every thread's stack follows$",
        text,
        re.M,
    )
    assert stall is not None, text
    # The stacks follow the line, the main thread's in the call.
    assert text.index("Current thread 0x") > stall.end()
    assert re.search(ASKED_AGAIN.format(how="SIGTERM", spoken=SPOKEN), text, re.M), text
    # The stop's own line says it had been held, the stall's the main thread has been.
    assert text.count("the main thread has been held in one call for") == 1


@SIGNALS
def test_a_main_thread_in_a_wait_says_its_own_line_not_the_watchers(job: Path) -> None:
    # A wait on the GPU polls (waiting.wait) and says its own; its frame is the same at every
    # sample (the sleep), which the watcher must not take for a hold.
    found, _, text = upscale(
        *(job, "out", "decode 0", (signal.SIGTERM,)),
        mode="wait",
        within=ENDS_WITHIN,
        after="a wait on the GPU has lasted",
        delay=3.5,
    )
    assert found == 143, text
    assert "a wait on the GPU has lasted" in text
    assert "the main thread has been held" not in text


# The night's stall in a window (DESIGN.md, Allocator, "A stall at `deghost`, and the stop's
# cleaning", the RTX 5090 under WSL2, 2026-11-22): a window's wait in the DiT's poll never ends,
# past its bound; one SIGTERM, or Ctrl-C twice, ends it, and the way out through the windows'
# generator (shot_pass.sample_windows' `finally`, its RoPE tables) waits on no card that wait was
# abandoned on (model.unless_abandoned): the process ends with the stop's status, the job's files
# and its resume as for a stop at once in a decode. Before, that `finally` polled the card again
# and waited until a second stop. At deghost, a frame's window (run._sample_frames): shot 4's
# fifth frame of 21, its first four kept. Each frame a unit of its own, its decode too (the
# stand-in names a decode by its shot's first frame).
DEGHOST_UNINTERRUPTED = [
    *(["encode 0"] * 3 + ["window 0:0"] * 3 + ["encode 3", "window 3:0"]),
    *(["decode 0"] * 3 + ["decode 3"]),
    *(["encode 4"] * 21 + ["window 4:0"] * 21 + ["decode 4"] * 21),
]


@pytest.mark.parametrize(
    ("quality", "slow", "done", "windows", "resumed"),
    [
        ("standard", "window 4:1", UNINTERRUPTED[:9], [1, 1, 1], UNINTERRUPTED[8:]),
        (
            "deghost",
            "window 4:0#5",
            DEGHOST_UNINTERRUPTED[:38],
            [3, 1, 4],
            DEGHOST_UNINTERRUPTED[37:],
        ),
    ],
)
@pytest.mark.parametrize(
    ("signals", "status", "how"),
    [
        ((signal.SIGTERM,), 143, "SIGTERM"),
        ((signal.SIGINT, signal.SIGINT), 130, "Ctrl-C"),
    ],
)
@SIGNALS
def test_one_stop_ends_a_window_stalled_past_its_bound(
    job: Path,
    quality: str,
    slow: str,
    done: list[str],
    windows: list[int],
    resumed: list[str],
    signals: tuple[int, ...],
    status: int,
    how: str,
) -> None:
    mode = "frame-stall" if quality == "deghost" else "window-stall"
    found, calls, text = upscale(
        *(job, "out", slow, signals),
        mode=mode,
        within=ENDS_WITHIN,
        after="a wait on the GPU has lasted",
        quality=quality,
    )
    assert found == status, text
    assert re.search(
        rf"stopped at once \({re.escape(how)}\), {SPOKEN} into a wait on the GPU; the process"
        r" ends without waiting for it$",
        text,
        re.MULTILINE,
    ), text
    # Nothing on the way out polled the card the stall had left.
    assert "POLL" not in text, text
    assert calls == done
    # The first segment's shots decoded, its file finished; the stalled window not kept.
    assert progress(job) == ([True, False], windows)
    assert sorted(p.name for p in (job / "out").iterdir()) == [
        "checksums",
        "frame_index.bin",
        "manifest.json",
        "resume",
        "seg_000000.mkv",
    ]
    resumed_as_uninterrupted(job, resumed, quality)


class Leaving:
    """A Watch's leave, recording the statuses instead of ending the test's process."""

    def __init__(self) -> None:
        self.statuses: list[int] = []
        self.finished = 0

    def leave(self, status: int) -> None:
        self.statuses.append(status)

    def finish(self) -> None:
        self.finished += 1


def until(condition: Callable[[], bool], seconds: float = 10.0) -> None:
    """Wait for a thread's work, polled; the failure says so."""
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "the watcher did not get there"
        time.sleep(0.01)


@pytest.fixture
def leaving() -> Leaving:
    return Leaving()


def test_the_watcher_ends_a_stop_at_once_asked_again(
    leaving: Leaving, caplog: pytest.LogCaptureFixture
) -> None:
    with Watch(leaving.finish, "the way out", leave=leaving.leave) as watch:
        assert watch.active
        watch.put(bytes([signal.SIGTERM]))
        # Unanswered, one stop at once ends nothing.
        until(lambda: watch._pending == [signal.SIGTERM])  # pyright: ignore[reportPrivateUsage]
        assert leaving.statuses == []
        watch.put(bytes([signal.SIGTERM]))
        until(lambda: leaving.statuses != [])
    assert leaving.statuses == [143]
    assert leaving.finished == 1
    assert "stopped at once (SIGTERM), asked again before the main thread answered" in caplog.text


def test_an_answer_clears_what_it_follows(leaving: Leaving) -> None:
    # The handler's byte is in the pipe's own order with the signals, so a stop answered before
    # the watcher read it, or after, is the same: the next is a first.
    with Watch(leaving.finish, leave=leaving.leave) as watch:
        for _ in range(3):
            watch.put(bytes([signal.SIGTERM, stop_module.ACK]))
        watch.put(bytes([signal.SIGTERM]))
        until(lambda: watch._pending == [signal.SIGTERM])  # pyright: ignore[reportPrivateUsage]
        assert leaving.statuses == []


def test_ctrl_c_is_a_stop_at_once_when_asked_after_a_first_or_with_no_stop(
    leaving: Leaving,
) -> None:
    with Watch(leaving.finish, leave=leaving.leave) as watch:
        # No Stop in force: Python's KeyboardInterrupt, a stop at once; the second ends it.
        watch.put(bytes([signal.SIGINT]))
        until(lambda: watch._hard)  # pyright: ignore[reportPrivateUsage]
        assert leaving.statuses == []
        watch.put(bytes([signal.SIGINT]))
        until(lambda: leaving.statuses != [])
    assert leaving.statuses == [130]
    # A Stop in force and not asked: the first only stops after the unit, the second is the stop
    # at once, the third is asked again.
    other = Leaving()
    with Stop(), Watch(other.finish, leave=other.leave) as watch:
        watch.put(bytes([signal.SIGINT]))
        until(lambda: watch._pending == [signal.SIGINT])  # pyright: ignore[reportPrivateUsage]
        assert not watch._hard  # pyright: ignore[reportPrivateUsage]
        watch.put(bytes([signal.SIGINT]))
        until(lambda: watch._hard)  # pyright: ignore[reportPrivateUsage]
        assert other.statuses == []
        watch.put(bytes([signal.SIGINT]))
        until(lambda: other.statuses != [])
    assert other.statuses == [130]


@pytest.mark.skipif(
    SIGINT_IGNORED, reason="SIGINT ignored as pytest started (a job started with &): no Ctrl-C"
)
@SIGNALS
def test_signals_a_responsive_main_thread_answers_are_never_asked_again(leaving: Leaving) -> None:
    before = signal.getsignal(signal.SIGINT)
    assert before is signal.default_int_handler
    with Watch(leaving.finish, leave=leaving.leave) as watch:
        # Python's own Ctrl-C handler is wrapped so that it answers too.
        assert signal.getsignal(signal.SIGINT) is stop_module.interrupted
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
        with Stop() as stop:
            with pytest.raises(Terminated):
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(5)
            os.kill(os.getpid(), signal.SIGINT)
            assert stop.asked
            with pytest.raises(KeyboardInterrupt):
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(5)
        with terminable(), pytest.raises(Terminated):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
        # Seven signals, each answered; the watcher has read them all once a later byte it is
        # given comes back as the state it leaves.
        watch.put(bytes([signal.SIGTERM]))
        until(lambda: watch._pending == [signal.SIGTERM])  # pyright: ignore[reportPrivateUsage]
        assert leaving.statuses == []
    assert signal.getsignal(signal.SIGINT) is before


def test_the_process_is_ended_once_by_whoever_asks_first(leaving: Leaving) -> None:
    with Watch(leaving.finish, leave=leaving.leave) as watch:
        stop_module.ending()  # the main thread is ending the process: main._end
        watch.put(bytes([signal.SIGTERM, signal.SIGTERM, signal.SIGTERM]))
        until(lambda: watch._hard)  # pyright: ignore[reportPrivateUsage]
        time.sleep(0.2)
        assert leaving.statuses == []
        assert leaving.finished == 0
    # The watcher ends the process first: main._end waits for its exit (a leave that has not
    # returned yet, as os._exit does not).
    exit_now = threading.Event()
    other = Leaving()

    def slow_leave(status: int) -> None:
        other.leave(status)
        exit_now.wait(10)

    with Watch(other.finish, leave=slow_leave) as watch:
        watch.put(bytes([signal.SIGTERM, signal.SIGTERM]))
        until(lambda: other.statuses != [])
        waits = threading.Thread(target=stop_module.ending, daemon=True)
        waits.start()
        waits.join(0.3)
        assert waits.is_alive()
        assert other.finished == 1
        exit_now.set()
        # The fake leave returns, the watcher stands down: the test's exit must not wait.
        until(lambda: stop_module._ender is None)  # pyright: ignore[reportPrivateUsage]


class Swallowing:
    """A finalizer in Python (a __del__, as subprocess's Handle.Close on Windows) in which a
    signal's handler runs: the exception it raises there ends the finalizer alone, and Python
    swallows it (sys.unraisablehook)."""

    def __init__(self, number: int = signal.SIGTERM) -> None:
        self.number = number

    def __del__(self) -> None:
        # The handler runs as raise_signal returns (PyErr_CheckSignals), inside this call.
        signal.raise_signal(self.number)
        time.sleep(5)


def swallowed(number: int = signal.SIGTERM) -> None:
    """A stop at once's signal handled inside a finalizer, its exception swallowed."""
    swallowing = Swallowing(number)
    del swallowing


def hold_in_c(seconds: float) -> None:
    """The main thread held in one call in C for `seconds`, where a signal's byte reaches the
    wakeup descriptor and its Python handler runs only once the call returns: the interpreter's
    own lock acquired twice, the second with a timeout, retried on EINTR (intr_flag 0)."""
    library = (
        ctypes.CDLL(None) if os.name == "posix" else ctypes.CDLL("python", handle=sys.dllhandle)
    )
    library.PyThread_allocate_lock.restype = ctypes.c_void_p
    library.PyThread_acquire_lock_timed.argtypes = [
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_int,
    ]
    lock = library.PyThread_allocate_lock()
    library.PyThread_acquire_lock_timed(lock, -1, 0)
    library.PyThread_acquire_lock_timed(lock, int(seconds * 1e6), 0)


def test_a_stop_python_swallowed_is_sent_again_and_unanswered_for_the_watcher(
    leaving: Leaving, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The handler wrote its ACK, then its exception was swallowed: it answered nothing. The
    # signal sent again (stop._again) puts its byte back unanswered, so that a stop asked again
    # while the main thread is held in C ends the process from the watcher, as for any stop at
    # once unanswered. The sending is held back until the main thread is in its call.
    in_the_call = threading.Event()
    send_again = stop_module._again  # pyright: ignore[reportPrivateUsage]

    def again_once_held(number: int, error: BaseException) -> None:
        in_the_call.wait(10)
        time.sleep(0.3)
        send_again(number, error)

    monkeypatch.setattr(stop_module, "_again", again_once_held)
    with Watch(leaving.finish, leave=leaving.leave) as watch, Stop(), stop_module.never_lost():

        def asked_again() -> None:
            until(lambda: watch._pending == [signal.SIGTERM])  # pyright: ignore[reportPrivateUsage]
            watch.put(bytes([signal.SIGTERM]))

        helper = threading.Thread(target=asked_again, daemon=True)
        helper.start()
        with pytest.raises(Terminated):
            swallowed()
            lost = stop_module._lost  # pyright: ignore[reportPrivateUsage]
            assert lost is not None and lost[0] == signal.SIGTERM
            in_the_call.set()
            hold_in_c(5)
            # The signal sent again, handled once the call returned.
            time.sleep(5)
        helper.join(10)
    assert leaving.statuses == [143]


def test_a_stop_handled_inside_the_hook_is_lost_there_and_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A signal handled while the hook runs (here, inside the hook before it, which takes the
    # other unraisable exceptions): its exception would be swallowed there with nothing to see
    # it, so it is not raised but lost at once, and sent again once the hook has returned.
    seen: list[object] = []

    def before(unraisable: Any) -> None:
        seen.append(unraisable.exc_value)
        frame = sys._getframe()  # pyright: ignore[reportPrivateUsage]
        stop_module._at_once(signal.SIGTERM, Terminated("SIGTERM"), frame)  # pyright: ignore[reportPrivateUsage]
        seen.append(stop_module._lost)  # pyright: ignore[reportPrivateUsage]

    other = ValueError("another finalizer's")
    with Stop(), stop_module.never_lost():
        monkeypatch.setattr(stop_module, "_hook_before", before)
        with pytest.raises(Terminated):
            sys.unraisablehook(SimpleNamespace(exc_value=other, object=None))  # pyright: ignore[reportArgumentType]
            time.sleep(5)
    assert seen[0] is other
    lost = seen[1]
    assert isinstance(lost, tuple) and lost[0] == signal.SIGTERM  # pyright: ignore[reportUnknownMemberType]


def test_main_s_end_raises_a_stop_still_lost_in_place_of_how_the_run_ended(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Nothing raised the lost stop anew (its signal not sent again here): main's end (_unlost)
    # raises it in place of the run's status or error, the error said at debug.
    monkeypatch.setattr(stop_module, "_again", lambda number, error: None)

    def finished() -> int:
        swallowed()
        return 0

    def failed() -> int:
        swallowed()
        raise ValueError("the run's own error")

    caplog.set_level(logging.DEBUG, logger="cli.stop")
    with stop_module.never_lost(), terminable():
        with pytest.raises(Terminated):
            cli._unlost(finished)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(Terminated) as raised:
            cli._unlost(failed)  # pyright: ignore[reportPrivateUsage]
        assert isinstance(raised.value.__context__, ValueError)
        assert "the run's error after a stop at once was lost" in caplog.text
        assert "was swallowed by Python" in caplog.text
        # None lost: the status as it was.
        assert cli._unlost(lambda: 7) == 7  # pyright: ignore[reportPrivateUsage]
    assert sys.unraisablehook is not stop_module._swallowed  # pyright: ignore[reportPrivateUsage]


class CleanupRaising:
    """A finalizer whose cleanup raises as the stop unwinds it: Python swallows the cleanup's
    error, the stop its context."""

    def __del__(self) -> None:
        try:
            signal.raise_signal(signal.SIGTERM)
            time.sleep(5)
        finally:
            raise OSError("cleanup failed")


def test_a_stop_swallowed_as_the_context_of_a_finalizer_s_own_error_is_still_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The review of 72d4457 (2026-12-25): the hook knew the stop only as the error swallowed
    # itself, and this one went to Python's hook as an ordinary error, the stop lost. The
    # cleanup's error is still said, by the hook before.
    said: list[BaseException] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: said.append(unraisable.exc_value))
    with Stop(), stop_module.never_lost():
        with pytest.raises(Terminated):
            held = CleanupRaising()
            del held
            time.sleep(5)
    assert [type(error) for error in said] == [OSError]
    assert isinstance(said[0].__context__, Terminated)


@pytest.fixture
def held_back(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """The signal of a lost stop sent again only once the Event given is set."""
    go = threading.Event()
    send_again = stop_module._again  # pyright: ignore[reportPrivateUsage]

    def again_later(number: int, error: BaseException) -> None:
        go.wait(10)
        send_again(number, error)

    monkeypatch.setattr(stop_module, "_again", again_later)
    return go


def test_a_lost_second_ctrl_c_is_no_first_one_for_a_stop_entered_since(
    held_back: threading.Event,
) -> None:
    # Ctrl-C lost under Python's own handler (Watch's `interrupted`), then a Stop entered before
    # its signal came again: the Stop took it for a first Ctrl-C, "stopping after", and the unit
    # ran to its end (the review of 72d4457). The lost stop is raised as the Stop is entered.
    previous = signal.signal(signal.SIGINT, stop_module.interrupted)
    stop = Stop()
    try:
        with stop_module.never_lost():
            swallowed(signal.SIGINT)
            with pytest.raises(KeyboardInterrupt), stop:
                held_back.set()
                time.sleep(5)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert not stop.asked


def test_a_lost_ctrl_c_is_raised_as_asked_by_whichever_handler_takes_a_signal(
    held_back: threading.Event,
) -> None:
    # A lost KeyboardInterrupt and a Stop in force not asked: the next Ctrl-C is the stop lost,
    # not a first one.
    with stop_module.never_lost(), Stop() as stop:
        lost = KeyboardInterrupt()
        stop_module._lost = (signal.SIGINT, lost)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(KeyboardInterrupt) as raised:
            stop._handle(signal.SIGINT, None)  # pyright: ignore[reportPrivateUsage]
        assert raised.value is lost and not stop.asked


def test_a_lost_sigterm_is_raised_as_terminable_gives_its_handler_back(
    held_back: threading.Event,
) -> None:
    # SIGTERM lost inside terminable (the download), its handler then given back, Python's
    # default: the signal can't be sent again, and the stop waited for main's end (the review of
    # 72d4457). It is raised as terminable ends.
    with stop_module.never_lost():
        with pytest.raises(Terminated), terminable():
            swallowed(signal.SIGTERM)
        held_back.set()
        time.sleep(0.3)


@SIGNALS
def test_a_signal_sent_again_lands_before_main_s_end_raises_the_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The sending held between its checks and its pthread_kill (the review of 72d4457's window,
    # made wide): main's end (again) waits for it, and the stop is raised once, by its handler,
    # never again after the run.
    inside, go = threading.Event(), threading.Event()
    kill = posix_signal.pthread_kill

    def held_kill(thread: int, number: int) -> None:
        inside.set()
        go.wait(10)
        kill(thread, number)

    monkeypatch.setattr(posix_signal, "pthread_kill", held_kill)
    with terminable():
        with stop_module.never_lost():
            swallowed(signal.SIGTERM)
            assert inside.wait(10)
            threading.Timer(0.3, go.set).start()
            with pytest.raises(Terminated):
                stop_module.again()
        # A signal sent after the stop was raised would raise it again here.
        time.sleep(1)


def test_a_signal_sent_again_after_its_stop_was_raised_is_answered_and_raises_nothing() -> None:
    # Windows' sending gives up after RESEND_WAIT, the main thread's acquire not known to run
    # handlers there: a boundary that raised the stop meanwhile leaves its signal to be absorbed.
    with stop_module.never_lost(), terminable():
        stop_module._sent = threading.Event()  # pyright: ignore[reportPrivateUsage]
        stop_module._lost = (signal.SIGTERM, Terminated())  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(Terminated):
            stop_module.again()
        stop_module._terminated(signal.SIGTERM, None)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(Terminated):
            stop_module._terminated(signal.SIGTERM, None)  # pyright: ignore[reportPrivateUsage]


# A stop lost where the handler in force is not seedvr2x's (Python's default_int_handler, or a
# caller's), as in an in-process main(argv), which has no Watch, or with Watch inactive
# (WATCHED off): its signal is not sent again, so that nothing waits for a handler that would never
# take it (the review of d340a55: never_lost's exit waited on the sending for ever), and main's
# end raises it. In a process of its own, so that a hang fails the test and not the suite.
NOT_OURS = r"""
import signal, sys, time
sys.path.insert(0, sys.argv[1])
import stop

stop.WATCHED = False
if sys.argv[2] == "caller":
    signal.signal(signal.SIGINT, lambda number, frame: print("the caller's handler", flush=True))
else:
    signal.signal(signal.SIGINT, signal.default_int_handler)

class Swallowing:
    def __del__(self):
        if sys.argv[2] == "caller":
            # A KeyboardInterrupt of Python's own, raised before the caller's handler came.
            raise KeyboardInterrupt
        signal.raise_signal(signal.SIGINT)

with stop.Watch(lambda: None), stop.never_lost():
    try:
        swallowing = Swallowing()
        del swallowing
        time.sleep(1)
        print("not sent again", flush=True)
        stop.again()
    except KeyboardInterrupt:
        print("KeyboardInterrupt", flush=True)
print("left", flush=True)
"""


@pytest.mark.parametrize("handler", ["default", "caller"])
def test_a_stop_lost_under_a_handler_not_seedvr2x_s_is_raised_at_main_s_end_and_never_hangs(
    tmp_path: Path, handler: str
) -> None:
    done = subprocess.run(
        [sys.executable, "-c", NOT_OURS, str(TESTS.parent), handler],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=tmp_path,
    )
    # The KeyboardInterrupt swallowed is the stop, raised at main's end; the caller's handler
    # never given the signal.
    assert done.stdout.splitlines() == ["not sent again", "KeyboardInterrupt", "left"], done
    assert done.returncode == 0, done


class Failing:
    """A finalizer unrelated to the stop that fails."""

    def __del__(self) -> None:
        raise ValueError("unrelated")


def test_a_finalizer_that_fails_as_a_stop_unwinds_leaves_the_stop_to_propagate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its error has the propagating stop as context: taken for lost and sent again, the stop was
    # raised anew inside the finally, its cleanup cut short (the review of d340a55).
    said: list[BaseException] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: said.append(unraisable.exc_value))
    steps: list[int] = []
    with stop_module.never_lost():
        with pytest.raises(Terminated), Stop():
            try:
                signal.raise_signal(signal.SIGTERM)
                time.sleep(5)
            finally:
                failing = Failing()
                del failing
                for step in range(5):
                    steps.append(step)
                    time.sleep(0.05)
        time.sleep(0.3)
    assert steps == [0, 1, 2, 3, 4]
    assert [type(error) for error in said] == [ValueError]


@SIGNALS
def test_a_stop_s_handlers_are_given_back_when_its_end_raises_the_lost_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The sending held between its checks and its pthread_kill while the Stop ends: the stop is
    # raised in the Stop's end's acquire, and the handlers are put back all the same (the review
    # of d340a55).
    inside, go = threading.Event(), threading.Event()
    kill = posix_signal.pthread_kill

    def held_kill(thread: int, number: int) -> None:
        inside.set()
        go.wait(10)
        kill(thread, number)

    monkeypatch.setattr(posix_signal, "pthread_kill", held_kill)
    before = signal.getsignal(signal.SIGTERM)
    with stop_module.never_lost():
        with pytest.raises(Terminated), Stop():
            swallowed(signal.SIGTERM)
            assert inside.wait(10)
            threading.Timer(0.3, go.set).start()
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_signal_sent_again_still_pending_as_never_lost_ends_raises_nothing() -> None:
    # Sent, not yet taken, its stop lost as never_lost ends (main's end said it): its handler,
    # when it runs, answers and raises nothing a second time.
    with terminable():
        with stop_module.never_lost():
            stop_module._sent = threading.Event()  # pyright: ignore[reportPrivateUsage]
            stop_module._lost = (signal.SIGTERM, Terminated())  # pyright: ignore[reportPrivateUsage]
        stop_module._terminated(signal.SIGTERM, None)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(Terminated):
            stop_module._terminated(signal.SIGTERM, None)  # pyright: ignore[reportPrivateUsage]


def test_no_watcher_where_the_platform_has_none(
    monkeypatch: pytest.MonkeyPatch, leaving: Leaving
) -> None:
    monkeypatch.setattr(stop_module, "WATCHED", False)
    threads = {thread.name for thread in threading.enumerate()}
    with Watch(leaving.finish, leave=leaving.leave) as watch:
        assert not watch.active
        assert watch.write == -1
        assert {thread.name for thread in threading.enumerate()} == threads
        # The process as it was: no wakeup descriptor given.
        assert signal.set_wakeup_fd(-1) == -1
        stop_module.answered()  # nothing to tell, nothing raised
    assert leaving.statuses == []


def test_the_wakeup_descriptor_and_the_thread_are_given_back(leaving: Leaving) -> None:
    with Watch(leaving.finish, leave=leaving.leave) as watch:
        assert watch.active
        assert signal.set_wakeup_fd(watch.write, warn_on_full_buffer=False) == watch.write
    assert signal.set_wakeup_fd(-1) == -1
    assert "stop-watch" not in {thread.name for thread in threading.enumerate()}
    assert stop_module._ack is None  # pyright: ignore[reportPrivateUsage]


def test_a_thread_held_in_one_call_is_said_once_per_hold(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sampler on a thread that waits on an event (one frame, one instruction): past its
    # unit's bound the line comes once, naming the frame; a thread inside a wait says none; a
    # thread that moves resets the hold, and the line comes again after the next.
    from seedvr2x import waiting

    monkeypatch.setattr(waiting, "FLOOR", 0.2)
    monkeypatch.setattr(waiting, "_stacks_written", True)  # no stacks into the test's stderr
    release, entered = threading.Event(), threading.Event()
    ident: list[int] = []

    def held_there() -> None:
        ident.append(threading.get_ident())
        waiting.unit("segment 2/5's decode", 0.01)
        entered.set()
        release.wait()
        waiting.clear()

    thread = threading.Thread(target=held_there)
    thread.start()
    entered.wait()
    caplog.set_level(logging.WARNING)
    leaving = Leaving()
    with Watch(leaving.finish, "the app's words", leave=leaving.leave, every=0.05, thread=ident[0]):
        until(lambda: "held in one call" in caplog.text)
        time.sleep(0.4)
        release.set()
    thread.join()
    lines = [r.getMessage() for r in caplog.records if "held in one call" in r.getMessage()]
    assert len(lines) == 1
    assert lines[0].startswith(
        "segment 2/5's decode: the main thread has been held in one call for"
    )
    # The innermost Python frame: the event's wait, where the thread's call is held.
    assert re.search(r", at threading\.py:\d+ in wait, the whole unit estimated at ", lines[0])
    assert lines[0].endswith("; the app's words")


def test_a_thread_in_a_wait_is_not_held(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from seedvr2x import waiting

    monkeypatch.setattr(waiting, "FLOOR", 0.05)

    done = threading.Event()
    ident: list[int] = []
    entered = threading.Event()

    def poll() -> None:
        ident.append(threading.get_ident())
        waiting.unit("a unit", 0.01)
        entered.set()
        waiting.wait(done.is_set, 0.01)
        waiting.clear()

    waiting_thread = threading.Thread(target=poll)
    waiting_thread.start()
    entered.wait()
    caplog.set_level(logging.WARNING)
    leaving = Leaving()
    with Watch(leaving.finish, leave=leaving.leave, every=0.02, thread=ident[0]):
        time.sleep(0.5)
        done.set()
    waiting_thread.join()
    assert "held in one call" not in caplog.text


AT = datetime(2026, 10, 10, 22, 0, tzinfo=UTC)


def test_late_is_now_plus_the_margin_times_the_estimate() -> None:
    # --until's rule (DESIGN.md, Pause and resume, Stopping): now plus 1.15 times the unit's
    # estimate passes the time.
    assert MARGIN == 1.15
    assert not late(AT, 99.9, AT + timedelta(seconds=115))
    assert late(AT, 100.1, AT + timedelta(seconds=115))
    # The estimate alone would fit.
    assert late(AT, 100.0, AT + timedelta(seconds=110))
    # Ending exactly at the time is not past it.
    assert not late(AT, 20.0, AT + timedelta(seconds=23))


def test_late_without_an_estimate_is_the_time_alone() -> None:
    assert not late(AT, None, AT)
    assert late(AT + timedelta(microseconds=1), None, AT)
    assert late(AT, 0.0, AT - timedelta(seconds=1))


def test_stopped_before_a_unit_that_would_end_late(monkeypatch: pytest.MonkeyPatch) -> None:
    at = AT
    monkeypatch.setattr(stop_module, "now", lambda: at)
    stop = Stop(AT + timedelta(seconds=115))
    stop.check(99.9)
    with pytest.raises(Deadline) as raised:
        stop.check(100.1, "shot 2/3's encode")
    assert (raised.value.unit, raised.value.cost) == ("shot 2/3's encode", 100.1)
    # A stop by the clock is a stop between two units, as a Ctrl-C's is: what catches one catches
    # the other.
    assert isinstance(raised.value, Stopped)
    # A unit nothing estimates is held to the time alone.
    stop.check()
    stop.check(None)
    at += timedelta(seconds=115)
    stop.check()
    at += timedelta(seconds=1)
    with pytest.raises(Deadline) as raised:
        stop.check()
    assert raised.value.cost is None and raised.value.unit == "the next unit"


def test_no_deadline_no_stop_by_the_clock() -> None:
    Stop().check(1e9)


def test_a_stop_asked_comes_before_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ctrl-C's stop is said as such, whatever the clock says of the next unit.
    monkeypatch.setattr(stop_module, "now", lambda: AT)
    with Stop(AT + timedelta(seconds=10)) as stop:
        # raise_signal, not os.kill: Windows' os.kill(pid, SIGINT) is TerminateProcess with
        # status 2, which ended the native suite's pytest (impl-win-4, 2026-11-09).
        signal.raise_signal(signal.SIGINT)
        with pytest.raises(Stopped) as raised:
            stop.check(100.0)
        assert not isinstance(raised.value, Deadline)


@pytest.fixture
def paris() -> Generator[None]:
    """The local zone set to Europe/Paris for a test, the process's given back."""
    if sys.platform == "win32":  # no time.tzset: its tests are posix_only.TZSET's
        yield
        return
    before = os.environ.get("TZ")
    os.environ["TZ"] = "Europe/Paris"
    posix_time.tzset()
    try:
        yield
    finally:
        if before is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = before
        posix_time.tzset()


def local(text: str) -> datetime:
    """An ISO time taken as the local zone's, aware."""
    return datetime.fromisoformat(text).astimezone()


@pytest.mark.usefixtures("paris")
@pytest.mark.parametrize(
    ("now", "until", "expected"),
    [
        # Later today.
        ("2026-10-10T22:30:00", "23:00", "2026-10-10T23:00:00+02:00"),
        # Past today: tomorrow's, midnight wrapped too.
        ("2026-10-10T22:30:00", "07:00", "2026-10-11T07:00:00+02:00"),
        ("2026-10-10T22:30:00", "7:05", "2026-10-11T07:05:00+02:00"),
        ("2026-12-31T23:59:00", "00:00", "2027-01-01T00:00:00+01:00"),
        # The minute the clock shows now is past too: the next time it shows it.
        ("2026-10-10T07:00:00", "07:00", "2026-10-11T07:00:00+02:00"),
        ("2026-10-10T07:00:30", "07:00", "2026-10-11T07:00:00+02:00"),
        ("2026-10-10T06:59:59", "07:00", "2026-10-10T07:00:00+02:00"),
        # The night the clocks go back (2026-10-25, 03:00 CEST is 02:00 CET): a night's run is
        # an hour longer, and 02:30 is shown twice: the first still to come.
        ("2026-10-24T22:00:00", "07:00", "2026-10-25T07:00:00+01:00"),
        ("2026-10-25T01:00:00", "02:30", "2026-10-25T02:30:00+02:00"),
        ("2026-10-25T02:45:00+02:00", "02:30", "2026-10-25T02:30:00+01:00"),
        ("2026-10-25T02:45:00+01:00", "02:30", "2026-10-26T02:30:00+01:00"),
        # The night they go forward (2027-03-28, 02:00 CET is 03:00 CEST): 02:30 isn't shown
        # that night, so it is the night after's.
        ("2027-03-27T22:00:00", "07:00", "2027-03-28T07:00:00+02:00"),
        ("2027-03-27T22:00:00", "02:30", "2027-03-29T02:30:00+02:00"),
        ("2027-03-27T22:00:00", "03:00", "2027-03-28T03:00:00+02:00"),
    ],
)
@TZSET
def test_deadline_is_the_next_time_shown(now: str, until: str, expected: str) -> None:
    found = deadline(datetime.strptime(until, "%H:%M").time(), local(now))
    assert found == datetime.fromisoformat(expected)
    # A full date in the local zone, as it is logged.
    assert found.isoformat() == expected


@pytest.mark.usefixtures("paris")
@TZSET
def test_deadline_from_another_zone() -> None:
    # now is an instant, whatever zone says it: 20:30 UTC is 22:30 in Paris.
    now = datetime(2026, 10, 10, 20, 30, tzinfo=UTC)
    found = deadline(datetime.strptime("23:00", "%H:%M").time(), now)
    assert found - now == timedelta(minutes=30)
    assert found.isoformat() == "2026-10-10T23:00:00+02:00"


def test_now_is_aware_and_local() -> None:
    assert stop_module.now().utcoffset() is not None


@pytest.mark.parametrize("mode", ["", "c-call"])
@SIGNALS
def test_sigusr1_prints_every_threads_stack(job: Path, mode: str) -> None:
    # SIGUSR1 (faulthandler, registered by main.command) inside a slow step, the main thread in
    # Python's sleep or in a C call: every thread's stack on stderr, the step's frame in the
    # main thread's, and the run going on to its end (DESIGN.md, Allocator, the hang of
    # 2026-11-06).
    status, calls, text = upscale(job, "out", "decode 0", (posix_signal.SIGUSR1,), mode)
    assert status == 0, text
    assert calls == UNINTERRUPTED
    assert re.search(r"^Current thread 0x[0-9a-f]+ \(most recent call first\):$", text, re.M)
    # The writer's stderr drain and the reader's threads run beside the main one.
    assert re.search(r"^Thread 0x[0-9a-f]+ \(most recent call first\):$", text, re.M)
    assert re.search(r"line \d+ in inside$", text, re.M)
    assert sorted(p.name for p in (job / "out").iterdir()) == [
        "checksums",
        "frame_index.bin",
        "manifest.json",
        "seg_000000.mkv",
        "seg_000001.mkv",
    ]
