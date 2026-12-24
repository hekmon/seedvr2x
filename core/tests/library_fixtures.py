"""The autouse fixtures the library's tests need, and the CLI's tests with them
(apps/seedvr2x/tests/conftest.py imports them from here: core/tests is on its pythonpath).

For every test: the GPU's driver is asked nothing unless the test is a GPU one.

seedvr2x asks the driver whether it gives memory the card doesn't have, where a run first takes
the GPU and where it can (seedvr2x/memory.py: behind WSL2's GPU device). A CPU test that runs the
command line that far on such a machine would ask the real card, which another process may be
using: for the tests not marked gpu, WSL2's device isn't there, nothing was found before, and
the allocator's setting a run leaves in the environment goes with the test. A test's child
process doesn't inherit this: one that runs the stand-in model has its own
(test_cli_run.stand_in_model), and no other gets as far as the GPU.

Where a run holds itself to the card, it reads the whole card's free memory through NVML
(memory._read), and a CPU test that stands in for such a driver would read the machine's
real card: for the tests not marked gpu the machine has no NVML, its library's name one that
no loader finds, so that such a test goes by its stand-in's figure, with the warning a machine
without NVML gets. tests/test_memory.py gives the reading a stand-in of its own.

What a test says it measured is in the wall clock's seconds by the ratio of the run's clock to the
wall's (clock.py): the machine's own would drift a long session's expectations (WSL2's
runs 10% away), so every test has a ratio of 1.0, frozen clocks, unless it sets another
(tests/test_clock.py)."""

import importlib.abc
import importlib.util
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import IO, Any

import pytest

from seedvr2x import clock, memory, peaks, picture, waiting
from seedvr2x.errors import Refusal, Setting


def cli_say(setting: Setting) -> str:
    """The command line's words for a setting: its option, "--" and the setting's name with its
    underscores as hyphens, then the value (apps/seedvr2x/planner.py, `option`, is the command
    line's own; this is the tests' copy, so that a library test holds a refusal's text as the
    command line says it without importing the command line)."""
    return "--" + setting.name.replace("_", "-") + (f" {setting.value}" if setting.value else "")


def cli_words(error: Refusal) -> str:
    """A refusal's message as the command line words it (Refusal.words with cli_say)."""
    return error.words(cli_say)


@pytest.fixture(autouse=True)
def no_driver_asked(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setattr(memory, "paravirtual", lambda: False)
        monkeypatch.setattr(memory, "NVML", "libnvidia-ml.so.none-in-a-cpu-test")
        monkeypatch.setattr(memory, "_torch_loaded", lambda: False)  # as a run's start finds it
        # A card no other program uses, whatever the machine's: NVML's library is none here, which
        # memory.share would take for a shared card (unread).
        monkeypatch.setattr(memory, "share", lambda index=0: memory.Share())
        # The stand-in's card is a CUDA device to the apps' first check, the card hidden or not
        # (memory.no_cuda_device; test_memory.py holds the real one).
        monkeypatch.setattr(memory, "no_cuda_device", lambda library=None: None)
        # Nor does its driver name it (memory.cuda_card): the apps' check of torch's build
        # against the card has no capability to judge, and asks nothing of torch's build, unless
        # a test gives one (test_memory.py holds the real one).
        monkeypatch.setattr(memory, "cuda_card", lambda library=None: None)
        for name in memory.VARIABLES:
            monkeypatch.delenv(name, raising=False)
    state = (("_spills", False), ("_native", False), ("_limit", None), ("_footing", None))
    held = (("_segments", False), ("_plan_s_limit", None), ("_base", None), ("_kept", None))
    shared = (("_planned", None), ("_left", memory.HELD_BACK), ("_shared", None))
    for name, value in (*state, *held, *shared):
        monkeypatch.setattr(memory, name, value)
    yield


@pytest.fixture(autouse=True)
def one_to_one_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clock, "pace", clock.Pace(lambda: 0.0, lambda: 0.0))


@pytest.fixture(autouse=True)
def no_card_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """No card marked failed or abandoned before a test (waiting.fail, waiting.abandoned): the
    marks are the process's, and a test that raises a CUDA error on purpose marks card 0, which
    the stand-ins' CPU device is (model.card_index), for every test after it. Nor any reason for
    an unread card said yet (memory._unread), said once a process at INFO."""
    monkeypatch.setattr(waiting, "_failed", {})
    monkeypatch.setattr(waiting, "_abandoned", set())
    monkeypatch.setattr(waiting, "_pending", {})
    monkeypatch.setattr(memory, "_unread_said", set())


class _Text(importlib.abc.SourceLoader):
    """A module's source held in memory, `origin` the name its code and tracebacks carry."""

    def __init__(self, source: str | bytes, origin: str) -> None:
        self.source = source.encode("utf-8") if isinstance(source, str) else source
        self.origin = origin

    def get_filename(self, fullname: str) -> str:
        return self.origin

    def get_data(self, path: str) -> bytes:
        return self.source


def module_from_source(
    name: str, source: str | bytes, origin: str, package: str | None = None
) -> ModuleType:
    """A module made from source text and run as an import runs a file (code read from git objects,
    a Dockerfile's command), registered in sys.modules under `name` first, as an import registers
    it (dataclasses look their module up there); `package` the one its relative imports resolve in.
    Not by exec, which ComfyUI's registry's scan of the repository refuses (comfy node validate:
    S102, "will soon be an error", registry-study, 2026-12-11)."""
    loader = _Text(source, origin)
    spec = importlib.util.spec_from_loader(name, loader, origin=origin)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    if package is not None:
        module.__package__ = package
    sys.modules[name] = module
    loader.exec_module(module)
    return module


# What the command line's startup check asks of the ffmpeg on PATH for any job
# (apps/seedvr2x/media/ffmpeg.py: FILTERS, ENCODERS, DECODERS, MUXERS, OPTIONS), the tests' copy,
# so that the library's tests against ffmpeg run on any build the command line accepts without
# importing the command line (tests/test_library.py's rule); the CLI's tests/test_ffmpeg_check.py
# holds it to the command line's own.
FFMPEG_FILTERS = (
    "zscale",
    "format",
    "scale",
    "setparams",
    "split",
    "select",
    "idet",
    "deband",
    "null",
)
FFMPEG_ENCODERS = ("ffv1", "rawvideo", "wrapped_avframe")
FFMPEG_DECODERS = ("ffv1", "rawvideo")
FFMPEG_MUXERS = ("framehash", "null", "rawvideo", "matroska")
FFMPEG_OPTIONS = (("setparams", "chroma_location", "7.1"),)


def _ffmpeg_lines(*options: str) -> list[list[str]]:
    """ffmpeg's answer to `options`, each line's fields; none where ffmpeg fails."""
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", *options], capture_output=True, text=True, check=False
    )
    return [] if result.returncode != 0 else [line.split() for line in result.stdout.splitlines()]


def ffmpeg_reason() -> str | None:
    """Why the library's tests against ffmpeg skip, None where ffmpeg and ffprobe are on PATH and
    ffmpeg lists everything the command line's check asks of it (`media.ffmpeg.check` for any job:
    its filters, encoders, decoders and muxers, and setparams' chroma_location, which came with
    ffmpeg 7.1), read as that check reads them: by ffmpeg's listings, never by its version string,
    which a build of ffmpeg's master gives as N-<commits>-g<hash>, no version at all (ffmpeg's
    master of 2026-12-23 skipped 42 of these tests, a version 7.1 or later having been asked)."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return "ffmpeg and ffprobe are not on PATH"

    def listed(option: str) -> set[str]:
        return {fields[1] for fields in _ffmpeg_lines(option) if len(fields) > 1}

    def options(name: str) -> set[str]:
        return {
            fields[0]
            for fields in _ffmpeg_lines("-h", f"filter={name}")
            if len(fields) > 1 and fields[1].startswith("<") and fields[1].endswith(">")
        }

    filters, encoders, decoders = listed("-filters"), listed("-encoders"), listed("-decoders")
    muxers = listed("-muxers")
    missing = [
        *(f"the {name} filter" for name in FFMPEG_FILTERS if name not in filters),
        *(
            f"the {option} option of its {name} filter (ffmpeg {since} and later have it)"
            for name, option, since in FFMPEG_OPTIONS
            if name in filters and option not in options(name)
        ),
        *(f"the {name} encoder" for name in FFMPEG_ENCODERS if name not in encoders),
        *(f"the {name} decoder" for name in FFMPEG_DECODERS if name not in decoders),
        *(f"the {name} muxer" for name in FFMPEG_MUXERS if name not in muxers),
    ]
    if missing:
        return f"the ffmpeg on PATH lacks {', '.join(missing)}: no build seedvr2x accepts"
    return None


# TorchCodec, the library's extra `files` (core/pyproject.toml): the command line's and the image
# server's environments have it; the floors' environment, at a torch its builds don't load under
# (0.16.0's CPU build under torch 2.10.0: "undefined symbol: torch_from_blob", 2026-12-14), and the
# nodes' install leave it out.
TORCHCODEC = importlib.util.find_spec("torchcodec") is not None
WITHOUT_TORCHCODEC = "TorchCodec is not installed (the library's extra `files`)"


@pytest.fixture(autouse=True)
def sixteen_bits_need_torchcodec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where TorchCodec is not installed, a 16-bit PNG's decode skips the test that reached it,
    saying so, rather than failing it as a damaged file (picture._decoded16 imports TorchCodec
    inside the function): its 16-bit cases are run wherever it is installed."""
    if not TORCHCODEC:

        def skipped(*args: Any, **kwargs: Any) -> Any:
            pytest.skip(WITHOUT_TORCHCODEC)

        monkeypatch.setattr(picture, "_decoded16", skipped)


@pytest.fixture
def plain_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The DiT's fit of the plain attention, before seedvr2x's lean one (patch of 2026-11-06):
    127.16 KiB a token and 2.726 MiB a window, FlashAttention 2's fit, which these runs
    measured (SDPA's plain fit was 4.69% more a token and 0.141 GiB; FlashAttention 2 went on
    2026-11-08 and the tests keep the figures of the run they held, SDPA's lean fit being the
    shipped one). For the tests that hold plans or peaks a run measured on the
    plain code (numz's recipes, the first matrices, the windowed shots): the planner's arithmetic
    is held to those runs at the fit of the code they ran, the lean fit to its own measures
    (LEAN_WINDOWS)."""
    for name in ("PER_TOKEN", "INT8_PER_TOKEN", "GGUF_PER_TOKEN"):
        monkeypatch.setattr(peaks, name, 127.16 * 1024)
    for name in ("PER_WINDOW", "INT8_PER_WINDOW", "GGUF_PER_WINDOW"):
        monkeypatch.setattr(peaks, name, 2.726 * 1024**2)
    monkeypatch.setattr(peaks, "DIT_ATTENTION", 0)


# The DiT's windows on the lean attention, each the allocated peak of one forward in bytes (the
# figures of research/docs/small-cards.md, The lean attention's peak, in bytes:
# hold_probe.py, an RTX 5090, 2026-11-06, one sampling step, the sharp 7B fp16), in
# seedvr2x's padding: the padded frame's rows (1104 for 1080p, 2192 for 4K), the window's
# latents, the DiT's blocks swapped, whether the VAE's weights were on the GPU (all were).
# FlashAttention 2 and SDPA peaked at the same figure at every one.
LEAN_WINDOWS: list[tuple[int, int, int, bool, int]] = [
    (1104, 1, 0, True, 17_677_632_986),
    (1104, 1, 36, True, 2_271_102_426),
    (1104, 3, 0, True, 18_700_522_394),
    (1104, 3, 36, True, 3_293_991_834),
    (1104, 5, 0, True, 19_739_284_754),
    (1104, 5, 36, True, 4_332_754_194),
    (1104, 7, 0, True, 20_808_704_114),
    (1104, 7, 36, True, 5_402_173_554),
    (1104, 9, 36, True, 6_441_170_634),
    (1104, 11, 36, True, 7_510_887_714),
    (1104, 13, 36, True, 8_518_121_154),
    (1104, 15, 36, True, 9_587_384_994),
    (1104, 17, 36, True, 10_594_619_154),
    (1104, 19, 36, True, 11_665_064_514),
    (2192, 1, 0, True, 19_214_845_794),
    (2192, 1, 36, True, 3_808_315_234),
    (2192, 2, 36, True, 5_974_921_634),
    (2192, 3, 36, True, 8_141_528_034),
    (2192, 4, 36, True, 10_308_134_434),
]


FSCTL_SET_SPARSE = 0x000900C4


# Each way a program turns TF32 on for CUDA's float32 matrix products in torch 2.12.1 to 2.14.1,
# through its public API (weights.TF32_SETTINGS), with what weights.tf32_set then reads: the
# legacy flag, the matrix products' precision at "high" and at "medium", the newer per-backend
# precision and the generic one; and a mix of the legacy and new APIs, the precision "high" then
# the per-backend one "none", where the legacy flag raises and the precision still reads "high".
TF32_WAYS: dict[str, tuple[Callable[[Any], object], tuple[str, str]]] = {
    "allow_tf32": (
        lambda torch: setattr(torch.backends.cuda.matmul, "allow_tf32", True),
        ("torch.backends.cuda.matmul.allow_tf32", "True"),
    ),
    "precision high": (
        lambda torch: torch.set_float32_matmul_precision("high"),
        ("torch.backends.cuda.matmul.allow_tf32", "True"),
    ),
    "precision medium": (
        lambda torch: torch.set_float32_matmul_precision("medium"),
        ("torch.backends.cuda.matmul.allow_tf32", "True"),
    ),
    "matmul fp32_precision": (
        lambda torch: setattr(torch.backends.cuda.matmul, "fp32_precision", "tf32"),
        ("torch.backends.cuda.matmul.fp32_precision", "'tf32'"),
    ),
    "generic fp32_precision": (
        lambda torch: setattr(torch.backends, "fp32_precision", "tf32"),
        ("torch.backends.cuda.matmul.fp32_precision", "'tf32'"),
    ),
    "mixed": (
        lambda torch: (
            torch.set_float32_matmul_precision("high"),
            setattr(torch.backends.cuda.matmul, "fp32_precision", "none"),
        ),
        ("torch.get_float32_matmul_precision()", "'high'"),
    ),
}


def tf32_readings() -> tuple[str, ...]:
    """torch's TF32 settings for CUDA's matrix products as each of its readings gives them, a
    reading torch refuses (a mix of the legacy and new APIs) as "raises"."""
    import torch

    matmul = torch.backends.cuda.matmul
    # The generic precision is a property of torch.backends' module class, which pyright can't see.
    backends: Any = torch.backends
    found: list[str] = []
    for read in (
        lambda: matmul.allow_tf32,
        torch.get_float32_matmul_precision,
        lambda: matmul.fp32_precision,
        lambda: backends.fp32_precision,
    ):
        try:
            found.append(repr(read()))
        except RuntimeError:
            found.append("raises")
    return tuple(found)


@contextmanager
def tf32_turned_on(way: str) -> Iterator[tuple[str, str]]:
    """TF32 turned on in this process by `way` (TF32_WAYS) for the block, what tf32_set reads
    given, and torch's settings put back after it exactly as found, the legacy precision first
    and then the newer ones (a write through the newer API alone leaves the legacy precision at
    "high"), each reading then held to what it gave before. Changes no CUDA state: the settings
    are torch's context's."""
    import torch

    before = tf32_readings()
    assert "raises" not in before, before
    matmul = torch.backends.cuda.matmul
    backends: Any = torch.backends
    saved = (torch.get_float32_matmul_precision(), backends.fp32_precision)
    saved_matmul = matmul.fp32_precision
    turn, reading = TF32_WAYS[way]
    try:
        turn(torch)
        yield reading
    finally:
        torch.set_float32_matmul_precision(saved[0])
        backends.fp32_precision = saved[1]
        matmul.fp32_precision = saved_matmul
        assert tf32_readings() == before


def _kernel32() -> Any:
    """kernel32, loaded where Windows has it (tests replace it)."""
    import ctypes

    return ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]


def sparse[F: IO[Any]](file: F) -> F:
    """The file, opened for writing and still empty, marked sparse on Windows: NTFS makes a file
    sparse only once marked so (FSCTL_SET_SPARSE, Microsoft's documentation of the control code),
    else a file extended by truncate or by a seek past its end is allocated and written in zeros
    (the library's native tests filled a 313 GB drive twice with 15.3 GiB of synthetic model
    files, impl-win-2, 2026-11-09). Marking is not enough: Python's truncate there is the C
    runtime's _chsize_s, which writes the zeros even in a sparse file (impl-win-4, 2026-11-09:
    truncate to 1 GiB 0.84 s and 1 GiB on the disk), so a file grows by `grow`. Nothing on other
    platforms, where ext4 and the rest do it unmarked. The bytes written are the same either
    way; only the allocation differs."""
    if sys.platform != "win32":
        return file
    import ctypes
    import msvcrt
    from ctypes import wintypes

    file.flush()
    handle = msvcrt.get_osfhandle(file.fileno())
    returned = wintypes.DWORD(0)
    control = _kernel32().DeviceIoControl
    control.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    control.restype = wintypes.BOOL
    if not control(handle, FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(returned), None):
        raise OSError(f"FSCTL_SET_SPARSE failed on {file.name!r}")
    return file


def grow[F: IO[Any]](file: F, size: int) -> F:
    """The open file, a sparse one (`sparse`) written from its start, grown to size bytes, its
    position kept. On Windows by a seek to size - 1 and one zero byte, which allocates nothing
    (impl-win-4, 2026-11-09: 0.000 s and 0.12 MiB on the disk for 1 GiB, where truncate wrote
    the whole of it); elsewhere by truncate, as before. The file must be shorter than size."""
    if sys.platform != "win32" or size <= 0:
        file.truncate(size)
        return file
    place = file.tell()
    file.seek(size - 1)
    file.write(b"\0")
    file.seek(place)
    return file
