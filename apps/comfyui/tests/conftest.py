"""The nodes' tests: the library's autouse fixtures (core/tests/library_fixtures.py, on this suite's
pythonpath), the stand-in models (core/tests/stand_ins.py), and the stand-in for ComfyUI's few
modules (tests/comfy_stand_in), reset for every test with the nodes' own state."""

import logging
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import comfy.model_management as management
import pytest
import server
from comfy.utils import ProgressBar
from comfyui import console, models, progress
from library_fixtures import no_card_failed, no_driver_asked, one_to_one_clock  # noqa: F401
from stand_ins import cpu_models  # noqa: F401
from standins import SUPPORTED, Lines, machine, not_a_status, on_the_cpu  # noqa: F401


@pytest.fixture(autouse=True)
def comfy_as_new() -> Iterator[server.PromptServer]:
    """ComfyUI's stand-in, the nodes' registry and their machine as new; the server's recorded
    texts and the bars' records fresh."""
    management.reset()
    models.reset()
    models.use(None)
    ProgressBar.created.clear()
    ProgressBar.on_update = None
    server.PromptServer.instance = server.PromptServer()
    yield server.PromptServer.instance
    models.reset()
    models.use(None)
    server.PromptServer.instance = None


@pytest.fixture(autouse=True)
def texts_are_a_status(comfy_as_new: server.PromptServer) -> Iterator[None]:
    """Every text any test's nodes sent to a node's text box is two lines at most, the second of
    at most 40 characters, with no name (the user, 2026-11-08: ComfyUI's box holds two lines,
    and a longer text must be scrolled): the check is on the server's record at the end of each
    test, so that no path is missed. tests/test_lines.py holds the lines' forms."""
    yield
    # None, or no attribute at all where a test runs a node without the server (as ComfyUI has
    # none until its server is made).
    instance = getattr(server.PromptServer, "instance", None)
    if instance is None:
        return
    bad = not_a_status([text for text, _ in instance.texts])
    assert not bad, f"node texts of over two lines, a second over {progress.LIMIT}, or named: {bad}"


@pytest.fixture(autouse=True)
def records_are_one_line() -> Iterator[Lines]:
    """Every record of seedvr2x's loggers that ComfyUI's console shows (INFO and up) is one line
    (the user, 2026-11-08: ComfyUI's formatter puts the level before a record's first line alone,
    so the plan's and the cuts' later lines showed none), a traceback aside (the record's
    exc_info, which the formatter writes after it): the check is on every record of every test,
    the loggers held to INFO for it, so that no path is missed. tests/test_console.py holds
    console.say, which says a text a line a record; a test that makes such a record on purpose
    takes the fixture and clears what it found."""
    lines = Lines()
    loggers = [logging.getLogger(name) for name in console.LOGGERS]
    levels = [each.level for each in loggers]
    for each in loggers:
        each.addHandler(lines)
        if each.getEffectiveLevel() > logging.INFO:
            each.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        for each, level in zip(loggers, levels, strict=True):
            each.removeHandler(lines)
            each.setLevel(level)
    assert not lines.found, f"records of several lines in ComfyUI's console: {lines.found}"


@pytest.fixture(autouse=True)
def no_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The text's ticker (progress.Ticker) waits for its stop and says nothing between events:
    a stand-in run is slower than the second it ticks at, and the tests that count a node's texts
    would count its seconds too. The tests of the ticker and of the stall give their own pause
    (tests/test_progress.py's Cue)."""

    def never(stopped: threading.Event, seconds: float) -> None:
        stopped.wait()

    monkeypatch.setattr(progress, "_wait", never)


class _Platform:
    """`sys` as the library's memory module sees it, its platform settable apart from the
    process's own."""

    def __init__(self, platform: str) -> None:
        self.platform = platform

    def __getattr__(self, name: str) -> object:
        return getattr(sys, name)


@pytest.fixture(autouse=True)
def linux_memory_unless_faked(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Natively on Windows, the library's memory module reads Linux's platform, so that the
    nodes' cases of a Linux driver hold their words there (the allocator's notes); Windows' own
    cases fake it as on Linux (`memory.sys.platform`, tests/test_machine.py). On Linux nothing is
    replaced. The proxy is never the process's `sys`, which subprocess and pathlib read. A test
    marked gpu reads the real card through the real libraries, so it keeps the process's own
    platform, as standins.on_the_cpu leaves it CUDA: natively on Windows, Windows' (with Linux's,
    memory.startup would ask NVML through libnvidia-ml.so, design's check of impl-nodes-9)."""
    if sys.platform == "win32" and request.node.get_closest_marker("gpu") is None:
        from seedvr2x import memory

        monkeypatch.setattr(memory, "sys", _Platform("linux"))


@pytest.fixture(autouse=True)
def comfy_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """ComfyUI's temp folder, where Upscale Video writes its file and its run's directory: the
    test's own (folder_paths.get_temp_directory)."""
    import folder_paths

    folder = tmp_path / "comfy-temp"
    folder.mkdir()
    monkeypatch.setattr(folder_paths, "temp_directory", str(folder))
    return folder


@pytest.fixture(autouse=True)
def a_supported_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """The machine every test runs on is one the nodes run on (Linux, an NVIDIA card with its own
    memory and bfloat16, ComfyUI's device CUDA's): models.hardware is read through one seam, and
    the tests that hold a refusal of another machine set their own (tests/test_unsupported.py)."""
    monkeypatch.setattr(models, "hardware", lambda: SUPPORTED)
    # The reading kept for the process (models.hardware) starts unread in every test.
    monkeypatch.setattr(models, "_hardware", None)
