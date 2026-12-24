"""A machine the nodes don't run on (models.hardware, models.refuse_unsupported; words.py's
refusals of one): every node refuses it first, in words of its own and a line of its own, before
anything is downloaded, read, planned or built; the Models node never calls models.machine before
its download; CudaMachine's own refusals go through the same check. conftest.py's autouse fixture
makes every other test's machine a supported one (standins.SUPPORTED); each case here sets its own,
as the stand-ins fake the card. The reading itself (models.hardware) is held on the CPU build."""

import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import comfy.model_management as management
import pytest
import server
import torch
from comfyui import models, nodes, plans, progress, words
from standins import (
    KEPT_HARDWARE,
    REAL_HARDWARE,
    RESOLUTION,
    SUPPORTED,
    StandIn,
    execute,
    frames_video,
    handle,
    upscale_image,
    upscale_video,
)
from test_cuts_node import clip_images

from seedvr2x import pull, waiting

# torch 2.12.1+cu126's build list, as its warning on the RTX 5090 gave it (registry-study,
# 2026-12-15): no 12.0, no PTX.
CU126 = ("sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90")

# (name, what differs from the supported machine, the words it is refused in, the node's line)
CASES: list[tuple[str, dict[str, Any], str, str]] = [
    ("macOS", {"platform": "darwin"}, "this ComfyUI runs on macOS, and", progress.NO_SYSTEM),
    (
        "freebsd",
        {"platform": "freebsd14"},
        "this ComfyUI runs on freebsd14, and",
        progress.NO_SYSTEM,
    ),
    ("rocm", {"hip": True}, "runs torch built for AMD graphics cards (ROCm), and", progress.NO_AMD),
    (
        "torch 2.9",
        {"torch": "2.9.1+cu130"},
        "this ComfyUI runs torch 2.9.1+cu130, and seedvr2x's nodes run on torch 2.10 or later:"
        " choose torch 2.10 or later for this ComfyUI",
        progress.NO_TORCH,
    ),
    (
        "cpu",
        {"device_type": "cpu", "cuda": False},
        "ComfyUI is running on the CPU: start ComfyUI on the GPU, without its CPU option",
        progress.NO_CPU,
    ),
    (
        "xpu",
        {"device_type": "xpu", "cuda": False},
        "ComfyUI is running on an Intel graphics card (xpu), and",
        progress.NO_DEVICE,
    ),
    (
        "mps",
        {"device_type": "mps", "cuda": False},
        "ComfyUI is running on an 'mps' device, and",
        progress.NO_DEVICE,
    ),
    ("no cuda", {"cuda": False}, "torch finds no CUDA device", progress.NO_CARD),
    (
        "integrated",
        {"integrated": True, "name": "a stand-in APU"},
        "this graphics card (a stand-in APU) uses the system's memory as its own, and",
        progress.NO_OWN_MEMORY,
    ),
    (
        "no bfloat16",
        {"bf16": False},
        "this graphics card can't compute in bfloat16, the number format the model runs in",
        progress.NO_BF16,
    ),
    (
        "cu126 on an RTX 50",
        {
            "torch": "2.12.1+cu126",
            "cuda_build": "12.6",
            "arches": CU126,
            "name": "NVIDIA GeForce RTX 5090",
        },
        "this ComfyUI runs torch 2.12.1+cu126, built for CUDA 12.6 with code for compute"
        " capabilities 5.0, 6.0, 7.0, 7.5, 8.0, 8.6 and 9.0, none of which runs on this graphics"
        " card (NVIDIA GeForce RTX 5090, compute capability 12.0): choose torch built for a later"
        " CUDA for this ComfyUI (Comfy Desktop lets you choose its CUDA build), then run again."
        " Nothing was downloaded, read or run",
        progress.NO_KERNELS,
    ),
]
RUN_ON = "seedvr2x's nodes run on an NVIDIA graphics card with its own memory, on Linux and Windows"
IDS = [each[0] for each in CASES]


def on(monkeypatch: pytest.MonkeyPatch, **changes: Any) -> None:
    found = replace(SUPPORTED, **changes)
    monkeypatch.setattr(models, "hardware", lambda: found)


@pytest.fixture
def untouched(
    machine: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, list[Any]]:
    """Everything a node could do before refusing, made to fail the test and recorded: the
    downloads, the files' reading, the machine, the plan's session, the frames' reading; and
    Hugging Face's cache, a fresh directory the test checks stays empty."""
    from huggingface_hub import constants

    home = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(home))
    monkeypatch.setenv("HF_HUB_CACHE", str(home / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(home / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    asked: dict[str, list[Any]] = {"calls": []}

    def never(name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            asked["calls"].append(name)
            raise AssertionError(f"{name} called on a machine the nodes don't run on")

        return call

    for owner, names in (
        (pull, ("fetch", "cached", "check_pin")),
        (models, ("provide", "machine", "session", "_prepare")),
        (nodes, ("_video_source", "_array")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, never(f"{owner.__name__}.{name}"))
    return asked


def shown(node: str) -> list[str]:
    instance = server.PromptServer.instance
    assert instance is not None
    return [text for text, each in instance.texts if each == node]


def runs(tmp_path: Path) -> dict[str, Any]:
    """Each node's run, as a function of nothing."""
    h = handle(tmp_path)
    settings = plans.Settings()
    return {
        "models": lambda: execute(
            nodes.Models,
            "1",
            model=plans.DIT_LABELS[plans.DEFAULT_DIT],
            keep_in_ram_between_runs="on",
        ),
        "cuts": lambda: execute(
            nodes.Cuts,
            "2",
            video=frames_video(clip_images(12)),
            models=h,
            threshold=0.3,
        ),
        "image": lambda: upscale_image(h, settings, clip_images(1), RESOLUTION, "3"),
        "image plan only": lambda: upscale_image(
            h, settings, clip_images(1), RESOLUTION, "3", plan_only=True
        ),
        "video": lambda: upscale_video(h, settings, clip_images(5), RESOLUTION, "4"),
        "video plan only": lambda: upscale_video(
            h, settings, clip_images(5), RESOLUTION, "4", plan_only=True
        ),
    }


NODE_IDS = {
    "models": "1",
    "cuts": "2",
    "image": "3",
    "image plan only": "3",
    "video": "4",
    "video plan only": "4",
}


@pytest.mark.parametrize("node", list(NODE_IDS))
@pytest.mark.parametrize(("case", "changes", "words_", "line"), CASES, ids=IDS)
def test_every_node_refuses_a_machine_it_does_not_run_on_in_its_words_before_anything(
    node: str,
    case: str,
    changes: dict[str, Any],
    words_: str,
    line: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    untouched: dict[str, list[Any]],
) -> None:
    on(monkeypatch, **changes)
    run = runs(tmp_path)[node]
    with pytest.raises(words.Refused) as refused:
        run()
    text = str(refused.value)
    assert words_ in text and "--" not in text and text.count("seedvr2x Models") == 0
    assert refused.value.line == line
    if case not in ("cpu", "no cuda", "torch 2.9", "cu126 on an RTX 50"):
        assert RUN_ON in text
    # The node says its line and the text of the refusal is the error's: nothing was downloaded,
    # read or planned, and Hugging Face's cache was not made.
    assert shown(NODE_IDS[node])[-1] == line
    assert untouched["calls"] == []
    assert not (tmp_path / "hf").exists()


def test_the_cases_are_refused_in_the_order_of_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    everything = {
        "platform": "darwin",
        "hip": True,
        "torch": "2.9.1",
        "device_type": "xpu",
        "cuda": False,
        "integrated": True,
        "bf16": False,
        "arches": CU126,
    }
    expected = [
        ("platform", "macOS"),
        ("hip", "ROCm"),
        ("torch", "torch 2.10 or later"),
        ("device_type", "Intel"),
        ("cuda", "no CUDA device"),
        ("integrated", "system's memory"),
        ("bf16", "bfloat16"),
        ("arches", "none of which runs on this graphics card"),
    ]
    # Each case's own cause is lifted in turn from the machine that is wrong in every way.
    left = dict(everything)
    for key, said in expected:
        on(monkeypatch, **left)
        with pytest.raises(words.Refused) as refused:
            models.refuse_unsupported()
        assert said in str(refused.value), (key, str(refused.value))
        left[key] = getattr(SUPPORTED, key)
    on(monkeypatch, **left)
    models.refuse_unsupported()


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_linux_and_windows_with_a_card_are_run_as_before(
    platform: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: StandIn
) -> None:
    on(monkeypatch, platform=platform)
    models.refuse_unsupported()
    out, _ = upscale_image(handle(tmp_path), plans.Settings(), clip_images(1), RESOLUTION, "3")
    assert out.shape[0] == 1


def test_the_models_node_downloads_on_a_supported_machine_without_the_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: StandIn
) -> None:
    # The Models node never builds the machine (it reads the card and runs memory.startup) before
    # its download: provide runs, models.machine is never called.
    provided: list[models.Handle] = []
    monkeypatch.setattr(models, "provide", lambda handle_, show: provided.append(handle_))
    monkeypatch.setattr(
        models, "machine", lambda: pytest.fail("the machine was made by the Models node")
    )
    execute(
        nodes.Models, "1", model=plans.DIT_LABELS[plans.DEFAULT_DIT], keep_in_ram_between_runs="on"
    )
    assert len(provided) == 1


def test_the_nodes_are_listed_whatever_the_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    # Nothing at import or registration reads the machine: the refusal is the run's.
    on(monkeypatch, platform="darwin", hip=True)
    monkeypatch.setattr(
        models, "hardware", lambda: pytest.fail("the machine was read before a node ran")
    )
    schemas = [each.define_schema() for each in (nodes.Models, nodes.Cuts, nodes.UpscaleImage)]
    assert len(schemas) == 3


@pytest.mark.parametrize(("case", "changes", "words_", "line"), CASES[3:], ids=IDS[3:])
def test_the_cuda_machine_refuses_through_the_same_check(
    case: str, changes: dict[str, Any], words_: str, line: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    on(monkeypatch, **changes)
    with pytest.raises(words.Refused) as refused:
        models.CudaMachine()
    assert words_ in str(refused.value) and refused.value.line == line


@pytest.mark.parametrize(
    ("version", "refused"),
    [
        ("2.9.1", True),
        ("2.9.1+cu126", True),
        ("1.13.1", True),
        ("2.10.0", False),
        ("2.10.0+cu128", False),
        ("2.13.0+cu130", False),
        ("2.15.0.dev20261201+cpu", False),
        ("3.0.0", False),
    ],
)
def test_torch_is_refused_below_the_floor_alone(
    version: str, refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    on(monkeypatch, torch=version)
    if refused:
        with pytest.raises(words.Refused) as caught:
            models.refuse_unsupported()
        assert caught.value.line == progress.NO_TORCH
        assert f"runs torch {version}, and" in str(caught.value)
    else:
        models.refuse_unsupported()


def test_a_torch_version_that_names_no_release_is_taken_and_said_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    on(monkeypatch, torch="unknown")
    monkeypatch.setattr(models, "_told", set())
    with caplog.at_level("WARNING", logger=models.logger.name):
        models.refuse_unsupported()
        models.refuse_unsupported()
    said = [each.getMessage() for each in caplog.records if each.name == models.logger.name]
    # The console's handler puts "[seedvr2x] " before it (console.py).
    assert [each.removeprefix("[seedvr2x] ") for each in said] == [
        "torch's version 'unknown' names no release: taken as one the nodes run on"
    ]


@pytest.mark.parametrize(
    ("arches", "capability", "runs"),
    [
        # A cubin runs on its major's capabilities from its own on.
        (("sm_120",), (12, 0), True),
        (("sm_120",), (12, 1), True),
        (("sm_86",), (8, 9), True),
        (("sm_86",), (8, 0), False),
        (("sm_90",), (12, 0), False),
        (("sm_120",), (10, 0), False),
        (CU126, (12, 0), False),
        (CU126, (8, 9), True),
        (CU126, (5, 2), True),
        # torch 2.14.1+cu130's list: none for a card before 7.5.
        (SUPPORTED.arches, (12, 0), True),
        (SUPPORTED.arches, (8, 9), True),
        (SUPPORTED.arches, (6, 1), False),
        # PTX is compiled by the driver for any capability from its own on.
        (("compute_90",), (12, 0), True),
        (("compute_90",), (9, 0), True),
        (("compute_90",), (8, 6), False),
        # An arch-specific entry runs on its own capability alone, a family one as a cubin.
        (("sm_90a",), (9, 0), True),
        (("sm_100a",), (10, 3), False),
        (("compute_90a",), (12, 0), False),
        (("sm_100f",), (10, 3), True),
        (("sm_100f",), (10, 0), True),
        (("sm_103f",), (10, 0), False),
        (("sm_100f",), (12, 0), False),
        # Family PTX ("compute_100f") is compiled for its family alone, not for a later major:
        # its major's capabilities from its own on.
        (("compute_100f",), (10, 0), True),
        (("compute_100f",), (10, 3), True),
        (("compute_103f",), (10, 0), False),
        (("compute_100f",), (12, 0), False),
        (("compute_120f",), (12, 1), True),
        (("compute_100f",), (9, 0), False),
        # An entry that reads as none counts as none.
        (("sm_x", "gfx90a"), (12, 0), False),
        ((), (12, 0), False),
    ],
)
def test_a_build_runs_on_a_card_by_nvidia_s_rules(
    arches: tuple[str, ...], capability: tuple[int, int], runs: bool
) -> None:
    assert models.runs_on(arches, capability) is runs


@pytest.mark.parametrize(
    ("arches", "capability", "built", "way"),
    [
        (CU126, (12, 0), "capabilities 5.0, 6.0, 7.0, 7.5, 8.0, 8.6 and 9.0", "a later CUDA"),
        (SUPPORTED.arches, (6, 1), "capabilities 7.5, 8.0, 8.6, 9.0, 10.0 and 12.0", "an earlier"),
        (("sm_75", "sm_90"), (8, 0), "capabilities 7.5 and 9.0", "another CUDA"),
        (("sm_90", "sm_90a"), (12, 0), "capability 9.0,", "a later CUDA"),
    ],
)
def test_the_refusal_of_a_build_names_what_it_was_built_for_and_which_way_out(
    arches: tuple[str, ...],
    capability: tuple[int, int],
    built: str,
    way: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on(monkeypatch, arches=arches, capability=capability)
    with pytest.raises(words.Refused) as caught:
        models.refuse_unsupported()
    text = str(caught.value)
    assert caught.value.line == progress.NO_KERNELS
    assert f"with code for compute {built}" in text
    assert f"compute capability {capability[0]}.{capability[1]}):" in text
    assert f"choose torch built for {way}" in text
    # torch built without CUDA's version said: no "built for CUDA" part.
    on(monkeypatch, arches=arches, capability=capability, cuda_build="")
    with pytest.raises(words.Refused) as caught:
        models.refuse_unsupported()
    assert f"runs torch {SUPPORTED.torch} with code for compute {built}" in str(caught.value)


@pytest.mark.parametrize("arches", [(), ("gfx90a", "sm_x")])
def test_a_build_list_that_names_no_capability_is_taken_and_said_once(
    arches: tuple[str, ...], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    on(monkeypatch, arches=arches)
    monkeypatch.setattr(models, "_told", set())
    with caplog.at_level("WARNING", logger=models.logger.name):
        models.refuse_unsupported()
        models.refuse_unsupported()
    said = [each.getMessage() for each in caplog.records if each.name == models.logger.name]
    assert [each.removeprefix("[seedvr2x] ") for each in said] == [
        f"torch {SUPPORTED.torch} names no compute capability it was built for ({arches!r}):"
        " taken as one that runs on the card"
    ]


def test_the_torch_floor_is_the_librarys() -> None:
    # The nodes' floor is core/pyproject.toml's: the library is promised from it, and the floors'
    # environment runs both suites there (AGENTS.md, Tests).
    import tomllib

    pyproject = Path(__file__).parents[3] / "core" / "pyproject.toml"
    ranges = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    (torch_range,) = [each for each in ranges if each.startswith("torch>=")]
    floor = torch_range.removeprefix("torch>=").split(",")[0]
    assert models.torch_release(floor) == models.TORCH_FLOOR == (2, 10)
    assert models.torch_release("2.12.1+cu130") == (2, 12)
    assert models.torch_release("nightly") is None


# ---- The reading ---------------------------------------------------------------------------------


def test_the_reading_on_the_cpu_build_says_no_cuda_without_an_error() -> None:
    found = REAL_HARDWARE()
    assert found.platform == sys.platform and found.hip is False
    assert found.torch == str(torch.__version__)
    assert found.device_type == "cuda", "the stand-in's device is CUDA's"
    assert found.cuda is False and found.bf16 is False and found.integrated is False
    assert found.name == "" and found.capability == (0, 0) and found.arches == ()
    assert found.cuda_build == str(torch.version.cuda or "")


def test_the_card_is_asked_only_where_there_is_one(monkeypatch: pytest.MonkeyPatch) -> None:
    def asked(*args: Any) -> Any:
        pytest.fail("the card was asked")

    for name in (
        "is_bf16_supported",
        "get_device_properties",
        "get_device_capability",
        "get_arch_list",
    ):
        monkeypatch.setattr(torch.cuda, name, asked)
    assert REAL_HARDWARE().cuda is False
    # ComfyUI's device not CUDA's: torch's card is not asked either, though torch finds one.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(management, "device", torch.device("cpu"))
    assert REAL_HARDWARE().device_type == "cpu"


@pytest.mark.parametrize("integrated", [False, True])
def test_the_reading_of_a_card_is_its_properties_on_the_device_comfyui_runs_on(
    integrated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(management, "device", torch.device("cuda", 1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    current: list[int] = []
    asked_on: list[list[int]] = []

    @contextmanager
    def made_current(index: int) -> Generator[None]:
        current.append(index)
        try:
            yield
        finally:
            current.pop()

    def bf16() -> bool:
        asked_on.append(list(current))
        return True

    monkeypatch.setattr(torch.cuda, "device", made_current)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", bf16)
    seen: list[int] = []

    def properties(index: int) -> Any:
        seen.append(index)
        return SimpleNamespace(is_integrated=integrated)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"card {index}")

    def capability(index: int) -> tuple[int, int]:
        seen.append(index)
        return (8, 9)

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_89", "compute_89"])
    found = REAL_HARDWARE()
    assert found == replace(
        SUPPORTED,
        torch=str(torch.__version__),
        index=1,
        integrated=integrated,
        name="card 1",
        bf16=True,
        cuda=True,
        capability=(8, 9),
        arches=("sm_80", "sm_89", "compute_89"),
        cuda_build=str(torch.version.cuda or ""),
    )
    assert seen == [1, 1]
    # torch's is_bf16_supported reads the current device: asked with ComfyUI's card current.
    assert asked_on == [[1]] and current == []


def test_the_machine_is_read_once_a_process(
    machine: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reading kept: several nodes' runs read the machine once (the machine doesn't change
    while ComfyUI runs; design's check of impl-nodes-9)."""
    reads: list[int] = []

    def read() -> models.Hardware:
        reads.append(1)
        return SUPPORTED

    monkeypatch.setattr(models, "hardware", KEPT_HARDWARE)
    monkeypatch.setattr(models, "read_hardware", read)
    for _ in range(3):
        models.refuse_unsupported()
    upscale_image(
        handle(tmp_path), plans.Settings(), clip_images(1), RESOLUTION, "3", plan_only=True
    )
    upscale_image(
        handle(tmp_path), plans.Settings(), clip_images(1), RESOLUTION, "3", plan_only=True
    )
    assert reads == [1]


@pytest.mark.parametrize("node", ["cuts", "image", "image plan only", "video", "video plan only"])
def test_a_failed_card_is_refused_as_before_and_never_asked(
    node: str, machine: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A card a CUDA error failed: the machine is not read (the reading would ask the card) and
    each node refuses as before the check, in words.card_failed's words."""
    monkeypatch.setattr(models, "hardware", KEPT_HARDWARE)
    monkeypatch.setattr(
        models, "read_hardware", lambda: pytest.fail("the machine was read on a failed card")
    )
    error = "CUDA error: an illegal memory access was encountered"
    waiting.fail(0, RuntimeError(error))
    with pytest.raises(words.Refused) as refused:
        runs(tmp_path)[node]()
    assert str(refused.value) == str(words.card_failed(error, earlier=True))
