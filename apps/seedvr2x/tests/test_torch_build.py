"""The command line's refusal of a card torch's build carries no code for (torch_build.py, asked by
job.check_cuda_device before the model files): the check on a stand-in card and build, its words,
torch never imported; torch's build list read by a child of the interpreter and cached by torch's
distribution (another torch, a damaged cache, an unwritable one), and one real child, this
environment's torch. The command line's runs refused are tests/test_cli_run.py's and
tests/test_still_cli.py's; the child's end with a killed seedvr2x tests/test_ends_with_us.py's."""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import torch_build
from seedvr2x import memory
from seedvr2x.errors import JobError
from torch_build import Build

# torch 2.14.1+cu130's build list, the lock's, and its version as the child gives it.
CU130 = ("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120")
SHIPPED = Build("2.14.1+cu130", "13.0", CU130)
PASCAL = memory.CudaCard("NVIDIA TITAN Xp", (6, 1))
BLACKWELL = memory.CudaCard("NVIDIA GeForce RTX 5090", (12, 0))
KEY = {"version": "2.14.1+cu130", "record_sha256": "ab" * 32, "location": "/venv/site-packages"}

# What the command line says of a Pascal card on the shipped torch, whole.
REFUSED = (
    "torch 2.14.1+cu130, built for CUDA 13.0, carries code for compute capabilities 7.5, 8.0, 8.6,"
    " 9.0, 10.0 and 12.0, none of which runs on this GPU (NVIDIA TITAN Xp, compute capability"
    " 6.1): it needs torch built for an earlier CUDA, which seedvr2x's environment, locked to"
    " this torch, doesn't install. No model file was downloaded or read"
)


def given(
    monkeypatch: pytest.MonkeyPatch, card: memory.CudaCard | None, build: Build | None
) -> list[str]:
    """The driver's card and torch's build stood in; what was read, in order."""
    read: list[str] = []

    def reading() -> Build | None:
        read.append("build")
        return build

    monkeypatch.setattr(memory, "cuda_card", lambda library=None: read.append("card") or card)
    monkeypatch.setattr(torch_build, "read", reading)
    return read


def test_a_card_the_build_carries_no_code_for_is_refused_in_the_command_line_s_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read = given(monkeypatch, PASCAL, SHIPPED)
    with pytest.raises(JobError) as refused:
        torch_build.check()
    assert str(refused.value) == REFUSED
    assert read == ["card", "build"]
    # No option named, no later version of seedvr2x promised.
    assert "--" not in str(refused.value) and "version" not in str(refused.value)


@pytest.mark.parametrize(
    ("card", "build", "said"),
    [
        # A Volta card, the shipped torch: an earlier CUDA.
        (
            memory.CudaCard("Tesla V100-SXM2-16GB", (7, 0)),
            SHIPPED,
            "this GPU (Tesla V100-SXM2-16GB, compute capability 7.0): it needs torch built for an"
            " earlier CUDA",
        ),
        # An RTX 50 card on torch 2.12.1+cu126 (registry-study, 2026-12-15): a later CUDA.
        (
            BLACKWELL,
            Build("2.12.1+cu126", "12.6", ("sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86")),
            "torch 2.12.1+cu126, built for CUDA 12.6, carries code for compute capabilities 5.0,"
            " 6.0, 7.0, 7.5, 8.0 and 8.6, none of which runs on this GPU (NVIDIA GeForce RTX 5090,"
            " compute capability 12.0): it needs torch built for a later CUDA",
        ),
        # A build that says no CUDA: no "built for CUDA" part.
        (PASCAL, Build("2.14.1", "", ("sm_90",)), "torch 2.14.1 carries code for compute"),
    ],
    ids=["volta", "cu126 on an RTX 50", "no cuda said"],
)
def test_the_refusal_names_the_card_the_build_and_the_way_out(
    monkeypatch: pytest.MonkeyPatch, card: memory.CudaCard, build: Build, said: str
) -> None:
    given(monkeypatch, card, build)
    with pytest.raises(JobError) as refused:
        torch_build.check()
    assert said in str(refused.value)


@pytest.mark.parametrize(
    "card",
    [BLACKWELL, memory.CudaCard("NVIDIA GeForce RTX 2080 Ti", (7, 5))],
    ids=["rtx 50", "turing"],
)
def test_a_card_the_build_runs_on_passes_and_says_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, card: memory.CudaCard
) -> None:
    read = given(monkeypatch, card, SHIPPED)
    with caplog.at_level(logging.DEBUG, logger=torch_build.logger.name):
        torch_build.check()
    assert read == ["card", "build"]
    assert [each for each in caplog.records if each.levelno >= logging.INFO] == []


def test_a_card_the_driver_doesn_t_name_asks_nothing_of_torch_s_build(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    read = given(monkeypatch, None, SHIPPED)
    with caplog.at_level(logging.DEBUG, logger=torch_build.logger.name):
        torch_build.check()
    assert read == ["card"]
    assert caplog.records[-1].levelno == logging.DEBUG
    assert caplog.records[-1].getMessage() == (
        "torch's build not checked against the GPU: its driver named no card"
    )


def test_a_build_unread_refuses_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    read = given(monkeypatch, PASCAL, None)
    torch_build.check()
    assert read == ["card", "build"]


@pytest.mark.parametrize("arches", [(), ("gfx90a", "sm_x")])
def test_a_build_list_that_names_no_capability_is_taken_and_said_at_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, arches: tuple[str, ...]
) -> None:
    given(monkeypatch, PASCAL, Build("2.14.1+cpu", "", arches))
    with caplog.at_level(logging.WARNING, logger=torch_build.logger.name):
        torch_build.check()
    assert [(each.levelno, each.getMessage()) for each in caplog.records] == [
        (
            logging.WARNING,
            f"torch 2.14.1+cpu names no compute capability it was built for ({arches!r}): taken"
            " as one that runs on the GPU",
        )
    ]


def test_the_check_imports_no_torch() -> None:
    # In a process of its own, the card and the build stood in: refused, torch never imported,
    # so that memory.startup still comes first (DESIGN.md, Allocator).
    code = (
        "import sys, torch_build; from seedvr2x import memory;"
        " memory.cuda_card = lambda library=None: memory.CudaCard('NVIDIA TITAN Xp', (6, 1));"
        " torch_build.read = lambda: torch_build.Build('2.14.1+cu130', '13.0', ('sm_75',));"
        "\ntry:\n    torch_build.check()\nexcept Exception as error:"
        "\n    print(type(error).__name__)\nassert 'torch' not in sys.modules"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=Path.cwd()
    )
    assert done.stdout.strip() == "JobError"


# ---- torch's build list: the child and its cache -----------------------------------------------


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The cache's file, in a directory of the test's own (probe.cache_directory)."""
    from seedvr2x import probe

    monkeypatch.setattr(probe, "cache_directory", lambda: tmp_path / "cache")
    return tmp_path / "cache" / torch_build.NAME


class Children:
    """torch_build._child stood in: each call's key recorded, its answer the build given."""

    def __init__(self, build: Build | None) -> None:
        self.build = build
        self.keys: list[dict[str, str] | None] = []

    def __call__(self, key: dict[str, str] | None = None) -> Build | None:
        self.keys.append(key)
        return self.build


def children(monkeypatch: pytest.MonkeyPatch, build: Build | None = SHIPPED) -> Children:
    made = Children(build)
    monkeypatch.setattr(torch_build, "_child", made)
    return made


def installed(monkeypatch: pytest.MonkeyPatch, key: dict[str, str] | None) -> None:
    monkeypatch.setattr(torch_build, "distribution", lambda: key)


def test_the_child_is_asked_once_and_its_answer_cached_by_torch_s_distribution(
    monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    made = children(monkeypatch)
    installed(monkeypatch, KEY)
    assert torch_build.read() == SHIPPED
    assert torch_build.read() == SHIPPED
    assert made.keys == [KEY]
    written = json.loads(cache.read_text(encoding="utf-8"))
    assert written["format"] == torch_build.FORMAT
    (entry,) = written["builds"].values()
    assert entry == {
        "key": KEY,
        "torch": "2.14.1+cu130",
        "cuda": "13.0",
        "arches": list(CU130),
    }


@pytest.mark.parametrize(
    "changed",
    [
        {"version": "2.14.1+cu126"},
        {"record_sha256": "cd" * 32},
        {"location": "/another/venv/site-packages"},
    ],
    ids=["another version", "torch installed again", "another environment"],
)
def test_another_torch_is_another_key_and_both_are_kept(
    monkeypatch: pytest.MonkeyPatch, cache: Path, changed: dict[str, str]
) -> None:
    made = children(monkeypatch)
    installed(monkeypatch, KEY)
    assert torch_build.read() == SHIPPED
    other = {**KEY, **changed}
    other_build = Build(other["version"], "12.6", ("sm_50", "sm_90"))
    made.build = other_build
    installed(monkeypatch, other)
    assert torch_build.read() == other_build
    assert made.keys == [KEY, other]
    # Each torch read from the cache since.
    assert torch_build.read() == other_build
    installed(monkeypatch, KEY)
    assert torch_build.read() == SHIPPED
    assert made.keys == [KEY, other]
    assert len(json.loads(cache.read_text(encoding="utf-8"))["builds"]) == 2


def test_the_cache_keeps_the_latest_torches(monkeypatch: pytest.MonkeyPatch, cache: Path) -> None:
    made = children(monkeypatch)
    for number in range(torch_build.KEPT + 2):
        installed(monkeypatch, {**KEY, "location": f"/venv{number}"})
        torch_build.read()
    builds = json.loads(cache.read_text(encoding="utf-8"))["builds"].values()
    assert [each["key"]["location"] for each in builds] == [
        f"/venv{number}" for number in range(2, torch_build.KEPT + 2)
    ]
    assert len(made.keys) == torch_build.KEPT + 2


def damaged(cache: Path) -> dict[str, str]:
    """A cache written for KEY, then its damages, each a text of the file."""
    entry = {"key": KEY, "torch": KEY["version"], "cuda": "13.0", "arches": list(CU130)}
    digest = torch_build._digest(KEY)  # pyright: ignore[reportPrivateUsage]

    def document(**changes: Any) -> str:
        return json.dumps({"format": torch_build.FORMAT, "builds": {digest: {**entry, **changes}}})

    return {
        "not json": "{",
        "cut short": document()[:-20],
        "another format": json.dumps({"format": 99, "builds": {}}),
        "no builds": json.dumps({"format": torch_build.FORMAT}),
        "a list": "[]",
        # A build under a key that isn't its digest's: another torch's answer.
        "another torch's digest": json.dumps(
            {"format": torch_build.FORMAT, "builds": {"0" * 64: entry}}
        ),
        "a version not the key's": document(torch="2.12.1+cu126"),
        "arches not a list": document(arches="sm_75"),
        "an arch not text": document(arches=[75]),
        "no cuda": json.dumps(
            {
                "format": torch_build.FORMAT,
                "builds": {digest: {"key": KEY, "torch": KEY["version"], "arches": []}},
            }
        ),
        "binary": "\udcff",
    }


@pytest.mark.parametrize("damage", list(damaged(Path())))
def test_a_damaged_cache_asks_the_child_again_and_is_written_over(
    monkeypatch: pytest.MonkeyPatch,
    cache: Path,
    caplog: pytest.LogCaptureFixture,
    damage: str,
) -> None:
    made = children(monkeypatch)
    installed(monkeypatch, KEY)
    cache.parent.mkdir()
    text = damaged(cache)[damage]
    cache.write_bytes(text.encode("utf-8", errors="surrogateescape"))
    with caplog.at_level(logging.DEBUG, logger=torch_build.logger.name):
        assert torch_build.read() == SHIPPED
    assert made.keys == [KEY]
    assert all(each.levelno == logging.DEBUG for each in caplog.records)
    assert any(str(cache) in each.getMessage() for each in caplog.records)
    # Written over: read from it since.
    assert torch_build.read() == SHIPPED
    assert made.keys == [KEY]


def test_a_cache_that_can_t_be_written_is_said_at_debug_and_the_child_asked_again(
    monkeypatch: pytest.MonkeyPatch, cache: Path, caplog: pytest.LogCaptureFixture
) -> None:
    made = children(monkeypatch)
    installed(monkeypatch, KEY)
    cache.parent.parent.mkdir(exist_ok=True)
    cache.parent.write_text("a file where the directory goes")
    with caplog.at_level(logging.DEBUG, logger=torch_build.logger.name):
        assert torch_build.read() == SHIPPED
        assert torch_build.read() == SHIPPED
    assert made.keys == [KEY, KEY]
    said = [each for each in caplog.records if "not written" in each.getMessage()]
    assert len(said) == 2 and all(each.levelno == logging.DEBUG for each in said)


def test_a_torch_without_a_record_is_read_and_never_cached(
    monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    made = children(monkeypatch)
    installed(monkeypatch, None)
    assert torch_build.read() == SHIPPED
    assert torch_build.read() == SHIPPED
    assert made.keys == [None, None]
    assert not cache.exists()


def test_a_child_s_failure_is_none_and_nothing_cached(
    monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    made = children(monkeypatch, None)
    installed(monkeypatch, KEY)
    assert torch_build.read() is None
    assert torch_build.read() is None
    assert made.keys == [KEY, KEY]
    assert not cache.exists()


class Distribution:
    """importlib.metadata's distribution of torch, stood in: its version, RECORD and location."""

    def __init__(self, record: str | None, location: Path) -> None:
        self.version, self.record, self.location = "2.14.1+cu130", record, location

    def read_text(self, name: str) -> str | None:
        assert name == "RECORD"
        return self.record

    def locate_file(self, path: str) -> Path:
        return self.location / path


def test_the_key_is_the_distribution_s_version_record_and_location(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    found = Distribution("torch/__init__.py,sha256=x,1\n", tmp_path)
    monkeypatch.setattr(torch_build.importlib.metadata, "distribution", lambda name: found)
    import hashlib

    assert torch_build.distribution() == {
        "version": "2.14.1+cu130",
        "record_sha256": hashlib.sha256(b"torch/__init__.py,sha256=x,1\n").hexdigest(),
        "location": str(tmp_path.resolve()),
    }
    found.record = None
    assert torch_build.distribution() is None

    def missing(name: str) -> Any:
        raise torch_build.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(torch_build.importlib.metadata, "distribution", missing)
    assert torch_build.distribution() is None


def test_the_key_of_this_environment_s_torch_is_read_without_importing_it() -> None:
    code = (
        "import sys, torch_build; key = torch_build.distribution();"
        " assert 'torch' not in sys.modules; print(key['version'], key['location'])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=Path.cwd()
    )
    version, location = done.stdout.split()
    assert version == torch.__version__
    assert Path(torch.__file__).resolve().is_relative_to(Path(location))


# ---- The child itself ----------------------------------------------------------------------------


def answered(monkeypatch: pytest.MonkeyPatch, **result: Any) -> list[dict[str, Any]]:
    """subprocess.run stood in for the child, its result given; each call's keywords recorded."""
    calls: list[dict[str, Any]] = []

    def run(command: list[str], **options: Any) -> Any:
        calls.append({"command": command, **options})
        if "raises" in result:
            raise result["raises"]
        return SimpleNamespace(**{"returncode": 0, "stderr": "", **result})

    monkeypatch.setattr(torch_build.subprocess, "run", run)
    return calls


def answer(**changes: Any) -> str:
    fields = {
        "torch": KEY["version"],
        "cuda": "13.0",
        "arches": list(CU130),
        "file": f"{KEY['location']}/torch/__init__.py",
        **changes,
    }
    return "a line torch printed\n" + json.dumps(fields) + "\n"


def test_the_child_is_this_interpreter_with_the_card_hidden_and_ends_with_us(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    calls = answered(monkeypatch, stdout=answer())
    assert torch_build._child(KEY) == SHIPPED  # pyright: ignore[reportPrivateUsage]
    (call,) = calls
    assert call["command"] == [sys.executable, "-P", "-c", torch_build.CHILD]
    assert call["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0", "this process's environment as it was"
    assert call["timeout"] == torch_build.TIMEOUT and call["check"] is False
    assert call["preexec_fn"] is not None or sys.platform == "win32"


@pytest.mark.parametrize(
    ("result", "said"),
    [
        ({"stdout": answer(torch="2.12.1+cu126")}, "its child imported torch 2.12.1+cu126 from"),
        ({"stdout": answer(file="/elsewhere/torch/__init__.py")}, "its child imported torch"),
        ({"returncode": 1, "stdout": "", "stderr": "No module named 'torch'"}, "ended with 1"),
        ({"stdout": ""}, "ended with 0"),
        ({"stdout": "not json\n"}, "its child's answer 'not json'"),
        ({"stdout": json.dumps({"torch": "2.14.1+cu130"})}, "its child's answer"),
        ({"raises": subprocess.TimeoutExpired("python", 300.0)}, "took over 300 s"),
        ({"raises": OSError(2, "No such file")}, "its child didn't start"),
    ],
    ids=[
        "another version",
        "another location",
        "failed",
        "said nothing",
        "not json",
        "a field missing",
        "timed out",
        "not started",
    ],
)
def test_a_child_that_fails_or_answers_of_another_torch_is_none_said_at_debug(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    result: dict[str, Any],
    said: str,
) -> None:
    answered(monkeypatch, **result)
    with caplog.at_level(logging.DEBUG, logger=torch_build.logger.name):
        assert torch_build._child(KEY) is None  # pyright: ignore[reportPrivateUsage]
    assert [each.levelno for each in caplog.records] == [logging.DEBUG]
    assert said in caplog.records[0].getMessage()


@pytest.mark.parametrize("linked", ["files", "package"])
def test_a_torch_whose_files_are_links_is_this_torch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, linked: str
) -> None:
    # uv's UV_LINK_MODE=symlink: torch/ a directory of site-packages, each file a link into uv's
    # cache ("files"); or torch/ itself a link ("package"). The child's torch.__file__ is the
    # path on sys.path, unresolved: its file resolved is the cache's, under no location, and was
    # refused before (design's review, 2026-12-24).
    stored = tmp_path / "uv-cache" / "torch"
    stored.mkdir(parents=True)
    (stored / "__init__.py").write_text("")
    site = tmp_path / "venv" / "site-packages"
    site.mkdir(parents=True)
    if linked == "files":
        (site / "torch").mkdir()
        (site / "torch" / "__init__.py").symlink_to(stored / "__init__.py")
    else:
        (site / "torch").symlink_to(stored, target_is_directory=True)
    key = {**KEY, "location": str(site.resolve())}
    answered(monkeypatch, stdout=answer(file=str(site / "torch" / "__init__.py")))
    assert torch_build._child(key) == SHIPPED  # pyright: ignore[reportPrivateUsage]
    # Another torch on sys.path, its files links into the same cache, is still another torch.
    other = tmp_path / "other" / "torch"
    other.mkdir(parents=True)
    (other / "__init__.py").symlink_to(stored / "__init__.py")
    answered(monkeypatch, stdout=answer(file=str(other / "__init__.py")))
    assert torch_build._child(key) is None  # pyright: ignore[reportPrivateUsage]


def test_the_real_child_reads_this_environment_s_torch(
    monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    # The child of this interpreter, its torch the test process's own: the build the test reads
    # in process (the CLI's environment: a CUDA build's list, the card hidden; a CPU build's:
    # empty), and cached for this torch's distribution.
    expected = Build(
        str(torch.__version__),
        str(torch.version.cuda or ""),
        tuple(str(each) for each in torch.cuda.get_arch_list()),
    )
    key = torch_build.distribution()
    assert key is not None
    assert torch_build._child(key) == expected  # pyright: ignore[reportPrivateUsage]
    assert torch_build.read() == expected
    (entry,) = json.loads(cache.read_text(encoding="utf-8"))["builds"].values()
    assert entry["key"] == key
