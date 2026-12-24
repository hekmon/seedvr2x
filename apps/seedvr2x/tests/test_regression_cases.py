"""What a card takes of each regression case from its directory of references
(tests/test_regression.py, case), on the CPU: the directory named by the card's name, a card with
none skipped; a tiled case at its own size, with what its debug log says of each tiled pass there;
milestone 1's and a padding case's resolution; at 1080 and the test's own grids where the card says
nothing; Windows' cards under a level of their own."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import test_regression

CARD = "NVIDIA GeForce RTX 5090"


def card_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """tmp_path as SEEDVR2X_REFERENCE_DIR for the card CARD, whose directory is made."""
    monkeypatch.setattr(test_regression, "REFERENCE", str(tmp_path))
    monkeypatch.setattr(test_regression, "card", lambda: CARD)
    directory = tmp_path / "seedvr2x" / "NVIDIA-GeForce-RTX-5090"
    if sys.platform == "win32":
        directory = tmp_path / "seedvr2x" / "windows" / "NVIDIA-GeForce-RTX-5090"
    directory.mkdir(parents=True)
    return directory


@pytest.mark.parametrize(
    ("platform", "level"), [("linux", ()), ("win32", ("windows",))], ids=["linux", "windows"]
)
def test_windows_cards_are_under_a_level_of_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, level: tuple[str, ...]
) -> None:
    # A picture made natively differs from WSL2's on the same card (2026-11-09): Windows holds to
    # references of its own, Linux's (WSL2's among them) where they were.
    monkeypatch.setattr(test_regression, "REFERENCE", str(tmp_path))
    monkeypatch.setattr(test_regression.sys, "platform", platform)
    assert test_regression.platform_level() == level
    assert test_regression.card_directory(CARD) == Path(
        tmp_path, "seedvr2x", *level, "NVIDIA-GeForce-RTX-5090"
    )


def test_a_tiled_case_takes_the_card_s_size_and_grids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = card_in(tmp_path, monkeypatch)
    assert test_regression.card_directory(CARD) == directory
    grids = ["tiled decode: 2 tiles of 1024 px sharing 64, 2 across and 1 down,"]
    over = "over 45 frames padded to 1536x864; its scratch, 358318080 bytes, in system memory"
    said = {"tiled": {"d1024": {"resolution": 864, "grids": grids, "over": over}}}
    (directory / "cases.json").write_text(json.dumps(said))
    job = test_regression.case("tiled", "input_rgb.mkv", 1080, "d1024")
    assert job == test_regression.Case(
        tmp_path / "m1" / "input_rgb.mkv", 864, directory / "d1024", tuple(grids), over
    )
    # Nothing said of the size: at 1080, the test's own grids.
    job = test_regression.case("tiled", "input_rgb.mkv", 1080, "e512-d512")
    assert (job.resolution, job.grids, job.over) == (1080, None, None)
    assert job.reference == directory / "e512-d512"


def test_milestone_1_and_padding_cases_take_the_card_s_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = card_in(tmp_path, monkeypatch)
    said = {"milestone1": {"resolution": 720}, "padding": {"pad1080": {"resolution": 648}}}
    (directory / "cases.json").write_text(json.dumps(said))
    for reference in ("7b", "sharp"):
        job = test_regression.case("milestone1", "input_rgb.mkv", 1080, reference)
        assert job.resolution == 720 and job.reference == directory / reference
    assert test_regression.case("padding", "input_rgb.mkv", 1080, "pad1080").resolution == 648
    # A case the file doesn't name, the source the test's own whatever the file says.
    job = test_regression.case("padding", "input_rgb.mkv", 720, "pad720")
    assert job.resolution == 720 and job.source == tmp_path / "m1" / "input_rgb.mkv"


def test_a_card_with_a_directory_and_no_cases_file_takes_the_test_s_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = card_in(tmp_path, monkeypatch)
    job = test_regression.case("milestone1", "input_rgb.mkv", 1080, "7b")
    assert job == test_regression.Case(tmp_path / "m1" / "input_rgb.mkv", 1080, directory / "7b")


def test_a_card_without_a_directory_skips_every_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(test_regression, "REFERENCE", str(tmp_path))
    monkeypatch.setattr(test_regression, "card", lambda: CARD)
    # Numz's references of the card stay on disk and count for nothing.
    (tmp_path / "cards" / "NVIDIA-GeForce-RTX-5090").mkdir(parents=True)
    with pytest.raises(pytest.skip.Exception) as skipped:
        test_regression.case("milestone1", "input_rgb.mkv", 1080, "7b")
    message = str(skipped.value)
    assert CARD in message and "docstring says how to make them" in message


# A planner's refusal in a run's log, as refusal() reads it.
REFUSED_LOG = (
    "12:00:00 ERROR the plan needs 40.00 GiB of free VRAM for the decode, and the card has 30.00"
    " GiB free\n"
)


def refusing(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Every command test_regression starts refused by the planner, as the CLI refuses a case the
    card can't run (exit 1, the refusal its error); the commands recorded."""
    started: list[list[str]] = []

    def run(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        started.append(arguments)
        return subprocess.CompletedProcess(arguments, 1, "", REFUSED_LOG)

    monkeypatch.setattr(test_regression.subprocess, "run", run)
    return started


def outcome(call: Callable[[], object]) -> tuple[str, str]:
    """How a case's call ended: "failed" or "skipped" by pytest, with its message, or "ran"."""
    try:
        call()
    except pytest.fail.Exception as failed:
        return "failed", str(failed)
    except pytest.skip.Exception as skipped:
        return "skipped", str(skipped)
    return "ran", ""


def test_a_refusal_fails_a_case_the_card_has_a_reference_for_and_skips_one_it_has_none_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The planner refusing a case this card has run, its reference made there, is a regression
    # and fails; a case it has no reference for, a card too small for it, keeps its skip (the
    # review of 2026-12-24: every refused case skipped, the gate green). The GPU file's cases go
    # through referenced() and bit_identical() as here, with the run stood in.
    directory = card_in(tmp_path, monkeypatch)
    started = refusing(monkeypatch)
    monkeypatch.setattr(test_regression, "MODELS", str(tmp_path))
    job = test_regression.case("milestone1", "input_rgb.mkv", 1080, "7b")
    job.source.parent.mkdir(parents=True)
    job.source.write_bytes(b"")
    # No reference: no_reference's --plan call, refused, skips the case.
    with pytest.raises(pytest.skip.Exception, match="the case can't run there: the plan needs"):
        test_regression.referenced(tmp_path, job, ("dit", "vae"))
    assert len(started) == 1 and "--plan" in started[0]
    # The reference there: referenced() goes on, and the run's refusal fails the case.
    (directory / "7b.mkv").write_bytes(b"")
    (directory / "7b_frames").mkdir()
    test_regression.referenced(tmp_path, job, ("dit", "vae"))
    kind, said = outcome(
        lambda: test_regression.bit_identical(
            tmp_path, job.source, job.resolution, ("dit", "vae"), job.reference
        )
    )
    assert kind == "failed", said
    assert "the planner refuses a case this card has a reference for" in said
    assert str(job.reference) in said and "the plan needs 40.00 GiB" in said
    # A run given no reference (test_milestone1_unpinned's, held by its own plan) skips as before.
    with pytest.raises(pytest.skip.Exception, match="the case can't run there"):
        test_regression.upscaled(tmp_path, job.source, job.resolution, ("dit", "vae"))
