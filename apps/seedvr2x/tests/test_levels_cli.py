"""A level per shot, marked in the cut list (DESIGN.md, A level per shot, marked in the cut list,
decided on 2026-11-24), on the command line, on the CPU, the model replaced by test_cli_run.py's
stand-in: each shot of a job with marks equal frame for frame, masters and --dump-frames, to the
same shot in a job at its level alone, with the same cut list and the tiles pinned in both; the
settings, the record and the plan's lines; --plan FILE's list read back with its marks; --window
with marks, and refused where every shot is at deghost; a stop inside a marked shot and its
resume; a mark changed before any unit and after one. The list's reading is tests/test_job.py's,
its hash and the record's field core's tests/test_record.py's."""

import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from levels import levels
from test_cli_run import (
    PADDED,
    Steps,
    decoded,
    early_card,
    errors,
    free_memory,
    job,
    plan_lines,
    source,
    stand_in,  # noqa: F401
    steps,  # noqa: F401
    stopped,
    stream_tags_of,
    upscale,
)
from test_deband import needs_ffmpeg
from test_deghost_cli import DRIFT, reshaped_said

import main
import planner
from job import QUALITY, OutputSegment, read_cuts, shot_runs
from seedvr2x import memory, peaks, record, shot_plan
from seedvr2x.passes import FrameTiles, Plan, Tiles
from seedvr2x.peaks import GIB
from seedvr2x.shot_plan import Pins, PlanError
from seedvr2x.shotruns import each_frame
from seedvr2x.shots import Shot
from timing import tokens, units_of

# test_cli_run.py's job: 25 frames cut at 3 and 4, shots of 3, 1 and 21 frames, the first
# segment holding the first two shots (--min-segment 0.12), the second the third.
SHOTS = ((0, 3), (3, 4), (4, 25))
# The tiles pinned in every job compared, untiled, so that no plan of other shots tiles a pass
# otherwise (the stand-in's frames are a tile's worth at most: test_cli_run.py's LARGER).
PINNED = ("--encode-tile", "0", "--decode-tile", "0", "--min-segment", "0.12")
# A window cap where a job has windows: the stand-in's longest shot in two windows.
WINDOW = ("--window", "5")
# The frame-for-frame comparison's source and cut list, with no mark: 37 frames, shots of 6, 6
# and 25 frames, every level giving each other frames on the stand-in (up to 4 frames, maximum
# takes each frame from a run it starts, a latent of its own, as a frame alone is), the first
# segment holding the first two shots (--min-segment 0.4, 10 frames at 25 fps), the last shot's
# runs, 22 to 25 frames, 6 or 7 latents, each in two windows at --window 5, the least it takes.
LONGER_FRAMES = 37
LONGER = "6\n12\n"
LONGER_SHOTS = ((0, 6), (6, 12), (12, 37))
LONGER_PINS = ("--encode-tile", "0", "--decode-tile", "0", "--min-segment", "0.4")


def frames_of(directory: Path, frames: int = 25) -> list[str]:
    """The MD5 of each of a job's frames (25, test_cli_run.py's job) as its masters store them,
    segment after segment."""
    data = b"".join(decoded(path) for path in sorted(directory.glob("seg_*.mkv")))
    size, rest = divmod(len(data), frames)
    assert rest == 0 and size
    return [hashlib.md5(data[k : k + size]).hexdigest() for k in range(0, len(data), size)]


def dumped(directory: Path) -> dict[int, bytes]:
    """The float32 frames a job dumped (--dump-frames), by their index in the job."""
    return {
        int(path.stem.removeprefix("frame_")): np.load(path).tobytes()
        for path in sorted(directory.glob("frame_*.npy"))
    }


def windows_of(level: str) -> tuple[str, ...]:
    """--window where a job at `level` alone has windows: refused at deghost."""
    return () if level == "deghost" else WINDOW


@pytest.mark.parametrize(
    ("quality", "listed", "shot_levels"),
    [
        # maximum with a shot marked deghost, which shares its segment with a maximum shot.
        ("maximum", "6 deghost\n12\n", ("maximum", "deghost", "maximum")),
        # deghost with the first and the last shot marked maximum.
        ("deghost", "0 maximum\n6\n12 maximum\n", ("maximum", "deghost", "maximum")),
        # standard with shots marked enhanced and maximum, the first among them.
        (
            "standard",
            "0 enhanced\n6\n12 0.6 0:00:00.480 maximum\n",
            ("enhanced", "standard", "maximum"),
        ),
    ],
    ids=["maximum-deghost", "deghost-first-maximum", "standard-enhanced-maximum"],
)
def test_each_shot_is_the_same_shot_in_a_job_at_its_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    quality: str,
    listed: str,
    shot_levels: tuple[str, ...],
) -> None:
    # DESIGN.md: "Each shot's frames are those of the same shot in a job at its level alone, under
    # the same plan": a job at one level plans other shots (a frame's at deghost, the whole shots
    # elsewhere), so the shots' frames are compared, not the plans, the window and tiles pinned;
    # the last shot's runs merged from two windows each.
    from test_cli_run import source as made

    job(tmp_path, monkeypatch)
    source = made(tmp_path / "longer.mkv", LONGER_FRAMES)
    (tmp_path / "marked.txt").write_text(listed)
    (tmp_path / "longer.txt").write_text(LONGER)
    options = ("--color-correction", "split", *LONGER_PINS)
    dump = tmp_path / "dump"
    marked = ("--cuts", "marked.txt", "--quality", quality, *WINDOW, *options)
    assert upscale(tmp_path, source, "marked", *marked, "--dump-frames", str(dump)) == 0
    got, got_dumped = frames_of(tmp_path / "marked", LONGER_FRAMES), dumped(dump)
    assert sorted(got_dumped) == list(range(LONGER_FRAMES))
    content = json.loads((tmp_path / "marked" / "manifest.json").read_text())
    assert content["settings"]["quality"] == quality
    # The first segment holds the first two shots, of two levels.
    assert [(s["start"], s["end"]) for s in content["segments"]] == [(0, 12), (12, 37)]
    references: dict[str, tuple[list[str], dict[int, bytes]]] = {}
    for level in sorted(set(shot_levels)):
        name, dumps = f"at_{level}", tmp_path / f"dump_{level}"
        alone = ("--cuts", "longer.txt", "--quality", level, *windows_of(level), *options)
        assert upscale(tmp_path, source, name, *alone, "--dump-frames", str(dumps)) == 0
        references[level] = (frames_of(tmp_path / name, LONGER_FRAMES), dumped(dumps))
    # The levels give other frames on the stand-in, so that the comparison holds the marks: the
    # job is not the job at --quality alone, whose shots it shares where unmarked.
    if quality not in references:
        alone = ("--cuts", "longer.txt", "--quality", quality, *windows_of(quality), *options)
        assert upscale(tmp_path, source, f"at_{quality}", *alone) == 0
        references[quality] = (frames_of(tmp_path / f"at_{quality}", LONGER_FRAMES), {})
    for (start, end), level in zip(LONGER_SHOTS, shot_levels, strict=True):
        if level != quality:
            assert got[start:end] != references[quality][0][start:end], (start, level)
    for (start, end), level in zip(LONGER_SHOTS, shot_levels, strict=True):
        frames, floats = references[level]
        assert got[start:end] == frames[start:end], (start, level)
        for frame in range(start, end):
            assert got_dumped[frame] == floats[frame], (frame, level)
    # Each shot's runs at its level (job.shot_runs), and its windows listed but at deghost.
    for entry, (start, end), level in zip(content["shots"], LONGER_SHOTS, shot_levels, strict=True):
        assert 1 + len(entry.get("runs", [])) == len(shot_runs(Shot(start, end), QUALITY[level]))
        assert ("windows" in entry) == (level != "deghost")
    # The last shot's runs, at maximum in every case, each merged from two windows.
    last = content["shots"][2]
    assert [len(run) for run in [last["windows"], *[r["windows"] for r in last["runs"]]]] == [2] * 4


@pytest.mark.usefixtures("stand_in")
def test_the_settings_the_record_and_the_plan_of_a_job_with_marks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The marks among the settings beside the cuts; the record's cut list hash of the plain text
    # with the marks and the levels marked with their counts, --quality kept; the plan's quality
    # line naming each level with its count of shots, and its time at each --quality with this
    # job's as marked.
    levels(caplog, logging.INFO)
    source = job(tmp_path, monkeypatch)
    (tmp_path / "marked.txt").write_text("0 deghost\n3\n4 deghost\n")
    options = ("--cuts", "marked.txt", "--quality", "maximum", *WINDOW, *PINNED)
    assert upscale(tmp_path, source, "plan.mkv", *options, "--plan", "plan.txt") == 0
    lines = plan_lines(caplog)
    assert (
        "plan: quality: by the cut list's marks, maximum for 1 shot (4 runs a shot, each frame"
        " from its best run, --quality's, every shot the list doesn't mark), deghost for 2 shots"
        " (each frame on its own): 3 runs in all, each shot's at its level" in lines
    )
    [windows] = [line for line in lines if line.startswith("plan: windows: ")]
    assert windows.endswith("; the 2 shots at deghost one a frame, of its one latent"), windows
    [times] = [message for message in caplog.messages if message.startswith("time at each")]
    for level in ("standard", "enhanced", "maximum", "deghost"):
        assert f"{level} about " in times
    assert times.count("(this job's)") == 1
    assert ", as marked in the cut list about " in times and times.endswith(" (this job's)")
    caplog.clear()
    assert upscale(tmp_path, source, "out", *options) == 0
    content = json.loads((tmp_path / "out" / "manifest.json").read_text())
    settings = content["settings"]
    assert settings["cuts"] == [3, 4]
    assert settings["cut_levels"] == [[0, "deghost"], [4, "deghost"]]
    assert list(settings).index("cut_levels") == list(settings).index("cuts") + 1
    # Its frames alone have their own tiles in the plan (shot_plan.plan's `alone`), the pins'
    # here: a job of packed shots with a shot of one frame among them has none
    # (tests/test_cli_run.py's JOB_SHOTS).
    assert {"frame_encode_tiles", "frame_decode_tiles"} <= set(content["plan"])
    tags = stream_tags_of(tmp_path / "out" / "seg_000000.mkv")
    assert tags["SEEDVR2X_QUALITY"] == "maximum"
    assert tags["SEEDVR2X_MARKED_LEVELS"] == "deghost:2"
    expected = hashlib.sha256(b"0 deghost\n3\n4 deghost\n").hexdigest()
    assert tags["SEEDVR2X_CUTS_SHA256"] == expected


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("quality", "listed"),
    [
        ("deghost", "0 standard\n3\n"),
        ("maximum", "3 deghost\n4 deghost\n"),
        ("standard", "3\n4 deghost\n"),
    ],
)
def test_plan_file_says_each_levels_time_where_the_packed_shots_are_one_window_each(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    quality: str,
    listed: str,
) -> None:
    # The packed shots, of 3 and 1 frames or 3 alone, each in one window: the plan's cap is the
    # longest of them, 2 latents, which lays out no shot of 21 frames (shots.window_layout: "windows
    # of 2 latents leave none of their own with 2 shared"). Each level's time counted the deghost
    # shot as packed under that cap and --plan failed after the calibration (the review of
    # 2026-12-24); a packed level's shots are each in one window there (main._level_units).
    levels(caplog, logging.INFO)
    source = job(tmp_path, monkeypatch)
    (tmp_path / "marked.txt").write_text(listed)
    options = ("--cuts", "marked.txt", "--quality", quality, "--min-segment", "0.12")
    assert upscale(tmp_path, source, "plan.mkv", *options, "--plan", "plan.txt") == 0
    [times] = [message for message in caplog.messages if message.startswith("time at each")]
    for level in ("standard", "enhanced", "maximum", "deghost"):
        assert f"{level} about " in times, times
    assert ", as marked in the cut list about " in times and times.endswith(" (this job's)")
    assert read_cuts(tmp_path / "plan.txt") == read_cuts(tmp_path / "marked.txt")


def test_each_levels_units_take_the_plans_cap_where_pinned_or_where_it_split_a_shot() -> None:
    # main._level_units on test_cli_run.py's shots, 3, 1 and 21 frames (6 latents), the plan
    # stood in by its window cap alone, against timing.units_of laid out by the cap or by none.
    shots = [Shot(start, end) for start, end in SHOTS]
    segments = [OutputSegment("seg_000000", 0, 4), OutputSegment("seg_000001", 4, 25)]
    target = (48, 80)

    def plan(window: int | None) -> Plan:
        return Plan(window)

    def units(level: str, job: list[str], window: int | None, pinned: bool = False) -> list[Any]:
        found = main._level_units(  # pyright: ignore[reportPrivateUsage]
            shots, segments, level, job, plan(window), target, pinned=pinned
        )
        return list(found)

    def laid(level: str, window: int | None) -> list[Any]:
        per_latent = tokens(target, 1)
        return units_of(
            shots, segments, QUALITY[level], window, per_latent, each_frame=each_frame(level)
        )

    # The packed shots whole, of 3 and 1 frames: the cap is the longest's, 2 latents, which lays
    # out no shot of 21 frames; a packed level's shots are each in one window.
    mixed = ["standard", "standard", "deghost"]
    with pytest.raises(ValueError, match="windows of 2 latents leave none of their own"):
        laid("standard", 2)
    for level in QUALITY:
        expected = laid(level, 2 if each_frame(level) else None)
        assert units(level, mixed, 2) == expected, level
    # A packed shot split, the shot of 21 frames under 5 latents: its cap is the card's word, and
    # every packed level takes it, more windows than in one.
    split = ["standard", "deghost", "maximum"]
    for level in QUALITY:
        assert units(level, split, 5) == laid(level, 5), level
    assert units("standard", split, 5) != laid("standard", None)
    # The packed shots whole under --window 5, the pin itself the plan's cap: every level laid
    # out by it, as a job at that level runs it, where without the pin the shot of 21 frames is
    # one window (the review of fix-tmp, L1, 2026-12-24).
    for level in QUALITY:
        assert units(level, mixed, 5, pinned=True) == laid(level, 5), level
    assert units("standard", mixed, 5, pinned=True) != laid("standard", None)
    assert units("standard", mixed, 5) == laid("standard", None)
    # One level for every shot: as before, its units laid out by the plan's cap, or for a packed
    # level by none where the plan is a frame's (every shot at deghost, its window a latent).
    for job_level in QUALITY:
        for window in (None, 5, 7) if not each_frame(job_level) else (1,):
            job = [job_level] * len(shots)
            for level in QUALITY:
                before = None if each_frame(job_level) and not each_frame(level) else window
                assert units(level, job, window) == laid(level, before), (job_level, level, window)


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("quality", "listed", "shots", "quality_line"),
    [
        # Every shot marked deghost under --quality maximum: deghost by the marks, not by
        # --quality, and no shot the list doesn't mark.
        (
            "maximum",
            "0 deghost\n3 deghost\n4 deghost\n",
            "plan: shots: 3, the longest of 21 frames, each frame a latent of its own (each marked"
            " deghost in the cut list)",
            "plan: quality: by the cut list's marks, deghost for 3 shots (each frame on its own):"
            " 3 runs in all, each shot's at its level",
        ),
        # Every shot deghost at --quality deghost, two by --quality and one by its mark.
        (
            "deghost",
            "3 deghost\n4\n",
            "plan: shots: 3, the longest of 21 frames, each frame a latent of its own (--quality"
            " deghost and the cut list's marks)",
            "plan: quality: by the cut list's marks, deghost for 3 shots (each frame on its own,"
            " --quality's, every shot the list doesn't mark): 3 runs in all, each shot's at its"
            " level",
        ),
        # Every shot marked, a mark equal to --quality among them: still a mark, --quality's
        # level no unmarked shot's.
        (
            "standard",
            "0 standard\n3 standard\n4 enhanced\n",
            None,
            "plan: quality: by the cut list's marks, standard for 2 shots (one run a shot),"
            " enhanced for 1 shot (2 runs a shot, each frame from its best run): 4 runs in all,"
            " each shot's at its level",
        ),
    ],
)
def test_the_plans_words_where_every_shot_is_marked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    quality: str,
    listed: str,
    shots: str | None,
    quality_line: str,
) -> None:
    levels(caplog, logging.INFO)
    source = job(tmp_path, monkeypatch)
    (tmp_path / "marked.txt").write_text(listed)
    options = ("--cuts", "marked.txt", "--quality", quality, *PINNED, "--plan", "plan.txt")
    assert upscale(tmp_path, source, "out", *options) == 0
    lines = plan_lines(caplog)
    if shots is not None:
        assert shots in lines, lines
    assert any(line.startswith(quality_line) for line in lines), lines


@pytest.mark.usefixtures("stand_in")
def test_a_list_with_no_mark_gives_the_settings_and_the_hash_of_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No mark: no key, the hash of the numbers alone; the same list marked differs by the key
    # alone, value for value.
    source = job(tmp_path, monkeypatch)
    assert upscale(tmp_path, source, "plain", "--cuts", "cuts.txt", *WINDOW, *PINNED) == 0
    (tmp_path / "marked.txt").write_text("3 maximum\n4\n")
    assert upscale(tmp_path, source, "marked", "--cuts", "marked.txt", *WINDOW, *PINNED) == 0
    plain = json.loads((tmp_path / "plain" / "manifest.json").read_text())["settings"]
    marked = json.loads((tmp_path / "marked" / "manifest.json").read_text())["settings"]
    assert "cut_levels" not in plain
    assert {key: value for key, value in marked.items() if key != "cut_levels"} == plain
    tags = stream_tags_of(tmp_path / "plain" / "seg_000000.mkv")
    assert tags["SEEDVR2X_CUTS_SHA256"] == hashlib.sha256(b"3\n4\n").hexdigest()
    assert tags["SEEDVR2X_CUTS_SHA256"] == record.cuts_sha256([3, 4])
    assert "SEEDVR2X_MARKED_LEVELS" not in tags


@pytest.mark.usefixtures("stand_in")
def test_plan_file_writes_the_marks_back_and_says_how_to_mark_a_shot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A list given: its marks on their cuts' lines, `<frame> <time> <level>`, the first shot's a
    # line `0 <level>`, read back as given; the header says how to mark a shot, none of its lines
    # beginning with a digit.
    source = job(tmp_path, monkeypatch)
    (tmp_path / "marked.txt").write_text("0 enhanced\n3 0.4 deghost\n4\n")
    plan = tmp_path / "plan.txt"
    options = ("--cuts", "marked.txt", *WINDOW, *PINNED, "--plan", str(plan))
    assert upscale(tmp_path, source, "out", *options) == 0
    text = plan.read_text().splitlines()
    body = [line for line in text if not line.startswith("#")]
    assert body == ["0 enhanced", "3 0:00:00.120 deghost", "4 0:00:00.160"]
    assert read_cuts(plan) == ([3, 4], {0: "enhanced", 3: "deghost"})
    header = " ".join(line.removeprefix("# ") for line in text if line.startswith("#"))
    assert (
        "A level's name (standard, enhanced, maximum, deghost) at the end of a cut's line runs the"
        " shot from that cut at that level, every other shot at --quality's; a line `0 LEVEL`"
        " marks the first shot. A mark changed is another job once a unit is made."
    ) in header
    assert "seedvr2x reads the frame number, and a level's name after it" in header
    assert not [line for line in text if line.removeprefix("# ")[:1].isdigit() and line[:1] == "#"]
    # Planned again from that file: the same marks, the plan as it was.
    assert upscale(tmp_path, source, "out", "--cuts", str(plan), *WINDOW, *PINNED) == 0
    settings = json.loads((tmp_path / "out" / "manifest.json").read_text())["settings"]
    assert settings["cut_levels"] == [[0, "enhanced"], [3, "deghost"]]


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize("plan", [False, True], ids=["run", "plan"])
def test_window_caps_the_shots_with_windows_and_is_refused_where_none_has(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    plan: bool,
) -> None:
    # At deghost with a shot marked maximum, --window caps that shot's windows; every shot at
    # deghost, by --quality or by its mark, refuses it before anything is made.
    levels(caplog, logging.INFO)
    source = job(tmp_path, monkeypatch)
    planning = ("--plan", "plan.txt") if plan else ()
    (tmp_path / "one.txt").write_text("3\n4 maximum\n")
    options = ("--cuts", "one.txt", "--quality", "deghost", *WINDOW, *PINNED, *planning)
    assert upscale(tmp_path, source, "out", *options) == 0
    content = json.loads((tmp_path / "out" / "manifest.json").read_text())
    third = content["shots"][2]
    assert third["windows"] == [[0, 4], [2, 6]]
    assert [entry.get("windows") for entry in content["shots"][:2]] == [None, None]
    caplog.clear()
    (tmp_path / "none.txt").write_text("0 deghost\n3 deghost\n4 deghost\n")
    before = sorted(path.name for path in tmp_path.iterdir())
    refused = ("--cuts", "none.txt", "--quality", "maximum", *WINDOW, *PINNED, *planning)
    assert upscale(tmp_path, source, "refused", *refused) == 1
    assert (
        "--window: every shot is at deghost, each frame one latent in the DiT, with no windows to"
        " cap; run without --window, or mark some shots at a level with windows in the cut list"
    ) in caplog.text
    assert "first pass" not in caplog.text and "plan: " not in caplog.text
    assert not (tmp_path / "refused").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == before


@pytest.mark.usefixtures("stand_in")
def test_a_marked_shots_later_runs_are_counted_in_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A shot of 18 frames, 6 latents, runs two windows of 4 under --window 5; its runs from frames
    # 1 to 3, of 15 to 17 frames and 5 latents, one window of 5 (shot_plan.plan's `runs`). Marked
    # maximum, the plan counts them, its longest window 5 where at standard it is 4: the windows
    # line and the plan's record say it, the shot's own windows as before.
    levels(caplog, logging.INFO)
    source = job(tmp_path, monkeypatch)
    (tmp_path / "plain.txt").write_text("7\n")
    (tmp_path / "marked.txt").write_text("7 maximum\n")
    said: dict[str, list[str]] = {}
    for name in ("plain", "marked"):
        caplog.clear()
        options = ("--cuts", f"{name}.txt", *WINDOW, *PINNED, "--plan", f"{name}_plan.txt")
        assert upscale(tmp_path, source, name, *options) == 0
        said[name] = [line for line in plan_lines(caplog) if line.startswith("plan: windows: ")]
        content = json.loads((tmp_path / name / "manifest.json").read_text())
        assert content["shots"][1]["windows"] == [[0, 4], [2, 6]]
        longest = content["plan"]["memory"]["longest_window"]
        assert longest == (4 if name == "plain" else 5)
    assert said["plain"] == [
        "plan: windows: 5 latents at most (17 frames), the longest run 4 latents, pinned by"
        " --window: 1 of 2 shots in one window, 1 join; a longer window, fewer joins; --window N"
        " caps them"
    ]
    assert said["marked"] == [
        "plan: windows: 5 latents at most (17 frames), pinned by --window: 1 of 2 shots in one"
        " window, 1 join; a longer window, fewer joins; --window N caps them"
    ]


def test_a_refusal_one_run_a_shot_plans_names_the_level_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The review's 4K refusal (one shot of 18 frames at maximum, 9.83 GiB free), which one run a
    # shot plans (PlanError.one_run), given as the job's plan's refusal: the run's error names
    # the level first, the mark of the shot the cut list marks maximum, or --quality standard
    # where the shots take --quality's (main._level_first, judged on the stand-in's own plan).
    with pytest.raises(PlanError) as refused:
        shot_plan.plan(
            round(9.83 * GIB), (2160, 3840), [Shot(0, 18)], Pins(), None, split=True, runs=[4]
        )

    def naming(*arguments: object, **options: object) -> None:
        raise refused.value

    monkeypatch.setattr(planner, "plan_naming", naming)
    source_path = job(tmp_path, monkeypatch)
    (tmp_path / "marked.txt").write_text("7 maximum\n")
    (tmp_path / "plain.txt").write_text("7\n")
    for name, options, way in (
        (
            "marked",
            (),
            "the shot at frame 7 marked standard in the cut list plans it, that shot run once",
        ),
        ("plain", ("--quality", "maximum"), "--quality standard plans it, each shot run once"),
    ):
        caplog.clear()
        assert upscale(tmp_path, source_path, name, "--cuts", f"{name}.txt", *options) == 1
        (error,) = errors(caplog)
        assert (
            f"the driver reports 9.83 GiB free: {way}; or the largest output that fits there is"
            " --resolution 1936, about 3440x1936"
        ) in error


def run_shot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Any]:
    """One shot of 150 frames, 39 latents, at --quality maximum: its later runs, 38 latents,
    run windows of 20 under a cap of 20 where the shot runs 15, 14 and 14 (shot_plan.plan's
    `runs`). The planner's per-token figure patched, the stand-in's frames being tiny, so that
    each latent of a window takes about 1.6 GiB; `holds(n)` the memory free where the DiT's
    phase holds windows of n latents with every block swapped."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cuts.txt").write_text("")
    monkeypatch.setattr(peaks, "PER_TOKEN", peaks.PER_TOKEN * 200)

    def holds(latents: int) -> int:
        return peaks.dit_peak(PADDED, latents, peaks.BLOCKS, False) + planner.MARGIN

    return source(tmp_path / "in.mkv", 150), holds


def test_a_resumes_early_check_counts_every_runs_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A job at maximum recorded with a cap of 20 (its later runs' windows of 20), stopped, then
    # resumed where the card holds windows of 17: the early reading (main._early_memory) judges
    # the record with every run's windows, and warns; by the shot's own windows, 15, it would
    # have said nothing.
    source_path, holds = run_shot(tmp_path, monkeypatch)
    options = ("--cuts", "cuts.txt", "--quality", "maximum")
    free_memory(monkeypatch, holds(20))
    steps.stop = "window 0:1"
    stopped(tmp_path, source_path, "out", *options)
    started = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert started["plan"]["window"] == 20
    assert started["plan"]["memory"]["longest_window"] == 20
    steps.stop = None
    free_memory(monkeypatch, holds(17))
    early_card(monkeypatch, holds(17) + memory.CONTEXT)
    caplog.clear()
    assert upscale(tmp_path, source_path, "out", *options) == 1
    assert any("does not hold the recorded plan" in message for message in caplog.messages)


def test_a_resume_planned_again_counts_every_runs_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The same job resumed with --accept-env-change where the card holds windows of 14: planned
    # again (planner.plan_again) with every run's windows, a cap of 14, the later runs' windows
    # of 14 and the shot's 13; by the shot's own windows the cap would have been 12.
    source_path, holds = run_shot(tmp_path, monkeypatch)
    options = ("--cuts", "cuts.txt", "--quality", "maximum")
    free_memory(monkeypatch, holds(20))
    steps.stop = "window 0:1"
    stopped(tmp_path, source_path, "out", *options)
    free_memory(monkeypatch, holds(14))
    steps.stop = "window 0:1#2"
    caplog.clear()
    stopped(tmp_path, source_path, "out", *options, "--accept-env-change")
    assert any("planned again for what is left" in message for message in caplog.messages)
    changed = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert changed["plan"]["window"] == 14
    assert changed["plan"]["memory"]["longest_window"] == 14


def test_a_stop_inside_a_marked_shot_resumes_as_the_uninterrupted_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
) -> None:
    # Stopped at the first frame's window of the third shot, marked deghost, its encode made,
    # after the first segment's two shots of two levels are made: the resume makes the rest, its
    # masters the uninterrupted job's.
    source = job(tmp_path, monkeypatch)
    (tmp_path / "marked.txt").write_text("3 maximum\n4 deghost\n")
    options = ("--cuts", "marked.txt", "--quality", "enhanced", *WINDOW, *PINNED)
    assert upscale(tmp_path, source, "whole", *options, "--color-correction", "split") == 0
    uninterrupted = frames_of(tmp_path / "whole")
    steps.calls.clear()
    steps.stop = "window 4:0"
    stopped(tmp_path, source, "out", *options, "--color-correction", "split")
    content = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert [segment["finished"] for segment in content["segments"]] == [True, False]
    assert content["shots"][2]["encoded"] is True
    steps.stop = None
    steps.calls.clear()
    assert upscale(tmp_path, source, "out", *options, "--color-correction", "split") == 0
    # No encode again: the third shot's 21 frames, each in a window of its own, then its decode.
    assert [call for call in steps.calls if not call.startswith("decode")] == ["window 4:0"] * 21
    assert frames_of(tmp_path / "out") == uninterrupted
    assert not (tmp_path / "out" / "resume").exists()


def test_a_stop_inside_a_segment_of_two_levels_resumes_as_the_uninterrupted_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
) -> None:
    # The first segment's two shots, of 6 frames each, at enhanced and marked deghost: stopped at
    # the second's third frame's window, the first's runs made and the second's encode and two
    # frames' windows: the resume makes the rest of the segment, nothing made again (resume._kept
    # sorting the units by each run's level), its masters the uninterrupted job's.
    from test_cli_run import source as made

    job(tmp_path, monkeypatch)
    source = made(tmp_path / "longer.mkv", LONGER_FRAMES)
    (tmp_path / "marked.txt").write_text("6 deghost\n12\n")
    options = ("--cuts", "marked.txt", "--quality", "enhanced", *WINDOW, *LONGER_PINS)
    assert upscale(tmp_path, source, "whole", *options) == 0
    uninterrupted = frames_of(tmp_path / "whole", LONGER_FRAMES)
    steps.calls.clear()
    steps.stop = "window 6:0#3"
    stopped(tmp_path, source, "out", *options)
    made_first = list(steps.calls)
    assert made_first[:2] == ["encode 0", "window 0:0"] and made_first[-1] == "window 6:0"
    content = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert [(s["start"], s["end"]) for s in content["segments"]] == [(0, 12), (12, 37)]
    assert [segment["finished"] for segment in content["segments"]] == [False, False]
    first, second = content["shots"][:2]
    assert first["encoded"] is True and all(run["encoded"] for run in first["runs"])
    assert (second["encoded"], second["windows_done"]) == (True, 2)
    steps.stop = None
    steps.calls.clear()
    assert upscale(tmp_path, source, "out", *options) == 0
    # Nothing of the first shot again, the second's four frames left, then the segment's decode.
    resumed = [call for call in steps.calls if not call.startswith(("decode", "encode 12"))]
    assert resumed[:4] == ["window 6:0"] * 4
    assert not any(call.startswith(("encode 0", "encode 6", "window 0:")) for call in resumed)
    assert frames_of(tmp_path / "out", LONGER_FRAMES) == uninterrupted
    assert not (tmp_path / "out" / "resume").exists()


def test_a_mark_changed_is_planned_again_before_a_unit_and_another_job_after(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    # DESIGN.md: "A changed mark is a change of the cut list: before a unit is made, the plan is
    # made again from the record, with no decode; after, it is another job".
    from media import source as examined

    levels(caplog, logging.INFO)
    source = job(tmp_path, monkeypatch)
    scans: list[Path] = []
    scan = examined.scan

    def counted(path: Path, *rest: Any, **options: Any) -> object:
        scans.append(path)
        return scan(path, *rest, **options)

    monkeypatch.setattr(examined, "scan", counted)
    (tmp_path / "marked.txt").write_text("3 deghost\n4\n")
    options = ("--cuts", "marked.txt", *WINDOW, *PINNED)
    assert upscale(tmp_path, source, "out", *options, "--plan", "plan.txt") == 0
    assert len(scans) == 1
    # Marked otherwise before a unit: planned again from the record, no first pass again.
    (tmp_path / "marked.txt").write_text("3 maximum\n4\n")
    caplog.clear()
    assert upscale(tmp_path, source, "out", *options, "--plan", "plan.txt") == 0
    assert len(scans) == 1
    assert 'settings.cut_levels[0][1]: "deghost" -> "maximum"' in caplog.text
    settings = json.loads((tmp_path / "out" / "manifest.json").read_text())["settings"]
    assert settings["cut_levels"] == [[3, "maximum"]]
    # A unit made, then marked otherwise again: another job, its line naming the marks' key.
    steps.stop = "window 0:0"
    stopped(tmp_path, source, "out", *options)
    (tmp_path / "marked.txt").write_text("3\n4\n")
    caplog.clear()
    steps.stop = None
    assert upscale(tmp_path, source, "out", *options) == 1
    assert "another job than the one asked" in caplog.text
    assert 'settings.cut_levels: [[3, "maximum"]] -> null' in caplog.text
    assert len(scans) == 1


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("quality", "listed", "free", "taken", "way"),
    [
        # The job at standard, which keeps none, its 11-frame shot marked maximum, which keeps 9
        # frames: its mark is what the user lowers, the other shots at their levels.
        (
            "standard",
            "5\n6 maximum\n",
            9,
            "its shot of 11 frames: 0.00 GiB of frames kept between its runs at its level, maximum",
            "mark its shot at a lower level in the cut list (standard none, enhanced keeps"
            " 0.00 GiB)",
        ),
        # The first shot, of 5 frames, marked maximum too, which keeps 4 frames whatever the
        # 11-frame shot's mark: standard for that shot still keeps those.
        (
            "standard",
            "0 maximum\n5\n6 maximum\n",
            9,
            "its shot of 11 frames: 0.00 GiB of frames kept between its runs at its level, maximum",
            "mark its shot at a lower level in the cut list (standard keeps 0.00 GiB, enhanced"
            " keeps 0.00 GiB)",
        ),
        # The shot that keeps the most unmarked, at --quality maximum, the 11-frame shot marked
        # standard: --quality is what the user lowers.
        (
            "maximum",
            "5\n6 standard\n",
            4,
            "its shot of 5 frames: 0.00 GiB of frames kept between its runs at --quality maximum",
            "take a lower --quality, which the shots the list marks don't follow (standard none,"
            " enhanced keeps 0.00 GiB)",
        ),
        # Unmarked at maximum, the first shot marked enhanced, which keeps 4 frames whatever
        # --quality: standard still keeps those.
        (
            "maximum",
            "0 enhanced\n5\n6\n",
            9,
            "its shot of 11 frames: 0.00 GiB of frames kept between its runs at --quality maximum",
            "take a lower --quality, which the shots the list marks don't follow (standard keeps"
            " 0.00 GiB, enhanced keeps 0.00 GiB)",
        ),
    ],
)
def test_the_disk_a_shot_keeps_is_counted_at_its_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    quality: str,
    listed: str,
    free: int,
    taken: str,
    way: str,
) -> None:
    # test_cli_runs.py's disk short of the kept frames (shots of 5, 1 and 11 frames), a byte
    # under what the shot that keeps the most keeps at its level: refused, the way out naming
    # what the user changes, its mark or --quality, each level offered counted per shot at the
    # level each shot would then take (a marked shot keeps its mark whatever --quality).
    from test_cli_run import source as made
    from test_cli_runs import KEPT_BYTES, short_disk
    from test_cli_runs import listed as written

    from seedvr2x import model

    levels(caplog, logging.INFO)
    original = made(tmp_path / "in.mkv", 17)
    cuts = written(tmp_path, "cuts.txt", listed)
    options = ("--cuts", cuts, "--quality", quality)
    with monkeypatch.context() as patch:
        short_disk(patch, free * KEPT_BYTES - 1)
        patch.setattr(model, "load_models", lambda *a: pytest.fail("the models loaded"))
        assert upscale(tmp_path, original, "out", *options) == 1
        said = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR][-1]
        assert f"{taken}; make room there" in said
        assert f"or {way}" in said
    # With the room, it runs.
    assert upscale(tmp_path, original, "out", *options) == 0


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("quality", "listed", "alone", "frame_plan"),
    [
        # A shot marked deghost: frames alone timed, the plan not a frame's.
        ("maximum", "3 deghost\n4\n", True, False),
        # Every shot at deghost, one by its mark: the plan a frame's.
        ("deghost", "3\n4\n", True, True),
        ("deghost", "0 maximum\n3\n4\n", True, False),
        ("standard", "3 enhanced\n4\n", False, False),
    ],
)
def test_the_calibration_times_frames_alone_where_a_shot_takes_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quality: str,
    listed: str,
    alone: bool,
    frame_plan: bool,
) -> None:
    # The calibration times the frames alone where any shot takes them, and its passes over 5 and
    # 13 frames keep their scratch in memory only where every shot does (calibrate's frame_plan).
    import calibration

    source = job(tmp_path, monkeypatch)
    (tmp_path / "marked.txt").write_text(listed)
    told: list[dict[str, Any]] = []
    calibrate = calibration.calibrate

    def recorded(*arguments: Any, **options: Any) -> Any:
        told.append(options)
        return calibrate(*arguments, **options)

    monkeypatch.setattr(calibration, "calibrate", recorded)
    window = () if frame_plan else WINDOW
    options = ("--cuts", "marked.txt", "--quality", quality, *window, *PINNED)
    assert upscale(tmp_path, source, "out", *options) == 0
    assert [(each["alone"], each["frame_plan"]) for each in told] == [(alone, frame_plan)]


def test_the_quality_line_and_the_compiled_shapes_by_each_shots_level() -> None:
    # The quality line of marked shots: each level with its count, --quality's said, the runs in
    # all, the most a shot keeps (the 21-frame shot at maximum, 16 frames of 1080p at 16 bits,
    # 199,065,600 bytes); a list of one level for every shot planned as that level.
    import planner
    from seedvr2x.passes import Plan, Tiles

    shots = [Shot(0, 3), Shot(3, 4), Shot(4, 25)]
    said = planner._quality_said(  # pyright: ignore[reportPrivateUsage]
        shots, (1080, 1920), "standard", ["enhanced", "standard", "maximum"]
    )
    assert said == (
        "quality: by the cut list's marks, standard for 1 shot (one run a shot, --quality's, every"
        " shot the list doesn't mark), enhanced for 1 shot (2 runs a shot, each frame from its best"
        " run), maximum for 1 shot (4 runs a shot, each frame from its best run): 7 runs in all,"
        " each shot's at its level; 0.19 GiB of frames on disk for the shot that keeps the most"
    )
    alone = planner._quality_said(  # pyright: ignore[reportPrivateUsage]
        shots, (1080, 1920), "deghost", ["deghost", "deghost", "standard"]
    )
    assert alone.endswith(": 3 runs in all, each shot's at its level")
    # Every shot marked, the mark of the first equal to --quality: no shot is --quality's.
    marked = planner._quality_said(  # pyright: ignore[reportPrivateUsage]
        shots, (1080, 1920), "standard", ["standard", "standard", "maximum"], 0
    )
    assert marked.startswith(
        "quality: by the cut list's marks, standard for 2 shots (one run a shot), maximum for 1"
        " shot (4 runs a shot, each frame from its best run): 6 runs in all"
    )
    # The compiled shapes of shots at their levels: each planned shot's runs (planned_runs).
    plan = Plan(5, Tiles(1024), Tiles(1024), compile_vae=True)
    for level in QUALITY:
        assert planner.compile_shapes(plan, (1080, 1920), shots, [QUALITY[level]] * 3) == (
            planner.compile_shapes(plan, (1080, 1920), shots, QUALITY[level])
        )


@needs_ffmpeg
@pytest.mark.parametrize("looking", [False, True], ids=["run", "plan"])
def test_a_job_of_marked_levels_planned_again_says_each_kind_s_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
    looking: bool,
) -> None:
    # Design, 2026-12-04 (W4): a job of packed shots and a shot marked deghost (shots of 3, 1 and
    # 21 frames, the last marked), its shape planned again with the plan's own tiles and a frame
    # alone's encode tile changed: the packed runs' colour drift and the frames alone's other
    # draw, each once, the packed run's first, joined; in the run's warning and in --plan's.
    def both_changed(plan: Plan) -> Plan:
        frames = FrameTiles(Tiles(96), plan.frame_decode_tiles)
        return replace(plan, encode_tiles=Tiles(96), frame_tiles=frames)

    options = ("--cuts", "cuts.txt", "--min-segment", "0.12")
    said = reshaped_said(
        *(tmp_path, monkeypatch, steps, caplog, options, both_changed, looking),
        cuts="3\n4 deghost\n",
    )
    assert [line for line in said if DRIFT in line] == [
        f"{DRIFT}: smaller tiles drift slightly in colour, which --color-correction split corrects"
        " for the most part; a frame encoded in other tiles is drawn a little differently"
    ]
