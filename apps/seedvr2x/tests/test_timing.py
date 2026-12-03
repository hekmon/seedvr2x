"""A job's times (timing.py, calibration.py; DESIGN.md, Memory planner, Time
estimates), on the CPU: the models and their correction, the job's units and their estimate, the
progress line's words, --plan's ending, and the calibration on steps that move a clock of their
own."""

import logging
import os
import re
import sys
import tempfile
import time
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import pytest
import torch
from levels import levels
from posix_only import TZSET

import calibration
import run
import timing
from calibration import FIRST, FRAMES, SHORT, Calibrated, calibrate
from job import OutputSegment, shot_runs
from media.checksums import read_checksums
from scratch import Scratch
from seedvr2x import peaks
from seedvr2x.frames import padded_size
from seedvr2x.passes import FrameTiles, Plan, Tiles
from seedvr2x.shots import Shot, shot_layout
from seedvr2x.tilegrid import SCRATCH
from shot import Correction
from timing import (
    RATIOS,
    Clock,
    Kind,
    Model,
    Progress,
    Unit,
    assembly_seconds,
    disk_rate,
    ending,
    job_times,
    run_name,
    tokens,
    units_of,
    would_end,
)

posix_time: Any = time

# An encode at 2 s and 0.5 s a frame, a window at 1 s and 0.25 ms a token, a decode at 3 s and
# 1.5 s a frame.
MODELS: dict[Kind, Model] = {
    "encode": Model(2.0, 0.5),
    "window": Model(1.0, 0.00025),
    "decode": Model(3.0, 1.5),
}

# The terms a unit pays besides its kind: entering the DiT's phase and the decode's, a constant,
# and the noise's draw, a rate per token. None for the encode's phase: its change is in the
# encode's own model (timing.ENTER).
TERMS: dict[Kind, Model] = {
    "enter-dit": Model(1.5, 0.0),
    "enter-decode": Model(0.7, 0.0),
    "draw": Model(0.0, 0.001),
}

START = datetime(2026, 10, 21, 10, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def zone_utc() -> Generator[None]:
    """The local zone, which a job's end is said in (timing.ending), set to UTC for every test
    here, unless a test sets another; the process's given back."""
    yield from zone("UTC")


def zone(name: str) -> Generator[None]:
    if sys.platform == "win32":  # no time.tzset there: the tests that read the zone are TZSET's
        yield
        return
    before = os.environ.get("TZ")
    os.environ["TZ"] = name
    posix_time.tzset()
    try:
        yield
    finally:
        if before is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = before
        posix_time.tzset()


@TZSET
def test_ending_across_a_change_of_the_clock() -> None:
    # Paris's clock goes back from 03:00 CEST to 02:00 CET on 2026-10-25: two hours after 01:30
    # CEST, it shows 02:30 (a review's finding: the offset of the start kept, it said 03:30).
    for _ in zone("Europe/Paris"):
        start = datetime(2026, 10, 25, 1, 30).astimezone()
        assert timing.ending(start, 2 * 3600) == "02:30"


def test_model_at() -> None:
    assert Model(2.0, 0.5).at(13) == 8.5
    assert Model(0.0, 0.25).at(0) == 0.0


def test_a_constant_plus_a_rate() -> None:
    clock = Clock(MODELS)
    assert clock.estimate("encode", 13) == 2.0 + 0.5 * 13
    assert clock.estimate("window", 16_560) == 1.0 + 0.00025 * 16_560
    assert clock.estimate("decode", 13) == 3.0 + 1.5 * 13


@pytest.mark.parametrize(("frames", "padded"), [(1, 1), (2, 5), (6, 9), (13, 13), (14, 17)])
def test_frames_as_the_vae_takes_them(frames: int, padded: int) -> None:
    # The VAE encodes and decodes a shot padded to 4n + 1 frames (frames.padded_length): a shot of
    # 6 frames takes a shot of 9's time. A window's size is in tokens, taken as it is.
    clock = Clock(MODELS)
    assert clock.estimate("encode", frames) == 2.0 + 0.5 * padded
    assert clock.estimate("decode", frames) == 3.0 + 1.5 * padded
    assert clock.estimate("window", frames) == 1.0 + 0.00025 * frames


def test_nothing_known_nothing_estimated() -> None:
    clock = Clock()
    assert [clock.estimate(kind, 13) for kind in timing.KINDS] == [None, None, None]
    assert not clock.calibrated and not clock.knows("encode")
    assert clock.record() == {}


def test_a_term_nothing_measured_adds_nothing() -> None:
    # A kind unknown has no estimate; a term unknown costs 0 s, so that a clock without it
    # estimates a unit by its kind alone.
    clock = Clock()
    assert clock.estimate("window", 1_000) is None
    assert [clock.estimate(term, 1_000) for term in timing.TERMS] == [0.0] * 3
    assert not clock.knows("draw")
    known = Clock(TERMS)
    assert known.estimate("enter-dit", 1) == 1.5
    # No term for the encode's phase: its change is in the encode's model.
    assert "enter-encode" not in timing.TERMS
    assert known.estimate("draw", 900) == pytest.approx(0.9)
    # Terms are not padded as frames are.
    assert known.estimate("enter-decode", 7) == pytest.approx(0.7)
    assert known.estimate("window", 1_000) is None
    assert known.record()["draw"] == {"constant": 0.0, "rate": 0.001, "correction": 1.0, "units": 0}


def test_a_kind_nothing_calibrated_takes_its_first_unit_by_its_rate() -> None:
    # "any other run takes its first units' times".
    clock = Clock()
    clock.observe("encode", 6, 4.5)  # 6 frames are 9 to the VAE: 0.5 s a frame, no constant
    assert clock.knows("encode") and not clock.knows("window")
    assert clock.estimate("encode", 13) == pytest.approx(6.5)
    assert clock.estimate("window", 4_320) is None
    clock.observe("window", 4_320, 2.16)
    assert clock.estimate("window", 8_640) == pytest.approx(4.32)
    # Its first unit isn't a ratio: the second is the first one.
    assert clock.record()["encode"] == {"constant": 0.0, "rate": 0.5, "correction": 1.0, "units": 1}
    clock.observe("encode", 9, 2 * 4.5)
    assert clock.estimate("encode", 13) == pytest.approx(2 * 6.5)


def test_a_calibration_counts_as_a_first_ratio_of_one() -> None:
    clock = Clock(MODELS)
    assert clock.calibrated
    predicted = 8.5
    # One unit twice as slow: the median of 1 and 2, so that one unit alone doesn't set the
    # correction.
    clock.observe("encode", 13, 2 * predicted)
    assert clock.estimate("encode", 13) == pytest.approx(1.5 * predicted)
    assert clock.estimate("encode", 25) == pytest.approx(1.5 * (2.0 + 0.5 * 25))
    # The other kinds keep theirs.
    assert clock.estimate("decode", 13) == 3.0 + 1.5 * 13


def test_only_the_last_ratios_count() -> None:
    assert RATIOS == 5
    clock = Clock(MODELS)
    # Each ratio is against the model uncorrected, whatever the correction in force.
    for ratio, median in [(10, 5.5), (20, 10), (30, 15), (40, 20)]:
        clock.observe("encode", 13, ratio * 8.5)
        assert clock.estimate("encode", 13) == pytest.approx(median * 8.5), ratio
    # Now 1, 10, 20, 30, 40: the calibration's 1 is still among the last 5; a sixth ratio pushes
    # it out (otherwise the median of six would be 25).
    clock.observe("encode", 13, 50 * 8.5)
    assert clock.estimate("encode", 13) == pytest.approx(30 * 8.5)


def test_a_card_20_percent_slower_stays_20_percent_slower() -> None:
    clock = Clock(MODELS)
    for _ in range(12):
        clock.observe("window", 16_560, 1.2 * (1.0 + 0.00025 * 16_560))
    assert clock.estimate("window", 33_120) == pytest.approx(1.2 * (1.0 + 0.00025 * 33_120))


def test_the_observed_size_is_padded_too() -> None:
    clock = Clock(MODELS)
    # 2 frames are 5 to the VAE: a decode of 2 frames in the time of 5 is on the model.
    clock.observe("decode", 2, 3.0 + 1.5 * 5)
    assert clock.estimate("decode", 5) == 3.0 + 1.5 * 5


def test_record() -> None:
    clock = Clock(MODELS)
    record = clock.record()
    assert record["encode"] == {"constant": 2.0, "rate": 0.5, "correction": 1.0, "units": 0}
    assert record["window"] == {"constant": 1.0, "rate": 0.00025, "correction": 1.0, "units": 0}
    # One dict, kept current: the manifest holding it says the latest at each of its writes.
    for _ in range(2):
        clock.observe("window", 16_560, 1.1 * (1.0 + 0.00025 * 16_560))
    assert clock.record() is record
    assert record["window"] == {
        "constant": 1.0,
        "rate": 0.00025,
        "correction": pytest.approx(1.1),
        "units": 2,
    }
    # A kind nothing calibrated appears with its first unit.
    learnt = Clock()
    record = learnt.record()
    assert record == {}
    learnt.observe("decode", 13, 26.0)
    assert record == {"decode": {"constant": 0.0, "rate": 2.0, "correction": 1.0, "units": 1}}


def test_tokens() -> None:
    # 1080x1920 is padded to 1104x1920 (frames.padded_size): 69 x 120 tokens a latent.
    assert tokens((1080, 1920), 1) == 69 * 120
    assert tokens((1080, 1920), 6) == 6 * 69 * 120
    assert tokens((540, 960), 2) == 2 * 36 * 60
    # Columns padded too when the width isn't a multiple of 16: 1060x1912 to 1088x1936.
    assert tokens((1060, 1912), 3) == 3 * 68 * 121


# Shots of 3, 1 and 21 frames in two segments, as test_cli_run's JOB makes them; windows capped
# at 5 latents, of 100 tokens each.
SHOTS = [Shot(0, 3), Shot(3, 4), Shot(4, 25)]
SEGMENTS = [OutputSegment("seg_000000", 0, 4), OutputSegment("seg_000001", 4, 25)]
LONG = shot_layout(21, 5)  # 6 latents in two windows


def test_the_layout_is_what_the_tests_expect() -> None:
    assert [shot_layout(shot.frames, 5) for shot in SHOTS[:2]] == [[(0, 2)], [(0, 1)]]
    assert len(LONG) == 2 and LONG[-1][1] == 6


def test_units_of_one_run_a_shot() -> None:
    long_windows = [(end - start) * 100 for start, end in LONG]
    expected: list[tuple[timing.Key, str, tuple[tuple[Kind, int], ...]]] = [
        # Each window or decode that changes the phase pays for it, an encode not (its change is in
        # its model); a run's first window, its run's draw (the tokens of its whole latent).
        (("encode", 0), "shot 1/3's encode", (("encode", 3),)),
        (
            ("window", 0, 0),
            "shot 1/3's window 1/1",
            (("enter-dit", 1), ("window", 200), ("draw", 200)),
        ),
        (("encode", 1), "shot 2/3's encode", (("encode", 1),)),
        (
            ("window", 1, 0),
            "shot 2/3's window 1/1",
            (("enter-dit", 1), ("window", 100), ("draw", 100)),
        ),
        (
            ("decode", 0),
            "segment 1/2's decode and write",
            (("enter-decode", 1), ("decode", 3), ("decode", 1)),
        ),
        (("encode", 2), "shot 3/3's encode", (("encode", 21),)),
        (
            ("window", 2, 0),
            "shot 3/3's window 1/2",
            (("enter-dit", 1), ("window", long_windows[0]), ("draw", 600)),
        ),
        # The second window is of the phase the first left the models in.
        (("window", 2, 1), "shot 3/3's window 2/2", (("window", long_windows[1]),)),
        (
            ("decode", 1),
            "segment 2/2's decode and write",
            (("enter-decode", 1), ("decode", 21)),
        ),
    ]
    units = units_of(SHOTS, SEGMENTS, 1, 5, 100)
    assert [(unit.key, unit.name, unit.parts) for unit in units] == expected
    # A unit's phase is its kind's, its terms aside.
    assert [unit.phase for unit in units] == [
        *("encode", "window", "encode", "window", "decode", "encode", "window", "window"),
        "decode",
    ]
    # A segment's decode pays one change of phase, however many runs it holds.
    assert [part for part in units[4].parts if part[0] == "enter-decode"] == [("enter-decode", 1)]
    # Named as the run names a shot.
    assert units[0].name == f"{run_name(0, 3, 0, 1, 0, 1)}'s encode"


def test_units_of_takes_each_run_s_windows_from_the_layouts_given() -> None:
    # A job whose shape was planned again for the memory free keeps runs by the windows they
    # were made under (manifest.layouts): the units are listed by them, not by the plan's cap.
    layouts = [shot_layout(shot.frames, 5) for shot in SHOTS]
    assert units_of(SHOTS, SEGMENTS, 1, 5, 100, layouts=layouts) == units_of(
        SHOTS, SEGMENTS, 1, 5, 100
    )
    layouts[2] = [(0, 6)]
    units = units_of(SHOTS, SEGMENTS, 1, 99, 100, layouts=layouts)
    windows = [unit for unit in units if unit.key[0] == "window" and unit.key[1] == 2]
    assert [unit.name for unit in windows] == ["shot 3/3's window 1/1"]
    assert ("window", 600) in windows[0].parts


def test_units_of_the_first_unit_pays_against_the_start_phase() -> None:
    # The models' phase as the run finds them: a first unit pays unless they are in its phase.
    # The purpose was the first encode's term; an encode has none now (its change is in its
    # model), so it is kept with the first window and the first decode, the units that do.
    for start in (None, "encode", "decode", "dit"):
        assert units_of(SHOTS, SEGMENTS, 1, 5, 100, start=start)[0].parts == (("encode", 3),)
    window_first = units_of(SHOTS[:1], SEGMENTS[:1], 1, 5, 100, encoded=[True], start="encode")
    assert window_first[0].parts[0] == ("enter-dit", 1)
    for start in (None, "encode", "decode"):
        parts = units_of(SHOTS[:1], SEGMENTS[:1], 1, 5, 100, encoded=[True], start=start)[0].parts
        assert parts[0] == ("enter-dit", 1)
    in_dit = units_of(SHOTS[:1], SEGMENTS[:1], 1, 5, 100, encoded=[True], start="dit")
    assert in_dit[0].parts[0] == ("window", 200)
    decode_first = units_of(
        SHOTS[:1], SEGMENTS[:1], 1, 5, 100, encoded=[True], windows_done=[1], start="dit"
    )
    assert decode_first[0].parts[0] == ("enter-decode", 1)
    in_decode = units_of(
        SHOTS[:1], SEGMENTS[:1], 1, 5, 100, encoded=[True], windows_done=[1], start="decode"
    )
    assert in_decode[0].parts[0] == ("decode", 3)
    # And the units after the first, the same.
    after = units_of(SHOTS, SEGMENTS, 1, 5, 100, start="encode")
    assert after[1].parts[0] == ("enter-dit", 1)


def test_units_of_a_resumed_run_s_first_window_draws_the_whole_run() -> None:
    # Run 2's first window is done: its second is the first left, which draws the noise of all
    # 6 latents (shot_pass.sample_windows draws it with the first window made).
    units = units_of(
        SHOTS, SEGMENTS, 1, 5, 100, encoded=[True] * 3, windows_done=[1, 1, 1], start="dit"
    )
    second = next(unit for unit in units if unit.key == ("window", 2, 1))
    assert second.parts == (
        ("enter-dit", 1),  # after the first segment's decode
        ("window", (LONG[1][1] - LONG[1][0]) * 100),
        ("draw", 600),
    )
    # Without a window done, the first window carries the draw and the second doesn't.
    whole = units_of(SHOTS, SEGMENTS, 1, 5, 100, encoded=[True] * 3)
    draws = [unit.key for unit in whole if any(kind == "draw" for kind, _ in unit.parts)]
    assert draws == [("window", 0, 0), ("window", 1, 0), ("window", 2, 0)]


def test_units_of_shots_at_their_own_levels() -> None:
    # DESIGN.md, A level per shot, marked in the cut list: each shot's runs, units and kinds at its
    # level; the first segment holds shots 1 and 2 of two levels, its decode each run's at its
    # shot's. One level for every shot, as a list, gives the units of that level.
    for level, runs in (("standard", 1), ("enhanced", 2), ("maximum", 4)):
        assert units_of(SHOTS, SEGMENTS, 1, 5, 100, levels=[level] * 3) == units_of(
            SHOTS, SEGMENTS, runs, 5, 100
        )
    assert units_of(SHOTS, SEGMENTS, 1, 5, 100, levels=["deghost"] * 3) == units_of(
        SHOTS, SEGMENTS, 1, 5, 100, each_frame=True
    )
    mixed = units_of(SHOTS, SEGMENTS, 1, 5, 100, levels=["maximum", "deghost", "standard"])
    alone = units_of(SHOTS, SEGMENTS, 1, 5, 100, each_frame=True)
    four = units_of(SHOTS, SEGMENTS, 4, 5, 100)
    one = units_of(SHOTS, SEGMENTS, 1, 5, 100)
    # Shot 1 (3 frames) at maximum: its 3 runs, as at maximum; shot 2 (1 frame) alone, as at
    # deghost, its run the 4th of the job; shot 3 (21 frames) one run, the 5th.
    assert [unit.name for unit in mixed if unit.phase == "encode"] == [
        *(unit.name for unit in four if unit.phase == "encode" and int(unit.key[1]) < 3),
        "shot 2/3's encode",
        "shot 3/3's encode",
    ]
    assert [unit.parts for unit in mixed if unit.key[:2] == ("encode", 3)] == [
        (("encode-alone", 1),)
    ]
    assert [unit.name for unit in mixed if unit.key[:2] == ("window", 3)] == [
        unit.name for unit in alone if unit.key[:2] == ("window", 1)
    ]
    assert [unit.name for unit in mixed if unit.key[:2] == ("window", 4)] == [
        unit.name for unit in one if unit.key[:2] == ("window", 2)
    ]
    # The first segment's decode: shot 1's three runs, of 3, 2 and 1 frames, then shot 2's frame
    # alone; the second's shot 3's one run of 21 frames.
    [first] = [unit for unit in mixed if unit.key == ("decode", 0)]
    assert [part for part in first.parts if part[0] != "enter-decode"] == [
        *(("decode", frames) for frames in (3, 2, 1)),
        ("decode-alone", 1),
    ]
    assert mixed[-1].key == ("decode", 1)
    assert [part for part in mixed[-1].parts if part[0] != "enter-decode"] == [("decode", 21)]


def test_units_of_several_runs_a_shot() -> None:
    units = units_of(SHOTS, SEGMENTS, 4, 5, 100)
    # A shot of 3 frames has runs from its frames 0, 1 and 2; one of 1 frame has one; one of 21
    # has four (job.shot_runs).
    counts = [len(shot_runs(shot, 4)) for shot in SHOTS]
    assert counts == [3, 1, 4]
    encodes = [unit for unit in units if unit.phase == "encode"]
    assert [unit.key for unit in encodes] == [("encode", run) for run in range(8)]
    names = [
        f"{run_name(shot, 3, position, counts[shot], offset, 4)}'s encode"
        for shot, offset, position in [
            *((0, offset, offset) for offset in range(3)),
            (1, 0, 0),
            *((2, offset, offset) for offset in range(4)),
        ]
    ]
    assert [unit.name for unit in encodes] == names
    assert names[1] == "shot 1/3, run 2/3 (from its frame 1)'s encode"
    assert names[3] == "shot 2/3, run 1/1 (from its frame 0)'s encode"
    # Each follows a window or the start: no term, its change of phase being in its model.
    assert [unit.parts for unit in encodes] == [
        *((("encode", frames),) for frames in (3, 2, 1, 1, 21, 20, 19, 18))
    ]
    # Each run's first window draws its run's latent: 6 latents of 100 tokens for a 21-frame run.
    draws = [part for unit in units for part in unit.parts if part[0] == "draw"]
    assert draws == [("draw", n * 100) for n in (2, 2, 1, 1, 6, 6, 6, 6)]
    # Each segment's decode, one part to a run, in the order of the runs.
    decodes = [unit for unit in units if unit.phase == "decode"]
    assert [unit.parts for unit in decodes] == [
        (("enter-decode", 1), ("decode", 3), ("decode", 2), ("decode", 1), ("decode", 1)),
        (("enter-decode", 1), ("decode", 21), ("decode", 20), ("decode", 19), ("decode", 18)),
    ]
    # A segment's units come before the next one's, its decode last.
    assert [unit.key for unit in units].index(("decode", 0)) < [unit.key for unit in units].index(
        ("encode", 4)
    )
    assert units[-1].key == ("decode", 1)


def keys(units: list[Unit]) -> list[timing.Key]:
    return [unit.key for unit in units]


def test_units_of_skips_what_a_resume_has_made() -> None:
    everything = keys(units_of(SHOTS, SEGMENTS, 1, 5, 100))
    # A finished segment's units are all gone.
    first = keys(units_of(SHOTS, SEGMENTS, 1, 5, 100, finished=[True, False]))
    assert first == everything[5:]
    second = keys(units_of(SHOTS, SEGMENTS, 1, 5, 100, finished=[False, True]))
    assert second == everything[:5]
    assert units_of(SHOTS, SEGMENTS, 1, 5, 100, finished=[True, True]) == []
    # A run encoded keeps its windows; one with 1 window done keeps only its later one.
    encoded = keys(units_of(SHOTS, SEGMENTS, 1, 5, 100, encoded=[True, False, True]))
    assert encoded == [k for k in everything if k not in {("encode", 0), ("encode", 2)}]
    partly = keys(
        units_of(SHOTS, SEGMENTS, 1, 5, 100, encoded=[True, True, True], windows_done=[0, 0, 1])
    )
    assert partly == [
        *(("window", 0, 0), ("window", 1, 0), ("decode", 0)),
        *(("window", 2, 1), ("decode", 1)),
    ]
    # A run whose windows are all done keeps nothing, its segment's decode still to make.
    done = keys(units_of(SHOTS, SEGMENTS, 1, 5, 100, encoded=[True] * 3, windows_done=[1, 1, 2]))
    assert done == [("decode", 0), ("decode", 1)]
    # A finished segment whose runs' windows are done already takes nothing else with it.
    mixed = keys(
        units_of(SHOTS, SEGMENTS, 1, 5, 100, windows_done=[0, 0, 2], finished=[False, True])
    )
    assert mixed == everything[:5]


def test_job_times() -> None:
    clock = Clock(MODELS)
    units = units_of(SHOTS, SEGMENTS, 1, 5, 100)
    times = job_times(clock, units)
    assert times is not None
    # Runs of 3, 1 and 21 frames, padded to 5, 1 and 21.
    assert times.encode == pytest.approx((2 + 2.5) + (2 + 0.5) + (2 + 10.5))
    windows = sum(1.0 + 0.00025 * 100 * n for n in (2, 1, *(e - s for s, e in LONG)))
    assert times.windows == pytest.approx(windows)
    assert times.decode == pytest.approx((3 + 7.5) + (3 + 1.5) + (3 + 31.5))
    assert times.total == pytest.approx(times.encode + times.windows + times.decode)
    # The longest unit, the second segment's decode and write: how early --until may stop.
    assert times.longest == pytest.approx(34.5)
    assert times.unit == "segment 2/2's decode and write"


def test_job_times_counts_the_terms_in_each_unit_s_phase() -> None:
    units = units_of(SHOTS, SEGMENTS, 1, 5, 100)
    base = job_times(Clock(MODELS), units)
    times = job_times(Clock({**MODELS, **TERMS}), units)
    assert base is not None and times is not None
    # The encodes pay no term (their change is in their model); two decodes each enter their
    # phase, three of the four windows do, and the draws are those of 2, 1 and 6 latents of 100
    # tokens.
    assert times.encode == pytest.approx(base.encode)
    assert times.windows == pytest.approx(base.windows + 3 * 1.5 + 0.001 * 900)
    assert times.decode == pytest.approx(base.decode + 2 * 0.7)
    # The longest unit is still the second segment's decode, with its change of phase.
    assert times.longest == pytest.approx(34.5 + 0.7)
    assert times.unit == "segment 2/2's decode and write"
    # The encodes pay nothing whatever phase the models start in.
    for start in ("encode", "dit", "decode"):
        resumed = units_of(SHOTS, SEGMENTS, 1, 5, 100, start=start)
        after = job_times(Clock({**MODELS, **TERMS}), resumed)
        assert after is not None and after.encode == pytest.approx(base.encode)
    # A job resumed with the models in the DiT's phase, its encodes made, pays two changes into
    # it less: the first window's and the second's, which follow no encode.
    made = units_of(SHOTS, SEGMENTS, 1, 5, 100, start="dit", encoded=[True] * 3)
    held = job_times(Clock({**MODELS, **TERMS}), made)
    assert held is not None and held.encode == 0.0
    assert held.windows == pytest.approx(times.windows - 2 * 1.5)


def test_job_times_need_every_kind() -> None:
    units = units_of(SHOTS, SEGMENTS, 1, 5, 100)
    clock = Clock({"encode": MODELS["encode"], "window": MODELS["window"]})
    assert job_times(clock, units) is None
    clock.observe("decode", 13, 20.0)
    assert job_times(clock, units) is not None
    assert job_times(Clock(), []) == timing.Times(0.0, 0.0, 0.0, 0.0, "")


UNITS = [
    Unit(("encode", 0), "the encode", (("encode", 13),)),  # 8.5 s
    Unit(("window", 0, 0), "the window", (("window", 4_000),)),  # 2 s
    Unit(("decode", 0), "the decode", (("decode", 13), ("decode", 5))),  # 22.5 s + 10.5 s
]


def test_a_unit_s_cost_is_its_parts_left() -> None:
    progress = Progress(Clock(MODELS), UNITS, lambda: START)
    assert progress.cost(("encode", 0)) == 8.5
    assert progress.cost(("decode", 0)) == 33.0
    assert progress.cost(("encode", 7)) is None  # not a unit of the job
    progress.skipped(("decode", 0), "decode", 13)
    assert progress.cost(("decode", 0)) == 10.5
    # A part not in the unit leaves it as it is.
    progress.skipped(("decode", 0), "decode", 99)
    assert progress.cost(("decode", 0)) == 10.5
    progress.skipped(("decode", 0), "decode", 5)
    assert progress.cost(("decode", 0)) is None


def test_made_feeds_the_clock_and_skipped_does_not() -> None:
    clock = Clock(MODELS)
    progress = Progress(clock, UNITS, lambda: START)
    progress.made(("decode", 0), "decode", 13, 2 * 22.5)
    record = clock.record()["decode"]
    assert isinstance(record, dict) and record["units"] == 1
    # What is left of the unit is estimated by the clock as corrected (median of 1 and 2).
    assert progress.cost(("decode", 0)) == pytest.approx(1.5 * 10.5)
    progress.skipped(("decode", 0), "decode", 5)
    assert record["units"] == 1 and progress.cost(("decode", 0)) is None


def test_a_unit_s_terms_are_parts_like_the_rest() -> None:
    key = ("window", 0, 0)
    unit = Unit(key, "the window", (("enter-dit", 1), ("window", 4_000), ("draw", 4_000)))
    clock = Clock({**MODELS, **TERMS})
    progress = Progress(clock, [unit], lambda: START)
    assert progress.cost(key) == pytest.approx(1.5 + 2.0 + 4.0)
    # A term made is fed to the clock, its correction that of its own ratios.
    progress.made(key, "enter-dit", 1, 3.0)
    assert progress.cost(key) == pytest.approx(2.0 + 4.0)
    record = clock.record()["enter-dit"]
    assert isinstance(record, dict) and record["units"] == 1
    assert record["correction"] == pytest.approx(1.5)  # the median of 1 and 2
    progress.skipped(key, "draw", 4_000)
    assert progress.cost(key) == pytest.approx(2.0)


def test_left_sums_what_is_left_and_the_extra() -> None:
    extra: list[float | None] = [None]
    progress = Progress(Clock(MODELS), UNITS, lambda: START, lambda: extra[0])
    assert progress.left() is None  # nothing estimates the assembly yet
    extra[0] = 100.0
    assert progress.left() == 8.5 + 2.0 + 33.0 + 100.0
    progress.skipped(("encode", 0), "encode", 13)
    assert progress.left() == 2.0 + 33.0 + 100.0
    assert Progress(Clock(MODELS), UNITS, lambda: START).left() == 43.5
    assert Progress(Clock(), UNITS, lambda: START).left() is None
    assert Progress(Clock(MODELS), [], lambda: START).left() == 0.0


def test_said_waits_for_the_first_kind_missing() -> None:
    first = Progress(Clock(), UNITS, lambda: START)
    assert first.said() == "the job's time left known once an encode is timed"
    clock = Clock({"encode": MODELS["encode"]})
    assert Progress(clock, UNITS, lambda: START).said() == (
        "the job's time left known once a window is timed"
    )
    clock = Clock({"encode": MODELS["encode"], "window": MODELS["window"]})
    assert Progress(clock, UNITS, lambda: START).said() == (
        "the job's time left known once a decode is timed"
    )
    # Every kind known, the assembly not.
    waiting = Progress(Clock(MODELS), UNITS, lambda: START, lambda: None)
    assert waiting.said() == "the job's time left known once the assembly is timed"


@TZSET
def test_said_the_time_left_and_the_end() -> None:
    now = datetime(2026, 10, 21, 6, 59, 30, tzinfo=UTC)
    progress = Progress(Clock(MODELS), UNITS, lambda: now)
    # 8.5 + 2 + 33 s from 06:59:30 is 07:00:14 (43.5 rounds to 44): the minute after.
    assert progress.said() == "about 44 s left, the job ending about 07:01"
    progress.skipped(("encode", 0), "encode", 13)
    assert progress.said() == "about 35 s left, the job ending about 07:01"


@TZSET
def test_said_the_last_unit_made() -> None:
    progress = Progress(Clock(MODELS), UNITS[:1], lambda: START)
    progress.made(("encode", 0), "encode", 13, 8.5)
    assert progress.said() == "the job's last unit made"
    # With an assembly to come, the time left is its own.
    after = Progress(Clock(MODELS), UNITS[:1], lambda: START, lambda: 90.0)
    after.made(("encode", 0), "encode", 13, 8.5)
    assert after.said() == "about 1 min 30 s left, the job ending about 10:02"


def test_the_first_encode_is_the_first() -> None:
    assert Progress(Clock(), [], lambda: START).first_encode is True


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (0, "10:00"),
        (0.2, "10:01"),  # to the minute, rounded up
        (60, "10:01"),
        (61, "10:02"),
        (3600, "11:00"),
        (13 * 3600 + 30 * 60, "23:30"),
        (14 * 3600, "00:00 tomorrow"),
        (15 * 3600 + 5, "01:01 tomorrow"),
        (38 * 3600, "00:00 on Fri 23 Oct"),
        (2 * 86_400 + 600, "10:10 on Fri 23 Oct"),
    ],
)
@TZSET
def test_ending(seconds: float, said: str) -> None:
    assert ending(START, seconds) == said


@TZSET
def test_ending_in_the_local_zone() -> None:
    now = datetime(2026, 10, 21, 12, 0).astimezone()
    assert ending(now, 90 * 60) == "13:30"
    assert ending(now, 13 * 3600) == "01:00 tomorrow"


def test_would_end_when_it_fits() -> None:
    clock = Clock(MODELS)
    found = would_end(clock, UNITS, START, START + timedelta(seconds=50))
    assert found.before is None
    assert found.at == START + timedelta(seconds=43.5)
    assert (found.done, found.total) == (43.5, 43.5)
    with_last = would_end(
        clock, UNITS, START, START + timedelta(seconds=200), ("the assembly", 100.0)
    )
    assert with_last.before is None and with_last.at == START + timedelta(seconds=143.5)
    assert (with_last.done, with_last.total) == (143.5, 143.5)


@pytest.mark.parametrize(
    ("offset", "before", "done"),
    [
        # The estimate alone fits, 1.15 times it does not.
        (9.0, "the encode", 0.0),
        (10.0, "the window", 8.5),
        (20.0, "the decode", 10.5),
        (10.5 + 1.15 * 33.0 - 0.01, "the decode", 10.5),
    ],
)
def test_would_end_stops_before_the_first_unit_that_is_late(
    offset: float, before: str, done: float
) -> None:
    found = would_end(Clock(MODELS), UNITS, START, START + timedelta(seconds=offset))
    assert found.before == before
    assert found.done == done and found.total == 43.5
    assert found.at == START + timedelta(seconds=done)


def test_would_end_counts_the_assembly_after_the_units() -> None:
    deadline = START + timedelta(seconds=43.5 + 1.15 * 10.0 - 0.01)
    found = would_end(Clock(MODELS), UNITS, START, deadline, ("the assembly", 10.0))
    assert found.before == "the assembly"
    assert found.at == START + timedelta(seconds=43.5)
    assert (found.done, found.total) == (43.5, 53.5)


def test_would_end_needs_an_estimate_for_every_unit() -> None:
    with pytest.raises(ValueError, match="the encode: no estimate"):
        would_end(Clock(), UNITS, START, START + timedelta(hours=1))


def test_assembly_seconds() -> None:
    # The masters hashed, read, written and read back, the source read twice:
    # (4 x 1000 + 2 x 500) / 100.
    assert assembly_seconds(100.0, 1000, 500) == 50.0
    assert assembly_seconds(50.0, 0, 0) == 0.0


def test_disk_rate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The probe is a mebibyte under conftest; it leaves nothing behind.
    rate = disk_rate(tmp_path)
    assert isinstance(rate, float) and rate > 0
    assert list(tmp_path.iterdir()) == []
    # And it divides the bytes written by the seconds taken.
    ticks = iter([5.0, 7.0])
    monkeypatch.setattr(timing, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    assert disk_rate(tmp_path) == timing.PROBE / 2.0
    assert list(tmp_path.iterdir()) == []


def test_disk_rate_leaves_nothing_if_the_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(descriptor: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(timing.os, "fsync", broken)
    with pytest.raises(OSError, match="disk full"):
        disk_rate(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("measures", "constant", "rate"),
    [
        ([(5, 3.5), (13, 7.5)], 1.0, 0.5),
        ([(5, 2.5), (13, 6.5)], 0.0, 0.5),
        # A line that would start under zero, or run flat or down: the two times' scatter, no
        # constant; the longest alone, by its rate.
        ([(5, 2.0), (13, 6.5)], 0.0, 0.5),
        ([(5, 7.0), (13, 6.5)], 0.0, 0.5),
        ([(5, 6.5), (13, 6.5)], 0.0, 0.5),
        ([(200, 1.2)], 0.0, 0.006),
    ],
)
def test_fit(measures: list[tuple[int, float]], constant: float, rate: float) -> None:
    model = calibration._fit(measures)  # pyright: ignore[reportPrivateUsage]
    assert (model.constant, model.rate) == (pytest.approx(constant), pytest.approx(rate))


def test_the_calibration_s_working_is_a_debug_line(caplog: pytest.LogCaptureFixture) -> None:
    # DESIGN.md, Architecture, What it prints (decided on 2026-10-28, built on 2026-10-29): a
    # fit whose two lengths give no line with a constant of 0 or more and a rate above 0 says so
    # under --verbose only; the calibration's result line is another, and stays at INFO.
    fit = calibration._fit  # pyright: ignore[reportPrivateUsage]
    levels(caplog, logging.INFO)
    fit([(5, 2.0), (13, 6.5)], "the decode")
    assert not caplog.records
    levels(caplog, logging.DEBUG)
    fit([(5, 2.0), (13, 6.5)], "the decode")
    [record] = caplog.records
    assert record.levelname == "DEBUG"
    assert record.getMessage() == (
        "time estimates: the decode's two lengths, 5 in 2.000 s, 13 in 6.500 s, give no line with a"
        " constant of 0 or more and a rate above 0: its longest alone taken, a rate without a"
        " constant"
    )


TARGET = (48, 64)
PER_LATENT = tokens(TARGET, 1)
# What the fake models take to enter a phase the first time, the noise's draw a token.
ENTERING = {"encode": 0.4, "dit": 1.5, "decode": 0.7}
DRAWING = 0.0002


class Steady:
    """The calibration's steps, run.encode_shot, run.sample_windows and run.decode_shot, replaced
    by ones that move a clock of their own: an encode takes 1 s and 0.5 s a frame, a decode 3 s
    and 2 s a frame, a window 1 s and 0.1 ms a token plus the noise's draw it makes, which
    sampling.draw takes 0.2 ms a token alone; the first of each kind 100 s more, as a process's
    first does. Models.enter takes a time of its own for each change of phase: ENTERING[phase] for
    the first change into it, and 0.5 s more for each one after. `called` lists the steps with
    their arguments, `entered` the phases the models were told."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.start = self.at = 1000.0
        self.first = {"encode", "window", "decode"}
        self.called: list[tuple[Any, ...]] = []
        self.entered: list[str] = []
        # What each decode's latent was: its shape, whether it was dense, its dtype.
        self.latents: list[tuple[tuple[int, ...], bool, torch.dtype]] = []
        self.corrections: list[tuple[Correction, bool, list[int]]] = []
        self.models: Any = SimpleNamespace(device=torch.device("cpu"), enter=self.enter)
        self.phase: str | None = None
        self.changes = dict.fromkeys(ENTERING, 0)
        monkeypatch.setattr(calibration, "FIRST_ENCODE", self.first_calls["encode"])
        monkeypatch.setattr(calibration, "FIRST_WINDOW", self.first_calls["window"])
        monkeypatch.setattr(calibration, "draw", self.draw)
        monkeypatch.setattr(run, "encode_shot", self.encode)
        monkeypatch.setattr(run, "sample_windows", self.windows)
        monkeypatch.setattr(run, "decode_shot", self.decode)
        monkeypatch.setattr(calibration, "time", SimpleNamespace(monotonic=lambda: self.at))

    def enter(self, phase: str) -> None:
        self.entered.append(phase)
        if phase != self.phase:
            self.at += ENTERING[phase] + 0.5 * self.changes[phase]
            self.changes[phase] += 1
        self.phase = phase

    def draw(self, models: Any, latent: torch.Tensor, seed: int) -> Any:
        assert models is self.models
        self.called.append(("draw", latent.shape[0]))
        self.at += DRAWING * latent.shape[0] * PER_LATENT
        return latent

    def encoding(self, count: int) -> float:
        """What an encode of `count` frames takes, in seconds, the first's extra apart."""
        return 1.0 + 0.5 * count

    # What the first call of each kind costs more: the calibration is told (FIRST_ENCODE and
    # FIRST_WINDOW), as it knows the real card's, so that a warm-up taken as a sample is exact.
    first_calls: ClassVar[dict[str, float]] = {"encode": 100.0, "window": 100.0, "decode": 100.0}

    def windowing(self, latents: int) -> float:
        """What a window of `latents` takes, in seconds, its noise's draw included."""
        return 1.0 + (0.0001 + DRAWING) * latents * PER_LATENT

    def took(self, kind: str, seconds: float) -> None:
        self.at += seconds + (self.first_calls[kind] if kind in self.first else 0.0)
        self.first.discard(kind)

    def encode(
        self, models: Any, read: Any, count: int, target: tuple[int, int], seed: int, **o: Any
    ) -> torch.Tensor:
        assert models is self.models
        frames = read(count)
        assert frames.dtype == np.float32 and frames.shape[0] == count
        self.called.append(("encode", count, frames.shape[1:3], target, o))
        self.took("encode", self.encoding(count))
        # The encode's latent as model.to_latent leaves it: (16, T', h, w) storage seen as
        # (T', h, w, 16), not contiguous.
        return torch.zeros((16, (count - 1) // 4 + 1, 2, 3)).permute(1, 2, 3, 0)

    def windows(
        self, models: Any, latent: torch.Tensor, layout: list[tuple[int, int]], seed: int, **o: Any
    ) -> Any:
        assert models is self.models
        self.called.append(("window", layout))
        # The first window of a run draws its noise (shot_pass.sample_windows).
        self.took("window", self.windowing(layout[0][1] - layout[0][0]))
        yield latent

    def decode(
        self,
        models: Any,
        latent: torch.Tensor,
        count: int,
        target: tuple[int, int],
        write: Any,
        name: str,
        first: int,
        correction: Correction | None,
        **o: Any,
    ) -> None:
        assert models is self.models and target == TARGET
        self.called.append(("decode", latent.shape[0], count, o))
        self.latents.append((tuple(latent.shape), latent.is_contiguous(), latent.dtype))
        if correction is not None:
            # The shot's own copy and its checksums, as a run's decode finds them.
            sums = read_checksums(correction.checksums)
            self.corrections.append((correction, correction.copy.exists(), sums))
        write(np.zeros((count, *TARGET, 3), np.float32))
        self.took("decode", 3.0 + 2.0 * count)


class Quick(Steady):
    """A Steady whose encode is quick: 0.1 s and 0.03 s a frame, so 0.05 s a frame at 5 frames,
    where 3 s (calibration.SECONDS) are 60 frames, and whose change into the encode's phase
    costs nothing."""

    def encoding(self, count: int) -> float:
        return 0.1 + 0.03 * count

    def enter(self, phase: str) -> None:
        # The change into the encode's phase is part of an encode's time now (calibration.measure)
        # and costs nothing here: these tests are of the second length's rule, whose figures
        # (61, 29, 37) come of an encode's 0.25 s at 5 frames, not of the change.
        before = self.at
        super().enter(phase)
        if phase == "encode":
            self.at = before


def untiled(**more: Any) -> dict[str, Any]:
    return {"tiles": None, "store": None, **more}


def test_the_calibrations_decodes_take_the_latent_in_the_dits_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The compiler's guards read the latent's strides, and a run's decodes take the DiT's output,
    # (T', h, w, 16) dense (shot_pass.merge_windows): the encode's channel-major latent, handed on
    # as it is, would be a layout of its own for a compiled decoder (design's ruling of 2026-10-30,
    # baton 3).
    steady = Steady(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9), 9)
    # The 13 frames' 4 latents, the 5 frames' 2, the 13 again: of the encode's shape, dense, and
    # in the dtype the encode gave.
    assert steady.latents == [
        ((4, 2, 3, 16), True, torch.float32),
        ((2, 2, 3, 16), True, torch.float32),
        ((4, 2, 3, 16), True, torch.float32),
    ]


def test_a_dense_latent_is_handed_to_the_decode_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A latent already in the DiT's layout is not copied: the decode gets the very tensor.
    steady = Steady(monkeypatch)
    seen: list[torch.Tensor] = []
    dense = torch.zeros((4, 2, 3, 16))
    encoded = steady.encode

    def encode(*args: Any, **kwargs: Any) -> torch.Tensor:
        encoded(*args, **kwargs)
        return dense

    monkeypatch.setattr(run, "encode_shot", encode)
    decoded = steady.decode

    def decode(models: Any, latent: torch.Tensor, *args: Any, **kwargs: Any) -> None:
        seen.append(latent)
        decoded(models, latent, *args, **kwargs)

    monkeypatch.setattr(run, "decode_shot", decode)
    calibrate(steady.models, TARGET, Plan(9), 9)
    assert seen and all(latent is dense for latent in seen)


def test_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    steady = Steady(monkeypatch)
    plan = Plan(9)
    found = calibrate(steady.models, TARGET, plan, 9)
    assert isinstance(found, Calibrated)
    assert (FIRST, FRAMES, SHORT) == (5, 13, 2)
    size = TARGET
    decoding = {"tiles": None, "store": None, "tail_frames": False}
    assert steady.called == [
        # Each encode's two lengths right after a window (the warm-up's first, at the encode's
        # largest shape, unmeasured), as a run's encodes come; the second length: 0.88 s a frame
        # at 5 frames, change of phase included, so 3 s is about 3 frames, and never fewer
        # than 13.
        ("encode", 13, size, TARGET, untiled()),
        ("window", [(0, 2)]),
        ("encode", 5, size, TARGET, untiled()),
        ("window", [(0, 2)]),
        ("encode", 13, size, TARGET, untiled()),
        # Then the windows and the decodes, each after a step of its own kind: the longest's
        # warm-up, the draw alone, the two lengths.
        ("window", [(0, 9)]),
        # The noise's draw, alone, on the longest window's latent.
        ("draw", 9),
        ("window", [(0, 2)]),
        ("window", [(0, 9)]),
        # The warm-up's shot decoded twice: its 13 frames are the decode's largest.
        ("decode", 4, 13, decoding),
        ("decode", 2, 5, decoding),
        ("decode", 4, 13, decoding),
    ]
    assert steady.entered == [
        # Each encode right after a window, the first after nothing; the windows, the first of
        # them after an encode.
        *("encode", "dit", "encode", "dit", "encode", "dit", "dit", "dit"),
        *("decode", "decode", "decode"),
        # Then the changes made alone: the DiT's from the decode's, which no run makes, and the
        # decode's from the DiT's.
        *("dit", "decode"),
    ]
    # Each kind's constant and rate: the warm-ups' 100 s, on the calls at the largest sizes, and
    # the draw, which the window pays and the units count apart, left out.
    record = found.clock.record()
    # The encode's change of phase is in its time: Steady's change into the encode costs 0.4 s
    # and 0.5 s more for each one before it, so the encode of 5 frames, the second change, takes
    # 0.9 + 3.5 = 4.4 s and that of 13, the third, 1.4 + 7.5 = 8.9 s: the line through the two.
    rate = (8.9 - 4.4) / (13 - 5)
    assert record["encode"] == {
        "constant": pytest.approx(4.4 - 5 * rate),
        "rate": pytest.approx(rate),
        "correction": 1.0,
        "units": 0,
    }
    assert record["window"] == {
        "constant": pytest.approx(1.0),
        "rate": pytest.approx(0.0001),
        "correction": 1.0,
        "units": 0,
    }
    assert record["decode"] == {
        "constant": pytest.approx(3.0),
        "rate": pytest.approx(2.0),
        "correction": 1.0,
        "units": 0,
    }
    # The draw by the token of the latent it was timed on.
    assert record["draw"] == {
        "constant": 0.0,
        "rate": pytest.approx(DRAWING),
        "correction": 1.0,
        "units": 0,
    }
    # A phase's change, the median of those seen: the DiT's three made by the steps, each from the
    # encode's (1.5, 2.0, 2.5 s: 2.0), its fourth, from the decode's (3.0 s), made alone and not
    # counted; the decode twice, the warm-up's and the one made alone (0.7 and 1.2 s: 0.95). The
    # encode's three are in the encode's own model, and no term of the record.
    assert steady.changes == {"encode": 3, "dit": 4, "decode": 2}
    for phase, seconds in {"dit": 2.0, "decode": 0.95}.items():
        assert record[f"enter-{phase}"] == {
            "constant": pytest.approx(seconds),
            "rate": 0.0,
            "correction": 1.0,
            "units": 0,
        }
    assert "enter-encode" not in record
    assert found.clock.calibrated
    assert found.clock.estimate("encode", 101) == pytest.approx(4.4 - 5 * rate + rate * 101)
    assert found.clock.estimate("window", 30 * PER_LATENT) == pytest.approx(
        1.0 + 0.0001 * 30 * PER_LATENT
    )
    assert found.clock.estimate("draw", 1_000) == pytest.approx(1_000 * DRAWING)
    # The calibration's time is the clock's, warm-ups and phase changes and all.
    assert found.seconds == pytest.approx(steady.at - steady.start)
    assert found.seconds > 300


def test_an_encode_s_change_of_phase_is_in_its_own_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # In the units: an encode opening a change of phase carries no term part, the window after it
    # carries the DiT's and a segment's decode the decode's.
    units = units_of(SHOTS, SEGMENTS, 1, 5, 100, start="decode")
    opening = [(unit.phase, unit.parts[0][0]) for unit in units if unit.phase != "window"]
    assert opening[0] == ("encode", "encode")
    assert {part[0] for unit in units if unit.phase == "encode" for part in unit.parts} == {
        "encode"
    }
    assert [unit.parts[0] for unit in units if unit.key == ("window", 0, 0)] == [("enter-dit", 1)]
    assert [unit.parts[0] for unit in units if unit.key == ("decode", 0)] == [("enter-decode", 1)]
    # In the calibration: the encode is measured from before its change into the encode's phase,
    # which Steady charges 0.4 s and 0.5 s more for each one before it, so that the encode of 5
    # frames (the second change, 0.9 s) takes 0.9 + 3.5 = 4.4 s and that of 13 frames (the third,
    # 1.4 s) 1.4 + 7.5 = 8.9 s.
    steady = Steady(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 9)
    assert steady.changes["encode"] == 3
    five, thirteen = found.clock.estimate("encode", 5), found.clock.estimate("encode", 13)
    assert five is not None and thirteen is not None
    assert five == pytest.approx(4.4) and thirteen == pytest.approx(8.9)
    # The encode's own steps take 3.5 s and 7.5 s: the changes are the 0.9 s and 1.4 s more, and
    # no term of the clock holds them.
    assert five - steady.encoding(5) == pytest.approx(0.9)
    assert thirteen - steady.encoding(13) == pytest.approx(1.4)
    assert "enter-encode" not in found.clock.record()


def test_calibration_of_short_windows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # A job whose longest window is the short one: one length gives a rate alone.
    steady = Steady(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 2)
    # The two windows between the encodes, the warm-up's and the one measured, the two lengths
    # being one.
    assert [call for call in steady.called if call[0] == "window"] == [("window", [(0, 2)])] * 4
    expected = 1.0 + 0.0001 * 2 * PER_LATENT
    assert found.clock.record()["window"] == {
        "constant": 0.0,
        "rate": pytest.approx(expected / (2 * PER_LATENT)),
        "correction": 1.0,
        "units": 0,
    }
    # And of single frames' latents: one latent, the windows between the encodes too.
    steady.called.clear()
    calibrate(steady.models, TARGET, Plan(9), 1)
    assert [call for call in steady.called if call[0] == "window"] == [("window", [(0, 1)])] * 4


def encode_counts(steady: Steady) -> list[int]:
    return [call[1] for call in steady.called if call[0] == "encode"]


def second_length_said(caplog: pytest.LogCaptureFixture, count: int) -> bool:
    return any(f"encodes of 5 and {count} frames" in line for line in caplog.messages)


def test_the_encode_s_second_length_by_time(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A quick encode (0.25 s for 5 frames, 0.05 s a frame) is measured again at about 3 s: 60
    # frames, 61 on the VAE's grid of 4n + 1, which the fit then takes with the 5.
    levels(caplog, logging.DEBUG)  # the calibration's figures: --verbose
    steady = Quick(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 9)
    assert encode_counts(steady) == [13, 5, 61]
    assert found.clock.record()["encode"] == {
        "constant": pytest.approx(0.1),
        "rate": pytest.approx(0.03),
        "correction": 1.0,
        "units": 0,
    }
    assert second_length_said(caplog, 61)


def test_the_calibration_says_what_it_is_for_and_its_figures_under_verbose(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # DESIGN.md, Architecture, What it prints (decided on 2026-10-29): the line every run reads
    # says what the calibration is for and how long it took; each kind's constant and rate are
    # a debug line.
    levels(caplog, logging.DEBUG)
    calibrate(Quick(monkeypatch).models, TARGET, Plan(9), 9)
    said = [(record.levelname, record.getMessage()) for record in caplog.records]
    [(level, line)] = [item for item in said if item[1].startswith("time estimates: the job's")]
    assert level == "INFO"
    assert re.fullmatch(
        r"time estimates: the job's own steps timed once, in \d+\.\d s, for the time left and"
        r" --until",
        line,
    )
    [(level, figures)] = [item for item in said if item[1].startswith("time estimates calibrated")]
    assert level == "DEBUG" and "s a frame" in figures and "ms a token" in figures
    assert not any(" s a frame" in text for level, text in said if level == "INFO")


def test_the_encode_s_second_length_within_the_job_s_longest_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The plan was made for the job's longest run: no encode longer, 30 frames giving 29; and
    # never fewer than 13, whatever a run of 10 frames would allow.
    levels(caplog, logging.DEBUG)  # the calibration's figures: --verbose
    steady = Quick(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9), 9, most=30)
    assert encode_counts(steady) == [13, 5, 29]
    assert second_length_said(caplog, 29)
    steady.called.clear()
    calibrate(steady.models, TARGET, Plan(9), 9, most=10)
    assert encode_counts(steady) == [13, 5, 13]
    steady.called.clear()
    calibrate(steady.models, TARGET, Plan(9), 9, most=200)
    assert encode_counts(steady) == [13, 5, 61]


def test_the_encode_s_second_length_within_a_tiled_plan_s_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A tiled encode keeps its frames' scratch in system memory up to the plan's allowance
    # (tiling.Scratch): a second length over it is shortened by 4 frames until it fits.
    steady = Quick(monkeypatch)
    padded = padded_size(TARGET)
    holding = peaks.scratch(padded, 37)
    assert peaks.scratch(padded, 41) > holding > peaks.scratch(padded, 33)
    plan = Plan(9, encode_tiles=Tiles(512), scratch_allowance=holding)
    calibrate(steady.models, TARGET, plan, 9)
    assert encode_counts(steady) == [13, 5, 37]
    # The allowance holding 61 frames' scratch, or more: the time's length stays.
    steady.called.clear()
    roomy = Plan(9, encode_tiles=Tiles(512), scratch_allowance=peaks.scratch(padded, 61))
    calibrate(steady.models, TARGET, roomy, 9)
    assert encode_counts(steady) == [13, 5, 61]
    # Under 13 frames' scratch: never fewer than 13, the run's own refusal to come if it must.
    steady.called.clear()
    tight = Plan(9, encode_tiles=Tiles(512), scratch_allowance=peaks.scratch(padded, 13) - 1)
    calibrate(steady.models, TARGET, tight, 9)
    assert encode_counts(steady) == [13, 5, 13]


@pytest.mark.parametrize(
    ("per_frame", "most", "fits", "count"),
    [
        # About 3 s at the rate, on the grid of 4n + 1: 19.5 frames, 27.3, 10, and no rate.
        (0.154, None, None, 21),
        (0.11, None, None, 29),
        (0.3, None, None, 13),
        (0.0, None, None, 13),
        # 300 frames at 0.01 s, then within the job's longest run, never fewer than 13.
        (0.01, None, None, 301),
        (0.01, 100, None, 97),
        (0.01, 1, None, 13),
        # Shrunk by 4 frames until it fits, 41 being the first over 40.
        (0.01, None, 40, 37),
        (0.01, None, 5, 13),
    ],
)
def test_second_length(per_frame: float, most: int | None, fits: int | None, count: int) -> None:
    def fitting(frames: int) -> bool:
        return fits is None or frames <= fits

    assert calibration._second_length(per_frame, most, fitting) == count  # pyright: ignore[reportPrivateUsage]


def test_calibration_reads_frames_of_the_source_s_size(monkeypatch: pytest.MonkeyPatch) -> None:
    steady = Steady(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9), 9)
    assert {call[2] for call in steady.called if call[0] == "encode"} == {TARGET}
    steady.called.clear()
    calibrate(steady.models, TARGET, Plan(9), 9, source=(24, 32))
    assert [call[2] for call in steady.called if call[0] == "encode"] == [(24, 32)] * 3
    assert all(call[3] == TARGET for call in steady.called if call[0] == "encode")


def test_calibration_passes_a_tiled_plans_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The run's rule (run._scratch): a scratch, its directory and the plan's allowance, for a tiled
    # pass alone.
    steady = Steady(monkeypatch)
    plan = Plan(9, encode_tiles=Tiles(512), scratch_allowance=1 << 30)
    calibrate(steady.models, TARGET, plan, 9)
    encodes = [call[4] for call in steady.called if call[0] == "encode"]
    decodes = [call[3] for call in steady.called if call[0] == "decode"]
    assert all(o["tiles"] == Tiles(512) and isinstance(o["store"], Scratch) for o in encodes)
    assert all(isinstance(o["store"].directory, Path) for o in encodes)
    assert all(o["store"].allowance == 1 << 30 for o in encodes)
    assert all(o["tiles"] is None and o["store"] is None for o in decodes)
    steady.called.clear()
    both = Plan(9, encode_tiles=Tiles(512), decode_tiles=Tiles(256))
    calibrate(steady.models, TARGET, both, 9)
    decodes = [call[3] for call in steady.called if call[0] == "decode"]
    assert all(o["tiles"] == Tiles(256) and isinstance(o["store"], Scratch) for o in decodes)
    assert all(isinstance(o["store"].directory, Path) for o in decodes)


class AtSize(Steady):
    """A Steady whose decode takes any target: a job's size, its latents the stand-in's, so that
    the calibration's choices at 1080p and 4K are held without a pass of that size."""

    def decode(
        self, models: Any, latent: torch.Tensor, count: int, target: Any, *rest: Any, **o: Any
    ) -> None:
        super().decode(models, latent, count, TARGET, *rest, **o)


def stores(steady: Steady, packed: bool) -> list[tuple[int, Scratch]]:
    """The frames and the scratch of each tiled pass the calibration made: those over several
    frames (FIRST, FRAMES and the encode's second length), or a frame alone's."""
    found: list[tuple[int, Scratch]] = []
    for call in steady.called:
        if call[0] in ("encode", "decode"):
            count, options = (call[1], call[4]) if call[0] == "encode" else (call[2], call[3])
            if options["store"] is not None and (count > 1) == packed:
                found.append((count, options["store"]))
    return found


# A frame's scratch at a job's size, a plan at deghost's allowance (shot_plan's for a frame alone).
def frame_allowance(target: tuple[int, int]) -> int:
    return peaks.scratch(padded_size(target), 1)


@pytest.mark.parametrize(
    ("target", "thirteen"), [((1080, 1920), 165_335_040), ((2160, 3840), 656_547_840)]
)
def test_a_frame_plans_calibration_keeps_the_other_levels_scratch_in_memory(
    monkeypatch: pytest.MonkeyPatch, target: tuple[int, int], thirteen: int
) -> None:
    # Where the job's plan is a frame's (frame_plan: its level takes each frame alone), the
    # passes over 5 and 13 frames that time the other levels keep their scratch in system memory,
    # their allowance 13 padded frames' (0.15 GiB at 1080p, four times that at 4K; DESIGN.md,
    # Each frame on its own, decided on 2026-11-22), not the frame's, where a Windows drive under
    # WSL2 made standard's decode 2.7 times as long; the frames alone keep the plan's.
    padded = padded_size(target)
    assert peaks.scratch(padded, FRAMES) == thirteen and thirteen / 2**30 < (
        0.16 if target[0] == 1080 else 0.62
    )
    frame = frame_allowance(target)
    steady = AtSize(monkeypatch)
    plan = Plan(9, encode_tiles=Tiles(512), decode_tiles=Tiles(256), scratch_allowance=frame)
    calibrate(steady.models, target, plan, 9, source=(24, 32), alone=True, frame_plan=True)
    packed = stores(steady, packed=True)
    assert sorted({count for count, _ in packed}) == [FIRST, FRAMES]
    for count, store in packed:
        assert store.allowance == thirteen
        assert store.where(count, padded) == "system memory"
    alone = stores(steady, packed=False)
    assert alone and all(store.allowance == frame for _, store in alone)
    assert all(store.where(1, padded) == "system memory" for _, store in alone)


def passes_tiles(steady: Steady, packed: bool) -> set[tuple[str, Tiles | None]]:
    """The tiles of each encode and decode the calibration made: those over several frames
    (FIRST, FRAMES and the encode's second length), or a frame alone's."""
    found: set[tuple[str, Tiles | None]] = set()
    for call in steady.called:
        if call[0] in ("encode", "decode"):
            count, options = (call[1], call[4]) if call[0] == "encode" else (call[2], call[3])
            if (count > 1) == packed:
                found.add((call[0], options["tiles"]))
    return found


@pytest.mark.parametrize(
    "frames", [FrameTiles(None, Tiles(1024)), FrameTiles(Tiles(768), None), None]
)
def test_each_calibration_step_takes_the_tiles_of_the_pair_it_is_for(
    monkeypatch: pytest.MonkeyPatch, frames: FrameTiles | None
) -> None:
    # A frame's plan holds two pairs (Plan.frame_tiles; DESIGN.md, Each frame on its own, "Its
    # VAE plan, a frame's", narrowed by design's review of impl-fix-6, 2026-12-01): the passes
    # over 5 and 13 frames take the plan's own, the video slice's, which their place was planned
    # by; the frames alone take the frames'. A plan without them (begun before them, or
    # compiled) gives its frames its own.
    steady = AtSize(monkeypatch)
    plan = Plan(9, Tiles(512), Tiles(256), scratch_allowance=1 << 30, frame_tiles=frames)
    calibrate(steady.models, TARGET, plan, 9, source=(24, 32), alone=True, frame_plan=True)
    assert passes_tiles(steady, packed=True) == {("encode", Tiles(512)), ("decode", Tiles(256))}
    alone = (Tiles(512), Tiles(256)) if frames is None else (frames.encode, frames.decode)
    assert passes_tiles(steady, packed=False) == {("encode", alone[0]), ("decode", alone[1])}


def test_a_frame_plans_calibration_holds_its_tiled_encode_to_13_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The encode's second length within the allowance (fits): 61 frames at Quick's rate in a plan
    # that holds them, 13 where the allowance given the frame plan's passes is 13 frames'.
    plan = Plan(9, encode_tiles=Tiles(512), scratch_allowance=frame_allowance(TARGET))
    steady = Quick(monkeypatch)
    calibrate(steady.models, TARGET, plan, 9, frame_plan=True)
    assert encode_counts(steady) == [13, 5, 13]
    roomy = Plan(
        9, encode_tiles=Tiles(512), scratch_allowance=peaks.scratch(padded_size(TARGET), 61)
    )
    steady = Quick(monkeypatch)
    calibrate(steady.models, TARGET, roomy, 9, frame_plan=True)
    assert encode_counts(steady) == [13, 5, 61]


def test_a_packed_plans_calibration_keeps_its_scratch_where_its_allowance_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without frame_plan, as before: a plan whose allowance is short of 13 frames keeps their
    # scratch in a file beside the job, the calibration's directory on its disk.
    frame = frame_allowance(TARGET)
    padded = padded_size(TARGET)
    steady = Steady(monkeypatch)
    plan = Plan(9, encode_tiles=Tiles(512), decode_tiles=Tiles(256), scratch_allowance=frame)
    calibrate(steady.models, TARGET, plan, 9, directory=tmp_path, alone=True)
    packed = stores(steady, packed=True)
    assert packed and all(store.allowance == frame for _, store in packed)
    for count, store in packed:
        assert store.directory is not None and store.directory.parent.parent == tmp_path
        assert store.where(count, padded) == str(store.directory / SCRATCH)


def test_the_times_are_the_same_whatever_the_scratchs_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On the stand-ins, whose passes take the same time wherever their scratch is, the models
    # calibrated with frame_plan are those without, every kind and term, a frame alone's too.
    plan = Plan(
        9,
        encode_tiles=Tiles(512),
        decode_tiles=Tiles(256),
        scratch_allowance=frame_allowance(TARGET),
    )
    records = []
    for frame_plan in (False, True):
        steady = Steady(monkeypatch)
        found = calibrate(steady.models, TARGET, plan, 9, alone=True, frame_plan=frame_plan)
        records.append(found.clock.record())
    assert records[0] == records[1]


class FakeCopy:
    """FFV1Writer for the input copy, ffmpeg left out: a checksum a frame, its file touched."""

    opened: ClassVar[list[tuple[Any, ...]]] = []

    def __init__(self, path: Path, *rest: Any) -> None:
        FakeCopy.opened.append((path.name, *rest))
        self.checksums: list[int] = []
        path.write_bytes(b"copy")

    def __enter__(self) -> "FakeCopy":
        return self

    def __exit__(self, *raised: object) -> None:
        pass

    def write(self, frames: Any) -> None:
        self.checksums.extend(range(len(self.checksums), len(self.checksums) + len(frames)))


class Output:
    """The job's writer, to which the calibration's decodes go."""

    def __init__(self) -> None:
        self.written: list[int] = []
        self.closed: list[bool] = []

    def __enter__(self) -> "Output":
        return self

    def __exit__(self, *raised: object) -> None:
        self.closed.append(raised[0] is None)

    def write(self, frames: Any) -> None:
        assert not self.closed
        self.written.append(len(frames))


def test_calibration_runs_the_job_s_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As the run makes them: with split, each encode's frames copied and its decode corrected
    # against its own copy; the decodes' frames written to the job's kind of output, one for them
    # all; and nothing left behind.
    steady = Steady(monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(calibration, "FFV1Writer", FakeCopy)
    FakeCopy.opened.clear()
    output, opened = Output(), []

    def writer(path: Path) -> Any:
        opened.append(path)
        return output

    found = calibrate(steady.models, TARGET, Plan(9), 9, source=(24, 32), split=True, writer=writer)
    assert found.clock.estimate("decode", 13) == pytest.approx(3.0 + 2.0 * 13)
    # A copy an encode, three, at the source's size (width 32, height 24) and in 16 bits.
    assert [(name, fmt, width, height) for name, fmt, width, height, *_ in FakeCopy.opened] == [
        ("input.mkv", "gbrp16le", 32, 24)
    ] * 3
    # Each decode found its shot's copy, of the frames its encode read, and their checksums: three
    # decodes, the warm-up's shot twice (the second encode, of 13 frames, is shot 2's, not decoded).
    assert len(steady.corrections) == 3
    assert [
        (c.copy.name, c.checksums.name, c.width, c.height) for c, _, _ in steady.corrections
    ] == [("input.mkv", "input.crc32", 32, 24)] * 3
    assert [(exists, len(sums)) for _, exists, sums in steady.corrections] == [
        (True, 13),  # the warm-up's
        (True, 5),
        (True, 13),  # the warm-up's shot again
    ]
    assert [c.copy.parent.name for c, _, _ in steady.corrections] == [
        "shot_0",
        "shot_1",
        "shot_0",
    ]
    assert all(c.first == 0 for c, _, _ in steady.corrections)
    assert output.written == [13, 5, 13] and output.closed == [True]
    # In a directory of its own under the system's, gone with the calibration.
    assert len(opened) == 1 and opened[0].parent.parent == tmp_path
    assert list(tmp_path.iterdir()) == []


def test_calibration_without_split_copies_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steady = Steady(monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(calibration, "FFV1Writer", FakeCopy)
    FakeCopy.opened.clear()
    calibrate(steady.models, TARGET, Plan(9), 9)
    assert FakeCopy.opened == [] and steady.corrections == []
    assert list(tmp_path.iterdir()) == []


def test_calibration_removes_its_directory_when_a_step_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steady = Steady(monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def broken(*args: Any, **options: Any) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(run, "decode_shot", broken)
    with pytest.raises(RuntimeError, match="out of memory"):
        calibrate(steady.models, TARGET, Plan(9), 9)
    assert list(tmp_path.iterdir()) == []


class Heavy(Steady):
    """A Steady whose windows are slow: 0.4 s and 0.2 s a latent, and whose first calls cost what
    the calibration's constants say (calibration.FIRST_ENCODE and FIRST_WINDOW), so that a
    warm-up taken as a sample is exact."""

    first_calls: ClassVar[dict[str, float]] = {"encode": 3.4, "window": 1.5, "decode": 3.4}

    def windowing(self, latents: int) -> float:
        return 0.4 + 0.2 * latents + DRAWING * latents * PER_LATENT


def window_counts(steady: Steady) -> list[int]:
    return [call[1][0][1] for call in steady.called if call[0] == "window"]


def test_the_calibration_says_a_compilation_after_the_warm_up_naming_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A compiled VAE's calibration runs its encodes and decodes at the job's size: a compilation
    # there is the calibration's, not the first unit's (compiling.report_late).
    steady = Steady(monkeypatch)
    said: list[str] = []
    monkeypatch.setattr(calibration.compiling, "report_late", lambda where: said.append(where) or 0)
    calibrate(steady.models, TARGET, Plan(9), 9)
    assert said == ["the calibration"]


def test_a_window_s_longer_length_by_time(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A job whose longest window is 40 latents (8.4 s here, the 2-latent window 0.8 s): the
    # warm-up at 40 isn't long enough for its first call to be small against it (1.5 s of 8.4),
    # so the longer length is the longest that takes about 3 s by the line through the 2-latent
    # window and the warm-up: 2 + (3 - 0.8) / 0.2 = 13 latents, not 40, but never fewer than the
    # 30 latents after which the vendored attention window stops growing with the window's length
    # (calibration.ATTENTION; vendor/models/dit_7b/window.py:35): 30. (Before 2026-10-29: 13.)
    levels(caplog, logging.DEBUG)
    steady = Heavy(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 40)
    slope = 0.2 + DRAWING * PER_LATENT
    wanted = round(SHORT + (calibration.SECONDS - steady.windowing(SHORT)) / slope)
    assert wanted == 13
    # The two between the encodes, the warm-up at the longest, the 2-latent window and the
    # longer one.
    assert window_counts(steady) == [2, 2, 40, 2, calibration.ATTENTION] == [2, 2, 40, 2, 30]
    assert any("window's longer length, 30 latents of the job's 40" in m for m in caplog.messages)
    # The fit stays right: a constant of 0.4 s and 0.2 s a latent, the draw taken out.
    record = cast(dict[str, float], found.clock.record()["window"])
    assert record["constant"] == pytest.approx(0.4)
    assert record["rate"] == pytest.approx(0.2 / PER_LATENT)


def test_a_window_s_longer_length_is_the_job_s_longest_where_it_takes_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The short job, as before: 9 latents, the line giving more than 9 (the existing expectations
    # of test_calibration), and one the line would leave under ATTENTION latents (30), which the
    # vendored attention window grows with up to there (vendor/models/dit_7b/window.py:35).
    steady = Heavy(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9), 9)
    assert window_counts(steady) == [2, 2, 9, 2, 9]
    steady.called.clear()
    # Slow windows (1 s and 1 s a latent): 3 s is 4 latents by the line, never fewer than the
    # job's longest where that is under 30: 20 (before 2026-10-29: 5).
    monkeypatch.setattr(steady, "windowing", lambda latents: 1.0 + 1.0 * latents)
    calibrate(steady.models, TARGET, Plan(9), 20)
    assert window_counts(steady) == [2, 2, 20, 2, 20]
    steady.called.clear()
    # Windows of 0.5 s and 0.5 s a latent, the longest 40 (20.5 s: the warm-up's first call is
    # not small against it): 3 s is 5 latents by the line; the longer length is 30.
    monkeypatch.setattr(steady, "windowing", lambda latents: 0.5 + 0.5 * latents)
    calibrate(steady.models, TARGET, Plan(9), 40)
    assert window_counts(steady) == [2, 2, 40, 2, calibration.ATTENTION]
    steady.called.clear()
    # And a job whose longest is under 5: its own.
    calibrate(steady.models, TARGET, Plan(9), 4)
    assert window_counts(steady) == [2, 2, 4, 2, 4]


def test_the_window_s_warm_up_is_counted_where_its_first_call_is_small(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # 91 latents take 18.6 s at 0.2 s a latent: 1.5 s of first call isn't under 5% of it. At
    # 400 latents, 80.4 s, it is: the warm-up is the longer length's sample, the longest not
    # measured again, and the fit is as right as with the second measure.
    levels(caplog, logging.DEBUG)
    steady = Heavy(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9), 91)
    assert window_counts(steady).count(91) == 1 and not any(
        "are the warm-up's" in m for m in caplog.messages
    )
    steady = Heavy(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 400)
    assert window_counts(steady) == [2, 2, 400, 2]
    assert any("window's 400 latents are the warm-up's" in m for m in caplog.messages)
    record = cast(dict[str, float], found.clock.record()["window"])
    assert record["constant"] == pytest.approx(0.4)
    assert record["rate"] == pytest.approx(0.2 / PER_LATENT)


def test_with_blocks_swapped_the_window_s_warm_up_is_never_its_sample(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The job's longest 400 latents, 80.4 s, its first call small against it: with 30 blocks
    # swapped the warm-up isn't the longer length's sample (its first call 9 to 15 s over the
    # run's rate on the RTX 5090 with 27 to 36 swapped, a plan 18% long: DESIGN.md, Memory
    # planner, decided on 2026-12-01), but its length is still the longer one, timed again
    # after it, never a shorter length by time (decided on 2026-12-02: a token's time grows with
    # the window's tokens, and 30 latents of a 1080p job's 167 priced its windows 17% short on
    # the 96 GB card, impl-box-17), its rate taken.
    levels(caplog, logging.DEBUG)
    steady = Heavy(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9, swapped=30), 400)
    assert window_counts(steady) == [2, 2, 400, 2, 400]
    assert not any("are the warm-up's" in m for m in caplog.messages)
    assert not any("by time" in m for m in caplog.messages)
    assert any(
        "window's longer length, 400 latents of the job's 400" in m
        and m.endswith(
            ", the warm-up not its sample: 30 blocks swapped, a window of its length timed again"
        )
        for m in caplog.messages
    )
    record = cast(dict[str, float], found.clock.record()["window"])
    assert record["constant"] == pytest.approx(0.4)
    assert record["rate"] == pytest.approx(0.2 / PER_LATENT)
    # The other kinds' models are those of the same job with no block swapped, whose warm-up is
    # the window's sample (test_the_window_s_warm_up_is_counted_where_its_first_call_is_small).
    plain = Heavy(monkeypatch)
    unswapped = calibrate(plain.models, TARGET, Plan(9), 400)
    assert window_counts(plain) == [2, 2, 400, 2]
    assert {kind: model for kind, model in found.clock.record().items() if kind != "window"} == {
        kind: model for kind, model in unswapped.clock.record().items() if kind != "window"
    }


def test_with_blocks_swapped_a_short_job_times_its_longest_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Windows of 1 s and 2 s a latent, the job's longest 20 (41 s: the warm-up's first call is
    # small against it). No block swapped, the warm-up is the sample; 4 swapped, the longer
    # length is never under the job's longest where that is under 30 latents: a window of the
    # warm-up's length timed again, which the debug line says.
    levels(caplog, logging.DEBUG)
    for swapped, counts in ((0, [2, 2, 20, 2]), (4, [2, 2, 20, 2, 20])):
        caplog.clear()
        steady = Heavy(monkeypatch)
        monkeypatch.setattr(steady, "windowing", lambda latents: 1.0 + 2.0 * latents)
        calibrate(steady.models, TARGET, Plan(9, swapped=swapped), 20)
        assert window_counts(steady) == counts
        assert any("window's 20 latents are the warm-up's" in m for m in caplog.messages) == (
            not swapped
        )
        assert any(
            m.endswith(", the warm-up not its sample: 4 blocks swapped, a window of its length"
                       " timed again")
            for m in caplog.messages
        ) == bool(swapped)  # fmt: skip
    # A warm-up too short to be the sample says nothing of the blocks: 9 latents, 1.5 s of 9.4.
    caplog.clear()
    steady = Heavy(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9, swapped=4), 9)
    assert window_counts(steady) == [2, 2, 9, 2, 9]
    assert not any("blocks swapped" in m for m in caplog.messages)


class SlowEncode(Heavy):
    """A Heavy whose encodes take 10 s a frame, so that the warm-up's 13 frames take 130 s."""

    def encoding(self, count: int) -> float:
        return 10.0 * count


def test_the_encode_s_warm_up_is_counted_where_its_first_call_is_small(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # 5 frames take 50 s: 3 s are under 13 frames, so the second length is 13, the warm-up's:
    # 3.4 s of first call are under 5% of its 133.4 s. It is the sample, less that cost, its
    # change of phase (0.9 s, the first length's) added: the encode of 13 frames is not made
    # again, nor the window before it.
    levels(caplog, logging.DEBUG)
    steady = SlowEncode(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 9)
    assert encode_counts(steady) == [13, 5]
    assert window_counts(steady) == [2, 9, 2, 9]
    assert any("the encode's 13 frames are the warm-up's" in m for m in caplog.messages)
    record = cast(dict[str, float], found.clock.record()["encode"])
    assert record["constant"] == pytest.approx(0.9)
    assert record["rate"] == pytest.approx(10.0)


def test_the_encode_s_warm_up_is_not_counted_where_its_first_call_is_not_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Steady's encode of 13 frames takes 7.5 s: 3.4 s are not small against it, nor against a
    # second length longer than the warm-up's.
    steady = Heavy(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9), 9)
    assert encode_counts(steady) == [13, 5, 13]
    steady = Quick(monkeypatch)
    calibrate(steady.models, TARGET, Plan(9), 9)
    assert encode_counts(steady) == [13, 5, 61]


def test_the_calibration_takes_less_where_a_unit_is_long(monkeypatch: pytest.MonkeyPatch) -> None:
    # Windows of 0.4 s and 0.2 s a latent, the job's longest 40 latents: the calibration's windows
    # summed (the stand-in's seconds), against what it took with the longest measured again, as
    # before this rule: two calls of 40 latents (8.4 s each) where there is one and a 30-latent
    # one (6.4 s: never fewer, since 2026-10-29, than the attention window's 30; 13 latents, 3 s,
    # before). The warm-up counted, at 400 latents (80.4 s), saves a call of it altogether.
    for longest, kept in ((40, [2, 2, 40, 2, 30]), (400, [2, 2, 400, 2])):
        steady = Heavy(monkeypatch)
        found = calibrate(steady.models, TARGET, Plan(9), longest)
        assert window_counts(steady) == kept
        before = [2, 2, longest, 2, longest]
        saved = steady.windowing(longest) - (steady.windowing(kept[-1]) if len(kept) == 5 else 0)
        assert saved > 1.5
        assert sum(steady.windowing(n) for n in before) - sum(
            steady.windowing(n) for n in kept
        ) == pytest.approx(saved)
        assert found.seconds == pytest.approx(steady.at - steady.start)


# Each frame alone: --quality deghost (DESIGN.md, Each frame on its own, "The plan's time is off at
# this level") ------------------------------------------------------------------------------------


def test_units_of_each_frame_alone_take_the_kinds_of_frames_alone() -> None:
    # A frame alone's encode, windows and decode are parts of their own kinds (timing.ALONE),
    # each unit still of its pass's phase; the other levels' units keep the kinds they had.
    units = units_of(SHOTS, SEGMENTS, 1, None, 100, start="decode", each_frame=True)
    kinds = {kind for unit in units for kind, _ in unit.parts}
    assert kinds == {"encode-alone", "window-alone", "decode-alone", "draw", "enter-dit",
                     "enter-decode"}  # fmt: skip
    assert {unit.phase for unit in units} == {"encode", "window", "decode"}
    frames = sum(shot.frames for shot in SHOTS)
    assert sum(unit.phase == "window" for unit in units) == frames
    assert [unit.parts for unit in units if unit.key == ("encode", 0)] == [
        (("encode-alone", SHOTS[0].frames),)
    ]
    packed = units_of(SHOTS, SEGMENTS, 1, 5, 100, start="decode")
    assert not {kind for unit in packed for kind, _ in unit.parts} & set(timing.ALONE.values())


def test_a_frame_alone_s_frames_are_not_padded() -> None:
    # Each frame alone is a shot of one frame, which pads to none: N frames are N, where a shot's
    # encode of N frames is padded to 4n + 1.
    clock = Clock({"encode-alone": Model(1.0, 0.5), "encode": Model(1.0, 0.5)})
    assert clock.estimate("encode-alone", 6) == pytest.approx(1.0 + 0.5 * 6)
    assert clock.estimate("encode", 6) == pytest.approx(1.0 + 0.5 * 9)


def test_the_calibration_times_frames_alone_through_each_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With `alone`, after the steps of before: a frame alone through each pass, unmeasured (the
    # first call at a frame's shapes), then calibration.ALONE_FRAMES frames each encoded alone
    # after a window of one latent, each sampled in a window of one latent, each decoded alone.
    steady = Steady(monkeypatch)
    plain = calibrate(steady.models, TARGET, Plan(9), 9).clock.record()
    steady = Steady(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 9, alone=True)
    count = calibration.ALONE_FRAMES
    assert count == 3
    decoding = {"tiles": None, "store": None, "tail_frames": False}
    frame = ("encode", 1, TARGET, TARGET, untiled())
    assert steady.called[12:] == [
        # The warm-up: a frame alone through each pass.
        frame,
        ("window", [(0, 1)]),
        ("decode", 1, 1, decoding),
        # The window the measured encodes come after, as a run's encodes come after a window.
        ("window", [(0, 1)]),
        *[frame] * count,
        *[("window", [(0, 1)])] * count,
        *[("decode", 1, 1, decoding)] * count,
    ]
    record = found.clock.record()
    # The steps of before give the models of before: every other level's estimate unchanged.
    for kind in (*timing.KINDS, *timing.TERMS):
        assert record[kind] == plain[kind], kind
    # An encode of frames alone: the change into the encode's phase in its constant, as the
    # encode's model holds it, each frame Steady's encode of one frame, 1.5 s. The change is the
    # fifth into that phase (0.4 + 4 x 0.5 s), the measured encodes coming after the warm-up's.
    assert steady.changes["encode"] == 5
    assert record["encode-alone"] == {
        "constant": pytest.approx(0.4 + 4 * 0.5),
        "rate": pytest.approx(steady.encoding(1)),
        "correction": 1.0,
        "units": 0,
    }
    # A frame's window: Steady's window of one latent, its draw taken out, by the token.
    assert record["window-alone"] == {
        "constant": 0.0,
        "rate": pytest.approx((1.0 + 0.0001 * PER_LATENT) / PER_LATENT),
        "correction": 1.0,
        "units": 0,
    }
    # A decode of frames alone: Steady's decode of one frame, 5 s, a frame.
    assert record["decode-alone"] == {
        "constant": pytest.approx(0.0),
        "rate": pytest.approx(3.0 + 2.0),
        "correction": 1.0,
        "units": 0,
    }
    # The terms' medians are those of the steps of before: no change of phase of the frames
    # alone counted among them.
    assert steady.entered[-2:] == ["dit", "decode"]


def test_without_alone_the_calibration_times_no_frame_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steady = Steady(monkeypatch)
    found = calibrate(steady.models, TARGET, Plan(9), 9)
    assert len(steady.called) == 12
    assert not set(found.clock.record()) & set(timing.ALONE.values())


def test_the_level_s_units_are_priced_by_the_frames_alone_and_the_others_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The level's estimate is its frames alone's: each run's encode the constant plus a frame's
    # rate a frame, each frame's window a window of one latent and its draw, each run's decode a
    # frame's decode a frame; the other levels' are what a calibration without `alone` gives.
    steady = Steady(monkeypatch)
    plain = calibrate(steady.models, TARGET, Plan(9), 9).clock
    steady = Steady(monkeypatch)
    clock = calibrate(steady.models, TARGET, Plan(9), 9, alone=True).clock
    for per_shot in (1, 2, 4):
        units = units_of(SHOTS, SEGMENTS, per_shot, 5, PER_LATENT, start="decode")
        assert job_times(clock, units) == job_times(plain, units)
    units = units_of(SHOTS, SEGMENTS, 1, None, PER_LATENT, start="decode", each_frame=True)
    times = job_times(clock, units)
    assert times is not None
    record = clock.record()

    def model(kind: str) -> tuple[float, float]:
        entry = record[kind]
        assert isinstance(entry, dict)
        return float(entry["constant"]), float(entry["rate"])

    encoding, windowing, decoding = (model(kind) for kind in timing.ALONE.values())
    frames = sum(shot.frames for shot in SHOTS)
    assert times.encode == pytest.approx(len(SHOTS) * encoding[0] + frames * encoding[1])
    entering = model("enter-dit")[0] * len(SHOTS)
    drawn = model("draw")[1] * PER_LATENT * frames
    assert times.windows == pytest.approx(frames * windowing[1] * PER_LATENT + drawn + entering)
    decodes = model("enter-decode")[0] * len(SEGMENTS)
    assert times.decode == pytest.approx(decodes + frames * decoding[1] + len(SHOTS) * decoding[0])


def test_a_frame_alone_s_parts_correct_their_own_models() -> None:
    # The run gives a frame alone's parts their own kinds (run._sample_frames, _decode_frames):
    # they correct the frames alone's models, never the packed ones'.
    clock = Clock({kind: Model(0.0, 1.0) for kind in (*timing.KINDS, *timing.ALONE.values())})
    clock.observe("encode-alone", 10, 20.0)
    assert clock.estimate("encode-alone", 10) == pytest.approx(15.0)  # median of 1 and 2
    assert clock.estimate("encode", 9) == pytest.approx(9.0)
