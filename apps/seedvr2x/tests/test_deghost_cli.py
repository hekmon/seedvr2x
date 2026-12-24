"""--quality deghost on the command line (DESIGN.md, Each frame on its own: `--quality deghost`)
on the CPU, the model replaced by test_cli_run.py's stand-in: a job's frames those of jobs of a
single frame each, on the source as it is, and with --deband on the source ffmpeg debanded,
seeded by their shot's seed (the definition the library's tests/test_clip.py holds for
clip.upscale); the units in their order, the shot's encode, a unit a frame for the DiT, the
segment's decode; the manifest's record of a run that takes each frame alone; a stop inside a
shot's frames and its resume, as the uninterrupted job. The banded clip and its reference
debanded by ffmpeg are test_deband_cli.py's."""

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from test_cli_run import (
    SEED,
    Steps,
    decoded,
    plan_lines,
    stand_in,  # noqa: F401
    steps,  # noqa: F401
    stopped,
    upscale,
)
from test_deband import needs_ffmpeg
from test_deband_cli import clips, run_ffmpeg

import run
from seedvr2x import pull
from seedvr2x.passes import FrameTiles, Plan, Tiles

pytestmark = needs_ffmpeg

# The stand-in's master frames (gbrp16le, 128x96), in bytes.
FRAME_BYTES = 3 * 96 * 128 * 2
# test_deband_cli.py's clip (yuv420p, 64x48) as it is and at 16 bits after ffmpeg's deband
# (yuv420p16le), a frame in bytes.
SOURCE_BYTES = {False: 64 * 48 * 3 // 2, True: 64 * 48 * 3 // 2 * 2}
# test_cli_run.py's JOB's cut list (cuts.txt: shots of 3, 1 and 21 frames) without its window:
# a frame alone is one latent in the DiT, and --window is refused at deghost.
SHOTS = ((0, 3), (3, 4), (4, 25))
DEGHOST = ("--cuts", "cuts.txt", "--min-segment", "0.12", "--quality", "deghost")


def frames_of(path: Path) -> list[str]:
    """The MD5 of each frame of a master as stored (gbrp16le)."""
    data = decoded(path)
    assert len(data) % FRAME_BYTES == 0
    return [
        hashlib.md5(data[k : k + FRAME_BYTES]).hexdigest() for k in range(0, len(data), FRAME_BYTES)
    ]


def masters(directory: Path) -> list[str]:
    return [frame for path in sorted(directory.glob("seg_*.mkv")) for frame in frames_of(path)]


@pytest.mark.parametrize(
    ("correction", "deband"),
    [("split", False), ("none", False), ("split", True)],
    ids=["split", "none", "split-deband"],
)
def test_each_frame_is_a_job_of_that_frame_alone_seeded_by_its_shot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    correction: str,
    deband: bool,
) -> None:
    # Frame f of a shot starting at s is a job of that frame alone, on the source as it is (the
    # level reads it so: DESIGN.md, Each frame on its own, 2026-11-19), or with --deband on the
    # source ffmpeg debanded (test_deband_cli.py's reference), trimmed to the frame, seeded 42 +
    # s, so that its one shot is seeded as the shot is: bit for bit as stored, and its dumped
    # float32 frame. Each encode reads its frame alone, the same frames the single jobs read.
    banded, prefiltered = clips(tmp_path, monkeypatch)
    source, frame_bytes = (prefiltered if deband else banded), SOURCE_BYTES[deband]
    reads: list[str] = []
    encode = steps.encode

    def reading(models: object, read: Any, count: int, *arguments: Any, **keywords: Any) -> object:
        frames = read(count)
        reads.append(hashlib.md5(frames.tobytes()).hexdigest())
        return encode(models, lambda n: frames[:n], count, *arguments, **keywords)

    monkeypatch.setattr(run, "encode_shot", reading)
    options = ("--color-correction", correction)
    flag = ("--deband",) if deband else ()
    dump = tmp_path / "dump"
    assert (
        upscale(tmp_path, banded, "job", *DEGHOST, *flag, *options, "--dump-frames", str(dump)) == 0
    )
    got, job_reads = masters(tmp_path / "job"), list(reads)
    assert len(got) == 25 and len(job_reads) == 25
    (tmp_path / "empty.txt").write_text("")
    expected: list[str] = []
    single_reads: list[str] = []
    for start, end in SHOTS:
        for frame in range(start, end):
            alone = tmp_path / f"frame_{frame}.mkv"
            run_ffmpeg(
                *("-i", str(source), "-vf"),
                f"trim=start_frame={frame}:end_frame={frame + 1},setpts=PTS-STARTPTS",
                *("-c:v", "ffv1", str(alone)),
            )
            whole = decoded(source)
            assert decoded(alone) == whole[frame * frame_bytes : (frame + 1) * frame_bytes]
            reads.clear()
            name, dumped = f"single_{frame}", tmp_path / f"dump_{frame}"
            assert (
                upscale(
                    *(tmp_path, alone, name, "--cuts", "empty.txt", *options),
                    *("--seed", str(SEED + start), "--dump-frames", str(dumped)),
                )
                == 0
            )
            expected += masters(tmp_path / name)
            single_reads += reads
            single = np.load(dumped / "frame_000000.npy")
            assert np.array_equal(np.load(dump / f"frame_{frame:06d}.npy"), single)
    assert got == expected
    assert job_reads == single_reads


@pytest.mark.usefixtures("stand_in")
def test_the_units_the_record_and_the_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    banded, _ = clips(tmp_path, monkeypatch)
    caplog.set_level("INFO")
    assert upscale(tmp_path, banded, "out", *DEGHOST) == 0
    # Each shot: its frames' encodes, one a frame, then its frames' windows, one a frame, each
    # seeded by the shot (the stand-in names a call by its seed less the job's: the shot's first
    # frame); then each segment's decode, a frame at a time.
    calls = [call for call in steps.calls]
    expected: list[str] = []
    for start, end in SHOTS:
        expected += [f"encode {start}"] * (end - start) + [f"window {start}:0"] * (end - start)
    decodes = [call for call in calls if call.startswith("decode")]
    assert [call for call in calls if not call.startswith("decode")] == expected
    # The stand-in names a decode by the latent's first value, its shot's first frame.
    assert decodes == [f"decode {start}" for start, end in SHOTS for _ in range(start, end)]
    content = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert content["settings"]["quality"] == "deghost"
    # The source read as it is: no deband in the settings, nor its line in the plan.
    assert "deband" not in content["settings"]
    for (start, end), shot in zip(SHOTS, content["shots"], strict=True):
        # One run a shot, its latents its frames, no window listed: one a frame; done whole.
        assert shot == {
            "start": start,
            "end": end,
            "seed": SEED + start,
            "latents": end - start,
            "encoded": True,
            "windows_done": end - start,
        }
    lines = plan_lines(caplog)
    assert "plan: windows: one a frame, of its one latent, the frame's own DiT step" in lines
    assert (
        "plan: shots: 3, the longest of 21 frames, each frame a latent of its own (--quality"
        " deghost)" in lines
    )
    assert (
        "plan: quality: deghost, each frame of a shot upscaled on its own, in a latent of its"
        " own, from the shot's noise, a frame's memory: for animation whose fast scenes ghost,"
        " where the model blends the drawings a latent packs, nothing measured on live action;"
        " --quality standard, enhanced or maximum packs a shot's frames in its latents"
    ) in lines
    assert not [line for line in lines if line.startswith("plan: deband:")]
    # The unit lines name each frame.
    assert "shot 3/3's frame 21/21" in caplog.text or "shot 3/3: frame 21/21" in caplog.text


def test_a_stop_inside_a_shots_frames_resumes_as_the_uninterrupted_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
) -> None:
    # Stopped in the third shot's 8th frame's window, after the frames before it are kept: the
    # resume samples on from that frame, from the latents kept, and the masters are the
    # uninterrupted job's; nothing of the run is left in the job's directory.
    banded, _ = clips(tmp_path, monkeypatch)
    options = (*DEGHOST, "--color-correction", "split")
    assert upscale(tmp_path, banded, "whole", *options) == 0
    uninterrupted = masters(tmp_path / "whole")
    windows = steps.windows
    count = 0

    def stopping(models: object, latent: torch.Tensor, *rest: Any) -> Iterator[torch.Tensor]:
        nonlocal count
        count += 1
        if count == 3 + 1 + 8:
            raise KeyboardInterrupt
        return windows(models, latent, *rest)

    monkeypatch.setattr(run, "sample_windows", stopping)
    stopped(tmp_path, banded, "out", *options)
    content = json.loads((tmp_path / "out" / "manifest.json").read_text())
    third = content["shots"][2]
    assert (third["encoded"], third["windows_done"]) == (True, 7)
    kept = sorted(path.name for path in (tmp_path / "out" / "resume" / "shot_000004").iterdir())
    assert kept == [
        *("input.crc32", "input.mkv"),
        *(f"latent_{frame:06d}.pt" for frame in range(7, 21)),
        *(f"window_{frame:04d}.pt" for frame in range(7)),
    ]
    steps.calls.clear()
    monkeypatch.setattr(run, "sample_windows", windows)
    assert upscale(tmp_path, banded, "out", *options) == 0
    # No encode again: the third shot's frames sampled on from its 8th.
    assert [call for call in steps.calls if not call.startswith("decode")] == ["window 4:0"] * 14
    assert masters(tmp_path / "out") == uninterrupted
    assert not (tmp_path / "out" / "resume").exists()


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize("plan", [False, True], ids=["run", "plan"])
def test_window_is_refused_at_deghost_before_anything_is_made(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    plan: bool,
) -> None:
    # A frame alone is one latent in the DiT, with no windows to cap: --window refused at the
    # start, as a picture refuses it, in the command line's words, before the first pass, the
    # card read or a model loaded: no job directory, no plan's file, nothing else beside the
    # source.
    banded, _ = clips(tmp_path, monkeypatch)
    before = sorted(path.name for path in tmp_path.iterdir())
    options = ("--plan", "plan.txt") if plan else ()
    assert upscale(tmp_path, banded, "out", *DEGHOST, "--window", "5", *options) == 1
    assert (
        "--window: at --quality deghost each frame is one latent in the DiT, with no windows to"
        " cap; run without --window" in caplog.text
    )
    assert "first pass" not in caplog.text and "plan: " not in caplog.text
    # The stand-in models' files upscale writes beside the source (test_cli_run.upscale) alone.
    made = {path.name for path in tmp_path.iterdir()} - set(before)
    assert made <= {"w.safetensors", pull.DETECTOR}
    assert not (tmp_path / "out").exists() and not (tmp_path / "plan.txt").exists()


@pytest.mark.usefixtures("stand_in")
def test_a_plan_at_deghost_says_every_levels_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # --plan says each level's time (main._say_times): the plan at deghost is a frame's, its
    # window a latent, and the levels that pack a shot's frames are counted uncapped there
    # (main._level_units), not laid out by that window, which no shot of theirs takes.
    banded, _ = clips(tmp_path, monkeypatch)
    caplog.set_level("INFO")
    assert upscale(tmp_path, banded, "out", *DEGHOST, "--plan", "plan.txt") == 0
    [line] = [message for message in caplog.messages if message.startswith("time at each")]
    for level in ("standard", "enhanced", "maximum"):
        assert f"{level} about " in line, line
    assert "deghost about " in line and "(this job's)" in line


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("level", "plan"),
    [("deghost", True), ("deghost", False), ("standard", True), ("standard", False)],
)
def test_the_calibration_is_told_where_the_jobs_plan_is_a_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str, plan: bool
) -> None:
    # The switch of the calibration's scratch (calibrate's frame_plan) is the job's level, not
    # `alone`, which every --plan sets: at deghost, its plan a frame's, the passes that time the
    # other levels keep their scratch in memory (tests/test_timing.py holds where), whether the
    # job runs or plans (every run calibrates); a job at standard's, its plan packing a shot's
    # frames, as before.
    import calibration

    banded, _ = clips(tmp_path, monkeypatch)
    told: list[dict[str, Any]] = []
    calibrate = calibration.calibrate

    def recorded(*arguments: Any, **options: Any) -> Any:
        told.append(options)
        return calibrate(*arguments, **options)

    monkeypatch.setattr(calibration, "calibrate", recorded)
    options = DEGHOST if level == "deghost" else (*DEGHOST[:-2], "--window", "5")
    if plan:
        options = (*options, "--plan", "plan.txt")
    assert upscale(tmp_path, banded, "out", *options) == 0
    assert [each["frame_plan"] for each in told] == [level == "deghost"]
    assert [each["alone"] for each in told] == [plan or level == "deghost"]


def marked(tmp_path: Path, lengths: list[int], quality: str, marks: dict[int, str]) -> Any:
    """A job's manifest (test_units.job's) of shots of `lengths` frames at `quality`, the shots
    starting at each frame of `marks` marked with its level (manifest.MARKS)."""
    from itertools import accumulate

    from test_units import job

    from job import QUALITY, OutputSegment, shot_runs
    from manifest import MARKS, Manifest
    from seedvr2x.shotruns import shot_levels
    from seedvr2x.shots import Shot, shot_layout

    ends = list(accumulate(lengths))
    shots = [Shot(end - length, end) for end, length in zip(ends, lengths, strict=True)]
    base = job(tmp_path, shots, [OutputSegment("a", 0, ends[-1])], quality=quality)
    settings = {**base.settings, MARKS: [[start, level] for start, level in marks.items()]}
    levels = shot_levels(shots, quality, marks)
    layouts = [
        shot_layout(each.frames, 5)
        for shot, level in zip(shots, levels, strict=True)
        for each in shot_runs(shot, QUALITY[level])
    ]
    return Manifest(
        *(base.path, settings, base.environment, base.source, shots, layouts),
        *(base.segments, base.files, base.output, base.plan),
    )


@pytest.mark.parametrize(
    ("lengths", "quality", "marks", "frames"),
    [
        # Marks that mix levels, a packed shot longer than a frame among them: a packed shot of
        # one frame takes the plan's own, as in a job of packed shots, the frames of the shot
        # marked `deghost` the frames' (design, 2026-12-02: by the plan and the run's level,
        # never by a run's length alone).
        ([1, 8, 4], "standard", {9: "deghost"}, [False, False, True]),
        ([1, 8, 4], "standard", {}, [False, False, False]),
        # A run of one frame of a longer shot (from frame 3 of a shot of 4 at `maximum`).
        ([4], "maximum", {}, [False, False, False, False]),
        # A plan that is a frame's, every shot it is made for of one frame: every run takes the
        # frames', a packed shot of one frame's too.
        ([1, 1], "standard", {}, [True, True]),
        ([1, 4], "standard", {1: "deghost"}, [True, True]),
        ([3, 4], "deghost", {}, [True, True]),
    ],
)
def test_a_runs_tiles_are_the_frames_by_the_plan_and_its_level(
    tmp_path: Path, lengths: list[int], quality: str, marks: dict[int, str], frames: list[bool]
) -> None:
    # run._passes: the frames' tiles (Plan.frame_tiles) or the plan's own for each run; a plan
    # without the frames' tiles gives every run its own (run._decode_frames and
    # run._sample_frames take Plan.frame_encode_tiles and frame_decode_tiles, the plan's own
    # there).
    from dataclasses import replace

    from seedvr2x.passes import FrameTiles, Plan, Tiles

    plan = Plan(9, Tiles(512), Tiles(256), frame_tiles=FrameTiles(None, Tiles(1024)))
    manifest = marked(tmp_path, lengths, quality, marks)
    passes = run._passes  # pyright: ignore[reportPrivateUsage]
    assert len(manifest.runs) == len(frames)
    for index, framed in enumerate(frames):
        own = (Tiles(512), Tiles(256))
        assert passes(manifest, plan, index) == ((None, Tiles(1024)) if framed else own), index
        assert passes(manifest, replace(plan, frame_tiles=None), index) == own


@pytest.mark.parametrize("quality", ["deghost", "standard"])
def test_a_frame_alones_tiled_pass_keeps_its_scratch_in_memory(
    tmp_path: Path, quality: str
) -> None:
    # The 96 GB card at 1080p (94.26 GiB free, a driver that refuses): the plan's own passes
    # untiled, a frame alone's in 1280/832-px tiles; at deghost and for the frames of a shot
    # marked deghost beside a packed one, a frame's pass takes its store in system memory, the
    # plan's allowance a frame's scratch (shot_plan._kept), where with none it was a file in the
    # shot's directory, made, mapped and removed at every frame (review, 2026-12-24).
    import planner
    from seedvr2x.frames import padded_size
    from seedvr2x.shot_plan import Pins
    from seedvr2x.shotruns import planned_shots, shot_levels
    from seedvr2x.shots import Shot
    from units import Units

    marks = {} if quality == "deghost" else {3: "deghost"}
    manifest = marked(tmp_path, [3, 4], quality, marks)
    shots = [Shot(0, 3), Shot(3, 7)]
    levels = shot_levels(shots, quality, marks)
    plan, _ = planner.plan(
        round(94.26 * 1024**3), (1080, 1920), planned_shots(shots, levels), Pins(),
        64 * 1024**3, split=True, alone=quality != "deghost",
    )  # fmt: skip
    assert (plan.encode_tiles, plan.decode_tiles) == (None, None)
    assert plan.frame_tiles == FrameTiles(Tiles(1280), Tiles(832))
    units = Units(tmp_path / "job", manifest)
    padded = padded_size((1080, 1920))
    index = len(manifest.runs) - 1  # the frames alone's run: a shot's at deghost, the marked one
    encode, decode = run._passes(manifest, plan, index)  # pyright: ignore[reportPrivateUsage]
    assert (encode, decode) == (Tiles(1280), Tiles(832))
    for tiles in (encode, decode):
        store = run._scratch(units, index, tiles, plan.scratch_allowance)  # pyright: ignore[reportPrivateUsage]
        assert store is not None and store.where(1, padded) == "system memory"
        with store.store(1, padded):
            assert not (tmp_path / "job").exists()
        # With the allowance of before, none: a file beside the units.
        before = run._scratch(units, index, tiles, 0)  # pyright: ignore[reportPrivateUsage]
        assert before is not None and before.where(1, padded) != "system memory"


def test_a_frames_window_files_are_named_past_9999() -> None:
    # A shot of each frame alone has a window a frame: past 9,999 frames, 5 digits, a unit file
    # still (resume.UNIT_FILE), as the latents of 6 digits and more are.
    import resume
    from units import frame_latent, window_file

    for name in (window_file(9999), window_file(12345), frame_latent(0), frame_latent(1234567)):
        assert resume.UNIT_FILE.fullmatch(name), name
    assert window_file(12345) == "window_12345.pt" and frame_latent(7) == "latent_000007.pt"


def test_the_help_says_what_deghost_does_and_for_what(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_cli import _option_help  # pyright: ignore[reportPrivateUsage]

    import main as cli

    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = _option_help(capsys.readouterr().out, "--quality")
    for said in (
        "deghost: each frame of a shot upscaled on its own, from the shot's noise,",
        "about twice standard's time over an episode on a 96 GB card and on an RTX 5090",
        "for animation whose fast scenes still ghost, where the model blends the drawings a group"
        " packs",
        "fine details that hold still may change from frame to frame",
        "no eyes judged it on live action, where its measures are mixed",
        "--plan says each level's time on this GPU",
    ):
        assert said in text, said


def reshaped_said(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
    options: tuple[str, ...],
    change: Callable[[Plan], Plan],
    looking: bool = False,
    cuts: str | None = None,
) -> list[str]:
    """The warning of a job stopped inside its frames and resumed with --accept-env-change, its
    recorded shape refused by the memory free (a refusal stood in for the planner's, with its
    shortfall) and planned again as `change` makes it of the recorded plan (planner.plan_again
    stood in for), split into its lines: the run's, stopped at its next window, or with
    `looking`, --plan's, which writes nothing. `cuts`: the cut list's text, test_deband_cli's
    clip's (3 and 4) unless given."""
    import planner
    from seedvr2x.errors import PlanRefused, Shortfall

    banded, _ = clips(tmp_path, monkeypatch)
    if cuts is not None:
        (tmp_path / "cuts.txt").write_text(cuts)
    windows = steps.windows
    count = 0

    def stopping(models: object, latent: torch.Tensor, *rest: Any) -> Iterator[torch.Tensor]:
        nonlocal count
        count += 1
        if count == 2:
            raise KeyboardInterrupt
        return windows(models, latent, *rest)

    monkeypatch.setattr(run, "sample_windows", stopping)
    stopped(tmp_path, banded, "out", *options)
    naming, plain = planner.plan_naming, planner.plan

    def refusing(*job: Any, recorded: Plan | None = None, **named: Any) -> tuple[Plan, Any]:
        if recorded is not None:
            shortfall = Shortfall("the decode", "1.00")
            raise PlanRefused("short", kind="memory", phase="decode", shortfall=shortfall)
        return naming(*job, recorded=recorded, **named)

    def again(*job: Any, recorded: Plan, refused: Any, **named: Any) -> tuple[Plan, Any]:
        made, peaks = plain(*job, recorded=recorded, **named)
        return change(made), peaks

    monkeypatch.setattr(planner, "plan_naming", refusing)
    monkeypatch.setattr(planner, "plan_again", again)
    count = 0
    caplog.clear()
    with_flag = (*options, "--accept-env-change")
    if looking:
        assert upscale(tmp_path, banded, "out", *with_flag, "--plan", "listed.txt") == 0
        key = "a run of the same command with"
    else:
        # Stopped at its first unit, an encode or a window, the warning said before it: the
        # stand-in's passes take no tiles.
        def interrupted(*_: Any, **__: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(run, "encode_shot", interrupted)
        stopped(tmp_path, banded, "out", *with_flag)
        key = "planned again for what is left"
    (said,) = [message for message in caplog.messages if key in message]
    return said.split("\n")


def frames_of_plan(plan: Plan) -> FrameTiles:
    """A plan's frames' tiles, its own where it has none (Plan.frame_encode_tiles)."""
    return FrameTiles(plan.frame_encode_tiles, plan.frame_decode_tiles)


DRIFT = "from here the output is not the uninterrupted run's bit for bit"


@pytest.mark.parametrize("looking", [False, True], ids=["run", "plan"])
def test_a_frames_plan_planned_again_says_no_drift_where_its_frames_tiles_are_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
    looking: bool,
) -> None:
    # Design, 2026-12-04 (W4): every run of a frame's plan takes the frames' tiles
    # (Manifest.takes_frame_tiles), so its own tiles changed and its frames' kept move no bit:
    # no drift sentence, no blank line, in the run's warning and in --plan's (design's check of
    # the words round, L-2, 2026-12-04).
    def own_changed(plan: Plan) -> Plan:
        return replace(
            plan, encode_tiles=Tiles(96), decode_tiles=Tiles(96), frame_tiles=frames_of_plan(plan)
        )

    said = reshaped_said(tmp_path, monkeypatch, steps, caplog, DEGHOST, own_changed, looking)
    assert "encode none -> tiles of 96 px" in said[0] and "decode none -> tiles of 96 px" in said[0]
    if looking:
        assert said[-2].startswith("it would make again: ")
        assert said[-1] == "nothing was written, nothing was discarded"
    else:
        assert said[-1].startswith("made again, from their first: ")
    assert not any(DRIFT in line for line in said) and "" not in said


@pytest.mark.parametrize(
    ("frames", "reason"),
    [
        ((Tiles(96), None), "a frame encoded in other tiles is drawn a little differently"),
        (
            (Tiles(96), Tiles(96)),
            "a frame encoded in other tiles is drawn a little differently; a frame decoded in"
            " other tiles differs slightly",
        ),
        ((None, Tiles(96)), "a frame decoded in other tiles differs slightly"),
    ],
    ids=["encode", "both", "decode alone"],
)
@pytest.mark.parametrize("looking", [False, True], ids=["run", "plan"])
def test_a_frames_plan_planned_again_says_how_a_frame_alone_moves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: Steps,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
    frames: tuple[Tiles | None, Tiles | None],
    reason: str,
    looking: bool,
) -> None:
    # A frame alone's encode in other tiles is drawn a little differently, its decode alone in
    # other tiles differs slightly (research/docs/frame-tiles.md), each said once, in the run's
    # warning and in --plan's, the encode's first where both change (a first shot whose encode was
    # made in the old tiles drifted by its decode alone, RTX 5090, 2026-12-08); no colour drift,
    # no packed run being there.
    def frames_changed(plan: Plan) -> Plan:
        return replace(plan, frame_tiles=FrameTiles(*frames))

    said = reshaped_said(tmp_path, monkeypatch, steps, caplog, DEGHOST, frames_changed, looking)
    drift = [line for line in said if DRIFT in line]
    assert drift == [f"{DRIFT}: {reason}"]
    if looking:
        assert said[-1] == "nothing was written, nothing was discarded"
