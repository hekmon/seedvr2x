"""The startup check refuses an ffmpeg without what seedvr2x needs: fake builds on PATH."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import library_fixtures
import pytest
from posix_only import SHELL_FAKE

from media import ffmpeg
from media.ffmpeg import MediaError

pytestmark = SHELL_FAKE

FILTERS = ("zscale", "format", "scale", "setparams", "split", "select", "idet", "deband", "null")

# setparams' options as ffmpeg n9.0.2's -h filter=setparams lists them, each with its help, and
# the named values of two of them (the others' left out): (name, value, help).
SETPARAMS = {
    "field_mode": (
        "select interlace mode (from -1 to 2) (default auto)",
        [
            ("auto", "-1", "keep the same input field"),
            ("bff", "0", "mark as bottom-field-first"),
            ("tff", "1", "mark as top-field-first"),
            ("prog", "2", "mark as progressive"),
        ],
    ),
    "range": ("select color range (from -1 to 2) (default auto)", []),
    "color_primaries": ("select color primaries (from -1 to 256) (default auto)", []),
    "color_trc": ("select color transfer (from -1 to 256) (default auto)", []),
    "colorspace": ("select colorspace (from -1 to 17) (default auto)", []),
    "chroma_location": (
        "select chroma sample location (from -1 to 6) (default auto)",
        [
            ("auto", "-1", "keep the same chroma location"),
            ("unspecified", "0", ""),
            ("unknown", "0", ""),
            ("left", "1", ""),
            ("center", "2", ""),
            ("topleft", "3", ""),
            ("top", "4", ""),
            ("bottomleft", "5", ""),
            ("bottom", "6", ""),
        ],
    ),
    "alpha_mode": ("select alpha moda (from -1 to 2) (default auto)", []),
}
# setparams before ffmpeg 7.1, without chroma_location (libavfilter/vf_setparams.c at n6.1 and
# n7.0).
WITHOUT_CHROMA_LOCATION = tuple(name for name in SETPARAMS if name != "chroma_location")


def setparams_help(options: tuple[str, ...]) -> list[str]:
    """-h filter=setparams's lines as ffmpeg n9.0.2 prints them, listing `options`."""
    lines = [
        "Filter setparams",
        "  Force field, or color property for the output video frame.",
        "    Inputs:",
        "       #0: default (video)",
        "    Outputs:",
        "       #0: default (video)",
        "setparams AVOptions:",
    ]
    for name in options:
        description, values = SETPARAMS[name]
        lines.append(f"   {name:<17} {'<int>':<12} ..FV....... {description}")
        lines += [
            f"     {value:<15} {number:<12} ..FV......." + (f" {said}" if said else "")
            for value, number, said in values
        ]
    return [*lines, "", "", "Exiting with exit code 0"]


ENCODERS = ("ffv1", "rawvideo", "wrapped_avframe", "png")
DECODERS = ("ffv1", "rawvideo", "h264")
MUXERS = ("matroska", "framehash", "null", "rawvideo", "image2")
# What an assembly asks besides (ffmpeg.ASSEMBLY_DEMUXERS, ASSEMBLY_BITSTREAM_FILTERS), each as
# ffmpeg lists it: a demuxer of two names on one line, a bitstream filter alone on its own.
DEMUXERS = ("concat", "matroska,webm", "mov,mp4,m4a,3gp,3g2,mj2")
BITSTREAM_FILTERS = ("aac_adtstoasc", "null", "setts")


def fake_build(
    directory: Path,
    filters: tuple[str, ...] = FILTERS,
    encoders: tuple[str, ...] = ENCODERS,
    decoders: tuple[str, ...] = DECODERS,
    ffprobe: bool = True,
    muxers: tuple[str, ...] = MUXERS,
    setparams: tuple[str, ...] = tuple(SETPARAMS),
    demuxers: tuple[str, ...] | None = None,
    bitstream_filters: tuple[str, ...] | None = None,
    version: str = "n0.0-fake",
) -> None:
    """An ffmpeg answering -filters, -encoders, -decoders, -muxers, -version and -h
    filter=setparams as a real one lays them out (n9.0.2), header included; shell builtins only,
    PATH holding nothing else. Given them, it answers -demuxers and -bsfs too; without, it fails
    on either, as on any question it isn't given."""
    lists = {
        "-filters": ["Filters:", "  T.. = Timeline support", "  | = Source or sink filter"]
        + [f" .. {name:<16} V->V       A filter." for name in filters],
        "-encoders": ["Encoders:", " V..... = Video", " ------"]
        + [f" V....D {name:<20} A codec." for name in encoders],
        "-decoders": ["Decoders:", " V..... = Video", " ------"]
        + [f" V....D {name:<20} A codec." for name in decoders],
        "-muxers": ["Formats:", " D. = Demuxing supported", " .E = Muxing supported", " ---"]
        + [f"  E  {name:<16} A format." for name in muxers],
        "-version": [f"ffmpeg version {version} Copyright (c) 2000-2026 the FFmpeg developers"],
    }
    if demuxers is not None:
        lists["-demuxers"] = [
            *("Formats:", " D.. = Demuxing supported", " .E. = Muxing supported", " ---"),
            *(f" D   {name:<15} A format." for name in demuxers),
        ]
    if bitstream_filters is not None:
        lists["-bsfs"] = ["Bitstream filters:", *bitstream_filters]
    cases = "".join(
        f"  {option}) printf '%s\\n' {' '.join(repr(line) for line in lines)} ;;\n"
        for option, lines in lists.items()
    )
    shown = " ".join(repr(line) for line in setparams_help(setparams))
    cases += f"  -h) [ \"$3\" = filter=setparams ] || exit 1; printf '%s\\n' {shown} ;;\n"
    for name in ("ffmpeg", "ffprobe") if ffprobe else ("ffmpeg",):
        script = directory / name
        script.write_text(f'#!/bin/sh\ncase "$2" in\n{cases}  *) exit 1 ;;\nesac\n')
        script.chmod(0o755)


@pytest.fixture
def build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PATH", str(tmp_path))
    return tmp_path


def test_complete_build(build: Path) -> None:
    fake_build(build)
    assert ffmpeg.check() == "n0.0-fake"


WITHOUT_ZSCALE = tuple(name for name in FILTERS if name != "zscale")


# A build of ffmpeg's master names no version (ffbuild/version.sh at n9.0.2): the user's of
# 2026-12-23.
MASTER = "N-130592-g2f9b44c128-20261223"


def test_the_library_s_tests_ask_what_the_check_asks() -> None:
    # The library's tests can't import the command line (core/tests/test_library.py): their copy
    # of what the check asks of ffmpeg (library_fixtures.ffmpeg_reason) is the check's own.
    assert library_fixtures.FFMPEG_FILTERS == ffmpeg.FILTERS
    assert library_fixtures.FFMPEG_ENCODERS == ffmpeg.ENCODERS
    assert library_fixtures.FFMPEG_DECODERS == ffmpeg.DECODERS
    assert library_fixtures.FFMPEG_MUXERS == ffmpeg.MUXERS
    assert library_fixtures.FFMPEG_OPTIONS == ffmpeg.OPTIONS


def test_a_build_of_master_is_accepted_by_its_listings(build: Path) -> None:
    # No version to read: the check and the library's tests take the build by what it lists
    # (under a master build, 42 of the library's tests against ffmpeg skipped while they asked
    # for a release 7.1 or later, 2026-12-24).
    fake_build(build, version=MASTER)
    assert ffmpeg.check() == MASTER
    assert library_fixtures.ffmpeg_reason() is None


@pytest.mark.parametrize(
    ("lists", "missing"),
    [
        ({"filters": WITHOUT_ZSCALE}, "the zscale filter"),
        (
            {"setparams": WITHOUT_CHROMA_LOCATION},
            "the chroma_location option of its setparams filter (ffmpeg 7.1 and later have it)",
        ),
        ({"encoders": ("png", "rawvideo", "wrapped_avframe")}, "the ffv1 encoder"),
        ({"decoders": ("h264", "rawvideo")}, "the ffv1 decoder"),
        ({"muxers": ("matroska", "framehash", "null", "image2")}, "the rawvideo muxer"),
        ({"ffprobe": False}, None),
    ],
)
def test_the_library_s_tests_skip_where_the_check_refuses(
    build: Path, lists: dict[str, Any], missing: str | None
) -> None:
    fake_build(build, version=MASTER, **lists)
    with pytest.raises(MediaError):
        ffmpeg.check()
    assert library_fixtures.ffmpeg_reason() == (
        "ffmpeg and ffprobe are not on PATH"
        if missing is None
        else f"the ffmpeg on PATH lacks {missing}: no build seedvr2x accepts"
    )


def test_without_zscale_says_how_to_get_it(build: Path) -> None:
    fake_build(build, filters=WITHOUT_ZSCALE)
    with pytest.raises(MediaError, match=r"lacks the zscale filter\. seedvr2x needs ffmpeg 7\.1"):
        ffmpeg.check()


# The refusal of a build without setparams' chroma_location, after its ffmpeg's path.
WITHOUT_OPTION = (
    " lacks the chroma_location option of its setparams filter (ffmpeg 7.1 and later have it)."
    " seedvr2x needs ffmpeg 7.1 or later with zscale, which comes with libzimg (ffmpeg configured"
    " with --enable-libzimg): the builds of https://github.com/BtbN/FFmpeg-Builds will do, and so"
    " will Ubuntu's ffmpeg package from 25.04 on (24.04's is 6.1)."
)


def test_without_chroma_location(build: Path) -> None:
    # setparams' chroma_location came with ffmpeg 7.1 (ffmpeg.OPTIONS): checked as the filter's
    # help lists it, never by the version, a build without it is refused, saying which ffmpeg to
    # get; without zscale too, both are said, and which ffmpeg to get once.
    fake_build(build, setparams=WITHOUT_CHROMA_LOCATION)
    with pytest.raises(MediaError) as refused:
        ffmpeg.check()
    assert str(refused.value) == f"{build / 'ffmpeg'}{WITHOUT_OPTION}"
    fake_build(build, filters=WITHOUT_ZSCALE, setparams=WITHOUT_CHROMA_LOCATION)
    with pytest.raises(MediaError) as refused:
        ffmpeg.check()
    both = WITHOUT_OPTION.replace(" lacks ", " lacks the zscale filter, ", 1)
    assert str(refused.value) == f"{build / 'ffmpeg'}{both}"


# The command line, exiting 4 should anything after the build's check run: its conversions'
# fingerprint, the source's probe, the first pass or the model files' check; 3 once torch is
# imported. A failed assert would exit 1, as a refusal does (test_cli.py's EARLY).
AFTER_CHECK = """
import sys

import main as cli
from media import fingerprint, source
from seedvr2x import weights


def ran(*args, **kwargs):
    sys.exit(4)


fingerprint.fingerprint = source.declare = source.first_pass = weights.check_models = ran
status = cli.main(sys.argv[1:])
sys.exit(3 if "torch" in sys.modules else status)
"""


def test_refused_before_anything(tmp_path: Path) -> None:
    # The build is checked first, but for a directory given as the source (cli._run): a build
    # without setparams' chroma_location is refused before the fingerprint, which would fail on
    # it with ffmpeg's own error, the source, the first pass, the model files and torch, exit 1,
    # nothing written.
    build = tmp_path / "build"
    build.mkdir()
    # With what an assembly needs, which a .mkv path's job asks of the build too (cli._run): the
    # option alone is missing.
    fake_build(
        build,
        setparams=WITHOUT_CHROMA_LOCATION,
        demuxers=DEMUXERS,
        bitstream_filters=BITSTREAM_FILTERS,
    )
    source = tmp_path / "in.mkv"
    source.write_bytes(b"")
    files = sorted(tmp_path.rglob("*"))
    for output in ("out", "out.mkv"):
        args = [str(source), "-o", str(tmp_path / output), "--model-dir", str(tmp_path)]
        result = subprocess.run(
            [sys.executable, "-c", AFTER_CHECK, *args],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PATH": str(build)},
        )
        assert result.returncode == 1, result.stderr
        assert f"{build / 'ffmpeg'}{WITHOUT_OPTION}\n" in result.stderr
        assert sorted(tmp_path.rglob("*")) == files


def without(names: tuple[str, ...], name: str) -> tuple[str, ...]:
    return tuple(other for other in names if other != name)


@pytest.mark.parametrize(
    ("filters", "encoders", "decoders", "muxers", "missing"),
    [
        # Each one seedvr2x's own commands use (ffmpeg.FILTERS, ENCODERS, DECODERS, MUXERS):
        # idet, which the first pass runs, select and split, which the reads use, deband,
        # --deband's, which the conversions' fingerprint runs at every start, the null graph
        # of an output without filters; rawvideo, the frames raw on a pipe or hashed;
        # wrapped_avframe and null, idet's output; framehash, the frame index's CRC-32s.
        *(
            (without(FILTERS, name), ENCODERS, DECODERS, MUXERS, f"the {name} filter")
            for name in ("idet", "select", "split", "scale", "deband", "null")
        ),
        (FILTERS, ("png", "rawvideo", "wrapped_avframe"), DECODERS, MUXERS, "the ffv1 encoder"),
        *(
            (FILTERS, without(ENCODERS, name), DECODERS, MUXERS, f"the {name} encoder")
            for name in ("rawvideo", "wrapped_avframe")
        ),
        (FILTERS, ENCODERS, ("h264", "rawvideo"), MUXERS, "the ffv1 decoder"),
        (FILTERS, ENCODERS, ("ffv1", "h264"), MUXERS, "the rawvideo decoder"),
        *(
            (FILTERS, ENCODERS, DECODERS, without(MUXERS, name), f"the {name} muxer")
            for name in ("framehash", "null", "rawvideo", "matroska")
        ),
    ],
)
def test_incomplete_build(
    build: Path,
    filters: tuple[str, ...],
    encoders: tuple[str, ...],
    decoders: tuple[str, ...],
    muxers: tuple[str, ...],
    missing: str,
) -> None:
    fake_build(build, filters, encoders, decoders, muxers=muxers)
    with pytest.raises(MediaError, match=f"lacks {missing}") as refused:
        ffmpeg.check()
    assert "libzimg" not in str(refused.value)


def test_scdet_no_longer_needed(build: Path) -> None:
    # TransNetV2 detects the cuts (DESIGN.md, Shot detection): a build without scdet runs; nor
    # are settb and metadata, the first pass's before it read the decoder's timestamps, needed.
    assert not {"scdet", "settb", "metadata"} & set(ffmpeg.FILTERS)
    fake_build(build)
    assert ffmpeg.check() == "n0.0-fake"


def test_without_ffprobe(build: Path) -> None:
    fake_build(build, ffprobe=False)
    with pytest.raises(MediaError, match="ffprobe not found"):
        ffmpeg.check()


def test_png_encoder_and_muxer_needed_only_for_png_output(build: Path) -> None:
    fake_build(build, encoders=without(ENCODERS, "png"), muxers=without(MUXERS, "image2"))
    assert ffmpeg.check() == "n0.0-fake"
    with pytest.raises(MediaError, match="lacks the png encoder, the image2 muxer"):
        ffmpeg.check(("png",), ("image2",))


def test_an_assembly_asks_for_what_the_join_uses(build: Path) -> None:
    # A job that assembles its segments into one file: the concat and Matroska demuxers and the
    # setts bitstream filter, each refused by name when the build lacks it; a job that doesn't
    # assemble asks ffmpeg neither listing, which this build fails on without them.
    fake_build(build)
    assert ffmpeg.check() == "n0.0-fake"
    with pytest.raises(MediaError, match="ffmpeg -demuxers failed"):
        ffmpeg.check(assembly=True)
    fake_build(build, demuxers=DEMUXERS, bitstream_filters=BITSTREAM_FILTERS)
    assert ffmpeg.check(assembly=True) == "n0.0-fake"
    for demuxers, filters, missing in (
        (without(DEMUXERS, "concat"), BITSTREAM_FILTERS, "the concat demuxer"),
        (without(DEMUXERS, "matroska,webm"), BITSTREAM_FILTERS, "the matroska demuxer"),
        (DEMUXERS, without(BITSTREAM_FILTERS, "setts"), "the setts bitstream filter"),
        (("matroska",), ("null",), "the concat demuxer, the setts bitstream filter"),
    ):
        fake_build(build, demuxers=demuxers, bitstream_filters=filters)
        with pytest.raises(MediaError) as refused:
            ffmpeg.check(assembly=True)
        assert str(refused.value) == f"{build / 'ffmpeg'} lacks {missing}."
        assert ffmpeg.check() == "n0.0-fake"


# The Matroska muxer's options as -h muxer=matroska lists them, n9.0.2's and those of ffmpeg's
# master of 2026-12-23, which brought timestamp_scale (9ced9e34): (name, type, help), the named
# values of default_mode left out.
MATROSKA_OPTIONS = (
    ("reserve_index_space", "<int>", "reserve a given amount of space (default 0)"),
    ("cues_to_front", "<boolean>", "move Cues (the index) to the front (default false)"),
    ("cluster_time_limit", "<int64>", "store at most the provided number of milliseconds"),
    ("timestamp_scale", "<int64>", "clock of the file in nanoseconds, 0 to pick one finer"),
    ("default_mode", "<int>", "control how a track's FlagDefault is inferred (from 0 to 2)"),
)


def matroska_build(directory: Path, options: tuple[str, ...]) -> None:
    """An ffmpeg answering -h muxer=matroska alone, listing `options` of MATROSKA_OPTIONS as a
    real one lays them out, header and named values included; failing on anything else."""
    lines = [
        "Muxer matroska [Matroska]:",
        "    Common extensions: mkv.",
        "matroska/webm muxer AVOptions:",
        *(
            f"  -{name:<17} {kind:<12} E.......... {said}"
            for name, kind, said in MATROSKA_OPTIONS
            if name in options
        ),
        "     infer           0            E.......... for each track type, mark each track",
        "",
        "",
        "Exiting with exit code 0",
    ]
    shown = " ".join(repr(line) for line in lines)
    script = directory / "ffmpeg"
    script.write_text(
        f'#!/bin/sh\n[ "$2 $3" = "-h muxer=matroska" ] || exit 1\nprintf \'%s\\n\' {shown}\n'
    )
    script.chmod(0o755)


def test_matroska_s_millisecond_asked_only_of_a_build_that_lists_it(build: Path) -> None:
    # Every Matroska file seedvr2x's ffmpeg writes is given its clock, the millisecond, where the
    # muxer lists timestamp_scale (ffmpeg.MATROSKA_CLOCK; master since 9ced9e34 picks 10 µs for a
    # file with audio), and nothing where it doesn't: n9.0.2 and 7.1 refuse an option they lack.
    # A listing that fails is a failure, never taken for a build without the option.
    names = tuple(name for name, _, _ in MATROSKA_OPTIONS)
    matroska_build(build, names)
    assert ffmpeg.matroska_clock() == ("-timestamp_scale", "1000000")
    matroska_build(build, tuple(name for name in names if name != "timestamp_scale"))
    assert ffmpeg.matroska_clock() == ()
    (build / "ffmpeg").write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(MediaError, match="ffmpeg -h muxer=matroska failed"):
        ffmpeg.matroska_clock()
