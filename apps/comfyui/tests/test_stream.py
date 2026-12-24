"""Upscale Video on a VIDEO read from its file (stream.py, video.py; DESIGN.md, Repository and apps,
the nodes' VIDEO path), on the CPU with the stand-in models: the file's frames, as the node reads
them, through the library's pass (clip.upscale), shot by shot, are the planes of the node's file
bit for bit, at every quality, deghost's each frame alone included, tiled and not, corrected and
not; the source's audio copied packet for packet; the trim, the crop and the rate as ComfyUI gives
them; seedvr2x's record in the file; the memory the run holds the same for a clip ten times as
long, at deghost too; nothing left by a Cancel or an error. Skipped without PyAV, which ComfyUI
ships."""

import ctypes
import gc
import shutil
import subprocess
import sys
import threading
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Any

import comfy.model_management as management
import numpy as np
import numpy.typing as npt
import pytest
import server
import torch
from comfy.utils import ProgressBar
from comfy_api.latest import InputImpl
from comfyui import nodes, plans, progress, stream, video, words
from standins import (
    RESOLUTION,
    TORCH_CUDA_AVAILABLE,
    OnTheCard,
    StandIn,
    card_seen,
    execute,
    handle,
    master_of,
    upscale_video,
)
from test_held import strays
from test_nodes import TARGET, fresh, planned_clip
from test_progress import stop_at, tiled_plans
from test_release import freed
from test_still import TILES, stand_in_dit

from seedvr2x import clip, model, record, tilegrid, waiting
from seedvr2x import files as reserving
from seedvr2x import frames as sizes
from seedvr2x.shots import Shot

av = pytest.importorskip("av")

# The stand-in VAE's picture, 40x24, which the tests' resolution makes 80x48.
WIDTH, HEIGHT = 40, 24


def rgb_frames(count: int, seed: int = 3) -> npt.NDArray[np.uint8]:
    """Frames of `count`, (T, H, W, 3) uint8: noise over a gradient, each its own."""
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0, 200, WIDTH, dtype=np.float32)[None, :, None]
    frames = rng.integers(0, 56, (count, HEIGHT, WIDTH, 3)).astype(np.float32) + ramp
    return frames.astype(np.uint8)


def source(
    path: Path,
    count: int,
    *,
    rate: Fraction = Fraction(24),
    audio: bool = True,
    pix_fmt: str = "yuv420p",
    codec: str = "ffv1",
    times: list[int] | None = None,
) -> Path:
    """A source file at `path` (its container by its suffix): `count` frames of rgb_frames at
    `rate`, FFV1 (or `codec`) in `pix_fmt`, tagged BT.709 limited, with a FLAC tone of the same
    length where `audio`."""
    frames = rgb_frames(count)
    with av.open(str(path), "w") as container:
        stream_: Any = container.add_stream(codec, rate=rate)
        stream_.width, stream_.height, stream_.pix_fmt = WIDTH, HEIGHT, pix_fmt
        rgb = pix_fmt.startswith("gbr")
        stream_.codec_context.colorspace, stream_.codec_context.color_range = (
            (0, 2) if rgb else (1, 1)
        )
        sound: Any = None
        if audio:
            sound = container.add_stream("flac", rate=48000)
            sound.layout = "stereo"
        for index, values in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(values, format="rgb24")
            frame = (
                frame.reformat(format=pix_fmt)
                if rgb
                else frame.reformat(format=pix_fmt, dst_colorspace=1, dst_color_range=1)
            )
            frame.pts = index if times is None else times[index]
            for packet in stream_.encode(frame):
                container.mux(packet)
        for packet in stream_.encode():
            container.mux(packet)
        if sound is not None:
            samples = int(48000 * count / rate)
            tone = (np.sin(np.arange(samples) / 20) * 8000).astype(np.int16)
            for start in range(0, samples, 4608):
                part = np.ascontiguousarray(np.stack([tone[start : start + 4608]] * 2))
                chunk = av.AudioFrame.from_ndarray(
                    part.reshape(1, -1), format="s16", layout="stereo"
                )
                chunk.sample_rate, chunk.pts = 48000, start
                for packet in sound.encode(chunk):
                    container.mux(packet)
            for packet in sound.encode():
                container.mux(packet)
    return path


WHOLE = video.Trim()


def read_frames(
    path: Path | BytesIO, trim: video.Trim = WHOLE, crop: Any = None
) -> npt.NDArray[np.float32]:
    """The frames the node reads of a file, whole: video.probe and video.Decoded's."""
    found = video.probe(path if isinstance(path, BytesIO) else str(path), trim, crop)
    if isinstance(path, BytesIO):
        path.seek(0)
    with video.Decoded(
        path if isinstance(path, BytesIO) else str(path), found, torch.device("cpu")
    ) as decoded:
        return decoded.next_frames(found.frames)


def libraries(
    machine: StandIn,
    frames: npt.NDArray[np.float32],
    cuts: tuple[Shot, ...],
    settings: plans.Settings,
    quality: str = "standard",
) -> npt.NDArray[np.uint16]:
    """The master's planes of the library's pass over each shot of `frames` (clip.upscale, the
    shot's seed), the plan the node makes for them."""
    made = planned_clip(machine, settings, cuts, quality)
    alone = fresh(machine)
    parts = [
        clip.upscale(
            alone,
            frames[each.start : each.end],
            TARGET,
            settings.seed + each.start,
            window=made.window,
            encode_tiles=made.encode_tiles,
            decode_tiles=made.decode_tiles,
            correct=settings.split,
            quality=quality,
            frame_tiles=made.frame_tiles,
        )
        for each in cuts
    ]
    return master_of(np.concatenate(parts))


def run(
    tmp_path: Path, given: Any, settings: plans.Settings, **kwargs: Any
) -> tuple[npt.NDArray[np.uint16], str]:
    out, text = upscale_video(handle(tmp_path), settings, given, RESOLUTION, "1", **kwargs)
    return out, text


def run_video(
    tmp_path: Path, given: Any, settings: plans.Settings, quality: str = "standard", **kwargs: Any
) -> Any:
    """The VIDEO the node gives."""
    inputs: dict[str, Any] = {"color_correction": settings.split, "seed": settings.seed}
    if settings.window is not None:
        inputs["window"] = settings.window
    return execute(
        nodes.UpscaleVideo,
        "1",
        video=given,
        models=handle(tmp_path),
        resolution=RESOLUTION,
        plan_only=False,
        quality=quality,
        **inputs,
        **kwargs,
    )[0]


CUTS = {
    "1 shot": (Shot(0, 21),),
    "2 shots": (Shot(0, 9), Shot(9, 21)),
    "3 shots": (Shot(0, 5), Shot(5, 18), Shot(18, 21)),
}


@pytest.mark.parametrize("quality", ["standard", "enhanced", "maximum"])
@pytest.mark.parametrize("cuts", list(CUTS), ids=list(CUTS))
def test_a_files_video_is_the_librarys_pass_on_its_frames(
    machine: StandIn, tmp_path: Path, cuts: str, quality: str
) -> None:
    path = source(tmp_path / "in.mkv", 21)
    settings = plans.Settings(seed=4, window=5)
    out, text = run(
        tmp_path, InputImpl.VideoFromFile(str(path)), settings, cuts=CUTS[cuts], quality=quality
    )
    expected = libraries(machine, read_frames(path), CUTS[cuts], settings, quality)
    assert out.shape == (21, 3, 48, 80)
    assert out.tobytes() == expected.tobytes()
    assert "the video is read from its file shot by shot" in text


@pytest.mark.parametrize("correct", [True, False], ids=["corrected", "uncorrected"])
@pytest.mark.parametrize("quality", ["standard", "maximum"])
def test_a_tiled_files_video_is_the_librarys_tiled_pass(
    machine: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, correct: bool, quality: str
) -> None:
    tiled_plans(monkeypatch)
    path = source(tmp_path / "in.mkv", 13)
    settings = plans.Settings(seed=2, window=5, color_correction="split" if correct else "none")
    cuts = (Shot(0, 6), Shot(6, 13))
    out, _ = run(tmp_path, InputImpl.VideoFromFile(str(path)), settings, cuts=cuts, quality=quality)
    made = planned_clip(machine, settings, cuts)
    assert made.encode_tiles == TILES and made.decode_tiles == TILES
    expected = libraries(machine, read_frames(path), cuts, settings, quality)
    assert out.tobytes() == expected.tobytes()


@pytest.mark.parametrize("correct", [True, False], ids=["corrected", "uncorrected"])
@pytest.mark.parametrize("tiled", [False, True], ids=["untiled", "tiled"])
@pytest.mark.parametrize("cuts", list(CUTS), ids=list(CUTS))
def test_a_files_video_at_deghost_is_the_librarys_pass_each_frame_alone(
    machine: StandIn,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cuts: str,
    tiled: bool,
    correct: bool,
) -> None:
    """Each frame of a shot alone through the three passes at the shot's seed, its correction
    against its own frame (clip.upscale at deghost, shot by shot): no copy of a shot's frames is
    made, the frame being held for its correction, and a window's file is a frame's alone."""
    if tiled:
        tiled_plans(monkeypatch)
    names: list[str] = []
    real = stream.Workspace.path

    def path(self: stream.Workspace, name: str) -> Path:
        names.append(name)
        return real(self, name)

    monkeypatch.setattr(stream.Workspace, "path", path)
    path_ = source(tmp_path / "in.mkv", 21)
    settings = plans.Settings(seed=4, color_correction="split" if correct else "none")
    out, text = run(
        tmp_path, InputImpl.VideoFromFile(str(path_)), settings, cuts=CUTS[cuts], quality="deghost"
    )
    made = planned_clip(machine, settings, CUTS[cuts], "deghost")
    assert (made.encode_tiles == TILES) is tiled and (made.decode_tiles == TILES) is tiled
    frames_ = read_frames(path_)
    expected = libraries(machine, frames_, CUTS[cuts], settings, "deghost")
    assert out.shape == (21, 3, 48, 80)
    assert out.tobytes() == expected.tobytes()
    assert not [each for each in names if each.startswith("copy-")], names
    assert len([each for each in names if each.startswith("window-")]) == 21
    assert "quality: deghost, each frame of a shot upscaled on its own" in text
    if not tiled and correct:
        # Not the shot's pass: the level reached it.
        standard = libraries(machine, frames_, CUTS[cuts], settings)
        assert out.tobytes() != standard.tobytes()


def test_a_video_of_bytes_in_memory_at_deghost_is_read_as_its_file(
    machine: StandIn, tmp_path: Path
) -> None:
    path = source(tmp_path / "in.mkv", 9)
    settings = plans.Settings(seed=3)
    cuts = (Shot(0, 4), Shot(4, 9))
    given = InputImpl.VideoFromFile(BytesIO(path.read_bytes()))
    out, _ = run(tmp_path, given, settings, cuts=cuts, quality="deghost")
    expected = libraries(machine, read_frames(path), cuts, settings, "deghost")
    assert out.tobytes() == expected.tobytes()


def test_the_frames_held_and_the_working_files_at_deghost_are_a_frames() -> None:
    """At deghost a read is one frame, which its correction reads too, the next read while it is
    let go; a decode's slice one frame, the writer's queue of such slices; no copy of a shot's
    frames and no frame kept between runs, a tiled pass's scratch a frame's (stream.held_bytes,
    disk_bytes)."""
    source_, output = (1280, 720), (1920, 1080)
    frame_in, frame_out = 1280 * 720 * 3, 1920 * 1080 * 3
    alone = 2 * frame_in * 4 + (stream.QUEUED + 2) * frame_out * 4 + frame_out * 2 + frame_out * 4
    assert stream.held_bytes(source_, output, "deghost") == alone
    assert stream.held_bytes(source_, output) == stream.held_bytes(source_, output, "maximum")
    assert stream.held_bytes(source_, output) > 4 * alone
    shots = [Shot(0, 100), Shot(100, 150)]
    padded = sizes.padded_size((1080, 1920))
    untiled = stream.Passes(None, None, None, False, 0)
    file, working = stream.disk_bytes(shots, source_, output, padded, "deghost", True, untiled)
    assert file == round(150 * 1920 * 1080 * stream.FILE_BYTES_PER_PIXEL) and working == 0
    _, copy = stream.disk_bytes(shots, source_, output, padded, "standard", True, untiled)
    assert copy == 100 * frame_in * 2
    tiled = stream.Passes(None, TILES, TILES, False, 0)
    _, scratch = stream.disk_bytes(shots, source_, output, padded, "deghost", True, tiled)
    _, shot = stream.disk_bytes(shots, source_, output, padded, "standard", False, tiled)
    assert scratch == tilegrid.scratch_bytes(1, padded) and shot > 50 * scratch


def test_a_visible_card_leaves_the_files_video_on_the_cpu(
    machine: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The suite's guard (standins.on_the_cpu), proved with no card: torch's own check made to find
    # one, the node reads and converts the frames on the CPU, its output the library's pass on
    # them; with torch's own check in its place, the node hands the card to the reader.
    card_seen(monkeypatch)
    assert TORCH_CUDA_AVAILABLE() and not torch.cuda.is_available()
    devices: list[torch.device] = []
    real = video.Decoded.__init__

    def seen(self: Any, source: Any, probe: Any, device: torch.device) -> None:
        devices.append(device)
        if device.type == "cuda":
            raise OnTheCard(device)
        real(self, source, probe, device)

    monkeypatch.setattr(video.Decoded, "__init__", seen)
    path = source(tmp_path / "in.mkv", 9)
    settings = plans.Settings(seed=4, window=5)
    out, _ = run(tmp_path, InputImpl.VideoFromFile(str(path)), settings)
    assert devices and {each.type for each in devices} == {"cpu"}
    expected = libraries(machine, read_frames(path), (Shot(0, 9),), settings)
    assert out.tobytes() == expected.tobytes()
    monkeypatch.setattr(torch.cuda, "is_available", TORCH_CUDA_AVAILABLE)
    devices.clear()
    with pytest.raises(OnTheCard):
        run(tmp_path, InputImpl.VideoFromFile(str(path)), settings)
    assert [each.type for each in devices] == ["cuda"]


def test_a_video_of_bytes_in_memory_is_read_as_its_file(machine: StandIn, tmp_path: Path) -> None:
    path = source(tmp_path / "in.mkv", 9)
    settings = plans.Settings(window=5)
    from_path, _ = run(tmp_path, InputImpl.VideoFromFile(str(path)), settings)
    from_bytes, _ = run(tmp_path, InputImpl.VideoFromFile(BytesIO(path.read_bytes())), settings)
    assert from_path.tobytes() == from_bytes.tobytes()


def packets(path: Path, kind: str) -> list[tuple[bytes, int | None, Any]]:
    with av.open(str(path)) as container:
        chosen = [each for each in container.streams if each.type == kind]
        return [
            (bytes(packet), packet.pts, packet.time_base)
            for packet in container.demux(*chosen)
            if packet.size
        ]


def times(found: list[tuple[bytes, int | None, Any]]) -> list[Fraction]:
    return [Fraction(pts) * Fraction(base) for _, pts, base in found if pts is not None]


def test_the_sources_audio_is_copied_packet_for_packet(machine: StandIn, tmp_path: Path) -> None:
    path = source(tmp_path / "in.mkv", 21)
    given = run_video(tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings(window=5))
    out = Path(given.get_stream_source())
    copied, original = packets(out, "audio"), packets(path, "audio")
    assert [each[0] for each in copied] == [each[0] for each in original]
    # Matroska keeps a packet's time to the millisecond, as the source's own file did.
    assert times(copied) == times(original)
    with av.open(str(out)) as container:
        assert [each.type for each in container.streams] == ["video", "audio"]


def test_a_trimmed_video_is_its_windows_frames_and_the_audio_overlapping_it(
    machine: StandIn, tmp_path: Path
) -> None:
    path = source(tmp_path / "in.mkv", 48)
    trimmed = InputImpl.VideoFromFile(str(path)).as_trimmed(start_time=0.5, duration=0.5)
    settings = plans.Settings(window=5)
    out, _ = run(tmp_path, trimmed, settings)
    # ComfyUI's window: frames 12 to 23 at 24 fps (start_pts <= pts < end_pts).
    frames = read_frames(path, video.Trim(0.5, 0.5))
    assert frames.shape[0] == out.shape[0] == 12
    assert np.array_equal(frames, read_frames(path)[12:24])
    assert out.tobytes() == libraries(machine, frames, (Shot(0, 12),), settings).tobytes()
    given = run_video(tmp_path, trimmed, settings)
    out = Path(given.get_stream_source())
    copied = times(packets(out, "audio"))
    # Matroska moves every stream alike where one would begin before 0: the times are said from
    # the video's first frame.
    first = times(packets(out, "video"))[0]
    original = packets(path, "audio")
    # The packets overlapping the window (0.5 s to 1 s), whole, a FLAC packet 4608 samples long.
    starts = times(original)
    kept = [each for each in starts if each + Fraction(4608, 48000) > Fraction(1, 2) and each < 1]
    assert kept[0] < Fraction(1, 2) and kept[-1] + Fraction(4608, 48000) > 1
    assert [each - first for each in copied] == [each - Fraction(1, 2) for each in kept]


def test_a_cropped_video_is_cropped_as_comfyui_crops_it(machine: StandIn, tmp_path: Path) -> None:
    path = source(tmp_path / "in.mkv", 9)
    cropped = InputImpl.VideoFromFile(str(path)).as_cropped(x=3, y=1, width=33, height=21)
    whole = read_frames(path)
    # Floored to even numbers: (2, 0, 32, 20).
    assert video.crop_rect((3, 1, 33, 21), WIDTH, HEIGHT) == (2, 0, 32, 20)
    frames = read_frames(path, crop=(3, 1, 33, 21))
    assert np.array_equal(frames, whole[:, 0:20, 2:34])
    out, text = run(tmp_path, cropped, plans.Settings(window=5))
    assert "a clip of 9 frames 32x20 to" in text and out.shape[0] == 9


def test_a_video_whose_crop_cant_be_read_is_refused(machine: StandIn, tmp_path: Path) -> None:
    class Elsewhere(InputImpl.VideoFromFile):
        def __getattribute__(self, name: str) -> Any:
            if name == "_VideoFromFile__crop":
                raise AttributeError(name)
            return super().__getattribute__(name)

    path = source(tmp_path / "in.mkv", 5)
    with pytest.raises(words.Refused, match="crop"):
        run(tmp_path, Elsewhere(str(path)), plans.Settings())
    assert machine.loads == []


def test_the_files_record_is_its_streams_tags(machine: StandIn, tmp_path: Path) -> None:
    path = source(tmp_path / "in.mkv", 9)
    cuts = plans.CutList((Shot(0, 4), Shot(4, 9)), "", 0.3)
    given = run_video(
        tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings(seed=5, window=5), cuts=cuts
    )
    with av.open(given.get_stream_source()) as container:
        tags = {key.lower(): value for key, value in container.streams.video[0].metadata.items()}
    assert tags["seedvr2x_app"] == "seedvr2x-comfyui"
    assert tags["seedvr2x_digital_source_type"] == record.DIGITAL_SOURCE_TYPE
    assert tags["seedvr2x_source_size"] == "40x24" and tags["seedvr2x_output_size"] == "80x48"
    assert tags["seedvr2x_seed"] == "5" and tags["seedvr2x_window"] == "5"
    assert tags["seedvr2x_cut_threshold"] == "0.3" and tags["seedvr2x_quality"] == "standard"
    assert tags["seedvr2x_dit_model"] == "w.safetensors"
    assert tags["seedvr2x_dit_sha256"] == "d" * 64 and tags["seedvr2x_vae_sha256"] == "e" * 64
    # The file's own tags hold it too, which Save Video's copy keeps where the stream's go: its
    # copy (ComfyUI 0.45.3, VideoFromFile.save_to) replayed, the file's tags copied first and each
    # stream added from its template.
    saved = tmp_path / "saved.mkv"
    with av.open(given.get_stream_source()) as source_, av.open(str(saved), "w") as output:
        for key, value in source_.metadata.items():
            output.metadata[key] = value
        outputs = {
            each.index: output.add_stream_from_template(template=each, opaque=True)
            for each in source_.streams
        }
        for packet in source_.demux(*source_.streams):
            if packet.dts is None:
                continue
            packet.stream = outputs[packet.stream.index]
            output.mux(packet)
    with av.open(str(saved)) as container:
        kept = {key.lower(): value for key, value in container.metadata.items()}
    record_tags = {key: value for key, value in tags.items() if key.startswith("seedvr2x_")}
    assert len(record_tags) > 20
    assert {key: kept.get(key) for key in record_tags} == record_tags


@pytest.mark.parametrize(
    "rate", [Fraction(24), Fraction(24000, 1001), Fraction(60000, 1001), Fraction(120000, 1001)]
)
def test_the_video_given_has_the_sources_own_rate(
    machine: StandIn, tmp_path: Path, rate: Fraction
) -> None:
    """Matroska reads 60000/1001 back as 19001/317 (libavformat's fraction of a frame's duration):
    the node reads the source's NTSC rate as itself and gives it to what reads its VIDEO."""
    path = source(tmp_path / "in.mkv", 5, rate=rate, audio=False)
    given = run_video(tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings())
    assert given.get_frame_rate() == rate
    assert given.get_components().frame_rate == rate
    assert video.probe(str(path), video.Trim(), None).rate == rate


def test_ntsc_readings_are_taken_back_to_their_rate() -> None:
    assert video.ntsc_reading(Fraction(19001, 317), "matroska,webm") == Fraction(60000, 1001)
    assert video.ntsc_reading(Fraction(29011, 242), "matroska,webm") == Fraction(120000, 1001)
    assert video.ntsc_reading(Fraction(7001, 146), "matroska,webm") == Fraction(48000, 1001)
    assert video.ntsc_reading(Fraction(19001, 317), "mov,mp4,m4a,3gp,3g2,mj2") == Fraction(
        19001, 317
    )
    for kept in (Fraction(25), Fraction(24000, 1001), Fraction(50), Fraction(1001, 6)):
        assert video.ntsc_reading(kept, "matroska,webm") == kept
    # Of the rates of whole thousandths up to MOST_NTSC's, those taken back are N x 0.999 fps for
    # every N, as the docstring says, and no other.
    taken = [
        Fraction(k, 1000)
        for k in range(1, 1000 * video.MOST_NTSC + 1)
        if video.ntsc_reading(Fraction(k, 1000), "matroska,webm") != Fraction(k, 1000)
    ]
    assert taken == [Fraction(999 * n, 1000) for n in range(1, video.MOST_NTSC + 1)]
    assert video.ntsc_reading(Fraction("23.976"), "matroska,webm") == Fraction(24000, 1001)


def test_quarter_turns_are_comfyuis() -> None:
    examples = {
        90: 1, -90: 3, 180: 2, -180: 2, 270: 3, 360: 0, 45: 0, 89: 0, -1: 3, -45: 3,
        359.9: 3, 450: 1, 450.5: 1, 0: 0, None: 0,
    }  # fmt: skip
    for rotation, turns in examples.items():
        found = video.quarter_turns(rotation)
        assert found == turns and type(found) is int, rotation


def test_crop_rect_is_comfyuis_rectangle() -> None:
    on_64x48 = {
        (3, 1, 33, 21): (2, 0, 32, 20),
        (0, 0, 64, 48): None,
        (0, 0, 100, 100): None,
        (1, 0, 64, 48): None,
        (1, 1, 100, 100): None,
        (0, 0, 63, 48): (0, 0, 62, 48),
        (0, 0, 63, 47): (0, 0, 62, 46),
        (63, 47, 10, 10): (62, 46, 2, 2),
        (70, 70, 10, 10): (62, 46, 2, 2),
        (-5, -5, 10, 10): (0, 0, 10, 10),
        (10, 10, 1, 1): None,
        (5, 0, 1, 48): None,
        (0, 0, 0, 10): None,
        (10, 10, 0, 5): None,
        (2.9, 3.9, 20.5, 10.2): (2, 2, 20, 10),
    }
    for crop, rectangle in on_64x48.items():
        assert video.crop_rect(crop, 64, 48) == rectangle, crop
    assert video.crop_rect(None, 64, 48) is None
    assert video.crop_rect((3, 1, 33, 21), 48, 32) == (2, 0, 32, 20)


def test_the_stand_ins_trim_window_is_the_one_the_video_was_made_with(tmp_path: Path) -> None:
    path = source(tmp_path / "ten.mkv", 240, audio=False)  # 10 s at 24 fps

    def window(start_time: float, duration: float) -> tuple[float, float]:
        made = InputImpl.VideoFromFile(str(path), start_time=start_time, duration=duration)
        return made.get_active_trim_window()

    assert window(start_time=2, duration=3) == (2.0, 3.0)
    assert window(start_time=0, duration=0) == (0.0, 0.0)
    for start_time, start in ((-1, 9.0), (-4, 6.0)):
        found = window(start_time=start_time, duration=0)
        assert found[0] == pytest.approx(start, abs=0.1) and found[1] == 0.0
    assert window(start_time=-20, duration=3) == (0.0, 3.0)


def test_the_stand_ins_as_trimmed_keeps_the_source_and_adds_the_starts(tmp_path: Path) -> None:
    path = source(tmp_path / "ten.mkv", 240, audio=False)
    first = InputImpl.VideoFromFile(str(path), start_time=2, duration=5, crop=(0, 0, 8, 8))
    second = first.as_trimmed(start_time=1, duration=3)
    assert second is not None and second.get_stream_source() == str(path)
    assert second.get_active_trim_window() == (3.0, 3.0)
    assert second._VideoFromFile__crop == (0, 0, 8, 8)  # pyright: ignore[reportAttributeAccessIssue]
    assert first.as_trimmed(start_time=9, duration=3) is None
    loose = first.as_trimmed(start_time=9, duration=3, strict_duration=False)
    assert loose is not None and loose.get_active_trim_window() == (11.0, 3.0)
    buffer = BytesIO(path.read_bytes())
    buffer.seek(7)
    kept = InputImpl.VideoFromFile(buffer)
    assert kept.get_stream_source() is buffer and buffer.tell() == 0


@pytest.mark.parametrize("pix_fmt", ["nv12", "yuv422p", "yuv444p10le", "gbrp10le"])
def test_each_format_is_read_by_the_librarys_conversion(tmp_path: Path, pix_fmt: str) -> None:
    """A frame's planes, a semi-planar one repacked to its planar twin, through yuv.to_rgb."""
    codec = "libx264" if pix_fmt == "nv12" else "ffv1"
    path = source(tmp_path / "in.mkv", 3, pix_fmt=pix_fmt, codec=codec, audio=False)
    found = video.probe(str(path), video.Trim(), None)
    with av.open(str(path)) as container:
        frame = next(container.decode(container.streams.video[0]))
        planes = [
            torch.as_tensor(np.ascontiguousarray(each))[None]
            for each in video.planes_of(frame, found.reading)
        ]
    from seedvr2x import yuv

    expected = yuv.to_rgb(planes, found.reading)[0].numpy()
    assert np.array_equal(read_frames(path)[0], expected)


def test_a_plan_only_writes_no_file(machine: StandIn, tmp_path: Path, comfy_temp: Path) -> None:
    path = source(tmp_path / "in.mkv", 9)
    run(tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings(), plan_only=True)
    assert list(comfy_temp.rglob("*.mkv")) == []


def left(comfy_temp: Path) -> list[Path]:
    return [each for each in comfy_temp.rglob("*") if each.is_file()]


def writers() -> list[threading.Thread]:
    return [each for each in threading.enumerate() if each.name == "seedvr2x writer"]


@pytest.mark.parametrize("update", [4, 8])
def test_cancel_leaves_no_file_and_no_writer(
    machine: StandIn, tmp_path: Path, comfy_temp: Path, update: int
) -> None:
    path = source(tmp_path / "in.mkv", 21)
    stop_at(update)
    with pytest.raises(management.InterruptProcessingException):
        run(
            tmp_path,
            InputImpl.VideoFromFile(str(path)),
            plans.Settings(window=5),
            cuts=(Shot(0, 9), Shot(9, 21)),
            quality="enhanced",
        )
    assert left(comfy_temp) == [] and writers() == []
    ProgressBar.on_update = None


@pytest.mark.parametrize("update", [4, 5, 12])
def test_cancel_between_frames_at_deghost_leaves_no_file_and_no_writer(
    machine: StandIn, tmp_path: Path, comfy_temp: Path, update: int
) -> None:
    """A frame alone moves the bar four times untiled (its start, its encode, its window, its
    decode): the 4th update is the first frame's end, the 5th the second's start, the 12th the
    third's end, a Cancel there between two frames."""
    path = source(tmp_path / "in.mkv", 9)
    stop_at(update)
    with pytest.raises(management.InterruptProcessingException):
        run(
            tmp_path,
            InputImpl.VideoFromFile(str(path)),
            plans.Settings(),
            cuts=(Shot(0, 4), Shot(4, 9)),
            quality="deghost",
        )
    (bar,) = [each for each in ProgressBar.created if each.total == progress.BAR]
    assert len(bar.updates) == update
    assert left(comfy_temp) == [] and writers() == []
    ProgressBar.on_update = None


@pytest.mark.parametrize("where", ["encode", "window", "decode"])
def test_cancel_inside_a_frames_pass_at_deghost_frees_the_card_and_leaves_nothing(
    machine: StandIn,
    tmp_path: Path,
    comfy_temp: Path,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    """ComfyUI's Cancel inside one of the second frame's three passes, not between frames: its
    tiled encode after its first tile (the stand-in bar's 17th update, a frame moving it 14 times
    in 4 tiles a pass), its window from inside the DiT's poll (model.sample's wait, ComfyUI's
    Cancel its check), its tiled decode after its second tile (the 24th). The card freed with
    nothing of the models left (test_held.strays), no later frame made, no file in the temp
    folder and no writer thread; the next run goes through."""
    tiled_plans(monkeypatch)
    windows: list[int] = []
    sample = model.sample

    def counting(*args: Any, **kwargs: Any) -> Any:
        windows.append(1)
        if where == "window" and len(windows) == 2:
            management.interrupt_current_processing()
            # The DiT's poll, its check ComfyUI's Cancel (progress.Progress.running).
            waiting.wait(lambda: False, 0.001)
        return sample(*args, **kwargs)

    monkeypatch.setattr(model, "sample", counting)
    if where != "window":
        stop_at(17 if where == "encode" else 24)
    path = source(tmp_path / "in.mkv", 3)
    h = handle(tmp_path)
    with pytest.raises(management.InterruptProcessingException):
        upscale_video(
            h,
            plans.Settings(),
            InputImpl.VideoFromFile(str(path)),
            RESOLUTION,
            "1",
            cuts=(Shot(0, 3),),
            quality="deghost",
        )
    ProgressBar.on_update = None
    instance = server.PromptServer.instance
    assert instance is not None
    texts = [each for each in instance.texts if each[0].startswith("frame")]
    said = texts[-1][0]
    assert said.startswith("frame 2/3 \u00b7 "), said
    assert {"encode": "encoding", "window": "upscaling", "decode": "decoding"}[where] in said
    # No later frame made: the first frame's window, and the second's where it was reached.
    assert len(windows) == (1 if where == "encode" else 2)
    assert not any(each[0].startswith("frame 3/3") for each in texts)
    freed(machine, h)
    assert strays(machine.made[0]) == [] and not waiting.abandoned()
    assert left(comfy_temp) == [] and writers() == []
    out, _ = run(
        tmp_path,
        InputImpl.VideoFromFile(str(path)),
        plans.Settings(),
        cuts=(Shot(0, 3),),
        quality="deghost",
    )
    assert out.shape[0] == 3


def test_a_writer_that_fails_ends_the_run_leaving_nothing(
    machine: StandIn, tmp_path: Path, comfy_temp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = source(tmp_path / "in.mkv", 21)
    real = nodes.Master.write_planes
    written: list[int] = []

    def failing(self: Any, planes: Any) -> None:
        written.append(planes.shape[0])
        if len(written) > 3:
            raise OSError(28, "No space left on device")
        real(self, planes)

    monkeypatch.setattr(nodes.Master, "write_planes", failing)
    with pytest.raises(words.Refused, match=r"could not be written .* No space left on device"):
        run(tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings(window=5))
    assert left(comfy_temp) == [] and writers() == []


class _Mallinfo2(ctypes.Structure):
    """glibc's struct mallinfo2 (malloc.h, glibc 2.33 and later): every field a size_t."""

    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            *("arena", "ordblks", "smblks", "hblks", "hblkhd"),
            *("usmblks", "fsmblks", "uordblks", "fordblks", "keepcost"),
        )
    ]


def _mallinfo2() -> Any:
    """glibc's mallinfo2, or None where the process's C library has none (Windows, macOS, musl,
    a glibc before 2.33)."""
    if sys.platform != "linux":
        return None
    try:
        call: Any = ctypes.CDLL(None).mallinfo2
    except (OSError, AttributeError):
        return None
    call.restype, call.argtypes = _Mallinfo2, []
    return call


MALLINFO2 = _mallinfo2()


def in_use() -> int:
    """The bytes the process's allocations hold in glibc's heaps, every arena's (mallinfo2 sums
    them: uordblks) and its chunks mapped apart (hblkhd), garbage collected first: what the run
    holds, never what glibc keeps or gives back of its heaps, which the resident pages count
    (unasked, glibc gave back the top of its heap between two readings, and the pages then
    counted the same working set again as it grew back: impl-tests-1, 2026-11-15). Blind to
    Python's small objects, which pymalloc keeps in arenas of its own; a frame is never one."""
    gc.collect()
    info = MALLINFO2()
    return info.uordblks + info.hblkhd


@pytest.mark.skipif(MALLINFO2 is None, reason="reads glibc's mallinfo2")
@pytest.mark.parametrize("quality", ["standard", "deghost"])
def test_a_clip_ten_times_as_long_holds_no_more_memory(
    machine: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quality: str
) -> None:
    """The run holds a slice of the source's frames, a shot's windows and the writer's queue,
    never the clip: a clip of 900 frames (100 shots of 9) holds what one of 90 (10 shots) does,
    within a shot's frames (its input and output in float32), where the clip's output alone would
    be 10 times its own. The memory is read at each shot's end, where what a run keeps is whole
    and the shot's own pass holds nothing: read at the run's largest moment, a leak counted only
    from where that moment fell (a frame kept a shot read as little as 2.07 MiB over for 3.95
    kept, in three runs, impl-tests-1). The stand-ins keep nothing a shot, as ComfyUI's bar keeps
    no preview and the DiT no noise: kept to the test's end, their images and noise were 3.1 MiB
    more over the longer clip. At deghost, each frame alone, the same."""
    monkeypatch.setattr(ProgressBar, "keep_previews", False)
    stand_in_dit(monkeypatch, keep=False)
    readings: list[int] = []
    shot_pass = stream.upscale_shot

    def read_at_its_end(*args: Any, **kwargs: Any) -> None:
        shot_pass(*args, **kwargs)
        readings.append(in_use())

    monkeypatch.setattr(stream, "upscale_shot", read_at_its_end)
    shots = 10
    short = source(tmp_path / "short.mkv", 9 * shots, audio=False)
    long = source(tmp_path / "long.mkv", 9 * shots * 10, audio=False)
    # A window is refused at deghost: each frame is one piece of the model's work.
    settings = plans.Settings(window=None if quality == "deghost" else 5)

    def most(path: Path, count: int) -> int:
        readings.clear()
        cuts = tuple(Shot(start, start + 9) for start in range(0, count, 9))
        run_video(tmp_path, InputImpl.VideoFromFile(str(path)), settings, quality, cuts=cuts)
        assert len(readings) == count // 9
        return max(readings)

    most(short, 9 * shots)  # the models and the process's own buffers made once
    # What is alive now left out of the collections, which then walk the runs' own objects alone
    # (each took 0.14 s over the 436,000 objects of the test run alone, 17 s of its 28): what
    # the freeze holds was made before the runs, so nothing a run keeps or drops is moved by it.
    gc.collect()
    gc.freeze()
    try:
        first = most(short, 9 * shots)
        longer = most(long, 9 * shots * 10)
    finally:
        gc.unfreeze()
    shot = 9 * (WIDTH * HEIGHT + 4 * WIDTH * HEIGHT) * 3 * 4
    output = 9 * shots * 10 * 4 * WIDTH * HEIGHT * 3 * 4
    assert longer - first < max(shot, 2 * 2**20), (first, longer, output)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to tag a sample aspect")
def test_a_files_sample_aspect_shapes_the_output_and_the_record(
    machine: StandIn, tmp_path: Path
) -> None:
    """A file's pixels of sample aspect 8:9 (a DVD's) are made square, as the command line makes
    them (DESIGN.md, Colour and shape): the record says the aspect used. The file is ffmpeg's,
    PyAV writing no sample aspect."""
    path = tmp_path / "in.mkv"
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=40x24:rate=24"),
            *("-frames:v", "5", "-vf", "setsar=8/9", "-c:v", "ffv1", "-pix_fmt", "yuv420p"),
            str(path),
        ],
        check=True,
    )
    assert video.probe(str(path), video.Trim(), None).sample_aspect == Fraction(8, 9)
    given = run_video(tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings())
    with av.open(given.get_stream_source()) as container:
        stream_ = container.streams.video[0]
        size = (stream_.width, stream_.height)
        tags = {key.lower(): value for key, value in stream_.metadata.items()}
    height, width = sizes.output_size(sizes.target_size(40, 24, Fraction(8, 9), RESOLUTION))
    assert size == (width, height) == (70, 48) and tags["seedvr2x_sample_aspect"] == "8:9"


def test_frames_off_their_rate_are_refused_before_anything_loads(
    machine: StandIn, tmp_path: Path
) -> None:
    """A frame half a frame or more from its place on the rate's timeline (a variable rate) is
    refused, as the command line refuses it: the node numbers its frames at the rate."""
    path = source(tmp_path / "in.mkv", 6, audio=False, times=[0, 1, 2, 4, 5, 6])
    with pytest.raises(words.Refused, match="don't keep its frame rate"):
        run(tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings())
    assert machine.loads == []


def test_the_frames_are_counted_by_decoding_them(tmp_path: Path) -> None:
    path = source(tmp_path / "in.mkv", 7, audio=False, codec="libx264")
    assert video.probe(str(path), video.Trim(), None).frames == 7


def test_the_run_says_its_disk_and_keeps_only_its_file(
    machine: StandIn, tmp_path: Path, comfy_temp: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = source(tmp_path / "in.mkv", 9)
    with caplog.at_level("INFO", logger="seedvr2x_comfyui.nodes"):
        given = run_video(tmp_path, InputImpl.VideoFromFile(str(path)), plans.Settings(window=5))
    said = [each for each in caplog.messages if "disk: the upscaled file takes" in each]
    assert len(said) == 1 and "free there" in said[0]
    assert [each.relative_to(comfy_temp) for each in comfy_temp.rglob("*")] == [
        Path("seedvr2x"),
        Path("seedvr2x") / Path(given.get_stream_source()).name,
    ]


def test_a_tiled_scratch_beyond_its_allowance_is_a_file_removed_once_unmapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store over the allowance is a mapped file of the run's directory; one Windows refuses to
    remove while mapped (faked: the first removal fails) is removed at the next store, as the
    command line's scratch removes it."""
    with stream.Workspace(tmp_path / "seedvr2x") as workspace:
        scratch = stream.FileScratch(workspace, 0)
        real = Path.unlink
        refused: list[Path] = []

        def unlink(self: Path, missing_ok: bool = False) -> None:
            if self.name.startswith("scratch-") and not refused:
                refused.append(self)
                raise PermissionError(13, "the file is mapped")
            real(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)
        with scratch.store(2, (16, 16)) as store:
            store[0, 0, 0, 0] = 1.0
            assert list(workspace.root.glob("scratch-*")) and "a file of" in scratch.where(
                2, (16, 16)
            )
        del store
        assert refused and refused[0].exists() and stream._PENDING == refused  # pyright: ignore[reportPrivateUsage]
        with scratch.store(2, (16, 16)):
            assert not refused[0].exists()
        assert stream._PENDING == []  # pyright: ignore[reportPrivateUsage]
    assert not workspace.root.exists()


def test_a_frame_alones_tiled_pass_keeps_its_scratch_in_memory(tmp_path: Path) -> None:
    """At deghost on the 96 GB card at 1080p (94.26 GiB free, a driver that refuses) the plan's own
    passes are untiled and a frame alone's tiled, 1280/832 px: the plan allows a frame's scratch
    (shot_plan._kept), so that each frame's pass (stream._frames_alone, its Passes' one_frame)
    keeps its store in system memory, no file made in the run's directory; with the allowance of
    before, none, each frame's tiled pass made, mapped and removed a file (review, 2026-12-24)."""
    from seedvr2x import weights
    from seedvr2x.memory import Reading
    from seedvr2x.passes import FrameTiles, Tiles

    free = round(94.26 * 1024**3)
    planner = nodes.clip_planner(plans.Settings(), (1080, 1920), [Shot(0, 30)], 0, "deghost")
    made, _ = planner(Reading(free, None, free, False), None, weights.DIT_7B, False).plan
    assert (made.encode_tiles, made.decode_tiles) == (None, None)
    assert made.frame_tiles == FrameTiles(Tiles(1280), Tiles(832))
    passes = stream.Passes(
        made.window,
        made.encode_tiles,
        made.decode_tiles,
        made.tail_frames,
        made.scratch_allowance,
        made.frame_tiles,
    ).one_frame()
    padded = sizes.padded_size((1080, 1920))
    with stream.Workspace(tmp_path / "seedvr2x") as workspace:
        scratch = stream.FileScratch(workspace, passes.allowance)
        assert scratch.where(1, padded) == "system memory"
        with scratch.store(1, padded):
            assert not list(workspace.root.glob("scratch-*"))
        assert "a file of" in stream.FileScratch(workspace, 0).where(1, padded)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows' mapping sets the file's end there")
def test_a_scratch_file_s_room_is_reserved_by_the_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scratch's file reserved as the command line's are (seedvr2x.files.reserve: fallocate(2)
    on Linux, its one seam to libc stood in), its whole size before it is mapped; a full disk
    refused there in posix_fallocate's words, the file going with the run's directory."""
    size = tilegrid.scratch_bytes(2, (16, 16))
    reserved: list[tuple[int, int]] = []
    real = reserving.fallocate

    def fallocate(descriptor: int, length: int) -> int:
        reserved.append((descriptor, length))
        return real(descriptor, length)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(reserving, "fallocate", fallocate)
    with stream.Workspace(tmp_path / "seedvr2x") as workspace:
        scratch = stream.FileScratch(workspace, 0)
        with scratch.store(2, (16, 16)) as store:
            (path,) = workspace.root.glob("scratch-*")
            status: Any = path.stat()  # st_blocks: POSIX's
            assert status.st_size == size and status.st_blocks * 512 >= size
            store[0, 0, 0, 0] = 1.0
        del store
        assert [length for _, length in reserved] == [size]
        monkeypatch.setattr(reserving, "fallocate", lambda descriptor, length: 28)
        with pytest.raises(OSError, match="No space left on device"), scratch.store(2, (16, 16)):
            pytest.fail("entered")
    assert not workspace.root.exists()
