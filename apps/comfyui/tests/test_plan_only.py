"""Plan only (a BOOLEAN on each upscale node): the plan made, said on the node and in the console
and given as the plan output; the files' headers read and nothing else; ComfyUI asked to free
nothing; the picture output an execution blocker, so that the nodes after it do not run."""

import logging

import comfy.model_management as management
import numpy as np
import pytest
import server
import torch
from comfy.utils import ProgressBar
from comfy_execution.graph_utils import ExecutionBlocker
from comfyui import models, nodes, plans, progress, words
from library_fixtures import TF32_WAYS, tf32_readings, tf32_turned_on
from standins import (
    GIB,
    PICTURE,
    RESOLUTION,
    StandIn,
    comfy_model,
    handle,
    in_console,
    texts,
    upscale_image,
    upscale_video,
)

from seedvr2x.passes import HELD, FrameTiles, Plan, Tiles

SETTINGS = plans.Settings()


class Seen(Exception):
    """Raised by a planner that has seen what it was given."""


def pictures(count: int = 1) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(4).random((count, *PICTURE, 3), dtype=np.float32))


def nothing_was_done(machine: StandIn) -> None:
    assert machine.loads == [] and machine.made == [] and machine.probes == []
    assert management.loads == [] and management.current_loaded_models == []
    assert ProgressBar.created == []
    assert not [call for call in management.free_calls if call[2]], "ComfyUI asked to free nothing"


@pytest.mark.parametrize("keep", [True, False])
def test_a_picture_plan_only_says_the_plan_and_blocks_what_follows_the_picture(
    machine: StandIn, tmp_path, caplog: pytest.LogCaptureFixture, keep: bool
) -> None:
    with caplog.at_level(logging.INFO, logger="seedvr2x_comfyui.nodes"):
        blocked, text = upscale_image(
            handle(tmp_path, keep=keep), SETTINGS, pictures(2), RESOLUTION, "12", plan_only=True
        )
    # An execution blocker with no message: the executor passes it to every node that takes the
    # picture, which then does not run, without reporting an error (a message would be one).
    assert isinstance(blocked, ExecutionBlocker) and blocked.message is None
    assert text.startswith("plan (plan only): 2 images")
    assert "plan only: nothing is loaded and ComfyUI's models stay as they are" in text
    instance = server.PromptServer.instance
    # The node says "planning…" and then the plan's main numbers over where the rest is: the plan
    # is in the console.
    assert instance is not None and instance.texts[0] == ("planning\u2026", "12")
    assert [each for each, _ in instance.texts[1:]] == [
        f"plan: encode whole \u00b7 decode whole\n{progress.IN_THE_CONSOLE}"
    ]
    assert progress.IN_THE_CONSOLE == "whole plan in the console"
    assert in_console(text, caplog.messages)
    nothing_was_done(machine)
    assert models.kept(handle(tmp_path)) is None
    assert len(machine.headers) == 1, "the DiT's header was read"


def test_a_clip_plan_only_says_the_plan_and_blocks_the_frames(machine: StandIn, tmp_path) -> None:
    blocked, text = upscale_video(
        handle(tmp_path), plans.Settings(window=5), pictures(33), RESOLUTION, "3", plan_only=True
    )
    assert isinstance(blocked, ExecutionBlocker) and blocked.message is None
    assert "(plan only): a clip of 33 frames" in text and "window length: " in text
    instance = server.PromptServer.instance
    assert instance is not None
    assert [each for each, _ in instance.texts] == [
        "planning\u2026",
        "plan: window 17 frames \u00b7 decode whole \u00b7 encode whole\n"
        + progress.IN_THE_CONSOLE,
    ]
    nothing_was_done(machine)


def test_a_clip_plan_only_at_deghost_says_each_frame_alone(machine: StandIn, tmp_path) -> None:
    blocked, text = upscale_video(
        handle(tmp_path), SETTINGS, pictures(33), RESOLUTION, "3", plan_only=True, quality="deghost"
    )
    assert isinstance(blocked, ExecutionBlocker) and blocked.message is None
    assert "(plan only): a clip of 33 frames" in text
    assert text.splitlines()[0].endswith(": each frame upscaled on its own")
    assert "quality: deghost, each frame of a shot upscaled on its own" in text
    assert "window length: none, each frame upscaled on its own" in text
    instance = server.PromptServer.instance
    assert instance is not None
    assert [each for each, _ in instance.texts] == [
        "planning\u2026",
        "plan: each frame alone \u00b7 decode whole \u00b7 encode whole\n"
        + progress.IN_THE_CONSOLE,
    ]
    nothing_was_done(machine)


def test_the_plan_only_text_is_the_text_of_the_run(machine: StandIn, tmp_path) -> None:
    """The plan a run says is the plan only's, but for the header and the room's line: the
    settings and what they came to are the same."""
    _, only = upscale_image(
        handle(tmp_path), plans.Settings(seed=3), pictures(), RESOLUTION, "1", plan_only=True
    )
    _, ran = upscale_image(handle(tmp_path), plans.Settings(seed=3), pictures(), RESOLUTION, "1")

    def settings_lines(text: str) -> list[str]:
        return [
            line
            for line in text.splitlines()
            if line.split(":")[0] in {"blocks swapped", "encode tile", "decode tile"}
        ]

    assert settings_lines(only) == settings_lines(ran) and settings_lines(ran)


def test_a_plan_only_asks_comfyui_to_free_nothing_and_says_what_a_run_would_need(
    machine: StandIn, tmp_path
) -> None:
    resident = comfy_model(20 * GIB)
    _, text = upscale_image(handle(tmp_path), SETTINGS, pictures(), RESOLUTION, "1", plan_only=True)
    assert resident.loaded_size() == 20 * GIB, "ComfyUI's model stays where it is"
    assert "a run would need up to" in text and "free on the card, with a safety margin" in text
    assert "ComfyUI's own models use 20.00 GiB" in text
    assert not [call for call in management.free_calls if call[2]]


def test_a_plan_only_is_refused_as_a_run_is_before_anything_loads(
    machine: StandIn, tmp_path
) -> None:
    # 4.0 GiB: a picture of 1080p fits 5.6 since the lean attention (2026-11-06), which this
    # card's total was picked to refuse (between 4.0 and 4.5 GiB now).
    management.card.total = round(4.0 * GIB)
    big = torch.zeros((1, 1080, 1920, 3), dtype=torch.float32)
    with pytest.raises(words.Refused) as refused:
        upscale_image(
            handle(tmp_path, dit="seedvr2x_ema_7b_sharp_fp16.safetensors"),
            SETTINGS,
            big,
            2160,
            "9",
            plan_only=True,
        )
    assert "--" not in str(refused.value)
    nothing_was_done(machine)


def test_weights_a_run_would_pin_come_out_of_the_memory_the_host_has_for_the_plan(
    machine: StandIn, tmp_path
) -> None:
    seen: list[int | None] = []

    def planner(reading, host, architecture, held):  # type: ignore[no-untyped-def]
        seen.append(host)
        raise Seen

    kept = handle(tmp_path, keep="on", dit="seedvr2x_ema_7b_sharp_int8_convrot.safetensors")
    for h, expected in (
        (kept, 64 * GIB - models.pinned_size(kept)),
        (handle(tmp_path, keep="off"), 64 * GIB),
    ):
        with pytest.raises(Seen), models.session(h, planner, plan_only=True):
            pass
        assert seen[-1] == expected
    # Weights already pinned are not in the available figure: nothing taken off it.
    upscale_image(kept, SETTINGS, pictures(), RESOLUTION, "1")
    with pytest.raises(Seen), models.session(kept, planner, plan_only=True):
        pass
    assert seen[-1] == 64 * GIB


def test_a_kept_models_plan_only_does_not_load_register_or_place_the_weights(
    machine: StandIn, tmp_path
) -> None:
    h = handle(tmp_path)
    upscale_image(h, SETTINGS, pictures(), RESOLUTION, "1")
    placed = len(machine.made[0].placed)  # type: ignore[attr-defined]
    upscale_image(h, SETTINGS, pictures(), RESOLUTION, "1", plan_only=True)
    assert machine.loads == [HELD] and len(machine.made[0].placed) == placed  # type: ignore[attr-defined]
    assert len(management.current_loaded_models) == 1


def test_the_models_of_a_plan_only_run_are_refused() -> None:
    run = models.Run(None, None, None, models.Handle("a"), None, ())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="plan only"):
        run.models  # noqa: B018


def test_the_node_is_the_one_that_blocks(machine: StandIn, tmp_path) -> None:
    # The same node run without plan only gives the pictures, no blocker.
    out, _ = upscale_image(handle(tmp_path), SETTINGS, pictures(), RESOLUTION, "1")
    assert not isinstance(out, ExecutionBlocker) and out.shape == (1, 48, 80, 3)
    assert nodes.UpscaleImage.GET_SCHEMA().outputs[0].io_type == "IMAGE"


@pytest.mark.parametrize("way", list(TF32_WAYS))
@pytest.mark.parametrize("plan_only", [True, False], ids=["plan only", "run"])
def test_an_int8_run_is_refused_where_comfyuis_process_turned_tf32_on(
    machine: StandIn,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    way: str,
    plan_only: bool,
) -> None:
    # weights.check_tf32_set: something in ComfyUI's process turned TF32 on itself (another custom
    # node, say), in any of torch's forms, the variable unset. Read at each run: an int8 DiT kept
    # in RAM by an earlier run is refused once the setting is on, before the card is read, a plan
    # only as a run, in the nodes' words, and runs again once it is off; no setting of torch's is
    # changed; an fp16 DiT runs whatever the setting.
    from seedvr2x import peaks, weights

    monkeypatch.delenv(weights.TF32_OVERRIDE, raising=False)

    def run(unique_id: str, keep: bool = True) -> None:
        upscale_image(
            handle(tmp_path, keep=keep),
            SETTINGS,
            pictures(),
            RESOLUTION,
            unique_id,
            plan_only=plan_only,
        )

    with tf32_turned_on(way):
        run("11", keep=False)
    machine.dit_format = peaks.INT8
    run("12")
    loads, made = list(machine.loads), list(machine.made)
    with tf32_turned_on(way) as (name, value):
        on = tf32_readings()
        with pytest.raises(words.Refused) as refused:
            run("13")
        assert tf32_readings() == on
    assert str(refused.value) == (
        "w.safetensors: something in ComfyUI's process turned TF32 on for CUDA's float32 matrix"
        f" products ({name} reads {value}), and the int8 DiT's rotation is one: its codes would"
        " move far beyond those seedvr2x measured, so an int8 DiT doesn't run there. Turn TF32"
        " off where it was turned on, another custom node most likely, or choose an fp16 file as"
        " the model in seedvr2x Models."
    )
    assert machine.loads == loads and machine.made == made
    run("14")


@pytest.mark.parametrize("value", [None, "0", "1", "", " 1", "true", "01"])
@pytest.mark.parametrize("plan_only", [True, False], ids=["plan only", "run"])
def test_an_int8_run_is_refused_where_torch_s_tf32_is_forced_in_cublas(
    machine: StandIn,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    plan_only: bool,
) -> None:
    # DESIGN.md, Weights, "int8 before v0.1.0 is tagged", TF32 (weights.check_tf32): torch reads
    # TORCH_ALLOW_TF32_CUBLAS_OVERRIDE as set for "1" alone, as ComfyUI starts. An int8 DiT is
    # refused there before the card is read or anything loads, a plan only as a run, in the nodes'
    # words; elsewhere, and for an fp16 DiT whatever the variable, the node runs.
    from seedvr2x import peaks, weights

    if value is None:
        monkeypatch.delenv(weights.TF32_OVERRIDE, raising=False)
    else:
        monkeypatch.setenv(weights.TF32_OVERRIDE, value)
    upscale_image(
        handle(tmp_path, keep=False), SETTINGS, pictures(), RESOLUTION, "12", plan_only=plan_only
    )
    machine.dit_format = peaks.INT8
    machine.loads.clear()
    machine.made.clear()
    if value != "1":
        upscale_image(
            handle(tmp_path, keep=False),
            SETTINGS,
            pictures(),
            RESOLUTION,
            "13",
            plan_only=plan_only,
        )
        return
    with pytest.raises(words.Refused) as refused:
        upscale_image(
            handle(tmp_path, keep=False),
            SETTINGS,
            pictures(),
            RESOLUTION,
            "13",
            plan_only=plan_only,
        )
    assert str(refused.value) == (
        "w.safetensors: TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 in the environment has torch turn TF32"
        " on for cuBLAS's float32 matrix products, and the int8 DiT's rotation is one: its codes"
        " would move far beyond those seedvr2x measured, so an int8 DiT doesn't run there. Unset"
        " TORCH_ALLOW_TF32_CUBLAS_OVERRIDE where ComfyUI is started and start ComfyUI again, or"
        " choose an fp16 file as the model in seedvr2x Models."
    )
    assert machine.loads == [] and machine.made == []


@pytest.mark.parametrize(
    ("total", "packed", "framed"),
    [
        (8.0, "decode 576 px · encode 640 px · 24", "decode 832 px · encode 1280 px · 23"),
        (12.0, "decode 640 px · encode 896 px · 15", "decode 832 px · encode 1280 px · 13"),
    ],
)  # fmt: skip
def test_a_frame_alones_plan_takes_the_frames_tiles(
    machine: StandIn,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
    total: float,
    packed: str,
    framed: str,
) -> None:
    # A 1080p clip on a small stand-in card: at standard its shot's VAE passes are planned by the
    # video slice's figures and tiled; at deghost the plan's place is the slice's too, and each
    # frame's tiles by one frame's figures beside it (DESIGN.md, Each frame on its own, "Its VAE
    # plan, a frame's"): larger tiles, of at most 1280 px to encode and 832 px to decode (decided
    # on 2026-12-04; 1088/whole at 8 GB and whole/whole at 12 GB before), which the line says. A
    # clip of one frame at standard is a frame's plan too, its frame in the frames' tiles, which
    # the line says as well (design's second review of impl-fix-6, R2-L1, 2026-12-02).
    management.card.total = round(total * GIB)
    frames = torch.zeros((5, 1080, 1920, 3), dtype=torch.float32)
    said: dict[str, str] = {}
    console: dict[str, list[str]] = {}
    for quality, clip in (("standard", frames), ("deghost", frames), ("one frame", frames[:1])):
        level = "standard" if quality == "one frame" else quality
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="seedvr2x_comfyui"):
            blocked, _ = upscale_video(
                handle(tmp_path), SETTINGS, clip, 1080, plan_only=True, quality=level
            )
        assert isinstance(blocked, ExecutionBlocker)
        instance = server.PromptServer.instance
        assert instance is not None
        said[quality] = instance.texts[-1][0].split("\n")[0]
        # The console plan's tile lines (plans.clip_text), whole.
        console[quality] = [
            line
            for text in texts(caplog.records)
            for line in text.split("\n")
            if line.startswith(("encode tile:", "decode tile:"))
        ]
        nothing_was_done(machine)
    assert said == {
        "standard": f"plan: window 5 frames · {packed} blocks swapped",
        "deghost": f"plan: each frame alone · {framed} blocks swapped",
        "one frame": f"plan: window 1 frames · {framed} blocks swapped",
    }
    # The console plan says the frames' pair too, where the plan is a frame's (design's third
    # review of impl-fix-6, R3-L1, 2026-12-02), alone and with no figure: every pass of the nodes
    # takes the frames' tiles, and the phase's figure is the video slice's passes', which they
    # don't run (design's check of impl-fix-7's fix round, MED-1, 2026-12-04). The plan's own,
    # with its figure, elsewhere.
    decode, encode = (part.split(" ", 1)[1] for part in framed.split(" · ")[:2])
    own_decode, own_encode = (part.split(" ", 1)[1] for part in packed.split(" · ")[:2])

    def how(tiles: str) -> str:
        return "the whole image at once, no tiles" if tiles == "whole" else tiles

    def each_frame(tiles: str) -> str:
        # The frames' line (plans._clip_tiles): a comma after the whole image, before its tail.
        return f"{how(tiles)}, for each frame" if tiles == "whole" else f"{tiles} for each frame"

    for quality in ("deghost", "one frame"):
        assert console[quality] == [
            f"encode tile: auto -> {each_frame(encode)}",
            f"decode tile: auto -> {each_frame(decode)}",
        ], quality
    assert [line.split(" (needs up to ")[0] for line in console["standard"]] == [
        f"encode tile: auto -> {how(own_encode)}",
        f"decode tile: auto -> {how(own_decode)}",
    ]
    assert all(" (needs up to " in line for line in console["standard"])


def test_a_frames_plan_tile_line_says_the_frames_tile_alone_whole_or_pinned() -> None:
    # The frames' tile line's other forms (plans._clip_tiles): the whole frame, and a pin, whose
    # ", as you set it" comes last (plans._became).
    clip_tiles = plans._clip_tiles  # pyright: ignore[reportPrivateUsage]
    whole = Plan(1, Tiles(768), Tiles(640), frame_tiles=FrameTiles(None, Tiles(832)))
    assert clip_tiles("encode_tile", False, whole, 1) == (
        "encode tile: auto -> the whole image at once, no tiles, for each frame"
    )
    pinned = Plan(1, Tiles(1280), Tiles(640), frame_tiles=FrameTiles(Tiles(1280), Tiles(832)))
    assert clip_tiles("encode_tile", True, pinned, 1) == (
        "encode tile: 1280 px for each frame, as you set it"
    )
    assert (
        clip_tiles("decode_tile", False, pinned, 1) == "decode tile: auto -> 832 px for each frame"
    )
