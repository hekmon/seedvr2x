"""seedvr2x's four ComfyUI nodes (DESIGN.md, Repository and apps, the ComfyUI nodes), in ComfyUI's
V3 schema (`comfy_api.v0_0_2`, latest's at 0.45.4 and 0.48.2): a class a node, `define_schema`
giving its `io.Schema` (id, display name, category, inputs and outputs in order, hidden inputs)
and a classmethod `execute` giving an
`io.NodeOutput`; and the three that give the plan's settings. `comfy_entrypoint` gives ComfyUI the
extension that lists them.

What the V3 schema changes for a node, read in ComfyUI v0.44.0:
- The executor calls `execute` on a clone of the class whose `hidden` holds what the schema asked
  for: the node's id (`io.Hidden.unique_id`) is `cls.hidden.unique_id`, None on the class itself.
- The inputs arrive by keyword, named as the schema names them; the outputs are
  `io.NodeOutput(...)` in the schema's order.
- The progress bar, the text on the node, the previews and Cancel are not part of the schema:
  `comfy.utils.ProgressBar` reports for the node being executed (the executor sets it as the
  current one), `PromptServer.send_progress_text` puts a text on it, and
  `comfy.model_management.throw_exception_if_processing_interrupted` raises when Cancel was
  pressed, as for any node. progress.py says how the nodes use them.

- seedvr2x Models: the DiT file by a name a user reads, whether the weights stay in RAM between
  runs (auto, on, off) and, as an optional input, a model folder (unwired: Hugging Face's cache,
  where what is missing is downloaded here, on a bar of the node's). Gives a light handle
  (models.Handle); no file is read here.
- seedvr2x Cuts: the shot detector on a video's frames (a VIDEO: a file's read a few frames at a
  time, never whole), its file the one seedvr2x Models provides, giving the cut list Upscale Video
  takes (an optional input there, recommended; unwired, the video is one shot), timed at the
  video's own rate; the cuts and the possible cuts are said in ComfyUI's console.
- seedvr2x Upscale Image and seedvr2x Upscale Video: the pictures, or the VIDEO, and the models'
  handle, then the settings as widgets (resolution, colour correction, seed, plan only), then the
  numbers the plan makes as optional inputs of seedvr2x's own types (each pass's tile, the blocks
  swapped, a clip's window length; the user's Desktop test, 2026-11-05): unwired, the plan
  chooses; wired, the value is taken exactly. No value stands for auto. The plan is made at run
  time, where the input's size and the card are known (models.session), said in ComfyUI's
  console, then the library's pass over the pictures, or over the video's shots, streamed
  (stream.py: read from its file, or from the frames ComfyUI holds for a VIDEO with no file),
  each shot of its cut list a pass (an optional input of seedvr2x's own type, a clip's fact;
  unwired, the video is one shot), the plan made once for the longest shot's windows, the frames
  written to a lossless file of the node's own, which the VIDEO it gives is. With "plan only" the
  node stops there: the plan is in the console, the node's first line says its main numbers and
  what follows its output is not run.

A node's text box is a status of two lines at most (progress.py), never a log: what a node has to
say besides goes to ComfyUI's console through the module's logger, and a refusal shows "refused:
see the error" on the node (_refusing), its text in ComfyUI's error and once in the console.

V3 classes hold no state (the executor runs `execute` on a clone of the class, and ignores
`__init__`): what the nodes keep between runs, the weights in RAM, is in models.py's registry.
Every use of `comfy_api` is in this module, which is the one place to change for another version
of it: the numbered `comfy_api.v0_0_2`, pinned for the registry (DESIGN.md, Repository and apps,
the nodes' registry conditions), `comfy_api.latest` being unstable; at ComfyUI 0.45.4 and 0.48.2
its names are latest's own objects.

Upscale Image saves no file: it gives ComfyUI's image, float32, which its savers write, and so
carries no seedvr2x record (the CLI's 16-bit PNG has one). Upscale Video's file, in ComfyUI's temp
folder, carries it (DESIGN.md, The record in each output), and Save Video copies or re-encodes
it."""

import dataclasses
import logging
import shutil
import time
import uuid
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Any, cast, override

import comfy.model_management as management
import numpy as np
import numpy.typing as npt
import torch
from comfy.utils import ProgressBar
from comfy_api.v0_0_2 import ComfyExtension, InputImpl, io
from comfy_execution.graph_utils import ExecutionBlocker

import seedvr2x
from seedvr2x import detector as shot_detector
from seedvr2x import files as seedvr2x_files
from seedvr2x import frames, peaks, pull, shotcuts, still, still_plan, waiting
from seedvr2x import record as records
from seedvr2x.clock import spoken, wall
from seedvr2x.errors import HostShort, Refusal
from seedvr2x.memory import Reading
from seedvr2x.passes import Plan
from seedvr2x.shot_pass import NonFinite
from seedvr2x.shot_plan import (
    FRAME_DECODE_TILE_MAX,
    FRAME_ENCODE_TILE_MAX,
    HOST_RESIDENT,
    PHASES,
    Peaks,
)
from seedvr2x.shot_plan import plan as shot_plan
from seedvr2x.shotruns import QUALITY, each_frame, planned_runs, planned_shots, shot_runs
from seedvr2x.shots import Shot
from seedvr2x.weights import Architecture

from . import console, plans, progress, stream, words
from . import master as master_module
from . import models as models_module
from . import video as video_module
from .master import Master, Others, other_streams

logger = logging.getLogger("seedvr2x_comfyui.nodes")

CATEGORY = "seedvr2x"
# The value nodes in a subcategory of their own (the user, 2026-11-05): ComfyUI's node library
# nests a category at each "/".
SETTINGS_CATEGORY = f"{CATEGORY}/plan settings"

DIT_BY_LABEL = {label: name for name, label in plans.DIT_LABELS.items()}


def _size(name: str) -> str:
    """A pinned file's size as the Models node's labels say it ("8.3 GB")."""
    return pull.gigabytes(pull.PINNED[name].size)


_FLOAT16, _INT8, _GGUF = (
    _size(f"seedvr2x_ema_7b_sharp_{kind}")
    for kind in ("fp16.safetensors", "int8_convrot.safetensors", "dyn.gguf")
)


# ---- seedvr2x Models -----------------------------------------------------------------------------


ModelsType = io.Custom("SEEDVR2X_MODELS")


class Models(io.ComfyNode):
    """The DiT file and where the files are read from."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="seedvr2xModels",
            display_name="seedvr2x Models",
            category=CATEGORY,
            description=(
                "Chooses seedvr2x's model file and where the model files are read from: it finds"
                " the files and downloads what Hugging Face's cache lacks of them, the shot"
                " detector's file (about 30 MB, for seedvr2x Cuts) included (once, while this"
                " node's inputs stay as they are). It reads no weights into memory: the upscale"
                " nodes and seedvr2x Cuts read the files when they run, check them and fit them"
                " to your graphics card."
            ),
            inputs=[
                io.Combo.Input(
                    "model",
                    options=list(DIT_BY_LABEL),
                    default=plans.DIT_LABELS[plans.DEFAULT_DIT],
                    display_name=plans.LABELS["model"],
                    # The error per weight as models/hf/README.md defines it ("How to read it")
                    # and its table gives it, the video column the same table's ("On video").
                    tooltip="The model file, with its size and its error per weight: how far its"
                    " stored weights are from ByteDance's original, relative to their own size"
                    " (the median over the 7B's 288 large matrices, as the model card gives it)."
                    " It measures the file, not the picture: on video, the int8 file upscales as"
                    " close to float16 as a second seed does; the dynamic GGUF drifts further at"
                    " 1080p on some content, cartoons above all. Take float16 when the card has"
                    f" room for it, else the {_INT8} file, else the {_GGUF} one. Downloaded from"
                    " Hugging Face into its cache where missing, always the same version of the"
                    " file.",
                ),
                io.Combo.Input(
                    "keep_in_ram_between_runs",
                    options=list(plans.KEEP_MODES),
                    default="auto",
                    display_name=plans.LABELS["keep_in_ram_between_runs"],
                    # ComfyUI's cap on pinned memory, v0.44.0's model_management.py: 40% of the
                    # RAM on Windows (models.pinned_cap reads it); "on" keeps past it.
                    tooltip="After a run, keep the model in your computer's RAM, so that the next"
                    " run starts in seconds instead of reading the files again (the float16 file"
                    f" is {_FLOAT16}). The graphics card is used only while a seedvr2x node runs,"
                    " whatever you choose. auto: keep it if it fits in the RAM ComfyUI allows for"
                    " this (on Windows, 40% of your RAM); the upscale node says how much it kept."
                    " on: always keep it, even past that limit: Windows may refuse, or your"
                    " computer may slow down. off: free that RAM after each run; the next run"
                    " reads the files again. ComfyUI's Unload models frees it too, and under"
                    " ComfyUI's --disable-smart-memory nothing is kept.",
                ),
                # An optional input and no widget (the user, 2026-11-08): an empty widget makes a
                # user think something must be filled in; an input drawn apart reads as optional
                # at once. Any string node gives it a folder, ComfyUI's own String node among them.
                io.String.Input(
                    "model_dir",
                    optional=True,
                    force_input=True,
                    display_name=plans.LABELS["model_dir"],
                    tooltip="Optional. A folder that has seedvr2x's model files under their"
                    f" names: the VAE, {plans.VAE_FILE} (which turns images into what the model"
                    " works on, and back), and the model file under seedvr2x's name for it:"
                    f" {plans.DEFAULT_DIT} for {plans.DIT_LABELS[plans.DEFAULT_DIT]};"
                    " _int8_convrot.safetensors or _dyn.gguf in place of _fp16.safetensors for"
                    " the int8 and dynamic GGUF files; the 7B's files, not the Sharp 7B's, are"
                    " named the same without _sharp. These are the names"
                    " seedvr2x's command line reads from a folder too; and the shot detector's"
                    f" file, {pull.DETECTOR}, which seedvr2x Cuts reads. With a folder every file"
                    " comes from it: nothing is downloaded and Hugging Face's cache is not read."
                    " Connect any string node to it, ComfyUI's String node for one. Not"
                    " connected: Hugging Face's cache, shared with seedvr2x's command line, where"
                    " the files are downloaded the first time they are needed.",
                ),
            ],
            outputs=[
                ModelsType.Output(
                    "models",
                    display_name="models",
                    tooltip="The model file chosen and where the files are read from, for"
                    " seedvr2x's upscale nodes and seedvr2x Cuts. Nothing is loaded yet.",
                )
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, model: str, keep_in_ram_between_runs: str, model_dir: str | None = None
    ) -> io.NodeOutput:
        """The handle, once its files are there. The node's text (no name: the title has it) is
        the download's bytes over its time while one runs, then one line, the file and whether it
        is kept in RAM; the files' places go to the console."""
        show = _shower(_node_id(cls))
        with _refusing(show):
            models_module.refuse_unsupported()
            handle = models_module.Handle(
                DIT_BY_LABEL[model], models_module.model_folder(model_dir), keep_in_ram_between_runs
            )
            models_module.provide(handle, show)
            kept = "kept" if models_module.decide_keeping(handle).kept else "not kept"
            show(f"{plans.short_label(handle.dit)} \u00b7 {kept} in RAM")
            return io.NodeOutput(handle)


# ---- What the upscale nodes share ----------------------------------------------------------------


def _array(images: torch.Tensor) -> npt.NDArray[np.float32]:
    """ComfyUI's IMAGE, (B, H, W, C) float32 in [0, 1], as the library takes frames: (B, H, W, 3)
    float32: a contiguous CPU float32 tensor is shared, not copied, and four channels with an
    alpha opaque everywhere are the first three as a view of the same memory, not a copy of a long
    clip that no figure of the plan counts (the library only reads its frames and takes strided
    ones: model.to_input is torch.from_numpy on them). Any alpha that is not opaque is refused
    (picture.py's rule: the model would redraw the colours under it)."""
    if images.ndim != 4 or images.shape[0] < 1:
        raise words.frames_missing()
    array = np.ascontiguousarray(images.detach().to("cpu", torch.float32).numpy())
    count = array.shape[3]
    if count == 4:
        if bool((array[..., 3] < 1.0).any()):
            raise words.transparent()
        logger.info("the alpha channel is opaque everywhere, and left out")
        array = array[..., :3]
    elif count != 3:
        raise words.channels(count)
    return array


def _target(
    width: int, height: int, resolution: int, *, picture: bool, aspect: Fraction = Fraction(1)
) -> tuple[int, int]:
    """(height, width) the input is resized to: the output's short side at `resolution`, square
    pixels (frames.target_size) from pixels of sample aspect `aspect` (a video file's own, as the
    command line takes it: DESIGN.md, Colour and shape), refused where the padding can't be made
    on it: on the target for a clip, on the output's even crop too for a picture
    (frames.check_picture_target)."""
    target = frames.target_size(width, height, aspect, resolution)
    try:
        if picture:
            frames.check_picture_target(target, resolution)
        else:
            frames.check_target(target, resolution)
    except Refusal as error:
        raise words.refusal(error) from error
    return target


def _show(text: str, node: str | None) -> None:
    """`text` on the node (ComfyUI's progress text, which its frontend shows on any node, replaced
    by the next)."""
    import server

    # ComfyUI's PromptServer has no `instance` until its server is made (server.py sets it in
    # __init__): a node run without one (a script, the smoke test) says nothing rather than fail
    # with an AttributeError that would hide the node's own error.
    instance = getattr(server.PromptServer, "instance", None)
    if instance is not None and node is not None:
        instance.send_progress_text(text, node)


@contextmanager
def _refusing(show: Callable[[str], None]) -> Generator[None]:
    """The body of a node's execute: a refusal (words.Refused) it raises puts the refusal's short
    line on the node (`line`: "refused: see the error", or the card's state) through `show`, and
    its text in the console once, at WARNING (the model session says a failed card at ERROR
    already: `logged`). The exception goes on to ComfyUI, whose error dialog has the text."""
    try:
        yield
    except words.Refused as error:
        if not error.logged:
            console.say(logger, logging.WARNING, f"refused: {error}")
            error.logged = True
        show(error.line)
        raise
    except BaseException:
        # Anything else (an error, a Cancel, out of memory) before the run's first line of its
        # own: no "planning…" left beside ComfyUI's error. A later line stays: where it stopped.
        if getattr(show, "last", None) == progress.PLANNING:
            show("")
        raise


class Shower:
    """What puts a progress text on the node `node` (_show), and keeps the last one (`last`), so
    that a text said for a moment (models._freeing) can be replaced by the one before it."""

    def __init__(self, node: str | None) -> None:
        self.node = node
        self.last: str | None = None

    def __call__(self, text: str) -> None:
        self.last = text
        _show(text, self.node)


def _shower(node: str | None) -> Callable[[str], None]:
    """What puts a progress text on the node `node` (Shower)."""
    return Shower(node)


def _node_id(node: type[io.ComfyNode]) -> str | None:
    """The id of the node being executed (the hidden UNIQUE_ID the schema asks for), None where
    the class is not the executor's clone of it."""
    return None if node.hidden is None else node.hidden.unique_id


def _output(array: npt.NDArray[np.float32]) -> torch.Tensor:
    return torch.from_numpy(array)  # pyright: ignore[reportUnknownMemberType]


def _checked(handle: models_module.Handle, node: str = "seedvr2x Upscale") -> None:
    if not isinstance(handle, models_module.Handle):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"{node} takes the output of seedvr2x Models")


# ---- The settings an upscale node carries --------------------------------------------------------

# The widgets are the choices with a default the user reads (resolution, colour
# correction, seed, plan only). The numbers the plan makes are optional sockets of seedvr2x's own
# types (the user, 2026-11-05), each given by its value node below (seedvr2x Tile, Blocks Swapped,
# Window Length): a link dragged from the socket and released on the canvas makes ComfyUI offer
# that node, which carries its own range, step and description. Unconnected, the plan chooses,
# and its text says what; connected, the value is taken exactly. A socket carries the library's
# pin (plans.py), and a value no value node gives is refused at the node's start, before anything
# loads.

TileType = io.Custom("SEEDVR2X_TILE")
SwapType = io.Custom("SEEDVR2X_BLOCKS_SWAPPED")
WindowType = io.Custom("SEEDVR2X_WINDOW")


def _tile_input(name: str, pass_: str, frames: bool = False) -> Any:
    """A tile socket of an upscale node; `frames`, Upscale Video's: where each frame is upscaled
    on its own, the plan's tiles are capped (shot_plan.FRAME_ENCODE_TILE_MAX and
    FRAME_DECODE_TILE_MAX, research/docs/frame-tiles.md); a picture's are not."""
    cap = FRAME_ENCODE_TILE_MAX if pass_ == "encode" else FRAME_DECODE_TILE_MAX
    alone = (
        f" Where each frame is upscaled on its own (quality deghost, or a video of one frame), at"
        f" most {cap} px, within about 6% of the fastest tile sizes measured."
        if frames
        else ""
    )
    return TileType.Input(
        name,
        display_name=plans.LABELS[name],
        optional=True,
        tooltip=f"Optional: connect a seedvr2x Tile node to set the tile size of the VAE {pass_}."
        " Unconnected, the plan chooses: the whole image at once if it fits the card, else the"
        f" largest tile that does.{alone}",
    )


def _swap_input() -> Any:
    return SwapType.Input(
        "swap_blocks",
        display_name=plans.LABELS["swap_blocks"],
        optional=True,
        tooltip="Optional: connect a seedvr2x Blocks Swapped node to set how many of the model's"
        " blocks wait in RAM and pass through the card in turn. Unconnected, the plan chooses the"
        " fewest that fit.",
    )


def _window_input() -> Any:
    return WindowType.Input(
        "window",
        display_name=plans.LABELS["window"],
        optional=True,
        tooltip="Optional: connect a seedvr2x Window Length node to set the longest stretch of"
        " the clip the model works on at once. Unconnected, the plan chooses the longest that"
        " fits the card. Leave it unconnected at quality deghost, where each frame is upscaled on"
        " its own.",
    )


def _correction_inputs() -> list[Any]:
    return [
        io.Boolean.Input(
            "color_correction",
            default=True,
            label_on=plans.CORRECTIONS[0],
            label_off=plans.CORRECTIONS[1],
            display_name=plans.LABELS["color_correction"],
            tooltip="On (split): the input's overall colours and brightness, with the model's"
            " fine detail. Off (none): the model's own colours, which can drift from the"
            " input's.",
        ),
        io.Int.Input(
            "seed",
            default=plans.SEED,
            min=0,
            # ComfyUI's own seed widgets' range (KSampler, nodes.py), so that a generation's seed
            # typed here or shared through a primitive node is taken; plans.Settings.of folds it.
            max=0xFFFFFFFFFFFFFFFF,
            control_after_generate=io.ControlAfterGenerate.fixed,
            display_name=plans.LABELS["seed"],
            tooltip="The seed of the model's noise: the same input, settings and seed give the"
            " same image on the same computer. Fixed after each run by default, so that running"
            " again gives the same result. Any whole number is taken, a generation's seed"
            f" included: a seed outside seedvr2x's range, 0 to {plans.SEED_MAX:,}, is taken modulo"
            f" {plans.SEEDS:,}, and the plan in ComfyUI's console says the seed used.",
        ),
    ]


def _quality_input() -> Any:
    return io.Combo.Input(
        "quality",
        options=list(plans.LEVELS),
        default=plans.QUALITY_DEFAULT,
        display_name=plans.LABELS["quality"],
        # MANUAL.md, Several runs of a shot: 2 or 4 times the time, the memory of the longest run's
        # windows (a later run's windows can be longer than the shot's, which the plan counts:
        # shot_plan.plan's runs); sharper lines and less flicker where there is motion, little
        # change on a still shot. The pulse at
        # standard (DESIGN.md, Open questions, "Every fourth frame is the model's best": a group
        # of 4's last frame closest to the original on 8 of 8 clips by VMAF and LPIPS, 0.8 to 5.0
        # dB of PSNR-Y above its second on 7 of 8; less sharp by the luma's Laplacian variance on
        # 6 of 8, a measure the user's eyes contradict), so what was measured (closer) and what
        # the eye sees (sharper: the user, stepping a dark animation, 2026-11-08) are said apart,
        # neither from the other; what enhanced does to it is unmeasured, so it is not said.
        # deghost (DESIGN.md, Each frame on its own): each frame alone in a latent of its own, every
        # frame from the shot's noise; no ghosts where the model blends the drawings a latent packs
        # (at standard a group's first frame carried about a quarter of the later frames' lines, on
        # six shots of an animated episode), about twice standard's time over an episode, small
        # details held still redrawn at every frame (a ticket's text), the users' guidance taking
        # it where a clip at maximum still ghosts; on live action no eyes judged it and its
        # measures against the original are mixed (DESIGN.md, Each frame on its own).
        tooltip="How many times the model runs over each shot. standard: once. The model packs a"
        " shot's frames in groups of 4 and rebuilds the last of each group closest to the"
        " original, so at standard one frame in four comes out closer to the original than the"
        " three before it, and looks sharper: edges that pulse, most on line art, dark scenes and"
        " motion. enhanced: twice, and maximum: four times, each run starting a frame or two"
        " further into the shot, each frame kept from the run that rebuilds it best; with maximum,"
        " a run where it is rebuilt closest to the original."
        " The result has sharper lines and less flicker where there is motion, and changes little"
        " on a still shot. It takes 2 (enhanced) or 4 (maximum) times as long as standard, and"
        " the memory of the longest run's windows."
        " deghost: each frame redrawn on its own, so that fast scenes don't ghost (at the other"
        " levels the model blends the drawings a group of 4 frames packs). It takes about twice"
        " as long as standard, and fine details that stay still may change from frame to frame."
        " For animation, once a short clip at maximum still ghosts. No eyes judged it on live"
        " action, where its measures are mixed.",
    )


def _plan_only_input(output: str) -> Any:
    """Plan only, for a node whose output is named `output` ("images", "video")."""
    return io.Boolean.Input(
        "plan_only",
        default=False,
        display_name=plans.LABELS["plan_only"],
        # "no model is loaded" read as seedvr2x Models' work undone (the user's third test,
        # 2026-11-08): what is so, the files found by Models and their weights read by this node.
        tooltip="Make the plan, say it in ComfyUI's console, and stop: the model's weights are"
        " not read into memory (seedvr2x Models finds the files and downloads the missing ones;"
        " this node reads them when it runs, after its plan), ComfyUI's loaded models stay as"
        f" they are, and the nodes connected to the {output} output are skipped.",
    )


def _resolution_input() -> Any:
    return io.Int.Input(
        "resolution",
        default=plans.RESOLUTION,
        min=plans.RESOLUTION_MIN,
        max=plans.RESOLUTION_MAX,
        display_name=plans.LABELS["resolution"],
        tooltip="The output's short side, in pixels; the long side keeps the input's shape.",
    )


def _models_input(
    tooltip: str = "The output of seedvr2x Models: the model file and where it is read from.",
) -> Any:
    return ModelsType.Input("models", display_name="models", tooltip=tooltip)


def _settings(**values: Any) -> plans.Settings:
    """The inputs' values as the settings of the run, or the node's refusal for a value no input
    takes (a value a link gives is not held to an input's grid by ComfyUI)."""
    try:
        return plans.Settings.of(**values)
    except plans.BadSetting as error:
        raise words.Refused(f"{error}.") from error


def _plan_only() -> io.NodeOutput:
    """What a plan only gives: no picture. The picture output is an execution blocker with no
    message, which the executor passes to every node that takes it (silently, as a node that has
    nothing to give); a message would be reported as an error."""
    return io.NodeOutput(ExecutionBlocker(None))


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


# ---- seedvr2x Upscale Image ----------------------------------------------------------------------


def picture_process(source: tuple[int, int], output: tuple[int, int], count: int = 1) -> int:
    """The process's own system memory the plan counts for a batch of `count` pictures, in bytes:
    a video job's HOST_RESIDENT, plus the arrays counted from their sizes: one picture as stored
    ((H, W, 3) float32), the batch's output (`count` of (H', W', 3) float32, allocated once and
    filled picture by picture) and the decode's copy of the picture being made (one more). It is
    the `process` the plan is given, not the host figure: the plan compares the process's own
    memory with what the system has available, and the batch's output is this process's, taken
    from that memory as the pictures are written. PROVISIONAL, unmeasured (as the CLI's
    stills._process, whose file-writing terms the nodes have none of: they write no file)."""
    height, width = source
    out_height, out_width = output
    out = out_height * out_width * 3 * 4
    return HOST_RESIDENT + height * width * 3 * 4 + (count + 1) * out


type PicturePlan = tuple[still_plan.StillPlan, still_plan.PictureTiles]


def picture_planner(
    settings: plans.Settings, target: tuple[int, int], size: tuple[int, int], count: int = 1
) -> models_module.Planner[PicturePlan]:
    """The planner of a batch of `count` pictures of `size` (height, width) as stored, resized to
    `target` (frames.target_size): still_plan.plan for the batch's one picture, with the batch's
    output counted in the process's memory (picture_process), the settings' pins and colour
    correction, its tiles (still_plan.tiles), and what it asks of the card, the largest phase of
    picture_peaks with the room a VAE pass is held to."""
    height, width = size
    out_height, out_width = frames.output_size(target)
    bound = (max(out_height, out_width), min(out_height, out_width))
    process = picture_process(size, (out_height, out_width), count)

    def planner(
        reading: Reading, host: int | None, architecture: Architecture, held: bool
    ) -> models_module.Planned[PicturePlan]:
        made = still_plan.plan(
            bound,
            reading,
            host,
            process=process,
            input_pixels=height * width,
            dit_model=architecture,
            split=settings.split,
            pins=settings.picture_pins(),
            picture=target,
            held=held,
        )
        tiles = still_plan.tiles(made, target)
        wanted = still_plan.picture_peaks(made, target, height * width)
        peak = max(each.allocated + each.room for each in wanted.values())
        needs = models_module.Needs(peak, made.margin, made.reading)
        return models_module.Planned((made, tiles), made.models, needs)

    return planner


class UpscaleImage(io.ComfyNode):
    """A batch of pictures, each upscaled on its own."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="seedvr2xUpscaleImage",
            display_name="seedvr2x Upscale Image",
            category=CATEGORY,
            description=(
                "Upscales each image of the batch on its own with seedvr2x. Each time it runs,"
                " seedvr2x works out how to fit the job on your graphics card, as if ComfyUI's"
                " other models were unloaded: the plan, said in ComfyUI's console, while the node"
                " shows where the run is. The optional numbers are the plan's: unconnected, it"
                " chooses them; a number connected is used exactly, and the plan is built around"
                " it."
            ),
            inputs=[
                io.Image.Input(
                    "images",
                    display_name="images",
                    tooltip="The images to upscale: each image of the batch on its own.",
                ),
                _models_input(),
                _resolution_input(),
                *_correction_inputs(),
                _plan_only_input("images"),
                _tile_input("encode_tile", "encode"),
                _tile_input("decode_tile", "decode"),
                _swap_input(),
            ],
            outputs=[
                io.Image.Output(
                    "images",
                    display_name="images",
                    tooltip="The upscaled images, in the batch's order.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        images: torch.Tensor,
        models: models_module.Handle,
        resolution: int,
        color_correction: bool,
        seed: int,
        plan_only: bool,
        encode_tile: int | None = None,
        decode_tile: int | None = None,
        swap_blocks: int | None = None,
    ) -> io.NodeOutput:
        show = _shower(_node_id(cls))
        with _refusing(show):
            models_module.refuse_unsupported()
            show(progress.PLANNING)
            _checked(models)
            settings = _settings(
                encode_tile=encode_tile,
                decode_tile=decode_tile,
                swap_blocks=swap_blocks,
                color_correction=color_correction,
                seed=seed,
            )
            batch = _array(images)
            count, height, width = batch.shape[:3]
            target = _target(width, height, resolution, picture=True)
            out_height, out_width = frames.output_size(target)
            planner = picture_planner(settings, target, (height, width), count)

            started = time.monotonic()
            with models_module.session(
                models,
                planner,
                plan_only=plan_only,
                preparing=progress.Preparing(show, plans.file_label),
            ) as run:
                made, tiles = run.planned.plan
                console.say(
                    logger,
                    logging.INFO,
                    plans.picture_text(
                        count=count,
                        source=(width, height),
                        output=(out_width, out_height),
                        resolution=resolution,
                        dit=models.dit,
                        plan=made,
                        tiles=tiles,
                        room=run.room,
                        settings=settings,
                        keeping=run.keeping,
                        notes=run.notes,
                        held=run.held,
                    ),
                )
                if plan_only:
                    show(
                        progress.status(
                            plans.picture_line(tiles, made.models.swapped), progress.IN_THE_CONSOLE
                        )
                    )
                    return _plan_only()
                # The bar over the batch's expected time (progress.Progress), the text and a preview
                # a picture.
                moving = progress.Progress(
                    progress.picture_passes(count, target, tiles.encode, tiles.decode),
                    progress.PICTURE,
                    ProgressBar(progress.BAR),
                    show,
                )
                # The batch's output, allocated once and written into picture by picture: a list of
                # the pictures stacked after would hold them twice (the plan counts it once,
                # picture_process).
                outputs = np.empty((count, out_height, out_width, 3), dtype=np.float32)
                # The time said each second, Cancel the waits' check and the units named for them
                # (progress.Progress.running), stopped however the run ends.
                with moving.running():
                    try:
                        for index in range(count):
                            moving.begin(index)
                            outputs[index] = cls._one(
                                run.models, batch[index], target, settings, tiles, moving
                            )
                    except still.NonFinite as error:
                        raise words.non_finite(str(error)) from error
                    moving.finish(_count(count, "picture"))
            took = spoken(wall(time.monotonic() - started))
            logger.info("%s upscaled in %s", _count(count, "picture"), took)
            return io.NodeOutput(_output(outputs))

    @staticmethod
    def _one(
        loaded: Any,
        picture: npt.NDArray[np.float32],
        target: tuple[int, int],
        settings: plans.Settings,
        tiles: still_plan.PictureTiles,
        moving: progress.Progress,
    ) -> npt.NDArray[np.float32]:
        """One picture through the three steps of still.upscale, the bar, the text and ComfyUI's
        Cancel moved between them and, for a tiled pass, between its tiles: the steps are the
        library's own (still.upscale composes them), and what is told them only observes."""
        latent = still.encoded(
            loaded,
            picture,
            target,
            settings.seed,
            tiles=tiles.encode,
            tile=lambda done, total: moving.tile("encode", done, total),
        )
        moving.encoded()
        latent = still.sampled(loaded, latent, settings.seed)
        moving.window(1)
        out = still.decoded(
            loaded,
            latent,
            picture,
            target,
            tiles=tiles.decode,
            correct=settings.split,
            tile=lambda done, total: moving.tile("decode", done, total),
        )
        moving.decoded(1, 1, out)
        return out


# ---- seedvr2x Upscale Video ----------------------------------------------------------------------


type ClipPlan = tuple[Plan, Peaks]

# The cut list Upscale Video takes, seedvr2x Cuts gives: plans.CutList, the clip's shots and the
# text of the cuts, which ComfyUI's Preview as Text node (PreviewAny) shows.
CutsType = io.Custom("SEEDVR2X_CUTS")


def clip_planner(
    settings: plans.Settings,
    target: tuple[int, int],
    cuts: Sequence[Shot],
    held_frames: int,
    quality: str = plans.QUALITY_DEFAULT,
) -> models_module.Planner[ClipPlan]:
    """The planner of a clip cut into `cuts` and resized to `target`, streamed (stream.py): the
    command line's plan (shot_plan.plan, its windows in files and a tiled pass's scratch beyond the
    plan's allowance in a file) with the settings' pins and colour correction, the plan made once
    for the longest of every run's windows at `quality` (shot_plan.plan's `runs`), `held_frames`
    (the bytes of frames the pass holds on their way: stream.held_bytes) taken off the memory the
    host has available first; and what it asks of the card, its largest phase (Peaks.need: a VAE
    pass with the room it is held to). At a `quality`
    that takes each frame alone (deghost), the plan is a frame's (shotruns.planned_shots), as
    clip.plan makes it."""
    planned = planned_shots(cuts, quality)
    runs = planned_runs(quality, len(cuts))

    def planner(
        reading: Reading, host: int | None, architecture: Architecture, held: bool
    ) -> models_module.Planned[ClipPlan]:
        made, expected = _stream_plan(
            reading, target, planned, settings, host, architecture, held, held_frames, runs
        )
        peak = max(expected.need(phase) for phase in PHASES)
        needs = models_module.Needs(peak, expected.free - expected.budget, expected.reading)
        return models_module.Planned((made, expected), made.model_plan, needs)

    return planner


def _stream_plan(
    reading: Reading,
    target: tuple[int, int],
    cuts: Sequence[Shot],
    settings: plans.Settings,
    host: int | None,
    architecture: Architecture,
    held: bool,
    held_frames: int,
    runs: Sequence[int] | None = None,
) -> ClipPlan:
    """shot_plan.plan for the streamed clip, `held_frames` off `host` first: a host that can't hold
    them is refused as one short of memory (HostShort), with the figures; `runs`, each of `cuts`'
    runs (shot_plan.plan's), so that a later run's windows are counted too."""
    available = host
    if available is not None:
        if held_frames >= available:
            raise HostShort(
                f"the frames on their way through the run take {held_frames / peaks.GIB:.2f} GiB"
                f" of system memory and {available / peaks.GIB:.2f} GiB are available",
                need=held_frames,
                available=available,
                short=held_frames - available,
            )
        available -= held_frames
    return shot_plan(
        reading,
        target,
        list(cuts),
        settings.clip_pins(),
        available,
        split=settings.split,
        dit_model=architecture,
        held=held,
        runs=runs,
    )


def _again(settings: plans.Settings, quality: str) -> bool:
    """Whether a shot's frames are read again, from a copy of them where they come from a file: for
    the colour correction and the later runs; never where each frame goes alone (deghost), whose
    frame is held in memory for its correction (stream.upscale_shot)."""
    return not each_frame(quality) and (settings.split or QUALITY[quality] > 1)


def _cut_list(cuts: object, frames_: int) -> tuple[Shot, ...]:
    """The cut list an input gave, held to the clip: shots from frame 0 to the clip's last, one
    after the other with none between and none empty. Another list is for another clip. The input
    is seedvr2x Cuts' plans.CutList, whose shots are taken; a tuple of shots, as the node took
    before it, is taken as it is."""
    if isinstance(cuts, plans.CutList):
        cuts = cuts.shots
    if not isinstance(cuts, tuple) or not all(isinstance(each, Shot) for each in cuts):  # pyright: ignore[reportUnknownVariableType]
        raise words.cuts_not_a_list()
    found = cast(tuple[Shot, ...], cuts)
    place = 0
    for each in found:
        if each.start != place or each.end <= each.start:
            raise words.cuts_wrong(sum(shot.frames for shot in found), frames_)
        place = each.end
    if place != frames_:
        raise words.cuts_wrong(place, frames_)
    return found


def _check_seed(settings: plans.Settings, shots: tuple[Shot, ...]) -> None:
    """Refuse a seed some shot would seed past numz's range, before anything loads: the largest
    seed used (plans.SEED_MAX) is the one of a shot at frame 0, and a later shot adds its first
    frame (job.check_seed's rule on the command line, which this node can't import). The seed is
    the one used, a seed past the range folded into it (plans.Settings.of), the one given named."""
    last = shots[-1].start
    if settings.seed + last > plans.SEED_MAX:
        raise words.seed_past_the_cuts(
            settings.seed, last, plans.SEED_MAX - last, given=settings.given_seed
        )


class UpscaleVideo(io.ComfyNode):
    """A VIDEO's frames, shot by shot, each in sliding windows, into a VIDEO of the node's own
    lossless file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="seedvr2xUpscaleVideo",
            display_name="seedvr2x Upscale Video",
            category=CATEGORY,
            description=(
                "Upscales a video with seedvr2x, each shot of the cut list on its own, in"
                " overlapping windows that fit your graphics card: no window crosses a cut, so no"
                " two scenes blend. The cuts input takes the output of seedvr2x Cuts, which finds"
                " the cuts (recommended); unwired, the video is upscaled as one shot. A video"
                " loaded from a file is read from it shot by shot, never whole, and the result is"
                " written as it comes to a lossless file in ComfyUI's temp folder, with the"
                " source's audio and subtitles: the video this node gives, for Save Video or any"
                " node that takes one. Frames made in ComfyUI go in through Create Video, and"
                " come out through Get Video Components. A run stopped part way starts over from"
                " its first frame; seedvr2x's command line resumes after a stop."
                " Each time it runs, seedvr2x works out how to fit the job on your card: the"
                " plan, said shot by shot in ComfyUI's console, while the node shows where the"
                " run is. The optional numbers are the plan's: unconnected, it chooses them; a"
                " number connected is used exactly, and the plan is built around it."
            ),
            inputs=[
                io.Video.Input(
                    "video",
                    display_name="video",
                    tooltip="The video: Load Video's, Trim Video's or Crop Video's, read from its"
                    " file shot by shot; or Create Video's, from frames ComfyUI has in memory.",
                ),
                _models_input(),
                _resolution_input(),
                _quality_input(),
                *_correction_inputs(),
                _plan_only_input("video"),
                # The first optional socket (the user, 2026-11-08): optional because a clip of
                # one scene needs no detector, recommended because frames mixed across a cut
                # blend two scenes.
                CutsType.Input(
                    "cuts",
                    optional=True,
                    display_name="cuts",
                    tooltip="Recommended: the shots from seedvr2x Cuts. Unwired, the video is"
                    " upscaled as one shot, and a video with cuts would have frames mixed across"
                    " them.",
                ),
                _window_input(),
                _tile_input("encode_tile", "encode", frames=True),
                _tile_input("decode_tile", "decode", frames=True),
                _swap_input(),
            ],
            outputs=[
                io.Video.Output(
                    "video",
                    display_name="video",
                    tooltip="The upscaled video, a lossless file in ComfyUI's temp folder (FFV1,"
                    " 16 bits a channel) with the source's audio and subtitles and seedvr2x's"
                    " record: Save Video copies it into an .mkv as it is, or encodes it to the"
                    " format chosen.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        video: Any,
        models: models_module.Handle,
        resolution: int,
        color_correction: bool,
        seed: int,
        plan_only: bool,
        quality: str = plans.QUALITY_DEFAULT,
        cuts: plans.CutList | tuple[Shot, ...] | None = None,
        window: int | None = None,
        encode_tile: int | None = None,
        decode_tile: int | None = None,
        swap_blocks: int | None = None,
    ) -> io.NodeOutput:
        show = _shower(_node_id(cls))
        with _refusing(show):
            models_module.refuse_unsupported()
            show(progress.PLANNING)
            _checked(models)
            if quality not in plans.LEVELS:
                # A combo is held to its options at queue time; a link may carry anything.
                raise words.Refused(words.level_refused(quality, plans.LEVELS))
            if window is not None and each_frame(quality):
                # A frame alone is one latent (DESIGN.md, Each frame on its own), as the command
                # line refuses --window at the level, before anything is read or loaded.
                raise words.Refused(words.window_alone(quality))
            settings = _settings(
                window=window,
                encode_tile=encode_tile,
                decode_tile=decode_tile,
                swap_blocks=swap_blocks,
                color_correction=color_correction,
                seed=seed,
            )
            device = management.get_torch_device()
            if getattr(device, "type", "") != "cuda" or not torch.cuda.is_available():
                device = torch.device("cpu")
            source = _video_source(video)
            count = source.frames
            width, height = source.size
            if cuts is None:
                logger.info(
                    "no cut list: the video is upscaled as one shot (wire seedvr2x Cuts for a"
                    " video with several shots)"
                )
                shot_list = (Shot(0, count),)
            else:
                shot_list = _cut_list(cuts, count)
            _check_seed(settings, shot_list)
            target = _target(width, height, resolution, picture=False, aspect=source.aspect)
            out_height, out_width = frames.output_size(target)
            held = stream.held_bytes((width, height), (out_width, out_height), quality)
            planner = clip_planner(settings, target, shot_list, held, quality)
            size = words.ClipSize(count, held, streamed=source.file)

            started = time.monotonic()
            with models_module.session(
                models,
                planner,
                plan_only=plan_only,
                clip=size,
                preparing=progress.Preparing(show, plans.file_label),
            ) as run:
                made, expected = run.planned.plan
                console.say(
                    logger,
                    logging.INFO,
                    plans.clip_text(
                        cuts=shot_list,
                        source=(width, height),
                        output=(out_width, out_height),
                        resolution=resolution,
                        dit=models.dit,
                        plan=made,
                        expected=expected,
                        room=run.room,
                        settings=settings,
                        keeping=run.keeping,
                        notes=run.notes,
                        held=run.held,
                        quality=quality,
                        streamed=held,
                        from_file=source.file,
                    ),
                )
                _disk(
                    shot_list,
                    (width, height),
                    (out_width, out_height),
                    frames.padded_size(target),
                    quality,
                    _again(settings, quality),
                    made,
                    source.file,
                )
                if plan_only:
                    show(progress.status(plans.clip_line(made, quality), progress.IN_THE_CONSOLE))
                    return _plan_only()
                moving = progress.Progress(
                    progress.clip_passes(
                        shot_list,
                        target,
                        made.window,
                        made.encode_tiles,
                        made.decode_tiles,
                        QUALITY[quality],
                        alone=each_frame(quality),
                        frame_tiles=made.frame_tiles,
                    ),
                    progress.ALONE if each_frame(quality) else progress.CLIP,
                    ProgressBar(progress.BAR),
                    show,
                )
                assert run.files is not None
                record = _record(
                    run.files,
                    models,
                    settings,
                    made,
                    quality,
                    cuts,
                    source.stored,
                    (out_width, out_height),
                    resolution,
                    source.aspect,
                )
                path = _output_path()
                with (
                    stream.Workspace(path.parent) as workspace,
                    source.opened(device) as opened,
                    stream.Closing(
                        Master(
                            path,
                            out_width,
                            out_height,
                            source.rate,
                            source.primaries,
                            source.transfer,
                            record.tags(),
                            opened.others,
                        )
                    ) as master,
                ):
                    writer = stream.Writer(master)
                    try:
                        # The time said each second, Cancel the waits' check and the units named
                        # for them (progress.Progress.running), stopped however the run ends.
                        with moving.running():
                            for number, each in enumerate(shot_list, 1):
                                if len(shot_list) > 1:
                                    logger.info(
                                        "shot %d of %d, frames %d to %d",
                                        number,
                                        len(shot_list),
                                        each.start,
                                        each.end - 1,
                                    )
                                cls._shot(
                                    *(run.models, opened, each, target, settings, made, moving),
                                    *(quality, number, workspace, writer),
                                )
                            writer.finish()
                            moving.finish(_count(count, "frame"))
                    except BaseException:
                        writer.abort()
                        raise
                    opened.said()
            took = spoken(wall(time.monotonic() - started))
            logger.info("%s upscaled in %s", _count(count, "frame"), took)
            if writer.frames:
                logger.info(
                    "the file written at %.2f s a frame beside the card's work, %s",
                    writer.seconds / writer.frames,
                    seedvr2x_files.size_said(path.stat().st_size),
                )
            return io.NodeOutput(_upscaled(path, source.rate))

    @staticmethod
    def _shot(
        loaded: Any,
        opened: "_Opened",
        shot: Shot,
        target: tuple[int, int],
        settings: plans.Settings,
        made: Plan,
        moving: progress.Progress,
        quality: str,
        number: int,
        workspace: stream.Workspace,
        writer: stream.Writer,
    ) -> None:
        """One shot of the video through the streamed pass (stream.upscale_shot) at `quality` in
        the plan's windows and tiles, its frames written to the file. The bar, the text, the
        preview (the newest frame a run keeps) and ComfyUI's Cancel follow the pass's steps and its
        tiles, and each run's start (several at enhanced and maximum; the shot is its number
        `number`, from 1), or each frame's at deghost: what is told the library only observes."""
        level = QUALITY[quality]
        if len(shot_runs(Shot(0, shot.frames), level)) == 1 and not each_frame(quality):
            moving.run(number - 1, 1)

        def step(stage: stream.Stage, done: int, count: int) -> None:
            if stage == "run":
                moving.run(number - 1, done)
            elif stage == "frame":
                moving.frame(number - 1, done)
            elif stage == "encode":
                moving.encoded()
            elif stage == "window":
                moving.window(done)

        def preview(done: int, count: int, frame: npt.NDArray[np.float32] | None) -> None:
            moving.decoded(done, count, frame)

        passes = stream.Passes(
            made.window,
            made.encode_tiles,
            made.decode_tiles,
            made.tail_frames,
            made.scratch_allowance,
            made.frame_tiles,
        )
        try:
            with opened.shot(shot, _again(settings, quality), workspace) as shot_frames:
                stream.upscale_shot(
                    loaded,
                    shot_frames,
                    shot,
                    target,
                    settings.seed,
                    passes,
                    correct=settings.split,
                    quality=quality,
                    workspace=workspace,
                    writer=writer,
                    step=step,
                    tile=moving.tile,
                    preview=preview,
                )
        except NonFinite as error:
            raise words.non_finite(str(error)) from error


# ---- A VIDEO's frames ----------------------------------------------------------------------------


@dataclass
class _Source:
    """What Upscale Video reads a VIDEO from: its file (`probe`, `stream_source`, `trim`) or the
    frames ComfyUI holds (`frames`, a VIDEO with no file of its own); the frames given, their size
    (width, height), the size as stored, the rate, and the primaries and transfer (H.273's code
    points) the file carries over."""

    frames: int
    size: tuple[int, int]
    stored: tuple[int, int]
    rate: Fraction
    primaries: int = master_module.UNSPECIFIED
    transfer: int = master_module.UNSPECIFIED
    probe: video_module.Probe | None = None
    stream_source: str | BytesIO | None = None
    trim: video_module.Trim | None = None
    held: npt.NDArray[np.float32] | None = None

    @property
    def file(self) -> bool:
        return self.probe is not None

    @property
    def aspect(self) -> Fraction:
        """The sample aspect of the frames given: a file's own, square for frames ComfyUI holds."""
        return Fraction(1) if self.probe is None else self.probe.sample_aspect

    @contextmanager
    def opened(self, device: torch.device, others: bool = True) -> Generator["_Opened"]:
        if self.probe is None:
            assert self.held is not None
            yield _Opened(self, None, None)
            return
        assert self.stream_source is not None
        probe = self.probe
        first = Fraction(probe.first_pts) * probe.time_base
        window = None
        if self.trim is not None and (self.trim.start or self.trim.duration):
            end = None if probe.end_pts is None else Fraction(probe.end_pts) * probe.time_base
            window = (Fraction(probe.start_pts) * probe.time_base, end)
        copying = (
            Others(_reopened(self.stream_source), probe.index, first, window) if others else None
        )
        try:
            with video_module.Decoded(_reopened(self.stream_source), self.probe, device) as decoded:
                yield _Opened(self, decoded, copying)
        except BaseException:
            if copying is not None:
                copying.close()
            raise


def _reopened(source: str | BytesIO) -> str | BytesIO:
    """A source to open once more: a path as it is, a VIDEO's bytes in memory as a reader of its
    own over the same bytes, so that two readers never move each other's position."""
    return source if isinstance(source, str) else BytesIO(source.getvalue())


class _Opened:
    """A source open for a run: its shots' frames in order (shot), and the other streams the file
    copies (others)."""

    def __init__(
        self, source: _Source, decoded: video_module.Decoded | None, others: Others | None
    ) -> None:
        self.source, self.decoded, self.others = source, decoded, others

    @contextmanager
    def shot(
        self, shot: Shot, again: bool, workspace: stream.Workspace
    ) -> Generator[stream.ShotFrames]:
        """The frames of `shot`, read again (`again`: the colour correction, the later runs) from
        a copy of them in the run's directory where they come from the file."""
        if self.decoded is None:
            assert self.source.held is not None
            yield stream.InMemory(self.source.held[shot.start : shot.end])
            return
        copy = (
            stream.Copy(workspace.path(f"copy-{shot.start}"), self.source.size) if again else None
        )
        try:
            yield stream.FromFile(self.decoded.next_frames, self.source.size, copy)
        finally:
            if copy is not None:
                copy.close()
                copy.path.unlink(missing_ok=True)

    def said(self) -> None:
        """What the file holds of the source's other streams, said in the console."""
        if self.others is None:
            return
        if self.others.untimed:
            logger.warning(
                "%d packets of the source's other streams had no time to place them by, and are"
                " left out of the upscaled file",
                self.others.untimed,
            )
        for stream_, (packets, first, last) in sorted(self.others.copied.items()):
            logger.info(
                "the source's stream %d copied into the file: %d packets, %.3f s to %.3f s of the"
                " source",
                stream_,
                packets,
                float(first),
                float(last),
            )


def _video_source(video: Any, *, streams: bool = True) -> _Source:
    """The VIDEO as Upscale Video reads it (_Source): a file ComfyUI's VideoFromFile names (a path
    or its bytes in memory), read through PyAV, its trim and crop honoured as ComfyUI's own decode
    honours them; any other VIDEO by its components, the frames ComfyUI holds, whole."""
    if isinstance(video, InputImpl.VideoFromFile):
        return _file_source(video, streams)
    if not hasattr(video, "get_components"):
        raise words.Refused("video: this input takes a VIDEO, as Load Video or Create Video gives.")
    components = video.get_components()
    held = _array(components.images)
    rate = plans.rate_of(float(components.frame_rate))
    if streams and getattr(components, "audio", None) is not None:
        logger.warning(
            "the video's audio is not carried into the upscaled file: a video made from frames"
            " has no audio packets to copy (load the video from its file to keep its audio)"
        )
    count, height, width = held.shape[:3]
    return _Source(count, (width, height), (width, height), rate, held=held)


# The name Python gives VideoFromFile's private crop (ComfyUI 0.45.3, video_types.py:413): Crop
# Video's rectangle, which ComfyUI's decode applies and no getter gives.
_CROP = "_VideoFromFile__crop"
_NO_CROP = object()


def _file_source(video: Any, streams: bool) -> _Source:
    source = video.get_stream_source()
    start, duration = video.get_active_trim_window()
    crop = getattr(video, _CROP, _NO_CROP)
    if crop is _NO_CROP:
        raise words.crop_unread()
    trim = video_module.Trim(float(start), float(duration))
    try:
        found = video_module.probe(_reopened(source), trim, cast(Any, crop))
        copied, left = other_streams(_reopened(source), found.index) if streams else ([], [])
    except Refusal as error:
        raise words.refusal(error) from error
    except ValueError as error:
        raise words.Refused(f"video: {error}.") from error
    del copied
    for each in left:
        logger.warning("the source's %s is left out of the upscaled file", each)
    if streams and (trim.start or trim.duration):
        logger.info(
            "the video is trimmed: its audio and subtitles are copied packet for packet, whole"
            " packets at the trim's two ends, so that they may begin and end a packet beyond it"
        )
    return _Source(
        found.frames,
        found.size,
        found.stored,
        found.rate,
        found.primaries,
        found.transfer,
        found,
        source,
        trim,
    )


def _disk(
    shots: Sequence[Shot],
    source: tuple[int, int],
    output: tuple[int, int],
    padded: tuple[int, int],
    quality: str,
    again: bool,
    made: Plan,
    from_file: bool,
) -> None:
    """The disk the run takes in ComfyUI's temp folder (stream.disk_bytes), said in the console
    with the room free there, and said at WARNING where the room looks short: never refused, as
    the command line's disk line (its disk.py), the figure being an estimate."""
    import folder_paths

    passes = stream.Passes(
        made.window,
        made.encode_tiles,
        made.decode_tiles,
        made.tail_frames,
        made.scratch_allowance,
        made.frame_tiles,
    )
    file, working = stream.disk_bytes(
        shots, source, output, padded, quality, again and from_file, passes
    )
    folder = Path(folder_paths.get_temp_directory())
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    said = (
        f"disk: the upscaled file takes up to about {plans.gib(file)} in ComfyUI's temp folder,"
        f" kept until ComfyUI empties it, and the run's working files up to {plans.gib(working)},"
        f" removed at its end; {plans.gib(free)} free there"
    )
    if file + working > free:
        logger.warning("%s: that may not be enough, and the run would stop when it is full", said)
    else:
        logger.info("%s", said)


def _output_path() -> Path:
    """A new file in ComfyUI's temp folder, seedvr2x/upscaled-<id>.mkv: ComfyUI empties the folder
    as it starts and as it ends, and keeps it meanwhile, a file a run (the README says so)."""
    import folder_paths

    folder = Path(folder_paths.get_temp_directory()) / "seedvr2x"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"upscaled-{uuid.uuid4().hex}.mkv"


class _Upscaled(InputImpl.VideoFromFile):
    """ComfyUI's VideoFromFile on the node's file, its frame rate the source's (_upscaled)."""

    def __init__(self, path: str, rate: Fraction) -> None:
        super().__init__(path)
        self.seedvr2x_rate = rate

    @override
    def get_frame_rate(self) -> Fraction:
        return self.seedvr2x_rate

    @override
    def get_components(self) -> Any:
        components: Any = super().get_components()
        return dataclasses.replace(components, frame_rate=self.seedvr2x_rate)


def _upscaled(path: Path, rate: Fraction) -> Any:
    """The VIDEO of the node's file: ComfyUI's VideoFromFile on it, its frame rate the source's
    own, where the file's Matroska gives libavformat's reading of it (60000/1001 read back as
    19001/317: DESIGN.md, Input, the frame rate), for Get Video Components and any node that asks
    the VIDEO its rate. Save Video takes its stream's own reading (ComfyUI 0.45.3, save_to never
    asks get_frame_rate): its copy keeps the frames' times, its new encode takes 19001/317 for
    60000/1001, 5 parts in 10^8; a Trim Video or Crop Video of this VIDEO is ComfyUI's own class
    again, with ComfyUI's reading."""
    return _Upscaled(str(path), rate)


def _record(
    files: Any,
    handle: models_module.Handle,
    settings: plans.Settings,
    made: Plan,
    quality: str,
    cuts: plans.CutList | tuple[Shot, ...] | None,
    source: tuple[int, int],
    output: tuple[int, int],
    resolution: int,
    aspect: Fraction = Fraction(1),
) -> records.Record:
    """seedvr2x's record in the node's file (DESIGN.md, The record in each output, its app
    `seedvr2x-comfyui`): the model files by name and the SHA-256 their load proved, the plan's
    choices, the cuts (the threshold seedvr2x Cuts found them at, or the SHA-256 of the cut
    frames of a list given otherwise, an empty list's for one shot unwired), the sample aspect the
    frames were read with; where the plan has the frames' tiles (Plan.frame_tiles: every shot
    planned of one frame, at deghost or a VIDEO whose shots are each one frame), those, which
    every frame takes."""
    hashes = files.hashes
    threshold = cuts.threshold if isinstance(cuts, plans.CutList) else None
    shots_given = cuts.shots if isinstance(cuts, plans.CutList) else cuts or ()
    cut_frames = [each.start for each in shots_given[1:]]
    encode, decode = made.encode_tiles, made.decode_tiles
    if made.frame_tiles is not None:
        encode, decode = made.frame_tiles.encode, made.frame_tiles.decode
    return records.Record(
        app=APP,
        version=_version(),
        source=source,
        output=output,
        resolution=resolution,
        sample_aspect=aspect,
        dit=records.Model(handle.dit, hashes.sha256(files.dit.path)),
        vae=records.Model(plans.VAE_FILE, hashes.sha256(files.vae.path)),
        seed=settings.seed,
        color_correction="split" if settings.split else "none",
        encode_tile=0 if encode is None else encode.size,
        decode_tile=0 if decode is None else decode.size,
        video=records.Video(
            window=made.window or 0,
            quality=quality,
            compiled=False,
            replanned=False,
            cut_threshold=None if threshold is None else f"{threshold:g}",
            cuts_sha256=None if threshold is not None else records.cuts_sha256(cut_frames),
        ),
    )


# The record's app, the nodes' (DESIGN.md, The record in each output); their version is the
# library's, the apps being released at one version: read from its code, since ComfyUI's registry
# ships the library beside the nodes with no distribution of it installed (seedvr2x.__version__).
APP = "seedvr2x-comfyui"


def _version() -> str:
    return seedvr2x.__version__


# ---- seedvr2x Cuts -------------------------------------------------------------------------------

THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEP = 0.05, 1.0, 0.05


class Cuts(io.ComfyNode):
    """A clip's cuts: the shot detector on its frames."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="seedvr2xCuts",
            display_name="seedvr2x Cuts",
            category=CATEGORY,
            description=(
                "Finds where a clip changes scene, for seedvr2x Upscale Video, which upscales each"
                " shot on its own so that no two scenes blend. seedvr2x's shot detector, TransNetV2"
                " (about 30 MB, provided by seedvr2x Models, which takes it from its model folder"
                " or Hugging Face's cache), runs on your graphics card while the node runs;"
                " a video loaded from a file is read from it a few"
                " frames at a time, each shrunk to the detector's small input, never in memory"
                " all at once."
                " It gives the cut list, which ComfyUI's Preview as Text shows one line a cut,"
                " timed at the video's frame rate; ComfyUI's console has each cut's probability,"
                " and the possible cuts (scenes it is less sure of, to check by eye)."
            ),
            inputs=[
                io.Video.Input(
                    "video",
                    display_name="video",
                    tooltip="The video: the same that goes to seedvr2x Upscale Video. One loaded"
                    " from a file is read from it, never in memory all at once.",
                ),
                _models_input(
                    "The output of seedvr2x Models: it gives the shot detector's file (and the"
                    " model file, which this node does not use)."
                ),
                io.Float.Input(
                    "threshold",
                    default=shotcuts.THRESHOLD,
                    min=THRESHOLD_MIN,
                    max=THRESHOLD_MAX,
                    step=THRESHOLD_STEP,
                    round=False,
                    display_name="threshold",
                    tooltip="How sure the detector must be that a frame starts a new shot, from"
                    f" {THRESHOLD_MIN:g} to {THRESHOLD_MAX:g}. The default, {shotcuts.THRESHOLD:g},"
                    " finds nearly every cut in live action and about 9 in 10 in animation, with"
                    " a few false ones, which cost little: a shot cut for nothing only gets its"
                    " own windows. A lower value finds more cuts, with more false ones.",
                ),
            ],
            outputs=[
                CutsType.Output(
                    "cuts",
                    display_name="cuts",
                    tooltip="The video's shots, for seedvr2x Upscale Video's cuts input. Wired to"
                    " ComfyUI's Preview as Text node (PreviewAny) too, it shows the cut list, a"
                    " line a cut: its time and the frame it starts on, counted from 0 (Cut #1 -"
                    " 0:00:01.440 (frame 36)). The console says each cut's probability and the"
                    " possible cuts, to check by eye.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        video: Any,
        models: models_module.Handle,
        threshold: float,
    ) -> io.NodeOutput:
        show = _shower(_node_id(cls))
        with _refusing(show):
            models_module.refuse_unsupported()
            _checked(models, words.CUTS)
            if isinstance(threshold, bool) or not isinstance(threshold, int | float):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise words.Refused(f"threshold {threshold!r}: must be a number")
            if not 0 < threshold <= 1:
                raise words.Refused(f"threshold {threshold}: must be above 0 and at most 1")
            source = _video_source(video, streams=False)
            count = source.frames
            found = cls._probabilities(source, models, show)
            cuts = shotcuts.detected(found, float(threshold))
            maybe = shotcuts.possible(found, float(threshold))
            text = plans.cuts_text(count, float(threshold), cuts, maybe)
            console.say(logger, logging.INFO, text)
            show(plans.cuts_line(len(cuts) + 1, len(maybe), float(threshold)))
            starts = [0, *(each.frame for each in cuts)]
            cut_list = tuple(
                Shot(start, end) for start, end in zip(starts, [*starts[1:], count], strict=True)
            )
            return io.NodeOutput(
                plans.CutList(cut_list, plans.cut_lines(cuts, float(source.rate)), float(threshold))
            )

    @staticmethod
    def _probabilities(
        source: "_Source", handle: models_module.Handle, show: Callable[[str], None]
    ) -> npt.NDArray[np.float32]:
        """The detector's probability for each frame, (T,) float32: its file the one seedvr2x Models
        provided: with a model folder, the folder's alone, refused where the folder lacks it
        (words.detector_missing: nothing fetched, the cache not read, a folder being the user's
        choice of neither); without, Hugging Face's cache's, fetched again, on the node's bar and
        text, where the cache has lost it; checked against its pin, loaded onto the card ComfyUI
        runs on (models.refuse_unsupported refused any other machine at the node's start), run
        (the frames scanned on a bar of their own, a batch at a time, and ComfyUI's Cancel
        honoured between batches) and given back. Three
        channels of the images: an alpha is of no use to it. On a card a CUDA error failed
        (waiting.fail) or one an earlier run left a wait on (models.settle_left, which the upscale
        nodes call too) it is refused at its start, as the upscale nodes are; one it meets marks the
        card, and nothing is emptied from torch's cache after it (the detector keeps its model:
        detector.Detector.close), nor after a run on a card a wait was abandoned on."""
        device = management.get_torch_device()
        card = (device.index or 0) if getattr(device, "type", "") == "cuda" else 0
        failed = waiting.failed(card)
        if failed is not None:
            raise words.card_failed(failed, earlier=True)
        # An earlier run's left wait, as the upscale nodes settle it (models.settle_left): refused
        # while the work is pending, nothing of the detector's file or the frames read.
        models_module.settle_left(card)
        directory = handle.directory
        name, pin = pull.DETECTOR, pull.PINNED[pull.DETECTOR]
        hashes = pull.Hashes()
        if directory is not None and not (directory / name).is_file():
            # Not in the folder, from the start or gone since Models ran: never fetched, the
            # cache never read (the user, 2026-11-08: a folder is the choice of no cache and no
            # download, however it got its files).
            raise words.detector_missing(directory)
        try:
            if directory is None:
                if pull.cached(name) is None:
                    # Models fetched it when it ran, or could not (models.provide), and ComfyUI
                    # keeps its output between prompts (the same words as models._prepare's for
                    # the DiT and the VAE).
                    logger.info(
                        "%s is not in Hugging Face's cache: downloading it", plans.short_label(name)
                    )
                preparing = progress.Preparing(show, plans.file_label)
                path = pull.fetch({name: pin}, progress=preparing.download)[name]
                management.throw_exception_if_processing_interrupted()
            else:
                path = directory / name
            cache = None if directory is not None else pull.cache()
            pull.check_pin(name, path, pin, hashes, cache, "detector", load=True)
            if getattr(device, "type", "") != "cuda" or not torch.cuda.is_available():
                # Only the tests reach this (standins.on_the_cpu hides CUDA from torch): a real
                # run on a machine without a CUDA device was refused at the node's start
                # (models.refuse_unsupported).
                device = torch.device("cpu")
            # ComfyUI's Cancel the check of the detector's waits on the card, its close's among
            # them (detector.Detector.close waits through the poll): a card that stops answering
            # there is left by Cancel, the model kept, as the upscale nodes' waits are.
            scanned = progress.scanned(ProgressBar(source.frames), show)
            with (
                waiting.checking(management.throw_exception_if_processing_interrupted),
                shot_detector.Detector(path, device, hashes=hashes) as found,
            ):
                if source.held is not None:
                    return shot_detector.probabilities(found, torch.as_tensor(source.held), scanned)
                with source.opened(device, others=False) as opened:
                    assert opened.decoded is not None
                    return _streamed_probabilities(found, opened.decoded, source.frames, scanned)
        except Refusal as error:
            raise words.refusal(error, model_dir=directory is not None) from error
        except BaseException as error:
            if not waiting.cuda_failed(error):
                raise
            # The error and its frames kept for the process's life (models._failures), and worded.
            waiting.fail(card, error)
            models_module._failures.append(error)  # pyright: ignore[reportPrivateUsage]
            raise words.card_failed(waiting.failed(card) or str(error)) from error
        finally:
            # Not on a card a wait was abandoned on, a failed one among them: torch's cache emptied
            # synchronises in C (models.session's end leaves it alike; decided on 2026-11-22).
            if not waiting.abandoned(card):
                management.soft_empty_cache()


def _streamed_probabilities(
    found: shot_detector.Detector,
    decoded: video_module.Decoded,
    count: int,
    scanned: Callable[[int, int], None],
) -> npt.NDArray[np.float32]:
    """The detector's probability of each of a file's `count` frames, the frames read forward a
    few at a time (shot_detector.SHRINK_CHUNK), each shrunk (shot_detector.shrink) and pushed:
    never the video whole. The same bits as shot_detector.probabilities on the frames whole (its
    shrink is a frame's own, and the pushes' cut changes no window: tests/test_cuts_node.py).
    `scanned` is told as probabilities tells it, after each 4 x STEP frames."""
    out: list[npt.NDArray[np.float32]] = []
    done, told = 0, 0
    while done < count:
        part = decoded.next_frames(min(shot_detector.SHRINK_CHUNK, count - done))
        out.append(found.push(shot_detector.shrink(torch.as_tensor(part))))
        done += part.shape[0]
        if done - told >= 4 * shot_detector.STEP or done == count:
            scanned(done, count)
            told = done
    out.append(found.finish())
    return np.concatenate(out)


# ---- The value nodes: a setting of the plan's, its range, step and description -------------------


_LINKED = "Change the number connected to this node."
_FROM_INT = (
    " The number can also come from another node, an Int node for one, through the widget's"
    " input socket."
)


def _value(problem: str | None) -> None:
    """A value node's refusal of a value a link gave it off its grid, in the nodes' words (a
    value the prompt holds is refused when it is queued, validate_inputs)."""
    if problem is not None:
        raise words.Refused(f"{problem}. {_LINKED}")


def _queued(problem: str | None) -> bool | str:
    """validate_inputs of a value node: True, or the reason a value the prompt holds is off the
    node's grid. ComfyUI's own check of min and max is left out for the inputs it names, and
    ComfyUI checks no step: this one checks both."""
    return True if problem is None else problem


class Tile(io.ComfyNode):
    """A tile for the VAE's passes: the value of an upscale node's encode or decode tile."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="seedvr2xTile",
            display_name="seedvr2x Tile",
            category=SETTINGS_CATEGORY,
            description=(
                "A tile size for seedvr2x's upscale nodes: connect it to their encode tile or"
                " decode tile input. The VAE turns the image into what the model works on (the"
                " encode) and back (the decode) in square tiles of this many output pixels,"
                " blended at their seams. A larger tile takes more of the graphics card; a"
                " smaller one leaves more room for the model, and has more seams to blend. Whole"
                " image at once: no tiles, and the most memory. Leave the upscale node's input"
                " unconnected and the plan chooses for you: the whole image at once if it fits"
                " the card, else the largest tile that does; but where Upscale Video upscales"
                " each frame on its own (quality deghost, or a video of one frame), at most"
                f" {FRAME_ENCODE_TILE_MAX} px to encode and {FRAME_DECODE_TILE_MAX} px to decode,"
                " one frame alone having run fastest in medium tiles, the whole frame and the"
                " largest tiles measured slower." + _FROM_INT
            ),
            inputs=[
                io.Int.Input(
                    "tile_size",
                    default=plans.TILE_DEFAULT,
                    min=peaks.TILE_MIN,
                    max=peaks.TILE_MAX,
                    step=peaks.TILE_STEP,
                    display_name="tile size (px)",
                    tooltip="The side of a square tile, in pixels of the output:"
                    f" {peaks.TILE_MIN} to {peaks.TILE_MAX} in steps of {peaks.TILE_STEP}. Not"
                    " used when whole image at once is on.",
                ),
                io.Boolean.Input(
                    "whole_image",
                    default=False,
                    display_name="whole image at once",
                    tooltip="On: no tiles, the whole image in one pass; the tile size is not used.",
                ),
            ],
            outputs=[
                TileType.Output(
                    "tile",
                    display_name="tile",
                    tooltip="The tile, for an upscale node's encode tile or decode tile input.",
                )
            ],
        )

    @classmethod
    def validate_inputs(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, tile_size: int | None = None
    ) -> bool | str:
        return _queued(None if tile_size is None else plans.tile_size_problem(tile_size))

    @classmethod
    def execute(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, tile_size: int, whole_image: bool
    ) -> io.NodeOutput:
        _value(plans.tile_size_problem(tile_size))
        if not isinstance(whole_image, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            _value(f"whole image at once {whole_image!r}: must be on or off")
        return io.NodeOutput(plans.tile_pin(tile_size, whole_image))


class BlocksSwapped(io.ComfyNode):
    """The DiT's blocks swapped: the value of an upscale node's blocks swapped."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="seedvr2xBlocksSwapped",
            display_name="seedvr2x Blocks Swapped",
            category=SETTINGS_CATEGORY,
            description=(
                f"How many of the model's {peaks.BLOCKS} blocks wait in your computer's RAM and"
                " pass through the graphics card in turn, for seedvr2x's upscale nodes: connect it"
                " to their blocks swapped input. 0 keeps the whole model on the card, the fastest;"
                " each block swapped leaves the card more room, so that the model fits a smaller"
                " card, and slows the run. Leave the upscale node's input unconnected and the plan"
                " chooses the fewest that fit." + _FROM_INT
            ),
            inputs=[
                io.Int.Input(
                    "blocks",
                    default=plans.SWAP_DEFAULT,
                    min=0,
                    max=peaks.BLOCKS,
                    step=1,
                    display_name=plans.LABELS["swap_blocks"],
                    tooltip=f"From 0 (none: the whole model on the card) to {peaks.BLOCKS}.",
                )
            ],
            outputs=[
                SwapType.Output(
                    "blocks_swapped",
                    display_name=plans.LABELS["swap_blocks"],
                    tooltip="The blocks swapped, for an upscale node's blocks swapped input.",
                )
            ],
        )

    @classmethod
    def validate_inputs(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, blocks: int | None = None
    ) -> bool | str:
        return _queued(None if blocks is None else plans.blocks_problem(blocks))

    @classmethod
    def execute(cls, blocks: int) -> io.NodeOutput:  # pyright: ignore[reportIncompatibleMethodOverride]
        _value(plans.blocks_problem(blocks))
        return io.NodeOutput(blocks)


class WindowLength(io.ComfyNode):
    """A clip's window length: the value of Upscale Video's window length, set in frames on the
    model's grid and given in the planner's latents."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="seedvr2xWindowLength",
            display_name="seedvr2x Window Length",
            category=SETTINGS_CATEGORY,
            description=(
                "The longest stretch of a clip the model works on at once, in frames, for"
                " seedvr2x Upscale Video: connect it to its window length input. The model takes"
                " frames 4 at a time after the first, so a window is"
                f" {plans.WINDOW_FRAMES_MIN}, {plans.WINDOW_FRAMES_MIN + 4},"
                f" {plans.WINDOW_FRAMES_MIN + 8}... frames, up to {plans.WINDOW_FRAMES_MAX}. A"
                " longer window keeps more frames consistent with each other and takes more of"
                " the graphics card; a shorter one is lighter, and the clip is blended across"
                " more windows. Leave the input unconnected and the plan chooses the longest that"
                " fits the card." + _FROM_INT
            ),
            inputs=[
                io.Int.Input(
                    "frames",
                    default=plans.WINDOW_FRAMES_DEFAULT,
                    min=plans.WINDOW_FRAMES_MIN,
                    max=plans.WINDOW_FRAMES_MAX,
                    step=plans.WINDOW_FRAMES_STEP,
                    display_name="window length (frames)",
                    tooltip=f"{plans.WINDOW_FRAMES_MIN} to {plans.WINDOW_FRAMES_MAX} frames, in"
                    f" steps of {plans.WINDOW_FRAMES_STEP}.",
                )
            ],
            outputs=[
                WindowType.Output(
                    "window_length",
                    display_name=plans.LABELS["window"],
                    tooltip="The window length, for Upscale Video's window length input.",
                )
            ],
        )

    @classmethod
    def validate_inputs(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, frames: int | None = None
    ) -> bool | str:
        return _queued(None if frames is None else plans.window_frames_problem(frames))

    @classmethod
    def execute(cls, frames: int) -> io.NodeOutput:  # pyright: ignore[reportIncompatibleMethodOverride]
        _value(plans.window_frames_problem(frames))
        return io.NodeOutput(plans.window_latents(frames))


# ---- What ComfyUI loads --------------------------------------------------------------------------

NODES: tuple[type[io.ComfyNode], ...] = (
    Models,
    Cuts,
    UpscaleImage,
    UpscaleVideo,
    Tile,
    BlocksSwapped,
    WindowLength,
)


class Extension(ComfyExtension):
    """The nodes, as ComfyUI's loader asks for them (it awaits get_node_list and registers
    each class under its schema's node_id and display name)."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(NODES)


async def comfy_entrypoint() -> Extension:
    """What ComfyUI's loader looks for in a custom node's folder when it finds no
    NODE_CLASS_MAPPINGS (v0.44.0: V1 wins where both exist, so this module defines neither of
    V1's dictionaries)."""
    return Extension()
