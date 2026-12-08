"""What the library's bricks take of a pass: the tiles of a tiled VAE pass, the phase of the run
a unit is in, the shapes and cache the VAE is compiled with, and what the loaded models follow of
a job's plan (ModelPlan). The library's (DESIGN.md, Repository and apps). Nothing here imports
torch: the command line plans before it does."""

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

from seedvr2x.errors import JobError

# The tiles' overlap, in output pixels, fixed (DESIGN.md, Pipeline, per shot, step 3): the colour
# study's tiles after split and the recipes validated per card size ran at 64, and 512-px decode
# tiles at 1080p gained nothing at 128 (research/docs/vram.md, Tiling).
OVERLAP = 64

# The seed the VAE's encode is seeded with is the shot's or the picture's seed plus this: numz seeds
# Python's, NumPy's and torch's generators again before the encode, with the seed plus 1,000,000
# (numz src/core/generation_phases.py:329 at 4490bd1; nothing draws then). Here, not in sampling.py,
# which imports torch: the command line's job.py bounds a seed by it before torch is imported.
ENCODE_SEED_OFFSET = 1_000_000

# A phase of the run, each unit in one (Models.enter): a shot's encode, a window, a decode.
Phase = Literal["encode", "dit", "decode"]


@dataclass(frozen=True)
class Tiles:
    """A tiled VAE pass's tiles: squares of `size` output pixels a side, cut off at the picture's
    edges, each sharing `overlap` pixels with its neighbours. A tile that covers the whole padded
    frame is no tiling (DESIGN.md, Pipeline, per shot, step 3): the planner neither makes nor
    takes one (planner.covers)."""

    size: int
    overlap: int = OVERLAP


@dataclass(frozen=True)
class Shapes:
    """The shapes a compiled VAE is warmed with (planner.compile_shapes), each (rows, columns) in
    pixels of the padded frames, `padded` being their size (frames.padded_size): the encoder's
    input, one per distinct tile of the plan's encode (the whole frame untiled), and the decoder's
    output, likewise for the decode; `latents`, the shots' lengths the slices are warmed at, in
    latents, 1, 2 or planner.COMPILE_LATENTS (3), the shortest of each kind the job runs and the
    calibration's own (planner.COMPILE_CALIBRATED). The decoder's latent is warmed in one memory
    layout, the DiT's, at all of them (compiling.warm; the calibration's decodes take it in that
    layout too, calibration.calibrate)."""

    padded: tuple[int, int]  # the padded frame (frames.padded_size), (rows, columns)
    encode: tuple[tuple[int, int], ...]
    decode: tuple[tuple[int, int], ...]
    latents: tuple[int, ...]


@dataclass
class Compilation:
    """What model.load_models compiles the VAE with, once the plan has compile_vae
    (seedvr2x/compiling.py): the shapes to warm, the job's compile cache (a directory under the
    job's own, manifest.COMPILE_CACHE), and, set by the load, the seconds the compilation took
    in the run's own clock, 0.0 until then and where nothing is compiled."""

    shapes: Shapes
    cache: Path
    seconds: float = 0.0


@dataclass(frozen=True)
class ModelPlan:
    """What the loaded models follow (model.load_models, Models.enter): the DiT's swapped blocks,
    what of it stays on the GPU in each VAE phase, whether the VAE stays there in the DiT's phase,
    and whether the VAE is compiled. A video job's plan gives it (Plan.model_plan, below);
    the defaults are no plan's: nothing swapped, nothing sent away, nothing compiled."""

    swapped: int = 0  # the DiT's last blocks swapped, streamed through the two slots
    # What of the DiT is on the GPU during the VAE's encodes and decodes, the rest waiting in
    # its pinned copies (blockswap.Placement.enter). None: nothing moves, the DiT stays as its
    # own phase has it, slots included. 0: nothing of its parameters. A number, up to the blocks
    # that aren't swapped: that many of them, the first ones, with its parameters outside the
    # blocks, the slots freed.
    resident_encode: int | None = None
    resident_decode: int | None = None
    vae_in_dit: bool = True  # False: the VAE's weights leave the GPU for the DiT's phase
    # The VAE compiled (DESIGN.md, Memory planner, "torch.compile: the VAE, opt-in, in v0.1.0",
    # decided on 2026-10-24), its causal convolutions left out of the graph (compiling.py).
    compile_vae: bool = False


# The plan models are loaded with to hold every weight in its pinned host copy and none on the
# device (model.load_models), for the models kept between runs and placed per run
# (model.Models.place, release): every block of the DiT a part (nothing swapped, and no VAE phase
# keeping any block, resident_encode and resident_decode 0), its parameters outside the blocks a
# part (a VAE phase keeping nothing of the DiT), and the VAE a part (vae_in_dit False), which
# model._dit_parts and the VAE's load turn into one part each: 36 blocks and the others for the
# 7B, and the VAE. They pin what model.py's figures say: the 7B in fp16, 15.35 GiB (36 blocks of
# 0.4220 GiB and the parameters outside them, DESIGN.md, BlockSwap, rewritten; the block tests of
# tests/test_placement.py), and the VAE's 0.47 GiB, 15.81 GiB in all; less in int8 or GGUF
# (shot_plan._pinned). Not compiled: a VAE compiled is a load's matter (compile_vae).
HELD = ModelPlan(swapped=0, resident_encode=0, resident_decode=0, vae_in_dit=False)


# The keys of a plan's record that hold its frames' tiles (Plan.frame_tiles), the encode's then
# the decode's.
FRAME_TILES = ("frame_encode_tiles", "frame_decode_tiles")


@dataclass(frozen=True)
class FrameTiles:
    """The tiles of a frame alone's encode and decode, each None untiled (Plan.frame_tiles): a frame
    at `deghost` and, where the plan is a frame's, a packed shot of one frame, the shots of one
    frame of a job planned by one frame's figures where its place, its calibration's passes and its
    other shots are planned by the video slice's (DESIGN.md, Each frame on its own, "Its VAE plan, a
    frame's", decided on 2026-12-01; a frame's plan's calibration ran its passes over 5 and 13
    frames at tiles sized for one frame, 40.95 GiB for a 1080p decode on a 16 GB card, design's
    review of impl-fix-6, 2026-12-01)."""

    encode: Tiles | None
    decode: Tiles | None


@dataclass(frozen=True)
class Plan:
    """A job's plan. Its first part shapes the output, where a long shot's joins fall and where
    the picture is cut, and a resume takes it as recorded; the rest only says where the weights
    are and where a tiled shot's frames wait, which changes no bit, and a resume plans it again
    (DESIGN.md, Memory planner)."""

    # What shapes the output.
    window: int | None  # the cap on the DiT windows, in latents; None: each shot in one window
    encode_tiles: Tiles | None = None  # None: the encode in one pass, untiled
    decode_tiles: Tiles | None = None  # None: the decode streamed, untiled
    # What doesn't.
    swapped: int = 0  # the DiT's last blocks swapped, streamed through the two slots
    # What of the DiT is on the GPU during the VAE's encodes and decodes, the rest waiting in
    # its pinned copies (blockswap.Placement.enter). None: nothing moves, the DiT stays as its
    # own phase has it, slots included. 0: nothing of its parameters. A number, up to the blocks
    # that aren't swapped: that many of them, the first ones, with its parameters outside the
    # blocks, the slots freed.
    resident_encode: int | None = None
    resident_decode: int | None = None
    vae_in_dit: bool = True  # False: the VAE's weights leave the GPU for the DiT's phase
    # What a tiled shot's scratch may take of system memory, in bytes, a larger one going to its
    # file (scratch.Scratch): the planner's, from the host's memory (DESIGN.md, Memory planner,
    # Host RAM); 0 when no pass is tiled.
    scratch_allowance: int = 0
    # torch.compile (DESIGN.md, Memory planner, "torch.compile: the VAE, opt-in, in v0.1.0; the
    # DiT, not", decided on 2026-10-24): the VAE compiled with --compile, its causal
    # convolutions left out of the graph (seedvr2x/compiling.py), always as the user set it
    # (shot_plan.plan refuses a job it can't run compiled, decided on 2026-10-29). The DiT is never
    # compiled in v0.1.0:
    # compile_dit stays recorded, false. What the output's bits depend on, so a resume takes it
    # as recorded.
    compile_dit: bool = False
    compile_vae: bool = False
    # The plan's last rungs, for a clip that fits no other way (shot_plan.plan, DESIGN.md,
    # Allocator, Small cards, "The floor, last rungs"). The decoder's tail a frame at a time
    # (model.tail_frames): its frames differ from the plain decoder's at tiles of 512, 576 and
    # 960 px (measured 2026-11-06 at every side from 512 to 1152; the same in every run), so it
    # shapes the output and a resume takes it as recorded; the record holds the key only when it
    # is on, so that every other plan's record is as before.
    tail_frames: bool = field(default=False, repr=False)

    # What doesn't shape the output: the floor of the reserve left beyond a VAE pass's peak
    # (peaks.reserve's vae_floor), in bytes, lowered to peaks.VAE_ROOM_LEAST by the last rung; None,
    # the rule's own. Recorded under `memory` only when set, planned again on a resume.
    vae_floor: int | None = field(default=None, repr=False)

    # What shapes the output of a job's shots of one frame (FrameTiles): the tiles a frame alone
    # takes, of at most 1280 px to encode and 832 px to decode, the largest that fit each VAE phase
    # by one frame's figures beside the place the plan's own tiles (encode_tiles, decode_tiles) were
    # planned with, never smaller than the plan's own where those are within that cap, the plan's
    # own where none fits (shot_plan._alone_pass, decided on 2026-12-04), the plan's own being those
    # the calibration's passes over 5 and 13 frames and, where the plan isn't a frame's, the packed
    # shots take; a pinned tile is the frames' too. None: a frame alone takes the plan's own, in a
    # job without a shot of one frame, compiled (a compiled pass of one frame is not measured), or
    # begun before the frames' tiles (2026-12-01), whose record holds one pair. A resume takes them
    # as recorded; the record holds their keys only when they are set, so that every other plan's
    # record is as before.
    frame_tiles: FrameTiles | None = field(default=None, repr=False)

    @property
    def frame_encode_tiles(self) -> Tiles | None:
        """The tiles a frame alone's encode takes: the frames' (frame_tiles), else the plan's."""
        return self.encode_tiles if self.frame_tiles is None else self.frame_tiles.encode

    @property
    def frame_decode_tiles(self) -> Tiles | None:
        """The tiles a frame alone's decode takes: the frames' (frame_tiles), else the plan's."""
        return self.decode_tiles if self.frame_tiles is None else self.frame_tiles.decode

    def __repr__(self) -> str:
        """The dataclass's own repr, but for the two rungs and the frames' tiles, shown only when
        set: every plan without them prints as it did before them (the plan matrix compares the
        texts)."""
        shown = [
            f"{each.name}={getattr(self, each.name)!r}"
            for each in fields(self)
            if each.repr or getattr(self, each.name) != each.default
        ]
        return f"{type(self).__qualname__}({', '.join(shown)})"

    @property
    def model_plan(self) -> ModelPlan:
        """What the loaded models follow of this plan (model.load_models)."""
        return ModelPlan(
            swapped=self.swapped,
            resident_encode=self.resident_encode,
            resident_decode=self.resident_decode,
            vae_in_dit=self.vae_in_dit,
            compile_vae=self.compile_vae,
        )

    @classmethod
    def recorded(cls, record: Any) -> "Plan":
        """The plan a manifest records (record), as a resume takes it: what shapes the output
        alone, the cap, the tiles and the compile flags. Where the weights were isn't read, nor
        the scratch's allowance: a resume plans them again, from the memory free that day
        (DESIGN.md, Memory planner, A plan shapes the output a little). Refused (JobError) when
        the record isn't a plan's."""

        def tiles(name: str) -> Tiles | None:
            entry: Any = fields.get(name)
            if entry is None:
                return None
            if isinstance(entry, dict):
                sides = cast(dict[str, Any], entry)
                size: Any = sides.get("size")
                overlap: Any = sides.get("overlap")
                if _whole(size) and _whole(overlap) and 0 <= overlap < size:
                    return Tiles(size, overlap)
            raise JobError(f"not a plan as seedvr2x records one: its {name}, {entry!r}")

        if not isinstance(record, dict):
            raise JobError(f"not a plan as seedvr2x records one: {record!r}")
        fields = cast(dict[str, Any], record)
        window: Any = fields.get("window")
        if window is not None and not (_whole(window) and window >= 1):
            raise JobError(f"not a plan as seedvr2x records one: its window, {window!r}")
        flags: list[bool] = []
        for name in ("compile_dit", "compile_vae"):
            flag: Any = fields.get(name)
            if not isinstance(flag, bool):
                raise JobError(f"not a plan as seedvr2x records one: its {name}, {flag!r}")
            flags.append(flag)
        # Absent from a record made before the rung, or without it: off.
        tail: Any = fields.get("tail_frames", False)
        if not isinstance(tail, bool):
            raise JobError(f"not a plan as seedvr2x records one: its tail_frames, {tail!r}")
        # Both keys, or neither: a record made before them, or of a plan without them.
        alone = [name for name in FRAME_TILES if name in fields]
        if alone and len(alone) < len(FRAME_TILES):
            raise JobError(
                f"not a plan as seedvr2x records one: its {alone[0]} without"
                f" {next(name for name in FRAME_TILES if name not in fields)}"
            )
        frame_tiles = FrameTiles(*(tiles(name) for name in FRAME_TILES)) if alone else None
        return cls(
            window,
            tiles("encode_tiles"),
            tiles("decode_tiles"),
            compile_dit=flags[0],
            compile_vae=flags[1],
            tail_frames=tail,
            frame_tiles=frame_tiles,
        )

    def record(self) -> dict[str, Any]:
        """The plan as the manifest records it: what shapes the output, compared on a resume as
        the layout is, and under `memory` what doesn't, for information (resume.UNCOMPARED)."""

        def tiles(tiles: Tiles | None) -> dict[str, int] | None:
            return None if tiles is None else {"size": tiles.size, "overlap": tiles.overlap}

        record: dict[str, Any] = {
            "window": self.window,
            "encode_tiles": tiles(self.encode_tiles),
            "decode_tiles": tiles(self.decode_tiles),
            "compile_dit": self.compile_dit,
            "compile_vae": self.compile_vae,
            "memory": {
                "swapped_blocks": self.swapped,
                "resident_encode": self.resident_encode,
                "resident_decode": self.resident_decode,
                "vae_in_dit": self.vae_in_dit,
                "scratch_allowance": self.scratch_allowance,
            },
        }
        # Only the plans that took a rung hold its key: every other plan's record is as it was.
        if self.tail_frames:
            record["tail_frames"] = True
        # Likewise the frames' tiles: only a plan with a shot of one frame holds them.
        if self.frame_tiles is not None:
            record["frame_encode_tiles"] = tiles(self.frame_tiles.encode)
            record["frame_decode_tiles"] = tiles(self.frame_tiles.decode)
        if self.vae_floor is not None:
            record["memory"]["vae_floor"] = self.vae_floor
        return record


def _whole(value: Any) -> TypeGuard[int]:
    """Whether a value read from a record is a whole number: an int, and no bool."""
    return isinstance(value, int) and not isinstance(value, bool)
