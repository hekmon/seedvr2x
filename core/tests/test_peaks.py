"""The bricks' peaks (peaks.py; DESIGN.md, Memory planner, Per-phase peaks): the DiT's peak
against the measurements it was fitted on, every expected figure copied from
research/docs/planner-limits.md, research/docs/vram.md or DESIGN.md, the table named, or measured
on seedvr2x with milestone 3 (2026-10-11), said so; where the weights are and what they take
against seedvr2x/blockswap.py's own rules; the tiles' measured peaks, and what a tile nobody
measured takes. On the CPU, no weights: the models are built on the meta device where their
shapes are counted."""

import pytest
from library_fixtures import LEAN_WINDOWS

from seedvr2x import memory, peaks, tilegrid, weights
from seedvr2x.frames import output_size, padded_size
from seedvr2x.passes import Tiles
from seedvr2x.peaks import GIB

# A 1080p target (tests/test_shot_plan.py has it with the 4K one).
HD = (1080, 1920)

# numz's padded sizes, multiples of 16 (planner-limits.md's tables), and seedvr2x's own
# (frames.padded_size; DESIGN.md, Memory planner: 1,104 rows at 1080p, 2,192 at 4K).
NUMZ_1080, NUMZ_4K = (1088, 1920), (2160, 3840)
OURS_1080, OURS_4K = (1104, 1920), (2192, 3840)


# planner-limits.md, "The DiT's memory: tokens plus windows", its 26 passing points: the padded
# size, L, and the columns Tokens, Windows and Peak (GiB).
DIT_POINTS = [
    (NUMZ_1080, 1, 8_160, 30, 16.94),
    (NUMZ_1080, 2, 16_320, 60, 18.01),
    (NUMZ_1080, 3, 24_480, 90, 19.08),
    (NUMZ_1080, 6, 48_960, 120, 22.13),
    (NUMZ_1080, 12, 97_920, 150, 28.15),
    (NUMZ_1080, 21, 171_360, 120, 36.97),
    (NUMZ_1080, 30, 244_800, 150, 45.96),
    (NUMZ_1080, 40, 326_400, 180, 55.93),
    (NUMZ_1080, 50, 408_000, 210, 65.91),
    (NUMZ_1080, 60, 489_600, 240, 75.88),
    (NUMZ_1080, 70, 571_200, 300, 85.94),
    (NUMZ_1080, 75, 612_000, 300, 90.89),
    (NUMZ_1080, 77, 628_320, 330, 92.95),
    (NUMZ_1080, 78, 636_480, 330, 93.94),
    (NUMZ_4K, 1, 32_400, 100, 20.07),
    (NUMZ_4K, 2, 64_800, 200, 24.26),
    (NUMZ_4K, 3, 97_200, 300, 28.46),
    (NUMZ_4K, 4, 129_600, 400, 32.65),
    (NUMZ_4K, 6, 194_400, 400, 40.51),
    (NUMZ_4K, 8, 259_200, 500, 48.64),
    (NUMZ_4K, 10, 324_000, 400, 56.23),
    (NUMZ_4K, 12, 388_800, 500, 64.35),
    (NUMZ_4K, 14, 453_600, 400, 71.94),
    (NUMZ_4K, 16, 518_400, 500, 80.07),
    (NUMZ_4K, 18, 583_200, 500, 87.93),
    (NUMZ_4K, 19, 615_600, 500, 91.86),
]


def gib(count: float) -> float:
    return count / GIB


# DIT_BUFFERS before 2026-11-07, 0.058 GiB, measured after windows of 1 latent (milestone 3): the
# RoPE tables of the windows before a VAE pass were in it, which a run held then and no VAE phase
# holds since they are cleared where the DiT's work ends (DIT_BUFFERS, the census's rest). A
# test that holds a run measured before is held with it; a figure computed before moves by
# BUFFERS_MOVED.
BUFFERS_THEN = round(0.058 * GIB)
BUFFERS_MOVED = BUFFERS_THEN - peaks.DIT_BUFFERS


@pytest.mark.parametrize(("padded", "latents", "tokens", "windows", "peak"), DIT_POINTS)
def test_dit_tokens_and_windows(
    padded: tuple[int, int], latents: int, tokens: int, windows: int, peak: float
) -> None:
    # The table's tokens and windows exactly. Its peaks are the plain attention's (numz's), which
    # the lean attention seedvr2x ships replaced: the shipped fit is held to its own measures in
    # test_dit_fit below.
    assert peaks.tokens(padded, latents) == tokens
    assert peaks.attention_windows(padded, latents) == windows


# The padded size of LEAN_WINDOWS' rows.
LEAN_PADDED = {1104: OURS_1080, 2192: OURS_4K}


@pytest.mark.parametrize(
    ("rows", "latents", "swapped", "vae_on_gpu", "peak"),
    LEAN_WINDOWS,
    ids=[f"{r}-{n}-{s}" for r, n, s, _, _ in LEAN_WINDOWS],
)
def test_dit_fit(rows: int, latents: int, swapped: int, vae_on_gpu: bool, peak: int) -> None:
    # The lean attention's 19 measured windows (hold_probe.py, 2026-11-06; the fixture's table):
    # the prediction is at or over each measure, and near it. The margin is the constant of
    # DIT_ATTENTION that bounds every point, 0.081 GiB, less each point's own distance from the
    # line: 0.0012 GiB at the 1-latent 1080p window (whose peak is elsewhere in the step) and
    # 0.0738 to 0.0746 at the others. FlashAttention 2 and SDPA gave the same peaks, so one fit
    # served both and SDPA, the one kernel left, keeps it (the plain attention's SDPA fit was
    # 4.69% higher a token and 0.141 GiB).
    predicted = peaks.dit_peak(LEAN_PADDED[rows], latents, swapped, vae_in_dit=vae_on_gpu)
    margin = gib(predicted - peak)
    assert margin >= 0
    if (rows, latents) == (1104, 1):
        assert margin == pytest.approx(0.0012, abs=5e-5)
    else:
        assert 0.0738 <= margin <= 0.0746


def test_dit_fit_furthest() -> None:
    margins = [
        gib(peaks.dit_peak(LEAN_PADDED[rows], latents, swapped, vae_in_dit=vae) - peak)
        for rows, latents, swapped, vae, peak in LEAN_WINDOWS
    ]
    assert min(margins) == pytest.approx(0.0012, abs=5e-5)
    assert max(margins) == pytest.approx(0.0745, abs=5e-5)


def test_the_fit_is_one_constant_and_the_attention_is_not_a_choice() -> None:
    # Before the lean attention SDPA's DiT peaked higher (4.69% a token and 0.141 GiB); the
    # measured peaks of FlashAttention 2 and SDPA were equal, and SDPA, the one kernel, has the
    # fit: one constant, in bytes.
    assert peaks.DIT_ATTENTION == round(0.081 * GIB)
    assert not hasattr(peaks, "FLASH_ATTN_2") and not hasattr(peaks, "SDPA")
    with pytest.raises(TypeError):
        peaks.dit_peak(OURS_1080, 12, 0, attention="sdpa")  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize(
    ("padded", "latents", "layouts"),
    [
        # planner-limits.md, "The DiT's attention windows", Windows (regular / shifted).
        (NUMZ_1080, 1, (25, 30)),
        (NUMZ_1080, 3, (75, 90)),
        (NUMZ_1080, 6, (75, 120)),
        (NUMZ_1080, 12, (100, 150)),
        (NUMZ_1080, 21, (100, 120)),
        (NUMZ_1080, 30, (100, 150)),
        (NUMZ_1080, 50, (175, 210)),
        (NUMZ_1080, 70, (225, 300)),
        (NUMZ_1080, 78, (250, 330)),
        (NUMZ_4K, 1, (81, 100)),
        (NUMZ_4K, 2, (162, 200)),
        (NUMZ_4K, 4, (324, 400)),
        (NUMZ_4K, 6, (243, 400)),
        (NUMZ_4K, 8, (324, 500)),
        # Its last row, 10 to 20 latents: 324 regular, 400 to 500 shifted.
        (NUMZ_4K, 10, (324, 400)),
        (NUMZ_4K, 12, (324, 500)),
        (NUMZ_4K, 14, (324, 400)),
        (NUMZ_4K, 16, (324, 500)),
        (NUMZ_4K, 18, (324, 500)),
        (NUMZ_4K, 19, (324, 500)),
        (NUMZ_4K, 20, (324, 500)),
    ],
)
def test_attention_layouts(padded: tuple[int, int], latents: int, layouts: tuple[int, int]) -> None:
    assert peaks.attention_layouts(padded, latents) == layouts
    assert peaks.attention_windows(padded, latents) == max(layouts)


def test_dit_swapped_and_vae_away() -> None:
    # A swapped block takes its 0.42 GiB off the peak, but for the two in the slots, and the VAE
    # sent away its 0.47 (DESIGN.md, Memory planner, Per-phase peaks).
    whole = peaks.dit_peak(OURS_1080, 12)
    assert peaks.dit_peak(OURS_1080, 12, 1) == peaks.dit_peak(OURS_1080, 12, 2) == whole
    assert whole - peaks.dit_peak(OURS_1080, 12, 3) == peaks.BLOCK
    assert whole - peaks.dit_peak(OURS_1080, 12, 36) == 34 * peaks.BLOCK
    away = peaks.dit_peak(OURS_1080, 12, vae_in_dit=False)
    assert whole - away == peaks.VAE_WEIGHTS
    for swapped in (-1, 37):
        with pytest.raises(ValueError, match="blocks swapped of the DiT's 36"):
            peaks.dit_peak(OURS_1080, 12, swapped)
    # Measured on the lean code (hold_probe.py, 2026-11-06), one window of 1 latent at 1080p:
    # 17_677_632_986 bytes with no block swapped and 2_271_102_426 with 36
    # (LEAN_WINDOWS). The 34 blocks beyond the two slots take their bytes off, to 0.001 GiB, as
    # the model has it, and the prediction is 0.0012 GiB over the measure at both counts. (The
    # plain code's, milestone 3, 2026-10-11: 17.016 GiB with none swapped, 16.595 with 3, 12.796
    # with 12 and 2.668 with 36.)
    measured = {
        swapped: peak for rows, n, swapped, _, peak in LEAN_WINDOWS if (rows, n) == (1104, 1)
    }
    assert set(measured) == {0, 36}
    saved = 34 * peaks.BLOCK
    assert abs(gib(measured[0] - measured[36] - saved)) <= 0.0015
    assert peaks.dit_peak(OURS_1080, 1) - peaks.dit_peak(OURS_1080, 1, 36) == saved
    for swapped, peak in measured.items():
        over = gib(peaks.dit_peak(OURS_1080, 1, swapped) - peak)
        assert over == pytest.approx(0.0012, abs=5e-5)


def test_dit_on_gpu() -> None:
    # What of the DiT a VAE phase finds on the GPU, as blockswap.Placement.enter leaves it there
    # (milestone 3): its buffers always, the RoPE tables cleared before it (peaks.DIT_BUFFERS);
    # with None, nothing moving, its other
    # parameters, the blocks that aren't swapped and the slots; with 0, nothing more; with a
    # number, that many blocks and the other parameters, the slots freed.
    block, other, never = peaks.BLOCK, peaks.DIT_OTHER, peaks.DIT_BUFFERS
    assert peaks.dit_on_gpu(None, 0) == never + other + 36 * block
    # All of the loaded models but the VAE's weights, as the DiT's fit has them: 0.0011 GiB under
    # (0.0013 over while the buffers held a 1-latent window's tables, 2.6 MB, which come with a
    # window: the fit holds them).
    loaded = peaks.DIT_LOADED - peaks.VAE_WEIGHTS
    assert gib(peaks.dit_on_gpu(None, 0) - loaded) == pytest.approx(-0.0011, abs=5e-5)
    assert peaks.dit_on_gpu(0, 0) == never
    assert peaks.dit_on_gpu(12, 0) == never + other + 12 * block
    assert peaks.dit_on_gpu(36, 0) == peaks.dit_on_gpu(None, 0)
    # One and two swapped blocks sit in their slots while nothing moves: nothing saved. A phase
    # entered with a number frees the slots, and with 0 the other parameters too, whatever is
    # swapped.
    assert peaks.dit_on_gpu(None, 1) == peaks.dit_on_gpu(None, 2) == peaks.dit_on_gpu(None, 0)
    assert peaks.dit_on_gpu(0, 1) == peaks.dit_on_gpu(0, 2) == peaks.dit_on_gpu(0, 36) == never
    assert peaks.dit_on_gpu(10, 2) == never + other + 10 * block
    assert peaks.dit_on_gpu(34, 2) == peaks.dit_on_gpu(None, 2) - 2 * block
    assert peaks.dit_on_gpu(None, 36) == never + other + 2 * block
    assert peaks.dit_on_gpu(None, 20) == never + other + 18 * block
    assert peaks.dit_on_gpu(16, 20) == never + other + 16 * block
    assert peaks.dit_on_gpu(4, 20) == never + other + 4 * block
    for resident, swapped in ((1, 36), (17, 20), (-1, 0), (0, 37), (None, 37)):
        with pytest.raises(ValueError, match="of the DiT's 36"):
            peaks.dit_on_gpu(resident, swapped)


def test_dit_on_gpu_is_the_placements() -> None:
    # blockswap.Placement's own count of the DiT's parameters on the device in a phase
    # (device_bytes), on a model of 36 blocks of 512 bytes and 1,024 of other parameters, its
    # host copies plain memory: dit_on_gpu's three cases, block for block, for every count of
    # swapped blocks and every phase's residency the loader accepts.
    import torch

    from seedvr2x import blockswap

    class Host(blockswap.Cuda):
        def host(self, size: int) -> blockswap.HostCopy:
            return blockswap.HostCopy(size, pin=False)

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(256, dtype=torch.float16))

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vid_in = torch.nn.Parameter(torch.zeros(512, dtype=torch.float16))
            self.blocks = torch.nn.ModuleList(Block() for _ in range(peaks.BLOCKS))

    block, other = 512, 1024
    device = torch.device("cpu")
    for swapped in (0, 1, 2, 3, 20, 35, 36):
        fixed = peaks.BLOCKS - swapped
        model = Model().requires_grad_(False)
        parts = blockswap.host(model, blockswap.dit_parts(peaks.BLOCKS, 0, True), Host(device))
        placement = blockswap.Placement(model, device, swapped, parts=parts, backend=Host(device))
        for resident in (None, *sorted({0, 1, fixed // 2, fixed} & set(range(fixed + 1)))):
            ours = peaks.dit_on_gpu(resident, swapped) - peaks.DIT_BUFFERS
            blocks, others = divmod(ours, peaks.BLOCK)
            assert others in (0, peaks.DIT_OTHER)
            theirs = placement.device_bytes(resident)
            assert theirs == blocks * block + (other if others else 0), (swapped, resident)
        with pytest.raises(ValueError, match="blocks to keep"):
            placement.device_bytes(fixed + 1)


def test_the_int8_dit_s_figures() -> None:
    # The DiT in seedvr2x's int8 files: its weights by its headers (weights.DIT_7B_INT8), 0.2113
    # GiB a block where fp16's take 0.4220, its other parameters fp16's; loaded, the fp16 fit's
    # constant with its weights' bytes exchanged for these, 8.285 GiB for 15.871.
    int8, fp16 = peaks.INT8, peaks.FP16
    assert peaks.block_bytes(fp16) == peaks.BLOCK == 453_133_312
    assert peaks.block_bytes(int8) == 226_862_080
    assert f"{gib(peaks.block_bytes(int8)):.4f}" == "0.2113"
    assert peaks.other_bytes(int8) == peaks.other_bytes(fp16) == peaks.DIT_OTHER
    assert peaks.loaded(fp16) == peaks.DIT_LOADED
    saved = 36 * (453_133_312 - 226_862_080)
    assert peaks.loaded(int8) == peaks.DIT_LOADED - saved
    assert f"{gib(peaks.loaded(int8)):.3f}" == "8.285" and f"{gib(saved):.3f}" == "7.586"
    # Its window's peak: fp16's with those weights, and the W8A8 path's buffers (peaks.INT8_*, on
    # the side of too much where measured): the same tokens and windows.
    for padded, latents in ((OURS_1080, 1), (OURS_1080, 20), (OURS_4K, 7)):
        plain = peaks.dit_peak(padded, latents)
        quantised = peaks.dit_peak(padded, latents, dit_model=int8)
        assert quantised == plain - saved + peaks.INT8_BUFFERS
    # A swapped block takes its own bytes off, but for the two in the slots; the VAE away its.
    whole = peaks.dit_peak(OURS_1080, 12, dit_model=int8)
    assert peaks.dit_peak(OURS_1080, 12, 2, dit_model=int8) == whole
    assert whole - peaks.dit_peak(OURS_1080, 12, 36, dit_model=int8) == 34 * 226_862_080
    assert whole - peaks.dit_peak(OURS_1080, 12, vae_in_dit=False, dit_model=int8) == (
        peaks.VAE_WEIGHTS
    )
    least = peaks.dit_least(OURS_1080, 12, 5, True, int8)
    assert least <= peaks.dit_peak(OURS_1080, 12, 5, dit_model=int8)
    # What of it a VAE phase finds on the GPU, by its blocks' bytes; and the passes over it.
    never, other, block = peaks.DIT_BUFFERS, peaks.DIT_OTHER, 226_862_080
    assert peaks.dit_on_gpu(None, 0, int8) == never + other + 36 * block
    assert peaks.dit_on_gpu(None, 20, int8) == never + other + 18 * block
    assert peaks.dit_on_gpu(10, 2, int8) == never + other + 10 * block
    assert peaks.dit_on_gpu(0, 0, int8) == never
    for resident in (None, 0, 12):
        apart = peaks.dit_on_gpu(resident, 0) - peaks.dit_on_gpu(resident, 0, int8)
        tiles = Tiles(1024)
        assert peaks.encode_peak(OURS_1080, tiles, resident) - apart == peaks.encode_peak(
            OURS_1080, tiles, resident, dit_model=int8
        )
        assert peaks.decode_peak(OURS_1080, HD, tiles, resident) - apart == peaks.decode_peak(
            OURS_1080, HD, tiles, resident, dit_model=int8
        )
    # Another architecture has no figures here.
    for call in (
        lambda: peaks.dit_peak(OURS_1080, 1, dit_model=weights.DIT_3B),
        lambda: peaks.dit_on_gpu(None, 0, weights.VAE),
    ):
        with pytest.raises(ValueError, match="the DiT's figures are for"):
            call()


def test_the_gguf_dit_s_figures() -> None:
    # The DiT in seedvr2x's dynamic GGUF files: its weights by their headers (weights.DIT_7B_DYN
    # and the sharp one), a type per matrix, so a block's bytes its own (113,689,600 to
    # 129,909,760 in the regular 7B's), its other parameters fp16's; loaded, the fp16 fit's
    # constant with its weights' bytes exchanged for these, 4.95 GiB for 15.871. Its window's
    # peak: fp16's with those weights and GGUF_BUFFERS (measured).
    fp16 = peaks.FP16
    assert peaks.DITS == (fp16, peaks.INT8, peaks.GGUF_7B, peaks.GGUF_7B_SHARP)
    for gguf, blocks_gib, weights_gib in (
        (peaks.GGUF_7B, "4.2753", "4.430"),
        (peaks.GGUF_7B_SHARP, "4.2754", "4.430"),
    ):
        sizes = peaks.block_sizes(gguf)
        assert len(sizes) == 36 and len(set(sizes)) > 1 and sizes == gguf.blocks
        assert peaks.block_bytes(gguf) == max(sizes) == 129_909_760
        assert peaks.other_bytes(gguf) == peaks.DIT_OTHER
        assert f"{gib(sum(sizes)):.4f}" == blocks_gib
        assert f"{gib(peaks.weights_bytes(gguf)):.3f}" == weights_gib
        saved = peaks.weights_bytes(fp16) - peaks.weights_bytes(gguf)
        assert peaks.loaded(gguf) == peaks.DIT_LOADED - saved
        assert f"{gib(peaks.loaded(gguf)):.2f}" == "4.95"
        for padded, latents in ((OURS_1080, 1), (OURS_1080, 20), (OURS_4K, 7)):
            plain = peaks.dit_peak(padded, latents)
            held = peaks.dit_peak(padded, latents, dit_model=gguf)
            assert held == plain - saved + peaks.GGUF_BUFFERS
        assert peaks.GGUF_MATRIX == 3072 * 12288 * 2
        assert peaks.GGUF_BUFFERS == peaks.GGUF_MATRIX + 24_576 == 75_522_048
        # The VAE away takes its weights off, as in every format.
        whole = peaks.dit_peak(OURS_1080, 12, dit_model=gguf)
        assert whole - peaks.dit_peak(OURS_1080, 12, vae_in_dit=False, dit_model=gguf) == (
            peaks.VAE_WEIGHTS
        )
        least = peaks.dit_least(OURS_1080, 12, 5, True, gguf)
        assert least <= peaks.dit_peak(OURS_1080, 12, 5, dit_model=gguf)
        # Swapped blocks are the last ones, the slots each the largest of them (the placement's
        # block_bytes): the peak falls by their own bytes less the slots'.
        for swapped in range(37):
            last = sizes[len(sizes) - swapped :]
            slot = max(last, default=0)
            assert peaks.slot_bytes(gguf, swapped) == slot
            assert peaks.leaving_blocks(gguf, swapped) == last
            taken = sum(last) - min(swapped, 2) * slot
            assert peaks.swapped_saving(gguf, swapped) == taken
            assert whole - peaks.dit_peak(OURS_1080, 12, swapped, dit_model=gguf) == taken
        # Unequal blocks: one swapped block saves nothing, two a little less than nothing (two
        # slots of the larger), three their own bytes less two slots of the largest.
        assert peaks.swapped_saving(gguf, 1) == 0
        assert peaks.swapped_saving(gguf, 2) == sizes[-1] + sizes[-2] - 2 * sizes[-2] < 0
        assert peaks.swapped_saving(gguf, 3) == sum(sizes[-3:]) - 2 * sizes[-3] > 0
        assert peaks.swapped_saving(gguf, 36) == sum(sizes) - 2 * max(sizes)
    # Another architecture has no figures here.
    with pytest.raises(ValueError, match=r"the DiT's figures are for.*dynamic GGUF"):
        peaks.block_sizes(weights.DIT_3B)


def test_fp16_and_int8_blocks_are_alike_so_nothing_of_their_figures_moves() -> None:
    # block_bytes was blocks[0]: now the largest, the same figure where blocks are alike; the
    # slots' saving the old term, block x (swapped beyond the slots), for every count; and what a
    # VAE phase finds on the GPU the old three cases. The unequal-blocks arithmetic reduces to
    # these exactly (integers).
    for dit in (peaks.FP16, peaks.INT8):
        block, sizes = dit.blocks[0], peaks.block_sizes(dit)
        assert set(sizes) == {block} and peaks.block_bytes(dit) == block
        for swapped in range(37):
            assert peaks.swapped_saving(dit, swapped) == block * max(0, swapped - peaks.SLOTS)
            assert peaks.slot_bytes(dit, swapped) == (block if swapped else 0)
            assert peaks.leaving_blocks(dit, swapped) == (block,) * swapped
            fixed = 36 - swapped
            assert peaks.dit_on_gpu(None, swapped, dit) == (
                peaks.DIT_BUFFERS + peaks.DIT_OTHER + block * (fixed + min(swapped, 2))
            )
            for resident in sorted({0, 1, fixed // 2, fixed} & set(range(fixed + 1))):
                want = peaks.DIT_BUFFERS + (
                    0 if resident == 0 else peaks.DIT_OTHER + block * resident
                )
                assert peaks.dit_on_gpu(resident, swapped, dit) == want


def test_dit_on_gpu_with_unequal_blocks_is_the_placements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # blockswap.Placement's own count (device_bytes) on a DiT of 36 blocks of unequal sizes, as a
    # dynamic GGUF file's are (a type per matrix): the kept blocks each its own size, the slots
    # the largest swapped block's, for every count of swapped blocks and every residency the
    # loader accepts. The architecture is the GGUF 7B's with sizes small enough to build, made
    # one of the DiT's formats for the test.
    import dataclasses

    import torch

    from seedvr2x import blockswap

    class Host(blockswap.Cuda):
        def host(self, size: int) -> blockswap.HostCopy:
            return blockswap.HostCopy(size, pin=False)

    sizes = tuple(512 * (1 + (index * 7) % 5) for index in range(peaks.BLOCKS))
    assert len(set(sizes)) == 5
    small = dataclasses.replace(peaks.GGUF_7B, blocks=sizes, other=1024)
    monkeypatch.setattr(peaks, "DITS", (*peaks.DITS, small))

    class Block(torch.nn.Module):
        def __init__(self, size: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros(size, dtype=torch.uint8), requires_grad=False
            )

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vid_in = torch.nn.Parameter(
                torch.zeros(1024, dtype=torch.uint8), requires_grad=False
            )
            self.blocks = torch.nn.ModuleList(Block(size) for size in sizes)

    device = torch.device("cpu")
    for swapped in (0, 1, 2, 3, 20, 35, 36):
        fixed = peaks.BLOCKS - swapped
        model = Model().requires_grad_(False)
        parts = blockswap.host(model, blockswap.dit_parts(peaks.BLOCKS, 0, True), Host(device))
        placement = blockswap.Placement(model, device, swapped, parts=parts, backend=Host(device))
        assert placement.block_bytes == peaks.slot_bytes(small, swapped)
        for resident in (None, *sorted({0, 1, fixed // 2, fixed} & set(range(fixed + 1)))):
            ours = peaks.dit_on_gpu(resident, swapped, small) - peaks.DIT_BUFFERS
            assert ours == placement.device_bytes(resident), (swapped, resident)


def largest(padded: tuple[int, int], tiles: Tiles) -> tuple[int, int]:
    """(rows, columns), in pixels, of the largest tile of a tiled pass over padded frames: the
    first of the shapes the planner counts a pass by."""
    return peaks.tile_shapes(padded, tiles)[0]  # pyright: ignore[reportPrivateUsage]


def test_grid_and_largest_tile() -> None:
    # The grid the plan's lines say and the tile a pass's peak follows are the tiled passes' own
    # (seedvr2x/tilegrid.py, which tests/test_tilegrid.py and tests/test_tiling.py hold to
    # numz's). planner-limits.md, "Tiled VAE at 4K", Tiles (rows x columns), overlap 128: 1024 px
    # 3 x 5, 1536 px 2 x 3, 2048 px 2 x 2; vram.md, Tiling: 60 tiles of 512 px and 24 of 768 at
    # overlap 128, 12 of 1024 at overlap 64, 15 at 128 and at 256.
    grid = peaks.grid_shapes  # pyright: ignore[reportPrivateUsage]
    assert grid(NUMZ_4K, Tiles(1024, 128)) == (3, 5)
    assert grid(NUMZ_4K, Tiles(1536, 128)) == (2, 3)
    assert grid(NUMZ_4K, Tiles(2048, 128)) == (2, 2)
    assert grid(NUMZ_4K, Tiles(512, 128)) == (6, 10)
    assert grid(NUMZ_4K, Tiles(768, 128)) == (4, 6)
    assert grid(NUMZ_4K, Tiles(1024, 64)) == (3, 4)
    assert grid(NUMZ_4K, Tiles(1024, 256)) == (3, 5)
    # A side the tile covers takes one tile; seedvr2x's 1080p under 1024-px tiles keeps numz's
    # sliver row (DESIGN.md, Pipeline, per shot, step 3: 144 px at 1080p).
    assert grid(OURS_1080, Tiles(1280)) == (1, 2)
    assert grid(OURS_1080, Tiles(1024)) == (2, 2)
    assert grid(OURS_1080, Tiles(1920)) == grid(OURS_1080, Tiles(4096)) == (1, 1)
    assert grid(OURS_4K, Tiles(1024)) == (3, 4)
    # The largest tile, cut off at the picture's edges (DESIGN.md, Memory planner: "a 1280-px
    # tile at 1080p is 1104x1280"), rows by columns: an upright 1080p cuts its columns off.
    assert largest(OURS_1080, Tiles(1280)) == (1104, 1280)
    assert largest(OURS_1080, Tiles(1024)) == largest(NUMZ_4K, Tiles(1024, 128)) == (1024, 1024)
    assert largest(NUMZ_4K, Tiles(2048)) == (2048, 2048)
    assert largest(padded_size((1920, 1080)), Tiles(1280)) == (1280, 1104)
    assert not peaks.covers(OURS_1080, Tiles(1856)) and peaks.covers(OURS_1080, Tiles(1920))


def vae_fits(padded: tuple[int, int], tiles: Tiles | None) -> tuple[float, float]:
    """The encode's and the decode's fits, GiB above what is on the GPU before the call: the
    peaks less the VAE's weights and what of the DiT never moves, the DiT away, as the tables
    give them, measured on numz: the encode's without what seedvr2x's holds over its fit
    (peaks.ENCODE_EXTRA)."""
    before = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    encode = peaks.encode_peak(padded, tiles, resident=0) - before - peaks.ENCODE_EXTRA
    decode = peaks.decode_peak(padded, output_size(padded), tiles, resident=0) - before
    return gib(encode), gib(decode)


def tile_fits(size: int, area: float) -> tuple[float, float]:
    """The tiled fits of the encode and of the decode for a tile of `size` px a side and `area`
    megapixels, in GiB: the refit from 1024 px, vram.md's below (DESIGN.md, Memory planner,
    Per-phase peaks)."""
    if size >= 1024:
        return 1.36 + 8.66 * area, 0.44 + 16.29 * area
    return 1.7 + 8.4 * area, 1.6 + 15.6 * area


# The 26 entries of peaks.MEASURED that the one-output convolution (vendor/models/video_vae_v3/
# modules/causal_inflation_lib.py, ONE_OUTPUT_FROM) changed, as the table had them before it: the
# 2026-10-11 measure, which MEASURED kept for the passes the convolution doesn't take. The 15
# squares from 1152 px and the 11 tiles cut off at 1,104 rows from 1216 px (encode, decode, GiB).
BEFORE_ONE_OUTPUT = {
    (1152, 1152): (13.24, 21.95),
    (1216, 1216): (14.15, 24.40),
    (1280, 1280): (15.67, 26.98),
    (1344, 1344): (16.79, 29.71),
    (1408, 1408): (18.46, 32.57),
    (1472, 1472): (19.74, 35.55),
    (1536, 1536): (21.50, 38.73),
    (1600, 1600): (23.21, 41.96),
    (1664, 1664): (25.10, 45.30),
    (1728, 1728): (27.01, 48.79),
    (1792, 1792): (29.00, 52.48),
    (1856, 1856): (31.12, 56.32),
    (1920, 1920): (33.26, 60.16),
    (1984, 1984): (35.46, 64.22),
    (2048, 2048): (37.76, 68.51),
    # Cut off at 1080p's 1,104 rows.
    (1104, 1216): (13.39, 22.20),
    (1104, 1280): (13.55, 23.34),
    (1104, 1344): (14.22, 24.50),
    (1104, 1408): (14.90, 25.67),
    (1104, 1472): (15.58, 26.78),
    (1104, 1536): (16.26, 27.94),
    (1104, 1600): (16.42, 29.06),
    (1104, 1664): (17.08, 30.22),
    (1104, 1728): (17.74, 31.39),
    (1104, 1792): (18.39, 32.49),
    (1104, 1856): (19.05, 33.65),
}


def test_vae_tiles_measured() -> None:
    # DESIGN.md, Memory planner, Per-phase peaks: "the planner takes the measured peak of every
    # tile measured, the 25 squares and the 20 tiles cut off at those two sizes' rows, the larger
    # where one was measured twice": by the tile's rows and columns, on seedvr2x's own tiled
    # passes (2026-10-11, 21 frames), encode and decode.
    measured = peaks.MEASURED
    squares = {
        rows: predicted for (rows, columns), predicted in measured.items() if rows == columns
    }
    assert list(squares) == list(range(512, 2049, 64)) and len(measured) == 45
    assert [key for key in measured if key[0] == 1104] == [(1104, t) for t in range(1152, 1857, 64)]
    assert [key for key in measured if key[0] == 752] == [(752, t) for t in range(768, 1217, 64)]
    # DESIGN.md's own, the measure of 2026-10-11: "512 px 3.52 and 5.89 GiB, 768 px 7.08 and
    # 11.11, 1024 px 10.47 and 17.46, 1280 px cut off at 1080p's 1,104 rows 13.55 and 23.34,
    # 1536 px 21.50 and 38.73, 2048 px 37.76 and 68.51". The table holds the first three as
    # they are; the other three are among the 26 entries the one-output convolution changed
    # (BEFORE_ONE_OUTPUT), and are held to the measure with it: the decode of 1280 px cut off at
    # 1,104 rows 23.16, of 1536 px 36.75, and 36.33 and 63.35 for 2048 px.
    first = {512: (3.52, 5.89), 768: (7.08, 11.11), 1024: (10.47, 17.46)}
    assert {size: squares[size] for size in first} == first
    assert {size: BEFORE_ONE_OUTPUT[size, size] for size in (1536, 2048)} == {
        1536: (21.50, 38.73),
        2048: (37.76, 68.51),
    }
    assert {size: squares[size] for size in (1536, 2048)} == {
        1536: (21.50, 36.75),
        2048: (36.33, 63.35),
    }
    assert BEFORE_ONE_OUTPUT[1104, 1280] == (13.55, 23.34) and measured[1104, 1280] == (
        13.55,
        23.16,
    )
    # The table is the 2026-10-11 measure but for 26 entries, which the one-output convolution
    # changed: the encodes of the squares from 1664 px (7) and the decodes of the squares from
    # 1152 px (15) and of the tiles cut off at 1,104 rows from 1216 px (11), 33 figures. Each
    # is under the old one (0.18 to 5.17 GiB, 5.16 by the table's hundredths) but the decodes of
    # 1152 px, 21.95 to 21.99, and of 1104x1216, 22.20 to 22.25; and the rest of the table is as
    # it was.
    old = measured | BEFORE_ONE_OUTPUT
    old_squares = {key[0]: predicted for key, predicted in old.items() if key[0] == key[1]}
    assert len(BEFORE_ONE_OUTPUT) == 26 and all(key in measured for key in BEFORE_ONE_OUTPUT)
    assert {key for key in measured if measured[key] != old[key]} == set(BEFORE_ONE_OUTPUT)
    higher = {
        key for key, predicted in BEFORE_ONE_OUTPUT.items() if measured[key][1] > predicted[1]
    }
    assert higher == {(1152, 1152), (1104, 1216)}
    lower: list[float] = []
    for key, (encode, decode) in BEFORE_ONE_OUTPUT.items():
        assert measured[key][0] <= encode
        if key not in higher:
            assert measured[key][1] < decode
            lower.append(decode - measured[key][1])
        lower.append(encode - measured[key][0])
    assert sum(1 for gap in lower if gap > 0) == 24 + 7
    assert (round(min(gap for gap in lower if gap > 0), 2), round(max(lower), 2)) == (0.18, 5.16)
    assert {
        key for key, predicted in BEFORE_ONE_OUTPUT.items() if measured[key][0] != predicted[0]
    } == {(size, size) for size in range(1664, 2049, 64)}
    # The whole table by its sums, in GiB: the 45 encodes and the 45 decodes, then the
    # 2026-10-11 measure's (to the thousandth: the decodes of the 960-px square, 15.675, of
    # 752x832, 11.493, and of 752x960, 12.694).
    encodes, decodes = zip(*measured.values(), strict=True)
    assert (round(sum(encodes), 3), round(sum(decodes), 3)) == (686.44, 1159.182)
    encodes, decodes = zip(*old.values(), strict=True)
    assert (round(sum(encodes), 3), round(sum(decodes), 3)) == (691.72, 1203.292)
    # A square takes its measure on a frame its squares lay whole, whatever the overlap; a
    # larger square more. On another frame the grid's last tiles are cut off, and the pass takes
    # the most any of its tiles does, its square's measure at the least
    # (test_a_pass_takes_the_tile_that_takes_the_most).
    for size, predicted in squares.items():
        for overlap in (64, 128):
            whole = (2 * size - overlap, 3 * size - 2 * overlap)
            assert tile_shapes(whole, Tiles(size, overlap)) == {(size, size)}
            assert vae_fits(whole, Tiles(size, overlap)) == pytest.approx(predicted, abs=1e-8)
        for padded in (NUMZ_4K, OURS_4K, (2048, 2064)):
            encode, decode = vae_fits(padded, Tiles(size))
            assert encode >= predicted[0] - 1e-8 and decode >= predicted[1] - 1e-8
    assert list(squares.values()) == sorted(squares.values())
    assert list(decodes[:25]) == sorted(decodes[:25])
    for size in range(512, 1089, 64):
        assert vae_fits(OURS_1080, Tiles(size)) == pytest.approx(squares[size], abs=1e-8)
    # The tiles cut off at 1080p's rows and at 720p's take theirs, in seedvr2x's padding; and a
    # larger one doesn't always take more: at 720p the encode in tiles of 960 px, 7.70 GiB, is
    # under the one in tiles of 896, 8.09.
    for size in range(1152, 1857, 64):
        assert vae_fits(OURS_1080, Tiles(size)) == pytest.approx(measured[1104, size], abs=1e-8)
    assert padded_size((720, 1280)) == (752, 1280)
    for size in range(768, 1217, 64):
        assert vae_fits((752, 1280), Tiles(size)) == pytest.approx(measured[752, size], abs=1e-8)
    assert measured[752, 960][0] == 7.70 < measured[752, 896][0] == 8.09
    # "The fits don't hold to the margin. From 1024 px up a decode sits 0.07 to 0.34 GiB under
    # its fit" (0.06 by the larger of 1024 px's two measures), "and below up to 0.67 over it
    # (576 px). An encode moves in steps, not with the tile's area: from 0.39 GiB under its fit
    # (1472 px) to 0.80 over (832 px)" (0.38 by the table's hundredths). That is the 2026-10-11
    # measure, before the one-output convolution (old); the fits were drawn from it, and the
    # table with it sits under them by more (the tiles nobody measured take their fits).
    over = {size: tile_fits(size, size**2 / 1e6) for size in squares}
    for size, predicted in old_squares.items():
        over[size] = (predicted[0] - over[size][0], predicted[1] - over[size][1])
    large = [over[size][1] for size in squares if size >= 1024]
    assert (round(max(large), 2), round(min(large), 2)) == (-0.06, -0.34)
    assert over[1024][1] == max(large) and round(over[576][1], 2) == 0.67
    assert max(over[size][1] for size in squares) == over[576][1]
    encode = {size: over[size][0] for size in squares}
    assert min(encode, key=lambda size: encode[size]) == 1472 and round(encode[1472], 2) == -0.38
    assert max(encode, key=lambda size: encode[size]) == 832 and round(encode[832], 2) == 0.80
    # numz's own, which the refit was drawn from (planner-limits.md, "Tiled VAE at 4K", Encode
    # peak and Decode peak), are within 0.26 GiB of them, and vram.md's (Tiling, 4K, batch 9, one
    # decimal) within 0.11: of the 2026-10-11 measure (old_squares), numz's passes not having the
    # one-output convolution.
    numz = {1024: (10.44, 17.52), 1536: (21.45, 38.86), 2048: (37.67, 68.76)}
    for size, predicted in numz.items():
        assert max(abs(a - b) for a, b in zip(predicted, old_squares[size], strict=True)) < 0.26
    rounded = {512: (3.5, 5.9), 768: (7.1, 11.1), 1024: (10.4, 17.4), 1536: (21.4, 38.7)}
    for size, predicted in rounded.items():
        assert max(abs(a - b) for a, b in zip(predicted, old_squares[size], strict=True)) < 0.11


# Whole runs' decodes in tiles of 960 px against their plan, in bytes: the RTX 5090 under WSL2's
# driver, the whole card, on 2026-11-15 (impl-wsl2-2; DESIGN.md, To measure, The cards v0.1.0 is
# tested on), two plans pinned (--window 23 --encode-tile 1408 --decode-tile 960 --swap-blocks 29
# at 1080p, --window 7 --encode-tile 1280 --decode-tile 960 --swap-blocks 34 at 4K), the VAE and
# the DiT's unswapped blocks and slots on the card in the decode, split on, torch's max allocated
# reset at each step, the same peak in every shot (3 at 1080p, 2 at 4K): the padded frame, the
# output, the blocks swapped, the plan's decode peak then (the square's decode at 15.67 GiB) and
# the measured one.
DECODES_960 = (
    (OURS_1080, HD, 29, 21_631_101_318, 21_636_345_344),
    (OURS_4K, (2160, 3840), 34, 19_365_434_758, 19_370_673_664),
)


@pytest.mark.parametrize(("padded", "output", "swapped", "planned", "measured"), DECODES_960)
def test_a_decode_in_960_px_tiles_is_planned_at_or_over_its_measure(
    padded: tuple[int, int], output: tuple[int, int], swapped: int, planned: int, measured: int
) -> None:
    # DESIGN.md, Memory planner, Per-phase peaks: "a decode in tiles of 960 px is 5.00 MiB over its
    # figure, at 1080p and 4K alike and in every shot, ... that side takes its measure, the larger
    # as for a tile measured twice". The square is the most any tile of the grid takes, and its
    # decode moved from 15.67 GiB to its measure's 15.675 alone: the plan 0.005 GiB higher, at or
    # over the measure by 0.12 MiB at the most, every other term as it was.
    tiles = Tiles(960)
    tile = peaks._tile  # pyright: ignore[reportPrivateUsage]
    figures = {shape: tile(960, *shape, 1) for shape in tile_shapes(padded, tiles)}
    assert max(figures, key=lambda shape: figures[shape]) == (960, 960)
    assert peaks.MEASURED[960, 960][1] == 15.675
    predicted = peaks.decode_peak(padded, output, tiles, None, swapped, split=True)
    assert predicted - planned == round(15.675 * GIB) - round(15.67 * GIB)
    assert measured - planned == pytest.approx(5.0 * 2**20, abs=0.01 * 2**20)
    assert 0 <= predicted - measured <= 0.13 * 2**20


# Every tile's peaks to planner-limits.md's thousandths, the encode's and the decode's, in GiB:
# its tables of 2026-10-11 ("seedvr2x's tiled passes: every tile's peak"), and for the passes
# the one-output convolution takes, its tables of 2026-10-17 ("Under the one-output
# convolution", With). 1024 px has a second measure of each, its shots of 21 to 301 frames:
# 10.4742 and 17.4499 GiB (MEASURED's comment).
THOUSANDTHS = {
    (512, 512): (3.518, 5.886),
    (576, 576): (4.380, 7.446),
    (640, 640): (4.921, 8.087),
    (704, 704): (5.953, 9.788),
    (768, 768): (7.083, 11.089),
    (832, 832): (8.311, 12.298),
    (896, 896): (8.560, 14.100),
    (960, 960): (9.817, 15.675),
    (1024, 1024): (10.459, 17.450),
    (1088, 1088): (11.806, 19.647),
    (1152, 1152): (13.235, 21.986),
    (1216, 1216): (14.152, 24.138),
    (1280, 1280): (15.673, 26.396),
    (1344, 1344): (16.790, 28.838),
    (1408, 1408): (18.456, 31.313),
    (1472, 1472): (19.736, 33.974),
    (1536, 1536): (21.496, 36.743),
    (1600, 1600): (23.209, 39.649),
    (1664, 1664): (24.877, 42.455),
    (1728, 1728): (26.720, 45.681),
    (1792, 1792): (28.436, 48.928),
    (1856, 1856): (30.458, 52.479),
    (1920, 1920): (32.291, 55.687),
    (1984, 1984): (34.283, 59.249),
    (2048, 2048): (36.327, 63.342),
    (1104, 1152): (12.684, 21.035),
    (1104, 1216): (13.389, 22.242),
    (1104, 1280): (13.546, 23.158),
    (1104, 1344): (14.223, 24.180),
    (1104, 1408): (14.901, 25.209),
    (1104, 1472): (15.578, 26.266),
    (1104, 1536): (16.255, 27.299),
    (1104, 1600): (16.422, 28.259),
    (1104, 1664): (17.079, 29.272),
    (1104, 1728): (17.736, 30.254),
    (1104, 1792): (18.393, 31.280),
    (1104, 1856): (19.050, 32.380),
    (752, 768): (6.936, 10.859),
    (752, 832): (7.513, 11.493),
    (752, 896): (8.091, 12.377),
    (752, 960): (7.700, 12.694),
    (752, 1024): (8.213, 13.540),
    (752, 1088): (8.727, 14.386),
    (752, 1152): (9.240, 14.919),
    (752, 1216): (9.753, 15.585),
}


def test_every_decode_is_planned_at_or_over_its_measure() -> None:
    # DESIGN.md, Memory planner, Per-phase peaks: "the planner takes the measured peak of every
    # tile measured". To the hundredth, three decodes stood under their measure: the 960-px
    # square's (15.67 for 15.675) and two tiles cut off at 720p's 752 rows, 752x832's (11.49 for
    # 11.493, 3.1 MiB) and 752x960's (12.69 for 12.694, 4.1 MiB). Each takes its measure to the
    # thousandth, and no decode stands under its measure. The encodes whose hundredth stands under
    # their measure, 4.3 MiB at the most (1024 px's shots), are held over it by ENCODE_EXTRA.
    measures = dict(THOUSANDTHS)
    measures[1024, 1024] = (10.4742, max(17.4499, THOUSANDTHS[1024, 1024][1]))
    assert set(measures) == set(peaks.MEASURED)
    for key, (encode, decode) in measures.items():
        assert peaks.MEASURED[key][1] >= decode, key
        assert peaks.MEASURED[key][0] * GIB + peaks.ENCODE_EXTRA >= encode * GIB, key
    assert [peaks.MEASURED[key][1] for key in ((960, 960), (752, 832), (752, 960))] == [
        15.675,
        11.493,
        12.694,
    ]
    under = {key: encode - peaks.MEASURED[key][0] for key, (encode, _) in measures.items()}
    assert len([gap for gap in under.values() if gap > 0]) == 16
    assert max(under, key=lambda key: under[key]) == (1024, 1024)
    assert round(max(under.values()) * 1024, 1) == 4.3


def test_vae_tiles_nobody_measured() -> None:
    # DESIGN.md, Memory planner, Per-phase peaks: "A cut-off tile of another size takes the
    # larger of its fit and of the squares' line at its area, and 0.3 GiB more, the most a
    # measured one stood above that being 0.27."
    rule = peaks._rule  # pyright: ignore[reportPrivateUsage]
    assert peaks.CUT_OFF_EXTRA == round(0.3 * GIB)

    def between(pixels: int) -> tuple[float, float]:
        """The line between the measured squares around an area: encode, decode."""
        sides = [rows for rows, columns in peaks.MEASURED if rows == columns]
        below = max(side for side in sides if side**2 <= pixels)
        above = min(side for side in sides if side**2 > pixels)
        share = (pixels - below**2) / (above**2 - below**2)
        low, high = peaks.MEASURED[below, below], peaks.MEASURED[above, above]
        return low[0] + share * (high[0] - low[0]), low[1] + share * (high[1] - low[1])

    # The 0.27, by every measured cut-off tile against the rule it would take unmeasured: the
    # 20 tiles' encodes and decodes. The decode of 752x896, 12.38 GiB measured for a fit of 12.11
    # and a line of 12.09, stands the furthest above it; the encodes from 0.68 under (752x960)
    # to 0.21 over (1104x1536).
    above: dict[tuple[int, int, int], float] = {}
    for (rows, columns), predicted in peaks.MEASURED.items():
        if rows == columns:
            continue
        fits, lines = tile_fits(columns, rows * columns / 1e6), between(rows * columns)
        for column in (0, 1):
            ruled = rule(columns, rows * columns, column)
            assert ruled == pytest.approx(max(fits[column], lines[column]), abs=1e-9)
            above[rows, columns, column] = predicted[column] - ruled
    assert len(above) == 40
    worst = max(above, key=lambda key: above[key])
    assert worst == (752, 896, 1) and round(above[worst], 2) == 0.27
    assert above[worst] * GIB < peaks.CUT_OFF_EXTRA
    assert [round(rule(896, 752 * 896, 1), 2), round(between(752 * 896)[1], 2)] == [12.11, 12.09]
    encoded = [value for key, value in above.items() if key[2] == 0]
    assert (round(min(encoded), 2), round(max(encoded), 2)) == (-0.68, 0.21)
    assert (above[752, 960, 0], above[1104, 1536, 0]) == (min(encoded), max(encoded))

    # A cut-off tile of another size: 1440p, padded to 1472x2560, in tiles of 1536 px, 1472x1536,
    # takes its fits' 20.94 and 37.27 GiB, over the lines' 20.60 and 35.34 (37.11 before the
    # one-output convolution lowered the squares' decodes), and 0.3.
    assert padded_size((1440, 2560)) == (1472, 2560)
    pixels = 1472 * 1536
    fits, lines = tile_fits(1536, pixels / 1e6), between(pixels)
    assert [round(value, 2) for value in (*fits, *lines)] == [20.94, 37.27, 20.60, 35.34]
    taken = vae_fits((1472, 2560), Tiles(1536))
    assert taken == pytest.approx((fits[0] + 0.3, fits[1] + 0.3), abs=1e-8)
    assert [round(peak, 2) for peak in taken] == [21.24, 37.57]
    # The fit changes at 1024 px: vram.md's below, the refit from there; on a strip of 944
    # rows, the encode's line is over its fit up to 1536 px, the decode's at 1024 px alone.
    for size in (960, 1024, 1536, 2048):
        pixels = 944 * size
        pairs = zip(tile_fits(size, pixels / 1e6), between(pixels), strict=True)
        larger = [max(pair) + 0.3 for pair in pairs]
        assert vae_fits((944, 3840), Tiles(size)) == pytest.approx(larger, abs=1e-8)
    assert [round(peak, 2) for peak in vae_fits((944, 3840), Tiles(960))] == [9.96, 16.04]
    # Rows and columns aren't taken for one another: an upright 1080p, padded to 1952x1104, in
    # tiles of 1280 px, 1280 rows by 1,104 columns, isn't the 1104x1280 tile measured (13.55 and
    # 23.16 GiB; 23.34 before the one-output convolution), and takes the encode's line and the
    # decode's fit, and 0.3: 14.06 and 23.76.
    assert padded_size((1920, 1080)) == (1952, 1104)
    upright = vae_fits((1952, 1104), Tiles(1280))
    lines, fits = between(1280 * 1104), tile_fits(1280, 1.41312)
    assert upright == pytest.approx((lines[0] + 0.3, fits[1] + 0.3), abs=1e-8)
    assert [round(peak, 2) for peak in upright] == [14.06, 23.76]
    # One more cut-off tile was measured, in numz's padding, which the tests alone run (1,088
    # rows at 1080p): 1088x1280, at 13.47 and 23.04 GiB (the first whole frames in tiles,
    # 2026-10-11). The rule and its 0.3 give 13.93 and 23.43.
    assert [round(peak, 2) for peak in vae_fits(NUMZ_1080, Tiles(1280))] == [13.93, 23.43]

    # Above TILE_MAX, which only a pin gives, a tile takes its rule alone, square or cut off
    # (DESIGN.md, Memory planner, Pins: "A tile pin above 2048 px is taken by its fit, with a
    # warning: no peak is measured there"): 2160 rows cut the tiles off from 2176 px. And a
    # larger tile never takes less there, from the squares measured up.
    encodes: list[float] = []
    decodes: list[float] = []
    for size in range(512, 3840, 64):
        encode, decode = vae_fits(NUMZ_4K, Tiles(size))
        if size <= peaks.TILE_MAX:
            assert (encode, decode) == pytest.approx(most(NUMZ_4K, Tiles(size)), abs=1e-8)
        else:
            fits = tile_fits(size, min(size, 2160) * size / 1e6)
            assert (encode, decode) == pytest.approx(fits, abs=1e-8)
        encodes.append(encode)
        decodes.append(decode)
    assert encodes == sorted(encodes) and decodes == sorted(decodes)
    # The line serves it where its area lies between two squares: none does at 1440p in tiles
    # of 2112 px, 1472x2112, whose fits are over the lines.
    pixels = 1472 * 2112
    fits = tile_fits(2112, pixels / 1e6)
    assert all(fit > line for fit, line in zip(fits, between(pixels), strict=True))
    assert vae_fits((1472, 2560), Tiles(2112)) == pytest.approx(fits, abs=1e-8)


def tile_shapes(padded: tuple[int, int], tiles: Tiles) -> set[tuple[int, int]]:
    """(rows, columns), in pixels, of the tiles of the tiled passes' grid over padded frames."""
    laid = tilegrid.grid(tilegrid.latent_size(padded), tiles)
    return {(tile.rows * 8, tile.columns * 8) for tile in laid}


def most(padded: tuple[int, int], tiles: Tiles) -> tuple[float, float]:
    """The most a tile of the grid takes, the encode's and the decode's, in GiB, counted here
    tile by tile: its measure, or its rule, with 0.3 GiB for one that isn't the tiles' square,
    up to 2048 px."""
    rule = peaks._rule  # pyright: ignore[reportPrivateUsage]
    taken: list[tuple[float, float]] = []
    for rows, columns in tile_shapes(padded, tiles):
        if (rows, columns) in peaks.MEASURED:
            taken.append(peaks.MEASURED[rows, columns])
            continue
        cut = (rows, columns) != (tiles.size, tiles.size) and tiles.size <= peaks.TILE_MAX
        extra = 0.3 if cut else 0.0
        ruled = [rule(tiles.size, rows * columns, column) + extra for column in (0, 1)]
        taken.append((ruled[0], ruled[1]))
    return max(encode for encode, _ in taken), max(decode for _, decode in taken)


def test_vae_untiled() -> None:
    # DESIGN.md, Memory planner, Per-phase peaks: encode 1.2 + 8.8 P, decode 0.8 + 16.1 P GiB,
    # P the padded megapixels. With the VAE's weights, vram.md's measured peaks (Recipe per card
    # size, 48 GB at 1080p, untiled: 21.44 / 35.72 in numz's padding, its batch's frames on the
    # GPU for the encode) and DESIGN.md's untiled 4K decode, "about 134 GiB".
    assert vae_fits(NUMZ_1080, None) == pytest.approx(
        (1.2 + 8.8 * 2.08896, 0.8 + 16.1 * 2.08896), abs=1e-6
    )
    encode, decode = (fit + gib(peaks.VAE_WEIGHTS) for fit in vae_fits(NUMZ_1080, None))
    assert abs(decode - 35.72) < 0.9 and abs(encode - 21.44) < 1.5
    assert round(vae_fits(NUMZ_4K, None)[1]) == 134
    # The largest tile the planner makes at 1080p, 1856 px, takes less; one that covers the
    # whole padded frame is no tiling (DESIGN.md, Pipeline, per shot, step 3), and has no peak.
    assert vae_fits(OURS_1080, Tiles(1856)) < vae_fits(OURS_1080, None)
    for size in (1920, 4096):
        with pytest.raises(ValueError, match=f"tiles of {size} px over frames padded to 1920x1104"):
            peaks.encode_peak(OURS_1080, Tiles(size))
        with pytest.raises(ValueError, match="one covers the whole frame, which is no tiling"):
            peaks.decode_peak(OURS_1080, HD, Tiles(size))


def test_vae_untiled_small_frames() -> None:
    # The untiled fits come from frames of 720p and up; under 1.25 megapixels for the encode and
    # 1.6 for the decode, an untiled pass takes the small tiles' fit at its frame's area, the
    # larger of the two there (peaks._fit; PROVISIONAL). 1080p and up keep the untiled fits.
    area = 576 * 960 / 1e6
    assert vae_fits((576, 960), None) == pytest.approx(
        (1.7 + 8.4 * area, 1.6 + 15.6 * area), abs=1e-6
    )
    area = 1104 * 1920 / 1e6
    assert vae_fits(OURS_1080, None) == pytest.approx(
        (1.2 + 8.8 * area, 0.8 + 16.1 * area), abs=1e-6
    )
    # Which of the encode's and the decode's is its own untiled fit, either side of where the
    # two fits cross.
    for megapixels, own in ((1.24, (False, False)), (1.26, (True, False)), (1.61, (True, True))):
        fitted = vae_fits((1000, round(megapixels * 1000)), None)
        untiled = (1.2 + 8.8 * megapixels, 0.8 + 16.1 * megapixels)
        assert (abs(fitted[0] - untiled[0]) < 1e-6, abs(fitted[1] - untiled[1]) < 1e-6) == own
    # Measured on seedvr2x (the 96 GB card, 2026-10-11), every weight on the GPU, the DiT's
    # blocks and the VAE, split on: the peaks of the encode and of the decode at 540p, padded to
    # 576x960, and at 1080p. The decode's prediction is within 0.05 GiB under and 0.6 over; the
    # encode's holds ENCODE_EXTRA over its fit.
    there = peaks.dit_on_gpu(None, 0) + peaks.VAE_WEIGHTS
    assert padded_size((540, 960)) == (576, 960)
    measured = {((540, 960), (576, 960)): (22.53, 26.29), (HD, OURS_1080): (35.36, 50.98)}
    over: dict[tuple[int, int], tuple[float, float]] = {}
    for (target, padded), (encode, decode) in measured.items():
        fitted = round(vae_fits(padded, None)[0] * GIB)
        assert peaks.encode_peak(padded) - there == fitted + peaks.ENCODE_EXTRA
        predicted = peaks.decode_peak(padded, target, split=True)
        assert -0.05 <= gib(predicted) - decode <= 0.6
        # Measured before the RoPE tables were cleared at the DiT's end: the passes held them.
        then = gib(BUFFERS_MOVED)
        over[target] = (
            gib(peaks.encode_peak(padded)) + then - encode,
            gib(predicted) + then - decode,
        )
    assert over[HD] == pytest.approx((0.766, 0.519), abs=1e-3)
    # The 540p encode's fit is 0.31 GiB under its measured peak, with the small tiles' fit too
    # (0.59 under by the untiled fit): one of the three excesses ENCODE_EXTRA, 0.4 GiB, is the
    # largest of (test_first_matrix), which leaves its prediction 0.09 over. Probably the
    # slice's source frames on the GPU, 5 frames of 1920x1080 in float32, and the resize's
    # temporaries, which the fits, measured on numz, never held.
    assert over[540, 960] == pytest.approx((0.087, -0.016), abs=1e-3)


def test_split_term() -> None:
    # research/docs/colour.md, Cost and what streams: split takes 0.56 GiB per 4K frame on the
    # GPU; it corrects a slice of the decode at once, 5 frames at most: 2.8 GiB at 4K, a quarter
    # of it at 1080p. The untiled decode, streamed, holds it over its own peak.
    plain = peaks.decode_peak(OURS_4K, (2160, 3840), None, 0)
    split = peaks.decode_peak(OURS_4K, (2160, 3840), None, 0, split=True)
    assert gib(split - plain) == pytest.approx(5 * 0.56, abs=1e-6)
    plain = peaks.decode_peak(OURS_1080, (1080, 1920), resident=0)
    split = peaks.decode_peak(OURS_1080, (1080, 1920), resident=0, split=True)
    assert gib(split - plain) == pytest.approx(5 * 0.56 / 4, abs=1e-6)
    # A tiled decode corrects its frames after its last tile, the tile's working memory gone:
    # its peak is the tile's, which the correction's is under at every size seedvr2x makes
    # (test_first_matrix: the tiled decodes measured under the two summed by that term).
    for padded, output in ((OURS_4K, (2160, 3840)), (OURS_1080, (1080, 1920))):
        for size in (512, 1024, 1856):
            plain = peaks.decode_peak(padded, output, Tiles(size), 0)
            assert peaks.decode_peak(padded, output, Tiles(size), 0, split=True) == plain
    # The larger of the two all the same: 8K's slice, 11.2 GiB, over a 512-px tile's 5.89.
    before = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    plain = peaks.decode_peak((4336, 7680), (4320, 7680), Tiles(512), 0)
    split = peaks.decode_peak((4336, 7680), (4320, 7680), Tiles(512), 0, split=True)
    assert round(gib(plain - before), 2) == 5.89
    assert gib(split - before) == pytest.approx(4 * 5 * 0.56, abs=1e-6)


def test_split_term_by_frames() -> None:
    # The term counts the frames corrected at once: a video's slice, SLICE (5) at most, the
    # default and what shot_plan.py's plan passes, so a video's figures are unchanged; a
    # still picture, one frame, 2.24 GiB at 8K where a slice is 11.2 (DESIGN.md, Still images).
    assert peaks.SLICE == 5
    output, padded = (4320, 7680), (4336, 7680)
    plain = peaks.decode_peak(padded, output, None, 0)
    for frames in (1, 2, 5):
        split = peaks.decode_peak(padded, output, None, 0, split=True, frames=frames)
        assert gib(split - plain) == pytest.approx(frames * 4 * 0.56, abs=1e-6)
    default = peaks.decode_peak(padded, output, None, 0, split=True)
    assert default == peaks.decode_peak(padded, output, None, 0, split=True, frames=peaks.SLICE)
    # Without split, the frames change nothing; tiled, the larger of the tile and the term.
    assert peaks.decode_peak(padded, output, None, 0, frames=1) == plain
    before = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    one = peaks.decode_peak(padded, output, Tiles(512), 0, split=True, frames=1)
    assert round(gib(one - before), 2) == 5.89
    for frames in (0, -1):
        with pytest.raises(ValueError, match="frames"):
            peaks.decode_peak(padded, output, None, 0, split=True, frames=frames)


def test_scratch() -> None:
    # DESIGN.md, Pipeline, per shot, step 3: 12.7 MB per 1080p frame and 50.5 MB per 4K frame,
    # the padding included; a shot's frames padded to 4n + 1. The store either tiled pass opens
    # (tilegrid.scratch_bytes, which tests/test_tilegrid.py holds to tiling.Scratch.needed).
    assert round(peaks.scratch(OURS_1080, 1) / 1e6, 1) == 12.7
    assert round(peaks.scratch(OURS_4K, 1) / 1e6, 1) == 50.5
    assert peaks.scratch(OURS_1080, 301) == 301 * 6 * 1104 * 1920
    assert (
        peaks.scratch(OURS_1080, 300)
        == peaks.scratch(OURS_1080, 298)
        == (peaks.scratch(OURS_1080, 301))
    )
    assert peaks.scratch(OURS_4K, 2) == 5 * peaks.scratch(OURS_4K, 1)


# ---- One still picture: one frame's passes (DESIGN.md, Still images) -----------------------------


def test_one_frame_ratio_at_a_measured_side_is_its_entry_in_both_columns() -> None:
    assert sorted(peaks.ONE_FRAME_TILED) == [512, 768, 1024, 1536, 2048]
    for side, (encode, decode) in peaks.ONE_FRAME_TILED.items():
        assert peaks.one_frame_ratio(Tiles(side), 0) == encode
        assert peaks.one_frame_ratio(Tiles(side), 1) == decode
    # The figures themselves (peaks.py's comment): the encode's then the decode's.
    assert peaks.ONE_FRAME_TILED[1024] == (0.34, 0.28)
    assert peaks.ONE_FRAME_TILED[1536] == (0.29, 0.24)


def test_one_frame_ratio_between_two_measured_sides_is_the_larger_of_the_two() -> None:
    for side, below, above in ((640, 512, 768), (1280, 1024, 1536), (1792, 1536, 2048)):
        for column in (0, 1):
            expected = max(
                peaks.ONE_FRAME_TILED[below][column], peaks.ONE_FRAME_TILED[above][column]
            )
            assert peaks.one_frame_ratio(Tiles(side), column) == expected
    # 640 px: 512's 0.30 and 768's 0.33 in the encode; both 0.33 in the decode. 1280 px: 1024's
    # 0.34 over 1536's 0.29, and 0.28 over 0.24.
    assert (peaks.one_frame_ratio(Tiles(640), 0), peaks.one_frame_ratio(Tiles(640), 1)) == (
        0.33,
        0.33,
    )
    assert (peaks.one_frame_ratio(Tiles(1280), 0), peaks.one_frame_ratio(Tiles(1280), 1)) == (
        0.34,
        0.28,
    )


def test_the_decodes_ratio_takes_the_4k_frames_measure_where_it_is_over_the_rule() -> None:
    # The 4K picture's one-frame decode measured at every side the planner takes (2026-11-07):
    # each side's decode ratio is the larger of ONE_FRAME_TILED's and of that measure, the encode's
    # untouched; 832 px alone moves, from 768's 0.33 to its own 0.347.
    sides = list(range(peaks.TILE_MIN, peaks.TILE_MAX + 1, peaks.TILE_STEP))
    assert sorted(peaks.ONE_FRAME_DECODE_4K) == sides
    moved = []
    for side in sides:
        tiled = sorted(peaks.ONE_FRAME_TILED)
        if side in peaks.ONE_FRAME_TILED:
            rule = peaks.ONE_FRAME_TILED[side][1]
        else:
            below = max(each for each in tiled if each < side)
            above = min(each for each in tiled if each > side)
            rule = max(peaks.ONE_FRAME_TILED[below][1], peaks.ONE_FRAME_TILED[above][1])
        measured = peaks.ONE_FRAME_DECODE_4K[side]
        for padded in (None, OURS_4K, (1104, 1920)):
            assert peaks.one_frame_ratio(Tiles(side), 1, padded) == max(rule, measured)
        if measured > rule:
            moved.append(side)
    assert moved == [832] and peaks.one_frame_ratio(Tiles(832), 1) == 0.347
    assert peaks.one_frame_ratio(Tiles(832), 0) == 0.34  # the encode's: 768's and 1024's larger
    assert peaks.one_frame_ratio(Tiles(448), 1) == peaks.ONE_FRAME_TILED[512][1]


def test_one_frame_ratio_above_the_largest_tile_is_the_slices_own_figure() -> None:
    # Past 2048 px, which only a pin gives, nothing was measured: the slice's figure, 1.0 (the
    # review of 2026-11-03), whatever the frame it is over and in either column.
    for column in (0, 1):
        for size in (2112, 2304, 4096):
            assert peaks.one_frame_ratio(Tiles(size), column) == 1.0
            assert peaks.one_frame_ratio(Tiles(size), column, OURS_4K) == 1.0
            assert peaks.one_frame_ratio(Tiles(size), column, (1104, 1920)) == 1.0
        assert peaks.one_frame_ratio(Tiles(2048), column) == peaks.ONE_FRAME_TILED[2048][column]


def test_one_frame_ratio_below_the_smallest_tile_is_the_smallest_ones() -> None:
    for column in (0, 1):
        assert peaks.one_frame_ratio(Tiles(448), column) == peaks.ONE_FRAME_TILED[512][column]
    assert (peaks.one_frame_ratio(Tiles(448), 0), peaks.one_frame_ratio(Tiles(448), 1)) == (
        0.30,
        0.33,
    )


def test_one_frame_ratio_untiled_is_the_ratio_of_the_frame_it_was_measured_on() -> None:
    assert peaks.ONE_FRAME_UNTILED_1080P == (0.26, 0.21)
    assert peaks.ONE_FRAME_UNTILED_4K == (0.195, 0.174)
    assert peaks.ONE_FRAME_UNTILED == peaks.ONE_FRAME_UNTILED_1080P
    # `padded` not given: within the measured frame, the 1080p ratio.
    assert peaks.one_frame_ratio(None, 0) == 0.26 and peaks.one_frame_ratio(None, 1) == 0.21
    # Both passes were measured untiled up to 4K's padded frame (the decode too since the night of
    # 2026-11-05 to 06), either orientation: 4K's ratio at a frame as large as 4K's, 1080p's at
    # 1080p and under.
    assert peaks.ONE_FRAME_UNTILED_MEASURED == ((2192, 3840), (2192, 3840))
    for column in (0, 1):
        for padded, ratio in (
            ((2192, 3840), peaks.ONE_FRAME_UNTILED_4K[column]),
            ((3840, 2192), peaks.ONE_FRAME_UNTILED_4K[column]),
            ((1104, 1920), peaks.ONE_FRAME_UNTILED_1080P[column]),
            ((1920, 1104), peaks.ONE_FRAME_UNTILED_1080P[column]),
            ((1088, 1920), peaks.ONE_FRAME_UNTILED_1080P[column]),
            ((576, 960), peaks.ONE_FRAME_UNTILED_1080P[column]),
        ):
            assert peaks.one_frame_ratio(None, column, padded) == ratio, (column, padded)


def test_one_frame_untiled_between_the_two_measured_frames_never_falls_as_the_frame_grows() -> None:
    # A frame between 1080p's and 4K's takes the 1080p ratio, capped at the 4K frame's whole
    # prediction (the pass takes no more on a smaller frame than on the larger one measured):
    # the prediction grows with the area, which still_plan._worst's proof rests on.
    for column in (0, 1):
        at_4k = peaks.one_frame_ratio(None, column, OURS_4K) * peaks._fit(OURS_4K, None, column)  # pyright: ignore
        previous = 0.0
        for rows in range(1104, 2193, 16):
            padded = (rows, 1920 * rows // 1104 // 16 * 16)
            figure = peaks.one_frame_ratio(None, column, padded) * peaks._fit(padded, None, column)  # pyright: ignore
            # A byte of slack: the capped figures are one product divided and multiplied back,
            # equal to 1.5e10 B to float rounding (2e-6 B apart at 3808 columns).
            assert figure >= previous - 1, (column, padded)
            assert figure <= at_4k + 1, (column, padded)
            previous = figure


def test_one_frame_ratio_untiled_past_the_measured_frame_is_the_slices_figure() -> None:
    # One row or column past the frame, in either orientation, and 8K (nothing measured there):
    # the same for both passes, 4K's padded frame being the measured one of each.
    for column in (0, 1):
        for padded in ((2208, 3840), (2192, 3856), (3856, 2192), (4352, 7712), (4352, 2192)):
            assert peaks.one_frame_ratio(None, column, padded) == 1.0, (column, padded)
    assert peaks.one_frame_ratio(None, 0, OURS_4K) == 0.195
    assert peaks.one_frame_ratio(None, 1, OURS_4K) == 0.174


def test_a_pinned_untiled_pass_past_the_measured_frame_takes_the_slices_figure() -> None:
    # A pin of 0 (untiled) is still taken for any picture, at the video slice's figure past the
    # frame measured: 8K's padded frame, for the encode and the decode.
    models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    eight_k = (4352, 7712)
    encode = peaks.picture_encode_peak(eight_k, None, 0, 0)
    assert encode == (
        round(peaks._fit(eight_k, None, 0)) + 6 * eight_k[0] * eight_k[1] + models  # pyright: ignore
    )
    decode = peaks.picture_decode_peak(eight_k, (4320, 7680), None, 0, 0, False)
    assert decode == round(peaks._fit(eight_k, None, 1)) + models  # pyright: ignore
    # Within the frame it is the measured ratio of the same fit, 4K's decode now among them.
    within = peaks.picture_decode_peak(OURS_1080, (1080, 1920), None, 0, 0, False)
    assert within == round(0.21 * peaks._fit(OURS_1080, None, 1)) + models  # pyright: ignore
    at_4k = peaks.picture_decode_peak(OURS_4K, (2160, 3840), None, 0, 0, False)
    assert at_4k == round(0.174 * peaks._fit(OURS_4K, None, 1)) + models  # pyright: ignore


def test_a_pictures_encode_is_one_frames_ratio_of_the_fit_and_its_frame_without_the_extra() -> None:
    # No ENCODE_EXTRA (the measures hold what seedvr2x's encode holds over the fit), the
    # picture's frame beside it at 6 bytes a pixel of the padded frame (bfloat16, 3 channels).
    models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    for padded, tiles in ((OURS_1080, None), (OURS_4K, Tiles(1024)), (OURS_4K, Tiles(512))):
        ratio = peaks.one_frame_ratio(tiles, 0)
        expected = round(ratio * peaks._fit(padded, tiles, 0))  # pyright: ignore
        frame = 6 * padded[0] * padded[1]
        assert peaks.ONE_FRAME_INPUT == 6
        assert peaks.picture_encode_peak(padded, tiles, 0, 0) == expected + frame + models
        assert peaks.picture_encode_peak(padded, tiles, 0, 0) != (
            peaks.encode_peak(padded, tiles, 0, 0)
        )


def test_the_colour_correction_of_one_frame_at_4k_is_the_formula() -> None:
    # split's term at the output's area (a 4K output is SPLIT_FRAME_4K itself), the decoded frame
    # (bfloat16, 6 bytes a pixel of the padded frame) and the reference (float32, 12) there, and
    # cuBLAS's workspace, 32 MiB.
    padded, output = OURS_4K, (2160, 3840)
    expected = peaks.SPLIT_FRAME_4K + 18 * padded[0] * padded[1] + 32 * 1024 * 1024
    assert peaks.colour_one_frame(padded, output) == expected
    assert round(gib(expected), 3) == 0.732
    # And it scales with the output's area for split's part: a quarter of it at 1080p.
    small = peaks.colour_one_frame(OURS_1080, (1080, 1920))
    assert small == round(peaks.SPLIT_FRAME_4K / 4) + 18 * 1104 * 1920 + 32 * 1024 * 1024


def test_a_pictures_decode_with_the_correction_is_the_larger_of_the_pass_and_the_term() -> None:
    models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    # Tiled, the term the larger: 8K in 512-px tiles (2.47 GiB the pass, 2.83 the correction).
    padded, output = (4352, 7680), (4320, 7680)
    tiles = Tiles(512)
    pass_alone = peaks.picture_decode_peak(padded, output, tiles, 0, 0)
    corrected = peaks.picture_decode_peak(padded, output, tiles, 0, 0, split=True)
    term = peaks.colour_one_frame(padded, output)
    assert pass_alone - models < term
    assert corrected == term + models == max(pass_alone - models, term) + models
    # Tiled, the pass the larger: 2048-px tiles at 8K, the correction changes nothing.
    big = Tiles(2048)
    assert peaks.picture_decode_peak(padded, output, big, 0, 0, split=True) == (
        peaks.picture_decode_peak(padded, output, big, 0, 0)
    )
    # Untiled, the pass the larger at any size seedvr2x makes (1080p: 7.39 GiB over 0.21 GiB);
    # the next test makes the term large, and it is the peak.
    padded, output = OURS_1080, (1080, 1920)
    plain = peaks.picture_decode_peak(padded, output, None, 0, 0)
    assert peaks.picture_decode_peak(padded, output, None, 0, 0, split=True) == plain
    assert plain - models > peaks.colour_one_frame(padded, output)


def test_a_pictures_decode_with_the_correction_is_the_term_untiled_where_it_is_larger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    monkeypatch.setattr(peaks, "SPLIT_FRAME_4K", 100 * GIB)
    padded, output = OURS_1080, (1080, 1920)
    term = peaks.colour_one_frame(padded, output)
    assert term > peaks.picture_decode_peak(padded, output, None, 0, 0) - models
    assert peaks.picture_decode_peak(padded, output, None, 0, 0, split=True) == term + models


def test_the_video_figures_are_unmoved_by_the_pictures() -> None:
    # A 1080p frame (1104x1920), no block of the DiT resident, none swapped, untiled and in
    # 1024-px tiles: computed on 2026-11-03 from the functions before the picture's were added
    # (peaks.py's diff only adds), so that the video path's plan is the one measured at milestone 3.
    # DIT_BUFFERS lost the RoPE tables it held (2026-11-07): each figure less BUFFERS_MOVED.
    padded, output = OURS_1080, (1080, 1920)
    moved = BUFFERS_MOVED
    assert moved == 2_633_290
    assert peaks.encode_peak(padded, None, 0, 0) == 22_310_274_636 - moved
    assert peaks.encode_peak(padded, Tiles(1024), 0, 0) == 12_235_157_533 - moved
    assert peaks.decode_peak(padded, output, None, 0, 0, False) == 38_066_001_384 - moved
    assert peaks.decode_peak(padded, output, None, 0, 0, True) == 38_817_620_660 - moved
    assert peaks.decode_peak(padded, output, Tiles(1024), 0, 0, False) == 19_311_116_153 - moved
    assert peaks.decode_peak(padded, output, Tiles(1024), 0, 0, True) == 19_311_116_153 - moved
    # With the DiT's blocks as the planner's default leaves them (resident None).
    assert peaks.encode_peak(padded, None) == 38_789_490_380 - moved
    assert peaks.encode_peak(padded, Tiles(1024)) == 28_714_373_277 - moved
    assert peaks.decode_peak(padded, output, None) == 54_545_217_128 - moved
    assert peaks.decode_peak(padded, output, Tiles(1024)) == 35_790_331_897 - moved
    # One frame's figures are the pictures' own: the video's decode of a frame is not them.
    assert peaks.decode_peak(padded, output, None, 0, 0, True, frames=1) == 38_216_325_239 - moved
    assert peaks.picture_decode_peak(padded, output, None, 0, 0, True) != 38_216_325_239 - moved


# ---- A shot of one frame (DESIGN.md, Each frame on its own, "Its VAE plan, a frame's", decided on
# 2026-12-01) ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("padded", "tiles"),
    [
        (OURS_1080, None),
        (OURS_1080, Tiles(832)),
        (OURS_4K, None),
        (OURS_4K, Tiles(1024)),
        (OURS_4K, Tiles(1792)),
        ((4352, 7680), None),
        ((4352, 7680), Tiles(512)),
    ],
)
def test_a_frame_alones_encode_is_a_pictures(padded: tuple[int, int], tiles: Tiles | None) -> None:
    # The same pass over one frame: one frame's share of the slice's figure, the frame through the
    # encoder's transform beside it at 6 bytes a pixel, no ENCODE_EXTRA; past the frame measured
    # (8K untiled) the slice's own figure, as a picture's. Under the slice's figure every time.
    for resident, swapped in ((0, 0), (None, 10), (3, 20)):
        frame = peaks.frame_encode_peak(padded, tiles, resident, swapped)
        assert frame == peaks.picture_encode_peak(padded, tiles, resident, swapped)
        models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(resident, swapped)
        ratio = peaks.one_frame_ratio(tiles, 0, padded)
        fit = peaks._fit(padded, tiles, 0)  # pyright: ignore[reportPrivateUsage]
        assert frame == round(ratio * fit) + 6 * padded[0] * padded[1] + models
        assert frame < peaks.encode_peak(padded, tiles, resident, swapped)


def test_a_frame_alones_decode_untiled_holds_its_correction_beside_the_pass() -> None:
    # Untiled, the decode is streamed and open while its one slice is corrected (shot_pass._correct
    # inside _slices), where a picture's decode is closed first: the pass and the correction of
    # one frame together. Without split, the pass alone, a picture's.
    models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    for padded, output in ((OURS_1080, (1080, 1920)), (OURS_4K, (2160, 3840))):
        fit = peaks._fit(padded, None, 1)  # pyright: ignore[reportPrivateUsage]
        pass_ = round(peaks.one_frame_ratio(None, 1, padded) * fit)
        term = peaks.colour_one_frame(padded, output)
        corrected = peaks.frame_decode_peak(padded, output, None, 0, 0, split=True)
        assert corrected == pass_ + term + models
        assert corrected > peaks.picture_decode_peak(padded, output, None, 0, 0, split=True)
        plain = peaks.frame_decode_peak(padded, output, None, 0, 0)
        assert plain == pass_ + models == peaks.picture_decode_peak(padded, output, None, 0, 0)
    # 1080p: 0.21 of the fit, 7.33 GiB, and the correction of one frame, 0.21 GiB: 7.54 GiB above
    # the models, against the slice's 35.63 (the correction of 5 frames, 0.70 GiB, beside it).
    above = peaks.frame_decode_peak(OURS_1080, (1080, 1920), None, 0, 0, split=True) - models
    assert round(above / GIB, 2) == 7.54
    slice_ = peaks.decode_peak(OURS_1080, (1080, 1920), None, 0, 0, split=True) - models
    assert round(slice_ / GIB, 2) == 35.63


def test_a_frame_alones_decode_tiled_takes_the_larger_of_the_pass_and_its_correction() -> None:
    # Tiled, the tiles' working memory is gone before the first slice is handed on: the larger, as
    # a picture's and as a video's tiled decode count it (8K in 512-px tiles: the correction).
    padded, output = (4352, 7680), (4320, 7680)
    models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    for tiles in (Tiles(512), Tiles(1024), Tiles(2048)):
        frame = peaks.frame_decode_peak(padded, output, tiles, 0, 0, split=True)
        assert frame == peaks.picture_decode_peak(padded, output, tiles, 0, 0, split=True)
        pass_ = peaks.frame_decode_peak(padded, output, tiles, 0, 0)
        assert frame == max(pass_ - models, peaks.colour_one_frame(padded, output)) + models
    assert peaks.frame_decode_peak(padded, output, Tiles(512), 0, 0, split=True) == (
        peaks.colour_one_frame(padded, output) + models
    )


def test_a_frame_alones_decode_is_under_the_slices_figure_and_past_the_measured_its_fit() -> None:
    # Every tile side the planner makes, at 1080p and 4K, with the correction: under the slice's
    # figure (the slice's ratio being 1 and its correction five frames'). Past the frame measured
    # (8K untiled) and past the largest side, the slice's own fit, the correction one frame's.
    for padded, output in ((OURS_1080, (1080, 1920)), (OURS_4K, (2160, 3840))):
        largest = min(peaks.TILE_MAX, (max(padded) - 1) // 64 * 64)
        for tiles in (None, *(Tiles(side) for side in range(512, largest + 1, 64))):
            for split in (False, True):
                frame = peaks.frame_decode_peak(padded, output, tiles, 0, 0, split)
                assert frame < peaks.decode_peak(padded, output, tiles, 0, 0, split), (
                    padded,
                    tiles,
                )
    eight_k, output = (4352, 7680), (4320, 7680)
    models = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, 0)
    fit = peaks._fit(eight_k, None, 1)  # pyright: ignore[reportPrivateUsage]
    assert peaks.frame_decode_peak(eight_k, output, None, 0, 0, split=True) == (
        round(fit) + peaks.colour_one_frame(eight_k, output) + models
    )
    pinned = Tiles(2304)
    fit = peaks._fit(OURS_4K, pinned, 1)  # pyright: ignore[reportPrivateUsage]
    assert peaks.frame_decode_peak(OURS_4K, (2160, 3840), pinned, 0, 0) == round(fit) + models


# ---- The DiT's and the VAE's working set, and the reserve by the step (DESIGN.md, Allocator, Small
# cards, decided 2026-11-06) ------------------------------------------------------------------


@pytest.mark.parametrize("dit_model", peaks.DITS, ids=lambda found: found.name)
@pytest.mark.parametrize("swapped", [0, 12, 36])
@pytest.mark.parametrize("vae_in_dit", [True, False])
@pytest.mark.parametrize(("padded", "latents"), [(OURS_1080, 1), (OURS_1080, 5), (OURS_4K, 3)])
def test_the_dits_peak_is_what_is_resident_plus_its_working_set(
    dit_model: weights.Architecture,
    swapped: int,
    vae_in_dit: bool,
    padded: tuple[int, int],
    latents: int,
) -> None:
    resident = peaks.loaded(dit_model) - peaks.swapped_saving(dit_model, swapped)
    if not vae_in_dit:
        resident -= peaks.VAE_WEIGHTS
    working = peaks.dit_working(padded, latents, dit_model)
    peak = peaks.dit_peak(padded, latents, swapped, vae_in_dit, dit_model)
    # dit_peak rounds the whole sum, dit_working its own part: within the byte.
    assert abs(peak - (resident + working)) <= 1


@pytest.mark.parametrize("dit_model", peaks.DITS, ids=lambda found: found.name)
def test_the_working_set_follows_the_tokens_the_windows_and_the_formats_buffers(
    dit_model: weights.Architecture,
) -> None:
    # The same window in each format: the fp16 fit's terms, plus the scratch of int8's or the
    # GGUF's linear, and no weight in it (the fp16 file's 15 GiB are not in 4 GiB of window).
    working = peaks.dit_working(OURS_1080, 5, dit_model)
    windows = peaks.attention_windows(OURS_1080, 5)
    buffers = (
        peaks.INT8_BUFFERS
        if dit_model == peaks.INT8
        else peaks.GGUF_BUFFERS
        if dit_model.layout == weights.GGUF
        else 0
    )
    expected = (
        peaks.DIT_ATTENTION
        + buffers
        + peaks.PER_TOKEN * peaks.tokens(OURS_1080, 5)
        + peaks.PER_WINDOW * windows
    )
    assert working == round(expected)
    assert 2 * GIB < working < 6 * GIB


def test_the_working_set_refuses_what_the_peak_refuses() -> None:
    with pytest.raises(ValueError, match="DiT"):
        peaks.dit_working(OURS_1080, 1, weights.VAE)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("dit_model", peaks.DITS, ids=lambda found: found.name)
@pytest.mark.parametrize("swapped", [0, 12, 36])
@pytest.mark.parametrize("resident", [None, 0])
def test_a_vae_passes_working_set_is_its_peak_over_the_models_resident_in_its_phase(
    dit_model: weights.Architecture, swapped: int, resident: int | None
) -> None:
    there = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(resident, swapped, dit_model)
    encode = peaks.encode_peak(OURS_1080, None, resident, swapped, dit_model=dit_model)
    decode = peaks.decode_peak(OURS_1080, HD, Tiles(1024), resident, swapped, dit_model=dit_model)
    assert peaks.vae_working(encode, resident, swapped, dit_model) == encode - there
    assert peaks.vae_working(decode, resident, swapped, dit_model) == decode - there
    # The pass's own terms and nothing resident: the encode over the fit and its extra.
    assert peaks.vae_working(encode, resident, swapped, dit_model) == (
        round(peaks._fit(OURS_1080, None, 0)) + peaks.ENCODE_EXTRA  # pyright: ignore[reportPrivateUsage]
    )


# The reserve's rule: max(floor, share x P) beyond a step's peak, by the step and the allocator.
SEGMENT_RULES = {
    peaks.DIT_PHASE: (peaks.DIT_RESERVE_FLOOR, peaks.DIT_RESERVE_SHARE),
    peaks.ENCODE_PHASE: (peaks.VAE_RESERVE_FLOOR, peaks.VAE_RESERVE_SHARE),
    peaks.DECODE_PHASE: (peaks.VAE_RESERVE_FLOOR, peaks.VAE_RESERVE_SHARE),
}


def test_the_reserves_figures_are_designs() -> None:
    # DESIGN.md, Allocator, Small cards: max(0.6, 0.33 x P) beyond a DiT step (design's ruling of
    # 2026-11-07), max(1.25, 0.2 x P) beyond a VAE pass under the segments; the pool's: 0.24 x P
    # and 0.35 x P.
    assert peaks.DIT_RESERVE_FLOOR == round(0.6 * GIB) == peaks.MARGIN
    assert peaks.VAE_RESERVE_FLOOR == round(1.25 * GIB) == peaks.VAE_ROOM
    assert (peaks.DIT_RESERVE_SHARE, peaks.VAE_RESERVE_SHARE) == (0.33, 0.2)
    assert (peaks.POOL_DIT, peaks.POOL_VAE) == (0.24, 0.35)
    assert peaks.POOL_DIT_FLOOR == round(0.85 * GIB)


@pytest.mark.parametrize("phase", peaks.PHASES)
def test_under_the_segments_a_step_is_left_the_larger_of_its_floor_and_its_share(
    phase: str,
) -> None:
    floor, share = SEGMENT_RULES[phase]
    # The share passes the floor at P = floor / share: on each side of it.
    edge = floor / share
    for working in (0, GIB // 4, round(edge) - 1000):
        assert peaks.reserve(phase, working, memory.SEGMENTS) == floor
    # (the DiT's share is capped at 4.5 GiB, from P of 13.6: its own test)
    for working in (round(edge) + 1000, 8 * GIB, 14 * GIB, 20 * GIB, 60 * GIB):
        want = round(share * working)
        if phase == peaks.DIT_PHASE:
            want = min(want, peaks.DIT_RESERVE_CAP)
        assert peaks.reserve(phase, working, memory.SEGMENTS) == want > floor
    # Continuous at the edge, to a byte or two.
    assert abs(peaks.reserve(phase, round(edge), memory.SEGMENTS) - floor) <= 1


# The DiT's wants under the segments, every block swapped, the VAE away, torch held 4.5 GiB under
# the card's free memory (hold_probe.py's scans, RTX 5090, 1080p): (date, DiT file, latents, P,
# the least room at the usual speed), GiB. 2026-11-06, impl-place, by 0.25 GiB; 2026-11-07,
# impl-place-2, by 0.05 GiB within 5% of the roomy runs' speed.
DIT_WANTS = [
    ("2026-11-06", "int8", 19, 9.34, 3.0),
    ("2026-11-06", "int8", 27, 13.21, 4.0),
    ("2026-11-06", "int8", 31, 15.14, 3.25),
    ("2026-11-07", "int8", 19, 9.343, 2.70),
    ("2026-11-07", "int8", 27, 13.212, 3.95),
    ("2026-11-07", "fp16", 19, 9.342, 2.80),
    ("2026-11-07", "fp16", 27, 13.211, 4.05),
]


@pytest.mark.parametrize(("date", "dit", "latents", "working", "want"), DIT_WANTS)
def test_under_the_segments_the_dits_reserve_covers_every_want_measured_by_0_04_gib(
    date: str, dit: str, latents: int, working: float, want: float
) -> None:
    # Design's ruling of 2026-11-07: the share covers every want either session measured, the two
    # sessions 0.30 GiB apart on the same window (int8, 19 latents), by 0.04 GiB at least.
    left = peaks.reserve(peaks.DIT_PHASE, round(working * GIB), memory.SEGMENTS)
    assert left >= round((want + 0.04) * GIB), (date, dit, latents, gib(left))


def test_the_dits_share_is_the_least_to_two_decimals_that_covers_every_want() -> None:
    # 0.32 leaves the 2026-11-06 int8 19-latent window 2.99 GiB, under its 3.0.
    def covers(share: float) -> bool:
        return all(
            min(share * working, gib(peaks.DIT_RESERVE_CAP)) >= want + 0.04
            for _, _, _, working, want in DIT_WANTS
        )

    assert covers(peaks.DIT_RESERVE_SHARE) and not covers(round(peaks.DIT_RESERVE_SHARE - 0.01, 2))


def test_the_dit_reserve_is_capped_at_4_5_gib_and_the_vae_passes_are_not() -> None:
    # hold_probe.py's scan, 2026-11-06: the DiT's want stops growing past 27 latents (P 13.21
    # GiB), so max(0.6, min(0.33 x P, 4.5)); 0.33 x P is 4.5 GiB from P of 13.6 GiB (4.5 / 0.33
    # = 13.64).
    cap = round(4.5 * GIB)
    assert peaks.DIT_RESERVE_CAP == cap
    dit = peaks.DIT_PHASE
    under = round(13.6 * GIB)
    assert peaks.reserve(dit, under, memory.SEGMENTS) == round(0.33 * under) < cap
    for working in (round(13.64 * GIB) + GIB // 100, 20 * GIB, 100 * GIB):
        assert peaks.reserve(dit, working, memory.SEGMENTS) == cap
    assert peaks.reserve(dit, 0, memory.SEGMENTS) == round(0.6 * GIB)
    # The pool's DiT rule and the VAE passes' are not capped (0.2 x P is over 4.5 from P of 22.5).
    assert peaks.reserve(dit, 100 * GIB, memory.POOL) == round(0.24 * 100 * GIB)
    for phase in (peaks.ENCODE_PHASE, peaks.DECODE_PHASE):
        _, share = SEGMENT_RULES[phase]
        working = round(4.5 * GIB / share) + GIB
        assert peaks.reserve(phase, working, memory.SEGMENTS) > cap
        assert peaks.reserve(phase, 100 * GIB, memory.SEGMENTS) == round(share * 100 * GIB)


def test_under_the_pool_a_step_is_left_its_pools_share() -> None:
    floor_vae = peaks.VAE_RESERVE_FLOOR
    # The DiT's: max(0.85, 0.24 x P), measured (hold_probe.py's scan, 2026-11-06): the pool held
    # beyond the peak at each rung is covered, by 0.03 GiB at the least.
    scan = [(0.59, 0.35), (1.55, 0.74), (2.51, 0.71), (3.51, 0.811), (5.47, 1.22), (9.34, 1.70)]
    scan.append((2.03, 0.80))
    for working, held in scan:
        left = peaks.reserve(peaks.DIT_PHASE, round(working * GIB), memory.POOL)
        assert left >= round((held + 0.03) * GIB) - GIB // 1000, (working, held)
    # Its floor met at P = 0.85 / 0.24 = 3.54 GiB, on each side.
    edge = round(0.85 / 0.24 * GIB)
    assert peaks.reserve(peaks.DIT_PHASE, edge - 1000, memory.POOL) == round(0.85 * GIB)
    assert peaks.reserve(peaks.DIT_PHASE, edge + 1000, memory.POOL) == round(0.24 * (edge + 1000))
    assert peaks.reserve(peaks.DIT_PHASE, 10 * GIB, memory.POOL) == round(2.4 * GIB)
    # A VAE pass: max(1.25, 0.35 x P), met at P of 3.57 GiB.
    for phase in (peaks.ENCODE_PHASE, peaks.DECODE_PHASE):
        assert peaks.reserve(phase, 3 * GIB, memory.POOL) == floor_vae
        assert peaks.reserve(phase, 4 * GIB, memory.POOL) == round(0.35 * 4 * GIB)
        assert peaks.reserve(phase, 30 * GIB, memory.POOL) == round(0.35 * 30 * GIB)


@pytest.mark.parametrize("working", [0, GIB, 5 * GIB, 40 * GIB])
def test_under_torchs_own_allocator_without_the_segments_the_plan_leaves_what_it_always_did(
    working: int,
) -> None:
    # The flat memory.RESERVE is off the counted figure already (memory.counted); beyond a
    # peak a window is left nothing more, and a VAE pass its room, whatever its size.
    assert peaks.reserve(peaks.DIT_PHASE, working, memory.PLAIN) == 0
    assert peaks.reserve(peaks.ENCODE_PHASE, working, memory.PLAIN) == peaks.VAE_ROOM
    assert peaks.reserve(peaks.DECODE_PHASE, working, memory.PLAIN) == peaks.VAE_ROOM


def test_the_reserve_refuses_a_phase_or_an_allocator_it_does_not_know() -> None:
    with pytest.raises(ValueError, match="phase"):
        peaks.reserve("window", GIB, memory.SEGMENTS)
    with pytest.raises(ValueError, match="allocator"):
        peaks.reserve(peaks.DIT_PHASE, GIB, "async")


def test_a_measured_margin_counts_where_it_is_larger_than_the_rules_share() -> None:
    # The probe's allocator margin (a share of P, Reading.margin) is read, not measured (probe.py):
    # peaks.reserve counts the larger of it and the rule's share for SEGMENTS and POOL, never
    # under the floor, and PLAIN's flat reserve takes none. P of 10 GiB: the rule's DiT share
    # is 0.33 (3.3 GiB) under SEGMENTS, 0.24 (2.4) under the pool; the VAE's 0.2 and 0.35.
    working = 10 * GIB
    for allocator, phase, rule in (
        (memory.SEGMENTS, peaks.DIT_PHASE, 0.33),
        (memory.SEGMENTS, peaks.ENCODE_PHASE, 0.2),
        (memory.POOL, peaks.DIT_PHASE, 0.24),
        (memory.POOL, peaks.DECODE_PHASE, 0.35),
    ):
        base = peaks.reserve(phase, working, allocator)
        assert base == round(rule * working)
        # Under the rule, and equal to it: the plan is the rule's.
        assert peaks.reserve(phase, working, allocator, rule / 2) == base
        assert peaks.reserve(phase, working, allocator, rule) == base
        assert peaks.reserve(phase, working, allocator, None) == base
        # Over it: the margin's share, in bytes the larger, one way or the other never less.
        assert peaks.reserve(phase, working, allocator, 0.5) == round(0.5 * working) > base
        assert peaks.reserve_terms(phase, allocator, 0.5)[1] == 0.5
        # A small P stays at its floor under a margin that does not lift it above.
        floor = peaks.reserve_terms(phase, allocator)[0]
        assert peaks.reserve(phase, GIB // 100, allocator, 0.5) == max(
            floor, round(0.5 * GIB / 100)
        )
        assert peaks.reserve(phase, 0, allocator, 0.5) == floor
    for phase in peaks.PHASES:
        assert peaks.reserve(phase, working, memory.PLAIN, 0.9) == peaks.reserve(
            phase, working, memory.PLAIN
        )


# The decoder's tail a frame at a time (peaks.tail_ratio, decode_peak's `tail`): the plan's first
# rung. The shipped tail's allocated peaks against the plain decoder's (an RTX 5090, 2026-11-06,
# hold_probe.py's decode of 5 latents at 1080p, the DiT off the GPU), GiB, the VAE's 0.50 under
# both, by tile side: plain, tail; written out here, not read from peaks.py.
TAIL_TABLE = {
    512: (6.385, 4.704),
    576: (7.946, 5.815),
    640: (8.587, 6.574),
    704: (10.287, 7.845),
    768: (11.602, 9.237),
    832: (12.797, 10.337),
    896: (14.599, 11.304),
    960: (16.174, 12.890),
    1024: (17.949, 14.164),
    1088: (20.147, 15.924),
}


def table_ratio(side: int) -> float:
    plain, tail = TAIL_TABLE[side]
    return (tail - 0.50) / (plain - 0.50)


@pytest.mark.parametrize("side", sorted(TAIL_TABLE))
def test_the_tail_s_ratio_is_the_measured_one_at_each_measured_side(side: int) -> None:
    assert peaks.tail_ratio(side) == pytest.approx(table_ratio(side), abs=1e-12)
    # 0.71 to 0.80 of the plain decode's peak above the weights.
    assert 0.71 <= peaks.tail_ratio(side) <= 0.80


def test_the_tail_s_ratio_off_the_measured_sides() -> None:
    # Above the largest side measured and untiled: the largest ratio measured (832 px's), so that
    # no prediction there takes less than a measured side does; under 512 px, 512's.
    largest = max(table_ratio(side) for side in TAIL_TABLE)
    assert largest == pytest.approx(table_ratio(832), abs=1e-12)
    for side in (None, 1152, 1280, 2048, 1025):
        assert peaks.tail_ratio(side) == pytest.approx(largest, abs=1e-12), side
    assert peaks.tail_ratio(256) == peaks.tail_ratio(1) == pytest.approx(table_ratio(512))


@pytest.mark.parametrize("side", sorted(TAIL_TABLE))
def test_the_tail_s_prediction_is_at_or_over_its_measured_peak(side: int) -> None:
    # The plan's figure for the measured pass (the DiT away, every block swapped: the VAE's weights
    # and the DiT's buffers counted, which the measure's 0.50 holds the first of), at or over the
    # tail's allocated peak at each side.
    padded, output = padded_size((1080, 1920)), output_size((1080, 1920))
    predicted = peaks.decode_peak(padded, output, Tiles(side), 0, peaks.BLOCKS, tail=True)
    assert predicted / GIB >= TAIL_TABLE[side][1], (side, predicted / GIB)


@pytest.mark.parametrize("side", [512, 576, 640, 768, 1024, 1280])
def test_the_tail_takes_the_ratio_of_the_decodes_peak_above_the_weights(side: int) -> None:
    padded, output = padded_size((1080, 1920)), output_size((1080, 1920))
    tiles = Tiles(side)
    # The DiT away (resident 0, every block swapped): the VAE's weights and the DiT's buffers.
    plain = peaks.decode_peak(padded, output, tiles, 0, peaks.BLOCKS)
    tail = peaks.decode_peak(padded, output, tiles, 0, peaks.BLOCKS, tail=True)
    resident = peaks.VAE_WEIGHTS + peaks.dit_on_gpu(0, peaks.BLOCKS)
    assert tail - resident == pytest.approx((plain - resident) * peaks.tail_ratio(side), abs=1)
    assert tail < plain
    # What is resident beside the VAE is no part of the ratio: the DiT kept adds the same bytes.
    kept = peaks.decode_peak(padded, output, tiles, None, 0, tail=True)
    assert kept - tail == peaks.dit_on_gpu(None, 0) - peaks.dit_on_gpu(0, peaks.BLOCKS)
    # The default and tail=False are the plain decode.
    assert peaks.decode_peak(padded, output, tiles, 0, peaks.BLOCKS, tail=False) == plain


def test_the_tail_is_the_measured_512_px_peak_within_a_few_hundredths_of_a_gib() -> None:
    # place-study's 4.70 GiB allocated (the DiT off the GPU, the VAE's 0.50 in it): the plan's
    # figure for the same pass, the weights and the DiT's buffers counted.
    padded, output = padded_size((1080, 1920)), output_size((1080, 1920))
    figure = peaks.decode_peak(padded, output, Tiles(512), 0, peaks.BLOCKS, tail=True)
    assert figure / GIB == pytest.approx(4.70, abs=0.10)
    assert peaks.decode_peak(padded, output, Tiles(512), 0, peaks.BLOCKS) / GIB == pytest.approx(
        6.39, abs=0.10
    )


def test_the_tail_leaves_the_colour_corrections_term_alone() -> None:
    padded, output = padded_size((2160, 3840)), output_size((2160, 3840))
    for tiles in (None, Tiles(1024)):
        plain = peaks.decode_peak(padded, output, tiles, split=True)
        tail = peaks.decode_peak(padded, output, tiles, split=True, tail=True)
        without = peaks.decode_peak(padded, output, tiles, split=False, tail=True)
        # Untiled, the term is added to the pass's: the tail lowers the pass, not the term.
        if tiles is None:
            term = peaks.decode_peak(padded, output, tiles, split=True) - peaks.decode_peak(
                padded, output, tiles
            )
            assert tail - without == term
        assert tail < plain


@pytest.mark.parametrize("allocator", [memory.SEGMENTS, memory.POOL, memory.PLAIN])
def test_the_least_room_replaces_the_vae_floor_alone(allocator: str) -> None:
    least = peaks.VAE_ROOM_LEAST
    assert least == round(0.5 * GIB)
    for phase in (peaks.ENCODE_PHASE, peaks.DECODE_PHASE):
        _floor, share = peaks.reserve_terms(phase, allocator)
        lowered = peaks.reserve_terms(phase, allocator, None, least)
        assert lowered == (least, share)
        # P under the floor's edge: 0.5 GiB; over it the share, unchanged.
        assert peaks.reserve(phase, 0, allocator, None, least) == least
        big = 40 * GIB
        assert (
            peaks.reserve(phase, big, allocator, None, least)
            == peaks.reserve(phase, big, allocator)
            or share == 0.0
        )
    # A DiT step's rule is not touched, and None is the rule's own.
    assert peaks.reserve_terms(peaks.DIT_PHASE, allocator, None, least) == peaks.reserve_terms(
        peaks.DIT_PHASE, allocator
    )
    assert peaks.reserve(peaks.DECODE_PHASE, GIB, allocator, None, None) == peaks.reserve(
        peaks.DECODE_PHASE, GIB, allocator
    )


# ---- The tiles remembered while a search runs (tiles_remembered) ---------------------------------


def _tiled_figures() -> list[int]:
    """Every tiled pass of both kinds over 1080p's, 4K's and an odd frame's padding, at each tile
    side the planner takes, in bytes."""
    found: list[int] = []
    for padded in (OURS_1080, OURS_4K, padded_size((1036, 1844))):
        for side in range(peaks.TILE_MIN, peaks.TILE_MAX + 1, peaks.TILE_STEP):
            if not peaks.covers(padded, Tiles(side)):
                for column in (0, 1):
                    found.append(round(peaks._fit(padded, Tiles(side), column)))  # pyright: ignore[reportPrivateUsage]
    return found


def test_the_tiles_remembered_change_no_figure() -> None:
    plain = _tiled_figures()
    with peaks.tiles_remembered():
        assert _tiled_figures() == plain  # made and remembered
        assert _tiled_figures() == plain  # read from the memo
        remembered = peaks._remembered_tile  # pyright: ignore[reportPrivateUsage]
        assert remembered is not None
        assert remembered.cache_info().hits > 0  # pyright: ignore[reportFunctionMemberAccess]
        assert remembered.cache_info().maxsize == peaks.TILE_MEMO  # pyright: ignore[reportFunctionMemberAccess]
    assert _tiled_figures() == plain


def test_the_tiles_remembered_are_the_searchs_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    # Dropped at the end, the outer memo serving a nested search, and a figure set between two
    # searches read by the second: the memo never outlives its search.
    with peaks.tiles_remembered():
        outer = peaks._remembered_tile  # pyright: ignore[reportPrivateUsage]
        with peaks.tiles_remembered():
            assert peaks._remembered_tile is outer  # pyright: ignore[reportPrivateUsage]
        assert peaks._remembered_tile is outer  # pyright: ignore[reportPrivateUsage]
        before = _tiled_figures()
    assert peaks._remembered_tile is None  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(peaks, "CUT_OFF_EXTRA", peaks.CUT_OFF_EXTRA + GIB)
    with peaks.tiles_remembered():
        after = _tiled_figures()
    assert after != before and after == _tiled_figures()
    with pytest.raises(RuntimeError), peaks.tiles_remembered():
        raise RuntimeError
    assert peaks._remembered_tile is None  # pyright: ignore[reportPrivateUsage]
