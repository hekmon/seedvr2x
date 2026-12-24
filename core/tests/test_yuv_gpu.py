"""seedvr2x/yuv.py's `to_rgb` on the card: every planar format of test_yuv.py's table in each range
it reads, its planes read by `yuv.reading` and moved to the card, converted there equal bit for bit
to the same conversion on the CPU (the division by a tensor on the frames' device, impl-video-2's M1
fix, which no card had run); and the conversion's memory on the card for a 1080p and a 4K frame,
printed for the planner, in no plan.

The comparison's body is a function of the device (`compare`), which the default suite runs once
with the CPU on both sides (the bits of the planes' two dtypes, the nodes' and an int32's, equal)
so that the card's first run meets no typo. `pytest -m gpu` (CUDA, nothing else needed, no model),
in a process of its own, from core/:

    CUDA_VISIBLE_DEVICES=0 uv run --project ../apps/seedvr2x pytest -m gpu -p no:cacheprovider \
        tests/test_yuv_gpu.py

A difference the night finds is reported to design, not made to pass: the expectation is bit for
bit, which the test states and the message gives in samples and codes."""

from typing import Any

import pytest
import torch
from test_yuv import DEPTH_AND_SUBSAMPLING

from seedvr2x.yuv import PIXEL_FORMATS, Reading, master_planes, reading, to_rgb

GIB = 1 << 30

# Three frames of 16 x 32: every subsampling of the table divides both sides (4:1:0's 4 by 4,
# 4:1:1's 4 columns), and each chroma plane holds several samples along each axis, so that the
# upsampling's interior and its edges are both met.
FRAMES, HEIGHT, WIDTH = 3, 16, 32
# The matrices' weights are constants of the same arithmetic; BT.709 and BT.2020 differ in both.
MATRICES = ("bt709", "bt2020nc")
# The sitings that move the taps: cosited left (the default), centred and cosited bottom.
LOCATIONS = ("left", "center", "bottom")


def device() -> torch.device:
    """The first CUDA device; the test is skipped without one."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return torch.device("cuda:0")


def tags(name: str) -> list[str]:
    """The ffprobe range tags `name` is read with: RGB and the JPEG family are full range by
    definition and refused tagged limited (yuv.reading), the rest read both."""
    return ["pc"] if PIXEL_FORMATS[name].family in ("rgb", "jpeg") else ["tv", "pc"]


def read_as(name: str, tag: str, matrix: str, location: str) -> Reading:
    return reading(name, WIDTH, HEIGHT, matrix, tag, location)


def planes_of(read: Reading, dtype: torch.dtype, seed: int) -> list[torch.Tensor]:
    """Random codes over the format's whole depth, (FRAMES, h, w) in each plane's own size, as
    test_yuv.py's `random_planes` draws them (that one reads its format tagged limited, which the
    full-range-only formats refuse)."""
    rows, columns = read.format.subsampling
    top = (1 << read.format.depth) - 1
    generator = torch.Generator().manual_seed(seed)
    shapes = [(HEIGHT, WIDTH)] + [(HEIGHT // rows, WIDTH // columns)] * 2
    return [torch.randint(0, top + 1, (FRAMES, *s), generator=generator).to(dtype) for s in shapes]


def dtypes(depth: int) -> list[torch.dtype]:
    """The planes' dtypes: the nodes' (Decoded.convert: uint8, or uint16 from the file's "<u2") and
    an int32's, which yuv.to_rgb takes as well."""
    return [torch.uint8 if depth == 8 else torch.uint16, torch.int32]


def differences(a: torch.Tensor, b: torch.Tensor) -> str:
    """How two outputs differ, in samples and 16-bit codes, for a failure's message."""
    different = a.view(torch.int32) != b.view(torch.int32)
    count = int(different.sum())
    worst = float((a - b).abs().max()) * 65535
    return f"{count} of {a.numel()} samples differ, by at most {worst:.3f} codes"


def compare(where: torch.device, name: str) -> int:
    """`name`'s conversion on `where` equal bit for bit to the CPU's, in each range it reads, every
    matrix and siting, each dtype; the planes made once on the CPU. Returns the cases compared."""
    cases = 0
    for tag in tags(name):
        for matrix in MATRICES:
            for location in LOCATIONS:
                read = read_as(name, tag, matrix, location)
                for dtype in dtypes(read.format.depth):
                    planes = planes_of(read, dtype, seed=cases)
                    expected = to_rgb(planes, read)
                    out = to_rgb([plane.to(where) for plane in planes], read)
                    assert out.device.type == where.type and out.dtype == torch.float32
                    assert out.shape == (FRAMES, HEIGHT, WIDTH, 3)
                    said = f"{name} {tag} {matrix} {location} {dtype}"
                    assert out.cpu().view(torch.int32).equal(expected.view(torch.int32)), (
                        said,
                        differences(out.cpu(), expected),
                    )
                    cases += 1
    return cases


@pytest.mark.parametrize("name", DEPTH_AND_SUBSAMPLING)
def test_the_conversion_on_the_cpu_is_the_same_for_the_nodes_dtype_and_an_int32s(
    name: str,
) -> None:
    # The body the card runs, with the CPU on both sides: no typo left for the night.
    assert compare(torch.device("cpu"), name) > 0
    # And the dtypes themselves: a uint8 or uint16 plane is the int32 plane of the same codes.
    read = read_as(name, tags(name)[0], "bt709", "left")
    native, wide = (planes_of(read, d, seed=5) for d in dtypes(read.format.depth))
    assert to_rgb(native, read).view(torch.int32).equal(to_rgb(wide, read).view(torch.int32))


# A division as the conversions make it: the dividend's dtype and device, and the divisor.
Division = tuple[torch.dtype, torch.device, object]


@pytest.fixture
def divisions(monkeypatch: pytest.MonkeyPatch) -> list[Division]:
    """Every true division of a tensor the test makes (`/` and `/=`), recorded and made."""
    found: list[Division] = []
    true, in_place = torch.Tensor.__truediv__, torch.Tensor.__itruediv__

    def divide(self: torch.Tensor, other: Any) -> torch.Tensor:
        found.append((self.dtype, self.device, other))
        return true(self, other)

    def divide_in_place(self: torch.Tensor, other: Any) -> torch.Tensor:
        found.append((self.dtype, self.device, other))
        return in_place(self, other)

    monkeypatch.setattr(torch.Tensor, "__truediv__", divide)
    monkeypatch.setattr(torch.Tensor, "__itruediv__", divide_in_place)
    return found


def on_the_frames_device(found: list[Division], where: torch.device) -> None:
    """Each division of the samples by a 0-dim float32 tensor on the frames' device `where`, never
    by a Python number, whose division CUDA makes a product with its reciprocal (the comment at
    yuv.to_rgb's end); but the taps' positions, float64, by the subsampling's factor, 1, 2 or 4,
    whose reciprocal is exact (yuv._taps)."""
    assert found
    for dtype, device, divisor in found:
        assert device == where, (dtype, device, divisor)
        if isinstance(divisor, torch.Tensor):
            assert divisor.ndim == 0 and divisor.dtype == torch.float32, (dtype, divisor)
            assert divisor.device == where, (dtype, divisor.device)
        else:
            assert dtype == torch.float64 and divisor in (1, 2, 4), (dtype, divisor)


@pytest.mark.parametrize("name", DEPTH_AND_SUBSAMPLING)
def test_every_division_of_to_rgb_is_by_a_tensor_on_the_frames_device(
    name: str, divisions: list[Division]
) -> None:
    # On the CPU both divide to the same bit, so the comparison above can't see a Python number
    # come back (impl-video-2's fix, held only by the card until the review of 2026-12-24): the
    # frames on the meta device, where every tensor the conversion makes is the frames' device's.
    where = torch.device("meta")
    for tag in tags(name):
        for location in LOCATIONS:
            read = read_as(name, tag, MATRICES[0], location)
            planes = [plane.to(where) for plane in planes_of(read, torch.int32, seed=0)]
            divisions.clear()
            out = to_rgb(planes, read)
            assert out.device == where
            on_the_frames_device(divisions, where)


def test_every_division_of_master_planes_is_by_a_tensor_on_the_frames_device(
    divisions: list[Division],
) -> None:
    where = torch.device("meta")
    out = master_planes(torch.zeros((FRAMES, HEIGHT, WIDTH, 3), device=where))
    assert out.device == where
    on_the_frames_device(divisions, where)


@pytest.mark.gpu
@pytest.mark.parametrize("name", DEPTH_AND_SUBSAMPLING)
def test_to_rgb_on_the_card_is_the_cpu_s_bit_for_bit(name: str) -> None:
    # Expected bit for bit (every step is an elementwise float32 operation or an index_select, and
    # the final division is by a tensor on the card): any difference goes to design, said as
    # samples and codes. Each case a few small frames, a fraction of a second on the RTX 5090.
    where = device()
    # A conversion of the library's own first, as the other GPU tests run one (AGENTS.md: a cuDNN
    # workspace refused under a cap runs other kernels; none is used here, the order is the rule).
    warm = read_as(name, tags(name)[0], "bt709", "left")
    to_rgb([plane.to(where) for plane in planes_of(warm, torch.int32, seed=0)], warm)
    assert compare(where, name) > 0


# The conversion's memory (the source frame, in no plan): a frame of 1080p and of 4K in 8-bit 4:2:0,
# 10-bit 4:2:0 and 16-bit 4:4:4, limited range, converted one frame at a time as Decoded.convert
# calls it (the planes' dtypes as it gives them).
SIZES = {"1080p": (1080, 1920), "4K": (2160, 3840)}
FORMATS = ("yuv420p", "yuv420p10le", "yuv444p16le")


@pytest.mark.gpu
@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("size", SIZES)
def test_the_conversion_s_memory_on_the_card_is_printed(
    name: str, size: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # The peak above what the call starts with (the frame's planes), and beside the output, for the
    # planner: the float32 planes of a frame (a luma plane, the chroma pair upsampled, three RGB
    # planes) and the taps. Asserts only that it ran: no plan counts this term yet. Each case is
    # one frame, a fraction of a second.
    where = device()
    height, width = SIZES[size]
    read = reading(name, width, height, "bt709", "tv", "left")
    rows, columns = read.format.subsampling
    dtype = torch.uint8 if read.format.depth == 8 else torch.uint16
    shapes = [(height, width)] + [(height // rows, width // columns)] * 2
    generator = torch.Generator().manual_seed(3)
    top = (1 << read.format.depth) - 1
    planes = [torch.randint(0, top + 1, (1, *s), generator=generator).to(dtype) for s in shapes]
    planes = [plane.to(where) for plane in planes]
    to_rgb(planes, read)  # a call first: its kernels loaded, its tensors freed
    torch.cuda.synchronize(where)
    torch.cuda.empty_cache()
    start = torch.cuda.memory_allocated(where)
    torch.cuda.reset_peak_memory_stats(where)
    out = to_rgb(planes, read)
    torch.cuda.synchronize(where)
    peak = torch.cuda.max_memory_allocated(where) - start
    held = sum(plane.numel() * plane.element_size() for plane in planes)
    made = out.numel() * out.element_size()
    with capsys.disabled():
        print(
            f"\n{name} {size} ({width}x{height}), one frame: peak {peak:,} bytes"
            f" ({peak / GIB:.3f} GiB) above the planes, {peak - made:,} bytes beside the output"
            f" ({(peak - made) / GIB:.3f} GiB); the planes {held:,} bytes ({held / GIB:.3f} GiB),"
            f" the output {made:,} bytes ({made / GIB:.3f} GiB)"
        )
    assert out.shape == (1, height, width, 3) and out.device.type == "cuda"
