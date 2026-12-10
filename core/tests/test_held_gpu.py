"""The loader with passes.HELD on the real weights (seedvr2x/model.py: load_models, Models.place,
Models.release), on a card: test_held.py's toys are simulated streams, this is the hardware, in the
manner of test_placement.py. seedvr2x's sharp 7B in fp16 and its VAE are loaded once for HELD (every
weight in a pinned host copy, none on the device) and placed in turn for two plans, a small
picture's `still.upscale` run under each, then released. Each output is equal bit for bit to the
same picture's through models loaded directly for that plan (`load_models(..., plan)`), and after
each release nothing of the models is on the card: no parameter, buffer or text embedding of
theirs on a device (test_held.py's `strays`) and `torch.cuda.memory_allocated` back to its figure
before the load, within SLACK, torch's cache emptied as `Models.release` and
`torch.cuda.empty_cache` do.

The two plans, by hand with the fields test_held.py sets, the way a planner gives them:
- the whole card: `ModelPlan()`, nothing swapped, nothing sent away, the VAE staying in the DiT's
  phase (what a roomy card's plan is); loaded directly the same plan;
- a small card's: `ModelPlan(swapped=24, resident_encode=0, resident_decode=0, vae_in_dit=False)`,
  24 of the 36 blocks streamed through the two slots, the DiT away in the VAE's phases and the VAE
  away in the DiT's.

The picture is 256 x 256 to 512 x 512 (one latent), untiled, corrected: the plans differ in where
the weights are, which changes no bit (test_placement.py), so the four outputs are equal; the test
holds each held output to its own plan's direct one, and the held cycles to each other.

One set of models at a time on the device: the held ones are dropped entirely (their pinned copies
too) before the direct ones are loaded, and each direct set is dropped before the next, so that
the 32 GB card never holds a 7B twice; the host holds one set of pinned copies at a time (15.8 GiB)
and each plan's direct load pins its own. Each compared pass follows a pass of the library's own
on the same models, as the other GPU tests run (AGENTS.md, "A clip of frames in memory": a cuDNN
workspace refused under a cap runs other kernels for the process's life; no cap is set here, and
the refused allocations are counted before and after the compared passes all the same).

`memory.startup` is not run, as test_placement.py's: torch's own allocator, the process's. Needs a
card (`-m gpu`), SEEDVR2X_MODEL_DIR with `seedvr2x_ema_7b_sharp_fp16.safetensors` and
`seedvr2x_ema_vae_fp16.safetensors`, and 16 GiB of host memory to pin. In a process of its own,
from core/:

    CUDA_VISIBLE_DEVICES=0 SEEDVR2X_MODEL_DIR=<the models' directory> \
        uv run --project ../apps/seedvr2x pytest -m gpu -p no:cacheprovider -s \
        tests/test_held_gpu.py

About 3 to 5 minutes on an RTX 5090 with the files in the system's cache, most of it three loads
of 16 GB (a first read of the files from a drive is slower); the passes are seconds each, the
swapped plan's a window streaming 24 blocks (10 GiB) over the link in under a second
(Models.enter's own figure for the whole DiT: 0.30 s)."""

import gc
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import torch
from stand_ins import cpu_models  # noqa: F401
from test_held import strays
from test_still import pipeline_models, stand_in_dit

from seedvr2x import model, still
from seedvr2x.frames import output_size, target_size
from seedvr2x.passes import HELD, ModelPlan

MODELS = os.environ.get("SEEDVR2X_MODEL_DIR")
DIT, VAE = "seedvr2x_ema_7b_sharp_fp16.safetensors", "seedvr2x_ema_vae_fp16.safetensors"

# What the allocator's rounding and a library's workspaces may leave on the card, as
# test_placement.py's.
SLACK = 64 << 20
SEED = 7
PICTURE, RESOLUTION = (256, 256), 512

PLANS = {
    "the whole card": ModelPlan(),
    "24 blocks swapped, the VAE away in the DiT's phase": ModelPlan(
        swapped=24, resident_encode=0, resident_decode=0, vae_in_dit=False
    ),
}


def scene(height: int, width: int, seed: int = 11) -> npt.NDArray[np.float32]:
    """A picture, (H, W, 3) float32 in [0, 1]: smooth gradients, discs, edges and a little noise,
    so that the decode and the colour correction have something to do."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    y /= height
    x /= width
    pixels = np.stack(
        [0.2 + 0.6 * x, 0.3 + 0.4 * y + 0.2 * np.sin(6 * x), 0.8 - 0.5 * x * y], axis=-1
    ).astype(np.float32)
    for _ in range(8):
        cy, cx, radius = rng.random(), rng.random(), 0.05 + 0.1 * rng.random()
        disc = (y - cy) ** 2 + (x - cx) ** 2 < radius**2
        pixels[disc] = rng.random(3, dtype=np.float32)
    pixels += 0.02 * rng.standard_normal(pixels.shape, dtype=np.float32)
    return np.clip(pixels, 0, 1).astype(np.float32)


def picture(
    models: model.Models, pixels: npt.NDArray[np.float32], target: tuple[int, int]
) -> npt.NDArray[np.float32]:
    """The picture through `models`, untiled and corrected, at the seed: the body both sides run."""
    return still.upscale(
        models, pixels, target, SEED, encode_tiles=None, decode_tiles=None, correct=True
    )


def same(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> bool:
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def differ(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> str:
    return f"{int((a != b).sum())} of {a.size} values differ, by at most {np.abs(a - b).max():.6f}"


def refused_allocations(device: torch.device) -> int | None:
    """The allocations torch's own allocator has refused so far on `device` (memory_stats'
    num_ooms), or None where the stats have no such key (cudaMallocAsync's)."""
    return torch.cuda.memory_stats(device).get("num_ooms")


def allocated(device: torch.device) -> int:
    torch.cuda.synchronize(device)
    return torch.cuda.memory_allocated(device)


def compared(
    models: model.Models,
    pixels: npt.NDArray[np.float32],
    target: tuple[int, int],
    device: torch.device | None = None,
) -> npt.NDArray[np.float32]:
    """A pass of the library's own, its output dropped, then the compared pass; on a card, no
    allocation refused while the compared pass runs."""
    picture(models, pixels, target)
    before = None if device is None else refused_allocations(device)
    out = picture(models, pixels, target)
    if device is not None:
        now = refused_allocations(device)
        assert before is None or now is None or now == before, (
            f"{now - before if now is not None and before is not None else 0} allocations were"
            " refused while the compared pass ran: a refused cuDNN workspace runs other kernels"
        )
    return out


def test_the_body_runs_on_the_cpu_with_the_stand_ins(
    cpu_models: model.Models,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The card's pass with the stand-in models of test_still.py: no typo left for the night. The
    # picture's target as the GPU test makes it, at a size the CPU runs in a moment.
    stand_in_dit(monkeypatch)
    models = pipeline_models(cpu_models)
    height, width = 24, 40
    target = target_size(width, height, Fraction(1), 48)
    pixels = scene(height, width)
    out = compared(models, pixels, target)
    assert out.shape == (*output_size(target), 3) and out.dtype == np.float32
    assert np.isfinite(out).all() and 0 <= out.min() and out.max() <= 1 and out.std() > 0.01
    assert same(out, picture(models, pixels, target))
    assert not same(out, picture(models, scene(height, width, seed=12), target))
    assert "values differ" in differ(out, out + 1)
    # The plans: the whole card's equals no HELD by identity, which only the loader's own makes
    # models kept (test_held.py).
    assert PLANS["the whole card"] == ModelPlan() and PLANS["the whole card"] is not HELD


@pytest.mark.gpu
def test_models_kept_and_placed_give_the_bits_of_models_loaded_for_the_plan() -> None:
    if not MODELS:
        pytest.skip(f"needs SEEDVR2X_MODEL_DIR, holding {DIT} and {VAE}")
    dit, vae = Path(MODELS) / DIT, Path(MODELS) / VAE
    if not (dit.is_file() and vae.is_file()):
        pytest.skip(f"needs {DIT} and {VAE} in SEEDVR2X_MODEL_DIR")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    device = torch.device("cuda", 0)
    target = target_size(PICTURE[1], PICTURE[0], Fraction(1), RESOLUTION)
    pixels = scene(*PICTURE)

    # The device's figure before the load, once a matrix product and a convolution have made the
    # libraries' own workspaces (cuBLAS's is torch's, and counted): what "back" is held to.
    square = torch.randn(64, 64, device=device).bfloat16()
    square @ square  # pyright: ignore[reportUnusedExpression]
    torch.nn.functional.conv3d(
        torch.randn(1, 4, 4, 8, 8, device=device).bfloat16(),
        torch.randn(4, 4, 3, 3, 3, device=device).bfloat16(),
    )
    gc.collect()
    torch.cuda.empty_cache()
    base = allocated(device)

    def back(said: str) -> None:
        gc.collect()
        torch.cuda.empty_cache()
        assert abs(allocated(device) - base) < SLACK, (said, allocated(device) - base)

    def drop(models: model.Models) -> None:
        """The models let go whole: what the device and the pinned copies hold goes with them."""
        model.forget(models)
        models.runner.dit = models.runner.vae = None
        models.placement = models.vae = models.parts = None

    # The models kept: every weight in a pinned copy, a plan placed on them in turn, A, B, A.
    held = model.load_models(dit, vae, device, None, HELD)
    assert held.parts is not None
    assert allocated(device) - base < SLACK, "a HELD load puts no weight on the device"
    kept: list[npt.NDArray[np.float32]] = []
    for name in (*PLANS, next(iter(PLANS))):
        held.place(PLANS[name])
        kept.append(compared(held, pixels, target, device))
        held.release()
        assert strays(held) == [], name
        back(f"released after {name}")
    assert same(kept[0], kept[2]), differ(kept[0], kept[2])
    drop(held)
    del held
    back("the held models dropped")

    # The same picture through models loaded for each plan directly, one set at a time.
    for index, (name, plan) in enumerate(PLANS.items()):
        direct = model.load_models(dit, vae, device, None, plan)
        out = compared(direct, pixels, target, device)
        drop(direct)
        del direct
        back(f"the models loaded for {name} dropped")
        assert out.shape == (*output_size(target), 3) and np.isfinite(out).all()
        assert same(kept[index], out), (name, differ(kept[index], out))
        print(f"\n{name}: {out.shape} bit for bit equal, held and direct")
