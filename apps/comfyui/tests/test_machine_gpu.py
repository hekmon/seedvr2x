"""The nodes' reading of the machine on a real card (models.read_hardware, unfaked): the card
ComfyUI runs on read as one the nodes run on (CUDA, bfloat16, its own memory, Linux or Windows, code
in torch's build for its compute capability), and
models.refuse_unsupported passing on it. Every other test of the nodes reads a stand-in machine
(conftest's a_supported_machine), so without this the reading of a CUDA build's card would first
run at a user's (design's check of impl-nodes-9).

From apps/comfyui/, a few seconds, no model; natively on Windows as under Linux and WSL2:

    CUDA_VISIBLE_DEVICES=0 uv run --project ../seedvr2x pytest -m gpu -p no:cacheprovider -s \\
        tests/test_machine_gpu.py"""

import sys

import pytest
import torch
from comfyui import models
from standins import KEPT_HARDWARE, REAL_HARDWARE

from seedvr2x import memory


@pytest.mark.gpu
def test_the_card_is_read_as_one_the_nodes_run_on(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA: torch finds no CUDA device")
    found = REAL_HARDWARE()
    print(f"\n{found}")
    assert found.platform == sys.platform and found.platform in ("linux", "win32")
    assert found.hip is False and found.device_type == "cuda" and found.cuda is True
    assert found.bf16 is True, "the card computes in bfloat16"
    assert found.integrated is False, "the card has its own memory"
    assert found.name == torch.cuda.get_device_name(found.index)
    # torch's build carries code that runs on the card (the library's memory.runs_on): a cu126
    # build on an RTX 50 card is refused there, its arch list and capability printed above.
    assert found.capability == torch.cuda.get_device_capability(found.index)
    assert found.arches == tuple(torch.cuda.get_arch_list())
    assert found.cuda_build == torch.version.cuda
    assert memory.runs_on(found.arches, found.capability), "torch's build runs on the card"
    # The check on the reading kept for the process, as the nodes call it: it passes.
    monkeypatch.setattr(models, "hardware", KEPT_HARDWARE)
    models.refuse_unsupported()
    assert models.hardware() == found
