"""The configs' ${eval:...} expressions (vendor/configs_3b/main.yaml, configs_7b/main.yaml),
computed by the vendored loader's literal arithmetic under seedvr2x's own resolver name
(vendor/common/config.py), never by Python's eval: ComfyUI's registry prohibits eval and exec, and
a resolver named "eval" is global to ComfyUI's process, which other nodes share. The values are
those numz's eval resolver gave (compared on omegaconf 2.3.1 and 2.4.0, 2026-12-14), written out
here."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import seedvr2x
from seedvr2x.vendor.common import config

VENDOR = Path(seedvr2x.__file__).parent / "vendor"

# (num_layers, emb_dim): the DiT's blocks and 6 times its vid_dim.
SIZES = {"3b": (32, 15360), "7b": (36, 18432)}


@pytest.mark.parametrize("size", list(SIZES))
def test_the_configs_expressions_are_eval_s_values(size: str) -> None:
    layers, embedding = SIZES[size]
    resolved = OmegaConf.to_container(
        config.load_config(str(VENDOR / f"configs_{size}" / "main.yaml")), resolve=True
    )
    assert isinstance(resolved, dict)
    model = resolved["dit"]["model"]
    assert model["num_layers"] == layers
    assert model["emb_dim"] == embedding and type(model["emb_dim"]) is int
    assert model["block_type"] == layers * ["mmdit_sr"]
    # Tuples, as eval made them: the model's window functions take them as they are.
    assert model["window"] == layers * [(4, 3, 3)]
    assert all(type(each) is tuple for each in model["window"])
    assert model["window_method"] == layers // 2 * [
        "720pwin_by_size_bysize",
        "720pswin_by_size_bysize",
    ]


def test_no_eval_expression_is_left_in_a_loaded_config() -> None:
    for size in SIZES:
        text = (VENDOR / f"configs_{size}" / "main.yaml").read_text(encoding="utf-8")
        assert text.count("${eval:") == 4
        loaded = config.load_config(str(VENDOR / f"configs_{size}" / "main.yaml"))
        raw = OmegaConf.to_yaml(loaded)
        assert "${eval:" not in raw and raw.count("${" + config.RESOLVER + ":") == 4


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("6 * 3072", 18432),
        ("36 // 2 * ['a', 'b']", 18 * ["a", "b"]),
        ("2 * [(4,3,3)]", [(4, 3, 3), (4, 3, 3)]),
        ("-3 + 10 - 2", 5),
        ("1.5 * 2", 3.0),
    ],
)
def test_literal_arithmetic_is_computed(expression: str, value: object) -> None:
    assert config.arithmetic(expression) == value


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "open('x')",
        "x * 2",
        "(1).real",
        "[i for i in range(3)]",
        "2 ** 3",
        "{'a': 1}",
        "lambda: 1",
    ],
)
def test_anything_but_literal_arithmetic_is_refused(expression: str) -> None:
    with pytest.raises(ValueError, match="not literal arithmetic"):
        config.arithmetic(expression)


def test_the_resolver_is_seedvr2x_s_own_and_no_eval_one_is_made() -> None:
    """In a process of its own: another test, or another program's import, may have made one
    (numz's nodes register Python's eval as "eval"), which the library never replaces."""
    code = (
        "from omegaconf import OmegaConf\n"
        "from seedvr2x.vendor.common import config\n"
        "print(OmegaConf.has_resolver(config.RESOLVER), OmegaConf.has_resolver('eval'))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["True", "False"]
    assert config.RESOLVER == "seedvr2x.arithmetic"


def test_the_library_calls_neither_eval_nor_exec() -> None:
    """What ComfyUI's registry prohibits, in the library the nodes ship with: eval and exec
    named nowhere, called or passed, the vendored code included."""
    calls = []
    for path in Path(seedvr2x.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name) and node.id in ("eval", "exec"):
                calls.append(f"{path.name}:{node.lineno}")
    assert calls == []
