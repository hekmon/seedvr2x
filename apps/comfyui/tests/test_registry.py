"""The repository's root as ComfyUI's registry and its installers take it (DESIGN.md, Repository
and apps, the nodes): pyproject.toml, __init__.py, requirements.txt and .comfyignore. The root
__init__.py loaded as ComfyUI loads a custom node, keyed by its folder's full path (its dots
replaced in the key) with the folder off sys.path (the nodes' __init__.py), in a process of its
own with the stand-in ComfyUI: the nodes' entrypoint, and the library from core/ beside them.
requirements.txt's rows at the library's ranges, none of ComfyUI's own packages among them; the
archive's exclusions leaving the nodes and the library in."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE = ROOT / "core"

# ComfyUI's own packages, which no row of the install names (DESIGN.md, Repository and apps).
COMFYUI_S = {"torch", "torchvision", "transformers", "huggingface-hub", "numpy", "pillow", "einops"}

LOAD = """
import importlib.util, pathlib, sys
folder = pathlib.Path(sys.argv[1]).resolve()
# The folder's full path, its dots made underscores: a dot in a module's name is a package
# separator, which the relative imports would split the path at ("github.com" in it, say).
name = sys.argv[2] if len(sys.argv) > 2 else str(folder).replace(".", "_")
spec = importlib.util.spec_from_file_location(
    name, folder / "__init__.py", submodule_search_locations=[str(folder)]
)
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
import seedvr2x
print(module.comfy_entrypoint.__module__)
print(pathlib.Path(seedvr2x.__file__).resolve())
print(sys.path[0])
"""


def load(*name: str) -> subprocess.CompletedProcess[str]:
    """The root folder loaded as ComfyUI loads a custom node, with the stand-in ComfyUI's modules on
    the path and neither the root, apps/ nor core/ on it."""
    environment = {
        **os.environ,
        "PYTHONPATH": str(HERE / "comfy_stand_in"),
        "CUDA_VISIBLE_DEVICES": "-1",
    }
    return subprocess.run(
        [sys.executable, "-c", LOAD, str(ROOT), *name],
        capture_output=True,
        text=True,
        env=environment,
        cwd=HERE,
        timeout=300,
    )


def split(requirement: str) -> tuple[str, str]:
    """(name, specifier) of a requirement written as the repository writes them."""
    found = re.fullmatch(r"([a-z0-9-]+)(.*)", requirement)
    assert found is not None, requirement
    return found[1], found[2]


def library_ranges() -> dict[str, str]:
    pyproject = tomllib.loads((CORE / "pyproject.toml").read_text(encoding="utf-8"))
    return dict(split(each) for each in pyproject["project"]["dependencies"])


def test_the_root_loads_the_nodes_and_the_library_beside_them() -> None:
    done = load()
    assert done.returncode == 0, done.stderr
    entrypoint, library, first = done.stdout.splitlines()[-3:]
    assert entrypoint.endswith(".apps.comfyui.nodes")
    assert Path(library) == CORE / "seedvr2x" / "__init__.py"
    assert Path(first) == CORE


def test_the_root_loaded_under_the_library_s_name_is_refused_in_words() -> None:
    done = load("seedvr2x")
    assert done.returncode != 0
    assert "seedvr2x's nodes were imported as the module 'seedvr2x'" in done.stderr
    assert "rename their folder in custom_nodes" in done.stderr


def test_the_rows_are_the_library_s_ranges_and_none_of_comfyui_s_packages() -> None:
    rows = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    ranges = library_ranges()
    named: dict[str, str] = {}
    for row in rows:
        # A row alone, as the installers pass each to pip: no comment, no option, no blank.
        assert re.fullmatch(r"[a-z0-9-]+[<>=!~][^#\s]*", row), row
        name, specifier = split(row)
        named[name] = specifier
    assert not named.keys() & COMFYUI_S
    assert all(named[name] == ranges[name] for name in named)
    # Every package of the library's but ComfyUI's own is a row.
    assert named.keys() == ranges.keys() - COMFYUI_S


def test_the_registry_s_fields() -> None:
    root = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project, comfy = root["project"], root["tool"]["comfy"]
    assert project["name"] == "seedvr2x" and "comfyui" not in project["name"].lower()
    core = tomllib.loads((CORE / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", project["version"])
    assert core["version"].removesuffix(".dev0") == project["version"]
    assert project["requires-python"] == core["requires-python"]
    assert (ROOT / project["license"]["file"]).is_file()
    assert project["dynamic"] == ["dependencies"]
    assert root["tool"]["setuptools"]["dynamic"]["dependencies"] == {"file": ["requirements.txt"]}
    assert project["urls"]["Repository"] == "https://github.com/hekmon/seedvr2x"
    assert set(project["classifiers"]) == {
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Environment :: GPU :: NVIDIA CUDA",
    }
    assert comfy["DisplayName"] == "seedvr2x" and comfy["requires-comfyui"].startswith(">=")


def test_the_archive_keeps_the_nodes_and_the_library() -> None:
    """Every file git tracks under core/seedvr2x and apps/comfyui (but its tests), and the root's,
    is kept: each entry is anchored at the root by its leading slash (gitignore's syntax: a name
    without one matches at any depth, and "models/" once left the library's vendor/models/ out)."""
    entries = [
        line
        for line in (ROOT / ".comfyignore").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert all(entry.startswith("/") for entry in entries), entries
    for entry in entries:
        assert (ROOT / entry.strip("/")).exists(), entry
    tracked = subprocess.run(
        ["git", "ls-files", "core/seedvr2x", "apps/comfyui", "LICENSE", "NOTICE"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )
    if tracked.returncode != 0:
        pytest.skip(f"no git repository at {ROOT}: {tracked.stderr.strip()}")
    files = [
        each for each in tracked.stdout.splitlines() if not each.startswith("apps/comfyui/tests/")
    ]
    assert "core/seedvr2x/vendor/models/dit_7b/nadit.py" in files

    def left_out(path: str) -> bool:
        return any(
            path.startswith(entry[1:]) if entry.endswith("/") else path == entry[1:]
            for entry in entries
        )

    assert [each for each in files if left_out(each)] == []
    assert left_out("apps/comfyui/tests/test_registry.py") and left_out("research/docs/x.md")
