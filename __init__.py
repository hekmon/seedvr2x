"""seedvr2x's nodes for ComfyUI, where ComfyUI's registry and its Manager install this repository.

ComfyUI imports this folder from its custom_nodes directory, keyed by the folder's full path: this
file only puts the library beside the nodes on Python's path and imports the nodes from
apps/comfyui/, where all of their code is (DESIGN.md, Repository and apps, the nodes). apps/ holds
no __init__.py: Python takes it as a namespace package inside this one (PEP 420), so the relative
import below finds apps/comfyui/ whatever this folder is called.
"""

import sys
from pathlib import Path

# The library, `seedvr2x`, ships in core/ beside the nodes, never from PyPI (DESIGN.md, Repository
# and apps, the nodes): first on the path, so that the nodes import the copy they were tested
# with, before any other in ComfyUI's environment (the hand install's of before, say).
_CORE = str(Path(__file__).resolve().parent / "core")
if __name__ == "seedvr2x":
    # Imported under the library's own name (a custom_nodes folder on the path, say), this package
    # would stand in for the library, and the nodes' `import seedvr2x` would find it.
    raise ImportError(
        f"seedvr2x's nodes were imported as the module 'seedvr2x', which is the name of their"
        f" library ({_CORE}): rename their folder in custom_nodes, to seedvr2x-nodes say"
    )
if sys.path[:1] != [_CORE]:
    sys.path.insert(0, _CORE)

from .apps.comfyui import comfy_entrypoint  # noqa: E402

__all__ = ["comfy_entrypoint"]
