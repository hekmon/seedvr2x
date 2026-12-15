"""seedvr2x's nodes for ComfyUI: seedvr2x Models, Cuts, Upscale Image and Upscale Video, which run
SeedVR2 with seedvr2x's own loaders and placement (the library, `seedvr2x`), and the value nodes
of the plan's settings (Tile, Blocks Swapped, Window Length).

ComfyUI imports a custom node's folder from its custom_nodes directory, whatever the folder is
called: it keys it by the folder's full path and loads its `__init__.py`. Installed from ComfyUI's
registry, that folder is the repository's root, whose `__init__.py` puts the library beside the
nodes, core/, on sys.path and imports this package. The folders are not on sys.path while they are
imported, so the modules import each other by relative imports.

The registration is V3, ComfyUI's current schema (`comfy_api`'s numbered v0_0_2, pinned for the
registry, latest's own objects at 0.45.4 and 0.48.2: `io.ComfyNode`, `io.Schema`,
`comfy_entrypoint`; the user, 2026-11-05): ComfyUI's own nodes use it, and its
documentation says new node features come to it alone, the older dictionaries
(NODE_CLASS_MAPPINGS) still loading. ComfyUI v0.44.0 marks `comfy_api.latest` unstable
(`STABLE = False`), which is one more reason for the list of versions the nodes are tested
against (README.md). The loader looks for NODE_CLASS_MAPPINGS first and for `comfy_entrypoint`
only where it finds none, so this module defines the entrypoint alone. The nodes' ids, once
published, are kept: a saved workflow names them.
"""

import logging

from . import console

# "[seedvr2x] " before each of seedvr2x's lines in ComfyUI's console, from the first (console.py),
# the library's lines at its import included.
console.install()

from .nodes import comfy_entrypoint  # noqa: E402

__all__ = ["comfy_entrypoint"]

# Said once, when ComfyUI loads the nodes, never at a run (the user, 2026-11-06): where the nodes
# stop and the command line begins. The repository's folder and its README, no address; the
# registry's archive leaves that folder out (.comfyignore), so the line says where it is not.
logging.getLogger("seedvr2x_comfyui").info(
    "seedvr2x's nodes read a video from its file shot by shot and write the result as they go, so"
    " that a video of any length runs in a small amount of RAM; the plan says the figure. The"
    " command line adds what a long run needs: it resumes after a stop, stops at a time of day,"
    " reads the source itself (its frame rate and missing frames checked, its other streams"
    " copied by ffmpeg, a cover picture attached), runs your command on each segment and keeps"
    " lossless masters. It is in seedvr2x's repository, in its apps/seedvr2x folder, which an"
    " install from ComfyUI's registry leaves out, and its README says how to use it."
)
