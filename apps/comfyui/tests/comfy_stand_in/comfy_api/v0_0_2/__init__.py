"""The stand-in for ComfyUI's comfy_api.v0_0_2, the numbered version the nodes import: at ComfyUI
0.45.4 and 0.48.2 its `io` and ComfyExtension are comfy_api.latest's own objects and its InputImpl
gives latest's VideoFromFile (read at run time in the user's seedvr2x instance, 2026-12-14 and
2026-12-15, no code read), so the stand-in gives latest's stand-ins."""

from ..latest import ComfyExtension, InputImpl, Types, io

__all__ = ["ComfyExtension", "InputImpl", "Types", "io"]
