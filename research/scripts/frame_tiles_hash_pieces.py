"""The seconds hold_probe.py's decode steps spend hashing their output, timed alone, in pieces of
one frame: the 96 GB card's night of docs/frame-tiles.md (a decode's own time is its step's less
this).

hold_probe's `decoded` hashes each piece the decode yields as
`piece.float().cpu().numpy().tobytes()` into one SHA-256: its step's seconds hold that. Here the
same calls on a random tensor of the decode's output, (3, T, H, W) in the VAE's compute dtype on
the device (H, W the padded frame, from seedvr2x's `padded_size`), in pieces of one frame (the
decode's own slices are not reproduced: the bytes hashed are the same), three times each, the
first apart (the table subtracts the mean of the other two). One JSON line a case, printed and
appended to OUT: size, step (d1: 1 frame, d4: 13), frames, padded height and width, dtype, the
three seconds, the first 12 hexadecimal digits of the digest.

The RTX 5090's night timed the same hash with frame_tiles_hash_whole.py: one piece for the whole
output, at fixed padded sizes. The two differ in how the output is cut and, at 4K, in the padded
height (this file's `padded_size`: 2,192 rows; that one's 2,176).

Usage: apps/seedvr2x/.venv/bin/python frame_tiles_hash_pieces.py OUT.jsonl
Needs a CUDA device and seedvr2x's environment (torch, seedvr2x).
"""

import hashlib
import json
import sys

if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)

import time  # noqa: E402

import torch  # noqa: E402

from seedvr2x import model  # noqa: E402
from seedvr2x.frames import padded_size  # noqa: E402

out = open(sys.argv[1], "a")
device = torch.device("cuda")
for size, (rows, cols) in (("1080", (1080, 1920)), ("2160", (2160, 3840))):
    height, width = padded_size((rows, cols))
    for frames, step in ((1, "d1"), (13, "d4")):
        tensor = torch.randn((3, frames, height, width), device=device).to(model.COMPUTE_DTYPE)
        runs = []
        for _ in range(3):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            digest = hashlib.sha256()
            for index in range(frames):
                piece = tensor[:, index : index + 1]
                digest.update(piece.float().cpu().numpy().tobytes())
            runs.append(round(time.perf_counter() - started, 3))
        line = {"size": size, "step": step, "frames": frames, "height": height, "width": width,
                "dtype": str(model.COMPUTE_DTYPE), "s": runs, "digest": digest.hexdigest()[:12]}
        print(json.dumps(line), flush=True)
        out.write(json.dumps(line) + "\n")
        out.flush()
        del tensor
        torch.cuda.empty_cache()
