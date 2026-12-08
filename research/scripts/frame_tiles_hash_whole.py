"""The seconds hold_probe.py's decode steps spend hashing their output, timed alone, for the whole
output as one piece: the RTX 5090's night of docs/frame-tiles.md.

hold_probe's `decoded` hashes its output as `piece.float().cpu().numpy().tobytes()` into
SHA-256 (the decode yields it in slices: the bytes hashed are the same). Here the same calls on
one random bfloat16 tensor (3, t, H, W) on the device, t = 1 (d1, v1) and 13 (d4, v4), at the
padded frames 1104x1920 and 2176x3840 (fixed in the script: seedvr2x's `padded_size` gives 2,192
rows at 4K, 0.7% more), three times each, the first a warm-up. One JSON line a case, printed:
the padded size, the frames and the three seconds.

The 96 GB card's night timed the same hash with frame_tiles_hash_pieces.py (pieces of one frame,
seedvr2x's `padded_size`, the first run apart, appended to a file).

Usage: python3 -I frame_tiles_hash_whole.py
Needs a CUDA device and torch.
"""

import sys

if len(sys.argv) != 1:
    print(__doc__)
    sys.exit(0 if sys.argv[1] in ("-h", "--help") else 2)

import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

dev = torch.device("cuda:0")
for h, w in ((1104, 1920), (2176, 3840)):
    for t in (1, 13):
        piece = torch.randn((3, t, h, w), device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            digest = hashlib.sha256()
            digest.update(piece.float().cpu().numpy().tobytes())
            digest.hexdigest()
            times.append(round(time.perf_counter() - start, 3))
        print(json.dumps({"padded": f"{h}x{w}", "frames": t, "s": times}), flush=True)
        del piece
        torch.cuda.empty_cache()
