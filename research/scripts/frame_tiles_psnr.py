"""A job's frames against a reference job's, on the CPU: the output side of docs/frame-tiles.md.

Both finished files (the masters, 16-bit RGB, `--format gbrp16le`) are read through ffmpeg's
rawvideo pipe as 16-bit RGB (rgb48le), frame by frame. Per frame: the PSNR of BT.709 luma
(Y = 0.2126 R + 0.7152 G + 0.0722 B, in float64 on the codes), peak 65535, and the largest
difference of any R, G or B code. Then, over the clip: the mean of the frames' PSNR-Y (frames
equal to the reference count as infinite and are left out of the mean, their number said apart),
the worst frame and its index, and the largest code difference; then the spread of the R, G, B
code differences: their mean, the 99th and 99.9th percentiles, and the share over 257 codes (one
8-bit level) and over 2,570 (ten). One JSON line, printed and appended to OUT.

Both cards' figures in the document came from this method. The 96 GB card's night ran this file;
the RTX 5090's ran a shorter script with the same input reading and the same formulas, which
printed neither the spread fields nor FFMPEG as an argument, and named the largest difference
`max_code_diff` and its frame `max_diff_frame` (this file's `largest_code_difference` has no
frame). The spread fields were added on the 96 GB card's night, from its third comparison on.

Usage: python3 -I frame_tiles_psnr.py FFMPEG REF.mkv JOB.mkv NAME OUT.jsonl
  FFMPEG   the ffmpeg to run (ffprobe is taken as the same path with "ffmpeg" read as "ffprobe")
  NAME     the job's name, copied into the line
Needs numpy and an ffmpeg that reads the files. Both files must be of one size and one length.
"""

import json
import math
import subprocess
import sys

import numpy

if len(sys.argv) != 6 or sys.argv[1] in ("-h", "--help"):
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)

ffmpeg, ref, job, name, out = sys.argv[1:]


def dims(path):
    probe = subprocess.run([ffmpeg.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams",
                            "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                           capture_output=True, text=True, check=True)
    w, h = probe.stdout.strip().split(",")[:2]
    return int(w), int(h)


def reader(path):
    return subprocess.Popen([ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", path,
                             "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
                            stdout=subprocess.PIPE)


w, h = dims(ref)
assert (w, h) == dims(job), f"sizes differ: {dims(ref)} {dims(job)}"
size = w * h * 3 * 2
a, b = reader(ref), reader(job)
weights = numpy.array([0.2126, 0.7152, 0.0722])
psnrs, largest, frames, equal = [], 0, 0, 0
hist = numpy.zeros(65536, numpy.int64)
abs_sum = 0
while True:
    x, y = a.stdout.read(size), b.stdout.read(size)
    if not x or not y:
        assert not x and not y, "frame counts differ"
        break
    p = numpy.frombuffer(x, "<u2").reshape(h, w, 3).astype(numpy.int32)
    q = numpy.frombuffer(y, "<u2").reshape(h, w, 3).astype(numpy.int32)
    d = numpy.abs(p - q)
    largest = max(largest, int(d.max()))
    hist += numpy.bincount(d.ravel(), minlength=65536)
    abs_sum += int(d.sum())
    yp, yq = p @ weights, q @ weights
    mse = float(numpy.mean((yp - yq) ** 2))
    frames += 1
    if mse == 0:
        equal += 1
        psnrs.append(math.inf)
    else:
        psnrs.append(10 * math.log10(65535.0**2 / mse))
a.wait()
b.wait()
total = max(int(hist.sum()), 1)
cum = numpy.cumsum(hist)
finite = [p for p in psnrs if math.isfinite(p)]
line = {"name": name, "frames": frames, "equal_frames": equal,
        "psnr_y_mean": round(sum(finite) / len(finite), 3) if finite else "inf",
        "psnr_y_mean_note": (
            "over the frames that differ" if equal and finite else "over all frames"
        ),
        "psnr_y_worst": round(min(psnrs), 3) if finite else "inf",
        "worst_frame": psnrs.index(min(psnrs)) if finite else None,
        "largest_code_difference": largest,
        "mean_abs_code_difference": round(abs_sum / total, 2),
        "p99_code_difference": int(numpy.searchsorted(cum, 0.99 * total)),
        "p999_code_difference": int(numpy.searchsorted(cum, 0.999 * total)),
        "share_over_257": round(float(hist[258:].sum()) / total, 5),
        "share_over_2570": round(float(hist[2571:].sum()) / total, 6)}
print(json.dumps(line))
with open(out, "a") as f:
    f.write(json.dumps(line) + "\n")
