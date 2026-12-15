#!/usr/bin/env python3
"""Fingerprints of pictures to find in a run (an input script's "match FILE" + "wait picture>=N").

  tools/findframe.py IMAGE [-o OUT.pgm]
  tools/findframe.py VIDEO --at SECONDS[,SECONDS...] [-o OUT_PREFIX]
  tools/findframe.py VIDEO --every SECONDS [--from S] [--to S] [-o OUT_PREFIX]

A fingerprint is the picture's 4:3 middle (widescreen sides and black bars at the sides left out) in 64x48 grey,
as the game side makes them (gpu/frame_match.cpp). Black bars above and below (a letterboxed video) are cut off
first. Fingerprints go to work/match/ by default; they hold game pictures: they stay out of git.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 64, 48


def trim_bars(a):
    """Cut black bars (rows / columns nearly black all along) off the edges."""
    g = a.mean(axis=2)
    rows = np.where(g.max(axis=1) > 24)[0]
    cols = np.where(g.max(axis=0) > 24)[0]
    if len(rows) < 8 or len(cols) < 8:
        return a
    return a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def fingerprint(img):
    a = trim_bars(np.asarray(img.convert("RGB")))
    h, w = a.shape[:2]
    if w * 3 > h * 4:  # wider than 4:3: the middle
        cw = h * 4 // 3
        a = a[:, (w - cw) // 2:(w - cw) // 2 + cw]
    elif w * 3 < h * 4:  # taller (a photo): the middle
        ch = w * 3 // 4
        a = a[(h - ch) // 2:(h - ch) // 2 + ch]
    grey = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.float32)
    return Image.fromarray(grey).resize((W, H), Image.BOX).convert("L")


def video_frame(video, t, tmp):
    out = Path(tmp) / f"f_{t:.3f}.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t}", "-i", str(video), "-frames:v", "1", str(out)],
                   check=True)
    return Image.open(out)


def duration(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("-o", "--out")
    ap.add_argument("--at", help="video: seconds, comma separated")
    ap.add_argument("--every", type=float, help="video: a fingerprint every N seconds")
    ap.add_argument("--from", dest="start", type=float, default=0.0)
    ap.add_argument("--to", type=float)
    args = ap.parse_args()
    src = Path(args.source)
    Path("work/match").mkdir(parents=True, exist_ok=True)
    if not args.at and not args.every:  # a picture
        out = Path(args.out) if args.out else Path("work/match") / (src.stem + ".pgm")
        fingerprint(Image.open(src)).save(out)
        print(out)
        return 0
    if args.at:
        times = [float(t) for t in args.at.split(",")]
    else:
        end = args.to if args.to is not None else duration(src)
        times = list(np.arange(args.start, end, args.every))
    prefix = args.out or str(Path("work/match") / src.stem)
    with tempfile.TemporaryDirectory() as tmp:
        for t in times:
            out = Path(f"{prefix}_{t:07.2f}.pgm")
            fingerprint(video_frame(src, t, tmp)).save(out)
            print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
