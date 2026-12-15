#!/usr/bin/env python3
"""Picture checks: compare the pictures an input script saved ("shot NAME" lines -> work/checks/NAME.ppm)
with reference pictures saved from an earlier run you checked by eye (work/checks-ref/).

  tools/checks.py compare [--cur DIR] [--ref DIR] [--out DIR] [--tol N] [--max-pct P]
      Each reference against the picture of the same name. A pixel differs when a colour channel is more than
      --tol (default 24) apart; a picture fails when over --max-pct (default 0.5) percent of its pixels differ.
      Failed ones get a sheet (reference | now | differences in red) in --out (default work/checks-diff).
      Exit status 1 when any picture fails or is missing.
  tools/checks.py accept [NAME ...]
      Take the current pictures (all, or those named) as the new references.

Runs are the same picture for picture with VC3_DETERMINISTIC=1. The pictures show the game: they stay in
work/ (never in git).
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def compare(args):
    cur, ref, out = Path(args.cur), Path(args.ref), Path(args.out)
    refs = sorted(ref.glob("*.ppm")) + sorted(ref.glob("*.png"))
    if not refs:
        print(f"no reference pictures in {ref} (tools/checks.py accept takes the current ones)")
        return 1
    failed = 0
    for r in refs:
        c = next((p for p in (cur / (r.stem + ".ppm"), cur / (r.stem + ".png")) if p.exists()), None)
        if c is None:
            print(f"MISSING  {r.stem}")
            failed += 1
            continue
        a, b = load(r), load(c)
        resized = ""
        if a.shape != b.shape:  # another resolution: compare at the reference's size
            resized = f" (now {b.shape[1]}x{b.shape[0]}, scaled)"
            b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0]), Image.BILINEAR), dtype=np.int16)
        diff = np.abs(a - b).max(axis=2)
        mask = diff > args.tol
        pct = 100.0 * mask.mean()
        ok = pct <= args.max_pct
        print(f"{'ok     ' if ok else 'FAILED '}  {r.stem}: {pct:.2f}% of pixels differ (largest {int(diff.max())}){resized}")
        if not ok:
            failed += 1
            out.mkdir(parents=True, exist_ok=True)
            shown = (b // 3).astype(np.uint8)
            shown[mask] = (255, 0, 0)
            sheet = np.concatenate([a.astype(np.uint8), b.astype(np.uint8), shown], axis=1)
            Image.fromarray(sheet).save(out / f"{r.stem}.png")
    if failed:
        print(f"{failed} of {len(refs)} failed (sheets in {out})")
    else:
        print(f"all {len(refs)} match")
    return 1 if failed else 0


def accept(args):
    cur, ref = Path(args.cur), Path(args.ref)
    ref.mkdir(parents=True, exist_ok=True)
    pics = sorted(cur.glob("*.ppm"))
    if args.names:
        pics = [p for p in pics if p.stem in args.names]
    for p in pics:
        shutil.copy2(p, ref / p.name)
        print(f"reference {p.stem}")
    return 0 if pics else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cur", default="work/checks")
    ap.add_argument("--ref", default="work/checks-ref")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--out", default="work/checks-diff")
    c.add_argument("--tol", type=int, default=24)
    c.add_argument("--max-pct", type=float, default=0.5)
    a = sub.add_parser("accept")
    a.add_argument("names", nargs="*")
    args = ap.parse_args()
    return compare(args) if args.cmd == "compare" else accept(args)


if __name__ == "__main__":
    sys.exit(main())
