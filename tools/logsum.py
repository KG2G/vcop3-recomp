#!/usr/bin/env python3
"""A short summary of a vc3.log (or vc3.crash.log): per run the version, system, renderer and display, the main
settings, where the player went (the [progress] lines), slow frames and pacing per minute, problems, and how the
run ended.

  tools/logsum.py vc3.log [--all-settings] [--hits]
"""
import argparse
import re
import sys

KEY_SETTINGS = ("renderer", "res_scale", "widescreen", "smaa", "vsync", "fullscreen", "arcade_timing", "shader_cache",
                "input_api", "p1_aim", "p2_aim", "calibration")
PROBLEM = re.compile(r"^\[(crash|stall)\]|FAILED|failed|unhandled|RtlRaiseException|timed out")


class Run:
    def __init__(self):
        self.head = []        # version, system, CPU, renderer, display
        self.settings = ""
        self.timeline = []    # (seconds, text)
        self.perf = []        # minute lines
        self.present = []
        self.slow = []        # single slow frames
        self.problems = []
        self.end = None
        self.hits = {}        # section -> hits
        self.last_t = 0.0


def parse(lines):
    runs = [Run()]
    where = ""
    for raw in lines:
        line = raw.rstrip("\n")
        r = runs[-1]
        # a new run: after the last one's end line, or where the program restarted itself
        new_run = line.startswith("[log] ======== a new run starts here") or line.startswith("[log] ---- the program restarted")
        if not new_run and r.end and line.strip() and not line.startswith("[log] closed") and not line.startswith("[main] quitting"):
            new_run = True  # (older logs: no divider)
        if new_run and (r.head or r.timeline or r.end or r.problems):
            runs.append(Run())
            r = runs[-1]
            where = ""
        if line.startswith("[log] vcop3-recomp ") or line.startswith("[log] system:") or line.startswith("[log] CPU:"):
            r.head.append(line[6:])
        elif line.startswith("[present] OpenGL") or line.startswith("[present] Vulkan") or line.startswith("[present] display"):
            r.head.append(line[10:])
        elif line.startswith("[gpu] aspect ratio") or line.startswith("[gpu] resolution"):
            r.head.append(line[6:])
        elif line.startswith("[log] settings:"):
            r.settings = line[len("[log] settings: "):]
        elif line.startswith("[progress]"):
            m = re.match(r"\[progress\] ([\d.]+) s vblank \d+: (.*?) \((stage .*)\)$", line)
            if not m:
                continue
            t, what, ctx = float(m.group(1)), m.group(2), m.group(3)
            r.last_t = t
            where = ctx
            if "hit:" in what:
                sec = re.search(r"section (-?\d+)", ctx)
                key = (what[:2], sec.group(1) if sec else "?")
                r.hits[key] = r.hits.get(key, 0) + 1
                r.timeline.append((t, what, ctx, True))
            else:
                r.timeline.append((t, what, ctx, False))
        elif line.startswith("[perf]") and "last minute" in line:
            m = re.search(r"\[perf\] (\d+) s: last minute (\d+) frames, avg ([\d.]+) ms, worst (\d+) ms, over 20 ms: (\d+), over 33 ms: (\d+)", line)
            if m:
                r.perf.append(tuple(m.groups()))
        elif line.startswith("[perf]") and "one frame took" in line:
            m = re.search(r"\[perf\] (\d+) s: one frame took (\d+) ms", line)
            if m:
                r.slow.append((m.group(1), m.group(2), where))
        elif line.startswith("[present] last minute"):
            m = re.search(r"(\d+) presents, (\d+) new pictures, (\d+) skipped.*missed refreshes (\d+)", line)
            if m:
                r.present.append(m.groups())
        elif line.startswith("[log] closed") or line.startswith("[main] quitting"):
            r.end = line.split("] ", 1)[1]
        elif line.startswith("[crash]"):
            r.end = "CRASHED: " + line.split("] ", 1)[1]
        if PROBLEM.search(line) and not line.startswith("[update]") and "didn't close normally" not in line:
            r.problems.append(line[:200])
    return [r for r in runs if r.head or r.timeline or r.problems or r.end]


def show(runs, args):
    prev_head, prev_set = None, None
    for i, r in enumerate(runs, 1):
        print(f"=== run {i} ===")
        if r.head != prev_head:
            for h in r.head:
                print("  " + h)
        else:
            print("  (system, renderer and display as the run before)")
        prev_head = r.head
        if r.settings:
            kv = dict(p.split("=", 1) for p in r.settings.split() if "=" in p)
            keys = kv.keys() if args.all_settings else [k for k in KEY_SETTINGS if k in kv]
            shown = " ".join(f"{k}={kv[k]}" for k in keys)
            print("  settings: " + (shown if shown != prev_set else "(as the run before)"))
            prev_set = shown
        if r.timeline:
            print("  where:")
            for t, what, ctx, hit in r.timeline:
                if hit and not args.hits:
                    continue
                print(f"    {t:7.1f} s  {what}  ({ctx})")
            if r.hits and not args.hits:
                print("    hits per section: " + ", ".join(f"{p} section {s}: {n}" for (p, s), n in sorted(r.hits.items())))
        if r.perf:
            print("  per minute (frames, worst ms, over 33 ms; pictures skipped, missed refreshes):")
            for j, (t, n, avg, worst, o20, o33) in enumerate(r.perf):
                pres = f"; skipped {r.present[j][2]}, missed {r.present[j][3]}" if j < len(r.present) else ""
                flag = "  <--" if int(o33) > 0 or (j < len(r.present) and int(r.present[j][2]) > 2) else ""
                print(f"    {t:>5} s  {n} frames, worst {worst}, over 33: {o33}{pres}{flag}")
        if r.slow:
            print("  slow frames:")
            for t, ms, ctx in r.slow[:20]:
                print(f"    {t:>5} s  {ms} ms" + (f"  ({ctx})" if ctx else ""))
        if r.problems:
            print("  problems:")
            counts = {}
            for p in r.problems:
                k = re.sub(r"\d+(\.\d+)? s\b", "N s", p)
                counts.setdefault(k, [p, 0])[1] += 1
            for p, n in list(counts.values())[:30]:
                print("    " + p + (f"  (x{n})" if n > 1 else ""))
        print("  ended: " + (r.end or f"NO END LINE (crashed or killed; last progress at {r.last_t:.0f} s)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--all-settings", action="store_true")
    ap.add_argument("--hits", action="store_true", help="list every hit")
    args = ap.parse_args()
    with open(args.log, encoding="utf-8", errors="replace") as f:
        show(parse(f), args)


if __name__ == "__main__":
    sys.exit(main())
