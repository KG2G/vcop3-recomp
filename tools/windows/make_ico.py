#!/usr/bin/env python3
"""Wraps a 256x256 PNG into a Windows .ico (one PNG entry; Windows scales it for the smaller sizes).
Usage: make_ico.py icon.png out.ico -- the program icon is made at build time from the AppImage icon
(tools/appimage/vc3-recomp.png), so the repository carries no second image file."""
import struct
import sys

png = open(sys.argv[1], "rb").read()
if png[:8] != b"\x89PNG\r\n\x1a\n":
    sys.exit("make_ico.py: not a PNG: " + sys.argv[1])
w, h = struct.unpack(">II", png[16:24])
header = struct.pack("<HHH", 0, 1, 1)
entry = struct.pack("<BBBBHHII", w % 256, h % 256, 0, 0, 1, 32, len(png), 6 + 16)
open(sys.argv[2], "wb").write(header + entry + png)
