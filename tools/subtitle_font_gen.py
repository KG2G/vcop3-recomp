#!/usr/bin/env python3
"""Makes third_party/fonts/NotoSans-subtitles.ttf (Noto Sans Bold: words in the game's pictures) and
NotoSans-subtitles-regular.ttf (Noto Sans Regular: the subtitles, like the game's own) -- SIL Open Font License 1.1,
see third_party/fonts/OFL.txt -- cut down to the letters translations use (Latin with its accented letters, Greek,
Cyrillic, punctuation), for runtime/src/subtitles.cpp.

    python3 tools/subtitle_font_gen.py [path/to/fonts/folder]
"""
import os
import sys

from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTS = {'NotoSans-Bold.ttf': 'third_party/fonts/NotoSans-subtitles.ttf',
        'NotoSans-Regular.ttf': 'third_party/fonts/NotoSans-subtitles-regular.ttf'}
DEFAULT_SRC = '/usr/share/fonts/noto'
RANGES = [(0x20, 0x7E), (0xA0, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF), (0x2010, 0x2027), (0x2030, 0x203A),
          (0x20AC, 0x20AC), (0x2122, 0x2122)]


def make(src, out):
    font = TTFont(src)
    opts = subset.Options()
    opts.layout_features = ['kern', 'liga', 'ccmp', 'locl', 'mark', 'mkmk']
    opts.name_IDs = ['*']
    opts.notdef_outline = True
    opts.hinting = False
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=[c for a, b in RANGES for c in range(a, b + 1)])
    sub.subset(font)
    font.save(out)
    print(f'{os.path.relpath(out, ROOT)}: {os.path.getsize(out)} bytes')


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
    for name, out in OUTS.items():
        make(os.path.join(folder, name), os.path.join(ROOT, out))


if __name__ == '__main__':
    main()
