#!/usr/bin/env python3
"""Makes third_party/fonts/NotoSans-subtitles.ttf (Noto Sans Bold: words in the game's pictures) and
NotoSans-subtitles-regular.ttf (Noto Sans Regular: the subtitles, like the game's own) -- SIL Open Font License 1.1,
see third_party/fonts/OFL.txt -- cut down to the letters translations use (Latin with its accented letters, Greek,
Cyrillic, punctuation), for runtime/src/subtitles.cpp. Korean and Chinese: the Hangul syllables and the Chinese
characters the translation files use (translations/*.txt) come from Noto Sans CJK KR / SC in the same weight, merged in.

    python3 tools/subtitle_font_gen.py [path/to/fonts/folder] [--texts folder with the translation files]
Needs fontTools (pip install fonttools).
"""
import glob
import os
import sys
import tempfile

from fontTools import subset
from fontTools.merge import Merger
from fontTools.ttLib import TTCollection, TTFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from jp_font_gen import cff_to_glyf  # noqa: E402

OUTS = {'NotoSans-Bold.ttf': ('third_party/fonts/NotoSans-subtitles.ttf', 'NotoSansCJK-Bold.ttc'),
        'NotoSans-Regular.ttf': ('third_party/fonts/NotoSans-subtitles-regular.ttf', 'NotoSansCJK-Regular.ttc')}
DEFAULT_SRC = '/usr/share/fonts/noto'
DEFAULT_CJK = '/usr/share/fonts/noto-cjk'
RANGES = [(0x20, 0x7E), (0xA0, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF), (0x2010, 0x2027), (0x2030, 0x203A),
          (0x20AC, 0x20AC), (0x2122, 0x2122)]


def is_hangul(c):
    return 0xAC00 <= c <= 0xD7A3 or 0x3130 <= c <= 0x318F or 0x1100 <= c <= 0x11FF


def is_han(c):  # (Chinese characters, CJK punctuation and full-width forms)
    return 0x3400 <= c <= 0x9FFF or 0xF900 <= c <= 0xFAFF or 0x3000 <= c <= 0x303F or 0xFF00 <= c <= 0xFFEF


def is_kana(c):
    return 0x3040 <= c <= 0x30FF or 0x31F0 <= c <= 0x31FF or 0xFF66 <= c <= 0xFF9F


def used(texts, test, langs=None):
    chars = set()
    for f in glob.glob(os.path.join(texts, '*.txt')):
        if langs is not None and os.path.basename(f)[:-4] not in langs:
            continue
        chars.update(ord(c) for c in open(f, encoding='utf-8').read() if test(ord(c)))
    return sorted(chars)


def cjk_part(ttc, chars, face):
    """The face's (KR, SC) glyphs for chars, as a TrueType font file (for the merge)."""
    for font in TTCollection(ttc).fonts:
        if face in font['name'].getDebugName(4):
            break
    else:
        sys.exit(f'{ttc}: no {face} font in it')
    opts = subset.Options()
    opts.layout_features = []
    opts.notdef_glyph = True  # (glyph 0 stays .notdef: the merge takes glyph 0 for that)
    opts.hinting = False
    opts.desubroutinize = True
    opts.drop_tables += ['vhea', 'vmtx', 'VORG', 'GSUB', 'GPOS', 'GDEF', 'BASE']
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=chars)
    sub.subset(font)
    cff_to_glyf(font)
    path = os.path.join(tempfile.mkdtemp(), face + '.ttf')
    font.save(path)
    return path


def make(src, out, cjk, hangul, han, jp):
    font = TTFont(src)
    opts = subset.Options()
    opts.layout_features = ['kern', 'liga', 'ccmp', 'locl', 'mark', 'mkmk']
    opts.name_IDs = ['*']
    opts.notdef_outline = True
    opts.hinting = False
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=[c for a, b in RANGES for c in range(a, b + 1)])
    sub.subset(font)
    if hangul or han or jp:
        latin = os.path.join(tempfile.mkdtemp(), 'latin.ttf')
        font.save(latin)
        keep = TTFont(latin)
        parts = [latin] + ([cjk_part(cjk, hangul, 'KR')] if hangul else []) + ([cjk_part(cjk, han, 'SC')] if han else []) + \
                ([cjk_part(cjk, jp, 'JP')] if jp else [])
        font = Merger().merge(parts)
        # The Latin font's vertical metrics (the merge takes the larger ones): the existing text stays where it was.
        for k in ('ascent', 'descent', 'lineGap'):
            setattr(font['hhea'], k, getattr(keep['hhea'], k))
        for k in ('sTypoAscender', 'sTypoDescender', 'sTypoLineGap', 'usWinAscent', 'usWinDescent'):
            setattr(font['OS/2'], k, getattr(keep['OS/2'], k))
    font.save(out)
    TTFont(out)  # (reads back)
    print(f'{os.path.relpath(out, ROOT)}: {len(hangul)} Hangul, {len(han)} Chinese, {len(jp)} Japanese, {os.path.getsize(out)} bytes')


def main():
    args = sys.argv[1:]
    texts = os.path.join(ROOT, 'translations')
    if '--texts' in args:
        i = args.index('--texts')
        texts = args[i + 1]
        del args[i:i + 2]
    folder = args[0] if args else DEFAULT_SRC
    # Chinese characters in their Chinese forms (SC); Japanese: its kana, and the kanji only Japanese uses, from JP.
    hangul = used(texts, is_hangul)
    others = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(texts, '*.txt')) if not f.endswith('/ja.txt')]
    han = used(texts, is_han, others)
    jp = sorted(set(used(texts, lambda c: is_han(c) or is_kana(c), ['ja'])) - set(han))
    for name, (out, cjk) in OUTS.items():
        make(os.path.join(folder, name), os.path.join(ROOT, out), os.path.join(DEFAULT_CJK, cjk), hangul, han, jp)


if __name__ == '__main__':
    main()
