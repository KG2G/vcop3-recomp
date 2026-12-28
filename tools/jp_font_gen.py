#!/usr/bin/env python3
"""Makes third_party/fonts/NotoSansJP-subset.ttf: Noto Sans CJK JP (SIL Open Font License 1.1, see
third_party/fonts/OFL.txt) cut down to the characters the menu texts (runtime/src/i18n/*.inc, settings.cpp) use beyond
Latin-1 (ImGui's own font has those), with TrueType outlines. The runtime merges it into ImGui's font (i18n.cpp
prepare_font; CMake embeds the file).

Run after changing the translations (tools/i18n.py reports when characters are missing from it):
    python3 tools/jp_font_gen.py [path/to/NotoSansCJK-Medium.ttc]
Needs fontTools (pip install fonttools).
"""
import os, sys

from fontTools import subset
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTCollection, TTFont, newTable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import i18n  # noqa: E402

OUT = os.path.join(ROOT, 'third_party/fonts/NotoSansJP-subset.ttf')
DEFAULT_SRC = '/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc'


OUT_SC = os.path.join(ROOT, 'third_party/fonts/NotoSansSC-subset.ttf')
SC_LANGS = ['zh']  # (menus in Chinese characters drawn the Chinese way: their own subset, from the SC face)


def needed_chars(langs=None):
    chars = set()
    texts = [] if langs else list(i18n.english())
    for lang in langs or [l for l in i18n.LANGS if l not in SC_LANGS]:
        texts += list(i18n.table(lang).values())
    for t in texts:
        chars.update(c for c in t if ord(c) > 0xFF)
    if not langs:
        chars.add('・')  # (・: also ImGui's ellipsis fallback)
    return sorted(chars)


def cff_to_glyf(font):
    """CFF outlines -> TrueType quadratic ones (stb_truetype reads both, but glyf is its well-trodden path)."""
    order = font.getGlyphOrder()
    gs = font.getGlyphSet()
    glyf = newTable('glyf')
    glyf.glyphOrder = order
    glyf.glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
        glyf.glyphs[name] = pen.glyph()
    font['glyf'] = glyf
    font['loca'] = newTable('loca')
    del font['CFF ']
    if 'VORG' in font:
        del font['VORG']
    maxp = font['maxp']
    maxp.tableVersion = 0x00010000
    for k in ('maxZones', 'maxTwilightPoints', 'maxStorage', 'maxFunctionDefs', 'maxInstructionDefs',
              'maxStackElements', 'maxSizeOfInstructions', 'maxComponentElements'):
        setattr(maxp, k, 0)
    maxp.maxZones = 1
    maxp.maxComponentDepth = 0
    font['head'].indexToLocFormat = 0
    font['head'].glyphDataFormat = 0
    font.sfntVersion = '\x00\x01\x00\x00'
    font['post'].formatType = 2.0
    font['post'].extraNames = []
    font['post'].mapping = {}


def make(src, face, chars, out):
    for font in TTCollection(src).fonts:
        if face in font['name'].getDebugName(4):
            break
    else:
        sys.exit(f'{src}: no {face} font in it')
    opts = subset.Options()
    opts.layout_features = []
    opts.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]  # (copyright, names, license)
    opts.notdef_outline = True
    opts.hinting = False
    opts.desubroutinize = True
    s = subset.Subsetter(opts)
    s.populate(unicodes=[ord(c) for c in chars])
    s.subset(font)
    cff_to_glyf(font)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    font.save(out)
    TTFont(out)  # (reads back)
    print(f'{len(chars)} characters, {os.path.getsize(out)} bytes -> {os.path.relpath(out, ROOT)}')


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
    make(src, 'JP', needed_chars(), OUT)
    make(src, 'SC', needed_chars(SC_LANGS), OUT_SC)


if __name__ == '__main__':
    main()
