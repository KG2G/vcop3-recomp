#!/usr/bin/env python3
"""Menu translations: list the launcher / pause menu texts that a language is missing.

Every text shown through tr() is looked up by its exact English text in runtime/src/i18n/<lang>.inc
({"English", "translation"}, lines). This tool collects those English texts from the sources
(the settings table in settings.cpp: sections, labels, help, choice labels; every tr("...") literal;
a few lists the menus translate at display) and compares them with each table.

  tools/i18n.py                 summary: missing / unused per language (exit 1 if any are missing)
  tools/i18n.py --missing de    the missing texts for one language, as .inc lines to fill in
  tools/i18n.py --strings       all English texts, one JSON string per line
  tools/i18n.py --check         placeholders (%s %d ...) must match between English and translation

New or changed setting / menu text: add its translations to every .inc file (run this tool to see which).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "runtime" / "src"
LANGS = ["de", "fr", "es", "it", "ja", "ko", "ru", "zh"]

TOKEN = re.compile(r'''
    (?P<str>(?:u8)?"(?:\\.|[^"\\])*")
  | (?P<chr>'(?:\\.|[^'\\])*')
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<punct>[{}(),?:;])
  | (?P<word>[A-Za-z_][A-Za-z_0-9:]*)
  | (?P<other>\S)
''', re.S | re.X)


def unescape(lit):
    body = lit[lit.index('"') + 1:-1]
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        n = body[i + 1]
        if n == "u":
            out.append(chr(int(body[i + 2:i + 6], 16)))
            i += 6
        elif n == "x":
            m = re.match(r"[0-9a-fA-F]+", body[i + 2:])
            out.append(chr(int(m.group(0), 16)))
            i += 2 + len(m.group(0))
        else:
            out.append({"n": "\n", "t": "\t", "\\": "\\", '"': '"', "'": "'", "0": "\0"}.get(n, n))
            i += 2
    return "".join(out)


def tokens(text):
    """C++ tokens, adjacent string literals joined (as the compiler does)."""
    out = []
    text = re.sub(r"\\\r?\n", " ", text)  # (macro line continuations)
    for m in TOKEN.finditer(text):
        kind = m.lastgroup
        if kind == "comment":
            continue
        val = m.group(kind)
        if kind == "str":
            s = unescape(val)
            if out and out[-1][0] == "str":
                out[-1] = ("str", out[-1][1] + s)
                continue
            out.append(("str", s))
        else:
            out.append((kind, val))
    return out


def strip_id(s):
    """'Text##id' / 'Text###id' -> 'Text' (tr() keeps the id part)."""
    i = s.find("##")
    return s if i < 0 else s[:i]


def option_strings():
    text = (SRC / "settings.cpp").read_text(encoding="utf-8")
    start = text.index("kOptions = {")
    end = text.index("\n};", start)
    toks = tokens(text[start + len("kOptions = {"):end])
    # Walk the top-level entries: {key, env, section, label, help, {{value, label}, ...}, default}
    found = []
    depth, field, choice_field = 0, 0, 0
    for kind, val in toks:
        if kind == "punct" and val == "{":
            depth += 1
            if depth == 1:
                field = 0
            elif depth == 3:
                choice_field = 0
            continue
        if kind == "punct" and val == "}":
            depth -= 1
            continue
        if kind == "punct" and val == ",":
            if depth == 1:
                field += 1
            elif depth == 3:
                choice_field += 1
            continue
        if kind != "str":
            continue
        if depth == 1 and field in (2, 3, 4):  # section, label, help
            found.append(val)
        elif depth == 3 and choice_field == 1:  # choice label
            found.append(val)
    return found


def tr_strings():
    """Literals inside tr(...) in the runtime sources (ternaries give both)."""
    found = []
    for path in sorted(SRC.rglob("*.cpp")):
        if path.name == "i18n.cpp":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"(?<![A-Za-z_0-9.>:])(?:tr|N_)\(", text):
            i, depth = m.end(), 1
            while i < len(text) and depth:
                if text[i] == '"':  # skip a literal (it may hold parentheses)
                    i += 1
                    while text[i] != '"':
                        i += 2 if text[i] == "\\" else 1
                elif text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                i += 1
            for kind, val in tokens(text[m.end():i - 1]):
                if kind == "str":
                    found.append(strip_id(val))
    return found


def display_lists():
    """Texts from lists the menus translate at display: launcher pages, pause menu categories, aiming devices."""
    found = []
    launcher = (SRC / "launcher.cpp").read_text(encoding="utf-8")
    m = re.search(r"kPages\[\] = (\{.*?\});", launcher, re.S)
    found += [v for k, v in tokens(m.group(1)) if k == "str" and v[:1].isupper()]
    pause = (SRC / "pause_menu.cpp").read_text(encoding="utf-8")
    m = re.search(r"kCategories\[\] = \{(.*?)\n\};", pause, re.S)
    found += re.findall(r'\{"([^"]+)", \{', m.group(1))
    inp = (SRC / "io" / "input.cpp").read_text(encoding="utf-8")
    m = re.search(r"std::vector<Device> d = (\{.*?\});", inp, re.S)
    toks = [v for k, v in tokens(m.group(1)) if k == "str"]
    found += toks[1::2]
    m = re.search(r"kActionLabels\[kActionCount\] = (\{.*?\});", inp, re.S)
    found += [v for k, v in tokens(m.group(1)) if k == "str"]
    return found


# Shown as they are in every language: numbers / units, language and product names.
KEEP = {"English", "Deutsch", "Fran\u00e7ais", "Espa\u00f1ol", "Italiano", "\u65e5\u672c\u8a9e", "\ud55c\uad6d\uc5b4", "\u0420\u0443\u0441\u0441\u043a\u0438\u0439", "\u7b80\u4f53\u4e2d\u6587", "OpenGL", "Vulkan", "XInput",
        "Raw Input", "SMAA", "FXAA", "DualSense", "Wiimote", "RS3 Reaper"}


def needs_translation(s):
    return s not in KEEP and not re.fullmatch(r"[\d\s.,:;%+\-x/()]*(?:ms|s|x|fps|Hz|p)?", s)


def english():
    seen, out = set(), []
    for s in option_strings() + tr_strings() + display_lists():
        if s.strip() and needs_translation(s) and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def table(lang):
    path = SRC / "i18n" / f"{lang}.inc"
    toks = [v for k, v in tokens(path.read_text(encoding="utf-8")) if k in ("str", "punct")]
    out, i = {}, 0
    # {"en", "tr"},
    while i < len(toks):
        if toks[i] == "{" and i + 3 < len(toks) and toks[i + 2] == ",":
            out[toks[i + 1]] = toks[i + 3]
            i += 4
        else:
            i += 1
    return out


def c_literal(s):
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


PLACEHOLDER = re.compile(r"%[-+#0]*\d*(?:\.\d+)?[a-z%]")


def main(argv):
    en = english()
    if "--strings" in argv:
        for s in en:
            print(json.dumps(s, ensure_ascii=False))
        return 0
    if "--missing" in argv:
        lang = argv[argv.index("--missing") + 1]
        t = table(lang)
        for s in en:
            if s not in t:
                print("    {%s, %s}," % (c_literal(s), c_literal("")))
        return 0
    bad = 0
    for lang in LANGS:
        t = table(lang)
        missing = [s for s in en if s not in t]
        unused = [s for s in t if s not in set(en)]
        wrong = [s for s in t if s in set(en) and sorted(PLACEHOLDER.findall(s)) != sorted(PLACEHOLDER.findall(t[s]))]
        print(f"{lang}: {len(en) - len(missing)}/{len(en)} translated, {len(missing)} missing, {len(unused)} unused, "
              f"{len(wrong)} placeholder mismatches")
        if "--check" in argv or "-v" in argv:
            for s in missing:
                print("  missing:", json.dumps(s, ensure_ascii=False))
            for s in unused:
                print("  unused: ", json.dumps(s, ensure_ascii=False))
        for s in wrong:
            print("  placeholders differ:", json.dumps(s, ensure_ascii=False), "->", json.dumps(t[s], ensure_ascii=False))
        bad |= bool(missing or wrong)
    # The Japanese characters must be in the embedded font subset (else they show as ?): tools/jp_font_gen.py.
    try:
        from fontTools.ttLib import TTFont
        sc = ["zh"]  # (their own subset: NotoSansSC-subset.ttf)
        for name, langs, base in (("NotoSansJP-subset.ttf", [l for l in LANGS if l not in sc], en), ("NotoSansSC-subset.ttf", sc, [])):
            font = ROOT / "third_party" / "fonts" / name
            have = set(TTFont(str(font))["cmap"].getBestCmap()) if font.exists() else set()
            texts = base + [v for lang in langs for v in table(lang).values()]
            lacking = sorted({c for t in texts for c in t if ord(c) > 0xFF and ord(c) not in have})
            if lacking:
                print(f"font: {len(lacking)} characters missing from {font.name}: {''.join(lacking[:40])} -> run tools/jp_font_gen.py")
                bad = True
            else:
                print(f"font: {font.name} has every character")
        # The translation packs (translations/*.txt, the game's texts) in the subtitle fonts (else that text stays English).
        packs = sorted((ROOT / "translations").glob("*.txt"))
        for name in ("NotoSans-subtitles.ttf", "NotoSans-subtitles-regular.ttf"):
            have = set(TTFont(str(ROOT / "third_party" / "fonts" / name))["cmap"].getBestCmap())
            lacking = sorted({c for f in packs for c in f.read_text("utf-8") if ord(c) > 0x7F and c not in "\n\u200b" and ord(c) not in have})
            if lacking:
                print(f"font: {len(lacking)} characters of the translation packs missing from {name}: {''.join(lacking[:40])} -> run tools/subtitle_font_gen.py")
                bad = True
            elif packs:
                print(f"font: {name} has every character of the translation packs")
    except ImportError:
        print("font: not checked (needs fontTools: pip install fonttools)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
