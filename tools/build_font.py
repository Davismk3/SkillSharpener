"""Turn the Voxelverse 5x7 pixel font atlas into .ttf files the window can use.

    python3 tools/build_font.py [path/to/ui_atlas.png]

Writes fonts/VoxelVerse.ttf (the game's per-letter spacing) and fonts/VoxelVerseMono.ttf
(every character 6 pixels wide, so matrices line up). Only needs re-running if the atlas changes.
"""
import sys
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from PIL import Image

DEFAULT_ATLAS = Path.home() / ("Desktop/Desktop Directory/Software Development/Projects/Video Games/"
                               "Pixel Planets (C++)/voxelverse/engine/engine_assets/textures/ui_atlas.png")
OUT_DIR = Path(__file__).resolve().parent.parent / "fonts"

# Same layout as engine_config.hpp / text.cpp
GLYPHS_PER_ROW, GLYPH_W, GLYPH_H = 26, 5, 7
PX = 100            # font units per atlas pixel
EM = 8 * PX         # 7 pixel glyph + 1 pixel of line spacing -> crisp at 8/16/24/32 pt
DESCENT = 1 * PX

# Glyph_To_GlyphId_Map in text.hpp: these characters have ids 1, 2, 3, ... in this order
ATLAS_ORDER = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz1234567890"
               ".!?:;,_/\\\"' |@#$%^&*()-+={}[]`<>~")
# Extra atlas glyphs (the game's "\=" style special characters) mapped to their Unicode characters
ATLAS_EXTRAS = {
    "°": 105, "æ": 106, "Æ": 107, "×": 82,
    "≡": 131, "·": 132, "⋅": 132, "√": 133, "±": 134, "Σ": 135, "∑": 135, "≠": 136,
    "∃": 137, "∀": 138, "∫": 139, "π": 140, "≈": 141, "∇": 142, "∂": 143, "✓": 144,
}
# Characters SkillSharpener shows that the atlas doesn't have, drawn in the same 5x7 style
CUSTOM = {
    "²": ["##...", "..#..", ".#...", "#....", "###..", ".....", "....."],
    "³": ["##...", "..#..", ".#...", "..#..", "##...", ".....", "....."],
    "¹": [".#...", "##...", ".#...", ".#...", "###..", ".....", "....."],
    "⁻": [".....", ".....", "###..", ".....", ".....", ".....", "....."],
    "ᵀ": ["###..", ".#...", ".#...", ".#...", ".....", ".....", "....."],
    "λ": ["##...", "..#..", "..#..", ".#.#.", ".#.#.", "#...#", "#...#"],
    "ω": [".....", ".....", "#...#", "#...#", "#.#.#", "#.#.#", ".#.#."],
    "→": [".....", "..#..", "...#.", "#####", "...#.", "..#..", "....."],
    "☰": [".....", "#####", ".....", "#####", ".....", "#####", "....."],
    "—": [".....", ".....", ".....", "#####", ".....", ".....", "....."],
}
# glyphStep() in text.cpp: pixels to advance after narrow characters (everything else is 6)
STEPS = {" ": 3, "i": 4, "r": 5, "h": 5, "n": 5, "u": 5, "y": 5, "k": 5, "l": 3, "t": 4, "j": 4,
         "!": 2, ",": 3, ".": 2, ";": 3, ":": 2, "<": 4, ">": 4, "'": 3, "I": 5, "J": 5, "|": 2,
         ")": 4, "(": 4, "]": 4, "[": 4, "}": 4, "{": 4, "*": 4, "¹": 4, "²": 4, "³": 4,
         "⁻": 4, "ᵀ": 4}


def read_atlas(path):
    im = Image.open(path).convert("RGBA")

    def glyph(gid):
        u = 1 + (gid - 1) % GLYPHS_PER_ROW * (GLYPH_W + 1)
        v = 1 + (gid - 1) // GLYPHS_PER_ROW * (GLYPH_H + 1)
        rows = []
        for r in range(GLYPH_H):
            row = ""
            for c in range(GLYPH_W):
                red, _, _, alpha = im.getpixel((u + c, v + r))
                row += "#" if alpha > 0 and red > 128 else "."  # white pixels are the glyph
            rows.append(row)
        return rows

    bitmaps = {ch: glyph(i + 1) for i, ch in enumerate(ATLAS_ORDER)}
    bitmaps.update({ch: glyph(gid) for ch, gid in ATLAS_EXTRAS.items()})
    bitmaps.update(CUSTOM)
    return bitmaps


def draw(rows):
    """One rectangle per horizontal run of pixels; the bottom row sits on the baseline."""
    pen = TTGlyphPen(None)
    for r, row in enumerate(rows):
        y0 = (GLYPH_H - 1 - r) * PX
        c = 0
        while c < len(row):
            if row[c] != "#":
                c += 1
                continue
            start = c
            while c < len(row) and row[c] == "#":
                c += 1
            x0, x1 = start * PX, c * PX
            pen.moveTo((x0, y0)); pen.lineTo((x0, y0 + PX)); pen.lineTo((x1, y0 + PX)); pen.lineTo((x1, y0))
            pen.closePath()
    return pen.glyph()


def build(bitmaps, family, monospace, out_path):
    names = {ch: f"uni{ord(ch):04X}" for ch in bitmaps}
    glyph_order = [".notdef"] + list(names.values())
    glyphs = {".notdef": draw(["#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####"])}
    metrics = {".notdef": (6 * PX, 0)}
    for ch, rows in bitmaps.items():
        g = draw(rows)
        glyphs[names[ch]] = g
        step = 6 if monospace else STEPS.get(ch, 6)
        xs = [c for row in rows for c, p in enumerate(row) if p == "#"]
        metrics[names[ch]] = (step * PX, min(xs) * PX if xs else 0)

    fb = FontBuilder(EM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap({ord(ch): name for ch, name in names.items()})
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=EM - DESCENT, descent=-DESCENT)
    ps_name = family.replace(" ", "") + "-Regular"
    fb.setupNameTable({"familyName": family, "styleName": "Regular", "fullName": family,
                       "psName": ps_name, "uniqueFontIdentifier": ps_name})
    fb.setupOS2(sTypoAscender=EM - DESCENT, sTypoDescender=-DESCENT, sTypoLineGap=0,
                usWinAscent=EM - DESCENT, usWinDescent=DESCENT, sxHeight=4 * PX, sCapHeight=7 * PX)
    fb.setupPost(isFixedPitch=int(monospace))
    fb.save(out_path)
    print(f"wrote {out_path}  ({len(bitmaps)} characters)")


if __name__ == "__main__":
    atlas = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ATLAS
    OUT_DIR.mkdir(exist_ok=True)
    bitmaps = read_atlas(atlas)
    build(bitmaps, "VoxelVerse", False, OUT_DIR / "VoxelVerse.ttf")
    build(bitmaps, "VoxelVerse Mono", True, OUT_DIR / "VoxelVerseMono.ttf")
