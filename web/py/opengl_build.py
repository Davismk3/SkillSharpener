"""OpenGL mode, build-it questions (no multiple choice):

  fill_question       a complete program (from complete_scripts.py) with a few lines or arguments blanked out
  scratch_question    write vertices, uvs and indices from scratch: winding order, atlas tiles, the uv origin
  loop_question       write the loop that draws many cubes (it's run, and the cubes it draws are checked)
  order_question      put rendering steps in order, or the objects in their draw order

Answers are checked by what they mean, not how they're spelled: arrays are evaluated as C++ (3 / 16 is 0 there,
which the feedback points out), triangles are checked for the way they face, uvs against the atlas, and draw
loops are run by cpp_eval to see which cubes they draw."""
import math
import random
import re

import cpp_eval
from complete_scripts import SCRIPTS
from cpp_eval import CppError, Mat, Obj, Uniform, Vec
from question import CORRECT, INCORRECT, RETRY, Question, ask_in_terminal
from rich import code_block

EPS = 1e-4


def num(x):
    """A number as C++ code: 0.0625f, 1.0f, -0.5f."""
    x = round(float(x), 6)
    text = f"{x:.6f}".rstrip("0")
    return (text + "0" if text.endswith(".") else text) + "f"


def show(x):
    """A number for feedback text."""
    x = round(float(x), 6)
    return str(int(x)) if x == int(x) else f"{x:g}"


def vec_text(v):
    return "(" + ", ".join(show(x) for x in v) + ")"


INT_DIVISION = re.compile(r"(?<![\w.])\d+\s*/\s*\d+(?![\w.])")


def int_division_note(response):
    m = INT_DIVISION.search(cpp_eval.strip_comments(response))
    if m:
        return (f" Note: {m.group().strip()} divides two ints, so C++ truncates it (3 / 16 is 0). Make one side a "
                f"float: 3.0f / 16.")
    return ""


def cpp_question(prompt, grade, hint, model=None):
    """A multi-line C++ answer, with the model answer behind "Reveal code"."""
    q = Question(prompt, grade, hint, multiline=True)
    q.code_lang = "cpp"
    if model:
        q.reveal = code_block(model, "cpp")
    return q


def read_numbers(response):
    """(numbers, None) or (None, message to retry with)."""
    if not response.strip():
        return None, "Type the numbers (a C++ array like {0.0f, 1.0f, ...} works)."
    try:
        return [float(x) for x in cpp_eval.numbers(response)], None
    except CppError as e:
        return None, f"I couldn't read that as numbers: {e}."
    except (TypeError, ValueError, IndexError):
        return None, "I couldn't read that as numbers."


# =====================================================================================================
# fill in the blanks: complete programs with a few lines or arguments missing
# =====================================================================================================

LINE_KEYS = [
    r"^\s*gl[A-Z]\w*\(", r"=\s*gl[A-Z]\w*\(", r"\bglm::(perspective|lookAt|translate|rotate|scale|ortho)\b",
    r"\bgl_Position\s*=", r"^\s*layout\s*\(", r"\btexture\(", r"^\s*(flat\s+)?(uniform|in|out)\s+\w+\s+\w+(\[\d+\])?;",
    r"\bfrag_color\s*=", r"\bnormalize\(", r"\bmix\(", r"\bstbi_",
]
LINE_SKIP = re.compile(r"glGetShaderiv|glGetShaderInfoLog|glDelete|glGetProgramiv|glGetProgramInfoLog|glfw|glad|"
                       r"glShaderSource|glCompileShader|glAttachShader|glCreateShader|glLinkProgram|glGetError|"
                       r"glClearColor|#version|glViewport\(0, 0, 640")
# calls whose arguments make good single blanks: name -> argument positions
ARG_KEYS = {
    "glVertexAttribPointer": [0, 1, 2, 4, 5], "glVertexAttribIPointer": [0, 1, 2, 3, 4], "glDrawArrays": [0, 2],
    "glDrawElements": [0, 1, 2], "glDrawArraysInstanced": [0, 2, 3], "glDrawElementsInstanced": [0, 1, 2, 4],
    "glBufferData": [0, 3], "glBindBuffer": [0], "glTexParameteri": [1, 2], "glEnable": [0], "glBlendFunc": [0, 1],
    "glTexImage2D": [2, 6, 7], "glVertexAttribDivisor": [0, 1], "glEnableVertexAttribArray": [0],
    "glDepthFunc": [0], "glDepthMask": [0], "glCullFace": [0], "glFrontFace": [0], "glClear": [0],
    "glFramebufferTexture2D": [1], "glUniformMatrix4fv": [1, 2], "glActiveTexture": [0], "glBindTexture": [0],
    "glm::perspective": [0, 2, 3], "glm::lookAt": [0, 1, 2], "glm::rotate": [1, 2], "glm::translate": [1],
}
SAME = [{"GL_STATIC_DRAW", "GL_DYNAMIC_DRAW", "GL_STREAM_DRAW"}]


def code_part(line):
    """(code, trailing comment) of one line; // inside strings doesn't count."""
    m = re.match(r'((?:[^"/]|"(?:[^"\\]|\\.)*"|/(?!/))*)(//.*)?$', line)
    return (m.group(1), m.group(2) or "") if m else (line, "")


def split_args(text, start):
    """Arguments of the call whose '(' is at text[start]: [(begin, end)] spans, top-level commas only."""
    depth, spans, begin = 0, [], start + 1
    for i in range(start, len(text)):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                spans.append((begin, i))
                return spans
        elif ch == "," and depth == 1:
            spans.append((begin, i))
            begin = i + 1
    return None


NUMBER = re.compile(r"(?<![\w.])(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?[fF]?(?![\w.])")


def normalize(code):
    code = code_part(code)[0].strip().rstrip(";").strip()
    code = re.sub(r"\b(std|glm)::", "", code)
    code = re.sub(r"\(\s*(const\s+)?void\s*\*\s*\)", "", code)
    code = re.sub(r"\b(nullptr|NULL)\b", "0", code)
    code = re.sub(r"\bGLfloat\b", "float", code)
    code = re.sub(r"\bGLuint\b", "unsigned int", code)
    code = re.sub(r"\bGLint\b", "int", code)
    code = NUMBER.sub(lambda m: f"{float(m.group(1) + (m.group(2) or '')):g}", code)
    return re.sub(r"\s+", "", code)


def numeric_value(text):
    try:
        v = cpp_eval.evaluate(re.sub(r"\(\s*(const\s+)?void\s*\*\s*\)", "", text))
    except (CppError, Exception):
        return None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, str) else None


def same_piece(typed, expected):
    """One argument (or a whole line) typed vs the program's."""
    a, b = normalize(typed), normalize(expected)
    if a == b:
        return True
    if any(a in group and b in group for group in SAME):
        return True
    x, y = numeric_value(typed), numeric_value(expected)
    if x is not None and y is not None and abs(x - y) < 1e-6:
        return True
    # calls: compare argument by argument (so 2 * sizeof(float) and 8 both work)
    ma, mb = re.match(r"(.*?\w)\(", a), re.match(r"(.*?\w)\(", b)
    if ma and mb and ma.group(1) == mb.group(1) and a.endswith(")") and b.endswith(")"):
        sa, sb = split_args(a, ma.end() - 1), split_args(b, mb.end() - 1)
        if sa and sb and len(sa) == len(sb) and a[sa[-1][1] + 1:] == "" and b[sb[-1][1] + 1:] == "":
            return all(same_piece(a[i:j], b[k:m]) for (i, j), (k, m) in zip(sa, sb))
    return False


def answer_lines(response):
    lines = []
    for line in response.split("\n"):
        line = line.strip()
        # "1) ...", "1. ...", "1: ...", "(1) ...", "___1___ = ..." label a blank; "6 * sizeof(float)" doesn't
        line = re.sub(r"^(\(\d+\)|\d+[.):]|___\d+___\s*[:=]?|blank\s*\d+[:.)]?)\s+", "", line, flags=re.I)
        if line and not line.startswith("//"):
            lines.append(line)
    return lines


def fill_question():
    title, about, lang, code = random.choice(SCRIPTS)
    lines = code.split("\n")
    by_lines = random.random() < 0.5
    blanks = []  # (line index, start, end, expected text, hint)
    if by_lines:
        candidates = [i for i, line in enumerate(lines)
                      if any(re.search(k, code_part(line)[0]) for k in LINE_KEYS) and not LINE_SKIP.search(line)
                      and not line.strip().startswith("//") and code_part(line)[0].strip().endswith((";", ")"))]
        k = min(len(candidates), random.choice([1, 2, 2, 3]))
        chosen = sorted(random.sample(candidates, k))
        for i in chosen:
            body, comment = code_part(lines[i])
            indent = len(body) - len(body.lstrip())
            expected = body.strip()
            first = re.match(r"[\w:]+", expected)
            blanks.append((i, indent, len(body.rstrip()), expected,
                           f"starts with {first.group()}" if first else "is a whole line"))
    else:
        candidates = []
        for i, line in enumerate(lines):
            body = code_part(line)[0]
            if LINE_SKIP.search(line):
                continue
            for call, positions in ARG_KEYS.items():
                for m in re.finditer(re.escape(call) + r"\s*\(", body):
                    spans = split_args(body, m.end() - 1)
                    if not spans:
                        continue
                    for p in positions:
                        if p < len(spans):
                            b, e = spans[p]
                            piece = body[b:e].strip()
                            if piece and not piece.startswith("&"):
                                b += len(body[b:e]) - len(body[b:e].lstrip())
                                candidates.append((i, b, b + len(piece), piece, f"argument {p + 1} of {call}"))
        k = min(len(candidates), random.choice([2, 3, 3, 4]))
        chosen = random.sample(candidates, k)
        # at most one blank per line, so the numbering stays readable
        seen, blanks = set(), []
        for c in sorted(chosen):
            if c[0] not in seen:
                seen.add(c[0])
                blanks.append(c)
    shown = list(lines)
    for n, (i, b, e, expected, _) in enumerate(blanks, 1):
        shown[i] = shown[i][:b] + f"___{n}___" + shown[i][e:]
    what = "lines" if by_lines else "pieces"
    one = "line" if by_lines else "piece"
    prompt = (f"Fill in the blanks: {title}. {about}\n"
              f"{code_block(chr(10).join(shown), lang)}\n"
              f"Write the missing {what}, one per line, in order (___1___ first). "
              f"{'Each blank is a whole line (its comment, if any, is kept).' if by_lines else ''}\n= ?: ")
    expected = [b[3] for b in blanks]

    def grade(response):
        typed = answer_lines(response)
        if len(typed) != len(blanks):
            return RETRY, (f"There {'is' if len(blanks) == 1 else 'are'} {len(blanks)} blank"
                           f"{'s' if len(blanks) > 1 else ''}: write one {one} for each, on its own line.")
        report, right = [], 0
        for n, (t, want) in enumerate(zip(typed, expected), 1):
            if same_piece(t, want):
                right += 1
                report.append(f"{n}. ✓ {want}")
            else:
                report.append(f"{n}. ✗ {t}  →  {want}")
        text = "\n".join(report)
        if right == len(blanks):
            return CORRECT, f"Correct!\n{text}"
        return INCORRECT, f"{right} of {len(blanks)} right:\n{text}"

    hint = "; ".join(f"___{n}___ {b[4]}" for n, b in enumerate(blanks, 1))
    q = Question(prompt, grade, hint, multiline=True)
    q.code_lang = "cpp"
    q.answer_rows = len(blanks) + 3  # a short answer under a long program: keep the buttons on screen
    q.reveal = code_block("\n".join(expected), "cpp")
    return q


# =====================================================================================================
# from scratch: vertices, uvs, indices
# =====================================================================================================

def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def close(a, b, eps=EPS):
    return all(abs(x - y) < eps for x, y in zip(a, b))


class Atlas:
    """A texture atlas: A x A pixels of T x T tiles, rows counted from the top of the image (as an image editor
    shows it). flip: the image is loaded with stbi_set_flip_vertically_on_load(true), so v = 0 is the image's
    bottom row; without it the first row uploaded (the image's top) is at v = 0."""

    def __init__(self):
        self.A, self.T = random.choice([(256, 16), (256, 32), (192, 16), (128, 16), (512, 32), (64, 16)])
        self.per_row = self.A // self.T
        self.col = random.randrange(self.per_row)
        self.row = random.randrange(self.per_row)
        self.index = self.row * self.per_row + self.col
        self.flip = random.random() < 0.5
        self.by_index = random.random() < 0.4

    @property
    def t(self):
        return self.T / self.A

    def describe(self):
        which = (f"tile index {self.index} (tiles are numbered left to right, top row first: col = index % "
                 f"{self.per_row}, row = index / {self.per_row})" if self.by_index
                 else f"the tile at column {self.col}, row {self.row} (counting from 0, rows from the top of the "
                      f"image)")
        load = ("loaded with stbi_set_flip_vertically_on_load(true), so v = 0 is the bottom of the image"
                if self.flip else "loaded without flipping, so the image's top row is uploaded first and sits at "
                                  "v = 0")
        return (f"The atlas is {self.A}x{self.A} pixels of {self.T}x{self.T} tiles ({self.per_row} per row), "
                f"{load}. Use {which}.")

    def uv(self, cu, cv, flip=None, row=None):
        """The uv for a corner of the tile: cu 0/1 = left/right, cv 0/1 = bottom/top as it should appear."""
        flip = self.flip if flip is None else flip
        row = self.row if row is None else row
        u = (self.col + cu) * self.t
        v = 1 - (row + 1 - cv) * self.t if flip else (row + 1 - cv) * self.t
        return (u, v)

    def mistakes(self):
        """Other mappings people write by mistake: (name, function(cu, cv) -> uv, message)."""
        t, A = self.t, self.A
        out = [
            ("origin", lambda cu, cv: self.uv(cu, cv, flip=not self.flip),
             "These uvs use the other origin for v. " + (
                 "The image is flipped on load, so v = 0 is the bottom: a tile in row r (from the top) spans "
                 "v from 1 - (r + 1) * tile to 1 - r * tile." if self.flip else
                 "Without flipping, v = 0 is the image's top row: row r spans v from r * tile to (r + 1) * tile, "
                 "and the tile's top edge is the smaller v.")),
            ("pixels", lambda cu, cv: tuple(x * A for x in self.uv(cu, cv)),
             f"These are pixel positions: uvs are normalized to 0..1, so divide by the atlas size ({A})."),
            ("whole", lambda cu, cv: (cu, cv), "These uvs cover the whole atlas, not one tile: scale by the tile "
                                               f"size ({show(t)}) and offset by the tile's column and row."),
            ("upside", lambda cu, cv: self.uv(cu, 1 - cv),
             "The tile is upside down: its top edge got the bottom's v. " + (
                 "With the flip, v grows upward, so the top edge has the larger v." if self.flip else
                 "Without the flip, v grows downward through the image, so the top edge has the smaller v.")),
            ("mirror", lambda cu, cv: self.uv(1 - cu, cv), "The tile is mirrored left to right: u should grow "
                                                           "toward the right edge."),
            ("swap", lambda cu, cv: self.uv(cu, cv)[::-1], "u and v are swapped: u goes with the column, v with "
                                                           "the row."),
        ]
        if self.flip:
            out.append(("bottom-row", lambda cu, cv: ((self.col + cu) * t, (self.row + cv) * t),
                        "That counts rows from the bottom of the image, but the tile's row is counted from the top "
                        f"(row {self.row} from the top): v = 1 - (row + 1) * tile at its bottom edge."))
        return out

    def code(self, cu, cv):
        u, v = self.uv(cu, cv)
        return f"{num(u)}, {num(v)}"


def diagnose_uvs(atlas, typed, corners, response):
    """typed: [(u, v)] for corners [(cu, cv)]: the message about what's off, or None if right."""
    want = [atlas.uv(cu, cv) for cu, cv in corners]
    if all(close(a, b) for a, b in zip(typed, want)):
        return None
    for _, f, message in atlas.mistakes():
        if all(close(a, f(cu, cv)) for a, (cu, cv) in zip(typed, corners)):
            return message + int_division_note(response)
    note = int_division_note(response)
    if any(x > 1 + EPS or x < -EPS for uv in typed for x in uv):
        return "Some uvs are outside 0..1: normalize by dividing pixel positions by the atlas size." + note
    for k, (a, b, (cu, cv)) in enumerate(zip(typed, want, corners)):
        if not close(a, b):
            corner = ("bottom" if cv == 0 else "top") + "-" + ("left" if cu == 0 else "right")
            return (f"The {corner} corner should be uv {vec_text(b)}, not {vec_text(a)}." + note)
    return "The uvs don't match the tile." + note


QUAD_CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]  # BL BR TR TL


def tile_uv_question():
    atlas = Atlas()
    prompt = (f"{atlas.describe()}\n\n"
              f"A quad shows this tile upright. Write its uvs for the corners in this order: bottom-left, "
              f"bottom-right, top-right, top-left (8 numbers: u, v for each).\n= ?: ")
    model = ("float uvs[] = {\n" + "\n".join(f"    {atlas.code(cu, cv)},  // {name}" for (cu, cv), name in
                                              zip(QUAD_CORNERS, ["bottom-left", "bottom-right", "top-right",
                                                                 "top-left"])) + "\n};")

    def grade(response):
        values, problem = read_numbers(response)
        if problem:
            return RETRY, problem
        if len(values) != 8:
            return RETRY, f"Write 8 numbers (u, v for each of the 4 corners); I read {len(values)}."
        typed = [(values[i], values[i + 1]) for i in range(0, 8, 2)]
        message = diagnose_uvs(atlas, typed, QUAD_CORNERS, response)
        if message is None:
            return CORRECT, "Correct!"
        return INCORRECT, f"Incorrect. {message}\n\n{code_block(model, 'cpp')}"

    side = "1 - " if atlas.flip else ""
    hint = (f"One tile is {atlas.T}/{atlas.A} = {show(atlas.t)} of the atlas. u = (col + 0 or 1) * {show(atlas.t)}; "
            f"for v, {'flip the row: v = 1 - (row + 1) * tile at the bottom edge' if atlas.flip else 'v = row * tile at the top edge, (row + 1) * tile at the bottom'}.")
    return cpp_question(prompt, grade, hint, model)


def pixel_rect_question():
    """A sprite at a pixel rectangle in a non-square atlas."""
    W, H = random.choice([(512, 256), (256, 128), (1024, 512), (256, 512), (384, 256)])
    w, h = random.choice([(16, 16), (32, 16), (16, 32), (24, 24), (32, 32), (48, 16)])
    x = random.randrange(0, W - w + 1, 8)
    y = random.randrange(0, H - h + 1, 8)
    flip = random.random() < 0.5
    u0, u1 = x / W, (x + w) / W
    if flip:  # v = 0 at the image bottom
        v0, v1 = 1 - (y + h) / H, 1 - y / H
    else:  # v = 0 at the image top: the sprite's bottom edge is the larger v
        v0, v1 = (y + h) / H, y / H
    load = ("It's loaded with stbi_set_flip_vertically_on_load(true)." if flip else
            "It's loaded without flipping (the image's top row is uploaded first).")
    prompt = (f"A sprite sheet is {W}x{H} pixels (width x height). {load} A sprite's rectangle, measured in "
              f"pixels from the image's top-left corner as an image editor shows it, starts at x = {x}, y = {y} "
              f"and is {w} wide, {h} tall.\n\n"
              f"Write u0, v0 (the sprite's bottom-left corner as it appears upright) and u1, v1 (its top-right): "
              f"4 numbers.\n= ?: ")
    model = (f"float u0 = {x}.0f / {W}, v0 = {f'1.0f - {y + h}.0f / {H}' if flip else f'{y + h}.0f / {H}'};\n"
             f"float u1 = {x + w}.0f / {W}, v1 = {f'1.0f - {y}.0f / {H}' if flip else f'{y}.0f / {H}'};\n"
             f"// = {show(u0)}, {show(v0)}, {show(u1)}, {show(v1)}")
    want = (u0, v0, u1, v1)

    def grade(response):
        values, problem = read_numbers(response)
        if problem:
            return RETRY, problem
        if len(values) != 4:
            return RETRY, f"Write 4 numbers: u0, v0, u1, v1 (I read {len(values)})."
        if close(values, want):
            return CORRECT, "Correct!"
        note = int_division_note(response)
        alt_flip = (u0, 1 - v0, u1, 1 - v1)
        swapped_dims = (x / H, None, (x + w) / H, None)
        if close(values, alt_flip):
            message = ("v uses the other origin: " + ("with the flip, v = 0 is the image's bottom, so a pixel row "
                                                     "y becomes v = 1 - y / height." if flip else
                                                     "without the flip, v = 0 is the image's top row, so a pixel "
                                                     "row y is just v = y / height."))
        elif close(values, (x, y + h, x + w, y), 0.6) or close(values, (x, H - y - h, x + w, H - y), 0.6):
            message = "These are pixels: divide x by the width and y by the height to get 0..1."
        elif close(values, (x / W, (y + h) / W if not flip else 1 - (y + h) / W, (x + w) / W,
                            y / W if not flip else 1 - y / W)):
            message = f"v was divided by the width ({W}); v is a fraction of the height ({H})."
        elif swapped_dims[0] is not None and abs(values[0] - swapped_dims[0]) < EPS:
            message = f"u was divided by the height ({H}); u is a fraction of the width ({W})."
        elif close((values[0], values[2]), (u0, u1)) and close((values[1], values[3]), (v1, v0)):
            message = "v0 and v1 are swapped: the sprite would be upside down."
        else:
            message = f"The answer is {', '.join(show(v) for v in want)}."
        return INCORRECT, f"Incorrect. {message}{note}\n\n{code_block(model, 'cpp')}"

    return cpp_question(prompt, grade, "u = x / width; for v, decide where v = 0 is (top or bottom of the image) "
                                       "and divide by the height.", model)


def uv_formula_question():
    """Write the uv corners as C++ from index, TILE and ATLAS (run for many tiles)."""
    flip = random.random() < 0.5
    load = ("The atlas is loaded with stbi_set_flip_vertically_on_load(true) (v = 0 is the bottom of the image)."
            if flip else "The atlas is loaded without flipping (v = 0 is the image's top row).")
    given = ("const int TILE = 16;      // tile size in pixels\n"
             "const int ATLAS = 256;    // atlas width and height in pixels\n"
             "int index;                // which tile: numbered left to right, top row first")
    prompt = (f"Write C++ that sets float u0, v0, u1, v1 for a tile of a square atlas: (u0, v0) is the tile's "
              f"bottom-left corner as it appears upright, (u1, v1) its top-right. {load}\n"
              f"{code_block(given, 'cpp')}\n"
              f"Your code is run for many tiles and atlas sizes (TILE and ATLAS change too), so compute from "
              f"index, TILE and ATLAS; helper variables are fine.\n= ?: ")
    if flip:
        model = ("int perRow = ATLAS / TILE;\nint col = index % perRow, row = index / perRow;\n"
                 "float tile = float(TILE) / ATLAS;      // one tile, as a fraction of the atlas\n"
                 "float u0 = col * tile, u1 = (col + 1) * tile;\n"
                 "float v1 = 1.0f - row * tile;          // the top edge: rows count down from v = 1\n"
                 "float v0 = 1.0f - (row + 1) * tile;")
    else:
        model = ("int perRow = ATLAS / TILE;\nint col = index % perRow, row = index / perRow;\n"
                 "float tile = float(TILE) / ATLAS;      // one tile, as a fraction of the atlas\n"
                 "float u0 = col * tile, u1 = (col + 1) * tile;\n"
                 "float v0 = (row + 1) * tile;           // the bottom edge: v grows down the image\n"
                 "float v1 = row * tile;")

    def expected(index, T, A):
        per = A // T
        col, row = index % per, index // per
        t = T / A
        u0, u1 = col * t, (col + 1) * t
        if flip:
            return (u0, 1 - (row + 1) * t, u1, 1 - row * t)
        return (u0, (row + 1) * t, u1, row * t)

    cases = [(i, 16, 256) for i in (0, 1, 17, 37, 255, 100)] + [(i, 16, 192) for i in (0, 13, 50, 143)] + \
            [(i, 32, 512) for i in (5, 33, 255)]

    def grade(response):
        if not response.strip():
            return RETRY, "Write the C++ that sets u0, v0, u1, v1."
        wrong = []
        for index, T, A in cases:
            try:
                interp = cpp_eval.run(response, {"index": index, "TILE": T, "ATLAS": A})
                got = tuple(float(interp.lookup(n)) for n in ("u0", "v0", "u1", "v1"))
            except CppError as e:
                return RETRY, f"I couldn't run that: {e}."
            except (TypeError, ValueError):
                return RETRY, "u0, v0, u1 and v1 must be numbers."
            want = expected(index, T, A)
            if not close(got, want):
                wrong.append((index, T, A, got, want))
        if not wrong:
            return CORRECT, f"Correct! It works for all {len(cases)} tiles tried."
        index, T, A, got, want = wrong[0]
        if all(abs(x) < EPS or abs(x - 1) < EPS for x in got) and any(EPS < x < 1 - EPS for x in want):
            why = ("Your uvs come out as whole numbers (0 or 1): an int / int division truncates. "
                   "Make one side a float: float(TILE) / ATLAS.")
        elif close((got[0], got[2]), (want[0], want[2])) and close((got[1], got[3]), (1 - want[1], 1 - want[3])):
            why = "u is right, but v uses the other origin (" + (
                "with the flip, rows count down from v = 1)." if flip else "without the flip, row 0 starts at v = 0).")
        elif close((got[0], got[2]), (want[0], want[2])) and close((got[1], got[3]), (want[3], want[1])):
            why = "v0 and v1 are swapped: the tile would show upside down."
        else:
            why = "It doesn't match."
        return INCORRECT, (f"Incorrect for index {index} (TILE {T}, ATLAS {A}): you got u0, v0, u1, v1 = "
                           f"{', '.join(show(x) for x in got)}, but it should be "
                           f"{', '.join(show(x) for x in want)}. {why}\n\n{code_block(model, 'cpp')}")

    hint = ("col = index % perRow and row = index / perRow (perRow = ATLAS / TILE); one tile is TILE / ATLAS of "
            "the atlas, as a float.")
    return cpp_question(prompt, grade, hint, model)


# ---------- cube faces ----------

FACES = {  # name: (outward normal, the texture's up direction)
    "+X (east)": ((1, 0, 0), (0, 1, 0)), "-X (west)": ((-1, 0, 0), (0, 1, 0)),
    "+Z (south, toward the default camera)": ((0, 0, 1), (0, 1, 0)), "-Z (north)": ((0, 0, -1), (0, 1, 0)),
    "+Y (top)": ((0, 1, 0), (0, 0, -1)), "-Y (bottom)": ((0, -1, 0), (0, 0, 1)),
}
AXES = {(1, 0, 0): "+X", (-1, 0, 0): "-X", (0, 1, 0): "+Y", (0, -1, 0): "-Y", (0, 0, 1): "+Z", (0, 0, -1): "-Z"}


def face_corners(block, normal, up):
    """The 4 corners of a unit block's face, with their tile coords (cu, cv) seen upright from outside."""
    right = cross(up, normal)
    center = tuple(b + 0.5 for b in block)
    out = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                p = (block[0] + dx, block[1] + dy, block[2] + dz)
                rel = sub(p, center)
                if abs(dot(rel, normal) - 0.5) < EPS:
                    out.append((p, (round(dot(rel, right) + 0.5), round(dot(rel, up) + 0.5))))
    return out


def check_triangles(tris, corners, normal, ccw):
    """tris: [[p, p, p], ...] covering one square face. Returns a problem message or None."""
    corner_set = [c for c, _ in corners]
    for k, tri in enumerate(tris, 1):
        for p in tri:
            if not any(close(p, c) for c in corner_set):
                return f"Vertex {vec_text(p)} in triangle {k} isn't a corner of that face."
        idx = [next(i for i, c in enumerate(corner_set) if close(p, c)) for p in tri]
        if len(set(idx)) < 3:
            return f"Triangle {k} uses the same corner twice (it has no area)."
    missing = [({0, 1, 2, 3} - {next(i for i, c in enumerate(corner_set) if close(p, c)) for p in tri}).pop()
               for tri in tris]
    if missing[0] == missing[1]:
        return "The two triangles are the same half of the square: together they must cover the whole face."
    a, b = corner_set[missing[0]], corner_set[missing[1]]
    if sum(abs(x - y) > EPS for x, y in zip(a, b)) < 2:  # adjacent corners, not opposite ones
        return "The two triangles overlap and leave a gap: they should split the square along one diagonal."
    for k, tri in enumerate(tris, 1):
        facing = dot(cross(sub(tri[1], tri[0]), sub(tri[2], tri[0])), normal)
        if (facing > 0) != ccw:
            return (f"Triangle {k} winds {'clockwise' if ccw else 'counter-clockwise'} seen from outside the "
                    f"block, so with back-face culling it faces inward and disappears. Swap two of its vertices.")
    return None


def face_question():
    atlas = Atlas()
    name = random.choice(list(FACES))
    normal, up = FACES[name]
    block = random.choice([(0, 0, 0), (0, 0, 0), (2, 0, -1), (3, 1, 4), (-1, 2, 0)])
    ccw = random.random() < 0.8
    corners = face_corners(block, normal, up)
    right = cross(up, normal)
    where = ("the unit cube from (0, 0, 0) to (1, 1, 1)" if block == (0, 0, 0)
             else f"the block whose minimum corner is {vec_text(block)} (it spans to {vec_text(tuple(b + 1 for b in block))})")
    winding = ("Front faces are counter-clockwise (OpenGL's default, glFrontFace(GL_CCW)) and back faces are "
               "culled." if ccw else "This engine uses glFrontFace(GL_CW): front faces are clockwise, and back "
                                     "faces are culled.")
    prompt = (f"Write the vertices of the {name} face of {where}: two triangles, 6 vertices of 5 floats each "
              f"(x, y, z, u, v), as they'd go in a float array for glDrawArrays.\n\n"
              f"{winding} Seen from outside, the texture is upright with its up toward {AXES[up]} and its right "
              f"toward {AXES[right]}.\n{atlas.describe()}\n= ?: ")
    by_uv = {uv: p for p, uv in corners}
    order = [(0, 0), (1, 0), (1, 1), (1, 1), (0, 1), (0, 0)]
    if not ccw:
        order = [(0, 0), (1, 1), (1, 0), (1, 1), (0, 0), (0, 1)]
    model_lines = []
    for cu, cv in order:
        p = by_uv[(cu, cv)]
        model_lines.append(f"    {', '.join(num(x) for x in p)},   {atlas.code(cu, cv)},  // "
                           f"{'bottom' if cv == 0 else 'top'}-{'left' if cu == 0 else 'right'}")
    model = "float face[] = {\n    // x, y, z, u, v\n" + "\n".join(model_lines) + "\n};"

    def grade(response):
        values, problem = read_numbers(response)
        if problem:
            return RETRY, problem
        if len(values) != 30:
            return RETRY, f"Write 6 vertices of 5 floats (x, y, z, u, v) = 30 numbers; I read {len(values)}."
        verts = [values[i:i + 5] for i in range(0, 30, 5)]
        tris = [[tuple(v[:3]) for v in verts[:3]], [tuple(v[:3]) for v in verts[3:]]]
        message = check_triangles(tris, corners, normal, ccw)
        if message:
            return INCORRECT, f"Incorrect. {message}\n\n{code_block(model, 'cpp')}"
        tile = [next(uv for p, uv in corners if close(p, tuple(v[:3]))) for v in verts]
        message = diagnose_uvs(atlas, [(v[3], v[4]) for v in verts], tile, response)
        if message:
            return INCORRECT, f"The triangles are right, but the uvs aren't. {message}\n\n{code_block(model, 'cpp')}"
        return CORRECT, "Correct! Both triangles face outward and the tile sits upright."

    hint = (f"Look at the face from outside (from {AXES[normal]}): right is {AXES[right]}, up is {AXES[up]}. "
            f"List each triangle's corners {'counter-' if ccw else ''}clockwise as you see them, then give "
            f"each corner the tile's matching uv corner.")
    return cpp_question(prompt, grade, hint, model)


CUBE = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]


def cube_indices_question():
    ccw = random.random() < 0.8
    corners = CUBE[:]
    random.shuffle(corners)
    listing = "float corners[] = {  // x, y, z\n" + "\n".join(
        f"    {', '.join(num(c) for c in p)},  // {i}" for i, p in enumerate(corners)) + "\n};"
    winding = ("counter-clockwise seen from outside (the default)" if ccw else
               "clockwise seen from outside (this engine calls glFrontFace(GL_CW))")
    prompt = (f"The 8 corners of a unit cube are stored in this order:\n{code_block(listing, 'cpp')}\n"
              f"Write the index buffer for all 6 faces: 12 triangles = 36 indices, every triangle {winding}, "
              f"so back-face culling keeps the outside.\n= ?: ")
    model_rows = []
    for name, (normal, up) in FACES.items():
        quad = {uv: p for p, uv in face_corners((0, 0, 0), normal, up)}
        bl, br, tr, tl = (corners.index(quad[k]) for k in QUAD_CORNERS)
        tri = [bl, br, tr, tr, tl, bl] if ccw else [bl, tr, br, tr, bl, tl]
        model_rows.append(f"    {', '.join(map(str, tri))},  // {name.split()[0]}")
    model = "unsigned int indices[] = {\n" + "\n".join(model_rows) + "\n};"

    def grade(response):
        values, problem = read_numbers(response)
        if problem:
            return RETRY, problem
        if len(values) != 36:
            return RETRY, f"Write 36 indices (12 triangles); I read {len(values)}."
        if any(v != int(v) or not 0 <= v < 8 for v in values):
            return INCORRECT, "Indices are whole numbers from 0 to 7 (positions in the corner list)."
        tris = [[corners[int(values[i + k])] for k in range(3)] for i in range(0, 36, 3)]
        by_face = {}
        for k, tri in enumerate(tris, 1):
            face = None
            for axis in range(3):
                vals = {p[axis] for p in tri}
                if len(vals) == 1:
                    sign = 1 if vals.pop() == 1 else -1
                    face = tuple(sign if a == axis else 0 for a in range(3))
            if face is None:
                return INCORRECT, (f"Triangle {k} ({', '.join(str(int(values[(k - 1) * 3 + j])) for j in range(3))}) "
                                   f"cuts through the cube instead of lying on one face.\n\n{code_block(model, 'cpp')}")
            by_face.setdefault(face, []).append(tri)
        for normal, up in FACES.values():
            face = normal
            tris_here = by_face.get(face, [])
            if len(tris_here) != 2:
                return INCORRECT, (f"The {AXES[face]} face has {len(tris_here)} triangles; each face needs 2."
                                   f"\n\n{code_block(model, 'cpp')}")
            message = check_triangles(tris_here, face_corners((0, 0, 0), normal, up), normal, ccw)
            if message:
                return INCORRECT, f"On the {AXES[face]} face: {message}\n\n{code_block(model, 'cpp')}"
        return CORRECT, "Correct! All 12 triangles face outward."

    return cpp_question(prompt, grade, "Do one face at a time: find its 4 corners (the ones sharing x = 1, say), "
                                       "look at the face from outside, and go around "
                                       f"{'counter-' if ccw else ''}clockwise.", model)


def quad_question():
    """A 2D quad from scratch: vertices with uvs and an index buffer."""
    atlas = Atlas()
    x0, x1 = sorted(random.sample([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75], 2))
    y0, y1 = sorted(random.sample([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75], 2))
    pos = {(0, 0): (x0, y0), (1, 0): (x1, y0), (1, 1): (x1, y1), (0, 1): (x0, y1)}
    prompt = (f"Draw a textured rectangle in NDC from ({show(x0)}, {show(y0)}) to ({show(x1)}, {show(y1)}) "
              f"with glDrawElements, from scratch: write `float vertices[]` (4 vertices of x, y, u, v) and "
              f"`unsigned int indices[]` (2 triangles, both counter-clockwise on screen, the default front face).\n"
              f"{atlas.describe()} The tile shows upright.\n= ?: ")
    model = ("float vertices[] = {\n    // x, y, u, v\n" + "\n".join(
        f"    {num(pos[c][0])}, {num(pos[c][1])},   {atlas.code(*c)},  // {n}" for c, n in
        zip(QUAD_CORNERS, ["0 bottom-left", "1 bottom-right", "2 top-right", "3 top-left"])) +
             "\n};\nunsigned int indices[] = {\n    0, 1, 2,\n    2, 3, 0,\n};")

    def grade(response):
        code = cpp_eval.strip_comments(response)
        groups = re.findall(r"\{([^{}]*)\}", code)
        if len(groups) != 2:
            return RETRY, "Write two arrays: float vertices[] = {...}; and unsigned int indices[] = {...};"
        try:
            verts = [float(v) for v in cpp_eval.numbers("{" + groups[0] + "}")]
            idx = cpp_eval.numbers("{" + groups[1] + "}")
        except CppError as e:
            return RETRY, f"I couldn't read the arrays: {e}."
        if len(verts) != 16:
            return RETRY, f"vertices[] should hold 4 vertices of x, y, u, v = 16 numbers; I read {len(verts)}."
        if len(idx) != 6:
            return RETRY, f"indices[] should hold 6 indices (2 triangles); I read {len(idx)}."
        vs = [verts[i:i + 4] for i in range(0, 16, 4)]
        found = {}
        for k, v in enumerate(vs):
            corner = next((c for c, p in pos.items() if close(p, v[:2])), None)
            if corner is None:
                return INCORRECT, (f"Vertex {k} at ({show(v[0])}, {show(v[1])}) isn't a corner of the rectangle."
                                   f"\n\n{code_block(model, 'cpp')}")
            found[k] = corner
        if len(set(found.values())) != 4:
            return INCORRECT, f"Two vertices are the same corner.\n\n{code_block(model, 'cpp')}"
        message = diagnose_uvs(atlas, [(v[2], v[3]) for v in vs], [found[k] for k in range(4)], response)
        if message:
            return INCORRECT, f"The positions are right, but the uvs aren't. {message}\n\n{code_block(model, 'cpp')}"
        if any(i != int(i) or not 0 <= i < 4 for i in idx):
            return INCORRECT, "Indices pick vertices 0 to 3."
        tris = [[(*pos[found[int(idx[j + k])]], 0) for k in range(3)] for j in (0, 3)]
        square = [((*pos[c], 0), c) for c in QUAD_CORNERS]
        message = check_triangles(tris, square, (0, 0, 1), True)
        if message:
            message = message.replace("seen from outside the block", "on screen").replace(
                "it faces inward and disappears", "it's culled when culling is on")
            return INCORRECT, f"The vertices are right, but the indices aren't. {message}\n\n{code_block(model, 'cpp')}"
        return CORRECT, "Correct!"

    return cpp_question(prompt, grade, "Number the corners, then list each triangle's corners going "
                                       "counter-clockwise (bottom-left, bottom-right, top-right is one).", model)


SCRATCH = [tile_uv_question, tile_uv_question, face_question, face_question, face_question, cube_indices_question,
           quad_question, quad_question, uv_formula_question, uv_formula_question, pixel_rect_question]


def scratch_question():
    return random.choice(SCRATCH)()


# =====================================================================================================
# loops: draw many cubes (the code is run and the draws checked)
# =====================================================================================================

LOOP_SETUP = """// already done for you:
glUseProgram(program);
glBindVertexArray(cubeVAO);   // a unit cube: 36 vertices, drawn with glDrawArrays(GL_TRIANGLES, 0, 36)
GLint modelLoc = glGetUniformLocation(program, "model");
GLint colorLoc = glGetUniformLocation(program, "color");   // vec3"""


def loop_env():
    return {"program": 1, "cubeVAO": 2, "modelLoc": Uniform("model"), "colorLoc": Uniform("color"),
            "shader": Obj("shader")}


def translate(p):
    m = Mat.identity()
    m.cols[3] = [float(p[0]), float(p[1]), float(p[2]), 1.0]
    return m


def mat_close(a, b, eps=1e-3):
    return all(abs(x - y) < eps for ca, cb in zip(a.cols, b.cols) for x, y in zip(ca, cb))


def where(m):
    return vec_text(m.cols[3][:3])


def check_draws(response, expected, colors=None, extra_env=None):
    """expected: [Mat] model matrices (any order); colors: matching [vec3] or None. Returns (status, message)."""
    if not response.strip():
        return RETRY, "Write the loop."
    env = loop_env()
    env.update(extra_env or {})
    try:
        interp = cpp_eval.run(response, env)
    except CppError as e:
        return RETRY, f"I couldn't run that: {e}."
    except (TypeError, ValueError, AttributeError, IndexError, ZeroDivisionError) as e:
        return RETRY, f"I couldn't run that ({type(e).__name__}): check the types in your expressions."
    draws = interp.draws
    if not draws:
        return INCORRECT, "Nothing was drawn: call glDrawArrays(GL_TRIANGLES, 0, 36) once per cube."
    for d in draws:
        if d["call"] != "glDrawArrays" or d["args"][0] != "GL_TRIANGLES" or d["args"][2] != 36:
            args = ", ".join(str(a) for a in d["args"])
            return INCORRECT, f"Each cube is glDrawArrays(GL_TRIANGLES, 0, 36), not {d['call']}({args})."
        if not isinstance(d["uniforms"].get("model"), Mat):
            return INCORRECT, ("A cube was drawn before any model matrix was set: upload it with "
                               "glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model)) before drawing.")
    models = [d["uniforms"]["model"] for d in draws]
    if len(draws) > 1 and len(expected) > 1 and all(mat_close(m, models[0]) for m in models):
        return INCORRECT, (f"All {len(draws)} cubes were drawn with the same model matrix (at {where(models[0])}): "
                           f"build and upload a new one inside the loop, before each draw.")
    left = list(range(len(expected)))
    unmatched = []
    for k, d in enumerate(draws):
        m = d["uniforms"]["model"]
        hit = next((i for i in left if mat_close(m, expected[i]) and (
            colors is None or isinstance(d["uniforms"].get("color"), Vec) and
            close(d["uniforms"]["color"].c, colors[i], 1e-3))), None)
        if hit is None:
            unmatched.append(d)
        else:
            left.remove(hit)
    if not unmatched and not left:
        return CORRECT, f"Correct! All {len(expected)} cubes are drawn where they belong."
    if len(draws) == len(expected):  # the whole layout shifted by the same amount?
        got = sorted(tuple(round(x, 3) for x in m.cols[3][:3]) for m in models)
        want = sorted(tuple(round(x, 3) for x in m.cols[3][:3]) for m in expected)
        shift = sub(got[0], want[0])
        if any(abs(x) > 1e-3 for x in shift) and all(close(sub(g, w), shift, 1e-3) for g, w in zip(got, want)):
            half = re.search(r"\)\s*/\s*\d+(?![\d.fFeE])", cpp_eval.strip_comments(response))  # (N - 1) / 2
            return INCORRECT, (f"The layout is right, but every cube is shifted by {vec_text(shift)}." +
                               (" That's likely an int division: (N - 1) / 2 truncates when N is even (7 / 2 is 3). "
                                "Use (N - 1) / 2.0f." if half else "") + int_division_note(response))
    parts = [f"You drew {len(draws)} cube{'s' if len(draws) != 1 else ''}; there should be {len(expected)}."
             if len(draws) != len(expected) else ""]
    if unmatched:
        d = unmatched[0]
        m = d["uniforms"]["model"]
        same_spot = next((i for i in left if close(m.cols[3][:3], expected[i].cols[3][:3], 1e-3)), None)
        if same_spot is not None and colors is not None:
            got = d["uniforms"].get("color")
            parts.append(f"The cube at {where(m)} has color {got.c if isinstance(got, Vec) else 'unset'}"
                         f" but should be {vec_text(colors[same_spot])}.")
        elif same_spot is not None:
            parts.append(f"The cube at {where(m)} is in the right place, but its rotation or scale is off: "
                         f"check the order of translate/rotate/scale (translate first, then rotate, then scale).")
        else:
            parts.append(f"A cube was drawn at {where(m)}, where none belongs.")
    if left:
        parts.append(f"Missing: a cube at {where(expected[left[0]])}" +
                     (f" (and {len(left) - 1} more)." if len(left) > 1 else "."))
    note = int_division_note(response)
    return INCORRECT, " ".join(p for p in parts if p) + note


def loop_row():
    n, s, x0 = random.randint(4, 9), random.choice([1.5, 2, 2.5, 3]), random.choice([0, -4, 1])
    expected = [translate((x0 + i * s, 0, 0)) for i in range(n)]
    task = f"Draw {n} cubes in a row along +X: the first at ({show(x0)}, 0, 0), each {show(s)} units after the last."
    model = (f"for (int i = 0; i < {n}; ++i) {{\n    glm::mat4 model = glm::translate(glm::mat4(1.0f), "
             f"glm::vec3({num(x0)} + i * {num(s)}, 0.0f, 0.0f));\n"
             f"    glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));\n"
             f"    glDrawArrays(GL_TRIANGLES, 0, 36);\n}}")
    return task, expected, None, model, "One loop; x = first + i * spacing.", {}


def loop_grid():
    w, d, s = random.randint(3, 6), random.randint(2, 5), random.choice([1.5, 2, 3])
    expected = [translate((x * s, 0, z * s)) for x in range(w) for z in range(d)]
    task = (f"Draw a {w} x {d} grid of cubes on the ground: {w} along +X and {d} along +Z, {show(s)} units "
            f"apart, the first at the origin.")
    model = (f"for (int x = 0; x < {w}; ++x)\n    for (int z = 0; z < {d}; ++z) {{\n"
             f"        glm::mat4 model = glm::translate(glm::mat4(1.0f), glm::vec3(x * {num(s)}, 0.0f, z * {num(s)}));\n"
             f"        glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));\n"
             f"        glDrawArrays(GL_TRIANGLES, 0, 36);\n    }}")
    return task, expected, None, model, "Two nested loops, one per axis.", {}


def loop_centered():
    n, s = random.choice([4, 5, 6, 8]), random.choice([1, 2, 1.5])
    off = (n - 1) / 2
    expected = [translate(((x - off) * s, 0, (z - off) * s)) for x in range(n) for z in range(n)]
    task = (f"Draw an {n} x {n} grid of cubes on the XZ plane, {show(s)} units apart, centered on the origin (the "
            f"grid's middle is at (0, 0, 0)).")
    model = (f"const int N = {n};\nfloat half = (N - 1) / 2.0f;   // not (N - 1) / 2: that's int division\n"
             f"for (int x = 0; x < N; ++x)\n    for (int z = 0; z < N; ++z) {{\n"
             f"        glm::vec3 pos((x - half) * {num(s)}, 0.0f, (z - half) * {num(s)});\n"
             f"        glm::mat4 model = glm::translate(glm::mat4(1.0f), pos);\n"
             f"        glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));\n"
             f"        glDrawArrays(GL_TRIANGLES, 0, 36);\n    }}")
    return task, expected, None, model, f"Shift every index by (N - 1) / 2 = {show(off)} (as a float).", {}


def loop_ring():
    n, r = random.choice([6, 8, 10, 12]), random.choice([3, 4, 5])
    expected = [translate((r * math.cos(2 * math.pi * i / n), 0, r * math.sin(2 * math.pi * i / n)))
                for i in range(n)]
    task = (f"Draw {n} cubes evenly spaced on a circle of radius {r} around the origin, in the XZ plane: cube i "
            f"at angle i * 360 / {n} degrees, measured from +X toward +Z (x = r cos, z = r sin).")
    model = (f"for (int i = 0; i < {n}; ++i) {{\n    float angle = glm::radians(360.0f * i / {n});\n"
             f"    glm::vec3 pos({r}.0f * cos(angle), 0.0f, {r}.0f * sin(angle));\n"
             f"    glm::mat4 model = glm::translate(glm::mat4(1.0f), pos);\n"
             f"    glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));\n"
             f"    glDrawArrays(GL_TRIANGLES, 0, 36);\n}}")
    return task, expected, None, model, "cos and sin take radians: glm::radians(degrees).", {}


def loop_checker():
    n = random.choice([4, 5, 6, 8])
    light, dark = random.choice([((1, 1, 1), (0.2, 0.2, 0.2)), ((0.9, 0.8, 0.6), (0.3, 0.2, 0.1))])
    expected, colors = [], []
    for x in range(n):
        for z in range(n):
            expected.append(translate((x, 0, z)))
            colors.append(light if (x + z) % 2 == 0 else dark)
    task = (f"Draw an {n} x {n} checkerboard of cubes at (x, 0, z) for x and z from 0 to {n - 1}. Set the color "
            f"uniform before each draw: {vec_text(light)} when x + z is even, {vec_text(dark)} when it's odd.")
    model = (f"for (int x = 0; x < {n}; ++x)\n    for (int z = 0; z < {n}; ++z) {{\n"
             f"        glm::vec3 color = (x + z) % 2 == 0 ? glm::vec3({', '.join(num(c) for c in light)}) "
             f": glm::vec3({', '.join(num(c) for c in dark)});\n"
             f"        glUniform3fv(colorLoc, 1, glm::value_ptr(color));\n"
             f"        glm::mat4 model = glm::translate(glm::mat4(1.0f), glm::vec3(x, 0.0f, z));\n"
             f"        glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));\n"
             f"        glDrawArrays(GL_TRIANGLES, 0, 36);\n    }}")
    return task, expected, colors, model, "(x + z) % 2 tells even from odd; glUniform3f(colorLoc, r, g, b).", {}


def loop_pyramid():
    h = random.choice([3, 4, 5])
    expected = []
    for y in range(h):
        side = h - y
        for x in range(side):
            for z in range(side):
                expected.append(translate((x + y * 0.5, y, z + y * 0.5)))
    task = (f"Draw a stepped pyramid {h} layers tall. Layer y (0 at the bottom) is a square of "
            f"({h} - y) x ({h} - y) cubes, 1 unit apart, starting at (y * 0.5, y, y * 0.5), so each layer is "
            f"centered on the one below.")
    model = (f"for (int y = 0; y < {h}; ++y) {{\n    int side = {h} - y;\n"
             f"    for (int x = 0; x < side; ++x)\n        for (int z = 0; z < side; ++z) {{\n"
             f"            glm::vec3 pos(x + y * 0.5f, y, z + y * 0.5f);\n"
             f"            glm::mat4 model = glm::translate(glm::mat4(1.0f), pos);\n"
             f"            glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));\n"
             f"            glDrawArrays(GL_TRIANGLES, 0, 36);\n        }}\n}}")
    return task, expected, None, model, "Three nested loops: layers, then x and z inside a layer.", {}


def loop_rotated():
    n = random.choice([4, 5, 6])
    positions = [(round(random.uniform(-4, 4), 1), round(random.uniform(-2, 2), 1), round(random.uniform(-6, -1), 1))
                 for _ in range(n)]
    step = random.choice([15, 20, 30])
    axis = random.choice([(1, 0.3, 0.5), (0, 1, 0), (1, 1, 0)])
    expected = []
    for i, p in enumerate(positions):
        m = cpp_eval.call_builtin(None, "rotate", [translate(p), math.radians(step * i), Vec(axis)])
        expected.append(m)
    listing = "glm::vec3 cubePositions[] = {\n" + "\n".join(
        f"    glm::vec3({', '.join(num(c) for c in p)})," for p in positions) + "\n};"
    task = (f"Draw one cube at each position in cubePositions (given below). Cube i is also rotated by "
            f"{step} * i degrees around the axis {vec_text(axis)} (about its own center: rotate after "
            f"translating).\n{code_block(listing, 'cpp')}")
    model = (f"for (int i = 0; i < {n}; ++i) {{\n    glm::mat4 model = glm::translate(glm::mat4(1.0f), "
             f"cubePositions[i]);\n    model = glm::rotate(model, glm::radians({step}.0f * i), "
             f"glm::vec3({', '.join(num(c) for c in axis)}));\n"
             f"    glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));\n"
             f"    glDrawArrays(GL_TRIANGLES, 0, 36);\n}}")
    env = {"cubePositions": cpp_eval.Array([Vec(p) for p in positions], "vec3")}
    return task, expected, None, model, "model = translate(...) then model = rotate(model, ...): the rotation " \
                                        "applies first to the cube, so it spins in place.", env


LOOPS = [loop_row, loop_grid, loop_grid, loop_centered, loop_centered, loop_ring, loop_checker, loop_pyramid,
         loop_rotated]


def loop_question():
    task, expected, colors, model, hint, env = random.choice(LOOPS)()
    prompt = (f"{task}\n{code_block(LOOP_SETUP, 'cpp')}\n"
              f"Write the code (loops, the model matrix, the uniform upload, the draw). glm is available; "
              f"shader.setMat4(\"model\", model) style helpers work too. Your code is run and the cubes it draws "
              f"are checked.\n= ?: ")

    def grade(response):
        status, message = check_draws(response, expected, colors, env)
        if status == INCORRECT:
            message += f"\n\n{code_block(model, 'cpp')}"
        return status, message

    return cpp_question(prompt, grade, hint, model)


# =====================================================================================================
# order: rendering steps, and draw order for transparency
# =====================================================================================================

# (title, steps, constraints): constraints are (before, after, why) with 0-based step numbers
ORDERS = [
    ("Set up a mesh: a VAO with a vertex buffer and an index buffer.", [
        "glGenVertexArrays(1, &vao);",
        "glBindVertexArray(vao);",
        "glGenBuffers(1, &vbo);",
        "glBindBuffer(GL_ARRAY_BUFFER, vbo);",
        "glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);",
        "glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);",
        "glEnableVertexAttribArray(0);",
        "glGenBuffers(1, &ebo);",
        "glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);",
        "glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);",
        "glBindVertexArray(0);",
    ], [(0, 1, "a VAO must be generated before it's bound"), (2, 3, "generate the VBO before binding it"),
        (3, 4, "glBufferData fills whatever buffer is bound to GL_ARRAY_BUFFER"),
        (3, 5, "glVertexAttribPointer reads from the buffer bound to GL_ARRAY_BUFFER at that moment"),
        (1, 5, "the VAO records the attribute setup, so bind it first"), (1, 6, "the VAO records enabled attributes"),
        (7, 8, "generate the EBO before binding it"),
        (1, 8, "the element buffer binding is stored in the VAO, so bind the VAO before the EBO"),
        (8, 9, "glBufferData(GL_ELEMENT_ARRAY_BUFFER, ...) fills the bound EBO"),
        (5, 10, "unbind the VAO only after it has recorded the attributes"), (6, 10, "unbind the VAO last"),
        (8, 10, "unbinding the VAO before binding the EBO leaves the VAO without one")]),
    ("One frame of a render loop.", [
        "glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);",
        "glUseProgram(program);",
        "glUniformMatrix4fv(viewLoc, 1, GL_FALSE, glm::value_ptr(view));",
        "glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));",
        "glBindVertexArray(vao);",
        "glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, 0);",
        "glfwSwapBuffers(window);",
        "glfwPollEvents();",
    ], [(0, 5, "clear before drawing, or the clear erases the cube"),
        (1, 2, "glUniform* sets uniforms of the program in use, so use it first"),
        (1, 3, "glUniform* sets uniforms of the program in use"),
        (2, 5, "the view matrix must be set before the draw that uses it"),
        (3, 5, "the model matrix must be set before the draw"), (4, 5, "bind the VAO before drawing from it"),
        (1, 5, "a draw uses the current program"), (5, 6, "swap after drawing, to show the finished frame"),
        (0, 6, "the clear belongs to this frame, before the swap")]),
    ("Draw the scene, then a skybox behind everything (drawn last to save fill rate).", [
        "drawScene();   // opaque objects, depth test on",
        "glDepthFunc(GL_LEQUAL);",
        "glUseProgram(skyProgram);",
        "glUniformMatrix4fv(skyViewLoc, 1, GL_FALSE, glm::value_ptr(glm::mat4(glm::mat3(view))));",
        "glBindVertexArray(skyVAO);",
        "glDrawArrays(GL_TRIANGLES, 0, 36);",
        "glDepthFunc(GL_LESS);",
    ], [(0, 5, "the sky is drawn after the scene, so the depth test skips pixels the scene covers"),
        (1, 5, "the sky sits at depth 1.0 exactly: it needs GL_LEQUAL while it's drawn"),
        (2, 3, "set the sky's uniforms after using its program"), (2, 5, "the sky draw needs the sky program"),
        (3, 5, "set the view (without translation) before drawing the sky"), (4, 5, "bind the sky's VAO first"),
        (5, 6, "restore GL_LESS after the sky is drawn"), (0, 1, "the scene uses the normal depth test (GL_LESS)")]),
    ("Shadow mapping: render depth from the light, then the scene with shadows.", [
        "glBindFramebuffer(GL_FRAMEBUFFER, shadowFBO);",
        "glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);",
        "glClear(GL_DEPTH_BUFFER_BIT);",
        "drawScene(depthProgram);   // from the light's point of view",
        "glBindFramebuffer(GL_FRAMEBUFFER, 0);",
        "glViewport(0, 0, width, height);",
        "glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);",
        "glBindTexture(GL_TEXTURE_2D, shadowMap);",
        "drawScene(litProgram);     // samples shadowMap",
    ], [(0, 2, "the clear applies to the bound framebuffer: bind the shadow FBO first"),
        (0, 3, "the depth pass must render into the shadow FBO"),
        (1, 3, "the shadow map has its own size: set the viewport before the depth pass"),
        (2, 3, "clear the old depth before the new depth pass"), (3, 4, "finish the depth pass before switching back"),
        (4, 6, "clear the window's framebuffer, not the shadow map: bind 0 first"),
        (4, 8, "the lit pass draws to the window (framebuffer 0)"), (5, 8, "restore the window's viewport"),
        (6, 8, "clear the window before drawing the lit scene"), (7, 8, "bind the shadow map before sampling it"),
        (3, 8, "the shadow map must be finished before the lit pass reads it")]),
    ("Load a texture from a PNG.", [
        "stbi_set_flip_vertically_on_load(true);",
        "unsigned char* data = stbi_load(\"atlas.png\", &w, &h, &channels, 4);",
        "glGenTextures(1, &texture);",
        "glBindTexture(GL_TEXTURE_2D, texture);",
        "glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_LINEAR);",
        "glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);",
        "glGenerateMipmap(GL_TEXTURE_2D);",
        "stbi_image_free(data);",
    ], [(0, 1, "the flip setting applies to images loaded after it"), (2, 3, "generate the texture before binding it"),
        (3, 4, "glTexParameteri sets the bound texture"), (3, 5, "glTexImage2D uploads into the bound texture"),
        (1, 5, "the pixels must be loaded before they're uploaded"),
        (5, 6, "mipmaps are made from the uploaded level 0"), (5, 7, "free the pixels only after uploading them")]),
    ("Opaque and transparent objects with blending.", [
        "drawOpaque();",
        "glEnable(GL_BLEND);",
        "glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);",
        "glDepthMask(GL_FALSE);   // transparent things don't write depth",
        "drawTransparentSortedFarToNear();",
        "glDepthMask(GL_TRUE);",
        "glDisable(GL_BLEND);",
    ], [(0, 4, "opaque first: glass blends with whatever is already behind it"),
        (1, 4, "blending must be on while the transparent objects draw"),
        (2, 4, "set the blend function before the transparent draw"),
        (3, 4, "turn depth writes off for the transparent pass"), (4, 5, "turn depth writes back on afterwards"),
        (4, 6, "disable blending only after the transparent pass"),
        (0, 3, "opaque objects need depth writes on")]),
]


def order_steps_question():
    title, steps, constraints = random.choice(ORDERS)
    order = list(range(len(steps)))
    while order == list(range(len(steps))):
        random.shuffle(order)
    shown = [steps[i] for i in order]  # shown[k] is step order[k]
    listing = "\n".join(f"{chr(65 + k)}:  {s}" for k, s in enumerate(shown))
    prompt = (f"Put these steps in a working order. {title}\n{code_block(listing, 'cpp')}\n"
              f"Answer with the letters in order (like {' '.join(chr(65 + k) for k in range(min(4, len(steps))))} "
              f"...).\n= ?: ")
    letters = {chr(65 + k): order[k] for k in range(len(steps))}
    model = "\n".join(steps)

    def grade(response):
        typed = re.findall(r"[A-Za-z]", re.sub(r"\b(then|and)\b", " ", response))
        typed = [t.upper() for t in typed]
        if sorted(typed) != sorted(letters):
            return RETRY, f"Use each letter {', '.join(sorted(letters))} exactly once."
        position = {letters[t]: k for k, t in enumerate(typed)}
        for before, after, why in constraints:
            if position[before] > position[after]:
                a = next(t for t in letters if letters[t] == before)
                b = next(t for t in letters if letters[t] == after)
                return INCORRECT, (f"Incorrect: {a} must come before {b}, because {why}. One working "
                                   f"order:\n{code_block(model, 'cpp')}")
        return CORRECT, "Correct!"

    q = Question(prompt, grade, "Find what each step depends on: a bind before the call that uses the binding, "
                                "a setting before the draw it affects.", multiline=False)
    q.reveal = code_block(model, "cpp")
    return q


def order_transparency_question():
    names = random.sample(["window", "glass", "crate", "rock", "leaf", "water", "lamp", "tree", "vase", "pane",
                           "bottle", "wall"], 6)
    camera = (0.0, 1.0, random.choice([3.0, 5.0, 6.0]))
    objs = []
    for name in names:
        while True:
            p = (random.randint(-4, 4), random.choice([0, 1, 2]), random.randint(-8, 2))
            d = math.dist(p, camera)
            if all(abs(d - math.dist(o[2], camera)) > 0.3 for o in objs) and p[2] < camera[2]:
                break
        objs.append((name, random.random() < 0.55, p))
    if not any(t for _, t, _ in objs):
        objs[0] = (objs[0][0], True, objs[0][2])
    if all(t for _, t, _ in objs):
        objs[-1] = (objs[-1][0], False, objs[-1][2])
    listing = "\n".join(f"{n:<8} {'transparent' if t else 'opaque':<12} at {vec_text(p)}  "
                        f"(distance {math.dist(p, camera):.2f})" for n, t, p in objs)
    prompt = (f"The camera is at {vec_text(camera)}. Give an order to draw these with alpha blending (depth test "
              f"on) so every transparent object shows what's behind it:\n{code_block(listing, 'text')}\n"
              f"Answer with the names in draw order.\n= ?: ")
    transparent = sorted([o for o in objs if o[1]], key=lambda o: -math.dist(o[2], camera))
    opaque = [o for o in objs if not o[1]]
    model = " ".join(o[0] for o in opaque + transparent)

    def grade(response):
        typed = re.findall(r"[a-z]+", response.lower())
        typed = [t for t in typed if t in names]
        if sorted(typed) != sorted(names):
            return RETRY, f"Use each name once: {', '.join(names)}."
        kinds = {n: (t, p) for n, t, p in objs}
        first_t = next(i for i, n in enumerate(typed) if kinds[n][0])
        late = [n for n in typed[first_t:] if not kinds[n][0]]
        if late:
            return INCORRECT, (f"Incorrect: {late[0]} is opaque but drawn after transparent things. Draw every "
                               f"opaque object first (any order; the depth test sorts them out), then the "
                               f"transparent ones. One working order: {model}")
        ts = typed[first_t:]
        dists = [math.dist(kinds[n][1], camera) for n in ts]
        if dists != sorted(dists, reverse=True):
            near_first = dists == sorted(dists)
            return INCORRECT, ("Incorrect: " + ("that's near to far. " if near_first else "") +
                               "Transparent objects go far to near (back to front), so each one blends over what's "
                               f"already behind it. One working order: {model}")
        return CORRECT, "Correct! Opaque first, then transparent from far to near."

    q = Question(prompt, grade, "Opaque first, in any order. Then the transparent ones, farthest first.")
    q.reveal = model
    return q


def order_question():
    return random.choice([order_steps_question, order_steps_question, order_transparency_question])()


if __name__ == "__main__":
    ask_in_terminal(random.choice([fill_question, scratch_question, loop_question, order_question])())
