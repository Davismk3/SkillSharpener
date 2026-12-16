"""Code formatting for question text: VS Code-style code panels and syntax highlighting.

Question text can contain
    ```python            a code panel with line numbers ("unnumbered" is still accepted: it joins comment paragraphs
                         into lines that wrap)
    ...code...
    ```
and `inline code` in backticks. parse() turns that into blocks the window (gui.py) and the web app draw,
with every piece of code split into (token type, text) pairs colored like VS Code's Dark+ theme."""
import re

# VS Code Dark+ colors, by token type
COLORS = {
    "plain": "#d4d4d4", "keyword": "#c586c0", "storage": "#569cd6", "type": "#4ec9b0", "function": "#dcdcaa",
    "variable": "#9cdcfe", "string": "#ce9178", "number": "#b5cea8", "comment": "#6a9955", "gutter": "#858585",
}
PANEL = "#1e1e1e"  # editor background

PY_CONTROL = set("if elif else for while return break continue pass raise try except finally with as import from "
                 "yield in not and or is del assert global nonlocal await async".split())
PY_STORAGE = set("def class lambda None True False self cls".split())
PY_BUILTINS = set("print len range enumerate zip sorted reversed sum min max abs any all map filter list dict set "
                  "tuple str int float bool type isinstance open input round divmod hex bin iter next super".split())
CPP_CONTROL = set("if else for while do return break continue switch case default goto try catch throw new delete "
                  "co_await co_return".split())
CPP_STORAGE = set("int double float char bool void auto const static unsigned signed long short struct class public "
                  "private protected virtual override final template typename using namespace constexpr explicit "
                  "inline nullptr true false this sizeof operator enum friend mutable noexcept".split())
GLSL_STORAGE = CPP_STORAGE | set("in out inout uniform flat smooth layout location core precision highp mediump lowp "
                                "discard".split())
GLSL_TYPES = set("vec2 vec3 vec4 ivec2 ivec3 ivec4 uvec2 uvec3 uvec4 mat2 mat3 mat4 sampler2D sampler2DArray "
                 "samplerCube uint GLuint GLint GLfloat GLsizei glm".split())
TYPE_NAMES = set("std torch nn F math np vector string map unordered_map set array unique_ptr shared_ptr string_view "
                 "size_t int32_t int64_t uint8_t pair optional span ostream istream runtime_error cout cin endl".split())

TOKEN = re.compile(r"""
    (?P<comment>\#.*|//.*)
  | (?P<string>[fFrRbB]?("([^"\\]|\\.)*"?|'([^'\\]|\\.)*'?))
  | (?P<number>\b(0[xXbB][0-9a-fA-F]+|\d+\.?\d*([eE][-+]?\d+)?)[uUlLfF]*\b)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<space>\s+)
  | (?P<other>.)
""", re.VERBOSE)


def highlight_words():
    """The word lists highlight() uses, for the web app's own copy of it (it colors the code boxes as you
    type, without waiting on Python)."""
    return {name: sorted(words) for name, words in [
        ("py_control", PY_CONTROL), ("py_storage", PY_STORAGE), ("py_builtins", PY_BUILTINS),
        ("cpp_control", CPP_CONTROL), ("cpp_storage", CPP_STORAGE), ("glsl_storage", GLSL_STORAGE),
        ("glsl_types", GLSL_TYPES), ("type_names", TYPE_NAMES)]}


def highlight(line, lang="python"):
    """One line of code -> [(token type, text), ...]."""
    if lang == "text":  # shown exactly as written, no coloring (custom typing targets)
        return [("plain", line)] if line else []
    cpp = lang in ("cpp", "glsl")  # GLSL (OpenGL shaders) is colored like C++, with its own keywords and types
    if cpp and line.lstrip().startswith("#"):  # preprocessor: #include <iostream>, #version 330 core
        m = re.match(r"(\s*#\s*\w*)(\s*)(.*)", line)
        return [("keyword", m.group(1)), ("plain", m.group(2)), ("string", m.group(3))]
    control, storage = (CPP_CONTROL, GLSL_STORAGE if lang == "glsl" else CPP_STORAGE) if cpp else (PY_CONTROL, PY_STORAGE)
    out = []
    matches = list(TOKEN.finditer(line))
    for i, m in enumerate(matches):
        kind, text = m.lastgroup, m.group()
        if kind == "comment" and cpp and text.startswith("#"):
            kind = "other"
        if kind == "comment" and lang == "python" and text.startswith("//"):
            kind = "other"
        if kind == "name":
            after = line[m.end():].lstrip()
            before = line[:m.start()].rstrip()
            if text in control:
                kind = "keyword"
            elif text in storage:
                kind = "storage"
            elif text in TYPE_NAMES or (cpp and text in GLSL_TYPES) or (text[0].isupper() and not text.isupper()):
                kind = "type"
            elif after.startswith("(") or (lang == "python" and text in PY_BUILTINS and not before.endswith(".")):
                kind = "function"
            elif cpp and after.startswith("<") and before.endswith("::"):
                kind = "function"  # std::make_unique<...>(
            else:
                kind = "variable"
        elif kind in ("space", "other"):
            kind = "plain"
        if out and out[-1][0] == kind:  # merge neighbours of the same color
            out[-1] = (kind, out[-1][1] + text)
        else:
            out.append((kind, text))
    return out


CHOICE_LINE = re.compile(r"^[a-g]\) ")
FENCE = re.compile(r"^```(\w*)( numbered| unnumbered)?\s*$")
# Lines whose columns must line up (matrix rows like "A = [  2  -1 ]"): drawn in the monospace pixel font;
# everything else uses the proportional one (its narrow letters like l and i take less room)
ALIGNED = re.compile(r"^\s*(\w+\s*=\s*)?\[.*\S\s{2,}\S.*\]\s*$")


def code_block(code, lang="python", numbered=True):
    """Wrap code in the marker that makes it a code panel."""
    marker = " numbered" if numbered else " unnumbered"
    return f"```{lang}{marker}\n{code.strip(chr(10))}\n```"


COMMENT_LINE = re.compile(r"^(\s*)(#|//) ?(.*)$")


def join_comments(lines, lang="python"):
    """Join a comment paragraph written over several lines into one line, so the app can wrap it to the
    screen width. Lines that are indented after the marker (aligned lists), end a list intro (:), or start
    with "or:" stay separate."""
    marker = "//" if lang in ("cpp", "glsl") else "#"
    out = []
    for line in lines:
        here = COMMENT_LINE.match(line)
        before = COMMENT_LINE.match(out[-1]) if out else None
        here = here if here and here.group(2) == marker else None
        before = before if before and before.group(2) == marker else None
        if (here and before and here.group(1) == before.group(1) and here.group(2) == before.group(2)
                and here.group(3) and before.group(3) and not here.group(3).startswith((" ", "or:", "use it:"))
                and not before.group(3).startswith(" ") and not before.group(3).endswith(":")):
            out[-1] = out[-1].rstrip() + " " + here.group(3)
        else:
            out.append(line)
    return out


# ---------- math: equations and variables in the LaTeX font (Latin Modern), in a box ----------
#
# In math modes, parse() finds the math in each line by itself, so question code stays plain strings:
# words are prose, and runs of variables, numbers, operators and symbols between them are math. A line that is
# all math (apart from "= ?" or punctuation at the end) is shown as an equation box; math inside a sentence
# becomes small boxes. Each box holds pieces [text, italic, level]: letters are italic like LaTeX variables,
# function names (sin, ln, det) upright, and level 1/2 are superscripts, -1 subscripts.

FUNCTIONS = set("sin cos tan sec csc cot ln log exp det arcsin arccos arctan sinh cosh tanh max min tr rank trace sqrt".split())
MATH_WORDS = FUNCTIONS | {"dx", "dy", "dz", "dt", "du"}
PROSE_SHORT = set("""a an as at be by do go if in is it no of on or so to up we ok and any are buy can die for get
    has how ice its off one out own row set sit the two yes you all but not use per may let way PIN Sam try by my
    why dry fly sum""".split())
SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ᵀ", "0123456789−+T"))
MATH_SYMBOLS = set("∇∂∫√×·^_′'∑∞πωθλδεϵ±∓≤≥≠→") | set(SUPERSCRIPTS)
MATH_TOKEN = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?|\s+|.")
OPERATION = re.compile(r"[\d)]°?\s*[-−+*/=<>×]\s*[-−\d(√]")
EXPRESSION = re.compile(r"\S\s[-+=<>×/·]\s\S")  # "x^6 - 1": a whole expression, not just a variable
BREAK = re.compile(r"[.:;](?=\s)|[A-Za-z0-9]+-[a-z]{2,}")  # sentence ends, and words like L-shaped, x-axis
UNIT = re.compile(r"(?:(?<=\d )|(?<=in ))(?:cm|mm|km|m|ft)[²³]?(?![A-Za-z])")  # 3 cm, in m²: words, not math
HINT = re.compile(r"\((?:as |e\.g\.|eg )(?:[^()]|\([^()]*\))*\)|[A-Za-z]+'[a-z]+")  # ...and couldn't, it's  # "(as [[a, b], [c, d]])", "(e.g. 2, -3)": answer formats


def _word_is_math(word, before, after, neighbours_prose):
    """Is this run of letters math (a variable, xy, sin) rather than an English word?"""
    if word in MATH_WORDS:
        return True
    if before.endswith("_"):  # u_tt
        return True
    if word in ("st", "nd", "rd", "th") and before[-1:].isdigit():  # 1st, 2nd
        return False
    if len(word) == 1:
        sentence_start = not before.strip() or before.rstrip().endswith((".", "?", "!", ":"))
        article = (word == "a" or word in "AI" and sentence_start or word == "I" and neighbours_prose) and (re.match(r" \d", after) or (neighbours_prose and re.match(r" [A-Za-z]", after)))
        return not article  # "A pizza", "a 3 ft by 3 ft rectangle" vs "of A", "angle A = 45°"
    if word.lower() in PROSE_SHORT or word in PROSE_SHORT or len(word) >= 4:
        return False
    attached = (before[-1:] and not before[-1].isspace() and before[-1] not in ",;:") or \
               (after[:1] and not after[0].isspace() and after[0] not in ",;:.?")
    mixed = not (word.islower() or word.istitle())
    return bool(attached or mixed or not set(word.lower()) & set("aeiou"))


def _trim(segment):
    """Strip what sits around the math but isn't part of it: spaces, punctuation, a trailing "= ?",
    unmatched brackets."""
    while True:
        before = segment
        segment = segment.strip(" \t,;:.?!")
        if segment.endswith("="):
            segment = segment[:-1]
        if segment.startswith("="):
            segment = segment[1:]
        for open_, close in ("()", "[]"):
            if segment.endswith(open_):  # "g (scalar fields)"
                segment = segment.rstrip(open_).rstrip()
            if segment.startswith(open_) and segment.count(open_) > segment.count(close):
                segment = segment[1:]
            if segment.endswith(close) and segment.count(close) > segment.count(open_):
                segment = segment[:-1]
            if segment.startswith(close):
                segment = segment.lstrip(close)
        if segment == before:
            return segment


def _is_math(segment):
    return bool(segment) and (any(c.isalpha() and c.isascii() for c in segment)
                              or any(c in MATH_SYMBOLS for c in segment) or bool(OPERATION.search(segment)))


def _split_top_level(segment):
    """"f, g" -> ["f", "g"]: commas outside brackets separate the variables in a sentence."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(segment):
        depth += c in "([{" and 1 or c in ")]}" and -1 or 0
        if c == "," and depth == 0:
            parts.append(segment[start:i])
            start = i + 1
    return [p.strip() for p in parts + [segment[start:]]]


def math_runs(line, compact_indices=False):
    """One line -> runs: ["plain", text] and ["math", [display, pieces]]. Lines that aren't math come back as
    a single plain run."""
    whole = line.strip()
    if not whole or (whole.startswith("(") and _closing(whole, 0) == len(whole) - 1):
        return [["plain", line]] if line else []  # blank, or a whole-line note like "(yes or no)"
    hints = [(m.start(), m.end()) for pattern in (HINT, UNIT, BREAK) for m in pattern.finditer(line)]
    hints.sort()
    tokens = [(m.start(), m.group()) for m in MATH_TOKEN.finditer(line)]
    words = [(i, t) for i, t in tokens if t.isalpha()]

    def compact_index(word):  # Aij, epsilon_ijk... and products of variables like Ax
        return compact_indices and (bool(re.fullmatch(r"(?:epsilon|[A-Za-zδϵε])[ijk]+", word, re.IGNORECASE))
                                    or (bool(re.fullmatch(r"[A-Z][a-z]", word)) and word.lower() not in PROSE_SHORT))

    def prose_at(k):  # (hints like "(as ...)" don't count)
        return 0 <= k < len(words) and not compact_index(words[k][1]) and not any(a <= words[k][0] < b for a, b in hints) and not _word_is_math(words[k][1], line[:words[k][0]],
                                                          line[words[k][0] + len(words[k][1]):], False)
    prose = []  # (start, end) of the prose words
    for k, (i, word) in enumerate(words):
        if compact_index(word) or any(a <= i < b for a, b in hints):
            continue
        neighbours = prose_at(k + 1)  # an article comes before a word
        if not _word_is_math(word, line[:i], line[i + len(word):], neighbours):
            prose.append((i, i + len(word)))
    cuts = sorted(prose + hints)
    # the stretches between prose words and hints are math candidates
    runs, pos = [], 0
    gaps = []
    for a, b in cuts:
        gaps.append((pos, a))
        pos = max(pos, b)
    gaps.append((pos, len(line)))
    all_math = not prose  # (an answer-format hint after it is fine)
    found = []
    for a, b in gaps:
        raw = line[a:b]
        segment = _trim(raw)
        if _is_math(segment):
            start = a + raw.index(segment)
            if not all_math and segment.startswith("(") and _closing(segment, 0) == len(segment) - 1:
                segment, start = segment[1:-1], start + 1  # "Incorrect ((2x + 1)^3)": the outer ( ) are the sentence's
            found.append((start, start + len(segment), segment))
    if not found:
        return [["plain", line]]
    display = all_math and len(found) == 1
    pos = 0
    for start, end, segment in found:
        if start > pos:
            runs.append(["plain", line[pos:start].lstrip() if pos == 0 and display else line[pos:start]])
        parts = [segment] if display or len(segment) > 12 else _split_top_level(segment)
        for n, part in enumerate(parts):
            if n:
                runs.append(["plain", ", "])
            inline_eq = bool(EXPRESSION.search(part)) and not compact_indices  # (index equations stay chips in the sentence)
            runs.append(["math", [display or inline_eq, math_pieces(part, compact_indices)]])
        pos = end
    if pos < len(line):
        runs.append(["plain", line[pos:]])
    return [r for r in runs if r[0] == "math" or r[1]]


def _closing(text, i):
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "(" and 1 or text[j] == ")" and -1 or 0
        if depth == 0:
            return j
    return len(text)


def math_pieces(text, compact_indices=False):
    """Typeset math: [[text, italic, level, mark], ...] with superscripts for ^ (and ², ᵀ), subscripts for _,
    real minus signs and primes, upright function names and italic variables. Square roots are drawn like
    LaTeX's: the √ (mark "root", raised) and a bar over what's under it (mark "bar"; sqrt's parentheses go)."""
    out = []
    state = {"mark": ""}

    def add(piece, italic, level, mark=None):
        mark = state["mark"] if mark is None else mark
        if out and out[-1][1:] == [italic, level, mark] and not mark.startswith("root"):
            out[-1][0] += piece
        else:
            out.append([piece, italic, level, mark])

    def root(s, i, level):
        """The √ at s[i] and what's under it: a (group) or a number or letter. Returns where it ends."""
        add("√", False, level, "root")
        under = re.match(r"\d+(\.\d+)?|[A-Za-z]", s[i + 1:])
        if s[i + 1:i + 2] == "(":
            end = _closing(s, i + 1)
            inside, after = s[i + 2:end], end + 1
        elif under:
            inside, after = under.group(), i + 1 + len(under.group())
        else:
            return i + 1
        saved, state["mark"] = state["mark"], "bar"
        first = len(out)
        walk(inside, level)
        state["mark"] = saved
        if any(p[2] > level for p in out[first:]):  # a superscript under the bar: raise the bar (and √) above it
            out[first - 1][3] = "root tall"
            for p in out[first:]:
                p[3] = "bar tall" if p[3] == "bar" else p[3]
        return after

    def walk(s, level):
        i = 0
        while i < len(s):
            c = s[i]
            if c == "√":
                i = root(s, i, level)
            elif c in "^_" and i + 1 < len(s):
                inner = level + 1 if c == "^" else -1
                if s[i + 1] == "{":  # LaTeX's x_{1, 2}
                    j = s.find("}", i + 1) if "}" in s[i + 1:] else len(s)
                    walk(s[i + 2:j], inner)
                    i = j + 1
                elif s[i + 1] == "(":
                    j = _closing(s, i + 1)
                    walk(s[i + 2:j], inner)
                    i = j + 1
                else:
                    m = re.match(r"-?\d+|[A-Za-z]" if c == "^" else r"[A-Za-z0-9]+", s[i + 1:])
                    if m:
                        walk(m.group(), inner)
                        i += 1 + len(m.group())
                    else:
                        add(c, False, level)
                        i += 1
            elif c in SUPERSCRIPTS:
                j = i
                while j < len(s) and s[j] in SUPERSCRIPTS:
                    j += 1
                add("".join(SUPERSCRIPTS[ch] for ch in s[i:j]), False, level + 1)
                i = j
            elif (c.isascii() and c.isalpha()) or c in "δϵε":
                compact = re.match(r"(epsilon|[A-Za-zδϵε])([ijk]+)(?![A-Za-z])", s[i:], re.IGNORECASE) if compact_indices else None
                if compact:
                    add(compact.group(1), True, level)
                    add(compact.group(2), True, -1, "compact-index")
                    i += len(compact.group())
                    continue
                m = re.match(r"[A-Za-z]+", s[i:])
                if not m:  # standalone Greek index symbols such as δ or ε
                    add(c, True, level)
                    i += 1
                    continue
                word = m.group()
                name = next((f for f in sorted(FUNCTIONS, key=len, reverse=True) if word.startswith(f)), None)
                if name == "sqrt":
                    i = root(s[:i] + "√" + s[i + 4:], i, level) + 3  # back to s's positions ("sqrt" is 3 longer)
                elif name and (len(word) == len(name) or s[i + len(name):i + len(name) + 1] != "("):
                    if out and out[-1][0][-1:].isalnum() | (out[-1][0][-1:] == ")"):
                        add("\u2009", False, level)  # a thin space: 4 sin(x), like LaTeX
                    add(name, False, level)
                    i += len(name)
                elif c == "x" and level >= 0 and re.match(r"\s", s[i + 1:i + 2] or "a") and \
                        re.search(r"\d\s$", s[:i]):  # "6 x 4": times
                    add("×", False, level)
                    i += 1
                else:
                    add(c, True, level)
                    i += 1
            elif c == "-":
                add("−", False, level)
                i += 1
            elif c == "'":
                add("′", False, level)
                i += 1
            elif c == "*":
                add("·", False, level)
                i += 1
            else:
                add(c, False, level)
                i += 1

    walk(text, 0)
    # A^i_j: an upper index right before a lower one (or after it) is stacked over it, like LaTeX
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j][2] == out[i][2] and out[j][3] == "":
            j += 1
        k = j
        while k < len(out) and out[k][2] == -out[i][2] and out[k][3] == "":
            k += 1
        if abs(out[i][2]) == 1 and j > i and k > j:
            for p in out[i:k]:
                p[3] = "stack-sup" if p[2] > 0 else "stack-sub"
            i = k
        else:
            i += 1
    return out


def math_text(pieces):
    """The plain text of typeset math (for measuring)."""
    return "".join(p[0] for p in pieces)


def parse(text, lang="python", math=False, compact_indices=False):
    """Question text -> blocks (JSON-friendly lists):
         ["text", [[is_choice, [["plain", str] | ["code", [[token, str], ...]] | ["math", [display, pieces]], ...],
                    aligned], ...]]                                                     (one per line)
         ["code", wrap_comments, [[[token, str], ...], ...]]                           (one entry per line)
         ["matrix", [row, ...]]                                                        (math only: matrix rows)
    lang is used for inline `code` (code panels name their own language). math=True (the math modes) finds
    equations and variables and typesets them (see math_runs)."""
    blocks, lines = [], text.split("\n")
    i = 0
    while i < len(lines):
        fence = FENCE.match(lines[i])
        if fence:
            block_lang = fence.group(1) or lang
            # every panel shows line numbers; "unnumbered" panels (annotated answers) also join their comment
            # paragraphs into single lines that the app wraps to the screen width
            wrap_comments = fence.group(2) == " unnumbered"
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            code_lines = join_comments(lines[i + 1:j], block_lang) if wrap_comments else lines[i + 1:j]
            blocks.append(["code", wrap_comments, [highlight(l, block_lang) for l in code_lines]])
            i = j + 1
            continue
        if math and ALIGNED.match(lines[i]) and not CHOICE_LINE.match(lines[i]):
            j = i  # matrix rows (and the "A = [" before them) go in one box, in the LaTeX typewriter font
            while j < len(lines) and lines[j].strip() and (ALIGNED.match(lines[j]) or lines[j].lstrip().startswith("[")):
                j += 1
            blocks.append(["matrix", [l.rstrip().replace("-", "−") for l in lines[i:j]]])
            i = j
            continue
        if not blocks or blocks[-1][0] != "text":
            blocks.append(["text", []])
        if math and "`" not in lines[i]:
            blocks[-1][1].append([bool(CHOICE_LINE.match(lines[i])), math_runs(lines[i], compact_indices), False])
            i += 1
            continue
        runs = []
        for k, part in enumerate(re.split(r"`([^`]+)`", lines[i])):
            if part:
                runs.append(["code", highlight(part, lang)] if k % 2 else ["plain", part])
        blocks[-1][1].append([bool(CHOICE_LINE.match(lines[i])), runs, bool(ALIGNED.match(lines[i]))])
        i += 1
    # drop blank lines right before/after a code panel (the panel has its own spacing)
    for b in range(len(blocks)):
        if blocks[b][0] == "text":
            text_lines = blocks[b][1]
            while b + 1 < len(blocks) and text_lines and not text_lines[-1][1]:
                text_lines.pop()
            while b > 0 and text_lines and not text_lines[0][1]:
                text_lines.pop(0)
    return [b for b in blocks if b[0] != "text" or b[1]]


def plain(text):
    """For the terminal: code panels become plain (numbered) lines, backticks stay."""
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        fence = FENCE.match(lines[i])
        if not fence:
            out.append(lines[i])
            i += 1
            continue
        j = i + 1
        while j < len(lines) and lines[j].strip() != "```":
            j += 1
        code = lines[i + 1:j]
        width = len(str(len(code)))
        out += [f"{n:>{width}} | {l}" for n, l in enumerate(code, 1)]
        i = j + 1
    return "\n".join(out)


MATH_MODES = set()  # filled in by main.py: the modes in the math categories


def is_math(mode):
    return mode in MATH_MODES


def lang_for(mode):
    return "cpp" if mode in ("C++", "OpenGL") else "python"
