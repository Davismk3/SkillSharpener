"""Code formatting for question text: VS Code-style code panels and syntax highlighting.

Question text can contain
    ```python            a code panel (```cpp for C++; add "numbered" for line numbers: ```cpp numbered)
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


def highlight(line, lang="python"):
    """One line of code -> [(token type, text), ...]."""
    if lang == "cpp" and line.lstrip().startswith("#"):  # preprocessor: #include <iostream>
        m = re.match(r"(\s*#\s*\w+)(\s*)(.*)", line)
        return [("keyword", m.group(1)), ("plain", m.group(2)), ("string", m.group(3))]
    control, storage = (CPP_CONTROL, CPP_STORAGE) if lang == "cpp" else (PY_CONTROL, PY_STORAGE)
    out = []
    matches = list(TOKEN.finditer(line))
    for i, m in enumerate(matches):
        kind, text = m.lastgroup, m.group()
        if kind == "comment" and lang == "cpp" and text.startswith("#"):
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
            elif text in TYPE_NAMES or (text[0].isupper() and not text.isupper()):
                kind = "type"
            elif after.startswith("(") or (lang == "python" and text in PY_BUILTINS and not before.endswith(".")):
                kind = "function"
            elif lang == "cpp" and after.startswith("<") and before.endswith("::"):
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
FENCE = re.compile(r"^```(\w*)( numbered)?\s*$")
# Lines whose columns must line up (matrix rows like "A = [  2  -1 ]"): drawn in the monospace pixel font;
# everything else uses the proportional one (its narrow letters like l and i take less room)
ALIGNED = re.compile(r"^\s*(\w+\s*=\s*)?\[.*\S\s{2,}\S.*\]\s*$")


def code_block(code, lang="python", numbered=False):
    """Wrap code in the marker that makes it a code panel."""
    return f"```{lang}{' numbered' if numbered else ''}\n{code.strip(chr(10))}\n```"


COMMENT_LINE = re.compile(r"^(\s*)(#|//) ?(.*)$")


def join_comments(lines, lang="python"):
    """Join a comment paragraph written over several lines into one line, so the app can wrap it to the
    screen width. Lines that are indented after the marker (aligned lists), end a list intro (:), or start
    with "or:" stay separate."""
    marker = "//" if lang == "cpp" else "#"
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


def parse(text, lang="python"):
    """Question text -> blocks (JSON-friendly lists):
         ["text", [[is_choice, [["plain", str] | ["code", [[token, str], ...]], ...], aligned], ...]]   (one per line)
         ["code", numbered, [[[token, str], ...], ...]]                                         (one entry per line)
    lang is used for inline `code` (code panels name their own language)."""
    blocks, lines = [], text.split("\n")
    i = 0
    while i < len(lines):
        fence = FENCE.match(lines[i])
        if fence:
            block_lang = fence.group(1) or lang
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            code_lines = lines[i + 1:j] if fence.group(2) else join_comments(lines[i + 1:j], block_lang)
            blocks.append(["code", bool(fence.group(2)), [highlight(l, block_lang) for l in code_lines]])
            i = j + 1
            continue
        if not blocks or blocks[-1][0] != "text":
            blocks.append(["text", []])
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
        out += [f"{n:>{width}} | {l}" for n, l in enumerate(code, 1)] if fence.group(2) else ["    " + l for l in code]
        i = j + 1
    return "\n".join(out)


def lang_for(mode):
    return "cpp" if mode == "C++" else "python"
