"""The code runner next to the scratch paper: run a few lines of Python or C++ and get short error messages
("error: syntax line 1") instead of full compiler / traceback output.

Python runs in-process (Pyodide on the web) with a step limit. C++ compiles with the local compiler on the
desktop, and with Compiler Explorer (godbolt.org) on the web: web/app.js sends the source from wrap_cpp() and
hands the JSON reply to godbolt_result()."""
import builtins
import io
import os
import re
import sys
import subprocess
import tempfile
import traceback
from contextlib import redirect_stderr, redirect_stdout

from coding import TookTooLong, call_limited

MAX_OUTPUT = 4000  # characters of program output to show
MAX_ERRORS = 3


def clip(text):
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + "\n… (output cut off)"


# ---------------------------------------------------------------- Python

class _CappedOutput(io.StringIO):
    """stdout that stops growing once it is long enough (so `while True: print(1)` can't eat memory)."""

    def write(self, text):
        if self.tell() <= MAX_OUTPUT:
            return super().write(text)
        return len(text)


def _no_input(*args):
    raise RuntimeError("input() isn't available here")


PY_ERRORS = {
    "NameError": "unknown name",
    "UnboundLocalError": "variable used before it was set",
    "IndexError": "index out of range",
    "KeyError": "missing key",
    "TypeError": "wrong type",
    "ValueError": "bad value",
    "ZeroDivisionError": "division by zero",
    "AttributeError": "no such attribute",
    "RecursionError": "too much recursion",
    "ImportError": "can't import",
    "ModuleNotFoundError": "no such module",
    "AssertionError": "assert failed",
    "StopIteration": "iterator is empty",
    "OverflowError": "number too big",
    "RuntimeError": "runtime error",
}


def _python_line(error):
    """The last line of the user's own code in the traceback."""
    line = None
    for frame, number in traceback.walk_tb(error.__traceback__):
        if frame.f_code.co_filename == "<run>":
            line = number
    return line


def python_error(error):
    kind = type(error).__name__
    if isinstance(error, SyntaxError):  # includes IndentationError / TabError
        what = "indentation" if isinstance(error, IndentationError) else "syntax"
        return f"error: {what} line {error.lineno}"
    if isinstance(error, TookTooLong):
        return "error: took too long (infinite loop?)"
    line = _python_line(error)
    where = f" line {line}" if line else ""
    if isinstance(error, NameError) and getattr(error, "name", None):
        detail = f" '{error.name}'"
        if kind == "UnboundLocalError":
            return f"error: variable '{error.name}' used before it was set{where}"
    elif isinstance(error, ImportError) and getattr(error, "name", None):
        if sys.platform == "emscripten" and error.name.split(".")[0] == "torch":
            return f"error: {error.name} isn't in the browser's stand-in torch (the desktop app has the real one)"
        detail = f" '{error.name}'"
    elif isinstance(error, AttributeError) and getattr(error, "name", None):
        detail = f" '{error.name}'"
    elif isinstance(error, KeyError) and error.args:
        detail = f" {error.args[0]!r}"
    else:
        detail = ""
    if isinstance(error, RuntimeError) and str(error) == "input() isn't available here":
        return f"error: input() isn't available here{where}"
    summary = PY_ERRORS.get(kind, kind)
    if kind in ("ValueError", "AssertionError", "RuntimeError") and str(error):  # often raised on purpose
        message = str(error).split("\n")[0]  # torch's shape errors are long but they're the useful part
        detail = f" ({message[:110] + '…' if len(message) > 110 else message})"
    if kind == "Exception" or (kind not in PY_ERRORS and str(error)):  # raised by the user: show their message
        return f"error: {kind}: {str(error)[:80]}{where}"
    return f"error: {summary}{detail}{where}"


def run_python(code):
    """-> (output, error or "")."""
    out = _CappedOutput()
    namespace = {"__name__": "__main__", "__builtins__": {**vars(builtins), "input": _no_input}}
    try:
        compiled = compile(code, "<run>", "exec")
    except SyntaxError as error:
        return "", python_error(error)
    for name in re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", code, re.M):
        try:  # load libraries (torch takes seconds) before the infinite-loop timer starts
            __import__(name)
        except Exception:
            pass  # the run itself reports it
    try:
        with redirect_stdout(out), redirect_stderr(out):
            call_limited(exec, compiled, namespace, limit=5_000_000, seconds=3.0, only_file="<run>")
    except BaseException as error:  # SystemExit, KeyboardInterrupt from the user's code too
        if isinstance(error, SystemExit):
            return clip(out.getvalue()), ""
        return clip(out.getvalue()), python_error(error)
    return clip(out.getvalue()), ""


# ---------------------------------------------------------------- C++: wrapping snippets

PRELUDE = """#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>"""

TOP_LEVEL = re.compile(r"^(#|using\b|typedef\b|template\b|struct\b|class\b|enum\b|namespace\b|union\b)")
# `int add(int a, int b) {` / `std::vector<int> f(const std::vector<int>& v)` — a function definition at column 0
FUNCTION = re.compile(r"^(?!(?:if|for|while|switch|return|else|do)\b)[\w:<>,\s\*&]+?[\s\*&]\w+\s*\([^;]*\)\s*(const\s*)?(\{.*)?$")


def _depth_change(line):
    line = re.sub(r'"(\\.|[^"\\])*"|\'(\\.|[^\'\\])*\'|//.*', "", line)
    return line.count("{") - line.count("}")


# ---------------------------------------------------------------- C++: OpenGL (the camera view)
# Code that uses OpenGL / GLFW / glad / glm compiles against gl_shim.py's header instead of the real libraries:
# on the desktop it draws with real OpenGL offscreen and saves the frame; on the web it prints a trace of its GL
# calls that web/app.js replays with WebGL2.

GL_USE = re.compile(r"\bgl[A-Z]\w*\s*\(|\bglfw[A-Z]|\bglm::|#\s*include\s*[<\"](glad|GLFW|GL|OpenGL|glm)/")
GL_INCLUDE = re.compile(r"^\s*#\s*include\s*[<\"](glad|GLFW|GL|OpenGL|glm|KHR)/[^>\"]*[>\"]")
TRACE_MARK = "@gl@ "


def uses_gl(code):
    return bool(GL_USE.search(code))


def split_trace(text):
    """Program output -> (what it printed, the GL trace lines without their marker)."""
    plain, trace = [], []
    for line in text.split("\n"):
        at = line.find(TRACE_MARK)  # (after the program's own text when it printed without a newline)
        if at < 0:
            plain.append(line)
            continue
        if at:
            plain.append(line[:at])
        trace.append(line[at + len(TRACE_MARK):])
    return "\n".join(plain), trace


def wrap_cpp(code, gl=None):
    """Make a snippet compile on its own: add the usual #includes and, if there's no main(), put the loose
    statements inside one. Returns (source, line_map) where line_map[i] is the user's line for source line i+1.
    gl: for OpenGL code, "include" adds #include "gl_shim.hpp" (desktop), "inline" pastes the header in (web);
    the real GL/GLFW/glad/glm #includes become blank lines."""
    prelude_text = PRELUDE
    if gl:
        import gl_shim
        code = "\n".join("" if GL_INCLUDE.match(line) else line for line in code.split("\n"))
        prelude_text = ('#include "gl_shim.hpp"' if gl == "include" else gl_shim.SOURCE.strip("\n")) + "\n" + PRELUDE
    lines = code.split("\n")
    if re.search(r"\bmain\s*\(", code):
        prelude = prelude_text.split("\n")
        return "\n".join(prelude + lines), [None] * len(prelude) + list(range(1, len(lines) + 1))
    top, body = [], []  # (user line number, text)
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith((" ", "\t")) and (TOP_LEVEL.match(line) or FUNCTION.match(line)):
            # a declaration: take it, and everything up to where its braces close
            depth, started = 0, False
            while i < len(lines):
                top.append((i + 1, lines[i]))
                change = _depth_change(lines[i])
                depth += change
                started = started or "{" in lines[i]
                i += 1
                text = lines[i - 1].strip()
                if lines[i - 1].startswith("#") and not text.endswith("\\"):
                    break
                if depth <= 0 and (started or text.endswith(";")):
                    break
            continue
        body.append((i + 1, line))
        i += 1
    source, line_map = [], []
    for text in prelude_text.split("\n"):
        source.append(text)
        line_map.append(None)
    for number, text in top:
        source.append(text)
        line_map.append(number)
    source.append("int main() {")
    line_map.append(None)
    for number, text in body:
        source.append(text)
        line_map.append(number)
    source.append("}")
    line_map.append(None)
    return "\n".join(source), line_map


# ---------------------------------------------------------------- C++: short error messages

ANSI = re.compile(r"\x1b\[[0-9;]*[mK]")
DIAGNOSTIC = re.compile(r"^(?P<file>[^:\n]*):(?P<line>\d+):(?:(?P<col>\d+):)? (?P<kind>fatal error|error): (?P<text>.*)$")


def _quoted(text):
    found = re.findall(r"[‘'](.+?)[’']", text)
    return found[0] if found else ""


def short_cpp_message(text):
    """gcc / clang message -> a few words."""
    text = text.replace("‘", "'").replace("’", "'")
    name = _quoted(text)
    patterns = [
        (r"was not declared|undeclared identifier|is not a member of 'std'|no member named .* in namespace 'std'|"
         r"use of undeclared", f"unknown name '{name}'" if name else "unknown name"),
        (r"does not name a type|unknown type name|has not been declared", f"unknown type '{name}'" if name else "unknown type"),
        (r"^expected (.*?) (before|after|at|in)\b|^expected (.*)$", None),
        (r"redefinition|conflicting declaration|redeclared", f"'{name}' declared twice" if name else "declared twice"),
        (r"read-only|cannot assign to .*const|assignment of read-only", "assigning to a const"),
        (r"no matching function|no matching member function|too many arguments|too few arguments",
         "wrong arguments in call"),
        (r"has no member named|no member named", f"no member '{name}'" if name else "no such member"),
        (r"no match for 'operator|invalid operands", "operator doesn't work on these types"),
        (r"cannot convert|invalid conversion|no viable conversion|cannot initialize|could not convert",
         "wrong type"),
        (r"return-statement with a value|void function .* should not return a value", "returning a value from void"),
        (r"return-statement with no value|non-void function .* should return a value", "missing return value"),
        (r"lvalue required|expression is not assignable", "can't assign to that"),
        (r"cannot bind non-const lvalue reference|non-const lvalue reference", "can't bind reference to a temporary"),
        (r"call of overloaded .* is ambiguous|is ambiguous", "ambiguous call"),
        (r"use of deleted function|call to deleted|deleted", "uses a deleted function (copying a unique_ptr?)"),
        (r"is private|is a private member|private within this context", "member is private"),
        (r"No such file or directory|file not found", f"no such header '{name}'" if name else "no such header"),
        (r"invalid use of incomplete type|incomplete type", "incomplete type"),
        (r"not a pointer|indirection requires pointer|invalid type argument of unary '\*'", "not a pointer"),
        (r"base operand of '->'|member reference type .* is not a pointer|is a pointer; did you mean to use '->'",
         "wrong . or ->"),
    ]
    for pattern, message in patterns:
        match = re.search(pattern, text)
        if match:
            if message is None:  # "expected ';' before 'std'"
                what = match.group(1) or match.group(3) or ""
                what = re.sub(r"'(.+?)'", r"\1", what).replace(" or ", " or ")
                return f"syntax (expected {what})" if what and len(what) < 40 else "syntax"
            return message
    return re.sub(r"\s*\[-W[\w-]+\]$", "", text)[:70]


def _user_line(line, line_map):
    if line is None or not 1 <= line <= len(line_map):
        return None
    return line_map[line - 1]


def _missing_before(line, column, text, source_lines):
    """gcc puts "expected ';' before 'x'" on the line *after* the missing ';'. Point at the line that lacks it."""
    if not (text.startswith("expected") and " before " in text) or not column or not source_lines:
        return line
    current = source_lines[line - 1] if 1 <= line <= len(source_lines) else ""
    if column > len(current) - len(current.lstrip()) + 1:  # not at the start of the line: it's on this line
        return line
    previous = line - 1
    while previous >= 1 and not source_lines[previous - 1].strip():
        previous -= 1
    return previous if previous >= 1 else line


def simplify_cpp_errors(diagnostics, line_map, source=""):
    """diagnostics: (source line, column, message) from the compiler, in order. -> one string, a few lines."""
    seen, out = set(), []
    source_lines = source.split("\n")
    for line, column, text in diagnostics:
        line = _missing_before(line, column, text, source_lines)
        user = _user_line(line, line_map)
        message = "error: " + short_cpp_message(text) + (f" line {user}" if user else "")
        if message not in seen:
            seen.add(message)
            out.append(message)
    if not out:
        return "error: didn't compile"
    more = len(out) - MAX_ERRORS
    return "\n".join(out[:MAX_ERRORS] + ([f"(+{more} more)"] if more > 0 else []))


def parse_compiler_output(text, source_names=("<source>", "main.cpp", "example.cpp")):
    """Raw gcc / clang stderr -> (source line, message) pairs for errors in the user's file."""
    found = []
    for raw in ANSI.sub("", text).splitlines():
        match = DIAGNOSTIC.match(raw)
        if match and os.path.basename(match["file"]) in source_names:
            found.append((int(match["line"]), int(match["col"] or 0), match["text"]))
    return found


EXCEPTION = re.compile(r"(?:instance of|exception of type) '?([\w:<>]+)'?")


def runtime_error(code, stderr, timed_out=False):
    """Exit status of the program -> a short message, or "" if it finished normally."""
    if timed_out:
        return "error: took too long (infinite loop?)"
    stderr = ANSI.sub("", stderr or "")
    thrown = EXCEPTION.search(stderr)
    if thrown:
        return f"error: uncaught exception {thrown.group(1).rstrip(':')}"
    if "Assertion" in stderr and "failed" in stderr:
        return "error: assert failed"
    if code in (0, None):
        return ""
    signals = {11: "crashed: segmentation fault (bad pointer or out-of-range index)",  # same on Linux and macOS
               6: "crashed: aborted", 8: "crashed: division by zero",
               7: "crashed: bad memory access", 10: "crashed: bad memory access"}  # SIGBUS: Linux 7, macOS 10
    number = -code if code < 0 else code - 128 if code > 128 else None
    if number in signals:
        return "error: " + signals[number]
    return f"exited with code {code}"


# ---------------------------------------------------------------- C++: web (Compiler Explorer)

GODBOLT_URL = "https://godbolt.org/api/compiler/g132/compile"


def godbolt_request(source):
    return {"source": source, "lang": "c++", "allowStoreCodeDebug": False,
            "options": {"userArguments": "-std=c++20 -O1", "executeParameters": {"args": [], "stdin": ""},
                        "compilerOptions": {"executorRequest": True}, "filters": {"execute": True}}}


def godbolt_result(reply, line_map, source="", trace=None):
    """Compiler Explorer's JSON reply -> (output, error). trace: a list to collect the OpenGL trace lines in."""
    build = reply.get("buildResult") or {}
    if not reply.get("didExecute"):
        diagnostics = []
        for item in build.get("stderr") or []:
            tag = item.get("tag") or {}
            if tag.get("line") and tag.get("severity", 3) >= 3 and tag.get("file") in (None, "", "<source>"):
                text = re.sub(r"^(fatal )?error:\s*", "", ANSI.sub("", tag.get("text", "")))
                diagnostics.append((tag["line"], tag.get("column") or 0, text))
        if not diagnostics:  # no tags: fall back to the raw text
            raw = "\n".join(item.get("text", "") for item in build.get("stderr") or [])
            diagnostics = parse_compiler_output(raw)
        if build.get("code", 0) != 0 or diagnostics:
            return "", simplify_cpp_errors(diagnostics, line_map, source)
        return "", "error: couldn't run the program"
    output = "\n".join(item.get("text", "") for item in reply.get("stdout") or [])
    output, gl_lines = split_trace(output)
    if trace is not None:
        trace.extend(gl_lines)
    stderr = "\n".join(item.get("text", "") for item in reply.get("stderr") or [])
    error = runtime_error(reply.get("code"), stderr, reply.get("timedOut"))
    return clip(output), error


# ---------------------------------------------------------------- C++: desktop (local compiler)

def run_cpp_local(code, compiler="c++", seconds=3.0):
    """Compile with the local compiler and run. -> (output, error)."""
    return run_cpp_desktop(code, compiler, seconds)[:2]


def run_cpp_desktop(code, compiler="c++", seconds=3.0):
    """Compile with the local compiler and run. -> (output, error, frame): frame is the camera view (PPM image
    bytes) when OpenGL code drew something, else None. OpenGL needs macOS (an offscreen OpenGL 4.1 context)."""
    gl = uses_gl(code)
    if gl and sys.platform != "darwin":
        return "", "error: the OpenGL camera view needs macOS here (or use the web app)", None
    source, line_map = wrap_cpp(code, "include" if gl else None)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "main.cpp")
        exe = os.path.join(folder, "main")
        frame_path = os.path.join(folder, "frame.ppm")
        with open(path, "w") as file:
            file.write(source)
        flags = []
        if gl:
            import gl_shim
            with open(os.path.join(folder, "gl_shim.hpp"), "w") as file:
                file.write(gl_shim.SOURCE)
            flags = ["-DSS_GL_REAL", "-framework", "OpenGL"]
        frame = lambda: open(frame_path, "rb").read() if gl and os.path.exists(frame_path) else None
        try:
            built = subprocess.run([compiler, "-std=c++20", path, "-o", exe] + flags,
                                   capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return "", "error: no C++ compiler found (install Xcode command line tools or g++)", None
        except subprocess.TimeoutExpired:
            return "", "error: compiling took too long", None
        if built.returncode != 0:
            return "", simplify_cpp_errors(parse_compiler_output(built.stderr), line_map, source), None
        try:
            ran = subprocess.run([exe], capture_output=True, text=True, timeout=seconds, stdin=subprocess.DEVNULL,
                                 env={**os.environ, "SS_FRAME": frame_path})
        except subprocess.TimeoutExpired as stopped:
            output = stopped.stdout.decode(errors="replace") if isinstance(stopped.stdout, bytes) else stopped.stdout or ""
            return clip(output), runtime_error(None, "", timed_out=True), frame()
        return clip(ran.stdout), runtime_error(ran.returncode, ran.stderr), frame()
