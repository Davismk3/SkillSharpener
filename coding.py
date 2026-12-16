"""Question builders shared by the C++, Python and PyTorch modes.

Kinds of question:
  bug_question      - numbered code, answer with the line number; always explains the bug
  short_question    - a short typed answer, checked against accepted spellings
  output_question   - "what does this print?", the answer comes from actually running the Python
  python_code_question  - write 2-3 lines of Python; it's run against test cases
  pattern_code_question - write 2-3 lines of C++/PyTorch; checked for the key pieces
"""
import contextlib
import io
import random
import re
import sys
import time

from question import CORRECT, INCORRECT, RETRY, Question
from rich import code_block

BUG_MARK = "@@"  # put at the end of the buggy line in the source text; it's removed before showing


# ---------- find the bug ----------

def bug_question(code, why, hint=None, lang="python"):
    lines = code.strip("\n").split("\n")
    marked = [i for i, line in enumerate(lines, 1) if line.rstrip().endswith(BUG_MARK)]
    assert len(marked) == 1, code
    bug_line = marked[0]
    lines = [line.rstrip().removesuffix(BUG_MARK).rstrip() for line in lines]
    prompt = f"Which line has the bug?\n\n{code_block(chr(10).join(lines), lang, numbered=True)}\n\nline = ?: "

    def grade(response):
        found = re.search(r"\d+", response)
        if not found or not 1 <= int(found.group()) <= len(lines):
            return RETRY, f"Type a line number from 1 to {len(lines)}."
        if int(found.group()) == bug_line:
            return CORRECT, f"Correct! Line {bug_line}: {why}"
        return INCORRECT, f"Incorrect, it's line {bug_line}: {why}"

    return Question(prompt, grade, hint)


# ---------- short answer ----------

def squash(text):
    """Lowercase, no spaces, no trailing semicolon/period: for comparing short answers."""
    return re.sub(r"\s+", "", text.strip().lower().replace("`", "")).rstrip(";.")


def short_question(question, answers, why, hint=None, same=squash):
    """answers: accepted spellings; the first is the one shown."""
    if isinstance(answers, str):
        answers = [answers]
    prompt = f"{question}\n= ?: "

    def grade(response):
        if not response.strip():
            return RETRY, "Type an answer."
        if any(same(response) == same(a) for a in answers):
            return CORRECT, f"Correct! {why}".rstrip()
        return INCORRECT, f"Incorrect ({answers[0]}). {why}".rstrip()

    return Question(prompt, grade, hint)


# ---------- what does this print? (Python, run for real) ----------

def run_and_capture(code):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(code, {"__name__": "__snippet__"})
    except Exception as e:
        return out.getvalue() + type(e).__name__
    return out.getvalue()


def same_output(a, b):
    """Compare printed output, ignoring spacing differences around punctuation and quote style."""
    def norm(s):
        s = s.strip().replace('"', "'")
        s = re.sub(r"[ \t]+", " ", s)
        s = re.sub(r" ?([,:\[\](){}=]) ?", r"\1", s)
        return "\n".join(line.strip() for line in s.splitlines())
    return norm(a) == norm(b)


def output_question(code, why="", hint=None, intro="What does this print?"):
    code = code.strip("\n")
    expected = run_and_capture(code).rstrip("\n")
    error_note = " (if it raises an error, type the exception name)" if "Error" in expected or "Exception" in expected else ""
    prompt = f"{intro}{error_note}\n\n{code_block(code)}\n\n= ?: "
    shown = expected.replace("\n", " / ")

    def grade(response):
        if not response.strip():
            return RETRY, "Type what it prints (use / or new lines between printed lines)."
        typed = "\n".join(part for part in re.split(r"\s*/\s*(?![^\[\](){}]*[\])}])|\n", response))
        if same_output(typed, expected) or same_output(response, expected):
            return CORRECT, f"Correct! {why}".rstrip()
        return INCORRECT, f"Incorrect ({shown}). {why}".rstrip()

    return Question(prompt, grade, hint)


# ---------- write code: Python (run against tests) ----------

class TookTooLong(Exception):
    pass


def call_limited(function, *args, limit=2_000_000, seconds=3.0, only_file=None):
    """Call with a step limit, so an accidental infinite loop can't freeze the app.
    Counts bytecode ops (line events alone miss loops like `while True: pass`), with a time cap too.
    only_file: count only code compiled under that file name (so library code like torch runs untraced)."""
    steps = [0]
    deadline = time.monotonic() + seconds

    def tracer(frame, event, arg):
        if event == "call":
            if only_file and frame.f_code.co_filename != only_file:
                return None  # library code: don't trace inside it
            frame.f_trace_opcodes = True
        steps[0] += 1
        if steps[0] > limit or (steps[0] % 4096 == 0 and time.monotonic() > deadline):
            raise TookTooLong("took too long (infinite loop?)")
        return tracer

    sys.settrace(tracer)
    try:
        return function(*args)
    finally:
        sys.settrace(None)


def run_limited(code, namespace):
    """exec with a step limit."""
    compiled = compile(code, "<your answer>", "exec")
    call_limited(exec, compiled, namespace)


def python_code_question(task, cases, check, model, hint=None, forbid=(), require=()):
    """
    task:   what to write, naming the given variables and what to define
    cases:  list of dicts of given variables (each run starts from a fresh copy)
    check:  function(namespace, case) -> True if the answer did the job for that case,
            or a string saying what went wrong
    model:  a model answer, shown after grading
    forbid: list of (regex, message): shortcuts the exercise rules out (e.g. sorted() in "write a sort")
    require: list of (regex, message): the technique the exercise is about (e.g. a set for fast lookups)
    """
    prompt = f"{task}\n(write Python; several lines are fine)\n= ?: "
    model = annotate(model, "python")
    wrong_tail = f"\n\nCorrect code:\n{code_block(model, 'python')}"

    def grade(response):
        code = response.strip("\n")
        if not code.strip():
            return RETRY, "Write some code."
        try:
            compile(code, "<your answer>", "exec")
        except SyntaxError as e:
            return RETRY, f"Syntax error (line {e.lineno}): {e.msg}. Fix it and submit again."
        without_comments = re.sub(r"#.*", "", code)
        for regex, message in forbid:
            if re.search(regex, without_comments):
                return RETRY, f"{message} Change it and submit again."
        for regex, message in require:
            if not re.search(regex, without_comments):
                return RETRY, f"{message} Change it and submit again."
        for case in cases:
            namespace = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in case.items()}
            try:
                run_limited(code, namespace)
            except Exception as e:
                return INCORRECT, f"Incorrect, your code raised {type(e).__name__}: {e}{wrong_tail}"
            try:
                ok = check(namespace, case)
            except KeyError as e:  # the check looked up a name the answer never defined
                return INCORRECT, f"Incorrect, your code needs to define `{e.args[0]}`.{wrong_tail}"
            except Exception as e:
                return INCORRECT, f"Incorrect, calling it raised {type(e).__name__}: {e}{wrong_tail}"
            if isinstance(ok, str):
                return INCORRECT, f"Incorrect: {ok}{wrong_tail}"
            if not ok:
                given = ", ".join(f"{k} = {v!r}" for k, v in case.items())
                where = f"for {given}" if given else "on the test inputs: it doesn't do what was asked"
                return INCORRECT, f"Incorrect {where}.{wrong_tail}"
        return CORRECT, f"Correct! (passed {len(cases)} test{'s' * (len(cases) != 1)})\n\nAlternative approach:\n{code_block(model, 'python')}"

    return with_reveal(Question(prompt, grade, hint, multiline=True), model, "python")
    return Question(prompt, grade, hint, multiline=True)


# ---------- write code: C++ / PyTorch (checked for the key pieces) ----------

def pattern(p, cpp=False):
    """Readable regex: a space means 'optional whitespace'; in C++, std:: is optional."""
    p = p.replace(" ", r"\s*")
    if cpp:
        p = p.replace("std::", r"(?:std::)?")
    return re.compile(p)


def pattern_code_question(task, requirements, model, why="", hint=None, cpp=False, forbid=(), glsl=False):
    """
    glsl: the answer is OpenGL shader code (checked like C++, shown as GLSL)
    requirements: list of (regex or [alternative regexes], description of what's missing)
    forbid:       list of (regex, description of the mistake)
    """
    reqs = [([pattern(p, cpp) for p in (alts if isinstance(alts, list) else [alts])], desc)
            for alts, desc in requirements]
    bans = [(pattern(p, cpp), desc) for p, desc in forbid]
    cpp = cpp or glsl
    lang = "GLSL" if glsl else "C++" if cpp else "Python/PyTorch"
    prompt = f"{task}\n(write {lang}; a line or a few)\n= ?: "
    code_lang = "glsl" if glsl else "cpp" if cpp else "python"
    model = annotate(model, code_lang)
    note = f"\n{why}" if why else ""
    tail = f"\n\nCorrect code:\n{code_block(model, code_lang)}{note}"

    def grade(response):
        code = re.sub(r"//.*", "", response) if cpp else re.sub(r"#.*", "", response)
        if not code.strip():
            return RETRY, "Write some code."
        for regex, desc in bans:
            if regex.search(code):
                return INCORRECT, f"Incorrect: {desc}{tail}"
        missing = [desc for alts, desc in reqs if not any(r.search(code) for r in alts)]
        if missing:
            return INCORRECT, "Incorrect, missing: " + "; ".join(missing) + tail
        return CORRECT, f"Correct!\n\nAlternative approach:\n{code_block(model, code_lang)}{note}"

    return with_reveal(Question(prompt, grade, hint, multiline=True), model, code_lang)


def with_reveal(question, model, lang):
    """Attach the model answer so the app can show it on request (the question stays open)."""
    question.reveal = code_block(model, lang)
    question.code_lang = lang  # the answer box colors code in this language
    return question


# ---------- commented model answers ----------

def code_key(code, lang):
    """The code with comments and blank lines removed: how a model answer finds its commented version."""
    marker = "//" if lang == "cpp" else "#"
    return "\n".join(kept for line in code.split("\n") if (kept := line.split(marker, 1)[0].strip()))


_annotated = None


def annotate(model, lang):
    """The model answer with a comment on every line (annotated_*.py), or the bare model if there's none."""
    global _annotated
    if _annotated is None:
        import annotated_cpp
        import annotated_python
        import annotated_pytorch
        _annotated = {}
        for module, block_lang in ((annotated_python, "python"), (annotated_pytorch, "python"), (annotated_cpp, "cpp")):
            for block in module.ANNOTATED:
                _annotated[(block_lang, code_key(block, block_lang))] = block.strip("\n")
    return _annotated.get((lang, code_key(model, lang)), model)


def pick(bank):
    """A bank is a list of functions that each build a Question."""
    return random.choice(bank)()
