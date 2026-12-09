"""Question builders shared by the C++, Python and PyTorch modes.

Kinds of question:
  bug_question      - numbered code, answer with the line number; always explains the bug
  choice_question   - multiple choice (answer with the letter or the option text)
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


# ---------- multiple choice / short answer ----------

def choice_question(question, right, wrongs, why, hint=None):
    options = [right] + list(wrongs)
    random.shuffle(options)
    letters = "abcdefg"
    shown = "\n\n".join(f"{letters[i]}) {option}" for i, option in enumerate(options))  # blank line between choices
    answer_letter = letters[options.index(right)]
    prompt = f"{question}\n\n{shown}\n= ?: "

    def grade(response):
        r = response.strip().lower().rstrip(").").strip()
        if len(r) == 1 and r in letters[:len(options)]:
            chosen = r
        else:
            matches = [letters[i] for i, o in enumerate(options) if squash(o) == squash(r)]
            if not matches:
                return RETRY, f"Answer with a letter, a to {letters[len(options) - 1]}."
            chosen = matches[0]
        if chosen == answer_letter:
            return CORRECT, f"Correct! {why}"
        return INCORRECT, f"Incorrect ({answer_letter}) {right.replace('`', '')}). {why}"

    return Question(prompt, grade, hint)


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


def run_limited(code, namespace, limit=200_000):
    """exec with a step limit, so an accidental infinite loop can't freeze the app."""
    steps = [0]

    def tracer(frame, event, arg):
        steps[0] += 1
        if steps[0] > limit:
            raise TookTooLong("took too long (infinite loop?)")
        return tracer

    compiled = compile(code, "<your answer>", "exec")
    sys.settrace(tracer)
    try:
        exec(compiled, namespace)
    finally:
        sys.settrace(None)


def python_code_question(task, cases, check, model, hint=None):
    """
    task:   what to write, naming the given variables and what to define
    cases:  list of dicts of given variables (each run starts from a fresh copy)
    check:  function(namespace, case) -> True if the answer did the job for that case
    model:  a model answer, shown after grading
    """
    prompt = f"{task}\n(write Python; several lines are fine)\n= ?: "

    def grade(response):
        code = response.strip("\n")
        if not code.strip():
            return RETRY, "Write some code."
        try:
            compile(code, "<your answer>", "exec")
        except SyntaxError as e:
            return RETRY, f"Syntax error (line {e.lineno}): {e.msg}. Fix it and submit again."
        for case in cases:
            namespace = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in case.items()}
            try:
                run_limited(code, namespace)
            except Exception as e:
                return INCORRECT, f"Incorrect, your code raised {type(e).__name__}: {e}\nModel answer:\n{model}"
            try:
                ok = check(namespace, case)
            except KeyError as e:  # the check looked up a name the answer never defined
                return INCORRECT, f"Incorrect, your code needs to define {e.args[0]}.\nModel answer:\n{model}"
            except Exception as e:
                return INCORRECT, f"Incorrect, calling it raised {type(e).__name__}: {e}\nModel answer:\n{model}"
            if not ok:
                given = ", ".join(f"{k} = {v!r}" for k, v in case.items())
                return INCORRECT, f"Incorrect for {given}.\nModel answer:\n{model}"
        return CORRECT, f"Correct! (passed {len(cases)} tests)\nModel answer:\n{model}"

    return Question(prompt, grade, hint, multiline=True)


# ---------- write code: C++ / PyTorch (checked for the key pieces) ----------

def pattern(p, cpp=False):
    """Readable regex: a space means 'optional whitespace'; in C++, std:: is optional."""
    p = p.replace(" ", r"\s*")
    if cpp:
        p = p.replace("std::", r"(?:std::)?")
    return re.compile(p)


def pattern_code_question(task, requirements, model, why="", hint=None, cpp=False, forbid=()):
    """
    requirements: list of (regex or [alternative regexes], description of what's missing)
    forbid:       list of (regex, description of the mistake)
    """
    reqs = [([pattern(p, cpp) for p in (alts if isinstance(alts, list) else [alts])], desc)
            for alts, desc in requirements]
    bans = [(pattern(p, cpp), desc) for p, desc in forbid]
    lang = "C++" if cpp else "Python/PyTorch"
    prompt = f"{task}\n(write {lang}; a line or a few)\n= ?: "
    tail = f"\nModel answer:\n{model}" + (f"\n{why}" if why else "")

    def grade(response):
        code = re.sub(r"//.*|#.*", "", response) if cpp else re.sub(r"#.*", "", response)
        if not code.strip():
            return RETRY, "Write some code."
        for regex, desc in bans:
            if regex.search(code):
                return INCORRECT, f"Incorrect: {desc}{tail}"
        missing = [desc for alts, desc in reqs if not any(r.search(code) for r in alts)]
        if missing:
            return INCORRECT, "Incorrect, missing: " + "; ".join(missing) + tail
        return CORRECT, f"Correct!{tail}"

    return Question(prompt, grade, hint, multiline=True)


def pick(bank):
    """A bank is a list of functions that each build a Question."""
    return random.choice(bank)()
