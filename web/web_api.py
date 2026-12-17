"""Bridge between the web page (web/worker.js) and the question modes. Copied into web/py/ by tools/build_web.py."""
import json
import random
import traceback

from complete_scripts import SCRIPTS
from identities import reference
from rich import code_block
from main import CATEGORIES, DEFAULT_MODES, MATH_CATEGORIES, MODE_SETTINGS, MODES
from question import retry_feedback
from rich import highlight_words, is_math, lang_for, parse

current = None
current_mode = ""


def modes():
    return json.dumps({"modes": list(MODES), "defaults": DEFAULT_MODES, "categories": CATEGORIES,
                       "identities": reference(),
                       "words": highlight_words(),  # app.js colors the code boxes as you type
                       "scripts": [{"title": title, "about": about, "lang": lang, "code": code,
                                    "rich": parse(code_block(code, lang), lang)} for title, about, lang, code in SCRIPTS]})


def describe(mode):
    """The current question as JSON for app.js."""
    settings = getattr(current, "settings", None)
    return json.dumps({"mode": mode, "text": current.text, "hint": current.hint,
                       "multiline": getattr(current, "multiline", False),
                       "code_lang": getattr(current, "code_lang", None) or lang_for(mode), "timed": getattr(current, "timed", False),
                       "code_input": getattr(current, "code_input", False) or getattr(current, "multiline", False),
                       "speech": getattr(current, "speech", False),
                       "flashcard": getattr(current, "flashcard", False),  # Vocab: flip for the back
                       "back": getattr(current, "back", None),  # AFK: read aloud, answered out loud
                       "spoken": getattr(current, "spoken", None),
                       "math": mode in {name for names in MATH_CATEGORIES.values() for name in names}
                               or mode == "Mental Math",
                       "rich": parse(current.text, lang_for(mode), is_math(mode), mode == "Einstein Summation"),
                       "needs_torch": getattr(current, "needs_torch", False),
                       "settings": settings.describe() if settings else None,
                       "finish_at": getattr(current, "finish_at", None),  # typing: score at this many characters
                       "reveal": parse(current.reveal, lang_for(mode), is_math(mode), mode == "Einstein Summation")
                                 if getattr(current, "reveal", None) else None})


def make(mode):
    global current, current_mode
    current, current_mode = MODES[mode](), mode
    return describe(mode)


def next_question(request_json):
    """request: {"modes": [ticked mode names], "settings": {mode: {key: value}} saved in the browser}."""
    request = json.loads(request_json)
    for mode, values in (request.get("settings") or {}).items():
        if mode in MODE_SETTINGS:
            MODE_SETTINGS[mode].apply(values)  # saved values were valid when saved; a bad one is just skipped
    selected = [name for name in request.get("modes", []) if name in MODES] or list(MODES)
    for _ in range(20):  # if a generator ever fails (e.g. a bad random draw), just draw again
        mode = random.choice(selected)
        try:
            return make(mode)
        except Exception:
            traceback.print_exc()  # shows in the browser console
    raise RuntimeError("couldn't make a question")


def apply_settings(request_json):
    """request: {"mode", "values"}. Returns {"error"} or a new question of that mode made with the new values."""
    request = json.loads(request_json)
    problem = MODE_SETTINGS[request["mode"]].apply(request["values"])
    if problem:
        return json.dumps({"error": problem})
    return make(request["mode"])


def grade(response, seconds=None):
    if getattr(current, "timed", False):  # typing mode: seconds from the first keystroke
        status, message = current.grade(response, seconds=seconds)
    else:
        status, message = current.grade(response)
    shown, retryable = retry_feedback(current, status, message)  # wrong code: fix it and resubmit
    from mental_verbal import spoken_text
    return json.dumps({"status": status, "message": shown, "retryable": retryable,
                       "spoken": spoken_text(message) if getattr(current, "speech", False) else None,
                       "rich": parse(shown, lang_for(current_mode), is_math(current_mode),
                                     current_mode == "Einstein Summation")})


# ---------- code runner (next to the scratch paper) ----------

_cpp_build = ("", [])  # (source, line map) of the last C++ snippet sent to Compiler Explorer


def run_python(code):
    import runner
    output, error = runner.run_python(code)
    return json.dumps({"output": output, "error": error})


def cpp_request(code):
    """The JSON body app.js posts to Compiler Explorer."""
    global _cpp_build
    import runner
    _cpp_build = runner.wrap_cpp(code, "inline" if runner.uses_gl(code) else None)  # OpenGL: the trace stand-in
    return json.dumps({"url": runner.GODBOLT_URL, "body": runner.godbolt_request(_cpp_build[0])})


def cpp_result(reply_json):
    import runner
    source, line_map = _cpp_build
    trace = []  # OpenGL calls, for app.js to replay with WebGL2 (the camera view)
    output, error = runner.godbolt_result(json.loads(reply_json), line_map, source, trace)
    return json.dumps({"output": output, "error": error, "trace": trace})
