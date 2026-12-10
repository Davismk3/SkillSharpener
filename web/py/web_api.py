"""Bridge between the web page (web/worker.js) and the question modes. Copied into web/py/ by tools/build_web.py."""
import json
import random
import traceback

from main import DEFAULT_MODES, MODES
from question import retry_feedback
from rich import lang_for, parse

current = None
current_mode = ""


def modes():
    return json.dumps({"modes": list(MODES), "defaults": DEFAULT_MODES})


def next_question(selected_json):
    global current, current_mode
    selected = [name for name in json.loads(selected_json) if name in MODES] or list(MODES)
    for _ in range(20):  # if a generator ever fails (e.g. a bad random draw), just draw again
        mode = random.choice(selected)
        try:
            current = MODES[mode]()
            current_mode = mode
            break
        except Exception:
            traceback.print_exc()  # shows in the browser console
    return json.dumps({"mode": mode, "text": current.text, "hint": current.hint,
                       "multiline": getattr(current, "multiline", False), "timed": getattr(current, "timed", False),
                       "code_input": getattr(current, "code_input", False) or getattr(current, "multiline", False),
                       "rich": parse(current.text, lang_for(mode)),
                       "needs_torch": getattr(current, "needs_torch", False),
                       "reveal": parse(current.reveal, lang_for(mode)) if getattr(current, "reveal", None) else None})


def grade(response, seconds=None):
    if getattr(current, "timed", False):  # typing mode: seconds from the first keystroke
        status, message = current.grade(response, seconds=seconds)
    else:
        status, message = current.grade(response)
    shown, retryable = retry_feedback(current, status, message)  # wrong code: fix it and resubmit
    return json.dumps({"status": status, "message": shown, "retryable": retryable,
                       "rich": parse(shown, lang_for(current_mode))})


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
    _cpp_build = runner.wrap_cpp(code)
    return json.dumps({"url": runner.GODBOLT_URL, "body": runner.godbolt_request(_cpp_build[0])})


def cpp_result(reply_json):
    import runner
    source, line_map = _cpp_build
    output, error = runner.godbolt_result(json.loads(reply_json), line_map, source)
    return json.dumps({"output": output, "error": error})
