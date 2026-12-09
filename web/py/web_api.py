"""Bridge between the web page (web/worker.js) and the question modes. Copied into web/py/ by tools/build_web.py."""
import json
import random
import traceback

from main import DEFAULT_MODES, MODES

current = None


def modes():
    return json.dumps({"modes": list(MODES), "defaults": DEFAULT_MODES})


def next_question(selected_json):
    global current
    selected = [name for name in json.loads(selected_json) if name in MODES] or list(MODES)
    for _ in range(20):  # if a generator ever fails (e.g. a bad random draw), just draw again
        mode = random.choice(selected)
        try:
            current = MODES[mode]()
            break
        except Exception:
            traceback.print_exc()  # shows in the browser console
    return json.dumps({"mode": mode, "text": current.text, "hint": current.hint})


def grade(response):
    status, message = current.grade(response)
    return json.dumps({"status": status, "message": message})
