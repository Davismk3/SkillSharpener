"""A question that can be answered in the terminal or in the window (gui.py)."""
import time

CORRECT, INCORRECT, RETRY = "correct", "incorrect", "retry"
DONE = "done"  # scored but not right/wrong (typing mode): not counted in the score


class Question:
    def __init__(self, prompt, grade, hint=None, multiline=False, timed=False):
        """
        prompt: the question text, e.g. "f(x) = x^2\\nf'(x) = ?: "
        grade:  function(response_text) -> (status, message), where status is
                CORRECT, INCORRECT, or RETRY (couldn't read the answer, ask again)
        hint:   optional nudge toward the technique, e.g. "Let u = x^2 + 1, so du = 2x dx."
        multiline: the answer is code that can span several lines (a bigger answer box)
        timed:  grade also takes seconds=<typing time, from the first keystroke> (typing mode)
        """
        self.prompt = prompt
        self.grade = grade
        self.hint = hint
        self.multiline = multiline
        self.timed = timed

    @property
    def text(self):
        """The prompt without the trailing ': ' used for terminal input."""
        return self.prompt.rstrip().removesuffix(":").rstrip()


class Settings:
    """Options a mode lets you change while you practice it (shown above its questions in the app).

    fields: [(key, label, kind, low, high)]: kind "text" or "int" (with low..high allowed)
    values: the current values, {key: value}
    check:  optional function(values) -> an error message, or None if they work together
    """

    def __init__(self, fields, values, check=None):
        self.fields = fields
        self.values = values
        self.check = check

    def apply(self, raw):
        """Validate {key: text} from the app and store it. Returns an error message, or None."""
        new = dict(self.values)
        for key, label, kind, low, high in self.fields:
            text = str(raw.get(key, self.values[key]))
            if kind == "int":
                try:
                    value = int(text.strip())
                except ValueError:
                    return f"{label} must be a whole number."
                if not low <= value <= high:
                    return f"{label} must be from {low} to {high}."
                new[key] = value
            else:
                new[key] = text.strip()
        problem = self.check(new) if self.check else None
        if problem:
            return problem
        self.values.update(new)
        return None

    def describe(self):
        """JSON-friendly form for the web app."""
        return {"fields": [{"key": k, "label": label, "kind": kind, "low": low, "high": high}
                           for k, label, kind, low, high in self.fields],
                "values": dict(self.values)}


# Write-code questions can be fixed and resubmitted after a wrong answer, so the first feedback leaves out the
# answer (which follows one of these markers in the message); Reveal code shows it on request.
ANSWER_MARKERS = ("\n\nCorrect code:\n", "\n\nModel answer:\n", "\n\nCorrect answer: ")
TRY_AGAIN = "\nFix it and submit again, or use Reveal code to see an answer."


def retry_feedback(question, status, message):
    """-> (message to show, retryable). A wrong answer to a write-code question (one with a model answer to
    reveal) stays open: show what went wrong, not the answer."""
    if status != INCORRECT or not getattr(question, "reveal", None):
        return message, False
    cuts = [message.find(marker) for marker in ANSWER_MARKERS if marker in message]
    short = message[:min(cuts)] if cuts else message
    return short + TRY_AGAIN, True


def result(correct, answer_text):
    return (CORRECT, "Correct!") if correct else (INCORRECT, f"Incorrect ({answer_text})")


def ask_in_terminal(question):
    while True:
        started = time.monotonic()
        from rich import plain  # code panels as plain text
        response = input(plain(question.prompt))
        seconds = time.monotonic() - started
        if question.multiline and response.strip().lower() not in ("hint", "reveal"):
            print("(more lines, then a blank line to submit)")
            lines = [response]
            while lines[-1].strip():
                lines.append(input("... "))
            response = "\n".join(lines).rstrip()
        if response.strip().lower() == "hint":
            print(f"Hint: {question.hint}" if question.hint else "No hint for this one.")
            continue
        if response.strip().lower() == "reveal" and getattr(question, "reveal", None):
            print(plain(question.reveal) + "\n(answer still open: write your own, or type this one)")
            continue
        if response.strip().lower() == "next" and getattr(question, "tried", False):
            return
        status, message = question.grade(response, seconds=seconds) if question.timed else question.grade(response)
        shown, retryable = retry_feedback(question, status, message)
        if retryable:
            question.tried = True
            print(plain(shown).replace("Reveal code", "reveal") + " (or type next to move on)")
            continue
        print(plain(message))
        if status != RETRY:
            return
