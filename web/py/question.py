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
        status, message = question.grade(response, seconds=seconds) if question.timed else question.grade(response)
        print(plain(message))
        if status != RETRY:
            return
