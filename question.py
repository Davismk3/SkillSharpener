"""A question that can be answered in the terminal or in the window (gui.py)."""

CORRECT, INCORRECT, RETRY = "correct", "incorrect", "retry"


class Question:
    def __init__(self, prompt, grade, hint=None):
        """
        prompt: the question text, e.g. "f(x) = x^2\\nf'(x) = ?: "
        grade:  function(response_text) -> (status, message), where status is
                CORRECT, INCORRECT, or RETRY (couldn't read the answer, ask again)
        hint:   optional nudge toward the technique, e.g. "Let u = x^2 + 1, so du = 2x dx."
        """
        self.prompt = prompt
        self.grade = grade
        self.hint = hint

    @property
    def text(self):
        """The prompt without the trailing ': ' used for terminal input."""
        return self.prompt.rstrip().removesuffix(":").rstrip()


def result(correct, answer_text):
    return (CORRECT, "Correct!") if correct else (INCORRECT, f"Incorrect ({answer_text})")


def ask_in_terminal(question):
    while True:
        response = input(question.prompt)
        if response.strip().lower() == "hint":
            print(f"Hint: {question.hint}" if question.hint else "No hint for this one.")
            continue
        status, message = question.grade(response)
        print(message)
        if status != RETRY:
            return
