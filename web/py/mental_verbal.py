"""Short, speech-friendly mental math questions for the browser's spoken-answer mode."""
import random
import re

import sympy as sp

from question import Question, result, RETRY
from calculus import equivalent, parse_answer, x


_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
            "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
            "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
            "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def _spoken_expression(text):
    text = text.lower().replace("−", "-").replace("×", "*").replace(" times ", " * ")
    text = re.sub(r"\b(over|divided by)\b", "/", text)
    text = re.sub(r"\bplus\b", "+", text)
    text = re.sub(r"\bminus\b", "-", text)
    text = re.sub(r"\b(over|divided by)\b", "/", text)
    text = re.sub(r"\bplus\b", "+", text)
    text = re.sub(r"\bminus\b", "-", text)
    text = re.sub(r"\bnegative\s+", "-", text)
    for tens, base in (("twenty", 20), ("thirty", 30), ("forty", 40), ("fifty", 50),
                       ("sixty", 60), ("seventy", 70), ("eighty", 80), ("ninety", 90)):
        for unit, value in _NUMBERS.items():
            if 1 <= value <= 9:
                text = re.sub(rf"\b{tens}[- ]{unit}\b", str(base + value), text)
    text = re.sub(r"\b(to the power of|to the)\s+(\w+)\b", r"^\2", text)
    text = re.sub(r"\b(x|y|z)\s+(squared|cubed)\b", lambda m: m.group(1) + ("^2" if m.group(2) == "squared" else "^3"), text)
    text = re.sub(r"\b(squared|cubed)\b", lambda m: "^2" if m.group(1) == "squared" else "^3", text)
    for word, number in sorted(_NUMBERS.items(), key=lambda item: -len(item[0])):
        text = re.sub(rf"\b{word}\b", str(number), text)
    text = re.sub(r"\band\b", " ", text)
    return text.replace(" ", "")


def _question(kind):
    if kind == "arithmetic":
        op = random.choice(["+", "-", "×"])
        if op == "×":
            a, b = random.randint(12, 39), random.randint(6, 19)
        else:
            a, b = random.randint(120, 899), random.randint(35, 499)
        if op == "-" and b > a:
            a, b = b, a
        answer = {"+": a + b, "-": a - b, "×": a * b}[op]
        prompt = f"What is {a} {op} {b}?"
        def grade(response):
            try:
                got = int(_spoken_expression(response))
            except (ValueError, TypeError):
                return RETRY, "I couldn't make out a number. Try saying the answer again."
            return result(got == answer, str(answer))
        return Question(prompt, grade)

    power = random.randint(2, 7)
    coefficient = random.choice([n for n in range(-9, 10) if n not in (0, 1, -1)])
    if random.random() < 0.5:
        coefficient = random.choice([-1, 1])
    expr = coefficient * x**power
    if kind == "derivative":
        answer = sp.diff(expr, x)
        verb = "What is the derivative of"
    else:
        answer = sp.integrate(expr, x)
        verb = "What is the integral of"
    coef_text = "negative " + str(abs(coefficient)) if coefficient < 0 else str(coefficient)
    coef_text = "" if coefficient == 1 else ("negative " if coefficient == -1 else str(coefficient) + " ")
    prompt = f"{verb} {coef_text}x to the power of {power}, with respect to x?"
    def grade(response):
        try:
            user = parse_answer(_spoken_expression(response))
        except Exception:
            return RETRY, "I couldn't parse that expression. Say the coefficient and the power of x."
        if kind == "derivative":
            correct = equivalent(user, answer)
        else:
            correct = equivalent(sp.diff(user, x), expr)
        shown = str(answer).replace("**", "^") + (" + C" if kind == "integral" else "")
        return result(correct, shown)
    return Question(prompt, grade)


def mental_verbal_question():
    return _question(random.choice(["arithmetic", "derivative", "integral"]))
