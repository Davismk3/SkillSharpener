"""AFK level 1: short mental math questions that are read aloud and answered out loud, hands-free.

The app speaks each question (spoken_text), listens for the answer (the browser's speech recognition on the
web, Vosk on the desktop: see voice.py), grades what it heard, speaks the feedback and moves on by itself.
Speech recognizers write answers in many ways ("452", "four hundred fifty-two", "x to the 4th over 4",
"X⁴/4 + C"), so spoken_expression() turns all of them into something parse_answer() reads."""
import random
import re

import sympy as sp

from question import Question, result, RETRY
from calculus import equivalent, parse_answer, x

ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
        "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10}
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
FILLER = re.compile(r"\b(the answer is|answer is|answer|it's|it is|that's|that is|equals|is|um|uh|so|okay|ok)\b")
# Vosk only listens for these words (and digits), which makes it far more accurate for this mode
VOCABULARY = sorted(set(ONES) | set(TENS) | set(SCALES) | set(ORDINALS) | {
    "and", "negative", "minus", "plus", "times", "over", "divided", "by", "x", "squared", "cubed", "to", "the",
    "power", "of", "c", "constant", "a", "point"})


def _words_to_numbers(text):
    """"four hundred and fifty two" -> "452" (number words anywhere in the text)."""
    out, total, current, in_number = [], 0, 0, False

    def flush():
        nonlocal total, current, in_number
        if in_number:
            out.append(str(total + current))
        total, current, in_number = 0, 0, False

    tokens = re.findall(r"[a-z]+|\S", text.replace("-", " - ").replace("–", " - "))
    for i, token in enumerate(tokens):
        if token in ONES:
            current += ONES[token]
            in_number = True
        elif token in TENS:
            current += TENS[token]
            in_number = True
        elif token == "hundred" and in_number:
            current = (current or 1) * 100
        elif token == "thousand" and in_number:
            total += (current or 1) * 1000
            current = 0
        elif token == "and" and in_number and i + 1 < len(tokens) and (tokens[i + 1] in ONES or tokens[i + 1] in TENS):
            continue  # "four hundred and two"
        elif token == "-" and in_number and i + 1 < len(tokens) and tokens[i + 1] in ONES:
            continue  # "fifty-two"
        else:
            flush()
            out.append(token)
    flush()
    return " ".join(out)


def spoken_expression(text):
    """What a speech recognizer heard -> an expression parse_answer() can read."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m.group().translate(SUPERSCRIPTS), text)  # x⁴
    text = text.lower().replace("−", "-").replace("×", "*").replace("÷", "/")
    text = re.sub(r"(\d),(\d{3})\b", r"\1\2", text)          # 1,234
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text)      # 4th
    text = re.sub(r"[?!]", "", text).replace("^ ", "^")
    text = re.sub(r"\.$", "", text.strip())
    text = re.sub(r"(\bplus|\+)\s*(a\s+)?(c|constant)\b", "", text)   # the constant of integration
    text = FILLER.sub(" ", text)
    for word, number in ORDINALS.items():
        text = re.sub(rf"\b{word}\b", str(number), text)
    text = _words_to_numbers(text)
    text = re.sub(r"\b(to the power of|to the|raised to( the)?( power of)?)\s*(-?\s*\d+)",
                  lambda m: "^" + m.group(4).replace(" ", ""), text)
    text = re.sub(r"\bpower\b", "", text)  # "x to the fourth power"
    text = re.sub(r"\bsquared\b", "^2", text)
    text = re.sub(r"\bcubed\b", "^3", text)
    text = re.sub(r"\b(over|divided by)\b", "/", text)
    text = re.sub(r"\b(times|multiplied by)\b", "*", text)
    text = re.sub(r"\bplus\b", "+", text)
    text = re.sub(r"\b(minus|negative)\b", "-", text)
    text = re.sub(r"\bpoint\s*(\d+)", r".\1", text)
    text = re.sub(r"\b(and|a|the|of)\b", " ", text)
    return text.replace(" ", "")


def spoken_text(text):
    """Question or feedback text -> what the speech synthesizer should say ("x^4/4" -> "x to the power of 4
    over 4"), so symbols are read as words."""
    text = text.replace("**", "^").replace("−", "-").replace("×", " times ").replace("*", " times ")
    text = re.sub(r"Incorrect \((.*)\)", r"Incorrect. The answer is \1.", text)
    text = re.sub(r"\^(\d+)", r" to the power of \1 ", text)
    text = re.sub(r"(?<=[\w)])\s+-\s+", " minus ", text)  # 452 - 35
    text = re.sub(r"(^|[\s(=])-\s*(?=\d|x)", r"\1negative ", text)  # -21
    text = text.replace("+ C", " plus C").replace("+", " plus ").replace("/", " over ")
    text = re.sub(r"(\d)\s*x\b", r"\1 x", text)
    return re.sub(r"\s+([.,?])", r"\1", re.sub(r"\s+", " ", text)).strip()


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
                got = sp.sympify(spoken_expression(response))
                if not got.is_number:
                    raise ValueError
            except Exception:
                return RETRY, "I couldn't make out a number. Say the answer again."
            return result(got == answer, str(answer))
        return _spoken(Question(prompt, grade))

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
    coef_text = "" if coefficient == 1 else ("negative " if coefficient == -1 else
                                             ("negative " if coefficient < 0 else "") + f"{abs(coefficient)} ")
    prompt = f"{verb} {coef_text}x to the power of {power}, with respect to x?"

    def grade(response):
        try:
            user = parse_answer(spoken_expression(response))
        except Exception:
            return RETRY, "I couldn't make that out. Say it like: 3 x to the power of 4."
        correct = equivalent(user, answer) if kind == "derivative" else equivalent(sp.diff(user, x), expr)
        shown = str(answer).replace("**", "^") + (" + C" if kind == "integral" else "")
        return result(correct, shown)
    return _spoken(Question(prompt, grade))


def _spoken(question):
    question.speech = True
    question.spoken = spoken_text(question.text)
    return question


def mental_verbal_question():
    return _question(random.choice(["arithmetic", "derivative", "integral"]))
