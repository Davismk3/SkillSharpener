import ast
import random
import re
from collections import Counter
from fractions import Fraction

from question import CORRECT, INCORRECT, RETRY, Question, ask_in_terminal


# ---------- 24 ----------
# Use all four numbers exactly once with + - * / and parentheses to make 24.

TARGET = 24

OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b if b != 0 else None,
}
SHOW_OP = {"+": "+", "-": "-", "*": "x", "/": "/"}


def solve_24(numbers):
    """Return (expression, (left value, op, right value)) for one solution, or None."""
    def search(items):
        if len(items) == 1:
            value, expr, last = items[0]
            return (expr, last) if value == TARGET else None
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                (a, ea, _), (b, eb, _) = items[i], items[j]
                rest = [items[k] for k in range(len(items)) if k not in (i, j)]
                for op, fn in OPS.items():
                    if op in "+*" and i > j:  # a+b == b+a, skip the duplicate
                        continue
                    value = fn(a, b)
                    if value is None:
                        continue
                    expr = f"({ea} {SHOW_OP[op]} {eb})"
                    found = search(rest + [(value, expr, (a, SHOW_OP[op], b))])
                    if found:
                        return found
        return None

    found = search([(Fraction(n), str(n), None) for n in numbers])
    if found:
        expr, last = found
        return expr[1:-1], last  # drop the outer parentheses
    return None


def show_number(value):
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def evaluate(node, used):
    """Evaluate +, -, *, / and parentheses on whole numbers only; record the numbers used."""
    if isinstance(node, ast.Expression):
        return evaluate(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
        a, b = evaluate(node.left, used), evaluate(node.right, used)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if b == 0:
            raise ZeroDivisionError
        return a / b
    raise ValueError("only numbers, + - * / and parentheses are allowed")


def read_expression(text):
    text = text.strip()
    text = re.sub(r"=\s*24\s*$", "", text)  # allow "... = 24"
    text = text.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(r"(?<=[\d)\s])[xX](?=[\s\d(])", "*", text)  # x as multiply
    text = text.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    text = re.sub(r"\)\s*\(", ")*(", text)  # (a+b)(c+d)
    text = re.sub(r"(\d)\s*\(", r"\1*(", text)  # 3(8-...)
    text = re.sub(r"\)\s*(\d)", r")*\1", text)
    used = []
    value = evaluate(ast.parse(text, mode="eval"), used)
    return value, used


def numbers_in(text):
    return [int(n) for n in re.findall(r"\d+", re.sub(r"=\s*24\s*$", "", text.strip()))]


def game_24_question():
    while True:
        numbers = [random.randint(1, 13) for _ in range(4)]
        solution = solve_24(numbers)
        if solution:
            break
    expr, (left, op, right) = solution
    shown = ", ".join(map(str, numbers))
    prompt = f"Make 24 using {shown}\n(each number once; + - x / and parentheses)\n= ?: "
    hint = ("Work backwards from 24: 3 x 8, 4 x 6, 2 x 12, 12 + 12, 25 - 1, 48 / 2, ...\n"
            f"One solution ends with  {show_number(left)} {op} {show_number(right)}  "
            "(build those two values from the numbers).")

    def grade(response):
        try:
            value, used = read_expression(response)
        except ZeroDivisionError:
            value, used = None, numbers_in(response)
        except Exception:
            return RETRY, "Couldn't read that, try again (e.g. (8 - 4) x (3 + 3))."
        if Counter(used) != Counter(numbers):
            return RETRY, f"Use each of {shown} exactly once (you used {', '.join(map(str, used)) or 'none'})."
        if value is None:
            return INCORRECT, f"That divides by zero. One solution: {expr}"
        if value != TARGET:
            return INCORRECT, f"That makes {show_number(value)}, not 24. One solution: {expr}"
        return CORRECT, "Correct!"

    return Question(prompt, grade, hint)


# ---------- mode entry point ----------

GAMES = [game_24_question]


def games_question():
    return random.choice(GAMES)()


def games():
    ask_in_terminal(games_question())
