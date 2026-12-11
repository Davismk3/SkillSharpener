import ast
import random
import re
from collections import Counter
from fractions import Fraction

from question import CORRECT, INCORRECT, RETRY, Question, Settings, ask_in_terminal


# ---------- make the target (24 by default) ----------
# Use every number exactly once with + - * / and parentheses to make the target. The target and how many
# numbers you get are settings you can change in the app.

SETTINGS = Settings([("target", "Target", "int", 1, 999), ("count", "Numbers", "int", 2, 6)],
                    {"target": 24, "count": 4})
MAX_NUMBER = 13  # the numbers are drawn from 1..13, like playing cards

OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b if b != 0 else None,
}
SHOW_OP = {"+": "+", "-": "-", "*": "x", "/": "/"}


def solve(numbers, target):
    """Return (expression, (left value, op, right value)) for one solution, or None."""
    dead = set()  # value multisets already known not to reach the target

    def search(items):
        if len(items) == 1:
            value, expr, last = items[0]
            return (expr, last) if value == target else None
        key = tuple(sorted(value for value, _, _ in items))
        if key in dead:
            return None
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
        dead.add(key)
        return None

    found = search([(Fraction(n), str(n), None) for n in numbers])
    if found:
        expr, last = found
        if last is None:  # a single number that already is the target
            return expr, None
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


def drop_equals(text):
    """Allow "... = 24" at the end of an answer."""
    return re.sub(r"=\s*-?\d+\s*$", "", text.strip())


def read_expression(text):
    text = drop_equals(text)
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
    return [int(n) for n in re.findall(r"\d+", drop_equals(text))]


def working_back(target):
    """Ways to split the target into two easier values, for the hint."""
    pairs = [f"{a} x {target // a}" for a in range(2, int(target ** 0.5) + 1) if target % a == 0][:3]
    pairs += [f"{target // 2} + {target - target // 2}", f"{target + 1} - 1", f"{target * 2} / 2"]
    return ", ".join(pairs)


def make_target_question():
    target, count = SETTINGS.values["target"], SETTINGS.values["count"]
    for _ in range(300):  # some targets need lucky draws (big targets with few numbers)
        numbers = [random.randint(1, MAX_NUMBER) for _ in range(count)]
        solution = solve(numbers, target)
        if solution:
            break
    else:
        return Question(f"Couldn't find {count} numbers from 1 to {MAX_NUMBER} that make {target}. Change the "
                        "settings above (more numbers, or a smaller target).",
                        lambda response: (RETRY, "Change the settings above first."))
    expr, last = solution
    shown = ", ".join(map(str, numbers))
    prompt = f"Make {target} using {shown}\n(each number once; + - x / and parentheses)\n= ?: "
    hint = f"Work backwards from {target}: {working_back(target)}, ..."
    if last:
        left, op, right = last
        hint += (f"\nOne solution ends with  {show_number(left)} {op} {show_number(right)}  "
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
        if value != target:
            return INCORRECT, f"That makes {show_number(value)}, not {target}. One solution: {expr}"
        return CORRECT, "Correct!"

    question = Question(prompt, grade, hint)
    question.settings = SETTINGS  # the app shows Target / Numbers above the question
    return question


# ---------- mode entry point ----------

GAMES = [make_target_question]


def games_question():
    return random.choice(GAMES)()


def games():
    ask_in_terminal(games_question())
