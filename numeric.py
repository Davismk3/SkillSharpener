"""Grading answers that are a number: exact forms (5sqrt(3), 48 + 8pi, (sqrt(6) + sqrt(2))/4) or decimals.

Used by trigonometry.py and geometry.py. A decimal counts if it's right to 2 decimal places (or within 0.1%
for big numbers); units at the end (cm, m^2, °, degrees) are ignored."""
import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr, standard_transformations,
)

from question import CORRECT, INCORRECT, RETRY

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
NAMES = {"pi": sp.pi, "sqrt": sp.sqrt}
UNITS = re.compile(r"\s*(°|degrees?|deg|(sq\.?\s*|square\s+|cubic\s+)?(cm|mm|km|m|ft|in|units?)(\^?[23²³])?)\s*$",
                   re.IGNORECASE)
EXAMPLES = "like 7.21, 5sqrt(3), sqrt(2)/2 or 48 + 8pi"


def parse_number(text):
    """Text -> a sympy number. Raises ValueError if it isn't one."""
    text = text.strip().lower().replace("π", "pi").replace("√", "sqrt").replace("·", "*").replace("×", "*")
    text = text.replace("−", "-").replace(",", "")
    while UNITS.search(text) and UNITS.sub("", text) != text:
        text = UNITS.sub("", text)
    text = re.sub(r"sqrt\s*(\d+(\.\d+)?)", r"sqrt(\1)", text)  # sqrt3 -> sqrt(3)
    if not text:
        raise ValueError("empty")
    value = parse_expr(text, local_dict=NAMES, transformations=TRANSFORMS)
    if not value.is_number:
        raise ValueError("not a number")
    return value


def close_enough(value, answer):
    got, want = float(sp.N(value)), float(sp.N(answer))
    return abs(got - want) <= max(0.006, 0.001 * abs(want))


def pretty(expr):
    """A sympy expression as people write it: 2 - √3, 55√2/2, 48 + 8π (the plain number first)."""
    if isinstance(expr, sp.Add):
        terms = sorted(expr.as_ordered_terms(), key=lambda t: not t.is_Rational)
        text = pretty(terms[0])
        for term in terms[1:]:
            text += f" - {pretty(-term)}" if term.could_extract_minus_sign() else f" + {pretty(term)}"
        return text
    text = sp.sstr(expr).replace("**", "^")
    text = re.sub(r"sqrt\((\d+)\)", r"√\1", text).replace("sqrt", "√").replace("pi", "π")
    return re.sub(r"(\d)\*([√π(])", r"\1\2", text).replace("*", "·")


def show(answer):
    """The answer as the feedback shows it: exact form, and its decimal if that's different."""
    exact = sp.nsimplify(answer) if isinstance(answer, float) else answer
    decimal = f"{float(sp.N(answer)):.2f}".rstrip("0").rstrip(".")
    if isinstance(answer, float) or exact.is_Integer or exact.is_Float:
        return decimal
    return f"{pretty(exact)} ≈ {decimal}"


def grade_number(response, answer, why=""):
    """(status, message) for a typed answer against the right one (a sympy expression or a float)."""
    try:
        value = parse_number(response)
    except Exception:
        return RETRY, f"Couldn't read that as a number, try again ({EXAMPLES})."
    if close_enough(value, answer):
        return CORRECT, f"Correct! {why}".strip()
    return INCORRECT, f"Incorrect: the answer is {show(answer)}. {why}".strip()
