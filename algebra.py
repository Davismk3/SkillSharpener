import math
import random
import re

import sympy as sp

from question import CORRECT, INCORRECT, RETRY, Question, ask_in_terminal

from calculus import equivalent, fmt, join_terms, nonzero, parse_answer, scaled, x, y


# ---------- display helpers ----------

def show(expr):
    """Like fmt, but keeps factored forms and writes (x - 1)(x + 2) instead of (x - 1)·(x + 2)."""
    s = fmt(expr, expand=False)
    s = re.sub(r"(?<=[)\d])·\(", "(", s)                 # )·( -> )(   and 3·( -> 3(
    s = re.sub(r"(?<!\^)([a-z])·\(", r"\1(", s)          # x·( -> x(   (but keep e^x·( as is)
    return s


def expanded(expr):
    return fmt(sp.expand(expr))


def term(k, disp):
    return scaled(k, sp.Integer(1), disp)[1]


def coprime_pair(lo_a, hi_a, lo_b, hi_b):
    """(a, b) with a > 0, b != 0 and gcd(a, b) = 1, so a·x + b has no number to pull out."""
    while True:
        a, b = random.randint(lo_a, hi_a), nonzero(lo_b, hi_b)
        if math.gcd(a, abs(b)) == 1:
            return a, b


# ---------- answer-form checks ----------

def factor_count(expr):
    """How many non-constant factors a product has, counting powers: x^2(x - 1) -> 3."""
    count = 0
    for f in sp.Mul.make_args(expr):
        if f.is_number:
            continue
        base, exp = f.as_base_exp()
        count += int(exp) if exp.is_Integer and exp > 0 else 1
    return count


def fully_factored(target):
    need = factor_count(target)
    return lambda user: factor_count(user) >= need


def completed_square(user):
    """a(x + h)^2 + k: one non-constant term, which is a number times (linear)^2."""
    terms = [t for t in sp.Add.make_args(user) if not t.is_number]
    if len(terms) != 1:
        return False
    squares = [f for f in sp.Mul.make_args(terms[0]) if not f.is_number]
    return (len(squares) == 1 and squares[0].is_Pow and squares[0].exp == 2
            and sp.degree(squares[0].base, x) == 1)


def partial_fraction_form(user):
    """A/(x - a) + B/(x - b): every term is a number over a linear factor."""
    terms = sp.Add.make_args(user)
    for t in terms:
        num, den = sp.fraction(t)
        if not num.is_number or sp.degree(den, x) != 1:
            return False
    return len(terms) >= 2


def lowest_terms(target):
    target_den = sp.degree(sp.fraction(sp.cancel(target))[1], x)
    return lambda user: sp.degree(sp.fraction(sp.together(user))[1], x) <= target_den


# ---------- factoring: the basics ----------
# Each returns (prompt, target, form_ok, form_name).

def factoring(poly_target, hint=None, label="Factor"):
    """Standard factoring question from an already-factored target."""
    return (f"{label}: {expanded(poly_target)}\n= ?: ", poly_target, fully_factored(poly_target),
            "fully factored", hint)


def gcf():
    g, m = random.randint(2, 6), random.randint(1, 3)
    a, b = coprime_pair(1, 6, -9, 9)
    if random.random() < 0.5:
        inner = a * x + b
    else:
        inner = a * x**2 + nonzero(-6, 6) * x + b
        while sp.factor_list(inner)[0] != 1 or len(sp.factor_list(inner)[1]) > 1:
            inner = a * x**2 + nonzero(-6, 6) * x + b
    return factoring(g * x**m * inner, "Pull out the greatest common factor: the biggest number and the "
                                       "lowest power of x that divide every term.")


def simple_trinomial():
    r1, r2 = random.sample([n for n in range(-9, 10) if n != 0], 2)
    return factoring((x - r1) * (x - r2),
                     f"Find two numbers that multiply to {r1 * r2} and add to {-(r1 + r2)}.")


def ac_method():
    a, b = coprime_pair(2, 5, -7, 7)
    c, d = coprime_pair(1, 5, -7, 7)
    ac, mid = (a * c) * (b * d), a * d + b * c
    return factoring((a * x + b) * (c * x + d),
                     f"AC method: find two numbers that multiply to a·c = {ac} and add to b = {mid}. "
                     "Split the middle term with them, then factor by grouping.")


def grouping():
    p, q = random.choice([1, 2, 3, 5, 6, 7]), nonzero(-6, 6)
    a = random.randint(1, 3)
    return factoring((x**2 + p) * (a * x + q) if math.gcd(a, abs(q)) == 1 else (x**2 + p) * (x + q),
                     "Grouping: factor the first two terms and the last two terms separately, "
                     "then pull out the bracket they share.")


def difference_of_squares():
    if random.random() < 0.3:
        b = random.randint(1, 3)
        return factoring(sp.factor(x**4 - b**4),  # (x^2 + b^2)(x - b)(x + b)
                         "Difference of squares: a^2 - b^2 = (a - b)(a + b). One of the factors "
                         "is a difference of squares again.")
    a, b = coprime_pair(1, 5, 1, 9)
    return factoring((a * x - b) * (a * x + b), "Difference of squares: a^2 - b^2 = (a - b)(a + b).")


def perfect_square():
    a, b = coprime_pair(1, 5, -9, 9)
    return factoring((a * x + b)**2, "Perfect square: a^2 + 2ab + b^2 = (a + b)^2. Are the first and "
                                     "last terms perfect squares, and is the middle term 2ab?")


def cubes():
    a, b = coprime_pair(1, 3, 1, 5)
    sign = random.choice([1, -1])
    return factoring(sp.factor((a * x)**3 + sign * b**3),
                     "Sum/difference of cubes: a^3 + b^3 = (a + b)(a^2 - ab + b^2), "
                     "a^3 - b^3 = (a - b)(a^2 + ab + b^2).")


# ---------- factoring: intermediate ----------

def disguised_quadratic():
    p, q = random.sample([n for n in range(-5, 6) if n != 0], 2)
    kind = random.choice(["x^2", "e^x", "sin"])
    if kind == "x^2":  # x^4 + bx^2 + c, then keep factoring
        p, q = random.sample([1, 4, 9, -1, -2, 2, 3], 2)
        return factoring(sp.factor((x**2 - p) * (x**2 - q)),
                         "Let u = x^2, so x^4 = u^2. Factor as a quadratic in u, then check "
                         "whether the factors break down further.")

    u, u_disp, u2_disp = ((sp.exp(x), "e^x", "e^(2x)") if kind == "e^x"
                          else (sp.sin(x), "sin(x)", "sin²(x)"))
    b, c = -(p + q), p * q
    disp = join_terms([u2_disp] + ([term(b, u_disp)] if b else []) + [str(c)])
    target = (u - p) * (u - q)
    hint = f"Let u = {u_disp}, so {u2_disp} = u^2. Factor as a quadratic in u, then put {u_disp} back."
    return f"Factor: {disp}\n= ?: ", target, fully_factored(target), "fully factored", hint


def rational_roots():
    roots = random.sample(range(-4, 5), 3)
    if random.random() < 0.3:  # one root that's a fraction, e.g. (2x - 1)
        a, b = coprime_pair(2, 3, -3, 3)
        target = (a * x - b) * (x - roots[0]) * (x - roots[1])
    else:
        target = (x - roots[0]) * (x - roots[1]) * (x - roots[2])
    return factoring(sp.factor(target),
                     "Rational root test: try ±(factors of the constant)/(factors of the leading "
                     "coefficient). If the coefficients add up to 0, x = 1 is a root. Divide out each "
                     "root (x - r) you find and factor what's left.")


def binomial_power():
    a, b = coprime_pair(1, 2, -3, 3)
    return factoring((a * x + b)**random.choice([3, 3, 4]),
                     "Compare the coefficients with Pascal's triangle (1 3 3 1 or 1 4 6 4 1): "
                     "it's a single bracket raised to a power.")


def power_minus_power():
    n = random.randint(3, 6)
    a = 1 if n > 3 else random.randint(1, 3)
    return factoring(sp.factor(x**n - a**n),
                     "x^n - a^n always has a factor of (x - a). Even powers are also a difference "
                     "of squares, so keep factoring.")


def pull_out_negative():
    a, b, c = random.sample([n for n in range(-6, 7) if n != 0], 3)
    num = (a - x) * (x - b) if random.random() < 0.6 else (x - a) * (x - b)
    den = (x - a) * (x - c)
    target = sp.cancel(num / den)
    prompt = f"Simplify: ({expanded(num)})/({expanded(den)})\n= ?: "
    return (prompt, target, lowest_terms(target), "in lowest terms",
            "Factor the top and the bottom, then cancel. Watch for (a - x) = -(x - a).")


# ---------- factoring: less common tricks ----------

def add_and_subtract():
    a = random.randint(1, 3)
    if random.random() < 0.5:  # x^4 + a^2x^2 + a^4 = (x^2 + a^2)^2 - (ax)^2
        target = (x**2 + a * x + a**2) * (x**2 - a * x + a**2)
        hint = ("Add and subtract to complete the square: x^4 + a^2·x^2 + a^4 = (x^2 + a^2)^2 - a^2·x^2. "
                "Now it's a difference of squares.")
    else:  # Sophie Germain: x^4 + 4a^4
        target = (x**2 + 2 * a * x + 2 * a**2) * (x**2 - 2 * a * x + 2 * a**2)
        hint = ("Sophie Germain: x^4 + 4b^4 = (x^2 + 2b^2)^2 - 4b^2·x^2. "
                "Now it's a difference of squares.")
    return factoring(target, hint)


def hidden_square():
    c = random.randint(1, 5)
    kind = random.choice(["(x-y)^2-c^2", "(x+c)^2-y^2", "symmetric"])
    square_hint = ("Group three of the terms into a perfect square, e.g. x^2 - 2xy + y^2 = (x - y)^2, "
                   "then use a^2 - b^2 = (a - b)(a + b).")
    if kind == "(x-y)^2-c^2":
        sign = random.choice([1, -1])
        target = (x + sign * y - c) * (x + sign * y + c)
        hint = square_hint
    elif kind == "(x+c)^2-y^2":
        target = (x + c - y) * (x + c + y)
        hint = square_hint
    else:
        target = random.choice([x * y * (x + y), x * y * (x - y) * (x + y), x * y * (x - c * y)])
        hint = "Pull out the common factor xy first, then see if what's left factors."
    return factoring(target, hint)


# ---------- calculus-flavored ----------

def derivative_factoring():
    n = random.randint(1, 3)
    kind = random.choice(["exp", "sqrt", "poly"])
    if kind == "exp":
        k = nonzero(-3, 3)
        f = x**n * sp.exp(k * x)
    elif kind == "sqrt":
        f = x**n * sp.sqrt(x + random.randint(1, 4))
    else:
        f = x**random.randint(1, 3) * (x + nonzero(-3, 3))**random.randint(2, 3)
    target = sp.factor(sp.diff(f, x))
    prompt = f"f(x) = {show(f)}\nf'(x) in factored form = ?: "
    return (prompt, target, fully_factored(target), "fully factored",
            "Differentiate with the product rule, then pull out the lowest power of each shared factor, "
            "even if that power is a fraction or negative (like (x + 1)^(-1/2)).")


def complete_the_square():
    a = 1 if random.random() < 0.7 else random.randint(2, 3)
    h, k = nonzero(-6, 6), random.randint(-9, 9)
    if a == 1 and random.random() < 0.25:
        h = sp.Rational(nonzero(-7, 7) * 2 + 1, 2)  # odd middle coefficient -> fractional h
    target = a * (x + h)**2 + k
    return (f"Complete the square: {expanded(target)}\n= ? (as a(x + h)^2 + k): ",
            target, completed_square, "a(x + h)^2 + k form",
            "Factor out a from the x terms, then add and subtract (half the x coefficient)^2: "
            "x^2 + bx = (x + b/2)^2 - (b/2)^2.")


def partial_fractions():
    r1, r2 = random.sample(range(-5, 6), 2)
    A, B = nonzero(-6, 6), nonzero(-6, 6)
    target = A / (x - r1) + B / (x - r2)
    num, den = sp.fraction(sp.together(target))
    return (f"Partial fractions: ({expanded(num)})/({expanded(den)})\n= ?: ",
            target, partial_fraction_form, "partial fractions form",
            "Factor the bottom into (x - r1)(x - r2) and write A/(x - r1) + B/(x - r2). "
            "Cover-up trick: A = the fraction with (x - r1) covered up, evaluated at x = r1.")


def logarithm():
    root = random.choice([2, 2, 3, 3, 5, 10])
    limit = {2: 1024, 3: 729, 5: 625, 10: 10000}[root]
    while True:
        p = random.choice([1, 1, 1, 2, 2, 3])  # base a = root^p
        q = random.randint(-3, 10)  # N = root^q
        a, N = sp.Integer(root)**p, sp.Integer(root)**q
        if a <= limit and 1 / limit <= N <= limit and (p, q) != (1, 1):
            break
    answer = sp.Rational(q, p)
    return (f"log_{a}({N}) = x\nx = ?: ", answer, lambda user: True, "",
            f"a^x = N, so here {a}^x = {N}. Write both sides as powers of {root} and match exponents.")


QUESTION_TYPES = [
    gcf, simple_trinomial, ac_method, ac_method, grouping, difference_of_squares, perfect_square, cubes,
    disguised_quadratic, rational_roots, binomial_power, power_minus_power, pull_out_negative,
    add_and_subtract, hidden_square,
    derivative_factoring, derivative_factoring, complete_the_square, partial_fractions,
    logarithm, logarithm,
]


# ---------- mode entry point ----------

def algebra_question():
    prompt, target, form_ok, form_name, hint = random.choice(QUESTION_TYPES)()
    answer_text = show(target)

    def grade(response):
        try:
            user = parse_answer(response.split("=")[-1])
        except Exception:
            return RETRY, "Couldn't read that, try again (e.g. (x - 3)(x + 2), 2(x + 1)^2 - 5, 3/(x - 1) - 2/(x + 2))."

        if isinstance(user, list) or not equivalent(user, target):
            return INCORRECT, f"Incorrect ({answer_text})"
        if not form_ok(user):
            return INCORRECT, f"That's equal, but not {form_name} ({answer_text})"
        return CORRECT, "Correct!"

    return Question(prompt, grade, hint)


def algebra():
    ask_in_terminal(algebra_question())
