import random
import re

import sympy as sp

from question import RETRY, Question, ask_in_terminal, result
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

x, y, z, t, s = sp.symbols("x y z t s")
C = sp.Symbol("C")
VARS = (x, y, z)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
PARSE_NAMES = {
    "x": x, "y": y, "z": z, "t": t, "s": s, "C": C, "e": sp.E,
    "ln": sp.log, "log": sp.log, "exp": sp.exp,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sqrt": sp.sqrt,
    "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "arctan": sp.atan, "atan": sp.atan, "arcsin": sp.asin, "asin": sp.asin, "arccos": sp.acos, "acos": sp.acos,
}


# ---------- building random expressions (each piece is an (expr, display) pair) ----------

def nonzero(lo, hi):
    return random.choice([n for n in range(lo, hi + 1) if n != 0])


def monomial(c, n):
    """c·x^n as (sympy expr, display string like '3x^4')."""
    return multi_monomial(c, {x: n})


def multi_monomial(c, powers):
    """c·x^a·y^b·z^c, e.g. (3, {x: 2, y: 1}) -> 3x^2y."""
    expr = sp.Integer(c)
    body = ""
    for var in VARS:
        n = powers.get(var, 0)
        if n:
            expr *= var**n
            body += str(var) if n == 1 else f"{var}^{n}"
    if not body:
        return expr, str(c)
    coef = "" if c == 1 else "-" if c == -1 else str(c)
    return expr, coef + body


def join_terms(displays):
    """['3x^2', '-2x', '5'] -> '3x^2 - 2x + 5'"""
    out = displays[0]
    for d in displays[1:]:
        out += f" - {d[1:]}" if d.startswith("-") else f" + {d}"
    return out


def total(terms):
    return sum(t[0] for t in terms), join_terms([t[1] for t in terms])


def polynomial(num_terms, max_power, min_power=0):
    powers = sorted(random.sample(range(min_power, max_power + 1), num_terms), reverse=True)
    return total([monomial(nonzero(-9, 9), n) for n in powers])


def multi_polynomial(variables, num_terms, max_power=3, max_coef=6):
    """Sum of distinct non-constant monomials in the given variables, e.g. 3x^2y - y^3 + 2xz."""
    seen, terms = set(), []
    while len(terms) < num_terms:
        powers = tuple(random.randint(0, max_power) for _ in variables)
        if sum(powers) == 0 or powers in seen:
            continue
        seen.add(powers)
        terms.append(multi_monomial(nonzero(-max_coef, max_coef), dict(zip(variables, powers))))
    return total(terms)


def apply_func(name, inner_expr, inner_disp):
    simple = inner_disp == "x"
    if name == "sin":
        return sp.sin(inner_expr), f"sin({inner_disp})"
    if name == "cos":
        return sp.cos(inner_expr), f"cos({inner_disp})"
    if name == "exp":
        return sp.exp(inner_expr), "e^x" if simple else f"e^({inner_disp})"
    if name == "ln":
        return sp.log(inner_expr), f"ln({inner_disp})"
    raise ValueError(name)


def scaled(k, expr, disp):
    prefix = "" if k == 1 else "-" if k == -1 else str(k)
    return k * expr, prefix + disp


def vector_disp(displays):
    return "[" + ", ".join(displays) + "]"


# ---------- formatting answers & checking user input ----------

def fmt(value, expand=True):
    """Render a sympy expression (or nested list of them) in the style the questions use."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(fmt(v, expand) for v in value) + "]"
    value = sp.sympify(value)  # plain Python ints/floats work too
    if expand and value.is_polynomial(*VARS):
        value = sp.expand(value)  # show 30xyz - 12xz, not 6xz·(5y - 2)
    s = sp.sstr(value)
    s = s.replace("**", "^").replace("exp(", "e^(").replace("log(", "ln(").replace("e^(x)", "e^x")
    s = re.sub(r"\ba(sin|cos|tan)\(", r"arc\1(", s)  # asin -> arcsin
    s = re.sub(r"(?<![\^\d])(\d+)\*(?=[a-zA-Z(])", r"\1", s)  # 3*x -> 3x (but not x^3*sin)
    s = re.sub(r"(?<=[a-z])\*(?=[xyzst](?![a-wA-Z(]))", "", s)     # x*y -> xy, s*t -> st
    s = re.sub(r"(?<=\^\d)\*(?=[xyzst](?![a-wA-Z(]))", "", s)        # x^2*y -> x^2y
    return s.replace("*", "·")


def split_top_level(text):
    """'a, [b, c], d' -> ['a', '[b, c]', 'd'] (only splits on commas outside brackets)."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def parse_answer(text, extra_names=None):
    """Parse a scalar like '2xy + cos(x)', a vector '[a, b, c]' or a matrix '[[a, b], [c, d]]'."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return [parse_answer(part, extra_names) for part in split_top_level(text[1:-1])]

    text = text.replace("·", "*").replace("²", "^2").replace("³", "^3")
    if not text:
        raise ValueError("empty")
    # ln|x - 1| -> ln((x - 1)): the absolute value doesn't change the derivative
    text = re.sub(r"\|([^|]*)\|", r"((\1))", text)
    text = re.sub(r"\b(sin|cos|tan)\^-1\(", r"arc\1(", text)  # tan^-1(x) -> arctan(x)
    # "sin^2(x)" -> "sin(x)^2"
    text = re.sub(r"(sin|cos|tan|sec|csc|cot)\^(\d+)\(([^()]*)\)", r"\1(\3)^\2", text)
    # make "xsin(x)" / "2xln(x)" read as x·sin(x) instead of an unknown name "xsin"
    text = re.sub(r"(?<=[\w)])(?<!arc)(?=(sin|cos|tan|sec|csc|cot|ln|log|exp|sqrt|arctan|arcsin|arccos)\()", "*", text)
    # make "x^2y" mean x^2·y rather than x^(2y)
    text = re.sub(r"\^(\d+)(?=[a-zA-Z(])", r"^\1*", text)
    expr = parse_expr(text, local_dict={**PARSE_NAMES, **(extra_names or {})}, transformations=TRANSFORMS)
    if expr.free_symbols - {x, y, z, t, s, C}:
        raise ValueError("unknown variable")
    return expr


SAMPLE_POINTS = [
    {x: 0.37, y: 1.41, z: 0.62, t: 0.18, s: 1.07},
    {x: 0.81, y: 0.53, z: 1.77, t: 0.44, s: 0.26},
    {x: 1.23, y: 2.06, z: 0.91, t: 0.07, s: 1.58},
    {x: 1.94, y: 0.29, z: 2.38, t: 0.63, s: 0.72},
    {x: 2.71, y: 1.12, z: 1.49, t: 0.31, s: 2.13},
]


def equivalent(a, b):
    """True if a and b are the same function of x, y, z."""
    diff = a - b
    try:
        if sp.simplify(diff) == 0:
            return True
    except Exception:
        pass
    # Fallback: compare numerically at a handful of points (positive, so ln is defined).
    checked = 0
    for point in SAMPLE_POINTS:
        try:
            v = complex(sp.N(diff.subs(point)))
            scale = abs(complex(sp.N(b.subs(point))))
        except (TypeError, ValueError):
            continue
        if abs(v) > 1e-6 * max(1.0, scale):
            return False
        checked += 1
    return checked >= 3


def matches(user, target):
    """Compare scalars, vectors or matrices element by element."""
    if isinstance(target, list):
        return (isinstance(user, list) and len(user) == len(target)
                and all(matches(u, t) for u, t in zip(user, target)))
    return not isinstance(user, list) and equivalent(user, target)


# ---------- single-variable question types ----------

def derivative_question(expr, disp, allow_second=True):
    """Ask for f'(x), or occasionally f''(x)."""
    if allow_second and random.random() < 0.25:
        return f"f(x) = {disp}\nf''(x) = ?: ", sp.diff(expr, x, 2), "derivative"
    return f"f(x) = {disp}\nf'(x) = ?: ", sp.diff(expr, x), "derivative"


def basic_derivative():
    expr, disp = polynomial(random.randint(2, 3), 5)
    if random.random() < 0.5:
        f_expr, f_disp = apply_func(random.choice(["sin", "cos", "exp", "ln"]), x, "x")
        t_expr, t_disp = scaled(nonzero(-5, 5), f_expr, f_disp)
        expr, disp = expr + t_expr, join_terms([disp, t_disp])
    return derivative_question(expr, disp)


def product_rule():
    def factor():
        kind = random.choice(["mono", "sin", "cos", "exp", "ln"])
        if kind == "mono":
            return "mono", *monomial(random.randint(1, 5), random.randint(1, 4))
        return kind, *apply_func(kind, x, "x")

    k1, e1, d1 = factor()
    k2, e2, d2 = factor()
    while k2 == k1:
        k2, e2, d2 = factor()
    if k1 != "mono" and k2 == "mono":  # put the polynomial factor first: x^2·sin(x)
        e1, d1, e2, d2 = e2, d2, e1, d1
    question = derivative_question(e1 * e2, f"{d1}·{d2}")
    hint = f"Product rule: (uv)' = u'v + uv', with u = {d1} and v = {d2}."
    if "f''" in question[0]:
        hint += " For f'', use the product rule again on each term of f'."
    return (*question, hint)


def chain_rule():
    outer = random.choice(["sin", "cos", "exp", "ln", "power"])

    # inner function: something more interesting than plain x. ln and powers of a
    # single term simplify away the chain rule (ln(x^3) = 3ln(x)), so give them two terms.
    if outer in ("sin", "cos", "exp") and random.random() < 0.5:
        inner_expr, inner_disp = monomial(random.randint(1, 5), random.randint(2, 4))
    else:
        inner_expr, inner_disp = polynomial(2, 3, min_power=0)
        while sp.degree(inner_expr, x) < 1:
            inner_expr, inner_disp = polynomial(2, 3, min_power=0)

    if outer == "power":
        n = random.randint(2, 5)
        expr, disp = inner_expr**n, f"({inner_disp})^{n}"
        outer_disp = f"u^{n}"
    else:
        expr, disp = apply_func(outer, inner_expr, inner_disp)
        outer_disp = {"sin": "sin(u)", "cos": "cos(u)", "exp": "e^u", "ln": "ln(u)"}[outer]
    hint = (f"Chain rule: d/dx f(g(x)) = f'(g(x))·g'(x). "
            f"Inner g(x) = {inner_disp}, outer f(u) = {outer_disp}.")
    # second derivatives of chain-rule functions get ugly fast, so only ask for f'
    return (*derivative_question(expr, disp, allow_second=False), hint)


def integration():
    # pick coefficients that integrate to whole numbers, e.g. 6x^2 -> 2x^3
    powers = sorted(random.sample(range(0, 5), random.randint(1, 3)), reverse=True)
    terms = [monomial((n + 1) * nonzero(-4, 4), n) for n in powers]
    if random.random() < 0.5:
        f_expr, f_disp = apply_func(random.choice(["sin", "cos", "exp"]), x, "x")
        terms.append(scaled(nonzero(-5, 5), f_expr, f_disp))
    if random.random() < 0.15:
        k = nonzero(-5, 5)
        terms.append((k / x, f"{k}/x"))
    integrand, disp = total(terms)
    return f"∫ ({disp}) dx = ?: ", integrand, "integral"


def integral_question(antiderivative, technique, hint=None):
    """Build ∫ f dx from a chosen answer, so the answer has friendly coefficients."""
    integrand = sp.diff(antiderivative, x)
    disp = fmt(integrand, expand=False)
    return (f"∫ {disp} dx = ?: ", integrand,
            {"antiderivative": antiderivative, "technique": technique}, hint)


def integration_by_parts():
    k = random.randint(1, 3)
    kx = k * x
    pick_x = "Pick u = x (it gets simpler when differentiated) and dv = the rest."
    options = [
        (x * sp.exp(kx) / k - sp.exp(kx) / k**2, k**2, pick_x),           # ∫ x·e^(kx)
        (-x * sp.cos(kx) / k + sp.sin(kx) / k**2, k**2, pick_x),          # ∫ x·sin(kx)
        (x * sp.sin(kx) / k + sp.cos(kx) / k**2, k**2, pick_x),           # ∫ x·cos(kx)
        ((x**2 - 2 * x + 2) * sp.exp(x), 1,                               # ∫ x^2·e^x (parts twice)
         "Pick u = x^2 and dv = e^x dx. The new integral still has an x in it, so use parts a second time."),
        (x * sp.log(x) - x, 1,                                            # ∫ ln(x)  (u = ln x, dv = dx)
         "Pick u = ln(x) and dv = dx (so v = x). ln(x) is hard to integrate but easy to differentiate."),
    ]
    n = random.randint(1, 3)
    options.append((x**(n + 1) * sp.log(x) / (n + 1) - x**(n + 1) / (n + 1)**2, (n + 1)**2,  # ∫ x^n·ln(x)
                    "Pick u = ln(x) and dv = the power of x (LIATE: logs come before powers)."))
    options.append(((sp.sin(x) - sp.cos(x)) * sp.exp(x) / 2, 2,          # ∫ e^x·sin(x) (cyclic)
                    "Pick u = sin(x), dv = e^x dx, then use parts again on the e^x·cos(x) integral. "
                    "The original integral comes back, so move it to the other side and solve for it."))
    antiderivative, scale, tip = random.choice(options)
    # scale the integrand so the answer has whole-number coefficients, e.g. ∫ 4x·e^(2x) dx
    return integral_question(sp.expand(scale * antiderivative), "integration by parts",
                             "Integration by parts: ∫u dv = uv - ∫v du. " + tip)


def u_substitution():
    a, n = random.randint(1, 3), random.randint(2, 3)
    c = random.randint(1, 5)
    inner = random.choice([a * x**n, x**2 + c, x**3 + c])
    kind = random.choice(["sin", "cos", "exp", "power", "ln", "sqrt", "trig power", "ln power"])
    extra = ""
    if kind in ("sin", "cos", "exp"):
        u = inner
        antiderivative = {"sin": sp.sin, "cos": sp.cos, "exp": sp.exp}[kind](u)  # ∫ g'(x)·f'(g(x))
    elif kind == "power":
        u = x**2 + c
        antiderivative = u**random.randint(3, 5)            # ∫ 2kx(x^2 + c)^(k-1)
    elif kind == "ln":
        u = x**random.randint(2, 3) + c
        antiderivative = sp.log(u)                          # ∫ g'/g
        extra = " Then ∫ du/u = ln|u|."
    elif kind == "sqrt":
        u = x**2 + c
        antiderivative = u**sp.Rational(3, 2)               # ∫ 3x·sqrt(x^2 + c)
    elif kind == "trig power":
        u = random.choice([sp.sin, sp.cos])(x)
        antiderivative = u**random.randint(2, 4)            # ∫ n·sin^(n-1)(x)·cos(x)
    else:
        u = sp.log(x)
        antiderivative = u**random.randint(2, 3)            # ∫ n·ln(x)^(n-1)/x
    hint = (f"u-substitution: let u = {fmt(u, expand=False)}, "
            f"so du = {fmt(sp.diff(u, x), expand=False)} dx.{extra}")
    return integral_question(antiderivative, "u-substitution", hint)


def linear_disp(root):
    """x - a as text: x - 1, x + 2, x."""
    return "x" if root == 0 else (f"x - {root}" if root > 0 else f"x + {-root}")


def ln_disp(coef, inside):
    """2ln|x - 1|, -ln|x + 2|, ..."""
    lead = "" if coef == 1 else ("-" if coef == -1 else f"{coef}")
    return f"{lead}ln|{inside}|"


def signed_join(parts):
    """['2ln|x|', '-3ln|x + 1|'] -> '2ln|x| - 3ln|x + 1|'."""
    text = parts[0]
    for part in parts[1:]:
        text += f" - {part[1:]}" if part.startswith("-") else f" + {part}"
    return text


def partial_fractions():
    """A rational function to split into simpler fractions. The denominator is shown factored or multiplied out."""
    kind = random.choice(["two", "two", "three", "repeated", "quadratic", "improper"])
    roots = random.sample([r for r in range(-4, 5)], 3)
    coefs = [nonzero(-4, 4) for _ in range(3)]
    if kind in ("two", "improper"):
        (a, b), (A, B) = roots[:2], coefs[:2]
        integrand = A / (x - a) + B / (x - b)
        pieces = [ln_disp(A, linear_disp(a)), ln_disp(B, linear_disp(b))]
        factors = [linear_disp(a), linear_disp(b)]
        setup = f"A/({linear_disp(a)}) + B/({linear_disp(b)})"
    elif kind == "three":
        integrand = sum(c / (x - r) for c, r in zip(coefs, roots))
        pieces = [ln_disp(c, linear_disp(r)) for c, r in zip(coefs, roots)]
        factors = [linear_disp(r) for r in roots]
        setup = " + ".join(f"{name}/({linear_disp(r)})" for name, r in zip("ABC", roots))
    elif kind == "repeated":
        (a,), (A, B) = roots[:1], coefs[:2]
        integrand = A / (x - a) + B / (x - a)**2
        pieces = [ln_disp(A, linear_disp(a)), f"{-B}/" + (f"({linear_disp(a)})" if a else "x")]
        factors = [linear_disp(a), linear_disp(a)]
        setup = f"A/({linear_disp(a)}) + B/({linear_disp(a)})^2"
    else:  # quadratic: A/(x - a) + (Bx + C)/(x^2 + 1)
        a, A = roots[0], coefs[0]
        B, Cq = 2 * nonzero(-2, 2), nonzero(-3, 3)
        integrand = A / (x - a) + (B * x + Cq) / (x**2 + 1)
        pieces = [ln_disp(A, linear_disp(a)), ln_disp(B // 2, "x^2 + 1").replace("|x^2 + 1|", "(x^2 + 1)"),
                  f"{Cq}arctan(x)" if Cq not in (1, -1) else ("arctan(x)" if Cq == 1 else "-arctan(x)")]
        factors = [linear_disp(a), "x^2 + 1"]
        setup = f"A/({linear_disp(a)}) + (Bx + C)/(x^2 + 1)"
    if kind == "improper":  # numerator degree >= denominator: divide first
        k = nonzero(-3, 3)
        integrand += k
        pieces.insert(0, f"{k}x" if k not in (1, -1) else ("x" if k == 1 else "-x"))
    numerator, denominator = sp.fraction(sp.together(integrand))
    numerator, denominator = sp.expand(numerator), sp.expand(denominator)
    lead = sp.Poly(denominator, x).LC()  # keep the denominator monic
    numerator, denominator = sp.expand(numerator / lead), sp.expand(denominator / lead)

    factored = random.random() < 0.5
    if factored:
        counts = {f: factors.count(f) for f in factors}
        counts = dict(sorted(counts.items(), key=lambda item: item[0] != "x"))  # x first: x(x + 1)
        parts = [(f if f == "x" else f"({f})") + (f"^{n}" if n > 1 else "") for f, n in counts.items()]
        den_disp = "".join(parts)
        den_disp = den_disp if re.fullmatch(r"x(\^\d)?", den_disp) else f"({den_disp})"  # x^2 alone needs none
    else:
        den_disp = f"({fmt(denominator)})"
    num_disp = fmt(numerator)
    num_disp = num_disp if re.fullmatch(r"-?[\w^]+", num_disp) else f"({num_disp})"
    answer = signed_join(pieces)
    hint = (("" if factored else "Factor the denominator first. ")
            + ("The numerator's degree isn't lower than the denominator's, so divide first (long division). "
               if kind == "improper" else "")
            + f"Partial fractions: write it as {setup}, find the constants (cover-up: plug in each root), "
            "then integrate each piece: ∫ A/(x - a) dx = A ln|x - a|"
            + (", ∫ 2x/(x^2 + 1) dx = ln(x^2 + 1), ∫ 1/(x^2 + 1) dx = arctan(x)." if kind == "quadratic" else
               (", ∫ B/(x - a)^2 dx = -B/(x - a)." if kind == "repeated" else ".")))
    return (f"∫ {num_disp}/{den_disp} dx = ?: ", integrand,
            {"technique": "partial fractions", "shown": answer}, hint)


def trig_integral():
    """Powers and products of trig functions, and the inverse-trig integrals."""
    k = random.randint(2, 4)
    a2 = random.choice([4, 9, 16])
    a = int(a2 ** 0.5)
    options = [
        # (integrand, antiderivative, hint)
        (4 * sp.sin(x)**2, 2 * x - sp.sin(2 * x),
         "Half-angle identity: sin²(x) = (1 - cos(2x))/2."),
        (4 * sp.cos(x)**2, 2 * x + sp.sin(2 * x),
         "Half-angle identity: cos²(x) = (1 + cos(2x))/2."),
        (3 * sp.sin(x)**3, -3 * sp.cos(x) + sp.cos(x)**3,
         "Odd power of sin: keep one sin(x), turn sin²(x) into 1 - cos²(x), then let u = cos(x)."),
        (3 * sp.cos(x)**3, 3 * sp.sin(x) - sp.sin(x)**3,
         "Odd power of cos: keep one cos(x), turn cos²(x) into 1 - sin²(x), then let u = sin(x)."),
        (8 * sp.sin(x)**2 * sp.cos(x)**2, x - sp.sin(4 * x) / 4,
         "sin(x)cos(x) = sin(2x)/2, so sin²(x)cos²(x) = sin²(2x)/4; then use the half-angle identity."),
        (sp.tan(x)**2, sp.tan(x) - x,
         "Pythagorean identity: tan²(x) = sec²(x) - 1, and ∫ sec²(x) dx = tan(x)."),
        (k * sp.sec(x)**2, k * sp.tan(x), "d/dx tan(x) = sec²(x)."),
        (k * sp.sec(x) * sp.tan(x), k * sp.sec(x), "d/dx sec(x) = sec(x)tan(x)."),
        (sp.tan(x), -sp.log(sp.cos(x)),
         "tan(x) = sin(x)/cos(x); let u = cos(x), so the answer is -ln|cos(x)| (= ln|sec(x)|)."),
        (2 * sp.sin(k * x) * sp.cos(x), -sp.cos((k + 1) * x) / (k + 1) - sp.cos((k - 1) * x) / (k - 1),
         "Product-to-sum: 2sin(A)cos(B) = sin(A + B) + sin(A - B)."),
        (2 * sp.cos(k * x) * sp.cos(x), sp.sin((k + 1) * x) / (k + 1) + sp.sin((k - 1) * x) / (k - 1),
         "Product-to-sum: 2cos(A)cos(B) = cos(A + B) + cos(A - B)."),
        (8 * sp.sin(x)**4, 3 * x - 2 * sp.sin(2 * x) + sp.sin(4 * x) / 4,
         "Use the half-angle identity twice: sin⁴(x) = ((1 - cos(2x))/2)², and cos²(2x) = (1 + cos(4x))/2."),
        (a / (a2 + x**2), sp.atan(x / a),
         f"∫ 1/(a² + x²) dx = (1/a) arctan(x/a), here with a = {a}. (Or substitute x = {a}tan(θ).)"),
        (1 / sp.sqrt(a2 - x**2), sp.asin(x / a),
         f"∫ 1/√(a² - x²) dx = arcsin(x/a), here with a = {a}. (Or substitute x = {a}sin(θ).)"),
    ]
    integrand, antiderivative, hint = random.choice(options)
    disp = fmt(integrand, expand=False)
    if integrand == 1 / sp.sqrt(a2 - x**2):
        disp = f"1/sqrt({a2} - x^2)"
    elif integrand == a / (a2 + x**2):
        disp = f"{a}/(x^2 + {a2})"
    return (f"∫ {disp} dx = ?: ", integrand,
            {"technique": "trig integral", "antiderivative": antiderivative}, hint)


def multivariable_chain_rule():
    """z = f(x, y) with x, y depending on t (or on s and t). Answers may be left in x and y."""
    f, f_disp = multi_polynomial((x, y), 2, max_power=2, max_coef=4)
    # use both variables, and something nonlinear so the answer isn't just a constant
    while not (f.has(x) and f.has(y)) or sp.total_degree(f) < 2:
        f, f_disp = multi_polynomial((x, y), 2, max_power=2, max_coef=4)
    if random.random() < 0.3:
        g_expr, g_disp = apply_func(random.choice(["sin", "cos", "exp"]), x * y, "xy")
        f, f_disp = f + g_expr, join_terms([f_disp, g_disp])

    if random.random() < 0.6:  # x(t), y(t)  ->  dz/dt
        options = [(t**2, "t^2"), (2 * t + 1, "2t + 1"), (3 * t, "3t"), (t**3, "t^3"),
                   (sp.sin(t), "sin(t)"), (sp.cos(t), "cos(t)"), (sp.exp(t), "e^t")]
        (xt, x_disp), (yt, y_disp) = random.sample(options, 2)
        var, label = t, "dz/dt"
    else:  # x(s, t), y(s, t)  ->  ∂z/∂s or ∂z/∂t
        options = [(s + t, "s + t"), (s - t, "s - t"), (s * t, "st"), (s**2 + t, "s^2 + t"),
                   (2 * s - t, "2s - t"), (s * t**2, "st^2"), (s + t**2, "s + t^2")]
        (xt, x_disp), (yt, y_disp) = random.sample(options, 2)
        var = random.choice([s, t])
        label = f"∂z/∂{var}"

    subs = {x: xt, y: yt}
    d = "d" if var == t and label == "dz/dt" else "∂"
    chain_form = (f"(∂z/∂x)({d}x/{d}{var}) + (∂z/∂y)({d}y/{d}{var}) = "
                  f"({fmt(sp.diff(f, x))})({fmt(sp.diff(xt, var))}) + ({fmt(sp.diff(f, y))})({fmt(sp.diff(yt, var))})")
    target = sp.diff(f.subs(subs, simultaneous=True), var)
    prompt = f"z = {f_disp},  x = {x_disp},  y = {y_disp}\n{label} = ?: "
    hint = (f"{label} = (∂z/∂x)({d}x/{d}{var}) + (∂z/∂y)({d}y/{d}{var}). "
            "You can leave x and y in your answer.")
    return prompt, target, {"subs": subs, "chain_form": chain_form}, hint


# ---------- multivariable question types ----------

def partial_derivative():
    expr, disp = multi_polynomial((x, y), random.randint(2, 3))
    while not (expr.has(x) and expr.has(y)):
        expr, disp = multi_polynomial((x, y), random.randint(2, 3))
    if random.random() < 0.4:  # throw in a function of xy, e.g. e^(xy) or sin(xy)
        f_expr, f_disp = apply_func(random.choice(["sin", "cos", "exp"]), x * y, "xy")
        t_expr, t_disp = scaled(nonzero(-4, 4), f_expr, f_disp)
        expr, disp = expr + t_expr, join_terms([disp, t_disp])

    roll = random.random()
    if roll < 0.2:  # mixed partial
        return (f"f(x, y) = {disp}\n∂²f/∂x∂y = ?: ", sp.diff(expr, x, y), "derivative",
                "Take ∂f/∂x (treat y as a constant), then differentiate that with respect to y. "
                "The order doesn't matter.")
    var = random.choice([x, y])
    other = y if var == x else x
    hint = f"Treat {other} as a constant and differentiate with respect to {var}."
    if roll < 0.35:  # second partial in one variable
        return (f"f(x, y) = {disp}\n∂²f/∂{var}² = ?: ", sp.diff(expr, var, 2), "derivative",
                hint + " Then do it again.")
    return f"f(x, y) = {disp}\n∂f/∂{var} = ?: ", sp.diff(expr, var), "derivative", hint


def random_vector(variables, size=3):
    comps = []
    for _ in range(size):
        if random.random() < 0.2:
            comps.append(monomial(nonzero(-5, 5), 0))  # a plain constant component
        else:
            powers = {v: random.randint(0, 2) for v in variables}
            if not any(powers.values()):
                powers[random.choice(variables)] = 1
            comps.append(multi_monomial(nonzero(-4, 4), powers))
    return [c[0] for c in comps], vector_disp([c[1] for c in comps])


def scalar_field():
    variables = random.choice([(x, y), (x, y, z)])
    expr, disp = multi_polynomial(variables, random.randint(2, 3))
    while not all(expr.has(v) for v in variables):  # every listed variable should appear
        expr, disp = multi_polynomial(variables, random.randint(2, 3))
    args = ", ".join(str(v) for v in variables)
    return variables, expr, f"f({args}) = {disp}"


def gradient():
    variables, expr, disp = scalar_field()
    parts = ", ".join(f"∂f/∂{v}" for v in variables)
    return (f"{disp}\n∇f = ?: ", [sp.diff(expr, v) for v in variables], "derivative",
            f"∇f = [{parts}]: one partial derivative per variable.")


def laplacian():
    variables, expr, disp = scalar_field()
    parts = " + ".join(f"∂²f/∂{v}²" for v in variables)
    return (f"{disp}\n∇²f = ?: ", sum(sp.diff(expr, v, 2) for v in variables), "derivative",
            f"∇²f = {parts}: add up the second partials.")


def jacobian():
    comps = [multi_polynomial((x, y), random.randint(1, 2), max_power=2, max_coef=4) for _ in range(2)]
    F = [c[0] for c in comps]
    J = [[sp.diff(f, v) for v in (x, y)] for f in F]
    prompt = (f"F(x, y) = {vector_disp([c[1] for c in comps])}\n"
              f"J = ? (as [[∂F1/∂x, ∂F1/∂y], [∂F2/∂x, ∂F2/∂y]]): ")
    return prompt, J, "derivative", "Row i of J is the gradient of Fi: [∂Fi/∂x, ∂Fi/∂y]."


# ---------- mode entry point ----------

DERIVATIVE_TYPES = [basic_derivative, product_rule, chain_rule]
INTEGRATION_TYPES = [integration, integration_by_parts, u_substitution, partial_fractions, partial_fractions,
                     trig_integral, trig_integral]  # the harder kinds come up most
VECTOR_CALCULUS_TYPES = [partial_derivative, multivariable_chain_rule, gradient, laplacian, jacobian]  # jacobian is just the 'gradient' of a vector


def make_question(question_type):
    prompt, target, kind, *extra = question_type()  # a 4th value, if given, is the hint
    hint = extra[0] if extra else None

    if kind == "integral":
        answer_text = f"{fmt(sp.integrate(target, x))} + C"
    elif isinstance(kind, dict) and "technique" in kind:  # by parts / u-sub: answer is known
        shown = kind.get("shown") or fmt(kind["antiderivative"], expand=False)
        answer_text = f"{kind['technique']}: {shown} + C"
    elif isinstance(kind, dict):  # multivariable chain rule: show the chain-rule form too
        answer_text = f"{kind['chain_form']}\n  = {fmt(target)}"
    else:
        answer_text = fmt(target)

    def grade(response):
        try:
            user = parse_answer(response)
        except Exception:
            return RETRY, "Couldn't read that, try again (e.g. 3x^2y + 2cos(x), e^(xy), [2x, y, 1])."

        if kind == "integral" or (isinstance(kind, dict) and "technique" in kind):
            # any antiderivative works, with or without + C: check its derivative instead
            correct = not isinstance(user, list) and equivalent(sp.diff(user, x), target)
        elif isinstance(kind, dict):
            # accept answers left in terms of x and y by substituting x(t), y(t) first
            correct = (not isinstance(user, list)
                       and equivalent(user.subs(kind["subs"], simultaneous=True), target))
        else:
            correct = matches(user, target)
        return result(correct, answer_text)

    return Question(prompt, grade, hint)


def calculus_derivatives_question():
    return make_question(random.choice(DERIVATIVE_TYPES))


def calculus_integration_question():
    return make_question(random.choice(INTEGRATION_TYPES))


def vector_calculus_question():
    if random.random() < 0.3:  # are these two expressions equal? (the Identities section helps)
        from identities import identity_question
        return identity_question()
    return make_question(random.choice(VECTOR_CALCULUS_TYPES))


def calculus_derivatives():
    ask_in_terminal(calculus_derivatives_question())


def calculus_integration():
    ask_in_terminal(calculus_integration_question())


def vector_calculus():
    ask_in_terminal(vector_calculus_question())
