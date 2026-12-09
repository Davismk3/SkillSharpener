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
    # "sin^2(x)" -> "sin(x)^2"
    text = re.sub(r"(sin|cos|tan)\^(\d+)\(([^()]*)\)", r"\1(\3)^\2", text)
    # make "xsin(x)" / "2xln(x)" read as x·sin(x) instead of an unknown name "xsin"
    text = re.sub(r"(?<=[\w)])(?=(sin|cos|tan|ln|log|exp|sqrt)\()", "*", text)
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


def dot_product():
    # Keep the parallel/perpendicular concept drills frequent within dot-product practice.
    if random.random() < 0.7:
        return dot_product_basics()
    variables = random.choice([(x,), (x, y), (x, y, z)])
    u, u_disp = random_vector(variables)
    v, v_disp = random_vector(variables)
    answer = sp.expand(sum(a * b for a, b in zip(u, v)))
    return (f"u = {u_disp}\nv = {v_disp}\nu · v = ?: ", answer, "derivative",
            "u · v = u1·v1 + u2·v2 + u3·v3: multiply matching components and add them up.")


def dot_product_basics():
    """Practice the dot product of perpendicular and parallel unit vectors."""
    axes = ([1, 0, 0], [0, 1, 0], [0, 0, 1])
    if random.choice([True, False]):
        u = v = random.choice(axes)
    else:
        u, v = random.sample(axes, 2)
    answer = sp.Integer(sum(a * b for a, b in zip(u, v)))  # sympy number, so fmt() can display it
    return (f"u = {vector_disp(map(str, u))}\nv = {vector_disp(map(str, v))}\nu · v = ?: ", answer, "derivative",
            "For unit vectors, parallel vectors have dot product 1; perpendicular vectors have dot product 0.")


def cross_product_basics():
    """Practice cross products of the standard 3D unit vectors."""
    axes = ([1, 0, 0], [0, 1, 0], [0, 0, 1])
    u = list(random.choice(axes))
    if random.random() < 0.25:
        v = u.copy()  # parallel vectors have zero cross product
    else:
        v = list(random.choice([axis for axis in axes if axis != tuple(u)]))
    answer = list(sp.Matrix(u).cross(sp.Matrix(v)))
    return (f"u = {vector_disp(map(str, u))}\nv = {vector_disp(map(str, v))}\nu × v = ?: ", answer, "derivative",
            "The cross product is perpendicular to both vectors; reversing the order reverses its direction. Parallel vectors have cross product [0, 0, 0].")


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
INTEGRATION_TYPES = [integration, integration_by_parts, u_substitution]
VECTOR_CALCULUS_TYPES = [partial_derivative, multivariable_chain_rule, dot_product,
                         cross_product_basics, gradient, laplacian, jacobian]  # jacobian is just the 'gradient' of a vector


def make_question(question_type):
    prompt, target, kind, *extra = question_type()  # a 4th value, if given, is the hint
    hint = extra[0] if extra else None

    if kind == "integral":
        answer_text = f"{fmt(sp.integrate(target, x))} + C"
    elif isinstance(kind, dict) and "technique" in kind:  # by parts / u-sub: answer is known
        answer_text = f"{kind['technique']}: {fmt(kind['antiderivative'], expand=False)} + C"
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
    return make_question(random.choice(VECTOR_CALCULUS_TYPES))


def calculus_derivatives():
    ask_in_terminal(calculus_derivatives_question())


def calculus_integration():
    ask_in_terminal(calculus_integration_question())


def vector_calculus():
    ask_in_terminal(vector_calculus_question())
