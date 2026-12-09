import random
import re

import sympy as sp

from question import RETRY, Question, ask_in_terminal, result

from calculus import (
    apply_func, equivalent, fmt, join_terms, monomial, nonzero, parse_answer, scaled, total, t, x,
)

# Lets root answers be typed as "2 + 3i".
COMPLEX_NAMES = {"i": sp.I, "I": sp.I}


def show(value):
    return re.sub(r"\bI\b", "i", fmt(value))


def term(k, disp):
    """Display k·disp as a term: 1 -> 'y', -1 -> '-y', 3 -> '3y'."""
    return scaled(k, sp.Integer(1), disp)[1]


def equation(terms, rhs="0"):
    """[(2, "y'"), (0, "y"), ...] -> "2y' = 0" (drops zero coefficients)."""
    return f"{join_terms([term(k, d) for k, d in terms if k != 0])} = {rhs}"


# ---------- ODE question types ----------
# Each returns (prompt, answer, kind, hint). kind is "function", "roots" or "number".

def direct_integration():
    # coefficients chosen so the antiderivative has whole-number coefficients
    powers = sorted(random.sample(range(0, 4), random.randint(1, 2)), reverse=True)
    terms = [monomial((n + 1) * nonzero(-3, 3), n) for n in powers]
    if random.random() < 0.4:
        f_expr, f_disp = apply_func(random.choice(["sin", "cos", "exp"]), x, "x")
        terms.append(scaled(nonzero(-4, 4), f_expr, f_disp))
    rhs, rhs_disp = total(terms)
    y0 = random.randint(-6, 6)

    antiderivative = sp.integrate(rhs, x)
    solution = antiderivative - antiderivative.subs(x, 0) + y0
    return (f"y' = {rhs_disp},  y(0) = {y0}\ny(x) = ?: ", solution, "function",
            "Integrate both sides, then use y(0) to find the constant.")


def exponential():
    k, y0 = nonzero(-5, 5), nonzero(-9, 9)
    return (f"y' = {term(k, 'y')},  y(0) = {y0}\ny(x) = ?: ", y0 * sp.exp(k * x), "function",
            "Separate variables: dy/y = k dx, so ln|y| = kx + C and y = Ce^(kx). Use y(0) to find C.")


def first_order_linear():
    # y' + a·y = b  ->  y = b/a + C·e^(-a·x); pick b so the steady state b/a is a whole number
    a = nonzero(-4, 4)
    steady = random.randint(-5, 5)
    b = a * steady
    c = nonzero(-6, 6)
    y0 = steady + c
    solution = steady + c * sp.exp(-a * x)
    ode = equation([(1, "y'"), (a, "y")], str(b))
    return (f"{ode},  y(0) = {y0}\ny(x) = ?: ", solution, "function",
            "For y' + ay = b: the steady state (y' = 0) is y = b/a, so y = b/a + Ce^(-ax). "
            "Use y(0) to find C.")


SECOND_ORDER_HINT = "Try y = e^(rx): solve the characteristic equation (y'' → r^2, y' → r, y → 1). Two real roots → C1·e^(r1·x) + C2·e^(r2·x); one repeated root → (C1 + C2·x)e^(rx); complex a ± bi → e^(ax)(C1·cos(bx) + C2·sin(bx))."


def characteristic_case():
    """Pick roots, then build y'' + b·y' + c·y = 0 and the matching general solution parts."""
    case = random.choice(["distinct", "distinct", "repeated", "complex"])
    if case == "distinct":
        r1, r2 = random.sample(range(-4, 5), 2)
        b, c = -(r1 + r2), r1 * r2
        roots = [sp.Integer(r1), sp.Integer(r2)]
        basis = [sp.exp(r1 * x), sp.exp(r2 * x)]
    elif case == "repeated":
        r = random.randint(-3, 3)
        b, c = -2 * r, r * r
        roots = [sp.Integer(r), sp.Integer(r)]
        basis = [sp.exp(r * x), x * sp.exp(r * x)]
    else:
        alpha, beta = random.randint(-2, 2), random.randint(1, 3)
        b, c = -2 * alpha, alpha**2 + beta**2
        roots = [alpha + beta * sp.I, alpha - beta * sp.I]
        basis = [sp.exp(alpha * x) * sp.cos(beta * x), sp.exp(alpha * x) * sp.sin(beta * x)]
    ode = equation([(1, "y''"), (b, "y'"), (c, "y")])
    return ode, roots, basis


def second_order():
    ode, _, basis = characteristic_case()
    c1, c2 = random.randint(-5, 5), random.randint(-5, 5)
    while c1 == 0 and c2 == 0:
        c1, c2 = random.randint(-5, 5), random.randint(-5, 5)
    solution = c1 * basis[0] + c2 * basis[1]
    y0 = solution.subs(x, 0)
    dy0 = sp.diff(solution, x).subs(x, 0)
    return (f"{ode},  y(0) = {y0},  y'(0) = {dy0}\ny(x) = ?: ", solution, "function",
            SECOND_ORDER_HINT + " Then use y(0) and y'(0) to find C1 and C2.")


def characteristic_roots():
    ode, roots, _ = characteristic_case()
    return (f"{ode}\nroots of the characteristic equation r = ? (e.g. 2, -3 or 1 + 2i, 1 - 2i): ", roots, "roots",
            "Replace y'' → r^2, y' → r, y → 1, then solve the quadratic (the quadratic formula works for complex roots too).")


ODE_TYPES = [
    direct_integration, exponential, first_order_linear,
    second_order, second_order, characteristic_roots,  # second order weighted: it's the core skill
]


# ---------- PDE question types (all on 0 < x < π with u = 0 at both ends, except transport) ----------

BOUNDARY = "0 < x < π,  u(0, t) = u(π, t) = 0"


def sine_mode():
    amp, n = nonzero(-5, 5), random.randint(1, 4)
    expr, disp = apply_func("sin", n * x, "x" if n == 1 else f"{n}x")
    return amp, n, scaled(amp, expr, disp)[1]


def transport():
    c = nonzero(-4, 4)
    k = random.randint(1, 3)
    kx = "x" if k == 1 else f"{k}x"
    shapes = [
        (lambda s: sp.sin(k * s), f"sin({kx})"),
        (lambda s: sp.cos(k * s), f"cos({kx})"),
        (lambda s: sp.exp(-s**2), "e^(-x^2)"),
        (lambda s: s**2, "x^2"),
    ]
    f, f_disp = random.choice(shapes)
    pde = equation([(1, "u_t"), (c, "u_x")])
    return (f"{pde},  u(x, 0) = {f_disp}\nu(x, t) = ?: ", f(x - c * t), "function",
            "u_t + cu_x = 0 just slides the starting shape at speed c: u(x, t) = f(x - ct), "
            "where f is the starting shape u(x, 0).")


def heat():
    k = random.randint(1, 4)
    modes = [sine_mode()]
    if random.random() < 0.3:  # superposition of two modes
        second = sine_mode()
        while second[1] == modes[0][1]:
            second = sine_mode()
        modes.append(second)
    initial = join_terms([m[2] for m in modes])
    solution = sum(amp * sp.exp(-k * n**2 * t) * sp.sin(n * x) for amp, n, _ in modes)
    pde = f"u_t = {term(k, 'u_xx')}"
    return (f"{pde},  {BOUNDARY}\nu(x, 0) = {initial}\nu(x, t) = ?: ", solution, "function",
            "For u_t = ku_xx, each mode sin(nx) keeps its shape and decays: multiply it by e^(-kn^2·t). "
            "With two modes, do each one separately and add them.")


def wave():
    c = random.randint(1, 3)
    pde = f"u_tt = {term(c * c, 'u_xx')}"
    amp, n, disp = sine_mode()
    if random.random() < 0.7:  # released from rest
        ics = f"u(x, 0) = {disp},  u_t(x, 0) = 0"
        solution = amp * sp.cos(c * n * t) * sp.sin(n * x)
    else:  # starts flat with an initial velocity; scale it so the answer has whole numbers
        vel_amp = amp * c * n
        vel_disp = term(vel_amp, "sin(x)" if n == 1 else f"sin({n}x)")
        ics = f"u(x, 0) = 0,  u_t(x, 0) = {vel_disp}"
        solution = amp * sp.sin(c * n * t) * sp.sin(n * x)
    return (f"{pde},  {BOUNDARY}\n{ics}\nu(x, t) = ?: ", solution, "function",
            "For u_tt = c^2·u_xx, the mode sin(nx) oscillates with frequency cn. "
            "Released from rest: multiply by cos(cnt). Starting flat with velocity V·sin(nx): "
            "use (V/(cn))·sin(cnt)·sin(nx).")


def mode_rate():
    """Quick version: what decay rate / frequency makes a single mode solve the equation?"""
    n = random.randint(1, 4)
    nx = "x" if n == 1 else f"{n}x"
    if random.random() < 0.5:
        k = random.randint(1, 4)
        return (f"u = e^(-λt)·sin({nx}) solves u_t = {term(k, 'u_xx')}\nλ = ?: ",
                sp.Integer(k * n * n), "number",
                "Plug u into the equation: u_t = -λu and u_xx = -n^2·u, then compare.")
    c = random.randint(1, 3)
    return (f"u = cos(ωt)·sin({nx}) solves u_tt = {term(c * c, 'u_xx')}  (ω > 0)\nω = ?: ",
            sp.Integer(c * n), "number",
            "Plug u into the equation: u_tt = -ω^2·u and u_xx = -n^2·u, then compare.")


PDE_TYPES = [transport, heat, heat, wave, wave, mode_rate]


# ---------- answer checking & mode entry points ----------

def check(user, answer, kind):
    if kind == "roots":
        if not isinstance(user, list):
            user = [user]
        if len(user) == 1 and answer[0] == answer[1]:  # repeated root typed once
            user = user * 2
        if len(user) != 2 or any(isinstance(u, list) for u in user):
            return False
        same = lambda u, a: sp.simplify(u - a) == 0
        return ((same(user[0], answer[0]) and same(user[1], answer[1]))
                or (same(user[0], answer[1]) and same(user[1], answer[0])))
    return not isinstance(user, list) and equivalent(user, answer)


def read_answer(text, kind):
    text = text.split("=")[-1].strip()  # allow "y = ...", "u(x, t) = ...", "r = ..."
    if kind == "roots":
        if "," in text and not text.startswith("["):
            text = f"[{text}]"
        return parse_answer(text, COMPLEX_NAMES)
    return parse_answer(text)


def make_question(question_type):
    prompt, answer, kind, *extra = question_type()  # a 4th value, if given, is the hint
    hint = extra[0] if extra else None
    answer_text = ", ".join(show(r) for r in answer) if kind == "roots" else show(answer)

    def grade(response):
        try:
            user = read_answer(response, kind)
        except Exception:
            return RETRY, "Couldn't read that, try again (e.g. 5e^(-3x), 2e^(-8t)·sin(2x), 1 + 2i, 1 - 2i)."
        return result(check(user, answer, kind), answer_text)

    return Question(prompt, grade, hint)


def odes_question():
    return make_question(random.choice(ODE_TYPES))


def pdes_question():
    return make_question(random.choice(PDE_TYPES))


def odes():
    ask_in_terminal(odes_question())


def pdes():
    ask_in_terminal(pdes_question())
