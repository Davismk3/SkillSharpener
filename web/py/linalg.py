import random
import re

import sympy as sp

from question import RETRY, Question, ask_in_terminal, result

from calculus import (fmt, join_terms, matches, multi_monomial, nonzero, parse_answer, random_vector,
                      vector_disp, x, y, z)


# ---------- building & displaying matrices ----------

def rand_matrix(rows, cols, lo=-5, hi=5):
    return sp.Matrix(rows, cols, lambda i, j: random.randint(lo, hi))


def show_matrix(name, M):
    """Render a matrix as aligned rows:
        A = [  1  -2 ]
            [  3   4 ]
    """
    cells = [[str(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
    width = max(len(c) for row in cells for c in row)
    lines = []
    for i, row in enumerate(cells):
        label = f"{name} = " if i == 0 else " " * (len(name) + 3)
        lines.append(label + "[ " + "  ".join(c.rjust(width) for c in row) + " ]")
    return "\n".join(lines)


def to_list(M):
    """sympy Matrix -> nested list (or flat list for a column vector)."""
    if M.cols == 1:
        return list(M)
    return [list(M.row(i)) for i in range(M.rows)]


# ---------- question types ----------
# Each returns (prompt, answer, unordered, hint) — unordered=True means any order of the list is fine.

def determinant():
    size = random.choice([2, 2, 3])
    A = rand_matrix(size, size, -4, 4) if size == 3 else rand_matrix(2, 2, -9, 9)
    hint = ("For [[a, b], [c, d]]: det = ad - bc." if size == 2 else
            "Expand along the top row: a(ei - fh) - b(di - fg) + c(dh - eg), "
            "where each bracket is the 2x2 determinant left after crossing out that entry's row and column.")
    return f"{show_matrix('A', A)}\ndet(A) = ?: ", A.det(), False, hint


def matrix_vector():
    A = rand_matrix(2, 2) if random.random() < 0.6 else rand_matrix(3, 3, -3, 3)
    v = rand_matrix(A.cols, 1)
    prompt = f"{show_matrix('A', A)}\nv = [{', '.join(str(n) for n in v)}]\nAv = ?: "
    return prompt, to_list(A * v), False, "Entry i of Av is row i of A dotted with v."


def matrix_multiply():
    A, B = rand_matrix(2, 2), rand_matrix(2, 2)
    prompt = f"{show_matrix('A', A)}\n{show_matrix('B', B)}\nAB = ? (as [[a, b], [c, d]]): "
    return prompt, to_list(A * B), False, "Entry (i, j) of AB is row i of A dotted with column j of B."


def transpose_or_trace():
    A = rand_matrix(random.choice([2, 3]), 3, -9, 9)
    if A.rows == A.cols and random.random() < 0.5:
        return f"{show_matrix('A', A)}\ntr(A) = ?: ", A.trace(), False, "tr(A) is the sum of the diagonal entries."
    return (f"{show_matrix('A', A)}\nAᵀ = ? (as [[row 1], [row 2], ...]): ", to_list(A.T), False,
            "Row i of Aᵀ is column i of A.")


def transpose_matrix():
    A = rand_matrix(random.choice([2, 3]), random.choice([2, 3]), -6, 6)
    return (f"{show_matrix('A', A)}\nAᵀ = ? (as [[row 1], [row 2], ...]): ", to_list(A.T), False,
            "The transpose swaps rows and columns: (Aᵀ)ᵢⱼ = Aⱼᵢ.")


def symmetric_skew_decomposition():
    size = random.choice([2, 2, 3])
    A = rand_matrix(size, size, -5, 5)
    S, K = (A + A.T) / 2, (A - A.T) / 2
    prompt = (f"{show_matrix('A', A)}\nWrite A = S + K, where S is symmetric and K is antisymmetric.\n"
              "[S, K] = ? (each matrix as [[row 1], [row 2], ...]): ")
    answer = [to_list(S), to_list(K)]
    return prompt, answer, False, "S = (A + Aᵀ)/2 and K = (A - Aᵀ)/2; then Sᵀ = S and Kᵀ = -K."


def inverse():
    # keep det small so the inverse has friendly fractions (or none at all)
    A = rand_matrix(2, 2)
    while A.det() not in (1, -1, 2, -2):
        A = rand_matrix(2, 2)
    return (f"{show_matrix('A', A)}\nA⁻¹ = ? (as [[a, b], [c, d]], fractions like 1/2 ok): ", to_list(A.inv()), False,
            "For [[a, b], [c, d]]: swap a and d, negate b and c, then divide everything by det = ad - bc.")


def eigenvalues():
    # A = P·D·P⁻¹ with an integer P of det 1, so the eigenvalues are whole numbers
    l1, l2 = random.sample(range(-5, 6), 2)
    a, b = random.randint(-2, 2), random.randint(-2, 2)
    P = sp.Matrix([[1, a], [0, 1]]) * sp.Matrix([[1, 0], [b, 1]])
    A = P * sp.diag(l1, l2) * P.inv()
    return (f"{show_matrix('A', A)}\neigenvalues of A = ? (e.g. 2, -3): ", [sp.Integer(l1), sp.Integer(l2)], True,
            "Solve det(A - λI) = 0. For a 2x2 that's λ^2 - tr(A)λ + det(A) = 0.")


def solve_system():
    variables = [x, y] if random.random() < 0.7 else [x, y, z]
    n = len(variables)
    solution = sp.Matrix([random.randint(-5, 5) for _ in range(n)])
    A = rand_matrix(n, n, -4, 4)
    while A.det() == 0:
        A = rand_matrix(n, n, -4, 4)
    b = A * solution

    lines = []
    for i in range(n):
        terms = [multi_monomial(A[i, j], {variables[j]: 1})[1] for j in range(n) if A[i, j] != 0]
        lines.append(f"{join_terms(terms)} = {b[i]}")
    names = ", ".join(str(v) for v in variables)
    prompt = "\n".join(lines) + f"\n[{names}] = ?: "
    hint = ("Write it as Ax = b and row reduce [A | b] until the left side is the identity."
            + (" For 2x2, Cramer's rule also works: x = det(A with column 1 replaced by b) / det(A)."
               if n == 2 else ""))
    return prompt, list(solution), False, hint


def rank():
    r = random.choice([1, 2, 2, 3])
    A = rand_matrix(3, r, -2, 2) * rand_matrix(r, 3, -2, 2)  # rank is at most r
    while A.rank() == 0:
        A = rand_matrix(3, r, -2, 2) * rand_matrix(r, 3, -2, 2)
    return (f"{show_matrix('A', A)}\nrank(A) = ?: ", sp.Integer(A.rank()), False,
            "Row reduce and count the rows that aren't all zeros (the number of independent rows).")


# ---------- dot and cross products ----------

def dot_product():
    # Keep the parallel/perpendicular concept drills frequent within dot-product practice.
    if random.random() < 0.7:
        return dot_product_basics()
    variables = random.choice([(x,), (x, y), (x, y, z)])
    u, u_disp = random_vector(variables)
    v, v_disp = random_vector(variables)
    answer = sp.expand(sum(a * b for a, b in zip(u, v)))
    return (f"u = {u_disp}\nv = {v_disp}\nu · v = ?: ", answer, False,
            "u · v = u1·v1 + u2·v2 + u3·v3: multiply matching components and add them up.")


def dot_product_basics():
    """Practice the dot product of perpendicular and parallel unit vectors."""
    axes = ([1, 0, 0], [0, 1, 0], [0, 0, 1])
    if random.choice([True, False]):
        u = v = random.choice(axes)
    else:
        u, v = random.sample(axes, 2)
    answer = sp.Integer(sum(a * b for a, b in zip(u, v)))  # sympy number, so fmt() can display it
    return (f"u = {vector_disp(map(str, u))}\nv = {vector_disp(map(str, v))}\nu · v = ?: ", answer, False,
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
    return (f"u = {vector_disp(map(str, u))}\nv = {vector_disp(map(str, v))}\nu × v = ?: ", answer, False,
            "The cross product is perpendicular to both vectors; reversing the order reverses its direction. Parallel vectors have cross product [0, 0, 0].")


def cross_product():
    """u × v for vectors of small whole numbers."""
    u = [random.randint(-4, 4) for _ in range(3)]
    v = [random.randint(-4, 4) for _ in range(3)]
    answer = list(sp.Matrix(u).cross(sp.Matrix(v)))
    return (f"u = {vector_disp(map(str, u))}\nv = {vector_disp(map(str, v))}\nu × v = ?: ", answer, False,
            "u × v = [u2v3 - u3v2, u3v1 - u1v3, u1v2 - u2v1] (the determinant with i, j, k in the top row).")


QUESTION_TYPES = [
    determinant, determinant,  # weighted: the one you asked for comes up most
    matrix_vector, matrix_multiply, transpose_or_trace, transpose_matrix, transpose_matrix,
    symmetric_skew_decomposition, symmetric_skew_decomposition,
    inverse, eigenvalues, solve_system, rank,
    dot_product, cross_product, cross_product_basics,
]


# ---------- mode entry point ----------

def read_answer(text):
    text = re.sub(r"\b[xyz]\s*=", "", text.strip())  # allow "x = 2, y = 3"
    if "," in text and not text.startswith("["):
        text = f"[{text}]"  # allow "2, -3" without brackets
    return parse_answer(text)


def linear_algebra_question():
    prompt, answer, unordered, *extra = random.choice(QUESTION_TYPES)()  # a 4th value, if given, is the hint
    hint = extra[0] if extra else None

    def grade(response):
        try:
            user = read_answer(response)
        except Exception:
            return RETRY, "Couldn't read that, try again (e.g. 7, [1, -2], [[1, 2], [3, 4]])."

        if unordered and isinstance(user, list):
            correct = sorted(user, key=sp.default_sort_key) == sorted(answer, key=sp.default_sort_key)
        else:
            correct = matches(user, answer)
        return result(correct, fmt(answer))

    return Question(prompt, grade, hint)


def linear_algebra():
    ask_in_terminal(linear_algebra_question())
