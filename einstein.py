"""Practice translating and calculating with Einstein index notation."""
import random
import re

from question import Question, result, RETRY


def _normal(text):
    text = text.lower().replace("\\sum", "sum").replace("∑", "sum").replace("Σ", "sum")
    text = text.replace("δ", "delta").replace("ε", "epsilon").replace("ϵ", "epsilon")
    text = text.replace("\\cdot", "*").replace("·", "*")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉ⱼₖ", "0123456789jk"))
    text = text.replace("ᶦ", "^i").replace("ⁱ", "^i").replace("ᵢ", "i")
    return re.sub(r"[\\{}()\[\]_,\s*]", "", text)


def _translation(prompt, expected, variants, hint):
    accepted = {_normal(expected), *(_normal(v) for v in variants)}

    def grade(response):
        if not response.strip():
            return RETRY, "Write the equivalent indexed expression."
        return result(_normal(response) in accepted, expected)

    return Question(prompt + "\n= ?: ", grade, hint)


def dot_to_sum():
    return _translation(
        "Write the dot product u · v in Einstein notation. Use a repeated index to indicate the sum.",
        "ui vi", ["u_i v_i", "uᵢvᵢ", "u_i*v_i"],
        "The repeated i means multiply matching components and sum over i.")


def dot_to_einstein():
    return _translation(
        "Write the dot product u · v using Einstein notation. Type compact indices, such as ui vi.",
        "ui vi", ["u_i*v_i", "uᵢvᵢ"],
        "A repeated index that appears once in each factor is implicitly summed.")


def mixed_index_dot():
    return _translation(
        "Write the dot product of contravariant u and covariant v in Einstein notation. Use one upper and one lower index.",
        "u^i vi", ["u^i v_i", "uᶦvᵢ"],
        "The matching upper and lower i indicate the contraction; the upper index is written with ^.")


def matvec_to_sum():
    return _translation(
        "Write the i-th component of y = Ax using Einstein notation. A is n × n; use compact indices like Aij.",
        "yi = Aij xj", ["y_i=A_ij x_j", "y_i = A_ij*x_j"],
        "The repeated j means sum over columns; i remains as the output index.")


def matmul_to_sum():
    return _translation(
        "Write the (i, j) entry of C = AB in Einstein notation for n × n matrices. Use compact indices like Cij.",
        "Cij = Aik Bkj", ["C_ij=A_ik B_kj", "C_ij=A_ik*B_kj"],
        "The shared inner dimension k is summed; i and j remain as the output indices.")


def outer_product():
    return _translation(
        "Write the outer product M = u vᵀ in Einstein notation, using compact indices.",
        "Mij = ui vj", ["M_ij=u_i v_j", "Mij=ui*vj"],
        "An outer product keeps both indices free: Mij is formed from component ui and component vj.")


def transpose_entry():
    return _translation(
        "Write the (i, j) entry of Aᵀ in terms of entries of A, using compact indices.",
        "(A^T)ij = Aji", ["(Aᵀ)_ij=A_ji", "(AT)ij=Aji", "(A^T)_{ij}=A_{ji}"],
        "Transposing swaps the two indices: the (i, j) entry becomes Aji.")


def frobenius_inner_product():
    return _translation(
        "Write the Frobenius inner product of matrices A and B in Einstein notation.",
        "Aij Bij", ["A_ij B_ij", "Aij*Bij", "A_ij*B_ij"],
        "Both repeated indices are summed, so multiply matching entries and add over i and j.")


def delta_dot():
    return _translation(
        "Write the dot product of u and v using the Kronecker delta δij and Einstein notation.",
        "deltaij ui vj", ["δij ui vj", "δ_ij u_i v_j", "delta_ij*u_i*v_j"],
        "The Kronecker delta identifies equal indices, reducing δij ui vj to uivi.")


def delta_contract():
    return _translation(
        "Simplify δij xj using the Kronecker delta contraction rule. Write the result with compact indices.",
        "xi", ["x_i", "xᵢ"],
        "Contracting a Kronecker delta replaces one index with the other: δij xj = xi.")


def cross_product_component():
    return _translation(
        "Write the i-th component of u × v using the alternating tensor εijk and Einstein notation.",
        "(u × v)_i = epsilon_ijk uj vk",
        ["(u×v)_i=ε_ijk u_j v_k", "(u x v)_i = epsilon_ijk uj vk"],
        "The alternating tensor εijk gives the signed permutations in the cross product; j and k are summed.")


def epsilon_cross_numeric():
    u = [random.randint(-5, 5) for _ in range(3)]
    v = [random.randint(-5, 5) for _ in range(3)]
    i = random.randrange(3)
    answer = (u[(i + 1) % 3] * v[(i + 2) % 3]
              - u[(i + 2) % 3] * v[(i + 1) % 3])
    prompt = (f"u = {u}, v = {v}\nUsing (u × v)_i = ε_ijk u_j v_k, calculate component {i + 1} "
              f"(indices shown here start at 1).\nvalue = ?: ")

    def grade(response):
        try:
            correct = int(response.strip()) == answer
        except ValueError:
            return RETRY, "Enter the resulting integer."
        return result(correct, str(answer))

    return Question(prompt, grade,
                    "The alternating tensor is +1 for even permutations, -1 for odd permutations, and 0 for repeated indices.")


def trace_to_sum():
    return _translation(
        "Write the trace of a square matrix A in Einstein notation, using compact indices.",
        "tr(A) = Aii", ["tr(A)=A_ii", "trace(A)=A_ii"],
        "The trace adds the diagonal entries, where the row and column index are equal.")


def sum_dot_numeric():
    n = random.choice([3, 4])
    u = [random.randint(-5, 5) for _ in range(n)]
    v = [random.randint(-5, 5) for _ in range(n)]
    terms = " + ".join(f"({a})({b})" for a, b in zip(u, v))
    answer = sum(a * b for a, b in zip(u, v))
    prompt = f"In ui vi, the repeated i means add the matching products.\n{terms}\nvalue = ?: "

    def grade(response):
        try:
            correct = int(response.strip()) == answer
        except ValueError:
            return RETRY, "Enter the resulting integer."
        return result(correct, str(answer))

    return Question(prompt, grade, "Multiply each pair with the same index, then add the products.")


def matvec_component():
    n = random.choice([2, 3])
    A = [[random.randint(-4, 4) for _ in range(n)] for _ in range(n)]
    x = [random.randint(-4, 4) for _ in range(n)]
    i = random.randrange(n)
    rows = ", ".join("[" + ", ".join(map(str, row)) + "]" for row in A)
    answer = sum(A[i][j] * x[j] for j in range(n))
    prompt = (f"A = [{rows}]\nx = {x}\nUsing yi = Aij xj (repeated j means sum), "
              f"calculate y_{i + 1} (indices shown here start at 1).\ny_{i + 1} = ?: ")

    def grade(response):
        try:
            correct = int(response.strip()) == answer
        except ValueError:
            return RETRY, "Enter the resulting integer."
        return result(correct, str(answer))

    return Question(prompt, grade, f"Use row {i + 1} of A; pair its entries with x, multiply, and sum.")


def matrix_product_entry():
    n = 2
    A = [[random.randint(-3, 3) for _ in range(n)] for _ in range(n)]
    B = [[random.randint(-3, 3) for _ in range(n)] for _ in range(n)]
    i, j = random.randrange(n), random.randrange(n)

    def show(M):
        return "[" + ", ".join("[" + ", ".join(map(str, row)) + "]" for row in M) + "]"

    answer = sum(A[i][k] * B[k][j] for k in range(n))
    prompt = (f"A = {show(A)}\nB = {show(B)}\nUsing (AB)ij = Aik Bkj (repeated k means sum), "
              f"calculate (AB)_{{{i + 1},{j + 1}}}.\nvalue = ?: ")

    def grade(response):
        try:
            correct = int(response.strip()) == answer
        except ValueError:
            return RETRY, "Enter the resulting integer."
        return result(correct, str(answer))

    return Question(prompt, grade, "Hold i and j fixed. Add Aik Bkj over the two values of k.")


QUESTION_TYPES = [dot_to_sum, dot_to_sum, dot_to_einstein, mixed_index_dot, matvec_to_sum, matvec_to_sum,
                  matmul_to_sum, trace_to_sum, sum_dot_numeric, sum_dot_numeric,
                  matvec_component, matvec_component, matrix_product_entry, outer_product, transpose_entry, frobenius_inner_product, trace_to_sum,
                  delta_dot, delta_contract, cross_product_component, epsilon_cross_numeric]


def einstein_question():
    return random.choice(QUESTION_TYPES)()
