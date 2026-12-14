"""Practice translating and calculating with Einstein index notation."""
import random
import re

from question import Question, result, RETRY


_INDEX_TRANSLATION = {ord(char): value for char, value in zip(
    "₀₁₂₃₄₅₆₇₈₉ᵢⱼₖ", "0123456789ijk")}
_INDEX_TRANSLATION.update({
    ord("ᶦ"): "^i", ord("ⁱ"): "^i", ord("ʲ"): "^j", ord("ᵏ"): "^k",
    ord("ᵀ"): "^t",
    ord("⁰"): "^0", ord("¹"): "^1", ord("²"): "^2", ord("³"): "^3",
    ord("⁴"): "^4", ord("⁵"): "^5", ord("⁶"): "^6", ord("⁷"): "^7",
    ord("⁸"): "^8", ord("⁹"): "^9",
})
INDEX_FORMAT = ("Index format: lower `A_ij`, upper `u^i`; "
                "compact lower indices such as `Aij` also work.")


def _normal(text):
    text = text.lower().replace("\\sum", "sum").replace("∑", "sum").replace("σ", "sum")
    text = text.replace("δ", "delta").replace("ε", "epsilon").replace("ϵ", "epsilon")
    text = text.replace("\\cdot", "*").replace("\\,", "").replace("\\;", "").replace("·", "*")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.translate(_INDEX_TRANSLATION)
    return re.sub(r"[\\{}()\[\]_,\s*]", "", text)


def _translation(prompt, expected, variants, hint):
    accepted = {_normal(expected), *(_normal(v) for v in variants)}

    def grade(response):
        if not response.strip():
            return RETRY, "Write the equivalent indexed expression."
        return result(_normal(response) in accepted, expected)

    return Question(prompt + "\n" + INDEX_FORMAT + "\n= ?: ", grade, hint)


def dot_to_sum():
    return _translation(
        "Write the Euclidean dot product u · v in Einstein notation, using one upper and one lower repeated index.",
        "u^i v_i", ["u^i*v_i", "uᶦvᵢ"],
        "The upper i in u and lower i in v mark the contraction; multiply matching components and sum over i.")


def dot_to_einstein():
    return _translation(
        "Write the squared norm of vector u as an Einstein contraction.",
        "u^i u_i", ["uᶦuᵢ", "u^i*u_i"],
        "The repeated i is summed; lowering one index gives a scalar.")


def mixed_index_dot():
    return _translation(
        "Write the inner product of contravariant vectors u and v using the metric g_ij.",
        "g_ij u^i v^j", ["g_{ij}u^i v^j", "g_ij*u^i*v^j"],
        "The metric lowers one vector index; i and j are each contracted once up and once down.")


def matvec_to_sum():
    return _translation(
        "Write y = Ax in Einstein notation. Treat A as a linear map with components A^i_j and x as x^j.",
        "y^i = A^i_j x^j", ["yᶦ=Aᶦⱼxʲ", "y^i=A^i_j*x^j"],
        "The lower j on A contracts with upper j on x; i is the free output index.")


def matmul_to_sum():
    return _translation(
        "Write matrix multiplication C = AB with mixed indices: A^i_k, B^k_j, and C^i_j.",
        "C^i_j = A^i_k B^k_j", ["Cᶦⱼ=AᶦₖBᵏⱼ", "C^i_j=A^i_k*B^k_j"],
        "The upper k on B contracts with lower k on A; i and j stay free.")


def outer_product():
    return _translation(
        "Write the outer product M = u vᵀ with one upper and one lower free index.",
        "M^i_j = u^i v_j", ["Mᶦⱼ=uᶦvⱼ", "M^i_j=u^i*v_j"],
        "No index repeats, so both i and j remain free in M.")


def transpose_entry():
    return _translation(
        "Write the mixed-index components of Aᵀ in terms of A.",
        "(A^T)^i_j = A^j_i", ["(Aᵀ)^i_j=A^j_i", "(A^T)^i_j=A^j_i"],
        "Transposing swaps the input and output slots.")


def frobenius_inner_product():
    return _translation(
        "Write the Frobenius inner product of mixed-index matrices A and B as a scalar.",
        "A^i_j B_i^j", ["AᶦⱼBᵢʲ", "A^i_j*B_i^j"],
        "Both i and j are summed, each appearing once up and once down.")


def trace_product():
    return _translation(
        "Write tr(AB) as an Einstein sum for mixed-index matrices A and B.",
        "A^i_j B^j_i", ["AᶦⱼBʲᵢ", "A^i_j*B^j_i"],
        "The repeated i and j contract the product and give the diagonal sum of AB.")


def delta_dot():
    return _translation(
        "Insert the mixed Kronecker delta into the dot product u^i v_i, without changing its value.",
        "delta^i_j u^j v_i", ["δ^i_j u^j v_i", "delta^i_j*u^j*v_i"],
        "The delta replaces its lower j with upper i, so this reduces to u^i v_i.")


def delta_contract():
    return _translation(
        "Simplify δ^i_j x^j using the Kronecker delta contraction rule.",
        "x^i", ["xᶦ"],
        "The delta identifies j with i, leaving x^i.")


def cross_product_component():
    return _translation(
        "Write the i-th component of u × v using the alternating tensor, with all contractions upper/lower.",
        "(u × v)^i = epsilon^i_jk u^j v^k",
        ["(u×v)^i=ε^i_jk u^j v^k", "(u x v)^i=epsilon^i_jk u^j v^k"],
        "The alternating tensor gives signed permutations; j and k are summed and i remains free.")


def epsilon_cross_numeric():
    u = [random.randint(-5, 5) for _ in range(3)]
    v = [random.randint(-5, 5) for _ in range(3)]
    i = random.randrange(3)
    answer = (u[(i + 1) % 3] * v[(i + 2) % 3]
              - u[(i + 2) % 3] * v[(i + 1) % 3])
    prompt = (f"u = {u}, v = {v}\nUsing (u × v)^i = ε^i_jk u^j v^k, calculate component {i + 1} "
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
        "Write the trace of a square mixed-index matrix A in Einstein notation.",
        "tr(A) = A^i_i", ["tr(A)=Aᶦᵢ", "trace(A)=A^i_i"],
        "The repeated upper/lower i sums the diagonal entries.")


def dummy_index():
    return Question(
        "In A^i_k B^k_j = C^i_j, which index is summed (the dummy index)?\nindex = ?: ",
        lambda response: (RETRY, "Type the repeated index.") if not response.strip()
        else result(_normal(response) == "k", "k"),
        "A dummy index appears twice, once upper and once lower; i and j remain free.")


def free_indices():
    return Question(
        "In y^i = A^i_j x^j, which index remains free on the output? (type its letter)\nindex = ?: ",
        lambda response: (RETRY, "Type the free index.") if not response.strip()
        else result(_normal(response) == "i", "i"),
        "j is summed between A and x; i appears once and labels the output component.")


def sum_dot_numeric():
    n = random.choice([3, 4])
    u = [random.randint(-5, 5) for _ in range(n)]
    v = [random.randint(-5, 5) for _ in range(n)]
    terms = " + ".join(f"({a})({b})" for a, b in zip(u, v))
    answer = sum(a * b for a, b in zip(u, v))
    prompt = f"In u^i v_i, the repeated i means add the matching products.\n{terms}\nvalue = ?: "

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
    prompt = (f"A = [{rows}]\nx = {x}\nUsing y^i = A^i_j x^j (repeated j means sum), "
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
    prompt = (f"A = {show(A)}\nB = {show(B)}\nUsing (AB)^i_j = A^i_k B^k_j (repeated k means sum), "
              f"calculate (AB)_{{{i + 1},{j + 1}}}.\nvalue = ?: ")

    def grade(response):
        try:
            correct = int(response.strip()) == answer
        except ValueError:
            return RETRY, "Enter the resulting integer."
        return result(correct, str(answer))

    return Question(prompt, grade, "Hold i and j fixed. Add A^i_k B^k_j over the two values of k.")


def trace_numeric():
    n = random.choice([2, 3, 4])
    A = [[random.randint(-5, 5) for _ in range(n)] for _ in range(n)]
    answer = sum(A[i][i] for i in range(n))
    rows = ", ".join("[" + ", ".join(map(str, row)) + "]" for row in A)
    prompt = f"A = [{rows}]\nUsing tr(A) = A^i_i, calculate tr(A).\nvalue = ?: "

    def grade(response):
        try:
            correct = int(response.strip()) == answer
        except ValueError:
            return RETRY, "Enter the resulting integer."
        return result(correct, str(answer))

    return Question(prompt, grade, "The repeated i means add the diagonal entries A₁₁, A₂₂, and so on.")


QUESTION_TYPES = [dot_to_sum, dot_to_einstein, mixed_index_dot, matvec_to_sum, matvec_to_sum,
                  matmul_to_sum, trace_to_sum, sum_dot_numeric, sum_dot_numeric,
                  matvec_component, matvec_component, matrix_product_entry, outer_product, transpose_entry,
                  frobenius_inner_product, trace_product, trace_to_sum, delta_dot, delta_contract,
                  cross_product_component, epsilon_cross_numeric, trace_numeric, dummy_index, free_indices]


def einstein_question():
    return random.choice(QUESTION_TYPES)()
