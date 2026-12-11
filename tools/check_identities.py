"""Check every yes/no vector calculus claim in identities.py with sympy, on random polynomial fields.

    python3 tools/check_identities.py
"""
import random
import sys
from pathlib import Path

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from identities import CLAIMS  # noqa: E402

x, y, z = X = sp.symbols("x y z")


def poly():
    return sum(random.randint(-3, 3) * x**random.randint(0, 2) * y**random.randint(0, 2) * z**random.randint(0, 2)
               for _ in range(4))


def grad(f): return [sp.diff(f, v) for v in X]
def div(F): return sum(sp.diff(F[i], X[i]) for i in range(3))
def curl(F): return [sp.diff(F[2], y) - sp.diff(F[1], z), sp.diff(F[0], z) - sp.diff(F[2], x),
                     sp.diff(F[1], x) - sp.diff(F[0], y)]
def lap(f): return sum(sp.diff(f, v, 2) for v in X)
def vlap(F): return [lap(c) for c in F]
def dot(F, G): return sum(a * b for a, b in zip(F, G))
def cross(F, G): return list(sp.Matrix(F).cross(sp.Matrix(G)))
def vadd(F, G): return [a + b for a, b in zip(F, G)]
def vsub(F, G): return [a - b for a, b in zip(F, G)]
def vscale(k, F): return [k * c for c in F]
def adv(F, G): return [sum(F[j] * sp.diff(G[i], X[j]) for j in range(3)) for i in range(3)]  # (F·∇)G


def same(a, b):
    a, b = (a if isinstance(a, list) else [a]), (b if isinstance(b, list) else [b])
    return len(a) == len(b) and all(sp.expand(p - q) == 0 for p, q in zip(a, b))


failures = checked = 0
for lhs, rhs, true, identity, why, left_code, right_code in CLAIMS:
    if left_code is None:  # a claim that doesn't type-check (e.g. scalar = vector): false by construction
        if true:
            print(f"{lhs} = {rhs}: marked true but has no check")
            failures += 1
        continue
    results = []
    for trial in range(3):
        random.seed(trial)
        env = {name: fn for name, fn in globals().items() if callable(fn)}
        env.update(f=poly(), g=poly(), F=[poly() for _ in range(3)], G=[poly() for _ in range(3)],
                   H=[poly() for _ in range(3)], zero=[0, 0, 0])
        results.append(same(eval(left_code, env), eval(right_code, env)))
    holds = all(results)
    checked += 1
    if holds != true:
        print(f"{lhs} = {rhs}: marked {'true' if true else 'false'}, but sympy says {'true' if holds else 'false'}")
        failures += 1
print(f"{checked - failures}/{checked} checked claims are labeled correctly ({len(CLAIMS)} claims in all)")
sys.exit(1 if failures else 0)
