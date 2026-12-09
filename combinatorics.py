"""Counting word problems. The key decision for most of them:

                        repeats allowed        no repeats
    order matters       n^k                    P(n, k) = n!/(n-k)!
    order doesn't       C(n+k-1, k)            C(n, k) = n!/(k!(n-k)!)
"""
import math
import random
import re
from collections import Counter

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, factorial_notation, implicit_multiplication, parse_expr, standard_transformations,
)

from question import CORRECT, INCORRECT, RETRY, Question, ask_in_terminal

DECIDE = ("1. Does order matter? \n"
          "2. Can there be repeats?\n"
          "- ordered, repeats:         n^k\n"
          "- ordered, no repeats:      P(n, k) = n!/(n-k)!\n"
          "  not ordered, no repeats:  C(n, k) = n!/(k!(n-k)!)\n"
          "  not ordered, repeats:     C(n+k-1, k)")


def chain(n, k):
    """n·(n-1)·...·(n-k+1) as text, e.g. chain(10, 3) -> '10·9·8'."""
    return "·".join(str(n - i) for i in range(k))


# ---------- the four core cases ----------
# Each returns (question, answer, why, hint).

def with_repetition():
    kind = random.choice(["pin", "plate", "quiz", "coin", "dice", "password"])
    if kind == "pin":
        k = random.randint(3, 6)
        q, n = f"How many {k}-digit PIN codes are there? (Digits can repeat, and 0 can come first.)", 10
    elif kind == "plate":
        letters, digits = random.randint(2, 3), random.randint(2, 4)
        answer = 26**letters * 10**digits
        return (f"A license plate has {letters} letters followed by {digits} digits. "
                "How many plates are possible? (Letters and digits can repeat.)",
                answer, f"Order matters and repeats are allowed: each letter slot has 26 choices and each "
                        f"digit slot has 10 → 26^{letters}·10^{digits} = {answer}.", DECIDE)
    elif kind == "quiz":
        k, n = random.randint(4, 10), random.randint(3, 5)
        q = f"In how many ways can you fill in a {k}-question multiple-choice test with {n} options per question?"
    elif kind == "coin":
        k, n = random.randint(4, 10), 2
        q = f"You flip a coin {k} times and write down the sequence of heads and tails. How many sequences are possible?"
    elif kind == "dice":
        k, n = random.randint(2, 5), 6
        q = f"You roll a die {k} times and record the results in order. How many sequences are possible?"
    else:
        k, n = random.randint(3, 4), 26
        q = f"How many {k}-letter passwords can be made from lowercase letters if letters can repeat?"
    answer = n**k
    why = (f"Order matters and repeats are allowed: {k} slots with {n} choices each → "
           f"{n}^{k} = {answer}.")
    return q, answer, why, DECIDE


def full_permutation():
    n = random.randint(4, 8)
    q = random.choice([
        f"In how many ways can {n} people stand in a line?",
        f"In how many different orders can you read {n} different books?",
        f"{n} runners finish a race with no ties. How many finishing orders are possible?",
        f"In how many ways can {n} different paintings be hung in a row?",
    ])
    answer = math.factorial(n)
    why = (f"Order matters and everything is used exactly once: {n} choices for the first spot, "
           f"{n - 1} for the next, and so on → {n}! = {chain(n, n)} = {answer}.")
    return q, answer, why, DECIDE


def partial_permutation():
    kind = random.choice(["podium", "officers", "code", "paintings"])
    if kind == "podium":
        n, k = random.randint(6, 12), 3
        q = f"{n} runners race. In how many ways can gold, silver and bronze be awarded?"
    elif kind == "officers":
        n = random.randint(6, 15)
        k = random.choice([2, 3])
        roles = "a president and a vice president" if k == 2 else "a president, a vice president and a treasurer"
        q = f"A club of {n} people elects {roles}. No one can hold two jobs. How many outcomes are possible?"
    elif kind == "code":
        n, k = 10, random.randint(3, 4)
        q = f"How many {k}-digit codes can be made if no digit is used more than once? (0 can come first.)"
    else:
        n, k = random.randint(6, 10), random.randint(2, 4)
        q = f"You own {n} different paintings. In how many ways can you hang {k} of them in a row on a wall?"
    answer = math.perm(n, k)
    why = (f"Order matters (different positions or roles) but nothing repeats: {chain(n, k)} → "
           f"P({n}, {k}) = {n}!/{n - k}! = {answer}.")
    return q, answer, why, DECIDE


def combination():
    kind = random.choice(["committee", "pizza", "cards", "exam", "handshakes"])
    if kind == "committee":
        n, k = random.randint(6, 15), random.randint(2, 5)
        q = f"How many ways can a {k}-person committee be chosen from {n} people?"
    elif kind == "pizza":
        n, k = random.randint(6, 12), random.randint(2, 4)
        q = f"A pizza place offers {n} toppings. How many different pizzas have exactly {k} different toppings?"
    elif kind == "cards":
        n, k = 52, random.randint(2, 5)
        q = f"How many different {k}-card hands can be dealt from a standard 52-card deck?"
    elif kind == "exam":
        n = random.randint(8, 12)
        k = random.randint(3, n - 3)
        q = f"An exam has {n} questions and you must answer any {k} of them. How many ways can you choose which to answer?"
    else:
        n, k = random.randint(5, 20), 2
        q = f"{n} people each shake hands with everyone else exactly once. How many handshakes happen?"
    answer = math.comb(n, k)
    why = (f"Order doesn't matter (it's a group, not a lineup) and nothing repeats → "
           f"C({n}, {k}) = {n}!/({k}!·{n - k}!) = ({chain(n, k)})/{k}! = {answer}.")
    return q, answer, why, DECIDE


def stars_and_bars():
    n, k = random.randint(3, 6), random.randint(3, 6)
    q = random.choice([
        f"An ice cream shop has {n} flavors. How many different cups of {k} scoops are there? "
        "(Flavors can repeat, and the order of the scoops doesn't matter.)",
        f"In how many ways can {k} identical candies be handed out to {n} kids? (Some kids can get none.)",
        f"A bakery sells {n} kinds of donuts. How many different boxes of {k} donuts can you buy? "
        "(You can pick the same kind more than once.)",
    ])
    answer = math.comb(n + k - 1, k)
    why = (f"Order doesn't matter but repeats are allowed → stars and bars: line up {k} stars (the items) "
           f"and {n - 1} bars (dividers between the {n} types), then choose where the stars go → "
           f"C({n + k - 1}, {k}) = {answer}.")
    return q, answer, why, DECIDE


# ---------- other common patterns ----------

def multiplication_principle():
    kind = random.choice(["outfit", "meal", "route"])
    if kind == "outfit":
        counts = [random.randint(2, 8) for _ in range(3)]
        q = (f"You have {counts[0]} shirts, {counts[1]} pairs of pants and {counts[2]} pairs of shoes. "
             "How many different outfits (one of each) can you make?")
    elif kind == "meal":
        counts = [random.randint(2, 6) for _ in range(3)]
        q = (f"A menu has {counts[0]} starters, {counts[1]} mains and {counts[2]} desserts. "
             "How many different three-course meals are there?")
    else:
        counts = [random.randint(2, 6) for _ in range(2)]
        q = (f"There are {counts[0]} roads from town A to town B and {counts[1]} roads from B to C. "
             "How many different routes go from A to C through B?")
    answer = math.prod(counts)
    why = (f"Each choice is independent, so multiply the options (the multiplication principle): "
           f"{'·'.join(map(str, counts))} = {answer}.")
    return q, answer, why, "Make one choice at a time and multiply the number of options for each choice."


def subsets():
    n = random.randint(3, 10)
    q = random.choice([
        f"A pizza place offers {n} toppings. How many different pizzas are possible if you can choose "
        "any number of toppings, including none?",
        f"How many subsets does a set with {n} elements have (including the empty set)?",
        f"A panel has {n} light switches, each on or off. How many different settings are there?",
    ])
    answer = 2**n
    why = f"Each item is independently in or out: 2 choices for each of the {n} items → 2^{n} = {answer}."
    return q, answer, why, "For each item, how many choices are there? Then use the multiplication principle."


WORDS = ["BANANA", "LETTER", "APPLE", "COFFEE", "BALLOON", "TOMATO", "PEPPER", "SUCCESS", "STATISTICS",
         "MISSISSIPPI", "LEVEL", "ALGEBRA", "CALCULUS", "MATRIX", "VECTOR", "PIZZA", "BOOKKEEPER"]


def anagrams():
    word = random.choice(WORDS)
    repeats = {letter: count for letter, count in Counter(word).items() if count > 1}
    answer = math.factorial(len(word))
    for count in repeats.values():
        answer //= math.factorial(count)
    q = f"How many different arrangements of the letters in {word} are there?"
    if repeats:
        listed = ", ".join(f"{letter} x{count}" for letter, count in repeats.items())
        divide = "·".join(f"{count}!" for count in repeats.values())
        why = (f"{len(word)} letters can be arranged in {len(word)}! ways, but swapping identical letters "
               f"doesn't make a new word ({listed}), so divide by each repeat count factorial → "
               f"{len(word)}!/({divide}) = {answer}.")
    else:
        why = f"All {len(word)} letters are different, so it's just {len(word)}! = {answer}."
    return q, answer, why, ("Count as if every letter were different, then fix the overcounting: "
                            "how many times did you count each word with repeated letters?")


def circular():
    n = random.randint(4, 8)
    q = f"In how many ways can {n} people sit around a round table? (Rotating everyone counts as the same seating.)"
    answer = math.factorial(n - 1)
    why = (f"Fix one person's seat to remove the rotations, then arrange the other {n - 1} in order → "
           f"({n}-1)! = {n - 1}! = {answer}.")
    return q, answer, why, "Rotations are the same seating. What if one person's seat was fixed first?"


def together_or_apart():
    n = random.randint(4, 8)
    together = 2 * math.factorial(n - 1)
    if random.random() < 0.5:
        q = f"In how many ways can {n} people stand in a line if Alex and Sam insist on standing next to each other?"
        why = (f"Glue Alex and Sam into one block: arrange {n - 1} units in {n - 1}! ways, times 2 for the "
               f"order inside the block → 2·{n - 1}! = {together}.")
        return q, together, why, "Treat the pair as a single unit, then remember the pair can swap places."
    answer = math.factorial(n) - together
    q = f"In how many ways can {n} people stand in a line if Alex and Sam refuse to stand next to each other?"
    why = (f"Count the opposite and subtract: all lineups {n}! = {math.factorial(n)}, minus the ones where they "
           f"are together 2·{n - 1}! = {together} → {answer}.")
    return q, answer, why, "It's easier to count when they ARE together, then subtract that from the total."


def committee_mix():
    a, b = random.randint(4, 9), random.randint(4, 9)
    if random.random() < 0.5:
        i, j = random.randint(1, 3), random.randint(1, 3)
        answer = math.comb(a, i) * math.comb(b, j)
        q = (f"A club has {a} juniors and {b} seniors. In how many ways can a committee of "
             f"{i} juniors and {j} seniors be chosen?")
        why = (f"Choose the juniors and the seniors separately (order doesn't matter in either), then multiply: "
               f"C({a}, {i})·C({b}, {j}) = {math.comb(a, i)}·{math.comb(b, j)} = {answer}.")
        return q, answer, why, "Split it into two separate choices, count each one, then multiply."
    k = random.randint(2, 4)
    answer = math.comb(a + b, k) - math.comb(a, k)
    q = f"A club has {a} juniors and {b} seniors. How many {k}-person committees include at least one senior?"
    why = (f"Complement: all committees C({a + b}, {k}) = {math.comb(a + b, k)}, minus the ones with no seniors "
           f"C({a}, {k}) = {math.comb(a, k)} → {answer}.")
    return q, answer, why, "'At least one' is usually easiest as: total minus the ones with none."


def grid_paths():
    a, b = random.randint(2, 6), random.randint(2, 6)
    answer = math.comb(a + b, a)
    q = f"On a grid, how many shortest paths go from (0, 0) to ({a}, {b}) moving only right or up?"
    why = (f"Every path is {a} R's and {b} U's in some order. Choose which {a} of the {a + b} moves are R's → "
           f"C({a + b}, {a}) = {answer}.")
    return q, answer, why, "Write a path as a string of R's (right) and U's (up). How many such strings are there?"


def no_leading_zero():
    k = random.randint(3, 4)
    if random.random() < 0.5:
        answer = 9 * 10**(k - 1)
        q = f"How many {k}-digit numbers are there? (The first digit can't be 0.)"
        why = f"First digit: 9 choices (1-9). Each other digit: 10 choices → 9·10^{k - 1} = {answer}."
    else:
        answer = 9 * math.perm(9, k - 1)
        q = f"How many {k}-digit numbers have no repeated digits? (The first digit can't be 0.)"
        why = (f"First digit: 9 choices (1-9). Then 9 digits are left (0 is back in), then 8, ... → "
               f"9·{chain(9, k - 1)} = {answer}.")
    return q, answer, why, "Fill the digits one at a time, starting with the restricted first digit."


QUESTION_TYPES = [
    # the four core cases come up twice as often
    with_repetition, with_repetition, full_permutation, full_permutation,
    partial_permutation, partial_permutation, combination, combination,
    stars_and_bars, multiplication_principle, subsets, anagrams, circular,
    together_or_apart, committee_mix, grid_paths, no_leading_zero,
]


# ---------- answers ----------

def perm(n, k):
    return sp.factorial(n) / sp.factorial(n - k)


NAMES = {"C": sp.binomial, "P": perm, "choose": sp.binomial}
TRANSFORMS = standard_transformations + (factorial_notation, convert_xor, implicit_multiplication)


def parse_count(text):
    """Accepts 120, 10!/(3!7!), C(10,3), P(8,3), 26^3*10^3, 2·5!, 17,576 ..."""
    text = text.split("=")[-1].strip().replace("·", "*").replace("×", "*")
    text = re.sub(r"(?<=[\d)!])\s*x\s*(?=[\d(])", "*", text)   # 26^3 x 10^3
    if "(" not in text:
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)        # 17,576,000
    value = parse_expr(text, local_dict=NAMES, transformations=TRANSFORMS)
    if not value.is_number:
        raise ValueError("not a number")
    return value


def combinatorics_question():
    question, answer, why, hint = random.choice(QUESTION_TYPES)()

    def grade(response):
        try:
            value = parse_count(response)
        except Exception:
            return RETRY, "Couldn't read that, try again (e.g. 120, 10!/(3!7!), C(10,3), P(8,3), 26^3·10^3)."
        if sp.simplify(value - answer) == 0:
            return CORRECT, f"Correct! {why}"
        return INCORRECT, f"Incorrect ({answer}). {why}"

    return Question(f"{question}\n= ?: ", grade, hint)


def combinatorics():
    ask_in_terminal(combinatorics_question())
