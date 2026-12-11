"""Trigonometry: right triangles (SOH CAH TOA), exact values on the unit circle, and the harder ones that
need an identity or a law: law of cosines/sines distances, sum and double angle formulas, triangle areas.
Angles are in degrees."""
import math
import random

import sympy as sp

from numeric import grade_number, pretty
from question import Question, ask_in_terminal

SOHCAHTOA = ("SOH CAH TOA:\n"
             "sin θ = opposite/hypotenuse\n"
             "cos θ = adjacent/hypotenuse\n"
             "tan θ = opposite/adjacent")
LAW_OF_COSINES = "Law of cosines: c² = a² + b² − 2ab·cos C, where C is the angle between sides a and b."
LAW_OF_SINES = "Law of sines: a/sin A = b/sin B = c/sin C (each side over the sine of the angle opposite it)."
ANSWER_FORM = "(exact like 5√3, or to 2 decimals)"


def rad(degrees):
    return math.radians(degrees)


def exact(degrees):
    """Degrees as a sympy angle, so sin/cos give exact values."""
    return sp.pi * sp.Rational(degrees, 180)


def fmt(x):
    return f"{x:g}"


# ---------- SOH CAH TOA ----------

def right_triangle_side():
    angle = random.choice([20, 25, 30, 35, 40, 50, 55, 60, 65, 70])
    known = random.choice(["hypotenuse", "adjacent", "opposite"])
    length = random.randint(4, 20)
    want = random.choice([s for s in ("hypotenuse", "adjacent", "opposite") if s != known])
    sides = {known: length}
    if known == "hypotenuse":
        sides["opposite"], sides["adjacent"] = length * math.sin(rad(angle)), length * math.cos(rad(angle))
    elif known == "adjacent":
        sides["opposite"], sides["hypotenuse"] = length * math.tan(rad(angle)), length / math.cos(rad(angle))
    else:
        sides["adjacent"], sides["hypotenuse"] = length / math.tan(rad(angle)), length / math.sin(rad(angle))
    ratio = {("opposite", "hypotenuse"): "sin", ("adjacent", "hypotenuse"): "cos", ("opposite", "adjacent"): "tan"}
    pair = next(p for p in ratio if set(p) == {known, want})
    name = ratio[pair]
    how = (f"{name} {angle}° = {pair[0]}/{pair[1]}, so the {want} is "
           + (f"{length}·{name} {angle}°" if want == pair[0] else f"{length}/{name} {angle}°")
           + f" ≈ {sides[want]:.2f}.")
    names = {"hypotenuse": "the hypotenuse", "adjacent": "the side adjacent to θ", "opposite": "the side opposite θ"}
    return (f"In a right triangle, one angle is θ = {angle}° and {names[known]} is {length}.\n"
            f"How long is {names[want]}? (to 2 decimals)", sides[want], how, SOHCAHTOA)


def right_triangle_angle():
    a, b = random.sample(range(3, 16), 2)
    kind = random.choice(["opposite-adjacent", "opposite-hypotenuse", "adjacent-hypotenuse"])
    if kind == "opposite-adjacent":
        angle = math.degrees(math.atan2(a, b))
        given, how = f"the side opposite θ is {a} and the side adjacent to θ is {b}", f"tan θ = {a}/{b}, so θ = arctan({a}/{b})"
    else:
        hyp = max(a, b) + random.randint(1, 6)
        leg = min(a, b)
        side = "opposite" if kind.startswith("opposite") else "adjacent"
        func = "sin" if side == "opposite" else "cos"
        angle = math.degrees(math.asin(leg / hyp) if func == "sin" else math.acos(leg / hyp))
        given = f"the side {side} θ is {leg} and the hypotenuse is {hyp}".replace("side adjacent θ", "side adjacent to θ")
        how = f"{func} θ = {leg}/{hyp}, so θ = arc{func}({leg}/{hyp})"
    return (f"In a right triangle, {given}.\nθ in degrees = ? (to 2 decimals)", angle,
            f"{how} ≈ {angle:.2f}°.", SOHCAHTOA)


def elevation():
    kind = random.choice(["shadow", "ladder", "kite"])
    if kind == "shadow":
        shadow, angle = random.randint(8, 40), random.choice([25, 30, 35, 40, 50, 55, 60])
        height = shadow * math.tan(rad(angle))
        return (f"A tree casts a shadow {shadow} m long when the sun is {angle}° above the horizon.\n"
                f"How tall is the tree, in m? (to 2 decimals)", height,
                f"tan {angle}° = height/shadow, so the height is {shadow}·tan {angle}° ≈ {height:.2f} m.", SOHCAHTOA)
    if kind == "ladder":
        ladder, angle = random.randint(5, 12), random.choice([55, 60, 65, 70, 75])
        up = ladder * math.sin(rad(angle))
        return (f"A {ladder} m ladder leans against a wall, making a {angle}° angle with the ground.\n"
                f"How high up the wall does it reach, in m? (to 2 decimals)", up,
                f"sin {angle}° = height/ladder, so the height is {ladder}·sin {angle}° ≈ {up:.2f} m.", SOHCAHTOA)
    string, height = random.randint(30, 80), None
    angle = random.choice([30, 35, 40, 45, 50, 60])
    height = string * math.sin(rad(angle))
    return (f"A kite's string is {string} m long and makes a {angle}° angle with the ground.\n"
            f"How high is the kite, in m? (to 2 decimals)", height,
            f"sin {angle}° = height/string, so the height is {string}·sin {angle}° ≈ {height:.2f} m.", SOHCAHTOA)


# ---------- the unit circle ----------

def exact_value():
    angle = random.choice([0, 30, 45, 60, 90, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315, 330])
    func = random.choice(["sin", "cos", "tan"])
    if func == "tan" and angle in (90, 270):
        func = "sin"
    value = sp.simplify({"sin": sp.sin, "cos": sp.cos, "tan": sp.tan}[func](exact(angle)))
    reference = min(angle % 180, 180 - angle % 180)
    quadrant = angle // 90 + 1 if angle % 90 else None
    why = f"{func}({angle}°) = {pretty(value)}"
    if quadrant and reference:
        why += f": reference angle {reference}°, and {func} is {'positive' if value > 0 else 'negative'} in quadrant {quadrant}"
    return (f"{func}({angle}°) = ? (exact)", value, why + ".",
            "Reference angle (to the x-axis), then the sign from the quadrant (All Students Take Calculus: "
            "all, sin, tan, cos positive in quadrants 1-4).\nsin 30° = 1/2, sin 45° = √2/2, sin 60° = √3/2")


# ---------- identities ----------

def sum_angle():
    a, b, op = random.choice([(45, 30, "+"), (60, 45, "+"), (45, 30, "−"), (60, 45, "−"), (90, 15, "+"),
                              (135, 30, "−"), (45, 60, "+")])
    angle = a + b if op == "+" else a - b
    func = random.choice(["sin", "cos", "tan"])
    f = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan}[func]
    value = sp.nsimplify(sp.simplify(f(exact(angle))))
    formula = {"sin": f"sin(a {op} b) = sin a cos b {op} cos a sin b",
               "cos": f"cos(a {op} b) = cos a cos b {'−' if op == '+' else '+'} sin a sin b",
               "tan": f"tan(a {op} b) = (tan a {op} tan b)/(1 {'−' if op == '+' else '+'} tan a tan b)"}[func]
    shown = pretty(value)
    return (f"{func}({angle}°) = ? (exact; write {angle}° = {a}° {op} {b}°)", value,
            f"{formula} with a = {a}°, b = {b}° gives {shown}.", formula)


def double_angle():
    a, b, c = random.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)])
    if random.random() < 0.5:
        a, b = b, a
    quadrant = random.choice([1, 2])
    sin_t = sp.Rational(a, c)
    cos_t = sp.Rational(b, c) * (1 if quadrant == 1 else -1)
    want = random.choice(["sin 2θ", "cos 2θ", "tan 2θ"])
    value = {"sin 2θ": 2 * sin_t * cos_t, "cos 2θ": cos_t**2 - sin_t**2,
             "tan 2θ": 2 * sin_t * cos_t / (cos_t**2 - sin_t**2)}[want]
    where = "0° < θ < 90°" if quadrant == 1 else "90° < θ < 180°"
    why = (f"cos θ = {cos_t} (from sin²θ + cos²θ = 1, {'positive' if quadrant == 1 else 'negative'} for "
           f"{where}). ")
    why += {"sin 2θ": f"sin 2θ = 2 sin θ cos θ = {value}.", "cos 2θ": f"cos 2θ = cos²θ − sin²θ = {value}.",
            "tan 2θ": f"tan 2θ = sin 2θ / cos 2θ = {value}."}[want]
    return (f"sin θ = {a}/{c},  {where}\n{want} = ? (exact)", value, why,
            "First cos θ from sin²θ + cos²θ = 1 (its sign from the quadrant).\n"
            "sin 2θ = 2 sin θ cos θ\ncos 2θ = cos²θ − sin²θ")


# ---------- the laws of cosines and sines ----------

def law_of_cosines_distance():
    kind = random.choice(["hikers", "boat", "lake"])
    a, b = random.randint(3, 15), random.randint(3, 15)
    if kind == "boat":
        turn = random.choice([30, 40, 50, 60, 70, 80])
        angle = 180 - turn
        prompt = (f"A boat sails {a} km due east, then turns {turn}° to the north and sails {b} km.\n"
                  f"How far is it from where it started, in km? (to 2 decimals)")
        extra = f"The angle between the two legs is 180° − {turn}° = {angle}°. "
    elif kind == "lake":
        angle = random.choice([50, 65, 70, 80, 95, 110, 120])
        prompt = (f"To measure across a lake, a surveyor stands at a point {a} m from one end and {b} m from the "
                  f"other, with a {angle}° angle between the two sight lines.\n"
                  f"How wide is the lake, in m? (to 2 decimals)")
        extra = ""
    else:
        angle = random.choice([35, 45, 60, 75, 100, 120, 135])
        prompt = (f"Two hikers leave camp along straight paths {angle}° apart. One walks {a} km, the other {b} km.\n"
                  f"How far apart are they, in km? (to 2 decimals)")
        extra = ""
    distance = math.sqrt(a * a + b * b - 2 * a * b * math.cos(rad(angle)))
    return (prompt, distance,
            f"{extra}c² = {a}² + {b}² − 2·{a}·{b}·cos {angle}°, so c ≈ {distance:.2f}.", LAW_OF_COSINES)


def law_of_cosines_angle():
    while True:
        a, b, c = sorted(random.sample(range(3, 16), 3))
        if a + b > c:
            break
    angle = math.degrees(math.acos((a * a + b * b - c * c) / (2 * a * b)))
    return (f"A triangle has sides {a}, {b} and {c}.\nThe largest angle, in degrees = ? (to 2 decimals)", angle,
            f"The largest angle is opposite the longest side: cos C = ({a}² + {b}² − {c}²)/(2·{a}·{b}), "
            f"so C ≈ {angle:.2f}°.", LAW_OF_COSINES + "\nSolve it for cos C.")


def law_of_sines_side():
    A, B = random.sample([30, 35, 40, 45, 50, 60, 70, 75], 2)
    if A + B >= 170:
        B = 180 - A - 40
    a = random.randint(5, 20)
    b = a * math.sin(rad(B)) / math.sin(rad(A))
    return (f"In triangle ABC, angle A = {A}°, angle B = {B}°, and the side opposite A is a = {a}.\n"
            f"The side opposite B, b = ? (to 2 decimals)", b,
            f"b/sin {B}° = {a}/sin {A}°, so b = {a}·sin {B}°/sin {A}° ≈ {b:.2f}.", LAW_OF_SINES)


def triangle_area():
    a, b = random.randint(4, 15), random.randint(4, 15)
    angle = random.choice([30, 45, 60, 90, 120, 135, 150])
    area = sp.Rational(a * b, 2) * sp.sin(exact(angle))
    return (f"Two sides of a triangle are {a} and {b}, with a {angle}° angle between them.\nArea = ? {ANSWER_FORM}",
            sp.nsimplify(area), f"½ab·sin C = ½·{a}·{b}·sin {angle}° = {pretty(sp.nsimplify(area))}.",
            "Area = ½ab·sin C, where C is the angle between sides a and b.")


def bearing_distance():
    """Two legs at a right angle, then the bearing back: Pythagoras plus arctan."""
    east, north = random.randint(3, 12), random.randint(3, 12)
    distance = math.hypot(east, north)
    if random.random() < 0.5:
        return (f"A drone flies {east} km east and then {north} km north.\n"
                f"How far is it from its start, in km? (to 2 decimals)", distance,
                f"The legs are at a right angle: √({east}² + {north}²) ≈ {distance:.2f} km.",
                "The two legs make a right triangle.")
    angle = math.degrees(math.atan2(north, east))
    return (f"A drone flies {east} km east and then {north} km north.\n"
            f"Its direction from the start, in degrees north of east = ? (to 2 decimals)", angle,
            f"tan θ = {north}/{east}, so θ ≈ {angle:.2f}°.", SOHCAHTOA)


QUESTION_TYPES = [
    right_triangle_side, right_triangle_side, right_triangle_angle, elevation, exact_value, exact_value,
    bearing_distance,
    sum_angle, double_angle, law_of_cosines_distance, law_of_cosines_distance, law_of_cosines_angle,
    law_of_sines_side, triangle_area,
]


def trigonometry_question():
    prompt, answer, why, hint = random.choice(QUESTION_TYPES)()

    def grade(response):
        return grade_number(response, answer, why)

    return Question(f"{prompt}: ", grade, hint)


def trigonometry():
    ask_in_terminal(trigonometry_question())
