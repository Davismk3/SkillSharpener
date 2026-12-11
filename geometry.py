"""Geometry: areas, perimeters, volumes and surface areas of common shapes, and of irregular shapes built from
them (add the pieces, or subtract the hole). Answers can be exact (48 + 8π) or decimals."""
import random

import sympy as sp

from numeric import grade_number, pretty
from question import Question, ask_in_terminal

pi = sp.pi
ANSWER_FORM = "(exact like 48 + 8π, or to 2 decimals)"
AREAS = ("rectangle: length·width\ntriangle: ½·base·height\ncircle: πr²\ntrapezoid: ½(a + b)·height\n"
         "parallelogram: base·height\nsector: (angle/360°)·πr²")
VOLUMES = ("box: length·width·height\ncylinder: πr²h\ncone: ⅓πr²h\nsphere: 4/3·πr³\n"
           "pyramid: ⅓·base area·height\nhemisphere: 2/3·πr³")
SURFACES = "box: 2(lw + lh + wh)\ncylinder (closed): 2πr² + 2πrh\nsphere: 4πr²"


def ask(prompt, unit, kind, label=None):
    """The question line: "Area, in cm² = ? (exact ...)"."""
    power = {"area": "²", "surface area": "²", "volume": "³"}[kind]
    return f"{prompt}\n{label or kind.capitalize()}, in {unit}{power} = ? {ANSWER_FORM}"


def article(n):
    """"an 8", "an 11", "a 9"."""
    return "an" if str(n).startswith("8") or n in (11, 18) else "a"


def unit():
    return random.choice(["cm", "m", "ft"])


# ---------- common shapes ----------

def basic_area():
    u = unit()
    shape = random.choice(["rectangle", "triangle", "circle", "circle diameter", "trapezoid", "parallelogram",
                           "sector"])
    if shape == "rectangle":
        l, w = random.randint(3, 20), random.randint(2, 15)
        return ask(f"A rectangle is {l} {u} long and {w} {u} wide.", u, "area"), sp.Integer(l * w), \
            f"Length times width: {l}·{w} = {l * w}.", AREAS
    if shape == "triangle":
        b, h = random.randint(3, 20), random.randint(2, 15)
        return ask(f"A triangle has a base of {b} {u} and a height of {h} {u}.", u, "area"), \
            sp.Rational(b * h, 2), f"Half the base times the height: ½·{b}·{h} = {sp.Rational(b * h, 2)}.", AREAS
    if shape.startswith("circle"):
        r = random.randint(2, 12)
        given = f"a diameter of {2 * r} {u}" if shape.endswith("diameter") else f"a radius of {r} {u}"
        return ask(f"A circle has {given}.", u, "area"), r * r * pi, \
            f"πr² = π·{r}² = {pretty(r * r * pi)}." + (" (The radius is half the diameter.)"
                                                                 if shape.endswith("diameter") else ""), AREAS
    if shape == "trapezoid":
        a, b, h = random.randint(3, 10), random.randint(11, 20), random.randint(2, 12)
        area = sp.Rational((a + b) * h, 2)
        return ask(f"A trapezoid has parallel sides of {a} {u} and {b} {u}, {h} {u} apart.", u, "area"), area, \
            f"The average of the parallel sides times the height: ½({a} + {b})·{h} = {area}.", AREAS
    if shape == "parallelogram":
        b, h = random.randint(4, 20), random.randint(2, 10)
        slant = h + random.randint(1, 5)
        return ask(f"A parallelogram has a base of {b} {u}, slanted sides of {slant} {u}, and a height of {h} {u}.",
                   u, "area"), sp.Integer(b * h), \
            f"Base times height: {b}·{h} = {b * h} (the slanted side isn't the height).", AREAS
    r, angle = random.randint(2, 12), random.choice([30, 45, 60, 90, 120, 135, 150, 270])
    area = sp.Rational(angle, 360) * pi * r * r
    return ask(f"A sector (pizza slice) of a circle has a radius of {r} {u} and an angle of {angle}°.", u, "area"), \
        area, f"The sector is {angle}/360 of the circle: ({angle}/360)·π·{r}² = {pretty(area)}.", AREAS


def circumference():
    u, r = unit(), random.randint(2, 15)
    if random.random() < 0.5:
        return (f"A circular garden has a radius of {r} {u}.\nThe distance around it, in {u} = ? {ANSWER_FORM}",
                2 * pi * r, f"Circumference = 2πr = {pretty(2 * pi * r)}.", "Circumference = 2πr = πd")
    r = random.randint(2, 10)
    perimeter = pi * r + 2 * r
    return (f"A semicircular window has a straight edge of {2 * r} {u}.\nIts perimeter (curve plus straight edge), "
            f"in {u} = ? {ANSWER_FORM}", perimeter,
            f"Half the circumference plus the diameter: πr + 2r = {pretty(perimeter)}.",
            "A full circle's circumference is 2πr; the semicircle has half of it, plus its straight edge.")


def basic_volume():
    u = unit()
    shape = random.choice(["box", "cube", "cylinder", "cone", "sphere", "pyramid", "hemisphere"])
    if shape == "box":
        l, w, h = random.randint(2, 12), random.randint(2, 10), random.randint(2, 10)
        return ask(f"A box is {l} {u} long, {w} {u} wide and {h} {u} tall.", u, "volume"), sp.Integer(l * w * h), \
            f"Length times width times height: {l}·{w}·{h} = {l * w * h}.", VOLUMES
    if shape == "cube":
        s = random.randint(2, 12)
        return ask(f"A cube has edges of {s} {u}.", u, "volume"), sp.Integer(s ** 3), \
            f"The edge cubed: {s}³ = {s ** 3}.", VOLUMES
    r, h = random.randint(2, 10), random.randint(3, 15)
    if shape == "cylinder":
        v = pi * r * r * h
        return ask(f"A cylinder has a radius of {r} {u} and a height of {h} {u}.", u, "volume"), v, \
            f"πr²h = π·{r}²·{h} = {pretty(v)}.", VOLUMES
    if shape == "cone":
        v = pi * r * r * h / 3
        return ask(f"A cone has a radius of {r} {u} and a height of {h} {u}.", u, "volume"), v, \
            f"A third of the cylinder: ⅓πr²h = ⅓·π·{r}²·{h} = {pretty(v)}.", VOLUMES
    if shape == "sphere":
        v = sp.Rational(4, 3) * pi * r ** 3
        return ask(f"A ball has a radius of {r} {u}.", u, "volume"), v, \
            f"4/3·πr³ = 4/3·π·{r}³ = {pretty(v)}.", VOLUMES
    if shape == "hemisphere":
        v = sp.Rational(2, 3) * pi * r ** 3
        return ask(f"A bowl is a hemisphere (half a ball) with a radius of {r} {u}.", u, "volume"), v, \
            f"Half a sphere: 2/3·πr³ = 2/3·π·{r}³ = {pretty(v)}.", VOLUMES
    s = random.randint(2, 12)
    v = sp.Rational(s * s * h, 3)
    return ask(f"A pyramid has a square base {s} {u} on a side and a height of {h} {u}.", u, "volume"), v, \
        f"A third of base area times height: ⅓·{s}²·{h} = {v}.", VOLUMES


def surface_area():
    u = unit()
    shape = random.choice(["box", "cylinder", "sphere"])
    if shape == "box":
        l, w, h = random.randint(2, 12), random.randint(2, 10), random.randint(2, 10)
        a = 2 * (l * w + l * h + w * h)
        return ask(f"A closed box is {l} {u} long, {w} {u} wide and {h} {u} tall.", u, "surface area"), \
            sp.Integer(a), f"Six faces in three pairs: 2({l}·{w} + {l}·{h} + {w}·{h}) = {a}.", SURFACES
    r = random.randint(2, 10)
    if shape == "sphere":
        a = 4 * pi * r * r
        return ask(f"A ball has a radius of {r} {u}.", u, "surface area"), a, f"4πr² = {pretty(a)}.", SURFACES
    h = random.randint(3, 15)
    a = 2 * pi * r * r + 2 * pi * r * h
    return ask(f"A closed can (cylinder) has a radius of {r} {u} and a height of {h} {u}.", u, "surface area"), a, \
        f"Two circles plus the side, which unrolls into a 2πr by h rectangle: 2πr² + 2πrh = {pretty(a)}.", SURFACES


# ---------- irregular shapes: pieces added together, or a hole taken out ----------

def composite_area():
    u = unit()
    shape = random.choice(["L", "window", "track", "hole", "ring", "house", "frame"])
    if shape == "L":
        W, H = random.randint(8, 20), random.randint(8, 20)
        w, h = random.randint(2, W - 3), random.randint(2, H - 3)
        a = W * H - w * h
        return ask(f"An L-shaped room is {article(W)} {W} {u} by {H} {u} rectangle with {article(w)} {w} {u} by {h} {u} rectangle "
                   f"missing from one corner.", u, "area"), sp.Integer(a), \
            f"The whole rectangle minus the missing corner: {W}·{H} − {w}·{h} = {a}.", \
            "Find the area of the full rectangle, then subtract the missing piece (or split the L into two rectangles)."
    if shape == "window":
        w, h = 2 * random.randint(1, 6), random.randint(3, 12)
        a = w * h + pi * (w // 2) ** 2 / 2
        return ask(f"A window is {article(w)} {w} {u} wide, {h} {u} tall rectangle with a semicircle on top "
                   f"(the semicircle spans the width).", u, "area"), a, \
            f"Rectangle plus half a circle of radius {w // 2}: {w}·{h} + ½π·{w // 2}² = {pretty(a)}.", \
            "Rectangle + semicircle. The semicircle's diameter is the window's width."
    if shape == "track":
        r, L = random.randint(2, 10), random.randint(10, 40)
        a = L * 2 * r + pi * r * r
        return ask(f"A running track's field is {article(L)} {L} {u} by {2 * r} {u} rectangle with a semicircle on each "
                   f"{2 * r} {u} end.", u, "area"), a, \
            f"The two semicircles make one circle of radius {r}: {L}·{2 * r} + π·{r}² = {pretty(a)}.", \
            "Two semicircles with the same diameter make one whole circle."
    if shape == "hole":
        s = random.randint(6, 20)
        r = random.randint(1, s // 2 - 1)
        a = s * s - pi * r * r
        return ask(f"A square tile {s} {u} on a side has a circular hole of radius {r} {u} cut out of it.", u,
                   "area"), a, f"Square minus the circle: {s}² − π·{r}² = {pretty(a)}.", \
            "The area that's left = the whole shape − the hole."
    if shape == "ring":
        R = random.randint(4, 15)
        r = random.randint(1, R - 1)
        a = pi * (R * R - r * r)
        return ask(f"A washer is a ring with an outer radius of {R} {u} and an inner radius of {r} {u}.", u, "area"), \
            a, f"Big circle minus small circle: π·{R}² − π·{r}² = {pretty(a)}.", "Outer circle − inner circle."
    if shape == "house":
        w, h, t = random.randint(4, 16), random.randint(4, 12), random.randint(2, 8)
        a = sp.Integer(w * h) + sp.Rational(w * t, 2)
        return ask(f"The front of a house is {article(w)} {w} {u} wide, {h} {u} tall rectangle with a triangular roof on top: "
                   f"the roof's peak is {t} {u} above the top of the walls.", u, "area"), a, \
            f"Rectangle plus triangle: {w}·{h} + ½·{w}·{t} = {a}.", "Rectangle + triangle (base = the width)."
    W, H, border = random.randint(8, 20), random.randint(8, 20), random.randint(1, 3)
    a = (W + 2 * border) * (H + 2 * border) - W * H
    return ask(f"{article(W).capitalize()} {W} {u} by {H} {u} picture has a frame {border} {u} wide all the way around it.", u, "area",
               "The frame's area (not the picture)"), \
        sp.Integer(a), f"The outer rectangle is {W + 2 * border} by {H + 2 * border}: " \
                       f"{W + 2 * border}·{H + 2 * border} − {W}·{H} = {a}.", \
        "The frame adds its width on both sides, so the outside is 2 widths longer each way. Outside − picture."


def composite_volume():
    u = unit()
    shape = random.choice(["silo", "ice cream", "rocket", "drilled", "pipe", "capsule"])
    r, h = random.randint(2, 8), random.randint(4, 20)
    if shape == "silo":
        v = pi * r * r * h + sp.Rational(2, 3) * pi * r ** 3
        return ask(f"A grain silo is a cylinder {h} {u} tall with a radius of {r} {u}, topped with a hemisphere "
                   f"(dome) of the same radius.", u, "volume"), v, \
            f"Cylinder + hemisphere: π·{r}²·{h} + 2/3·π·{r}³ = {pretty(v)}.", VOLUMES
    if shape == "ice cream":
        v = pi * r * r * h / 3 + sp.Rational(2, 3) * pi * r ** 3
        return ask(f"An ice cream cone is a cone {h} {u} tall with a radius of {r} {u}, filled with ice cream and "
                   f"topped with a hemisphere of ice cream of the same radius.", u, "volume"), v, \
            f"Cone + hemisphere: ⅓π·{r}²·{h} + 2/3·π·{r}³ = {pretty(v)}.", VOLUMES
    if shape == "rocket":
        t = random.randint(2, 10)
        v = pi * r * r * h + pi * r * r * t / 3
        return ask(f"A toy rocket is a cylinder {h} {u} long with a radius of {r} {u}, with a cone {t} {u} tall "
                   f"on top.", u, "volume"), v, f"Cylinder + cone: π·{r}²·{h} + ⅓π·{r}²·{t} = {pretty(v)}.", VOLUMES
    if shape == "drilled":
        s = random.randint(6, 14)
        r = random.randint(1, s // 2 - 1)
        v = s ** 3 - pi * r * r * s
        return ask(f"{article(s).capitalize()} {s} {u} cube has a hole of radius {r} {u} drilled straight through it, face to face.", u,
                   "volume"), v, f"Cube minus a cylinder {s} long: {s}³ − π·{r}²·{s} = {pretty(v)}.", \
            "What's left = the cube − the cylinder that was drilled out (its height is the cube's edge)."
    if shape == "pipe":
        R = r + random.randint(1, 3)
        v = pi * (R * R - r * r) * h
        return ask(f"A pipe is {h} {u} long, with an outer radius of {R} {u} and an inner radius of {r} {u}.", u,
                   "volume", "The volume of the pipe's material"), v, \
            f"Outer cylinder − inner cylinder: π({R}² − {r}²)·{h} = {pretty(v)}.", \
            "The material is the outer cylinder minus the hollow inside."
    v = pi * r * r * h + sp.Rational(4, 3) * pi * r ** 3
    return ask(f"A capsule is a cylinder {h} {u} long with a radius of {r} {u}, with a hemisphere on each end.", u,
               "volume"), v, f"The two hemispheres make one ball: π·{r}²·{h} + 4/3·π·{r}³ = {pretty(v)}.", \
        "Two hemispheres make a whole sphere."


QUESTION_TYPES = [basic_area, basic_area, circumference, basic_volume, basic_volume, surface_area,
                  composite_area, composite_area, composite_area, composite_volume, composite_volume]


def geometry_question():
    prompt, answer, why, hint = random.choice(QUESTION_TYPES)()

    def grade(response):
        return grade_number(response, answer, why)

    return Question(f"{prompt}: ", grade, hint)


def geometry():
    ask_in_terminal(geometry_question())
