"""Physics: unit conversions. SI prefixes (pico to tera), time, speed, and areas/volumes with prefixed units.

Answers are numbers: plain decimals, 4.7e-6, 4.7*10^-6 or 4.7 × 10^-6 all work, and a unit typed after the number
is ignored. Within 0.5% counts (so 3 significant figures is enough)."""
import random
import re
from decimal import Decimal

import numeric
from question import CORRECT, INCORRECT, RETRY, Question

# prefix: (symbol, power of ten)
PREFIXES = {"pico": ("p", -12), "nano": ("n", -9), "micro": ("μ", -6), "milli": ("m", -3), "centi": ("c", -2),
            "": ("", 0), "kilo": ("k", 3), "mega": ("M", 6), "giga": ("G", 9), "tera": ("T", 12)}
# unit: (symbol, plural name, prefixes that are actually used with it)
UNITS = {
    "meter": ("m", "meters", ["pico", "nano", "micro", "milli", "centi", "", "kilo"]),
    "watt": ("W", "watts", ["micro", "milli", "", "kilo", "mega", "giga", "tera"]),
    "gram": ("g", "grams", ["pico", "nano", "micro", "milli", "", "kilo"]),
    "joule": ("J", "joules", ["nano", "micro", "milli", "", "kilo", "mega", "giga", "tera"]),
    "second": ("s", "seconds", ["pico", "nano", "micro", "milli", ""]),
    "hertz": ("Hz", "hertz", ["", "kilo", "mega", "giga", "tera"]),
    "volt": ("V", "volts", ["micro", "milli", "", "kilo", "mega"]),
    "ampere": ("A", "amperes", ["pico", "nano", "micro", "milli", ""]),
    "pascal": ("Pa", "pascals", ["", "kilo", "mega", "giga"]),
    "farad": ("F", "farads", ["pico", "nano", "micro", "milli", ""]),
}
# time unit: (seconds in one, plural name)
TIMES = {"second": (1, "seconds"), "minute": (60, "minutes"), "hour": (3600, "hours"), "day": (86400, "days"),
         "week": (604800, "weeks")}
SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
FROM_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def power(n):
    return "10" + str(n).translate(SUPERSCRIPT)


def show(value):
    """A Decimal as people write it: 0.0047 or 250000 in the everyday range, 4.7 × 10⁻⁹ outside it."""
    value = value.normalize()
    if value == 0:
        return "0"
    if Decimal("0.001") <= abs(value) < Decimal(10) ** 7:
        return f"{value:f}"
    exponent = value.adjusted()
    mantissa = (value / Decimal(10) ** exponent).normalize()
    return f"{mantissa:f} × {power(exponent)}"


def read_number(text):
    """"4.7 × 10^-6 μW" -> 4.7e-6 (a float). Raises ValueError if it isn't a number."""
    text = text.strip().replace("−", "-")
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m.group().translate(FROM_SUPERSCRIPT), text)  # 10⁻⁶
    text = re.sub(r"(?<=[\d.])\s*[x×·*]\s*10\s*(\^|\*\*)\s*", "*10^", text, flags=re.IGNORECASE)  # 4.7 x 10^-6
    text = re.sub(r"(?<=[\d.)])\s*[^\d\s.)^*+\-/()][^\d]*$", "", text)  # the unit after the number
    text = re.sub(r"(?<=\d)\s*\^\s*\(?\s*(-?\d+)\s*\)?", r"^(\1)", text)  # 10^-6 -> 10^(-6)
    return float(numeric.parse_number(text))


def grade(answer, why):
    def check(response):
        try:
            got = read_number(response)
        except Exception:
            return RETRY, "Couldn't read that as a number, try again (like 0.0047, 4.7e-3 or 4.7 × 10^-3)."
        want = float(answer)
        if abs(got - want) <= 0.005 * abs(want):
            return CORRECT, f"Correct! {why}"
        return INCORRECT, f"Incorrect: the answer is {show(answer)}. {why}"
    return check


def nice_value():
    """A starting amount: 1 to 999, sometimes with a decimal (4.7, 25, 380)."""
    whole = random.choice([random.randint(1, 9), random.randint(10, 99), random.randint(100, 999)])
    if random.random() < 0.4:
        return Decimal(whole) / 10
    return Decimal(whole)


def prefix_question():
    unit = random.choice(list(UNITS))
    symbol, plural, allowed = UNITS[unit]
    start, end = random.sample(allowed, 2)
    (s1, p1), (s2, p2) = PREFIXES[start], PREFIXES[end]
    value = nice_value()
    answer = value * Decimal(10) ** (p1 - p2)
    name = lambda prefix, sym, n=2: f"{prefix}{plural if n != 1 or plural == 'hertz' else unit} ({sym}{symbol})"
    shift = p1 - p2
    facts = [f"1 {s}{symbol} = {power(p)} {symbol}" for s, p in ((s1, p1), (s2, p2)) if p]  # (not 1 W = 10⁰ W)
    why = f"{' and '.join(facts)}, so multiply by {power(shift)}."
    hint = ("Write both prefixes as powers of ten: pico 10⁻¹², nano 10⁻⁹, micro 10⁻⁶, milli 10⁻³, centi 10⁻², "
            "kilo 10³, mega 10⁶, giga 10⁹, tera 10¹². Going to a bigger unit makes the number smaller.")
    return Question(f"Convert {show(value)} {name(start, s1, value)} to {name(end, s2)}.\n{s2}{symbol} = ?: ",
                    grade(answer, why), hint)


def time_question():
    big, small = random.choice([("minute", "second"), ("hour", "second"), ("hour", "minute"), ("day", "hour"),
                                ("day", "minute"), ("day", "second"), ("week", "hour"), ("week", "day")])
    factor = Decimal(TIMES[big][0] // TIMES[small][0])
    if random.random() < 0.6:  # bigger to smaller: multiply
        start, end = big, small
        value = random.choice([Decimal(random.randint(2, 12)), Decimal(random.randint(3, 30)) / 2,
                               Decimal(random.choice([1, 3, 5])) / 4])
        answer = value * factor
        why = f"1 {big} = {show(factor)} {TIMES[small][1]}, so multiply by {show(factor)}."
    else:  # smaller to bigger: divide (picked so it comes out clean)
        start, end = small, big
        answer = random.choice([Decimal(random.randint(2, 12)), Decimal(random.randint(1, 9)) / 2,
                                Decimal(random.choice([1, 3])) / 4])
        value = answer * factor
        why = f"1 {big} = {show(factor)} {TIMES[small][1]}, so divide by {show(factor)}."
    return Question(f"Convert {show(value)} {TIMES[start][1]} to {TIMES[end][1]}.\n{TIMES[end][1]} = ?: ",
                    grade(answer, why), "Multiply when going to a smaller unit, divide when going to a bigger one.")


def speed_question():
    if random.random() < 0.5:
        value = Decimal(random.choice([18, 36, 54, 72, 90, 108, 120, 144]))
        answer = value / Decimal("3.6")
        return Question(f"Convert {show(value)} km/h to m/s.\nm/s = ?: ",
                        grade(answer, "1 km/h = 1000 m / 3600 s, so divide by 3.6."),
                        "1 km = 1000 m and 1 h = 3600 s.")
    value = Decimal(random.choice([5, 10, 15, 20, 25, 30, 40]))
    answer = value * Decimal("3.6")
    return Question(f"Convert {show(value)} m/s to km/h.\nkm/h = ?: ",
                    grade(answer, "1 m/s = 3600 m per hour = 3.6 km/h, so multiply by 3.6."),
                    "In an hour (3600 s) you go 3600 times as far; 1000 m is 1 km.")


def area_volume_question():
    """Prefixes on a squared or cubed unit: the power of ten is squared or cubed too."""
    dim, mark = random.choice([(2, "²"), (3, "³")])
    start, end = random.choice([("centi", ""), ("", "centi"), ("milli", "centi"), ("milli", ""), ("kilo", "")]
                               if dim == 2 else [("centi", ""), ("", "centi"), ("milli", "centi")])
    (s1, p1), (s2, p2) = PREFIXES[start], PREFIXES[end]
    value = nice_value()
    answer = value * Decimal(10) ** (dim * (p1 - p2))
    word = "square" if dim == 2 else "cubic"
    unit = lambda prefix, sym: f"{word} {prefix}meters ({sym}m{mark})"
    why = (f"1 {s1}m = {power(p1 - p2)} {s2}m, so 1 {s1}m{mark} = ({power(p1 - p2)}){mark} = "
           f"{power(dim * (p1 - p2))} {s2}m{mark}.")
    return Question(f"Convert {show(value)} {unit(start, s1)} to {unit(end, s2)}.\n{s2}m{mark} = ?: ",
                    grade(answer, why), f"Convert the length first, then {'square' if dim == 2 else 'cube'} it.")


def conversions_question():
    return random.choices([prefix_question, time_question, speed_question, area_volume_question],
                          weights=[6, 3, 1, 1])[0]()


if __name__ == "__main__":
    for _ in range(12):
        print(conversions_question().text, end="\n\n")
