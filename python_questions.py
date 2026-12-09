"""Python mode: find the bug, write a few lines (run against tests), what does this print, and general knowledge."""
import random
from collections import Counter

from coding import bug_question, choice_question, output_question, pick, python_code_question, short_question
from rich import code_block
from question import ask_in_terminal

# ---------- find the bug ----------

BUGS = [
    ('''
def add_item(item, items=[]):  @@
    items.append(item)
    return items

print(add_item(1))
print(add_item(2))   # prints [1, 2], not [2]
''', "The default list is created once, when the function is defined, and shared by every call. "
     "Use items=None, then `if items is None: items = []` inside.", "Default arguments are evaluated once."),

    ('''
funcs = []
for i in range(3):
    funcs.append(lambda: i)  @@
print([f() for f in funcs])   # [2, 2, 2], wanted [0, 1, 2]
''', "Closures look up i when they're called (late binding), after the loop finished with i = 2. "
     "Capture the current value: lambda i=i: i.", "When does the lambda read i?"),

    ('''
grid = [[0] * 3] * 3  @@
grid[0][0] = 1
print(grid)   # [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
''', "[[0] * 3] * 3 makes three references to the same inner list. "
     "Use [[0] * 3 for _ in range(3)].", "How many distinct inner lists are there?"),

    ('''
nums = [1, 2, 3, 4, 5, 6]
for n in nums:
    if n % 2 == 0:
        nums.remove(n)  @@
print(nums)
''', "Removing from a list while looping over it skips elements (the indexes shift under the loop). "
     "Build a new list instead: nums = [n for n in nums if n % 2].", "What happens to the loop's position after a remove?"),

    ('''
def average(xs):
    total = 0
    for x in xs:
        total += x
    return total / len(xs)  @@

print(average([]))
''', "len([]) is 0, so this raises ZeroDivisionError. Guard the empty case (return 0 or None, or raise a clear error).",
     "Try the function on the given input."),

    ('''
counts = {}
for word in ["a", "b", "a"]:
    counts[word] += 1  @@
print(counts)
''', "counts[word] doesn't exist the first time, so += raises KeyError. "
     "Use counts[word] = counts.get(word, 0) + 1, or collections.Counter / defaultdict(int).",
     "What's in the dict the first time a word is seen?"),

    ('''
def find(xs, target):
    for i, x in enumerate(xs):
        if x == target:
            return i
        else:
            return -1  @@
''', "The else returns -1 on the very first mismatch, so only xs[0] is ever checked. "
     "Return -1 after the loop finishes.", "How many elements get checked?"),

    ('''
total = 0
def add(n):
    total += n  @@
    return total
add(5)
''', "Assigning to total inside the function makes it local, so total += n reads an unassigned local: "
     "UnboundLocalError. Use `global total` (or better, pass and return the value).", "Which scope does total belong to inside add?"),

    ('''
a = [3, 1, 2]
b = a  @@
b.sort()
print(a)   # wanted a unchanged: [3, 1, 2]
''', "b = a doesn't copy; both names point at the same list, so sorting b sorts a. "
     "Use b = sorted(a) or b = a.copy().", "Assignment copies what?"),

    ('''
x = input("number: ")
if x > 10:  @@
    print("big")
''', "input() returns a str, and comparing str > int raises TypeError. Use x = int(input(...)).",
     "What type does input() return?"),

    ('''
words = ["b", "c", "a"]
words = words.sort()  @@
print(words[0])
''', "list.sort() sorts in place and returns None, so words becomes None. "
     "Call words.sort() on its own line, or use words = sorted(words).", "What does .sort() return?"),

    ('''
def read_lines(path):
    f = open(path)  @@
    lines = f.readlines()
    return lines
''', "The file is never closed (and wouldn't be if readlines raised). "
     "Use `with open(path) as f:` so it's closed automatically.", "What cleans up the file?"),

    ('''
squares = (x * x for x in range(4))  @@
print(sum(squares))   # 14
print(max(squares))   # ValueError
''', "squares is a generator, and sum() already used it up. max() of an empty iterator raises ValueError. "
     "Use a list [x * x for x in range(4)] if you need it twice.", "Can a generator be iterated twice?"),

    ('''
class Counter:
    count = []  @@
    def add(self, x):
        self.count.append(x)

a, b = Counter(), Counter()
a.add(1)
print(b.count)   # [1] ?!
''', "count is a class attribute, so every instance shares the same list. "
     "Create it per instance in __init__: self.count = [].", "Where does count live?"),

    ('''
def is_even(n):
    if n % 2 == 0:
        return True
    elif n % 2 == 1:  @@
        return False

print(is_even(4.5))   # None
''', "4.5 % 2 is 0.5, so neither branch runs and the function returns None. "
     "Use `return n % 2 == 0` (and decide what non-integers should do).", "What if neither condition is true?"),

    ('''
import copy
config = {"layers": [64, 64]}
new = copy.copy(config)  @@
new["layers"].append(32)
print(config["layers"])   # [64, 64, 32] ?!
''', "copy.copy is shallow: new has its own dict but shares the inner list. Use copy.deepcopy(config).",
     "Shallow or deep?"),

    ('''
try:
    value = int("abc")
except:  @@
    value = 0
''', "A bare except catches everything, including KeyboardInterrupt and real bugs. "
     "Catch the specific error: except ValueError:.", "What all does `except:` catch?"),

    ('''
if x == 1 or 2:  @@
    print("one or two")
''', "This parses as (x == 1) or 2, and 2 is always truthy, so the branch always runs. "
     "Use x == 1 or x == 2, or x in (1, 2).", "How does Python group `or` here?"),

    ('''
name = "world"
print("hello {name}")  @@
''', "Missing the f prefix, so it prints the braces literally. Use f\"hello {name}\".",
     "Is that an f-string?"),

    ('''
for i in range(1, len(xs)):  @@
    print(i, xs[i])   # meant to print every element
''', "range(1, len(xs)) starts at index 1, so xs[0] is skipped. Use range(len(xs)), or better enumerate(xs).",
     "What's the first index printed?"),
]


def bug():
    code, why, hint = random.choice(BUGS)
    return bug_question(code, why, hint)


# ---------- write code (run against tests) ----------

def write_reverse_words():
    return python_code_question(
        "Given a string s, set result to s with the order of its words reversed.\n"
        "e.g. s = 'the quick fox' -> result = 'fox quick the'",
        [{"s": "the quick fox"}, {"s": "one"}, {"s": "a b c d"}],
        lambda ns, c: ns.get("result") == " ".join(c["s"].split()[::-1]),
        'result = " ".join(s.split()[::-1])',
        "split() -> list, [::-1] reverses, \" \".join(...) glues back.")


def write_word_counts():
    return python_code_question(
        "Given a list words, set counts to a dict mapping each word to how many times it appears.",
        [{"words": ["a", "b", "a", "c", "a"]}, {"words": []}, {"words": ["x"]}],
        lambda ns, c: dict(ns.get("counts", {"_": 0})) == dict(Counter(c["words"])),
        "counts = {}\nfor w in words:\n    counts[w] = counts.get(w, 0) + 1\n\n# or: from collections import Counter; counts = Counter(words)",
        "dict.get(key, default) avoids the KeyError on a new word.")


def write_even_squares():
    return python_code_question(
        "Given a list nums, set result to a list of the squares of the even numbers, in order (one line).",
        [{"nums": [1, 2, 3, 4, 5, 6]}, {"nums": [-2, 7]}, {"nums": []}],
        lambda ns, c: ns.get("result") == [n * n for n in c["nums"] if n % 2 == 0],
        "result = [n * n for n in nums if n % 2 == 0]",
        "List comprehension: [expression for item in list if condition].")


def write_merge_dicts():
    return python_code_question(
        "Given dicts a and b, set merged to a new dict with both; where a key is in both, b's value wins. "
        "Don't change a or b.",
        [{"a": {"x": 1, "y": 2}, "b": {"y": 3, "z": 4}}, {"a": {}, "b": {"k": 0}}],
        lambda ns, c: ns.get("merged") == {**c["a"], **c["b"]} and ns.get("a") == c["a"],
        "merged = {**a, **b}\n# or: merged = a | b   (Python 3.9+)",
        "Unpack both with ** (later keys win), or use the | operator.")


def write_flatten():
    return python_code_question(
        "Given a list of lists rows, set flat to a single list with all the items in order.",
        [{"rows": [[1, 2], [3], [], [4, 5]]}, {"rows": []}],
        lambda ns, c: ns.get("flat") == [x for r in c["rows"] for x in r],
        "flat = [x for row in rows for x in row]",
        "Nested comprehension: the for clauses go in the same order as nested loops.")


def write_palindrome():
    return python_code_question(
        "Write a function is_palindrome(s) that returns True if s reads the same backwards, ignoring case.",
        [{}],
        lambda ns, c: all(ns["is_palindrome"](s) == (s.lower() == s.lower()[::-1])
                          for s in ["Racecar", "abc", "", "Aa", "abca"]),
        "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]",
        "s[::-1] is the reversed string.")


def write_sort_by_age():
    return python_code_question(
        "Given people, a list of (name, age) tuples, set result to the list sorted by age, oldest first.",
        [{"people": [("ann", 31), ("bo", 22), ("cy", 45)]}, {"people": [("x", 1)]}],
        lambda ns, c: [a for _, a in ns.get("result", [])] == sorted((a for _, a in c["people"]), reverse=True)
        and sorted(ns.get("result", [])) == sorted(c["people"]),
        "result = sorted(people, key=lambda p: p[1], reverse=True)",
        "sorted(..., key=function, reverse=True); the key picks what to sort by.")


def write_dedupe():
    return python_code_question(
        "Given a list xs, set result to xs with duplicates removed, keeping the first occurrence order.",
        [{"xs": [3, 1, 3, 2, 1]}, {"xs": []}, {"xs": ["a", "a"]}],
        lambda ns, c: ns.get("result") == list(dict.fromkeys(c["xs"])),
        "result = list(dict.fromkeys(xs))\n\n# or:\nseen = set()\nresult = [x for x in xs if not (x in seen or seen.add(x))]",
        "list(set(xs)) loses the order; dicts keep insertion order.")


def write_argmax():
    return python_code_question(
        "Given a non-empty list nums, set idx to the index of the largest value (the first one if tied).",
        [{"nums": [3, 9, 2, 9]}, {"nums": [-5]}, {"nums": [1, 2, 3]}],
        lambda ns, c: ns.get("idx") == c["nums"].index(max(c["nums"])),
        "idx = max(range(len(nums)), key=lambda i: nums[i])\n# or: idx = nums.index(max(nums))",
        "max() takes a key function too.")


def write_invert():
    return python_code_question(
        "Given a dict d whose values are all different, set inv to the dict mapping each value back to its key.",
        [{"d": {"a": 1, "b": 2}}, {"d": {}}],
        lambda ns, c: ns.get("inv") == {v: k for k, v in c["d"].items()},
        "inv = {v: k for k, v in d.items()}",
        "Dict comprehension over d.items().")


def write_fib():
    return python_code_question(
        "Write fib(n) returning a list of the first n Fibonacci numbers: fib(6) -> [0, 1, 1, 2, 3, 5].",
        [{}],
        lambda ns, c: [ns["fib"](n) for n in (0, 1, 2, 6)] == [[], [0], [0, 1], [0, 1, 1, 2, 3, 5]],
        "def fib(n):\n    out, a, b = [], 0, 1\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out",
        "Tuple assignment a, b = b, a + b updates both at once.")


def write_chunks():
    return python_code_question(
        "Write chunks(xs, n) returning a list of consecutive pieces of xs of length n (the last may be shorter).\n"
        "chunks([1, 2, 3, 4, 5], 2) -> [[1, 2], [3, 4], [5]]",
        [{}],
        lambda ns, c: ns["chunks"]([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]] and ns["chunks"]([], 3) == []
        and ns["chunks"]([1, 2, 3], 3) == [[1, 2, 3]],
        "def chunks(xs, n):\n    return [xs[i:i + n] for i in range(0, len(xs), n)]",
        "range(start, stop, step) with step n gives each chunk's start.")


def write_zip_dict():
    return python_code_question(
        "Given lists names and scores of equal length, set table to a dict mapping each name to its score.",
        [{"names": ["ann", "bo"], "scores": [90, 75]}, {"names": [], "scores": []}],
        lambda ns, c: ns.get("table") == dict(zip(c["names"], c["scores"])),
        "table = dict(zip(names, scores))",
        "zip pairs them up; dict() turns pairs into key/value.")


def write_transpose():
    return python_code_question(
        "Given a matrix m (a list of equal-length rows), set t to its transpose as a list of lists.",
        [{"m": [[1, 2, 3], [4, 5, 6]]}, {"m": [[7]]}],
        lambda ns, c: [list(r) for r in ns.get("t", [])] == [list(col) for col in zip(*c["m"])],
        "t = [list(col) for col in zip(*m)]",
        "zip(*m) unpacks the rows as separate arguments, so zip groups the i-th items together.")


def write_sort_key():
    return python_code_question(
        "Set key to a function so that sorted(words, key=key) sorts by length, and alphabetically among equal lengths.",
        [{"words": ["pear", "fig", "apple", "kiwi", "date"]}],
        lambda ns, c: sorted(c["words"], key=ns["key"]) == sorted(c["words"], key=lambda w: (len(w), w)),
        "key = lambda w: (len(w), w)",
        "Tuples compare element by element, so (length, word) sorts by length first.")


def write_count_vowels():
    return python_code_question(
        "Given a string s, set n to the number of vowels (a, e, i, o, u, either case) in it.",
        [{"s": "Hello World"}, {"s": ""}, {"s": "AEIOUxyz"}],
        lambda ns, c: ns.get("n") == sum(ch in "aeiouAEIOU" for ch in c["s"]),
        'n = sum(ch in "aeiou" for ch in s.lower())',
        "True counts as 1 when summed.")


def write_running_total():
    return python_code_question(
        "Given a list nums, set totals to the running totals: [1, 2, 3] -> [1, 3, 6].",
        [{"nums": [1, 2, 3]}, {"nums": []}, {"nums": [5, -5, 5]}],
        lambda ns, c: list(ns.get("totals", [None])) == [sum(c["nums"][:i + 1]) for i in range(len(c["nums"]))],
        "from itertools import accumulate\ntotals = list(accumulate(nums))\n\n# or a loop keeping a running sum",
        "itertools.accumulate does exactly this.")


def write_decorator():
    return python_code_question(
        "Write a decorator twice so that a function decorated with @twice runs two times per call "
        "(and returns the second result).",
        [{}],
        lambda ns, c: check_twice(ns["twice"]),
        "def twice(f):\n    def wrapper(*args, **kwargs):\n        f(*args, **kwargs)\n        return f(*args, **kwargs)\n    return wrapper",
        "A decorator takes a function and returns a new function (the wrapper).")


def check_twice(twice):
    calls = []

    @twice
    def f(x):
        calls.append(x)
        return len(calls)

    return f(7) == 2 and calls == [7, 7]


WRITE = [write_reverse_words, write_word_counts, write_even_squares, write_merge_dicts, write_flatten,
         write_palindrome, write_sort_by_age, write_dedupe, write_argmax, write_invert, write_fib, write_chunks,
         write_zip_dict, write_transpose, write_sort_key, write_count_vowels, write_running_total, write_decorator]


# ---------- what does this print? (answers come from running the code) ----------

def out_slice():
    n = random.randint(6, 9)
    a, b = random.choice([None, random.randint(-4, 5)]), random.choice([None, random.randint(-3, 8)])
    step = random.choice([None, None, 2, -1, -2, 3])
    part = lambda v: "" if v is None else str(v)
    sl = f"{part(a)}:{part(b)}" + (f":{step}" if step is not None else "")
    return output_question(f"xs = list(range({n}))\nprint(xs[{sl}])",
                           "Slices are [start:stop:step], stop excluded; negative indexes count from the end, "
                           "and a negative step walks backwards (default start/stop flip too).")


def out_floor_mod():
    a, b = random.choice([-1, 1]) * random.randint(5, 17), random.choice([-1, 1]) * random.randint(2, 5)
    return output_question(f"print({a} // {b}, {a} % {b})",
                           "// rounds toward negative infinity (not toward 0), and % takes the sign of the divisor, "
                           "so (a // b) * b + a % b == a always.")


def out_fstring():
    v = random.choice([3.14159, 2.71828, 1234.5678, 0.5])
    n = random.randint(7, 300)
    fmt = random.choice([f"f'{{{v}:.2f}}'", f"f'{{{n}:05d}}'", f"f'{{{n}:x}}'", f"f'{{{n * 9973}:,}}'",
                         f"f'{{{n}:>6}}|'", f"f'{{{v}:.1%}}'", f"f'{{{n}:b}}'", f"f'{{{v}:e}}'"])
    return output_question(f"print({fmt})",
                           "Format spec: .2f = 2 decimals, 05d = zero-pad to width 5, x = hex, b = binary, "
                           ", = thousands separator, >6 = right-align in 6, % = percent, e = scientific.")


FIXED_OUTPUTS = [
    ("a = [[0] * 2] * 2\na[0][0] = 5\nprint(a)", "Both rows are the same list object."),
    ("def f(x, acc=[]):\n    acc.append(x)\n    return acc\nf(1)\nprint(f(2))", "The default list is shared between calls."),
    ("fs = [lambda: i for i in range(3)]\nprint([f() for f in fs])", "Late binding: every lambda sees the final i."),
    ("g = (x * x for x in range(3))\nprint(sum(g), sum(g))", "A generator can only be consumed once."),
    ("print(round(2.5), round(3.5), round(-0.5))", "round() uses banker's rounding: ties go to the even number."),
    ("print(0.1 + 0.2 == 0.3)", "Floating point: 0.1 + 0.2 is 0.30000000000000004. Use math.isclose."),
    ("print(type((1)).__name__, type((1,)).__name__)", "Parentheses alone don't make a tuple; the comma does."),
    ("print(True + True, True * 3)", "bool is a subclass of int: True == 1."),
    ("print(1 < 3 > 2, 1 < 2 < 1)", "Chained comparisons: a < b > c means a < b and b > c."),
    ("print(list(zip([1, 2, 3], 'ab')))", "zip stops at the shortest input."),
    ("print(list(enumerate('abc', 1)))", "enumerate(iterable, start) counts from start."),
    ("print(all([]), any([]))", "all of nothing is True (no counterexample), any of nothing is False."),
    ("x = [1, 2, 3]\ny = x\ny += [4]\nprint(x)", "+= on a list extends it in place, and y is the same list as x."),
    ("t = (1, 2)\nu = t\nu += (3,)\nprint(t)", "Tuples are immutable: += builds a new tuple for u, t is untouched."),
    ("print(sorted(['b', 'A', 'a', 'B']))", "Strings sort by code point: uppercase letters come before lowercase."),
    ("print('-'.join(['a', 'b', 'c']), 'a,b,,c'.split(','))", "split keeps empty strings between adjacent separators."),
    ("print('  hi  '.strip() + '|', 'Hello'.lower().count('l'))", "strip trims both ends; count counts occurrences."),
    ("d = {'a': 1}\nprint(d.get('b'), d.get('b', 0), d.setdefault('c', 5), d)",
     "get returns None/the default without inserting; setdefault inserts."),
    ("print({x % 3 for x in range(10)})", "A set comprehension keeps unique values."),
    ("print({k: v for k, v in [('a', 1), ('a', 2)]})", "Later duplicate keys overwrite earlier ones."),
    ("def f():\n    try:\n        return 'try'\n    finally:\n        print('finally')\nprint(f())",
     "finally runs before the function actually returns."),
    ("for i in range(3):\n    if i == 5:\n        break\nelse:\n    print('no break')", "for/else: the else runs if the loop didn't break."),
    ("x = 5\ndef f():\n    print(x)\n    x = 3\nf()", "x is assigned in f, so it's local throughout f: reading it first fails."),
    ("print(*[1, 2, 3], sep='-', end='!\\n')", "* unpacks the list into separate arguments."),
    ("a, *b, c = [1, 2, 3, 4, 5]\nprint(a, b, c)", "Starred assignment collects the middle into a list."),
    ("print([1, 2] * 2, 'ab' * 3)", "* repeats sequences."),
    ("import copy\na = [[1], [2]]\nb = copy.copy(a)\nb[0].append(9)\nprint(a)", "Shallow copy: the inner lists are shared."),
    ("print(int('101', 2), int('ff', 16), hex(255), bin(5))", "int(text, base) parses; hex()/bin() go the other way."),
    ("print(len({'a': 1, 'b': 2}), len('hello'), len([[1, 2], [3]]))", "len counts top-level items."),
    ("print([i for i in range(10) if i % 3 == 0][-1])", "range(10) stops at 9."),
    ("s = 'python'\nprint(s[1:4], s[-2:], s[::2])", "Slicing strings works like lists."),
    ("x = 10\ndef f():\n    global x\n    x += 1\nf(); f()\nprint(x)", "global lets the function rebind the module-level x."),
    ("def outer():\n    n = 0\n    def inc():\n        nonlocal n\n        n += 1\n        return n\n    return inc\nc = outer()\nc(); c()\nprint(c())",
     "nonlocal rebinds the enclosing function's variable; the closure keeps it alive."),
    ("print(max([3, 10, 2], key=lambda v: -v), min('banana'))", "key changes what's compared; strings compare by character."),
    ("print(2 ** 3 ** 2, -2 ** 2)", "** is right-associative and binds tighter than unary minus."),
    ("print(7 / 2, 7 // 2, 7 % 2, divmod(7, 2))", "/ is true division (always float), // is floor division."),
    ("print(bool(''), bool('0'), bool([]), bool([0]))", "Empty containers are falsy; '0' and [0] are not empty."),
    ("x = [3, 1, 2]\nprint(x.sort(), x)", "list.sort() sorts in place and returns None."),
    ("print('abc' < 'abd', [1, 2] < [1, 2, 0], (2,) > (1, 9))", "Sequences compare element by element (lexicographically)."),
]


def out_fixed():
    code, why = random.choice(FIXED_OUTPUTS)
    return output_question(code, why)


OUTPUT = [out_slice, out_slice, out_floor_mod, out_fstring, out_fixed, out_fixed, out_fixed, out_fixed]


# ---------- general knowledge ----------

def k(question, right, wrongs, why, hint=None):
    return lambda: choice_question(question, right, wrongs, why, hint)


def s(question, answers, why, hint=None):
    return lambda: short_question(question, answers, why, hint)


KNOWLEDGE = [
    s(code_block("def f(*args, **kwargs): ...") + "\nWhat type is `args`? And `kwargs`? (answer like: list, set)", ["tuple, dict", "tuple dict"],
      "*args collects extra positional arguments into a tuple, **kwargs collects extra keyword arguments into a dict."),
    k("What's the difference between `is` and `==`?", "is checks same object (identity); == checks equal value",
      ["They're the same", "is is for numbers, == for strings", "== checks identity; is checks value"],
      "Use == for values; use `is` for singletons like None (`if x is None`)."),
    k("Average time to check `x in s` when s is a set vs a list?", "set: O(1), list: O(n)",
      ["both O(1)", "both O(n)", "set: O(log n), list: O(n)"], "Sets are hash tables; lists are scanned item by item."),
    k("What do `@staticmethod` and `@classmethod` change?",
      "staticmethod gets no automatic first argument; classmethod gets the class (cls)",
      ["staticmethod gets self, classmethod gets cls", "Both make the method private", "classmethod can't be called on an instance"],
      "classmethods are handy as alternative constructors: `def from_json(cls, text): return cls(...)`."),
    k("What does a `with` block call on the object?", "__enter__ at the start and __exit__ at the end (even on errors)",
      ["__init__ and __del__", "open and close", "__start__ and __stop__"],
      "That's the context manager protocol; __exit__ runs even if the block raises."),
    k("What does a function containing `yield` return when called?", "A generator object (the body runs lazily as you iterate)",
      ["The first yielded value", "A list of all yielded values", "None"], "Nothing in the body runs until you call next() / loop over it."),
    k("`xs.append([4, 5])` vs `xs.extend([4, 5])` on `xs = [1]`?", "append -> [1, [4, 5]], extend -> [1, 4, 5]",
      ["both give [1, 4, 5]", "append -> [1, 4, 5], extend -> [1, [4, 5]]", "both give [1, [4, 5]]"],
      "append adds one item (the list itself); extend adds each item."),
    k("Which of these are immutable?", "tuple, str, frozenset, int", ["list, dict, set", "tuple, list", "str, list, dict"],
      "Immutable objects can be dict keys / set members (if their contents are hashable too)."),
    k("What does `if __name__ == \"__main__\":` do?", "Runs the block only when the file is run directly, not when imported",
      ["Marks the main function", "Runs the block only when imported", "Makes the module private"],
      "Importing sets __name__ to the module's name; running it as a script sets it to \"__main__\"."),
    k("Since Python 3.7, are dicts ordered?", "Yes, they keep insertion order", ["No, order is random", "They're sorted by key", "Only OrderedDict is"],
      "It's part of the language spec since 3.7."),
    k("What does `@functools.lru_cache` do?", "Remembers results for arguments it has seen (memoization)",
      ["Makes the function run in parallel", "Caches the function's source code", "Limits how often it can be called"],
      "Great for recursive functions like Fibonacci; the arguments must be hashable."),
    k("What does `@dataclass` generate for you?", "__init__, __repr__ and __eq__ from the annotated fields",
      ["A database table", "Getters and setters", "Only __init__"], "Add order=True for comparisons, frozen=True for immutability."),
    k("What does `nonlocal x` do in a nested function?", "Lets it rebind x from the enclosing function",
      ["Makes x global", "Makes a copy of x", "Deletes x after the function"], "Without it, assigning x would create a new local."),
    k("`b = a[:]` where `a` is a list of lists. What is `b`?", "A new outer list sharing the same inner lists (shallow copy)",
      ["A deep copy", "The same list as a", "A tuple"], "Use copy.deepcopy for nested data."),
    k("What's the GIL's main practical effect?", "Only one thread runs Python bytecode at a time, so threads don't speed up CPU-bound Python",
      ["Python can't use threads", "It makes Python code thread-safe automatically", "It limits memory use"],
      "Use multiprocessing (or NumPy/PyTorch, which release the GIL) for CPU-bound parallelism; threads still help with I/O."),
    s("What does `lambda x, y: x + y` create? (one word)", ["function", "a function", "an anonymous function", "anonymous function"],
      "A small unnamed function; same as def add(x, y): return x + y."),
    k("What does `[x for x in xs]` vs `(x for x in xs)` create?", "a list vs a generator", ["a list vs a tuple", "both lists", "a generator vs a list"],
      "Round brackets make a lazy generator expression, not a tuple."),
    k("What happens with `def f(a, b=1, *args, c, **kw)` — what kind of parameter is `c`?", "Keyword-only (must be passed as c=...)",
      ["Optional positional", "It's a syntax error", "Positional-only"], "Anything after *args (or a bare *) must be passed by keyword."),
    k("What does `enumerate(xs)` give you?", "(index, item) pairs", ["Just the indexes", "(item, index) pairs", "The number of items"],
      "for i, x in enumerate(xs) - no need for range(len(xs))."),
    k("Why `x is None` instead of `x == None`?", "None is a singleton, and == can be overridden by a class",
      ["== doesn't work with None", "It's faster to type", "is converts x to bool first"], "PEP 8 recommends `is None` / `is not None`."),
    s("Which built-in gives (quotient, remainder) together?", ["divmod", "divmod()"], "divmod(17, 5) == (3, 2)."),
    k("What does `*` do in `f(*xs)`?", "Unpacks xs into separate positional arguments",
      ["Multiplies the arguments", "Passes xs as a pointer", "Collects arguments into a tuple"],
      "In a call, * unpacks; in a def, *args collects. ** does the same for dicts/keyword arguments."),
]


# ---------- mode entry point ----------

def python_question():
    kind = random.choices(["bug", "write", "output", "knowledge"], weights=[3, 3, 3, 3])[0]
    if kind == "bug":
        return bug()
    if kind == "write":
        return pick(WRITE)
    if kind == "output":
        return pick(OUTPUT)
    return pick(KNOWLEDGE)


def python_mode():
    ask_in_terminal(python_question())
