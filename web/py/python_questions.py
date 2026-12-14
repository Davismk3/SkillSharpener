"""Python mode: find the bug, write a few lines (run against tests), what does this print, and general knowledge."""
import inspect
import random
from collections import Counter

from coding import (bug_question, call_limited, output_question, pattern_code_question, pick, python_code_question,
                    short_question)
from rich import code_block
import python_oop
from python_algorithms import algorithm_question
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
        "Given a string `s`, set `result` to `s` with the order of its words reversed.\n"
        "e.g. `s = 'the quick fox'` -> `result = 'fox quick the'`",
        [{"s": "the quick fox"}, {"s": "one"}, {"s": "a b c d"}],
        lambda ns, c: ns.get("result") == " ".join(c["s"].split()[::-1]),
        'result = " ".join(s.split()[::-1])',
        "split() -> list, [::-1] reverses, \" \".join(...) glues back.")


def write_word_counts():
    return python_code_question(
        "Given a list `words`, set `counts` to a dict mapping each word to how many times it appears.",
        [{"words": ["a", "b", "a", "c", "a"]}, {"words": []}, {"words": ["x"]}],
        lambda ns, c: dict(ns.get("counts", {"_": 0})) == dict(Counter(c["words"])),
        "counts = {}\nfor w in words:\n    counts[w] = counts.get(w, 0) + 1\n\n# or: from collections import Counter; counts = Counter(words)",
        "dict.get(key, default) avoids the KeyError on a new word.")


def write_even_squares():
    return python_code_question(
        "Given a list `nums`, set `result` to a list of the squares of the even numbers, in order (one line).",
        [{"nums": [1, 2, 3, 4, 5, 6]}, {"nums": [-2, 7]}, {"nums": []}],
        lambda ns, c: ns.get("result") == [n * n for n in c["nums"] if n % 2 == 0],
        "result = [n * n for n in nums if n % 2 == 0]",
        "List comprehension: [expression for item in list if condition].")


def write_merge_dicts():
    return python_code_question(
        "Given dicts `a` and `b`, set `merged` to a new dict with both; where a key is in both, `b`'s value wins. "
        "Don't change `a` or `b`.",
        [{"a": {"x": 1, "y": 2}, "b": {"y": 3, "z": 4}}, {"a": {}, "b": {"k": 0}}],
        lambda ns, c: ns.get("merged") == {**c["a"], **c["b"]} and ns.get("a") == c["a"],
        "merged = {**a, **b}\n# or: merged = a | b   (Python 3.9+)",
        "Unpack both with ** (later keys win), or use the | operator.")


def write_flatten():
    return python_code_question(
        "Given a list of lists `rows`, set `flat` to a single list with all the items in order.",
        [{"rows": [[1, 2], [3], [], [4, 5]]}, {"rows": []}],
        lambda ns, c: ns.get("flat") == [x for r in c["rows"] for x in r],
        "flat = [x for row in rows for x in row]",
        "Nested comprehension: the for clauses go in the same order as nested loops.")


def write_palindrome():
    return python_code_question(
        "Write a function `is_palindrome(s)` that returns `True` if `s` reads the same backwards, ignoring case.",
        [{}],
        lambda ns, c: all(ns["is_palindrome"](s) == (s.lower() == s.lower()[::-1])
                          for s in ["Racecar", "abc", "", "Aa", "abca"]),
        "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]",
        "s[::-1] is the reversed string.")


def write_sort_by_age():
    return python_code_question(
        "Given `people`, a list of `(name, age)` tuples, set `result` to the list sorted by age, oldest first.",
        [{"people": [("ann", 31), ("bo", 22), ("cy", 45)]}, {"people": [("x", 1)]}],
        lambda ns, c: [a for _, a in ns.get("result", [])] == sorted((a for _, a in c["people"]), reverse=True)
        and sorted(ns.get("result", [])) == sorted(c["people"]),
        "result = sorted(people, key=lambda p: p[1], reverse=True)",
        "sorted(..., key=function, reverse=True); the key picks what to sort by.")


def write_sort_numbers():
    return python_code_question(
        "Given a list `nums`, set `result` to a new list containing the numbers in ascending order. Leave `nums` unchanged.",
        [{"nums": [5, 1, 4, 1, -2]}, {"nums": []}, {"nums": [7]}],
        lambda ns, c: ns.get("result") == sorted(c["nums"]) and ns.get("nums") == c["nums"],
        "result = sorted(nums)",
        "sorted(...) returns a new sorted list; list.sort() changes the original list.")


def write_count_duplicates():
    return python_code_question(
        "Given a list `nums`, set `duplicate_count` to the number of extra occurrences beyond the first.\n"
        "For example, `[4, 4, 4, 2, 2]` has 3 duplicate occurrences.",
        [{"nums": [4, 4, 4, 2, 2]}, {"nums": [1, 2, 3]}, {"nums": []}],
        lambda ns, c: ns.get("duplicate_count") == len(c["nums"]) - len(set(c["nums"])),
        "duplicate_count = len(nums) - len(set(nums))",
        "A set keeps one copy of each distinct value.")


def write_rotate_right():
    return python_code_question(
        "Given a list `xs` and non-negative integer `k`, set `result` to a new list rotated right by `k` places.",
        [{"xs": [1, 2, 3, 4, 5], "k": 2}, {"xs": [1, 2], "k": 5}, {"xs": [1, 2], "k": 0},
         {"xs": [], "k": 3}],
        lambda ns, c: ns.get("result") == (c["xs"][-(c["k"] % len(c["xs"])):] +
                                            c["xs"][:-(c["k"] % len(c["xs"]))]
                                            if c["xs"] else []),
        "result = xs[-(k % len(xs)):] + xs[:-(k % len(xs))] if xs else []",
        "Reduce k modulo the list length; handle the empty list before taking a modulo.")


def write_first_duplicate():
    return python_code_question(
        "Given a list `xs`, set `first_duplicate` to the first value encountered for a second time, or `None` if there isn't one.",
        [{"xs": [3, 1, 4, 1, 3]}, {"xs": [2, 1, 3]}, {"xs": []}],
        lambda ns, c: ns.get("first_duplicate") == next(
            (x for i, x in enumerate(c["xs"]) if x in c["xs"][:i]), None),
        "seen = set()\nfirst_duplicate = None\nfor x in xs:\n    if x in seen:\n        first_duplicate = x\n        break\n    seen.add(x)",
        "Keep a set of values already seen, and stop at the first repeat.")


def write_common_unique():
    return python_code_question(
        "Given lists `a` and `b`, set `common` to the distinct values they share, in the order they first appear in `a`.",
        [{"a": [3, 1, 2, 3, 4], "b": [4, 3, 3, 5]}, {"a": [1, 2], "b": []}],
        lambda ns, c: ns.get("common") == list(dict.fromkeys(x for x in c["a"] if x in c["b"])),
        "b_set = set(b)\nseen = set()\ncommon = []\nfor x in a:\n    if x in b_set and x not in seen:\n        common.append(x)\n        seen.add(x)",
        "Use a set for quick membership checks, plus a list to keep the requested order.")


def write_dedupe():
    return python_code_question(
        "Given a list `xs`, set `result` to `xs` with duplicates removed, keeping the first occurrence order.",
        [{"xs": [3, 1, 3, 2, 1]}, {"xs": []}, {"xs": ["a", "a"]}],
        lambda ns, c: ns.get("result") == list(dict.fromkeys(c["xs"])),
        "result = list(dict.fromkeys(xs))\n\n# or:\nseen = set()\nresult = [x for x in xs if not (x in seen or seen.add(x))]",
        "list(set(xs)) loses the order; dicts keep insertion order.")


def write_argmax():
    return python_code_question(
        "Given a non-empty list `nums`, set `idx` to the index of the largest value (the first one if tied).",
        [{"nums": [3, 9, 2, 9]}, {"nums": [-5]}, {"nums": [1, 2, 3]}],
        lambda ns, c: ns.get("idx") == c["nums"].index(max(c["nums"])),
        "idx = max(range(len(nums)), key=lambda i: nums[i])\n# or: idx = nums.index(max(nums))",
        "max() takes a key function too.")


def write_invert():
    return python_code_question(
        "Given a dict `d` whose values are all different, set `inv` to the dict mapping each value back to its key.",
        [{"d": {"a": 1, "b": 2}}, {"d": {}}],
        lambda ns, c: ns.get("inv") == {v: k for k, v in c["d"].items()},
        "inv = {v: k for k, v in d.items()}",
        "Dict comprehension over d.items().")


def write_unique_chars():
    return python_code_question(
        "Given a string `text`, set `chars` to a sorted list of its unique characters.",
        [{"text": "banana"}, {"text": "C++ and Python"}, {"text": ""}],
        lambda ns, c: ns.get("chars") == sorted(set(c["text"])),
        "chars = sorted(set(text))",
        "Convert to a set to remove duplicates, then sort the result.",
        require=[(r"\bsorted\s*\(", "Sort the unique characters with sorted(...)."),
                 (r"\bset\s*\(", "Use set(...) to remove duplicate characters.")])


def write_char_to_index():
    return python_code_question(
        "Given a sorted list of unique characters `chars`, create `String_To_Int_Map`, a dictionary mapping each "
        "character to its zero-based index in `chars`.",
        [{"chars": ["a", "b", "n"]}, {"chars": [" ", "+", "C", "P", "y"]}, {"chars": []}],
        lambda ns, c: ns.get("String_To_Int_Map") == {ch: i for i, ch in enumerate(c["chars"])},
        "String_To_Int_Map = {ch: i for i, ch in enumerate(chars)}",
        "Use a dict comprehension over enumerate(chars), which yields each (index, character) pair.",
        require=[(r"\{[^{}]*\bfor\b[^{}]*\benumerate\s*\(",
                  "Build the dictionary with a comprehension using enumerate(chars).")])


def write_index_to_char():
    return python_code_question(
        "Given a sorted list of unique characters `chars`, create `Int_To_String_Map`, a dictionary mapping each "
        "zero-based index to its character.",
        [{"chars": ["a", "b", "n"]}, {"chars": [" ", "+", "C", "P", "y"]}, {"chars": []}],
        lambda ns, c: ns.get("Int_To_String_Map") == {i: ch for i, ch in enumerate(c["chars"])},
        "Int_To_String_Map = {i: ch for i, ch in enumerate(chars)}",
        "Swap the key and value in the dict comprehension: index first, character second.",
        require=[(r"\{[^{}]*\bfor\b[^{}]*\benumerate\s*\(",
                  "Build the dictionary with a comprehension using enumerate(chars).")])


def write_encode():
    return python_code_question(
        "Given `String_To_Int_Map`, set `encode` to a function that takes a string and returns a list of the "
        "mapped integer for each character, in order.",
        [{"String_To_Int_Map": {"a": 0, "b": 1, "n": 2}},
         {"String_To_Int_Map": {" ": 0, "+": 1, "C": 2, "P": 3, "y": 4}}],
        lambda ns, c: all(ns["encode"](s) == [c["String_To_Int_Map"][ch] for ch in s]
                          for s in ("", *c["String_To_Int_Map"], "".join(c["String_To_Int_Map"]))),
        "encode = lambda s: [String_To_Int_Map[ch] for ch in s]",
        "The list comprehension goes inside the lambda: [expression for item in sequence].",
        require=[(r"\[[^\[\]]*\bfor\b[^\[\]]*\bin\s+s\b",
                  "Return a list comprehension that loops over the input string s.")])


def write_decode():
    return python_code_question(
        "Given `Int_To_String_Map`, set `decode` to a function that takes a list of integers and returns the "
        "corresponding string in the same order.",
        [{"Int_To_String_Map": {0: "a", 1: "b", 2: "n"}},
         {"Int_To_String_Map": {0: " ", 1: "+", 2: "C", 3: "P", 4: "y"}}],
        lambda ns, c: all(ns["decode"](xs) == "".join(c["Int_To_String_Map"][i] for i in xs)
                          for xs in ([], list(c["Int_To_String_Map"]), list(c["Int_To_String_Map"])[::-1])),
        "decode = lambda values: ''.join([Int_To_String_Map[i] for i in values])",
        "Map each integer to a character with a list comprehension, then join the characters into one string.",
        require=[(r"\[[^\[\]]*\bfor\b[^\[\]]*\bin\s+values\b",
                  "Use a list comprehension over the input integers."),
                 (r"\.join\s*\(", "Join the characters into one string with ''.join(...).")])


def write_fib():
    return python_code_question(
        "Write `fib(n)` returning a list of the first `n` Fibonacci numbers: `fib(6)` -> `[0, 1, 1, 2, 3, 5]`.",
        [{}],
        lambda ns, c: [ns["fib"](n) for n in (0, 1, 2, 6)] == [[], [0], [0, 1], [0, 1, 1, 2, 3, 5]],
        "def fib(n):\n    out, a, b = [], 0, 1\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out",
        "Tuple assignment a, b = b, a + b updates both at once.")


def write_chunks():
    return python_code_question(
        "Write `chunks(xs, n)` returning a list of consecutive pieces of `xs` of length `n` (the last may be shorter).\n"
        "`chunks([1, 2, 3, 4, 5], 2)` -> `[[1, 2], [3, 4], [5]]`",
        [{}],
        lambda ns, c: ns["chunks"]([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]] and ns["chunks"]([], 3) == []
        and ns["chunks"]([1, 2, 3], 3) == [[1, 2, 3]],
        "def chunks(xs, n):\n    return [xs[i:i + n] for i in range(0, len(xs), n)]",
        "range(start, stop, step) with step n gives each chunk's start.")


def write_zip_dict():
    return python_code_question(
        "Given lists `names` and `scores` of equal length, set `table` to a dict mapping each name to its score.",
        [{"names": ["ann", "bo"], "scores": [90, 75]}, {"names": [], "scores": []}],
        lambda ns, c: ns.get("table") == dict(zip(c["names"], c["scores"])),
        "table = dict(zip(names, scores))",
        "zip pairs them up; dict() turns pairs into key/value.")


def write_transpose():
    return python_code_question(
        "Given a matrix `m` (a list of equal-length rows), set `t` to its transpose as a list of lists.",
        [{"m": [[1, 2, 3], [4, 5, 6]]}, {"m": [[7]]}],
        lambda ns, c: [list(r) for r in ns.get("t", [])] == [list(col) for col in zip(*c["m"])],
        "t = [list(col) for col in zip(*m)]",
        "zip(*m) unpacks the rows as separate arguments, so zip groups the i-th items together.")


def write_sort_key():
    return python_code_question(
        "Set `key` to a function so that `sorted(words, key=key)` sorts by length, and alphabetically among equal lengths.",
        [{"words": ["pear", "fig", "apple", "kiwi", "date"]}],
        lambda ns, c: sorted(c["words"], key=ns["key"]) == sorted(c["words"], key=lambda w: (len(w), w)),
        "key = lambda w: (len(w), w)",
        "Tuples compare element by element, so (length, word) sorts by length first.")


def write_count_vowels():
    return python_code_question(
        "Given a string `s`, set `n` to the number of vowels (a, e, i, o, u, either case) in it.",
        [{"s": "Hello World"}, {"s": ""}, {"s": "AEIOUxyz"}],
        lambda ns, c: ns.get("n") == sum(ch in "aeiouAEIOU" for ch in c["s"]),
        'n = sum(ch in "aeiou" for ch in s.lower())',
        "True counts as 1 when summed.")


def write_running_total():
    return python_code_question(
        "Given a list `nums`, set `totals` to the running totals: `[1, 2, 3]` -> `[1, 3, 6]`.",
        [{"nums": [1, 2, 3]}, {"nums": []}, {"nums": [5, -5, 5]}],
        lambda ns, c: list(ns.get("totals", [None])) == [sum(c["nums"][:i + 1]) for i in range(len(c["nums"]))],
        "from itertools import accumulate\ntotals = list(accumulate(nums))\n\n# or a loop keeping a running sum",
        "itertools.accumulate does exactly this.")


def write_decorator():
    return python_code_question(
        "Write a decorator `twice` so that a function decorated with `@twice` runs two times per call "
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
         write_palindrome, write_sort_by_age, write_sort_numbers, write_count_duplicates, write_rotate_right,
         write_first_duplicate, write_common_unique, write_dedupe, write_argmax, write_invert, write_fib, write_chunks,
         write_zip_dict, write_transpose, write_sort_key, write_count_vowels, write_running_total, write_decorator,
         write_unique_chars, write_char_to_index, write_index_to_char, write_encode, write_decode]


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


# ---------- concepts: write code that uses the idea (run against tests) ----------

def s(question, answers, why, hint=None):
    return lambda: short_question(question, answers, why, hint)


def concept(task, check, model, hint=None, cases=None, forbid=(), require=()):
    return lambda: python_code_question(task, cases or [{}], check, model, hint, forbid=forbid, require=require)


def check_same_object(ns, case):
    f, x = ns["same_object"], [1]
    if call_limited(f, [1], [1]) is not False:
        return "`same_object([1], [1])` should be False: equal values, but two separate lists."
    return call_limited(f, x, x) is True and call_limited(f, None, None) is True


def check_temp(ns, case):
    Temp = ns["Temp"]

    class Sub(Temp):
        pass

    t = Temp.from_fahrenheit(212)
    return (abs(t.celsius - 100) < 1e-9 and type(t) is Temp and type(Sub.from_fahrenheit(32)) is Sub
            and Temp.c_to_f(100) == 212 and Temp(5).c_to_f(0) == 32)


def check_tracker(ns, case):
    Tracker = ns["Tracker"]
    t = Tracker()
    with t as got:
        pass
    if not (got is t and t.entered and t.exited):
        return "`with Tracker() as t` should give back the object itself, with `entered` and `exited` set."
    t2 = Tracker()
    try:
        with t2:
            raise ValueError("boom")
    except ValueError:
        return True if t2.exited else "`__exit__` should still set `exited` when the block raises."
    return "An exception inside the block was swallowed: `__exit__` must return False (or None)."


def check_countdown(ns, case):
    f = ns["countdown"]
    if not inspect.isgeneratorfunction(f):
        return "`countdown` should be a generator function (use `yield`)."
    return list(call_limited(lambda: list(f(3)))) == [3, 2, 1] and list(f(0)) == []


def check_counter(ns, case):
    make = ns["make_counter"]
    c = make()
    return [c(), c(), c()] == [1, 2, 3] and make()() == 1


def check_connect(ns, case):
    f = ns["connect"]
    if f("a") != ("a", 80, 5) or f("a", port=1) != ("a", 1, 5) or f("h", timeout=9) != ("h", 80, 9):
        return "`connect` should return `(host, port, timeout)` with defaults 80 and 5."
    try:
        f("a", 1)
    except TypeError:
        return True
    return "`connect(\"a\", 1)` worked, but `port` should be keyword-only (put a bare `*` before it)."


def check_describe(ns, case):
    f = ns["describe"]
    return (f(None) == "missing" and all(f(v) == "present" for v in (0, "", [], False, "x"))
            or "0, '', [] and False aren't None, so they should all give 'present'.")


def check_dataclass(ns, case):
    import dataclasses
    P = ns["Point"]
    return (dataclasses.is_dataclass(P) and P(1.0, 2.0) == P(1.0, 2.0) and P().x == 0.0 and P(y=3.0).y == 3.0
            and repr(P(1.0, 2.0)) == "Point(x=1.0, y=2.0)")


CONCEPTS = [
    concept("Write `same_object(a, b)` that returns `True` only when `a` and `b` are the very same object "
            "(two equal but separate lists should give `False`).", check_same_object,
            "def same_object(a, b):\n    return a is b", "== compares values; which operator compares identity?"),
    concept("Given lists `words` and `banned`, set `allowed` to the words that aren't banned, in order. "
            "Make a set from `banned` first, so each check is O(1) instead of a scan of the list.",
            lambda ns, c: ns.get("allowed") == [w for w in c["words"] if w not in c["banned"]],
            "banned_set = set(banned)\nallowed = [w for w in words if w not in banned_set]",
            "x in a_set is a hash lookup; x in a_list checks every item.",
            cases=[{"words": ["a", "b", "c", "b"], "banned": ["b", "z"]}, {"words": [], "banned": ["q"]}, {"words": ["x"], "banned": []}],
            require=[(r"\bset\s*\(|\{\s*\*|\{[^:{}]+\bfor\b[^:{}]+\}", "Turn banned into a set first: set(banned).")]),
    concept("Write class `Temp`: `__init__(self, celsius)` stores `self.celsius`; a `@classmethod` `from_fahrenheit(cls, f)` "
            "returns a new instance (built with `cls`, so subclasses get their own type); a `@staticmethod` `c_to_f(c)` "
            "returns `c * 9 / 5 + 32`.", check_temp,
            "class Temp:\n    def __init__(self, celsius):\n        self.celsius = celsius\n\n    @classmethod\n"
            "    def from_fahrenheit(cls, f):\n        return cls((f - 32) * 5 / 9)\n\n    @staticmethod\n    def c_to_f(c):\n"
            "        return c * 9 / 5 + 32",
            "A classmethod receives the class as its first argument; a staticmethod receives nothing extra."),
    concept("Write a context manager class `Tracker` (no constructor needed): `__enter__` sets `self.entered = True` and "
            "returns `self`; `__exit__` sets `self.exited = True` and doesn't swallow exceptions.", check_tracker,
            "class Tracker:\n    def __enter__(self):\n        self.entered = True\n        return self\n\n"
            "    def __exit__(self, exc_type, exc_value, traceback):\n        self.exited = True\n        return False",
            "__exit__ gets (exc_type, exc_value, traceback); returning True would hide the exception."),
    concept("Write a generator `countdown(n)` that yields `n`, `n - 1`, ..., `1`.", check_countdown,
            "def countdown(n):\n    while n > 0:\n        yield n\n        n -= 1", "yield inside a loop."),
    concept("Add every item of list `ys` to the end of list `xs`, in place, with one method call (`xs` should get longer "
            "by `len(ys)`, not gain a nested list).",
            lambda ns, c: ns.get("xs") == c["xs"] + c["ys"], "xs.extend(ys)",
            "append adds its argument as ONE item.", cases=[{"xs": [1, 2], "ys": [3, 4]}, {"xs": [], "ys": [5]}],
            forbid=[(r"\.append\s*\(\s*ys\s*\)", "xs.append(ys) adds the whole list as one item: [1, 2, [3, 4]].")],
            require=[(r"\.extend\s*\(|\+=", "Use the list method that adds each item: xs.extend(ys).")]),
    concept("`coords` is a list like `[3, 4]`. Lists can't be dict keys (they're mutable, so unhashable). Set `seen` to a dict "
            "mapping an immutable version of `coords` to `True`.",
            lambda ns, c: ns.get("seen") == {tuple(c["coords"]): True}, "seen = {tuple(coords): True}",
            "Which built-in sequence type is immutable?", cases=[{"coords": [3, 4]}, {"coords": [0, -1, 2]}]),
    concept("Write `main()` returning `'ran'`, then call it at the bottom of the file, but only when the file is run "
            "directly (not when it's imported).",
            lambda ns, c: ns["main"]() == "ran",
            "def main():\n    return 'ran'\n\nif __name__ == \"__main__\":\n    main()",
            "Python sets __name__ to \"__main__\" for the file you run.",
            require=[(r"if\s+__name__\s*==\s*['\"]__main__['\"]\s*:", "Guard the call with: if __name__ == \"__main__\":")]),
    concept("Given a non-empty dict `d`, set `first_key` to the key that was inserted first (dicts keep insertion order "
            "since Python 3.7).",
            lambda ns, c: ns.get("first_key") == next(iter(c["d"])), "first_key = next(iter(d))\n# or: first_key = list(d)[0]",
            "Iterating a dict gives its keys in insertion order.",
            cases=[{"d": {"b": 2, "a": 1, "c": 3}}, {"d": {"z": 0}}]),
    concept("Write a recursive `fib(n)` (`fib(0)` is 0, `fib(1)` is 1) and decorate it with `functools.lru_cache` so "
            "`fib(80)` returns instantly.",
            lambda ns, c: ns["fib"](10) == 55 and call_limited(ns["fib"], 80) == 23416728348467685,
            "from functools import lru_cache\n\n@lru_cache(maxsize=None)\ndef fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
            "Without the cache, fib(80) makes about 10^16 calls.",
            require=[(r"lru_cache|functools\.cache|@cache\b", "Decorate fib with @functools.lru_cache.")]),
    concept("Make a `@dataclass` named `Point` with float fields `x` and `y`, both defaulting to `0.0`.", check_dataclass,
            "from dataclasses import dataclass\n\n@dataclass\nclass Point:\n    x: float = 0.0\n    y: float = 0.0",
            "Fields are class-level annotations: name: type = default."),
    concept("Write `make_counter()`, returning a function that returns 1, 2, 3, ... on successive calls (each new counter "
            "starts again at 1). Keep the count in a variable of `make_counter`, not a global.", check_counter,
            "def make_counter():\n    count = 0\n    def step():\n        nonlocal count\n        count += 1\n        return count\n    return step",
            "The inner function needs to rebind a variable of the enclosing function.",
            require=[(r"\bnonlocal\b", "Use nonlocal so the inner function can update the enclosing variable.")]),
    concept("`grid` is a list of lists. Set `clone` to a copy of it where changing `clone[0][0]` won't change `grid` "
            "(`grid[:]` isn't enough: that's a shallow copy).",
            lambda ns, c: ns.get("clone") == ns["grid"] and ns["clone"] is not ns["grid"]
            and all(a is not b for a, b in zip(ns["clone"], ns["grid"])),
            "import copy\nclone = copy.deepcopy(grid)\n# or: clone = [row[:] for row in grid]",
            "The inner lists need copying too.", cases=[{"grid": [[1, 2], [3, 4]]}, {"grid": [[0]]}]),
    lambda: pattern_code_question(
        "`urls` is a list and `fetch(url)` downloads one page (I/O-bound). Run the downloads concurrently with a "
        "`ThreadPoolExecutor` of 8 threads, collecting the results in order into `results`.",
        [(r"ThreadPoolExecutor \( (max_workers = )?8 \)", "ThreadPoolExecutor(max_workers=8)"),
         (r"\.map \( fetch , urls \)", "pool.map(fetch, urls) (keeps the order)"), (r"results = list \(", "results = list(...)")],
        "from concurrent.futures import ThreadPoolExecutor\n\nwith ThreadPoolExecutor(max_workers=8) as pool:\n"
        "    results = list(pool.map(fetch, urls))",
        "The GIL lets only one thread run Python bytecode at a time, but it's released while a thread waits on I/O, so "
        "threads do speed up downloads. For CPU-bound Python, use ProcessPoolExecutor instead."),
    concept("Set `total` to the sum of the squares of `nums`, using a generator expression (so no list is built).",
            lambda ns, c: ns.get("total") == sum(x * x for x in c["nums"]), "total = sum(x * x for x in nums)",
            "sum() accepts a generator expression directly: sum(... for ... in ...).",
            cases=[{"nums": [1, 2, 3]}, {"nums": []}],
            forbid=[(r"sum\s*\(\s*\[", "sum([...]) builds a whole list first; drop the square brackets.")],
            require=[(r"\bfor\b", "Use a generator expression: sum(x * x for x in nums).")]),
    concept("Write `connect(host, port=80, timeout=5)` returning `(host, port, timeout)`, where `port` and `timeout` "
            "can only be passed by keyword (`connect(\"a\", 1)` should raise `TypeError`).", check_connect,
            "def connect(host, *, port=80, timeout=5):\n    return (host, port, timeout)",
            "Parameters after a bare * are keyword-only."),
    concept("Given a list `names`, set `labels` to strings like `'0: ann'`, `'1: bob'` (index, colon, name), using `enumerate`.",
            lambda ns, c: ns.get("labels") == [f"{i}: {n}" for i, n in enumerate(c["names"])],
            'labels = [f"{i}: {name}" for i, name in enumerate(names)]', "enumerate gives (index, item) pairs.",
            cases=[{"names": ["ann", "bob", "cy"]}, {"names": []}],
            require=[(r"\benumerate\s*\(", "Use enumerate(names) to get the indexes.")]),
    concept("Write `describe(x)` returning `'missing'` when `x` is `None` and `'present'` otherwise (so `0`, `''` and `[]` "
            "count as present).", check_describe,
            "def describe(x):\n    if x is None:\n        return 'missing'\n    return 'present'",
            "`if not x` would treat 0, '' and [] as missing too.",
            require=[(r"\bis\s+(not\s+)?None\b", "Test for None with `is None` (or `is not None`).")]),
    concept("`args` is a tuple like `(2, 10)`. Call the built-in `pow` with its items as separate arguments, using `*`, "
            "and set `result`.",
            lambda ns, c: ns.get("result") == pow(*c["args"]), "result = pow(*args)",
            "In a call, *seq spreads a sequence into separate positional arguments.",
            cases=[{"args": (2, 10)}, {"args": (3, 3)}],
            require=[(r"pow\s*\(\s*\*\s*args\s*\)", "Unpack it into the call: pow(*args).")]),
]

FILE_IO_QUESTIONS = [
    lambda: pattern_code_question(
        "Given csv_path as a path to a CSV file, load it with pandas, set score_column to its score column, "
        "and set fourth_row to the fourth data row.",
        [(r"import pandas as pd", "Import pandas as pd."),
         (r"pd.read_csv\(csv_path\)", "Read the file with pd.read_csv(csv_path)."),
         (r'df\["score"\]', "Select the score column with df[\"score\"]."),
         (r"fourth_row = df.iloc\[3\]", "Select the fourth data row by position with df.iloc[3].")],
        """import pandas as pd

df = pd.read_csv(csv_path)
score_column = df["score"]
fourth_row = df.iloc[3]""",
        hint="Pandas uses df[column_name] for a column and iloc with zero-based positions for rows."),
    lambda: pattern_code_question(
        "Given csv_path and row_index, read one CSV file and set value to the score cell in that zero-based row position.",
        [(r"import pandas as pd", "Import pandas as pd."),
         (r"pd.read_csv\(csv_path\)", "Read the file with pd.read_csv(csv_path)."),
         (r"df.iloc\[row_index\]", "Select by the requested zero-based row with iloc."),
         (r'\["score"\]', "Select the score column.")],
        """import pandas as pd

df = pd.read_csv(csv_path)
value = df.iloc[row_index]["score"]""",
        hint="Use df.iloc[row_index] for a row position, then select its score column."),
    lambda: pattern_code_question(
        "Use pathlib and pandas to load each CSV in directory, then print its filename and number of rows.",
        [(r"from pathlib import Path", "Import Path from pathlib."),
         (r"import pandas as pd", "Import pandas as pd."),
         (r"directory = Path\(", "Represent the folder with Path(...)."),
         (r"for csv_file in directory.glob\(", "Loop over CSV paths with directory.glob(...)."),
         (r"\*\.csv", "Match CSV files with the *.csv glob."),
         (r"pd.read_csv\(csv_file\)", "Read each matched file with pd.read_csv(csv_file)."),
         (r"csv_file.name", "Use csv_file.name for the filename."),
         (r"len\(df\)", "Use len(df) for the number of rows.")],
        """from pathlib import Path
import pandas as pd

directory = Path("/path/to/your/folder")

for csv_file in directory.glob("*.csv"):
    df = pd.read_csv(csv_file)
    print(f"Loaded {csv_file.name} with {len(df)} rows")""",
        hint="Path.glob('*.csv') yields matching file paths; read each one inside the loop."),
    lambda: pattern_code_question(
        "Given directory, load every CSV and append all values from its score column to one list named scores.",
        [(r"from pathlib import Path", "Use pathlib.Path for the directory."),
         (r"import pandas as pd", "Import pandas as pd."),
         (r"scores = \[\]", "Start with an empty scores list."),
         (r"directory.glob\(", "Iterate through files with directory.glob(...)."),
         (r"\*\.csv", "Match CSV files with the *.csv glob."),
         (r"pd.read_csv\(csv_file\)", "Read each CSV with pandas."),
         (r"scores.extend\(", "Append each file's column values to scores."),
         (r'df\["score"\]', "Select the score column.")],
        """from pathlib import Path
import pandas as pd

scores = []
for csv_file in directory.glob("*.csv"):
    df = pd.read_csv(csv_file)
    scores.extend(df["score"].tolist())""",
        hint="Initialize a list before the loop; use extend to append all values from each file's column."),
]

KNOWLEDGE = CONCEPTS + FILE_IO_QUESTIONS + [
    s(code_block("def f(*args, **kwargs): ...") + "\nWhat type is `args`? And `kwargs`? (answer like: list, set)", ["tuple, dict", "tuple dict"],
      "*args collects extra positional arguments into a tuple, **kwargs collects extra keyword arguments into a dict."),
    s("What does `lambda x, y: x + y` create? (one word)", ["function", "a function", "an anonymous function", "anonymous function"],
      "A small unnamed function; same as def add(x, y): return x + y."),
    s("Which built-in gives (quotient, remainder) together?", ["divmod", "divmod()"], "divmod(17, 5) == (3, 2)."),
]


# ---------- mode entry point ----------

def python_question():
    kind = random.choices(["bug", "write", "algorithm", "output", "concept", "classes"], weights=[3, 5, 3, 3, 3, 3])[0]
    if kind == "classes":
        return pick(python_oop.ALL)  # classes, __init__, inheritance, operator methods, lambdas
    if kind == "algorithm":
        return algorithm_question()
    if kind == "bug":
        return bug()
    if kind == "write":
        return pick(WRITE)
    if kind == "output":
        return pick(OUTPUT)
    return pick(KNOWLEDGE)  # concept write-code questions, plus a few short answers


def python_mode():
    ask_in_terminal(python_question())
