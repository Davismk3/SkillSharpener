"""Small LeetCode-style algorithm questions for the Python mode.

Write-a-function questions run your function on several inputs (random ones included) and compare it with a
reference solution. Find-the-bug questions show a classic algorithm with one broken line."""
import copy
import random
from collections import Counter

from coding import bug_question, call_limited, python_code_question

NO_SORT = [(r"\bsorted\s*\(|\.sort\s*\(", "This one is about writing the algorithm yourself, so no sorted() or .sort().")]


def algo(task, name, ref, inputs, model, hint=None, forbid=(), same=None):
    """task asks for a function `name`; inputs() -> list of argument tuples; ref is a correct solution."""
    def check(ns, case):
        function = ns[name]  # a KeyError here means the answer never defined it
        if not callable(function):
            return f"`{name}` should be a function."
        for args in inputs():
            expected = ref(*copy.deepcopy(args))
            got = call_limited(function, *copy.deepcopy(args))
            if not (same(got, expected) if same else got == expected):
                shown = ", ".join(repr(a) for a in args)
                return f"`{name}({shown})` returned `{got!r}`, expected `{expected!r}`."
        return True

    return lambda: python_code_question(task, [{}], check, model, hint, forbid)


def ints(n, lo=-9, hi=9):
    return [random.randint(lo, hi) for _ in range(n)]


# ---------- reference solutions ----------

def ref_binary_search(xs, target):
    return xs.index(target) if target in xs else -1


def ref_two_sum(nums, target):
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return (i, j)


def ref_brackets(s):
    stack, pairs = [], {")": "(", "]": "[", "}": "{"}
    for c in s:
        if c in "([{":
            stack.append(c)
        elif not stack or stack.pop() != pairs[c]:
            return False
    return not stack


def ref_max_subarray(nums):
    return max(sum(nums[i:j]) for i in range(len(nums)) for j in range(i + 1, len(nums) + 1))


def ref_fizzbuzz(n):
    return ["FizzBuzz" if i % 15 == 0 else "Fizz" if i % 3 == 0 else "Buzz" if i % 5 == 0 else str(i)
            for i in range(1, n + 1)]


def ref_gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def ref_is_prime(n):
    return n >= 2 and all(n % d for d in range(2, n))


def ref_rotate(xs, k):
    if not xs:
        return []
    k %= len(xs)
    return xs[-k:] + xs[:-k] if k else xs[:]


def ref_prefix(words):
    prefix = ""
    for chars in zip(*words):
        if len(set(chars)) != 1:
            break
        prefix += chars[0]
    return prefix if words else ""


def ref_first_unique(s):
    counts = Counter(s)
    return next((i for i, c in enumerate(s) if counts[c] == 1), -1)


def ref_stairs(n):
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def ref_pascal(n):
    rows = []
    for i in range(n):
        rows.append([1] if i == 0 else [1] + [rows[-1][j] + rows[-1][j + 1] for j in range(i - 1)] + [1])
    return rows


def ref_profit(prices):
    return max([0] + [prices[j] - prices[i] for i in range(len(prices)) for j in range(i + 1, len(prices))])


def ref_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def ref_product_except(nums):
    out = []
    for i in range(len(nums)):
        p = 1
        for j, x in enumerate(nums):
            if j != i:
                p *= x
        out.append(p)
    return out


def ref_clean_palindrome(s):
    kept = [c.lower() for c in s if c.isalnum()]
    return kept == kept[::-1]


def ref_deep_flatten(x):
    return [y for item in x for y in (ref_deep_flatten(item) if isinstance(item, list) else [item])]


def ref_rle(s):
    out, i = "", 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out += f"{s[i]}{j - i}"
        i = j
    return out


def ref_longest_run(nums):
    best = 0
    for i in range(len(nums)):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        best = max(best, j - i + 1)
    return best


def ref_unique_substring(s):
    best = 0
    for i in range(len(s)):
        seen = set()
        for c in s[i:]:
            if c in seen:
                break
            seen.add(c)
        best = max(best, len(seen))
    return best


def ref_matrix_spiral(m):
    out = []
    m = [row[:] for row in m]
    while m:
        out += m.pop(0)
        m = [list(r) for r in zip(*m)][::-1]
    return out


# ---------- random inputs ----------

def two_sum_inputs():
    cases = []
    for n in (2, 4, 6):
        nums = random.sample(range(-20, 21), n)
        i, j = sorted(random.sample(range(n), 2))
        target = nums[i] + nums[j]
        if ref_two_sum(nums, target) == (i, j) and sum(
                1 for a in range(n) for b in range(a + 1, n) if nums[a] + nums[b] == target) == 1:
            cases.append((nums, target))
    return cases + [([3, 3], 6), ([2, 7, 11, 15], 9)]


def bracket_inputs():
    return [(s,) for s in ["()", "()[]{}", "(]", "([)]", "{[]}", "", "(", "]", "(()", "{[()()]}", "(((())))", ")("]]


def interval_inputs():
    out = [([[1, 3], [2, 6], [8, 10], [15, 18]],), ([[1, 4], [4, 5]],), ([[5, 6], [1, 2]],), ([],), ([[1, 10], [2, 3]],)]
    starts = random.sample(range(20), 4)
    out.append(([[s, s + random.randint(0, 5)] for s in starts],))
    return out


def sorted_unique(n, lo=-30, hi=30):
    return sorted(random.sample(range(lo, hi), n))


ALGOS = [
    algo("Write `binary_search(xs, target)`: `xs` is sorted (no duplicates); return the index of `target`, or -1. "
         "Use binary search (O(log n)).", "binary_search", ref_binary_search,
         lambda: [(xs, t) for xs in (sorted_unique(9), sorted_unique(1), sorted_unique(6)) for t in (xs[0], xs[-1], xs[len(xs) // 2], 99, -99)]
         + [([], 3)],
         "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n"
         "        if xs[mid] == target:\n            return mid\n        if xs[mid] < target:\n            lo = mid + 1\n"
         "        else:\n            hi = mid - 1\n    return -1",
         "Keep a window [lo, hi]; compare the middle and throw away the half that can't hold target.",
         forbid=[(r"\.index\s*\(|\bin\s+xs\b", "Use binary search, not .index() or `in`.")]),
    algo("Write `my_sort(xs)` returning a new list with the numbers in ascending order, using insertion sort, "
         "bubble sort or selection sort (no `sorted()`).", "my_sort", sorted,
         lambda: [(ints(8),), ([],), ([1],), ([3, 3, 1],), (ints(12, -50, 50),)],
         "def my_sort(xs):\n    xs = xs[:]\n    for i in range(1, len(xs)):\n        key, j = xs[i], i - 1\n"
         "        while j >= 0 and xs[j] > key:\n            xs[j + 1] = xs[j]\n            j -= 1\n        xs[j + 1] = key\n    return xs",
         "Insertion sort: take each item and shift bigger ones right until its spot opens up.", forbid=NO_SORT),
    algo("Write `quicksort(xs)` returning a new sorted list, recursively: pick a pivot, partition, recurse.",
         "quicksort", sorted, lambda: [(ints(10),), ([],), ([5],), ([2, 2, 2],), (ints(15, -99, 99),)],
         "def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = xs[0]\n"
         "    return (quicksort([x for x in xs[1:] if x < pivot]) + [pivot]\n"
         "            + quicksort([x for x in xs[1:] if x >= pivot]))",
         "Base case: 0 or 1 items are already sorted. Smaller ones left of the pivot, the rest right.", forbid=NO_SORT),
    algo("Write `merge(a, b)`: `a` and `b` are sorted lists; return one sorted list with all their items, in O(n) "
         "(two pointers, no `sorted()`).", "merge", lambda a, b: sorted(a + b),
         lambda: [(sorted(ints(5)), sorted(ints(3))), ([], [1, 2]), ([1, 2], []), ([1, 1], [1]), (sorted(ints(6)), sorted(ints(6)))],
         "def merge(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n"
         "            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]",
         "Repeatedly take the smaller front item; when one list runs out, the rest of the other is already sorted.",
         forbid=NO_SORT),
    algo("Write `two_sum(nums, target)` returning the indexes `(i, j)`, `i < j`, of the two numbers that add up to "
         "`target` (there's exactly one answer). Aim for O(n) with a dict.", "two_sum", ref_two_sum, two_sum_inputs,
         "def two_sum(nums, target):\n    seen = {}   # value -> index\n    for j, x in enumerate(nums):\n"
         "        if target - x in seen:\n            return (seen[target - x], j)\n        seen[x] = j",
         "For each number, ask: have I already seen target - x?",
         same=lambda got, want: got is not None and tuple(got) == tuple(want)),
    algo("Write `is_valid(s)`: `s` has only the characters `()[]{}`. Return `True` if every bracket is closed "
         "by the right kind, in the right order.", "is_valid", ref_brackets, bracket_inputs,
         "def is_valid(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for c in s:\n"
         "        if c in '([{':\n            stack.append(c)\n        elif not stack or stack.pop() != pairs[c]:\n"
         "            return False\n    return not stack",
         "Push openers on a stack; a closer must match the most recent opener."),
    algo("Write `max_subarray(nums)`: the largest sum of a non-empty run of consecutive items (Kadane's algorithm, O(n)).",
         "max_subarray", ref_max_subarray, lambda: [(ints(8),), ([-3],), ([-2, -1, -3],), ([-2, 1, -3, 4, -1, 2, 1, -5, 4],), (ints(12),)],
         "def max_subarray(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n"
         "        best = max(best, cur)\n    return best",
         "At each item: extend the current run, or start fresh here, whichever is bigger."),
    algo("Write `fizzbuzz(n)` returning a list of strings for 1..n: \"Fizz\" for multiples of 3, \"Buzz\" for 5, "
         "\"FizzBuzz\" for both, else the number.", "fizzbuzz", ref_fizzbuzz, lambda: [(15,), (1,), (0,), (31,)],
         "def fizzbuzz(n):\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            out.append('FizzBuzz')\n"
         "        elif i % 3 == 0:\n            out.append('Fizz')\n        elif i % 5 == 0:\n            out.append('Buzz')\n"
         "        else:\n            out.append(str(i))\n    return out",
         "Check 15 (both) before 3 and 5."),
    algo("Write `gcd(a, b)` for non-negative ints with Euclid's algorithm (no `math.gcd`).", "gcd", ref_gcd,
         lambda: [(48, 18), (17, 5), (0, 9), (9, 0), (100, 75), (random.randint(1, 500), random.randint(1, 500))],
         "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
         "gcd(a, b) = gcd(b, a % b), until b is 0.", forbid=[(r"math\.gcd|from\s+math\s+import", "Write Euclid's algorithm yourself, no math.gcd.")]),
    algo("Write `is_prime(n)` (`n` is an int, maybe negative). Only test divisors up to sqrt(n).", "is_prime", ref_is_prime,
         lambda: [(n,) for n in [-7, 0, 1, 2, 3, 4, 9, 25, 29, 97, 100, 7919, random.randint(2, 300)]],
         "def is_prime(n):\n    if n < 2:\n        return False\n    d = 2\n    while d * d <= n:\n        if n % d == 0:\n"
         "            return False\n        d += 1\n    return True",
         "A composite n has a divisor <= sqrt(n), so stop at d * d > n."),
    algo("Write `rotate(xs, k)` returning `xs` rotated right by `k` places (`k` can be bigger than `len(xs)`): "
         "`rotate([1, 2, 3, 4], 1)` -> `[4, 1, 2, 3]`.", "rotate", ref_rotate,
         lambda: [([1, 2, 3, 4], 1), ([1, 2, 3, 4], 6), ([1, 2, 3], 0), ([], 3), ([5], 2), (ints(7), random.randint(0, 20))],
         "def rotate(xs, k):\n    if not xs:\n        return []\n    k %= len(xs)\n    return xs[-k:] + xs[:-k]",
         "k %= len(xs) handles big k; careful, xs[-0:] is the whole list (fine here, since xs[:-0] is empty)."),
    algo("Write `missing_number(nums)`: `nums` holds every number 0..n except one (in any order). Return the missing one in O(n).",
         "missing_number", lambda nums: (set(range(len(nums) + 1)) - set(nums)).pop(),
         lambda: [(random.sample([x for x in range(n + 1) if x != m], n),) for n, m in ((5, 2), (1, 0), (1, 1), (9, 9), (12, 0))],
         "def missing_number(nums):\n    n = len(nums)\n    return n * (n + 1) // 2 - sum(nums)",
         "0 + 1 + ... + n = n(n + 1)/2; subtract what's there."),
    algo("Write `move_zeros(nums)` returning a new list with the zeros moved to the end, the other items in their order.",
         "move_zeros", lambda nums: [x for x in nums if x != 0] + [0] * nums.count(0),
         lambda: [([0, 1, 0, 3, 12],), ([0],), ([1, 2],), ([],), ([random.choice([0, 0, 1, 2, -3]) for _ in range(9)],)],
         "def move_zeros(nums):\n    nonzero = [x for x in nums if x != 0]\n    return nonzero + [0] * (len(nums) - len(nonzero))"),
    algo("Write `longest_common_prefix(words)`: the longest string every word starts with (\"\" if none, or no words).",
         "longest_common_prefix", ref_prefix,
         lambda: [(["flower", "flow", "flight"],), (["dog", "racecar", "car"],), (["same", "same"],), ([],), (["solo"],), (["ab", "a"],), (["", "x"],)],
         "def longest_common_prefix(words):\n    if not words:\n        return ''\n    prefix = words[0]\n    for w in words[1:]:\n"
         "        while not w.startswith(prefix):\n            prefix = prefix[:-1]\n    return prefix",
         "Start with the first word and shorten it until every word starts with it."),
    algo("Write `first_unique(s)`: the index of the first character that appears exactly once in `s`, or -1.",
         "first_unique", ref_first_unique,
         lambda: [("leetcode",), ("loveleetcode",), ("aabb",), ("",), ("z",), ("".join(random.choice("abc") for _ in range(8)),)],
         "from collections import Counter\n\ndef first_unique(s):\n    counts = Counter(s)\n    for i, c in enumerate(s):\n"
         "        if counts[c] == 1:\n            return i\n    return -1",
         "Count first (one pass), then find the first count of 1 (second pass)."),
    algo("Write `climb_stairs(n)`: the number of ways to climb `n` steps taking 1 or 2 at a time (n >= 0; `climb_stairs(0)` is 1). "
         "Make it O(n).", "climb_stairs", ref_stairs, lambda: [(n,) for n in (0, 1, 2, 3, 5, 10, 30)],
         "def climb_stairs(n):\n    a, b = 1, 1   # ways to reach steps i and i + 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
         "ways(n) = ways(n - 1) + ways(n - 2): the last move was a 1 or a 2. That's Fibonacci."),
    algo("Write `pascal(n)` returning the first `n` rows of Pascal's triangle: `pascal(3)` -> `[[1], [1, 1], [1, 2, 1]]`.",
         "pascal", ref_pascal, lambda: [(0,), (1,), (2,), (5,), (8,)],
         "def pascal(n):\n    rows = []\n    for i in range(n):\n        row = [1] * (i + 1)\n        for j in range(1, i):\n"
         "            row[j] = rows[-1][j - 1] + rows[-1][j]\n        rows.append(row)\n    return rows",
         "Each inside number is the sum of the two above it."),
    algo("Write `max_profit(prices)`: buy once, then sell once later; return the best profit (0 if you can't make money). O(n).",
         "max_profit", ref_profit,
         lambda: [([7, 1, 5, 3, 6, 4],), ([7, 6, 4, 3, 1],), ([],), ([5],), ([random.randint(1, 30) for _ in range(10)],)],
         "def max_profit(prices):\n    best, low = 0, float('inf')\n    for p in prices:\n        low = min(low, p)\n"
         "        best = max(best, p - low)\n    return best",
         "Track the lowest price so far; each day, the best sale is today's price minus that low."),
    algo("Write `merge_intervals(intervals)`: merge overlapping `[start, end]` intervals and return them sorted by start: "
         "`[[1, 3], [2, 6], [8, 10]]` -> `[[1, 6], [8, 10]]`. Touching ones (`[1, 4], [4, 5]`) merge too.",
         "merge_intervals", ref_intervals, interval_inputs,
         "def merge_intervals(intervals):\n    merged = []\n    for start, end in sorted(intervals):\n"
         "        if merged and start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n"
         "        else:\n            merged.append([start, end])\n    return merged",
         "Sort by start; then each interval either overlaps the last merged one (extend it) or starts a new one.",
         same=lambda got, want: got is not None and [list(i) for i in got] == want),
    algo("Write `product_except_self(nums)`: a list where item i is the product of every number except `nums[i]`. "
         "No division.", "product_except_self", ref_product_except,
         lambda: [([1, 2, 3, 4],), ([2, 0, 5],), ([0, 0],), ([7],), (ints(6, -4, 4),)],
         "def product_except_self(nums):\n    out = [1] * len(nums)\n    left = 1\n    for i in range(len(nums)):\n"
         "        out[i] = left\n        left *= nums[i]\n    right = 1\n    for i in reversed(range(len(nums))):\n"
         "        out[i] *= right\n        right *= nums[i]\n    return out",
         "Product of everything left of i, times everything right of i: two passes.",
         forbid=[(r"(?<![/])/(?![/])|//", "No division here.")]),
    algo("Write `single_number(nums)`: every number appears twice except one; return that one (O(n), O(1) extra space).",
         "single_number", lambda nums: [x for x in nums if nums.count(x) == 1][0],
         lambda: [(random.sample(p := random.sample(range(-20, 20), 4), 4) + p[:3],) for _ in range(3)] + [([7],), ([4, 1, 2, 1, 2],)],
         "def single_number(nums):\n    result = 0\n    for x in nums:\n        result ^= x\n    return result",
         "x ^ x = 0 and x ^ 0 = x, so XOR-ing everything cancels the pairs."),
    algo("Write `majority(nums)`: the value that appears more than `len(nums) // 2` times (it always exists).",
         "majority", lambda nums: Counter(nums).most_common(1)[0][0],
         lambda: [([3, 2, 3],), ([2, 2, 1, 1, 1, 2, 2],), ([5],), (random.sample([9] * 5 + ints(4, 0, 8), 9),)],
         "def majority(nums):\n    # Boyer-Moore voting: O(n) time, O(1) space\n    count, candidate = 0, None\n    for x in nums:\n"
         "        if count == 0:\n            candidate = x\n        count += 1 if x == candidate else -1\n    return candidate"),
    algo("Write `is_power_of_two(n)` for an int `n` (maybe 0 or negative).", "is_power_of_two",
         lambda n: n > 0 and (n & (n - 1)) == 0, lambda: [(n,) for n in (1, 2, 3, 4, 0, -4, 64, 96, 1024, 1023)],
         "def is_power_of_two(n):\n    return n > 0 and n & (n - 1) == 0",
         "A power of two has one 1 bit; n - 1 flips it and every bit below, so n & (n - 1) is 0."),
    algo("Write `is_clean_palindrome(s)`: is `s` a palindrome, looking only at letters and digits, ignoring case? "
         "(\"A man, a plan, a canal: Panama\" is.)", "is_clean_palindrome", ref_clean_palindrome,
         lambda: [("A man, a plan, a canal: Panama",), ("race a car",), ("",), (" ",), ("0P",), ("No 'x' in Nixon",)],
         "def is_clean_palindrome(s):\n    kept = [c.lower() for c in s if c.isalnum()]\n    return kept == kept[::-1]",
         "Filter first, then compare with the reverse (or walk two pointers inward)."),
    algo("Write `deep_flatten(x)`: `x` is a list that may contain lists, nested to any depth; return a flat list of the non-list items, in order.",
         "deep_flatten", ref_deep_flatten, lambda: [([1, [2, [3, [4]]], 5],), ([],), ([[[]]],), ([[1, 2], 3, [[4], [5, [6]]]],)],
         "def deep_flatten(x):\n    out = []\n    for item in x:\n        if isinstance(item, list):\n            out += deep_flatten(item)\n"
         "        else:\n            out.append(item)\n    return out",
         "Recursion: a list item gets flattened the same way."),
    algo("Write `rle(s)`, run-length encoding: `rle(\"aaabcc\")` -> `\"a3b1c2\"`.", "rle", ref_rle,
         lambda: [("aaabcc",), ("",), ("a",), ("abc",), ("".join(random.choice("xy") for _ in range(10)),)],
         "def rle(s):\n    out, i = '', 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n"
         "            j += 1\n        out += s[i] + str(j - i)\n        i = j\n    return out",
         "Find where each run of the same character ends."),
    algo("Write `longest_run(nums)`: the length of the longest run of items that go up by exactly 1 each step "
         "(`[1, 2, 3, 7, 8]` -> 3). 0 for an empty list.", "longest_run", ref_longest_run,
         lambda: [([1, 2, 3, 7, 8],), ([],), ([5],), ([3, 2, 1],), ([4, 5, 5, 6, 7],), (ints(10, 0, 5),)],
         "def longest_run(nums):\n    best = cur = 0\n    for i, x in enumerate(nums):\n"
         "        cur = cur + 1 if i > 0 and x == nums[i - 1] + 1 else 1\n        best = max(best, cur)\n    return best"),
    algo("Write `longest_unique(s)`: the length of the longest substring of `s` with no repeated character "
         "(`\"abcabcbb\"` -> 3). Try a sliding window.", "longest_unique", ref_unique_substring,
         lambda: [("abcabcbb",), ("bbbbb",), ("pwwkew",), ("",), ("abba",), ("".join(random.choice("abcd") for _ in range(12)),)],
         "def longest_unique(s):\n    last = {}   # char -> last index seen\n    start = best = 0\n    for i, c in enumerate(s):\n"
         "        if last.get(c, -1) >= start:\n            start = last[c] + 1\n        last[c] = i\n"
         "        best = max(best, i - start + 1)\n    return best",
         "Keep a window with no repeats; when a repeat shows up, move the start just past its last position."),
    algo("Write `spiral(m)`: the items of matrix `m` (a list of equal-length rows) in clockwise spiral order, "
         "starting top-left.", "spiral", ref_matrix_spiral,
         lambda: [([[1, 2, 3], [4, 5, 6], [7, 8, 9]],), ([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],), ([],), ([[1]],), ([[1], [2], [3]],)],
         "def spiral(m):\n    out = []\n    while m:\n        out += m.pop(0)          # take the top row\n"
         "        m = [list(r) for r in zip(*m)][::-1]   # rotate the rest counter-clockwise\n    return out",
         "Take the top row, rotate what's left so the next edge is on top, repeat."),
    algo("Write `anagrams(a, b)`: `True` if the strings use exactly the same letters the same number of times.",
         "anagrams", lambda a, b: sorted(a) == sorted(b),
         lambda: [("listen", "silent"), ("rat", "car"), ("", ""), ("aab", "abb"), ("ab", "a")],
         "from collections import Counter\n\ndef anagrams(a, b):\n    return Counter(a) == Counter(b)",
         "Compare letter counts (or sorted letters)."),
]


# ---------- find the bug in an algorithm ----------

ALGO_BUGS = [
    ('''
def binary_search(xs, target):
    lo, hi = 0, len(xs) - 1
    while lo < hi:  @@
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''', "With hi = mid - 1 the window is [lo, hi] inclusive, so the loop must run while lo <= hi. "
     "With lo < hi a one-item window is never checked: binary_search([5], 5) returns -1.",
     "What happens when lo == hi?"),

    ('''
def insertion_sort(xs):
    for i in range(1, len(xs)):
        key = xs[i]
        j = i - 1
        while j > 0 and xs[j] > key:  @@
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key
    return xs
''', "j > 0 never compares against xs[0], so the smallest item can't move to the front. Use j >= 0.",
     "Can anything ever be shifted past index 0?"),

    ('''
def max_subarray(nums):
    best = 0  @@
    cur = 0
    for x in nums:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
''', "Starting best at 0 is wrong when every number is negative: max_subarray([-3, -1]) returns 0 instead of -1. "
     "Start with best = nums[0] (or float('-inf')).", "Try a list with only negative numbers."),

    ('''
def fib(n, memo={}):
    if n < 2:
        return n
    if n in memo:
        return memo[n]
    return fib(n - 1) + fib(n - 2)  @@
''', "The result is never stored in memo, so it's still exponential time. "
     "memo[n] = fib(n - 1) + fib(n - 2), then return memo[n].", "When does memo get filled?"),

    ('''
def reverse_list(xs):
    i, j = 0, len(xs)  @@
    while i < j:
        xs[i], xs[j] = xs[j], xs[i]
        i += 1
        j -= 1
    return xs
''', "j starts at len(xs), one past the last index, so xs[j] raises IndexError. Start at len(xs) - 1.",
     "What's the last valid index?"),

    ('''
def has_cycle(head):
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next  @@
        if slow is fast:
            return True
    return False
''', "Floyd's algorithm needs fast to move two steps (fast = fast.next.next); moving one step, fast and slow are "
     "always together, so it reports a cycle immediately.", "How far apart do slow and fast get?"),

    ('''
def merge(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out  @@
''', "When one list runs out, the loop stops and the rest of the other list is dropped: merge([1], [2, 3]) "
     "returns [1, 2]. Return out + a[i:] + b[j:].", "What happens to the leftovers?"),

    ('''
def two_sum(nums, target):
    seen = {}
    for i, x in enumerate(nums):
        seen[x] = i  @@
        if target - x in seen:
            return (seen[target - x], i)
''', "x is added to seen before the check, so x can pair with itself: two_sum([3, 5], 6) returns (0, 0). "
     "Check first, then store.", "Can an item be matched with itself?"),
]


def algo_bug():
    code, why, hint = random.choice(ALGO_BUGS)
    return bug_question(code, why, hint)


def algorithm_question():
    return random.choice(ALGOS)() if random.random() < 0.75 else algo_bug()
