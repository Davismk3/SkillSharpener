"""Model answers for the Python write-code questions, with a comment explaining every line.

coding.annotate() matches these to the questions by their code (comments ignored), so the code lines here must
stay identical to the model answers in python_questions.py and python_algorithms.py."""

ANNOTATED = [
    # ---------- python_questions.py ----------
    r"""
# s.split() breaks the string on whitespace into a list of words,
# [::-1] is a slice with step -1, which makes a reversed copy,
# and " ".join(...) glues the words back together with one space each
result = " ".join(s.split()[::-1])
""",
    r"""
# start with an empty dict: word -> how many times we've seen it
counts = {}
# visit every word in the list, in order
for w in words:
    # .get(w, 0) returns the current count, or 0 if w is new
    # (plain counts[w] would raise KeyError the first time); then add 1
    counts[w] = counts.get(w, 0) + 1

# shorter: collections.Counter does exactly this counting for you
# or: from collections import Counter; counts = Counter(words)
""",
    r"""
# a list comprehension: [expression for item in list if condition]
# keeps only the n where n % 2 == 0 (even), and collects n * n for each
result = [n * n for n in nums if n % 2 == 0]
""",
    r"""
# {**a, **b} unpacks a's pairs, then b's pairs, into a brand-new dict;
# a key that's in both is written twice and the later one (b's) wins,
# and since it's a new dict, a and b themselves are untouched
merged = {**a, **b}
# the | operator on dicts does the same thing
# or: merged = a | b   (Python 3.9+)
""",
    r"""
# a nested comprehension: the for clauses read left to right like nested
# loops (for row in rows: for x in row:), and each x is collected in order
flat = [x for row in rows for x in row]
""",
    r"""
# define a function that takes one argument, the string s
def is_palindrome(s):
    # lowercase it so that "Racecar" compares equal to its reverse
    s = s.lower()
    # s[::-1] is s reversed; == compares the two strings character by character
    return s == s[::-1]
""",
    r"""
# sorted() returns a new sorted list (people itself is unchanged);
# key=lambda p: p[1] sorts each (name, age) tuple by its age (index 1),
# and reverse=True puts the biggest age (oldest) first
result = sorted(people, key=lambda p: p[1], reverse=True)
""",
    r"""
# dict.fromkeys(xs) makes a dict with each item of xs as a key; dict keys
# are unique and keep insertion order, so duplicates vanish and the first
# occurrence order is kept; list(...) turns the keys back into a list
result = list(dict.fromkeys(xs))

# or:
# a set to remember which items we've already kept
seen = set()
# for each x: if it's in seen, skip it; otherwise seen.add(x) runs (it
# returns None, which is falsy), so "not (...)" is True and x is kept
result = [x for x in xs if not (x in seen or seen.add(x))]
""",
    r"""
# range(len(nums)) gives every index 0..n-1; key=lambda i: nums[i] makes max
# compare the indexes by the values they point at; on ties max returns the
# first one it saw, which is the first index
idx = max(range(len(nums)), key=lambda i: nums[i])
# max(nums) finds the biggest value; .index() finds its first position
# or: idx = nums.index(max(nums))
""",
    r"""
# a dict comprehension: d.items() yields (key, value) pairs; for each pair
# make a new entry with the roles swapped, value -> key
inv = {v: k for k, v in d.items()}
""",
    r"""
# define fib, which returns a list of the first n Fibonacci numbers
def fib(n):
    # out collects the answer; a and b are two consecutive Fibonacci
    # numbers, starting from 0 and 1
    out, a, b = [], 0, 1
    # repeat n times (_ means we don't need the loop counter)
    for _ in range(n):
        # record the current number
        out.append(a)
        # slide forward one step; the right side is computed first,
        # so this uses the old a and b (no temporary variable needed)
        a, b = b, a + b
    # the list of n numbers
    return out
""",
    r"""
# define chunks: split xs into pieces of length n
def chunks(xs, n):
    # range(0, len(xs), n) gives the start of every piece: 0, n, 2n, ...;
    # xs[i:i + n] slices one piece, and slicing past the end just stops
    # early, so the last piece can be shorter
    return [xs[i:i + n] for i in range(0, len(xs), n)]
""",
    r"""
# zip pairs the two lists item by item: (names[0], scores[0]), ...;
# dict(...) turns a sequence of (key, value) pairs into a dict
table = dict(zip(names, scores))
""",
    r"""
# zip(*m) unpacks the rows as separate arguments, so zip groups the 1st items
# of every row, then the 2nd items, ...: those are the columns (as tuples);
# list(col) turns each column tuple into a list, and the columns become rows
t = [list(col) for col in zip(*m)]
""",
    r"""
# sorted() calls key on every word and sorts by the results; tuples compare
# item by item, so (len(w), w) sorts by length first and alphabetically
# when two words have the same length
key = lambda w: (len(w), w)
""",
    r"""
# lowercase s so capital vowels count too; for each character,
# ch in "aeiou" is True or False, and sum() counts True as 1, False as 0
n = sum(ch in "aeiou" for ch in s.lower())
""",
    r"""
# accumulate yields running totals: nums[0], nums[0] + nums[1], ...
from itertools import accumulate
# it's a lazy iterator, so list(...) collects the totals into a list
totals = list(accumulate(nums))

# or a loop keeping a running sum
""",
    r"""
# a decorator is a function that takes a function and returns a new one
def twice(f):
    # the replacement; *args, **kwargs accept any arguments at all
    def wrapper(*args, **kwargs):
        # first call: run f and ignore its result
        f(*args, **kwargs)
        # second call: run f again and return what it returns
        return f(*args, **kwargs)
    # @twice replaces the decorated function with this wrapper
    return wrapper
""",

    # ---------- python_algorithms.py ----------
    r"""
# xs is sorted; return the index of target, or -1 if it's missing
def binary_search(xs, target):
    # the search window: target can only be between indexes lo and hi
    lo, hi = 0, len(xs) - 1
    # keep going while the window holds at least one item
    while lo <= hi:
        # the middle of the window (// is integer division)
        mid = (lo + hi) // 2
        # found it
        if xs[mid] == target:
            # its index is the answer
            return mid
        # the middle is too small, so target must be to the right
        if xs[mid] < target:
            # mid is ruled out too, so the window starts after it
            lo = mid + 1
        # the middle is too big, so target must be to the left
        else:
            # the window now ends just before mid
            hi = mid - 1
    # the window is empty: target isn't in xs
    return -1
""",
    r"""
# insertion sort: grow a sorted part on the left, one item at a time
def my_sort(xs):
    # xs[:] is a copy, so the caller's list isn't changed
    xs = xs[:]
    # xs[0] alone is already "sorted"; insert each later item into place
    for i in range(1, len(xs)):
        # key is the item to insert; j walks left through the sorted part
        key, j = xs[i], i - 1
        # while there are items left of the gap that are bigger than key
        while j >= 0 and xs[j] > key:
            # shift the bigger item one place right (into the gap)
            xs[j + 1] = xs[j]
            # and look at the next item to the left
            j -= 1
        # xs[j] <= key (or j is -1), so key belongs right after it
        xs[j + 1] = key
    # the whole list is now sorted
    return xs
""",
    r"""
# quicksort: split around a pivot, sort the two sides recursively
def quicksort(xs):
    # base case: a list of 0 or 1 items is already sorted
    if len(xs) <= 1:
        # so return it unchanged
        return xs
    # choose the first item as the pivot
    pivot = xs[0]
    # everything smaller than the pivot (sorted), then the pivot itself,
    return (quicksort([x for x in xs[1:] if x < pivot]) + [pivot]
            # then everything else, >= pivot (sorted); duplicates go here
            + quicksort([x for x in xs[1:] if x >= pivot]))
""",
    r"""
# merge two sorted lists into one sorted list in O(len(a) + len(b))
def merge(a, b):
    # i points into a, j points into b: the next items not yet taken
    i = j = 0
    # the merged result
    out = []
    # while both lists still have items left
    while i < len(a) and j < len(b):
        # a's front item is the smaller (<= keeps equal items stable)
        if a[i] <= b[j]:
            # take it and move a's pointer forward
            out.append(a[i]); i += 1
        # b's front item is smaller
        else:
            # take it and move b's pointer forward
            out.append(b[j]); j += 1
    # one list ran out; the rest of the other is already sorted, add it
    return out + a[i:] + b[j:]
""",
    r"""
# find i < j with nums[i] + nums[j] == target, in one pass
def two_sum(nums, target):
    # numbers seen so far, mapped to their index
    seen = {}   # value -> index
    # enumerate gives each index j together with its value x
    for j, x in enumerate(nums):
        # x needs a partner worth target - x; did an earlier item have it?
        if target - x in seen:
            # yes: the partner's index comes first, then ours
            return (seen[target - x], j)
        # store x only after checking, so x can't pair with itself
        seen[x] = j
""",
    r"""
# are the brackets in s balanced and properly nested?
def is_valid(s):
    # each closing bracket mapped to the opening bracket it needs
    pairs = {')': '(', ']': '[', '}': '{'}
    # openers waiting to be closed; the most recent one is at the end
    stack = []
    # look at each character in order
    for c in s:
        # an opening bracket: remember it
        if c in '([{':
            # push it; it waits for its matching closer
            stack.append(c)
        # a closer: it must match the most recent unclosed opener;
        # fail if nothing is open, or the popped opener is the wrong kind
        elif not stack or stack.pop() != pairs[c]:
            # a closer with no partner, or the wrong partner: invalid
            return False
    # valid only if every opener got closed (the stack is empty)
    return not stack
""",
    r"""
# Kadane's algorithm: the best sum of a run of consecutive items
def max_subarray(nums):
    # best: best sum found anywhere; cur: best sum of a run ending here
    best = cur = nums[0]
    # walk through the remaining items
    for x in nums[1:]:
        # either extend the run that ended at the previous item, or start
        # a new run at x, whichever gives the bigger sum
        cur = max(x, cur + x)
        # remember the best run seen so far
        best = max(best, cur)
    # the largest sum of any non-empty run
    return best
""",
    r"""
# the classic FizzBuzz, returned as a list of strings
def fizzbuzz(n):
    # the answers, one per number
    out = []
    # 1 to n inclusive (range stops before its end, hence n + 1)
    for i in range(1, n + 1):
        # divisible by 15 means by both 3 and 5; it must be checked first,
        # or the 3 test below would catch it and print only "Fizz"
        if i % 15 == 0:
            # both words together
            out.append('FizzBuzz')
        # divisible by 3 (but not 5)
        elif i % 3 == 0:
            # multiples of 3 say Fizz
            out.append('Fizz')
        # divisible by 5 (but not 3)
        elif i % 5 == 0:
            # multiples of 5 say Buzz
            out.append('Buzz')
        # neither: the number itself, as a string
        else:
            # str(i) converts the int to text, e.g. 7 -> '7'
            out.append(str(i))
    # the full list
    return out
""",
    r"""
# Euclid's algorithm for the greatest common divisor
def gcd(a, b):
    # when b reaches 0, a holds the answer
    while b:
        # gcd(a, b) == gcd(b, a % b): replace the pair with a smaller one
        # (both right-hand values are computed before either is assigned)
        a, b = b, a % b
    # gcd(a, 0) is a
    return a
""",
    r"""
# trial division up to sqrt(n)
def is_prime(n):
    # 1, 0 and negative numbers are not prime by definition
    if n < 2:
        # so answer False straight away
        return False
    # the first divisor to try
    d = 2
    # any factor pair has one side <= sqrt(n), so stop once d * d > n
    while d * d <= n:
        # d divides n evenly: n has a factor, so it's not prime
        if n % d == 0:
            # so stop early with False
            return False
        # try the next divisor
        d += 1
    # no divisor found
    return True
""",
    r"""
# rotate right by k: the last k items move to the front
def rotate(xs, k):
    # an empty list rotates to an empty list (and len 0 would break the %)
    if not xs:
        # nothing to rotate
        return []
    # rotating by len(xs) changes nothing, so only k mod len(xs) matters
    k %= len(xs)
    # the last k items, then everything before them (when k == 0 this is
    # xs[0:] + xs[:0], the whole list plus nothing)
    return xs[-k:] + xs[:-k]
""",
    r"""
# nums has every number 0..n except one
def missing_number(nums):
    # one is missing, so the full range 0..n has n = len(nums) + 1 values;
    # n here is the largest number that should be there
    n = len(nums)
    # 0 + 1 + ... + n = n(n + 1)/2; subtracting what's present leaves the
    # missing one (// keeps it an int)
    return n * (n + 1) // 2 - sum(nums)
""",
    r"""
# move the zeros to the end, keeping the other items in order
def move_zeros(nums):
    # the non-zero items, in their original order
    nonzero = [x for x in nums if x != 0]
    # then as many zeros as were removed ([0] * k is a list of k zeros)
    return nonzero + [0] * (len(nums) - len(nonzero))
""",
    r"""
# the longest string that every word starts with
def longest_common_prefix(words):
    # no words: no prefix
    if not words:
        # the empty string
        return ''
    # the prefix can't be longer than the first word, so start with it
    prefix = words[0]
    # check it against each other word
    for w in words[1:]:
        # while w doesn't start with the prefix, drop its last character
        # ("".startswith works for anything, so this always stops)
        while not w.startswith(prefix):
            # prefix[:-1] is the prefix without its last character
            prefix = prefix[:-1]
    # what's left is common to every word
    return prefix
""",
    r"""
# Counter counts how many times each item appears
from collections import Counter

# index of the first character that occurs exactly once, else -1
def first_unique(s):
    # first pass: character -> number of occurrences
    counts = Counter(s)
    # second pass, in order: i is the index, c the character
    for i, c in enumerate(s):
        # the first character that appears only once is the answer
        if counts[c] == 1:
            # return its index (the earliest, since we scan left to right)
            return i
    # every character repeats
    return -1
""",
    r"""
# ways to climb n steps taking 1 or 2 at a time
def climb_stairs(n):
    # there is 1 way to be at step 0 and 1 way to reach step 1
    a, b = 1, 1   # ways to reach steps i and i + 1
    # advance n times; ways(i + 2) = ways(i + 1) + ways(i), because the
    # last move onto step i + 2 was either a 1-step or a 2-step
    for _ in range(n):
        # slide the pair forward: (ways(i + 1), ways(i + 2))
        a, b = b, a + b
    # after n steps, a holds ways(n)
    return a
""",
    r"""
# the first n rows of Pascal's triangle
def pascal(n):
    # rows built so far
    rows = []
    # row i has i + 1 numbers
    for i in range(n):
        # start with all 1s (the two edges are always 1)
        row = [1] * (i + 1)
        # fill in the inside positions 1..i-1
        for j in range(1, i):
            # each inside number is the sum of the two numbers above it
            row[j] = rows[-1][j - 1] + rows[-1][j]
        # the row is done
        rows.append(row)
    # all n rows
    return rows
""",
    r"""
# best profit from one buy followed by one later sell
def max_profit(prices):
    # best profit so far (0 = don't trade); lowest price seen so far
    best, low = 0, float('inf')
    # go through the days in order
    for p in prices:
        # the cheapest day to have bought on, up to and including today
        low = min(low, p)
        # profit if we sell today after buying at that low; keep the best
        best = max(best, p - low)
    # 0 if prices only ever went down
    return best
""",
    r"""
# merge overlapping [start, end] intervals
def merge_intervals(intervals):
    # the merged intervals, kept sorted by start
    merged = []
    # sorting by start means overlaps can only be with the last merged one
    for start, end in sorted(intervals):
        # it starts before (or exactly where) the last merged one ends
        if merged and start <= merged[-1][1]:
            # overlap: extend the last interval to cover this one too
            merged[-1][1] = max(merged[-1][1], end)
        # no overlap (or nothing merged yet)
        else:
            # start a new interval (as a new list, so it can be extended)
            merged.append([start, end])
    # all merged intervals, in order
    return merged
""",
    r"""
# out[i] = product of every number except nums[i], without division
def product_except_self(nums):
    # one slot per number, filled in two passes
    out = [1] * len(nums)
    # product of everything to the left of i (nothing yet: 1)
    left = 1
    # left to right
    for i in range(len(nums)):
        # store the product of everything left of i
        out[i] = left
        # include nums[i] for the positions after it
        left *= nums[i]
    # product of everything to the right of i
    right = 1
    # right to left
    for i in reversed(range(len(nums))):
        # left product times right product: everything except nums[i]
        out[i] *= right
        # include nums[i] for the positions before it
        right *= nums[i]
    # done in O(n) with no division (so zeros are fine)
    return out
""",
    r"""
# every number appears twice except one
def single_number(nums):
    # XOR of nothing is 0
    result = 0
    # XOR everything together
    for x in nums:
        # x ^ x == 0 and x ^ 0 == x, and order doesn't matter, so the
        # pairs cancel out and only the single number remains
        result ^= x
    # O(n) time, O(1) extra space
    return result
""",
    r"""
# the value that appears more than half the time
def majority(nums):
    # Boyer-Moore voting: O(n) time, O(1) space
    # count: the candidate's current lead; candidate: current guess
    count, candidate = 0, None
    # go through every value
    for x in nums:
        # the lead is gone: x becomes the new candidate
        if count == 0:
            # x becomes the new guess
            candidate = x
        # a vote for the candidate adds 1, any other value cancels 1; the
        # majority outnumbers all others combined, so it survives at the end
        count += 1 if x == candidate else -1
    # the majority value
    return candidate
""",
    r"""
# is n 1, 2, 4, 8, ...?
def is_power_of_two(n):
    # a power of two has exactly one 1 bit; n - 1 flips that bit and all
    # bits below it, so n & (n - 1) is 0 only for powers of two; n > 0
    # rules out 0 and negatives (in Python & binds tighter than ==)
    return n > 0 and n & (n - 1) == 0
""",
    r"""
# palindrome check that ignores punctuation, spaces and case
def is_clean_palindrome(s):
    # keep only letters and digits (isalnum), lowercased
    kept = [c.lower() for c in s if c.isalnum()]
    # a palindrome reads the same reversed
    return kept == kept[::-1]
""",
    r"""
# flatten lists nested to any depth
def deep_flatten(x):
    # the flat result
    out = []
    # look at each item of this level
    for item in x:
        # a list inside: flatten it the same way (recursion)
        if isinstance(item, list):
            # and add all of its flattened items
            out += deep_flatten(item)
        # a plain item
        else:
            # keep it as is
            out.append(item)
    # the items of this level, flattened, in order
    return out
""",
    r"""
# run-length encoding: "aaabcc" -> "a3b1c2"
def rle(s):
    # out: the encoding so far; i: start of the current run
    out, i = '', 0
    # until every character has been encoded
    while i < len(s):
        # j looks for the end of the run that starts at i
        j = i
        # move j forward while the characters match s[i]
        while j < len(s) and s[j] == s[i]:
            # one more character in the run
            j += 1
        # the run is s[i:j]: write its character and its length
        out += s[i] + str(j - i)
        # the next run starts where this one ended
        i = j
    # the whole encoding
    return out
""",
    r"""
# longest run going up by exactly 1 each step
def longest_run(nums):
    # best: longest run found; cur: length of the run ending here
    best = cur = 0
    # i: index, x: value
    for i, x in enumerate(nums):
        # x continues the run if it's exactly 1 more than the previous item;
        # otherwise a new run of length 1 starts at x
        cur = cur + 1 if i > 0 and x == nums[i - 1] + 1 else 1
        # remember the longest
        best = max(best, cur)
    # 0 for an empty list (the loop never runs)
    return best
""",
    r"""
# sliding window: longest substring with no repeated character
def longest_unique(s):
    # where each character was last seen
    last = {}   # char -> last index seen
    # start: left edge of the window; best: longest window so far
    start = best = 0
    # extend the window one character at a time
    for i, c in enumerate(s):
        # c already appears inside the window (at or after start)
        if last.get(c, -1) >= start:
            # move the window's left edge just past that earlier c
            start = last[c] + 1
        # record c's newest position
        last[c] = i
        # the window s[start:i + 1] has no repeats; i - start + 1 is its length
        best = max(best, i - start + 1)
    # the longest window found
    return best
""",
    r"""
# matrix items in clockwise spiral order
def spiral(m):
    # the items in spiral order
    out = []
    # until no rows are left
    while m:
        # the top row, left to right (pop removes it from m)
        out += m.pop(0)          # take the top row
        # zip(*m) gives the columns; reversing their order rotates the matrix
        # counter-clockwise, which brings the right edge (read top to bottom)
        # up to become the next top row
        m = [list(r) for r in zip(*m)][::-1]   # rotate the rest counter-clockwise
    # every item, once
    return out
""",
    r"""
# Counter counts how many times each item appears
from collections import Counter

# same letters, same number of times?
def anagrams(a, b):
    # two Counters are equal when every letter has the same count
    return Counter(a) == Counter(b)
""",
]

# ---------- python_questions.py: concept questions ----------
ANNOTATED += [
    r"""
# define a function taking the two objects to compare
def same_object(a, b):
    # `is` compares identity (are these the same object in memory?), while
    # == compares values, so two separate equal lists are == but not `is`
    return a is b
""",
    r"""
# build a set once: checking x in a set is a hash lookup, O(1) on average
banned_set = set(banned)
# keep each word (in order) that isn't in the set; with the original list,
# every `in` check would scan the whole banned list, O(len(banned))
allowed = [w for w in words if w not in banned_set]
""",
    r"""
# a plain class
class Temp:
    # the regular constructor: called as Temp(celsius)
    def __init__(self, celsius):
        # store the temperature on the instance
        self.celsius = celsius

    # classmethod: Python passes the class itself as the first argument
    @classmethod
    # cls is Temp here, or a subclass when called as Sub.from_fahrenheit(...)
    def from_fahrenheit(cls, f):
        # convert to Celsius and build an instance of whatever class cls is:
        # an "alternative constructor"
        return cls((f - 32) * 5 / 9)

    # staticmethod: no automatic first argument at all (no self, no cls)
    @staticmethod
    # just a function that lives in the class's namespace
    def c_to_f(c):
        # plain arithmetic; it needs nothing from the class or an instance
        return c * 9 / 5 + 32
""",
    r"""
# any class with __enter__ and __exit__ works with `with`
class Tracker:
    # runs when the with block starts
    def __enter__(self):
        # record that we got here
        self.entered = True
        # what `with Tracker() as t` binds to t
        return self

    # runs when the block ends, normally or because of an exception; the
    # three arguments describe the exception (all None if there wasn't one)
    def __exit__(self, exc_type, exc_value, traceback):
        # record that cleanup ran (it runs even if the block raised)
        self.exited = True
        # False means "don't swallow the exception": it keeps propagating
        # (returning True would silently hide it)
        return False
""",
    r"""
# a function containing yield is a generator function: calling it returns
# a generator object, and the body only runs as values are requested
def countdown(n):
    # keep producing values until we reach 0
    while n > 0:
        # hand n to the caller and pause here until the next value is wanted
        yield n
        # resume here: move on to the next number
        n -= 1
""",
    r"""
# extend adds each item of ys to xs, in place (xs.append(ys) would add the
# whole list ys as ONE item: [1, 2, [3, 4]])
xs.extend(ys)
""",
    r"""
# tuple(coords) is an immutable, hashable copy of the list, so it can be a
# dict key; a list key would raise TypeError: unhashable type: 'list'
seen = {tuple(coords): True}
""",
    r"""
# the program's entry point
def main():
    # the work it does (here just a value to return)
    return 'ran'

# Python sets __name__ to "__main__" only in the file you run directly;
# when the file is imported, __name__ is the module's name instead
if __name__ == "__main__":
    # so this call happens when run as a script, never on import
    main()
""",
    r"""
# iter(d) iterates over d's keys in insertion order (guaranteed since
# Python 3.7); next(...) takes just the first one without building a list
first_key = next(iter(d))
# list(d) makes a list of all the keys, then [0] takes the first
# or: first_key = list(d)[0]
""",
    r"""
# lru_cache remembers the result for each argument it has seen
from functools import lru_cache

# maxsize=None means the cache never forgets (no size limit)
@lru_cache(maxsize=None)
# the naive recursive definition: now each fib(k) is computed only once,
# so fib(80) takes 81 real calls instead of about 10^16
def fib(n):
    # fib(0) = 0, fib(1) = 1, otherwise the sum of the previous two
    return n if n < 2 else fib(n - 1) + fib(n - 2)
""",
    r"""
# dataclass writes __init__, __repr__ and __eq__ for you
from dataclasses import dataclass

# apply it to the class
@dataclass
# the generated __init__ is Point(x=0.0, y=0.0)
class Point:
    # a field: name, type annotation, default value
    x: float = 0.0
    # a second field; fields without defaults would have to come first
    y: float = 0.0
""",
    r"""
# a factory: each call makes a fresh, independent counter
def make_counter():
    # the state lives in this call's local variable
    count = 0
    # the inner function is a closure: it remembers this call's count
    def step():
        # without nonlocal, count += 1 would make count a NEW local of
        # step (and fail); nonlocal rebinds make_counter's variable
        nonlocal count
        # add one to the shared count
        count += 1
        # 1, 2, 3, ... on successive calls
        return count
    # hand back the function itself (not a call)
    return step
""",
    r"""
# the copy module has shallow and deep copies
import copy
# deepcopy copies the outer list AND every list inside it, recursively, so
# nothing is shared with grid (grid[:] would copy only the outer list)
clone = copy.deepcopy(grid)
# copying each row by hand works for exactly two levels of nesting
# or: clone = [row[:] for row in grid]
""",
    r"""
# a pool of worker threads behind a simple interface
from concurrent.futures import ThreadPoolExecutor

# start 8 threads; the with block waits for them all and shuts the pool down
with ThreadPoolExecutor(max_workers=8) as pool:
    # pool.map runs fetch(url) for every url on the threads and yields the
    # results in the same order as urls; list(...) collects them. The GIL
    # is released while a thread waits on the network, so they overlap
    results = list(pool.map(fetch, urls))
""",
    r"""
# a generator expression (no square brackets) feeds sum one square at a
# time, so no temporary list of all the squares is ever built
total = sum(x * x for x in nums)
""",
    r"""
# parameters after a bare * are keyword-only: callers must write port=...
# and timeout=...; connect("a", 1) raises TypeError
def connect(host, *, port=80, timeout=5):
    # return all three as a tuple
    return (host, port, timeout)
""",
    r"""
# enumerate(names) yields (index, name) pairs starting at 0; the f-string
# builds text like "0: ann" from each pair
labels = [f"{i}: {name}" for i, name in enumerate(names)]
""",
    r"""
# a function with one argument
def describe(x):
    # None is a singleton, so test it with `is`; a falsy test (if not x)
    # would also catch 0, '' and [], which are real values
    if x is None:
        # only None counts as missing
        return 'missing'
    # everything else, falsy or not, is present
    return 'present'
""",
    r"""
# *args in a call spreads the tuple into separate positional arguments,
# so pow(*(2, 10)) is pow(2, 10) = 1024
result = pow(*args)
""",
]
