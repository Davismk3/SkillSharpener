"""Small LeetCode-style algorithm questions for the C++ mode.

C++ can't be compiled in the browser, so the algorithm questions are:
  fill in the blank - a classic algorithm with one expression missing. The answer is translated to Python and
                      run inside a Python twin of the algorithm on test inputs, so any equivalent expression counts.
  find the bug      - a classic algorithm with one broken line
  what does it print - checked by compiling and running (tools/check_cpp.py)
  write with the STL - checked for the key pieces, like the other C++ write questions
"""
import copy
import random
import re

from coding import TookTooLong, bug_question, call_limited, pattern_code_question, squash
from rich import code_block
from question import CORRECT, INCORRECT, RETRY, Question

BLANK = "____"


class Strict(list):
    """A list that refuses negative indexes, like a C++ vector (Python would quietly wrap around)."""
    def _check(self, i):
        if isinstance(i, int) and i < 0:
            raise IndexError(f"index {i} is out of bounds (C++ has no negative indexes)")

    def __getitem__(self, i):
        self._check(i)
        return super().__getitem__(i)

    def __setitem__(self, i, value):
        self._check(i)
        super().__setitem__(i, value)


def cpp_to_python(expr):
    """Translate a simple C++ expression to Python, or None if it uses something we can't check."""
    e = expr.strip().rstrip(";").strip()
    if not e or re.search(r"\?|\+\+|--|->|\bnew\b|static_cast|[;{}]|\(\s*(int|long|double|size_t|unsigned)\s*\)", e):
        return None
    if re.search(r"(?<![=!<>])=(?!=)", e):  # an assignment, not a comparison
        return None
    if re.search(r"(?<!&)&(?!&)|(?<!\|)\|(?!\|)|\^", e) and re.search(r"==|!=|<|>", e):
        return None  # C++ and Python disagree on the precedence of & | ^ vs comparisons
    e = re.sub(r"\bstd::", "", e)
    e = re.sub(r"\b(\w+)\.size\(\)", r"len(\1)", e)
    e = re.sub(r"\b(\w+)\.empty\(\)", r"(len(\1) == 0)", e)
    e = re.sub(r"\b(\w+)\.back\(\)", r"\1[-1]", e)
    e = re.sub(r"\b(\w+)\.front\(\)", r"\1[0]", e)
    e = re.sub(r"\b(\w+)\.at\(([^()]*)\)", r"\1[\2]", e)
    e = re.sub(r"\b(\w+)\.count\(([^()]*)\)", r"((\2) in \1)", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\btrue\b", "True", e)
    e = re.sub(r"\bfalse\b", "False", e)
    e = re.sub(r"(?<![/])/(?![/])", "//", e)  # int division (the tests use non-negative numbers)
    if re.search(r"\.\s*[A-Za-z_]|::", e):  # some other method call
        return None
    try:
        compile(e, "<answer>", "eval")
    except SyntaxError:
        return None
    return e


def fill_question(code, twin, function, inputs, ref, answers, why, hint=None):
    """code: C++ with ____ where the answer goes. twin: the same algorithm in Python with {B} for the answer.
    inputs() -> list of argument tuples; ref: a correct Python solution; answers: accepted spellings, first shown."""
    prompt = f"Fill in the blank {BLANK} (one expression):\n\n{code_block(code.strip(chr(10)), 'cpp')}\n\n{BLANK} = ?: "
    best = answers[0]
    answer = f"\n\nCorrect answer: `{best}`. {why}"

    def strict(value):
        return Strict(strict(v) for v in value) if isinstance(value, list) else value

    def grade(response):
        answer = response.strip().rstrip(";").strip()
        if not answer:
            return RETRY, "Type the missing expression."
        if squash(answer) in {squash(a) for a in answers}:
            return CORRECT, f"Correct! {why}"
        python = cpp_to_python(answer)
        if python is None:
            return INCORRECT, f"Incorrect: that doesn't match the expected expression, and I couldn't run it to check.{answer}"
        namespace = {"INT_MAX": 2**31 - 1, "INT_MIN": -2**31, "Strict": Strict}
        try:
            exec(twin.replace("{B}", f"({python})"), namespace)
            for args in inputs():
                expected = ref(*copy.deepcopy(args))
                got = call_limited(namespace[function], *[strict(copy.deepcopy(a)) for a in args])
                if got != expected:
                    shown = ", ".join(repr(a) for a in args)
                    return INCORRECT, f"Incorrect: with that, `{function}({shown})` gives `{got!r}`, not `{expected!r}`.{answer}"
        except TookTooLong:
            return INCORRECT, f"Incorrect: with that, the loop never ends.{answer}"
        except NameError as e:
            return INCORRECT, f"Incorrect: `{e.name}` isn't a variable in this code.{answer}"
        except Exception as e:
            return INCORRECT, f"Incorrect: with that, it fails ({type(e).__name__}: {e}).{answer}"
        return CORRECT, f"Correct! (it passed the tests; the usual way is `{best}`) {why}"

    question = Question(prompt, grade, hint)
    question.accepted = answers  # tools/check_cpp.py compiles the code with these filled in
    question.reveal = code_block(code.strip(chr(10)).replace(BLANK, best), "cpp")  # Reveal code: the filled-in code
    return question


def nonneg(n, hi=20):
    return [random.randint(0, hi) for _ in range(n)]


def sorted_unique(n):
    return sorted(random.sample(range(0, 60), n))


def search_inputs():
    out = []
    for xs in (sorted_unique(9), sorted_unique(1), sorted_unique(6), sorted_unique(2)):
        out += [(xs, xs[0]), (xs, xs[-1]), (xs, xs[len(xs) // 2]), (xs, 99), (xs, -1)]
    return out + [([], 4)]


def ref_search(v, target):
    return v.index(target) if target in v else -1


def ref_brackets(s):
    stack, pairs = [], {")": "(", "]": "[", "}": "{"}
    for c in s:
        if c in "([{":
            stack.append(c)
        elif not stack or stack.pop() != pairs[c]:
            return False
    return not stack


def ref_two_sum(v, target):
    for j in range(len(v)):
        for i in range(j):
            if v[i] + v[j] == target:
                return (i, j)
    return (-1, -1)


SEARCH_CPP = '''
int binary_search(const std::vector<int>& v, int target) {
    int lo = 0, hi = (int)v.size() - 1;
    while (LOOP) {
        int mid = MID;
        if (v[mid] == target) return mid;
        if (v[mid] < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}'''
SEARCH_TWIN = '''
def binary_search(v, target):
    lo, hi = 0, len(v) - 1
    while LOOP:
        mid = MID
        if v[mid] == target:
            return mid
        if v[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
'''

FILLS = [
    lambda: fill_question(
        SEARCH_CPP.replace("LOOP", "lo <= hi").replace("MID", BLANK),
        SEARCH_TWIN.replace("LOOP", "lo <= hi").replace("MID", "{B}"), "binary_search", search_inputs, ref_search,
        ["lo + (hi - lo) / 2", "(lo + hi) / 2", "(hi + lo) / 2"],
        "The middle of [lo, hi]. lo + (hi - lo) / 2 can't overflow; (lo + hi) / 2 can when lo + hi > INT_MAX.",
        "Halfway between lo and hi."),
    lambda: fill_question(
        SEARCH_CPP.replace("LOOP", BLANK).replace("MID", "lo + (hi - lo) / 2"),
        SEARCH_TWIN.replace("LOOP", "{B}").replace("MID", "lo + (hi - lo) // 2"), "binary_search", search_inputs, ref_search,
        ["lo <= hi"], "hi = mid - 1 means the window [lo, hi] includes both ends, so a one-item window (lo == hi) still needs checking.",
        "Is hi inside the window or one past it?"),
    lambda: fill_question('''
int max_subarray(const std::vector<int>& v) {
    int best = v[0], cur = v[0];
    for (size_t i = 1; i < v.size(); ++i) {
        cur = ____;
        best = std::max(best, cur);
    }
    return best;
}''', '''
def max_subarray(v):
    best = cur = v[0]
    for i in range(1, len(v)):
        cur = {B}
        best = max(best, cur)
    return best
''', "max_subarray", lambda: [([random.randint(-9, 9) for _ in range(8)],), ([-3, -1, -2],), ([5],), ([-2, 1, -3, 4, -1, 2, 1, -5, 4],)],
        lambda v: max(sum(v[i:j]) for i in range(len(v)) for j in range(i + 1, len(v) + 1)),
        ["std::max(v[i], cur + v[i])", "std::max(cur + v[i], v[i])", "max(v[i], cur + v[i])", "max(cur + v[i], v[i])"],
        "Kadane: the best run ending at i either extends the run ending at i - 1 or starts fresh at v[i].",
        "Extend the current run, or start a new one here?"),
    lambda: fill_question('''
bool is_palindrome(const std::string& s) {
    int i = 0, j = (int)s.size() - 1;
    while (____) {
        if (s[i] != s[j]) return false;
        ++i;
        --j;
    }
    return true;
}''', '''
def is_palindrome(s):
    i, j = 0, len(s) - 1
    while {B}:
        if s[i] != s[j]:
            return False
        i += 1
        j -= 1
    return True
''', "is_palindrome", lambda: [(w,) for w in ["racecar", "abba", "abca", "", "a", "ab", "aa", "abcba", "abcda"]],
        lambda s: s == s[::-1], ["i < j"], "Two pointers walk inward until they meet (i <= j also works; the middle char matches itself).",
        "When have the pointers checked everything?"),
    lambda: fill_question('''
void bubble_sort(std::vector<int>& v) {
    for (size_t i = 0; i < v.size(); ++i)
        for (size_t j = 0; j + 1 < v.size() - i; ++j)
            if (____) std::swap(v[j], v[j + 1]);
}''', '''
def bubble_sort(v):
    for i in range(len(v)):
        j = 0
        while j + 1 < len(v) - i:
            if {B}:
                v[j], v[j + 1] = v[j + 1], v[j]
            j += 1
    return v
''', "bubble_sort", lambda: [(nonneg(8),), ([],), ([1],), ([3, 2, 1],), (nonneg(10, 5),)], sorted,
        ["v[j] > v[j + 1]", "v[j + 1] < v[j]"], "Swap neighbors that are out of order; each pass bubbles the largest remaining item to the end.",
        "When are two neighbors in the wrong order (ascending)?"),
    lambda: fill_question('''
int gcd(int a, int b) {
    return b == 0 ? a : gcd(b, ____);
}''', '''
def gcd(a, b):
    return a if b == 0 else gcd(b, {B})
''', "gcd", lambda: [(48, 18), (17, 5), (0, 7), (7, 0), (100, 75), (random.randint(1, 300), random.randint(1, 300))],
        lambda a, b: __import__("math").gcd(a, b), ["a % b"], "Euclid: gcd(a, b) = gcd(b, a mod b).", "What's left over after dividing a by b?"),
    lambda: fill_question('''
long long fib(int n) {
    std::vector<long long> dp(n + 2);
    dp[0] = 0;
    dp[1] = 1;
    for (int i = 2; i <= n; ++i) dp[i] = ____;
    return dp[n];
}''', '''
def fib(n):
    dp = Strict([0] * (n + 2))
    dp[1] = 1
    for i in range(2, n + 1):
        dp[i] = {B}
    return dp[n]
''', "fib", lambda: [(n,) for n in (0, 1, 2, 3, 10, 30)], lambda n: [0, 1, 1, 2, 55, 832040][[0, 1, 2, 3, 10, 30].index(n)],
        ["dp[i - 1] + dp[i - 2]", "dp[i - 2] + dp[i - 1]"], "Bottom-up DP: each answer comes from the two before it, so it's O(n) instead of exponential."),
    lambda: fill_question('''
void reverse(std::vector<int>& v) {
    int n = v.size();
    for (int i = 0; i < n / 2; ++i)
        std::swap(v[i], v[____]);
}''', '''
def reverse(v):
    n = len(v)
    for i in range(n // 2):
        j = {B}
        v[i], v[j] = v[j], v[i]
    return v
''', "reverse", lambda: [(nonneg(6),), (nonneg(7),), ([],), ([4],), ([1, 2],)], lambda v: v[::-1],
        ["n - 1 - i", "n - i - 1"], "Pair each item with its mirror: index i and n - 1 - i.", "Which index is i's mirror image?"),
    lambda: fill_question('''
std::vector<int> prefix_sums(const std::vector<int>& v) {
    std::vector<int> p(v.size() + 1, 0);
    for (size_t i = 0; i < v.size(); ++i) p[i + 1] = ____;
    return p;
}''', '''
def prefix_sums(v):
    p = Strict([0] * (len(v) + 1))
    for i in range(len(v)):
        p[i + 1] = {B}
    return list(p)
''', "prefix_sums", lambda: [(nonneg(6),), ([],), ([5],)], lambda v: [sum(v[:i]) for i in range(len(v) + 1)],
        ["p[i] + v[i]", "v[i] + p[i]"], "p[i] is the sum of the first i items; then sum(v[a..b)) = p[b] - p[a] in O(1)."),
    lambda: fill_question('''
bool is_prime(int n) {
    if (n < 2) return false;
    for (int d = 2; ____; ++d)
        if (n % d == 0) return false;
    return true;
}''', '''
def is_prime(n):
    if n < 2:
        return False
    d = 2
    while {B}:
        if n % d == 0:
            return False
        d += 1
    return True
''', "is_prime", lambda: [(n,) for n in (-3, 0, 1, 2, 3, 4, 9, 25, 29, 49, 97, 7919)],
        lambda n: n >= 2 and all(n % d for d in range(2, n)),
        ["d * d <= n", "d <= n / d"], "Any factor pair has one side <= sqrt(n), so stopping at d * d > n is enough: O(sqrt n).",
        "How far do you need to look for a divisor?"),
    lambda: fill_question('''
int count_bits(unsigned n) {
    int count = 0;
    while (n) {
        n &= ____;
        ++count;
    }
    return count;
}''', '''
def count_bits(n):
    count = 0
    while n:
        n &= {B}
        count += 1
    return count
''', "count_bits", lambda: [(n,) for n in (0, 1, 2, 7, 8, 13, 255, 1024, random.randint(1, 10**6))], lambda n: bin(n).count("1"),
        ["n - 1"], "n & (n - 1) clears the lowest set bit, so the loop runs once per 1 bit (Kernighan's trick).",
        "What does subtracting 1 do to the lowest 1 bit?"),
    lambda: fill_question('''
void insertion_sort(std::vector<int>& v) {
    for (int i = 1; i < (int)v.size(); ++i) {
        int key = v[i], j = i - 1;
        while (____) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = key;
    }
}''', '''
def insertion_sort(v):
    for i in range(1, len(v)):
        key, j = v[i], i - 1
        while {B}:
            v[j + 1] = v[j]
            j -= 1
        v[j + 1] = key
    return v
''', "insertion_sort", lambda: [(nonneg(8),), ([],), ([2, 1],), ([5, 4, 3, 2, 1],), (nonneg(9, 4),)], sorted,
        ["j >= 0 && v[j] > key", "j >= 0 && key < v[j]", "j > -1 && v[j] > key"],
        "Shift bigger items right while there are any. Check j >= 0 first: && stops early, so v[-1] is never read.",
        "Two conditions, and the order matters."),
    lambda: fill_question('''
int max_profit(const std::vector<int>& prices) {
    int best = 0, low = INT_MAX;
    for (int p : prices) {
        low = std::min(low, p);
        best = std::max(best, ____);
    }
    return best;
}''', '''
def max_profit(prices):
    best, low = 0, INT_MAX
    for p in prices:
        low = min(low, p)
        best = max(best, {B})
    return best
''', "max_profit", lambda: [([7, 1, 5, 3, 6, 4],), ([7, 6, 4, 3, 1],), ([],), ([random.randint(1, 30) for _ in range(9)],)],
        lambda ps: max([0] + [ps[j] - ps[i] for i in range(len(ps)) for j in range(i + 1, len(ps))]),
        ["p - low"], "Selling today, the best buy was the lowest price so far.", "Profit if you sell at p?"),
    lambda: fill_question('''
bool is_valid(const std::string& s) {
    std::vector<char> st;
    std::map<char, char> open_of = {{')', '('}, {']', '['}, {'}', '{'}};
    for (char c : s) {
        if (c == '(' || c == '[' || c == '{') st.push_back(c);
        else if (st.empty() || st.back() != ____) return false;
        else st.pop_back();
    }
    return st.empty();
}''', '''
def is_valid(s):
    st = []
    open_of = {')': '(', ']': '[', '}': '{'}
    for c in s:
        if c == '(' or c == '[' or c == '{':
            st.append(c)
        elif len(st) == 0 or st[-1] != {B}:
            return False
        else:
            st.pop()
    return len(st) == 0
''', "is_valid", lambda: [(s,) for s in ["()", "()[]{}", "(]", "([)]", "{[]}", "", "(", "]", "{[()()]}"]], ref_brackets,
        ["open_of[c]", "open_of.at(c)"], "A closer must match the most recent unmatched opener: the top of the stack.",
        "Which opener does c need?"),
    lambda: fill_question('''
std::pair<int, int> two_sum(const std::vector<int>& v, int target) {
    std::unordered_map<int, int> seen;  // value -> index
    for (int i = 0; i < (int)v.size(); ++i) {
        if (seen.count(____)) return {seen[target - v[i]], i};
        seen[v[i]] = i;
    }
    return {-1, -1};
}''', '''
def two_sum(v, target):
    seen = {}
    for i in range(len(v)):
        if ({B}) in seen:
            return (seen[target - v[i]], i)
        seen[v[i]] = i
    return (-1, -1)
''', "two_sum", lambda: [([2, 7, 11, 15], 9), ([3, 2, 4], 6), ([3, 3], 6), ([1, 2], 7), ([5, 1, 8, 3], 11)], ref_two_sum,
        ["target - v[i]"], "One pass with a hash map: O(n). Each item looks for its complement among the ones before it.",
        "What value would pair with v[i]?"),
    lambda: fill_question('''
int unique_paths(int rows, int cols) {
    std::vector<std::vector<int>> dp(rows, std::vector<int>(cols, 1));
    for (int r = 1; r < rows; ++r)
        for (int c = 1; c < cols; ++c)
            dp[r][c] = ____;
    return dp[rows - 1][cols - 1];
}''', '''
def unique_paths(rows, cols):
    dp = Strict(Strict([1] * cols) for _ in range(rows))
    for r in range(1, rows):
        for c in range(1, cols):
            dp[r][c] = {B}
    return dp[rows - 1][cols - 1]
''', "unique_paths", lambda: [(1, 1), (2, 2), (3, 3), (3, 7), (4, 5)], lambda r, c: __import__("math").comb(r + c - 2, r - 1),
        ["dp[r - 1][c] + dp[r][c - 1]", "dp[r][c - 1] + dp[r - 1][c]"],
        "Moving only right or down, you reach (r, c) from above or from the left.", "Where could the last move have come from?"),
    lambda: fill_question('''
int max_window_sum(const std::vector<int>& v, int k) {
    int sum = 0;
    for (int i = 0; i < k; ++i) sum += v[i];
    int best = sum;
    for (int i = k; i < (int)v.size(); ++i) {
        sum += v[i] - ____;
        best = std::max(best, sum);
    }
    return best;
}''', '''
def max_window_sum(v, k):
    total = 0
    for i in range(k):
        total += v[i]
    best = total
    for i in range(k, len(v)):
        total += v[i] - ({B})
        best = max(best, total)
    return best
''', "max_window_sum", lambda: [([random.randint(-5, 9) for _ in range(9)], 3), ([1, 2, 3], 3), ([4, -1, 2, 8, -9], 2), ([5, 1], 1)],
        lambda v, k: max(sum(v[i:i + k]) for i in range(len(v) - k + 1)),
        ["v[i - k]"], "Sliding window: add the item coming in, subtract the one leaving. O(n) instead of O(n·k).",
        "Which item just left the window?"),
    lambda: fill_question('''
long long power(long long base, int exp) {
    long long result = 1;
    while (exp > 0) {
        if (____) result *= base;
        base *= base;
        exp /= 2;
    }
    return result;
}''', '''
def power(base, exp):
    result = 1
    while exp > 0:
        if {B}:
            result *= base
        base *= base
        exp //= 2
    return result
''', "power", lambda: [(2, 10), (3, 0), (3, 5), (5, 3), (7, 1), (2, 31)], lambda b, e: b ** e,
        ["exp % 2 == 1", "exp & 1", "exp % 2", "exp % 2 != 0", "(exp & 1) == 1"],
        "Fast exponentiation: use the binary digits of exp; multiply in base^(2^k) when bit k is 1. O(log exp).",
        "When does the current bit of exp count?"),
]


# ---------- find the bug in an algorithm ----------

ALGO_BUGS = [
    ('''
int binary_search(const std::vector<int>& v, int target) {
    int lo = 0, hi = (int)v.size() - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (v[mid] == target) return mid;
        if (v[mid] < target) lo = mid;  @@
        else hi = mid - 1;
    }
    return -1;
}
''', "lo = mid doesn't shrink the window when hi == lo + 1 and the target is bigger, so it loops forever. "
     "mid was already checked: lo = mid + 1.", "What if lo and hi are next to each other?"),

    ('''
void print_backwards(const std::vector<int>& v) {
    for (size_t i = v.size() - 1; i >= 0; --i) {  @@
        std::cout << v[i] << "\\n";
    }
}
''', "size_t is unsigned, so i >= 0 is always true: after 0, --i wraps to a huge number and v[i] reads far out of bounds. "
     "Use for (size_t i = v.size(); i-- > 0; ), or an int index, or reverse iterators.", "Can an unsigned number be negative?"),

    ('''
int biggest(const std::vector<int>& v) {
    int best = 0;  @@
    for (int x : v) best = std::max(best, x);
    return best;
}
''', "Starting at 0 gives 0 for an all-negative vector like {-5, -2}. Start with v[0] (or INT_MIN), or use std::max_element.",
     "Try all negative numbers."),

    ('''
void remove_evens(std::vector<int>& v) {
    for (auto it = v.begin(); it != v.end(); ++it) {
        if (*it % 2 == 0) v.erase(it);  @@
    }
}
''', "erase invalidates it, and the loop then uses it (undefined behavior); it would also skip the next element. "
     "Use it = v.erase(it) and only ++it otherwise, or std::erase_if(v, [](int x) { return x % 2 == 0; }) in C++20.",
     "What happens to an iterator you erase?"),

    ('''
bool is_palindrome(const std::string& s) {
    size_t i = 0, j = s.size() - 1;  @@
    while (i < j) {
        if (s[i] != s[j]) return false;
        ++i;
        --j;
    }
    return true;
}
''', "For an empty string, s.size() - 1 wraps around to a huge unsigned number, so i < j is true and s[j] is out of bounds. "
     "Return early for empty strings, or use int indexes.", "What is s.size() - 1 when s is empty?"),

    ('''
std::vector<int> bfs(const std::vector<std::vector<int>>& adj, int start) {
    std::vector<bool> seen(adj.size(), false);
    std::queue<int> q;
    q.push(start);
    seen[start] = true;
    std::vector<int> order;
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        order.push_back(u);
        for (int w : adj[u]) {
            if (!seen[w]) q.push(w);  @@
        }
    }
    return order;
}
''', "w is never marked seen, so nodes are queued again and again (and a cycle loops forever). "
     "Mark it when you push: if (!seen[w]) { seen[w] = true; q.push(w); }", "When does seen change?"),

    ('''
long long fib(int n, std::vector<long long> memo) {  @@
    if (n < 2) return n;
    if (memo[n] != -1) return memo[n];
    memo[n] = fib(n - 1, memo) + fib(n - 2, memo);
    return memo[n];
}
''', "memo is passed by value, so every call works on its own copy and the saved results are thrown away: still exponential "
     "(plus a vector copy per call). Pass std::vector<long long>& memo.", "Do the callers ever see what's stored?"),

    ('''
int sum_digits(int n) {
    int total = 0;
    while (n > 0) {
        total += n % 10;
        n % 10;  @@
    }
    return total;
}
''', "n % 10 computes a value and throws it away, so n never changes and the loop never ends. Use n /= 10 to drop the last digit.",
     "Does n ever get smaller?"),
]


# ---------- what does this print? (checked by tools/check_cpp.py) ----------

ALGO_OUTPUTS = [
    ("std::vector<int> v = {5, 1, 4, 2};\nfor (size_t j = 0; j + 1 < v.size(); ++j)\n    if (v[j] > v[j + 1]) std::swap(v[j], v[j + 1]);\n"
     "for (int x : v) std::cout << x;", "1425", "One bubble sort pass carries the largest item (5) to the end."),
    ("std::vector<int> v = {1, 3, 5, 7, 9, 11, 13};\nint lo = 0, hi = 6, target = 11;\nwhile (lo <= hi) {\n    int mid = (lo + hi) / 2;\n"
     "    std::cout << mid;\n    if (v[mid] == target) break;\n    if (v[mid] < target) lo = mid + 1;\n    else hi = mid - 1;\n}",
     "35", "mid = 3 (7 < 11, so lo = 4), then mid = 5 (found 11)."),
    ("int f(int n) { return n <= 1 ? 1 : n * f(n - 1); }\nint main() {\n    std::cout << f(5);\n}", "120", "5! = 5 * 4 * 3 * 2 * 1."),
    ("unsigned n = 13;\nint c = 0;\nwhile (n) {\n    n &= n - 1;\n    ++c;\n}\nstd::cout << c;", "3",
     "13 is 1101 in binary; each n &= n - 1 clears one 1 bit."),
    ("std::stack<int> s;\ns.push(1);\ns.push(2);\ns.push(3);\ns.pop();\nstd::cout << s.top() << s.size();", "22",
     "A stack is last in, first out: pop removes 3, leaving 2 on top and 2 items."),
    ("std::priority_queue<int> pq;\nfor (int x : {3, 1, 4, 1, 5}) pq.push(x);\nstd::cout << pq.top();\npq.pop();\nstd::cout << pq.top();",
     "54", "std::priority_queue is a max-heap by default."),
    ("std::priority_queue<int, std::vector<int>, std::greater<int>> pq;\nfor (int x : {3, 1, 4, 1, 5}) pq.push(x);\n"
     "std::cout << pq.top();\npq.pop();\nstd::cout << pq.top();", "11", "std::greater makes it a min-heap; the two 1s come out first."),
    ("std::vector<std::vector<int>> adj = {{1, 2}, {3}, {3}, {}};\nstd::vector<bool> seen(4, false);\nstd::queue<int> q;\nq.push(0);\n"
     "seen[0] = true;\nwhile (!q.empty()) {\n    int u = q.front();\n    q.pop();\n    std::cout << u;\n    for (int w : adj[u])\n"
     "        if (!seen[w]) { seen[w] = true; q.push(w); }\n}", "0123", "BFS visits by distance: 0, then its neighbors 1 and 2, then 3 (queued once)."),
    ("std::string s = \"racecar\";\nint i = 0, j = s.size() - 1, steps = 0;\nwhile (i < j && s[i] == s[j]) {\n    ++i;\n    --j;\n    ++steps;\n}\n"
     "std::cout << steps;", "3", "Pairs (0, 6), (1, 5), (2, 4) match; then i == j == 3 stops the loop."),
    ("std::vector<int> v = {1, 2, 3, 4};\nstd::partial_sum(v.begin(), v.end(), v.begin());\nfor (int x : v) std::cout << x << \" \";",
     "1 3 6 10 ", "partial_sum writes running totals (prefix sums)."),
    ("std::vector<int> v = {1, 3, 3, 5};\nstd::cout << std::lower_bound(v.begin(), v.end(), 3) - v.begin()\n"
     "          << std::upper_bound(v.begin(), v.end(), 3) - v.begin();", "13",
     "lower_bound: first item >= 3 (index 1); upper_bound: first item > 3 (index 3). Both binary searches."),
    ("std::vector<int> v = {1, 1, 2, 2, 2, 3, 1};\nauto end = std::unique(v.begin(), v.end());\nstd::cout << end - v.begin();", "4",
     "unique only removes consecutive duplicates: 1 2 3 1. Sort first to remove all duplicates."),
    ("int memo[50] = {};\nlong long calls = 0;\nint fib(int n) {\n    ++calls;\n    if (n < 2) return n;\n    if (memo[n]) return memo[n];\n"
     "    return memo[n] = fib(n - 1) + fib(n - 2);\n}\nint main() {\n    std::cout << fib(10) << \" \" << calls;\n}", "55 19",
     "With memoization each fib(n) is computed once: 19 calls instead of 177."),
]


# ---------- write with the standard library (checked for the key pieces) ----------

def write(task, requirements, model, why="", hint=None, forbid=()):
    return lambda: pattern_code_question(task, requirements, model, why, hint, cpp=True, forbid=forbid)


STL_WRITE = [
    write("Set `int total` to the sum of `std::vector<int> v` using a standard algorithm (no loop).",
          [(r"std::accumulate \( v\.begin \( \) , v\.end \( \) , 0", "std::accumulate(v.begin(), v.end(), 0)")],
          "int total = std::accumulate(v.begin(), v.end(), 0);   // #include <numeric>",
          "The third argument is the starting value, and its type is the type of the sum: use 0LL for long long."),
    write("Reverse `std::vector<int> v` in place with a standard algorithm.",
          [(r"std::reverse \( v\.begin \( \) , v\.end \( \) \)", "std::reverse(v.begin(), v.end())")],
          "std::reverse(v.begin(), v.end());"),
    write("Remove all duplicate values from `std::vector<int> v` (order doesn't matter): sort, then unique + erase.",
          [(r"std::sort \(", "std::sort first (unique only removes neighbors)"), (r"std::unique \(", "std::unique"),
           (r"\.erase \(", "v.erase(...) to actually shrink the vector")],
          "std::sort(v.begin(), v.end());\nv.erase(std::unique(v.begin(), v.end()), v.end());",
          "std::unique moves the kept items to the front and returns the new end; erase cuts off the leftovers."),
    write("Set `int big` to the largest value in non-empty `std::vector<int> v` with a standard algorithm.",
          [(r"\* ?std::max_element \( v\.begin \( \) , v\.end \( \) \)", "*std::max_element(v.begin(), v.end())")],
          "int big = *std::max_element(v.begin(), v.end());", "max_element returns an iterator; * dereferences it."),
    write("Set `int evens` to how many items of `std::vector<int> v` are even, with `std::count_if` and a lambda.",
          [(r"std::count_if \( v\.begin \( \) , v\.end \( \) ,", "std::count_if(v.begin(), v.end(), ...)"),
           (r"\[ \] \(", "a lambda"), (r"% 2 == 0|% 2 \)|& 1\) == 0", "an even test (x % 2 == 0)")],
          "int evens = std::count_if(v.begin(), v.end(), [](int x) { return x % 2 == 0; });"),
    write("`std::vector<std::pair<std::string, int>> scores` holds (name, score). Sort it by score, highest first.",
          [(r"std::sort \( scores\.begin \( \) , scores\.end \( \) ,", "std::sort(scores.begin(), scores.end(), ...)"),
           (r"\.second > \w+\.second|\.second < \w+\.second", "comparing .second")],
          "std::sort(scores.begin(), scores.end(),\n          [](const auto& a, const auto& b) { return a.second > b.second; });",
          "The comparator returns true when a should come before b."),
    write("Declare `pq`, a min-heap of ints (smallest on top) using `std::priority_queue`.",
          [(r"std::priority_queue < int , std::vector < int > , std::greater < int > > pq", "priority_queue<int, vector<int>, greater<int>>")],
          "std::priority_queue<int, std::vector<int>, std::greater<int>> pq;",
          "The default is a max-heap; std::greater flips it. (Or push negated values into a max-heap.)"),
    write("Count how often each word occurs in `std::vector<std::string> words`, into `std::unordered_map<std::string, int> counts`.",
          [(r"std::unordered_map < std::string , int > counts", "the unordered_map declaration"),
           (r"for \( (const )?(auto|std::string) &? \w+ : words \)", "a range-for over words"), (r"\+\+ ?counts \[ \w+ \]|counts \[ \w+ \] ?(\+\+|\+= 1)", "++counts[w]")],
          "std::unordered_map<std::string, int> counts;\nfor (const auto& w : words) ++counts[w];",
          "operator[] inserts 0 for a new key, so ++ just works."),
    write("Fill `std::vector<int> v(n)` with 0, 1, ..., n - 1 using a standard algorithm.",
          [(r"std::iota \( v\.begin \( \) , v\.end \( \) , 0 \)", "std::iota(v.begin(), v.end(), 0)")],
          "std::iota(v.begin(), v.end(), 0);   // #include <numeric>"),
    write("Set `int idx` to the index of the first `target` in `std::vector<int> v`, or -1 if it isn't there, using `std::find`.",
          [(r"std::find \( v\.begin \( \) , v\.end \( \) , target \)", "std::find(v.begin(), v.end(), target)"),
           (r"- v\.begin \( \)|std::distance \( v\.begin \( \)", "it - v.begin() for the index"), (r"-1|- 1", "-1 when it's missing")],
          "auto it = std::find(v.begin(), v.end(), target);\nint idx = it == v.end() ? -1 : it - v.begin();"),
    write("Write `void rev(std::string& s)` that reverses `s` in place with two indexes moving inward (no std::reverse).",
          [(r"void rev \( std::string & s \)", "void rev(std::string& s)"), (r"\b(while|for)\b", "a loop"),
           (r"std::swap \( s \[|= s \[", "swapping s[i] and s[j]")],
          "void rev(std::string& s) {\n    for (int i = 0, j = (int)s.size() - 1; i < j; ++i, --j)\n        std::swap(s[i], s[j]);\n}",
          forbid=[(r"std::reverse|\.rbegin", "the point is to write the two-pointer loop yourself")]),
    write("Check whether `std::vector<int> v` is sorted ascending, into `bool ok`, with a standard algorithm.",
          [(r"std::is_sorted \( v\.begin \( \) , v\.end \( \) \)", "std::is_sorted(v.begin(), v.end())")],
          "bool ok = std::is_sorted(v.begin(), v.end());"),
]


def fill():
    return random.choice(FILLS)()


def algo_bug():
    code, why, hint = random.choice(ALGO_BUGS)
    return bug_question(code, why, hint, lang="cpp")


def algorithm_question():
    kind = random.choices(["fill", "bug", "write"], weights=[3, 2, 2])[0]
    if kind == "fill":
        return fill()
    if kind == "bug":
        return algo_bug()
    return random.choice(STL_WRITE)()
