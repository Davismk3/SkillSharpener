"""Typing mode: copy a sentence or line of code exactly. Not right/wrong: you get an accuracy score
(percentage of characters right) and a speed score (words per minute, timed from your first keystroke)."""
import difflib
import random

from question import DONE, RETRY, Question, Settings, ask_in_terminal
from rich import code_block

SENTENCES = [
    "The meeting moved to Thursday, so we'll finish the report early.",
    "Could you send me the slides before 3 p.m.? Thanks!",
    "She said, \"Measure twice, cut once,\" and handed me the saw.",
    "It's not the size of the dataset; it's how clean it is.",
    "Our train leaves at 7:45 from platform 9, not platform 6.",
    "Wait... did you save the file before closing the editor?",
    "Dr. Lee's lab (on the 4th floor) runs experiments every Monday.",
    "Bring water, sunscreen, a map, and a jacket - just in case.",
    "If the build fails again, check the logs; don't just rerun it.",
    "The recipe needs 2 cups of flour, 1/2 cup of sugar, and 3 eggs.",
    "Rain is expected tonight, but tomorrow should be sunny and warm.",
    "My password manager remembers everything, so I don't have to.",
    "Let's grab coffee after the talk; I have questions about slide 12.",
    "The quick fix worked, but we still need a proper solution.",
    "Please return the borrowed books by Friday, May 3rd.",
    "Is it 'affect' or 'effect'? I can never remember which.",
    "We hiked 14 miles, climbed 3,000 feet, and saw zero bears.",
    "Version 2.1 adds dark mode, faster search, and fewer bugs.",
    "Never trust a benchmark you didn't run yourself.",
    "Gradient descent: take a small step downhill, then repeat.",
]

PANGRAMS = [  # every letter of the alphabet
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs.",
    "How vexingly quick daft zebras jump!",
    "Sphinx of black quartz, judge my vow.",
    "The five boxing wizards jump quickly.",
    "Jackdaws love my big sphinx of quartz.",
    "Waltz, bad nymph, for quick jigs vex.",
    "Bright vixens jump; dozy fowl quack.",
    "Amazingly few discotheques provide jukeboxes.",
    "Crazy Fredrick bought many very exquisite opal jewels.",
    "We promptly judged antique ivory buckles for the next prize.",
    "A wizard's job is to vex chumps quickly in fog.",
]

PY_CODE = [
    # Python: loops and one-line conditionals
    "for i in range(len(xs)):",
    "for i, x in enumerate(items, start=1):",
    "for key, value in counts.items():",
    "while left < right and nums[left] <= target:",
    "if x is None: return default",
    "if not stack: raise IndexError(\"pop from empty stack\")",
    "largest = a if a > b else b",
    "label = \"even\" if n % 2 == 0 else \"odd\"",
    "evens = [n * n for n in nums if n % 2 == 0]",
    "lookup = {name: i for i, name in enumerate(names)}",
    "def area(w: float, h: float) -> float: return w * h",
    "with open(\"data.csv\", newline=\"\") as f:",
    "print(f\"{name:>10} | {score:6.2f}\")",
    "if __name__ == \"__main__\": main()",
    # PyTorch
    "x = torch.randn(4, 3, 32, 32, device=\"cuda\")",
    "scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)",
    "optimizer.zero_grad(); loss.backward(); optimizer.step()",
    "pred = logits.argmax(dim=1)",
]

CPP_CODE = [
    # C++: semicolons, braces and the ternary ?: operator
    "for (int i = 0; i < n; ++i) {",
    "for (const auto& [key, value] : table) {",
    "for (auto it = v.begin(); it != v.end(); ++it) sum += *it;",
    "while (left <= right) { int mid = left + (right - left) / 2; }",
    "if (x < 0) return -1;",
    "if (ptr == nullptr) { throw std::runtime_error(\"null\"); }",
    "int biggest = (a > b) ? a : b;",
    "std::string sign = (n >= 0) ? \"positive\" : \"negative\";",
    "return (n <= 1) ? 1 : n * factorial(n - 1);",
    "auto p = std::make_unique<Widget>(42);",
    "std::vector<int> v(n, 0);",
    "std::cout << \"x = \" << x << '\\n';",
    "int* p = &x; int& r = x; *p = 10;",
    "std::sort(v.begin(), v.end(), [](int a, int b) { return a > b; });",
    "#include <iostream>",
    "template <typename T> T clamp(T x, T lo, T hi);",
]

CPP_SYMBOLS = [
    # C++ dense with symbols: ::, <>, &, ->, ~, ^, |=, quotes and escapes
    "std::to_string(cat); std::array<int, 3> dog;",
    "std::map<std::string, int> ages{{\"ann\", 31}, {\"bo\", 7}};",
    "auto [lo, hi] = std::minmax(a, b); int span = hi - lo;",
    "node->next = std::move(head); head = std::move(node);",
    "if ((a && !b) || (c ^ d)) flags |= 0x0F;",
    "mask &= ~(1u << bit); x >>= 2; y <<= 1;",
    "std::unique_ptr<int[]> buf(new int[n]{});",
    "char nul = '\\0'; const char* tab = \"\\t\";",
    "std::function<int(int)> f = [&](int k) { return k % m; };",
    "double mean = static_cast<double>(sum) / std::max<size_t>(n, 1);",
    "std::unordered_set<char> seen; seen.insert('#');",
    "constexpr std::size_t k_max = 1'000'000;",
    "std::vector<std::vector<int>> grid(rows, std::vector<int>(cols, -1));",
    "std::cout << std::setw(8) << std::fixed << 3.14 << std::endl;",
    "template <class... Ts> void log(Ts&&... args);",
    "sv.remove_prefix(1); // skip the leading '@'",
    "int* q = &arr[0]; *(q + 2) = 7; /* third slot */",
    "std::pair<int, int> pt = {x, y}; pt.second--;",
    "if (auto it = m.find(key); it != m.end()) return it->second;",
    "std::array<char, 4> tag = {'a', 'b', '$', '%'};",
]

PY_SYMBOLS = [
    # Python dense with symbols: *, **, @, :=, [::], f-string formats, raw strings
    "def log(*args, **kwargs): print(*args, sep=\" | \")",
    "@functools.lru_cache(maxsize=None)",
    "rev = s[::-1]; head, *tail = items",
    "if (n := len(queue)) > 10: queue.popleft()",
    "total = sum(x ** 2 for x in xs if x % 3 != 0)",
    "flags = (a & b) | (c ^ ~d) << 2",
    "key = lambda pair: (-pair[1], pair[0])",
    "path = f\"{root}/{name!r}_{i:03d}.txt\"",
    "matrix = [[0] * cols for _ in range(rows)]",
    "pattern = re.compile(r\"^\\w+@\\w+\\.com$\")",
    "merged = {**defaults, **overrides, \"debug\": True}",
    "a, b = b, a + b; x = y = z = 0",
    "assert 0 <= p <= 1, f\"bad p: {p!r}\"",
    "y = w @ x.T + b[:, None]  # broadcast over columns",
    "except (KeyError, ValueError) as err: log.warning(\"%s\", err)",
    "nums.sort(key=abs); print(nums[-3:], end=\"\\n\\n\")",
]

WORD_KINDS = [(SENTENCES, 3), (PANGRAMS, 2)]
CODE_KINDS = [(PY_CODE, 2), (CPP_CODE, 2), (CPP_SYMBOLS, 2), (PY_SYMBOLS, 2)]
CPP_TEXTS = (CPP_CODE, CPP_SYMBOLS)

session = {"chars": 0, "errors": 0, "seconds": 0.0, "typed": 0}  # running totals for the session averages
CUSTOM = Settings([("text", "Text to type", "text", 0, 0)], {"text": ""})  # typing custom: set above its questions
custom_history = {}      # target -> [(seconds, errors), ...] for this session


def edit_distance(a, b):
    """Characters inserted, deleted or changed to turn a into b (Levenshtein)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def mistakes(target, typed, limit=3):
    """A few 'expected -> typed' snippets showing where the differences are."""
    out = []
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, target, typed, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        want, got = target[a1:a2], typed[b1:b2]
        out.append(f"'{want}' -> '{got}'" if want and got else (f"missing '{want}'" if want else f"extra '{got}'"))
        if len(out) == limit:
            break
    return out


def typing_test(target, shown, is_code, extra=None):
    """A timed copy-this question. extra(errors, seconds) -> more feedback lines (custom mode)."""
    prompt = f"Type this exactly:\n\n{shown}\n\n= ?: "

    def grade(response, seconds=None):
        typed = response.strip()
        if not typed:
            return RETRY, "Type the text above."
        errors = min(edit_distance(target, typed), len(target))
        accuracy = 100 * (len(target) - errors) / len(target)
        lines = [f"Accuracy {accuracy:.0f}% ({errors} mistake{'s' if errors != 1 else ''} in {len(target)} characters)"]
        if seconds and seconds > 0.5:
            wpm = len(typed) / 5 / (seconds / 60)  # standard: a "word" is 5 characters
            lines.append(f"Speed {wpm:.0f} WPM")
            session["seconds"] += seconds
            session["typed"] += len(typed)
        session["chars"] += len(target)
        session["errors"] += errors
        if errors:
            lines.append("Differences: " + ", ".join(mistakes(target, typed)))
        if extra:
            lines += extra(errors, seconds)
        avg_acc = 100 * (session["chars"] - session["errors"]) / session["chars"]
        avg = f"Session: {avg_acc:.0f}% accuracy"
        if session["seconds"]:
            avg += f", {session['typed'] / 5 / (session['seconds'] / 60):.0f} WPM"
        lines.append(avg)
        return DONE, "\n".join(lines)

    question = Question(prompt, grade, timed=True)
    question.code_input = is_code  # type code in the code font
    question.finish_at = len(target)  # the app scores it as soon as this many characters are typed
    return question


def from_kinds(kinds):
    texts = random.choices([texts for texts, _ in kinds], weights=[w for _, w in kinds])[0]
    target = random.choice(texts)
    is_code = any(texts is code for code, _ in CODE_KINDS)
    lang = "cpp" if any(texts is code for code in CPP_TEXTS) else "python"
    return typing_test(target, code_block(target, lang) if is_code else target, is_code)


def typing_words_question():
    """Sentences and pangrams."""
    return from_kinds(WORD_KINDS)


def typing_code_question():
    """Lines of Python and C++, including symbol-heavy ones."""
    return from_kinds(CODE_KINDS)


def typing_question():
    """Both kinds (the terminal version)."""
    return from_kinds(WORD_KINDS + CODE_KINDS)


def typing_custom_question():
    """The same target every time, typed into the box above the question, with your times for it."""
    target = CUSTOM.values["text"]
    if not target:
        question = Question("Type the text you want to practice in the box above (for example {}{}{}{}), then "
                            "press Apply.", lambda response, seconds=None: (RETRY, "Set the text to type above first."),
                            timed=True)
        question.settings = CUSTOM
        return question

    def extra(errors, seconds):
        if not seconds or seconds <= 0:
            return []
        runs = custom_history.setdefault(target, [])
        runs.append((seconds, errors))
        clean = [t for t, e in runs if e == 0]
        lines = [f"Time {seconds:.2f} s"]
        summary = f"This text: attempt {len(runs)}, average {sum(t for t, _ in runs) / len(runs):.2f} s"
        if clean:
            best = min(clean)
            summary += f", best clean run {best:.2f} s" + (" (new best!)" if errors == 0 and seconds == best
                                                           and len(clean) > 1 else "")
        lines.append(summary)
        return lines

    question = typing_test(target, code_block(target, "text"), True, extra)
    question.settings = CUSTOM  # the app shows the text box above the question
    return question


def typing():
    ask_in_terminal(typing_question())
