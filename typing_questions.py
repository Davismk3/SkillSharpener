"""Typing mode: copy a sentence or line of code exactly. Not right/wrong: you get an accuracy score
(percentage of characters right) and a speed score (words per minute, timed from your first keystroke)."""
import difflib
import random

from question import DONE, RETRY, Question, ask_in_terminal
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

ALL_CAPS = [
    "WARNING: DO NOT OPEN THIS DOOR WHILE THE ALARM IS ACTIVE!",
    "THE CONFERENCE STARTS AT 9:00 A.M. SHARP, IN ROOM B-12.",
    "URGENT: SERVER MAINTENANCE TONIGHT FROM 10 P.M. TO 2 A.M.",
    "KEEP CALM AND CARRY ON; HELP IS ON THE WAY.",
    "FINAL SALE! EVERYTHING MUST GO, NO RETURNS, NO EXCEPTIONS.",
    "NASA, NOAA, AND THE ESA SHARED DATA ON THE SOLAR STORM.",
    "PLEASE SIGN IN AT THE FRONT DESK BEFORE ENTERING (THANK YOU).",
    "STOP! LOOK BOTH WAYS, THEN CROSS THE STREET.",
    "BREAKING NEWS: LOCAL TEAM WINS THE CHAMPIONSHIP, 3-2!",
    "IS THIS THE REAL LIFE? IS THIS JUST FANTASY?",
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
    "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG!",
    "JACKDAWS LOVE MY BIG SPHINX OF QUARTZ.",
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

KINDS = [(SENTENCES, 3), (ALL_CAPS, 1), (PANGRAMS, 2), (PY_CODE, 2), (CPP_CODE, 2)]

session = {"chars": 0, "errors": 0, "seconds": 0.0, "typed": 0}  # running totals for the session averages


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


def typing_question():
    texts = random.choices([texts for texts, _ in KINDS], weights=[w for _, w in KINDS])[0]
    target = random.choice(texts)
    is_code = texts in (PY_CODE, CPP_CODE)
    shown = code_block(target, "cpp" if texts is CPP_CODE else "python") if is_code else target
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
        avg_acc = 100 * (session["chars"] - session["errors"]) / session["chars"]
        avg = f"Session: {avg_acc:.0f}% accuracy"
        if session["seconds"]:
            avg += f", {session['typed'] / 5 / (session['seconds'] / 60):.0f} WPM"
        lines.append(avg)
        return DONE, "\n".join(lines)

    question = Question(prompt, grade, timed=True)
    question.code_input = is_code  # type code in the code font
    return question


def typing():
    ask_in_terminal(typing_question())
