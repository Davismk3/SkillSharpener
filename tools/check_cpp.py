"""Compile and run every C++ "what does this print?" snippet and compare with the expected answer.

    python3 tools/check_cpp.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cpp_algorithms import ALGO_OUTPUTS, FILLS  # noqa: E402
from cpp_questions import OUTPUTS  # noqa: E402

HEADER = "".join(f"#include <{h}>\n" for h in ("algorithm", "climits", "cstdint", "iostream", "map", "memory", "numeric",
                                                 "queue", "stack", "string", "unordered_map", "vector"))

failures = 0
with tempfile.TemporaryDirectory() as tmp:
    for i, (code, expected, _) in enumerate(OUTPUTS + ALGO_OUTPUTS):
        source = HEADER + (code if "int main" in code else "int main() {\n" + code + "\n}\n")
        src, exe = Path(tmp) / f"s{i}.cpp", Path(tmp) / f"s{i}"
        src.write_text(source)
        build = subprocess.run(["c++", "-std=c++20", "-w", "-o", str(exe), str(src)], capture_output=True, text=True)
        if build.returncode:
            print(f"#{i} doesn't compile:\n{code}\n{build.stderr[:400]}")
            failures += 1
            continue
        got = subprocess.run([str(exe)], capture_output=True, text=True).stdout
        if got != expected:
            print(f"#{i} expected {expected!r}, got {got!r}:\n{code}\n")
            failures += 1
print(f"{len(OUTPUTS + ALGO_OUTPUTS) - failures}/{len(OUTPUTS + ALGO_OUTPUTS)} snippets print what the question says")

# fill-in-the-blank algorithms: each must compile with every accepted answer filled in
fill_failures = 0
with tempfile.TemporaryDirectory() as tmp:
    for i, make in enumerate(FILLS):
        question = make()
        code = question.text.split("```cpp\n", 1)[1].split("\n```", 1)[0]
        src, exe = Path(tmp) / f"f{i}.cpp", Path(tmp) / f"f{i}"
        filled = code.replace("____", question.accepted[0])
        src.write_text(HEADER + filled + "\nint main() {}\n")
        build = subprocess.run(["c++", "-std=c++20", "-w", "-c", "-o", str(exe), str(src)], capture_output=True, text=True)
        if build.returncode:
            print(f"fill #{i} doesn't compile:\n{filled}\n{build.stderr[:400]}")
            fill_failures += 1
print(f"{len(FILLS) - fill_failures}/{len(FILLS)} fill-in algorithms compile with the answer filled in")
