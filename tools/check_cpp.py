"""Compile and run every C++ "what does this print?" snippet and compare with the expected answer.

    python3 tools/check_cpp.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cpp_questions import OUTPUTS  # noqa: E402

HEADER = "#include <algorithm>\n#include <cstdint>\n#include <iostream>\n#include <map>\n#include <memory>\n#include <string>\n#include <vector>\n"

failures = 0
with tempfile.TemporaryDirectory() as tmp:
    for i, (code, expected, _) in enumerate(OUTPUTS):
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
print(f"{len(OUTPUTS) - failures}/{len(OUTPUTS)} snippets print what the question says")
