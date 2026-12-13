# SkillSharpener

Math practice with symbolic questions: arithmetic, algebra (factoring, logs), calculus derivatives and
integration, Vectors & Tensors, linear algebra, ODEs, PDEs, combinatorics, games (24), and coding drills for
C++, Python and PyTorch (find the bug, write a few lines, what does this print, shapes, general knowledge).

- **Desktop:** `python3 main.py` (dark-mode window) or `python3 main.py --terminal`. Needs `sympy`.
- **Phone / web:** https://davismk3.github.io/SkillSharpener/ — open it, then "Add to Home Screen". Works offline
  after the first load. The same Python question code runs in the browser via Pyodide.

After changing any mode, run `python3 tools/build_web.py` (copies the Python into `web/`), then commit and push;
GitHub Actions republishes the site.
