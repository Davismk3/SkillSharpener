# SkillSharpener

Math practice with symbolic questions: Arithmetic, Algebra (factoring, logs), Derivatives and Integration,
Vectors & Tensors, Linear Algebra, Einstein Summation, ODEs, PDEs, Combinatorics, Games (24), Physics
(Conversions), and coding drills for C++, OpenGL, Python, PyTorch and ML Models (find the bug, write a few
lines, what does this print, shapes, general knowledge).

The "Try code" panel runs Python or C++. C++ that uses OpenGL (with GLFW, glad and glm) shows a **camera view**
of the frame it draws: on the desktop it renders with real OpenGL offscreen (macOS); on the web the program's
GL calls are recorded and replayed with WebGL2 (`gl_shim.py`, made by `tools/make_gl_shim.py`). "Complete scripts" holds whole
OpenGL programs (`complete_scripts.py`) to read, open in Try code and run.

- **Desktop:** `python3 main.py` (dark-mode window) or `python3 main.py --terminal`. Needs `sympy`.
- **Phone / web:** https://davismk3.github.io/SkillSharpener/ — open it, then "Add to Home Screen". Works offline
  after the first load. The same Python question code runs in the browser via Pyodide.

After changing any mode, run `python3 tools/build_web.py` (copies the Python into `web/`), then commit and push;
GitHub Actions republishes the site.
