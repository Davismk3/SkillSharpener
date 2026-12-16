"""Build gl_shim.py (the OpenGL stand-in the code runner compiles against, for the camera view) from
tools/gl_shim.in.hpp, filling in the GL enums from Apple's gl3.h (macOS with the Xcode command line tools).

Run after changing tools/gl_shim.in.hpp:  python3 tools/make_gl_shim.py"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True).stdout.strip()
gl3 = Path(sdk) / "System/Library/Frameworks/OpenGL.framework/Headers/gl3.h"
enums = []
for line in gl3.read_text().splitlines():
    m = re.match(r"#define (GL_[A-Z0-9_]+)\s+(0x[0-9A-Fa-f]+|\d+)\s*$", line)
    if m and not m.group(1).startswith(("GL_VERSION_", "GL_ARB_", "GL_EXT_", "GL_APPLE_")):
        enums.append(f"#define {m.group(1)} {m.group(2)}")
source = (ROOT / "tools/gl_shim.in.hpp").read_text().replace("// @GL_ENUMS@", "\n".join(enums))
assert '"""' not in source
(ROOT / "gl_shim.py").write_text(
    '"""The OpenGL stand-in header for the code runner\'s camera view (made by tools/make_gl_shim.py: edit\n'
    'tools/gl_shim.in.hpp instead). See the comment at the top of SOURCE."""\n\nSOURCE = r"""' + source + '"""\n')
print(f"gl_shim.py: {len(source.splitlines())} lines, {len(enums)} enums")
