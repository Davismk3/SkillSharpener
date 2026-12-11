"""Copy the question code and fonts into web/ so the web app uses the latest version.

Run after changing any mode:  python3 tools/build_web.py
Then upload the web/ folder (or push it) to wherever the app is hosted.
"""
import hashlib
import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
SKIP = {"gui.py"}  # tkinter window, not used on the web


def copy_python():
    out = WEB / "py"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    files = sorted(p.name for p in ROOT.glob("*.py") if p.name not in SKIP) + ["web_api.py"]
    for name in files:
        source = WEB / name if name == "web_api.py" else ROOT / name
        shutil.copy(source, out / name)
    # the NumPy stand-in for torch (the code runner's `import torch` on the web)
    lite = WEB / "torch_lite"
    for path in sorted(lite.rglob("*.py")):
        name = path.relative_to(lite).as_posix()
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, out / name)
        files.append(name)
    return files


def copy_fonts():
    (WEB / "fonts").mkdir(exist_ok=True)
    for font in [*(ROOT / "fonts").glob("*.ttf"), *(ROOT / "fonts").glob("*.otf"), ROOT / "fonts" / "LATIN-MODERN-LICENSE.txt"]:
        shutil.copy(font, WEB / "fonts" / font.name)


def make_icons():
    """A pixel-art square root sign, drawn with the VoxelVerse font."""
    (WEB / "icons").mkdir(exist_ok=True)
    base = 64
    img = Image.new("RGB", (base, base), "#1e1f22")
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, base - 9, base - 9], fill="#5865f2")
    font = ImageFont.truetype(str(ROOT / "fonts" / "VoxelVerseMono.ttf"), 32)
    text = "√x"
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text(((base - (right - left)) // 2 - left, (base - (bottom - top)) // 2 - top), text, font=font, fill="#e3e5e8")
    for size, name in [(192, "icon-192.png"), (512, "icon-512.png"), (180, "apple-touch-icon.png")]:
        img.resize((size, size), Image.NEAREST).save(WEB / "icons" / name)


def stamp_version(files):
    """Give the service worker a new version so phones pick up the changes."""
    digest = hashlib.sha256()
    for path in sorted(WEB.rglob("*")):
        if path.is_file() and path.name != "sw.js":
            digest.update(path.name.encode() + path.read_bytes())
    version = digest.hexdigest()[:12]
    (WEB / "py" / "files.json").write_text(json.dumps({"version": version, "files": files}, indent=1))
    sw = WEB / "sw.js"
    sw.write_text(re.sub(r'const VERSION = "[^"]*";', f'const VERSION = "{version}";', sw.read_text(), count=1))
    return version


if __name__ == "__main__":
    files = copy_python()
    copy_fonts()
    make_icons()
    version = stamp_version(files)
    print(f"web/ updated ({len(files)} Python files, version {version})")
