// Builds web/lib/sympy-bundle.zip: sympy + mpmath precompiled to .pyc for the browser's Python.
// Pyodide ships sympy as raw .py files, so every launch recompiles ~850 files (most of the load time on a
// phone). Precompiled, importing sympy is ~7x faster. Only needs re-running if the Pyodide version changes.
//
//   cd tools/sympy_bundle && npm install && node build.mjs
import { loadPyodide } from "pyodide";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.join(here, "..", "..", "web", "lib", "sympy-bundle.zip");

const py = await loadPyodide();
await py.loadPackage(["sympy"], { messageCallback: () => {} });
py.runPython(`
import compileall, os, shutil, zipfile
site = "/lib/python3.12/site-packages"
stage = "/tmp/stage"
for pkg in ["sympy", "mpmath"]:
    shutil.copytree(os.path.join(site, pkg), os.path.join(stage, pkg),
                    ignore=shutil.ignore_patterns("tests", "testing", "benchmarks"))
    compileall.compile_dir(os.path.join(stage, pkg), quiet=1, legacy=True, optimize=2)  # .pyc next to each .py
    for root, _, files in os.walk(os.path.join(stage, pkg)):
        for name in files:
            if name.endswith(".py"):
                os.remove(os.path.join(root, name))  # keep only the compiled files
with zipfile.ZipFile("/tmp/bundle.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for root, _, files in os.walk(stage):
        for name in files:
            full = os.path.join(root, name)
            z.write(full, os.path.relpath(full, stage))
`);
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, py.FS.readFile("/tmp/bundle.zip"));
console.log(`wrote ${out} (${(fs.statSync(out).size / 1e6).toFixed(1)} MB)`);
