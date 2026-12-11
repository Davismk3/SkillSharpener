// Runs Python (Pyodide) off the main thread so the page never freezes while sympy works.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
importScripts(PYODIDE + "pyodide.js");

let api = null;
let py = null;

const status = (text) => postMessage({ type: "status", text });

async function init() {
  status("Downloading Python…");
  // Precompiled sympy (tools/sympy_bundle): downloads while Python starts, and imports ~7x faster.
  const bundle = fetch("lib/sympy-bundle.zip").then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null);
  py = await loadPyodide({ indexURL: PYODIDE, stdout: console.log, stderr: console.warn });
  status("Loading sympy…");
  const zip = await bundle;
  if (zip) py.unpackArchive(zip, "zip", { extractDir: "/lib/python3.12/site-packages" });
  else await py.loadPackage(["sympy"], { messageCallback: () => {} }); // fallback: Pyodide's own copy
  status("Loading questions…");
  const list = await (await fetch("py/files.json", { cache: "no-cache" })).json();
  const home = py.FS.cwd();
  await Promise.all(list.files.map(async (name) => {
    const text = await (await fetch("py/" + name)).text();
    if (name.includes("/")) py.FS.mkdirTree(home + "/" + name.slice(0, name.lastIndexOf("/"))); // torch/nn/...
    py.FS.writeFile(home + "/" + name, text);
  }));
  status("Warming up…");
  py.runPython("import sys; sys.path.insert(0, '.')");
  api = py.pyimport("web_api");
  return JSON.parse(api.modes());
}

const ready = init();

onmessage = async ({ data }) => {
  const { id, type, arg } = data;
  try {
    let result;
    if (type === "init") result = await ready;
    else {
      await ready;
      if (type === "next") {
        result = JSON.parse(api.next_question(JSON.stringify(arg)));
        // questions graded by running torch code need NumPy (for the stand-in torch); fetch it while the user types
        if (result.needs_torch) py.loadPackage("numpy", { messageCallback: () => {} });
      }
      else if (type === "settings") result = JSON.parse(api.apply_settings(JSON.stringify(arg)));
      else if (type === "grade") {
        if (arg.needsTorch) await py.loadPackage("numpy", { messageCallback: () => {} }); // instant once loaded
        result = JSON.parse(api.grade(arg.response, arg.seconds ?? null));
      }
      else if (type === "runPython") {
        // torch here is a NumPy stand-in (web/torch_lite); NumPy downloads the first time it's needed
        if (/\b(torch|numpy)\b/.test(arg)) await py.loadPackage("numpy", { messageCallback: () => {} });
        result = JSON.parse(api.run_python(arg));
      }
      else if (type === "cppRequest") result = JSON.parse(api.cpp_request(arg));
      else if (type === "cppResult") result = JSON.parse(api.cpp_result(arg));
    }
    postMessage({ id, ok: true, result });
  } catch (err) {
    console.error(err);
    postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
