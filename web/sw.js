// Offline support: keeps the app, your Python files, Pyodide and sympy on the phone after the first visit.
const VERSION = "f5978089f97d"; // rewritten by tools/build_web.py whenever anything changes
const APP_CACHE = "app-" + VERSION;
const CDN_CACHE = "pyodide-v0.27.7";
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";

const APP_FILES = [
  "./", "index.html", "app.js", "worker.js", "manifest.webmanifest",
  "fonts/VoxelVerse.ttf", "fonts/VoxelVerseMono.ttf",
  "fonts/latinmodern-math.otf", "fonts/lmroman10-italic.otf", "fonts/lmmono10-regular.otf", // the math (LaTeX) font
  "icons/icon-192.png", "icons/icon-512.png", "icons/apple-touch-icon.png",
  "py/files.json", "lib/sympy-bundle.zip",
];
const CDN_FILES = ["pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"];

async function addAll(cache, urls) {
  // one failure shouldn't stop the rest from being saved
  await Promise.all(urls.map((url) => cache.add(new Request(url, { cache: "reload" })).catch(() => {})));
}

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const app = await caches.open(APP_CACHE);
    await addAll(app, APP_FILES);
    try {
      const list = await (await fetch("py/files.json", { cache: "reload" })).json();
      await addAll(app, list.files.map((name) => "py/" + name));
    } catch {}

    const cdn = await caches.open(CDN_CACHE);
    const missing = [];
    for (const name of CDN_FILES) if (!(await cdn.match(PYODIDE + name))) missing.push(PYODIDE + name);
    await addAll(cdn, missing);
    self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key !== APP_CACHE && key !== CDN_CACHE) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);

  if (url.href.startsWith(PYODIDE)) {
    // Pyodide files never change for a given version: use the saved copy.
    event.respondWith(caches.open(CDN_CACHE).then(async (cache) => {
      const hit = await cache.match(request, { ignoreSearch: true });
      if (hit) return hit;
      const response = await fetch(request);
      if (response.ok) cache.put(request, response.clone());
      return response;
    }));
    return;
  }

  if (url.origin === self.location.origin) {
    // The app itself: try the network (so updates arrive), fall back to the saved copy when offline.
    event.respondWith((async () => {
      const cache = await caches.open(APP_CACHE);
      try {
        const response = await Promise.race([
          fetch(request),
          new Promise((_, reject) => setTimeout(() => reject(new Error("slow")), 4000)),
        ]);
        if (response.ok) cache.put(request, response.clone());
        return response;
      } catch {
        const hit = await cache.match(request, { ignoreSearch: true });
        return hit || Response.error();
      }
    })());
  }
});
