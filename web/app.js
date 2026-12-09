// Page logic for the web version of SkillSharpener (the same flow as gui.py).
const $ = (id) => document.getElementById(id);

const store = {
  get(key, fallback) { try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} },
};

// ---------- Python worker ----------

const worker = new Worker("worker.js");
const pending = new Map();
let nextId = 0;
worker.onmessage = ({ data }) => {
  if (data.type === "status") { loadStep = data.text; showLoad(); return; }
  const p = pending.get(data.id);
  if (!p) return;
  pending.delete(data.id);
  data.ok ? p.resolve(data.result) : p.reject(new Error(data.error));
};
// Loading message with a running clock, so a slow first download doesn't look frozen.
let loadStep = "Starting…";
const loadStart = performance.now();
const showLoad = () => { $("loadStatus").textContent = `${loadStep} ${Math.round((performance.now() - loadStart) / 1000)}s`; };
const loadClock = setInterval(showLoad, 1000);

const call = (type, arg) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, { resolve, reject });
  worker.postMessage({ id, type, arg });
});

// ---------- state ----------

let modes = [];
let question = null;      // { mode, text, hint }
let answered = false;
let busy = false;
let correct = 0, attempted = 0;
const times = [];
let startedAt = 0, timerId = null;

// ---------- mode menu ----------

function label(name) { return name === name.toLowerCase() ? name[0].toUpperCase() + name.slice(1) : name; }

function buildMenu(info) {
  modes = info.modes;
  const saved = store.get("modes", info.defaults);
  const list = $("modeList");
  list.textContent = "";
  for (const name of modes) {
    const row = document.createElement("label");
    row.className = "mode";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = name;
    box.checked = saved.includes(name);
    box.addEventListener("change", () => store.set("modes", selectedModes()));
    row.append(box, document.createTextNode(label(name)));
    list.append(row);
  }
}

function selectedModes() {
  return [...document.querySelectorAll("#modeList input:checked")].map((b) => b.value);
}

function setAll(value) {
  document.querySelectorAll("#modeList input").forEach((b) => { b.checked = value; });
  store.set("modes", selectedModes());
}

function showMenu() {
  stopTimer();
  $("menu").hidden = false;
  $("quiz").hidden = true;
  $("modesBtn").disabled = true;
}

function start() {
  if (!selectedModes().length) { $("menuWarn").textContent = "Pick at least one mode."; return; }
  $("menuWarn").textContent = "";
  $("menu").hidden = true;
  $("quiz").hidden = false;
  $("modesBtn").disabled = false;
  nextQuestion();
}

// ---------- quiz ----------

async function nextQuestion() {
  if (busy) return;
  busy = true;
  stopTimer();
  answered = false;
  $("question").className = "question loading";
  $("question").textContent = "…";
  $("feedback").textContent = "";
  $("feedback").className = "out";
  $("hint").textContent = "";
  $("timer").textContent = "";
  $("insertChip").hidden = true;
  $("submitBtn").textContent = "Submit";
  $("submitBtn").disabled = $("hintBtn").disabled = true;
  $("answer").value = "";
  try {
    question = await call("next", selectedModes());
  } catch (err) {
    $("question").textContent = "Couldn't make a question: " + err.message;
    busy = false;
    return;
  }
  $("modeLabel").textContent = question.mode;
  setQuestionText(question.text);
  $("hintBtn").disabled = !question.hint;
  $("submitBtn").disabled = false;
  busy = false;
  startTimer();
  if (!matchMedia("(pointer: coarse)").matches || document.activeElement === $("answer")) $("answer").focus();
}

function setQuestionText(text) {
  const box = $("question");
  box.className = "question";
  box.textContent = text;
  fitQuestion();
}

// A line of math that would wrap at the big pixel size but fits on one line at the small size
// (e.g. a long f(x, y, z) or a matrix row) switches the question to the small size.
function fitQuestion() {
  const box = $("question");
  if (!question || box.classList.contains("loading")) return;
  const probe = document.createElement("span");
  probe.style.cssText = "position:absolute;visibility:hidden;white-space:pre";
  box.append(probe);
  const width = (line, size) => { probe.style.fontSize = size; probe.textContent = line; return probe.offsetWidth; };
  const lines = question.text.split("\n");
  const shrink = lines.some((line) => width(line, "24px") > box.clientWidth && width(line, "16px") <= box.clientWidth);
  probe.remove();
  box.classList.toggle("small", shrink);
}
document.fonts.ready.then(fitQuestion);
addEventListener("resize", fitQuestion);

async function submit() {
  if (busy) return;
  if (answered) { nextQuestion(); return; }
  const response = $("answer").value.trim();
  if (!response) return;

  busy = true;
  const submittedAt = performance.now(); // grading time doesn't count against you
  let result;
  try {
    result = await call("grade", response);
  } catch (err) {
    result = { status: "retry", message: "Something went wrong checking that: " + err.message };
  }
  startedAt += performance.now() - submittedAt;
  busy = false;

  $("feedback").textContent = result.message;
  $("feedback").className = "out " + result.status;
  if (result.status === "retry") return;

  answered = true;
  times.push(stopTimer());
  const mean = times.reduce((a, b) => a + b, 0) / times.length;
  $("avg").textContent = `Avg ${formatTime(mean)} / question`;
  attempted += 1;
  if (result.status === "correct") correct += 1;
  $("score").textContent = `Score ${correct} / ${attempted}`;
  $("submitBtn").textContent = "Next →";
}

function showHint() {
  if (question && question.hint) $("hint").textContent = "Hint: " + question.hint;
}

// ---------- timer ----------

function formatTime(seconds) {
  if (seconds < 60) return seconds.toFixed(1) + "s";
  const s = seconds % 60;
  return `${Math.floor(seconds / 60)}:${s < 10 ? "0" : ""}${s.toFixed(1)}`;
}

function startTimer() {
  startedAt = performance.now();
  $("timer").classList.remove("stopped");
  clearInterval(timerId);
  const tick = () => { if (!busy) $("timer").textContent = formatTime((performance.now() - startedAt) / 1000); };
  tick();
  timerId = setInterval(tick, 100);
}

function stopTimer() {
  if (timerId === null) return 0;
  clearInterval(timerId);
  timerId = null;
  const elapsed = (performance.now() - startedAt) / 1000;
  $("timer").textContent = formatTime(elapsed);
  $("timer").classList.add("stopped");
  return elapsed;
}

// ---------- answer box helpers ----------

let caret = null; // where to insert when a key or the selection chip is tapped
const answer = $("answer");
const rememberCaret = () => { caret = [answer.selectionStart, answer.selectionEnd]; };
["keyup", "click", "input", "select", "blur"].forEach((e) => answer.addEventListener(e, rememberCaret));

function insert(text, back = 0) {
  const [a, b] = caret || [answer.value.length, answer.value.length];
  answer.value = answer.value.slice(0, a) + text + answer.value.slice(b);
  const pos = a + text.length - back;
  answer.focus();
  answer.setSelectionRange(pos, pos);
  rememberCaret();
}

function moveCaret(step) {
  const [a] = caret || [answer.value.length];
  const pos = Math.max(0, Math.min(answer.value.length, a + step));
  answer.focus();
  answer.setSelectionRange(pos, pos);
  rememberCaret();
}

const KEYS = [
  ["←", () => moveCaret(-1)], ["→", () => moveCaret(1)],
  ["^", "^"], ["(", "("], [")", ")"], ["[", "["], ["]", "]"], [",", ", "], ["/", "/"], ["*", "*"],
  ["+", " + "], ["-", " - "], ["=", " = "], ["x", "x"], ["y", "y"], ["√", "sqrt()", 1], ["ln", "ln()", 1], ["e^", "e^"],
  ["⌫", () => {
    const [a, b] = caret || [answer.value.length, answer.value.length];
    const from = a === b ? Math.max(0, a - 1) : a;
    answer.value = answer.value.slice(0, from) + answer.value.slice(b);
    answer.focus(); answer.setSelectionRange(from, from); rememberCaret();
  }],
];
for (const [text, action, back] of KEYS) {
  const key = document.createElement("button");
  key.type = "button";
  key.textContent = text;
  key.tabIndex = -1;
  key.addEventListener("pointerdown", (e) => e.preventDefault()); // keep the keyboard open
  key.addEventListener("click", () => (typeof action === "function" ? action() : insert(action, back || 0)));
  $("keys").append(key);
}

// Selecting part of the question offers to drop it into the answer (and copies it on desktop).
document.addEventListener("selectionchange", () => {
  const sel = document.getSelection();
  const text = sel ? sel.toString() : "";
  const inQuestion = text && sel.anchorNode && $("question").contains(sel.anchorNode);
  if (!inQuestion) return;
  $("insertChip").textContent = "Insert “" + (text.length <= 24 ? text : text.slice(0, 21) + "…") + "” ↓";
  $("insertChip").dataset.text = text;
  $("insertChip").hidden = false;
});
$("question").addEventListener("mouseup", () => {
  const text = document.getSelection().toString();
  if (text && navigator.clipboard) navigator.clipboard.writeText(text).catch(() => {});
});
$("insertChip").addEventListener("pointerdown", (e) => e.preventDefault());
$("insertChip").addEventListener("click", () => {
  insert($("insertChip").dataset.text || "");
  $("insertChip").hidden = true;
  document.getSelection().removeAllRanges();
});

// ---------- scratch paper ----------

const scratch = $("scratchText");
scratch.value = store.get("scratch", "");
scratch.addEventListener("input", () => store.set("scratch", scratch.value));
$("clearScratch").addEventListener("click", () => { scratch.value = ""; store.set("scratch", ""); scratch.focus(); });
$("scratchBtn").addEventListener("click", () => { $("scratch").classList.add("open"); scratch.focus(); });
$("closeScratch").addEventListener("click", () => { $("scratch").classList.remove("open"); scratch.blur(); });

// ---------- wiring ----------

$("allBtn").addEventListener("click", () => setAll(true));
$("noneBtn").addEventListener("click", () => setAll(false));
$("startBtn").addEventListener("click", start);
$("modesBtn").addEventListener("click", showMenu);
$("submitBtn").addEventListener("click", submit);
$("skipBtn").addEventListener("click", nextQuestion);
$("hintBtn").addEventListener("click", showHint);
answer.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } });
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && answered && document.activeElement !== answer && document.activeElement !== scratch) nextQuestion();
});

call("init").then((info) => {
  buildMenu(info);
  $("startBtn").disabled = false;
  $("startBtn").textContent = "Start →";
  clearInterval(loadClock);
  $("loadStatus").textContent = "";
}).catch((err) => {
  clearInterval(loadClock);
  $("loadStatus").textContent = "Couldn't start Python: " + err.message + " (check your connection for the first launch)";
});

if ("serviceWorker" in navigator && location.protocol !== "file:") {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
