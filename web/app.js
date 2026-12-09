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
let firstKeyAt = null; // typing mode: speed is timed from the first keystroke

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
  firstKeyAt = null;
  $("question").className = "question loading";
  $("question").textContent = "…";
  $("feedback").textContent = "";
  $("feedback").className = "out";
  $("hint").textContent = "";
  $("timer").textContent = "";
  $("insertChip").hidden = true;
  $("submitBtn").textContent = "Submit";
  $("submitBtn").disabled = $("hintBtn").disabled = true;
  $("answer").value = $("codeAnswer").value = "";
  try {
    question = await call("next", selectedModes());
  } catch (err) {
    $("question").textContent = "Couldn't make a question: " + err.message;
    busy = false;
    return;
  }
  $("modeLabel").textContent = question.mode;
  setQuestionText(question);
  $("hintBtn").disabled = !question.hint;
  $("submitBtn").disabled = false;
  const wasTyping = document.activeElement === answer;
  useField(question.multiline, CODE_MODES.includes(question.mode));
  answer.classList.toggle("codefont", !!question.code_input); // type code in the code font
  $("keys").hidden = !!question.timed; // typing practice: just the keyboard
  busy = false;
  startTimer();
  if (!matchMedia("(pointer: coarse)").matches || wasTyping) answer.focus();
}

// Code tokens from rich.py: [[type, text], ...] -> colored spans (VS Code Dark+)
function codeSpans(tokens, parent) {
  for (const [type, text] of tokens) {
    const span = document.createElement("span");
    span.className = "t-" + type;
    span.textContent = text;
    parent.append(span);
  }
}

// Draw the question from rich.py's blocks: prose lines (with `inline code`), multiple-choice
// options as half-size lines, and code as VS Code-style panels.
function setQuestionText(q) {
  const box = $("question");
  box.className = "question";
  box.textContent = "";
  for (const block of q.rich) {
    if (block[0] === "code") {
      const [, numbered, lines] = block;
      const panel = document.createElement("div");
      panel.className = "codeblock";
      const width = String(lines.length).length;
      lines.forEach((tokens, i) => {
        const row = document.createElement("div");
        row.className = "cl";
        if (numbered) {
          const ln = document.createElement("span");
          ln.className = "ln";
          ln.style.minWidth = width + "ch";
          ln.textContent = i + 1;
          row.append(ln);
        }
        codeSpans(tokens, row);
        if (!tokens.length) row.append("\u200b"); // keep empty lines' height
        panel.append(row);
      });
      box.append(panel);
      continue;
    }
    let plain = null; // consecutive prose lines share one block so they wrap like text
    for (const [isChoice, runs] of block[1]) {
      const line = document.createElement(isChoice ? "div" : "span");
      if (isChoice) line.className = "choice";
      for (const [kind, content] of runs) {
        if (kind === "plain") line.append(content);
        else {
          const code = document.createElement("code");
          code.className = "icode";
          codeSpans(content, code);
          line.append(code);
        }
      }
      if (!runs.length) line.append("\u200b"); // a blank line keeps its height
      if (isChoice) { box.append(line); plain = null; continue; }
      if (!plain) { plain = document.createElement("div"); plain.className = "prose"; box.append(plain); }
      else plain.append("\n");
      plain.append(line);
    }
  }
  fitQuestion();
  requestAnimationFrame(fitQuestion); // again once layout has settled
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
  const lines = question.rich.filter((b) => b[0] === "text").flatMap((b) => b[1]) // prose lines only (code is
    .filter(([isChoice]) => !isChoice).map(([, runs]) => runs.map(([k, c]) => k === "plain" ? c : c.map((t) => t[1]).join("")).join(""));
  const narrow = matchMedia("(max-width: 760px)").matches;
  const shrink = (narrow && CODE_MODES.includes(question.mode)) // code reads better unwrapped on a phone
    || lines.some((line) => width(line, "24px") > box.clientWidth && width(line, "16px") <= box.clientWidth);
  probe.remove();
  box.classList.toggle("small", shrink);
}
document.fonts.ready.then(fitQuestion);
addEventListener("resize", fitQuestion);

async function submit() {
  if (busy) return;
  if (answered) { nextQuestion(); return; }
  const response = question.multiline ? answer.value.replace(/\s+$/, "") : answer.value.trim();
  if (!response) return;

  busy = true;
  const submittedAt = performance.now(); // grading time doesn't count against you
  let result;
  try {
    const seconds = question.timed ? (submittedAt - (firstKeyAt ?? startedAt)) / 1000 : null;
    result = await call("grade", { response, seconds });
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
  if (result.status !== "done") { // typing results aren't right/wrong, so they don't count in the score
    attempted += 1;
    if (result.status === "correct") correct += 1;
    $("score").textContent = `Score ${correct} / ${attempted}`;
  }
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
let answer = $("answer"); // the one-line box, or the code box for write-the-code questions
const rememberCaret = () => { caret = [answer.selectionStart, answer.selectionEnd]; };
for (const field of [$("answer"), $("codeAnswer")]) {
  ["keyup", "click", "input", "select", "blur"].forEach((e) => field.addEventListener(e, rememberCaret));
}
const CODE_MODES = ["C++", "Python", "PyTorch"];

function useField(multiline, codeKeys) {
  answer = multiline ? $("codeAnswer") : $("answer");
  $("answer").hidden = multiline;
  $("codeAnswer").hidden = !multiline;
  $("submitTip").textContent = multiline ? "⌘/Ctrl+Enter submits · Enter again for the next question"
                                         : "Enter submits · Enter again for the next question";
  caret = null;
  buildKeys(codeKeys ? CODE_KEYS : MATH_KEYS);
}

// Enter in the code box keeps the indentation (one level deeper after : or {).
function newLine() {
  const [a] = caret || [answer.value.length];
  const line = answer.value.slice(answer.value.lastIndexOf("\n", a - 1) + 1, a);
  let indent = line.match(/^\s*/)[0];
  if (/[:{]\s*$/.test(line)) indent += "    ";
  insert("\n" + indent);
}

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

const backspace = () => {
  const [a, b] = caret || [answer.value.length, answer.value.length];
  const from = a === b ? Math.max(0, a - 1) : a;
  answer.value = answer.value.slice(0, from) + answer.value.slice(b);
  answer.focus(); answer.setSelectionRange(from, from); rememberCaret();
};
const CODE_KEYS = [
  ["←", () => moveCaret(-1)], ["→", () => moveCaret(1)], ["⇥", "    "], ["⏎", newLine],
  ["(", "("], [")", ")"], ["[", "["], ["]", "]"], ["{", "{"], ["}", "}"], [":", ":"], [";", ";"], ["=", " = "],
  [".", "."], [",", ", "], ["_", "_"], ['"', '"'], ["'", "'"], ["*", "*"], ["&", "&"], ["<", "<"], [">", ">"],
  ["->", "->"], ["::", "::"], ["@", " @ "], ["#", "# "], ["-", "-"], ["+", "+"], ["/", "/"], ["!", "!"], ["⌫", backspace],
];
const MATH_KEYS = [
  ["←", () => moveCaret(-1)], ["→", () => moveCaret(1)],
  ["^", "^"], ["(", "("], [")", ")"], ["[", "["], ["]", "]"], [",", ", "], ["/", "/"], ["*", "*"],
  ["+", " + "], ["-", " - "], ["=", " = "], ["x", "x"], ["y", "y"], ["√", "sqrt()", 1], ["ln", "ln()", 1], ["e^", "e^"],
  ["⌫", backspace],
];
let shownKeys = null;
function buildKeys(keys) {
  if (keys === shownKeys) return;
  shownKeys = keys;
  $("keys").textContent = "";
  for (const [text, action, back] of keys) {
    const key = document.createElement("button");
    key.type = "button";
    key.textContent = text;
    key.tabIndex = -1;
    key.addEventListener("pointerdown", (e) => e.preventDefault()); // keep the keyboard open
    key.addEventListener("click", () => (typeof action === "function" ? action() : insert(action, back || 0)));
    $("keys").append(key);
  }
}
buildKeys(MATH_KEYS);

// Selecting part of the question offers to drop it into the answer (and copies it on desktop).
document.addEventListener("selectionchange", () => {
  const sel = document.getSelection();
  const text = sel ? sel.toString() : "";
  const inQuestion = text && sel.anchorNode && $("question").contains(sel.anchorNode);
  if (!inQuestion || (question && question.timed)) return; // no pasting the text in typing mode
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
$("answer").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } });
$("answer").addEventListener("input", () => { if (firstKeyAt === null && $("answer").value) firstKeyAt = performance.now(); });
$("codeAnswer").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey || e.shiftKey || answered)) { e.preventDefault(); submit(); }
  else if (e.key === "Enter") { e.preventDefault(); rememberCaret(); newLine(); }
  else if (e.key === "Tab" && !e.shiftKey) { e.preventDefault(); rememberCaret(); insert("    "); }
});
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
