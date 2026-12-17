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
let missed = false;       // a write-code question answered wrong once: it stays open for another try
let busy = false;
let correct = 0, attempted = 0;
const times = [];
let startedAt = 0, timerId = null;
let firstKeyAt = null; // typing mode: speed is timed from the first keystroke

// ---------- mode menu ----------

function label(name) { return name === name.toLowerCase() ? name[0].toUpperCase() + name.slice(1) : name; }

const CUSTOM = "Typing Custom"; // practices one text you choose, so All leaves it out

function buildMenu(info) {
  modes = info.modes;
  const renamed = {
    "arithmetic": "Arithmetic", "combinatorics": "Combinatorics", "algebra": "Algebra",
    "linear algebra": "Linear Algebra", "geometry": "Geometry", "trigonometry": "Trigonometry",
    "calculus derivatives": "Derivatives", "calculus integration": "Integration",
    "machine learning": "ML Models", "typing words": "Typing Words", "typing code": "Typing Code",
    "typing custom": "Typing Custom", "math games": "24", "vector calculus": "Vectors & Tensors",
    "level 1": "Mental Math", "mental-verbal": "Mental Math"
  }; // modes saved under their old names
  const saved = store.get("modes", info.defaults).map((name) => renamed[name] || name);
  const settings = store.get("settings", {});
  for (const [old, name] of Object.entries(renamed))
    if (old in settings) { settings[name] = settings[old]; delete settings[old]; store.set("settings", settings); }
  const list = $("modeList");
  list.textContent = "";
  list.classList.add("compact-columns");
  const columns = [document.createElement("div"), document.createElement("div")];
  columns.forEach((column) => { column.className = "mode-column"; list.append(column); });
  const categories = info.categories || { modes };
  for (const [category, names] of Object.entries(categories)) {
    const group = document.createElement("div");
    group.className = "category";
    const heading = document.createElement("div");
    heading.className = "category-name";
    heading.textContent = label(category);
    group.append(heading);
    for (const name of names) {
      const row = document.createElement("label");
      row.className = "mode";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.value = name;
      box.checked = saved.includes(name);
      box.addEventListener("change", () => store.set("modes", selectedModes()));
      row.append(box, document.createTextNode(label(name)));
      group.append(row);
    }
    const column = ["Foundations", "Programming", "Voice"].includes(category) ? columns[0] : columns[1];
    column.append(group);
  }
}

function selectedModes() {
  return [...document.querySelectorAll("#modeList input:checked")].map((b) => b.value);
}

function setAll(value) {
  document.querySelectorAll("#modeList input[type=checkbox]").forEach((b) => { b.checked = value && b.value !== CUSTOM; });
  store.set("modes", selectedModes());
}

function showMenu() {
  stopTimer();
  stopAfk(); // no more talking or listening behind the menu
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
  missed = false;
  $("skipBtn").textContent = "Skip";
  firstKeyAt = null;
  $("question").className = "question loading";
  $("question").textContent = "…";
  $("feedback").textContent = "";
  $("feedback").className = "out";
  $("hint").textContent = "";
  $("reveal").textContent = "";
  $("revealBtn").hidden = true;
  $("revealBtn").textContent = "Reveal code";
  $("timer").textContent = "";
  $("insertChip").hidden = true;
  $("submitBtn").textContent = "Submit";
  $("submitBtn").disabled = $("hintBtn").disabled = true;
  $("answer").value = $("codeAnswer").value = "";
  try {
    question = await call("next", { modes: selectedModes(), settings: store.get("settings", {}) });
  } catch (err) {
    $("question").textContent = "Couldn't make a question: " + err.message;
    busy = false;
    return;
  }
  showQuestion();
}

function showQuestion() {
  $("modeLabel").textContent = question.mode;
  showSettings();
  if (["C++", "OpenGL"].includes(question.mode) && runLang !== "cpp") setRunLang("cpp");  // the runner follows the question's language
  else if (["Python", "PyTorch", "ML Models"].includes(question.mode) && runLang !== "python") setRunLang("python");
  setQuestionText(question);
  answerLang = question.code_lang || "python";
  redrawAnswer();
  $("questionScratchWrap").hidden = !question.math;
  if (CODE_MODES.includes(question.mode)) showSide("sideProgramming");
  else if (question.math) showSide("sideMath");
  $("questionScratch").value = "";
  $("speechControls").hidden = !question.speech;
  stopAfk();
  if (question.speech) askAloud(question);
  $("hintBtn").disabled = !question.hint;
  $("revealBtn").hidden = !question.reveal;
  $("submitBtn").disabled = false;
  const wasTyping = document.activeElement === answer;
  useField(question.multiline, CODE_MODES.includes(question.mode), question.mode === "Einstein Summation");
  $("answerWrap").hidden = question.multiline;
  $("answerWrap").classList.toggle("typeset", question.mode === "Einstein Summation");
  $("answerIndexPreview").hidden = question.mode !== "Einstein Summation";
  if (question.mode === "Einstein Summation")
    $("submitTip").textContent = "Enter submits · lower: _i or Aij · upper: ^i";
  updateIndexPreview();
  if (question.speech) $("keys").hidden = true;
  answer.classList.toggle("codefont", !!question.code_input); // type code in the code font
  $("keys").hidden = !!question.timed || !!question.speech; // typing uses the keyboard; speech uses the mic
  if (question.timed) { // typing: no Submit button; it's scored when you reach the end of the text
    $("submitBtn").hidden = true;
    $("submitTip").textContent = question.finish_at ? "Scored when you reach the end · Enter for the next one" : "";
  } else $("submitBtn").hidden = false;
  busy = false;
  const card = !!question.flashcard; // Vocab: no answer, just flip the card
  $("question").classList.toggle("flashcard", card);
  $("hintBtn").hidden = card;
  if (card) {
    $("answerWrap").hidden = $("keys").hidden = $("submitBtn").hidden = true;
    $("revealBtn").hidden = false;
    $("revealBtn").textContent = "Flip card";
    $("skipBtn").textContent = "Next →";
    $("submitTip").textContent = "Space or Enter flips · again for the next card";
    stopTimer();
    $("timer").textContent = "";
    $("revealBtn").focus();
    return;
  }
  if (question.timed) { // typing: the clock starts with your first character
    clearInterval(timerId);
    timerId = null;
    $("timer").textContent = formatTime(0);
    $("timer").classList.remove("stopped");
  } else startTimer();
  const empty = question.settings && Object.values(question.settings.values).some((v) => v === "");
  if (empty) $("settings").querySelector("input").focus(); // nothing to practice yet: fill in the box first
  else if (!matchMedia("(pointer: coarse)").matches || wasTyping) answer.focus();
}

// ---------- AFK: hands-free. Each question is read aloud, the answer is heard, the feedback is spoken, and the
// next question starts by itself. Nothing waits for a tap: silence or a mumble just means listening again. ----------

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;   // the microphone session in progress
let utterance = null;     // kept here: Chrome can drop an utterance's events once nothing refers to it
let afkTimers = [];
let unheard = 0;          // listens in a row that heard nothing (every third, the question is read again)

const afkOn = (q) => q === question && q.speech && !answered && $("menu").hidden;
const later = (fn, ms) => afkTimers.push(setTimeout(fn, ms));

function stopAfk() {
  afkTimers.forEach(clearTimeout);
  afkTimers = [];
  if (recognition) { recognition.onend = recognition.onresult = recognition.onerror = null; try { recognition.abort(); } catch {} recognition = null; }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}

// Say text, then call next once: on the voice's end event, or after a generous estimate if it never comes.
function say(text, next) {
  if (!("speechSynthesis" in window)) { later(next, 1500); return; }
  speechSynthesis.cancel();
  let done = false;
  const finish = () => { if (!done) { done = true; later(next, 400); } };
  later(() => {
    utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-US";
    utterance.onend = utterance.onerror = finish;
    try { speechSynthesis.speak(utterance); } catch { finish(); }
  }, 120); // speaking right after cancel() is sometimes dropped
  later(finish, 2500 + text.length * 90);
}

function askAloud(q) {
  unheard = 0;
  $("speechStatus").textContent = "Reading the question…";
  say(q.spoken || q.text, () => listen(q));
}

function listen(q) {
  if (!afkOn(q)) return;
  if (!SpeechRecognition) {
    $("speechStatus").textContent = "This browser can't listen. Use Chrome or Safari for hands-free mode.";
    return;
  }
  if (recognition) { recognition.onend = null; try { recognition.abort(); } catch {} }
  const heard = recognition = new SpeechRecognition();
  heard.lang = "en-US";
  heard.interimResults = false;
  heard.maxAlternatives = 1;
  let got = false, blocked = false;
  heard.onresult = (event) => {
    got = true;
    answer.value = event.results[0][0].transcript;
    $("speechStatus").textContent = `Heard: “${answer.value}”`;
    submit();
  };
  heard.onerror = (event) => {
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      blocked = true;
      $("speechStatus").textContent = "The microphone is blocked. Allow it for this site, then press Speak answer.";
    }
  };
  heard.onend = () => {
    if (recognition === heard) recognition = null;
    if (got || blocked || !afkOn(q)) return;
    unheard += 1;
    if (unheard % 3 === 0) say(q.spoken || q.text, () => listen(q)); // been quiet a while: ask again
    else later(() => listen(q), 250);
  };
  try {
    heard.start();
    $("speechStatus").textContent = "🎙 Listening for your answer…";
    later(() => { if (recognition === heard && !got) try { heard.stop(); } catch {} }, 15000); // never hang
  } catch {
    later(() => listen(q), 1000);
  }
}

$("listenBtn").addEventListener("click", () => { stopAfk(); if (question && question.speech && !answered) listen(question); });

// ---------- a mode's own settings (typing custom's text, 24's target), shown with its questions ----------

let settingsFor = null; // the mode whose settings the bar shows

function showSettings() {
  const bar = $("settings");
  const settings = question.settings;
  if (!settings) { bar.hidden = true; settingsFor = null; return; }
  bar.hidden = false;
  if (settingsFor === question.mode) return; // keep what's typed in the boxes
  settingsFor = question.mode;
  bar.textContent = "";
  for (const field of settings.fields) {
    const wrap = document.createElement("label");
    wrap.className = "setting " + field.kind;
    wrap.append(field.label);
    const box = document.createElement("input");
    box.dataset.key = field.key;
    box.value = settings.values[field.key];
    box.autocomplete = "off";
    box.autocapitalize = "off";
    box.spellcheck = false;
    if (field.kind === "int") { box.inputMode = "numeric"; box.size = 4; }
    box.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); applySettings(); } });
    wrap.append(box);
    bar.append(wrap);
  }
  const apply = document.createElement("button");
  apply.type = "button";
  apply.textContent = "Apply";
  apply.addEventListener("click", applySettings);
  bar.append(apply);
}

async function applySettings() {
  if (busy) return;
  const values = {};
  for (const box of $("settings").querySelectorAll("input")) values[box.dataset.key] = box.value;
  busy = true;
  let result;
  try {
    result = await call("settings", { mode: question.mode, values });
  } catch (err) {
    result = { error: err.message };
  }
  busy = false;
  if (result.error) {
    $("feedback").textContent = result.error;
    $("feedback").className = "out retry";
    return;
  }
  const saved = store.get("settings", {}); // remembered for next time
  saved[question.mode] = values;
  store.set("settings", saved);
  stopTimer();
  answered = false;
  missed = false;
  firstKeyAt = null;
  $("skipBtn").textContent = "Skip";
  $("submitBtn").textContent = "Submit";
  $("feedback").textContent = "";
  $("feedback").className = "out";
  $("hint").textContent = "";
  $("reveal").textContent = "";
  $("answer").value = $("codeAnswer").value = "";
  question = result;
  showQuestion();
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
  renderRich(box, q.rich);
  fitQuestion();
  requestAnimationFrame(fitQuestion); // again once layout has settled
}

// Draw rich.py blocks into box (the question, feedback with code, or the revealed answer).
function renderRich(box, blocks) {
  box.textContent = "";
  for (const block of blocks) {
    if (block[0] === "code") {
      const [, wrapComments, lines] = block;
      const panel = document.createElement("div");
      panel.className = "codeblock";
      const width = String(lines.length).length;
      lines.forEach((tokens, i) => {
        const row = document.createElement("div");
        row.className = "cl";
        const ln = document.createElement("span");
        ln.className = "ln";
        ln.style.minWidth = width + "ch";
        ln.textContent = i + 1;
        row.append(ln);
        const last = tokens[tokens.length - 1];
        const commentOnly = wrapComments && last && last[0] === "comment" && tokens.slice(0, -1).every(([, t]) => !t.trim());
        if (commentOnly) {
          // a comment line wraps (code lines scroll), with continuation lines lined up after the # or //
          // (the hanging indent covers the line number, its 20px margin, the code's indent and the marker)
          const indent = tokens.slice(0, -1).reduce((n, [, t]) => n + t.length, 0);
          const marker = last[1].startsWith("//") ? 3 : 2;
          const hang = `(${width + indent + marker}ch + 20px)`;
          row.classList.add("cwrap");
          row.style.paddingLeft = `calc(16px + ${hang})`;
          row.style.textIndent = `calc(-1 * ${hang})`;
          row.append(" ".repeat(indent));
          codeSpans([last], row);
        } else codeSpans(tokens, row);
        if (!tokens.length) row.append("\u200b"); // keep empty lines' height
        panel.append(row);
      });
      box.append(panel);
      continue;
    }
    if (block[0] === "matrix") { // matrix rows in the LaTeX typewriter font, so the columns line up
      const panel = document.createElement("div");
      panel.className = "math display matrix";
      panel.textContent = block[1].join("\n");
      box.append(panel);
      continue;
    }
    let plain = null; // consecutive prose lines share one block so they wrap like text
    for (const [isChoice, runs, aligned] of block[1]) {
      const line = document.createElement(isChoice ? "div" : "span");
      if (isChoice) line.className = "choice";
      if (aligned) line.classList.add("aligned");
      for (const [kind, content] of runs) {
        if (kind === "plain") line.append(content);
        else if (kind === "math") line.append(mathBox(...content));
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
}

// Typeset math from rich.py: [text, italic, level] pieces in the LaTeX font, in a box. An equation that
// stands alone (display) gets a roomier box than a variable inside a sentence.
function mathBox(display, pieces) {
  const box = document.createElement("span");
  box.className = display ? "math display" : "math";
  let under = null; // what's under a square root's bar
  let stack = null; // A^i_j: the upper index over the lower one
  for (const [text, italic, level, mark] of pieces) {
    const piece = document.createElement(italic ? "i" : "span");
    piece.textContent = text;
    if (mark?.startsWith("stack")) {
      if (!stack) {
        stack = document.createElement("span"); stack.className = "stack";
        stack.append(document.createElement("span"), document.createElement("span"));
        (under || box).append(stack);
      }
      stack.children[level > 0 ? 0 : 1].append(piece);
      continue;
    }
    stack = null;
    if (level) piece.className = level < 0 ? "sub" : level > 1 ? "sup2" : "sup";
    if (mark === "compact-index") piece.classList.add("compact-index");
    if (mark?.startsWith("root")) piece.className += " " + mark; // "root" or "root tall"
    if (mark?.startsWith("bar")) {
      if (!under) { under = document.createElement("span"); under.className = mark.replace("bar", "under"); box.append(under); }
      under.append(piece);
    } else { under = null; box.append(piece); }
  }
  return box;
}

// A line of math that would wrap at the big pixel size but fits on one line at the small size
// (e.g. a long f(x, y, z) or a matrix row) switches the question to the small size.
function fitQuestion() {
  const box = $("question");
  if (!question || box.classList.contains("loading")) return;
  const probe = document.createElement("span");
  probe.style.cssText = "position:absolute;visibility:hidden;white-space:pre";
  box.append(probe);
  const width = ([line, aligned], size) => {
    probe.style.fontSize = size; probe.classList.toggle("aligned", aligned); probe.textContent = line; return probe.offsetWidth;
  };
  const lines = question.rich.filter((b) => b[0] === "text").flatMap((b) => b[1]) // prose lines only (code is
    .filter(([isChoice]) => !isChoice)
    .map(([, runs, aligned]) => [runs.map(([k, c]) => k === "plain" ? c : k === "math" ? c[1].map((p) => p[0]).join("")
      : c.map((t) => t[1]).join("")).join(""), !!aligned]);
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
  if (question.needs_torch) { // these run the answer (training included), which can take a few seconds
    $("feedback").textContent = "Running your code…";
    $("feedback").className = "out done";
  }
  let result;
  try {
    const seconds = question.timed ? (submittedAt - (firstKeyAt ?? startedAt)) / 1000 : null;
    result = await call("grade", { response, seconds, needsTorch: !!question.needs_torch });
  } catch (err) {
    result = { status: "retry", message: "Something went wrong checking that: " + err.message };
  }
  startedAt += performance.now() - submittedAt;
  busy = false;

  if (result.rich) renderRich($("feedback"), result.rich);
  else $("feedback").textContent = result.message;
  $("feedback").className = "out " + result.status;
  if (result.status === "retry") {
    if (question.speech) { // couldn't make out the answer: say so, then listen again
      const q = question;
      say(result.spoken || result.message, () => listen(q));
    }
    return;
  }
  if (result.retryable) { // wrong code: it scores as a miss, but stays open to fix and resubmit
    if (!missed) {
      missed = true;
      attempted += 1;
      $("score").textContent = `Score ${correct} / ${attempted}`;
      $("skipBtn").textContent = "Next →";
    }
    answer.focus();
    return;
  }
  $("reveal").textContent = ""; // the feedback shows the code now
  $("revealBtn").hidden = true;

  answered = true;
  times.push(stopTimer());
  const mean = times.reduce((a, b) => a + b, 0) / times.length;
  $("avg").textContent = `Avg ${formatTime(mean)} / question`;
  if (result.status !== "done" && !missed) { // typing isn't right/wrong; a fixed miss already counted
    attempted += 1;
    if (result.status === "correct") correct += 1;
    $("score").textContent = `Score ${correct} / ${attempted}`;
  }
  $("submitBtn").textContent = "Next →";
  $("skipBtn").textContent = "Skip";
  if (question.speech) { // say how it went, then on to the next question
    const q = question;
    say(result.spoken || result.message, () => { if (q === question && answered && $("menu").hidden) nextQuestion(); });
  }
}

// Show the model answer but keep the question open: another approach may be right too.
function showReveal() {
  if (question && question.flashcard && !answered) { // flip the card: the definition and an example
    answered = true;
    $("revealBtn").hidden = true;
    $("feedback").className = "out card-back";
    $("feedback").textContent = question.back;
    $("skipBtn").focus();
    return;
  }
  if (!question || !question.reveal || answered) return;
  const box = $("reveal");
  renderRich(box, [["text", [[false, [["plain", "One way to write it (you can still answer):"]]]]], ...question.reveal]);
}

function showHint() {
  if (question && question.hint) $("hint").textContent = "Hint: " + question.hint;
}

function updateIndexPreview() {
  const box = $("answerIndexPreview");
  box.style.transform = "translateX(" + String(-$("answer").scrollLeft) + "px)";
  if (!question || question.mode !== "Einstein Summation" || !$("answer").value) {
    box.textContent = "";
    return;
  }
  box.textContent = "";
  let pos = 0;
  const value = $("answer").value;
  let consumedUntil = 0;
  const bases = /epsilon|[A-Za-zδϵε]/gi;
  const lowerUnicode = new Map([["₀", "0"], ["₁", "1"], ["₂", "2"], ["₃", "3"], ["₄", "4"],
    ["₅", "5"], ["₆", "6"], ["₇", "7"], ["₈", "8"], ["₉", "9"], ["ᵢ", "i"], ["ⱼ", "j"], ["ₖ", "k"]]);
  const upperUnicode = new Map([["⁰", "0"], ["¹", "1"], ["²", "2"], ["³", "3"], ["⁴", "4"],
    ["⁵", "5"], ["⁶", "6"], ["⁷", "7"], ["⁸", "8"], ["⁹", "9"], ["ᶦ", "i"], ["ⁱ", "i"],
    ["ʲ", "j"], ["ᵏ", "k"]]);
  const addIndex = (kind, text) => {
    if (!text) return;
    const span = document.createElement("span");
    span.className = "index-" + kind;
    span.textContent = text;
    box.append(span);
  };
  for (const baseMatch of value.matchAll(bases)) {
    if (baseMatch.index < consumedUntil) continue;
    let cursor = baseMatch.index + baseMatch[0].length;
    let upper = "", lower = "";
    let found = false;
    while (value[cursor] === "^" || value[cursor] === "_") {
      const marker = value[cursor++];
      const braced = value[cursor] === "{";
      if (braced) cursor++;
      const digits = value.slice(cursor).match(/^[ijk0-9]+/i);
      if (!digits) {
        cursor -= 1;
        break;
      }
      const indexText = digits[0];
      cursor += indexText.length;
      if (braced && value[cursor] === "}") cursor++;
      if (marker === "^") upper += indexText;
      else lower += indexText;
      found = true;
    }
    if (!found) {
      let directCursor = cursor;
      while (directCursor < value.length &&
             (lowerUnicode.has(value[directCursor]) || upperUnicode.has(value[directCursor]))) {
        const char = value[directCursor++];
        if (lowerUnicode.has(char)) lower += lowerUnicode.get(char);
        else upper += upperUnicode.get(char);
      }
      if (directCursor > cursor) {
        cursor = directCursor;
        found = true;
      }
    }
    if (!found) {
      const compact = value.slice(cursor).match(/^[ijk]+(?![A-Za-z])/i);
      if (compact) {
        lower = compact[0];
        cursor += compact[0].length;
        found = true;
      }
    }
    if (!found) continue;
    box.append(document.createTextNode(value.slice(pos, baseMatch.index)));
    const base = document.createElement("span");
    base.className = "index-base";
    base.textContent = baseMatch[0];
    box.append(base);
    addIndex("sup", upper);
    addIndex("sub", lower);
    pos = cursor;
    consumedUntil = cursor;
  }
  box.append(document.createTextNode(value.slice(pos)));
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
$("answer").addEventListener("input", updateIndexPreview);
$("answer").addEventListener("scroll", updateIndexPreview);
for (const field of [$("answer"), $("codeAnswer")]) {
  ["keyup", "click", "input", "select", "blur"].forEach((e) => field.addEventListener(e, rememberCaret));
}
const CODE_MODES = ["C++", "OpenGL", "Python", "PyTorch", "ML Models"];

function useField(multiline, codeKeys, indexKeys = false) {
  answer = multiline ? $("codeAnswer") : $("answer");
  $("answerWrap").hidden = multiline;
  $("answer").hidden = multiline;
  $("codeAnswer").hidden = !multiline;
  $("submitTip").textContent = multiline ? "⌘/Ctrl+Enter submits · Enter again for the next question"
                                         : "Enter submits · Enter again for the next question";
  caret = null;
  buildKeys(codeKeys ? CODE_KEYS : indexKeys ? EINSTEIN_KEYS : MATH_KEYS);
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
  updateIndexPreview();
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
const EINSTEIN_KEYS = [
  ["←", () => moveCaret(-1)], ["→", () => moveCaret(1)],
  ["_i", "_i"], ["_j", "_j"], ["_k", "_k"], ["^i", "^i"], ["^j", "^j"], ["^k", "^k"],
  ["i", "i"], ["j", "j"], ["k", "k"], ["δ", "δ"], ["ε", "ε"], ["=", " = "],
  ["(", "("], [")", ")"], ["*", "*"], ["⌫", backspace],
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
$("scratchBtn").addEventListener("click", () => {
  $("scratch").classList.add("open");
  showSide("sideMath");
  showTab("notes", "scratchTab");
  scratch.focus();
});
$("closeScratch").addEventListener("click", () => { $("scratch").classList.remove("open"); scratch.blur(); });

// tabs: each .tabs row shows one of its pages; the choice is remembered
const tabChoice = store.get("tabs", {});
function showTab(group, page) {
  const row = document.querySelector(`.tabs[data-group="${group}"]`);
  for (const button of row.querySelectorAll(".tab")) {
    button.classList.toggle("on", button.dataset.tab === page);
    $(button.dataset.tab).hidden = button.dataset.tab !== page;
  }
  if (group === "notes") $("clearScratch").hidden = page !== "scratchTab";
  tabChoice[group] = page;
  store.set("tabs", tabChoice);
}
for (const row of document.querySelectorAll(".tabs[data-group]")) {
  const buttons = [...row.querySelectorAll(".tab")];
  for (const button of buttons) button.addEventListener("click", () => {
    showTab(row.dataset.group, button.dataset.tab);
  });
  const saved = tabChoice[row.dataset.group];
  showTab(row.dataset.group, buttons.some((b) => b.dataset.tab === saved) ? saved : buttons[0].dataset.tab);
}
// the side panel shows one side: Programming (Try code, Complete scripts, the camera view) or Math (scratch
// paper, identities). It follows the question's mode (code modes -> Programming, math modes -> Math) and the buttons.
function showSide(side) {
  for (const button of document.querySelectorAll(".side-switch button")) {
    button.classList.toggle("on", button.dataset.side === side);
    $(button.dataset.side).hidden = button.dataset.side !== side;
  }
  store.set("side", side);
}
for (const button of document.querySelectorAll(".side-switch button"))
  button.addEventListener("click", () => showSide(button.dataset.side));
showSide(store.get("side", "sideProgramming") === "sideMath" ? "sideMath" : "sideProgramming");

// complete scripts (complete_scripts.py): pick one to read it, open it in Try code, or run it there
let scripts = [], scriptIndex = store.get("script", 0);
function showScripts(list) {
  scripts = list;
  const box = $("scriptList");
  box.textContent = "";
  list.forEach((script, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = "<span class='title'></span><span class='about'></span>";
    button.querySelector(".title").textContent = script.title;
    button.querySelector(".about").textContent = script.about;
    button.addEventListener("click", () => pickScript(i));
    box.append(button);
  });
  pickScript(Math.min(scriptIndex, list.length - 1));
}
function pickScript(i) {
  scriptIndex = i;
  store.set("script", i);
  [...$("scriptList").children].forEach((b, k) => b.classList.toggle("on", k === i));
  renderRich($("scriptCode"), scripts[i].rich);
  $("scriptCode").scrollTop = 0;
}
function openScript() {
  const script = scripts[scriptIndex];
  if (!script) return;
  setRunLang(script.lang);
  runCode.value = script.code;
  runCode.dispatchEvent(new Event("input"));
  showTab("code", "runTab");
}
$("openScript").addEventListener("click", openScript);
$("runScript").addEventListener("click", () => { openScript(); run(); });

// the side panel's sections open and close from their titles, and stay as you left them
const panes = store.get("panes", {});
for (const pane of document.querySelectorAll("#scratch .pane")) {
  if (pane.id in panes) pane.open = panes[pane.id];
  pane.addEventListener("toggle", () => { panes[pane.id] = pane.open; store.set("panes", panes); });
}
// a button in a section's title does its own job without opening or closing the section
for (const button of document.querySelectorAll("#scratch summary button"))
  button.addEventListener("click", (e) => e.preventDefault());

// the identities reference, written in identities.py
function showIdentities(lines) {
  const box = $("identities");
  box.textContent = "";
  for (const [kind, text] of lines) {
    const div = document.createElement("div");
    div.className = "id-" + kind;
    div.textContent = text;
    box.append(div);
  }
}

// ---------- code boxes: line numbers and syntax colors ----------

// The coloring rules of rich.py's highlight(), in JavaScript so the boxes color as you type (the Python
// runs in a worker). The word lists come from Python at startup (rich.highlight_words), so they stay in step.
let WORDS = {};
const wordSet = (name) => WORDS[name] || new Set();
const TOKEN = /(?<comment>#.*|\/\/.*)|(?<string>[fFrRbB]?("([^"\\]|\\.)*"?|'([^'\\]|\\.)*'?))|(?<number>\b(0[xXbB][0-9a-fA-F]+|\d+\.?\d*([eE][-+]?\d+)?)[uUlLfF]*\b)|(?<name>[A-Za-z_]\w*)|(?<space>\s+)|(?<other>.)/g;

function highlightLine(line, lang) {
  if (lang === "text") return line ? [["plain", line]] : [];
  const cpp = lang === "cpp" || lang === "glsl";
  if (cpp && line.trimStart().startsWith("#")) {
    const m = line.match(/^(\s*#\s*\w*)(\s*)(.*)$/);
    return [["keyword", m[1]], ["plain", m[2]], ["string", m[3]]];
  }
  const control = wordSet(cpp ? "cpp_control" : "py_control");
  const storage = wordSet(cpp ? (lang === "glsl" ? "glsl_storage" : "cpp_storage") : "py_storage");
  const out = [];
  for (const m of line.matchAll(TOKEN)) {
    const text = m[0];
    let kind = Object.keys(m.groups).find((k) => m.groups[k] !== undefined);
    if (kind === "comment" && cpp && text.startsWith("#")) kind = "other";
    if (kind === "comment" && lang === "python" && text.startsWith("//")) kind = "other";
    if (kind === "name") {
      const after = line.slice(m.index + text.length).trimStart();
      const before = line.slice(0, m.index).trimEnd();
      if (control.has(text)) kind = "keyword";
      else if (storage.has(text)) kind = "storage";
      else if (wordSet("type_names").has(text) || (cpp && wordSet("glsl_types").has(text))
               || (/^[A-Z]/.test(text) && text !== text.toUpperCase())) kind = "type";
      else if (after.startsWith("(") || (lang === "python" && wordSet("py_builtins").has(text) && !before.endsWith("."))) kind = "function";
      else if (cpp && after.startsWith("<") && before.endsWith("::")) kind = "function";
      else kind = "variable";
    } else if (kind === "space" || kind === "other") kind = "plain";
    if (out.length && out[out.length - 1][0] === kind) out[out.length - 1][1] += text;
    else out.push([kind, text]);
  }
  return out;
}

// Turn a code textarea into a small editor: a line-number column over its left padding, and the code drawn
// in color by a layer under the (see-through) textarea. Both follow typing, scrolling and resizing, and code
// set from a script (box.value = ...). lang() names the language to color in. Returns a redraw function.
function addEditor(box, lang) {
  const wrap = document.createElement("div");
  wrap.className = "code-edit";
  box.before(wrap);
  const layer = document.createElement("pre");
  layer.className = "hl";
  layer.setAttribute("aria-hidden", "true");
  const gutter = document.createElement("div");
  gutter.className = "gutter";
  gutter.setAttribute("aria-hidden", "true");
  wrap.append(layer, box, gutter);
  box.classList.add("colored");
  const style = getComputedStyle(box);
  for (const el of [gutter, layer]) {
    el.style.font = style.font;
    el.style.lineHeight = style.lineHeight;
    el.style.paddingTop = style.paddingTop;
  }
  layer.style.paddingBottom = style.paddingBottom;
  let count = 0;
  const scroll = () => {
    gutter.scrollTop = layer.scrollTop = box.scrollTop;
    layer.scrollLeft = box.scrollLeft;
  };
  const update = () => {
    const code = box.value;
    const lines = code.split("\n");
    if (lines.length !== count) {
      count = lines.length;
      gutter.textContent = Array.from({ length: count }, (_, i) => i + 1).join("\n") + "\n\n";
      const digits = Math.max(2, String(count).length);
      gutter.style.width = `calc(${digits}ch + 20px)`; // 10px either side of the numbers
      box.style.paddingLeft = layer.style.paddingLeft = `calc(${digits}ch + 28px)`;
    }
    layer.textContent = "";
    const language = lang();
    lines.forEach((line, i) => {
      if (i) layer.append("\n");
      codeSpans(highlightLine(line, language), layer);
    });
    layer.append("\n\n"); // room to scroll as far as the textarea does
    scroll();
  };
  const value = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");
  Object.defineProperty(box, "value", {
    get() { return value.get.call(this); },
    set(v) { value.set.call(this, v); update(); },
  });
  box.addEventListener("input", update);
  box.addEventListener("scroll", scroll);
  new ResizeObserver(scroll).observe(box);
  update();
  return update;
}
let answerLang = "python";
const redrawAnswer = addEditor($("codeAnswer"), () => answerLang);

// ---------- code runner (under the scratch paper) ----------

const runCode = $("runCode");
let runLang = store.get("runLang", "python");
const redrawRun = addEditor($("runCode"), () => runLang);
const runText = { python: store.get("runPython", ""), cpp: store.get("runCpp", "") };
let running = false;

function setRunLang(lang) {
  runText[runLang] = runCode.value;
  runLang = lang;
  store.set("runLang", lang);
  runCode.value = runText[lang];
  $("langPython").classList.toggle("on", lang === "python");
  $("langCpp").classList.toggle("on", lang === "cpp");
  runCode.placeholder = lang === "cpp"
    ? "a few lines of C++ (main() and #includes are added for you) · Ctrl/⌘+Enter runs"
    : "a few lines of Python · Ctrl/⌘+Enter runs";
}

function showRun(output, error, note) {
  const out = $("runOut");
  out.textContent = "";
  if (output) out.append(output.endsWith("\n") || !error ? output : output + "\n");
  if (error) { const e = document.createElement("span"); e.className = "err"; e.textContent = error; out.append(e); }
  if (!output && !error) { const n = document.createElement("span"); n.className = "note"; n.textContent = note || "(no output)"; out.append(n); }
}

async function runCpp(code) {
  if (!navigator.onLine) return { output: "", error: "error: C++ needs an internet connection (it compiles on godbolt.org)" };
  const { url, body } = await call("cppRequest", code);
  const stop = new AbortController();
  const timer = setTimeout(() => stop.abort(), 45000);
  try {
    const send = () => fetch(url, { method: "POST", signal: stop.signal, body: JSON.stringify(body),
      headers: { "Content-Type": "application/json", Accept: "application/json" } });
    const reply = await send().catch((err) => { if (err.name === "AbortError") throw err; return send(); }); // one retry
    if (!reply.ok) return { output: "", error: `error: compiler service unavailable (${reply.status}), try again` };
    return await call("cppResult", await reply.text());
  } catch (err) {
    console.warn("Compiler Explorer:", err);
    return { output: "", error: err.name === "AbortError" ? "error: compiler service took too long, try again"
                                                          : "error: couldn't reach the compiler (godbolt.org)" };
  } finally { clearTimeout(timer); }
}

// ---------- the camera view: replay an OpenGL trace with WebGL2 ----------
// OpenGL code compiles against gl_shim.py's stand-in header, which prints each GL call ("@gl@ Name args...");
// runner.py hands those lines over as result.trace. Strings (s:) and data (b:) are base64. Returns
// { canvas, notes }: notes are things the replay couldn't do the desktop way (shader errors, wireframe...).

const GL_CAPS = new Set([0x0BE2, 0x0B44, 0x0B71, 0x0BD0, 0x8037, 0x809E, 0x80A0, 0x0C11, 0x0B90, 0x8C89]);
const GLSL_HEADER = ["#version 300 es", "precision highp float;", "precision highp int;", "precision highp sampler2D;",
  "precision highp sampler2DArray;", "precision highp sampler3D;", "precision highp samplerCube;",
  "precision highp usampler2D;", "precision highp isampler2D;", "precision highp sampler2DShadow;"];
// unsized internal formats desktop GL accepts but WebGL2 needs sized: [internal, type] -> sized
const SIZED = { "6403,5121": 0x8229, "6403,5126": 0x822E, "6403,5131": 0x822D, "33319,5121": 0x822B,
  "33319,5126": 0x8230, "33319,5131": 0x822F, "6407,5126": 0x8815, "6407,5131": 0x881B, "6408,5126": 0x8814,
  "6408,5131": 0x881A, "6402,5125": 0x81A6, "6402,5123": 0x81A5, "6402,5126": 0x8CAC, "34041,34042": 0x88F0 };
const RB_SIZED = { 6402: 0x81A6, 34041: 0x88F0, 6408: 0x8058, 6407: 0x8051 };

function unbase64(text) {
  const raw = atob(text);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}
const word = (arg) => arg.startsWith("s:") ? new TextDecoder().decode(unbase64(arg.slice(2))) : arg;
const bytesOf = (arg) => arg && arg.startsWith("b:") ? unbase64(arg.slice(2)) : null;

function typedFor(type, bytes) {  // pixel data as the typed array WebGL wants for this type
  if (!bytes) return null;
  const T = { 0x1400: Int8Array, 0x1402: Int16Array, 0x1403: Uint16Array, 0x140B: Uint16Array, 0x8363: Uint16Array,
    0x8033: Uint16Array, 0x8034: Uint16Array, 0x1404: Int32Array, 0x1405: Uint32Array, 0x84FA: Uint32Array,
    0x8368: Uint32Array, 0x8C3B: Uint32Array, 0x8C3E: Uint32Array, 0x1406: Float32Array }[type] || Uint8Array;
  const padded = new Uint8Array(Math.ceil(bytes.length / T.BYTES_PER_ELEMENT) * T.BYTES_PER_ELEMENT);
  padded.set(bytes);
  return new T(padded.buffer);
}

// GLSL 3.30 core -> GLSL ES 3.00. Uniform initializers (uniform float u = 1.0;) aren't allowed in ES: they're
// taken out and set after linking instead.
function toES(source) {
  const defaults = [];
  let body = source.replace(/^\s*#version[^\n]*\n?/, "");
  body = body.replace(/\buniform\s+(\w+)\s+(\w+)\s*=\s*([^;]+);/g, (_, type, name, value) => {
    defaults.push({ type, name, value });
    return `uniform ${type} ${name};`;
  });
  return { text: GLSL_HEADER.join("\n") + "\n" + body, defaults, shift: GLSL_HEADER.length - 1 };
}

function setDefault(gl, program, { type, name, value }) {
  const where = gl.getUniformLocation(program, name);
  if (!where) return;
  const nums = (value.replace(/^\s*\w+\s*\(/, "(").match(/-?\d*\.?\d+(?:e[-+]?\d+)?|true|false/gi) || []).map((n) => n === "true" ? 1 : n === "false" ? 0 : Number(n));
  const n = +(type.match(/\d$/) || [1])[0];
  if (/^mat/.test(type)) {
    const m = new Float32Array(n * n);
    if (nums.length === 1) for (let i = 0; i < n; i++) m[i * n + i] = nums[0]; else m.set(nums.slice(0, n * n));
    gl[`uniformMatrix${n}fv`](where, false, m);
    return;
  }
  const v = nums.length === 1 ? Array(n).fill(nums[0]) : nums.slice(0, n);
  if (/^(float|vec)/.test(type)) gl[`uniform${n}fv`](where, v);
  else if (/^(uint|uvec)/.test(type)) gl[`uniform${n}uiv`](where, v);
  else gl[`uniform${n}iv`](where, v);
}

function replayGL(trace) {
  const notes = new Set();
  const size = trace.find((line) => line.startsWith("Window "));
  const [width, height] = size ? size.split(" ").slice(1).map(Number) : [640, 480];
  const canvas = document.createElement("canvas");
  canvas.width = width; canvas.height = height;
  const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true, depth: true, stencil: true });
  if (!gl) return { canvas: null, notes: ["camera view: this browser doesn't support WebGL2"] };
  gl.getExtension("EXT_color_buffer_float");
  gl.getExtension("OES_texture_float_linear");
  const obj = new Map([[0, null]]), uniforms = new Map(), blocks = new Map(), sources = new Map(), shaderKind = new Map();
  const attached = new Map(), attribs = new Map();
  let current = null;
  for (const line of trace) {  // glGetAttribLocation answers are bound before linking
    const [cmd, id, program, name] = line.split(" ");
    if (cmd === "AttribLocation") {
      if (!attribs.has(+program)) attribs.set(+program, []);
      attribs.get(+program).push([+id, word(name)]);
    }
  }
  const get = (id) => obj.get(+id) ?? null;
  const make = (ids, create) => ids.forEach((id) => obj.set(+id, create()));
  const drop = (ids, remove) => ids.forEach((id) => { remove(get(id)); obj.delete(+id); });
  let swapped = false;
  for (const line of trace) {
    const [cmd, ...a] = line.split(" ");
    const n = a.map(Number);
    try {
      switch (cmd) {
        case "Swap": swapped = true; break;
        case "Window": break;
        case "Viewport": gl.viewport(...n); break;
        case "Scissor": gl.scissor(...n); break;
        case "ClearColor": gl.clearColor(...n); break;
        case "ClearDepth": gl.clearDepth(n[0]); break;
        case "ClearStencil": gl.clearStencil(n[0]); break;
        case "Clear": gl.clear(n[0]); break;
        case "Enable": case "Disable":
          if (GL_CAPS.has(n[0])) gl[cmd === "Enable" ? "enable" : "disable"](n[0]);
          else if (n[0] === 0x8DB9) notes.add("GL_FRAMEBUFFER_SRGB isn't available in the web view (colors stay linear)");
          break;
        case "BlendFunc": gl.blendFunc(...n); break;
        case "BlendFuncSeparate": gl.blendFuncSeparate(...n); break;
        case "BlendEquation": gl.blendEquation(n[0]); break;
        case "BlendColor": gl.blendColor(...n); break;
        case "DepthFunc": gl.depthFunc(n[0]); break;
        case "DepthMask": gl.depthMask(!!n[0]); break;
        case "DepthRange": gl.depthRange(...n); break;
        case "CullFace": gl.cullFace(n[0]); break;
        case "FrontFace": gl.frontFace(n[0]); break;
        case "ColorMask": gl.colorMask(...n.map(Boolean)); break;
        case "PolygonMode": if (n[1] !== 0x1B02) notes.add("wireframe (glPolygonMode) isn't available in WebGL: drawn filled"); break;
        case "PolygonOffset": gl.polygonOffset(...n); break;
        case "StencilFunc": gl.stencilFunc(...n); break;
        case "StencilOp": gl.stencilOp(...n); break;
        case "StencilMask": gl.stencilMask(n[0]); break;
        case "PixelStorei": gl.pixelStorei(n[0], n[1]); break;
        case "LineWidth": case "PointSize": break;
        case "GenBuffers": make(a, () => gl.createBuffer()); break;
        case "DeleteBuffers": drop(a, (b) => gl.deleteBuffer(b)); break;
        case "BindBuffer": gl.bindBuffer(n[0], get(n[1])); break;
        case "BufferData": { const data = bytesOf(a[2]); data ? gl.bufferData(n[0], data, n[3]) : gl.bufferData(n[0], n[1], n[3]); break; }
        case "BufferSubData": gl.bufferSubData(n[0], n[1], bytesOf(a[2])); break;
        case "BindBufferBase": gl.bindBufferBase(n[0], n[1], get(n[2])); break;
        case "BindBufferRange": gl.bindBufferRange(n[0], n[1], get(n[2]), n[3], n[4]); break;
        case "GenVertexArrays": make(a, () => gl.createVertexArray()); break;
        case "DeleteVertexArrays": drop(a, (v) => gl.deleteVertexArray(v)); break;
        case "BindVertexArray": gl.bindVertexArray(get(n[0])); break;
        case "VertexAttribPointer": gl.vertexAttribPointer(n[0], n[1], n[2], !!n[3], n[4], n[5]); break;
        case "VertexAttribIPointer": gl.vertexAttribIPointer(...n); break;
        case "EnableVertexAttribArray": gl.enableVertexAttribArray(n[0]); break;
        case "DisableVertexAttribArray": gl.disableVertexAttribArray(n[0]); break;
        case "VertexAttribDivisor": gl.vertexAttribDivisor(n[0], n[1]); break;
        case "VertexAttrib4f": gl.vertexAttrib4f(...n); break;
        case "DrawArrays": gl.drawArrays(...n); break;
        case "DrawElements": gl.drawElements(...n); break;
        case "DrawArraysInstanced": gl.drawArraysInstanced(...n); break;
        case "DrawElementsInstanced": gl.drawElementsInstanced(...n); break;
        case "CreateShader": obj.set(n[0], gl.createShader(n[1])); shaderKind.set(n[0], n[1] === 0x8B31 ? "vertex" : "fragment"); break;
        case "ShaderSource": { const es = toES(word(a[1])); sources.set(n[0], es); gl.shaderSource(get(n[0]), es.text); break; }
        case "CompileShader": {
          const shader = get(n[0]);
          gl.compileShader(shader);
          if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            const shift = sources.get(n[0])?.shift || 0;
            const log = (gl.getShaderInfoLog(shader) || "").trim().replace(/ERROR: 0:(\d+)/g, (_, l) => `line ${l - shift}`);
            notes.add(`${shaderKind.get(n[0])} shader: ${log}` + (/(int|float)/.test(log)
              ? " (GLSL ES doesn't convert ints to floats: write 1.0, not 1)" : ""));
          }
          break;
        }
        case "DeleteShader": gl.deleteShader(get(n[0])); break;
        case "CreateProgram": obj.set(n[0], gl.createProgram()); attached.set(n[0], []); break;
        case "AttachShader": gl.attachShader(get(n[0]), get(n[1])); attached.get(n[0])?.push(n[1]); break;
        case "DetachShader": gl.detachShader(get(n[0]), get(n[1])); break;
        case "BindAttribLocation": gl.bindAttribLocation(get(n[0]), n[1], word(a[2])); break;
        case "LinkProgram": {
          const program = get(n[0]);
          for (const [index, name] of attribs.get(n[0]) || []) gl.bindAttribLocation(program, index, name);
          gl.linkProgram(program);
          if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            notes.add(`link: ${(gl.getProgramInfoLog(program) || "").trim()}`);
            break;
          }
          gl.useProgram(program);
          for (const shader of attached.get(n[0]) || []) for (const d of sources.get(shader)?.defaults || []) setDefault(gl, program, d);
          gl.useProgram(current);
          break;
        }
        case "UseProgram": current = get(n[0]); gl.useProgram(current); break;
        case "DeleteProgram": gl.deleteProgram(get(n[0])); break;
        case "UniformLocation": uniforms.set(n[0], gl.getUniformLocation(get(n[1]), word(a[2]))); break;
        case "UniformBlockIndex": blocks.set(n[0], gl.getUniformBlockIndex(get(n[1]), word(a[2]))); break;
        case "UniformBlockBinding": gl.uniformBlockBinding(get(n[0]), blocks.get(n[1]), n[2]); break;
        case "AttribLocation": break;
        case "Uniformf": case "Uniformi": case "Uniformu": {
          const kind = { Uniformf: "f", Uniformi: "i", Uniformu: "ui" }[cmd];
          gl[`uniform${n.length - 1}${kind}`](uniforms.get(n[0]) ?? null, ...n.slice(1));
          break;
        }
        case "UniformV": {
          const [loc, kind, size] = [n[0], a[1], n[2]];
          const values = n.slice(3);
          const array = kind === "f" ? new Float32Array(values) : kind === "u" ? new Uint32Array(values) : new Int32Array(values);
          gl[`uniform${size}${kind === "u" ? "ui" : kind}v`](uniforms.get(loc) ?? null, array);
          break;
        }
        case "UniformMatrix": gl[`uniformMatrix${n[1]}fv`](uniforms.get(n[0]) ?? null, !!n[2], new Float32Array(n.slice(3))); break;
        case "GenTextures": make(a, () => gl.createTexture()); break;
        case "DeleteTextures": drop(a, (t) => gl.deleteTexture(t)); break;
        case "BindTexture": gl.bindTexture(n[0], get(n[1])); break;
        case "ActiveTexture": gl.activeTexture(n[0]); break;
        case "TexParameteri": case "TexParameterf":
          if (n[2] === 0x812D) { notes.add("GL_CLAMP_TO_BORDER isn't in WebGL: using GL_CLAMP_TO_EDGE"); n[2] = 0x812F; }
          gl[cmd === "TexParameteri" ? "texParameteri" : "texParameterf"](n[0], n[1], n[2]);
          break;
        case "TexImage2D": case "TexImage3D": {
          const three = cmd === "TexImage3D";
          const [format, type] = three ? [n[7], n[8]] : [n[6], n[7]];
          let internal = SIZED[`${n[2]},${type}`] ?? n[2];
          if (format === 0x80E0 || format === 0x80E1) { notes.add("BGR/BGRA pixel data isn't in WebGL: upload RGB/RGBA"); break; }
          const data = typedFor(type, bytesOf(a[three ? 9 : 8]));
          if (three) gl.texImage3D(n[0], n[1], internal, n[3], n[4], n[5], 0, format, type, data);
          else gl.texImage2D(n[0], n[1], internal, n[3], n[4], 0, format, type, data);
          break;
        }
        case "TexSubImage2D": gl.texSubImage2D(...n.slice(0, 8), typedFor(n[7], bytesOf(a[8]))); break;
        case "TexSubImage3D": gl.texSubImage3D(...n.slice(0, 10), typedFor(n[9], bytesOf(a[10]))); break;
        case "TexStorage2D": gl.texStorage2D(...n); break;
        case "TexStorage3D": gl.texStorage3D(...n); break;
        case "GenerateMipmap": gl.generateMipmap(n[0]); break;
        case "GenFramebuffers": make(a, () => gl.createFramebuffer()); break;
        case "DeleteFramebuffers": drop(a, (f) => gl.deleteFramebuffer(f)); break;
        case "BindFramebuffer": gl.bindFramebuffer(n[0], get(n[1])); break;
        case "FramebufferTexture2D": gl.framebufferTexture2D(n[0], n[1], n[2], get(n[3]), n[4]); break;
        case "FramebufferTextureLayer": gl.framebufferTextureLayer(n[0], n[1], get(n[2]), n[3], n[4]); break;
        case "FramebufferRenderbuffer": gl.framebufferRenderbuffer(n[0], n[1], n[2], get(n[3])); break;
        case "GenRenderbuffers": make(a, () => gl.createRenderbuffer()); break;
        case "DeleteRenderbuffers": drop(a, (r) => gl.deleteRenderbuffer(r)); break;
        case "BindRenderbuffer": gl.bindRenderbuffer(n[0], get(n[1])); break;
        case "RenderbufferStorage": gl.renderbufferStorage(n[0], RB_SIZED[n[1]] ?? n[1], n[2], n[3]); break;
        case "RenderbufferStorageMultisample": gl.renderbufferStorageMultisample(n[0], n[1], RB_SIZED[n[2]] ?? n[2], n[3], n[4]); break;
        case "BlitFramebuffer": gl.blitFramebuffer(...n); break;
        case "DrawBuffers": gl.drawBuffers(n); break;
        case "ReadBuffer": gl.readBuffer(n[0]); break;
        default: notes.add(`gl${cmd} isn't supported in the web view`);
      }
    } catch (err) {
      notes.add(`gl${cmd}: ${err.message}`);
    }
    if (swapped) break;
  }
  return { canvas, notes: [...notes] };
}

function showCamera(trace) {
  const host = $("cameraHost");
  host.textContent = "";
  $("camera").hidden = true;
  if (!trace || !trace.some((line) => /^(Draw|Swap|Clear )/.test(line))) return [];
  const { canvas, notes } = replayGL(trace);
  if (canvas) { host.append(canvas); $("camera").hidden = false; }
  return notes;
}

async function run() {
  if (running) return;
  const code = runCode.value;
  if (!code.trim()) { showRun("", "", "Type some code first."); return; }
  running = true;
  $("runBtn").disabled = true;
  const torchNote = runLang === "python" && /\b(torch|numpy)\b/.test(code)
    ? " (the first torch run downloads NumPy, about 8 MB)" : "";
  showRun("", "", runLang === "cpp" ? "Compiling…" : "Running…" + torchNote);
  showCamera(null);
  try {
    const result = runLang === "cpp" ? await runCpp(code) : await call("runPython", code);
    const notes = showCamera(result.trace);
    const noted = notes.length ? (result.output && !result.output.endsWith("\n") ? "\n" : "") + notes.map((n) => "camera view: " + n).join("\n") : "";
    showRun((result.output || "") + noted, result.error);
  } catch (err) {
    showRun("", runLang === "python" ? "error: Python is still loading" : "error: " + err.message);
  } finally {
    running = false;
    $("runBtn").disabled = false;
  }
}

setRunLang(runLang);
runCode.addEventListener("input", () => { runText[runLang] = runCode.value; store.set(runLang === "cpp" ? "runCpp" : "runPython", runCode.value); });
runCode.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); run(); }
  else if (e.key === "Tab" && !e.shiftKey) { e.preventDefault(); document.execCommand("insertText", false, "    "); }
  else if (e.key === "Enter") {  // keep the indent of the line above
    e.preventDefault();
    const before = runCode.value.slice(0, runCode.selectionStart);
    const indent = before.slice(before.lastIndexOf("\n") + 1).match(/^\s*/)[0];
    const extra = /[:{]\s*$/.test(before) ? "    " : "";
    document.execCommand("insertText", false, "\n" + indent + extra);
  }
});
$("langPython").addEventListener("click", () => setRunLang("python"));
$("langCpp").addEventListener("click", () => setRunLang("cpp"));
$("runBtn").addEventListener("click", run);
$("clearRun").addEventListener("click", () => { showCamera(null); runCode.value = ""; runCode.dispatchEvent(new Event("input")); showRun("", "", "Output shows here."); runCode.focus(); });

// ---------- wiring ----------

$("allBtn").addEventListener("click", () => setAll(true));
$("noneBtn").addEventListener("click", () => setAll(false));
$("startBtn").addEventListener("click", start);
$("modesBtn").addEventListener("click", showMenu);
$("submitBtn").addEventListener("click", submit);
$("skipBtn").addEventListener("click", nextQuestion);
$("hintBtn").addEventListener("click", showHint);
$("revealBtn").addEventListener("click", showReveal);
$("answer").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } });
$("answer").addEventListener("input", () => {
  updateIndexPreview();
  if (!question || !question.timed || answered) return;
  const typed = $("answer").value;
  if (firstKeyAt === null && typed) { firstKeyAt = performance.now(); startTimer(); } // typing: the clock starts now
  if (question.finish_at && typed.length >= question.finish_at) submit(); // reached the end: score it
});
$("codeAnswer").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey || e.shiftKey || answered)) { e.preventDefault(); submit(); }
  else if (e.key === "Enter") { e.preventDefault(); rememberCaret(); newLine(); }
  else if (e.key === "Tab" && !e.shiftKey) { e.preventDefault(); rememberCaret(); insert("    "); }
});
document.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (question && question.flashcard && !typing && (e.key === " " || e.key === "Enter") && $("menu").hidden) {
    e.preventDefault(); // a flashcard: the first press flips it, the next deals another
    if (!answered) showReveal(); else nextQuestion();
    return;
  }
  if (e.key === "Enter" && answered && document.activeElement !== answer && document.activeElement !== scratch
      && document.activeElement !== runCode && !e.target.closest("#settings")) nextQuestion();
});

call("init").then((info) => {
  buildMenu(info);
  showIdentities(info.identities);
  showScripts(info.scripts);
  WORDS = Object.fromEntries(Object.entries(info.words).map(([k, v]) => [k, new Set(v)]));
  redrawRun();
  redrawAnswer();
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
