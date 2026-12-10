"""Dark-mode window: a mode menu, the question area, and a scratch paper notepad."""
import ctypes
import ctypes.util
import random
import re
import sys
import time
import tkinter as tk
import traceback
import tkinter.font as tkfont
from pathlib import Path
from tkinter import ttk

import rich
from question import CORRECT, DONE, INCORRECT, RETRY, retry_feedback

C = {
    "bg": "#1e1f22",       # window
    "panel": "#2b2d31",    # cards
    "field": "#383a40",    # inputs / buttons
    "border": "#4e5058",
    "text": "#e3e5e8",
    "muted": "#949ba4",
    "accent": "#5865f2",
    "accent_hover": "#4752c4",
    "good": "#3ba55d",
    "bad": "#ed4245",
    "warn": "#f0b232",
    "hint": "#8fb8ff",
}
# Fallback fonts; load_fonts() swaps in the Voxelverse pixel font when it can.
MONO = ("Menlo", 14)
MONO_BIG = ("Menlo", 17)
MONO_HALF = ("Menlo", 9)   # multiple-choice options: half the question size
# Prose uses the proportional pixel font (narrow letters like l take less room); MONO is kept for
# things whose columns must line up (matrix rows, the timer)
TEXT = ("Helvetica", 14)
TEXT_BIG = ("Helvetica", 17)
TEXT_HALF = ("Helvetica", 9)
# code: VS Code's default editor font for the platform
CODE = ("Consolas", 11) if sys.platform == "win32" else ("Menlo", 13) if sys.platform == "darwin" else ("DejaVu Sans Mono", 11)
CODE_SMALL = (CODE[0], CODE[1] - 3)  # code inside half-size multiple-choice options
UI = ("Helvetica", 13)
UI_BOLD = ("Helvetica", 13, "bold")
TITLE = ("Helvetica", 20, "bold")
HEADING = ("Helvetica", 17, "bold")
CHECK = ("Helvetica", 14)

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT_FILES = ["VoxelVerse.ttf", "VoxelVerseMono.ttf"]  # built by tools/build_font.py


def register_fonts():
    """Make the .ttf files usable by this program only (nothing is installed system-wide)."""
    paths = [FONT_DIR / name for name in FONT_FILES if (FONT_DIR / name).exists()]
    try:
        if sys.platform == "darwin":
            ct = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreText"))
            cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
            cf.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
            cf.CFURLCreateFromFileSystemRepresentation.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                                                   ctypes.c_long, ctypes.c_bool]
            ct.CTFontManagerRegisterFontsForURL.restype = ctypes.c_bool
            ct.CTFontManagerRegisterFontsForURL.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
            for path in paths:
                raw = str(path).encode()
                url = cf.CFURLCreateFromFileSystemRepresentation(None, raw, len(raw), False)
                ct.CTFontManagerRegisterFontsForURL(url, 1, None)  # 1 = this process only
        elif sys.platform == "win32":
            for path in paths:
                ctypes.windll.gdi32.AddFontResourceExW(str(path), 0x10, 0)  # 0x10 = private to this process
    except Exception:
        pass  # fall back to the default fonts


def load_fonts(root):
    """Use the pixel font if it registered. Sizes are multiples of 8 so each font pixel stays crisp."""
    global MONO, MONO_BIG, MONO_HALF, TEXT, TEXT_BIG, TEXT_HALF, UI, UI_BOLD, TITLE, HEADING, CHECK
    families = set(tkfont.families(root))
    if {"VoxelVerse", "VoxelVerse Mono"} <= families:
        UI = UI_BOLD = CHECK = ("VoxelVerse", 16)   # pixel fonts have no bold; color does the emphasis
        TITLE = ("VoxelVerse", 32)
        HEADING = ("VoxelVerse", 24)
        MONO = ("VoxelVerse Mono", 16)
        MONO_BIG = ("VoxelVerse Mono", 24)
        MONO_HALF = ("VoxelVerse Mono", 12)
        TEXT = ("VoxelVerse", 16)
        TEXT_BIG = ("VoxelVerse", 24)
        TEXT_HALF = ("VoxelVerse", 12)


def style_widgets(root):
    style = ttk.Style(root)
    style.theme_use("clam")  # the only built-in theme that lets us recolor everything
    style.configure(".", background=C["bg"], foreground=C["text"], font=UI,
                    bordercolor=C["border"], focuscolor=C["accent"])
    style.configure("TFrame", background=C["bg"])
    style.configure("Panel.TFrame", background=C["panel"])
    style.configure("TLabel", background=C["bg"], foreground=C["text"])
    style.configure("Panel.TLabel", background=C["panel"])
    style.configure("Muted.TLabel", background=C["panel"], foreground=C["muted"])
    style.configure("Title.TLabel", font=TITLE)
    style.configure("Score.TLabel", foreground=C["muted"], font=UI_BOLD)

    style.configure("TButton", background=C["field"], foreground=C["text"], borderwidth=0,
                    lightcolor=C["field"], darkcolor=C["field"], padding=(14, 7))
    style.map("TButton", background=[("active", C["border"]), ("disabled", C["panel"])],
              foreground=[("disabled", C["muted"])])
    style.configure("Accent.TButton", background=C["accent"], lightcolor=C["accent"],
                    darkcolor=C["accent"], font=UI_BOLD)
    style.map("Accent.TButton", background=[("active", C["accent_hover"])])

    style.configure("TCheckbutton", background=C["panel"], foreground=C["text"], padding=(4, 6),
                    indicatorbackground=C["field"], indicatorforeground=C["text"],
                    indicatormargin=(0, 0, 10, 0), font=CHECK)
    style.map("TCheckbutton", background=[("active", C["panel"])],
              indicatorbackground=[("selected", C["accent"]), ("active", C["border"])])


class App:
    def __init__(self, root, modes, default_modes):
        self.root = root
        self.modes = modes                     # name -> function returning a Question
        self.question = None
        self.answered = False
        self.correct = self.attempted = 0
        self.times = []                        # seconds taken on each graded question
        self.started_at = None
        self.timer_job = None
        self.panels = {}  # Text widget -> its rounded code panels (Canvases)
        self.first_key = None                  # when the first character was typed (typing mode speed)

        root.title("SkillSharpener")
        root.geometry("1180x700")
        root.minsize(900, 520)
        root.configure(bg=C["bg"])
        style_widgets(root)

        # top bar
        top = ttk.Frame(root, padding=(20, 14, 20, 0))
        top.pack(fill="x")
        ttk.Label(top, text="SkillSharpener", style="Title.TLabel").pack(side="left")
        self.menu_button = ttk.Button(top, text="☰  Modes", command=self.show_menu)
        self.menu_button.pack(side="right")
        self.score_label = ttk.Label(top, text="", style="Score.TLabel")
        self.score_label.pack(side="right", padx=16)
        self.average_label = ttk.Label(top, text="", style="Score.TLabel")
        self.average_label.pack(side="right", padx=16)

        # body: left = menu / quiz, right = scratch paper
        body = ttk.Frame(root, padding=20)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3, uniform="cols")
        body.columnconfigure(1, weight=2, uniform="cols")
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.menu_frame = self.build_menu(left, default_modes)
        self.quiz_frame = self.build_quiz(left)
        for frame in (self.menu_frame, self.quiz_frame):
            frame.grid(row=0, column=0, sticky="nsew")

        self.build_scratch(body).grid(row=0, column=1, sticky="nsew")
        self.show_menu()

    # ---------- mode menu ----------

    def build_menu(self, parent, default_modes):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=24)
        ttk.Label(frame, text="Choose what to practice", style="Panel.TLabel",
                  font=HEADING).pack(anchor="w")
        ttk.Label(frame, text="Questions are drawn at random from every mode you tick.",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 14))

        self.mode_vars = {}
        for name in self.modes:
            var = tk.BooleanVar(value=name in default_modes)
            ttk.Checkbutton(frame, text=name.capitalize() if name.islower() else name,
                            variable=var).pack(anchor="w")
            self.mode_vars[name] = var

        row = ttk.Frame(frame, style="Panel.TFrame")
        row.pack(anchor="w", pady=(14, 0))
        ttk.Button(row, text="All", command=lambda: self.set_all(True)).pack(side="left")
        ttk.Button(row, text="None", command=lambda: self.set_all(False)).pack(side="left", padx=8)

        self.menu_warning = ttk.Label(frame, text="", style="Muted.TLabel", foreground=C["warn"])
        self.menu_warning.pack(anchor="w", pady=(14, 0))
        ttk.Button(frame, text="Start  →", style="Accent.TButton",
                   command=self.start).pack(anchor="w", pady=(6, 0))
        return frame

    def set_all(self, value):
        for var in self.mode_vars.values():
            var.set(value)

    def selected_modes(self):
        return [name for name, var in self.mode_vars.items() if var.get()]

    def show_menu(self):
        self.menu_frame.tkraise()
        self.menu_button.state(["disabled"])

    def start(self):
        if not self.selected_modes():
            self.menu_warning.configure(text="Pick at least one mode.")
            return
        self.menu_warning.configure(text="")
        self.menu_button.state(["!disabled"])
        self.quiz_frame.tkraise()
        self.next_question()

    # ---------- quiz ----------

    def build_quiz(self, parent):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=24)
        frame.columnconfigure(0, weight=1)

        header = ttk.Frame(frame, style="Panel.TFrame")
        header.grid(row=0, column=0, sticky="ew")
        self.mode_label = ttk.Label(header, text="", style="Muted.TLabel", font=UI_BOLD)
        self.mode_label.pack(side="left")
        self.timer_label = ttk.Label(header, text="", style="Muted.TLabel", font=MONO)
        self.timer_label.pack(side="right")

        self.copied_label = ttk.Label(header, text="", style="Muted.TLabel", foreground=C["good"])
        self.copied_label.pack(side="left", padx=16)

        # A read-only Text (not a Label) so parts of the question can be selected and copied.
        self.question_text = tk.Text(frame, font=TEXT_BIG, bg=C["panel"], fg=C["text"], wrap="word",
                                     height=1, width=1, relief="flat", borderwidth=0, highlightthickness=0,
                                     padx=0, pady=0, cursor="xterm", insertwidth=0,
                                     selectbackground=C["accent"], selectforeground=C["text"],
                                     inactiveselectbackground=C["accent"], state="disabled")
        self.question_text.grid(row=1, column=0, sticky="new", pady=(12, 18))
        self.question_text.bind("<ButtonRelease-1>", self.copy_selection, add="+")
        self.setup_question_tags(self.question_text, MONO_BIG)
        frame.bind("<Configure>", lambda e: self.root.after_idle(self.fit_question_height), add="+")

        self.entry = tk.Entry(frame, font=TEXT_BIG, bg=C["field"], fg=C["text"],
                              insertbackground=C["text"], relief="flat", highlightthickness=2,
                              highlightbackground=C["field"], highlightcolor=C["accent"])
        self.entry.grid(row=2, column=0, sticky="ew", ipady=8)
        self.entry.bind("<Return>", self.on_enter)
        self.entry.bind("<Key>", self.note_first_key, add="+")

        # Multi-line box for write-the-code questions (shown instead of the entry).
        self.code_box = tk.Text(frame, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], height=6, width=1, wrap="none",
                                undo=True, insertbackground=C["text"], relief="flat", padx=10, pady=8,
                                highlightthickness=2, highlightbackground=rich.PANEL, highlightcolor=C["accent"],
                                selectbackground=C["accent"], tabs=("4c",))
        self.code_rows = 6
        self.root.bind("<Configure>", self.size_code_box, add="+")
        self.code_box.bind("<Return>", self.code_return)
        for key in ("<Command-Return>", "<Control-Return>", "<Shift-Return>"):
            self.code_box.bind(key, lambda e: (self.on_enter(), "break")[1])
        self.code_box.bind("<Tab>", lambda e: (self.code_box.insert("insert", "    "), "break")[1])

        buttons = ttk.Frame(frame, style="Panel.TFrame")
        buttons.grid(row=3, column=0, sticky="w", pady=(12, 0))
        self.submit_button = ttk.Button(buttons, text="Submit", style="Accent.TButton",
                                        command=self.on_enter)
        self.submit_button.pack(side="left")
        self.skip_button = ttk.Button(buttons, text="Skip", command=self.next_question)
        self.skip_button.pack(side="left", padx=8)
        self.hint_button = ttk.Button(buttons, text="Hint", command=self.show_hint)
        self.hint_button.pack(side="left")
        self.reveal_button = ttk.Button(buttons, text="Reveal code", command=self.show_reveal)
        self.reveal_button.pack(side="left", padx=(8, 0))
        self.tip_label = ttk.Label(buttons, text="", style="Muted.TLabel")
        self.tip_label.pack(side="left", padx=16)

        self.hint_label = tk.Label(frame, text="", font=TEXT, bg=C["panel"], fg=C["hint"],
                                   justify="left", anchor="nw")
        self.hint_label.grid(row=5, column=0, sticky="nw", pady=(18, 0))

        # Feedback and the revealed answer can contain code panels, so they're read-only Texts too.
        self.feedback = self.rich_box(frame)
        self.feedback.grid(row=4, column=0, sticky="new", pady=(18, 0))
        self.reveal_text = self.rich_box(frame)
        self.reveal_text.grid(row=6, column=0, sticky="new", pady=(18, 0))
        frame.bind("<Configure>", lambda e: self.hint_label.configure(wraplength=e.width - 60), add="+")
        return frame

    def next_question(self):
        mode = random.choice(self.selected_modes())
        self.current_mode = mode
        for _ in range(5):  # if a generator ever fails (e.g. a bad random draw), just draw again
            try:
                self.question = self.modes[mode]()
                break
            except Exception:
                traceback.print_exc()  # show the bug in the terminal instead of hiding it
                continue
        self.answered = False
        self.missed = False  # a write-code question answered wrong once: it stays open for another try
        self.skip_button.configure(text="Skip")
        self.first_key = None
        self.mode_label.configure(text=mode.upper())
        if mode == "C++" and self.run_lang != "cpp":  # the code runner follows the question's language
            self.set_run_lang("cpp")
        elif mode in ("Python", "PyTorch") and self.run_lang != "python":
            self.set_run_lang("python")
        self.set_question_text(self.question.text)
        self.copied_label.configure(text="")
        self.show_rich(self.feedback, "")
        self.show_rich(self.reveal_text, "")
        self.hint_label.configure(text="")
        self.hint_button.state(["!disabled"] if self.question.hint else ["disabled"])
        if getattr(self.question, "reveal", None):
            self.reveal_button.pack(side="left", padx=(8, 0), after=self.hint_button)
        else:
            self.reveal_button.pack_forget()
        self.submit_button.configure(text="Submit")
        self.entry.delete(0, "end")
        self.code_box.delete("1.0", "end")
        if self.question.multiline:
            self.entry.grid_remove()
            self.code_box.grid(row=2, column=0, sticky="ew")
            self.tip_label.configure(text="⌘/Ctrl+Enter submits · Enter again for the next question")
        else:
            self.code_box.grid_remove()
            self.entry.grid(row=2, column=0, sticky="ew", ipady=8)
            self.entry.configure(font=(CODE[0], CODE[1] + 3) if getattr(self.question, "code_input", False) else TEXT_BIG)
            self.tip_label.configure(text="Enter submits · Enter again for the next question")
        self.answer_widget().focus_set()
        self.start_timer()

    # ---------- question text (selectable) ----------

    def rich_box(self, parent):
        box = tk.Text(parent, font=TEXT, bg=C["panel"], fg=C["text"], wrap="word", height=1, width=1,
                      relief="flat", borderwidth=0, highlightthickness=0, padx=0, pady=0, cursor="xterm",
                      insertwidth=0, selectbackground=C["accent"], selectforeground=C["text"],
                      inactiveselectbackground=C["accent"], state="disabled")
        self.setup_question_tags(box, MONO)
        return box

    def show_rich(self, box, text, color=None):
        """Feedback / revealed code: prose in the pixel font, code in panels. Empty text hides the box."""
        if not text:
            box.grid_remove()
            return
        box.grid()
        box.update_idletasks()  # so code panels can size themselves to its width
        box.configure(fg=color or C["text"])
        self.render_rich(box, text)
        self.fit_height(box, TEXT)

    def setup_question_tags(self, t, aligned_font):
        """Text tags for code panels (VS Code font and Dark+ colors), inline code, half-size choices,
        and monospace matrix rows."""
        t.tag_configure("aligned", font=aligned_font)
        t.tag_configure("choice", font=TEXT_HALF)
        t.tag_configure("icode", font=CODE, background=rich.PANEL)
        t.tag_configure("choice_code", font=CODE_SMALL)
        for kind, color in rich.COLORS.items():  # configured last, so the colors win over the tags above
            t.tag_configure("tok_" + kind, foreground=color)

    def set_question_text(self, text):
        """Draw the question: prose in the pixel font, code in VS Code-style panels (see rich.py)."""
        self.render_rich(self.question_text, text)
        self.fit_question_height()

    def render_rich(self, t, text):
        t.configure(state="normal")
        for panel in self.panels.pop(t, []):
            panel.destroy()
        t.delete("1.0", "end")
        for kind, *rest in rich.parse(text, rich.lang_for(getattr(self, "current_mode", ""))):
            if kind == "code":
                t.window_create("end", window=self.code_panel(t, *rest), pady=8)
                t.insert("end", "\n")
                continue
            for is_choice, runs, aligned in rest[0]:
                for run_kind, content in runs:
                    if run_kind == "plain":
                        t.insert("end", content, ("choice",) if is_choice else ("aligned",) if aligned else ())
                    else:
                        for token, piece in content:
                            t.insert("end", piece, ("icode", "tok_" + token) + (("choice_code",) if is_choice else ()))
                t.insert("end", "\n")
        t.delete("end-2c")  # the last newline
        t.configure(state="disabled")

    PANEL_RADIUS, PANEL_PAD_X, PANEL_PAD_Y = 8, 14, 10

    def code_panel(self, host, numbered, lines):
        """A VS Code-style code panel with rounded corners: a selectable Text on a Canvas that draws the
        rounded background. Its width follows the host Text (see fit_panels)."""
        canvas = tk.Canvas(host, bg=host.cget("bg"), highlightthickness=0, borderwidth=0)
        code = tk.Text(canvas, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], wrap="none", height=len(lines),
                       width=1, relief="flat", borderwidth=0, highlightthickness=0, padx=0, pady=0,
                       cursor="xterm", insertwidth=0, selectbackground=C["accent"],
                       inactiveselectbackground=C["accent"])
        for kind, color in rich.COLORS.items():
            code.tag_configure("tok_" + kind, foreground=color)
        width = len(str(len(lines)))
        char = tkfont.Font(font=CODE).measure("0")
        for n, tokens in enumerate(lines, 1):
            if numbered:
                code.insert("end", f"{n:>{width}}   ", "tok_gutter")
            last = tokens[-1] if tokens else None
            if not numbered and last and last[0] == "comment" and all(not t.strip() for _, t in tokens[:-1]):
                # a comment line wraps (code lines scroll), continuing after the # or //
                indent = sum(len(t) for _, t in tokens[:-1])
                marker = 3 if last[1].startswith("//") else 2
                tag = f"cwrap{indent}_{marker}"
                code.tag_configure(tag, wrap="word", lmargin1=indent * char, lmargin2=(indent + marker) * char)
                code.insert("end", last[1], ("tok_comment", tag))
            else:
                for token, piece in tokens:
                    code.insert("end", piece, "tok_" + token)
            if n < len(lines):
                code.insert("end", "\n")
        code.configure(state="disabled")
        code.bind("<ButtonRelease-1>", self.copy_selection, add="+")

        line = tkfont.Font(font=CODE).metrics("linespace")
        canvas.code_height = len(lines) * line
        canvas.configure(height=canvas.code_height + 2 * self.PANEL_PAD_Y, width=max(host.winfo_width() - 4, 50))
        canvas.code, canvas.line_height = code, line
        canvas.code_window = canvas.create_window(self.PANEL_PAD_X, self.PANEL_PAD_Y, window=code, anchor="nw")
        canvas.bind("<Configure>", lambda e: self.draw_panel(canvas, e.width, e.height))
        self.panels.setdefault(host, []).append(canvas)
        return canvas

    def draw_panel(self, canvas, w, h):
        r = self.PANEL_RADIUS
        canvas.delete("bg")
        points = [r, 0, w - r, 0, w, 0, w, r, w, h - r, w, h, w - r, h, r, h, 0, h, 0, h - r, 0, r, 0, 0]
        canvas.create_polygon(points, smooth=True, fill=rich.PANEL, outline="#303136", tags="bg")
        canvas.tag_lower("bg")
        canvas.itemconfigure(canvas.code_window, width=max(w - 2 * self.PANEL_PAD_X, 10), height=canvas.code_height)
        self.root.after_idle(lambda: self.fit_panel_rows(canvas))

    def fit_panel_rows(self, canvas):
        """Wrapped comment lines take more rows at narrower widths: grow or shrink the panel to fit."""
        if not canvas.winfo_exists():
            return
        rows = canvas.code.count("1.0", "end", "update", "displaylines")
        rows = rows[0] if isinstance(rows, tuple) else (rows or 1)
        height = rows * canvas.line_height
        if height != canvas.code_height:
            canvas.code_height = height
            canvas.itemconfigure(canvas.code_window, height=height)
            canvas.configure(height=height + 2 * self.PANEL_PAD_Y)
            self.root.after_idle(self.fit_question_height)

    def fit_panels(self, host):
        width = host.winfo_width() - 4
        for canvas in self.panels.get(host, []):
            if width > 50 and abs(canvas.winfo_reqwidth() - width) > 1:
                canvas.configure(width=width)

    def size_code_box(self, event=None):
        """The code answer box takes about 40% of the window's height (taller windows, taller box)."""
        if event is not None and event.widget is not self.root:
            return
        line = tkfont.Font(font=CODE).metrics("linespace")
        rows = max(8, min(45, int(self.root.winfo_height() * 0.4 / line)))
        if rows != self.code_rows:
            self.code_rows = rows
            self.root.after_idle(lambda: self.code_box.configure(height=self.code_rows))

    def fit_question_height(self):
        for host in self.panels:
            self.fit_panels(host)
        self.fit_height(self.question_text, TEXT_BIG)
        for box in (self.feedback, self.reveal_text):
            if box.winfo_ismapped():
                self.fit_height(box, TEXT)

    @staticmethod
    def fit_height(box, font):
        """Grow or shrink a Text to exactly fit its (wrapped) contents."""
        box.update_idletasks()
        pixels = box.count("1.0", "end", "ypixels")  # mixed fonts, so measure pixels, not lines
        pixels = pixels[0] if isinstance(pixels, tuple) else (pixels or 0)
        line = tkfont.Font(font=font).metrics("linespace")
        box.configure(height=max(1, -(-pixels // line) + 1))

    def copy_selection(self, event=None):
        """Selecting part of the question (or a code panel) copies it and puts the cursor back in the answer box."""
        widget = event.widget if event else self.question_text
        try:
            selected = widget.get("sel.first", "sel.last")
        except tk.TclError:
            return  # just a click, nothing selected
        self.root.clipboard_clear()
        self.root.clipboard_append(selected)
        self.copied_label.configure(text=f"Copied: {selected if len(selected) <= 30 else selected[:27] + '...'}")
        self.answer_widget().focus_set()

    # ---------- timer ----------

    @staticmethod
    def format_time(seconds):
        return f"{seconds:.1f}s" if seconds < 60 else f"{int(seconds // 60)}:{seconds % 60:04.1f}"

    def start_timer(self):
        if self.timer_job:
            self.root.after_cancel(self.timer_job)
        self.started_at = time.monotonic()
        self.tick()

    def tick(self):
        elapsed = time.monotonic() - self.started_at
        self.timer_label.configure(text=self.format_time(elapsed), foreground=C["muted"])
        self.timer_job = self.root.after(100, self.tick)

    def stop_timer(self):
        """Freeze the clock and return how long this question took."""
        elapsed = time.monotonic() - self.started_at
        if self.timer_job:
            self.root.after_cancel(self.timer_job)
            self.timer_job = None
        self.timer_label.configure(text=self.format_time(elapsed), foreground=C["text"])
        return elapsed

    def show_hint(self):
        if self.question and self.question.hint:
            self.hint_label.configure(text=f"Hint: {self.question.hint}")
        self.answer_widget().focus_set()

    def show_reveal(self):
        """Show the model answer without ending the question: another approach may be right too."""
        reveal = getattr(self.question, "reveal", None)
        if reveal and not self.answered:
            self.show_rich(self.reveal_text, f"One way to write it (you can still answer):\n{reveal}", C["hint"])
        self.answer_widget().focus_set()

    def on_enter(self, _event=None):
        if self.answered:
            self.next_question()
            return
        response = self.get_response()
        if not response:
            return

        submitted_at = time.monotonic()  # before grading, so slow checks don't count against you
        if self.question.timed:  # typing mode: time from the first keystroke, not from when it appeared
            status, message = self.question.grade(response, seconds=submitted_at - (self.first_key or self.started_at))
        else:
            status, message = self.question.grade(response)
        color = {CORRECT: C["good"], INCORRECT: C["bad"], RETRY: C["warn"], DONE: C["hint"]}[status]
        shown, retryable = retry_feedback(self.question, status, message)
        self.show_rich(self.feedback, shown, color)
        if status == RETRY:
            return
        if retryable:  # wrong code: it scores as a miss, but stays open to fix and resubmit
            self.started_at += time.monotonic() - submitted_at
            if not self.missed:
                self.missed = True
                self.attempted += 1
                self.score_label.configure(text=f"Score  {self.correct} / {self.attempted}")
                self.skip_button.configure(text="Next  →")
            self.answer_widget().focus_set()
            return

        self.answered = True
        self.started_at += time.monotonic() - submitted_at
        self.times.append(self.stop_timer())
        mean = sum(self.times) / len(self.times)
        self.average_label.configure(text=f"Avg  {self.format_time(mean)} / question")
        if status != DONE and not self.missed:  # typing isn't right/wrong; a fixed miss already counted
            self.attempted += 1
            self.correct += status == CORRECT
            self.score_label.configure(text=f"Score  {self.correct} / {self.attempted}")
        self.show_rich(self.reveal_text, "")  # the feedback shows the code now
        self.submit_button.configure(text="Next  →")
        self.skip_button.configure(text="Skip")

    # ---------- answer box ----------

    def note_first_key(self, event):
        if self.first_key is None and event.char and event.char.isprintable():
            self.first_key = time.monotonic()

    def answer_widget(self):
        return self.code_box if self.question and self.question.multiline else self.entry

    def get_response(self):
        if self.question and self.question.multiline:
            return self.code_box.get("1.0", "end-1c").rstrip()
        return self.entry.get().strip()

    def code_return(self, _event=None):
        """Enter in the code box: new line keeping the indentation (or the next question once answered)."""
        if self.answered:
            self.next_question()
            return "break"
        line = self.code_box.get("insert linestart", "insert")
        indent = line[:len(line) - len(line.lstrip())]
        if line.rstrip().endswith((":", "{")):
            indent += "    "
        self.code_box.insert("insert", "\n" + indent)
        self.code_box.see("insert")
        return "break"

    # ---------- scratch paper ----------

    def build_scratch(self, parent):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=16)
        frame.rowconfigure(1, weight=2)  # scratch paper
        frame.rowconfigure(3, weight=3)  # code to run
        frame.columnconfigure(0, weight=1)

        header = ttk.Frame(frame, style="Panel.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(header, text="Scratch paper", style="Panel.TLabel", font=UI_BOLD).pack(side="left")
        ttk.Button(header, text="Clear", command=lambda: self.scratch.delete("1.0", "end")).pack(side="right")

        self.scratch = tk.Text(frame, font=TEXT, bg=C["field"], fg=C["text"], wrap="word", undo=True,
                               insertbackground=C["text"], relief="flat", padx=12, pady=10, height=6,
                               highlightthickness=2, highlightbackground=C["field"],
                               highlightcolor=C["accent"], selectbackground=C["accent"])
        self.scratch.grid(row=1, column=0, sticky="nsew")
        self.build_runner(frame)
        return frame

    # ---------- code runner (under the scratch paper) ----------

    def build_runner(self, frame):
        header = ttk.Frame(frame, style="Panel.TFrame")
        header.grid(row=2, column=0, sticky="ew", pady=(14, 10))
        ttk.Label(header, text="Try code", style="Panel.TLabel", font=UI_BOLD).pack(side="left")
        self.run_button = ttk.Button(header, text="Run ▶", style="Accent.TButton", command=self.run_code, width=6)
        self.run_button.pack(side="right")
        ttk.Button(header, text="Clear", command=self.clear_run, width=5).pack(side="right", padx=(0, 6))
        self.lang_buttons = {}
        for lang, label in (("cpp", "C++"), ("python", "Python")):
            button = ttk.Button(header, text=label, command=lambda lang=lang: self.set_run_lang(lang),
                                width=len(label) + 1)
            button.pack(side="right", padx=(0, 2 if lang == "cpp" else 6))
            self.lang_buttons[lang] = button
        self.lang_buttons["cpp"].pack_configure(padx=(0, 8))

        self.run_box = tk.Text(frame, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], height=8, width=1, wrap="none",
                               undo=True, insertbackground=C["text"], relief="flat", padx=10, pady=8,
                               highlightthickness=2, highlightbackground=rich.PANEL, highlightcolor=C["accent"],
                               selectbackground=C["accent"], tabs=("4c",))
        self.run_box.grid(row=3, column=0, sticky="nsew")
        self.run_box.bind("<Return>", self.run_return)
        for key in ("<Command-Return>", "<Control-Return>"):
            self.run_box.bind(key, lambda e: (self.run_code(), "break")[1])
        self.run_box.bind("<Tab>", lambda e: (self.run_box.insert("insert", "    "), "break")[1])

        self.run_out = tk.Text(frame, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], height=4, width=1, wrap="word",
                               relief="flat", padx=10, pady=6, highlightthickness=0, selectbackground=C["accent"],
                               cursor="arrow")
        self.run_out.grid(row=4, column=0, sticky="nsew", pady=(8, 0))
        self.run_out.tag_configure("err", foreground=C["bad"])
        self.run_out.tag_configure("note", foreground=C["muted"])
        self.run_out.bind("<Key>", lambda e: None if (e.state & 0x8 or e.state & 0x4) else "break")  # read-only, copy ok
        self.run_text = {"python": "", "cpp": ""}
        self.run_lang = "python"
        self.running = False
        self.set_run_lang("python")
        self.show_run("", "", "Output shows here.  Ctrl/⌘+Enter runs.")

    def set_run_lang(self, lang):
        self.run_text[self.run_lang] = self.run_box.get("1.0", "end-1c")
        self.run_lang = lang
        self.run_box.delete("1.0", "end")
        self.run_box.insert("1.0", self.run_text[lang])
        for name, button in self.lang_buttons.items():
            button.configure(style="Accent.TButton" if name == lang else "TButton")

    def run_return(self, _event=None):
        line = self.run_box.get("insert linestart", "insert")
        indent = line[:len(line) - len(line.lstrip())]
        if line.rstrip().endswith((":", "{")):
            indent += "    "
        self.run_box.insert("insert", "\n" + indent)
        self.run_box.see("insert")
        return "break"

    def clear_run(self):
        self.run_box.delete("1.0", "end")
        self.show_run("", "", "Output shows here.")
        self.run_box.focus_set()

    def show_run(self, output, error, note=""):
        self.run_out.delete("1.0", "end")
        if output:
            self.run_out.insert("end", output if output.endswith("\n") or not error else output + "\n")
        if error:
            self.run_out.insert("end", error, "err")
        if not output and not error:
            self.run_out.insert("end", note or "(no output)", "note")

    def run_code(self):
        if self.running:
            return
        code = self.run_box.get("1.0", "end-1c")
        if not code.strip():
            self.show_run("", "", "Type some code first.")
            return
        import runner
        if self.run_lang == "python":
            self.show_run(*runner.run_python(code))
            return
        # C++: compile in a thread so the window stays responsive
        import threading
        self.running = True
        self.run_button.state(["disabled"])
        self.show_run("", "", "Compiling…")
        result = {}
        thread = threading.Thread(target=lambda: result.update(value=runner.run_cpp_local(code)), daemon=True)
        thread.start()

        def check():
            if thread.is_alive():
                self.root.after(50, check)
                return
            self.running = False
            self.run_button.state(["!disabled"])
            self.show_run(*result.get("value", ("", "error: couldn't run the compiler")))
        self.root.after(50, check)

def run(modes, default_modes):
    register_fonts()  # must happen before Tk starts
    root = tk.Tk()
    load_fonts(root)
    App(root, modes, default_modes)
    # bring the window to the front when it opens
    root.lift()
    root.attributes("-topmost", True)
    root.after(300, lambda: root.attributes("-topmost", False))
    root.focus_force()
    root.mainloop()
