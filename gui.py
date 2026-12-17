"""Dark-mode window: a mode menu, the question area, and a scratch paper notepad."""
import ctypes
import os
import ctypes.util
import queue
import random
import re
import sys
import time
import threading
import tkinter as tk
import traceback
import tkinter.font as tkfont
from pathlib import Path
from tkinter import ttk

import rich
import voice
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
FONT_FILES = ["VoxelVerse.ttf", "VoxelVerseMono.ttf",  # built by tools/build_font.py
              "latinmodern-math.otf", "lmroman10-italic.otf", "lmmono10-regular.otf"]  # LaTeX's fonts, for math
# math: upright text and symbols, italic variables, and matrices (the columns line up)
MATH_FONTS = {"roman": "Latin Modern Math", "italic": "Latin Modern Roman", "mono": "Latin Modern Mono"}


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

    style.configure("Vertical.TScrollbar", background=C["field"], troughcolor=C["panel"], bordercolor=C["panel"],
                    arrowcolor=C["muted"], lightcolor=C["field"], darkcolor=C["field"])
    style.map("Vertical.TScrollbar", background=[("active", C["border"])])
    style.configure("TCheckbutton", background=C["panel"], foreground=C["text"], padding=(4, 6),
                    indicatorbackground=C["field"], indicatorforeground=C["text"],
                    indicatormargin=(0, 0, 10, 0), font=CHECK)
    style.map("TCheckbutton", background=[("active", C["panel"])],
              indicatorbackground=[("selected", C["accent"]), ("active", C["border"])])


class App:
    def __init__(self, root, modes, default_modes, categories=None):
        self.root = root
        self.modes = modes                     # name -> function returning a Question
        self.categories = categories or {"modes": list(modes)}   # menu heading -> its modes
        self.math_modes = {name for category, names in self.categories.items()
                           if category in ("Foundations", "Calculus", "Linear Algebra", "Voice", "Games") for name in names}
        self.question = None
        self.answered = False
        self.correct = self.attempted = 0
        self.times = []                        # seconds taken on each graded question
        self.started_at = None
        self.timer_job = None
        self.afk_submit_job = None  # dictation fallback: submit once the dictated text stops changing
        # AFK (hands-free): every question gets a round number; speaking, listening and their timers belong to
        # one round, and anything from an older round is ignored (a new question or the menu ends a round)
        self.afk_round = 0
        self.afk_jobs = []
        self.afk_voice = None       # the `say` process talking right now
        self.afk_unheard = 0        # listens in a row that heard nothing
        self.voice_results = queue.Queue()  # (round, kind, text) from the listening thread
        self.panels = {}  # Text widget -> its rounded code panels (Canvases)
        self.math_boxes = {}  # Text widget -> its math boxes (Canvases)
        self.math_fonts = {}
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
        self.poll_voice()  # answers heard by the AFK listener arrive here

    # ---------- mode menu ----------

    def build_menu(self, parent, default_modes):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=24)
        ttk.Label(frame, text="Choose what to practice", style="Panel.TLabel",
                  font=HEADING).pack(anchor="w")
        ttk.Label(frame, text="Questions are drawn at random from every mode you tick.",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 14))

        # the buttons go above the list, so they stay on screen however short the window is
        row = ttk.Frame(frame, style="Panel.TFrame")
        row.pack(anchor="w")
        ttk.Button(row, text="All", width=6, command=lambda: self.set_all(True)).pack(side="left")
        ttk.Button(row, text="None", width=6, command=lambda: self.set_all(False)).pack(side="left", padx=8)
        ttk.Button(row, text="Start  →", style="Accent.TButton", command=self.start).pack(side="left", padx=(16, 0))
        self.menu_warning = ttk.Label(frame, text="", style="Muted.TLabel", foreground=C["warn"])
        self.menu_warning.pack(anchor="w", pady=(4, 6))

        self.mode_vars = {}
        columns = ttk.Frame(frame, style="Panel.TFrame")
        columns.pack(anchor="w", fill="x")
        stacks = [ttk.Frame(columns, style="Panel.TFrame"), ttk.Frame(columns, style="Panel.TFrame")]
        stacks[0].pack(side="left", anchor="nw", padx=(0, 24))
        stacks[1].pack(side="left", anchor="nw")
        for category, names in self.categories.items():
            column = stacks[0] if category in ("Foundations", "Programming", "Voice") else stacks[1]
            group = ttk.Frame(column, style="Panel.TFrame")
            group.pack(anchor="w", pady=0)
            ttk.Label(group, text=category, style="Muted.TLabel", font=UI_BOLD).pack(anchor="w")
            for name in names:
                var = tk.BooleanVar(value=name in default_modes)
                ttk.Checkbutton(group, text=name,
                                variable=var).pack(anchor="w")
                self.mode_vars[name] = var

        return frame

    def set_all(self, value):
        for name, var in self.mode_vars.items():
            var.set(value and name != "Typing Custom")  # custom is for one text you choose, so All leaves it out

    def selected_modes(self):
        return [name for name, var in self.mode_vars.items() if var.get()]

    def show_menu(self):
        self.stop_afk()  # no more talking or listening behind the menu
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

        head = ttk.Frame(frame, style="Panel.TFrame")  # the header line, and the mode's settings under it
        head.grid(row=0, column=0, sticky="ew")
        header = ttk.Frame(head, style="Panel.TFrame")
        header.pack(fill="x")
        self.mode_label = ttk.Label(header, text="", style="Muted.TLabel", font=UI_BOLD)
        self.mode_label.pack(side="left")
        self.timer_label = ttk.Label(header, text="", style="Muted.TLabel", font=MONO)
        self.timer_label.pack(side="right")

        # a mode's own options (typing custom's text, 24's target), shown with its questions
        self.settings_bar = ttk.Frame(head, style="Panel.TFrame")  # packed under the header when the mode has any
        self.settings_shown = None   # the Settings the bar was built for
        self.settings_entries = {}   # key -> Entry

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

        self.entry_var = tk.StringVar()
        self.entry = tk.Entry(frame, textvariable=self.entry_var, font=TEXT_BIG, bg=C["field"], fg=C["text"],
                              insertbackground=C["text"], relief="flat", highlightthickness=2,
                              highlightbackground=C["field"], highlightcolor=C["accent"])
        self.entry.grid(row=2, column=0, sticky="ew", ipady=8)
        self.entry.bind("<Return>", self.on_enter)
        self.entry.bind("<Key>", self.note_first_key, add="+")
        self.entry_var.trace_add("write", self.afk_answer_changed)
        self.index_answer = tk.Text(frame, font=TEXT_BIG, bg=C["field"], fg=C["text"], height=1, wrap="none",
                                    undo=True, insertbackground=C["text"], relief="flat", padx=10, pady=8,
                                    highlightthickness=2, highlightbackground=C["field"],
                                    highlightcolor=C["accent"])
        index_font_size = abs(tkfont.Font(font=TEXT_BIG).actual("size"))
        self.index_small_font = tkfont.Font(font=TEXT_BIG)
        self.index_small_font.configure(size=max(8, index_font_size - 4))
        self.index_answer.tag_configure("compact_index", font=self.index_small_font,
                                        offset=-max(1, round(index_font_size / 8)))
        self.index_answer.tag_configure("sup_index", font=self.index_small_font,
                                        offset=max(1, round(index_font_size * 0.4)))
        self.index_answer.tag_configure("index_marker", elide=True)
        self.index_answer.bind("<KeyRelease>", self.update_index_answer)
        self.index_answer.bind("<<Paste>>", lambda _e: self.root.after_idle(self.update_index_answer), add="+")
        self.index_answer.bind("<<Cut>>", lambda _e: self.root.after_idle(self.update_index_answer), add="+")
        self.index_answer.bind("<Return>", lambda _e: (self.on_enter(), "break")[1])
        self.index_answer.grid(row=2, column=0, sticky="ew", ipady=8)
        self.index_answer.grid_remove()

        # Multi-line box for write-the-code questions (shown instead of the entry).
        self.code_frame, self.code_box = self.code_editor(frame, 6, lambda: getattr(self.question, "code_lang", None)
                                                          or rich.lang_for(getattr(self, "current_mode", "")))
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
        for button in (self.reveal_button, self.skip_button):  # flashcards: Enter or Space flips, then deals
            button.bind("<Return>", lambda _e, b=button: (b.invoke(), "break")[1])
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
        self.question_scratch = ttk.Frame(frame, style="Panel.TFrame")
        ttk.Label(self.question_scratch, text="Scratch paper · clears with each question",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        self.question_scratch_text = tk.Text(self.question_scratch, font=MONO, bg=C["field"], fg=C["text"],
                                             height=4, wrap="word", undo=True, insertbackground=C["text"],
                                             relief="flat", padx=10, pady=8, highlightthickness=1,
                                             highlightbackground=C["border"], highlightcolor=C["accent"])
        self.question_scratch_text.pack(fill="x", expand=True)
        self.question_scratch.grid(row=7, column=0, sticky="ew", pady=(18, 0))
        self.question_scratch.grid_remove()
        frame.bind("<Configure>", lambda e: self.hint_label.configure(wraplength=e.width - 60), add="+")
        return frame

    def next_question(self, mode=None):
        mode = mode or random.choice(self.selected_modes())
        self.current_mode = mode
        self.stop_afk()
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
        self.reveal_button.configure(text="Reveal code")
        if not self.hint_button.winfo_manager():  # a flashcard hid it
            self.hint_button.pack(side="left", after=self.skip_button)
        self.first_key = None
        self.mode_label.configure(text=mode)
        if mode in ("C++", "OpenGL") and self.run_lang != "cpp":  # the code runner follows the question's language
            self.set_run_lang("cpp")
        elif mode in ("Python", "PyTorch", "ML Models") and self.run_lang != "python":
            self.set_run_lang("python")
        self.set_question_text(self.question.text)
        self.question_scratch_text.delete("1.0", "end")
        if mode in ("C++", "OpenGL", "Python", "PyTorch", "ML Models"):
            self.show_side("Programming")
        elif mode in self.math_modes:
            self.show_side("Math")
        if mode in self.math_modes:
            self.question_scratch.grid()
        else:
            self.question_scratch.grid_remove()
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
        self.index_answer.delete("1.0", "end")
        self.code_box.delete("1.0", "end")
        if self.question.multiline:
            self.entry.grid_remove()
            self.index_answer.grid_remove()
            self.code_frame.grid(row=2, column=0, sticky="ew")
            self.code_box.configure(height=getattr(self.question, "answer_rows", None) or self.code_rows)
            self.tip_label.configure(text="⌘/Ctrl+Enter submits · Enter again for the next question")
        elif mode == "Einstein Summation":
            self.entry.grid_remove()
            self.code_frame.grid_remove()
            self.index_answer.grid(row=2, column=0, sticky="ew", ipady=8)
            self.tip_label.configure(text="Enter submits · lower: _i or Aij · upper: ^i")
        else:
            self.code_frame.grid_remove()
            self.index_answer.grid_remove()
            self.entry.grid(row=2, column=0, sticky="ew", ipady=8)
            self.entry.configure(font=(CODE[0], CODE[1] + 3) if getattr(self.question, "code_input", False) else TEXT_BIG)
            self.tip_label.configure(text="Enter submits · Enter again for the next question")
        self.show_settings(getattr(self.question, "settings", None))
        if getattr(self.question, "settings", None) and not all(self.question.settings.values.values()):
            next(iter(self.settings_entries.values())).focus_set()  # nothing to practice yet: fill in the box
        else:
            self.answer_widget().focus_set()
        if self.question.timed:  # typing: no Submit button; it's scored when you reach the end of the text
            self.submit_button.pack_forget()
            self.tip_label.configure(text="Scored when you reach the end · Enter for the next one"
                                     if getattr(self.question, "finish_at", None) else "")
            if self.timer_job:  # and the clock starts with your first character (note_first_key)
                self.root.after_cancel(self.timer_job)
                self.timer_job = None
            self.started_at = time.monotonic()
            self.timer_label.configure(text=self.format_time(0), foreground=C["muted"])
        else:
            self.submit_button.pack(side="left", before=self.skip_button)
            self.start_timer()
        if getattr(self.question, "speech", False):  # AFK: read it out and listen, hands-free
            self.afk_start()
        if getattr(self.question, "flashcard", False):  # Vocab: no answer, just flip the card
            self.entry.grid_remove()
            self.code_frame.grid_remove()
            self.index_answer.grid_remove()
            self.submit_button.pack_forget()
            self.hint_button.pack_forget()
            self.reveal_button.configure(text="Flip card")
            self.reveal_button.pack(side="left", padx=(8, 0), after=self.skip_button)
            self.skip_button.configure(text="Next  →")
            self.tip_label.configure(text="Space or Enter flips · again for the next card")
            if self.timer_job:
                self.root.after_cancel(self.timer_job)
                self.timer_job = None
            self.timer_label.configure(text="")
            self.reveal_button.focus_set()

    # ---------- a mode's settings ----------

    def show_settings(self, settings):
        if settings is self.settings_shown:
            return
        for child in self.settings_bar.winfo_children():
            child.destroy()
        self.settings_entries = {}
        self.settings_shown = settings
        if not settings:
            self.settings_bar.pack_forget()
            return
        self.settings_bar.pack(anchor="w", pady=(10, 0))
        for key, label, kind, low, high in settings.fields:
            ttk.Label(self.settings_bar, text=label, style="Muted.TLabel").pack(side="left", padx=(0, 6))
            entry = tk.Entry(self.settings_bar, font=MONO, width=5 if kind == "int" else 28, bg=C["field"],
                             fg=C["text"], insertbackground=C["text"], relief="flat", highlightthickness=2,
                             highlightbackground=C["field"], highlightcolor=C["accent"])
            entry.insert(0, str(settings.values[key]))
            entry.pack(side="left", padx=(0, 12), ipady=2)
            entry.bind("<Return>", lambda _e: self.apply_settings())
            self.settings_entries[key] = entry
        ttk.Button(self.settings_bar, text="Apply", command=self.apply_settings).pack(side="left")

    def apply_settings(self):
        """Store the new values and make a new question of this mode with them."""
        settings = self.settings_shown
        problem = settings.apply({key: entry.get() for key, entry in self.settings_entries.items()})
        if problem:
            self.show_rich(self.feedback, problem, C["warn"])
            return
        self.next_question(self.current_mode)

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
        for panel in self.panels.pop(t, []) + self.math_boxes.pop(t, []):
            panel.destroy()
        t.delete("1.0", "end")
        mode = getattr(self, "current_mode", "")
        size = tkfont.Font(font=t.cget("font")).actual("size")
        math_size = round(abs(size) * 1.05)
        for kind, *rest in rich.parse(text, rich.lang_for(mode), rich.is_math(mode), mode == "Einstein Summation"):
            if kind == "code":
                t.window_create("end", window=self.code_panel(t, *rest), pady=8)
                t.insert("end", "\n")
                continue
            if kind == "matrix":
                t.window_create("end", window=self.math_box(t, True, [[row, False, 0, ""] for row in rest[0]],
                                                            math_size, mono=True), pady=4)
                t.insert("end", "\n")
                continue
            for is_choice, runs, aligned in rest[0]:
                for run_kind, content in runs:
                    if run_kind == "math":
                        display, pieces = content
                        t.window_create("end", window=self.math_box(t, display, pieces, math_size // 2 if is_choice
                                                                    else math_size), align="center",
                                        pady=3 if display else 1, padx=1)
                    elif run_kind == "plain":
                        t.insert("end", content, ("choice",) if is_choice else ("aligned",) if aligned else ())
                    else:
                        for token, piece in content:
                            t.insert("end", piece, ("icode", "tok_" + token) + (("choice_code",) if is_choice else ()))
                t.insert("end", "\n")
        t.delete("end-2c")  # the last newline
        t.configure(state="disabled")

    PANEL_RADIUS, PANEL_PAD_X, PANEL_PAD_Y = 8, 14, 10

    def code_editor(self, parent, height, lang):
        """A code box with line numbers and syntax colors: a Frame (with the focus border) holding a number
        column and the Text. Returns (frame, text); place the frame, use the text. The numbers and colors
        follow edits (typed or inserted by code) and scrolling; lang() names the language to color in, and
        text.redraw() recolors after it changes."""
        frame = tk.Frame(parent, bg=rich.PANEL, highlightthickness=2, highlightbackground=rich.PANEL,
                         highlightcolor=rich.PANEL)
        gutter = tk.Text(frame, font=CODE, bg=rich.PANEL, fg=rich.COLORS["gutter"], height=1, width=2, wrap="none",
                         relief="flat", padx=0, pady=8, borderwidth=0, highlightthickness=0, takefocus=0,
                         cursor="arrow", insertwidth=0)
        gutter.tag_configure("right", justify="right")
        box = tk.Text(frame, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], height=height, width=1, wrap="none",
                      undo=True, insertbackground=C["text"], relief="flat", padx=10, pady=8, borderwidth=0,
                      highlightthickness=0, selectbackground=C["accent"], tabs=("4c",))
        for kind, color in rich.COLORS.items():
            box.tag_configure("tok_" + kind, foreground=color)
        box.tag_raise("sel")
        gutter.pack(side="left", fill="y", padx=(10, 0))
        box.pack(side="left", fill="both", expand=True)
        count = [0]

        def refresh(_event=None):
            lines = int(box.index("end-1c").split(".")[0])
            if lines != count[0]:
                count[0] = lines
                gutter.configure(state="normal", width=max(2, len(str(lines))))
                gutter.delete("1.0", "end")
                gutter.insert("1.0", "\n".join(str(n) for n in range(1, lines + 1)), "right")
                gutter.configure(state="disabled")
            gutter.yview_moveto(box.yview()[0])
            for kind in rich.COLORS:
                box.tag_remove("tok_" + kind, "1.0", "end")
            language = lang()
            for n, line in enumerate(box.get("1.0", "end-1c").split("\n"), 1):
                col = 0
                for kind, piece in rich.highlight(line, language):
                    if kind != "plain":
                        box.tag_add("tok_" + kind, f"{n}.{col}", f"{n}.{col + len(piece)}")
                    col += len(piece)
            box.edit_modified(False)

        box.configure(yscrollcommand=lambda first, _last: gutter.yview_moveto(first))
        box.bind("<<Modified>>", refresh, add="+")
        box.bind("<FocusIn>", lambda _e: frame.configure(highlightbackground=C["accent"],
                                                         highlightcolor=C["accent"]), add="+")
        box.bind("<FocusOut>", lambda _e: frame.configure(highlightbackground=rich.PANEL,
                                                          highlightcolor=rich.PANEL), add="+")
        gutter.bind("<MouseWheel>", lambda _e: "break")
        gutter.bind("<Button-1>", lambda _e: (box.focus_set(), "break")[1])
        refresh()
        box.redraw = refresh
        return frame, box

    PANEL_MAX_ROWS = 16

    def code_panel(self, host, wrap_comments, lines):
        """A VS Code-style code panel with rounded corners: a selectable Text on a Canvas that draws the
        rounded background. Its width follows the host Text (see fit_panels)."""
        canvas = tk.Canvas(host, bg=host.cget("bg"), highlightthickness=0, borderwidth=0)
        rows = min(len(lines), self.PANEL_MAX_ROWS)  # a whole program scrolls inside its panel
        code = tk.Text(canvas, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], wrap="none", height=rows,
                       width=1, relief="flat", borderwidth=0, highlightthickness=0, padx=0, pady=0,
                       cursor="xterm", insertwidth=0, selectbackground=C["accent"],
                       inactiveselectbackground=C["accent"])
        for kind, color in rich.COLORS.items():
            code.tag_configure("tok_" + kind, foreground=color)
        width = len(str(len(lines)))
        char = tkfont.Font(font=CODE).measure("0")
        for n, tokens in enumerate(lines, 1):
            number = f"{n:>{width}}   "
            last = tokens[-1] if tokens else None
            if wrap_comments and last and last[0] == "comment" and all(not t.strip() for _, t in tokens[:-1]):
                # a comment line wraps (code lines scroll), continuing after the line number, indent and # or //
                indent = sum(len(t) for _, t in tokens[:-1])
                marker = 3 if last[1].startswith("//") else 2
                tag = f"cwrap{indent}_{marker}"
                code.tag_configure(tag, wrap="word", lmargin2=(len(number) + indent + marker) * char)
                code.insert("end", number, ("tok_gutter", tag), " " * indent, tag, last[1], ("tok_comment", tag))
            else:
                code.insert("end", number, "tok_gutter")
                for token, piece in tokens:
                    code.insert("end", piece, "tok_" + token)
            if n < len(lines):
                code.insert("end", "\n")
        code.configure(state="disabled")
        code.bind("<ButtonRelease-1>", self.copy_selection, add="+")

        line = tkfont.Font(font=CODE).metrics("linespace")
        canvas.code_height = rows * line
        canvas.configure(height=canvas.code_height + 2 * self.PANEL_PAD_Y, width=max(host.winfo_width() - 4, 50))
        canvas.code, canvas.line_height = code, line
        canvas.code_window = canvas.create_window(self.PANEL_PAD_X, self.PANEL_PAD_Y, window=code, anchor="nw")
        canvas.bind("<Configure>", lambda e: self.draw_panel(canvas, e.width, e.height))
        self.panels.setdefault(host, []).append(canvas)
        return canvas

    def math_font(self, kind, size):
        key = (kind, size)
        if key not in self.math_fonts:
            self.math_fonts[key] = tkfont.Font(family=MATH_FONTS[kind], size=size,
                                               slant="italic" if kind == "italic" else "roman")
        return self.math_fonts[key]

    def math_box(self, host, display, pieces, size, mono=False):
        """Typeset math (rich.math_pieces) in the LaTeX fonts on a small Canvas with a rounded box: italic
        variables, raised superscripts, lowered subscripts. Long equations wrap at their spaces. mono: matrix
        rows, one piece per line, in the typewriter font."""
        pad_x, pad_y = (11, 7) if display else (5, 2)
        base = self.math_font("mono" if mono else "roman", size)
        ascent, descent = base.metrics("ascent"), base.metrics("descent")
        shift = {1: -round(size * 0.42), 2: -round(size * 0.72), -1: round(size * 0.22)}
        scale = {1: 0.7, 2: 0.5, -1: 0.7}
        # cut into words (at the spaces of the main line) so a long equation can wrap
        words = []
        for text, italic, level, mark in pieces:
            for part in (re.split(r"( +)", text) if level == 0 and not italic and not mono and not mark else [text]):
                if part:
                    words.append((part, italic, level, mark))
        limit = max(host.winfo_width() - 2 * pad_x - 12, 200)
        rows, x, row = [], 0, []
        stack = None  # A^i_j: [x where the indices start, upper width, lower width]
        for text, italic, level, mark in words:
            font = self.math_font("mono" if mono else "italic" if italic else "roman",
                                  max(6, round(size * scale.get(level, 1))))
            width = font.measure(text)
            if mark.startswith("stack"):  # the upper index over the lower one, both at the same x
                stack = stack or [x, 0, 0]
                side = 1 if level > 0 else 2
                row.append((text, font, stack[0] + stack[side], shift[level], mark))
                stack[side] += width
                x = stack[0] + max(stack[1], stack[2])
                continue
            stack = None
            if mark.startswith("root"):  # Latin Modern's √ hangs below the line: raise it to meet the bar (like LaTeX)
                row.append((text, font, x, -round(size * (0.95 if "tall" in mark else 0.71)), mark))
                x += width
                continue
            if mono or (row and x + width > limit and text.strip() and row[-1][0].isspace()):
                if row:
                    rows.append(row)
                row, x = [], 0
                if not mono and not text.strip():
                    continue
            lift = max(1, round(size / 8)) if mark == "compact-index" else shift.get(level, 0)
            row.append((text, font, x, lift, mark))
            x += width
        rows.append(row)
        lifts = [lift for r in rows for _, _, _, lift, mark in r if not mark.startswith("root")]
        raise_, drop = -min(lifts + [0]), max(lifts + [0])
        if any(m.startswith("root") for r in rows for *_, m in r):  # room for the √'s top and tail
            raise_ = max(raise_, round(size * (0.3 if any("tall" in m for r in rows for *_, m in r) else 0)))
            drop = max(drop, round(size * 0.06))
        line = ascent + descent + raise_ + drop
        width = max((x + f.measure(t) for r in rows for t, f, x, _, _ in r), default=0)
        canvas = tk.Canvas(host, bg=host.cget("bg"), highlightthickness=0, borderwidth=0,
                           width=width + 2 * pad_x, height=len(rows) * line + 2 * pad_y)
        w, h, r = width + 2 * pad_x, len(rows) * line + 2 * pad_y, 8 if display else 5
        points = [r, 0, w - r, 0, w, 0, w, r, w, h - r, w, h, w - r, h, r, h, 0, h, 0, h - r, 0, r, 0, 0]
        canvas.create_polygon(points, smooth=True, fill=rich.PANEL, outline="#303136")
        for n, items in enumerate(rows):
            baseline = pad_y + n * line + raise_ + ascent
            for text, font, x, lift, mark in items:
                canvas.create_text(pad_x + x, baseline + lift - font.metrics("ascent"), text=text, font=font,
                                   fill="#ececec", anchor="nw")
            bars, last = [], None  # the square roots' bars, each over what's under its √
            for text, font, x, _, mark in items:
                if mark.startswith("bar"):
                    if last and last.startswith("bar"):
                        bars[-1][1] = x + font.measure(text)
                    else:
                        bars.append([x, x + font.measure(text), "tall" in mark])
                last = mark
            for start, end, tall in bars:
                y = baseline - round(size * (0.97 if tall else 0.73))
                canvas.create_line(pad_x + start, y, pad_x + end, y, fill="#ececec", width=max(1, round(size * 0.04)))
        self.math_boxes.setdefault(host, []).append(canvas)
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
        height = min(rows, self.PANEL_MAX_ROWS) * canvas.line_height  # longer code scrolls inside the panel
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
            self.root.after_idle(lambda: self.code_box.configure(
                height=getattr(self.question, "answer_rows", None) or self.code_rows))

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
        pixels = box.count("1.0", "end", "update", "ypixels")  # mixed fonts, so measure pixels, not lines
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
        if getattr(self.question, "flashcard", False):  # flip the card: the definition and an example
            if not self.answered:
                self.answered = True
                self.reveal_button.pack_forget()
                self.show_rich(self.feedback, self.question.back)
                self.skip_button.focus_set()
            return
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
            if getattr(self.question, "speech", False):  # couldn't make out the answer: say so, listen again
                round_ = self.afk_round
                self.afk_say(message, lambda: self.afk_listen(round_))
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
        if getattr(self.question, "speech", False):  # say how it went, then on to the next question
            round_ = self.afk_round
            self.afk_say(message, lambda: self.afk_round == round_ and self.answered and self.next_question())

    # ---------- AFK: hands-free. The question is read aloud, the answer is heard (voice.py), the feedback is
    # spoken, and the next question starts by itself. Silence just means listening again. ----------

    def afk_later(self, ms, fn):
        self.afk_jobs.append(self.root.after(ms, fn))

    def stop_afk(self):
        self.afk_round += 1  # the listening thread sees this and stops
        for job in self.afk_jobs:
            self.root.after_cancel(job)
        self.afk_jobs = []
        if self.afk_submit_job:
            self.root.after_cancel(self.afk_submit_job)
            self.afk_submit_job = None
        if self.afk_voice and self.afk_voice.poll() is None:
            self.afk_voice.terminate()
        self.afk_voice = None

    def afk_start(self):
        """A new spoken question: read it out, then listen."""
        round_ = self.afk_round
        self.afk_unheard = 0
        self.afk_say(getattr(self.question, "spoken", None) or self.question.text, lambda: self.afk_listen(round_))

    def afk_say(self, text, then):
        """Say text (with the feedback's words, not its symbols), then call then() once it's finished."""
        from mental_verbal import spoken_text
        round_ = self.afk_round
        self.afk_voice = voice.speak(spoken_text(text))

        def wait():
            if self.afk_round != round_:
                return
            if self.afk_voice and self.afk_voice.poll() is None:
                self.afk_later(100, wait)
            else:
                self.afk_later(350, then)  # a breath before listening, so the mic doesn't catch the voice
        if self.afk_voice:
            wait()
        else:
            self.afk_later(1500, then)

    def afk_listen(self, round_):
        if round_ != self.afk_round or self.answered:
            return
        if not voice.can_listen():
            self.tip_label.configure(text="Speak with macOS Dictation (it's submitted when you pause) · for "
                                          f"fully hands-free answers: {voice.MISSING}")
            self.answer_widget().focus_set()
            return
        self.tip_label.configure(text="🎙 Listening for your answer…")
        from mental_verbal import VOCABULARY

        def work():
            post = lambda kind, text: self.voice_results.put((round_, kind, text))
            try:
                heard = voice.listen(VOCABULARY, cancelled=lambda: self.afk_round != round_,
                                     status=lambda text: post("status", text))
                post("heard", heard)
            except Exception as problem:  # no microphone access, no network for the first download, ...
                post("error", str(problem))
        threading.Thread(target=work, daemon=True).start()

    def poll_voice(self):
        """Pass what the listening thread heard to the window (Tk must only be used from this thread)."""
        try:
            while True:
                round_, kind, text = self.voice_results.get_nowait()
                if round_ != self.afk_round or self.answered:
                    continue
                if kind == "status":
                    self.tip_label.configure(text="🎙 Listening for your answer…" if text == "listening" else text)
                elif kind == "error":
                    self.tip_label.configure(text=f"Couldn't listen ({text}). Check microphone access in System "
                                                  "Settings → Privacy & Security → Microphone.")
                elif text:
                    self.tip_label.configure(text=f"Heard: “{text}”")
                    self.entry.delete(0, "end")
                    self.entry.insert(0, text)
                    self.on_enter()
                else:  # silence: listen again, and every third time read the question again
                    self.afk_unheard += 1
                    if self.afk_unheard % 3 == 0:
                        self.afk_say(getattr(self.question, "spoken", None) or self.question.text,
                                     lambda r=round_: self.afk_listen(r))
                    else:
                        self.afk_listen(round_)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_voice)

    def afk_answer_changed(self, *_):
        if (not getattr(self.question, "speech", False) or voice.can_listen() or self.answered
                or not self.entry_var.get().strip()):
            return
        if self.afk_submit_job:
            self.root.after_cancel(self.afk_submit_job)
        # macOS Dictation inserts its transcript into the focused answer field. Submit once it pauses.
        self.afk_submit_job = self.root.after(1300, self.submit_afk_answer)

    def update_index_answer(self, _event=None):
        value = self.index_answer.get("1.0", "end-1c")
        for tag in ("compact_index", "sup_index", "index_marker"):
            self.index_answer.tag_remove(tag, "1.0", "end")
        offset = lambda position: f"1.0 + {position} chars"
        consumed_until = 0
        for base in re.finditer(r"epsilon|[A-Za-zδϵε]", value, re.IGNORECASE):
            if base.start() < consumed_until:
                continue
            cursor = base.end()
            found = False
            while cursor < len(value) and value[cursor] in "_^":
                marker_at = cursor
                marker = value[cursor]
                cursor += 1
                braced = cursor < len(value) and value[cursor] == "{"
                if braced:
                    cursor += 1
                match = re.match(r"[ijk0-9]+", value[cursor:], re.IGNORECASE)
                if not match:
                    cursor = marker_at
                    break
                end = cursor + len(match.group())
                if braced and end < len(value) and value[end] == "}":
                    end += 1
                self.index_answer.tag_add("index_marker", offset(marker_at), offset(marker_at + 1))
                if braced:
                    self.index_answer.tag_add("index_marker", offset(marker_at + 1), offset(marker_at + 2))
                    self.index_answer.tag_add("index_marker", offset(end - 1), offset(end))
                tag = "sup_index" if marker == "^" else "compact_index"
                self.index_answer.tag_add(tag, offset(cursor), offset(end - (1 if braced and value[end - 1:end] == "}" else 0)))
                cursor = end
                found = True
            if found:
                consumed_until = cursor
                continue
            direct_sub = re.match(r"[₀-₉ᵢⱼₖ]+", value[cursor:])
            direct_sup = re.match(r"[⁰¹²³⁴⁵⁶⁷⁸⁹ᶦⁱʲᵏ]+", value[cursor:])
            if direct_sub or direct_sup:
                consumed_until = cursor + len((direct_sub or direct_sup).group())
                continue  # Unicode index characters are already typeset.
            compact = re.match(r"[ijk]+(?![A-Za-z])", value[cursor:], re.IGNORECASE)
            if compact:
                end = cursor + len(compact.group())
                self.index_answer.tag_add("compact_index", offset(cursor), offset(end))
                consumed_until = end

    def submit_afk_answer(self):
        self.afk_submit_job = None
        if getattr(self.question, "speech", False) and not self.answered and self.entry_var.get().strip():
            self.on_enter()

    # ---------- answer box ----------

    def note_first_key(self, event):
        if not (self.question and self.question.timed) or self.answered:
            return
        if self.first_key is None and event.char and event.char.isprintable():
            self.first_key = time.monotonic()
            self.start_timer()  # typing: the clock starts now
        if getattr(self.question, "finish_at", None):
            self.root.after_idle(self.check_finished)  # after the key's character is in the box

    def check_finished(self):
        """Typing: score it as soon as the text is as long as the target."""
        if not self.answered and len(self.entry.get()) >= self.question.finish_at:
            self.on_enter()

    def answer_widget(self):
        if self.question and self.current_mode == "Einstein Summation":
            return self.index_answer
        return self.code_box if self.question and self.question.multiline else self.entry

    def get_response(self):
        if self.question and self.question.multiline:
            return self.code_box.get("1.0", "end-1c").rstrip()
        if self.current_mode == "Einstein Summation":
            return self.index_answer.get("1.0", "end-1c").strip()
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
        """The side panel: a scrolling column of sections (scratch paper, code runner, identities), each of
        which opens and closes from its title."""
        outer = ttk.Frame(parent, style="Panel.TFrame")
        canvas = tk.Canvas(outer, bg=C["panel"], highlightthickness=0, borderwidth=0)
        bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        column = ttk.Frame(canvas, style="Panel.TFrame", padding=16)
        window = canvas.create_window(0, 0, window=column, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        column.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        self.side_canvas = canvas

        def wheel(event):
            widget = event.widget
            if isinstance(widget, tk.Text) and widget.yview() != (0.0, 1.0):
                return  # a box with more lines than fit scrolls itself
            if canvas.yview() != (0.0, 1.0):
                step = -event.delta if sys.platform == "darwin" else -event.delta // 120
                canvas.yview_scroll(step, "units")
        outer.bind("<Enter>", lambda e: self.root.bind_all("<MouseWheel>", wheel))
        outer.bind("<Leave>", lambda e: self.root.unbind_all("<MouseWheel>"))

        # two sides: Programming (code, scripts, camera) or Math (scratch paper, identities)
        switch = ttk.Frame(column, style="Panel.TFrame")
        switch.pack(fill="x", pady=(0, 14))
        switch.columnconfigure((0, 1), weight=1, uniform="side")
        math_side = ttk.Frame(column, style="Panel.TFrame")
        programming_side = ttk.Frame(column, style="Panel.TFrame")
        sides = {"Programming": programming_side, "Math": math_side}
        side_buttons = {}

        def show_side(name):
            for side, frame in sides.items():
                side_buttons[side].configure(style="Accent.TButton" if side == name else "TButton")
                frame.pack(fill="x") if side == name else frame.pack_forget()
            self.root.after_idle(lambda: canvas.yview_moveto(0))
        for i, name in enumerate(sides):
            side_buttons[name] = ttk.Button(switch, text=name, command=lambda name=name: show_side(name))
            side_buttons[name].grid(row=0, column=i, sticky="ew")
        self.show_side = show_side

        notes_head = ttk.Frame(math_side, style="Panel.TFrame")
        notes_head.pack(fill="x", pady=(0, 10))
        scratch_page = ttk.Frame(math_side, style="Panel.TFrame")
        identities_page = ttk.Frame(math_side, style="Panel.TFrame")
        self.scratch = tk.Text(scratch_page, font=TEXT, bg=C["field"], fg=C["text"], wrap="word", undo=True,
                               insertbackground=C["text"], relief="flat", padx=12, pady=10, height=20, width=1,
                               highlightthickness=2, highlightbackground=C["field"],
                               highlightcolor=C["accent"], selectbackground=C["accent"])
        self.scratch.pack(fill="x")
        self.build_identities(identities_page)
        clear = ttk.Button(notes_head, text="Clear", command=lambda: self.scratch.delete("1.0", "end"))
        pages = {"Scratch paper": scratch_page, "Identities": identities_page}

        def show_notes(page):
            notes_tabs.mark(page)
            for name, frame in pages.items():
                frame.pack(fill="x") if name == page else frame.pack_forget()
            clear.pack(side="right") if page == "Scratch paper" else clear.pack_forget()
        notes_tabs = self.tab_row(notes_head, list(pages), show_notes)
        notes_tabs.pack(side="left")
        show_notes("Scratch paper")

        # code: try your own, or read and open a complete script
        code_area = ttk.Frame(programming_side, style="Panel.TFrame")
        code_area.pack(fill="x")
        run_page = ttk.Frame(code_area, style="Panel.TFrame")
        scripts_page = ttk.Frame(code_area, style="Panel.TFrame")
        code_pages = {"Try code": run_page, "Complete scripts": scripts_page}

        def show_code(page):
            code_tabs.mark(page)
            for name, frame in code_pages.items():
                frame.pack(fill="x") if name == page else frame.pack_forget()
        code_tabs = self.tab_row(code_area, list(code_pages), show_code)
        code_tabs.pack(fill="x", pady=(0, 10))
        self.show_code_tab = show_code
        run_page.body = run_page
        self.build_runner(run_page)
        self.build_scripts(scripts_page)
        show_code("Try code")

        # what OpenGL code drew: its own section, shown after a run that drew something
        self.camera = self.section(programming_side, "Camera view")
        self.camera.pack_configure(pady=(14, 0))
        self.camera_image = tk.Label(self.camera.body, bg=rich.PANEL, borderwidth=0, highlightthickness=0)
        self.camera_image.pack(anchor="w")
        self.camera_photo = None
        self.camera.pack_forget()
        show_side("Programming")
        return outer

    def tab_row(self, parent, names, pick):
        """A row of tabs (the chosen one bright and underlined); pick(name) runs on a click. .mark(name) shows
        which one is chosen."""
        row = ttk.Frame(parent, style="Panel.TFrame")
        tabs = {}
        for name in names:
            cell = tk.Frame(row, bg=C["panel"])
            cell.pack(side="left", padx=(0, 8))
            label = tk.Label(cell, text=name, font=UI_BOLD, bg=C["panel"], fg=C["muted"], cursor="hand2", padx=4, pady=3)
            label.pack()
            bar = tk.Frame(cell, height=2, bg=C["panel"])
            bar.pack(fill="x")
            label.bind("<Button-1>", lambda e, name=name: pick(name))
            tabs[name] = (label, bar)

        def mark(chosen):
            for name, (label, bar) in tabs.items():
                label.configure(fg=C["text"] if name == chosen else C["muted"])
                bar.configure(bg=C["accent"] if name == chosen else C["panel"])
        row.mark = mark
        return row

    def build_scripts(self, frame):
        """Complete scripts (complete_scripts.py): pick one to read it, then open it in Try code or run it."""
        import complete_scripts
        scripts = complete_scripts.SCRIPTS
        grid = ttk.Frame(frame, style="Panel.TFrame")
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="script")
        cards = []
        viewer = tk.Text(frame, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], height=18, width=1, wrap="none",
                         relief="flat", padx=10, pady=8, highlightthickness=0, cursor="arrow",
                         selectbackground=C["accent"])
        for kind, color in rich.COLORS.items():
            viewer.tag_configure("tok_" + kind, foreground=color)
        viewer.bind("<Key>", lambda e: None if (e.state & 0x8 or e.state & 0x4) else "break")  # read-only, copy ok
        chosen = {"index": 0}

        def pick(i):
            chosen["index"] = i
            for k, (card, labels) in enumerate(cards):
                bg = C["border"] if k == i else C["field"]
                card.configure(bg=bg, highlightbackground=C["accent"] if k == i else C["field"])
                for label in labels:
                    label.configure(bg=bg)
            title, about, lang, code = scripts[i]
            viewer.delete("1.0", "end")
            lines = code.rstrip("\n").split("\n")
            width = len(str(len(lines)))
            for n, line in enumerate(lines, 1):
                viewer.insert("end", f"{n:>{width}}  ", "tok_gutter")
                for token, text in rich.highlight(line, lang):
                    viewer.insert("end", text, "tok_" + token)
                viewer.insert("end", "\n")
            viewer.yview_moveto(0)

        for i, (title, about, lang, code) in enumerate(scripts):
            card = tk.Frame(grid, bg=C["field"], highlightthickness=2, highlightbackground=C["field"], cursor="hand2")
            card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=(0, 6) if i % 2 == 0 else 0, pady=(0, 6))
            name = tk.Label(card, text=title, font=UI, bg=C["field"], fg=C["text"], anchor="w", justify="left")
            name.pack(fill="x", padx=8, pady=(5, 0))
            note = tk.Label(card, text=about, font=("Helvetica", 11), bg=C["field"], fg=C["muted"], anchor="w",
                            justify="left", wraplength=180)
            note.pack(fill="x", padx=8, pady=(0, 6))
            for widget in (card, name, note):
                widget.bind("<Button-1>", lambda e, i=i: pick(i))
            card.bind("<Configure>", lambda e, note=note: note.configure(wraplength=max(e.width - 20, 60)))
            cards.append((card, (name, note)))
        viewer.pack(fill="x", pady=(4, 0))

        def open_script(run=False):
            title, about, lang, code = scripts[chosen["index"]]
            self.set_run_lang(lang)
            self.run_box.delete("1.0", "end")
            self.run_box.insert("1.0", code)
            self.show_code_tab("Try code")
            if run:
                self.run_code()
        actions = ttk.Frame(frame, style="Panel.TFrame")
        actions.pack(fill="x", pady=(10, 0))
        ttk.Button(actions, text="Run ▶", style="Accent.TButton", command=lambda: open_script(True), width=6).pack(side="right")
        ttk.Button(actions, text="Open in Try code", command=open_script).pack(side="right", padx=(0, 6))
        pick(0)

    def section(self, parent, title, open_=True):
        """A titled block whose body shows or hides when you click the title."""
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill="x", pady=(0, 14))
        frame.header = ttk.Frame(frame, style="Panel.TFrame")
        frame.header.pack(fill="x")
        frame.body = ttk.Frame(frame, style="Panel.TFrame")
        toggle = ttk.Label(frame.header, style="Panel.TLabel", font=UI_BOLD, cursor="hand2")
        toggle.pack(side="left")

        def show(is_open):
            frame.is_open = is_open
            toggle.configure(text=("▾  " if is_open else "▸  ") + title)
            if is_open:
                frame.body.pack(fill="x", pady=(10, 0))
            else:
                frame.body.pack_forget()
        frame.show = show
        toggle.bind("<Button-1>", lambda e: show(not frame.is_open))
        show(open_)
        return frame

    def build_identities(self, parent):
        """Trig and vector calculus identities, for reference (identities.py)."""
        import identities
        lines = identities.reference()
        box = tk.Text(parent, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], wrap="word",
                      height=len(lines) + 4, width=1, relief="flat", padx=12, pady=10, highlightthickness=0,
                      cursor="arrow", selectbackground=C["accent"])
        box.tag_configure("title", foreground=C["accent"], font=UI_BOLD, spacing1=14, spacing3=2)
        box.tag_configure("group", foreground=C["muted"], spacing1=8)
        box.tag_configure("line", lmargin1=16, lmargin2=40)  # wrapped lines indent further
        box.tag_configure("note", foreground=C["muted"], spacing1=14)
        for i, (kind, text) in enumerate(lines):
            box.insert("end", text + ("\n" if i < len(lines) - 1 else ""), kind)
        box.bind("<Key>", lambda e: None if (e.state & 0x8 or e.state & 0x4) else "break")  # read-only, copy ok
        box.pack(fill="x")
        self.identities_box = box

        def fit(_event=None):  # as tall as its wrapped lines, so the panel (not the box) scrolls
            rows = box.count("1.0", "end", "displaylines")
            want = rows[0] + 1 if rows else 16
            if want != int(box.cget("height")):
                box.configure(height=want)
        box.bind("<Configure>", lambda e: self.root.after_idle(fit), add="+")

    # ---------- code runner (a side panel section) ----------

    def build_runner(self, section):
        frame = section.body
        header = ttk.Frame(frame, style="Panel.TFrame")  # language, Clear and Run, above the code box
        header.pack(fill="x", pady=(0, 8))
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

        run_frame, self.run_box = self.code_editor(frame, 12, lambda: getattr(self, "run_lang", "python"))
        run_frame.pack(fill="x")
        self.run_box.bind("<Return>", self.run_return)
        for key in ("<Command-Return>", "<Control-Return>"):
            self.run_box.bind(key, lambda e: (self.run_code(), "break")[1])
        self.run_box.bind("<Tab>", lambda e: (self.run_box.insert("insert", "    "), "break")[1])

        self.run_out = tk.Text(frame, font=CODE, bg=rich.PANEL, fg=rich.COLORS["plain"], height=4, width=1, wrap="word",
                               relief="flat", padx=10, pady=6, highlightthickness=0, selectbackground=C["accent"],
                               cursor="arrow")
        self.run_out.pack(fill="x", pady=(8, 0))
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

    def show_camera(self, frame=None):
        """Show the OpenGL frame (PPM bytes) between the code and its output, scaled down to fit; None hides it."""
        if not frame:
            self.camera.pack_forget()
            self.camera_photo = None
            return
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as file:
            file.write(frame)
        try:
            photo = tk.PhotoImage(file=file.name)
        finally:
            os.unlink(file.name)
        room = max(self.run_box.winfo_width(), 200)
        shrink = -(-photo.width() // room)
        self.camera_photo = photo.subsample(shrink) if shrink > 1 else photo
        self.camera_image.configure(image=self.camera_photo)
        if not self.camera.winfo_ismapped():
            self.camera.pack(fill="x", pady=(14, 0))

    def clear_run(self):
        self.show_camera(None)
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
            self.show_camera(None)
            self.show_run(*runner.run_python(code))
            return
        # C++: compile in a thread so the window stays responsive
        import threading
        self.running = True
        self.run_button.state(["disabled"])
        self.show_run("", "", "Compiling…")
        self.show_camera(None)
        result = {}
        thread = threading.Thread(target=lambda: result.update(value=runner.run_cpp_desktop(code)), daemon=True)
        thread.start()

        def check():
            if thread.is_alive():
                self.root.after(50, check)
                return
            self.running = False
            self.run_button.state(["!disabled"])
            output, error, frame = result.get("value", ("", "error: couldn't run the compiler", None))
            self.show_camera(frame)
            self.show_run(output, error)
        self.root.after(50, check)

def run(modes, default_modes, categories=None):
    register_fonts()  # must happen before Tk starts
    root = tk.Tk()
    load_fonts(root)
    App(root, modes, default_modes, categories)
    # bring the window to the front when it opens
    root.lift()
    root.attributes("-topmost", True)
    root.after(300, lambda: root.attributes("-topmost", False))
    root.focus_force()
    root.mainloop()
