"""Hands-free voice for the desktop app's AFK mode: speak with macOS's `say`, listen with Vosk.

Vosk recognizes speech offline. It needs two packages and a small English model:
    pip install vosk sounddevice
The model (about 40 MB) is downloaded the first time AFK mode starts, into ~/.skillsharpener/.
Without them, gui.py falls back to macOS Dictation (which needs a key press per answer)."""
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
MODEL_DIR = Path.home() / ".skillsharpener" / MODEL_NAME
RATE = 16000

try:
    import sounddevice
    import vosk
    vosk.SetLogLevel(-1)
    MISSING = None
except Exception:  # not installed (or no audio library): no hands-free listening
    sounddevice = vosk = None
    MISSING = "pip install vosk sounddevice"

_model = None
_model_lock = threading.Lock()


def can_listen():
    return MISSING is None


def load_model(status=lambda text: None):
    """The Vosk model, downloading it the first time. Call from a background thread."""
    global _model
    with _model_lock:
        if _model is None:
            if not MODEL_DIR.exists():
                status("Downloading the speech model (about 40 MB, once)…")
                MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
                archive = MODEL_DIR.parent / (MODEL_NAME + ".zip")
                urllib.request.urlretrieve(MODEL_URL, archive)
                with zipfile.ZipFile(archive) as zipped:
                    zipped.extractall(MODEL_DIR.parent)
                archive.unlink()
            status("Loading the speech model…")
            _model = vosk.Model(str(MODEL_DIR))
    return _model


def listen(words, cancelled, timeout=12.0, status=lambda text: None):
    """Record from the microphone until a phrase is heard (or timeout seconds pass) and return its text,
    or "" for silence. words: the vocabulary Vosk listens for (it only hears these, which makes numbers and
    math words much more reliable). cancelled(): True stops listening early."""
    model = load_model(status)
    recognizer = vosk.KaldiRecognizer(model, RATE, json.dumps(list(words) + ["[unk]"]))
    chunks = queue.Queue()

    def collect(data, frames, when, problem):
        chunks.put(bytes(data))

    with sounddevice.RawInputStream(samplerate=RATE, blocksize=4000, dtype="int16", channels=1, callback=collect):
        status("listening")
        ends = time.monotonic() + timeout
        while time.monotonic() < ends and not cancelled():
            try:
                chunk = chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            if recognizer.AcceptWaveform(chunk):
                text = json.loads(recognizer.Result()).get("text", "").replace("[unk]", "").strip()
                if text:
                    return text
        text = json.loads(recognizer.FinalResult()).get("text", "").replace("[unk]", "").strip()
    return text


def speak(text):
    """Start saying text; returns the process (poll() is None while it's talking), or None if there's no voice."""
    command = ["say", text] if sys.platform == "darwin" else ["espeak", text] if shutil.which("espeak") else None
    if not command:
        return None
    try:
        return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None
