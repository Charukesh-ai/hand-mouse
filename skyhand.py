import argparse
import ctypes
import io
import json
import math
import os
import platform
import queue
import re
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import mss
import numpy as np
import pyautogui
from PIL import Image

# Ensure 1:1 physical pixel alignment across mss, uiautomation, and pyautogui on Windows
if platform.system() == "Windows":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

CURRENT_OS = platform.system()
MOD_KEY = "command" if CURRENT_OS == "Darwin" else "ctrl"
SCROLL_MULTIPLIER = {"Windows": 120, "Darwin": 3}.get(CURRENT_OS, 1)
DEFAULT_PINCH_THRESHOLD = 0.38

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

SPEECH_MODELS = {
    "in": (
        "vosk-model-small-en-in-0.4",
        "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip",
    ),
    "us": (
        "vosk-model-small-en-us-0.15",
        "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
    ),
}

WINDOWS_APP_URIS = {
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "notepad": "notepad.exe",
    "paint": "mspaint.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "terminal": "wt.exe",
    "powershell": "powershell.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "task manager": "taskmgr.exe",
    "control panel": "control.exe",
    "camera": "microsoft.windows.camera:",
    "store": "ms-windows-store:",
    "clock": "ms-clock:",
    "calendar": "outlookcal:",
    "mail": "outlookmail:",
    "photos": "ms-photos:",
    "edge": "msedge.exe",
    "chrome": "chrome.exe",
    "settings": "ms-settings:",
    "bluetooth": "ms-settings:bluetooth",
    "wifi": "ms-settings:network-wifi",
    "display": "ms-settings:display",
    "sound": "ms-settings:sound",
    "battery": "ms-settings:batterysaver",
    "apps": "ms-settings:appsfeatures",
    "windows update": "ms-settings:windowsupdate",
}

ANDROID_PACKAGES = {
    "whatsapp": "com.whatsapp",
    "youtube": "com.google.android.youtube",
    "chrome": "com.android.chrome",
    "maps": "com.google.android.apps.maps",
    "gmail": "com.google.android.gm",
    "camera": "com.android.camera",
    "photos": "com.google.android.apps.photos",
    "calculator": "com.google.android.calculator",
    "clock": "com.google.android.deskclock",
    "settings": "com.android.settings",
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


# ---------------------------------------------------------------------------
# Hand Tracker (MediaPipe Tasks API)
# ---------------------------------------------------------------------------

def ensure_hand_model():
    cache_dir = Path.home() / ".skyhand"
    model_path = cache_dir / "hand_landmarker.task"
    if not model_path.exists():
        cache_dir.mkdir(exist_ok=True)
        print("Downloading MediaPipe hand tracking model (~7.8 MB, one time)...")
        urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
    return str(model_path)


class HandTracker:
    def __init__(self):
        self.use_tasks = not hasattr(mp, "solutions")
        if self.use_tasks:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_hand_model()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.65,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
            self.last_ts_ms = -1
        else:
            self.hands = mp.solutions.hands.Hands(
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.6,
            )

    def detect(self, rgb_frame):
        if self.use_tasks:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            ts_ms = int(time.perf_counter() * 1000)
            if ts_ms <= self.last_ts_ms:
                ts_ms = self.last_ts_ms + 1
            self.last_ts_ms = ts_ms
            result = self.landmarker.detect_for_video(mp_image, ts_ms)
            return result.hand_landmarks[0] if result.hand_landmarks else None
        result = self.hands.process(rgb_frame)
        return result.multi_hand_landmarks[0].landmark if result.multi_hand_landmarks else None

    @staticmethod
    def draw_skeleton(frame, landmarks):
        h, w = frame.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for s, e in HAND_CONNECTIONS:
            cv2.line(frame, points[s], points[e], (220, 220, 220), 2)
        for px, py in points:
            cv2.circle(frame, (px, py), 4, (0, 140, 255), -1)

    def close(self):
        if self.use_tasks:
            self.landmarker.close()
        else:
            self.hands.close()


# ---------------------------------------------------------------------------
# Skydive-Style Visual Target Overlay
# ---------------------------------------------------------------------------

def show_visual_click_ring(x, y):
    """Briefly displays a glowing target ring on Windows at (x, y) before clicking."""
    if CURRENT_OS != "Windows":
        return

    def _draw():
        try:
            import tkinter as tk

            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.attributes("-transparentcolor", "black")
            root.config(bg="black")

            size = 90
            left = max(0, int(x) - size // 2)
            top = max(0, int(y) - size // 2)
            root.geometry(f"{size}x{size}+{left}+{top}")

            canvas = tk.Canvas(root, width=size, height=size, bg="black", highlightthickness=0)
            canvas.pack()
            canvas.create_oval(12, 12, size - 12, size - 12, outline="#00E5FF", width=4)
            canvas.create_oval(26, 26, size - 26, size - 26, outline="#FF9100", width=2)
            root.after(550, root.destroy)
            root.mainloop()
        except Exception:
            pass

    threading.Thread(target=_draw, daemon=True).start()
    time.sleep(0.18)


# ---------------------------------------------------------------------------
# Screen Capture & UI Element Extraction
# ---------------------------------------------------------------------------

def capture_screen_jpeg(max_width=1280):
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        raw = sct.grab(monitor)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        orig_w, orig_h = img.size
        if orig_w > max_width:
            scale = max_width / orig_w
            img = img.resize((max_width, int(orig_h * scale)), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return buf.getvalue(), orig_w, orig_h


def get_windows_ui_elements(limit=55):
    if CURRENT_OS != "Windows":
        return []
    try:
        import uiautomation as auto
    except ImportError:
        return []

    elements = []
    fg = auto.GetForegroundControl()
    if not fg:
        return elements

    queue_nodes = [(fg, 0)]
    visited = 0
    while queue_nodes and visited < 350 and len(elements) < limit:
        ctrl, depth = queue_nodes.pop(0)
        visited += 1
        try:
            name = (ctrl.Name or "").strip()
            ctype = ctrl.ControlTypeName or ""
            rect = ctrl.BoundingRectangle
            if name and rect and rect.width() > 4 and rect.height() > 4:
                cx = (rect.left + rect.right) // 2
                cy = (rect.top + rect.bottom) // 2
                if cx > 0 and cy > 0:
                    elements.append({"name": name[:50], "type": ctype.replace("Control", ""), "x": cx, "y": cy})
            if depth < 9:
                for child in ctrl.GetChildren():
                    queue_nodes.append((child, depth + 1))
        except Exception:
            continue
    return elements


# ---------------------------------------------------------------------------
# Gemini Vision-Action Planner (Skydive Brain)
# ---------------------------------------------------------------------------

SKYDIVE_SYSTEM_PROMPT = """You are Skydive, a real-time desktop & mobile AI co-pilot.
You receive:
1. The user's spoken instruction (note: speech-to-text may contain Indian English homophones like 'into' for '*', 'crome'/'crops'/'cornea chrome' for 'chrome', 'click as' for 'click on').
2. A live screenshot of the user's screen (with exact screen resolution) and a list of visible UI elements with exact [x, y] pixel coordinates.

Respond ONLY with valid JSON matching this schema:
{
  "say": "Short 3-6 word confirmation of what you are doing",
  "actions": [
    {"action": "open_app", "name": "calculator"},
    {"action": "wait", "seconds": 0.8},
    {"action": "click_xy", "x": 540, "y": 320, "kind": "left", "label": "Guest mode"},
    {"action": "type", "text": "5*6", "press_enter": true},
    {"action": "hotkey", "keys": ["ctrl", "c"]},
    {"action": "press", "key": "enter"},
    {"action": "scroll", "dir": "down", "amount": 5},
    {"action": "open_url", "url": "https://youtube.com"},
    {"action": "search", "q": "weather today"},
    {"action": "switch_device", "target": "mobile"}
  ]
}

Rules:
- If an element is already visible on screen (in the screenshot or UI elements list), use `click_xy` with its exact center `(x, y)` coordinates in the full screen resolution!
- If the user asks to open an app (e.g., Calculator, Chrome, Notepad, Bluetooth settings), use `open_app` first, optionally followed by `wait` and `type`/`click_xy`.
- For math expressions spoken into Calculator or search bars (e.g. "enter five into six" or "multiply 12 by 4"), convert words to math symbols (`5*6`, `12*4`) and set `"press_enter": true`.
- Mark `"risk": "high"` on destructive actions (deleting files, sending messages/emails, closing windows, quitting).
- Keep responses ultra-fast and concise. Output raw JSON only, no markdown fences."""


class GeminiSkydivePlanner:
    def __init__(self, api_key, model_name="gemini-3.5-flash-lite"):
        from google import genai
        from google.genai import types

        self.client = genai.Client(api_key=api_key)
        self.types = types
        self.model_name = model_name

    def plan(self, spoken_text, state):
        jpeg_bytes, screen_w, screen_h = capture_screen_jpeg()
        ui_items = get_windows_ui_elements() if state.get("mode") == "laptop" else []

        context_json = json.dumps(
            {
                "spoken_command": spoken_text,
                "active_device": state.get("mode", "laptop"),
                "os": "Android" if state.get("mode") == "mobile" else CURRENT_OS,
                "screen_resolution": [screen_w, screen_h],
                "visible_ui_elements": ui_items,
            }
        )

        contents = [
            self.types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
            context_json,
        ]

        models_to_try = [self.model_name]
        for fallback in ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3-flash"):
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        last_err = None
        for model_id in models_to_try:
            try:
                response = self.client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=self.types.GenerateContentConfig(
                        system_instruction=SKYDIVE_SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                raw = (response.text or "").strip()
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
                data = json.loads(raw)
                data["src"] = "gemini"
                return data
            except Exception as err:
                last_err = err
                continue

        raise RuntimeError(f"Gemini API error: {last_err}")


# ---------------------------------------------------------------------------
# Android ADB Bridge
# ---------------------------------------------------------------------------

class AndroidBridge:
    def __init__(self, device_serial=""):
        self.user_serial = device_serial
        self.active_serial = device_serial
        self.screen_size = (1080, 2400)
        self.connected = False

    def _base_cmd(self, include_serial=True):
        cmd = ["adb"]
        if include_serial and self.active_serial:
            cmd.extend(["-s", self.active_serial])
        return cmd

    def run(self, *args, include_serial=True):
        if not shutil.which("adb"):
            self.connected = False
            return None
        try:
            res = subprocess.run(
                self._base_cmd(include_serial=include_serial) + list(args),
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode != 0 and "device" in (res.stderr or "").lower():
                self.connected = False
            return res
        except Exception:
            self.connected = False
            return None

    def try_connect(self):
        res = self.run("devices", include_serial=False)
        if res is None:
            self.connected = False
            return False
        ready = [
            line.split("\t")[0]
            for line in res.stdout.splitlines()[1:]
            if "\tdevice" in line
        ]
        if not ready:
            self.connected = False
            return False
        self.active_serial = self.user_serial if self.user_serial in ready else ready[0]
        size_res = self.run("shell", "wm", "size")
        if size_res and size_res.stdout:
            m = re.search(r"(\d+)x(\d+)", size_res.stdout)
            if m:
                self.screen_size = (int(m.group(1)), int(m.group(2)))
        self.connected = True
        return True

    def tap(self, x, y):
        self.run("shell", "input", "tap", str(int(x)), str(int(y)))

    def long_press(self, x, y, duration_ms=650):
        x, y = int(x), int(y)
        self.run("shell", "input", "swipe", str(x), str(y), str(x), str(y), str(duration_ms))

    def swipe(self, x1, y1, x2, y2, duration_ms=250):
        self.run("shell", "input", "swipe", str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)), str(int(duration_ms)))

    def keyevent(self, keycode):
        self.run("shell", "input", "keyevent", str(keycode))

    def type_text(self, text):
        escaped = re.sub(r'([\\"$`&|;<>()\'!*?])', r"\\\1", text).replace(" ", "%s")
        self.run("shell", "input", "text", escaped)

    def launch_app(self, app_name):
        pkg = ANDROID_PACKAGES.get(app_name.lower())
        if pkg:
            self.run("shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1")
        else:
            self.run("shell", "am", "start", "-a", "android.settings.SETTINGS")

    def open_url(self, url):
        if not re.match(r"https?://", url):
            url = "https://" + url
        self.run("shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", url)


# ---------------------------------------------------------------------------
# Action Executors
# ---------------------------------------------------------------------------

def get_active_adb(state):
    if state.get("mode") == "mobile":
        adb = state.get("adb")
        if adb and adb.connected:
            return adb
        state["mode"] = "laptop"
        state["screen_size"] = pyautogui.size()
        state["cursor"] = tuple(pyautogui.position())
        state["say"] = "Phone disconnected -> LAPTOP"
    return None


def execute_step(step, state):
    act = step.get("action")
    adb = get_active_adb(state)

    if act == "click_xy":
        x, y = int(step.get("x", 0)), int(step.get("y", 0))
        kind = step.get("kind", "left")
        if adb:
            adb.long_press(x, y) if kind == "right" else adb.tap(x, y)
        else:
            show_visual_click_ring(x, y)
            pyautogui.moveTo(x, y, _pause=False)
            if kind == "right":
                pyautogui.rightClick()
            elif kind == "double":
                pyautogui.doubleClick()
            else:
                pyautogui.click()

    elif act == "click":
        kind = step.get("kind", "left")
        if adb:
            cx, cy = state.get("cursor", (540, 1200))
            adb.long_press(cx, cy) if kind == "right" else adb.tap(cx, cy)
        else:
            pyautogui.rightClick() if kind == "right" else pyautogui.click()

    elif act == "type":
        text = "".join(ch for ch in str(step.get("text", "")) if 32 <= ord(ch) < 127)
        if adb:
            adb.type_text(text)
            if step.get("press_enter"):
                adb.keyevent("KEYCODE_ENTER")
        else:
            pyautogui.write(text, interval=0.015)
            if step.get("press_enter"):
                time.sleep(0.08)
                pyautogui.press("enter")

    elif act == "press":
        key = str(step.get("key", "")).lower()
        if adb:
            kmap = {"enter": "KEYCODE_ENTER", "back": "KEYCODE_BACK", "home": "KEYCODE_HOME", "backspace": "KEYCODE_DEL"}
            if key in kmap:
                adb.keyevent(kmap[key])
        elif key in pyautogui.KEYBOARD_KEYS:
            pyautogui.press(key)

    elif act == "hotkey":
        keys = [k for k in step.get("keys", []) if k in pyautogui.KEYBOARD_KEYS]
        if keys and not adb:
            pyautogui.hotkey(*keys)

    elif act == "scroll":
        direction = step.get("dir", "down")
        amount = max(1, min(30, int(step.get("amount", 5))))
        if adb:
            w, h = adb.screen_size
            if direction == "down":
                adb.swipe(w // 2, int(h * 0.72), w // 2, int(h * 0.30), 250)
            else:
                adb.swipe(w // 2, int(h * 0.30), w // 2, int(h * 0.72), 250)
        else:
            pyautogui.scroll(amount * SCROLL_MULTIPLIER * (1 if direction == "up" else -1))

    elif act == "open_app":
        name = str(step.get("name", "")).strip()
        low = name.lower()
        if adb:
            adb.launch_app(name)
        elif CURRENT_OS == "Windows":
            target = WINDOWS_APP_URIS.get(low)
            if target:
                subprocess.Popen(["cmd", "/c", "start", "", target], shell=False)
            else:
                pyautogui.press("win")
                time.sleep(0.35)
                pyautogui.write(name, interval=0.02)
                time.sleep(0.45)
                pyautogui.press("enter")
        elif CURRENT_OS == "Darwin":
            subprocess.Popen(["open", "-a", name.title()])

    elif act == "open_url":
        url = str(step.get("url", "")).strip()
        if adb:
            adb.open_url(url)
        else:
            if not re.match(r"https?://", url):
                url = "https://" + url
            webbrowser.open(url)

    elif act == "search":
        q = urllib.request.quote(str(step.get("q", "")))
        url = f"https://www.google.com/search?q={q}"
        adb.open_url(url) if adb else webbrowser.open(url)

    elif act == "wait":
        time.sleep(min(5.0, max(0.1, float(step.get("seconds", 0.5)))))

    elif act == "switch_device":
        target = step.get("target", "toggle")
        adb_obj = state.get("adb")
        if target == "toggle":
            target = "laptop" if state.get("mode") == "mobile" else "mobile"
        if target == "mobile" and adb_obj and adb_obj.try_connect():
            state["mode"] = "mobile"
            state["screen_size"] = adb_obj.screen_size
            state["cursor"] = (adb_obj.screen_size[0] // 2, adb_obj.screen_size[1] // 2)
            state["say"] = "Switched to MOBILE"
        else:
            state["mode"] = "laptop"
            state["screen_size"] = pyautogui.size()
            state["cursor"] = tuple(pyautogui.position())
            state["say"] = "Switched to LAPTOP"

    elif act == "quit":
        state["quit"] = True


# ---------------------------------------------------------------------------
# Fast Local Instant Commands + Gemini Vision Fallback
# ---------------------------------------------------------------------------

def fast_local_match(raw_text):
    t = re.sub(r"^(?:hey |ok |okay )?(?:sky|skydive)\b[ ,]*", "", raw_text.lower().strip())
    if t in ("confirm", "yes", "do it", "go ahead"):
        return {"say": "", "actions": [{"action": "confirm"}]}
    if t in ("cancel", "no", "stop", "never mind"):
        return {"say": "", "actions": [{"action": "cancel"}]}
    if re.match(r"^(?:switch to|control)\s+(?:mobile|phone)$", t):
        return {"say": "Switching to mobile", "actions": [{"action": "switch_device", "target": "mobile"}]}
    if re.match(r"^(?:switch to|control)\s+(?:laptop|pc|computer)$", t):
        return {"say": "Switching to laptop", "actions": [{"action": "switch_device", "target": "laptop"}]}
    if t in ("quit skyhand", "exit skyhand"):
        return {"say": "Quit Skyhand", "actions": [{"action": "quit", "risk": "high"}]}
    return None


# ---------------------------------------------------------------------------
# Voice Listener & Plan Execution
# ---------------------------------------------------------------------------

def ensure_vosk_model(custom_path, accent="in"):
    if custom_path:
        return custom_path
    folder_name, download_url = SPEECH_MODELS.get(accent, SPEECH_MODELS["in"])
    cache_dir = Path.home() / ".skyhand"
    model_dir = cache_dir / folder_name
    if not model_dir.exists():
        cache_dir.mkdir(exist_ok=True)
        zip_path = cache_dir / f"{folder_name}.zip"
        print(f"Downloading {accent.upper()} English speech model (~36 MB, one time)...")
        urllib.request.urlretrieve(download_url, zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(cache_dir)
        zip_path.unlink()
    return str(model_dir)


def voice_listener_loop(args, plan_queue, state, planner):
    try:
        import sounddevice as sd
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        dev_info = sd.query_devices(kind="input")
        native_rate = int(dev_info.get("default_samplerate", 16000))
        model = Model(ensure_vosk_model(args.vosk_model, args.accent))
        recognizer = KaldiRecognizer(model, 16000)
    except Exception as err:
        state["say"] = f"Voice err: {str(err)[:35]}"
        print("Voice disabled:", err)
        return

    audio_queue = queue.Queue(maxsize=60)
    state["voice"] = True
    print(f"Voice ready ({args.accent.upper()} English @ {native_rate}Hz). Speak naturally!")

    def audio_callback(indata, frames, time_info, status):
        if state["listen"] and not state["quit"]:
            samples = np.frombuffer(indata, dtype=np.int16)
            if native_rate != 16000 and len(samples) > 0:
                idx = np.linspace(0, len(samples) - 1, int(len(samples) * 16000 / native_rate)).astype(np.int32)
                samples = samples[idx]
            try:
                audio_queue.put_nowait(samples.tobytes())
            except queue.Full:
                pass

    with sd.RawInputStream(
        samplerate=native_rate,
        blocksize=int(native_rate * 0.25),
        dtype="int16",
        channels=1,
        callback=audio_callback,
    ):
        while not state["quit"]:
            if not state["listen"]:
                recognizer.Reset()
                time.sleep(0.1)
                continue
            try:
                chunk = audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if recognizer.AcceptWaveform(chunk):
                text = json.loads(recognizer.Result()).get("text", "").strip()
                if not text:
                    continue
                if args.wake and not text.startswith(args.wake):
                    continue

                state["heard"] = text
                print("[heard]", text)

                plan = fast_local_match(text)
                if plan is None:
                    if planner:
                        state["say"] = "Looking at screen..."
                        try:
                            plan = planner.plan(text, state)
                        except Exception as err:
                            print("Gemini error:", err)
                            plan = {"say": f"Gemini error: {str(err)[:45]}", "actions": []}
                    else:
                        plan = {"say": "Set GEMINI_API_KEY for screen vision", "actions": []}

                plan_queue.put(plan)
            else:
                state["heard"] = json.loads(recognizer.PartialResult()).get("partial", "")


def execute_plan(plan, state):
    state["say"] = plan.get("say", "")
    steps = plan.get("actions", [])
    if not steps:
        return

    first = steps[0].get("action")
    if first == "confirm":
        if state["pending"] and time.time() < state["pend_t"]:
            steps = state["pending"]
            state["pending"] = None
            state["say"] = "Confirmed."
        else:
            state["say"] = "Nothing to confirm."
            return
    elif first == "cancel":
        state["pending"] = None
        state["say"] = "Cancelled."
        return
    elif state["gate"] and any(s.get("risk") == "high" or s.get("action") == "quit" for s in steps):
        state["pending"] = steps
        state["pend_t"] = time.time() + 10
        state["say"] = f'CONFIRM? {plan.get("say", "")} (say "confirm" or "cancel")'
        return

    start_mouse = pyautogui.position()
    for step in steps:
        if state["quit"]:
            break
        if step.get("action") not in ("click_xy",) and math.dist(pyautogui.position(), start_mouse) > 90:
            state["say"] = "Paused: mouse moved by user"
            break
        try:
            execute_step(step, state)
            start_mouse = pyautogui.position()
        except Exception as err:
            state["say"] = f"Step failed: {err}"
        time.sleep(0.1)


# ---------------------------------------------------------------------------
# Hand Tracking & Smoothing
# ---------------------------------------------------------------------------

class OneEuroFilter:
    def __init__(self, min_cutoff=1.5, beta=0.008, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.last_time = None
        self.x = self.x_hat = self.dx = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 2.0 * math.pi * cutoff * dt
        return tau / (tau + 1.0)

    def __call__(self, value, timestamp):
        if self.last_time is None:
            self.last_time = timestamp
            self.x = self.x_hat = value
            return value
        dt = max(timestamp - self.last_time, 1e-3)
        self.last_time = timestamp
        raw_d = (value - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (raw_d - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x_hat += self._alpha(cutoff, dt) * (value - self.x_hat)
        self.x = value
        return self.x_hat


def move_desktop_cursor(x, y, is_dragging):
    if is_dragging:
        try:
            pyautogui.dragTo(x, y, duration=0, button="left", mouseDownUp=False)
            return
        except TypeError:
            pass
    pyautogui.moveTo(x, y, _pause=False)


# ---------------------------------------------------------------------------
# Main Loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Skyhand: Skydive-style Gemini Vision + Gesture Co-pilot")
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY", ""), help="Gemini API key")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Gemini model ID (default: gemini-3.5-flash-lite)")
    parser.add_argument("--device", choices=["auto", "laptop", "mobile"], default="auto")
    parser.add_argument("--adb-device", default="")
    parser.add_argument("--accent", choices=["in", "us"], default="in")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--speed", type=float, default=1.2)
    parser.add_argument("--scroll-speed", type=float, default=60)
    parser.add_argument("--no-calib", action="store_true")
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--wake", default="")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--vosk-model", default="")
    args = parser.parse_args()

    planner = None
    if args.api_key:
        planner = GeminiSkydivePlanner(api_key=args.api_key, model_name=args.model)
        print(f"Gemini Vision active ({args.model})")
    else:
        print("WARNING: GEMINI_API_KEY not found. Pass --api-key YOUR_KEY or set GEMINI_API_KEY.")

    adb_bridge = AndroidBridge(args.adb_device)
    phone_available = adb_bridge.try_connect()

    if args.device == "mobile" or (args.device == "auto" and phone_available):
        initial_mode = "mobile"
        initial_size = adb_bridge.screen_size
        initial_cursor = (initial_size[0] // 2, initial_size[1] // 2)
    else:
        initial_mode = "laptop"
        initial_size = pyautogui.size()
        initial_cursor = tuple(pyautogui.position())

    state = {
        "paused": False,
        "quit": False,
        "listen": True,
        "gate": not args.no_gate,
        "pending": None,
        "pend_t": 0.0,
        "heard": "",
        "say": "Gemini Vision Ready" if planner else "Set GEMINI_API_KEY",
        "voice": False,
        "adb": adb_bridge,
        "mode": initial_mode,
        "screen_size": initial_size,
        "cursor": initial_cursor,
    }

    plan_queue = queue.Queue()
    if not args.no_voice:
        threading.Thread(target=voice_listener_loop, args=(args, plan_queue, state, planner), daemon=True).start()

    tracker = HandTracker()
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if CURRENT_OS == "Windows" else cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        tracker.close()
        raise SystemExit("Could not open camera.")

    filter_x = OneEuroFilter(1.0, 0.01)
    filter_y = OneEuroFilter(1.0, 0.01)
    filter_scroll = OneEuroFilter(2.0, 1.0)

    pinch_on = DEFAULT_PINCH_THRESHOLD
    pinch_gap = 0.22
    drag_hold_sec = 0.35
    calib = {"phase": 3 if args.no_calib else 0, "t0": 0.0, "open": [], "pinch": []}

    left_down = right_down = is_dragging = False
    show_video = True
    pose = candidate_pose = "none"
    candidate_frames = 0
    drag_anchor = cursor_anchor = scroll_anchor = None
    press_time = last_right_click = scroll_accum = 0.0

    last_time = fps_timer = time.perf_counter()
    fps = frame_count = 0
    margin = args.margin

    status_colors = {
        "point": (0, 220, 0),
        "click": (0, 220, 255),
        "right": (0, 140, 255),
        "scroll": (255, 160, 0),
        "rest": (150, 150, 150),
        "none": (90, 90, 90),
    }

    def release_drag(end_pos=None):
        nonlocal left_down, is_dragging
        adb = get_active_adb(state)
        if is_dragging:
            if adb and drag_anchor and end_pos:
                adb.swipe(drag_anchor[0], drag_anchor[1], end_pos[0], end_pos[1], 300)
            elif not adb:
                pyautogui.mouseUp()
        left_down = is_dragging = False

    print(f"Running in {state['mode'].upper()} mode. Keys: M switch Laptop/Mobile, Q quit, P pause, H hide, V mic, C calibrate")

    try:
        while not state["quit"]:
            while True:
                try:
                    execute_plan(plan_queue.get_nowait(), state)
                except queue.Empty:
                    break

            if state["pending"] and time.time() > state["pend_t"]:
                state["pending"] = None
                state["say"] = "Confirmation timed out."

            if state["paused"]:
                release_drag(state["cursor"])

            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            lm = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            now = time.perf_counter()
            dt = min(now - last_time, 0.1)
            last_time = now

            current_state = "none"
            index_ratio = 9.0
            tracking_active = not state["paused"] and calib["phase"] == 3
            active_adb = get_active_adb(state)
            screen_w, screen_h = state["screen_size"]

            if lm is not None:
                pt = lambda idx: (lm[idx].x * width, lm[idx].y * height)
                dist = lambda i, j: math.dist(pt(i), pt(j))

                palm_size = max(dist(0, 9), 1e-6)
                index_ratio = dist(4, 8) / palm_size
                middle_ratio = dist(4, 12) / palm_size
                pinch_off = pinch_on + pinch_gap

                pinch_left = index_ratio < pinch_on or (left_down and index_ratio < pinch_off)
                pinch_right = (middle_ratio < pinch_on or (right_down and middle_ratio < pinch_off)) and not pinch_left

                is_ext = lambda tip, pip: dist(tip, 0) > dist(pip, 0) * 1.15
                idx_up = is_ext(8, 6) or pinch_left
                mid_up = is_ext(12, 10)
                ring_up = is_ext(16, 14)
                pinky_up = is_ext(20, 18)

                if idx_up and mid_up and not ring_up and not pinky_up and not pinch_left and not pinch_right:
                    raw_pose = "scroll"
                elif idx_up or mid_up or ring_up or pinky_up or pinch_left or pinch_right:
                    raw_pose = "point"
                else:
                    raw_pose = "rest"

                if pinch_left or pinch_right:
                    pose = "point"
                    candidate_frames = 0
                else:
                    candidate_frames = candidate_frames + 1 if raw_pose == candidate_pose else 1
                    candidate_pose = raw_pose
                    if candidate_frames >= (5 if candidate_pose == "scroll" else 3):
                        pose = candidate_pose

                current_state = "click" if pinch_left else ("right" if pinch_right else pose)

                if calib["phase"] == 0:
                    calib.update({"phase": 1, "t0": now, "open": [], "pinch": []})
                elif calib["phase"] in (1, 2):
                    bucket = "open" if calib["phase"] == 1 else "pinch"
                    if now - calib["t0"] > 1.0:
                        calib[bucket].append(index_ratio)
                    if now - calib["t0"] > 2.8:
                        if calib["phase"] == 1:
                            calib["phase"] = 2
                            calib["t0"] = now
                        else:
                            open_med = statistics.median(calib["open"] or [0.8])
                            pinch_med = statistics.median(calib["pinch"] or [0.1])
                            if open_med - pinch_med > 0.25:
                                pinch_on = min(max(pinch_med + (open_med - pinch_med) * 0.35, 0.15), 0.6)
                                pinch_gap = min(max((open_med - pinch_med) * 0.25, 0.1), 0.4)
                                state["say"] = f"Calibrated: click < {pinch_on:.2f}"
                            calib["phase"] = 3

                norm_x = min(max(0.5 + (((lm[8].x - margin) / (1 - 2 * margin)) - 0.5) * args.speed, 0.0), 1.0)
                norm_y = min(max(0.5 + (((lm[8].y - margin) / (1 - 2 * margin)) - 0.5) * args.speed, 0.0), 1.0)
                screen_x = filter_x(norm_x * (screen_w - 1), now)
                screen_y = filter_y(norm_y * (screen_h - 1), now)

                if tracking_active:
                    if pose != "point" and is_dragging:
                        release_drag(state["cursor"])
                    if pose == "point":
                        if pinch_left and not left_down:
                            left_down = True
                            press_time = now
                            drag_anchor = (screen_x, screen_y)
                            cursor_anchor = state["cursor"]
                        elif pinch_left and left_down:
                            if not is_dragging and (now - press_time) > drag_hold_sec:
                                is_dragging = True
                                if not active_adb:
                                    pyautogui.mouseDown()
                            if is_dragging:
                                new_pos = (
                                    cursor_anchor[0] + screen_x - drag_anchor[0],                                    cursor_anchor[1] + screen_y - drag_anchor[1],
                                )
                                state["cursor"] = new_pos
                                if not active_adb:
                                    move_desktop_cursor(*new_pos, True)
                        elif left_down:
                            if is_dragging:
                                if active_adb and drag_anchor:
                                    active_adb.swipe(drag_anchor[0], drag_anchor[1], state["cursor"][0], state["cursor"][1], 300)
                                else:
                                    pyautogui.mouseUp()
                            else:
                                if active_adb:
                                    active_adb.tap(*state["cursor"])
                                else:
                                    pyautogui.click()
                            left_down = is_dragging = False

                        if not left_down and min(index_ratio, middle_ratio) > pinch_off:
                            if math.dist((screen_x, screen_y), state["cursor"]) > 3:
                                state["cursor"] = (screen_x, screen_y)
                                if not active_adb:
                                    move_desktop_cursor(screen_x, screen_y, False)

                        if pinch_right and not right_down and (now - last_right_click) > 0.5:
                            if active_adb:
                                active_adb.long_press(*state["cursor"])
                            else:
                                pyautogui.rightClick()
                            last_right_click = now
                        right_down = pinch_right
                    else:
                        right_down = False
                        if left_down and not is_dragging:
                            left_down = False

                    if pose == "scroll":
                        mid_y = filter_scroll((lm[8].y + lm[12].y) / 2, now)
                        if scroll_anchor is None:
                            scroll_anchor = mid_y
                            scroll_accum = 0.0
                        offset = scroll_anchor - mid_y
                        if abs(offset) > 0.04:
                            scroll_accum += math.copysign(abs(offset) - 0.04, offset) * args.scroll_speed * dt
                        ticks = int(scroll_accum)
                        if ticks:
                            scroll_accum -= ticks
                            if active_adb:
                                distance = min(int(screen_h * 0.45), abs(ticks) * 65)
                                if ticks > 0:
                                    active_adb.swipe(screen_w // 2, int(screen_h * 0.35), screen_w // 2, int(screen_h * 0.35) + distance, 180)
                                else:
                                    active_adb.swipe(screen_w // 2, int(screen_h * 0.65), screen_w // 2, int(screen_h * 0.65) - distance, 180)
                            else:
                                pyautogui.scroll(ticks * SCROLL_MULTIPLIER)
                    else:
                        scroll_anchor = None
                        scroll_accum = 0.0

                if show_video:
                    tracker.draw_skeleton(frame, lm)
                    tip_px = (int(lm[8].x * width), int(lm[8].y * height))
                    cv2.circle(frame, tip_px, 11, status_colors.get(current_state, status_colors["point"]), 3)
            else:
                release_drag(state["cursor"])
                right_down = False
                pose = "none"
                scroll_anchor = None
                scroll_accum = 0.0
                if calib["phase"] in (1, 2):
                    calib["phase"] = 0

            frame_count += 1
            if now - fps_timer >= 1.0:
                fps = frame_count
                frame_count = 0
                fps_timer = now

            mic_label = "mic OFF" if not state["listen"] else (f"mic ({args.accent.upper()})" if state["voice"] else "voice off")
            target_label = state["mode"].upper()
            mode_label = "PAUSED" if state["paused"] else current_state.upper()

            hud_lines = [
                f"[{target_label}] {mode_label} | {mic_label} | {fps}fps",
                f"heard: {state['heard'][-48:]}",
                state["say"][:60],
            ]

            calib_prompts = [
                "Show your hand to the camera",
                "Hold your hand up, relaxed",
                "Now pinch thumb and index, hold it",
                "",
            ]
            active_prompt = calib_prompts[calib["phase"]]
            if active_prompt:
                hud_lines[2] = active_prompt

            if show_video:
                if active_prompt:
                    cv2.putText(frame, active_prompt, (30, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 3)

                cv2.putText(frame, current_state.upper(), (width - 150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_colors.get(current_state, status_colors["point"]), 2)
                cv2.rectangle(frame, (int(margin * width), int(margin * height)), (int((1 - margin) * width), int((1 - margin) * height)), (80, 200, 190), 1)
                cv2.putText(
                    frame,
                    "M: switch laptop/mobile | pinch: click/tap | hold: drag/swipe | 2 fingers: scroll",
                    (6, 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.37,
                    (255, 255, 255),
                    1,
                )

                bar_max = pinch_on + pinch_gap + 0.5
                cv2.rectangle(frame, (6, 24), (166, 38), (60, 60, 60), 1)
                fill_width = int(158 * min(index_ratio / bar_max, 1.0))
                bar_color = (0, 220, 255) if index_ratio < pinch_on else (110, 110, 110)
                cv2.rectangle(frame, (7, 25), (7 + fill_width, 37), bar_color, -1)

                thresh_x = 7 + int(158 * pinch_on / bar_max)
                cv2.line(frame, (thresh_x, 22), (thresh_x, 40), (0, 0, 255), 2)
                cv2.putText(frame, f"pinch {index_ratio:.2f} (click below {pinch_on:.2f})", (172, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                for i, line in enumerate(hud_lines):
                    cv2.putText(frame, line, (8, height - 60 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
                display_frame = frame
            else:
                display_frame = frame[:90, :480] * 0
                for i, line in enumerate(hud_lines):
                    cv2.putText(display_frame, line, (8, 22 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1)

            cv2.imshow("Skyhand (M switch device, Q quit, P pause, H hide, V mic)", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                execute_step({"action": "switch_device", "target": "toggle"}, state)
            elif key == ord("p"):
                state["paused"] = not state["paused"]
            elif key == ord("h"):
                show_video = not show_video
            elif key == ord("v"):
                state["listen"] = not state["listen"]
            elif key == ord("c"):
                calib = {"phase": 0, "t0": 0.0, "open": [], "pinch": []}
            elif key == ord("]"):
                pinch_on = min(pinch_on + 0.03, 0.7)
            elif key == ord("["):
                pinch_on = max(pinch_on - 0.03, 0.15)
            elif key == ord("="):
                filter_x.min_cutoff = filter_y.min_cutoff = min(filter_x.min_cutoff + 0.3, 4.0)
            elif key == ord("-"):
                filter_x.min_cutoff = filter_y.min_cutoff = max(filter_x.min_cutoff - 0.3, 0.3)
            elif key in (ord("y"), ord("n")):
                action = "confirm" if key == ord("y") else "cancel"
                plan_queue.put({"say": "", "actions": [{"action": action}]})

    finally:
        state["quit"] = True
        release_drag(state["cursor"])
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        print("Bye.")


if __name__ == "__main__":
    main()