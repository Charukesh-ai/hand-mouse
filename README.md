# SkyHand

SkyHand is a lightweight desktop and voice assistant written in Python (`skyhand.py`). Inspired by real-time AI co-pilots, it listens for natural English voice commands, tracks hand gestures via webcam, and uses the Gemini API to navigate apps, open settings, and control your screen.

---

## Features

* **Offline-First Voice Recognition:** Uses `vosk` and `sounddevice` for fast local speech capture before routing complex intents to Gemini.
* **Hand & Gesture Tracking:** Uses OpenCV (`cv2`) and MediaPipe for camera-based hand tracking and pointer/scroll control.
* **AI Command Parsing:** Connects to the Google Gemini API (`google-genai`) to interpret natural language requests and trigger desktop actions.
* **Cross-Platform Ready:** Built in Python to run on Windows laptops with support for local device switching and adjustable scroll speeds.

---

## Prerequisites

* **Python:** Python 3.10 or 3.11 (recommended for `mediapipe` and `vosk` wheel compatibility on Windows)
* **Hardware:** Working microphone and webcam
* **API Key:** A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)
* **Vosk Model:** A downloaded Vosk English speech model folder (e.g., `vosk-model-small-en-us-0.15`) placed in your project directory

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/skyhand.git](https://github.com/your-username/skyhand.git)
   cd skyhand
