# 🗣️ Meeting Speech Recorder

A real-time, offline speech-to-text web application built with **Streamlit**, **WebRTC**, and **Vosk**. Capture live audio directly from your browser's microphone, view live transcriptions on screen, and export the results as a `.txt` file.

## ✨ Features

* **Offline Speech Recognition:** Uses Vosk for fast, private, local transcription without relying on paid cloud APIs.
* **Live Browser Streaming:** Captures microphone input smoothly via `streamlit-webrtc` with automatic 16kHz mono audio resampling.
* **Real-Time UI Updates:** Displays transcribed text on the webpage as you speak.
* **Instant Saving & Export:** Automatically appends transcriptions to a local `.txt` file and provides a one-click browser download button.

## 📁 Project Structure

```text
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── Voice2Text/             # Vosk acoustic model directory (Required)
└── Transcriptions/         # Auto-generated folder for saved text files
```

## 🚀 Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com
cd your-repo-name
```

### 2. Install dependencies
Make sure you have Python 3.8+ installed, then run:
```bash
pip install streamlit streamlit-webrtc vosk av
```

### 3. Download the Vosk Model
1. Download a lightweight model (e.g., `vosk-model-small-en-us-0.15`) from the [Vosk Models page](https://alphacephei.com).
2. Extract the zip file.
3. Rename the extracted folder to `Voice2Text` and place it in the root directory of this project.

## 💻 How to Run

Start the Streamlit server from your terminal:
```bash
streamlit run app.py
```

1. Open the local URL shown in your terminal (usually `http://localhost:8501`).
2. Enter your **Name / Unique ID** (and an optional custom folder name).
3. Click **START** on the audio widget and grant microphone permissions in your browser.
4. Speak into your microphone—your text will appear live and save automatically.
5. Click **STOP** when finished, then use the **Download Transcript** button to save a copy.

## 🛠️ Troubleshooting

* **"Vosk model not found!" error:** Ensure the extracted Vosk model folder is named exactly `Voice2Text` (not `vosk-model-small-en-us-0.15`) and sits in the same folder as your Python script.
* **Microphone not working on remote servers:** WebRTC requires HTTPS when hosted online. Localhost works over HTTP, while cloud deployments need SSL and a STUN/TURN server configuration.
