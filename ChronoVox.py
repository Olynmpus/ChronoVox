import json
import os
import queue
import time
import av
import streamlit as st
from streamlit_webrtc import AudioProcessorBase, WebRtcMode, webrtc_streamer
import vosk

# ---- CONFIG ----
MODEL_PATH = "./Voice2Text"
DEFAULT_SAVE_FOLDER = "Transcriptions"


# ---- CACHE MODEL ----
# Caching prevents reloading the heavy model on every UI refresh
@st.cache_resource
def load_vosk_model(path):
    if not os.path.exists(path):
        return None
    return vosk.Model(path)


asr_model = load_vosk_model(MODEL_PATH)

if asr_model is None:
    st.error(
        "Vosk model not found! Ensure it's uploaded to your GitHub repository."
    )
    st.stop()

# ---- STREAMLIT UI ----
st.title("🗣️ Meeting Speech Recorder")
st.write(
    "This app records speech and transcribes it using Vosk. Your transcription"
    " is saved instantly."
)

user_name = st.text_input("Enter Your Name (Unique ID):", max_chars=50).strip()
save_folder = st.text_input(
    "Enter folder name to save transcriptions (leave blank for default):", ""
).strip()

if not save_folder:
    save_folder = DEFAULT_SAVE_FOLDER

# ---- AUDIO PROCESSOR (Runs in Background Thread) ----
class SpeechRecognitionProcessor(AudioProcessorBase):

    def __init__(self):
        self.text_queue = (
            queue.Queue()
        )  # Thread-safe mailbox for transcribed text
        self.rec = vosk.KaldiRecognizer(asr_model, 16000)
        self.output_file = None
        self.user_name = ""

    def recv(self, frame: av.AudioFrame):
        # Resample audio to 16kHz mono to guarantee compatibility with Vosk
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        resampled_frames = resampler.resample(frame)

        for resampled_frame in resampled_frames:
            audio_data = resampled_frame.to_ndarray().tobytes()

            if self.rec.AcceptWaveform(audio_data):
                result = json.loads(self.rec.Result())
                text = result.get("text", "")

                if text:
                    formatted_line = f"{self.user_name}: {text}"
                    # Send text to the main UI thread
                    self.text_queue.put(formatted_line)

                    # Save to file directly from background thread
                    if self.output_file:
                        with open(self.output_file, "a", encoding="utf-8") as f:
                            f.write(formatted_line + "\n")

        return frame


# ---- START STREAMING & LIVE UI ----
if user_name:
    os.makedirs(save_folder, exist_ok=True)
    output_file_path = os.path.join(
        save_folder, f"{user_name.replace(' ', '_')}_transcription.txt"
    )

    # Start the WebRTC audio stream
    webrtc_ctx = webrtc_streamer(
        key="speech-to-text",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=SpeechRecognitionProcessor,
        media_stream_constraints={"video": False, "audio": True},
    )

    # Pass user info safely into the processor once it initializes
    if webrtc_ctx.audio_processor:
        webrtc_ctx.audio_processor.output_file = output_file_path
        webrtc_ctx.audio_processor.user_name = user_name

    # Create an empty container on the webpage for live updates
    st.subheader("Live Transcription")
    transcript_placeholder = st.empty()

    if "full_transcript" not in st.session_state:
        st.session_state.full_transcript = []

    # Polling loop: Check the queue while the microphone is active
    while webrtc_ctx.state.playing:
        if webrtc_ctx.audio_processor:
            try:
                # Grab new text without freezing the app
                new_line = webrtc_ctx.audio_processor.text_queue.get(
                    timeout=0.5
                )
                st.session_state.full_transcript.append(new_line)
            except queue.Empty:
                pass

        # Update the webpage with all captured lines
        transcript_placeholder.text_area(
            label="Transcript Output",
            value="\n".join(st.session_state.full_transcript),
            height=300,
            disabled=True,
        )
        time.sleep(0.1)
else:
    st.warning("⚠️ Please enter your name before starting the recording!")
