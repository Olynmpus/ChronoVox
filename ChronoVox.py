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
        self.text_queue = queue.Queue()
        self.rec = vosk.KaldiRecognizer(asr_model, 16000)
        self.output_file = None
        self.user_name = ""

    def recv(self, frame: av.AudioFrame):
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        resampled_frames = resampler.resample(frame)

        for resampled_frame in resampled_frames:
            audio_data = resampled_frame.to_ndarray().tobytes()

            if self.rec.AcceptWaveform(audio_data):
                result = json.loads(self.rec.Result())
                text = result.get("text", "")

                if text:
                    formatted_line = f"{self.user_name}: {text}"
                    self.text_queue.put(formatted_line)

                    if self.output_file:
                        with open(self.output_file, "a", encoding="utf-8") as f:
                            f.write(formatted_line + "\n")

        return frame


# ---- START STREAMING & LIVE UI ----
if user_name:
    os.makedirs(save_folder, exist_ok=True)
    file_name = f"{user_name.replace(' ', '_')}_transcription.txt"
    output_file_path = os.path.join(save_folder, file_name)

    webrtc_ctx = webrtc_streamer(
        key="speech-to-text",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=SpeechRecognitionProcessor,
        media_stream_constraints={"video": False, "audio": True},
    )

    if webrtc_ctx.audio_processor:
        webrtc_ctx.audio_processor.output_file = output_file_path
        webrtc_ctx.audio_processor.user_name = user_name

    st.subheader("Live Transcription")
    transcript_placeholder = st.empty()

    if "full_transcript" not in st.session_state:
        st.session_state.full_transcript = []

    # Render initial text area (keeps previous text visible when stopped)
    transcript_text = "\n".join(st.session_state.full_transcript)
    transcript_placeholder.text_area(
        label="Transcript Output",
        value=transcript_text,
        height=300,
        disabled=True,
    )

    # Action buttons row (Download & Clear)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.download_button(
            label="📥 Download Transcript (.txt)",
            data=transcript_text,
            file_name=file_name,
            mime="text/plain",
            disabled=len(st.session_state.full_transcript) == 0,
        )
    with col2:
        if st.button(
            "🗑️ Clear Transcript",
            disabled=len(st.session_state.full_transcript) == 0,
        ):
            st.session_state.full_transcript = []
            st.rerun()

    # Polling loop while recording is active
    while webrtc_ctx.state.playing:
        if webrtc_ctx.audio_processor:
            try:
                new_line = webrtc_ctx.audio_processor.text_queue.get(
                    timeout=0.5
                )
                st.session_state.full_transcript.append(new_line)

                # Update text area only when new text arrives
                transcript_placeholder.text_area(
                    label="Transcript Output",
                    value="\n".join(st.session_state.full_transcript),
                    height=300,
                    disabled=True,
                )
            except queue.Empty:
                pass

        time.sleep(0.1)
else:
    st.warning("⚠️ Please enter your name before starting the recording!")
