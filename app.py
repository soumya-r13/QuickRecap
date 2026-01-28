import streamlit as st
import mlx.core as mx
import mlx_whisper
from mlx_lm import load, generate
import tempfile
import os
import time
import warnings

warnings.filterwarnings("ignore", message=".*mx.metal.device_info is deprecated.*")

st.set_page_config(
    page_title="QuickRecap | On-Device AI",
    page_icon="logo-quickrecap.png",
    layout="centered"
)
@st.cache_resource(show_spinner="Loading Models into Unified Memory...")
def load_models():
    print("Loading models (this happens only once btw :))")
    llm_model, llm_tokenizer = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    return llm_model, llm_tokenizer

llm_model, llm_tokenizer = load_models()

def transcribe_audio(audio_path):
    start = time.time()
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo="mlx-community/whisper-small-mlx")
    return result["text"], time.time() - start

def generate_summary(text):
    word_count = len(text.split())
    # Smart Context Heuristics
    if word_count < 1000:
        mode = "Concise"
        sys_msg = "You are a precise assistant. Extract only the distinct key points from the text as a clean list."
        tokens = 250
    elif word_count < 4000:
        mode = "Detailed"
        sys_msg = "You are a professional analyst. Write a brief Executive Summary followed by Key Takeaways."
        tokens = 500
    else:
        mode = "Comprehensive"
        sys_msg = "You are a project manager. Generate a report: 1. Exec Summary, 2. Key Discussion Points, 3. Action Items."
        tokens = 800

    prompt = f"""
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    {sys_msg}
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    {text}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    
    start = time.time()
    response = generate(llm_model, llm_tokenizer, prompt=prompt, verbose=False, max_tokens=tokens)
    return response, time.time() - start, mode

# UI LAYOUT
col1, col2 = st.columns([1, 6])
with col1:
    st.image("logo-quickrecap.png", width=85) 

with col2:
    st.title("QuickRecap")

st.markdown("### On-Device Meeting Summarizer (Apple Silicon)")
st.info("Privacy Note: All processing happens locally on your Mac. No audio leaves this device!")
uploaded_file = st.file_uploader("Drop your meeting recording here", type=["m4a", "wav", "mp3"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    st.audio(uploaded_file, format='audio/audio')

    if st.button("Transcribe & Summarize", type="primary"):
        try:
            with st.spinner("Transcribing audio...(please wait a moment)"):
                transcript, t_time = transcribe_audio(tmp_path)
            st.success(f"Transcription Complete ({t_time:.2f}s)")
            with st.expander("See Raw Transcript"):
                st.write(transcript)

            with st.spinner("Analyzing context & generating summary..."):
                summary, s_time, mode = generate_summary(transcript)
            
            st.success(f"Summary Complete ({s_time:.2f}s)")
            st.subheader("Meeting Notes")
            st.caption(f"Mode: {mode}")
            st.markdown(summary)
            
            os.unlink(tmp_path)

        except Exception as e:
            st.error(f"An error occurred: {e}")