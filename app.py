# Lab 4 - YouTube Video Summarizer (Streamlit UI)
# Matches the Tips Hindawi Lab 4 / Final Lecture pattern:
# Local Streamlit app -> POST /generate -> Kaggle FastAPI + ngrok endpoint

import re
import requests
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from common URL formats."""
    patterns = [
        r"(?:v=)([0-9A-Za-z_-]{11})",
        r"(?:youtu\.be/)([0-9A-Za-z_-]{11})",
        r"(?:embed/)([0-9A-Za-z_-]{11})",
        r"(?:shorts/)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    return None


def fetch_transcript(video_id: str) -> str:
    """Fetch and join YouTube transcript text locally (avoids cloud IP blocks)."""
    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id)
    return " ".join(snippet.text for snippet in fetched)


def call_kaggle_endpoint(api_url: str, api_key: str, prompt: str, max_length: int) -> str:
    """Send prompt to the Kaggle FastAPI + ngrok /generate endpoint."""
    url = api_url.strip().rstrip("/")
    if not url.endswith("/generate"):
        url = f"{url}/generate"

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": prompt,
        "max_length": max_length,
    }

    res = requests.post(url, headers=headers, json=payload, timeout=180)
    if res.status_code == 401:
        raise PermissionError("401 Unauthorized: API Key does not match Kaggle notebook.")
    res.raise_for_status()
    return res.json().get("response", "")


# --- Streamlit Page Setup ---
st.set_page_config(page_title="Lab 4 - YouTube Summarizer", page_icon="🎥")
st.title("🎥 YouTube Video Summarizer")
st.caption("Tips Hindawi Internship · Lab 4 (Streamlit + FastAPI + ngrok)")

# --- Sidebar: Connection Settings (same pattern as the lecture demo) ---
with st.sidebar:
    st.header("API Settings")
    api_url = st.text_input(
        "ngrok Endpoint URL",
        value="https://finch-awhile-washday.ngrok-free.dev/generate",
        placeholder="https://xxxx-xx-xx.ngrok-free.dev/generate",
    )
    api_key = st.text_input(
        "API Key (Bearer Token)",
        value="my-secret-lab4-key",
        type="password",
        placeholder="Enter the key set in Kaggle",
    )
    max_length = st.slider("Max Output Length", min_value=50, max_value=600, value=300, step=25)

# --- Main Input ---
youtube_url = st.text_input(
    "YouTube Video URL",
    placeholder="https://www.youtube.com/watch?v=...",
)

if youtube_url:
    vid_id = extract_video_id(youtube_url)
    if vid_id:
        st.image(f"https://img.youtube.com/vi/{vid_id}/hqdefault.jpg", width=400)
    else:
        st.warning("Could not extract a valid YouTube video ID from that link.")

if st.button("Summarize Video", type="primary"):
    if not api_url or not api_key:
        st.error("Please enter your ngrok Endpoint URL and API Key in the sidebar.")
        st.stop()

    video_id = extract_video_id(youtube_url)
    if not video_id:
        st.error("Please enter a valid YouTube URL.")
        st.stop()

    try:
        with st.spinner("Fetching transcript from YouTube..."):
            transcript = fetch_transcript(video_id)

        # BART-large-cnn is a pure summarization model, so send raw transcript text
        max_chars = 4000
        trimmed_transcript = transcript[:max_chars]

        with st.spinner("Sending transcript to Kaggle model and generating summary..."):
            summary = call_kaggle_endpoint(api_url, api_key, trimmed_transcript, max_length)

        st.subheader("Summary")
        st.write(summary)

        with st.expander("View Transcript Snippet"):
            st.text(trimmed_transcript[:1500] + ("..." if len(trimmed_transcript) > 1500 else ""))

    except PermissionError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Error: {e}")
