import streamlit as st
import cv2
import tempfile
import time
import pandas as pd
import numpy as np
import os
from analyzer import AttentionAnalyzer

st.set_page_config(page_title="Classroom Attention Analyzer", layout="wide")

st.title("👨‍🏫 Classroom Attention Analyzer")
st.markdown("Analyze student attention in real-time using computer vision and head pose estimation.")

# --- Sidebar Configuration ---
st.sidebar.header("Settings")
input_source = st.sidebar.radio("Select Video Source", ("Webcam", "Upload Video"))

st.sidebar.markdown("---")
st.sidebar.subheader("Attention Thresholds")
pitch_thresh = st.sidebar.slider(
    "Pitch Threshold (Up/Down)", 10, 50, 30,
    help="Maximum allowed head tilt up or down (degrees)."
)
yaw_thresh = st.sidebar.slider(
    "Yaw Threshold (Left/Right)", 10, 50, 30,
    help="Maximum allowed head rotation left or right (degrees)."
)

# Cache the analyzer so it is not re-created on every Streamlit rerun
@st.cache_resource
def get_analyzer(pitch, yaw):
    return AttentionAnalyzer(pitch_threshold=pitch, yaw_threshold=yaw)

analyzer = get_analyzer(pitch_thresh, yaw_thresh)

# --- Layout Setup ---
col1, col2 = st.columns([2, 1])

with col1:
    stframe = st.empty()

with col2:
    st.markdown("### Real-time Metrics")
    score_metric = st.empty()
    student_metric = st.empty()
    alert_placeholder = st.empty()

    st.markdown("### Attention Over Time")
    chart_placeholder = st.empty()

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame({"Frame": pd.Series(dtype="int"), "Score": pd.Series(dtype="float")})
if "frame_count" not in st.session_state:
    st.session_state.frame_count = 0


def update_ui(frame, score, total, attentive):
    """Push one frame + its metrics to the Streamlit placeholders."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    stframe.image(frame_rgb, channels="RGB", use_container_width=True)

    # Metrics
    score_metric.metric("Overall Attention Score", f"{score:.1f}%")
    distracted = total - attentive
    student_metric.metric(
        "Students",
        f"Total: {total}  |  Attentive: {attentive}  |  Distracted: {distracted}",
    )

    # Alert when attention drops below 50%
    if total > 0 and score < 50:
        alert_placeholder.warning(f"⚠️ Attention is low! Only {score:.0f}% of students are attentive.")
    else:
        alert_placeholder.empty()

    # Append to history
    st.session_state.frame_count += 1
    new_row = pd.DataFrame(
        {"Frame": [st.session_state.frame_count], "Score": [score]}
    )
    st.session_state.history = pd.concat(
        [st.session_state.history, new_row], ignore_index=True
    )

    # Keep only the last 200 data-points
    if len(st.session_state.history) > 200:
        st.session_state.history = st.session_state.history.tail(200).reset_index(drop=True)

    chart_placeholder.line_chart(st.session_state.history.set_index("Frame"))


def run_video_loop(cap, stop_key="stop_analysis"):
    """Read frames from *cap* until the video ends or the user clicks Stop."""
    # Reset chart
    st.session_state.history = pd.DataFrame({"Frame": pd.Series(dtype="int"), "Score": pd.Series(dtype="float")})
    st.session_state.frame_count = 0

    frame_skip = 2  # Process every Nth frame for performance
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        count += 1
        if count % frame_skip != 0:
            continue

        processed_frame, score, total, attentive = analyzer.process_frame(frame)
        update_ui(processed_frame, score, total, attentive)

    cap.release()


# ------------------------------------------------------------------ #
#  Main Logic
# ------------------------------------------------------------------ #
if input_source == "Webcam":
    st.sidebar.markdown("---")
    run = st.sidebar.checkbox("Start Webcam Analysis")

    if run:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Failed to open webcam. Make sure it is connected and not used by another app.")
        else:
            run_video_loop(cap)

elif input_source == "Upload Video":
    uploaded_file = st.sidebar.file_uploader(
        "Upload a classroom video", type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file is not None:
        # Write to a temp file so OpenCV can seek through it
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        tfile.close()

        st.sidebar.markdown("---")
        run_video = st.sidebar.button("▶️ Analyze Video")

        if run_video:
            cap = cv2.VideoCapture(tfile.name)
            if not cap.isOpened():
                st.error("❌ Could not open the uploaded video file.")
            else:
                run_video_loop(cap)

            # Clean up temp file
            try:
                os.remove(tfile.name)
            except OSError:
                pass
