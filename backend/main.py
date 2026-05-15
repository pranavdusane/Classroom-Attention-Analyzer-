import os
import cv2
import base64
import numpy as np
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import tempfile
import json
import asyncio

import traceback

from analyzer import AttentionAnalyzer

# Global model cache to prevent reloading every request (saves memory/time)
WHISPER_MODEL = None
YOLO_MODEL = None

app = FastAPI(title="Classroom Attention API")

# Allow CORS for the Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Output directory for processed videos
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.post("/api/upload-video")
async def upload_video(
    file: UploadFile = File(...),
    pitch_thresh: int = Form(30),
    yaw_thresh: int = Form(30),
    pitch_offset: float = Form(0.0),
    yaw_offset: float = Form(0.0),
    confidence: float = Form(0.2),
    grace_period: int = Form(5)
):
    try:
        # Save uploaded file
        fd, temp_path = tempfile.mkstemp(suffix=".mp4")
        with os.fdopen(fd, 'wb') as f:
            f.write(await file.read())

        analyzer = AttentionAnalyzer(
            pitch_threshold=pitch_thresh,
            yaw_threshold=yaw_thresh,
            pitch_offset=pitch_offset,
            yaw_offset=yaw_offset,
            min_detection_confidence=confidence,
            grace_period_frames=grace_period,
            is_video_mode=True
        )

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            return {"error": "Failed to open video"}

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        max_width = 1280
        if width > max_width:
            ratio = max_width / width
            width = max_width
            height = int(height * ratio)

        output_filename = f"processed_{file.filename}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        history = []
        frame_count = 0
        frame_time_ms = int(1000 / fps) if fps > 0 else 33
        
        # Optimize processing speed by running AI on ~10 fps
        target_fps = 10.0
        frame_skip = max(1, int(fps / target_fps))
        last_processed_frame = None
        last_metrics = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame.shape[1] > max_width:
                frame = cv2.resize(frame, (width, height))
            timestamp_ms = frame_count * frame_time_ms
            
            try:
                # Intelligent Frame Dropping
                if frame_count % frame_skip == 0 or last_processed_frame is None:
                    processed_frame, metrics = analyzer.process_frame(frame, timestamp_ms)
                    last_processed_frame = processed_frame
                    last_metrics = metrics
                else:
                    # Reuse previous metrics to skip heavy AI calculations
                    processed_frame = last_processed_frame
                    metrics = last_metrics

                out.write(processed_frame)
                
                # Only record history for processed frames to keep the JSON payload small
                if frame_count % frame_skip == 0:
                    history.append({
                        "frame": frame_count,
                        "score": metrics["score"],
                        "total": metrics["total"],
                        "attentive": metrics["attentive"],
                        "heatmap": metrics["heatmap"],
                        "phones": metrics.get("phones", 0),
                        "questions": metrics.get("questions", 0)
                    })
            except Exception as fe:
                print(f"Frame Error: {fe}")
            frame_count += 1

        cap.release()
        out.release()
        
        transcript = []
        try:
            global WHISPER_MODEL
            import whisper
            from moviepy.editor import VideoFileClip
            print("Extracting Audio...")
            clip = VideoFileClip(temp_path)
            if clip.audio is not None:
                audio_path = os.path.join(OUTPUT_DIR, f"audio_{os.path.basename(temp_path)}.wav")
                clip.audio.write_audiofile(audio_path, logger=None)
                if WHISPER_MODEL is None:
                    WHISPER_MODEL = whisper.load_model("base")
                w_res = WHISPER_MODEL.transcribe(audio_path, fp16=False)
                for seg in w_res.get("segments", []):
                    transcript.append({"start": seg["start"], "end": seg["end"], "text": seg["text"].strip()})
                os.remove(audio_path)
        except Exception as we:
            print(f"Whisper Error: \n{traceback.format_exc()}")

        os.remove(temp_path)
        return {"video_url": f"/api/video/{output_filename}", "history": history, "fps": fps, "transcript": transcript}
    except Exception as e:
        error_msg = traceback.format_exc()
        print(f"Critical Video Processing Error: \n{error_msg}")
        return {"error": str(e), "traceback": error_msg}


@app.get("/api/video/{filename}")
async def get_video(filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(path):
        return FileResponse(path, media_type="video/mp4")
    return {"error": "File not found"}

@app.websocket("/ws/webcam")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    analyzer = AttentionAnalyzer()

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            if message.get("type") == "settings":
                s = message.get("settings", {})
                analyzer = AttentionAnalyzer(
                    pitch_threshold=int(s.get("pitch_thresh", 30)),
                    yaw_threshold=int(s.get("yaw_thresh", 30)),
                    pitch_offset=float(s.get("pitch_offset", 0.0)),
                    yaw_offset=float(s.get("yaw_offset", 0.0)),
                    min_detection_confidence=float(s.get("confidence", 0.5)),
                    grace_period_frames=int(s.get("grace_period", 5))
                )
                continue

            elif message.get("type") == "frame":
                b64_img = message.get("image")
                if b64_img:
                    header, encoded = b64_img.split(",", 1)
                    nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                    # Scale down for faster webcam processing if needed, but original preserves MediaPipe accuracy
                    # Optionally resize to e.g., 640x480 if performance is slow

                    processed_frame, metrics = analyzer.process_frame(frame)

                    # Compress heavily for websocket (e.g. quality=60) to keep latency low
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
                    _, buffer = cv2.imencode('.jpg', processed_frame, encode_param)
                    processed_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

                    await websocket.send_text(json.dumps({
                        "image": processed_b64,
                        "score": metrics["score"],
                        "total": metrics["total"],
                        "attentive": metrics["attentive"],
                        "heatmap": metrics["heatmap"],
                        "phones": metrics.get("phones", 0),
                        "questions": metrics.get("questions", 0)
                    }))
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error: {e}")

# Mount frontend at the end so it doesn't override /api or /ws routes
app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")
