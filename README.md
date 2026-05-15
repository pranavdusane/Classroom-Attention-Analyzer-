# Classroom Attention Analyzer 🎓👁️

An end-to-end, Full-Stack Artificial Intelligence platform designed to monitor and analyze student engagement in real-time. Built with a **Deep Learning Ensemble** and a custom web dashboard, this tool processes live webcam feeds and uploaded lecture videos to provide educators with actionable spatial and behavioral analytics.

---

## 🌟 Key Features

- **Multi-Model AI Ensemble**:
  - **MediaPipe**: Extracts 3D facial geometry for Head Pose Estimation (Pitch/Yaw tracking) and Eye Aspect Ratio (EAR) for sleep/fatigue detection.
  - **YOLOv8**: Real-time object detection to flag distracted students using smartphones.
  - **OpenCV DNN (ResNet SSD)**: Deep-learning safety net to detect tiny, blurry, and occluded faces in the back rows of crowded classrooms.
  - **OpenAI Whisper**: Transcribes lecture audio and correlates attention spikes/drops to the exact phrases spoken by the teacher (Audio-Attention Fusion).
- **Spatial Heatmaps**: Divides the classroom into a dynamic grid to show exactly *where* the most distracted students sit.
- **Real-Time Web Dashboard**: A vanilla HTML/JS/CSS frontend with dynamic `Chart.js` graphs, live metrics, and WebSocket streaming.
- **Enterprise Reporting**: One-click exports of engagement data to **CSV** and **PDF** reports.

---

## 🛠️ Tech Stack

- **Backend**: Python, FastAPI, WebSockets, Uvicorn
- **Frontend**: HTML5, Vanilla JavaScript, CSS3 (Glassmorphism design), Chart.js
- **Machine Learning**: OpenCV, MediaPipe, Ultralytics YOLOv8, OpenAI Whisper
- **Deployment**: Docker, Heroku/Render `Procfile`

---

## 🚀 How to Run Locally

### 1. Prerequisites
- Python 3.10+
- A webcam (for real-time streaming)

### 2. Installation
Clone the repository and run the startup script. The script will automatically create a virtual environment, install the heavy AI models, and start the FastAPI server.

**For Windows:**
Simply double-click the `run.bat` file in the root directory.

**Manual Setup (Linux/Mac):**
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate

# Install requirements
pip install -r backend/requirements.txt

# Download AI Models
cd backend
python download_dnn.py
python download_pose.py

# Run the server
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 3. Usage
Once the server is running, open your browser and navigate to:
`http://localhost:8000`

- Click **Use Webcam** for real-time tracking.
- Click **Upload Video** to process recorded lectures and unlock the **Post-Video Analytics Dashboard**.

---

## 🧠 System Architecture & Optimizations

This project processes multiple heavy neural networks simultaneously. To prevent memory exhaustion and ensure high FPS:
- **Singleton Pattern**: Heavy models (YOLO, DNN) are loaded globally into memory exactly once at server startup.
- **Intelligent Frame Dropping**: The AI intelligently down-samples video processing to ~10 FPS while seamlessly extrapolating bounding boxes for smooth 30 FPS playback.
- **Dynamic Resolution Scaling**: Caps video processing at 720p to drastically reduce pixel calculations without sacrificing the DNN's ability to detect background faces.

---

## 📄 License
This project is for educational and portfolio purposes. Feel free to fork and modify!
