# Classroom Attention Analyzer — Final Project Report

## 1. Project Overview

The **Classroom Attention Analyzer** is an end-to-end, full-stack computer vision application designed to monitor student engagement in real-time. It processes video feeds (via live webcam or video file uploads) to detect faces, track head poses, and monitor eye states (sleeping/blinking). 

Students are classified as **Attentive** or **Distracted** using an advanced rule-based heuristic combined with temporal memory tracking. The results are displayed on a beautiful, modern Analytics Dashboard.

---

## 2. Architecture & Tech Stack

The project transitioned from a basic local script into a fully deployable **Web Application**:

| Component | Technology | Description |
|-----------|------------|-------------|
| **Frontend UI** | HTML5, CSS3, Vanilla JS | A sleek, glassmorphism dashboard with dark-mode defaults. |
| **Data Visualization**| Chart.js | Renders dynamic line charts for timelines and doughnut charts for summary reports. |
| **Backend API** | FastAPI (Python) | High-performance async server handling REST endpoints and WebSockets. |
| **Real-time Video** | WebSockets | Streams base64-encoded webcam frames to the backend with ultra-low latency. |
| **Computer Vision** | OpenCV | Handles video reading, resizing, frame drawing, and encoding (H.264/avc1). |
| **Machine Learning**| MediaPipe FaceLandmarker | Executes BlazeFace and Face Mesh regression for 478 3D landmarks. |

---

## 3. Computer Vision & Machine Learning Pipeline

### 3.1 MediaPipe FaceLandmarker
The core ML engine is Google's **MediaPipe FaceLandmarker** (`face_landmarker.task`), which operates via a two-stage Neural Network pipeline:
1. **BlazeFace SSD**: A lightweight convolutional neural network that detects face bounding boxes.
2. **Face Mesh Regression CNN**: Predicts 478 3D facial landmarks and outputs a 4x4 facial transformation matrix.

### 3.2 Head Pose Tracking (Pitch, Yaw, Roll)
The 4x4 transformation matrix is mathematically decomposed into Euler angles (Pitch, Yaw, Roll). 
- If the Pitch (up/down) or Yaw (left/right) exceeds the dynamically configurable thresholds (e.g., 30°), the student is flagged as looking away.
- **Camera Calibration**: The system allows for `pitch_offset` and `yaw_offset` to calibrate cameras mounted high on walls or at sharp angles.

### 3.3 Eye Tracking (EAR)
The system extracts specific Iris and Eyelid landmarks to calculate the **Eye Aspect Ratio (EAR)**. 
- `EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)`
- If the EAR drops below the threshold (`0.20`), the system detects that the student's eyes are closed (e.g., sleeping or looking heavily down at a phone) and flags them as Distracted, even if their head is facing forward.

### 3.4 Temporal Memory Tracking
To prevent "flickering" (where a student is momentarily lost or looks away for a split second):
- **Grace Period**: A student must be looking away for several consecutive frames to be marked distracted.
- **Lost Face Memory**: If a student looks so far down that the AI loses their facial landmarks entirely, the system *remembers* their last known location and assumes they are still distracted for a set duration, rather than ignoring them.

---

## 4. Analytics Dashboard Features

The web frontend acts as a comprehensive analytics suite:

### 4.1 Live Dashboard
- **Webcam Integration**: Streams webcam feed to the backend and displays the AI-annotated video back to the user in real-time.
- **Dynamic Status Badges**: Evaluates the overall classroom score and updates a live badge (e.g., "Highly Engaged 🟢", "Losing Focus 🟡", "Distracted 🔴") along with actionable text insights.

### 4.2 Post-Video Analytics Report
When a pre-recorded `.mp4` video is uploaded, it is processed rapidly (utilizing intelligent frame resizing) and generates a detailed report:
- **Peak & Lowest Engagement**: Identifies the exact frames where attention spiked or collapsed.
- **Doughnut Chart**: Visualizes the total ratio of attentive vs. distracted time across the entire video.
- **Automated Insights**: Generates AI-like text summaries (e.g., *"Peak attention occurred near frame 150. Analyze what you were teaching then."*).
- **Data Export**: Allows educators to download the frame-by-frame data as a CSV file for Microsoft Excel.

---

## 5. Deployment Readiness

The project is fully containerized and ready for cloud deployment:
- **`Dockerfile`**: Configured to install system-level OpenGL libraries (`libgl1-mesa-glx`) required by OpenCV, alongside all Python dependencies.
- **`Procfile`**: Ready for PaaS platforms like Heroku or Render.
- **`run.bat`**: A one-click local launcher for Windows users that handles virtual environments and starts the Uvicorn server automatically.

---

## 6. Conclusion
This project successfully transitioned from a conceptual ML script into a production-ready, highly robust Classroom Attention Analytics platform. By combining Head Pose Estimation, Eye Tracking, Temporal Memory, and an actionable UI, it provides profound insights into student engagement.
