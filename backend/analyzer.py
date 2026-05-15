import cv2
import math
import numpy as np
import mediapipe as mp
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
import traceback

# Global Model Cache to prevent Out Of Memory (OOM) errors
GLOBAL_DNN_NET = None
GLOBAL_POSE_LANDMARKER = None
GLOBAL_YOLO_MODEL = None

class AttentionAnalyzer:
    def __init__(self, 
                 pitch_threshold: int = 30, 
                 yaw_threshold: int = 30,
                 pitch_offset: float = 0.0,
                 yaw_offset: float = 0.0,
                 min_detection_confidence: float = 0.2,
                 grace_period_frames: int = 5,
                 memory_frames: int = 30,
                 is_video_mode: bool = False):
        self.pitch_threshold = pitch_threshold
        self.yaw_threshold = yaw_threshold
        self.pitch_offset = pitch_offset
        self.yaw_offset = yaw_offset
        self.grace_period_frames = grace_period_frames
        self.memory_frames = memory_frames
        self.ear_threshold = 0.20 # Eye aspect ratio threshold for sleeping
        self.is_video_mode = is_video_mode
        
        # Tracking memory
        self.face_history = {} 
        self.max_faces_seen = 0

        # Resolve the model path relative to this file
        model_path = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

        running_mode = RunningMode.VIDEO if is_video_mode else RunningMode.IMAGE
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=running_mode,
            num_faces=40,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_detection_confidence,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

        # OpenCV DNN Ensemble (for small background faces)
        global GLOBAL_DNN_NET, GLOBAL_POSE_LANDMARKER, GLOBAL_YOLO_MODEL
        
        proto_path = os.path.join(os.path.dirname(__file__), "deploy.prototxt")
        model_path_dnn = os.path.join(os.path.dirname(__file__), "res10_300x300_ssd_iter_140000.caffemodel")
        
        self.dnn_threshold = 0.3
        if GLOBAL_DNN_NET is None and os.path.exists(proto_path) and os.path.exists(model_path_dnn):
            print("Loading OpenCV DNN...")
            GLOBAL_DNN_NET = cv2.dnn.readNetFromCaffe(proto_path, model_path_dnn)
        self.dnn_net = GLOBAL_DNN_NET

        # Pose Landmarker (Hand Raising)
        pose_path = os.path.join(os.path.dirname(__file__), "pose_landmarker_lite.task")
        if GLOBAL_POSE_LANDMARKER is None and os.path.exists(pose_path):
            print("Loading MediaPipe Pose...")
            # Use IMAGE mode for singleton to avoid timestamp conflicts across requests
            pose_options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=pose_path),
                running_mode=RunningMode.IMAGE,
                num_poses=40
            )
            GLOBAL_POSE_LANDMARKER = PoseLandmarker.create_from_options(pose_options)
        self.pose_landmarker = GLOBAL_POSE_LANDMARKER

        # YOLOv8 (Smartphone Detection)
        if self.is_video_mode and GLOBAL_YOLO_MODEL is None:
            try:
                print("Loading YOLOv8...")
                from ultralytics import YOLO
                GLOBAL_YOLO_MODEL = YOLO('yolov8n.pt')
            except Exception as e:
                print(f"YOLO not loaded: {e}")
        self.yolo_model = GLOBAL_YOLO_MODEL
        
        self.frame_counter = 0
        self._last_phone_boxes = []
        self._last_raised_hands = []
        self._last_total_phones = 0
        self._last_total_hands = 0
        self._last_dnn_faces = {} # Cache for DNN detections

    @staticmethod
    def _rotation_matrix_to_euler(r: np.ndarray):
        sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
        pitch = math.degrees(math.atan2(-r[2, 0], sy))
        yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        return pitch, yaw, roll

    def _match_face(self, cx, cy, threshold=80):
        best_id = None
        min_dist = threshold
        for fid, data in self.face_history.items():
            dist = math.hypot(cx - data['cx'], cy - data['cy'])
            if dist < min_dist:
                min_dist = dist
                best_id = fid
        return best_id

    def _calculate_ear(self, landmarks, eye_indices, img_w, img_h):
        # Calculate Eye Aspect Ratio
        # EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        p = [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in eye_indices]
        
        def dist(p1, p2):
            return math.hypot(p1[0]-p2[0], p1[1]-p2[1])
            
        v1 = dist(p[1], p[5])
        v2 = dist(p[2], p[4])
        h = dist(p[0], p[3])
        
        if h == 0: return 0.0
        return (v1 + v2) / (2.0 * h)

    def _calculate_mar(self, landmarks, img_w, img_h):
        # Top inner lip: 13, Bottom inner lip: 14
        # Left corner: 61, Right corner: 291
        p_top = (landmarks[13].x * img_w, landmarks[13].y * img_h)
        p_bot = (landmarks[14].x * img_w, landmarks[14].y * img_h)
        p_left = (landmarks[61].x * img_w, landmarks[61].y * img_h)
        p_right = (landmarks[291].x * img_w, landmarks[291].y * img_h)
        
        vertical_dist = math.hypot(p_top[0] - p_bot[0], p_top[1] - p_bot[1])
        horizontal_dist = math.hypot(p_left[0] - p_right[0], p_left[1] - p_right[1])
        
        if horizontal_dist == 0: return 0.0
        return vertical_dist / horizontal_dist

    def process_frame(self, frame: np.ndarray, timestamp_ms: int = None):
        img_h, img_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        self.frame_counter += 1
        # Run heavy AI only every 10 frames to keep webcam and video processing incredibly fast
        run_heavy = (self.frame_counter % 10 == 0)

        result = self.landmarker.detect(mp_image) if not timestamp_ms else self.landmarker.detect_for_video(mp_image, timestamp_ms)

        current_faces = {}
        attentive_count = 0
        total_phones = self._last_total_phones
        total_hands_raised = self._last_total_hands

        # Phase 5: YOLOv8 Phone Detection (Optimized)
        phone_boxes = self._last_phone_boxes
        if self.is_video_mode and self.yolo_model is not None and run_heavy:
            phone_boxes = []
            results = self.yolo_model(rgb_frame, classes=[67], verbose=False)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    phone_boxes.append((int(x1), int(y1), int(x2), int(y2)))
            self._last_phone_boxes = phone_boxes
            self._last_total_phones = len(phone_boxes)
            total_phones = self._last_total_phones

        # Phase 5: MediaPipe Pose (Optimized)
        raised_hands = self._last_raised_hands
        if self.is_video_mode and self.pose_landmarker is not None and run_heavy:
            raised_hands = []
            pose_result = self.pose_landmarker.detect(mp_image) # IMAGE mode does not need timestamp
            if pose_result.pose_landmarks:
                for pose_lms in pose_result.pose_landmarks:
                    ls_y, rs_y = pose_lms[11].y, pose_lms[12].y
                    lw_y, rw_y = pose_lms[15].y, pose_lms[16].y
                    # Stricter threshold (0.2) to avoid false positives from head-leaning
                    if lw_y < ls_y - 0.2 or rw_y < rs_y - 0.2:
                        hx, hy = int(pose_lms[0].x * img_w), int(pose_lms[0].y * img_h)
                        raised_hands.append((hx, hy))
            self._last_raised_hands = raised_hands
            self._last_total_hands = len(raised_hands)
            total_hands_raised = self._last_total_hands

        # 1. Process detected faces
        for idx, face_lms in enumerate(result.face_landmarks or []):
            x_coords = [int(lm.x * img_w) for lm in face_lms]
            y_coords = [int(lm.y * img_h) for lm in face_lms]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            cx = (x_min + x_max) // 2
            cy = (y_min + y_max) // 2

            # Head Pose
            if result.facial_transformation_matrixes and idx < len(result.facial_transformation_matrixes):
                mat = np.array(result.facial_transformation_matrixes[idx])
                r = mat[:3, :3]
                pitch, yaw, roll = self._rotation_matrix_to_euler(r)
            else:
                pitch, yaw, roll = 0.0, 0.0, 0.0
            
            pitch_adj = pitch - self.pitch_offset
            yaw_adj = yaw - self.yaw_offset

            # Eye Tracking (EAR)
            left_ear = self._calculate_ear(face_lms, [362, 385, 387, 263, 373, 380], img_w, img_h)
            right_ear = self._calculate_ear(face_lms, [33, 160, 158, 133, 153, 144], img_w, img_h)
            avg_ear = (left_ear + right_ear) / 2.0
            
            eyes_closed = avg_ear < self.ear_threshold
            mar = self._calculate_mar(face_lms, img_w, img_h)
            is_yawning = mar > 0.5
            is_looking_away = (abs(pitch_adj) > self.pitch_threshold or abs(yaw_adj) > self.yaw_threshold)

            face_id = self._match_face(cx, cy)
            if face_id is not None:
                distracted_frames = self.face_history[face_id]['distracted_frames']
                yawn_frames = self.face_history[face_id].get('yawn_frames', 0)
            else:
                distracted_frames = 0
                yawn_frames = 0
                face_id = f"{cx}_{cy}_{idx}" 

            has_phone = False
            for (px1, py1, px2, py2) in phone_boxes:
                ex1, ey1, ex2, ey2 = x_min - 50, y_min, x_max + 50, y_max + 200
                if px2 > ex1 and px1 < ex2 and py2 > ey1 and py1 < ey2:
                    has_phone = True
                    break
                    
            is_raising_hand = False
            for (hx, hy) in raised_hands:
                if x_min - 50 < hx < x_max + 50 and y_min - 50 < hy < y_max + 100:
                    is_raising_hand = True
                    break

            if is_yawning: yawn_frames += 1
            else: yawn_frames = max(0, yawn_frames - 1)

            if has_phone: distracted_frames += 5
            elif is_raising_hand: distracted_frames = 0
            elif is_looking_away or eyes_closed or yawn_frames > 5: distracted_frames += 1
            else: distracted_frames = max(0, distracted_frames - 2) 

            is_attentive = distracted_frames <= self.grace_period_frames
            reason = "Attentive"
            if has_phone: reason = "Distracted (Phone!)"; is_attentive = False
            elif is_raising_hand: reason = "Attentive (Hand Raised)"; is_attentive = True
            elif eyes_closed: reason = "Sleeping/Eyes Down"
            elif yawn_frames > 5: reason = "Yawning (Fatigued)"
            elif is_looking_away: reason = f"Distracted (P:{pitch_adj:.0f} Y:{yaw_adj:.0f})"

            current_faces[face_id] = {
                'cx': cx, 'cy': cy, 'distracted_frames': distracted_frames,
                'yawn_frames': yawn_frames, 'frames_since_seen': 0, 'is_attentive': is_attentive,
                'box': (x_min, y_min, x_max, y_max), 'reason': reason, 'gaze': (pitch_adj, yaw_adj)
            }
        # 1.5 Deep Algorithm Pass (Optimized)
        if self.is_video_mode and self.dnn_net is not None and run_heavy:
            self._last_dnn_faces = {}
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
            self.dnn_net.setInput(blob)
            detections = self.dnn_net.forward()
            
            for i in range(0, detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > self.dnn_threshold:
                    box = detections[0, 0, i, 3:7] * np.array([img_w, img_h, img_w, img_h])
                    (startX, startY, endX, endY) = box.astype("int")
                    startX, startY = max(0, startX), max(0, startY); endX, endY = min(img_w - 1, endX), min(img_h - 1, endY)
                    if startX >= endX or startY >= endY: continue
                    dnn_area = (endX - startX) * (endY - startY)
                    if dnn_area <= 0: continue
                    
                    is_new = True
                    for fid, data in current_faces.items():
                        mx1, my1, mx2, my2 = data['box']
                        ix1, iy1 = max(startX, mx1), max(startY, my1)
                        ix2, iy2 = min(endX, mx2), min(endY, my2)
                        if ix2 > ix1 and iy2 > iy1:
                            if float((ix2 - ix1) * (iy2 - iy1)) / dnn_area > 0.3:
                                is_new = False; break
                    if is_new:
                        cx, cy = (startX + endX) // 2, (startY + endY) // 2
                        # Increase threshold to 100 to account for movement between heavy frames
                        face_id = self._match_face(cx, cy, threshold=100)
                        if face_id is None: 
                            face_id = f"dnn_{cx}_{cy}_{i}"
                        
                        dnn_data = {
                            'cx': cx, 'cy': cy, 
                            'distracted_frames': 10, 
                            'yawn_frames': 0, 
                            'frames_since_seen': 0, 
                            'is_attentive': False, 
                            'box': (startX, startY, endX, endY), 
                            'reason': "Background/Small"
                        }
                        current_faces[face_id] = dnn_data
                        self._last_dnn_faces[face_id] = dnn_data
        elif self.is_video_mode and not run_heavy:
            # Reuse cached DNN detections for stability between heavy frames
            # BUT we must update their 'frames_since_seen' to avoid them expiring incorrectly
            for fid, d_data in self._last_dnn_faces.items():
                if fid not in current_faces:
                    d_data['frames_since_seen'] = 0 # Keep alive
                    current_faces[fid] = d_data

        for fid, data in self.face_history.items():
            if fid not in current_faces:
                frames_missed = data.get('frames_since_seen', 0) + 1
                if frames_missed <= self.memory_frames:
                    data['frames_since_seen'] = frames_missed
                    data['distracted_frames'] += 1
                    data['is_attentive'] = False
                    data['reason'] = 'Lost Track (Looked Away)'
                    current_faces[fid] = data

        self.face_history = current_faces 
        if len(self.face_history) > self.max_faces_seen: self.max_faces_seen = len(self.face_history)

        for fid, data in self.face_history.items():
            if data['is_attentive']: attentive_count += 1
            color = (0, 255, 0) if data['is_attentive'] else (0, 0, 255)
            
            if data['frames_since_seen'] < 5:
                x_min, y_min, x_max, y_max = data['box']
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                
                info = f"{data['reason']}"
                tw, th = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
                cv2.rectangle(frame, (x_min, y_min - th - 8), (x_min + tw + 4, y_min), color, -1)
                cv2.putText(frame, info, (x_min + 2, y_min - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                if 'gaze' in data and len(data['gaze']) == 2:
                    p, y = data['gaze']
                    ray_len = 50
                    gx = int(ray_len * math.sin(math.radians(y)))
                    gy = int(ray_len * math.sin(math.radians(-p)))
                    cv_x, cv_y = (x_min + x_max) // 2, (y_min + y_max) // 2
                    cv2.arrowedLine(frame, (cv_x, cv_y), (cv_x + gx, cv_y + gy), (0, 255, 255), 2, tipLength=0.3)

        for (px1, py1, px2, py2) in phone_boxes:
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 165, 255), 2)
            cv2.putText(frame, "Phone", (px1, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        classroom_total = self.max_faces_seen
        overall_score = ((attentive_count / classroom_total) * 100) if classroom_total > 0 else 0
        
        heatmap_data = []
        for fid, data in self.face_history.items():
            if data['frames_since_seen'] < 5:
                heatmap_data.append({
                    "x": round(data['cx'] / img_w, 3),
                    "y": round(data['cy'] / img_h, 3),
                    "attentive": data['is_attentive']
                })
        
        metrics = {
            "score": float(overall_score),
            "total": int(classroom_total),
            "attentive": int(attentive_count),
            "heatmap": heatmap_data,
            "phones": int(total_phones),
            "questions": int(total_hands_raised)
        }
        
        return frame, metrics

    def reset_history(self):
        self.face_history = {}
        self.max_faces_seen = 0
